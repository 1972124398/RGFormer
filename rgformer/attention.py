"""Chunked spatial attention, DESIGN §3.3/3.5 and §9.2.

Q/K/V may have different source widths. Project the entire key/value bank
once, then each query chunk attends to ALL keys. The projected API also
supports reuse of fixed memory K/V by the incremental decoder.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ._activation_checkpoint import checkpoint_allowed
from ._precision import fp32
from .components import MLP, zero_invalid
from .geometry import stable_spatial_norm


# Per ordered Encoder anchor set: retained FP32 geometry payload only.
# Live descriptor autograd state and transient learned bias are additional.
_ENCODER_ATTENTION_PAIR_BYTES = 1024 * 1024


class _AttentionPairChunk(NamedTuple):
    features: torch.Tensor  # [B,Q,K,4], FP32 query-minus-key delta and distance
    valid: torch.Tensor     # [B,Q,K], bool; never includes the dummy key


class _EncoderAttentionPairs(NamedTuple):
    """Bounded geometry for exactly one forward's ordered Encoder set."""
    positions: torch.Tensor
    mask: torch.Tensor
    query_chunk: int
    full_descriptors: bool
    # FP32 [B,Q,K,4] descriptors, or static [B,Q,K,1] distances.
    # Uncached chunks stream all keys with the original dropout partition.
    chunks: tuple[torch.Tensor | None, ...]


class AttentionKeyLayout(NamedTuple):
    """Immutable, sample-local metadata for a fixed projected key bank.

    `positions` is the *live* FP32 masked position tensor, not a detached
    geometry cache. Live geometry always forms differentiable relative
    positions, and each layer retains its independent learned bias and K/V.
    """
    has_key: torch.Tensor
    safe_keys: torch.Tensor
    positions: torch.Tensor | None
    # Optional bounded SAME-SET geometry, populated only by the owning
    # Encoder for repeated reads. Fixed cross-memory reads never cache it.
    same_set_pairs: _EncoderAttentionPairs | None = None


def prepare_attention_keys(key_xyz, key_mask, *, spatial_bias: bool) -> AttentionKeyLayout:
    """Prepare query-independent key metadata without a device/host read.

    The dummy first key is allowed only for a wholly empty bank. It is
    never made a real geometry edge: the original key_mask is still used
    by the caller for relative positions and zeroed K/V projections.
    """
    has_key = key_mask.any(dim=-1)
    first = torch.arange(key_mask.shape[1], device=key_mask.device) == 0
    safe_keys = key_mask | (~has_key[:, None] & first[None])
    positions = None
    if spatial_bias:
        with fp32(key_xyz):
            positions = zero_invalid(key_xyz.float(), key_mask)
    return AttentionKeyLayout(has_key, safe_keys, positions)


def prepare_attention_features(key_features, key_mask):
    """Live, sanitized input shared by independent fixed-bank projections.

    Preserve the original dtype and autograd edge. Padding must be removed
    *before* Linear, not merely from its output, to isolate weight gradients.
    The caller must not mutate the bank or this prepared tensor.
    """
    return zero_invalid(key_features, key_mask)


def _static_positions(*positions: torch.Tensor) -> bool:
    """Only coordinates without a reverse-mode graph may use static storage.

    Never detach live coordinates to gain cache or scratch-write eligibility.
    The formal model supports ordinary reverse-mode training, not dual tensors.
    """
    return all(not pos.requires_grad for pos in positions)


def _spatial_edge_delta(qpos, kpos, active, key_mask):
    """Directed FP32 displacement, with invalid edges masked before the norm."""
    pair_valid = active[:, :, None] & key_mask[:, None, :]
    delta = qpos[:, :, None, :] - kpos[:, None, :, :]
    # The subtraction owns its result; no coordinate bank is modified.
    delta.masked_fill_(~pair_valid[..., None], 0)
    return delta, pair_valid


def _spatial_edge_features(qpos, kpos, active, key_mask, *,
                           distance: torch.Tensor | None = None,
                           descriptor: torch.Tensor | None = None) -> _AttentionPairChunk:
    """Build one query chunk of [q-k, ||q-k||] in FP32.

    Use the shared stable Euclidean norm for both streamed and cached
    geometry. Extreme finite relative vectors must not lose their distance
    or coordinate VJP merely because their squared FP32 length under/overflows.

    A shared descriptor belongs only to the identical ordered set and
    partition, and keeps its native coordinate graph when live. A distance-
    only cache is restricted to static geometry. For static streamed edges,
    write the displacement into its final descriptor to avoid a second
    full three-channel allocation.
    """
    if descriptor is not None:
        valid = active[:, :, None] & key_mask[:, None, :]
        return _AttentionPairChunk(descriptor, valid)
    if _static_positions(qpos, kpos):
        valid = active[:, :, None] & key_mask[:, None, :]
        features = qpos.new_empty((*valid.shape, 4))
        delta = features[..., :3]
        torch.sub(qpos[:, :, None, :], kpos[:, None, :, :], out=delta)
        delta.masked_fill_(~valid[..., None], 0)
        features[..., 3:4].copy_(
            stable_spatial_norm(delta, keepdim=True) if distance is None else distance)
        return _AttentionPairChunk(features, valid)

    delta, valid = _spatial_edge_delta(qpos, kpos, active, key_mask)
    return _AttentionPairChunk(
        torch.cat((delta, stable_spatial_norm(delta, keepdim=True)), dim=-1), valid)


def _prepare_encoder_attention_pairs(layout: AttentionKeyLayout, key_mask, *,
                                     query_chunk: int) -> _EncoderAttentionPairs | None:
    """Prepare geometry once for repeated reads of the same ordered set.

    Small static sets retain complete directed descriptors. Larger static
    sets retain distance blocks as before so the existing norm reuse does
    not lose coverage. Live sets retain complete differentiable blocks
    within the same payload budget: their norm and displacement are shared
    without detaching either. No learned bias, K/V, or feature state is
    shared. This belongs to one Encoder forward, outside residual replay;
    unused blocks keep the ordinary streamed path.
    """
    positions = layout.positions
    batch, count = key_mask.shape
    if positions is None or query_chunk < 1 or count == 0 or batch == 0:
        return None
    remaining = _ENCODER_ATTENTION_PAIR_BYTES
    static = _static_positions(positions)
    distance_bytes_per_query = batch * count * 4
    # Retain the previous distance-cache coverage for larger static sets.
    # A live distance-only cache would still require a new delta graph.
    full_descriptors = (not static or
                        count * distance_bytes_per_query * 4 <= remaining)
    bytes_per_query = distance_bytes_per_query * (4 if full_descriptors else 1)
    smallest = count % query_chunk or min(query_chunk, count)
    if smallest * bytes_per_query > remaining:
        return None
    chunks = []
    with fp32(positions):
        for start in range(0, count, query_chunk):
            end = min(start + query_chunk, count)
            needed = (end - start) * bytes_per_query
            if needed > remaining:
                chunks.append(None)
                continue
            args = (positions[:, start:end], positions, key_mask[:, start:end], key_mask)
            if full_descriptors:
                chunks.append(_spatial_edge_features(*args).features)
            else:
                delta, _ = _spatial_edge_delta(*args)
                chunks.append(stable_spatial_norm(delta, keepdim=True))
                del delta
            remaining -= needed
    return _EncoderAttentionPairs(positions, key_mask, query_chunk,
                                  full_descriptors, tuple(chunks))


def _attention_sdpa(q, k, v, *, attn_mask, dropout_p, training):
    """Native full-key SDPA for spatial reads and the incremental history.

    The history cache already contains only the legal prefix (including
    the current token). An SDPA causal mask would hide keys for that
    single-query read. SDPA itself does not consult the module's mode.
    """
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask,
        dropout_p=dropout_p if training else 0.0, is_causal=False)


def _spatial_sdpa_mask(raw_bias, pair_valid, safe_keys, dtype):
    """Copy FP32 bias to the SDPA dtype/layout and isolate unreal edges.

    Mask the learned bias even at the empty-bank dummy and inactive
    queries, then exclude unsafe keys. A separate owned contiguous mask
    avoids mutating the final affine and keeps unit key stride.
    """
    mask = raw_bias.permute(0, 3, 1, 2).to(
        dtype=dtype, memory_format=torch.contiguous_format, copy=True)
    mask.masked_fill_(~pair_valid[:, None, :, :], 0)
    mask.masked_fill_(~safe_keys[:, None, None, :], -torch.inf)
    return mask


class SpatialAttention(nn.Module):
    def __init__(self, query_dim: int, key_dim: int, heads: int, cfg: dict):
        super().__init__()
        self.heads = heads
        head_dim = cfg["head_dim"]
        if head_dim is None:
            if query_dim % heads:
                raise ValueError("automatic head_dim requires query channels divisible by heads")
            head_dim = query_dim // heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.q = nn.Linear(query_dim, inner, bias=cfg["qkv_bias"])
        self.k = nn.Linear(key_dim, inner, bias=cfg["qkv_bias"])
        self.v = nn.Linear(key_dim, inner, bias=cfg["qkv_bias"])
        self.out = nn.Linear(inner, query_dim)
        self.bias = MLP(4, cfg["bias_hidden_dims"], heads) if cfg["spatial_bias"] else None
        self.dropout = cfg["dropout"]
        self.projection_dropout = nn.Dropout(cfg["projection_dropout"])

    def _heads(self, x):
        return x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def project_kv(self, key_features, key_mask, *, prepared_features=None,
                   use_checkpoint=False):
        """Project a bank once, optionally reusing its live masked input.

        K/V are independent learned projections. For fixed reads, replay
        only the projection frame, not shared input preparation or a new
        memory bank. Frozen weights still permit feature gradients.
        """
        features = (prepare_attention_features(key_features, key_mask)
                    if prepared_features is None else prepared_features)
        if (checkpoint_allowed(use_checkpoint)
                and (features.requires_grad or any(
                    p.requires_grad for projection in (self.k, self.v)
                    for p in projection.parameters()))):
            return checkpoint(self._project_prepared_kv, features, key_mask,
                              use_reentrant=False, preserve_rng_state=True)
        return self._project_prepared_kv(features, key_mask)

    def _project_prepared_kv(self, features, key_mask):
        # Pre-masking isolates Linear weight gradients; post-masking
        # removes its bias at padding, including the empty-bank dummy.
        return (self._heads(zero_invalid(self.k(features), key_mask)),
                self._heads(zero_invalid(self.v(features), key_mask)))

    def _attend_chunk(self, q, k, v, qpos, kpos, active, key_mask, safe_keys,
                      cached_geometry: torch.Tensor | None = None,
                      full_descriptor: bool = False):
        """One query block reads ALL keys; only geometry may be shared."""
        if self.bias is None:
            attn_mask = safe_keys[:, None, None, :]
        else:
            with fp32(qpos):
                pair = _spatial_edge_features(
                    qpos, kpos, active, key_mask,
                    distance=None if full_descriptor else cached_geometry,
                    descriptor=cached_geometry if full_descriptor else None)
                # Geometry is already masked. Hidden affine rows are still
                # masked before activation; the final affine is isolated
                # by the immediate SDPA mask build.
                spatial = self.bias(pair.features, valid=pair.valid,
                                    _input_masked=True, _defer_final_mask=True)
                attn_mask = _spatial_sdpa_mask(spatial, pair.valid, safe_keys, q.dtype)
        result = _attention_sdpa(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout, training=self.training)
        # Ignored queries must also be absent from the output Linear's
        # weight gradient, not just zeroed after its bias/dropout.
        result = result.transpose(1, 2).reshape(
            q.shape[0], q.shape[-2], self.heads*self.head_dim)
        return zero_invalid(result, active)

    def attend_projected(self, query_features, query_xyz, query_mask,
                         key_xyz, key_mask, kv, *, query_chunk: int,
                         checkpoint_chunks: bool = False,
                         key_layout: AttentionKeyLayout | None = None,
                         _prepared_query_features: torch.Tensor | None = None,
                         _active_query_mask: torch.Tensor | None = None):
        """Read pre-projected K/V; no learned cache mutation or detach.

        For a sequence-fixed bank, reuse its prepared key layout. Ordinary
        attention builds that same layout locally. A prepared layout must
        belong to the immutable bank supplied to this call. The private
        active-query mask is supplied only by a Decoder memory read: it
        is the exact query_mask & has_key mask already used by its pre-norm,
        query-reference projection and (when present) residual gate.

        The optional training-only chunk policy keeps Q/K/V and the
        sanitized positions live outside the rematerialization frames.
        Each frame reads all keys and reconstructs only its query block.
        A single query block retains the ordinary direct path so callers
        can use their existing whole-attention checkpoint instead.
        """
        if query_chunk < 1:
            raise ValueError("attention query_chunk must be positive")
        k, v = kv
        if query_features.shape[1] == 0 or k.shape[-2] == 0:
            raise ValueError("attention requires positive allocated token capacities")
        if key_layout is None:
            key_layout = prepare_attention_keys(
                key_xyz, key_mask, spatial_bias=self.bias is not None)
        # When the exact same mask is used on both sides, every valid
        # query itself proves that its sample has a valid key. This also
        # holds for the wholly empty sample (all queries are inactive).
        # Do not infer sameness from values, aliases or equal shapes.
        same_mask = query_mask is key_mask
        active = (_active_query_mask if _active_query_mask is not None else
                  query_mask if same_mask else query_mask & key_layout.has_key[:, None])
        # An ignored query (padding OR an empty memory) must not enter
        # the dot product with an overflowing projection. Mask before
        # Linear for its weight gradient and after it for its bias.
        # The private prepared input is supplied only by forward when
        # both the feature object and mask are identical to the K/V bank.
        q = self._heads(zero_invalid(self.q(
            _prepared_query_features if _prepared_query_features is not None
            else zero_invalid(query_features, active)), active))
        safe_keys = key_layout.safe_keys
        qpos = kpos = None
        pairs = None
        if self.bias is not None:
            with fp32(query_xyz):
                kpos = key_layout.positions
                # Same live coordinate tensor and mask: use its existing
                # FP32 preparation on both sides of every relative edge.
                # Both query and key contributions still reach the source
                # coordinates through autograd, including chunk replay.
                same_set = same_mask and query_xyz is key_xyz
                qpos = (kpos if same_set else zero_invalid(query_xyz.float(), active))
                candidate = key_layout.same_set_pairs
                # Never reuse for a distinct query graph, mask or partition.
                # A mismatched request retains the ordinary streamed path.
                if (same_set and candidate is not None
                        and candidate.positions is kpos and candidate.mask is key_mask
                        and candidate.query_chunk == query_chunk
                        and (candidate.full_descriptors or _static_positions(qpos))):
                    pairs = candidate
        outputs = []
        replay = (checkpoint_allowed(checkpoint_chunks)
                  and q.shape[-2] > query_chunk)
        for start in range(0, q.shape[-2], query_chunk):
            end = min(start + query_chunk, q.shape[-2])
            args = (q[:, :, start:end], k, v,
                    qpos[:, start:end] if qpos is not None else None, kpos,
                    active[:, start:end], key_mask, safe_keys)
            # Pass live shared descriptors as explicit checkpoint inputs,
            # not captured or detached values. Their native VJP accumulates
            # contributions from every independently learned bias reader.
            args += (pairs.chunks[start // query_chunk] if pairs is not None else None,
                     pairs.full_descriptors if pairs is not None else False)
            # All blocks use the same live K/V projections. The positional
            # bias and SDPA saved states are reconstructed only for the
            # block requested by backward, not for all query blocks.
            if replay:
                outputs.append(checkpoint(self._attend_chunk, *args,
                                          use_reentrant=False, preserve_rng_state=True))
            else:
                outputs.append(self._attend_chunk(*args))
        y = self.projection_dropout(self.out(torch.cat(outputs, dim=1)))
        return zero_invalid(y, active)

    def forward(self, query_features, query_xyz, query_mask,
                key_features, key_xyz, key_mask, *, query_chunk: int,
                checkpoint_chunks: bool = False,
                key_layout: AttentionKeyLayout | None = None,
                prepared_features: torch.Tensor | None = None):
        # Fixed-bank callers may share only the input preparation. For
        # same-set attention, Q can consume this exact live input too:
        # its active mask is identical to the key mask. Require tensor
        # identity, not equality or shared storage (distinct graph edges
        # or masks must retain their independent sanitization).
        same_input = query_features is key_features and query_mask is key_mask
        if same_input and prepared_features is None:
            prepared_features = prepare_attention_features(key_features, key_mask)
        kv = self.project_kv(key_features, key_mask,
                             prepared_features=prepared_features)
        # Independent learned Q/K/V, output masks, spatial bias, and native
        # autocast are unchanged. Never store this input on the module.
        return self.attend_projected(query_features, query_xyz, query_mask,
                                     key_xyz, key_mask, kv, query_chunk=query_chunk,
                                     checkpoint_chunks=checkpoint_chunks,
                                     key_layout=key_layout,
                                     _prepared_query_features=prepared_features if same_input else None)
