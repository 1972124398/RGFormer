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
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from ._activation_checkpoint import checkpoint_allowed
from ._precision import fp32
from .components import MLP, zero_invalid
from .geometry import spatial_norm


# Only static coordinate descriptors (or their FP32 distance channel)
# and, for full chunks, the real-edge mask are retained. The budget is
# per ordered anchor set, not a limit on attention capacity.
_STATIC_ATTENTION_PAIR_BYTES = 1024 * 1024
# Limit device slice/copy launches per vacant block. Very small legal
# query chunks can leave dozens of separately allocated cached rows;
# retain the EC-168 streamed fallback rather than issue that many copies.
_MAX_MIRROR_SEGMENTS = 8


class _AttentionPairChunk(NamedTuple):
    features: torch.Tensor  # [B,Q,K,4], FP32 delta and distance
    valid: torch.Tensor     # [B,Q,K], bool; never includes the dummy key


class _AttentionDistanceChunk(NamedTuple):
    distance: torch.Tensor  # [B,Q,K,1], FP32; no delta or mask retained


class _AttentionSuffixDistanceChunk(NamedTuple):
    # [B,Q,key_end-start,1]. Earlier cached rows cover the prefix.
    # A separately full-cached short tail may cover the trailing columns;
    # the diagonal and all later columns within the gap are retained.
    distance: torch.Tensor


class _AttentionDistanceSegment(NamedTuple):
    start: int
    end: int
    # Existing cached query rows, or an uncached key interval. A view of
    # a full chunk's distance channel owns no additional backing storage.
    rows: torch.Tensor | None
    # First key column of rows. Full and legacy distance rows start at 0.
    key_start: int = 0


class _AttentionMirroredChunk(NamedTuple):
    start: int
    end: int
    segments: tuple[_AttentionDistanceSegment, ...]
    # For a compact cached block the segments cover the keys outside
    # its owned rectangle: the earlier cached rows and, if present, an
    # independently full-cached short tail. The rectangle starts at start.
    suffix: torch.Tensor | None = None


class _StaticAttentionPairs(NamedTuple):
    positions: torch.Tensor
    mask: torch.Tensor
    query_chunk: int
    # Original query partition: full descriptors, standalone distances,
    # compact distance rectangles, or holes. SDPA/dropout partition is fixed.
    chunks: tuple[_AttentionPairChunk | _AttentionDistanceChunk
                  | _AttentionSuffixDistanceChunk | None, ...]
    # One plan in key order. Compact rows use its outside sources; holes
    # use the whole plan. References own no extra pair storage.
    mirror_segments: tuple[_AttentionDistanceSegment, ...] = ()


class AttentionKeyLayout(NamedTuple):
    """Immutable, sample-local metadata for a fixed projected key bank.

    `positions` is the *live* FP32 masked position tensor, not a detached
    geometry cache. Live geometry always forms differentiable relative
    positions, and each layer retains its independent learned bias and K/V.
    """
    has_key: torch.Tensor
    safe_keys: torch.Tensor
    positions: torch.Tensor | None
    # Optional bounded static SAME-SET geometry, populated only by the
    # owning Encoder. Fixed cross-memory reads never cache pair geometry.
    same_set_pairs: _StaticAttentionPairs | None = None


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
    """Only plain coordinates may use non-differentiable scratch writes.

    A forward-mode dual can carry a tangent even with requires_grad=False.
    Keep it on the ordinary live path too; never detach to gain eligibility.
    """
    return all(not pos.requires_grad
               and torch.autograd.forward_ad.unpack_dual(pos).tangent is None
               for pos in positions)


def _spatial_edge_delta(qpos, kpos, active, key_mask):
    """Masked FP32 displacement in newly owned, differentiable storage.

    The subtraction always creates a fresh tensor (including with live
    query/key coordinates). If contiguous, mask it before any consumer
    saves the value. SubBackward does not need the unmasked result, and
    masked_fill_ supplies its own ordinary autograd/forward-AD mask.
    For noncontiguous subtraction results retain the original out-of-place
    mask: it produces the original contiguous layout for the norm, whose
    floating-point reduction can depend on stride. Neither path writes
    source coordinates or cached geometry, nor uses out= on live tensors.
    """
    pair_valid = active[:, :, None] & key_mask[:, None, :]
    delta = qpos[:, :, None, :] - kpos[:, None, :, :]
    if delta.is_contiguous():
        delta.masked_fill_(~pair_valid[..., None], 0)
    else:
        delta = delta.masked_fill(~pair_valid[..., None], 0)
    return delta, pair_valid


def _spatial_edge_features(qpos, kpos, active, key_mask, *,
                           distance: torch.Tensor | None = None,
                           mirror: _AttentionMirroredChunk | None = None,
                           static: bool = False) -> _AttentionPairChunk:
    """Original edge descriptor; caller supplies FP32 positions/context.

    A distance-only cache is valid exclusively for the exact same static
    query partition and ordered key bank. Rebuild the original displacement
    and real-edge mask, but do not repeat the stable FP32 norm.
    The mirrored path similarly reuses only scalar distances from the
    reverse edges of already cached static query rows.
    """
    # A static streamed descriptor or a cache-owned descriptor may form
    # its directed displacement in the FINAL
    # contiguous four-channel allocation. The three-channel view is never
    # returned or retained separately; both the subtraction and the
    # padding mask write it in place. This removes a full delta allocation,
    # its masked copy, and the delta copy into the final descriptor.
    #
    # Both cached and uncached readers can opt in, but live geometry
    # retains its original graph, including differentiable coordinates
    # with a frozen attention block. A forward dual is also live.
    direct = ((static or distance is not None or mirror is not None)
              and _static_positions(qpos, kpos))
    features = None
    if direct:
        pair_valid = active[:, :, None] & key_mask[:, None, :]
        features = qpos.new_empty((*pair_valid.shape, 4))
        delta = features[..., :3]
        torch.sub(qpos[:, :, None, :], kpos[:, None, :, :], out=delta)
        delta.masked_fill_(~pair_valid[..., None], 0)
    else:
        delta, pair_valid = _spatial_edge_delta(qpos, kpos, active, key_mask)
    if mirror is None:
        dist = spatial_norm(delta, keepdim=True) if distance is None else distance
        if features is None:
            features = torch.cat((delta, dist), dim=-1)
        else:
            features[..., 3:4].copy_(dist)
        return _AttentionPairChunk(features, pair_valid)
    # Only the scalar distance is symmetric. Reconstruct the original
    # directed delta and real-edge mask above; never negate/reuse a full
    # descriptor or reuse learned bias. Write each distance interval into
    # its final channel rather than materializing a separate full row.
    if features is None:
        features = delta.new_empty((*delta.shape[:-1], 4))
        features[..., :3].copy_(delta)
    for segment in mirror.segments:
        if segment.rows is None:
            dist = spatial_norm(
                delta[:, :, segment.start:segment.end, :], keepdim=True)
        else:
            # Cached [B, key_rows, key_suffix, 1] -> [B, queries, key_rows, 1].
            # Both real-edge masks are identical after transposition.
            # A compact source retains the later columns within its gap,
            # including this query. Legacy/full rows use zero offset.
            dist = _reverse_distance(segment, mirror.start, mirror.end)
        features[:, :, segment.start:segment.end, 3:4].copy_(dist)
    if mirror.suffix is not None:
        stop = mirror.start + mirror.suffix.shape[-2]
        features[:, :, mirror.start:stop, 3:4].copy_(mirror.suffix)
    return _AttentionPairChunk(features, pair_valid)


def _reverse_distance(segment, start, end):
    """A view of a cached reverse edge, with its actual key-column origin."""
    lo = start - segment.key_start
    hi = end - segment.key_start
    return segment.rows[:, :, lo:hi, :].transpose(1, 2)


def _prepare_mirror_segments(chunks, count, query_chunk):
    """Index existing rows and coalesce gaps, once per static anchor set.

    No tensor allocation: the full-descriptor distance channel is a view
    of already budgeted storage. Consecutive holes form a single norm
    interval; each hole's replay uses the same immutable segment plan.
    Compact cached rows also need outside-rectangle sources when all rows fit.
    A fragmented plan falls back to ordinary whole-chunk norms, avoiding
    unbounded per-hole launches for legal tiny query partitions.
    """
    compact = any(isinstance(chunk, _AttentionSuffixDistanceChunk) for chunk in chunks)
    if not compact and not any(chunk is None for chunk in chunks):
        return ()
    segments = []
    for index, chunk in enumerate(chunks):
        start = index * query_chunk
        end = min(start + query_chunk, count)
        if chunk is None:
            if segments and segments[-1].rows is None:
                segments[-1] = _AttentionDistanceSegment(segments[-1].start, end, None)
            else:
                segments.append(_AttentionDistanceSegment(start, end, None))
        else:
            rows = (chunk.features[..., 3:4] if isinstance(chunk, _AttentionPairChunk)
                    else chunk.distance)
            key_start = start if isinstance(chunk, _AttentionSuffixDistanceChunk) else 0
            segments.append(_AttentionDistanceSegment(start, end, rows, key_start))
        if len(segments) > _MAX_MIRROR_SEGMENTS:
            return ()
    return tuple(segments)


def _preparation_mirror(chunks, count, query_chunk, start, end):
    """Reverse-edge sources available BEFORE creating a new dense row.

    The current slot is still vacant. Earlier full/distance rows (and a
    full short tail built during tier one) own the reverse distances.
    Coalesce the remaining key intervals, including the diagonal block.
    This is a construction-local plan, not an additional retained cache.
    Bound the work even for legal tiny query partitions.
    """
    if len(chunks) > _MAX_MIRROR_SEGMENTS:
        return None
    segments = _prepare_mirror_segments(chunks, count, query_chunk)
    if not any(segment.rows is not None for segment in segments):
        return None
    return _AttentionMirroredChunk(start, end, segments)


def _prepare_dense_distance(positions, key_mask, start, end, mirror):
    """Independent contiguous scalar row; avoid delta work on reverse edges."""
    qpos = positions[:, start:end]
    active = key_mask[:, start:end]
    if mirror is None:
        delta, valid = _spatial_edge_delta(
            qpos, positions, active, key_mask)
        del valid
        return spatial_norm(delta, keepdim=True)
    distance = positions.new_empty((positions.shape[0], end - start,
                                    positions.shape[1], 1))
    for segment in mirror.segments:
        lo, hi = segment.start, segment.end
        if segment.rows is None:
            delta, valid = _spatial_edge_delta(
                qpos, positions[:, lo:hi], active, key_mask[:, lo:hi])
            del valid
            dist = spatial_norm(delta, keepdim=True)
            del delta
        else:
            dist = _reverse_distance(segment, start, end)
        distance[:, :, lo:hi].copy_(dist)
        del dist
    return distance


def _compact_distance_span(chunks, count, query_chunk):
    """The contiguous gap left by full-cache priority.

    All ordinary query blocks have equal cost, so the first tier retains
    a prefix and may independently retain the shorter last block.
    Only this gap needs owned distances; full rows on either side
    already own every directed distance to it.
    """
    vacant = [i for i, chunk in enumerate(chunks) if chunk is None]
    if not vacant:
        return None
    first, stop = vacant[0], vacant[-1] + 1
    if stop - first != len(vacant):
        return None
    return first, stop, min(stop * query_chunk, count)


def _compact_distance_count(chunks, batch, count, query_chunk, remaining):
    """Choose compact rectangles only when they extend cache coverage.

    Retain first-tier full descriptors, including an independently
    selected short tail. Compare against the actual legacy greedy distance
    selection (the tail has its own cost). Within the contiguous gap,
    select an unbroken prefix; each selected row owns only its own and
    later columns in the gap. The rest are reverse edges of cached rows.
    At most eight original blocks bounds reconstruction and copy launches.
    If coverage does not increase, keep the previous two-tier policy.
    """
    if (batch <= 0 or len(chunks) > _MAX_MIRROR_SEGMENTS
            or len(chunks) < 2):
        return 0
    span = _compact_distance_span(chunks, count, query_chunk)
    if span is None:
        return 0
    first, stop, key_end = span
    legacy = 0
    legacy_remaining = remaining
    for index in range(first, stop):
        start = index * query_chunk
        length = min(query_chunk, count - start)
        needed = batch * length * count * 4
        if needed <= legacy_remaining:
            legacy_remaining -= needed
            legacy += 1
    if legacy == stop - first:
        return 0
    selected = 0
    for index in range(first, stop):
        start = index * query_chunk
        length = min(query_chunk, count - start)
        needed = batch * length * (key_end - start) * 4
        if needed > remaining:
            break
        remaining -= needed
        selected += 1
    return selected if selected > legacy else 0


def _prepared_static_chunk(pairs, start, end):
    """Resolve an original query block into its immutable consumption plan."""
    index = start // pairs.query_chunk
    chunk = pairs.chunks[index]
    if isinstance(chunk, _AttentionSuffixDistanceChunk):
        # The compact policy guarantees cached rows before its rectangle
        # and any independently full-cached tail after it. Every such
        # source contains [start:end] in its own retained key interval.
        # Do not read the current row or the gap's remaining holes.
        stop = start + chunk.distance.shape[-2]
        segments = tuple(segment for segment in pairs.mirror_segments
                         if segment.end <= start or segment.start >= stop)
        return _AttentionMirroredChunk(start, end, segments, chunk.distance)
    if chunk is None and pairs.mirror_segments:
        return _AttentionMirroredChunk(start, end, pairs.mirror_segments)
    return chunk


def _prepare_static_attention_pairs(layout: AttentionKeyLayout, key_mask, *,
                                    query_chunk: int) -> _StaticAttentionPairs | None:
    """Two-tier static descriptors for the ORIGINAL query partition.

    Prefer exactly the full chunks EC-167 could retain (17 bytes/edge).
    Then use remaining budget for the FP32 distance of unfilled chunks
    (4 bytes/edge), without retaining their delta or mask. A short tail can
    fit independently at either tier. All sizes include padded edges.
    When the original partition admits strictly more cached rows, the
    second tier stores only the uncovered key rectangle of each selected
    row, excluding both cached predecessors and a full-cached short tail.
    Dense cached rows also reuse reverse distances already available
    during construction, without changing their storage or selection.
    A chunk that fits neither tier rebuilds its directed descriptor,
    reusing mirrored scalar distances where the bounded plan permits.
    Live coordinates are never detached. The bound is retained tensor
    storage, not workspace.
    """
    positions = layout.positions
    count = key_mask.shape[1]
    if (positions is None or not _static_positions(positions)
            or query_chunk < 1 or count == 0):
        return None
    batch = key_mask.shape[0]
    smallest = count % query_chunk or min(query_chunk, count)
    if batch * count * smallest * 4 > _STATIC_ATTENTION_PAIR_BYTES:
        return None
    remaining = _STATIC_ATTENTION_PAIR_BYTES
    chunks: list[_AttentionPairChunk | _AttentionDistanceChunk
                 | _AttentionSuffixDistanceChunk | None] = [
                     None] * ((count + query_chunk - 1) // query_chunk)
    with fp32(positions):
        # Preserve the full-cache priority, including the original tail
        # rule, before spending any bytes on the lower-cost fallback.
        for index, start in enumerate(range(0, count, query_chunk)):
            length = min(query_chunk, count - start)
            bytes_needed = batch * length * count * 17
            if bytes_needed <= remaining:
                end = start + length
                mirror = _preparation_mirror(chunks, count, query_chunk, start, end)
                args = (positions[:, start:end], positions,
                        key_mask[:, start:end], key_mask)
                chunks[index] = _spatial_edge_features(
                    *args, mirror=mirror, static=True)
                remaining -= bytes_needed
        compact_count = _compact_distance_count(
            chunks, batch, count, query_chunk, remaining)
        if compact_count:
            first, _, key_end = _compact_distance_span(chunks, count, query_chunk)
            for index in range(first, first + compact_count):
                start = index * query_chunk
                end = min(start + query_chunk, count)
                # Compute just the owned rectangle. Earlier cached rows
                # and a possible full short tail own the excluded columns.
                delta, pair_valid = _spatial_edge_delta(
                    positions[:, start:end], positions[:, start:key_end],
                    key_mask[:, start:end], key_mask[:, start:key_end])
                del pair_valid
                distance = spatial_norm(delta, keepdim=True)
                del delta
                chunks[index] = (
                    _AttentionSuffixDistanceChunk(distance)
                    if start or key_end != count else _AttentionDistanceChunk(distance))
                del distance
            # The compact plan replaces the whole second-tier selection;
            # remaining holes will reuse the same reverse-edge sources.
            return _StaticAttentionPairs(
                positions, key_mask, query_chunk, tuple(chunks),
                _prepare_mirror_segments(chunks, count, query_chunk))
        for index, start in enumerate(range(0, count, query_chunk)):
            if chunks[index] is not None:
                continue
            length = min(query_chunk, count - start)
            bytes_needed = batch * length * count * 4
            if bytes_needed > remaining:
                continue
            # Store exactly one FP32 word per edge. Reuse available
            # reverse rows, including a full-cached short tail, and form
            # displacements only in the missing key intervals.
            end = start + length
            mirror = _preparation_mirror(chunks, count, query_chunk, start, end)
            chunks[index] = _AttentionDistanceChunk(
                _prepare_dense_distance(positions, key_mask, start, end, mirror))
            remaining -= bytes_needed
    if not any(chunk is not None for chunk in chunks):
        return None
    return _StaticAttentionPairs(positions, key_mask, query_chunk, tuple(chunks),
                                 _prepare_mirror_segments(chunks, count, query_chunk))


def _attention_sdpa(q, k, v, *, attn_mask, dropout_p):
    """Native SDPA with a differentiable backend for a real forward dual.

    Fused SDPA kernels need not implement forward AD (CPU Flash in
    PyTorch 2.10, for example). Select the public math backend only for
    this invocation when a Q/K/V or additive mask carries a tangent.
    In particular, neither requires_grad nor an active dual level by
    itself is sufficient: a frozen/no_grad caller can still carry a
    direction, and ordinary training must retain its native backend.

    Let the same native call produce the primal and its tangent, with
    the same dropout realization and mask. Do not replay a fused call,
    detach an input, or change chunk boundaries. Math SDPA may use a
    different reduction order and dropout RNG mapping than fused SDPA;
    the non-dual path keeps the caller's original backend policy.
    """
    ad = torch.autograd.forward_ad
    inputs = (q, k, v, attn_mask)
    if any(t is not None and ad.unpack_dual(t).tangent is not None
           for t in inputs):
        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=False)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
        is_causal=False)


def _spatial_sdpa_mask(raw_bias, pair_valid, safe_keys, dtype):
    """Build one owned, head-major additive mask from the final FP32 affine.

    The MLP has already isolated every hidden affine, but deliberately
    leaves its final affine unmasked for this consumer. Allocate the final
    contiguous [B,H,Q,K] tensor directly in the native Q/K/V dtype.
    In particular, do not first mask a dense FP32 head-last result, then
    cast another head-last tensor, then clone into the SDPA layout.

    Even in FP32 or with one head, copy=True prevents modifying the Linear
    output (or a view returned by a module hook). The cast/layout copy and
    both masked_fill_ operations retain their ordinary autograd rules.
    First exclude unreal edges, including the dummy key, from the learned
    bias and its VJP; then impose -inf for every unsafe key. A dummy key
    thus has exactly zero bias, never -inf, for an entirely empty bank.
    Preserve unit key stride for the native SDPA backend.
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

    def project_kv(self, key_features, key_mask):
        # General attention and direct callers retain the self-contained API.
        return self._project_prepared_kv(
            prepare_attention_features(key_features, key_mask), key_mask)

    def _project_prepared_kv(self, features, key_mask):
        """Project a live pre-masked bank with this attention's own K/V."""
        # Keep native autocast and both independent learned projections.
        # Mask their outputs too: Linear can have a nonzero bias at padding.
        return (self._heads(zero_invalid(self.k(features), key_mask)),
                self._heads(zero_invalid(self.v(features), key_mask)))

    def _attend_chunk(self, q, k, v, qpos, kpos, active, key_mask, safe_keys,
                      prepared_pair: _AttentionPairChunk | _AttentionDistanceChunk
                      | _AttentionMirroredChunk | None = None):
        """One query block reads ALL keys; retain the original bias and SDPA."""
        if self.bias is None:
            attn_mask = safe_keys[:, None, None, :]
        else:
            with fp32(qpos):
                if isinstance(prepared_pair, _AttentionPairChunk):
                    pair = prepared_pair
                elif isinstance(prepared_pair, _AttentionDistanceChunk):
                    pair = _spatial_edge_features(
                        qpos, kpos, active, key_mask, distance=prepared_pair.distance)
                elif isinstance(prepared_pair, _AttentionMirroredChunk):
                    pair = _spatial_edge_features(
                        qpos, kpos, active, key_mask, mirror=prepared_pair)
                else:
                    # Cache eligibility and scratch-write eligibility are
                    # distinct. Even uncached/cross-bank rows can build
                    # directly if both coordinate inputs are static.
                    pair = _spatial_edge_features(
                        qpos, kpos, active, key_mask, static=True)
                # Mask ignored affine rows before hidden activations:
                # zero geometry alone cannot remove learned biases.
                # Each layer STILL runs its own learned spatial MLP.
                # Every builder masks the displacement before the norm,
                # and static distance sources have the identical real-edge
                # mask. Thus all four channels of ignored rows are already
                # zero, even for a dummy key. Do not allocate another full
                # descriptor merely to mask those same rows. Still mask
                # every hidden affine before activation and dropout. The
                # final affine is isolated by the immediate SDPA mask build
                # rather than through a separate dense FP32 masked result.
                spatial = self.bias(pair.features, valid=pair.valid,
                                    _input_masked=True, _defer_final_mask=True)
                attn_mask = _spatial_sdpa_mask(spatial, pair.valid, safe_keys, q.dtype)
        result = _attention_sdpa(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0)
        # Ignored queries must also be absent from the output Linear's
        # weight gradient, not just zeroed after its bias/dropout.
        result = result.transpose(1, 2).reshape(
            q.shape[0], q.shape[-2], self.heads*self.head_dim)
        return zero_invalid(result, active)

    def attend_projected(self, query_features, query_xyz, query_mask,
                         key_xyz, key_mask, kv, *, query_chunk: int,
                         checkpoint_chunks: bool = False,
                         key_layout: AttentionKeyLayout | None = None,
                         _prepared_query_features: torch.Tensor | None = None):
        """Read pre-projected K/V; no learned cache mutation or detach.

        For a sequence-fixed bank, reuse its prepared key layout. Ordinary
        attention builds that same layout locally. A prepared layout must
        belong to the immutable bank supplied to this call.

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
        active = query_mask if same_mask else query_mask & key_layout.has_key[:, None]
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
                        and not qpos.requires_grad):
                    pairs = candidate
        outputs = []
        replay = (checkpoint_allowed(checkpoint_chunks)
                  and q.shape[-2] > query_chunk)
        for start in range(0, q.shape[-2], query_chunk):
            end = min(start + query_chunk, q.shape[-2])
            args = (q[:, :, start:end], k, v,
                    qpos[:, start:end] if qpos is not None else None, kpos,
                    active[:, start:end], key_mask, safe_keys)
            if pairs is not None:
                prepared_pair = _prepared_static_chunk(pairs, start, end)
                if prepared_pair is not None:
                    # Explicit immutable input to checkpoint, including the
                    # existing rows for compact or vacant slots.
                    args += (prepared_pair,)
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
        if prepared_features is None:
            kv = self.project_kv(key_features, key_mask)
        else:
            kv = self._project_prepared_kv(prepared_features, key_mask)
        # Independent learned Q/K/V, output masks, spatial bias, and native
        # autocast are unchanged. Never store this input on the module.
        return self.attend_projected(query_features, query_xyz, query_mask,
                                     key_xyz, key_mask, kv, query_chunk=query_chunk,
                                     checkpoint_chunks=checkpoint_chunks,
                                     key_layout=key_layout,
                                     _prepared_query_features=prepared_features if same_input else None)
