"""Incremental autoregressive decoder, DESIGN §4, §8.3.

One token per invocation. Gradient-enabled decoding uses functional tensors.
Eval sequences initialized without gradients use append-only prefix storage;
only unused capacity may be written. No detach, overwrite of a logical
prefix, candidate acceptance or history length limit.
"""
from __future__ import annotations

from typing import NamedTuple
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ._activation_checkpoint import checkpoint_allowed
from .attention import (SpatialAttention, _attention_sdpa, prepare_attention_features,
                        prepare_attention_keys)
from ._precision import fp32
from .components import (GroupResidualGate, LayerScale, MLP, SwiGLU,
                         activation, feature_stack, four_corner_mean,
                         zero_invalid)
from .geometry import (Plate, history_geometry, parameterize_plate,
                       size_initial_bias, stable_spatial_norm)
from .numeric_contract import round_positive_fp32
from .memory import LayerMemoryKV, Memory, MemoryBanks


class _InferencePrefix:
    """Paired append-only buffers with sequence axis -2.

    K/V or center/normal views expose exactly the initialized prefix, never
    spare capacity. At a fork (including retry of an old state), allocate
    independent storage before appending. Growth copies only the live
    prefix. No learned state is stored on a module.
    """

    def __init__(self):
        self.buffers: tuple[torch.Tensor, torch.Tensor] | None = None
        self.used = 0

    def for_append(self, length: int) -> _InferencePrefix:
        # A retained older state may be decoded again with a different
        # ADD. Never overwrite an already published slot in its storage.
        if self.used != length or (
                self.buffers is not None and length == self.buffers[0].shape[-2]):
            return _InferencePrefix()
        return self

    def append(self, previous, current):
        """Append one row, after for_append has selected writable storage."""
        length = previous[0].shape[-2]
        if length and any(old.dtype != new.dtype for old, new in zip(previous, current)):
            raise ValueError("inference cache requires a consistent sequence precision")
        buffers = self.buffers
        if buffers is None:
            # No configured sequence maximum. Allocate at the actual
            # projection dtype/device, not the initial empty-bank dtype.
            capacity = max(4, 2 * length)
            buffers = tuple(new.new_empty((*new.shape[:-2], capacity, new.shape[-1]))
                            for new in current)
            if length:
                for buf, old in zip(buffers, previous):
                    buf[..., :length, :].copy_(old)
        for buf, new in zip(buffers, current):
            buf[..., length:length+1, :].copy_(new)
        # Publish only after both writes. If a later layer/step fails,
        # earlier logical prefixes remain valid; retry forks as needed.
        self.buffers = buffers
        self.used = length + 1
        return tuple(buf[..., :self.used, :] for buf in buffers)


class LayerState(NamedTuple):
    """One layer's logical K/V prefix and each causal unit's input suffix."""
    key: torch.Tensor
    value: torch.Tensor
    pre_conv: tuple[torch.Tensor, ...]
    post_conv: tuple[torch.Tensor, ...]
    prefix: _InferencePrefix | None = None


class DecodeState(NamedTuple):
    """Sequence state: BOS counts in K/V, never in geometry.

    The tensors are read-only to callers. Inference storage is private to
    the sequence; the state can be branched without changing old values.
    """
    layers: tuple[LayerState, ...]
    centers: torch.Tensor  # [B,t,3], excluding BOS
    normals: torch.Tensor  # [B,t,3], excluding BOS
    next_index: int
    memory: Memory
    geometry_prefix: _InferencePrefix | None = None
    inference_mode: bool = False


class DecodeOutput(NamedTuple):
    geometry_raw: torch.Tensor  # [B,12], FP32
    plate: Plate
    eos_logits: torch.Tensor    # [B], FP32


class EncodedHistory(NamedTuple):
    """One accepted plate's live feature token and actual column normal."""
    token: torch.Tensor   # [B,D], ordinary feature precision
    normal: torch.Tensor  # [B,3], FP32, never canonicalized


class HistoryEncoder(nn.Module):
    def __init__(self, dim, cfg):
        super().__init__()
        widths = cfg["corner_hidden_dims"]
        self.corners = feature_stack(3, widths, act=cfg["activation"])
        corner_dim = widths[-1] if widths else 3
        self.history = MLP(12 + 2 * corner_dim, cfg["hidden_dims"], dim,
                           act=cfg["activation"], dropout=cfg["dropout"])

    def _encode_fields(self, center, rotation, extent, thickness):
        # FP32 invariant geometry, corner encoding and mean/max pooling.
        # Only the pooled ordinary history MLP uses feature autocast/dropout.
        with fp32(center):
            fixed, corners, normal = history_geometry(center, rotation, extent, thickness)
            encoded = self.corners(corners)
            pooled = torch.cat((fixed, four_corner_mean(encoded),
                                encoded.amax(dim=-2)), dim=-1)
        return self.history(pooled), normal

    def forward(self, plate: Plate, *, use_checkpoint=False) -> EncodedHistory:
        fields = plate.tensors()
        # The previously accepted plate is still live geometry. Explicit
        # tensor inputs avoid hiding it inside a changing decode state or
        # requiring a reference plate to reconstruct the token.
        # Frozen modules can still need input gradients.
        if (checkpoint_allowed(use_checkpoint)
                and (any(x.requires_grad for x in fields)
                     or any(p.requires_grad for p in self.parameters()))):
            token, normal = checkpoint(self._encode_fields, *fields,
                                       use_reentrant=False, preserve_rng_state=True)
        else:
            token, normal = self._encode_fields(*fields)
        return EncodedHistory(token, normal)


def sinusoidal_position(index: int, dim: int, like: torch.Tensor):
    """Compute only the current position, including odd final sine channel."""
    with fp32(like):
        j = torch.arange(0, dim, 2, device=like.device, dtype=torch.float32)
        phase = index * torch.exp(j * (-math.log(10000.0) / dim))
        pe = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten()[:dim]
    return pe.to(like.dtype)


def history_relations(centers: torch.Tensor, normals: torch.Tensor):
    """FP32 [B,t,7] of latest plate i relative to each j, including itself.

    BOS is not a geometric plate; its bias is inserted by each layer.
    The displacement and all three dot products use the stored FP32
    geometry directly. Stable Euclidean distance and the absolute
    projections keep live gradients through the entire prefix.
    """
    with fp32(centers):
        c, n = centers.float(), normals.float()
        ni = n[:, -1:, :]
        delta = c - c[:, -1:, :]
        distance = stable_spatial_norm(delta, keepdim=True)
        alignment = (ni * n).sum(dim=-1, keepdim=True).abs()
        from_current = (ni * delta).sum(dim=-1, keepdim=True).abs()
        # |n_j dot (c_i - c_j)| = |n_j dot delta|. Avoid materializing
        # the negated prefix; the absolute projection has the same VJP.
        from_history = (n * delta).sum(dim=-1, keepdim=True).abs()
        return torch.cat((delta, distance, alignment, from_current, from_history), dim=-1)


class CausalConvUnit(nn.Module):
    """Cache the *input* to this convolution, not its output."""
    def __init__(self, dim, cfg):
        super().__init__()
        groups = dim if cfg["groups"] == "depthwise" else cfg["groups"]
        self.context = cfg["dilation"] * (cfg["kernel_size"] - 1)
        self.conv = nn.Conv1d(dim, dim, cfg["kernel_size"], dilation=cfg["dilation"],
                              groups=groups, padding=0, stride=1)
        self.activation = activation(cfg["activation"])
        self.pointwise = MLP(dim, cfg["pointwise_hidden_dims"], dim,
                             act=cfg["activation"])
        self.dropout = nn.Dropout(cfg["dropout"])

    def empty(self, batch, like):
        # Layout [B,C,context]; actual initial zero padding is applied
        # in the first step at the dtype of that step's input.
        return like.new_empty(batch, self.conv.in_channels, 0)

    def forward(self, x, cache):
        current = x.transpose(1, 2)
        if self.context:
            # BOS is the only step with an empty left context. Pad at
            # the actual feature dtype; later steps append the live input.
            inputs = (torch.cat((cache, current), dim=-1) if cache.shape[-1]
                      else F.pad(current, (self.context, 0)))
            # Own just the fixed input suffix, with its full autograd
            # edge. Never cache the convolution output or detach the past.
            new_cache = inputs[..., -self.context:].clone()
        else:
            inputs = current
            # Width-one convolution has no history dependence. An empty
            # slice would nevertheless retain the current input storage and
            # autograd edge; allocate a genuinely empty cache instead.
            new_cache = current.new_empty((*current.shape[:-1], 0))
        y = self.activation(self.conv(inputs).transpose(1, 2))
        return self.dropout(self.pointwise(y)), new_cache


class ChannelGate(nn.Module):
    """Per-token 2 sigmoid channel gate; no pooling across history."""
    def __init__(self, dim, cfg):
        super().__init__()
        self.enabled = cfg["enabled"]
        if self.enabled:
            widths = cfg["hidden_dims"]
            if widths is None:
                widths = [max(1, dim // cfg["reduction"])] * (cfg["layers"] - 1)
            self.mlp = MLP(dim, widths, dim)
            nn.init.normal_(self.mlp.last.weight, std=0.001)
            nn.init.zeros_(self.mlp.last.bias)

    def forward(self, x):
        if not self.enabled:
            return x
        logits = self.mlp(x)
        with fp32(x):
            return (x.float() * (2 * torch.sigmoid(logits.float()))).to(x.dtype)


class HistoryAttention(nn.Module):
    """Independent Q/K/V, per-layer relation bias, single-query full prefix."""
    def __init__(self, dim, cfg):
        super().__init__()
        self.heads = cfg["heads"]
        self.head_dim = cfg["head_dim"] or dim // self.heads
        inner = self.heads * self.head_dim
        self.q = nn.Linear(dim, inner, bias=cfg["qkv_bias"])
        self.k = nn.Linear(dim, inner, bias=cfg["qkv_bias"])
        self.v = nn.Linear(dim, inner, bias=cfg["qkv_bias"])
        self.out = nn.Linear(inner, dim)
        self.dropout = cfg["attention_dropout"]
        self.relation = None
        if cfg["relation_bias"]["enabled"]:
            self.relation = MLP(7, cfg["relation_bias"]["hidden_dims"], self.heads)
            self.bos_bias = nn.Parameter(torch.zeros(self.heads))

    def heads_view(self, x):
        return x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def relation_mask(self, relations, batch, dtype):
        if self.relation is None:
            return None
        # A BOS query exists only at position 0; all subsequent queries
        # have one BOS key followed by real plate keys including themselves.
        with fp32(self.bos_bias):
            bos = self.bos_bias.float().view(1, self.heads, 1, 1).expand(batch, -1, 1, 1)
            if relations is None:
                return bos.to(dtype)
            bias = self.relation(relations.float()).transpose(1, 2).unsqueeze(2)
            return torch.cat((bos, bias), dim=-1).to(dtype)

    def forward(self, x, old_k, old_v, relations, *, prefix=None):
        # A single query reads exactly [BOS, P1, ..., current]. Never use
        # a triangular SDPA mask here: its single row would hide the past.
        # An enabled relation bias must describe every non-BOS key, not
        # broadcast a BOS-only (or incomplete) mask over a longer prefix.
        past = old_k.shape[-2]
        if x.shape[1] != 1:
            raise ValueError("incremental history attention requires one token")
        if self.relation is not None and (
                (past == 0 and relations is not None)
                or (past > 0 and (relations is None or
                                  relations.shape != (x.shape[0], past, 7)))):
            raise ValueError("history relations must cover the entire non-BOS prefix")
        q = self.heads_view(self.q(x))
        k = self.heads_view(self.k(x))
        v = self.heads_view(self.v(x))
        # The empty initial caches carry no precision assumptions. In an
        # actual sequence every later K/V shares the caller's autocast dtype.
        if prefix is not None:
            k, v = prefix.append((old_k, old_v), (k, v))
        elif past:
            k = torch.cat((old_k, k), dim=-2)
            v = torch.cat((old_v, v), dim=-2)
        bias = self.relation_mask(relations, x.shape[0], q.dtype)
        y = _attention_sdpa(q, k, v, attn_mask=bias,
                            dropout_p=self.dropout, training=self.training)
        y = y.transpose(1, 2).reshape(x.shape[0], 1, self.heads * self.head_dim)
        return self.out(y), k, v


class MemoryRead(nn.Module):
    """One cross-attention branch; each layer owns independent projections."""
    def __init__(self, dim, key_dim, cfg):
        super().__init__()
        cross = cfg["cross_attention"]
        self.attention = SpatialAttention(dim, key_dim, cfg["heads"], {
            "head_dim": cfg["head_dim"], "qkv_bias": cfg["qkv_bias"],
            "spatial_bias": cross["spatial_bias"],
            "bias_hidden_dims": cross["bias_hidden_dims"],
            "dropout": cfg["attention_dropout"], "projection_dropout": 0.0,
        })
        self.reference = (MLP(dim, cross["reference_hidden_dims"], 3)
                          if cross["spatial_bias"] else None)

    def project(self, bank, *, use_checkpoint=False, prepared_features=None):
        # The sequence owner shares only the sanitized input. The
        # layer/branch owns both projections and their live output K/V.
        return self.attention.project_kv(
            bank.features, bank.mask, prepared_features=prepared_features,
            use_checkpoint=use_checkpoint)

    def forward(self, x, bank, kv, query_mask, query_chunk, key_layout=None, *, active=None):
        if key_layout is None:
            key_layout = prepare_attention_keys(
                bank.xyz, bank.mask, spatial_bias=self.reference is not None)
        # Both the learned reference and the projected read consume the
        # exact same active queries, also when spatial bias is disabled.
        if active is None:
            active = query_mask & key_layout.has_key[:, None]
        pos = None
        if self.reference is not None:
            # The query-reference MLP is a feature projection; the spatial
            # position and all relative geometry/bias are FP32.
            # Empty memory and padding queries have no read/reference
            # contribution. A late position mask cannot protect hidden MLP
            # activations or Linear weight gradients from ignored values.
            pos = self.reference(x, valid=active).float()
        return self.attention.attend_projected(x, pos, query_mask,
            bank.xyz, bank.mask, kv, query_chunk=query_chunk, key_layout=key_layout,
            _active_query_mask=active)


class DecoderBlock(nn.Module):
    def __init__(self, cfg, structure_dim, observation_dim):
        super().__init__()
        dim = cfg["dim"]
        scale = cfg["layer_scale_init"]
        conv = cfg["causal_conv"]
        self.pre_conv = nn.ModuleList(CausalConvUnit(dim, conv) for _ in range(conv["pre_layers"]))
        self.post_conv = nn.ModuleList(CausalConvUnit(dim, conv) for _ in range(conv["post_layers"]))
        if self.pre_conv:
            self.pre_norm = nn.LayerNorm(dim)
            self.channel_gate = ChannelGate(dim, cfg["channel_gate"])
            self.pre_scale = LayerScale(dim, scale)
        self.self_norm = nn.LayerNorm(dim)
        self.self_attention = HistoryAttention(dim, cfg)
        self.self_gate = GroupResidualGate(dim, cfg["self_attention_gate"])
        self.self_scale = LayerScale(dim, scale)

        self.structure_norm = nn.LayerNorm(dim)
        self.structure_read = MemoryRead(dim, structure_dim, cfg)
        self.structure_scale = LayerScale(dim, scale)
        self.observation_norm = nn.LayerNorm(dim)
        self.observation_read = MemoryRead(dim, observation_dim, cfg)
        self.memory_gate = GroupResidualGate(dim, cfg["memory_gate"])
        self.observation_scale = LayerScale(dim, scale)

        if self.post_conv:
            self.post_norm = nn.LayerNorm(dim)
            self.post_scale = LayerScale(dim, scale)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, cfg["ffn"])
        self.ffn_scale = LayerScale(dim, scale)
        self.dropout = nn.Dropout(cfg["dropout"])

    def project_memory(self, banks, *, use_checkpoint=False,
                       structure_features=None, observation_features=None):
        return LayerMemoryKV(
            self.structure_read.project(banks.structure, use_checkpoint=use_checkpoint,
                                        prepared_features=structure_features),
            self.observation_read.project(banks.observation, use_checkpoint=use_checkpoint,
                                          prepared_features=observation_features))

    def initial_state(self, kv, *, buffered=False):
        k, v = kv.structure
        b = k.shape[0]
        shape = (b, self.self_attention.heads, 0, self.self_attention.head_dim)
        return LayerState(k.new_empty(shape), v.new_empty(shape),
                          tuple(unit.empty(b, k) for unit in self.pre_conv),
                          tuple(unit.empty(b, k) for unit in self.post_conv),
                          _InferencePrefix() if buffered else None)

    @staticmethod
    def _conv_stack(x, modules, caches):
        updated = []
        for module, cache in zip(modules, caches):
            x, new = module(x, cache)
            updated.append(new)
        return x, tuple(updated)

    def _residual(self, x, update, scale):
        return x + scale(self.dropout(update))

    def forward(self, x, old, relations, structure, observation, kv, query_mask, query_chunk,
                structure_keys=None, observation_keys=None, read_masks=None):
        # Direct block callers may omit layouts/masks. A Decoder step
        # prepares both once and shares them across all layer replays.
        if structure_keys is None:
            structure_keys = prepare_attention_keys(
                structure.xyz, structure.mask,
                spatial_bias=self.structure_read.reference is not None)
        if observation_keys is None:
            observation_keys = prepare_attention_keys(
                observation.xyz, observation.mask,
                spatial_bias=self.observation_read.reference is not None)
        if read_masks is None:
            read_masks = (query_mask & structure_keys.has_key[:, None],
                          query_mask & observation_keys.has_key[:, None])
        structure_active, observation_active = read_masks

        pre = old.pre_conv
        if self.pre_conv:
            y, pre = self._conv_stack(self.pre_norm(x), self.pre_conv, pre)
            x = self._residual(x, self.channel_gate(y), self.pre_scale)

        normalized = self.self_norm(x)
        prefix = old.prefix
        if prefix is not None:
            prefix = prefix.for_append(old.key.shape[-2])
        y, k, v = self.self_attention(normalized, old.key, old.value, relations,
                                      prefix=prefix)
        x = self._residual(x, self.self_gate(normalized, y), self.self_scale)

        # A read with no valid keys contributes exactly zero. Isolate its
        # pre-norm input and gate computation without changing the real
        # decoder token, self-history, fixed K/V or subsequent residuals.
        # Mask before LayerNorm for its input/parameter gradients. The
        # reference MLP, attention Q and memory gate already mask their
        # own affine inputs; no second mask on the normalized token.
        normalized = self.structure_norm(zero_invalid(x, structure_active))
        y = self.structure_read(normalized, structure, kv.structure,
                                query_mask, query_chunk, structure_keys,
                                active=structure_active)
        x = self._residual(x, y, self.structure_scale)
        normalized = self.observation_norm(zero_invalid(x, observation_active))
        y = self.observation_read(normalized, observation, kv.observation,
                                  query_mask, query_chunk, observation_keys,
                                  active=observation_active)
        x = self._residual(x, self.memory_gate(normalized, y, valid=observation_active),
                           self.observation_scale)

        post = old.post_conv
        if self.post_conv:
            y, post = self._conv_stack(self.post_norm(x), self.post_conv, post)
            x = self._residual(x, y, self.post_scale)

        x = self._residual(x, self.ffn(self.ffn_norm(x)), self.ffn_scale)
        return x, LayerState(k, v, pre, post, prefix)


class Decoder(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        cfg = model_cfg["decoder"]
        self.dim = cfg["dim"]
        self.history_encoder = HistoryEncoder(self.dim, cfg["history_encoder"])
        self.bos = nn.Parameter(torch.empty(self.dim))
        nn.init.normal_(self.bos, std=0.02)
        self.relation_enabled = cfg["relation_bias"]["enabled"]
        self.spatial_bias = cfg["cross_attention"]["spatial_bias"]
        self._structure_dim = model_cfg["structure_encoder"]["dim"]
        self._observation_dim = model_cfg["memory"]["dim"]
        self.layers = nn.ModuleList(DecoderBlock(cfg, self._structure_dim,
                                                self._observation_dim)
                                    for _ in range(cfg["layers"]))
        # All layers use this configured cache layout, although their
        # parameters and live cache tensors are independent. Resolve fixed
        # metadata once rather than inspecting every conv module every step.
        self._heads = cfg["heads"]
        self._head_dim = cfg["head_dim"] or self.dim // self._heads
        conv = cfg["causal_conv"]
        self._conv_context = conv["dilation"] * (conv["kernel_size"] - 1)
        self._pre_layers = conv["pre_layers"]
        self._post_layers = conv["post_layers"]

    def prepare_memory(self, banks: MemoryBanks, *, use_checkpoint=False,
                       observation_keys=None, observation_features=None) -> Memory:
        """Prepare fixed reads; accept live inputs from the owning encoding only."""
        # Check aligned bank metadata once, before K/V projection. The two
        # capacities/widths are independent, but object rows and devices
        # must agree. An all-false mask is legal; it is not an absent bank.
        for name, bank, width in (
                ("observation", banks.observation, self._observation_dim),
                ("structure", banks.structure, self._structure_dim)):
            f, xyz, mask = bank
            if (f.ndim != 3 or f.shape[0] == 0 or f.shape[1] == 0
                    or f.shape[2] != width
                    or f.dtype not in (torch.float32, torch.bfloat16)
                    or xyz.shape != (*f.shape[:2], 3) or xyz.dtype != torch.float32
                    or mask.shape != f.shape[:2] or mask.dtype != torch.bool
                    or any(t.device != self.bos.device for t in (f, xyz, mask))):
                raise ValueError(f"invalid {name} memory bank metadata for Decoder")
        if banks.observation.features.shape[0] != banks.structure.features.shape[0]:
            raise ValueError("observation and structure memory must describe the same objects")
        # Bank positions/masks do not vary by layer or decode step.
        # Prepare once, before any per-step checkpoint frame, with live
        # gradients to continuous structure coordinates. Only the mask and
        # sanitized positions are shared, never learned K/V or query bias.
        if observation_keys is None:
            observation_keys = prepare_attention_keys(
                banks.observation.xyz, banks.observation.mask, spatial_bias=self.spatial_bias)
        structure_keys = prepare_attention_keys(
            banks.structure.xyz, banks.structure.mask, spatial_bias=self.spatial_bias)
        # Input sanitization is also independent of layer weights. For
        # two or more layers build each feature tensor once, with its live
        # mask VJP, and pass the same tensor to every K/V projection.
        # Do not add it to Memory (the original banks remain its public
        # fields). Autograd may retain these two tensors for projection
        # backward/checkpoint replay; inference releases them after encode.
        # A single layer uses an externally shared Observation input if
        # present; otherwise it keeps the standalone projection policy.
        structure_features = None
        if len(self.layers) > 1:
            if observation_features is None:
                observation_features = prepare_attention_features(
                    banks.observation.features, banks.observation.mask)
            structure_features = prepare_attention_features(
                banks.structure.features, banks.structure.mask)
        return Memory(banks.observation, banks.structure,
                      tuple(layer.project_memory(
                          banks, use_checkpoint=use_checkpoint,
                          structure_features=structure_features,
                          observation_features=observation_features)
                            for layer in self.layers),
                      observation_keys, structure_keys)

    def init_decode_state(self, memory: Memory) -> DecodeState:
        if len(memory.layer_kv) != len(self.layers):
            raise ValueError("memory does not match Decoder layer count")
        b = memory.observation.features.shape[0]
        empty = memory.observation.xyz.new_empty((b, 0, 3), dtype=torch.float32)
        # Root training can freeze a Decoder in eval mode: grad mode,
        # not the module flag alone, decides whether buffering is safe.
        buffered = not self.training and not torch.is_grad_enabled()
        return DecodeState(tuple(layer.initial_state(kv, buffered=buffered)
                                 for layer, kv in zip(self.layers, memory.layer_kv)),
                           empty, empty.clone(), 0, memory,
                           _InferencePrefix() if buffered else None,
                           torch.is_inference_mode_enabled() if buffered else False)

    def _validate_step(self, memory, state, prev_plate):
        """Check caller-supplied metadata once, outside layer/checkpoint execution.

        No data scans, synchronizations or per-unit module traversal.
        Guard the sequence prefix and fixed layout so zip cannot silently
        drop a layer/unit or consume a cache from the wrong position.
        """
        if state.memory is not memory:
            raise ValueError("decode state belongs to a different encoded memory")
        buffered = state.geometry_prefix is not None
        if buffered and (torch.is_grad_enabled() or self.training
                         or torch.is_inference_mode_enabled() != state.inference_mode):
            raise ValueError("buffered inference state requires the same no-gradient eval context")
        index = state.next_index
        b = memory.observation.features.shape[0]
        device = memory.observation.features.device
        if (type(index) is not int or index < 0 or len(state.layers) != len(self.layers)
                or len(memory.layer_kv) != len(self.layers)
                or state.centers.shape != (b, max(index-1, 0), 3)
                or state.normals.shape != state.centers.shape
                or any(t.dtype != torch.float32 or t.device != device
                       for t in (state.centers, state.normals))):
            raise ValueError("invalid incremental Decoder state")
        if (prev_plate is None) != (index == 0):
            raise ValueError("BOS requires prev_plate=None; subsequent positions require the last ADD")
        if prev_plate is not None:
            prev_plate.validate_shapes(count=b, device=device)
        kv_shape = (b, self._heads, index, self._head_dim)
        conv_shape = (b, self.dim, self._conv_context if index else 0)
        for old in state.layers:
            if ((old.prefix is not None) != buffered
                    or old.key.shape != kv_shape or old.value.shape != kv_shape
                    or old.key.device != device or old.value.device != device
                    or old.key.dtype != old.value.dtype):
                raise ValueError("historical K/V cache metadata does not match position")
            if (len(old.pre_conv) != self._pre_layers
                    or len(old.post_conv) != self._post_layers):
                raise ValueError("causal convolution cache count does not match Decoder")
            if any(cache.shape != conv_shape or cache.device != device
                   for cache in (*old.pre_conv, *old.post_conv)):
                raise ValueError("causal convolution cache metadata does not match position")
        return index, b

    def forward(self, memory: Memory, state: DecodeState, prev_plate: Plate | None,
                *, query_chunk: int, use_checkpoint=False):
        index, b = self._validate_step(memory, state, prev_plate)
        use_checkpoint = checkpoint_allowed(use_checkpoint)
        centers, normals = state.centers, state.normals
        geometry_prefix = state.geometry_prefix
        relations = None
        if prev_plate is None:
            token = self.bos[None].expand(b, -1)
        else:
            # Only the actual last ADD enters this branch. The normal
            # returned by the history encoder is the same live view used
            # for n n^T in the invariant token, not a reconstructed plate
            # or a separately extracted/canonicalized orientation.
            token, normal = self.history_encoder(prev_plate, use_checkpoint=use_checkpoint)
            with fp32(centers):
                if geometry_prefix is not None:
                    geometry_prefix = geometry_prefix.for_append(centers.shape[1])
                    centers, normals = geometry_prefix.append(
                        (centers, normals), (prev_plate.center[:, None, :], normal[:, None, :]))
                else:
                    centers = torch.cat((centers, prev_plate.center[:, None, :]), dim=1)
                    normals = torch.cat((normals, normal[:, None, :]), dim=1)
                if self.relation_enabled:
                    # This shared FP32 geometry is built once per forward
                    # step, outside the independent learned layer reads.
                    # With decoder checkpointing, rematerialize its
                    # internal dot/norm/abs state on backward as well.
                    # Keep the original live prefixes and relation output;
                    # neither history nor the shared gradient is detached.
                    if use_checkpoint and (centers.requires_grad or normals.requires_grad):
                        relations = checkpoint(
                            history_relations, centers, normals,
                            use_reentrant=False, preserve_rng_state=True)
                    else:
                        relations = history_relations(centers, normals)
        x = (token + sinusoidal_position(index, self.dim, token)).unsqueeze(1)
        query_mask = torch.ones((b, 1), dtype=torch.bool, device=x.device)
        structure_keys, observation_keys = memory.structure_keys, memory.observation_keys
        # Normally these layouts were prepared at encode. Legacy/direct
        # Memory construction may omit them; prepare once outside replay.
        if structure_keys is None:
            structure_keys = prepare_attention_keys(
                memory.structure.xyz, memory.structure.mask, spatial_bias=self.spatial_bias)
        if observation_keys is None:
            observation_keys = prepare_attention_keys(
                memory.observation.xyz, memory.observation.mask, spatial_bias=self.spatial_bias)
        # The current token is valid for every sample. A branch is active
        # exactly when its fixed memory has a key; share these mask views.
        read_masks = (structure_keys.has_key[:, None], observation_keys.has_key[:, None])
        updated = []
        for layer, old, kv in zip(self.layers, state.layers, memory.layer_kv):
            args = (x, old, relations, memory.structure, memory.observation,
                    kv, query_mask, query_chunk, structure_keys,
                    observation_keys, read_masks)
            if use_checkpoint:
                x, new = checkpoint(layer, *args, use_reentrant=False, preserve_rng_state=True)
            else:
                x, new = layer(*args)
            updated.append(new)
        return x[:, 0], DecodeState(tuple(updated), centers, normals, index+1,
                                    memory, geometry_prefix, state.inference_mode)


class PredictionHeads(nn.Module):
    """Five independent heads. Database h0 is needed only for fresh training."""

    _HEAD_OUTPUTS = (("center", 3), ("rotation", 6), ("extent", 2),
                     ("thickness", 1), ("eos", 1))

    def __init__(self, dim, cfg):
        super().__init__()
        self.extent_init = tuple(cfg["extent"]["init_normalized"])
        self.thickness_init = cfg["thickness"]["init_normalized"]
        self.eos_bias = cfg["eos"]["bias_init"]
        widths = cfg["shared_hidden_dims"]
        self.shared = feature_stack(dim, widths, act=cfg["activation"], dropout=cfg["dropout"])
        width = widths[-1] if widths else dim
        for name, output_dim in self._HEAD_OUTPUTS:
            # Shared/hidden features use autocast; each prediction's final
            # affine (including EOS) explicitly stays in FP32.
            setattr(self, name, MLP(width, cfg[name]["hidden_dims"], output_dim,
                                   act=cfg["activation"], dropout=cfg["dropout"],
                                   final_fp32=True))

    @torch.no_grad()
    def initialize_for_training(self, h0: float):
        h0 = round_positive_fp32(h0, "h0")
        thick = h0 if self.thickness_init is None else self.thickness_init
        # Prepare all three inverse-Softplus biases before mutating any head.
        # Explicit initial values follow the same positive FP32 contract.
        sizes = self.extent.last.bias.new_tensor((*self.extent_init, thick),
                                                dtype=torch.float32)
        extent_bias, thickness_bias = size_initial_bias(sizes).split((2, 1))
        for name, _ in self._HEAD_OUTPUTS:
            nn.init.normal_(getattr(self, name).last.weight, std=0.001)
        nn.init.zeros_(self.center.last.bias)
        self.rotation.last.bias.copy_(self.rotation.last.bias.new_tensor([1,0,0,0,1,0]))
        self.extent.last.bias.copy_(extent_bias)
        self.thickness.last.bias.copy_(thickness_bias)
        nn.init.constant_(self.eos.last.bias, self.eos_bias)

    def _predict_raw(self, x):
        x = self.shared(x)
        # This order is the geometry parameterization contract, not the
        # order of accepted actions. EOS is never a geometry channel.
        raw = torch.cat((self.center(x), self.rotation(x),
                         self.extent(x), self.thickness(x)), dim=-1)
        return raw, self.eos(x).squeeze(-1)

    def _predict(self, x) -> DecodeOutput:
        raw, eos = self._predict_raw(x)
        return DecodeOutput(raw, parameterize_plate(raw), eos)

    def forward(self, x, *, use_checkpoint=False) -> DecodeOutput:
        # Rematerialize both learned head activations and the internal
        # geometry parameterization (including the FP64 rotation work).
        # Only the original raw/logit/Plate outputs cross the frame. Replay
        # uses the same RNG and is not a second autoregressive action.
        if (checkpoint_allowed(use_checkpoint)
                and (x.requires_grad or any(p.requires_grad for p in self.parameters()))):
            return checkpoint(self._predict, x, use_reentrant=False,
                              preserve_rng_state=True)
        return self._predict(x)
