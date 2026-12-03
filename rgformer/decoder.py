"""Incremental autoregressive decoder, DESIGN §4, §8.3.

One token per invocation. All caches are immutable containers of tensors;
no detach, in-place history writes, candidate acceptance or length limit.
"""
from __future__ import annotations

from typing import NamedTuple
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .attention import (SpatialAttention, prepare_attention_features,
                        prepare_attention_keys)
from .components import (GroupResidualGate, LayerScale, MLP, RangeSafeLayerNorm, SwiGLU,
                         activation, feature_stack, four_corner_mean, fp32,
                         learned_gate_sigmoid, zero_invalid)
from .geometry import (Plate, history_geometry, parameterize_plate, size_initial_bias,
                       spatial_dot3, spatial_norm)
from .numeric_contract import require_fp32_scalar
from .memory import LayerMemoryKV, Memory, MemoryBanks


class LayerState(NamedTuple):
    key: torch.Tensor
    value: torch.Tensor
    pre_conv: tuple[torch.Tensor, ...]
    post_conv: tuple[torch.Tensor, ...]


class DecodeState(NamedTuple):
    layers: tuple[LayerState, ...]
    centers: torch.Tensor  # [B,t,3], excluding BOS
    normals: torch.Tensor  # [B,t,3], excluding BOS
    next_index: int


class DecodeOutput(NamedTuple):
    geometry_raw: torch.Tensor  # [B,12], FP32
    plate: Plate
    eos_logits: torch.Tensor    # [B], FP32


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
        plate = Plate(center, rotation, extent, thickness)
        with fp32(center):
            fixed, corners = history_geometry(plate)
            encoded = self.corners(corners.float())
            pooled = torch.cat((fixed, four_corner_mean(encoded),
                                encoded.amax(dim=-2)), dim=-1)
        return self.history(pooled)

    def forward(self, plate: Plate, *, use_checkpoint=False):
        fields = (plate.center, plate.rotation, plate.extent, plate.thickness)
        # The previously accepted plate is still live geometry. Explicit
        # tensor inputs avoid hiding it inside a changing decode state or
        # requiring a reference plate to reconstruct the token.
        # Frozen modules can still need input gradients.
        if (use_checkpoint and torch.is_grad_enabled()
                and (any(x.requires_grad for x in fields)
                     or any(p.requires_grad for p in self.parameters()))):
            return checkpoint(self._encode_fields, *fields,
                              use_reentrant=False, preserve_rng_state=True)
        return self._encode_fields(*fields)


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
    """
    with fp32(centers):
        c, n = centers.float(), normals.float()
        ni = n[:, -1:, :]
        delta = c - c[:, -1:, :]
        # FastTwoSum on magnitude-ordered operands recovers the low word
        # of the stored-center subtraction. Keep the live displacement for
        # the original vector/norm features and for the projection VJP.
        # Only the signed normal projections consume this rounding metadata.
        with torch.no_grad():
            primal_c, primal_delta = c.detach(), delta.detach()
            opposite = -primal_c[:, -1:, :]
            use_c = primal_c.abs() >= opposite.abs()
            large = torch.where(use_c, primal_c, opposite)
            small = torch.where(use_c, opposite, primal_c)
            delta_tail = small - (primal_delta - large)
        # Compute the three signed projections together, then apply abs
        # to their actual FP32 values. In particular, near-coplanar and
        # near-orthogonal histories must not acquire false zero gradients
        # from separately rounded products. The order is unchanged.
        latest = ni.expand_as(n)
        left = torch.stack((latest, latest, n), dim=-2)
        right = torch.stack((n, delta, -delta), dim=-2)
        right_tail = torch.stack((torch.zeros_like(delta_tail), delta_tail,
                                  -delta_tail), dim=-2)
        projections = spatial_dot3(left, right, right_tail=right_tail).abs()
        return torch.cat((delta, spatial_norm(delta, keepdim=True),
                          projections), dim=-1)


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
            if cache.shape[-1] == 0:
                cache = current.new_zeros(current.shape[0], current.shape[1], self.context)
            inputs = torch.cat((cache, current), dim=-1)
            # Clone the short suffix to avoid keeping a view of excess storage.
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
            return (x.float() * (2 * learned_gate_sigmoid(logits.float()))).to(x.dtype)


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
        bos = self.bos_bias.float()[None, :, None, None].expand(batch, -1, 1, 1)
        if relations is None:
            return bos.to(dtype)
        with fp32(relations):
            bias = self.relation(relations.float()).transpose(1, 2).unsqueeze(2)
            return torch.cat((bos, bias), dim=-1).to(dtype)

    def forward(self, x, old_k, old_v, relations):
        q = self.heads_view(self.q(x))
        k = self.heads_view(self.k(x))
        v = self.heads_view(self.v(x))
        # The empty initial caches carry no precision assumptions. In an
        # actual sequence every later K/V shares the caller's autocast dtype.
        if old_k.shape[-2]:
            k = torch.cat((old_k, k), dim=-2)
            v = torch.cat((old_v, v), dim=-2)
        bias = self.relation_mask(relations, x.shape[0], q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                dropout_p=self.dropout if self.training else 0.0, is_causal=False)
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
        # Fixed K/V are produced once in the sequence forward and shared
        # by every decode step. In a multilayer Decoder the same live
        # sanitized input is passed explicitly to each independent frame.
        # Replay only learned projections and their output masks, not the
        # common input mask. Direct callers keep the self-contained path.
        attention = self.attention
        if prepared_features is None:
            project, features = attention.project_kv, bank.features
        else:
            project, features = attention._project_prepared_kv, prepared_features
        if (use_checkpoint and torch.is_grad_enabled()
                and (features.requires_grad or any(
                    p.requires_grad for projection in (attention.k, attention.v)
                    for p in projection.parameters()))):
            return checkpoint(project, features, bank.mask,
                              use_reentrant=False, preserve_rng_state=True)
        return project(features, bank.mask)

    def forward(self, x, bank, kv, query_mask, query_chunk, key_layout=None):
        if key_layout is None:
            key_layout = prepare_attention_keys(
                bank.xyz, bank.mask, spatial_bias=self.reference is not None)
        pos = None
        if self.reference is not None:
            # The query-reference MLP is a feature projection; the spatial
            # position and all relative geometry/bias are FP32.
            # Empty memory and padding queries have no read/reference
            # contribution. A late position mask cannot protect hidden MLP
            # activations or Linear weight gradients from ignored values.
            active = query_mask & key_layout.has_key[:, None]
            pos = self.reference(x, valid=active).float()
        return self.attention.attend_projected(x, pos, query_mask,
            bank.xyz, bank.mask, kv, query_chunk=query_chunk, key_layout=key_layout)


class DecoderBlock(nn.Module):
    def __init__(self, cfg, structure_dim, observation_dim):
        super().__init__()
        dim = cfg["dim"]
        scale = cfg["layer_scale_init"]
        conv = cfg["causal_conv"]
        self.pre_conv = nn.ModuleList(CausalConvUnit(dim, conv) for _ in range(conv["pre_layers"]))
        self.post_conv = nn.ModuleList(CausalConvUnit(dim, conv) for _ in range(conv["post_layers"]))
        if self.pre_conv:
            self.pre_norm = RangeSafeLayerNorm(dim)
            self.channel_gate = ChannelGate(dim, cfg["channel_gate"])
            self.pre_scale = LayerScale(dim, scale)
        self.self_norm = RangeSafeLayerNorm(dim)
        self.self_attention = HistoryAttention(dim, cfg)
        self.self_gate = GroupResidualGate(dim, cfg["self_attention_gate"])
        self.self_scale = LayerScale(dim, scale)

        self.structure_norm = RangeSafeLayerNorm(dim)
        self.structure_read = MemoryRead(dim, structure_dim, cfg)
        self.structure_scale = LayerScale(dim, scale)
        self.observation_norm = RangeSafeLayerNorm(dim)
        self.observation_read = MemoryRead(dim, observation_dim, cfg)
        self.memory_gate = GroupResidualGate(dim, cfg["memory_gate"])
        self.observation_scale = LayerScale(dim, scale)

        if self.post_conv:
            self.post_norm = RangeSafeLayerNorm(dim)
            self.post_scale = LayerScale(dim, scale)
        self.ffn_norm = RangeSafeLayerNorm(dim)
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

    def initial_state(self, kv):
        k, v = kv.structure
        b = k.shape[0]
        shape = (b, self.self_attention.heads, 0, self.self_attention.head_dim)
        return LayerState(k.new_empty(shape), v.new_empty(shape),
                          tuple(unit.empty(b, k) for unit in self.pre_conv),
                          tuple(unit.empty(b, k) for unit in self.post_conv))

    def validate_state(self, state, batch, index, device):
        """Validate cache metadata before a token can advance the sequence.

        No tensor values are read and no CUDA synchronization is introduced.
        The initial state is empty; after BOS every convolution has its full
        fixed left context (including initial zeros).
        """
        shape = (batch, self.self_attention.heads, index, self.self_attention.head_dim)
        if any(t.shape != shape or t.device != device for t in (state.key, state.value)):
            raise ValueError("historical K/V cache shape or device does not match position")
        if state.key.dtype != state.value.dtype:
            raise ValueError("historical K/V cache dtypes differ")
        for modules, caches in ((self.pre_conv, state.pre_conv),
                                (self.post_conv, state.post_conv)):
            if len(modules) != len(caches):
                raise ValueError("causal convolution cache count does not match Decoder")
            for unit, cache in zip(modules, caches):
                expected = (batch, unit.conv.in_channels, unit.context if index else 0)
                if cache.shape != expected or cache.device != device:
                    raise ValueError("causal convolution cache shape or device does not match position")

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
                structure_keys=None, observation_keys=None):
        # Direct block callers may omit layouts. The actual sequence always
        # passes the prepared objects, including during checkpoint replay.
        if structure_keys is None:
            structure_keys = prepare_attention_keys(
                structure.xyz, structure.mask,
                spatial_bias=self.structure_read.reference is not None)
        if observation_keys is None:
            observation_keys = prepare_attention_keys(
                observation.xyz, observation.mask,
                spatial_bias=self.observation_read.reference is not None)
        pre = old.pre_conv
        if self.pre_conv:
            y, pre = self._conv_stack(self.pre_norm(x), self.pre_conv, pre)
            x = self._residual(x, self.channel_gate(y), self.pre_scale)

        normalized = self.self_norm(x)
        y, k, v = self.self_attention(normalized, old.key, old.value, relations)
        x = self._residual(x, self.self_gate(normalized, y), self.self_scale)

        # A read with no valid keys contributes exactly zero. Isolate its
        # pre-norm input and gate computation without changing the real
        # decoder token, self-history, fixed K/V or subsequent residuals.
        structure_active = query_mask & structure_keys.has_key[:, None]
        normalized = zero_invalid(
            self.structure_norm(zero_invalid(x, structure_active)), structure_active)
        y = self.structure_read(normalized, structure, kv.structure,
                                query_mask, query_chunk, structure_keys)
        x = self._residual(x, y, self.structure_scale)
        observation_active = query_mask & observation_keys.has_key[:, None]
        normalized = zero_invalid(
            self.observation_norm(zero_invalid(x, observation_active)), observation_active)
        y = self.observation_read(normalized, observation, kv.observation,
                                  query_mask, query_chunk, observation_keys)
        x = self._residual(x, self.memory_gate(normalized, y, valid=observation_active),
                           self.observation_scale)

        post = old.post_conv
        if self.post_conv:
            y, post = self._conv_stack(self.post_norm(x), self.post_conv, post)
            x = self._residual(x, y, self.post_scale)

        x = self._residual(x, self.ffn(self.ffn_norm(x)), self.ffn_scale)
        return x, LayerState(k, v, pre, post)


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
        self.layers = nn.ModuleList(DecoderBlock(cfg, model_cfg["structure_encoder"]["dim"],
                                                model_cfg["memory"]["dim"])
                                    for _ in range(cfg["layers"]))

    def prepare_memory(self, banks: MemoryBanks, *, use_checkpoint=False,
                       observation_keys=None, observation_features=None) -> Memory:
        """Prepare fixed reads; accept live inputs from the owning encoding only."""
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
        return DecodeState(tuple(layer.initial_state(kv)
                                 for layer, kv in zip(self.layers, memory.layer_kv)),
                           empty, empty.clone(), 0)

    def forward(self, memory: Memory, state: DecodeState, prev_plate: Plate | None,
                *, query_chunk: int, use_checkpoint=False):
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
        for layer, old in zip(self.layers, state.layers):
            layer.validate_state(old, b, index, device)
        if (prev_plate is None) != (index == 0):
            raise ValueError("BOS requires prev_plate=None; subsequent positions require the last ADD")
        centers, normals = state.centers, state.normals
        relations = None
        if prev_plate is None:
            token = self.bos[None].expand(b, -1)
        else:
            prev_plate.validate_shapes()
            if prev_plate.center.shape[0] != b or prev_plate.center.device != centers.device:
                raise ValueError("previous ADD plate must match the memory batch and device")
            token = self.history_encoder(prev_plate, use_checkpoint=use_checkpoint)
            with fp32(centers):
                centers = torch.cat((centers, prev_plate.center[:, None, :]), dim=1)
                normals = torch.cat((normals, prev_plate.rotation[:, None, :, 2]), dim=1)
                if self.relation_enabled:
                    # This shared FP32 geometry is built once per forward
                    # step, outside the independent learned layer reads.
                    # With decoder checkpointing, rematerialize its
                    # internal dot/norm/abs state on backward as well.
                    # Keep the original live prefixes and relation output;
                    # neither history nor the shared gradient is detached.
                    if (use_checkpoint and torch.is_grad_enabled()
                            and (centers.requires_grad or normals.requires_grad)):
                        relations = checkpoint(
                            history_relations, centers, normals,
                            use_reentrant=False, preserve_rng_state=True)
                    else:
                        relations = history_relations(centers, normals)
        x = (token + sinusoidal_position(index, self.dim, token)).unsqueeze(1)
        query_mask = torch.ones((b, 1), dtype=torch.bool, device=x.device)
        updated = []
        for layer, old, kv in zip(self.layers, state.layers, memory.layer_kv):
            args = (x, old, relations, memory.structure, memory.observation,
                    kv, query_mask, query_chunk, memory.structure_keys,
                    memory.observation_keys)
            if use_checkpoint and torch.is_grad_enabled():
                x, new = checkpoint(layer, *args, use_reentrant=False, preserve_rng_state=True)
            else:
                x, new = layer(*args)
            updated.append(new)
        return x[:, 0], DecodeState(tuple(updated), centers, normals, index+1)


class PredictionHeads(nn.Module):
    """Five independent heads. Database h0 is needed only for fresh training."""
    def __init__(self, dim, cfg, geometry):
        super().__init__()
        self.size_floor = geometry["size_floor_normalized"]
        self.extent_init = tuple(cfg["extent"]["init_normalized"])
        self.thickness_init = cfg["thickness"]["init_normalized"]
        self.eos_bias = cfg["eos"]["bias_init"]
        widths = cfg["shared_hidden_dims"]
        self.shared = feature_stack(dim, widths, act=cfg["activation"], dropout=cfg["dropout"])
        width = widths[-1] if widths else dim
        for name, output_dim in (("center",3), ("rotation",6), ("extent",2),
                                 ("thickness",1), ("eos",1)):
            setattr(self, name, MLP(width, cfg[name]["hidden_dims"], output_dim,
                                   act=cfg["activation"], dropout=cfg["dropout"]))

    @torch.no_grad()
    def initialize_for_training(self, h0: float):
        require_fp32_scalar(h0, "h0", positive=True)
        thick = max(h0, self.size_floor) if self.thickness_init is None else self.thickness_init
        # Prepare size biases before mutating the heads.
        extent_bias = size_initial_bias(self.extent.last.bias.new_tensor(self.extent_init), self.size_floor)
        thickness_bias = size_initial_bias(self.thickness.last.bias.new_tensor([thick]), self.size_floor)
        for head in (self.center, self.rotation, self.extent, self.thickness, self.eos):
            nn.init.normal_(head.last.weight, std=0.001)
        nn.init.zeros_(self.center.last.bias)
        self.rotation.last.bias.copy_(self.rotation.last.bias.new_tensor([1,0,0,0,1,0]))
        self.extent.last.bias.copy_(extent_bias)
        self.thickness.last.bias.copy_(thickness_bias)
        nn.init.constant_(self.eos.last.bias, self.eos_bias)

    @staticmethod
    def _head(head, x):
        # Hidden feature layers use BF16 autocast; the final Linear
        # (including EOS) never does. Parameters remain FP32.
        for layer in head.linears[:-1]:
            x = head.dropout(head.activation(layer(x)))
        with fp32(x):
            return head.last(x.float())

    def _predict_raw(self, x):
        x = self.shared(x)
        raw = torch.cat(tuple(self._head(head, x) for head in
                             (self.center, self.rotation, self.extent, self.thickness)), dim=-1)
        eos = self._head(self.eos, x).squeeze(-1)
        return raw, eos

    def forward(self, x, *, use_checkpoint=False):
        # Recompute the shared and independent learned head activations,
        # not the autoregressive action or the accepted geometry history.
        # Keep raw/EOS outputs and their original FP32 parameterization
        # live outside the frame, including its analytic geometry VJPs.
        if (use_checkpoint and torch.is_grad_enabled()
                and (x.requires_grad or any(p.requires_grad for p in self.parameters()))):
            raw, eos = checkpoint(self._predict_raw, x,
                                  use_reentrant=False, preserve_rng_state=True)
        else:
            raw, eos = self._predict_raw(x)
        return DecodeOutput(raw, parameterize_plate(raw, self.size_floor), eos)
