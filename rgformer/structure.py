"""Latent Structure Memory, DESIGN §3.5.

Each independent layer uses the same current continuous references in all
four feature branches, then updates them differentiably. CGC is all-pairs
and has no observation KNN, density statistics, or radius clipping.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ._activation_checkpoint import checkpoint_allowed
from .attention import (SpatialAttention, prepare_attention_features,
                        prepare_attention_keys)
from ._precision import fp32
from .components import (ChannelAttention, GroupResidualGate, LayerScale, MLP,
                         RangeSafeLayerNorm, SwiGLU, fp32_geometry_tanh,
                         masked_mean, zero_invalid)
from .config import effective_module_gc
from .convolution import ContinuousGeometryConvolution
from .geometry_ema import GeometryEMA
from .memory import MemoryBank
from .neighborhood import (_LayerContinuousGeometry,
                           _prepare_continuous_checkpoint_geometry)


def _stack(layers, x, geometry, chunk):
    for layer in layers:
        x = layer(x, geometry, message_chunk=chunk)
    return x


class StructureLayer(nn.Module):
    """Local CGC/CA/EMA, observation cross read, self read, FFN, U update."""
    def __init__(self, cfg, gc, observation_dim):
        super().__init__()
        dim = cfg["dim"]
        scale = cfg["layer_scale_init"]
        ema_cfg = cfg["geometry_ema"]

        def conv(width):
            return ContinuousGeometryConvolution(
                width, width, cfg["continuous_kernel_scales"], gc,
                cfg["continuous_bias_hidden_dims"])

        def stack(count):
            return nn.ModuleList(conv(dim) for _ in range(count))

        self.local_active = bool(cfg["geometry_conv_layers"] or
                                 cfg["channel_attention"]["enabled"] or ema_cfg["enabled"])
        if self.local_active:
            self.local_norm = RangeSafeLayerNorm(dim)
            self.local_gc = stack(cfg["geometry_conv_layers"])
            self.ca = ChannelAttention(dim, cfg["channel_attention"])
            self.ema = GeometryEMA(dim, cfg["ema_groups"], ema_cfg, conv)
            self.local_gate = GroupResidualGate(dim, cfg["gate"])
            self.local_scale = LayerScale(dim, scale)

        self.cross_norm = RangeSafeLayerNorm(dim)
        self.cross_attention = SpatialAttention(dim, observation_dim, cfg["heads"], cfg["attention"])
        self.cross_gate = GroupResidualGate(dim, cfg["gate"])
        self.cross_scale = LayerScale(dim, scale)

        self.self_norm = RangeSafeLayerNorm(dim)
        self.pre_gc = stack(cfg["attention_pre_conv_layers"])
        self.self_attention = SpatialAttention(dim, dim, cfg["heads"], cfg["attention"])
        self.post_gc = stack(cfg["attention_post_conv_layers"])
        self.self_gate = GroupResidualGate(dim, cfg["gate"])
        self.self_scale = LayerScale(dim, scale)

        self.ffn_norm = RangeSafeLayerNorm(dim)
        self.ffn = SwiGLU(dim, cfg["ffn"])
        self.ffn_scale = LayerScale(dim, scale)
        self.dropout = nn.Dropout(cfg["dropout"])
        self.reference_update = MLP(dim, cfg["reference_update_hidden_dims"], 3)
        self.reference_step = cfg["reference_step"]
        self._continuous_scales = tuple(cfg["continuous_kernel_scales"])
        # Only coordinate geometry is shared. Every configured GC/EMA
        # still has its own learned parameters and feature computation.
        ema_calls = (ema_cfg["geometry_conv_layers"] *
                     (1 if ema_cfg["share_group_weights"] else cfg["ema_groups"])
                     if ema_cfg["enabled"] else 0)
        self._reuse_continuous_geometry = (
            len(self.pre_gc) + len(self.post_gc) +
            (len(self.local_gc) if self.local_active else 0) + ema_calls > 1)

    def _residual(self, x, update, scale):
        return x + scale(self.dropout(update))

    def _local_residual(self, z, mask, geometry, message_chunk):
        normalized = self.local_norm(z)
        local = _stack(self.local_gc, normalized, geometry, message_chunk)
        local = self.ca(local, mask)
        local = self.ema(local, mask, geometry, message_chunk=message_chunk)
        return self._residual(z, self.local_gate(normalized, local), self.local_scale)

    def _cross_residual(self, z, u, mask, observation_features,
                        observation_xyz, observation_mask, attention_chunk,
                        observation_keys=None, observation_input=None):
        # A real structure token can have no observation keys. Its cross
        # residual is identically zero, including the gate and norm gradients.
        # Mask before normalization and the gate's hidden affines, not only
        # the attention output; an ignored 0 * NaN is still NaN.
        has_key = (observation_mask.any(dim=-1) if observation_keys is None
                   else observation_keys.has_key)
        cross_active = mask & has_key[:, None]
        normalized = zero_invalid(
            self.cross_norm(zero_invalid(z, cross_active)), cross_active)
        cross = self.cross_attention(normalized, u, mask, observation_features,
                                     observation_xyz, observation_mask,
                                     query_chunk=attention_chunk,
                                     key_layout=observation_keys,
                                     prepared_features=observation_input)
        return self._residual(z, self.cross_gate(normalized, cross, valid=cross_active),
                              self.cross_scale)

    def _self_residual(self, z, u, mask, geometry, message_chunk, attention_chunk):
        normalized = self.self_norm(z)
        local = _stack(self.pre_gc, normalized, geometry, message_chunk)
        local = self.self_attention(local, u, mask, local, u, mask,
                                    query_chunk=attention_chunk)
        local = _stack(self.post_gc, local, geometry, message_chunk)
        return self._residual(z, self.self_gate(normalized, local), self.self_scale)

    def _ffn_and_reference(self, z, u):
        z = self._residual(z, self.ffn(self.ffn_norm(z)), self.ffn_scale)
        # The reference MLP follows feature autocast; the actual coordinate
        # update (including tanh and addition) is FP32. No detach or clipping.
        delta = self.reference_update(z)
        with fp32(u):
            u = u.float() + self.reference_step * fp32_geometry_tanh(delta)
        return z, u

    def _whole_layer(self, z, u, mask, observation_features, observation_xyz,
                     observation_mask, message_chunk, attention_chunk,
                     observation_keys=None, observation_input=None):
        geometry = _LayerContinuousGeometry(
            u, self._continuous_scales, message_chunk,
            reuse=self._reuse_continuous_geometry)
        if self.local_active:
            z = self._local_residual(z, mask, geometry, message_chunk)
        z = self._cross_residual(z, u, mask, observation_features,
                                 observation_xyz, observation_mask, attention_chunk,
                                 observation_keys, observation_input)
        z = self._self_residual(z, u, mask, geometry, message_chunk, attention_chunk)
        geometry.release_scale_geometry()
        return self._ffn_and_reference(z, u)

    def forward(self, z, u, mask, observation_features, observation_xyz,
                observation_mask, message_chunk, attention_chunk, *,
                use_checkpoint=False, observation_keys=None, observation_input=None):
        args = (z, u, mask, observation_features, observation_xyz,
                observation_mask, message_chunk, attention_chunk,
                observation_keys, observation_input)
        if not checkpoint_allowed(use_checkpoint):
            return self._whole_layer(*args)
        # Keep the original whole-layer streaming checkpoint for large
        # geometry or a layer without multiple geometry consumers. For
        # eligible layers, separate geometry construction and residuals
        # so the local and self CGC graphs need not be reconstructed at
        # once. Never pass a mutable lazy cache between checkpoint frames.
        candidate = _LayerContinuousGeometry(
            u, self._continuous_scales, message_chunk,
            reuse=self._reuse_continuous_geometry)
        def cp(fn, *inputs):
            return checkpoint(fn, *inputs, use_reentrant=False, preserve_rng_state=True)
        if not candidate._reuse:
            return cp(self._whole_layer, *args)
        del candidate
        geometry = cp(_prepare_continuous_checkpoint_geometry, u,
                      self._continuous_scales, message_chunk)
        if self.local_active:
            z = cp(self._local_residual, z, mask, geometry, message_chunk)
        z = cp(self._cross_residual, z, u, mask, observation_features,
               observation_xyz, observation_mask, attention_chunk,
               observation_keys, observation_input)
        z = cp(self._self_residual, z, u, mask, geometry, message_chunk, attention_chunk)
        return cp(self._ffn_and_reference, z, u)


class StructureEncoder(nn.Module):
    """Learnable queries/references and independent, sequential structure layers."""
    def __init__(self, model_cfg: dict):
        super().__init__()
        cfg = model_cfg["structure_encoder"]
        observation_dim = model_cfg["memory"]["dim"]
        dim, tokens = cfg["dim"], cfg["tokens"]
        self.queries = nn.Parameter(torch.empty(tokens, dim))
        nn.init.normal_(self.queries, std=0.02)
        self.learned_references = nn.Parameter(torch.empty(tokens, 3))
        nn.init.uniform_(self.learned_references, -cfg["reference_init_scale"],
                         cfg["reference_init_scale"])
        self.global_projection = nn.Linear(observation_dim, dim)
        self.reference_init = MLP(dim, cfg["reference_init_hidden_dims"], 3)
        gc = effective_module_gc(model_cfg, "structure_encoder")
        self.layers = nn.ModuleList(StructureLayer(cfg, gc, observation_dim)
                                    for _ in range(cfg["layers"]))
        self.output_norm = RangeSafeLayerNorm(dim) if cfg["output_norm"] else nn.Identity()
        self._spatial_bias = cfg["attention"]["spatial_bias"]

    def initial_tokens(self, observation: MemoryBank):
        global_feature = masked_mean(observation.features, observation.mask)
        z = self.queries[None] + self.global_projection(global_feature)[:, None]
        delta = self.reference_init(z)
        with fp32(delta):
            u = self.learned_references.float()[None] + delta.float()
        mask = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
        return z, u, mask

    def forward(self, observation: MemoryBank, *, compute, use_checkpoint=False,
                observation_keys=None, observation_input=None):
        """Read the bank, optionally using the owning encode's live preparation."""
        z, u, mask = self.initial_tokens(observation)
        # Observation keys never move across structure layers. In contrast,
        # U is updated by each layer and must remain a live per-layer query.
        # Share only the immutable bank preparation, not projections, query
        # geometry, learned bias or the structure self-attention layout.
        # Explicit checkpoint inputs retain the upstream mask VJP.
        if len(self.layers) > 1:
            if observation_keys is None:
                observation_keys = prepare_attention_keys(
                    observation.xyz, observation.mask, spatial_bias=self._spatial_bias)
            if observation_input is None:
                observation_input = prepare_attention_features(
                    observation.features, observation.mask)
        for layer in self.layers:
            z, u = layer(z, u, mask, observation.features, observation.xyz,
                         observation.mask, compute["geometry_message_chunk"],
                         compute["attention_query_chunk"], use_checkpoint=use_checkpoint,
                         observation_keys=observation_keys,
                         observation_input=observation_input)
        return MemoryBank(self.output_norm(z), u, mask)
