"""Observation hierarchy, DESIGN §2.3 and §3.1–3.4.

Stem and Encoder are separate parameter groups. All layers on one ordered
point set share a single maximum-K Neighborhood, even across equal-capacity
stages. A cross-set transition has its own query. Geometry is per encoding,
never persistent module state. Runtime chunks/seed/checkpoint are call
arguments, not fixed network parameters.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ._activation_checkpoint import checkpoint_allowed
from .attention import (AttentionKeyLayout, SpatialAttention, prepare_attention_keys,
                        _prepare_static_attention_pairs)
from ._precision import fp32
from .components import (ChannelAttention, DropPath, GroupResidualGate,
                         LayerScale, MLP, RangeSafeLayerNorm, SwiGLU, gather_tokens,
                         learned_gate_sigmoid, zero_invalid)
from .config import effective_encoder_stage, effective_module_gc
from .convolution import GeometryConvolution
from .data import derive_seed, sample_batched
from .geometry_ema import GeometryEMA
from .neighborhood import Neighborhood


class TokenSet(NamedTuple):
    """Allocated tokens; indices are safe zero placeholders for padding.

    source_indices refer to the immediately preceding stage/input bank.
    input_indices retain the original sampled-input identity across levels.
    """
    features: torch.Tensor
    xyz: torch.Tensor
    mask: torch.Tensor
    source_indices: torch.Tensor
    input_indices: torch.Tensor


def _run(module, *args, enabled: bool):
    # Non-reentrant checkpoint also supports frozen weights with an upstream
    # gradient. The outer training runtime owns the enable flag.
    if checkpoint_allowed(enabled):
        return checkpoint(module, *args, use_reentrant=False, preserve_rng_state=True)
    return module(*args)


def _query_kwargs(compute):
    return dict(query_chunk=compute["knn_query_chunk"],
                distance_mode=compute["knn_distance_mode"])


def _same_geometry(tokens, max_k, compute):
    if max_k == 0:
        return None
    with torch.no_grad():
        return Neighborhood.same_set(tokens.xyz, tokens.mask, max_neighbors=max_k,
                                     cache_static_messages=True, **_query_kwargs(compute))


def _cross_geometry(xyz, mask, sample, max_k, compute):
    with torch.no_grad():
        return Neighborhood(xyz, mask, sample.points, sample.mask, sample.indices,
                            max_neighbors=max_k, **_query_kwargs(compute))


def _identity_indices(mask):
    return torch.arange(mask.shape[1], device=mask.device).expand_as(mask).masked_fill(~mask, 0)


def _checkpoint_static_chunks(geometry, message_chunk):
    return (geometry is not None
            and geometry.anchor_count > message_chunk
            and not geometry.source_xyz.requires_grad
            and not geometry.anchor_xyz.requires_grad)


def _stack(layers, x, geometry, message_chunk, *, checkpoint_chunks=False):
    for layer in layers:
        x = layer(x, geometry, message_chunk=message_chunk,
                  checkpoint_chunks=checkpoint_chunks)
    return x


class GCResidual(nn.Module):
    """Stem/Transition GC residual; center identity is explicit, not nearest."""
    def __init__(self, in_dim, out_dim, neighbors, gc, scale, *, cross_set=False):
        super().__init__()
        self.norm = RangeSafeLayerNorm(in_dim)
        self.gc = GeometryConvolution(in_dim, out_dim, neighbors, gc)
        # The first cross-set residual uses a learned skip projection, even
        # when the widths happen to match. Same-set residuals are identity.
        self.skip = nn.Linear(in_dim, out_dim) if cross_set else nn.Identity()
        self.cross_set = cross_set
        self.scale = LayerScale(out_dim, scale)

    def _residual(self, x, geometry, message_chunk, checkpoint_chunks):
        x = zero_invalid(x, geometry.source_mask)
        # A padding anchor can gather a real source at safe index zero.
        # Remove that placeholder before the learned skip projection.
        center = (zero_invalid(gather_tokens(x, geometry.center_indices), geometry.anchor_mask)
                  if self.cross_set else x)
        y = self.skip(center) + self.scale(self.gc(
            self.norm(x), geometry, message_chunk=message_chunk,
            checkpoint_chunks=checkpoint_chunks))
        return zero_invalid(y, geometry.anchor_mask)

    def forward(self, x, geometry, message_chunk, *, use_checkpoint=False):
        if checkpoint_allowed(use_checkpoint):
            # For a multi-chunk static neighborhood, keep the small live
            # point-projection graph and rematerialize only the expensive
            # learned edge/aggregation graph of the requested chunk.
            # For a single block (or externally supplied live coordinates)
            # preserve the previous whole-residual checkpoint policy.
            if _checkpoint_static_chunks(geometry, message_chunk):
                return self._residual(x, geometry, message_chunk, True)
            return _run(self._residual, x, geometry, message_chunk, False, enabled=True)
        return self._residual(x, geometry, message_chunk, False)


class _SharedEncoderAttention:
    """One forward's immutable key preparation for one ordered anchor set.

    This holder is orchestration-only: checkpoint frames receive the layout,
    never the mutable holder. Feature tensors, K/V and learned pairwise bias
    are not cached. Only budget-eligible static coordinate descriptors can
    accompany the layout. Different resampled sets get different holders,
    and equal-capacity stages share only the same coordinate/mask objects.
    """

    def __init__(self, spatial_bias: bool, *, spatial_users: int):
        self.spatial_bias = spatial_bias
        self.spatial_users = spatial_users
        self._pairs_attempted = False
        self.xyz = self.mask = None
        self.layout: AttentionKeyLayout | None = None
        self.mask_only: AttentionKeyLayout | None = None

    def layout_for(self, xyz, mask, *, spatial_bias: bool,
                   query_chunk: int) -> AttentionKeyLayout:
        if spatial_bias and not self.spatial_bias:
            raise ValueError("encoder attention preparation is missing planned spatial coordinates")
        if self.layout is None:
            self.xyz, self.mask = xyz, mask
            self.layout = prepare_attention_keys(
                xyz, mask, spatial_bias=self.spatial_bias)
            self.mask_only = (self.layout._replace(positions=None)
                              if self.spatial_bias else self.layout)
        elif xyz is not self.xyz or mask is not self.mask:
            raise ValueError("encoder attention preparation belongs to a different anchor set")
        # Build bounded coordinate-only pairs lazily at the first biased
        # consumer, and only if another biased consumer will reuse them.
        # A no-bias block must not retain these arrays in its checkpoint.
        if spatial_bias and self.spatial_users > 1 and not self._pairs_attempted:
            pairs = _prepare_static_attention_pairs(
                self.layout, mask, query_chunk=query_chunk)
            if pairs is not None:
                self.layout = self.layout._replace(same_set_pairs=pairs)
            self._pairs_attempted = True
        return self.layout if spatial_bias else self.mask_only


class GRCBlock(nn.Module):
    """Local GC→CA→EMA, global GC→SDPA→GC, then SwiGLU residual."""
    def __init__(self, cfg, drop_path):
        super().__init__()
        dim, gc = cfg["channels"], cfg["gc"]
        self.neighbors = tuple(cfg["neighbors"])
        self.gc_radius_factor = gc["radius_factor"]
        self.gc_use_eigenvalues = gc["use_eigenvalues"]
        ema_cfg = cfg["geometry_ema"]
        ema_neighbors = self.neighbors if ema_cfg["neighbors"] is None else tuple(ema_cfg["neighbors"])
        self.local_active = bool(cfg["local_conv_layers"] or cfg["channel_attention"]["enabled"]
                                 or ema_cfg["enabled"])
        self.global_active = cfg["global_attention"]["enabled"]

        def stack(count, neighbors=self.neighbors):
            return nn.ModuleList(GeometryConvolution(dim, dim, neighbors, gc)
                                 for _ in range(count))

        scale = cfg["layer_scale_init"]
        if self.local_active:
            self.local_norm = RangeSafeLayerNorm(dim)
            self.local_gc = stack(cfg["local_conv_layers"])
            self.ca = ChannelAttention(dim, cfg["channel_attention"])
            self.ema = GeometryEMA(dim, cfg["ema_groups"], ema_cfg,
                                   lambda width: GeometryConvolution(width, width, ema_neighbors, gc))
            gate_cfg = cfg["local_gate"]
            self.local_gate = None
            if gate_cfg["enabled"]:
                self.local_gate = MLP(dim + 2, gate_cfg["hidden_dims"], 1)
                nn.init.constant_(self.local_gate.last.bias, gate_cfg["bias_init"])
            self.local_scale = LayerScale(dim, scale)
        if self.global_active:
            self.global_norm = RangeSafeLayerNorm(dim)
            self.pre_gc = stack(cfg["attention_pre_conv_layers"])
            self.attention = SpatialAttention(dim, dim, cfg["heads"], cfg["global_attention"])
            self.post_gc = stack(cfg["attention_post_conv_layers"])
            self.global_gate = GroupResidualGate(dim, cfg["global_gate"])
            self.global_scale = LayerScale(dim, scale)
        self.ffn_norm = RangeSafeLayerNorm(dim)
        self.ffn = SwiGLU(dim, cfg["ffn"])
        self.ffn_scale = LayerScale(dim, scale)
        self.dropout = nn.Dropout(cfg["dropout"])
        self.drop_path = DropPath(drop_path)

    def _residual(self, x, update, scale, mask):
        # DropPath draws independently for each residual invocation.
        # In particular, do not feed discarded updates to LayerScale's
        # multiply (its parameter gradient would see 0 * NaN/Inf).
        update = zero_invalid(update, mask)
        return zero_invalid(x + scale(self.drop_path(self.dropout(update))), mask)

    def _local_residual(self, x, mask, geometry, message_chunk,
                        checkpoint_parts=False):
        normalized = zero_invalid(self.local_norm(x), mask)
        local = _stack(self.local_gc, normalized, geometry, message_chunk,
                       checkpoint_chunks=checkpoint_parts)
        local = self.ca(local, mask)
        local = self.ema(local, mask, geometry, message_chunk=message_chunk,
                         checkpoint_chunks=checkpoint_parts)
        if self.local_gate is not None:
            stat = geometry.prepare(self.neighbors, radius_factor=self.gc_radius_factor,
                                    use_eigenvalues=self.gc_use_eigenvalues,
                                    message_chunk=message_chunk).local_gate_features
            logits = self.local_gate(torch.cat((normalized, stat), dim=-1),
                                     valid=mask)
            with fp32(logits):
                gate = learned_gate_sigmoid(logits.float())
            local = local * gate.to(local.dtype)
        return self._residual(x, local, self.local_scale, mask)

    def _global_attention(self, a, xyz, mask, attention_chunk, attention_keys=None):
        return self.attention(a, xyz, mask, a, xyz, mask,
                              query_chunk=attention_chunk, key_layout=attention_keys)

    def _global_residual(self, x, xyz, mask, geometry, message_chunk, attention_chunk,
                         checkpoint_parts=False, attention_keys=None):
        normalized = zero_invalid(self.global_norm(x), mask)
        a = _stack(self.pre_gc, normalized, geometry, message_chunk,
                   checkpoint_chunks=checkpoint_parts)
        if checkpoint_parts and a.shape[1] > attention_chunk:
            a = self.attention(a, xyz, mask, a, xyz, mask,
                               query_chunk=attention_chunk, checkpoint_chunks=True,
                               key_layout=attention_keys)
        else:
            a = _run(self._global_attention, a, xyz, mask, attention_chunk,
                     attention_keys, enabled=checkpoint_parts)
        a = _stack(self.post_gc, a, geometry, message_chunk,
                   checkpoint_chunks=checkpoint_parts)
        a = self.global_gate(normalized, a, valid=mask)
        return self._residual(x, a, self.global_scale, mask)

    def _ffn_residual(self, x, mask):
        return self._residual(x, self.ffn(self.ffn_norm(x), valid=mask),
                              self.ffn_scale, mask)

    def forward(self, x, xyz, mask, geometry, message_chunk, attention_chunk,
                *, use_checkpoint=False, attention_keys=None):
        # For static multi-chunk geometry, rematerialize each learned GC
        # query block independently, sharing its live point projections.
        # Local CA/EMA pooling, gates and residuals still see all tokens.
        # Global attention rematerializes its query blocks independently
        # when possible; every block still reads every key.
        # Do not wrap these finer checkpoints in another residual frame.
        # Single-chunk/live-coordinate or geometry-free branches keep
        # the existing residual checkpoint policy.
        use_checkpoint = checkpoint_allowed(use_checkpoint)
        split = use_checkpoint and _checkpoint_static_chunks(geometry, message_chunk)
        x = zero_invalid(x, mask)
        if self.local_active:
            local_has_gc = bool(self.local_gc) or (
                self.ema.enabled and any(len(bank) for bank in self.ema.geometry))
            if split and local_has_gc:
                x = self._local_residual(x, mask, geometry, message_chunk, True)
            else:
                x = _run(self._local_residual, x, mask, geometry, message_chunk,
                         enabled=use_checkpoint)
        if self.global_active:
            if split and (self.pre_gc or self.post_gc):
                x = self._global_residual(x, xyz, mask, geometry,
                                          message_chunk, attention_chunk, True,
                                          attention_keys)
            else:
                x = _run(self._global_residual, x, xyz, mask, geometry,
                         message_chunk, attention_chunk, False, attention_keys,
                         enabled=use_checkpoint)
        return _run(self._ffn_residual, x, mask, enabled=use_checkpoint)


def _block_max_k(cfg):
    """Only active neighborhood consumers, including a gate without local GC."""
    if cfg["depth"] == 0:
        return 0
    local = bool(cfg["local_conv_layers"] or cfg["channel_attention"]["enabled"]
                 or cfg["geometry_ema"]["enabled"])
    main = (cfg["local_conv_layers"] or (local and cfg["local_gate"]["enabled"])
            or (cfg["global_attention"]["enabled"] and
                (cfg["attention_pre_conv_layers"] or cfg["attention_post_conv_layers"])))
    needed = max(cfg["neighbors"]) if main else 0
    ema = cfg["geometry_ema"]
    if ema["enabled"] and ema["geometry_conv_layers"]:
        needed = max(needed, max(cfg["neighbors"] if ema["neighbors"] is None else ema["neighbors"]))
    return needed


class Stem(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        cfg = model_cfg["stem"]
        self.tokens = cfg["tokens"]
        self.neighbors = tuple(cfg["neighbors"])
        self.input_projection = nn.Linear(3, cfg["input_projection_dim"])
        gc = effective_module_gc(model_cfg, "stem")
        self.first = GCResidual(cfg["input_projection_dim"], cfg["dim"], self.neighbors,
                                gc, cfg["layer_scale_init"], cross_set=True)
        self.rest = nn.ModuleList(GCResidual(cfg["dim"], cfg["dim"], self.neighbors,
                                             gc, cfg["layer_scale_init"])
                                  for _ in range(cfg["conv_layers"] - 1))
        self.same_max_k = max(self.neighbors) if len(self.rest) else 0

    def forward(self, points, mask, *, sampling_seed, grid_resolution, compute,
                downstream_max_k=0, use_checkpoint=False):
        # Sampling indices/geometry are static input data; learned feature
        # projections and every residual remain differentiable.
        sample = sample_batched(points, mask, self.tokens, grid_resolution,
                                derive_seed(sampling_seed, "stem"))
        geometry = _cross_geometry(points, mask, sample, max(self.neighbors), compute)
        x = zero_invalid(self.input_projection(zero_invalid(points.float(), mask)), mask)
        chunk = compute["geometry_message_chunk"]
        x = self.first(x, geometry, chunk, use_checkpoint=use_checkpoint)
        tokens = TokenSet(x, sample.points, sample.mask, sample.indices, sample.indices)
        same = _same_geometry(tokens, max(self.same_max_k, downstream_max_k), compute)
        for layer in self.rest:
            x = layer(x, same, chunk, use_checkpoint=use_checkpoint)
        return tokens._replace(features=x), same


class EncoderStage(nn.Module):
    def __init__(self, cfg, previous_capacity, previous_dim, probabilities):
        super().__init__()
        self.capacity = cfg["tokens"]
        self.cross_set = self.capacity < previous_capacity
        self.neighbors = tuple(cfg["neighbors"])
        dim = cfg["channels"]
        if self.cross_set:
            self.transition = GCResidual(previous_dim, dim, self.neighbors, cfg["gc"],
                                         cfg["layer_scale_init"], cross_set=True)
            self.transition_rest = nn.ModuleList(
                GCResidual(dim, dim, self.neighbors, cfg["gc"], cfg["layer_scale_init"])
                for _ in range(cfg["transition_conv_layers"] - 1))
        else:
            self.transition = nn.Linear(previous_dim, dim) if previous_dim != dim else nn.Identity()
            self.transition_rest = nn.ModuleList()
        self.same_max_k = max(_block_max_k(cfg),
                              max(self.neighbors) if len(self.transition_rest) else 0)
        self.blocks = nn.ModuleList(GRCBlock(cfg, p) for p in probabilities)
        self._attention_users = len(self.blocks) if cfg["global_attention"]["enabled"] else 0
        self._attention_spatial_bias = cfg["global_attention"]["spatial_bias"]
        self._spatial_attention_users = (self._attention_users
                                         if self._attention_spatial_bias else 0)

    def forward(self, tokens, same, *, same_max_k, seed, grid_resolution, compute,
                use_checkpoint, attention_preparation=None):
        x, xyz, mask = tokens.features, tokens.xyz, tokens.mask
        chunk = compute["geometry_message_chunk"]
        if self.cross_set:
            sample = sample_batched(xyz, mask, self.capacity, grid_resolution, seed)
            cross = _cross_geometry(xyz, mask, sample, max(self.neighbors), compute)
            x = self.transition(x, cross, chunk, use_checkpoint=use_checkpoint)
            input_indices = gather_tokens(tokens.input_indices[..., None], sample.indices).squeeze(-1)
            tokens = TokenSet(x, sample.points, sample.mask, sample.indices,
                              input_indices.masked_fill(~sample.mask, 0))
            same = _same_geometry(tokens, same_max_k, compute)
            for layer in self.transition_rest:
                x = layer(x, same, chunk, use_checkpoint=use_checkpoint)
        else:
            x = zero_invalid(self.transition(zero_invalid(x, mask)), mask)
            tokens = tokens._replace(features=x, source_indices=_identity_indices(mask))
        # Coordinates and masks are fixed after the transition, including
        # when a same-capacity stage changes feature width. Build only if
        # there is a real repeated consumer; stand-alone single-block calls
        # retain SpatialAttention's self-contained preparation.
        attention_keys = None
        if self._attention_users:
            if attention_preparation is None and self._attention_users > 1:
                attention_preparation = _SharedEncoderAttention(
                    self._attention_spatial_bias, spatial_users=self._spatial_attention_users)
            if attention_preparation is not None:
                attention_keys = attention_preparation.layout_for(
                    tokens.xyz, tokens.mask, spatial_bias=self._attention_spatial_bias,
                    query_chunk=compute["attention_query_chunk"])
        for block in self.blocks:
            x = block(x, tokens.xyz, tokens.mask, same, chunk,
                      compute["attention_query_chunk"], use_checkpoint=use_checkpoint,
                      attention_keys=attention_keys)
        return tokens._replace(features=x), same


class Encoder(nn.Module):
    """GRC stages only, returning all stage outputs in execution order."""
    def __init__(self, model_cfg):
        super().__init__()
        enc = model_cfg["encoder"]
        stages = [effective_encoder_stage(model_cfg, i) for i in range(len(enc["stages"]))]
        total = sum(s["depth"] for s in stages)
        capacity, dim = model_cfg["stem"]["tokens"], model_cfg["stem"]["dim"]
        stem_capacity = capacity
        self.stages = nn.ModuleList()
        ordinal = 0
        # All equal-capacity consecutive stages share the ordered anchors,
        # so plan the union of their SAME-SET K needs before any forward.
        max_by_capacity = {capacity: 0}
        attention_by_capacity = {}
        spatial_users_by_capacity = {}
        for cfg in stages:
            probs = [enc["drop_path_max"] * (i / max(1, total-1))
                     for i in range(ordinal, ordinal + cfg["depth"])]
            stage = EncoderStage(cfg, capacity, dim, probs)
            self.stages.append(stage)
            ordinal += cfg["depth"]
            capacity, dim = cfg["tokens"], cfg["channels"]
            max_by_capacity[capacity] = max(max_by_capacity.get(capacity, 0), stage.same_max_k)
            users, spatial_bias = attention_by_capacity.get(capacity, (0, False))
            attention_by_capacity[capacity] = (
                users + stage._attention_users,
                spatial_bias or bool(stage._attention_users and stage._attention_spatial_bias))
            spatial_users_by_capacity[capacity] = (
                spatial_users_by_capacity.get(capacity, 0) + stage._spatial_attention_users)
        self.stem_max_neighbors = max_by_capacity[stem_capacity]
        self.stage_max_neighbors = tuple(max_by_capacity[s.capacity] for s in self.stages)
        # Like maximum-K planning, capacities are non-increasing, so each
        # capacity describes one contiguous ordered set, not a shape-based
        # match across unrelated samples. Keep only host-side immutable flags.
        self._stage_attention_plans = tuple(
            attention_by_capacity[s.capacity] for s in self.stages)
        self._stage_spatial_users = tuple(
            spatial_users_by_capacity[s.capacity] for s in self.stages)

    def forward(self, stem_tokens, stem_geometry, *, sampling_seed, grid_resolution,
                compute, use_checkpoint=False):
        tokens, same = stem_tokens, stem_geometry
        outputs = []
        attention_preparation = None
        for i, (stage, max_k) in enumerate(zip(self.stages, self.stage_max_neighbors)):
            if i == 0 or stage.cross_set:
                users, spatial_bias = self._stage_attention_plans[i]
                # A new anchor set must not consume a previous layout, even
                # when coordinate values happen to coincide. The old holder
                # can be released; autograd owns any live saved tensors.
                attention_preparation = (
                    _SharedEncoderAttention(spatial_bias,
                                            spatial_users=self._stage_spatial_users[i])
                    if users > 1 else None)
            if not stage.cross_set and max_k and (same is None or same.max_neighbors < max_k):
                raise ValueError("Stem/previous stage did not prepare the planned same-set maximum K")
            tokens, same = stage(tokens, same, same_max_k=max_k,
                                 seed=derive_seed(sampling_seed, f"encoder/stage/{i}"),
                                 grid_resolution=grid_resolution, compute=compute,
                                 use_checkpoint=use_checkpoint,
                                 attention_preparation=attention_preparation)
            outputs.append(tokens)
        return tuple(outputs)


def encode_observation_levels(stem, encoder, points, mask, *, sampling_seed,
                              grid_resolution, compute, use_checkpoint=False):
    """Shared orchestration without merging the Stem and Encoder parameter groups."""
    stem_tokens, geometry = stem(points, mask, sampling_seed=sampling_seed,
                                 grid_resolution=grid_resolution, compute=compute,
                                 downstream_max_k=encoder.stem_max_neighbors,
                                 use_checkpoint=use_checkpoint)
    return encoder(stem_tokens, geometry, sampling_seed=sampling_seed,
                   grid_resolution=grid_resolution, compute=compute,
                   use_checkpoint=use_checkpoint)
