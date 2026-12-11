"""Observation hierarchy, DESIGN §2.3 and §3.1–3.4.

Stem and Encoder are separate parameter groups. All layers on one ordered
point set share a single maximum-K Neighborhood, even across equal-capacity
stages. A cross-set transition has its own query. Geometry is per encoding,
never persistent module state. Runtime chunks/checkpoint are call
arguments, not fixed network parameters.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ._activation_checkpoint import checkpoint_allowed
from .attention import (AttentionKeyLayout, SpatialAttention, prepare_attention_keys,
                        _prepare_encoder_attention_pairs)
from ._precision import fp32
from .components import (ChannelAttention, DropPath, GroupResidualGate,
                         LayerScale, MLP, SwiGLU, gather_tokens,
                         zero_invalid)
from .compression import (AggregatedMembers, LocalTokenAggregation,
                          prepare_token_compression, select_token_centers)
from .config import effective_encoder_stage, effective_module_gc
from .convolution import GeometryConvolution
from .geometry_ema import GeometryEMA
from .neighborhood import Neighborhood
from .stem_geometry import SpatialObservation
from .stem_features import LocalPointAggregation
from .measurement import current_encoding, geometry_encoding, phase


class TokenSet(NamedTuple):
    """Aligned compressed token bank, with a leading object dimension.

    features [B,T,C], xyz [B,T,3] (FP32), mask [B,T] (bool), and both
    index banks [B,T] (int64) refer to the same ordered token slots.
    Mask, not a coordinate/feature value or an index of zero, determines
    validity. Produced padding is zero in all other fields.

    source_indices refer to the immediately preceding token bank (identity
    at Stem). input_indices retain the actual original anchor row in the
    same object across levels for geometry diagnostics. Neither index
    selects features or denotes all leaf members;
    after compression, xyz is a learned member centroid, not necessarily
    the coordinate at either recorded identity.
    """
    features: torch.Tensor
    xyz: torch.Tensor
    mask: torch.Tensor
    source_indices: torch.Tensor
    input_indices: torch.Tensor


def _run(module, *args, enabled: bool):
    # Callers resolve the runtime gate once before selecting residual or
    # chunk replay. Frozen children can still propagate upstream gradients.
    if enabled:
        return checkpoint(module, *args, use_reentrant=False, preserve_rng_state=True)
    return module(*args)


def _query_kwargs(compute):
    return dict(query_chunk=compute["knn_query_chunk"],
                distance_mode=compute["knn_distance_mode"])


def _same_geometry(tokens, max_k, compute):
    if max_k == 0:
        return None
    # KNN selection itself is static; its selected edge geometry must
    # retain the coordinate adjoint after a learned position update.
    return Neighborhood.same_set(tokens.xyz, tokens.mask, max_neighbors=max_k,
                                 cache_static_messages=True, **_query_kwargs(compute))


def _cross_geometry(xyz, mask, members, max_k, compute):
    layout = members.layout
    return Neighborhood(xyz, mask, members.xyz, layout.mask, layout.center_indices,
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
    """Same-set GC or cross-set GC with a complete member feature skip."""
    def __init__(self, in_dim, out_dim, neighbors, gc, scale, *, cross_set=False):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.gc = GeometryConvolution(in_dim, out_dim, neighbors, gc)
        # A reducing transition first pools all members with learned
        # weights. Its GC reads local edges about the resulting position
        # and the real selected center's feature identity.
        self.aggregation = LocalTokenAggregation(in_dim, gc) if cross_set else None
        self.skip = nn.Linear(in_dim, out_dim) if cross_set else nn.Identity()
        self.cross_set = cross_set
        self.scale = LayerScale(out_dim, scale)

    def _residual(self, x, geometry, message_chunk, checkpoint_chunks, members):
        x = zero_invalid(x, geometry.source_mask)
        skip_input = members if self.cross_set else x
        y = self.skip(skip_input) + self.scale(self.gc(
            self.norm(x), geometry, message_chunk=message_chunk,
            checkpoint_chunks=checkpoint_chunks))
        return zero_invalid(y, geometry.anchor_mask)

    def forward(self, x, geometry, message_chunk, *,
                members: AggregatedMembers | None = None, use_checkpoint=False):
        # The member aggregation and discrete geometry construction are
        # outside GC replay; their outputs carry live feature/position
        # adjoints into this residual.
        if self.cross_set != (members is not None):
            raise ValueError("cross-set GC requires its learned member aggregation")
        pooled = None
        if members is not None:
            layout = members.layout
            if (layout.source_mask is not geometry.source_mask
                    or layout.mask is not geometry.anchor_mask
                    or not torch.equal(members.xyz, geometry.anchor_xyz)
                    or not torch.equal(layout.center_indices, geometry.center_indices)):
                raise ValueError("aggregation and GC must share target positions and identities")
            pooled = members.features
        replay = checkpoint_allowed(use_checkpoint)
        split = replay and _checkpoint_static_chunks(geometry, message_chunk)
        return _run(self._residual, x, geometry, message_chunk, split, pooled,
                    enabled=replay and not split)


class _SharedEncoderAttention:
    """One forward's immutable key preparation for one ordered anchor set.

    This holder is orchestration-only: checkpoint frames receive the layout,
    never the mutable holder. Feature tensors, K/V and learned pairwise bias
    are not cached. Budget-eligible directed descriptors (including live
    geometry) or static distance blocks can accompany the layout. Different
    compressed sets get different holders; equal-capacity stages share the
    same coordinate/mask objects and their native geometry graph.
    """

    def __init__(self, spatial_users: int):
        self.spatial_users = spatial_users
        self._pairs_attempted = False
        self.xyz = self.mask = None
        self.layout: AttentionKeyLayout | None = None
        self.mask_only: AttentionKeyLayout | None = None

    def layout_for(self, xyz, mask, *, spatial_bias: bool,
                   query_chunk: int) -> AttentionKeyLayout:
        if spatial_bias and not self.spatial_users:
            raise ValueError("encoder attention preparation is missing planned spatial coordinates")
        if self.layout is None:
            self.xyz, self.mask = xyz, mask
            self.layout = prepare_attention_keys(
                xyz, mask, spatial_bias=bool(self.spatial_users))
            self.mask_only = (self.layout._replace(positions=None)
                              if self.spatial_users else self.layout)
        elif xyz is not self.xyz or mask is not self.mask:
            raise ValueError("encoder attention preparation belongs to a different anchor set")
        # Build bounded geometry lazily at the first biased consumer,
        # outside its residual checkpoints, only for repeated biased reads.
        # A no-bias block must not retain these arrays in its checkpoint.
        if spatial_bias and self.spatial_users > 1 and not self._pairs_attempted:
            pairs = _prepare_encoder_attention_pairs(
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

        def stack(count):
            return nn.ModuleList(GeometryConvolution(dim, dim, self.neighbors, gc)
                                 for _ in range(count))

        scale = cfg["layer_scale_init"]
        if self.local_active:
            self.local_norm = nn.LayerNorm(dim)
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
            self.global_norm = nn.LayerNorm(dim)
            self.pre_gc = stack(cfg["attention_pre_conv_layers"])
            self.attention = SpatialAttention(dim, dim, cfg["heads"], cfg["global_attention"])
            self.post_gc = stack(cfg["attention_post_conv_layers"])
            self.global_gate = GroupResidualGate(dim, cfg["global_gate"])
            self.global_scale = LayerScale(dim, scale)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, cfg["ffn"])
        self.ffn_scale = LayerScale(dim, scale)
        self.dropout = nn.Dropout(cfg["dropout"])
        self.drop_path = DropPath(drop_path)

        # Plan from the branches actually registered above. In particular,
        # a CA/EMA-only local branch can still require a KNN for its gate,
        # and independent EMA banks may use a different K from the main GC.
        self._local_gc_users = (
            len(self.local_gc) + (sum(len(bank) for bank in self.ema.geometry)
                                  if self.ema.enabled else 0)
            if self.local_active else 0)
        self._global_gc_users = (len(self.pre_gc) + len(self.post_gc)
                                 if self.global_active else 0)
        self.same_max_k = max(
            (max(layer.neighbors) for layer in self.modules()
             if isinstance(layer, GeometryConvolution)), default=0)
        if self.local_active and self.local_gate is not None:
            self._local_gate_k = max(self.neighbors)
            self.same_max_k = max(self.same_max_k, self._local_gate_k)

    def _residual(self, x, update, scale, mask):
        # DropPath draws independently for each residual invocation.
        # In particular, do not feed discarded updates to LayerScale's
        # multiply (its parameter gradient would see 0 * NaN/Inf).
        update = zero_invalid(update, mask)
        return zero_invalid(x + scale(self.drop_path(self.dropout(update))), mask)

    def _local_residual(self, x, mask, geometry, message_chunk,
                        checkpoint_parts=False):
        # For live coordinates, keep reused geometry inside this exact
        # residual/replay invocation, never on the shared encoder bank.
        if self._local_gc_users + int(self.local_gate is not None) > 1:
            geometry = geometry.residual_view()
        normalized = zero_invalid(self.local_norm(x), mask)
        local = _stack(self.local_gc, normalized, geometry, message_chunk,
                       checkpoint_chunks=checkpoint_parts)
        local = self.ca(local, mask)
        local = self.ema(local, mask, geometry, message_chunk=message_chunk,
                         checkpoint_chunks=checkpoint_parts)
        if self.local_gate is not None:
            # Only the largest-K density and RMS enter the local gate.
            # Reuse that scale if a GC has prepared it; in a gate-only
            # branch do not construct the unused smaller-scale statistics.
            stat = geometry.local_gate_features(
                self._local_gate_k, radius_factor=self.gc_radius_factor,
                use_eigenvalues=self.gc_use_eigenvalues, message_chunk=message_chunk)
            logits = self.local_gate(torch.cat((normalized, stat), dim=-1),
                                     valid=mask)
            with fp32(logits):
                gate = torch.sigmoid(logits.float())
            local = local * gate.to(local.dtype)
        return self._residual(x, local, self.local_scale, mask)

    def _global_attention(self, a, xyz, mask, attention_chunk, attention_keys=None):
        return self.attention(a, xyz, mask, a, xyz, mask,
                              query_chunk=attention_chunk, key_layout=attention_keys)

    def _global_residual(self, x, xyz, mask, geometry, message_chunk, attention_chunk,
                         checkpoint_parts=False, attention_keys=None):
        if self._global_gc_users > 1:
            geometry = geometry.residual_view()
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
            split_local = split and bool(self._local_gc_users)
            x = _run(self._local_residual, x, mask, geometry, message_chunk,
                     split_local, enabled=use_checkpoint and not split_local)
        if self.global_active:
            split_global = split and bool(self._global_gc_users)
            x = _run(self._global_residual, x, xyz, mask, geometry,
                     message_chunk, attention_chunk, split_global, attention_keys,
                     enabled=use_checkpoint and not split_global)
        return _run(self._ffn_residual, x, mask, enabled=use_checkpoint)


class Stem(nn.Module):
    """Learn from every raw record, then refine the compressed anchor bank."""
    def __init__(self, model_cfg):
        super().__init__()
        cfg = model_cfg["stem"]
        self.tokens = cfg["tokens"]
        self.dim = cfg["dim"]
        self.neighbors = tuple(cfg["neighbors"])
        self.aggregation = LocalPointAggregation(cfg["input_projection_dim"], self.dim)
        gc = effective_module_gc(model_cfg, "stem")
        self.rest = nn.ModuleList(GCResidual(cfg["dim"], cfg["dim"], self.neighbors,
                                             gc, cfg["layer_scale_init"])
                                  for _ in range(cfg["conv_layers"] - 1))
        self.same_max_k = max(self.neighbors) if len(self.rest) else 0

    def _pack_tokens(self, observation: SpatialObservation,
                     features: torch.Tensor) -> TokenSet:
        """Publish one aligned token per nonempty leaf, then pad capacity.

        The aggregation row order is the bound partition's leaf order.
        Use the very same observation (not another XYZ argument or a
        second anchor selection) for the corresponding real positions
        and original row indices. No raw points are padded or uploaded.
        """
        anchors = observation.partition.anchor_indices
        j = anchors.numel()
        if (not 1 <= j <= self.tokens
                or features.shape != (j, self.dim)
                or features.dtype != torch.float32):
            raise RuntimeError("Stem aggregation must return one FP32 feature of configured width per leaf")

        device = features.device
        # Coordinates come from the actual CPU FP32 observation. They
        # remain FP32 even inside BF16 autocast, independently of feature
        # precision in later network layers. Gather only real anchors.
        positions = observation.xyz.index_select(0, anchors).to(device=device)
        input_indices = anchors.to(device=device, copy=True)
        pad = self.tokens - j
        if pad:
            # Concatenation retains the live feature adjoint. No bias or
            # point MLP is applied to fake members of empty leaves.
            features = torch.cat((features, features.new_zeros(pad, self.dim)))
            positions = torch.cat((positions, positions.new_zeros(pad, 3)))
            input_indices = torch.cat((input_indices, input_indices.new_zeros(pad)))
        mask = (torch.arange(self.tokens, device=device) < j).unsqueeze(0)
        return TokenSet(features.unsqueeze(0), positions.unsqueeze(0), mask,
                        _identity_indices(mask), input_indices.unsqueeze(0))

    def forward(self, xyz, *, compute, downstream_max_k=0, use_checkpoint=False):
        """Encode one complete CPU FP32 [N,3] object; N is not a capacity."""
        point_chunk = compute["stem_point_chunk"]
        with phase("stem.static_geometry", device_time=False):
            observation = SpatialObservation(xyz, self.tokens, point_chunk=point_chunk)
        observer = current_encoding()
        if observer is not None:
            observer.observe_stem_layout(observation)
        # The reduction owns its bounded first-order replay. Do not wrap
        # the raw-observation scan in an outer activation checkpoint.
        with phase("stem.point_aggregation"):
            features = self.aggregation(observation, point_chunk=point_chunk)
        tokens = self._pack_tokens(observation, features)
        # No full raw bank on the GPU. The reduction's saved tensors keep
        # the static CPU layout alive only when its backward needs it.
        del observation
        same = _same_geometry(tokens, max(self.same_max_k, downstream_max_k), compute)
        x = tokens.features
        chunk = compute["geometry_message_chunk"]
        for layer in self.rest:
            x = layer(x, same, chunk, use_checkpoint=use_checkpoint)
        tokens = tokens._replace(features=x)
        if observer is not None:
            observer.observe_token_level(tokens)
        return tokens, same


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
        self.blocks = nn.ModuleList(GRCBlock(cfg, p) for p in probabilities)
        self.same_max_k = max(
            max(self.neighbors) if self.transition_rest else 0,
            max((block.same_max_k for block in self.blocks), default=0))
        self._attention_users = sum(block.global_active for block in self.blocks)
        self._spatial_attention_users = sum(
            block.global_active and block.attention.bias is not None
            for block in self.blocks)

    def forward(self, tokens, same, *, same_max_k, compute,
                use_checkpoint, attention_preparation=None):
        x, xyz, mask = tokens.features, tokens.xyz, tokens.mask
        chunk = compute["geometry_message_chunk"]
        compression = None
        if self.cross_set:
            centers, target_mask = select_token_centers(xyz, mask, self.capacity)
            compression = prepare_token_compression(
                xyz, mask, centers, target_mask, **_query_kwargs(compute))
            members = self.transition.aggregation(x, xyz, compression)
            cross = _cross_geometry(xyz, mask, members, max(self.neighbors), compute)
            x = self.transition(x, cross, chunk, members=members,
                                use_checkpoint=use_checkpoint)
            input_indices = gather_tokens(tokens.input_indices[..., None],
                                          compression.center_indices).squeeze(-1)
            tokens = TokenSet(x, members.xyz, compression.mask,
                              compression.center_indices,
                              input_indices.masked_fill(~compression.mask, 0))
            same = _same_geometry(tokens, same_max_k, compute)
            for layer in self.transition_rest:
                x = layer(x, same, chunk, use_checkpoint=use_checkpoint)
        else:
            # Identity-width transitions need only one mask; a learned
            # width projection also masks its bias on invalid rows.
            x = self.transition(zero_invalid(x, mask))
            if not isinstance(self.transition, nn.Identity):
                x = zero_invalid(x, mask)
            tokens = tokens._replace(source_indices=_identity_indices(mask))
        # Coordinates and masks are fixed after the transition, including
        # when a same-capacity stage changes feature width. Build only if
        # there is a real repeated consumer; stand-alone single-block calls
        # retain SpatialAttention's self-contained preparation.
        attention_keys = None
        if self._attention_users:
            if attention_preparation is None and self._attention_users > 1:
                attention_preparation = _SharedEncoderAttention(self._spatial_attention_users)
            if attention_preparation is not None:
                attention_keys = attention_preparation.layout_for(
                    tokens.xyz, tokens.mask, spatial_bias=bool(self._spatial_attention_users),
                    query_chunk=compute["attention_query_chunk"])
        for block in self.blocks:
            x = block(x, tokens.xyz, tokens.mask, same, chunk,
                      compute["attention_query_chunk"], use_checkpoint=use_checkpoint,
                      attention_keys=attention_keys)
        tokens = tokens._replace(features=x)
        observer = current_encoding()
        if observer is not None:
            observer.observe_token_level(tokens, compression)
        return tokens, same


class _TokenSetPlan(NamedTuple):
    """Immutable consumer counts for one contiguous equal-capacity set."""
    max_neighbors: int = 0
    attention_users: int = 0
    spatial_users: int = 0

    def include(self, stage: EncoderStage):
        return _TokenSetPlan(max(self.max_neighbors, stage.same_max_k),
                           self.attention_users + stage._attention_users,
                           self.spatial_users + stage._spatial_attention_users)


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
        # Capacities are non-increasing by config. Each capacity denotes
        # one ordered token set in this forward, including zero-depth
        # stages and feature-width-only transitions.
        plans = {capacity: _TokenSetPlan()}
        for cfg in stages:
            probs = [enc["drop_path_max"] * (i / max(1, total-1))
                     for i in range(ordinal, ordinal + cfg["depth"])]
            stage = EncoderStage(cfg, capacity, dim, probs)
            self.stages.append(stage)
            ordinal += cfg["depth"]
            capacity, dim = cfg["tokens"], cfg["channels"]
            plans[capacity] = plans.get(capacity, _TokenSetPlan()).include(stage)
        self.stem_max_neighbors = plans[stem_capacity].max_neighbors
        self._stage_plans = tuple(plans[s.capacity] for s in self.stages)

    def forward(self, stem_tokens, stem_geometry, *, compute, use_checkpoint=False):
        tokens, same = stem_tokens, stem_geometry
        # The externally supplied Stem bank is checked once. Subsequent
        # reducing stages construct their planned neighborhood themselves;
        # equal-capacity stages cannot change its ordered tokens.
        if self.stem_max_neighbors and (
                same is None or same.max_neighbors < self.stem_max_neighbors):
            raise ValueError("Stem did not prepare the planned same-set maximum K")
        outputs = []
        attention_preparation = None
        for i, (stage, plan) in enumerate(zip(self.stages, self._stage_plans)):
            if i == 0 or stage.cross_set:
                attention_preparation = (
                    _SharedEncoderAttention(plan.spatial_users)
                    if plan.attention_users > 1 else None)
            tokens, same = stage(tokens, same, same_max_k=plan.max_neighbors,
                                 compute=compute,
                                 use_checkpoint=use_checkpoint,
                                 attention_preparation=attention_preparation)
            outputs.append(tokens)
        return tuple(outputs)


def encode_observation_levels(stem, encoder, xyz, *, compute, use_checkpoint=False):
    """Shared orchestration without merging the Stem and Encoder parameter groups."""
    with geometry_encoding():
        stem_tokens, geometry = stem(xyz, compute=compute,
                                     downstream_max_k=encoder.stem_max_neighbors,
                                     use_checkpoint=use_checkpoint)
        return encoder(stem_tokens, geometry, compute=compute,
                       use_checkpoint=use_checkpoint)
