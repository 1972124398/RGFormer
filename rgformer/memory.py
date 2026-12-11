"""Observation/Structure memory interfaces and multilevel fusion (DESIGN §3.4).

Only actual Encoder stages contribute to Observation Memory. The fine
and coarse source banks each have a complete member reduction; anchors
select group identities, not which features survive. Every other level
also supplies its full source membership to the fine bank. Only empty
cross-level groups read local interpolation context. Discrete identities
and ownership are fixed within a forward; pooled positions, member scores,
interpolation weights, projections and fusion remain live. No persistent
sample cache.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ._activation_checkpoint import checkpoint_allowed
from .attention import AttentionKeyLayout
from ._precision import fp32
from .components import (MLP, fp32_weighted_sum, gather_tokens,
                         masked_softmax, zero_invalid)
from .compression import (CrossLevelAggregation, CrossLevelMembers,
                          LocalTokenAggregation, prepare_cross_level_members,
                          prepare_token_compression, select_token_centers)
from .measurement import current_encoding
from .geometry import stable_spatial_norm, _TINY_DISTANCE, _TINY_DISTANCE_SCALE
from .neighborhood import _prepare_token_knn, _query_knn_chunk


class MemoryBank(NamedTuple):
    features: torch.Tensor  # [B,M,D], learned, no detach
    xyz: torch.Tensor       # [B,M,3], FP32; continuous for structure
    mask: torch.Tensor      # [B,M], bool


class MemoryBanks(NamedTuple):
    """The two unprojected banks produced by the shared observation encoder."""
    observation: MemoryBank
    structure: MemoryBank


class LayerMemoryKV(NamedTuple):
    structure: tuple[torch.Tensor, torch.Tensor]
    observation: tuple[torch.Tensor, torch.Tensor]


class Memory(NamedTuple):
    """Immutable per-sequence banks, independent layer K/V and shared key layouts.

    The optional defaults preserve direct three-argument construction.
    The production Decoder prepares both layouts once during encoding.
    """
    observation: MemoryBank
    structure: MemoryBank
    layer_kv: tuple[LayerMemoryKV, ...]
    observation_keys: AttentionKeyLayout | None = None
    structure_keys: AttentionKeyLayout | None = None


class Interpolation(NamedTuple):
    """Compact context reads, in ordered (object, target slot) order."""
    rows: torch.Tensor      # [R,2], real object and fine slot indices
    indices: torch.Tensor   # [R,K], source indices local to each object
    weights: torch.Tensor   # [R,K], FP32, live for learned coordinates
    valid: torch.Tensor     # [B,Q], true iff this slot reads context


class _InverseDistanceWeights(torch.autograd.Function):
    """FP32 normalized inverse distance with a stable first-order VJP.

    For a positive-distance row, w_i = (1/d_i) / sum_j(1/d_j).
    Its distance adjoint is w_i * (sum_j(w_j*g_j) - g_i) / d_i.
    Center the incoming cotangent at a real maximum-weight neighbor
    before forming the weighted mean. Constant cotangents then cancel
    exactly, even where reciprocal distances exceed the FP32 range.
    The exact-zero branch has constant weights and zero distance VJP.\n    The public weights and distance adjoints are FP32; the centered\n    VJP arithmetic uses FP64 until its final conversion.
    """

    @staticmethod
    def forward(ctx, d, valid):
        with fp32(d):
            zero = valid & (d == 0)
            selected = torch.where(zero.any(dim=-1, keepdim=True), zero, valid)
            positive = selected & ~zero
            safe_d = torch.where(positive, d, 1.0)
            minimum = safe_d.masked_fill(~selected, torch.inf).amin(
                dim=-1, keepdim=True).masked_fill(~selected.any(-1, keepdim=True), 0)
            # The numerator is a common scale, not a learned quantity.
            # Raise tiny denominators and numerators by the same exact
            # power of two; never add an epsilon or floor the distance.
            scale = torch.ones_like(safe_d).masked_fill(
                safe_d < _TINY_DISTANCE, _TINY_DISTANCE_SCALE)
            raw = ((minimum * scale) / (safe_d * scale)).masked_fill(~selected, 0)
            weights = raw / raw.sum(dim=-1, keepdim=True).clamp_min(1.0)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(d, weights, positive)
        return weights

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_weights):
        d, weights, positive = ctx.saved_tensors
        with fp32(d):
            # A difference of finite FP32 cotangents can overflow FP32;
            # a tiny weighted numerator can also round to zero before
            # division by a tiny positive distance. With finite FP32
            # inputs the complete centered expression fits in FP64.
            # Convert only its final distance adjoint back to FP32.
            g, w = grad_weights.double(), weights.double()
            reference = g.gather(-1, weights.argmax(-1, keepdim=True))
            centered = (g - reference).masked_fill(~positive, 0)
            mean = (w * centered).sum(dim=-1, keepdim=True)
            numerator = (w * (mean - centered)).masked_fill(~positive, 0)
            safe_d = torch.where(positive, d, 1.0).double()
            grad_d = (numerator / safe_d).float()
        return grad_d, None


def prepare_interpolation(anchor_xyz, anchor_mask, source_xyz, source_mask, *,
                          neighbors: int, query_chunk: int, distance_mode: str):
    """Prepare only real context rows, without GC radius/statistics.

    Resolve the shared KNN backend on the original ordered bank capacities,
    then compact the actual requested rows of each independent object.
    Stable source identities and all-real-pair failure checks are unchanged.
    Interpolation weights use the final selected live FP32 coordinates,
    not the detached distance key. No occupied fine slot or absent source
    needs a distance query, index/weight row, or saved coordinate graph.
    """
    source, anchors, k, mode = _prepare_token_knn(
        source_xyz, source_mask, anchor_xyz, anchor_mask,
        neighbors=neighbors, query_chunk=query_chunk, distance_mode=distance_mode)
    with fp32(source):
        valid = anchor_mask & source_mask.any(dim=-1, keepdim=True)
        rows = valid.nonzero(as_tuple=False)
        count = rows.shape[0]
        indices = torch.empty((count, k), dtype=torch.long, device=anchors.device)
        weights = torch.empty((count, k), dtype=torch.float32, device=anchors.device)
        if count == 0:
            return Interpolation(rows, indices, weights, valid)

        # Rows are ordered by object, then by original fine slot. Do not
        # replicate the source bank for each query or pool across objects.
        # The production model processes one object; support independent
        # multi-object calls as well, with one host count transfer.
        counts = [count] if source.shape[0] == 1 else valid.sum(1).tolist()
        failures = []
        offset = 0
        for b, n in enumerate(counts):
            end = offset + n
            for start in range(offset, end, query_chunk):
                stop = min(start + query_chunk, end)
                slots = rows[start:stop, 1]
                query = anchors[b:b+1].index_select(1, slots)
                query_valid = valid[b:b+1].index_select(1, slots)
                src, sm = source[b:b+1], source_mask[b:b+1]
                idx, _, edge_valid, failed = _query_knn_chunk(
                    query, src, query_valid, sm, k, distance_mode=mode)
                delta = (gather_tokens(src, idx) - query[..., None, :]).masked_fill(
                    ~edge_valid[..., None], 0)
                d = stable_spatial_norm(delta)
                failures.append(failed | (~torch.isfinite(d) & edge_valid).any())
                indices[start:stop] = idx.squeeze(0)
                weights[start:stop] = _InverseDistanceWeights.apply(d, edge_valid).squeeze(0)
            offset = end
        if torch.stack(failures).any().item():
            raise FloatingPointError("non-finite FP32 observation interpolation distance")
        return Interpolation(rows, indices, weights, valid)


def interpolate_features(features, source_mask, plan: Interpolation, *, message_chunk: int):
    """Read only packed context rows, then restore their actual fine slots.

    Every source and target belongs to the same object. Invalid or zero-
    weight lanes are cleared before multiplication, including NaN storage
    at a safe index. The rest of the fine bank receives no context value.
    """
    if message_chunk < 1:
        raise ValueError("interpolation message_chunk must be positive")
    outputs = []
    for start in range(0, plan.rows.shape[0], message_chunk):
        stop = min(start + message_chunk, plan.rows.shape[0])
        batch = plan.rows[start:stop, :1]
        idx = plan.indices[start:stop]
        w = plan.weights[start:stop]
        active = source_mask[batch, idx] & (w != 0)
        values = features[batch, idx].masked_fill(~active[..., None], 0)
        outputs.append(fp32_weighted_sum(w, values))
    # An empty reader set still has the ordinary zero feature adjoint,
    # without touching real or padded values.
    channels = features.shape[-1]
    compact = (torch.cat(outputs, dim=0) if outputs
               else features[:, :0, :].reshape(0, channels).float())
    b, q = plan.valid.shape
    flat_rows = plan.rows[:, 0] * q + plan.rows[:, 1]
    out = compact.new_zeros((b * q, channels)).index_copy(0, flat_rows, compact)
    return out.reshape(b, q, channels)


class CrossLevelPlan(NamedTuple):
    members: CrossLevelMembers
    context: Interpolation | None


class ObservationMemory(nn.Module):
    """Fine multilevel fusion and independent full-member coarse projection.

    Capacity describes output slots, never a number of plates. The
    designated fine/coarse stages own the respective spatial references.
    Each valid source row belongs to one real target in its own bank.
    Other stages contribute to fine fusion, not to coarse geometry.
    """
    def __init__(self, model_cfg: dict):
        super().__init__()
        cfg = model_cfg["memory"]
        stages = model_cfg["encoder"]["stages"]
        self.stage_count = len(stages)
        self.fine_source_stage = cfg["fine_source_stage"] % self.stage_count
        self.coarse_source_stage = cfg["coarse_source_stage"] % self.stage_count
        self.fine_tokens = cfg["fine_tokens"]
        self.coarse_tokens = cfg["coarse_tokens"]
        self.neighbors = cfg["interpolation_neighbors"]
        # Use the existing geometry-member scoring definition, with
        # independent parameters for the two banks. A source whose
        # configured capacity already fits never needs a score network.
        self.fine_aggregation = self._make_aggregation(
            stages[self.fine_source_stage], self.fine_tokens, model_cfg["gc"])
        self.coarse_aggregation = self._make_aggregation(
            stages[self.coarse_source_stage], self.coarse_tokens, model_cfg["gc"])
        dim = cfg["dim"]
        self.stage_projections = nn.ModuleList(nn.Linear(s["channels"], dim) for s in stages)
        # Each non-fine level learns its own member scores even when two
        # Encoder stages share the same ordered geometry.
        self.stage_aggregations = nn.ModuleList(
            None if i == self.fine_source_stage else CrossLevelAggregation(dim, model_cfg["gc"])
            for i in range(self.stage_count))
        self.coarse_projection = nn.Linear(stages[self.coarse_source_stage]["channels"], dim)
        self.fusion = MLP(dim * self.stage_count, cfg["fusion_hidden_dims"],
                          self.stage_count, act=cfg["activation"], dropout=cfg["dropout"])
        self.type_embedding = nn.Parameter(torch.empty(2, dim))
        nn.init.normal_(self.type_embedding, std=0.02)
        self.output_norm = nn.LayerNorm(dim) if cfg["output_norm"] else nn.Identity()

    @staticmethod
    def _make_aggregation(stage, capacity, gc):
        if capacity >= stage["tokens"]:
            return None
        return LocalTokenAggregation(stage["channels"], gc)

    @staticmethod
    def _prepare_source_plan(source, capacity, aggregation, *, compute):
        """Select real seeds and bind complete ownership outside replay."""
        indices, mask = select_token_centers(source.xyz, source.mask, capacity)
        layout = None
        if aggregation is None:
            if source.xyz.shape[1] > capacity:
                raise ValueError("observation source exceeds its configured capacity")
        else:
            layout = prepare_token_compression(
                source.xyz, source.mask, indices, mask,
                query_chunk=compute["knn_query_chunk"],
                distance_mode=compute["knn_distance_mode"])
        return indices, mask, layout

    @staticmethod
    def _reduce_source(source, capacity, aggregation, *,
                       compute, use_checkpoint, plan=None):
        """Use all source members; publish the live centroid, not the seed.

        A supplied plan belongs to the exact same source xyz/mask and
        capacity, but its learned features/weights are never shared.
        Without a scorer, the real rows are singleton gathers.
        """
        if plan is None:
            plan = ObservationMemory._prepare_source_plan(
                source, capacity, aggregation, compute=compute)
        indices, mask, layout = plan
        if aggregation is None:
            xyz = zero_invalid(gather_tokens(source.xyz, indices), mask)
            values = zero_invalid(gather_tokens(source.features, indices), mask)
        else:
            if checkpoint_allowed(use_checkpoint):
                members = checkpoint(aggregation, source.features, source.xyz, layout,
                                     use_reentrant=False, preserve_rng_state=True)
            else:
                members = aggregation(source.features, source.xyz, layout)
            xyz, values = members.xyz, members.features
        return MemoryBank(values, xyz, mask)

    def _fuse(self, features, fine_values, coarse_values,
              output_mask, plans, message_chunk):
        fine_mask, _ = output_mask.split(
            (self.fine_tokens, self.coarse_tokens), dim=1)
        contributions, valid = [], []
        for projection, aggregation, bank, plan in zip(
                self.stage_projections, self.stage_aggregations, features, plans):
            if plan is None:
                # All members of the designated fine source have already
                # been reduced into its own live target features/positions.
                # No finite-K interpolation can replace this contribution.
                x = zero_invalid(projection(fine_values), fine_mask)
                level_mask = fine_mask
            else:
                # Project each real source once. An absent fine bank has
                # no readers, even when this level contains valid tokens.
                active = plan.members.source_mask
                projected = zero_invalid(projection(zero_invalid(bank, active)), active)
                x = aggregation(projected, plan.members)
                level_mask = plan.members.valid
                # Interpolation is only a distinct context read for fine
                # slots with no assigned member. It cannot overwrite or
                # dilute an occupied group's full-source value.
                if plan.context is not None:
                    context = interpolate_features(
                        projected, active, plan.context, message_chunk=message_chunk)
                    x = torch.where(level_mask[..., None], x, context)
                    level_mask = level_mask | plan.context.valid
            contributions.append(x)
            valid.append(level_mask)
        level_mask = torch.stack(valid, dim=-1)
        # Only rows with at least one valid level have a fusion contribution.
        # A zero concatenation is not enough: biased hidden affines can
        # produce ignored non-finite activations and poison backward.
        # The exact-source gather and each interpolation already clear
        # their invalid levels. Reuse the concatenation as a stage view
        # instead of allocating a second FP32 stack of the same features.
        fusion_input = torch.cat(contributions, dim=-1)
        logits = self.fusion(fusion_input, valid=level_mask.any(dim=-1))
        weights = masked_softmax(logits, level_mask)
        fine = fp32_weighted_sum(
            weights, fusion_input.unflatten(-1, (self.stage_count, -1)))
        coarse = self.coarse_projection(coarse_values)
        fine = fine + self.type_embedding[0]
        coarse = coarse + self.type_embedding[1]
        # Type/Linear biases are meaningful only on real tokens. LayerNorm
        # saves its input statistics for backward, so clearing only its
        # output cannot isolate a non-finite statistic on padding.
        combined = zero_invalid(torch.cat((fine, coarse), dim=1), output_mask)
        return zero_invalid(self.output_norm(combined), output_mask)

    def _prepare_cross_level_plan(self, stage, fine, compute):
        members = prepare_cross_level_members(
            stage.xyz, stage.mask, fine.xyz, fine.mask,
            query_chunk=compute["knn_query_chunk"],
            distance_mode=compute["knn_distance_mode"])
        empty = fine.mask & ~members.valid & members.source_mask.any(-1, keepdim=True)
        context = None
        if bool(empty.any()):
            context = prepare_interpolation(
                fine.xyz, empty, stage.xyz, members.source_mask,
                neighbors=self.neighbors,
                query_chunk=compute["knn_query_chunk"],
                distance_mode=compute["knn_distance_mode"])
        return CrossLevelPlan(members, context)

    def _prepare_cross_level_plans(self, levels, fine, compute):
        """Reuse geometry only for the identical ordered source bank.

        The fine source already has its own complete member reduction.
        Other stages share discrete ownership and live relative geometry
        only when xyz/mask objects are identical. Their feature projections
        and learned member scoring remain independent. Nothing is cached
        across forwards or retained on the module.
        """
        by_source = {}
        plans = []
        for i, stage in enumerate(levels):
            if i == self.fine_source_stage:
                plans.append(None)
                continue
            key = (id(stage.xyz), id(stage.mask))
            if key not in by_source:
                by_source[key] = self._prepare_cross_level_plan(stage, fine, compute)
            plans.append(by_source[key])
        return tuple(plans)

    def forward(self, levels, *, compute,
                use_checkpoint=False):
        if len(levels) != self.stage_count:
            raise ValueError("observation fusion requires all Encoder stage outputs")
        fine_src = levels[self.fine_source_stage]
        coarse_src = levels[self.coarse_source_stage]
        fine_plan = self._prepare_source_plan(
            fine_src, self.fine_tokens, self.fine_aggregation, compute=compute)
        fine = self._reduce_source(
            fine_src, self.fine_tokens, self.fine_aggregation,
            compute=compute, use_checkpoint=use_checkpoint, plan=fine_plan)
        # Same ordered geometry and capacity imply exactly the same seed
        # identities and ownership, even for different feature-width
        # stages. Do not infer this from value equality or storage alias.
        # Reduction/scoring, centroids and projection remain independent.
        same_plan = (
            fine_src.xyz is coarse_src.xyz and fine_src.mask is coarse_src.mask
            and self.fine_tokens == self.coarse_tokens
            and (self.fine_aggregation is None) == (self.coarse_aggregation is None))
        coarse = self._reduce_source(
            coarse_src, self.coarse_tokens, self.coarse_aggregation,
            compute=compute, use_checkpoint=use_checkpoint,
            plan=fine_plan if same_plan else None)
        del fine_plan
        plans = self._prepare_cross_level_plans(levels, fine, compute)
        # Ownership and interpolation plans are prepared once, outside
        # their respective learned reduction/fusion replay frames.
        xyz = torch.cat((fine.xyz, coarse.xyz), dim=1)
        mask = torch.cat((fine.mask, coarse.mask), dim=1)
        args = (tuple(s.features for s in levels),
                fine.features, coarse.features, mask, plans,
                compute["geometry_message_chunk"])
        if checkpoint_allowed(use_checkpoint):
            features = checkpoint(self._fuse, *args, use_reentrant=False, preserve_rng_state=True)
        else:
            features = self._fuse(*args)
        bank = MemoryBank(features, xyz, mask)
        observer = current_encoding()
        if observer is not None:
            observer.observe_observation_memory(
                bank, fine_capacity=self.fine_tokens,
                fine_source=self.fine_source_stage, coarse_source=self.coarse_source_stage)
        return bank
