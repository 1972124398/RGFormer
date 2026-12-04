"""Observation/Structure memory interfaces and multilevel fusion (DESIGN §3.4).

Only actual Encoder stages contribute to Observation Memory. Sampling and
interpolation geometry are static, whereas all feature projections, fusion
and subsequent reads remain differentiable. No persistent sample cache.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ._activation_checkpoint import checkpoint_allowed
from ._softmax_contraction import softmax_weighted_sum
from .attention import AttentionKeyLayout
from ._precision import fp32
from .components import (MLP, RangeSafeLayerNorm, fp32_weighted_sum, gather_tokens,
                         masked_softmax, zero_invalid)
from .data import derive_seed, sample_batched
from .neighborhood import (_DISTANCE_MODES, _direct_knn_repair_possible,
                           _knn_distances, _knn_topk)
from .geometry import spatial_norm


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
    indices: torch.Tensor   # [B,Q,K], safe zero index for invalid neighbors
    weights: torch.Tensor   # [B,Q,K], FP32 normalized over valid neighbors
    valid: torch.Tensor     # [B,Q], true iff anchor has at least one valid key


@torch.no_grad()
def prepare_interpolation(anchor_xyz, anchor_mask, source_xyz, source_mask, *,
                          neighbors: int, query_chunk: int, distance_mode: str):
    """Chunked cross-level KNN, without GC's radius or geometric statistics.

    Use the shared configured KNN distance query, repairing near-zero
    candidates and representable norms with nonfinite intermediates before
    topk, including close positive-distance ordering and rounded ties
    across its cutoff. Reuse safely refined physical distances and
    recompute ordinary selected relative distances in FP32 for weighting.\n    Zero-distance candidates have equal weight and exclude all positive-\n    distance candidates. Padding cannot contribute.
    """
    if neighbors < 1 or query_chunk < 1:
        raise ValueError("interpolation neighbors and chunk must be positive")
    if distance_mode not in _DISTANCE_MODES:
        raise ValueError("unsupported interpolation distance mode")
    if (anchor_xyz.ndim != 3 or source_xyz.ndim != 3
            or anchor_xyz.shape[-1] != 3 or source_xyz.shape[-1] != 3
            or anchor_xyz.shape[0] != source_xyz.shape[0]
            or anchor_xyz.shape[1] == 0 or source_xyz.shape[1] == 0
            or anchor_mask.shape != anchor_xyz.shape[:2]
            or source_mask.shape != source_xyz.shape[:2]
            or anchor_mask.dtype != torch.bool or source_mask.dtype != torch.bool):
        raise ValueError("invalid interpolation geometry or masks")
    k = min(neighbors, source_xyz.shape[1])
    with fp32(source_xyz):
        source = zero_invalid(source_xyz.float(), source_mask)
        anchors = zero_invalid(anchor_xyz.float(), anchor_mask)
        repair_direct = _direct_knn_repair_possible(anchors, source, distance_mode)
        indices, weights, level_valid, failures = [], [], [], []
        for start in range(0, anchors.shape[1], query_chunk):
            stop = min(start + query_chunk, anchors.shape[1])
            query = anchors[:, start:stop]
            query_valid = anchor_mask[:, start:stop]
            distance = _knn_distances(query, source, query_valid, source_mask,
                                      distance_mode=distance_mode, repair_direct=repair_direct)
            failures.append((~torch.isfinite(distance) & source_mask[:, None, :]
                             & query_valid[..., None]).any())
            selected, idx, refined = _knn_topk(
                distance, query, source, query_valid, source_mask, k,
                distance_mode=distance_mode)
            valid = gather_tokens(source_mask[..., None], idx).squeeze(-1) & query_valid[..., None]
            idx = idx.masked_fill(~valid, 0)
            delta = (gather_tokens(source, idx) - query[..., None, :]).masked_fill(
                ~valid[..., None], 0)
            d = torch.where(refined & valid, selected, spatial_norm(delta))
            failures.append((~torch.isfinite(d) & valid).any())
            zero = valid & (d == 0)
            positive = valid & (d > 0)
            has_zero = zero.any(dim=-1, keepdim=True)
            # Normalize inverse distances using min(d)/d rather than 1/d,
            # avoiding overflow for tiny positive distances. Never divide
            # by zero, including the all-empty and coincident-point cases.
            minimum = d.masked_fill(~positive, torch.inf).amin(dim=-1, keepdim=True)
            minimum = torch.where(positive.any(dim=-1, keepdim=True), minimum, 0.0)
            safe_d = torch.where(positive, d, 1.0)
            inverse = (minimum / safe_d).masked_fill(~positive, 0.0)
            raw = torch.where(has_zero, zero.float(), inverse)
            total = raw.sum(dim=-1, keepdim=True)
            w = raw / torch.where(total > 0, total, 1.0)
            indices.append(idx)
            weights.append(w)
            level_valid.append(valid.any(dim=-1))
        if torch.stack(failures).any().item():
            raise FloatingPointError("non-finite FP32 observation interpolation distance")
        return Interpolation(torch.cat(indices, dim=1), torch.cat(weights, dim=1),
                             torch.cat(level_valid, dim=1))


def interpolate_features(features, source_mask, plan: Interpolation, *, message_chunk: int):
    """FP32 weighted reduction with gradients to every selected feature."""
    if message_chunk < 1:
        raise ValueError("interpolation message_chunk must be positive")
    safe = zero_invalid(features, source_mask)
    outputs = []
    for start in range(0, plan.indices.shape[1], message_chunk):
        stop = min(start + message_chunk, plan.indices.shape[1])
        w = plan.weights[:, start:stop]
        with fp32(features):
            values = gather_tokens(safe, plan.indices[:, start:stop]).float()
            # Safe-index placeholders and unselected zero-weight candidates
            # are not part of the sum, even if their stored values are NaN.
            values = values.masked_fill(w[..., None] == 0, 0)
            outputs.append(fp32_weighted_sum(w, values))
    return zero_invalid(torch.cat(outputs, dim=1), plan.valid)


class ObservationMemory(nn.Module):
    """Fine multilevel fusion and independent coarse projection."""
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
        dim = cfg["dim"]
        self.stage_projections = nn.ModuleList(nn.Linear(s["channels"], dim) for s in stages)
        self.coarse_projection = nn.Linear(stages[self.coarse_source_stage]["channels"], dim)
        self.fusion = MLP(dim * self.stage_count, cfg["fusion_hidden_dims"],
                          self.stage_count, act=cfg["activation"], dropout=cfg["dropout"])
        self.type_embedding = nn.Parameter(torch.empty(2, dim))
        nn.init.normal_(self.type_embedding, std=0.02)
        self.output_norm = RangeSafeLayerNorm(dim) if cfg["output_norm"] else nn.Identity()

    def _fuse(self, features, masks, fine_indices, fine_mask, coarse_indices,
              coarse_mask, plans, message_chunk):
        contributions, valid = [], []
        for i, (projection, bank, mask, plan) in enumerate(
                zip(self.stage_projections, features, masks, plans)):
            projected = zero_invalid(projection(zero_invalid(bank, mask)), mask)
            if i == self.fine_source_stage:
                # Exact source identity, not nearest coordinate: coincident
                # tokens may have entirely different learned features.
                x = zero_invalid(gather_tokens(projected, fine_indices), fine_mask)
                level_mask = fine_mask
            else:
                x = interpolate_features(projected, mask, plan, message_chunk=message_chunk)
                level_mask = plan.valid
            contributions.append(x)
            valid.append(level_mask)
        level_mask = torch.stack(valid, dim=-1)
        # Only rows with at least one valid level have a fusion contribution.
        # A zero concatenation is not enough: biased hidden affines can
        # produce ignored non-finite activations and poison backward.
        logits = self.fusion(torch.cat(contributions, dim=-1),
                             valid=level_mask.any(dim=-1))
        weights = masked_softmax(logits, level_mask)
        with fp32(logits):
            fine = softmax_weighted_sum(logits, weights, torch.stack(
                [x.float() for x in contributions], dim=-2), valid=level_mask)
        coarse_src = features[self.coarse_source_stage]
        coarse_center = zero_invalid(gather_tokens(
            zero_invalid(coarse_src, masks[self.coarse_source_stage]), coarse_indices),
            coarse_mask)
        coarse = self.coarse_projection(coarse_center)
        fine = fine + self.type_embedding[0]
        coarse = coarse + self.type_embedding[1]
        mask = torch.cat((fine_mask, coarse_mask), dim=1)
        # Type/Linear biases are meaningful only on real tokens. LayerNorm
        # saves its input statistics for backward, so clearing only its
        # output cannot isolate a non-finite statistic on padding.
        combined = zero_invalid(torch.cat((fine, coarse), dim=1), mask)
        return zero_invalid(self.output_norm(combined), mask)

    def _prepare_interpolation_plans(self, levels, fine, compute):
        """Share only static geometry for identical, ordered source sets.

        Equal-capacity Encoder transitions preserve the exact xyz/mask
        objects. Their learned features may differ in width and values,
        but their KNN indices, FP32 weights and level validity do not.
        The fine source stage alone uses its saved anchor indices; even
        another stage on that same set must still use interpolation.
        """
        # Local to this forward: fine anchors and compute settings are
        # constant, and levels keep both source objects alive. Do not
        # compare tensor values, infer identity from shape/storage, or
        # keep plans across samples/forwards. No device read for lookup.
        by_source = {}
        plans = []
        for i, stage in enumerate(levels):
            if i == self.fine_source_stage:
                plans.append(None)
                continue
            key = (id(stage.xyz), id(stage.mask))
            if key not in by_source:
                by_source[key] = prepare_interpolation(
                    fine.points, fine.mask, stage.xyz, stage.mask,
                    neighbors=self.neighbors,
                    query_chunk=compute["knn_query_chunk"],
                    distance_mode=compute["knn_distance_mode"])
            plans.append(by_source[key])
        return tuple(plans)

    def forward(self, levels, *, sampling_seed, grid_resolution, compute,
                use_checkpoint=False):
        if len(levels) != self.stage_count:
            raise ValueError("observation fusion requires all Encoder stage outputs")
        fine_src = levels[self.fine_source_stage]
        coarse_src = levels[self.coarse_source_stage]
        fine = sample_batched(fine_src.xyz, fine_src.mask, self.fine_tokens,
                              grid_resolution, derive_seed(sampling_seed, "memory/fine"))
        coarse = sample_batched(coarse_src.xyz, coarse_src.mask, self.coarse_tokens,
                                grid_resolution, derive_seed(sampling_seed, "memory/coarse"))
        plans = self._prepare_interpolation_plans(levels, fine, compute)
        # Static sampling and KNN plans stay outside checkpoint recomputation.
        args = (tuple(s.features for s in levels), tuple(s.mask for s in levels),
                fine.indices, fine.mask, coarse.indices, coarse.mask, plans,
                compute["geometry_message_chunk"])
        if checkpoint_allowed(use_checkpoint):
            features = checkpoint(self._fuse, *args, use_reentrant=False, preserve_rng_state=True)
        else:
            features = self._fuse(*args)
        return MemoryBank(features, torch.cat((fine.points, coarse.points), dim=1),
                          torch.cat((fine.mask, coarse.mask), dim=1))
