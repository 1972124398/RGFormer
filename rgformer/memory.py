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
from .attention import AttentionKeyLayout
from ._precision import fp32
from .components import (MLP, fp32_weighted_sum, gather_tokens,
                         masked_softmax, zero_invalid)
from .data import derive_seed, sample_batched
from .neighborhood import _DISTANCE_MODES, _query_knn_chunk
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

    Use the same configured FP32 KNN query as GC. Compute interpolation
    distances from the final selected source coordinates, not the
    matrix-product approximation or a restored distance key.
    Zero-distance candidates have equal weight and exclude all positive-
    distance candidates. Padding cannot contribute.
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
        # Each query block writes directly into the final static plan.
        # No second full index/weight bank is needed at concatenation.
        shape = (*anchor_mask.shape, k)
        indices = torch.empty(shape, dtype=torch.long, device=anchors.device)
        weights = torch.empty(shape, dtype=torch.float32, device=anchors.device)
        level_valid = torch.empty_like(anchor_mask)
        failures = []
        for start in range(0, anchors.shape[1], query_chunk):
            stop = min(start + query_chunk, anchors.shape[1])
            query = anchors[:, start:stop]
            query_valid = anchor_mask[:, start:stop]
            idx, _, valid, failed = _query_knn_chunk(
                query, source, query_valid, source_mask, k,
                distance_mode=distance_mode)
            delta = (gather_tokens(source, idx) - query[..., None, :]).masked_fill(
                ~valid[..., None], 0)
            d = spatial_norm(delta)
            failures.append(failed | (~torch.isfinite(d) & valid).any())
            # A true zero selects only coincident neighbors. Give those
            # unit denominators; positive rows retain their actual distances.
            zero = valid & (d == 0)
            selected = torch.where(zero.any(dim=-1, keepdim=True), zero, valid)
            present = valid.any(dim=-1, keepdim=True)
            safe_d = torch.where(selected & ~zero, d, 1.0)
            minimum = safe_d.masked_fill(~selected, torch.inf).amin(
                dim=-1, keepdim=True).masked_fill(~present, 0)
            raw = (minimum / safe_d).masked_fill(~selected, 0)
            # At least one selected weight is exactly one before normalization;
            # an empty row is all zero. No epsilon perturbs positive weights.
            w = raw / raw.sum(dim=-1, keepdim=True).clamp_min(1.0)
            indices[:, start:stop] = idx
            weights[:, start:stop] = w
            level_valid[:, start:stop] = present.squeeze(-1)
        if torch.stack(failures).any().item():
            raise FloatingPointError("non-finite FP32 observation interpolation distance")
        return Interpolation(indices, weights, level_valid)


def interpolate_features(features, source_mask, plan: Interpolation, *, message_chunk: int):
    """FP32 weighted reduction with gradients to every selected feature."""
    if message_chunk < 1:
        raise ValueError("interpolation message_chunk must be positive")
    outputs = []
    for start in range(0, plan.indices.shape[1], message_chunk):
        stop = min(start + message_chunk, plan.indices.shape[1])
        idx = plan.indices[:, start:stop]
        w = plan.weights[:, start:stop]
        # Gather just this message block; do not copy the entire projected
        # source bank merely to clear padding. The real source mask and
        # zero-distance selection both exclude invalid lanes before any
        # arithmetic (including non-finite values at safe index zero).
        active = gather_tokens(source_mask[..., None], idx).squeeze(-1) & (w != 0)
        values = gather_tokens(features, idx).masked_fill(~active[..., None], 0)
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
        self.output_norm = nn.LayerNorm(dim) if cfg["output_norm"] else nn.Identity()

    @staticmethod
    def _sample_features(bank, indices, mask):
        # Sampling already records the exact valid source identities.
        # Mask the gathered rows before any learned affine, including the
        # safe-index placeholder when a sample is empty.
        return zero_invalid(gather_tokens(bank, indices), mask)

    def _fuse(self, features, masks, fine_indices, coarse_indices,
              output_mask, plans, message_chunk):
        fine_mask, coarse_mask = output_mask.split(
            (self.fine_tokens, self.coarse_tokens), dim=1)
        contributions, valid = [], []
        for projection, bank, mask, plan in zip(
                self.stage_projections, features, masks, plans):
            if plan is None:
                # The fine source uses the saved identity, even for
                # coincident coordinates. A tokenwise Linear can operate
                # after gathering, so unselected rows need no projection.
                center = self._sample_features(bank, fine_indices, fine_mask)
                x = zero_invalid(projection(center), fine_mask)
                level_mask = fine_mask
            else:
                # Clear the input before Linear for safe weight/bias
                # gradients. Interpolation masks only gathered output
                # lanes, without copying the whole projected bank.
                projected = projection(zero_invalid(bank, mask))
                x = interpolate_features(projected, mask, plan, message_chunk=message_chunk)
                level_mask = plan.valid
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
        coarse_center = self._sample_features(features[self.coarse_source_stage],
                                              coarse_indices, coarse_mask)
        coarse = self.coarse_projection(coarse_center)
        fine = fine + self.type_embedding[0]
        coarse = coarse + self.type_embedding[1]
        # Type/Linear biases are meaningful only on real tokens. LayerNorm
        # saves its input statistics for backward, so clearing only its
        # output cannot isolate a non-finite statistic on padding.
        combined = zero_invalid(torch.cat((fine, coarse), dim=1), output_mask)
        return zero_invalid(self.output_norm(combined), output_mask)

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
        # Each independently seeded sample is constructed once. Its exact
        # indices/positions/mask serve both learned fusion and the output
        # bank; none of this static work belongs in checkpoint replay.
        xyz = torch.cat((fine.points, coarse.points), dim=1)
        mask = torch.cat((fine.mask, coarse.mask), dim=1)
        args = (tuple(s.features for s in levels), tuple(s.mask for s in levels),
                fine.indices, coarse.indices, mask, plans,
                compute["geometry_message_chunk"])
        if checkpoint_allowed(use_checkpoint):
            features = checkpoint(self._fuse, *args, use_reentrant=False, preserve_rng_state=True)
        else:
            features = self._fuse(*args)
        return MemoryBank(features, xyz, mask)
