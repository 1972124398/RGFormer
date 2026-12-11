"""Full-source feature compression on already learned observation tokens.

Selected anchors define the discrete groups and their true source identities.
Each learned target position and feature is formed from all its members.
The compact member map is independent of the finite-K GC neighborhood.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ._precision import fp32
from .components import MLP, gather_tokens, zero_invalid
from .geometry import stable_spatial_norm
from .neighborhood import _prepare_token_knn, _knn_distances


@dataclass(frozen=True)
class TokenCompression:
    """One source/target relation for a single level transition.

    source_mask [B,S], xyz [B,T,3] (FP32 seed positions), mask [B,T],
    center_indices [B,T], owner_indices [B,S], counts [B,T].
    Indices are int64 and local to each object. The valid selected center
    of each target owns itself; every other valid source belongs to
    exactly one valid target. Padding indices are safe zero, not members.
    """
    source_mask: torch.Tensor
    xyz: torch.Tensor
    mask: torch.Tensor
    center_indices: torch.Tensor
    owner_indices: torch.Tensor
    counts: torch.Tensor


@dataclass(frozen=True)
class AggregatedMembers:
    """Live target features and positions on the same discrete member map."""

    features: torch.Tensor
    xyz: torch.Tensor
    layout: TokenCompression


def _reduce_members(values, score, multiple, source_mask, owner, target_mask):
    """FP32 positive normalized scatter, shared by both learned reductions.

    Callers define the actual score input and which values to pool. Singleton
    groups have coefficient one; padding has no value or score contribution.
    No dense target-by-source expansion and no shared learned parameters.
    """
    weight = zero_invalid(torch.where(
        multiple[..., None], torch.exp(torch.tanh(score)),
        torch.ones_like(score)), source_mask)
    total = weight.new_zeros((*target_mask.shape, 1)).scatter_add(
        1, owner[..., None], weight)
    denominator = total.masked_fill(~target_mask[..., None], 1.)
    alpha = zero_invalid(weight / gather_tokens(denominator, owner), source_mask)
    pooled = values.new_zeros((*target_mask.shape, values.shape[-1])).scatter_add(
        1, owner[..., None].expand_as(values), alpha * values)
    return zero_invalid(pooled, target_mask)


class LocalTokenAggregation(nn.Module):
    """One learned, full-member weighting for both features and geometry.

    Group ownership is discrete. The normalized positive weights, source
    features, relative coordinates and resulting centroids are live.
    Each real member has a direct value path, including non-KNN members.
    """

    def __init__(self, in_dim: int, gc: dict):
        super().__init__()
        self.in_dim = in_dim
        self.norm = nn.LayerNorm(in_dim)
        self.score = MLP(2 * in_dim + 4, gc["weight_hidden_dims"], 1,
                         act=gc["activation"])

    def forward(self, features: torch.Tensor, source_xyz: torch.Tensor,
                layout: TokenCompression) -> AggregatedMembers:
        mask, owner = layout.source_mask, layout.owner_indices
        if (features.shape != (*mask.shape, self.in_dim)
                or features.dtype not in (torch.float32, torch.bfloat16)
                or source_xyz.shape != (*mask.shape, 3)
                or source_xyz.dtype != torch.float32
                or features.device != mask.device or source_xyz.device != mask.device):
            raise ValueError("aggregation needs aligned source features and FP32 positions")

        with fp32(features):
            values = zero_invalid(features.float(), mask)
            # A singleton's normalized coefficient is identically one.
            # Do not evaluate its feature-dependent score (or LayerNorm
            # statistics on an otherwise harmless large singleton value).
            # Multi-member centers themselves belong to a multi-member group.
            multiple = mask & (gather_tokens(
                layout.counts[..., None], owner).squeeze(-1) > 1)
            normalized = zero_invalid(
                self.norm(zero_invalid(values, multiple)), multiple)
            center_features = gather_tokens(normalized, layout.center_indices)
            member_center = gather_tokens(center_features, owner)
            positions = zero_invalid(source_xyz, mask)
            delta = zero_invalid(positions - gather_tokens(layout.xyz, owner), mask)
            distance = stable_spatial_norm(delta)[..., None]
            score = self.score(torch.cat((normalized, member_center, delta, distance),
                                         dim=-1), valid=multiple)
            # The same positive coefficients weight the feature and its
            # offset from the real seed. Singleton/coincident centroids
            # retain the exact seed position.
            pooled = _reduce_members(
                torch.cat((values, delta), dim=-1), score, multiple,
                mask, owner, layout.mask)
            feature, offset = pooled.split((self.in_dim, 3), dim=-1)
            xyz = zero_invalid(layout.xyz + offset, layout.mask)
            return AggregatedMembers(feature, xyz, layout)


@torch.no_grad()
def select_token_centers(source_xyz: torch.Tensor, source_mask: torch.Tensor,
                         capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic spatial coverage on learned tokens, without a grid.

    Select min(capacity, valid source rows), not distinct positions.
    If no reduction is needed for an object, preserve its valid row order.
    Capacity may exceed the source bank; only the target tail is padded.
    Otherwise start at the real row nearest its AABB midpoint and greedily
    maximize distance to the nearest selected center. Geometric ties use
    lexicographic XYZ, then original source row; coincident rows are still
    distinct learned tokens. Only discrete indices leave this function.

    One compact detached coordinate/mask snapshot on CPU avoids a device
    synchronization/launch for every greedy selection. FP64 squared distances
    are safe for finite FP32 coordinates, including very small separations.
    The working bank is linear in compressed source capacity; the subsequent
    full-member layout gathers live seed coordinates on the original device.
    """
    if (source_xyz.ndim != 3 or source_xyz.shape[-1] != 3
            or source_xyz.shape[0] == 0 or source_xyz.shape[1] == 0
            or source_xyz.dtype != torch.float32
            or source_mask.shape != source_xyz.shape[:2]
            or source_mask.dtype != torch.bool
            or source_mask.device != source_xyz.device
            or type(capacity) is not int or capacity < 1):
        raise ValueError("invalid token center selection banks or capacity")

    xyz = source_xyz.detach().cpu().numpy()
    valid = source_mask.detach().cpu().numpy()
    b = valid.shape[0]
    indices = np.zeros((b, capacity), dtype=np.int64)
    mask = np.zeros((b, capacity), dtype=np.bool_)
    for i in range(b):
        rows = np.flatnonzero(valid[i])
        count = min(len(rows), capacity)
        if not count:
            continue
        points = xyz[i, rows].astype(np.float64)
        if not np.isfinite(points).all():
            raise FloatingPointError("non-finite source token coordinate")
        mask[i, :count] = True
        if count == len(rows):
            indices[i, :count] = rows
            continue

        # Sort once so every argmin/argmax resolves a geometric tie
        # canonically, with a source-row tie only for coincident tokens.
        order = np.lexsort((rows, points[:, 2], points[:, 1], points[:, 0]))
        points, rows = points[order], rows[order]
        low, high = points.min(axis=0), points.max(axis=0)
        midpoint = low + (high - low) * 0.5
        delta = points - midpoint
        center = int(np.argmin(np.einsum("ij,ij->i", delta, delta)))
        nearest = np.full(len(rows), np.inf, dtype=np.float64)
        for j in range(count):
            indices[i, j] = rows[center]
            if j + 1 == count:
                break
            delta = points - points[center]
            distance = np.einsum("ij,ij->i", delta, delta)
            np.minimum(nearest, distance, out=nearest)
            # -inf remains under subsequent minimum updates, so even
            # when all remaining distances are zero no row is reselected.
            nearest[center] = -np.inf
            center = int(np.argmax(nearest))

    return (torch.from_numpy(indices).to(device=source_xyz.device),
            torch.from_numpy(mask).to(device=source_xyz.device))


@torch.no_grad()
def _assign_nearest_owners(source, target, unassigned, target_mask, owner,
                           *, query_chunk, mode):
    """Fill unassigned real source rows by nearest valid target.

    First target row wins a distance tie. The caller defines whether any
    real center identities exist; cross-level relations have none.
    """
    s = source.shape[1]
    if bool(unassigned.any()):
        failed = torch.zeros((), dtype=torch.bool, device=source.device)
        with fp32(source):
            for start in range(0, s, query_chunk):
                end = min(start + query_chunk, s)
                query_mask = unassigned[:, start:end]
                distance = _knn_distances(source[:, start:end], target, query_mask,
                                          target_mask, distance_mode=mode)
                failed |= (~torch.isfinite(distance) & query_mask[..., None]
                           & target_mask[:, None, :]).any()
                distance.masked_fill_(~target_mask[:, None, :], torch.inf)
                # argmin chooses the first equal minimum without sorting
                # the entire target bank. All-empty rows are masked out.
                nearest = distance.argmin(dim=-1)
                owner[:, start:end] = torch.where(
                    query_mask, nearest, owner[:, start:end])
        if bool(failed):
            raise FloatingPointError("non-finite token compression distance")



@torch.no_grad()
def _member_indices(source_xyz, source_mask, target_xyz, target_mask, centers,
                    *, query_chunk, distance_mode):
    """Nearest-target ownership in bounded source query blocks.

    Exact ties use the first target row, except each selected center
    explicitly owns itself. This preserves real nonempty target groups
    even when multiple selected source tokens have identical positions.
    """
    # Search target positions with the full source bank as queries.
    target, source, _, mode = _prepare_token_knn(
        target_xyz, target_mask, source_xyz, source_mask,
        neighbors=1, query_chunk=query_chunk, distance_mode=distance_mode)
    b, s = source_mask.shape
    t = target_mask.shape[1]
    target_ids = torch.arange(t, device=source.device).expand(b, t)
    center_owner = torch.full((b, s), -1, dtype=torch.long, device=source.device)
    center_owner.scatter_reduce_(1, centers, target_ids.masked_fill(~target_mask, -1),
                                 reduce="amax", include_self=True)
    if bool(((center_owner >= 0).sum(-1) != target_mask.sum(-1)).any()):
        raise ValueError("compression target centers must be distinct source rows")

    unassigned = source_mask & (center_owner < 0)
    owner = center_owner.clamp_min(0)
    # All-selected cases (including empty objects) are exact identity or
    # reordering by source identity; no distance work is necessary.
    _assign_nearest_owners(source, target, unassigned, target_mask, owner,
                           query_chunk=query_chunk, mode=mode)

    owner.masked_fill_(~source_mask, 0)
    counts = torch.zeros((b, t), dtype=torch.long, device=source.device)
    counts.scatter_add_(1, owner, source_mask.long())
    return owner, counts


def prepare_token_compression(source_xyz: torch.Tensor, source_mask: torch.Tensor,
                              center_indices: torch.Tensor, target_mask: torch.Tensor,
                              *, query_chunk: int, distance_mode: str) -> TokenCompression:
    """Bind actual selected center rows to a complete compressed member map.

    The anchor selector is not part of this interface. Source coordinates
    already belong to learned tokens, not raw observations. Positions
    are gathered here from those exact rows, retaining FP32 and the live
    coordinate path; only discrete member selection runs without grad.
    """
    if (source_xyz.ndim != 3 or source_xyz.shape[-1] != 3
            or source_xyz.shape[0] == 0 or source_xyz.shape[1] == 0
            or source_xyz.dtype != torch.float32
            or source_mask.shape != source_xyz.shape[:2]
            or source_mask.dtype != torch.bool
            or center_indices.ndim != 2 or center_indices.shape[0] != source_xyz.shape[0]
            or center_indices.shape[1] == 0 or center_indices.dtype != torch.long
            or target_mask.shape != center_indices.shape or target_mask.dtype != torch.bool
            or any(x.device != source_xyz.device
                   for x in (source_mask, center_indices, target_mask))):
        raise ValueError("invalid source/target token compression banks")

    centers = center_indices.masked_fill(~target_mask, 0)
    with torch.no_grad():
        if bool(((centers < 0) | (centers >= source_xyz.shape[1])).any()):
            raise ValueError("compression center outside source capacity")
        selected_valid = source_mask.gather(1, centers)
        if bool((target_mask & ~selected_valid).any()):
            raise ValueError("compression center must be a valid source token")
        if bool((source_mask.any(-1) != target_mask.any(-1)).any()):
            raise ValueError("nonempty compression sources require nonempty targets")
        if bool((~torch.isfinite(source_xyz) & source_mask[..., None]).any()):
            raise FloatingPointError("non-finite source token coordinate")

    with fp32(source_xyz):
        # Clear gathered invalid positions, including the safe placeholder
        # when a sample has no valid source at row zero.
        xyz = zero_invalid(gather_tokens(source_xyz, centers), target_mask)
    owner, counts = _member_indices(
        source_xyz, source_mask, xyz, target_mask, centers,
        query_chunk=query_chunk, distance_mode=distance_mode)
    return TokenCompression(source_mask, xyz, target_mask, centers, owner, counts)


@dataclass(frozen=True)
class CrossLevelMembers:
    """Complete source-to-target ownership without synthetic center rows.

    source_mask excludes objects with no valid target. Each remaining
    source row has exactly one owner; counts describe actual members,
    not the number of target queries or selected context neighbors.
    delta is the live relative position for multi-member groups.
    """

    source_mask: torch.Tensor
    owner_indices: torch.Tensor
    counts: torch.Tensor
    delta: torch.Tensor

    @property
    def valid(self) -> torch.Tensor:
        return self.counts > 0


def prepare_cross_level_members(source_xyz: torch.Tensor, source_mask: torch.Tensor,
                                target_xyz: torch.Tensor, target_mask: torch.Tensor,
                                *, query_chunk: int, distance_mode: str) -> CrossLevelMembers:
    """Assign every eligible source to a fine centroid; do not move it.

    No identity can be inferred from equal coordinates or shared storage.
    The nearest-target search is discrete; live geometry is then gathered
    from the actual positions for the continuous member scoring path.
    """
    if source_xyz.dtype != torch.float32 or target_xyz.dtype != torch.float32:
        raise ValueError("cross-level members require FP32 positions")
    # Validate complete banks using the shared geometry contract before
    # deriving the eligible source mask.
    with torch.no_grad():
        target, source, _, mode = _prepare_token_knn(
            target_xyz, target_mask, source_xyz, source_mask,
            neighbors=1, query_chunk=query_chunk, distance_mode=distance_mode)
        active = source_mask & target_mask.any(-1, keepdim=True)
        owner = torch.zeros_like(source_mask, dtype=torch.long)
        _assign_nearest_owners(source, target, active, target_mask, owner,
                               query_chunk=query_chunk, mode=mode)
        counts = torch.zeros_like(target_mask, dtype=torch.long)
        counts.scatter_add_(1, owner, active.long())
        multiple = active & (counts.gather(1, owner) > 1)
    with fp32(source_xyz):
        # Inactive/singleton rows do not need a geometric score. Mask both
        # endpoints before subtraction, not just the eventual weight.
        delta = (zero_invalid(source_xyz, multiple)
                 - zero_invalid(gather_tokens(target_xyz, owner), multiple))
    return CrossLevelMembers(active, owner, counts, delta)


class CrossLevelAggregation(nn.Module):
    """Positive learned full-member reduction in the common memory width.

    Unlike LocalTokenAggregation, there is no real source center feature
    at the target and no position update. Scores use a member's own
    normalized projected feature and its actual relative geometry.
    """

    def __init__(self, dim: int, gc: dict):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.score = MLP(dim + 4, gc["weight_hidden_dims"], 1,
                         act=gc["activation"])

    def forward(self, projected: torch.Tensor, layout: CrossLevelMembers):
        active, owner = layout.source_mask, layout.owner_indices
        with fp32(projected):
            values = zero_invalid(projected.float(), active)
            multiple = active & (layout.counts.gather(1, owner) > 1)
            normalized = zero_invalid(
                self.norm(zero_invalid(values, multiple)), multiple)
            distance = stable_spatial_norm(layout.delta)[..., None]
            score = self.score(torch.cat((normalized, layout.delta, distance),
                                         dim=-1), valid=multiple)
            return _reduce_members(values, score, multiple, active, owner, layout.valid)
