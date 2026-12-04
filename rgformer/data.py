"""Read-only snapshot access, deterministic space sampling and loaders.

The dataset never enumerates the snapshot. Geometry quality and normalization
are the data provider's responsibility (DATA_SPEC v1.1.1).
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
import hashlib
import json
import math
import os
import stat
from pathlib import Path
import random
import re
import sqlite3
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .geometry import spatial_squared_distance_key
from .runtime_errors import classify_execution_error
from .numeric_contract import MAX_SEED


class DataError(ValueError):
    """A data-interface, read, or required numeric conversion failure."""


class SnapshotIdentityError(DataError):
    """The fixed snapshot or selected sample identity cannot be established.

    Unlike a bad scan/reference path, this is an overall evaluation failure.
    """


def _integer(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or (
        maximum is not None and value > maximum
    ):
        raise DataError(f"{name}: invalid integer {value!r}")
    return value


def derive_seed(seed: int, tag: str) -> int:
    """DESIGN §8.2, independent of Python's process-local hash."""
    _integer(seed, "seed", maximum=MAX_SEED)
    if not isinstance(tag, str) or not tag:
        raise ValueError("seed tag must be a nonempty string")
    digest = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & MAX_SEED


def seed_model_rng(seed: int) -> None:
    _integer(seed, "seed", maximum=MAX_SEED)
    random.seed(seed)
    np.random.seed(seed % (1 << 32))
    torch.manual_seed(seed)


class SpaceSample(NamedTuple):
    points: torch.Tensor
    mask: torch.Tensor
    indices: torch.Tensor


_GRID_REFINEMENT_CHUNK = 65536


def _grid_distance_cutoff(minimum):
    # Conservative admission band, not a geometric tie tolerance.
    info = torch.finfo(torch.float32)
    band = (minimum * (8.0 * info.eps)).clamp_min(8.0 * info.tiny * info.eps)
    return minimum + band


def _grid_representatives(points, centers, groups, group_count):
    """Nearest real point per grid, with stable source-order tie breaking.

    Most groups have an unambiguous FP32 minimum and retain the inexpensive
    squared-distance path. A small conservative band also admits close
    rounded non-ties: rounding each subtraction, square and sum can invert
    the order, not just produce an equal value. Refine only groups with
    multiple contenders, in common binary units and with two FP32 words.
    """
    device = points.device
    n = points.shape[0]
    delta = points - centers
    dist2 = delta.square().sum(dim=-1)
    if not bool(torch.isfinite(dist2).all()):
        raise DataError("non-finite distance to sampling grid center")
    minima = torch.full((group_count,), float("inf"), device=device, dtype=torch.float32)
    minima.scatter_reduce_(0, groups, dist2, reduce="amin", include_self=True)
    pos = torch.arange(n, device=device)
    candidate = torch.where(dist2 == minima[groups], pos, n)
    representatives = torch.full((group_count,), n, device=device, dtype=torch.long)
    representatives.scatter_reduce_(0, groups, candidate, reduce="amin", include_self=True)

    # The band covers rounding of three FP32 coordinate differences,
    # three squares, and their two additions, including a small absolute
    # allowance at the subnormal boundary. It is not a distance tie
    # tolerance: all admitted candidates are compared by their refined key.
    near = dist2 <= _grid_distance_cutoff(minima)[groups]
    # Exact duplicate records have identical keys. Only their first stable
    # occurrence can be a representative. This does NOT remove them from
    # the scan or the later random-fill population, and prevents a grid of
    # repeated measurements from forcing a large compensated calculation.
    near[1:] &= ((groups[1:] != groups[:-1]) |
                 (points[1:] != points[:-1]).any(dim=-1))
    counts = torch.zeros(group_count, dtype=torch.long, device=device)
    counts.scatter_add_(0, groups, near.long())
    selected = pos[near & (counts[groups] > 1)]
    if selected.numel() == 0:
        return representatives

    group = groups[selected]
    largest = torch.zeros(group_count, device=device, dtype=torch.float32)
    # Bound the temporary compensation storage even when a large scan has
    # many distinct equidistant candidates. Units and the final reduction
    # remain global per grid; no chunk can choose its own representative.
    chunk = _GRID_REFINEMENT_CHUNK
    for start in range(0, selected.numel(), chunk):
        sl = slice(start, start + chunk)
        largest.scatter_reduce_(0, group[sl], delta[selected[sl]].abs().amax(-1),
                                reduce="amax", include_self=True)
    power = torch.frexp(largest)[1]
    high = torch.empty(selected.shape, device=device, dtype=torch.float32)
    low = torch.empty_like(high)
    for start in range(0, selected.numel(), chunk):
        sl = slice(start, start + chunk)
        idx = selected[sl]
        high[sl], low[sl] = spatial_squared_distance_key(
            points[idx], centers[idx], power[group[sl]])
    # Compare two words in order. For equal keys use the first position
    # in the original stable grid/XYZ ordering, not the scatter order.
    best_high = torch.full_like(minima, float("inf"))
    best_high.scatter_reduce_(0, group, high, reduce="amin", include_self=True)
    high_match = high == best_high[group]
    best_low = torch.full_like(minima, float("inf"))
    best_low.scatter_reduce_(0, group, low.masked_fill(~high_match, float("inf")),
                             reduce="amin", include_self=True)
    winners = torch.where(high_match & (low == best_low[group]), selected, n)
    representatives.scatter_reduce_(0, group, winners, reduce="amin", include_self=False)
    return representatives


# Raw CPU scans can contain millions of records in relatively few occupied
# grids. Limit the point-sized representative workspace, independently of
# input capacity, grid resolution and the earlier stable sorting strategy.
# Small CPU anchors and CUDA retain the original vectorized kernel.
_CPU_REPRESENTATIVE_MIN_POINTS = 262144
_CPU_REPRESENTATIVE_BLOCK_POINTS = 65536


def _cpu_large_grid_representative(xyz, grid, order, first, length, grid_resolution):
    """Nearest sorted position for one run larger than the CPU point budget.

    The rounded minimum, near-candidate scale, and compensated winner are
    reductions over the *whole* run. Never choose independent per-block
    refined winners: their distance keys could use different binary units.
    Duplicate suppression includes the preceding record across boundaries.
    All point-sized temporaries are bounded by a block, even for one huge cell.
    """
    stop = first + length
    block = _CPU_REPRESENTATIVE_BLOCK_POINTS
    center = (grid[order[first]].float() + 0.5) * 2 / grid_resolution

    def values(lo, hi):
        points = xyz.index_select(0, order[lo:hi])
        delta = points - center
        return points, delta, delta.square().sum(dim=-1)

    minimum = xyz.new_tensor(float("inf"))
    winner = first
    for lo in range(first, stop, block):
        hi = min(lo + block, stop)
        _, _, dist = values(lo, hi)
        if not bool(torch.isfinite(dist).all()):
            raise DataError("non-finite distance to sampling grid center")
        local_min, local_pos = dist.min(dim=0)
        if bool(local_min < minimum):
            minimum = local_min
            winner = lo + int(local_pos)

    cutoff = _grid_distance_cutoff(minimum)

    def near_values(lo, hi):
        points, delta, dist = values(lo, hi)
        near = dist <= cutoff
        near[1:] &= (points[1:] != points[:-1]).any(dim=-1)
        if lo != first:
            near[0] &= (points[0] != xyz[order[lo - 1]]).any()
        selected = near.nonzero(as_tuple=True)[0]
        return points, delta, selected

    count = 0
    largest = xyz.new_zeros(())
    for lo in range(first, stop, block):
        points, delta, selected = near_values(lo, min(lo + block, stop))
        count += selected.numel()
        if selected.numel():
            largest = torch.maximum(largest, delta[selected].abs().amax())
    if count <= 1:
        return winner

    power = torch.frexp(largest)[1]
    best_high = xyz.new_tensor(float("inf"))
    best_low = xyz.new_tensor(float("inf"))
    for lo in range(first, stop, block):
        points, _, selected = near_values(lo, min(lo + block, stop))
        for start in range(0, selected.numel(), _GRID_REFINEMENT_CHUNK):
            idx = selected[start:start + _GRID_REFINEMENT_CHUNK]
            high, low = spatial_squared_distance_key(
                points[idx], center.expand(idx.numel(), 3),
                power.expand(idx.numel()))
            local_high = high.min()
            match = high == local_high
            local_low = low.masked_fill(~match, float("inf")).min()
            # Iteration is in sorted source order: equal pairs retain the
            # first occurrence, including equal keys in different blocks.
            if bool((local_high < best_high) |
                    ((local_high == best_high) & (local_low < best_low))):
                best_high, best_low = local_high, local_low
                winner = lo + int(idx[(match & (low == local_low)).nonzero(
                    as_tuple=True)[0][0]])
    return winner


def _cpu_sorted_grid_offsets(grid, order, rank):
    """Identify complete grid runs without a full sorted [N,3] grid bank."""
    # A valid mixed-radix rank is one-to-one over the observed box.
    keys = rank if rank is not None else grid
    block = _CPU_REPRESENTATIVE_BLOCK_POINTS
    boundaries = [order.new_zeros(1)]
    for lo in range(1, order.numel(), block):
        hi = min(lo + block, order.numel())
        ordered = keys.index_select(0, order[lo - 1:hi])
        changed = ordered[1:] != ordered[:-1]
        if rank is None:
            changed = changed.any(dim=-1)
        boundaries.append(changed.nonzero(as_tuple=True)[0] + lo)
    return torch.cat(boundaries)


def _cpu_grid_run_representatives(xyz, grid, order, starts, lengths, grid_resolution):
    """Return positions in `order` for the supplied ordered complete runs.

    Starts can contain gaps (unselected occupied grids). Fit as many whole
    runs as possible in each bounded workset, preserving the existing
    vectorized distance/refinement kernel for those runs. A run larger than
    the budget uses the global three-pass reduction above instead of a
    point-sized bank. Only run metadata and the result span all runs.
    """
    limit = _CPU_REPRESENTATIVE_BLOCK_POINTS
    prefix = np.empty(lengths.numel() + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(lengths.numpy(), out=prefix[1:])
    result = torch.empty_like(starts)
    i = 0
    while i < lengths.numel():
        first = int(starts[i])
        length = int(lengths[i])
        if length > limit:
            result[i] = _cpu_large_grid_representative(
                xyz, grid, order, first, length, grid_resolution)
            i += 1
            continue
        end = int(np.searchsorted(prefix, int(prefix[i]) + limit,
                                  side="right")) - 1
        total = int(prefix[end] - prefix[i])
        block_lengths = lengths[i:end]
        groups = torch.repeat_interleave(
            torch.arange(end - i, device=xyz.device), block_lengths, output_size=total)
        # Complete adjacent runs need no expanded position array. Gapped
        # selected runs use only the local bounded mapping into `order`.
        contiguous = int(starts[end - 1]) + int(lengths[end - 1]) - first == total
        if contiguous:
            source = order[first:first + total]
        else:
            local_start = block_lengths.cumsum(0) - block_lengths
            positions = (torch.arange(total, device=xyz.device)
                         + (starts[i:end] - local_start)[groups])
            source = order[positions]
        points = xyz.index_select(0, source)
        run_centers = (grid.index_select(0, order[starts[i:end]]).float()
                       + 0.5) * 2 / grid_resolution
        centers = run_centers.index_select(0, groups)
        chosen = _grid_representatives(points, centers, groups, end - i)
        result[i:end] = first + chosen if contiguous else positions[chosen]
        i = end
    return result


# Keep small inputs and all CUDA anchor sets on the original stable sorts.
# The CPU fast path is useful for large raw scans, not for tiny token sets.
_CPU_GRID_RANK_MIN_POINTS = 8192
# Bound rank arithmetic scratch for raw scans, not the rank key range.
_CPU_GRID_RANK_BUILD_MIN_POINTS = 262144
_CPU_GRID_RANK_BUILD_BLOCK_POINTS = 65536
_INT64_MAX = (1 << 63) - 1


def _cpu_grid_rank(grid):
    """Exact lexicographic int64 key for a bounded CPU grid, or None.

    This is a mixed-radix order encoding, never a hash. If the observed
    coordinate box cannot be encoded without overflow, do not attempt
    packing: the caller retains the original three stable grid sorts.
    Large CPU grids keep the final rank bank and reuse one block-sized
    coordinate-difference workspace instead of a second N-word bank.
    All blocks use the same global lower bounds and radices.
    """
    lower = grid.amin(dim=0)
    upper = grid.amax(dim=0)
    # Subtract in Python integers first, since hi-lo could itself overflow
    # signed int64. The product bounds every intermediate and final rank.
    spans = [hi - lo + 1 for lo, hi in zip(lower.tolist(), upper.tolist())]
    if (max(spans) > _INT64_MAX
            or spans[0] * spans[1] * spans[2] > _INT64_MAX + 1):
        return None
    # Each coordinate difference is nonnegative and fits int64. Both
    # radices also fit as scalar operands; every partial rank is bounded.
    n = grid.shape[0]
    if n < _CPU_GRID_RANK_BUILD_MIN_POINTS:
        rank = grid[:, 0] - lower[0]
        rank.mul_(spans[1]).add_(grid[:, 1] - lower[1])
        rank.mul_(spans[2]).add_(grid[:, 2] - lower[2])
        return rank

    block = _CPU_GRID_RANK_BUILD_BLOCK_POINTS
    rank = grid.new_empty(n)
    scratch = grid.new_empty(min(n, block))
    for lo in range(0, n, block):
        hi = min(lo + block, n)
        rows = grid[lo:hi]
        out = rank[lo:hi]
        delta = scratch[:hi-lo]
        torch.sub(rows[:, 0], lower[0], out=out)
        torch.sub(rows[:, 1], lower[1], out=delta)
        out.mul_(spans[1]).add_(delta)
        torch.sub(rows[:, 2], lower[2], out=delta)
        out.mul_(spans[2]).add_(delta)
    return rank


def _stable_xyz_order(xyz):
    # IDs/xyz are already in ascending source order. Stable XYZ sorts
    # preserve identity for completely coincident records.
    order = torch.arange(xyz.shape[0], device=xyz.device)
    for column in (xyz[:, 2], xyz[:, 1], xyz[:, 0]):
        order = order[torch.argsort(column[order], stable=True)]
    return order


# Large raw CPU scans pay for multiple full-length gathers and int64
# permutations in the successive Torch stable sorts. A uint32 rank fits
# with the exact ordered FP32 X word in one uint64; Y and Z occupy another.
# Wider int64 ranks remain a separate primary key, with XY packed into
# one uint64 and Z in a uint32. Unencodable grid boxes retain the three
# original int64 grid keys. Small anchors, CUDA and subnormal coordinates
# keep the established stable numeric sorts.
_CPU_PACKED_ORDER_MIN_POINTS = 262144
_CPU_PACKED_ORDER_BLOCK_POINTS = 65536
_UINT32_MAX = (1 << 32) - 1


def _ordered_fp32_word(column):
    """An unsigned order key for a finite FP32 coordinate, not a quantizer.

    Reverse all bits on the negative side; flip the sign bit on the
    nonnegative side. Map both stored zero signs to one key, so identical
    numeric XYZ retain their source-index ties. The original point storage
    is never modified.

    A subnormal coordinate is uncommon in normalized scans. Its numeric
    comparison can depend on the CPU's denormal mode; keep the original
    Torch sorter for any such workset rather than imposing bit ordering.
    """
    bits = column.view(np.uint32)
    sign = np.uint32(0x80000000)
    magnitude = bits & np.uint32(0x7fffffff)
    if np.any((magnitude != 0) & (magnitude < np.uint32(0x00800000))):
        return None
    del magnitude
    word = bits ^ np.where((bits & sign) != 0, np.uint32(0xffffffff), sign)
    word[bits == sign] = sign
    return word


def _cpu_packed_point_order(xyz, rank, *, grid=None, source=None):
    """Sort exactly by (grid, x, y, z, source position), or return None.

    The rank is a nonnegative exact mixed-radix int64 grid key, not a
    hash. For uint32 ranks retain the two-word (rank, X), (Y, Z)
    representation. Wider ranks use the original signed int64 rank
    as the primary key, a uint64 (X, Y) word, and a uint32 Z word.
    If the observed box has no lossless rank, use the three original
    signed int64 grid columns as separate primary keys. Never narrow
    them, subtract endpoints, or convert them to floating point.
    np.lexsort compares the last key first and is stable for equal
    complete keys. No rank or coordinate bits are discarded. Input
    rows remain in source order within each rank, including duplicate
    measurements and both signs of numeric zero.

    Build the final keys in source order, but encode each coordinate
    in bounded blocks. No scan-sized intermediate FP32 bit word,
    magnitude, sign mask or widening conversion is necessary. A
    subnormal in *any* block rejects the whole packed ordering before
    lexsort; partial keys are never used for selection. With `source`,
    the caller supplies the stable source indices of one complete grid.
    Return positions relative to that run, with only XYZ as sort keys;
    no complete gathered XYZ bank or redundant constant grid key.
    """
    if xyz.dtype != torch.float32:
        return None
    ranks = rank.numpy() if rank is not None else None
    # An indexed single-grid run has no varying primary grid key.
    # Gather only bounded physical blocks directly from the original scan.
    physical_only = source is not None
    if physical_only and (rank is not None or grid is not None):
        raise ValueError("indexed physical ordering requires one complete grid run")
    if ranks is None and grid is None and not physical_only:
        return None
    wide = ranks is None or int(ranks.max()) > _UINT32_MAX
    coords = xyz.detach().numpy()
    sources = source.numpy() if physical_only else None
    n = len(sources) if physical_only else xyz.shape[0]
    # Narrow: high=(rank,X), low=(Y,Z).
    # Wide/unencodable: high=(X,Y), low=Z; reuse original grid key
    # storage rather than constructing another scan-sized integer bank.
    high = np.empty(n, dtype=np.uint64)
    low = np.empty(n, dtype=np.uint32 if wide else np.uint64)
    block = _CPU_PACKED_ORDER_BLOCK_POINTS
    for lo in range(0, n, block):
        hi = min(lo + block, n)
        h = high[lo:hi]
        l = low[lo:hi]
        rows = coords[sources[lo:hi]] if physical_only else coords[lo:hi]

        word = _ordered_fp32_word(rows[:, 0])
        if word is None:
            return None
        if wide:
            h[:] = word
            h <<= np.uint64(32)
        else:
            h[:] = ranks[lo:hi]
            h <<= np.uint64(32)
            h |= word
        del word

        word = _ordered_fp32_word(rows[:, 1])
        if word is None:
            return None
        if wide:
            h |= word
        else:
            l[:] = word
            l <<= np.uint64(32)
        del word

        word = _ordered_fp32_word(rows[:, 2])
        if word is None:
            return None
        if wide:
            l[:] = word
        else:
            l |= word
        del word, rows

    # Use one global stable ordering, never an independent block sort.
    # Wide ranks remain int64, including adjacent values beyond 2**53.
    if physical_only:
        keys = (low, high)
    elif ranks is None:
        grids = grid.numpy()
        keys = (low, high, grids[:, 2], grids[:, 1], grids[:, 0])
    else:
        keys = (low, high, ranks) if wide else (low, high)
    return torch.from_numpy(np.lexsort(keys).astype(np.int64, copy=False))


def _stable_ranked_point_order(xyz, rank, *, packed_min_points=None):
    # Used for both the complete scan and compact selected grid runs.
    # Whole-run worksets can amortize the lossless CPU sort at a smaller
    # size than a full raw scan; all existing callers keep their threshold.
    if packed_min_points is None:
        packed_min_points = _CPU_PACKED_ORDER_MIN_POINTS
    if (xyz.device.type == "cpu" and xyz.shape[0] >= packed_min_points):
        order = _cpu_packed_point_order(xyz, rank)
        if order is not None:
            return order
    order = _stable_xyz_order(xyz)
    return order[torch.argsort(rank[order], stable=True)]


# Distinguish a rank that was not attempted from a proven unencodable
# box. The latter must not repeat the global min/max and range checks.
_GRID_RANK_UNCHECKED = object()


def _stable_point_order(xyz, grid, *, packed_rank=_GRID_RANK_UNCHECKED):
    """Order by (grid_x,grid_y,grid_z,x,y,z,source position)."""
    eligible = (xyz.device.type == "cpu"
                and xyz.shape[0] >= _CPU_GRID_RANK_MIN_POINTS)
    if packed_rank is _GRID_RANK_UNCHECKED:
        packed_rank = _cpu_grid_rank(grid) if eligible else None
    if packed_rank is not None:
        return _stable_ranked_point_order(xyz, packed_rank)
    if eligible and xyz.shape[0] >= _CPU_PACKED_ORDER_MIN_POINTS:
        order = _cpu_packed_point_order(xyz, None, grid=grid)
        if order is not None:
            return order
    order = _stable_xyz_order(xyz)
    # Small CPU inputs, subnormal coordinates and CUDA preserve the
    # original exact stable numeric lexicographic order.
    for column in (grid[:, 2], grid[:, 1], grid[:, 0]):
        order = order[torch.argsort(column[order], stable=True)]
    return order


# Dense occupancy is an optional bounded CPU workspace, not a limit on
# coordinates, occupied cells, points or capacity. A count table occupies
# at most 8 MiB on 64-bit CPU. For large sparse observed boxes with an
# exact int64 rank, a stable rank-only ordering can discover occupied runs
# without allocating the dense table or sorting every physical XYZ.
_CPU_GRID_OCCUPANCY_MAX_CELLS = 1 << 20
_CPU_SPARSE_OCCUPANCY_MIN_POINTS = 262144


# For a large over-capacity draw, only the nearest-center admission band
# can influence its representative. The unselected records never enter a
# random-fill population on this branch. Bound every scan and keep the
# existing full-sort path when even duplicate-compressed admission is dense.
_CPU_SELECTED_NEAR_MIN_POINTS = 262144
_CPU_SELECTED_NEAR_BLOCK_POINTS = 65536


def _cpu_selected_near_candidates(xyz, grid, rank, positions, selected_ranks,
                                  grid_resolution):
    """Return a stable subsequence and its per-grid lengths, or None.

    All records of every selected grid participate in the first (minimum)
    pass. The second pass uses exactly the shared FP32 admission band.
    A record outside that band cannot be the rounded minimum or enter
    the original compensated comparison.
    Keep the original near subsequence whenever it fits. On budget
    overflow recover by suppressing exact duplicate coordinates, with
    a cheap first-family replay followed by bounded multi-family recovery.
    Preserve earliest source identities and all distinct contenders.
    """
    total = positions.numel()
    block = _CPU_SELECTED_NEAR_BLOCK_POINTS

    def source_blocks():
        for lo in range(0, total, block):
            yield positions[lo:min(lo + block, total)]

    return _cpu_selected_near_from_blocks(
        xyz, grid, rank, source_blocks, total, selected_ranks, grid_resolution)


def _cpu_merge_disjoint_near_runs(left, right):
    """Merge two sorted, unique and mutually disjoint coordinate runs.

    The caller has already rejected keys found in any occupied tier.
    Insertion offsets and source identities therefore require no tie
    resolution here. Keep keys and their original source rows aligned.
    """
    old_keys, old_sources = left
    keys, sources = right
    size = len(old_keys) + len(keys)
    target = np.searchsorted(old_keys, keys) + np.arange(len(keys), dtype=np.int64)
    old = np.ones(size, dtype=np.bool_)
    old[target] = False
    merged = np.empty(size, dtype=keys.dtype)
    merged_sources = np.empty(size, dtype=np.int64)
    merged[old] = old_keys
    merged_sources[old] = old_sources
    merged[target] = keys
    merged_sources[target] = sources
    return merged, merged_sources


def _cpu_distinct_near_candidates(near_blocks, count, budget):
    """Bounded exact multi-family recovery after the cheap replay fails.

    The exact key is the selected-grid ordinal and three lossless FP32
    order words. Stable block compaction and membership across *all*
    occupied tiers preserve the first source of every coordinate family.

    Store mutually disjoint sorted runs by floor(log2(run length)).
    Only runs in the same size tier merge: each merge advances a run by
    one binary size tier, so each coordinate moves at most logarithmically
    many times, not with every small batch of new keys. The sum of live
    run lengths equals the distinct admitted count and never exceeds the original
    candidate budget. A merge uses only its two input runs and scratch.
    """
    if count > 1 << 32:
        return None
    key_dtype = np.dtype([("high", np.uint64), ("low", np.uint64)])
    tiers = {}
    used = 0
    for kept, member, points in near_blocks():
        # Match the established packed sorter: numeric +/-0 are one
        # coordinate; subnormal comparisons may depend on CPU FTZ/DAZ.
        # For such blocks leave the original complete-sort fallback in
        # charge rather than introducing a different equality policy.
        coords = points.numpy()
        x = _ordered_fp32_word(coords[:, 0])
        y = _ordered_fp32_word(coords[:, 1])
        z = _ordered_fp32_word(coords[:, 2])
        if x is None or y is None or z is None:
            return None
        keys = np.empty(kept.numel(), dtype=key_dtype)
        keys["high"] = (member.numpy().astype(np.uint64) << np.uint64(32)) | x
        keys["low"] = (y.astype(np.uint64) << np.uint64(32)) | z
        # Stable local ordering keeps the first source among exact ties.
        order = np.lexsort((keys["low"], keys["high"]))
        keys = keys[order]
        first = np.ones(len(keys), dtype=np.bool_)
        first[1:] = keys[1:] != keys[:-1]
        keys = keys[first]
        local_sources = kept.numpy()[order[first]]
        if len(keys) > budget:
            return None

        # Each tier holds only keys not present in any other tier.
        # Sorted intervals let us skip tiers with no possible match and
        # restrict exact searches to the intersection of key ranges. This
        # matters for rank-ordered sparse replays: most older tiers cover
        # entirely earlier grids, even when many tiers remain occupied.
        # Every actual equality test is still on both lossless key words.
        # A seen key owns the earliest source: producers traverse each
        # rank in increasing original source order.
        for level in sorted(tiers, reverse=True):
            if not len(keys):
                break
            prior = tiers[level][0]
            left = int(np.searchsorted(keys, prior[0], side="left"))
            right = int(np.searchsorted(keys, prior[-1], side="right"))
            if left == right:
                continue
            probe = keys[left:right]
            insertion = np.searchsorted(prior, probe)
            fresh = insertion == len(prior)
            inside = ~fresh
            fresh[inside] = prior[insertion[inside]] != probe[inside]
            if not fresh.all():
                if left == 0 and right == len(keys):
                    retain = fresh
                else:
                    # Keys outside the interval are provably distinct.
                    retain = np.ones(len(keys), dtype=np.bool_)
                    retain[left:right] = fresh
                keys = keys[retain]
                local_sources = local_sources[retain]
        if not len(keys):
            continue
        added = len(keys)
        if used + added > budget:
            return None
        used += added

        # A size tier owns at most one run. Two runs of size in
        # [2**level, 2**(level+1)) sum to a size in the next tier.
        # Their keys were proven disjoint above, including across blocks.
        carry = (keys, local_sources)
        level = added.bit_length() - 1
        while level in tiers:
            carry = _cpu_merge_disjoint_near_runs(tiers.pop(level), carry)
            level = len(carry[0]).bit_length() - 1
        tiers[level] = carry

    # The consumer needs original source order within each rank and
    # exact per-grid counts, not a globally sorted key bank. There is
    # no final key merge: all tiers are already mutually disjoint.
    lengths = np.zeros(count, dtype=np.int64)
    sources = np.empty(used, dtype=np.int64)
    offset = 0
    for keys, rows in tiers.values():
        groups = (keys["high"] >> np.uint64(32)).astype(np.int64)
        np.add.at(lengths, groups, 1)
        sources[offset:offset + len(rows)] = rows
        offset += len(rows)
    sources.sort()
    return torch.from_numpy(sources), torch.from_numpy(lengths)


def _cpu_near_admission_eligible(total, count):
    """The existing replay gate, shared with skewed occupancy selectors."""
    return total >= _CPU_SELECTED_NEAR_MIN_POINTS and count <= total // 4


def _cpu_selected_near_from_blocks(xyz, grid, rank, source_blocks, total,
                                   selected_ranks, grid_resolution):
    """Apply the same complete-run admission to a replayable source stream.

    Each traversal must yield exactly the same selected records in stable
    within-rank source order. The producer can be a compact index bank,
    a bounded scan over dense occupancy, or replayed sparse rank runs.
    The second traversal retains the original near subsequence when
    affordable. On overflow, replay with stable duplicate compression;
    a bounded exact multi-family recovery handles remaining repeated
    coordinates. If distinct candidates exceed the budget, request a
    full sort.
    """
    count = selected_ranks.numel()
    # A dense admission set would pay twice for little sorting reduction.
    budget = total // 4
    if not _cpu_near_admission_eligible(total, count):
        return None
    # Dense occupied-grid draws (the default normalized scan) can resolve
    # a key in O(1) with the same bounded observed-box policy as occupancy.
    # Sparse wide ranks need no dense table: search exact sorted int64 keys.
    first_rank = int(selected_ranks[0])
    span = int(selected_ranks[-1]) - first_rank + 1
    lookup = None
    if span <= min(_CPU_GRID_OCCUPANCY_MAX_CELLS, 4 * total):
        # Every source row belongs to a selected rank by construction
        # in both callers. Unselected slots are never read.
        lookup = torch.empty(span, dtype=torch.long, device=xyz.device)
        lookup[selected_ranks - first_rank] = torch.arange(count, device=xyz.device)

    def values(source):
        keys = rank[source]
        group = (lookup[keys - first_rank] if lookup is not None else
                 torch.searchsorted(selected_ranks, keys))
        centers = (grid[source].float() + 0.5) * 2 / grid_resolution
        distance = (xyz[source] - centers).square().sum(dim=-1)
        return source, group, distance

    minima = xyz.new_full((count,), float("inf"))
    for source in source_blocks():
        _, group, distance = values(source)
        if not bool(torch.isfinite(distance).all()):
            raise DataError("non-finite distance to sampling grid center")
        minima.scatter_reduce_(0, group, distance, reduce="amin", include_self=True)
    cutoff = _grid_distance_cutoff(minima)

    def near_blocks():
        for source in source_blocks():
            source, group, distance = values(source)
            near = distance <= cutoff[group]
            kept = source[near]
            if kept.numel():
                yield kept, group[near]

    def collect(*, collapse_duplicates):
        admitted = []
        lengths = torch.zeros(count, dtype=torch.long, device=xyz.device)
        # Recovery only: one source index per selected grid, not a
        # point-sized hash table or an approximation of XYZ identity.
        first = (torch.full_like(lengths, xyz.shape[0])
                 if collapse_duplicates else None)
        used = 0
        for kept, member in near_blocks():
            if first is not None:
                # The producers guarantee increasing source position
                # within each rank, even across block/run boundaries.
                # Hence a grid's first admitted index, once discovered,
                # cannot change during this replay.
                first.scatter_reduce_(
                    0, member, kept, reduce="amin", include_self=True)
                reference = first[member]
                # Exactly the original numeric XYZ equality (including
                # signed zero). Distinct coordinates must remain, even
                # when their rounded or compensated distances tie.
                retain = ((kept == reference) |
                          (xyz[kept] != xyz[reference]).any(dim=-1))
                kept = kept[retain]
                member = member[retain]
                if not kept.numel():
                    continue
            used += kept.numel()
            if used > budget:
                return None
            admitted.append(kept)
            lengths.scatter_add_(0, member, torch.ones_like(kept))
        return torch.cat(admitted), lengths

    admitted = collect(collapse_duplicates=False)
    if admitted is not None:
        return admitted
    # The first collect has returned and released its partial candidate
    # bank. Reuse the complete global minima/cutoffs (all selected
    # distances already checked); do not resolve independent block
    # winners. Removing only later copies of the earliest near XYZ
    # preserves the original duplicate suppression, common refinement
    # scale and stable tie order. Other duplicate coordinates are left
    # untouched on this inexpensive replay.
    admitted = collect(collapse_duplicates=True)
    if admitted is not None:
        return admitted

    # Several repeated near coordinate families can still overflow the
    # cheap replay. Release its partial bank and try a bounded exact
    # union of distinct near coordinates. The complete minima and
    # cutoff remain shared; no independent block winners are chosen.
    def coordinates():
        for kept, member in near_blocks():
            yield kept, member, xyz[kept]

    return _cpu_distinct_near_candidates(coordinates, count, budget)


def _cpu_all_occupied_representatives(xyz, grid, rank, occupied, grid_resolution):
    """Resolve every occupied grid's representative without a full XYZ sort.

    Every valid source record participates in representative selection, so no
    grid draw or selection mask is needed. Replay ascending source ranges
    directly, including duplicates
    and every grid's complete population. The shared admission checks all
    distances before deciding its budget. On rejection, the caller retains
    the original whole-scan sort (never a truncated candidate population).
    """
    total = xyz.shape[0]
    if not _cpu_near_admission_eligible(total, occupied.numel()):
        return None

    def source_blocks():
        for lo in range(0, total, _CPU_SELECTED_NEAR_BLOCK_POINTS):
            yield torch.arange(lo, min(lo + _CPU_SELECTED_NEAR_BLOCK_POINTS, total),
                               dtype=torch.long, device=xyz.device)

    near = _cpu_selected_near_from_blocks(
        xyz, grid, rank, source_blocks, total, occupied, grid_resolution)
    if near is None:
        return None
    candidates, counts = near
    return _cpu_finish_near_candidates(
        xyz, grid, rank, candidates, counts, occupied, grid_resolution)


def _cpu_under_capacity_near_fill(xyz, grid, rank, occupied, lengths,
                                  capacity, grid_resolution, seed):
    """Resolve sparse random fills without sorting the whole XYZ population.

    In the stable remaining population, a grid of length L contributes L-1
    consecutive records, regardless of where its representative is removed.
    Thus the original randperm ordinals identify grids and within-grid
    complement ordinals before any XYZ sort. Every record in a drawn grid
    is still sorted, including duplicate source identities. Grids without
    a draw only need their exact representative.

    The conservative gate bounds the complete drawn-run bank even before
    drawing. Near admission must succeed for every occupied grid; otherwise
    the caller uses the unchanged full-sort path with its original seed.
    """
    n = xyz.shape[0]
    count = occupied.numel()
    fill = capacity - count
    if (not _cpu_near_admission_eligible(n, count)
            or capacity > n // 4 or fill <= 0 or fill > count // 4):
        return None
    # At most `fill` distinct grids can receive an extra record. Bound
    # their total source population without assuming uniform occupancy.
    if int(torch.topk(lengths, fill, sorted=False).values.sum()) > n // 4:
        return None

    representatives = _cpu_all_occupied_representatives(
        xyz, grid, rank, occupied, grid_resolution)
    if representatives is None:
        return None

    g = torch.Generator(device=xyz.device).manual_seed(seed)
    # Exactly the original permutation length and local RNG. Clone the
    # short prefix so the large permutation is dead before replay/sort.
    drawn = torch.randperm(n - count, generator=g, device=xyz.device)[:fill].clone()
    prefix = (lengths - 1).cumsum(0)
    group = torch.searchsorted(prefix, drawn, right=True)
    local = drawn - (prefix[group] - (lengths[group] - 1))
    touched, inverse = torch.unique(group, sorted=True, return_inverse=True)
    touched_ranks = occupied[touched]
    touched_lengths = lengths[touched]
    total = int(touched_lengths.sum())

    def source_blocks():
        # Ascending source positions within each rank, with only block
        # scratch; no full-scan membership mask or selected index bank
        # larger than the admitted complete drawn-run population.
        for lo in range(0, n, _CPU_SELECTED_NEAR_BLOCK_POINTS):
            keys = rank[lo:lo + _CPU_SELECTED_NEAR_BLOCK_POINTS]
            slot = torch.searchsorted(touched_ranks, keys)
            slot.clamp_max_(touched_ranks.numel() - 1)
            matches = touched_ranks[slot] == keys
            positions = matches.nonzero(as_tuple=True)[0]
            if positions.numel():
                yield positions.add_(lo)

    positions = _cpu_materialize_selected_blocks(source_blocks, total)
    order = _stable_ranked_point_order(xyz[positions], rank[positions])
    positions = positions[order]
    del order
    # Remove exactly one representative source per drawn grid, not all
    # equal XYZ records. In the remaining compact stable population, the
    # local ordinal and compact group prefix identify the original draw.
    member = torch.repeat_interleave(
        torch.arange(touched.numel(), device=xyz.device), touched_lengths,
        output_size=total)
    other = positions[positions != representatives[touched][member]]
    compact_prefix = (touched_lengths - 1).cumsum(0) - (touched_lengths - 1)
    extra = other[compact_prefix[inverse] + local]
    # Restore the stable global order including exact source-index ties.
    # The input of the stable sort must itself be in source order.
    chosen = torch.cat((representatives, extra)).sort().values
    return chosen[_stable_ranked_point_order(xyz[chosen], rank[chosen])]


def _cpu_sort_selected_representatives(xyz, grid, rank, positions, lengths,
                                       grid_resolution, *, bounded=False):
    """Resolve complete candidate runs by the original stable geometry path.

    Positions retain source order within each rank; lengths are in
    increasing rank order. Each group contains every candidate that
    can affect its representative. This routine does not draw grids
    or change the distance admission/compensated comparison.
    """
    total = positions.numel()
    capacity = lengths.numel()
    order = _stable_ranked_point_order(xyz[positions], rank[positions])
    positions = positions[order]
    if bounded or total >= _CPU_REPRESENTATIVE_MIN_POINTS:
        starts = lengths.cumsum(0) - lengths
        return positions[_cpu_grid_run_representatives(
            xyz, grid, positions, starts, lengths, grid_resolution)]
    centers = (grid[positions].float() + 0.5) * 2 / grid_resolution
    groups = torch.repeat_interleave(
        torch.arange(capacity, device=xyz.device), lengths, output_size=total)
    return positions[_grid_representatives(
        xyz[positions], centers, groups, capacity)]


def _cpu_finish_near_candidates(xyz, grid, rank, positions, lengths,
                                selected_ranks, grid_resolution):
    """Resolve an admitted set without sorting its proven singleton grids.

    The full selected runs have already passed the finite-distance check
    and their global minima are known. Every grid has at least one admitted
    record. If it has exactly one, that record must be its representative,
    regardless of its XYZ sort position. This is a statement about the
    entire run, not about a local block or the first rounded minimum.

    Grid keys are exact int64 ranks, and the output slots remain in the
    original selected-rank order. Preserve the supplied candidates
    and within-rank source order for competing groups. The recovery
    admission may already have suppressed provably redundant copies.
    """
    multiple = lengths > 1
    singleton_count = lengths.numel() - int(multiple.sum())
    # Partitioning is worthwhile for a materially sparse competition set.
    # Otherwise use the existing compact sort, avoiding an extra mapping
    # and gather to eliminate only a few already admitted records.
    if singleton_count == 0 or singleton_count * 4 < positions.numel():
        return _cpu_sort_selected_representatives(
            xyz, grid, rank, positions, lengths, grid_resolution)

    group = torch.searchsorted(selected_ranks, rank[positions])
    result = positions.new_empty(lengths.shape)
    if singleton_count == lengths.numel():
        # One proven candidate per exact grid; no geometry or XYZ sort.
        result[group] = positions
        return result

    single = ~multiple[group]
    result[group[single]] = positions[single]
    # Boolean indexing preserves the admitted subsequence's order.
    # The same representative kernel resolves all non-singleton grids;
    # dropping other grids cannot affect their minima or common scale.
    result[multiple] = _cpu_sort_selected_representatives(
        xyz, grid, rank, positions[~single], lengths[multiple],
        grid_resolution, bounded=positions.numel() >= _CPU_REPRESENTATIVE_MIN_POINTS)
    return result


def _cpu_selected_grid_representatives(xyz, grid, rank, positions, lengths,
                                       selected_ranks, grid_resolution):
    """Finish a draw from complete selected runs with stable source ties.

    `positions` must retain source order within each rank (but need not
    have the ranks in source order). `lengths` corresponds to increasing
    `selected_ranks`. All selected runs are complete on entry. When the
    bounded admission pass succeeds, the remaining stable subsequence
    contains every potential representative (earliest source among
    identical coordinates); otherwise sort all records.
    """
    if positions.numel() == lengths.numel():
        return positions[torch.argsort(rank[positions], stable=True)]

    near = _cpu_selected_near_candidates(
        xyz, grid, rank, positions, selected_ranks, grid_resolution)
    if near is not None:
        candidates, counts = near
        return _cpu_finish_near_candidates(
            xyz, grid, rank, candidates, counts, selected_ranks,
            grid_resolution)
    return _cpu_sort_selected_representatives(
        xyz, grid, rank, positions, lengths, grid_resolution)


# Expanding selected sparse runs used to build a group bank, an expanded
# order-index bank and the final source bank simultaneously. Keep only the
# final bank plus bounded point-sized scratch for large selected populations.
_CPU_SPARSE_RUN_EXPANSION_MIN_POINTS = 262144
_CPU_SPARSE_RUN_EXPANSION_BLOCK_POINTS = 65536


def _cpu_sparse_run_selections(first, lengths, total, block):
    """Yield bounded slices or index vectors into a stable rank permutation.

    Positive disjoint runs have nondecreasing first[i] - prefix[i].
    Equal offsets therefore describe contiguous selected intervals.
    Clip each block in compact-record coordinates, including blocks
    that start or end inside a long run.
    """
    prefix = np.empty(lengths.numel() + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(lengths.numpy(), out=prefix[1:])
    offsets = first.numpy() - prefix[:-1]
    for lo in range(0, total, block):
        hi = min(lo + block, total)
        begin = int(np.searchsorted(prefix, lo, side="right")) - 1
        end = int(np.searchsorted(prefix, hi - 1, side="right"))
        shift = int(offsets[begin])
        if shift == int(offsets[end - 1]):
            # Adjacent runs form one contiguous interval of rank_order,
            # including blocks whose endpoints are inside a run.
            yield slice(lo + shift, hi + shift)
            continue
        # Only runs intersecting this block contribute. Clip the first
        # and last lengths to the block, not to a whole-run budget.
        clipped = (np.minimum(prefix[begin + 1:end + 1], hi)
                   - np.maximum(prefix[begin:end], lo))
        indices = torch.repeat_interleave(
            torch.from_numpy(offsets[begin:end]), torch.from_numpy(clipped),
            output_size=hi - lo)
        indices.add_(torch.arange(lo, hi, device=first.device))
        del clipped
        yield indices


def _cpu_sparse_selected_blocks(rank_order, first, lengths, total, block):
    """Replay every selected source record in stable within-rank order."""
    for selection in _cpu_sparse_run_selections(first, lengths, total, block):
        yield rank_order[selection]


def _cpu_expand_selected_runs(rank_order, first, lengths, total):
    """Materialize complete runs only when the selected sort needs them.

    Keep the small-population vectorized expansion. For large
    populations, share the bounded replay logic with streamed admission;
    materialization still returns a compact, independent index bank.
    """
    if total < _CPU_SPARSE_RUN_EXPANSION_MIN_POINTS:
        groups = torch.repeat_interleave(
            torch.arange(lengths.numel(), device=rank_order.device),
            lengths, output_size=total)
        local_start = lengths.cumsum(0) - lengths
        indices = (torch.arange(total, device=rank_order.device)
                   + (first - local_start)[groups])
        return rank_order[indices]

    positions = rank_order.new_empty(total)
    block = _CPU_SPARSE_RUN_EXPANSION_BLOCK_POINTS
    for lo, selection in zip(
            range(0, total, block),
            _cpu_sparse_run_selections(first, lengths, total, block)):
        out = positions[lo:min(lo + block, total)]
        if isinstance(selection, slice):
            out.copy_(rank_order[selection])
        else:
            torch.index_select(rank_order, 0, selection, out=out)
    return positions


# Stream the large complete sparse population before allocating a second
# selected-source bank. The existing admission gate still owns the
# decision about candidate density and whether geometry work is useful.
_CPU_SPARSE_SELECTED_SCAN_MIN_POINTS = 262144


def _cpu_sorted_run_selection(keys, order, capacity, seed):
    """Count occupied grids and locate only the needed complete sorted runs.

    `keys` is either an exact int64 rank bank or the original [N,3] signed
    int64 grid bank when no lossless rank is available. `order` groups equal
    keys in lexicographic order; within-group ordering belongs to its caller
    (stable rank discovery or complete stable XYZ sorting).
    Every new key starts a run at its first sorted position. Each
    block owns the potential boundaries in [lo, hi), including comparison
    with the predecessor at lo-1. The first run always starts at zero.

    Retain at most `capacity` starts while counting. If more are found,
    keep just the per-block counts, draw the same sorted occupied-grid
    ordinals as the old full-offset path, and revisit only blocks containing
    requested starts or ends. In particular, singleton-heavy scans do not
    allocate a full occupied-grid offset bank. Neither rank values nor
    physical point coordinates are rounded, and no run is truncated.
    """
    key_bank = keys.numpy()
    permutation = order.numpy()
    n = permutation.size
    block = _CPU_REPRESENTATIVE_BLOCK_POINTS
    counts = np.empty((n - 1 + block - 1) // block, dtype=np.int64)
    small = np.empty(capacity, dtype=np.int64)
    small[0] = 0
    group_count = 1

    def changes(lo, hi):
        ordered = key_bank[permutation[lo - 1:hi]]
        if key_bank.ndim == 1:
            return ordered[1:] != ordered[:-1]
        # Compare integer components directly. In particular, subtracting
        # signed keys, converting to FP64, or packing a wide box can lose
        # boundaries at the int64 endpoints. Scratch spans just this block.
        changed = ordered[1:, 0] != ordered[:-1, 0]
        changed |= ordered[1:, 1] != ordered[:-1, 1]
        changed |= ordered[1:, 2] != ordered[:-1, 2]
        return changed

    for bi, lo in enumerate(range(1, n, block)):
        hi = min(lo + block, n)
        changed = changes(lo, hi)
        if small is not None:
            local = np.flatnonzero(changed)
            k = local.size
            if group_count + k <= capacity:
                small[group_count:group_count + k] = local + lo
            else:
                # No complete-offset bank is needed on the over-capacity
                # path. Release even the cached prefix before drawing.
                small = None
            del local
        else:
            k = np.count_nonzero(changed)
        counts[bi] = k
        group_count += k
        del changed

    if small is not None:
        # Equal/under-capacity paths need every occupied rank; no grid
        # permutation is drawn. Return independent compact int64 storage.
        first = small[:group_count].copy()
        lengths = np.diff(first, append=n)
        return group_count, torch.from_numpy(first), torch.from_numpy(lengths)

    g = torch.Generator(device=keys.device).manual_seed(seed)
    selected = torch.randperm(group_count, generator=g,
                              device=keys.device)[:capacity].sort().values
    if group_count == n:
        # All runs are singleton, so the occupied ordinal is the sorted
        # position itself. There is no boundary bank or replay at all.
        return group_count, selected, torch.ones_like(selected)

    # Locate the start and successor ordinal of each selected grid.
    # Ordinal 0 and the terminal sentinel are known without a replay.
    chosen = selected.numpy()
    requests, inverse = np.unique(np.concatenate((chosen, chosen + 1)),
                                  return_inverse=True)
    resolved = np.empty_like(requests)
    begin = int(requests[0] == 0)
    end = requests.size - int(requests[-1] == group_count)
    if begin:
        resolved[0] = 0
    if end < requests.size:
        resolved[-1] = n
    interior = requests[begin:end]

    # Boundary ordinal j>0 is the (j-1)-th change across all blocks.
    # Right search skips blocks with zero changes (including long runs).
    np.cumsum(counts, out=counts)
    blocks = np.searchsorted(counts, interior - 1, side="right")
    i = 0
    while i < blocks.size:
        bi = int(blocks[i])
        stop = int(np.searchsorted(blocks, bi, side="right"))
        lo = 1 + bi * block
        hi = min(lo + block, n)
        previous = int(counts[bi - 1]) if bi else 0
        local = np.flatnonzero(changes(lo, hi))
        resolved[begin + i:begin + stop] = (
            local[interior[i:stop] - 1 - previous] + lo)
        i = stop

    first = resolved[inverse[:capacity]]
    lengths = resolved[inverse[capacity:]] - first
    return group_count, torch.from_numpy(first), torch.from_numpy(lengths)


def _cpu_sparse_rank_run_selection(rank, rank_order, capacity, seed):
    """Stable-rank discovery uses the same exact complete-run selector."""
    return _cpu_sorted_run_selection(rank, rank_order, capacity, seed)


# Complete XYZ-sort fallback still needs only the requested run boundaries
# when its output is small relative to a large scan. Keep ordinary CPU and
# CUDA paths unchanged, including the existing representative block policy.
_CPU_SORTED_RUN_SELECTION_MIN_POINTS = 262144


# A box without a lossless int64 rank can still discover occupied cells
# using its original three signed grid columns. Restrict this trial to
# large, low-output CPU scans; never impose a limit on legal grid keys.
_CPU_UNENCODABLE_SELECTION_MIN_POINTS = 262144


# Reuse complete integer-grid discovery for dense selected populations
# in both sparse encodable and unencodable integer boxes.
# The physical-order workset holds whole runs, never an arbitrary slice
# of one cell. The packed CPU sort amortizes at this smaller block size;
# very small worksets still use the original numeric stable sorts.
_CPU_COMPLETE_RUN_SORT_PACKED_MIN_POINTS = 8192


def _cpu_unsorted_large_grid_representative(xyz, grid, order, first, length,
                                           grid_resolution):
    """Nearest source-stable integer-run position without a full XYZ sort.

    Use the same global FP32 minimum, admission band and common binary
    refinement scale as the physical-order kernel. Within an exact
    distance-key tie, minimize numeric XYZ and then retain the earliest
    source. A single distinct near family needs no refined distance.
    Otherwise compact exact duplicates inside bounded candidate chunks;
    a family crossing chunk boundaries can be compared again, without
    retaining a run-sized distinct bank. Runs not touched by a complement
    draw (including representative-only calls) can use this reduction.
    """
    stop = first + length
    block = _CPU_REPRESENTATIVE_BLOCK_POINTS
    center = (grid[order[first]].float() + 0.5) * 2 / grid_resolution

    def values(lo):
        points = xyz.index_select(0, order[lo:min(lo + block, stop)])
        delta = points - center
        return points, delta, delta.square().sum(dim=-1)

    minimum = xyz.new_tensor(float("inf"))
    for lo in range(first, stop, block):
        points, delta, distance = values(lo)
        if not bool(torch.isfinite(distance).all()):
            raise DataError("non-finite distance to sampling grid center")
        minimum = torch.minimum(minimum, distance.min())
        del points, delta, distance

    cutoff = _grid_distance_cutoff(minimum)
    largest = xyz.new_zeros(())
    first_near = None
    multiple = False
    for lo in range(first, stop, block):
        points, delta, distance = values(lo)
        near = (distance <= cutoff).nonzero(as_tuple=True)[0]
        if near.numel():
            largest = torch.maximum(largest, delta[near].abs().amax())
            if first_near is None:
                first_near = lo + int(near[0])
            if not multiple:
                multiple = bool((points[near] != xyz[order[first_near]]).any())
        del points, delta, distance, near
    if not multiple:
        # The nonempty near band contains just one numeric XYZ family.
        # Its first source is also the first rounded minimum in XYZ order.
        return first_near

    power = torch.frexp(largest)[1]
    best_high = xyz.new_tensor(float("inf"))
    best_low = xyz.new_tensor(float("inf"))
    winner = None
    for lo in range(first, stop, block):
        points, delta, distance = values(lo)
        near = (distance <= cutoff).nonzero(as_tuple=True)[0]
        del delta, distance
        for start in range(0, near.numel(), _GRID_REFINEMENT_CHUNK):
            idx = near[start:start + _GRID_REFINEMENT_CHUNK]
            candidates = points[idx]
            if idx.numel() > 1:
                # Sort only the bounded near chunk (never the whole run).
                # The original numeric/packed sorter preserves the earliest
                # source for each equal XYZ, including both zero signs.
                physical = _stable_ranked_point_order(
                    candidates, idx.new_zeros(idx.numel()),
                    packed_min_points=_CPU_COMPLETE_RUN_SORT_PACKED_MIN_POINTS)
                candidates = candidates[physical]
                distinct = torch.ones_like(idx, dtype=torch.bool)
                distinct[1:] = (candidates[1:] != candidates[:-1]).any(dim=-1)
                idx = idx[physical[distinct]]
                candidates = candidates[distinct]
                del physical, distinct
            high, low = spatial_squared_distance_key(
                candidates, center.expand(idx.numel(), 3),
                power.expand(idx.numel()))
            local_high = high.min()
            match = high == local_high
            local_low = low.masked_fill(~match, float("inf")).min()
            better = bool((local_high < best_high) |
                          ((local_high == best_high) & (local_low < best_low)))
            equal = bool((local_high == best_high) & (local_low == best_low))
            if better or equal:
                # Local candidates are in numeric XYZ order. Across chunks
                # compare their winning coordinates, not local indices.
                local = int(idx[(match & (low == local_low)).nonzero(
                    as_tuple=True)[0][0]])
                if better:
                    best_high, best_low = local_high, local_low
                    winner = lo + local
                else:
                    previous = xyz[order[winner]]
                    point = points[local]
                    different = (point != previous).nonzero(as_tuple=True)[0]
                    if different.numel() and bool(
                            point[different[0]] < previous[different[0]]):
                        winner = lo + local
                    del previous, point, different
            del idx, candidates, high, low, match
        del points, near
    return winner


def _cpu_long_run_physical_order(xyz, source):
    """Return absolute source rows in exact physical order for a drawn run.

    Input indices are already in original source order. A single cell
    needs only the 96 physical coordinate bits: indexed packed sorting
    gathers bounded XYZ blocks and avoids a redundant constant grid key.
    On a stored subnormal, use the established stable Torch numeric
    ordering on individual coordinate columns, not a bitwise tie rule.
    The key banks and permutation scale with this *touched run*, not
    necessarily with the scan; NumPy's internal sort scratch is not bounded.
    """
    if source.numel() >= _CPU_COMPLETE_RUN_SORT_PACKED_MIN_POINTS:
        local = _cpu_packed_point_order(xyz, None, source=source)
        if local is not None:
            return source[local]
    # The same stable least-significant-axis-first passes as
    # _stable_xyz_order, without retaining a gathered [L,3] array.
    physical = source
    for column in (xyz[:, 2], xyz[:, 1], xyz[:, 0]):
        physical = physical[torch.argsort(column[physical], stable=True)]
    return physical


def _cpu_sort_complete_grid_run_blocks(xyz, grid, grid_order, first, lengths,
                                       grid_resolution, *, fill=0, seed=0):
    """Choose representatives from complete, source-stable integer runs.

    Grid discovery already supplies the exact increasing cell order. Fit
    as many complete selected runs as possible in one bounded workset,
    assign local integer group keys, sort physical XYZ stably, then reuse
    the existing distance/refinement kernel. An oversized run without a
    draw uses bounded source-order representative reduction. Only if a
    complement ordinal actually touches an oversized run do we order
    its complete physical population, using indexed XYZ keys and bounded
    representative geometry. Never sort an untouched oversized run just
    because another cell needs an extra record.

    No complete selected-source bank is constructed. Short worksets
    and untouched long runs stay bounded; a drawn long run may require
    run-sized physical keys. Output slots remain in occupied-grid order,
    and each equal XYZ key retains its original source identity.

    With a positive fill, the caller supplies *all* occupied runs. A run
    of length L contributes exactly L-1 consecutive complement records,
    regardless of the representative's physical position. Draw the
    original global complement permutation prefix once, sort just that
    prefix, and map its ordinals within each complete physical workset.
    No remaining-population bank is needed. Physical permutations for
    oversized drawn runs are local and released before the next run;
    one such run may still contain nearly the entire scan. Sorting the
    prefix is valid because output order is stable grid/XYZ/source order,
    not the order in which extras were drawn.
    """
    limit = _CPU_REPRESENTATIVE_BLOCK_POINTS
    prefix = np.empty(lengths.numel() + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(lengths.numpy(), out=prefix[1:])
    count = lengths.numel()
    if fill:
        # Keep only the compact sorted prefix of the original randperm.
        # L-1 ordinals per occupied cell locate draws independently of
        # the representative or physical ordering of that cell.
        g = torch.Generator(device=xyz.device).manual_seed(seed)
        drawn = torch.randperm(xyz.shape[0] - count, generator=g,
                               device=xyz.device)[:fill].sort().values
        drawn_np = drawn.numpy()
    result = first.new_empty(count + fill)
    draw_at = 0
    i = 0
    while i < count:
        if int(lengths[i]) > limit:
            start, length = int(first[i]), int(lengths[i])
            draw_end = draw_at
            if fill:
                after = int(prefix[i + 1]) - (i + 1)
                draw_end = int(np.searchsorted(drawn_np, after, side="left"))
            if draw_end == draw_at:
                position = _cpu_unsorted_large_grid_representative(
                    xyz, grid, grid_order, start, length, grid_resolution)
                result[i + draw_at] = grid_order[position]
            else:
                # The draw belongs to this exact L-1 complement, not
                # to source-order rows or a deduplicated coordinate set.
                # Order just this touched run and exclude its one
                # representative by physical position.
                physical = _cpu_long_run_physical_order(
                    xyz, grid_order[start:start + length])
                position = _cpu_large_grid_representative(
                    xyz, grid, physical, 0, length, grid_resolution)
                representative = physical.new_tensor([position])
                before = int(prefix[i]) - i
                local = drawn[draw_at:draw_end] - before
                extra = _cpu_complement_positions(representative, local)
                take = torch.cat((representative, extra)).sort().values
                result[i + draw_at:i + 1 + draw_end] = physical[take]
                del physical, representative, local, extra, take
            draw_at = draw_end
            i += 1
            continue
        end = int(np.searchsorted(prefix, int(prefix[i]) + limit,
                                  side="right")) - 1
        total = int(prefix[end] - prefix[i])
        block_lengths = lengths[i:end]
        groups = torch.repeat_interleave(
            torch.arange(end - i, device=xyz.device), block_lengths,
            output_size=total)
        start = int(first[i])
        if int(first[end - 1]) + int(lengths[end - 1]) - start == total:
            source = grid_order[start:start + total]
        else:
            local_start = block_lengths.cumsum(0) - block_lengths
            positions = (torch.arange(total, device=xyz.device)
                         + (first[i:end] - local_start)[groups])
            source = grid_order[positions]
            del positions

        points = xyz.index_select(0, source)
        physical = _stable_ranked_point_order(
            points, groups, packed_min_points=_CPU_COMPLETE_RUN_SORT_PACKED_MIN_POINTS)
        # `groups` is already in increasing compact cell order. Sorting
        # by that primary key leaves its sequence unchanged. Derive the
        # centers from the original signed-int64 grid coordinates.
        run_centers = (grid.index_select(0, grid_order[first[i:end]]).float()
                       + 0.5) * 2 / grid_resolution
        representatives = _grid_representatives(
            points[physical], run_centers[groups], groups, end - i)
        if fill:
            # Complement ordinals before this block equal its point
            # prefix minus its one-representative-per-run prefix.
            before = int(prefix[i]) - i
            after = int(prefix[end]) - end
            draw_end = int(np.searchsorted(drawn_np, after, side="left"))
            if draw_end != draw_at:
                local = drawn[draw_at:draw_end] - before
                extras = _cpu_complement_positions(representatives, local)
                take = torch.cat((representatives, extras)).sort().values
                result[i + draw_at:end + draw_end] = source[physical[take]]
                del local, extras, take
            else:
                result[i + draw_at:end + draw_end] = source[physical[representatives]]
            draw_at = draw_end
        else:
            result[i:end] = source[physical[representatives]]
        # Do not retain the preceding block's physical keys, positions
        # or gathered points across the next block's allocations.
        del source, points, physical, representatives, run_centers, groups
        i = end
    return result


def _cpu_select_unencodable_over_capacity(xyz, grid, capacity, grid_resolution, seed):
    """Discover wide-grid occupancy before sorting selected physical rows.

    Stable integer-only discovery preserves source order within each cell.
    The run selector operates on the original signed keys, so its occupied
    ordinals and complete run lengths are identical to full XYZ sorting.
    Low-density over-capacity draws keep the compact selected sort.
    At equal capacity or higher selected density, complete short runs
    can instead be sorted in bounded physical worksets. Under capacity
    uses the same worksets with exact complement-ordinal mapping. Long
    runs without draws use a bounded unsorted reduction; only touched
    long runs need their own exact physical ordering.

    Compact group ordinals are exact keys *only* for the selected runs.
    They neither encode nor narrow the original three-axis coordinates;
    actual FP32 centers are still computed from those original keys.
    """
    n = xyz.shape[0]
    if (n < _CPU_UNENCODABLE_SELECTION_MIN_POINTS or capacity > n // 4):
        return None

    keys = grid.numpy()
    grid_order = torch.from_numpy(np.lexsort(
        (keys[:, 2], keys[:, 1], keys[:, 0])).astype(np.int64, copy=False))
    group_count, first, lengths = _cpu_sorted_run_selection(
        grid, grid_order, capacity, seed)
    if group_count < capacity:
        # All occupied runs are present, in increasing grid order.
        # Their L-1 complement sizes locate every draw before XYZ sorting.
        return _cpu_sort_complete_grid_run_blocks(
            xyz, grid, grid_order, first, lengths, grid_resolution,
            fill=capacity - group_count, seed=seed)
    total = int(lengths.sum())
    if total > n // 4:
        # This includes equal capacity (total == n). No complement draw
        # is needed, and integer discovery already has every selected
        # complete run. Avoid repeating the whole-scan physical sort
        # using short physical worksets or long-run streaming reduction.
        return _cpu_sort_complete_grid_run_blocks(
            xyz, grid, grid_order, first, lengths, grid_resolution)
    if total == capacity:
        # Every selected cell is a singleton: the occupied order is
        # already final, and the original path also skips distances.
        return grid_order[first]

    positions = _cpu_expand_selected_runs(grid_order, first, lengths, total)
    del grid_order, first
    # The expansion groups complete runs in increasing cell order and
    # preserves ascending original source positions within each run.
    # A stable sort of these compact ordinals and XYZ is consequently
    # exactly the restriction of the full lexicographic point order.
    groups = torch.repeat_interleave(
        torch.arange(capacity, device=xyz.device), lengths, output_size=total)
    order = _stable_ranked_point_order(xyz[positions], groups)
    positions = positions[order]
    del order
    if total >= _CPU_REPRESENTATIVE_MIN_POINTS:
        del groups
        starts = lengths.cumsum(0) - lengths
        return positions[_cpu_grid_run_representatives(
            xyz, grid, positions, starts, lengths, grid_resolution)]
    centers = (grid[positions].float() + 0.5) * 2 / grid_resolution
    return positions[_grid_representatives(
        xyz[positions], centers, groups, capacity)]


# Sparse rank discovery has already paid for a stable integer permutation.
# Retain it for a bounded physical-sort fallback on large scans rather than
# repeating whole-scan sorting after complete near admission declines.
_CPU_SPARSE_COMPLETE_RUN_SORT_MIN_POINTS = 262144


def _cpu_select_sparse_over_capacity(xyz, grid, rank, capacity, grid_resolution, seed):
    """Discover sparse occupied ranks before sorting selected XYZ.

    The mixed-radix rank gives exact grid identity and ordering. Stable
    integer sorting preserves ascending source position within each run.
    Draw the same occupied-grid ordinals as the full sorter. Keep the
    compact selected sort for low density and the bounded near replay
    for skewed draws, equal capacity and small under-capacity deficits.

    If a large scan's near path is unavailable or declines, reuse the
    existing integer permutation to sort complete runs in bounded physical
    worksets, including streaming untouched long runs. Under capacity,
    resolve the original complement draw and order only drawn long runs.
    Ineligible scans still use the original whole-scan fallback. No
    partial near population is used.
    """
    n = xyz.shape[0]
    if n < _CPU_SPARSE_OCCUPANCY_MIN_POINTS or capacity > n // 4:
        return None
    rank_order = torch.from_numpy(np.argsort(rank.numpy(), kind="stable").astype(
        np.int64, copy=False))
    group_count, first, lengths = _cpu_sparse_rank_run_selection(
        rank, rank_order, capacity, seed)
    block_fallback = n >= _CPU_SPARSE_COMPLETE_RUN_SORT_MIN_POINTS

    if group_count <= capacity:
        # All occupied runs are present. Retain discovery storage during
        # the near attempt only for large scans eligible for complete-run
        # reuse, including oversized runs under capacity. If the near
        # route succeeds it remains the preferred result.
        eligible = (_cpu_near_admission_eligible(n, group_count) and
                    (group_count < capacity or
                     n >= _CPU_SPARSE_SELECTED_SCAN_MIN_POINTS))
        if eligible:
            occupied = rank[rank_order[first]]
            if not block_fallback:
                del rank_order, first
            if group_count < capacity:
                result = _cpu_under_capacity_near_fill(
                    xyz, grid, rank, occupied, lengths, capacity,
                    grid_resolution, seed)
            else:
                result = _cpu_all_occupied_representatives(
                    xyz, grid, rank, occupied, grid_resolution)
            if result is not None or not block_fallback:
                return result
            del occupied
        if block_fallback:
            # A declined near fill has not drawn a complement permutation.
            # Complete-run sorting uses the original seed and population.
            return _cpu_sort_complete_grid_run_blocks(
                xyz, grid, rank_order, first, lengths, grid_resolution,
                fill=capacity - group_count, seed=seed)
        return None

    total = int(lengths.sum())
    high_density = total > n // 4
    if high_density and (total < _CPU_SPARSE_SELECTED_SCAN_MIN_POINTS
                         or not _cpu_near_admission_eligible(total, capacity)):
        if block_fallback:
            return _cpu_sort_complete_grid_run_blocks(
                xyz, grid, rank_order, first, lengths, grid_resolution)
        return None
    if total == capacity:
        # Selected singleton runs already have the final grid ordering.
        return rank_order[first]

    selected_ranks = rank[rank_order[first]]
    if total >= _CPU_SPARSE_SELECTED_SCAN_MIN_POINTS:
        def source_blocks():
            return _cpu_sparse_selected_blocks(
                rank_order, first, lengths, total, _CPU_SELECTED_NEAR_BLOCK_POINTS)

        # The original stable permutation is retained only while replay
        # or the complete-run fallback needs it. Complete minima/finite
        # checking precede admission.
        near = _cpu_selected_near_from_blocks(
            xyz, grid, rank, source_blocks, total, selected_ranks, grid_resolution)
        if near is not None:
            del rank_order, first
            candidates, counts = near
            return _cpu_finish_near_candidates(
                xyz, grid, rank, candidates, counts, selected_ranks, grid_resolution)

        if high_density:
            # A rejected near set cannot justify a complete selected bank.
            # Sort only whole bounded runs using the discovered ordinals;
            # long runs use a source-order global distance reduction.
            if block_fallback:
                return _cpu_sort_complete_grid_run_blocks(
                    xyz, grid, rank_order, first, lengths, grid_resolution)
            return None

        # Admission was considered already. Restore the complete runs
        # exactly once, then use the full selected sort without retrying
        # the candidate pass.
        positions = _cpu_expand_selected_runs(rank_order, first, lengths, total)
        del rank_order, first
        return _cpu_sort_selected_representatives(
            xyz, grid, rank, positions, lengths, grid_resolution)

    positions = _cpu_expand_selected_runs(rank_order, first, lengths, total)
    del rank_order, first
    return _cpu_selected_grid_representatives(
        xyz, grid, rank, positions, lengths, selected_ranks, grid_resolution)


# Large dense-occupancy draws need not create an N-record selection mask
# or a complete selected-source index bank before near-candidate admission.
_CPU_DENSE_SELECTED_SCAN_MIN_POINTS = 262144


def _cpu_dense_selected_blocks(rank_np, keep):
    """Replay the selected source population, in original source order.

    The dense occupancy table is bounded by the caller. Slice before
    looking up membership so mask, nonzero and index scratch all scale
    with a scan block, not with the number of input or selected records.
    Empty blocks are skipped; duplicates are independent source records.
    """
    block = _CPU_SELECTED_NEAR_BLOCK_POINTS
    for lo in range(0, len(rank_np), block):
        hi = min(lo + block, len(rank_np))
        local = np.flatnonzero(keep[rank_np[lo:hi]]).astype(np.int64, copy=False)
        if local.size:
            local += lo
            yield torch.from_numpy(local)


def _cpu_materialize_selected_blocks(source_blocks, total):
    """Make the complete source bank only when a full selected sort needs it."""
    positions = torch.empty(total, dtype=torch.long, device="cpu")
    used = 0
    for source in source_blocks():
        end = used + source.numel()
        positions[used:end].copy_(source)
        used = end
    if used != total:
        raise RuntimeError("selected source count changed during occupancy replay")
    return positions


# A large bounded histogram can itself have nearly one occupied cell per
# record. Avoid an int64 index for every occupied cell when only a small
# output bank is needed. Ordinary default-resolution histograms keep the
# single vectorized discovery path.
_CPU_DENSE_OCCUPANCY_MIN_CELLS = 262144
_CPU_DENSE_OCCUPANCY_BLOCK_CELLS = 65536


def _cpu_dense_occupied_selection(counts, capacity, seed):
    """Return the exact occupied count and the sorted ranks to consume.

    Counts are a dense CPU bincount of the exact nonnegative grid ranks.
    The j-th occupied cell is the j-th nonzero count in ascending rank
    order, independent of its multiplicity. Retain the original local
    randperm of that population, including its length and sorted prefix.
    Equal/under-capacity populations consume all occupied ranks without
    a draw (the later complement draw is unchanged).

    Large histograms are counted in bounded slices. Resolve only slices
    containing requested occupied ordinals, or collect all nonzeros when
    the entire population fits. No full occupied-rank bank is needed on
    this path, even if every histogram cell is occupied.
    """
    def draw(count):
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randperm(count, generator=g, device="cpu")[
            :capacity].sort().values.numpy()

    span = counts.size
    if (span < _CPU_DENSE_OCCUPANCY_MIN_CELLS or capacity > span // 4):
        occupied = np.flatnonzero(counts)
        count = occupied.size
        return count, occupied[draw(count)] if count > capacity else occupied

    block = _CPU_DENSE_OCCUPANCY_BLOCK_CELLS
    prefix = np.empty((span + block - 1) // block, dtype=np.int64)
    for bi, lo in enumerate(range(0, span, block)):
        prefix[bi] = np.count_nonzero(counts[lo:lo + block])
    np.cumsum(prefix, out=prefix)
    count = int(prefix[-1])

    if count <= capacity:
        selected = np.empty(count, dtype=np.int64)
        used = 0
        for bi, end in enumerate(prefix):
            end = int(end)
            if end == used:
                continue
            lo = bi * block
            selected[used:end] = np.flatnonzero(counts[lo:lo + block]) + lo
            used = end
        return count, selected

    ordinals = draw(count)
    if count == span:
        # With no holes, occupied ordinals are already exact ranks.
        return count, ordinals

    # Right search skips empty blocks and treats the final ordinal in a
    # block and the first ordinal in its successor as distinct cells.
    blocks = np.searchsorted(prefix, ordinals, side="right")
    selected = np.empty(capacity, dtype=np.int64)
    i = 0
    while i < capacity:
        bi = int(blocks[i])
        stop = int(np.searchsorted(blocks, bi, side="right"))
        lo = bi * block
        previous = int(prefix[bi - 1]) if bi else 0
        local = np.flatnonzero(counts[lo:lo + block])
        selected[i:stop] = local[ordinals[i:stop] - previous] + lo
        i = stop
    return count, selected


# The dense histogram already fixes occupied ordinals and run lengths.
# Only build the stable integer permutation after near admission declines;
# successful near replays must not pay for or retain that permutation.
_CPU_DENSE_COMPLETE_RUN_SORT_MIN_POINTS = 262144


def _cpu_dense_complete_run_fallback(xyz, grid, rank_np, selected, lengths,
                                     capacity, grid_resolution, seed, *, fill=0):
    """Recover exact selected runs from dense counts, not physical keys.

    The selected ranks and lengths are in the original occupied-cell
    order. Sort only the integer rank bank, stably by source position.
    Search through the permutation to locate each complete run without
    gathering a second scan-sized sorted rank array. No additional cell
    draw is needed. The shared complete-run sorter preserves physical
    XYZ/source ties and, when all cells are present, complement ordinals.
    Oversized runs without draws stream the distance reduction without
    a complete physical sort. Only drawn oversized runs need local XYZ
    ordering. No extra grid draw is needed for under-capacity scans.
    """
    n = xyz.shape[0]
    if n < _CPU_DENSE_COMPLETE_RUN_SORT_MIN_POINTS or capacity > n // 4:
        return None

    order = np.argsort(rank_np, kind="stable").astype(np.int64, copy=False)
    first = np.searchsorted(rank_np, selected, side="left", sorter=order)
    return _cpu_sort_complete_grid_run_blocks(
        xyz, grid, torch.from_numpy(order),
        torch.from_numpy(first.astype(np.int64, copy=False)),
        torch.from_numpy(lengths), grid_resolution, fill=fill, seed=seed)


def _cpu_select_over_capacity(xyz, grid, rank, capacity, grid_resolution, seed):
    """Select occupied ranks before XYZ sorting; return source-local rows.

    `rank` is the exact nonnegative mixed-radix lexicographic grid key.
    When occupied grids equal capacity, every representative is needed
    but no draw or random fill is required. When they exceed capacity,
    the uniform grid draw is independent of within-grid order and
    distances. The sorted selected ranks identify exactly the same runs as
    the original full lexicographic sort. Sort only those records,
    including their stable source-order ties, then use the existing
    representative kernel. No point is removed from a selected grid.

    For a small under-capacity deficit, the exact complement ordinals can
    instead identify complete drawn runs before sorting. On a declined
    near path for large dense scans, recover complete bounded integer
    runs using the already chosen occupied ranks. Return None when no
    bounded route can finish. A discarded trial draw uses a local
    generator, so all external RNG states are unaffected.
    """
    n = xyz.shape[0]
    # Check the actual observed box before bincount can allocate a dense
    # array. Its span must also be proportional to this input's size.
    rank_np = rank.numpy()
    max_rank = int(rank_np.max())
    if max_rank >= min(_CPU_GRID_OCCUPANCY_MAX_CELLS, 4 * n):
        return _cpu_select_sparse_over_capacity(
            xyz, grid, rank, capacity, grid_resolution, seed)
    counts = np.bincount(rank_np)
    group_count, selected = _cpu_dense_occupied_selection(counts, capacity, seed)
    lengths = counts[selected]
    span = counts.size
    # Retain only compact selected ranks and counts during geometry work.
    # A declined near route can recover stable integer runs without
    # holding the histogram or permutation across a successful replay.
    del counts

    if group_count <= capacity:
        if (n >= _CPU_DENSE_SELECTED_SCAN_MIN_POINTS
                and _cpu_near_admission_eligible(n, group_count)):
            occupied = torch.from_numpy(selected)
            if group_count < capacity:
                result = _cpu_under_capacity_near_fill(
                    xyz, grid, rank, occupied, torch.from_numpy(lengths),
                    capacity, grid_resolution, seed)
            else:
                result = _cpu_all_occupied_representatives(
                    xyz, grid, rank, occupied, grid_resolution)
            if result is not None:
                return result
        # All occupied runs are present. A declined near fill has not
        # drawn extras; retain the exact original complement population.
        return _cpu_dense_complete_run_fallback(
            xyz, grid, rank_np, selected, lengths, capacity,
            grid_resolution, seed, fill=capacity - group_count)

    total = int(lengths.sum())
    # Skewed occupancy can leave nearly the whole scan selected yet only
    # a few distinct near coordinates per cell. Allow the bounded replay
    # before declining, but keep the old density gate for full sorting.
    high_density = total * 4 > n * 3
    if high_density and (n < _CPU_DENSE_SELECTED_SCAN_MIN_POINTS
                         or not _cpu_near_admission_eligible(total, capacity)):
        return _cpu_dense_complete_run_fallback(
            xyz, grid, rank_np, selected, lengths, capacity,
            grid_resolution, seed)
    keep = np.zeros(span, dtype=np.bool_)
    keep[selected] = True
    run_lengths = torch.from_numpy(lengths)
    selected_ranks = torch.from_numpy(selected)
    if n < _CPU_DENSE_SELECTED_SCAN_MIN_POINTS:
        # Small scans retain the original vectorized discovery.
        positions = torch.from_numpy(np.flatnonzero(keep[rank_np]))
        return _cpu_selected_grid_representatives(
            xyz, grid, rank, positions, run_lengths, selected_ranks, grid_resolution)

    def source_blocks():
        return _cpu_dense_selected_blocks(rank_np, keep)

    if total != capacity:
        # Prove the near set using the entire selected population, without
        # materializing it. Admission is all-or-nothing; on rejection the
        # replay below recovers every original selected record.
        near = _cpu_selected_near_from_blocks(
            xyz, grid, rank, source_blocks, total, selected_ranks, grid_resolution)
        if near is not None:
            candidates, counts = near
            return _cpu_finish_near_candidates(
                xyz, grid, rank, candidates, counts, selected_ranks, grid_resolution)

    if high_density:
        # No complete selected-source allocation after a failed replay.
        # Release membership storage before building the integer order.
        del source_blocks, keep
        return _cpu_dense_complete_run_fallback(
            xyz, grid, rank_np, selected, lengths, capacity,
            grid_resolution, seed)
    positions = _cpu_materialize_selected_blocks(source_blocks, total)
    if total == capacity:
        # Preserve the old all-selected-singletons shortcut (no distances).
        return positions[torch.argsort(rank[positions], stable=True)]
    # Admission was already considered; do not repeat its two scans.
    return _cpu_sort_selected_representatives(
        xyz, grid, rank, positions, run_lengths, grid_resolution)


# Grid preparation for large CPU scans. The final signed-int64 grid is
# still one key per record; floating-point grid arithmetic and validation
# need not retain a scan-sized temporary. A mask-less raw scan also has
# an implicit identity source map, not a second bank of source indices.
_CPU_GRID_BUILD_MIN_POINTS = 262144
_CPU_GRID_BUILD_BLOCK_POINTS = 65536


def _sampling_grid(xyz, grid_resolution):
    """Compute the original FP32 floor(x * resolution / 2) grid.

    Large CPU scans retain only the integer destination plus bounded
    floating-point work. Preserve the original validation precedence:
    any nonfinite coordinate/key wins over a finite out-of-int64 key,
    even when the latter occurs in an earlier block. Never convert an
    invalid key or expose partially constructed keys to sampling.
    """
    if (xyz.device.type != "cpu"
            or xyz.shape[0] < _CPU_GRID_BUILD_MIN_POINTS):
        grid_fp = torch.floor(xyz * grid_resolution / 2)
        if not bool(torch.isfinite(xyz).all() & torch.isfinite(grid_fp).all()):
            raise DataError("non-finite sampling coordinates or grid keys")
        if bool(((grid_fp < -(2.0 ** 63)) | (grid_fp >= 2.0 ** 63)).any()):
            raise DataError("sampling grid key exceeds signed int64 range")
        return grid_fp.to(torch.int64)

    grid = torch.empty(xyz.shape, device=xyz.device, dtype=torch.int64)
    outside = False
    for start in range(0, xyz.shape[0], _CPU_GRID_BUILD_BLOCK_POINTS):
        stop = min(start + _CPU_GRID_BUILD_BLOCK_POINTS, xyz.shape[0])
        part = xyz[start:stop]
        grid_fp = torch.floor(part * grid_resolution / 2)
        if not bool(torch.isfinite(part).all() & torch.isfinite(grid_fp).all()):
            raise DataError("non-finite sampling coordinates or grid keys")
        if not outside:
            outside = bool(((grid_fp < -(2.0 ** 63)) |
                            (grid_fp >= 2.0 ** 63)).any())
            if not outside:
                # Valid FP32 integral keys convert exactly to int64.
                # copy_ casts directly into the final destination.
                grid[start:stop].copy_(grid_fp)
    if outside:
        raise DataError("sampling grid key exceeds signed int64 range")
    return grid


def _cpu_complement_positions(representatives, drawn):
    """Map remaining-population ordinals to stable physical positions.

    If r_i is the i-th excluded position (zero-based), r_i - i is the
    number of remaining positions strictly before it. These boundaries
    are nondecreasing, including repeated values for adjacent exclusions.
    For a remaining-population ordinal j, the number of excluded positions
    before its source position is upper_bound(r_i - i, j). Thus j plus
    that count is exactly the j-th position of the old stable complement.
    Only the requested ordinals are mapped; no full complement bank is
    needed. Return fresh compact storage, not a view of the permutation.
    """
    boundaries = representatives - torch.arange(
        representatives.numel(), dtype=torch.long, device=representatives.device)
    return torch.searchsorted(boundaries, drawn, right=True).add_(drawn)


def _cpu_sparse_random_fill(n, representatives, count, generator):
    """Draw the original CPU permutation prefix, then map its ordinals.

    Preserve the exact permutation length, device, dtype and local RNG.
    Duplicate coordinates remain independent records.
    """
    drawn = torch.randperm(n - representatives.numel(), generator=generator,
                           device=representatives.device)[:count]
    return _cpu_complement_positions(representatives, drawn)


@torch.no_grad()
def spatial_sample(points: torch.Tensor, capacity: int, grid_resolution: int,
                   seed: int, mask: torch.Tensor | None = None) -> SpaceSample:
    """Select real points, returning fixed capacity and source-local indices.

    Stable lexicographic order is (grid_x, grid_y, grid_z, x, y, z, source index).
    Uses only a local generator on the input device. Does not normalize data.
    """
    _integer(capacity, "capacity", 1)
    _integer(grid_resolution, "grid_resolution", 1)
    _integer(seed, "sampling seed", maximum=MAX_SEED)
    if points.ndim != 2 or points.shape[1] != 3:
        raise DataError("spatial_sample expects [M,3] points")
    implicit_source = (mask is None and points.device.type == "cpu"
                       and points.shape[0] >= _CPU_GRID_BUILD_MIN_POINTS)
    if mask is None and not implicit_source:
        mask = torch.ones(points.shape[0], device=points.device, dtype=torch.bool)
    if mask is not None and (mask.shape != (points.shape[0],)
                             or mask.dtype != torch.bool or mask.device != points.device):
        raise DataError("invalid sampling mask")
    with torch.autocast(device_type=points.device.type, enabled=False):
        points = points.float()
        device = points.device
        # A large mask-less scan is already in ascending source order.
        # Do not allocate a full true mask, arange-equivalent nonzero
        # result or an advanced-indexing XYZ copy. Nonstandard views
        # retain the contiguous, resolved numeric layout of the old gather.
        ids = None if implicit_source else torch.nonzero(mask, as_tuple=False).flatten()
        chosen = ids
        n = points.shape[0] if implicit_source else ids.numel()
        if n:
            xyz = points.resolve_neg().contiguous() if implicit_source else points[ids]
            grid = _sampling_grid(xyz, grid_resolution)
            packed_rank = None
            local_selection = None
            rank_checked = (device.type == "cpu" and n > capacity
                            and n >= _CPU_GRID_RANK_MIN_POINTS)
            if rank_checked:
                packed_rank = _cpu_grid_rank(grid)
                if packed_rank is not None:
                    local_selection = _cpu_select_over_capacity(
                        xyz, grid, packed_rank, capacity, grid_resolution, seed)
                elif n >= _CPU_UNENCODABLE_SELECTION_MIN_POINTS and capacity <= n // 4:
                    local_selection = _cpu_select_unencodable_over_capacity(
                        xyz, grid, capacity, grid_resolution, seed)
            if local_selection is not None:
                local_chosen = local_selection
            else:
                order = _stable_point_order(
                    xyz, grid, packed_rank=(packed_rank if rank_checked
                                            else _GRID_RANK_UNCHECKED))
                if n <= capacity:
                    local_chosen = order
                else:
                    bounded_cpu = (device.type == "cpu" and
                                   n >= _CPU_REPRESENTATIVE_MIN_POINTS)
                    bounded_runs = (bounded_cpu and
                                    n >= _CPU_SORTED_RUN_SELECTION_MIN_POINTS and
                                    capacity <= n // 4)
                    if bounded_cpu:
                        sg = None
                        if bounded_runs:
                            # The full XYZ sort is already complete. Reuse
                            # exact boundary discovery even when the earlier
                            # dense/sparse admission rejected, or the box
                            # cannot be encoded in a single int64 rank.
                            keys = packed_rank if packed_rank is not None else grid
                            group_count, first, lengths = _cpu_sorted_run_selection(
                                keys, order, capacity, seed)
                            del keys  # Do not retain grid/rank during random fill.
                        else:
                            offsets = _cpu_sorted_grid_offsets(grid, order, packed_rank)
                    else:
                        sg = grid[order]
                        starts = torch.ones(n, dtype=torch.bool, device=device)
                        starts[1:] = (sg[1:] != sg[:-1]).any(dim=-1)
                        offsets = starts.nonzero(as_tuple=True)[0]
                    if not bounded_runs:
                        group_count = offsets.numel()
                    # A bounded over-capacity selection has already drawn
                    # from its private generator. Under capacity it drew
                    # nothing, so the original complement draw starts at
                    # the original seed exactly as before.
                    g = (torch.Generator(device=device).manual_seed(seed)
                         if not bounded_runs or group_count < capacity else None)
                    if group_count == n:
                        # Each occupied grid contains exactly one real record.
                        # Its representative is already known, irrespective
                        # of distance. Here n > capacity, so draw the same
                        # grid ordinals as the general over-capacity branch.
                        take = (first if bounded_runs else
                                torch.randperm(group_count, generator=g,
                                               device=device)[:capacity])
                    else:
                        if group_count > capacity:
                            # Representative choice is local to a grid. The
                            # independent random draw depends only on the
                            # sorted occupied-grid count, not their points
                            # or distances. Thus choose grids before spending
                            # geometry work on their representatives.
                            if not bounded_runs:
                                selected = torch.randperm(group_count, generator=g,
                                                          device=device)[:capacity].sort().values
                                # Occupied-grid runs are contiguous in the stable
                                # order. Expand only selected runs; do not allocate
                                # a group-id/remap array for all n input points.
                                ends = torch.cat((offsets[1:], offsets.new_tensor([n])))
                                first = offsets[selected]
                                lengths = ends[selected] - first
                            # Both discovery routes now supply complete runs
                            # in the same full stable XYZ permutation.
                            cpu_total = int(lengths.sum()) if device.type == "cpu" else None
                            if cpu_total == capacity:
                                # Preserve the singleton shortcut at any CPU capacity.
                                take = first
                            elif (cpu_total is not None and
                                  cpu_total >= _CPU_REPRESENTATIVE_MIN_POINTS):
                                take = _cpu_grid_run_representatives(
                                    xyz, grid, order, first, lengths, grid_resolution)
                            else:
                                compact_groups = torch.repeat_interleave(
                                    torch.arange(capacity, device=device), lengths)
                                if compact_groups.numel() == capacity:
                                    # Every chosen grid contains one record.
                                    take = first
                                else:
                                    local_start = lengths.cumsum(0) - lengths
                                    positions = (torch.arange(compact_groups.numel(), device=device)
                                                 + (first - local_start)[compact_groups])
                                    source = order[positions]
                                    sx = xyz[source]
                                    selected_grid = grid[source] if sg is None else sg[positions]
                                    center = (selected_grid.float() + 0.5) * 2 / grid_resolution
                                    representatives = _grid_representatives(
                                        sx, center, compact_groups, capacity)
                                    take = positions[representatives]
                        else:
                            # Under capacity every representative is needed
                            # to define the unchanged random-fill population.
                            if bounded_cpu:
                                if not bounded_runs:
                                    first = offsets
                                    ends = torch.cat((offsets[1:], offsets.new_tensor([n])))
                                    lengths = ends - offsets
                                representatives = _cpu_grid_run_representatives(
                                    xyz, grid, order, first, lengths, grid_resolution)
                            else:
                                groups = starts.long().cumsum(0) - 1
                                sx = xyz[order]
                                center = (sg.float() + 0.5) * 2 / grid_resolution
                                representatives = _grid_representatives(
                                    sx, center, groups, group_count)
                            if group_count < capacity:
                                if bounded_cpu and capacity <= n // 4:
                                    # Representatives are in increasing
                                    # stable-run order. The geometry banks
                                    # are dead once they have been chosen;
                                    # release them before the full randperm.
                                    del grid, packed_rank, xyz
                                    extra = _cpu_sparse_random_fill(
                                        n, representatives, capacity - group_count, g)
                                else:
                                    # Small inputs, CUDA, and dense output
                                    # keep the existing vectorized path.
                                    other = torch.ones(n, device=device, dtype=torch.bool)
                                    other[representatives] = False
                                    remaining = torch.arange(n, device=device)[other]
                                    extra = remaining[torch.randperm(
                                        remaining.numel(), generator=g,
                                        device=device)[:capacity-group_count]]
                                take = torch.cat((representatives, extra))
                            else:
                                take = representatives
                    local_chosen = order[take.sort().values]
            chosen = local_chosen if implicit_source else ids[local_chosen]
        out = torch.zeros((capacity, 3), device=device, dtype=torch.float32)
        out_mask = torch.zeros(capacity, device=device, dtype=torch.bool)
        indices = torch.zeros(capacity, device=device, dtype=torch.long)
        k = chosen.numel()
        if k:
            out[:k] = points[chosen]
            out_mask[:k] = True
            indices[:k] = chosen
        return SpaceSample(out, out_mask, indices)


@torch.no_grad()
def sample_batched(points: torch.Tensor, mask: torch.Tensor, capacity: int,
                   grid_resolution: int, seed: int) -> SpaceSample:
    """Batched adapter using precisely the same per-sample sampling rule."""
    if points.ndim != 3 or points.shape[-1] != 3 or points.shape[0] == 0:
        raise DataError("sample_batched expects nonempty [B,M,3]")
    if mask.shape != points.shape[:2] or mask.dtype != torch.bool or mask.device != points.device:
        raise DataError("invalid batched sampling mask")
    samples = [spatial_sample(x, capacity, grid_resolution, seed, m)
               for x, m in zip(points, mask)]
    return SpaceSample(*(torch.stack(parts) for parts in zip(*samples)))


# Strict TXT grammar: ASCII separators, finite decimal/scientific tokens only.
_DECIMAL = rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_XYZ_LINE = re.compile(rb"[ \t]*(" + _DECIMAL + rb")[ \t]+(" + _DECIMAL
                       + rb")[ \t]+(" + _DECIMAL + rb")[ \t]*")


def _xyz_values(stream, path):
    """Yield validated scalars in file order; retain at most one parsed row."""
    max_fp32 = float(np.finfo(np.float32).max)
    for number, raw in enumerate(stream, 1):
        if raw.endswith(b"\n"):
            raw = raw[:-1]
            if raw.endswith(b"\r"):
                raw = raw[:-1]
        match = _XYZ_LINE.fullmatch(raw)
        if match is None:
            raise DataError(f"{path}:{number}: expected exactly three ASCII decimal fields")
        try:
            x, y, z = map(float, match.groups())
        except (ValueError, OverflowError) as exc:
            raise DataError(f"{path}:{number}: invalid number") from exc
        # Ordered bounds also reject NaN and infinities. Avoid a second
        # per-field generator, while retaining the original float64
        # conversion and strict FP32-magnitude contract before casting.
        if not (-max_fp32 <= x <= max_fp32 and
                -max_fp32 <= y <= max_fp32 and
                -max_fp32 <= z <= max_fp32):
            raise DataError(f"{path}:{number}: number outside finite FP32 range")
        yield x
        yield y
        yield z


def read_xyz(path: str | Path) -> torch.Tensor:
    """Read all normalized XYZ as FP32 [M,3], with compact numeric storage.

    NumPy grows one flat FP32 buffer from the validated scalar iterator.
    In particular, do not retain M Python tuples/floats, count lines in a
    second pass, or trust a permissive bulk text parser. The returned tensor
    shares the contiguous numeric allocation, preserving order/duplicates.
    """
    path = Path(path)
    try:
        with path.open("rb") as stream:
            return _read_xyz_stream(stream, path)
    except OSError as exc:
        raise DataError(f"{path}: {exc}") from exc


def _read_xyz_stream(stream, path):
    """Strict shared parser for an already opened binary XYZ file."""
    values = np.fromiter(_xyz_values(stream, path), dtype=np.float32)
    if values.size == 0:
        raise DataError(f"{path}: empty XYZ")
    return torch.from_numpy(values.reshape(-1, 3))


GEOMETRY_METADATA = {
    "schema_version": 1,
    "frame": "normalized_input",
    "primitive_type": "thick_rectangle",
    "target_semantics": "thin_plate_simplification",
    "reference_plane": "midplane",
    "rotation_convention": "local_to_world_matrix_columns_u_v_n",
    "size_convention": "full_dimensions",
}


def _unique_keys(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise DataError(f"duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _reject_constant(value):
    raise DataError(f"nonstandard JSON number: {value}")


class _JSONFloatRangeError(DataError):
    """A JSON float token could not be represented as a finite float64."""


def _parse_json_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise _JSONFloatRangeError("JSON number outside finite float64 range")
    return result


def _number(value, name, positive=False):
    if type(value) not in (int, float):
        raise DataError(f"{name}: expected real number")
    try:
        out = float(value)
    except (OverflowError, ValueError) as exc:
        raise DataError(f"{name}: number outside float64 range") from exc
    if not math.isfinite(out) or (positive and out <= 0):
        raise DataError(f"{name}: invalid finite{' positive' if positive else ''} number")
    return out


def _vector(value, n, name):
    if type(value) is not list or len(value) != n:
        raise DataError(f"{name}: expected array of length {n}")
    return [_number(x, name) for x in value]


@dataclass(frozen=True)
class GeometryRecord:
    """Original float64 parameters and ordinary JSON metadata.

    The reader retains the complete document by default; numeric consumers
    can request a document with only the top-level fields other than patches.
    """
    parameters: dict[str, np.ndarray]
    document: dict

    def training_tensors(self) -> dict[str, torch.Tensor]:
        if len(self.parameters["center"]) == 0:
            raise DataError("training reference must be nonempty")
        return _training_tensors_from_arrays(_fp32_geometry_arrays(self.parameters))


def _fp32_geometry_arrays(parameters):
    """Exactly the reference float64 -> training float32 conversion."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return {k: np.array(v, dtype=np.float32, copy=True)
                for k, v in parameters.items()}


_FP32_GEOMETRY_NONFINITE = "reference has non-finite FP32 conversion"
_FP32_GEOMETRY_NONPOSITIVE = "reference size becomes nonpositive in FP32"


def _fp32_geometry_error(arrays):
    """Check stored FP32 values; nonfinite has priority over nonpositive."""
    if not all(np.isfinite(v).all() for v in arrays.values()):
        return _FP32_GEOMETRY_NONFINITE
    if not (np.all(arrays["extent"] > 0) and np.all(arrays["thickness"] > 0)):
        return _FP32_GEOMETRY_NONPOSITIVE
    return None


def _training_tensors_from_arrays(arrays):
    """Validate an owned FP32 bank and share its storage with CPU tensors."""
    if len(arrays["center"]) == 0:
        raise DataError("training reference must be nonempty")
    error = _fp32_geometry_error(arrays)
    if error is not None:
        raise DataError(error)
    return {k: torch.from_numpy(v) for k, v in arrays.items()}


def _append_training_geometry_block(blocks, staging, error):
    """Convert a block, retaining targets only while training can succeed.

    A failed conversion cannot be repaired by later plates. Still decode
    and validate the entire original FP64 document before reporting it.
    Nonfinite conversion anywhere takes priority over nonpositive size.
    Once nonfinite is known, further FP32 conversion is unnecessary.
    """
    if error == _FP32_GEOMETRY_NONFINITE:
        return error
    converted = _fp32_geometry_arrays(staging)
    block_error = _fp32_geometry_error(converted)
    if block_error == _FP32_GEOMETRY_NONFINITE or error is None:
        error = block_error
    if error is None:
        blocks.append(converted)
    else:
        blocks.clear()
    return error


# The compact production reader keeps one JSON value at a time, not a
# complete patches list. These are work sizes, never input/plate limits.
_GEOMETRY_JSON_READ_CHARS = 65536
_GEOMETRY_JSON_PATCH_BLOCK = 512
_JSON_SPACE = " \t\r\n"
_JSON_WHITESPACE = re.compile(r"[ \t\r\n]*")


class _GeometryJSONStream:
    """Stream the outer object and its patches array using stdlib decoding.

    Only container framing is handled here. The JSON decoder still owns
    every value's grammar, escapes, integer/float conversion, and nested
    duplicate-key checks. TextIO handles UTF-8 across read boundaries.
    """
    def __init__(self, stream):
        self.stream = stream
        self.buffer = ""
        self.pos = 0
        self.decoder = json.JSONDecoder(
            object_pairs_hook=_unique_keys, parse_constant=_reject_constant,
            parse_float=_parse_json_float)

    def _refill(self):
        self.buffer = self.stream.read(_GEOMETRY_JSON_READ_CHARS)
        self.pos = 0
        return bool(self.buffer)

    def peek(self):
        """First non-JSON-whitespace character, or '' at EOF."""
        while True:
            self.pos = _JSON_WHITESPACE.match(self.buffer, self.pos).end()
            if self.pos < len(self.buffer):
                return self.buffer[self.pos]
            if not self._refill():
                return ""

    def expect(self, token):
        if self.peek() != token:
            raise DataError(f"expected JSON delimiter {token!r}")
        self.pos += 1

    def value(self):
        first = self.peek()
        # Objects, arrays and quoted strings are self-delimiting. Most
        # records fit inside the current read block: decode them directly
        # in C. A failed partial decode must not consume any input.
        if first in ("{", "[", '"'):
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
            except (json.JSONDecodeError, _JSONFloatRangeError):
                # A numeric hook can run before raw_decode discovers that
                # the container is incomplete. An overflowing decimal
                # prefix may be followed by a compensating exponent in the
                # next block. Reframe and validate the entire original value.
                pass
            except DataError:
                # Duplicate keys and nonstandard constants are definitive,
                # even in a partial container. Keep their early rejection.
                raise
            except ValueError:
                # The native integer decoder can hit its digit limit on
                # a prefix that is really a float token once its exponent
                # or decimal point arrives. Only the fully framed decode
                # may decide whether the original integer limit was violated.
                pass
            else:
                self.pos = end
                return value
        # A cross-block value needs its complete text before decoding.
        # Scalar numbers also need a real terminator: raw_decode('1e')
        # alone would return 1. The framing scan does not interpret
        # escapes, numbers, literals or the contents of a container.
        pieces = []
        stack = []
        quoted = escaped = False
        while True:
            start = self.pos
            while self.pos < len(self.buffer):
                ch = self.buffer[self.pos]
                if quoted:
                    self.pos += 1
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        quoted = False
                        if not stack:
                            pieces.append(self.buffer[start:self.pos])
                            return self.decoder.decode("".join(pieces))
                elif not stack and (ch in _JSON_SPACE or ch in ",:]}"):
                    pieces.append(self.buffer[start:self.pos])
                    return self.decoder.decode("".join(pieces))
                else:
                    self.pos += 1
                    if ch == '"':
                        quoted = True
                    elif ch == "{" or ch == "[":
                        stack.append("}" if ch == "{" else "]")
                    elif ch == "}" or ch == "]":
                        if not stack or ch != stack.pop():
                            raise DataError("mismatched JSON container")
                        if not stack:
                            pieces.append(self.buffer[start:self.pos])
                            return self.decoder.decode("".join(pieces))
            pieces.append(self.buffer[start:self.pos])
            if not self._refill():
                return self.decoder.decode("".join(pieces))


def _geometry_arrays(n, *, dtype=np.float64):
    return {
        "center": np.empty((n, 3), dtype=dtype),
        "rotation": np.empty((n, 3, 3), dtype=dtype),
        "extent": np.empty((n, 2), dtype=dtype),
        "thickness": np.empty((n, 1), dtype=dtype),
    }


def _validate_geometry_metadata(doc, reference):
    for key, value in GEOMETRY_METADATA.items():
        if type(doc.get(key)) is not type(value) or doc.get(key) != value:
            raise DataError(f"invalid/missing {key}")
    if reference and any(k in doc for k in ("generation", "termination", "step")):
        raise DataError("reference cannot contain generation/termination/step")
    if not reference:
        if doc.get("generation") == "autoregressive" and "termination" not in doc:
            raise DataError("autoregressive prediction requires termination")
        for key in ("generation", "termination"):
            if key in doc and (type(doc[key]) is not str or not doc[key]):
                raise DataError(f"invalid {key}")


_GEOMETRY_ID_EXTRA_RANGES = 16


class _GeometryPatchIds:
    """Exact per-document uniqueness for ordered and unordered patch IDs.

    The first explicit ID anchors a closed interval (the common sequential
    fast path). Up to a fixed number of additional closed intervals compress
    disjoint consecutive runs. Isolated IDs and excess fragmented runs use
    an exact sparse set; no input ID or plate-count limit is imposed.
    All stored intervals and sparse IDs are mutually disjoint, with no
    sparse ID or other interval immediately adjacent to an interval.
    """

    __slots__ = ("_low", "_high", "_sparse", "_ranges")

    def __init__(self):
        self._low = self._high = None
        self._sparse = None
        self._ranges = None

    def _merge_run(self, low, high, *, primary):
        """Expand an inserted/extended interval, consuming adjacent records.

        The caller has removed a secondary interval being extended. Each
        sparse removal or secondary merge consumes an existing ID/run; the
        bounded interval list never requires a scan of the whole sparse set.
        """
        sparse = self._sparse
        ranges = self._ranges
        while True:
            if sparse is not None:
                while low - 1 in sparse:
                    low -= 1
                    sparse.remove(low)
                while high + 1 in sparse:
                    high += 1
                    sparse.remove(high)

            if not primary and low <= self._high + 1 and high >= self._low - 1:
                low = min(low, self._low)
                high = max(high, self._high)
                primary = True
                # A merge can expose another boundary.
                continue

            if ranges:
                for i, (other_low, other_high) in enumerate(ranges):
                    if low <= other_high + 1 and high >= other_low - 1:
                        low = min(low, other_low)
                        high = max(high, other_high)
                        ranges.pop(i)
                        break
                else:
                    break
            else:
                break

        if sparse is not None and not sparse:
            self._sparse = None
        if primary:
            self._low, self._high = low, high
        else:
            if ranges is None:
                ranges = []
            ranges.append((low, high))
        self._ranges = ranges or None

    def add(self, value):
        """Return True for a new validated integer, False for a duplicate."""
        low, high = self._low, self._high
        if low is None:
            self._low = self._high = value
            return True
        if low <= value <= high:
            return False

        sparse, ranges = self._sparse, self._ranges
        if value == high + 1:
            if sparse is None and (ranges is None or
                    (len(ranges) == 1 and ranges[0][0] != value + 1)):
                self._high = value
            else:
                self._merge_run(low, value, primary=True)
            return True
        if value == low - 1:
            if sparse is None and (ranges is None or
                    (len(ranges) == 1 and ranges[0][1] != value - 1)):
                self._low = value
            else:
                self._merge_run(value, high, primary=True)
            return True

        # Outside the primary interval: first reject exact duplicates in
        # both representations before admitting a new value or run.
        if sparse is not None and value in sparse:
            return False
        if ranges:
            for i, (other_low, other_high) in enumerate(ranges):
                if other_low <= value <= other_high:
                    return False
                if value == other_low - 1 or value == other_high + 1:
                    new_low = value if value < other_low else other_low
                    new_high = value if value > other_high else other_high
                    if sparse is None and len(ranges) == 1:
                        # Primary adjacency was handled above; there are
                        # no other records to absorb in this common case.
                        ranges[i] = (new_low, new_high)
                    else:
                        ranges.pop(i)
                        self._merge_run(new_low, new_high, primary=False)
                    return True

        # Only consecutive IDs earn a secondary interval slot. Isolated IDs
        # do not consume the fixed interval budget. When it is exhausted the
        # sparse set remains authoritative, including for long fragmented runs.
        if (sparse is not None
                and len(ranges or ()) < _GEOMETRY_ID_EXTRA_RANGES
                and (value - 1 in sparse or value + 1 in sparse)):
            self._merge_run(value, value, primary=False)
        elif sparse is None:
            self._sparse = {value}
        else:
            sparse.add(value)
        return True


def _store_geometry_patch(params, row, patch, i, reference, ids):
    """Shared schema validation for full-document and compact readers."""
    if type(patch) is not dict:
        raise DataError(f"patches[{i}]: expected object")
    if reference and any(k in patch for k in ("generation", "termination", "step")):
        raise DataError("reference cannot contain generation/termination/step")
    if "patch_id" in patch:
        pid = patch["patch_id"]
        if type(pid) is not int or not ids.add(pid):
            raise DataError(f"patches[{i}]: invalid/duplicate patch_id")
    if "step" in patch and type(patch["step"]) is not int:
        raise DataError(f"patches[{i}]: step must be integer")
    params["center"][row] = _vector(patch.get("center"), 3, f"patches[{i}].center")
    r = patch.get("rotation")
    if type(r) is not list or len(r) != 3:
        raise DataError(f"patches[{i}].rotation: expected 3x3 array")
    params["rotation"][row] = [_vector(v, 3, f"patches[{i}].rotation") for v in r]
    params["extent"][row] = [_number(patch.get(k), f"patches[{i}].{k}", True)
                             for k in ("length", "width")]
    params["thickness"][row, 0] = _number(
        patch.get("thickness"), f"patches[{i}].thickness", True)


def _read_geometry_patch_blocks(reader, reference, *, training=False,
                                retain_parameters=True):
    """Decode validated numeric blocks with the same strict FP64 parsing.

    Evaluation accumulates original FP64 blocks. Training needs only FP32
    targets: reuse one FP64 staging block and convert each filled portion
    exactly as GeometryRecord.training_tensors does. Keep FP32 blocks, not
    a complete FP64 reference. The outer reader validates the remaining
    document before assembling the final contiguous bank. Check FP32
    validity per converted block, release unusable targets immediately,
    and defer reporting conversion failure until the entire original
    JSON has been validated. A known non-EOS independent prediction
    needs validation and its actual plate count, but no scoring bank:
    reuse one FP64 scratch row instead of retaining any parameter blocks.
    """
    if reader.peek() != "[":
        raise DataError("invalid patches array")
    reader.expect("[")
    blocks = []
    staging = None
    conversion_error = None
    ids = _GeometryPatchIds()
    n = 0
    limit = _GEOMETRY_JSON_PATCH_BLOCK if retain_parameters else 1
    if reader.peek() != "]":
        while True:
            # A schema-1 patch must be an object. Do not materialize an
            # arbitrary array or scalar as a substitute for a plate.
            if reader.peek() != "{":
                raise DataError(f"patches[{n}]: expected object")
            patch = reader.value()
            row = n % limit
            if row == 0 and (staging is None or
                             (retain_parameters and not training)):
                staging = _geometry_arrays(limit)
                if retain_parameters and not training:
                    blocks.append(staging)
            _store_geometry_patch(staging, row, patch, n, reference, ids)
            del patch
            n += 1
            if training and row + 1 == limit:
                conversion_error = _append_training_geometry_block(
                    blocks, staging, conversion_error)
            if reader.peek() == "]":
                break
            reader.expect(",")
    reader.expect("]")
    if reference and n == 0:
        raise DataError("invalid patches array")
    # IDs are only needed during validation, not for the numeric bank.
    del ids
    if training and n % limit:
        # Never convert uninitialized rows of the last staging block.
        conversion_error = _append_training_geometry_block(
            blocks, {key: value[:n % limit] for key, value in staging.items()},
            conversion_error)
    del staging
    return blocks, n, conversion_error


def _assemble_geometry_patch_bank(blocks, n, *, training=False):
    """Consume private blocks into exact-size, independent contiguous fields.

    Allocate and finish one field before allocating the next. Releasing
    each source field after its copy prevents two complete numeric banks
    from coexisting during assembly. Only the used rows of an evaluation
    tail block are copied; training blocks already have exact lengths.
    """
    if not blocks:
        return _geometry_arrays(0, dtype=np.float32 if training else np.float64)
    if len(blocks) == 1 and len(blocks[0]["center"]) == n:
        return blocks.pop()

    params = {}
    # Snapshot the key order before consuming the first block's fields.
    for key in tuple(blocks[0]):
        target = np.empty((n, *blocks[0][key].shape[1:]),
                          dtype=blocks[0][key].dtype)
        lo = 0
        for block in blocks:
            source = block.pop(key)
            count = min(len(source), n - lo)
            target[lo:lo + count] = source[:count]
            lo += count
            del source
        params[key] = target
    return params


def _read_geometry_compact(path, reference, *, training=False,
                           discard_failed_prediction=False):
    with path.open("r", encoding="utf-8") as stream:
        return _read_geometry_compact_stream(
            stream, reference, training=training,
            discard_failed_prediction=discard_failed_prediction)


def _read_geometry_compact_stream(stream, reference, *, training=False,
                                  discard_failed_prediction=False):
    # The discard policy is private to independent JSON evaluation. Public
    # geometry reads and training always return the real parameter bank.
    if discard_failed_prediction and (reference or training):
        raise ValueError("only independent predictions may omit parameters")
    reader = _GeometryJSONStream(stream)
    if reader.peek() != "{":
        raise DataError("expected JSON object")
    reader.expect("{")
    doc = {}
    keys = set()
    patch_blocks = None
    omit_parameters = False
    if reader.peek() != "}":
        while True:
            key = reader.value()
            if type(key) is not str:
                raise DataError("expected JSON object key")
            if key in keys:
                raise DataError(f"duplicate JSON key: {key!r}")
            keys.add(key)
            reader.expect(":")
            if key == "patches":
                patch_blocks = _read_geometry_patch_blocks(
                    reader, reference, training=training,
                    retain_parameters=not omit_parameters)
            else:
                doc[key] = reader.value()
                if (discard_failed_prediction and key == "termination"
                        and type(doc[key]) is str and doc[key]
                        and doc[key] != "eos"):
                    # Termination may appear before OR after patches.
                    # Duplicate keys remain illegal, so a valid non-EOS
                    # value cannot later become EOS. Continue validating
                    # the complete document even after releasing blocks.
                    omit_parameters = True
                    if patch_blocks is not None:
                        patch_blocks[0].clear()
            if reader.peek() == "}":
                break
            reader.expect(",")
    reader.expect("}")
    if reader.peek():
        raise DataError("extra data after JSON object")
    _validate_geometry_metadata(doc, reference)
    if patch_blocks is None:
        raise DataError("invalid patches array")
    # Do not allocate the final numeric bank for a document rejected
    # by trailing syntax, duplicate keys or schema metadata.
    blocks, n, conversion_error = patch_blocks
    if conversion_error is not None:
        raise DataError(conversion_error)
    parameters = (None if omit_parameters else
                  _assemble_geometry_patch_bank(blocks, n, training=training))
    return parameters, doc, n


def read_geometry_json(path: str | Path, *, reference: bool = True,
                       retain_patches: bool = True) -> GeometryRecord:
    """Read strict schema-1 geometry, preserving float64 reference precision.

    No rotation correction or geometric quality filter. A prediction may be
    empty, and its termination metadata is retained for the evaluation layer.
    The default retains the complete original JSON document for callers that
    inspect patch metadata. Production numeric consumers may explicitly omit
    the document's patches: decode one patch at a time into numeric blocks,
    retain all other top-level metadata, and validate the entire input.
    """
    if type(retain_patches) is not bool:
        raise TypeError("retain_patches must be bool")
    path = Path(path)
    try:
        if not retain_patches:
            parameters, document, _ = _read_geometry_compact(path, reference)
            return GeometryRecord(parameters, document)
        doc = json.loads(path.read_text(encoding="utf-8"),
                         object_pairs_hook=_unique_keys, parse_constant=_reject_constant,
                         parse_float=_parse_json_float)
        if type(doc) is not dict:
            raise DataError("expected JSON object")
        _validate_geometry_metadata(doc, reference)
        patches = doc.get("patches")
        if type(patches) is not list or (reference and not patches):
            raise DataError("invalid patches array")
        params = _geometry_arrays(len(patches))
        ids = _GeometryPatchIds()
        for i, patch in enumerate(patches):
            _store_geometry_patch(params, i, patch, i, reference, ids)
        return GeometryRecord(params, doc)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise DataError(f"{path}: {exc}") from exc


def _read_evaluation_prediction(path: str | Path):
    """Validated prediction parameters (or None), metadata and true plate count.

    None is possible only for a fully validated, explicit non-EOS
    termination. This is not the public geometry reader: callers that need
    to inspect or export actual partial geometry still receive its FP64 bank.
    """
    path = Path(path)
    try:
        return _read_geometry_compact(path, False, discard_failed_prediction=True)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise DataError(f"{path}: {exc}") from exc


def _read_training_geometry(path: str | Path, *, stream=None) -> dict[str, torch.Tensor]:
    """Strict schema-1 reference read directly into owned CPU FP32 targets.

    The same stream decoder, FP64 scalar/shape checks, ID validation and
    metadata checks are used as for formal evaluation. No full FP64 bank
    or original patches document is retained for this training-only path.
    """
    path = Path(path)
    try:
        # The Dataset can pass the opened file used for cache identity.
        # Do not reopen a path that may refer to another file by now.
        if stream is None:
            arrays, _, _ = _read_geometry_compact(path, True, training=True)
        else:
            arrays, _, _ = _read_geometry_compact_stream(stream, True, training=True)
        # Each stored FP32 block was checked before assembly. Assembly
        # only copies valid rows; avoid full-bank boolean temporaries.
        return {k: torch.from_numpy(v) for k, v in arrays.items()}
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise DataError(f"{path}: {exc}") from exc


@dataclass(frozen=True)
class SnapshotMetadata:
    schema_version: int
    database_id: str
    sample_count: int
    thickness_median_normalized: float

    def thickness_scale(self, size_floor: float) -> float:
        return max(self.thickness_median_normalized, _number(size_floor, "size_floor", True))


@dataclass(frozen=True)
class SampleRecord:
    sample_index: int
    sample_id: str
    scan: Path
    model: Path


def _connect_readonly(path: Path) -> sqlite3.Connection:
    try:
        return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    except (OSError, sqlite3.Error) as exc:
        raise DataError(f"{path}: cannot open read-only database: {exc}") from exc


def _read_snapshot_metadata(connection: sqlite3.Connection) -> SnapshotMetadata:
    """Read only the single metadata row of an already open connection."""
    rows = connection.execute(
        "SELECT schema_version, database_id, sample_count, "
        "thickness_median_normalized FROM metadata"
    ).fetchmany(2)
    if len(rows) != 1:
        raise DataError("metadata must contain exactly one row")
    version, ident, count, median = rows[0]
    if type(version) is not int or version != 1:
        raise DataError("metadata schema_version must be integer 1")
    if not isinstance(ident, str) or not ident:
        raise DataError("metadata database_id must be nonempty text")
    _integer(count, "metadata.sample_count", 1, (1 << 63) - 1)
    return SnapshotMetadata(version, ident, count,
                            _number(median, "metadata thickness median", True))


class SnapshotIndex:
    """One immutable metadata snapshot, with lazy process-local connections.

    The metadata captured at construction also travels with a spawned worker.
    Closing/reopening the index (e.g. at a stage boundary) never adopts new
    metadata: every newly opened connection must refer to the same snapshot.
    The data provider must still keep the published database and files
    immutable for the run; this is not a whole-database integrity scanner.
    """
    def __init__(self, database: str | Path):
        self.path = Path(database).resolve()
        connection = _connect_readonly(self.path)
        try:
            self.metadata = _read_snapshot_metadata(connection)
        except (sqlite3.Error, DataError) as exc:
            raise DataError(f"{self.path}: {exc}") from exc
        finally:
            connection.close()
        self._connection = None
        self._pid = None

    def __len__(self):
        return self.metadata.sample_count

    def _get_connection(self):
        pid = os.getpid()
        if self._pid != pid:
            self.close()
        if self._connection is None:
            # Verify the actual handle, not a second connection to the path.
            # A replacement can have all the old sample IDs yet a different
            # database ID, sample count or thickness statistic. Never publish
            # that handle or recompute h0 inside this run.
            connection = None
            try:
                connection = _connect_readonly(self.path)
                actual = _read_snapshot_metadata(connection)
                if actual != self.metadata:
                    raise SnapshotIdentityError(
                        f"{self.path}: snapshot metadata changed on connection open: "
                        f"expected {self.metadata!r}, found {actual!r}")
            except BaseException as exc:
                if connection is not None:
                    try:
                        connection.close()
                    except BaseException as cleanup_error:
                        exc.add_note(f"unbound snapshot connection cleanup also failed: {cleanup_error!r}")
                if isinstance(exc, SnapshotIdentityError):
                    raise
                if isinstance(exc, (sqlite3.Error, DataError)):
                    error = SnapshotIdentityError(
                        f"{self.path}: cannot establish snapshot identity on connection open: {exc}")
                    for note in getattr(exc, "__notes__", ()):
                        error.add_note(note)
                    raise error from exc
                raise
            self._connection = connection
            self._pid = pid
        return self._connection

    def _lookup_row(self, index: int, *, identity_only: bool,
                    expected_sample_id: str | None = None):
        _integer(index, "sample_index", 0, len(self) - 1)
        query = ("SELECT sample_id FROM samples WHERE sample_index = ?"
                 if identity_only else
                 "SELECT sample_id, scan, model FROM samples WHERE sample_index = ?")
        try:
            row = self._get_connection().execute(query, (index,)).fetchone()
        except sqlite3.Error as exc:
            # We could not establish the selected row's actual identity.
            # Do not convert an index/SQL failure into an ordinary bad file.
            raise SnapshotIdentityError(
                f"{self.path}: cannot query identity at sample_index={index}: {exc}") from exc
        if row is None or not isinstance(row[0], str) or not row[0] or "\x00" in row[0]:
            raise SnapshotIdentityError(f"{self.path}: missing/invalid identity at sample_index={index}")
        ident = row[0]
        if expected_sample_id is not None and ident != expected_sample_id:
            raise SnapshotIdentityError(
                f"fixed evaluation identity changed at sample_index={index}: "
                f"expected {expected_sample_id!r}, found {ident!r}")
        return row

    def lookup_id(self, index: int) -> str:
        """Establish a fixed evaluation slot without interpreting file paths."""
        return self._lookup_row(index, identity_only=True)[0]

    def lookup(self, index: int, *, expected_sample_id: str | None = None) -> SampleRecord:
        ident, scan, model = self._lookup_row(
            index, identity_only=False, expected_sample_id=expected_sample_id)
        if not all(isinstance(x, str) and x and "\x00" not in x for x in (scan, model)):
            raise DataError(f"{self.path}: invalid sample paths at sample_index={index}")
        return SampleRecord(index, ident, self.path.parent / scan, self.path.parent / model)

    def close(self):
        conn = getattr(self, "_connection", None)
        self._connection = None
        self._pid = None
        if conn is not None:
            conn.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_connection"] = None
        state["_pid"] = None
        return state

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        # Closing a read-only index must not hide a primary evaluation error
        # or cancellation, and a close failure after success is still fatal.
        try:
            self.close()
        except BaseException as cleanup_error:
            if exc is None:
                raise
            exc.add_note(f"snapshot index cleanup also failed: {cleanup_error!r}")

    def __del__(self):
        # Interpreter teardown can already have removed sqlite3 internals.
        try:
            self.close()
        except (AttributeError, sqlite3.Error):
            pass


# DESIGN §2.1 permits lazy, bounded reuse of deterministic input sampling
# within an immutable data snapshot. These limits are internal CPU resource
# policy, not data/model capacity or new configuration fields.
_TRAIN_SCAN_CACHE_BYTES = 8 * 1024 * 1024
_TRAIN_SCAN_CACHE_ENTRIES = 64
_TRAIN_SCAN_CACHE_MIN_FILE_BYTES = 1024 * 1024
# Reference JSON parsing is CPU-heavy even for much smaller files than a
# full scan. Separate limits keep the existing scan cache budget intact.
_TRAIN_REFERENCE_CACHE_BYTES = 4 * 1024 * 1024
_TRAIN_REFERENCE_CACHE_ENTRIES = 64
_TRAIN_REFERENCE_CACHE_MIN_FILE_BYTES = 64 * 1024
_TRAIN_REFERENCE_FIELDS = ("center", "rotation", "extent", "thickness")


def _file_signature(info):
    # A best-effort freshness check, not a mutable-dataset protocol or a
    # cryptographic identity. DATA_SPEC §5.5 requires immutable files.
    return (info.st_dev, info.st_ino, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


class _TrainingTensorCache:
    """Private, process-local LRU of independent CPU tensor payloads."""
    def __init__(self):
        self.pid = os.getpid()
        self.entries = OrderedDict()
        self.bytes = 0

    def clear(self):
        self.entries.clear()
        self.bytes = 0
        self.pid = os.getpid()

    def discard(self, key):
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.bytes -= entry[2]

    def get(self, key, signature):
        entry = self.entries.get(key)
        if entry is None:
            return None
        if entry[0] != signature:
            self.discard(key)
            return None
        self.entries.move_to_end(key)
        # DataLoader can move/serialize returned tensors into shared
        # storage; callers can also mutate samples. Never expose cache
        # storage, even with a single-process loader.
        return tuple(value.clone() for value in entry[1])

    def put(self, key, signature, tensors, *, byte_limit, entry_limit):
        size = sum(value.numel() * value.element_size() for value in tensors)
        self.discard(key)
        if size > byte_limit or entry_limit < 1:
            return
        while self.entries and (self.bytes + size > byte_limit
                                or len(self.entries) >= entry_limit):
            _, removed = self.entries.popitem(last=False)
            self.bytes -= removed[2]
        self.entries[key] = (signature, tuple(value.clone() for value in tensors), size)
        self.bytes += size


class PlateDataset(Dataset):
    """Map-style training dataset; targets are ordinary CPU tensor dicts."""
    def __init__(self, index: SnapshotIndex, num_points: int, grid_resolution: int,
                 sampling_seed: int):
        self.index = index
        self.num_points = _integer(num_points, "num_points", 1)
        self.grid_resolution = _integer(grid_resolution, "grid_resolution", 1)
        self.input_seed = derive_seed(sampling_seed, "input")
        self._scan_cache = _TrainingTensorCache()
        self._reference_cache = _TrainingTensorCache()

    def __getstate__(self):
        state = self.__dict__.copy()
        # Windows spawn serializes a dataset before worker execution.
        # Do not serialize sampled scans or target banks from the parent.
        state["_scan_cache"] = _TrainingTensorCache()
        state["_reference_cache"] = _TrainingTensorCache()
        return state

    def __len__(self):
        return len(self.index)

    def _sample_scan(self, record: SampleRecord):
        xyz = read_xyz(record.scan)
        return spatial_sample(xyz, self.num_points, self.grid_resolution, self.input_seed)

    def _training_scan(self, record: SampleRecord):
        cache = self._scan_cache
        if cache.pid != os.getpid():
            cache.clear()
        # A scan may be legitimately shared by more than one indexed
        # record. Reference parsing/cache is separate and the row lookup
        # precedes this function for every draw. Include sampling settings
        # in the key even though the production dataset fixes them.
        path = record.scan
        key = (path, self.num_points, self.grid_resolution, self.input_seed)
        try:
            # Reopen even on hits: missing/unreadable files are not masked
            # by previously cached samples. Bind the signature to the
            # opened file, not a separate path stat.
            with path.open("rb") as stream:
                info = os.fstat(stream.fileno())
                eligible = (stat.S_ISREG(info.st_mode)
                            and info.st_size >= _TRAIN_SCAN_CACHE_MIN_FILE_BYTES
                            # Three FP32 coordinates and one bool per token.
                            and self.num_points * (3 * 4 + 1) <= _TRAIN_SCAN_CACHE_BYTES
                            and _TRAIN_SCAN_CACHE_ENTRIES > 0)
                if eligible:
                    signature = _file_signature(info)
                    hit = cache.get(key, signature)
                    if hit is not None:
                        return hit
                else:
                    cache.discard(key)
                xyz = _read_xyz_stream(stream, path)
                unchanged = eligible and _file_signature(os.fstat(stream.fileno())) == signature
            sample = spatial_sample(xyz, self.num_points, self.grid_resolution, self.input_seed)
            if unchanged:
                cache.put(key, signature, (sample.points, sample.mask),
                          byte_limit=_TRAIN_SCAN_CACHE_BYTES,
                          entry_limit=_TRAIN_SCAN_CACHE_ENTRIES)
            return sample.points, sample.mask
        except (OSError, DataError) as exc:
            cache.discard(key)
            if isinstance(exc, OSError):
                raise DataError(f"{path}: {exc}") from exc
            raise

    def _training_reference(self, record: SampleRecord):
        """Reuse only fully validated FP32 targets of the same opened file.

        Each draw still queries its database row and opens its own reference.
        An immutable snapshot is required by DATA_SPEC; file signatures only
        detect ordinary changes, not arbitrary in-place rewrites.
        """
        cache = self._reference_cache
        if cache.pid != os.getpid():
            cache.clear()
        path = record.model
        try:
            with path.open("r", encoding="utf-8") as stream:
                info = os.fstat(stream.fileno())
                eligible = (stat.S_ISREG(info.st_mode)
                            and info.st_size >= _TRAIN_REFERENCE_CACHE_MIN_FILE_BYTES
                            and _TRAIN_REFERENCE_CACHE_BYTES > 0
                            and _TRAIN_REFERENCE_CACHE_ENTRIES > 0)
                if eligible:
                    signature = _file_signature(info)
                    hit = cache.get(path, signature)
                    if hit is not None:
                        return dict(zip(_TRAIN_REFERENCE_FIELDS, hit, strict=True))
                else:
                    cache.discard(path)
                targets = _read_training_geometry(path, stream=stream)
                unchanged = eligible and _file_signature(os.fstat(stream.fileno())) == signature
            # Cache insertion occurs only after the complete original JSON
            # and FP32 conversion have succeeded and the file has closed.
            if unchanged:
                cache.put(path, signature,
                          tuple(targets[key] for key in _TRAIN_REFERENCE_FIELDS),
                          byte_limit=_TRAIN_REFERENCE_CACHE_BYTES,
                          entry_limit=_TRAIN_REFERENCE_CACHE_ENTRIES)
            return targets
        except (OSError, DataError) as exc:
            cache.discard(path)
            if isinstance(exc, OSError):
                raise DataError(f"{path}: {exc}") from exc
            raise

    def _load(self, record: SampleRecord):
        try:
            points, point_mask = self._training_scan(record)
            targets = self._training_reference(record)
            return {"points": points, "point_mask": point_mask,
                    "sample_index": record.sample_index, "sample_id": record.sample_id,
                    "target_plates": targets}
        except (DataError, OSError) as exc:
            raise DataError(f"sample_index={record.sample_index}, sample_id={record.sample_id!r}: {exc}") from exc

    def __getitem__(self, index):
        return self._load(self.index.lookup(index))

    def close(self):
        self._scan_cache.clear()
        self._reference_cache.clear()
        self.index.close()


def fixed_evaluation_source(index: SnapshotIndex, count: int, seed: int,
                            saved: dict | None = None) -> dict:
    """Select (or verify and reuse) the ordered fixed evaluation identity set."""
    _integer(count, "evaluation.sample_count", 1)
    meta = index.metadata
    k = min(count, len(index))
    if saved is not None and type(saved) is not dict:
        raise DataError("saved evaluation source must be a mapping")
    same = saved is not None and saved.get("database_id") == meta.database_id
    if same:
        if (type(saved.get("sample_count")) is not int
                or type(saved.get("actual_count")) is not int
                or saved["sample_count"] != len(index) or saved["actual_count"] != k):
            raise DataError("saved evaluation source count mismatch")
        indices = saved.get("sample_indices")
        ids = saved.get("sample_ids")
        if (type(indices) is not list or len(indices) != k
                or any(type(i) is not int or not 0 <= i < len(index) for i in indices)
                or indices != sorted(set(indices))
                or type(ids) is not list or len(ids) != k):
            raise DataError("invalid saved evaluation source")
    else:
        indices = sorted(random.Random(derive_seed(seed, "eval_draw")).sample(range(len(index)), k))
    # Only the selected identities are part of establishment. A malformed
    # path or unreadable file is a failure of that existing evaluation slot,
    # not a reason to reject the entire fixed set or redraw it.
    found = [index.lookup_id(i) for i in indices]
    if len(set(found)) != k:
        raise DataError("duplicate sample_id in fixed evaluation source")
    if same and found != ids:
        raise DataError("saved evaluation sample_id mismatch")
    return {"database_id": meta.database_id, "sample_count": len(index), "actual_count": k,
            "sample_indices": list(indices), "sample_ids": found}


class EvaluationDataset(PlateDataset):
    """Position-indexed fixed evaluation set; recoverable reads occupy a slot."""
    def __init__(self, index, num_points, grid_resolution, sampling_seed, source):
        super().__init__(index, num_points, grid_resolution, sampling_seed)
        self.indices = tuple(source["sample_indices"])
        self.ids = tuple(source["sample_ids"])
        if len(self.indices) != len(self.ids):
            raise DataError("invalid evaluation source identity lengths")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        i, ident = self.indices[position], self.ids[position]
        reference_count = None
        try:
            # Verify identity before validating paths or reading geometry.
            # A changed snapshot is not a failed read of the selected sample.
            record = self.index.lookup(i, expected_sample_id=ident)
            # The evaluator needs the original FP64 reference only. Do not
            # allocate FP32 training targets or reject FP64-valid reference
            # values solely because they cannot be converted to training FP32.
            ref = read_geometry_json(record.model, retain_patches=False)
            reference_count = len(ref.parameters["center"])
            sample = self._sample_scan(record)
            return {"sample_index": i, "sample_id": ident,
                    "points": sample.points, "point_mask": sample.mask,
                    "reference_plates": ref.parameters,
                    "reference_count": reference_count}
        except SnapshotIdentityError:
            raise
        except (DataError, OSError, MemoryError, RuntimeError, FloatingPointError) as exc:
            if isinstance(exc, (DataError, OSError)):
                status = "input_error"
            else:
                status, _ = classify_execution_error(exc, torch.device("cpu"))
                # Known per-object allocation/numeric failures can be
                # recorded; an unexpected loader/sampling bug must abort.
                if status not in ("resource_error", "numerical_error"):
                    raise
            return {"sample_index": i, "sample_id": ident,
                    "reference_count": reference_count, "termination": status,
                    "error_type": type(exc).__name__, "error": str(exc)}


class RandomBatchSampler(Sampler):
    """Exactly updates*accum_steps batches; no array of the entire budget."""
    def __init__(self, sample_count, batch_size, accum_steps, updates, seed, stage_index):
        self.sample_count = _integer(sample_count, "sample_count", 1, (1 << 63) - 1)
        self.batch_size = _integer(batch_size, "batch_size", 1)
        self.batches = _integer(updates, "updates", 1) * _integer(accum_steps, "accum_steps", 1)
        _integer(stage_index, "stage_index")
        self.generator = torch.Generator(device="cpu").manual_seed(
            derive_seed(seed, f"train_draw/stage/{stage_index}"))

    def __len__(self):
        return self.batches

    def __iter__(self):
        for _ in range(self.batches):
            yield torch.randint(0, self.sample_count, (self.batch_size,),
                                generator=self.generator, device="cpu").tolist()


def collate_fn(samples):
    return samples


def worker_init(worker_id, *, threads):
    """Module-level and picklable for Windows spawn."""
    torch.set_num_threads(threads)


def _loader_options(loader: dict, seed: int) -> dict:
    from functools import partial
    workers = loader["num_workers"]
    result = dict(num_workers=workers, pin_memory=loader["pin_memory"],
                  persistent_workers=loader["persistent_workers"] if workers else False,
                  collate_fn=collate_fn, generator=torch.Generator(device="cpu").manual_seed(seed),
                  worker_init_fn=partial(worker_init, threads=loader["worker_threads"]),
                  in_order=True)
    if workers:
        result["prefetch_factor"] = loader["prefetch_factor"]
    return result


def make_train_loader(dataset: PlateDataset, config: dict, updates: int, stage_index: int):
    t = config["train"]
    sampler = RandomBatchSampler(len(dataset), t["batch_size"], t["accum_steps"],
                                 updates, t["seed"], stage_index)
    return DataLoader(dataset, batch_sampler=sampler,
                      **_loader_options(config["loader"], derive_seed(t["seed"], f"train_loader/stage/{stage_index}")))


def make_eval_loader(dataset: EvaluationDataset, loader: dict, seed: int):
    return DataLoader(dataset, batch_size=1, shuffle=False,
                      **_loader_options(loader, derive_seed(seed, "eval_loader")))
