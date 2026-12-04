"""Read-only snapshot access, deterministic space sampling and loaders.

The dataset never enumerates the snapshot. Geometry quality and normalization
are the data provider's responsibility (DATA_SPEC v1.1.1).
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
from itertools import chain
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

from ._precision import fp32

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


# Large CPU scans keep one numeric grid bank and one stable permutation.
# Bounded run workspaces are independent of the configured output capacity.
_CPU_GRID_BUILD_MIN_POINTS = 262144
_CPU_GRID_BUILD_BLOCK_POINTS = 65536
_CPU_REPRESENTATIVE_MIN_POINTS = 262144
_CPU_REPRESENTATIVE_BLOCK_POINTS = 65536
_CPU_SORTED_RUN_SELECTION_MIN_POINTS = 262144


def _sampling_grid_block(xyz, scale):
    """Integral-valued numeric keys; no signed-integer encoding limit."""
    if not bool(torch.isfinite(xyz).all()):
        raise DataError("non-finite sampling coordinates")
    # Multiplying by resolution / 2 avoids an unnecessary intermediate
    # overflow. For ordinary FP32 coordinates this is the specified floor.
    keys = torch.floor(xyz * scale)
    finite = torch.isfinite(keys)
    if bool(finite.all()):
        return keys
    # A finite FP32 coordinate can produce a grid key outside FP32.
    # Widen only the overflowing keys, without changing ordinary keys or
    # imposing a coordinate range. This is native arithmetic, not a packed
    # integer or exact-rounding backend.
    wide = torch.floor(xyz.double() * scale)
    if not bool(torch.isfinite(wide).all()):
        raise DataError("non-finite sampling grid keys")
    return torch.where(finite, keys.double(), wide)


def _sampling_grid(xyz, grid_resolution):
    scale = grid_resolution / 2
    if xyz.device.type != "cpu" or xyz.shape[0] < _CPU_GRID_BUILD_MIN_POINTS:
        return _sampling_grid_block(xyz, scale)
    grid = torch.empty_like(xyz, dtype=torch.float32)
    for lo in range(0, len(xyz), _CPU_GRID_BUILD_BLOCK_POINTS):
        hi = min(lo + _CPU_GRID_BUILD_BLOCK_POINTS, len(xyz))
        keys = _sampling_grid_block(xyz[lo:hi], scale)
        if keys.dtype != grid.dtype and grid.dtype == torch.float32:
            wide = torch.empty_like(grid, dtype=torch.float64)
            wide[:lo].copy_(grid[:lo])
            grid = wide
        grid[lo:hi].copy_(keys)
    return grid


def _stable_xyz_order(xyz):
    """Numeric XYZ lexicographic order, with original position as last tie."""
    if xyz.device.type == "cpu":
        a = xyz.numpy()
        return torch.from_numpy(np.lexsort((a[:, 2], a[:, 1], a[:, 0])))
    order = torch.arange(len(xyz), device=xyz.device)
    for axis in (2, 1, 0):
        order = order[torch.argsort(xyz[order, axis], stable=True)]
    return order


def _stable_point_order(xyz, grid):
    """Order by (grid_x, grid_y, grid_z, x, y, z, source position)."""
    if xyz.device.type == "cpu":
        a, k = xyz.numpy(), grid.numpy()
        # lexsort is stable, compares numeric values (including signed zero),
        # and returns one permutation without encoded composite keys.
        return torch.from_numpy(np.lexsort(
            (a[:, 2], a[:, 1], a[:, 0], k[:, 2], k[:, 1], k[:, 0])))
    order = _stable_xyz_order(xyz)
    for axis in (2, 1, 0):
        order = order[torch.argsort(grid[order, axis], stable=True)]
    return order


def _grid_distances(points, grid, grid_resolution):
    """Native squared distance to the cell center, ordinarily FP32."""
    centers = (grid.float() + 0.5) * 2 / grid_resolution
    width = 2 / grid_resolution
    dist2 = (points - centers).square().sum(dim=-1)
    finite = torch.isfinite(dist2)
    if bool(finite.all()):
        return dist2
    # Very large finite coordinates may overflow a FP32 center or square.
    # Compute just those distances with ordinary wider arithmetic. Finite
    # FP32 distances, including ties, retain their original values.
    bad = ~finite
    wide_centers = (grid[bad].double() + 0.5) * width
    wide = (points[bad].double() - wide_centers).square().sum(dim=-1)
    if not bool(torch.isfinite(wide).all()):
        raise DataError("non-finite distance to sampling grid center")
    result = dist2.double()
    result[bad] = wide
    return result


def _grid_representatives(points, grid, groups, group_count, grid_resolution):
    """First stable position attaining the minimum distance in each group."""
    dist2 = _grid_distances(points, grid, grid_resolution)
    n = len(points)
    minima = dist2.new_full((group_count,), float("inf"))
    minima.scatter_reduce_(0, groups, dist2, reduce="amin", include_self=True)
    pos = torch.arange(n, device=points.device)
    candidate = torch.where(dist2 == minima[groups], pos, n)
    representatives = pos.new_full((group_count,), n)
    representatives.scatter_reduce_(0, groups, candidate, reduce="amin",
                                     include_self=True)
    return representatives


def _cpu_grid_run_representatives(xyz, grid, order, first, lengths, grid_resolution):
    """Reduce selected complete sorted runs in bounded record blocks.

    A run can cross any number of blocks. Compare its block minima by
    distance, updating only on strict improvement; an equal minimum always
    retains the earlier stable position. Singleton runs require no geometry.
    """
    result = first.clone()
    multi = np.flatnonzero(lengths.numpy() > 1)
    if not multi.size:
        return result
    starts = first.numpy()[multi]
    sizes = lengths.numpy()[multi]
    prefix = np.empty(multi.size + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(sizes, out=prefix[1:])
    best_distance = np.full(multi.size, np.inf, dtype=np.float64)
    best_position = starts.copy()
    n = len(order)
    block = _CPU_REPRESENTATIVE_BLOCK_POINTS
    total = int(prefix[-1])
    for lo in range(0, total, block):
        hi = min(lo + block, total)
        begin = int(np.searchsorted(prefix, lo, side="right")) - 1
        end = int(np.searchsorted(prefix, hi - 1, side="right"))
        spans = (np.minimum(prefix[begin + 1:end + 1], hi)
                 - np.maximum(prefix[begin:end], lo))
        offsets = np.cumsum(spans) - spans
        positions = (np.arange(lo, hi, dtype=np.int64)
                     + np.repeat(starts[begin:end] - prefix[begin:end], spans))
        source = order[torch.from_numpy(positions)]
        distances = _grid_distances(xyz[source], grid[source],
                                    grid_resolution).numpy()
        minima = np.minimum.reduceat(distances, offsets)
        winners = np.minimum.reduceat(
            np.where(distances == np.repeat(minima, spans), positions, n), offsets)
        previous = best_distance[begin:end]
        improve = minima < previous
        best_position[begin:end][improve] = winners[improve]
        previous[improve] = minima[improve]
    result[torch.from_numpy(multi)] = torch.from_numpy(best_position)
    return result


def _cpu_sorted_grid_offsets(grid, order):
    """Find grid-run starts without materializing a sorted coordinate bank."""
    keys, permutation = grid.numpy(), order.numpy()
    starts = [np.array([0], dtype=np.int64)]
    block = _CPU_REPRESENTATIVE_BLOCK_POINTS
    for lo in range(1, len(order), block):
        hi = min(lo + block, len(order))
        ordered = keys[permutation[lo - 1:hi]]
        changed = np.any(ordered[1:] != ordered[:-1], axis=1)
        starts.append(np.flatnonzero(changed) + lo)
    return torch.from_numpy(np.concatenate(starts))


def _cpu_sorted_run_selection(keys, order, capacity, seed):
    """Count occupied grids and locate only the needed complete sorted runs.

    `keys` is the [N,3] integral-valued numeric grid bank. `order` is
    the complete stable grid/XYZ permutation.
    Every new key starts a run at its first sorted position. Each
    block owns the potential boundaries in [lo, hi), including comparison
    with the predecessor at lo-1. The first run always starts at zero.

    Retain at most `capacity` starts while counting. If more are found,
    keep just the per-block counts, draw the same sorted occupied-grid
    ordinals as the old full-offset path, and revisit only blocks containing
    requested starts or ends. In particular, singleton-heavy scans do not
    allocate a full occupied-grid offset bank. No run is truncated.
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
        return np.any(ordered[1:] != ordered[:-1], axis=1)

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
        # Equal/under-capacity paths need every occupied grid; no grid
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
    with fp32(points):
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
            order = _stable_point_order(xyz, grid)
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
                        group_count, first, lengths = _cpu_sorted_run_selection(
                            grid, order, capacity, seed)
                    else:
                        offsets = _cpu_sorted_grid_offsets(grid, order)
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
                                representatives = _grid_representatives(
                                    sx, selected_grid, compact_groups, capacity, grid_resolution)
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
                            representatives = _grid_representatives(
                                sx, sg, groups, group_count, grid_resolution)
                        if group_count < capacity:
                            if bounded_cpu and capacity <= n // 4:
                                # Representatives are in increasing
                                # stable-run order. The geometry banks
                                # are dead once they have been chosen;
                                # release them before the full randperm.
                                del grid, xyz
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


# Strict TXT grammar: ASCII separators, decimal/scientific tokens, LF/CRLF.
# NumPy performs the numeric conversion; this only checks the file format.
_DECIMAL = rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_XYZ_LINE = re.compile(rb"[ \t]*" + _DECIMAL + rb"[ \t]+" + _DECIMAL
                       + rb"[ \t]+" + _DECIMAL + rb"[ \t]*(?:\r?\n)?")
_XYZ_FINITE_BLOCK_ROWS = 65536


def _xyz_lines(stream, path):
    """Validate physical rows without retaining the text or parsing numbers twice."""
    for number, raw in enumerate(stream, 1):
        if _XYZ_LINE.fullmatch(raw) is None:
            raise DataError(f"{path}:{number}: expected exactly three ASCII decimal fields")
        yield raw


def read_xyz(path: str | Path) -> torch.Tensor:
    """Read normalized XYZ as contiguous FP32 [M,3], preserving every row."""
    path = Path(path)
    try:
        with path.open("rb") as stream:
            return _read_xyz_stream(stream, path)
    except OSError as exc:
        raise DataError(f"{path}: {exc}") from exc


def _read_xyz_stream(stream, path):
    """Strict shared parser for an already opened binary XYZ file.

    Stream checked lines into NumPy's native numeric reader. It builds the
    FP32 array without retaining the complete text, a Python bank of points,
    or a second full numeric array. Check converted values in bounded blocks
    so even large scans need only a small temporary finite mask.
    """
    rows = _xyz_lines(stream, path)
    first = next(rows, None)
    if first is None:
        raise DataError(f"{path}: empty XYZ")
    try:
        values = np.loadtxt(chain((first,), rows), dtype=np.float32, ndmin=2,
                            comments=None, encoding="ascii")
    except DataError:
        raise
    except (ValueError, OverflowError) as exc:
        raise DataError(f"{path}: invalid XYZ number: {exc}") from exc

    for start in range(0, len(values), _XYZ_FINITE_BLOCK_ROWS):
        finite = np.isfinite(values[start:start + _XYZ_FINITE_BLOCK_ROWS])
        if not finite.all():
            row = start + int(np.flatnonzero(~finite.all(axis=1))[0]) + 1
            raise DataError(f"{path}:{row}: number outside finite FP32 range")
    return torch.from_numpy(values)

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


def _parse_json_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise DataError("JSON number outside finite float64 range")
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
        return {k: np.array(v, dtype=np.float32, order="C", copy=True)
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
        # Native decoding is the fast path for self-delimiting values
        # wholly contained in this chunk (normally an entire patch).
        # A scalar or an unsuccessful decode needs its complete frame:
        # e.g. a partial number or string is not a standalone JSON value.
        if self.peek() in ("{", "[", '"'):
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
            except ValueError:
                pass
            else:
                self.pos = end
                return value
        return self._framed_value()

    def _framed_value(self):
        """Collect one complete value; the standard decoder checks grammar.

        Only quotes, escapes, and container boundaries are tracked here.
        No numeric token is classified or converted by the framing code.
        Pieces are joined once, even for a value spanning many chunks.
        """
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
                            return self.decoder.decode(
                                "".join(pieces) + self.buffer[start:self.pos])
                elif not stack and (ch in _JSON_SPACE or ch in ",:]}"):
                    return self.decoder.decode(
                        "".join(pieces) + self.buffer[start:self.pos])
                else:
                    self.pos += 1
                    if ch == '"':
                        quoted = True
                    elif ch in "{[":
                        stack.append("}" if ch == "{" else "]")
                    elif ch in "}]":
                        if not stack or ch != stack.pop():
                            raise DataError("mismatched JSON container")
                        if not stack:
                            return self.decoder.decode(
                                "".join(pieces) + self.buffer[start:self.pos])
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


class _GeometryPatchIds:
    """Exact uniqueness: one contiguous run and a set for other IDs.

    Ordinary sequential exports require only two endpoints. Unordered or
    sparse IDs remain ordinary Python integers, with no ID/plate limit.
    """
    __slots__ = ("_low", "_high", "_sparse")

    def __init__(self):
        self._low = self._high = None
        self._sparse = None

    def add(self, value):
        if self._low is None:
            self._low = self._high = value
            return True

        low, high, sparse = self._low, self._high, self._sparse
        if low <= value <= high or (sparse is not None and value in sparse):
            return False
        if value == low - 1:
            low = value
            while sparse is not None and low - 1 in sparse:
                low -= 1
                sparse.remove(low)
        elif value == high + 1:
            high = value
            while sparse is not None and high + 1 in sparse:
                high += 1
                sparse.remove(high)
        else:
            if sparse is None:
                self._sparse = {value}
            else:
                sparse.add(value)
            return True
        self._low, self._high = low, high
        self._sparse = sparse or None
        return True


def _store_geometry_patch(params, row, patch, i, reference, ids):
    """Validate one schema-1 plate and store its original numeric values."""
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
                                retain_parameters=True, patches=None):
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
            if patches is not None:
                patches.append(patch)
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


def _read_geometry_stream(stream, reference, *, training=False,
                          retain_patches=False, discard_failed_prediction=False):
    """One strict decoder and schema path for all geometry consumers."""
    if discard_failed_prediction and (reference or training or retain_patches):
        raise ValueError("only independent predictions may omit parameters")
    if training and retain_patches:
        raise ValueError("training does not retain the source document")

    reader = _GeometryJSONStream(stream)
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
                # Preserve document insertion order when explicitly requested.
                patches = doc.setdefault(key, []) if retain_patches else None
                patch_blocks = _read_geometry_patch_blocks(
                    reader, reference, training=training,
                    retain_parameters=not omit_parameters, patches=patches)
            else:
                doc[key] = reader.value()
                if (discard_failed_prediction and key == "termination"
                        and type(doc[key]) is str and doc[key]
                        and doc[key] != "eos"):
                    # Validate all records and keep the real count even if
                    # failure geometry cannot be used for scoring.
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

    blocks, n, conversion_error = patch_blocks
    if conversion_error is not None:
        raise DataError(conversion_error)
    parameters = (None if omit_parameters else
                  _assemble_geometry_patch_bank(blocks, n, training=training))
    return parameters, doc, n


def _read_geometry_document(path, reference, *, stream=None, **options):
    """Share file ownership/error context, including already-open cache files."""
    path = Path(path)
    try:
        if stream is not None:
            return _read_geometry_stream(stream, reference, **options)
        with path.open("r", encoding="utf-8") as opened:
            return _read_geometry_stream(opened, reference, **options)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise DataError(f"{path}: {exc}") from exc


def read_geometry_json(path: str | Path, *, reference: bool = True,
                       retain_patches: bool = True) -> GeometryRecord:
    """Read strict schema-1 geometry in original CPU float64 precision.

    A reference is nonempty; a prediction may be empty or have a failure
    termination. No rotation correction or geometric quality filter.
    The original patches document is retained only when requested.
    """
    if type(retain_patches) is not bool:
        raise TypeError("retain_patches must be bool")
    parameters, document, _ = _read_geometry_document(
        path, reference, retain_patches=retain_patches)
    return GeometryRecord(parameters, document)


def _read_evaluation_prediction(path: str | Path):
    """Validated FP64 prediction (or None), metadata and actual plate count.

    Only independent evaluation can omit fully validated, explicitly
    non-EOS prediction parameters. Public reads still return partial geometry.
    """
    return _read_geometry_document(path, False, discard_failed_prediction=True)


def _read_training_geometry(path: str | Path, *, stream=None) -> dict[str, torch.Tensor]:
    """Read strict nonempty references into independent CPU FP32 targets.

    Reuse the same schema and original float64 number decoding as evaluation.
    Convert bounded blocks instead of building a full float64 target bank.
    An already-open dataset/cache file is consumed once and not reopened.
    """
    arrays, _, _ = _read_geometry_document(path, True, stream=stream, training=True)
    return {key: torch.from_numpy(value) for key, value in arrays.items()}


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
