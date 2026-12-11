"""Deterministic static observation geometry for the full-point Stem.

DESIGN §2.3: spatial organization is independent of learned parameters,
reference plates, worker identity and random seeds. A position run is only
an indexing unit. Its original records are never replaced by a representative.
"""
from __future__ import annotations

import heapq
from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch


# Bounded temporary CPU coordinate/record scans. This is an internal static
# organization workspace, not the learned point workset or a capacity limit.
_INDEX_BLOCK_ROWS = 65536
_DEFAULT_POINT_CHUNK = 16384
_MIN_RADIUS = 1e-6


class SpatialPartition(NamedTuple):
    """Compact, object-local CSR layout of complete original records.

    All fields are contiguous CPU int64 tensors with independent, compact
    storage. The owner treats them as immutable for the encoding lifetime.
    members[p] is the original XYZ row at canonical work position p.
    offsets[j]:offsets[j+1] is the nonempty member range of leaf j.
    anchor_indices[j] is a real original row in that leaf, not a replacement
    for the other members. Only the compressed Token bank will be padded.
    """

    members: torch.Tensor
    offsets: torch.Tensor
    anchor_indices: torch.Tensor


class _Leaf(NamedTuple):
    """A contiguous interval of the one mutable position permutation."""

    begin: int
    end: int
    axis: int
    span: float
    center: np.ndarray


def _position_runs(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Stable numeric XYZ order and compact boundaries of equal-position runs.

    Numeric equality merges signed zeros; the final tie is the original row
    order. Count changes in bounded blocks before allocating the boundary bank.
    All-distinct clouds need no run bank at all (each sorted row is a site);
    duplicate-heavy clouds allocate by distinct positions, not raw records.
    """
    order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0])).astype(
        np.int64, copy=False)
    n = len(order)

    def changes():
        for lo in range(1, n, _INDEX_BLOCK_ROWS):
            hi = min(n, lo + _INDEX_BLOCK_ROWS)
            block = xyz[order[lo - 1:hi]]
            yield lo, np.flatnonzero(np.any(block[1:] != block[:-1], axis=1))

    count = 1 + sum(len(changed) for _, changed in changes())
    if count == n:
        return order, None
    starts = np.empty(count + 1, dtype=np.int64)
    starts[0], starts[-1] = 0, n
    if count > 1:
        cursor = 1
        for lo, changed in changes():
            stop = cursor + len(changed)
            starts[cursor:stop] = changed + lo
            cursor = stop
    return order, starts


def _make_leaf(xyz: np.ndarray, site_rows: np.ndarray,
               positions: np.ndarray, begin: int, end: int) -> _Leaf:
    """Compute actual AABB bounds with bounded coordinate temporaries."""
    if end - begin == 1:
        center = xyz[site_rows[positions[begin]]].astype(np.float64)
        return _Leaf(begin, end, 0, 0.0, center)
    low = np.full(3, np.inf, dtype=np.float64)
    high = np.full(3, -np.inf, dtype=np.float64)
    for lo in range(begin, end, _INDEX_BLOCK_ROWS):
        hi = min(end, lo + _INDEX_BLOCK_ROWS)
        block = xyz[site_rows[positions[lo:hi]]]
        # Coordinate extrema in FP32 are exact input values. Promote
        # before subtracting or forming midpoints, including extreme FP32.
        np.minimum(low, block.min(axis=0), out=low)
        np.maximum(high, block.max(axis=0), out=high)
    spans = high - low
    axis = int(np.argmax(spans))  # x, y, z tie order
    return _Leaf(begin, end, axis, float(spans[axis]), low + 0.5 * spans)


def _split_leaf(xyz: np.ndarray, site_rows: np.ndarray,
                positions: np.ndarray, leaf: _Leaf) -> int:
    """Reorder only this interval and return its guarded midpoint cut."""
    ids = positions[leaf.begin:leaf.end]
    m = len(ids)
    axis_values = xyz[site_rows[ids], leaf.axis].astype(np.float64)
    k0 = int(np.count_nonzero(axis_values <= leaf.center[leaf.axis]))
    # The secondary key is the INITIAL XYZ site ordinal, not the order
    # inherited from a different ancestor split axis.
    permutation = np.lexsort((ids, axis_values))
    ids[:] = ids[permutation]
    guard = (m + 7) // 8
    return leaf.begin + min(m - guard, max(guard, k0))


def _anchor_row(xyz: np.ndarray, site_rows: np.ndarray,
                ids: np.ndarray, center: np.ndarray) -> int:
    """Nearest actual member to the AABB center, first site on a tie.

    ids is in initial site-ordinal order. A strict improvement across
    successive blocks preserves the earlier canonical winner.
    """
    if len(ids) == 1:
        return int(site_rows[ids[0]])
    best = np.inf
    winner = int(site_rows[ids[0]])
    for lo in range(0, len(ids), _INDEX_BLOCK_ROWS):
        block_ids = ids[lo:lo + _INDEX_BLOCK_ROWS]
        rows = site_rows[block_ids]
        delta = xyz[rows].astype(np.float64)
        delta -= center
        np.square(delta, out=delta)
        dist2 = delta.sum(axis=1)
        local = int(np.argmin(dist2))
        distance = float(dist2[local])
        if distance < best:
            best = distance
            winner = int(rows[local])
    return winner


def _expand_leaf(order: np.ndarray, runs: np.ndarray | None, ids: np.ndarray,
                 members: np.ndarray, cursor: int) -> int:
    """Write every original record into the final bank in canonical order.

    With all-distinct positions no per-leaf prefix is needed. Otherwise keep
    one prefix of run lengths and build it in blocks; starts, lengths and
    gather results do not need additional full-leaf allocations.
    """
    if runs is None:
        for lo in range(0, len(ids), _INDEX_BLOCK_ROWS):
            hi = min(len(ids), lo + _INDEX_BLOCK_ROWS)
            members[cursor + lo:cursor + hi] = order[ids[lo:hi]]
        return cursor + len(ids)

    prefix = np.empty(len(ids) + 1, dtype=np.int64)
    prefix[0] = 0
    for lo in range(0, len(ids), _INDEX_BLOCK_ROWS):
        hi = min(len(ids), lo + _INDEX_BLOCK_ROWS)
        block_ids = ids[lo:hi]
        lengths = runs[block_ids + 1] - runs[block_ids]
        np.cumsum(lengths, out=prefix[lo + 1:hi + 1])
        prefix[lo + 1:hi + 1] += prefix[lo]
    total = int(prefix[-1])
    if total == len(ids):
        # This leaf alone is all distinct. Its site starts are the records.
        for lo in range(0, len(ids), _INDEX_BLOCK_ROWS):
            hi = min(len(ids), lo + _INDEX_BLOCK_ROWS)
            members[cursor + lo:cursor + hi] = order[runs[ids[lo:hi]]]
        return cursor + total

    for lo in range(0, total, _INDEX_BLOCK_ROWS):
        hi = min(total, lo + _INDEX_BLOCK_ROWS)
        begin = int(np.searchsorted(prefix, lo, side="right")) - 1
        end = int(np.searchsorted(prefix, hi - 1, side="right"))
        spans = (np.minimum(prefix[begin + 1:end + 1], hi)
                 - np.maximum(prefix[begin:end], lo))
        # For leaf-local work index p in a run, its sorted-record index is
        # p + run_start - run_prefix. The first/last run can be partial.
        sorted_positions = np.arange(lo, hi, dtype=np.int64)
        sorted_positions += np.repeat(
            runs[ids[begin:end]] - prefix[begin:end], spans)
        members[cursor + lo:cursor + hi] = order[sorted_positions]
    return cursor + total


def validate_raw_xyz(xyz: torch.Tensor) -> None:
    """Validate the raw tensor contract, not a second coordinate scan."""
    if (xyz.device.type != "cpu" or xyz.dtype != torch.float32
            or xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0
            or not xyz.is_contiguous() or xyz.requires_grad):
        raise ValueError("expected nonempty contiguous CPU FP32 [N,3] XYZ without gradients")


def build_spatial_partition(xyz: torch.Tensor, capacity: int) -> SpatialPartition:
    """Organize all records of one complete CPU FP32 [N,3] observation.

    Select the largest-span splittable leaf, breaking ties by distinct
    position count (descending) and binary path (ascending). Split on the
    longest axis at its midpoint rank, guarded by ceil(m/8) sites per child.
    Exactly min(capacity, U) nonempty leaves result, where U counts distinct
    numeric positions, not records. Coordinates are read only and never
    normalized, deduplicated, padded or uploaded here.

    The public XYZ reader establishes finite input. Reject a mismatched
    tensor contract rather than silently moving/casting/detaching it.
    """
    validate_raw_xyz(xyz)
    if type(capacity) is not int or capacity < 1:
        raise ValueError("spatial capacity must be a positive integer")

    raw = xyz.numpy()
    order, runs = _position_runs(raw)
    # For all-distinct clouds the sorted row bank already IS the site bank.
    site_rows = order if runs is None else order[runs[:-1]]
    u = len(site_rows)
    target = min(capacity, u)

    # The mutable bank contains one ordinal per distinct position. Each
    # leaf owns a disjoint interval. Splitting reorders just that interval;
    # no ancestor keeps its old index array. Interval order is exactly
    # binary-path order of the current leaves, since left always precedes
    # right. begin therefore gives the specified path tie without storing
    # paths or the tree.
    positions = np.arange(u, dtype=np.int64)
    root = _make_leaf(raw, site_rows, positions, 0, u)
    if not np.isfinite(root.span) or not np.isfinite(root.center).all():
        raise ValueError("non-finite observation coordinates")
    leaves = {0: root}
    queue: list[tuple[float, int, int]] = []

    def enqueue(leaf: _Leaf) -> None:
        m = leaf.end - leaf.begin
        if m > 1:
            heapq.heappush(queue, (-leaf.span, -m, leaf.begin))

    enqueue(root)
    while len(leaves) < target:
        _, _, begin = heapq.heappop(queue)
        parent = leaves.pop(begin)
        cut = _split_leaf(raw, site_rows, positions, parent)
        for lo, hi in ((parent.begin, cut), (cut, parent.end)):
            child = _make_leaf(raw, site_rows, positions, lo, hi)
            leaves[lo] = child
            enqueue(child)

    # Finish directly into the final CSR storage. No per-leaf record
    # arrays survive, and no sorted/FP64 coordinate bank is returned.
    members = np.empty(len(raw), dtype=np.int64)
    offsets = np.empty(target + 1, dtype=np.int64)
    anchors = np.empty(target, dtype=np.int64)
    offsets[0] = 0
    cursor = 0
    for j, begin in enumerate(sorted(leaves)):
        leaf = leaves[begin]
        ids = positions[leaf.begin:leaf.end]
        ids.sort()
        anchors[j] = _anchor_row(raw, site_rows, ids, leaf.center)
        cursor = _expand_leaf(order, runs, ids, members, cursor)
        offsets[j + 1] = cursor

    return SpatialPartition(torch.from_numpy(members),
                            torch.from_numpy(offsets),
                            torch.from_numpy(anchors))


class MemberSpan(NamedTuple):
    """Actual coordinate payload and sparse provenance of a work interval.

    xyz is gathered from every selected original record, not from anchors.
    source_indices is a read-only view of the corresponding member bank.
    Work position of row k is work_start + k. The global leaf number of
    local segment l is first_leaf + l; offsets describe that segment in
    this payload (starting at zero). leaf_counts describes the COMPLETE
    leaves, even when the requested interval cuts through them.
    """

    xyz: torch.Tensor
    source_indices: torch.Tensor
    work_start: int
    first_leaf: int
    offsets: torch.Tensor
    leaf_counts: torch.Tensor


class PointBlock(NamedTuple):
    """One bounded CPU workset for the point feature/aggregation pipeline.

    span owns the actual coordinates and their sparse leaf intersections.
    group_indices[k] is a compact block-local leaf number, so its global
    leaf is span.first_leaf + group_indices[k]. Index span.leaf_counts
    by group_indices to obtain the complete (not partial-block) counts.
    work_indices[k] is the canonical member-bank position, independent
    of the original source row and of the chosen block length. Both index
    tensors are contiguous CPU int64 [B']; neither is stored per object.
    """

    span: MemberSpan
    group_indices: torch.Tensor
    work_indices: torch.Tensor


class GeometryBlock(NamedTuple):
    """Current point workset and its actual geometric MLP input.

    q is contiguous CPU FP32 [B',8], in the same row order as block.span.xyz:
    absolute XYZ, normalized displacement XYZ, displacement norm, log radius.
    All provenance and complete leaf counts remain available in block.
    Neither q nor this workset is retained on the observation.
    """

    block: PointBlock
    q: torch.Tensor


def _check_point_chunk(point_chunk: int) -> None:
    if type(point_chunk) is not int or point_chunk < 1:
        raise ValueError("stem point chunk must be a positive integer")


@dataclass(frozen=True, eq=False, init=False)
class SpatialObservation:
    """Bind one raw CPU observation to its partition and static geometry.

    Building this object never copies the full raw coordinate tensor.
    Both original coordinates and static indices are read-only by contract
    for the encoding/replay lifetime. The owner must not mutate or replace
    their storage after organization. No reference geometry, identity,
    model parameters or learned features are held here. radii is contiguous
    CPU FP64 [J] in original XYZ units; context is contiguous CPU FP32
    [J,16] in the DESIGN §2.3 B order. They share the partition's lifetime
    and read-only contract; no blockwise statistics or descriptors persist.
    """

    xyz: torch.Tensor
    partition: SpatialPartition
    radii: torch.Tensor
    context: torch.Tensor

    def __init__(self, xyz: torch.Tensor, capacity: int, *,
                 point_chunk: int = _DEFAULT_POINT_CHUNK):
        """Build the member layout and its complete static geometry once.

        point_chunk bounds each of the CPU statistic scans; it never
        changes leaf membership or the denominator of a statistic.
        The same bound can be used for subsequent descriptor iteration.
        """
        _check_point_chunk(point_chunk)
        partition = build_spatial_partition(xyz, capacity)
        object.__setattr__(self, "xyz", xyz)
        object.__setattr__(self, "partition", partition)
        radii, context = _build_static_geometry(self, point_chunk)
        object.__setattr__(self, "radii", radii)
        object.__setattr__(self, "context", context)

    @classmethod
    def _from_bound_tensors(
        cls, xyz: torch.Tensor, members: torch.Tensor, offsets: torch.Tensor,
        anchor_indices: torch.Tensor, radii: torch.Tensor, context: torch.Tensor,
    ) -> SpatialObservation:
        """Internal view of one already-bound observation's saved tensors.

        Only the reduction autograd boundary uses this to reconstruct the
        SAME observation from its explicit/saved tensor operands. No
        reorganization, copying or recomputation of static geometry.
        Callers must supply the original mutually consistent layout and
        coordinates, not assemble a new observation from unrelated tensors.
        """
        observation = object.__new__(cls)
        object.__setattr__(observation, "xyz", xyz)
        object.__setattr__(observation, "partition",
                           SpatialPartition(members, offsets, anchor_indices))
        object.__setattr__(observation, "radii", radii)
        object.__setattr__(observation, "context", context)
        return observation

    def read_members(self, start: int, stop: int) -> MemberSpan:
        """Read a nonempty half-open interval of canonical work positions.

        Each returned coordinate row is the corresponding original
        observation row, including coincident records. Intersect the
        interval with the CSR leaf boundaries; do not reassign members,
        re-estimate the complete leaf counts, or introduce padding.

        Only the requested coordinates and O(intersected leaves) metadata
        are allocated. The source-index view shares the immutable member
        bank. For bounded sequential consumption, use iter_point_blocks;
        this primitive also supports arbitrary intervals for static geometry.
        """
        n = len(self.partition.members)
        if (type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= n):
            raise ValueError("expected 0 <= start < stop <= original record count")

        boundaries = self.partition.offsets
        # The right search puts an exact start boundary in the NEXT leaf.
        # The left search excludes the next leaf at an exact stop boundary.
        # Every intersected leaf is therefore nonempty in this payload.
        first = int(np.searchsorted(boundaries.numpy(), start, side="right")) - 1
        last = int(np.searchsorted(boundaries.numpy(), stop, side="left"))
        full = boundaries[first:last + 1]
        counts = full[1:] - full[:-1]
        offsets = (full - start).clamp_(min=0, max=stop - start)
        source = self.partition.members[start:stop]
        coords = self.xyz.index_select(0, source)
        return MemberSpan(coords, source, start, first, offsets, counts)

    def iter_point_blocks(self, point_chunk: int = _DEFAULT_POINT_CHUNK) -> Iterator[PointBlock]:
        """Lazily read all members in deterministic, bounded worksets.

        The same immutable observation and point_chunk reproduce exactly
        the same half-open intervals, local groups and work positions on
        every pass, including backward replay. A block may cut through a
        large leaf or include several leaves. There is no raw point padding
        or limit on the total number of records.

        Only CPU coordinates and current-block metadata are allocated here.
        A consumer computes/transfers the actual block, merges its partial
        results into the relevant global leaf state, and releases its block
        tensors before advancing. Do not collect the iterator or retain
        per-block learning graphs; asynchronous device copies must respect
        the lifetime of their source buffers. No device, learned feature or
        reduction state is owned by the scheduler.
        """
        _check_point_chunk(point_chunk)
        n = len(self.partition.members)
        for start in range(0, n, point_chunk):
            stop = min(start + point_chunk, n)
            span = self.read_members(start, stop)
            # Every local CSR interval is nonempty, but its length may
            # differ from the COMPLETE leaf count used in mean/VJP.
            # Use CPU-only NumPy indexing on the existing CPU boundaries,
            # avoiding a full-record leaf map or device-dependent factories.
            groups = np.repeat(np.arange(len(span.leaf_counts), dtype=np.int64),
                               np.diff(span.offsets.numpy()))
            yield PointBlock(span, torch.from_numpy(groups),
                             torch.from_numpy(np.arange(start, stop, dtype=np.int64)))
            # The paused iterator holds the current span and group buffer.
            # Drop those references before gathering the next interval.
            del span, groups


    def iter_geometry_blocks(
        self, point_chunk: int = _DEFAULT_POINT_CHUNK
    ) -> Iterator[GeometryBlock]:
        """Generate the eight actual input channels for every original row.

        Reuse the complete static radius of each leaf, even for partial
        leaf blocks. Geometry is computed in FP64 on CPU and converted to
        FP32 before any model-device transfer. The same observation and
        point_chunk reproduce the input for forward and backward replay.
        No all-point descriptor bank or learned state is created.
        """
        radii = self.radii.numpy()
        for block in self.iter_point_blocks(point_chunk):
            q = _point_description(self, block, radii)
            yield GeometryBlock(block, q)
            del block, q


def _leaf_slice(block: PointBlock) -> slice:
    first = block.span.first_leaf
    return slice(first, first + len(block.span.leaf_counts))


def _anchor_displacements(observation: SpatialObservation,
                          block: PointBlock) -> np.ndarray:
    """FP64 displacement from each row's actual member anchor."""
    leaf_slice = _leaf_slice(block)
    anchor_rows = observation.partition.anchor_indices[leaf_slice].numpy()
    anchors = observation.xyz.numpy()[anchor_rows]
    delta = block.span.xyz.numpy().astype(np.float64)
    # The destination is FP64 before subtraction, including for finite
    # FP32 coordinates whose differences exceed the FP32 range.
    delta -= anchors[block.group_indices.numpy()]
    return delta


def _normalized_displacements(observation: SpatialObservation, block: PointBlock,
                              radii: np.ndarray) -> np.ndarray:
    delta = _anchor_displacements(observation, block)
    delta /= radii[_leaf_slice(block)][block.group_indices.numpy(), None]
    return delta


def _build_static_geometry(
    observation: SpatialObservation, point_chunk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Three bounded FP64 member scans, with only per-leaf persistent state.

    The first determines the anchor-centered RMS scale. The second
    determines normalized mean and extrema. The third directly sums
    centered products (rather than subtracting raw second moments), so
    planar, linear and coincident observations need no regularized inverse
    or variance clipping. All sums use the complete original-row counts.
    """
    counts = np.diff(observation.partition.offsets.numpy())
    j = len(counts)

    # Pass 1: sum squared displacements from the real anchor. FP64 can
    # represent squared differences of all finite FP32 coordinates.
    radii = np.zeros(j, dtype=np.float64)
    for block in observation.iter_point_blocks(point_chunk):
        leaf_slice = _leaf_slice(block)
        starts = block.span.offsets.numpy()[:-1]
        delta = _anchor_displacements(observation, block)
        dist2 = np.einsum("ij,ij->i", delta, delta)
        radii[leaf_slice] += np.add.reduceat(dist2, starts)
        del block, starts, delta, dist2
    radii /= counts
    np.sqrt(radii, out=radii)
    np.maximum(radii, _MIN_RADIUS, out=radii)

    # Pass 2: actual normalized coordinates and complete-leaf extrema.
    mean = np.zeros((j, 3), dtype=np.float64)
    low = np.full((j, 3), np.inf, dtype=np.float64)
    high = np.full((j, 3), -np.inf, dtype=np.float64)
    for block in observation.iter_point_blocks(point_chunk):
        leaf_slice = _leaf_slice(block)
        starts = block.span.offsets.numpy()[:-1]
        u = _normalized_displacements(observation, block, radii)
        mean[leaf_slice] += np.add.reduceat(u, starts, axis=0)
        np.minimum(low[leaf_slice], np.minimum.reduceat(u, starts, axis=0),
                   out=low[leaf_slice])
        np.maximum(high[leaf_slice], np.maximum.reduceat(u, starts, axis=0),
                   out=high[leaf_slice])
        del block, starts, u
    mean /= counts[:, None]

    # Pass 3: population central covariance, in the specified six-channel
    # order. Only one product vector at a time; no [B',3,3] outer-product
    # bank, per-block mean substitution, or full observation copy.
    covariance = np.zeros((j, 6), dtype=np.float64)
    for block in observation.iter_point_blocks(point_chunk):
        leaf_slice = _leaf_slice(block)
        starts = block.span.offsets.numpy()[:-1]
        u = _normalized_displacements(observation, block, radii)
        u -= mean[leaf_slice][block.group_indices.numpy()]
        for channel, (a, b) in enumerate(((0, 0), (1, 1), (2, 2),
                                          (0, 1), (0, 2), (1, 2))):
            covariance[leaf_slice, channel] += np.add.reduceat(u[:, a] * u[:, b],
                                                              starts)
        del block, starts, u
    covariance /= counts[:, None]

    # Publish only the radius bank and the final packed FP32 context.
    context = np.empty((j, 16), dtype=np.float32)
    context[:, 0] = np.log(radii)
    context[:, 1:4] = mean
    context[:, 4:10] = covariance
    context[:, 10:13] = low
    context[:, 13:16] = high
    return torch.from_numpy(radii), torch.from_numpy(context)


def _point_description(observation: SpatialObservation, block: PointBlock,
                       radii: np.ndarray) -> torch.Tensor:
    """Pack q directly into its final FP32 block storage.

    Relative coordinates, their norm and log radius are evaluated in
    FP64; the original absolute coordinates are copied without changing
    their normalization. No FP64 block temporaries escape this function.
    """
    u = _normalized_displacements(observation, block, radii)
    q = np.empty((len(u), 8), dtype=np.float32)
    q[:, :3] = block.span.xyz.numpy()
    q[:, 3:6] = u
    q[:, 6] = np.sqrt(np.einsum("ij,ij->i", u, u))
    q[:, 7] = np.log(radii[_leaf_slice(block)])[block.group_indices.numpy()]
    return torch.from_numpy(q)
