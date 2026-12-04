"""Shared CPU float64 geometry evaluation (DESIGN §7.1–7.3).

The only inputs to scoring are normalized plate parameters and evaluation
rules. No scan, training thickness scale, correspondence, or geometry repair.
All midpoint and material integrals retain source plate order and area/volume
weights. Bounded temporary pair blocks do not alter the mathematical rule.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .config import load_json_evaluation_config
from .data import derive_seed, read_geometry_json, _read_evaluation_prediction
from .export import reserve_evaluation_directory, write_json_result, write_plate_ply
from .geometry import Plate


class GeometryEvaluationError(ValueError):
    """Geometry cannot be scored with finite, valid float64 arithmetic."""


@dataclass(frozen=True)
class GeometryChunks:
    """Internal resource controls, not evaluation rules or sample limits."""
    points: int = 1024
    plates: int = 128
    corners: int = 512

    def __post_init__(self):
        for name in ("points", "plates", "corners"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"geometry chunk {name} must be a positive integer")


_DEFAULT_CHUNKS = GeometryChunks()
_FIELD_SHAPES = (("center", (3,)), ("rotation", (3, 3)),
                 ("extent", (2,)), ("thickness", (1,)))
_MIDPLANE_SIGNS = np.array([[-1., -1.], [-1., 1.],
                            [1., -1.], [1., 1.]], dtype=np.float64)


@dataclass(frozen=True)
class _PlateSet:
    """CPU evaluation view of the existing four-field Plate contract."""
    center: np.ndarray
    rotation: np.ndarray
    extent: np.ndarray
    thickness: np.ndarray

    @classmethod
    def read(cls, parameters: Mapping, *, reference: bool = False):
        if not isinstance(parameters, Mapping):
            raise GeometryEvaluationError("expected plate parameter mapping")
        arrays = []
        for key, tail in _FIELD_SHAPES:
            if key not in parameters:
                raise GeometryEvaluationError(f"missing plate field {key}")
            # Do not accept GPU tensors or silently evaluate FP32 arrays in
            # FP32. Prediction conversion and original reference are explicit.
            v = np.asarray(parameters[key])
            if v.dtype.kind not in "fiu":
                raise GeometryEvaluationError(f"{key}: expected real numeric array")
            v = np.asarray(v, dtype=np.float64)
            if v.ndim != len(tail) + 1 or v.shape[1:] != tail:
                raise GeometryEvaluationError(f"{key}: invalid shape {v.shape}")
            if arrays and len(v) != len(arrays[0]):
                raise GeometryEvaluationError("inconsistent plate counts")
            if not np.isfinite(v).all():
                raise GeometryEvaluationError(f"{key}: non-finite geometry")
            arrays.append(v)
        if reference and len(arrays[0]) == 0:
            raise GeometryEvaluationError("reference plates must be nonempty")
        if not (np.all(arrays[2] > 0) and np.all(arrays[3] > 0)):
            raise GeometryEvaluationError("plate dimensions must be positive")
        # Rotation correctness is the data contract; no projection to SO(3),
        # filtering, clipping, or canonicalization is performed.
        return cls(*arrays)

    def __len__(self):
        return len(self.center)

    @property
    def sizes(self):
        return np.concatenate((self.extent, self.thickness), axis=1)


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        # Fixed evaluation retains the actual EOS and any completed rows.
        # Cancellation is not a recoverable geometry error or a timeout.
        raise KeyboardInterrupt("geometry evaluation cancelled")


def parameters_from_plates(plates: Sequence[Plate], *,
                           cancelled=None) -> dict[str, np.ndarray]:
    """Promote accepted CPU FP32 generation snapshots without reparameterizing.

    The scorer needs random access to the entire float64 parameter bank.
    Allocate its four final arrays once and copy each snapshot directly
    into its ADD-order row. Do not retain one small promoted array per field
    per plate or concatenate a second complete bank at the end.

    The reference must instead come directly from GeometryRecord.parameters.
    Empty generation has correctly shaped empty float64 fields.
    """
    count = len(plates)
    # Preserve one cancellation check per nonempty ADD, including before a
    # potentially large allocation. Empty sequences require no conversion.
    if count:
        _check_cancelled(cancelled)
    fields = {key: np.empty((count, *tail), dtype=np.float64)
              for key, tail in _FIELD_SHAPES}
    for index in range(count):
        if index:
            _check_cancelled(cancelled)
        plate = plates[index]
        plate.validate_shapes()
        if plate.center.device.type != "cpu" or len(plate.center) != 1:
            raise ValueError("expected one accepted CPU plate per ADD")
        for key, value in plate.as_dict().items():
            # NumPy assignment promotes the stored FP32 values directly.
            # The final arrays own their storage, including for strided
            # snapshots; no view into a source tensor survives conversion.
            fields[key][index] = value.detach().numpy()[0]
    return fields


def _finite(a, what):
    if not np.isfinite(a).all():
        raise GeometryEvaluationError(f"non-finite {what}")
    return a


def _measure_parts(sizes):
    """Area/volume as float64 mantissa and integer binary exponent.

    Only ratios of measures are needed by DESIGN §7. Multiplying full
    dimensions first can overflow or underflow even when every required
    ratio is representable. Each mantissa product has just two or three
    factors in [0.5, 1); no geometry or coordinate is rescaled.
    """
    mantissa, exponent = np.frexp(sizes)
    product, shift = np.frexp(np.prod(mantissa, axis=1))
    return product, exponent.sum(axis=1, dtype=np.int64) + shift


def _sum_parts(mantissas, exponents):
    """Sum nonnegative binary-scaled terms without materializing their scale.

    Zero terms do not choose the common exponent. Products of mantissas
    need not already be normalized (e.g. area times distance sum).
    """
    mantissas = np.asarray(mantissas, dtype=np.float64)
    exponents = np.asarray(exponents, dtype=np.int64)
    active = mantissas > 0
    if not np.any(active):
        return 0.0, 0
    powers = exponents[active]
    largest = int(powers.max())
    total = math.fsum(np.ldexp(mantissas[active], powers - largest))
    mantissa, shift = math.frexp(total)
    return mantissa, largest + shift


def _measure_sum(parts, values):
    """Represent sum(measure_i * value_i) without materializing either.

    Keep the exponent of each actual weighted term until the reduction.
    In particular an area ratio below float64 range may still contribute
    to a representable mean distance. Absolute sums need not fit in float64.
    """
    measure, exponent = parts
    values = _finite(np.asarray(values, dtype=np.float64), "integral contributions")
    if np.any(values < 0):
        raise GeometryEvaluationError("negative integral contribution")
    factor, shift = np.frexp(values)
    return _sum_parts(measure * factor, exponent + shift)


def _ratio_parts(numerator, denominator):
    """Represent a ratio of two nonnegative sums with positive denominator."""
    n, ne = numerator
    d, de = denominator
    if d <= 0:
        raise GeometryEvaluationError("integral denominator must be positive")
    if not n:
        return 0.0, 0
    mantissa, shift = math.frexp(n / d)
    return mantissa, int(ne) - int(de) + shift


def _measure_ratio(numerator, denominator):
    return math.ldexp(*_ratio_parts(numerator, denominator))


def _distance_sum(distances):
    """Represent one point chunk's sum of finite nonnegative distances.

    Scaling by an exact power of two before summation protects both tiny
    distances (dividing each by the grid size could erase them) and large
    distances (their sum need not be representable). No geometry is scaled.
    """
    largest = float(distances.max())
    if largest == 0.0:
        return 0.0, 0
    _, power = math.frexp(largest)
    total = float(np.sum(np.ldexp(distances, -power), dtype=np.float64))
    mantissa, shift = math.frexp(total)
    return mantissa, power + shift


def _norm3(v):
    """Native FP64 Euclidean distance without squaring physical coordinates."""
    return np.hypot(np.hypot(v[..., 0], v[..., 1]), v[..., 2])


# Limit the actual Cartesian workspace, even when a caller requests
# a larger corner chunk. Geometry size and searched pairs are not capped.
_CORNER_DENSE_MAX_PAIRS = 65536
_CORNER_BUILD_PLATES = 4096
_CORNER_BOUND_ROW = 256


def _reference_corner_offsets(extent, rotation):
    """Four rotated midplane offsets per board, in original sign order."""
    uv = extent[:, None, :] * 0.5 * _MIDPLANE_SIGNS[None, :, :]
    return _finite(np.einsum("nki,nji->nkj", uv, rotation[:, :, :2]),
                   "reference midplane corner offsets")


def _corner_block_diameter(left_centers, left_offsets,
                           right_centers, right_offsets) -> float:
    """Exact pair search in ordinary FP64, not rounded world corners.

    Keeping the center difference separate from the two local offsets
    also preserves small boards at a common translated center. Native
    hypot avoids unnecessary square overflow without special word arithmetic.
    """
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            delta = left_offsets[:, None, :] - right_offsets[None, :, :]
            delta += left_centers[:, None, :] - right_centers[None, :, :]
            distance = np.hypot(np.hypot(delta[..., 0], delta[..., 1]),
                                delta[..., 2])
            return float(_finite(distance, "reference diameter distance").max())
    except FloatingPointError as exc:
        raise GeometryEvaluationError(
            f"float64 reference diameter arithmetic failed: {exc}") from exc


def _corner_block_bounds(centers, offsets):
    return (centers.min(axis=0), centers.max(axis=0),
            offsets.min(axis=0), offsets.max(axis=0))


def _corner_block_upper(left, right):
    """Conservative upper distance for one row of block pairs.

    Independent center and offset extrema enclose the same subtraction
    and addition as the direct kernel. Round the two native norms upward
    for pruning only. An unrepresentable bound is not evidence of a
    small distance; that pair must go through the real kernel.
    """
    c_lo, c_hi, o_lo, o_hi = left
    rc_lo, rc_hi, ro_lo, ro_hi = right
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        low = (o_lo - ro_hi) + (c_lo - rc_hi)
        high = (o_hi - ro_lo) + (c_hi - rc_lo)
        absolute = np.maximum(np.abs(low), np.abs(high))
        xy = np.nextafter(np.hypot(absolute[..., 0], absolute[..., 1]), np.inf)
        upper = np.nextafter(np.hypot(xy, absolute[..., 2]), np.inf)
    return np.where(np.isfinite(upper), upper, np.inf)


def _reference_diameter(ref: _PlateSet, chunk: int, cancelled=None) -> float:
    """Maximum distance over all reference midplane corners.

    A single linear offset bank and optional stable corner permutation
    retain exact board/sign identities. Only small corner-pair blocks
    and bounded rows of simple upper bounds are evaluated. The sort and
    bounds merely skip pairs that cannot exceed an observed distance;
    no box diagonal, projection, hull approximation or fallback scale
    is ever returned as the reference diameter.
    """
    _check_cancelled(cancelled)
    if not len(ref):
        raise GeometryEvaluationError("reference plates must be nonempty")
    signs = len(_MIDPLANE_SIGNS)
    count = len(ref) * signs
    chunk = min(chunk, math.isqrt(_CORNER_DENSE_MAX_PAIRS))
    block_count = (count + chunk - 1) // chunk

    # Allocate only the relative corners. The centers remain in the
    # original parameter bank; compute the offsets in bounded slabs.
    offsets = np.empty((len(ref), signs, 3), dtype=np.float64)
    for start in range(0, len(ref), _CORNER_BUILD_PLATES):
        _check_cancelled(cancelled)
        sl = slice(start, start + _CORNER_BUILD_PLATES)
        offsets[sl] = _reference_corner_offsets(ref.extent[sl], ref.rotation[sl])
    offsets = offsets.reshape(-1, 3)

    # The ordinary small path needs no sorting or broad phase. For
    # larger references, group corners by a spatial axis to make the
    # upper bounds useful. Key rounding affects efficiency, not distance.
    order = None
    prune = count > max(2 * chunk, 64)
    if prune:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            span = np.ptp(ref.center, axis=0) + np.ptp(offsets, axis=0)
            axis = int(np.argmax(span))
            keys = ((ref.center[:, axis, None] - ref.center[0, axis])
                    + offsets[:, axis].reshape(-1, signs))
        order = np.argsort(keys.ravel(), kind="stable")
        del keys
        _check_cancelled(cancelled)

    def get_block(index):
        first, end = index * chunk, min((index + 1) * chunk, count)
        if order is None:
            ids = np.arange(first, end, dtype=np.intp)
            local = offsets[first:end]
        else:
            ids = order[first:end]
            local = offsets[ids]
        return ref.center[ids // signs], local

    diameter = 0.0
    bounds = None
    if prune:
        # Seed with a real pair of opposite sorted blocks, not its bound.
        diameter = _corner_block_diameter(*get_block(0), *get_block(block_count - 1))
        _check_cancelled(cancelled)
        bounds = np.empty((block_count, 4, 3), dtype=np.float64)
        for index in range(block_count):
            _check_cancelled(cancelled)
            bounds[index] = _corner_block_bounds(*get_block(index))

    for a in range(block_count):
        _check_cancelled(cancelled)
        left = get_block(a)
        # Each unordered block pair occurs once (diagonal included).
        # Bound rows are tiled as well: a small requested corner chunk
        # must not imply an unbounded intermediate block-pair matrix.
        for first in range(a, block_count, _CORNER_BOUND_ROW):
            _check_cancelled(cancelled)
            end = min(first + _CORNER_BOUND_ROW, block_count)
            if bounds is None:
                upper = None
                candidates = range(end - first)
            else:
                upper = _corner_block_upper(bounds[a], bounds[first:end].transpose(1, 0, 2))
                candidates = np.flatnonzero(upper >= diameter)
            for i in candidates:
                # The lower bound may have improved since this row was
                # computed. Do not evaluate a previously seeded pair twice.
                b = first + int(i)
                if bounds is not None and ((a == 0 and b == block_count - 1)
                                           or upper[i] < diameter):
                    continue
                _check_cancelled(cancelled)
                diameter = max(diameter, _corner_block_diameter(*left, *get_block(b)))
    _check_cancelled(cancelled)
    if not math.isfinite(diameter) or diameter <= 0:
        raise GeometryEvaluationError("reference diameter must be finite and positive")
    return diameter


def _relative_frame(source_rotation, rotation):
    """Map source-local row vectors to target-local frames (R_s.T @ R_t).

    Exactly shared or opposite stored axes of the represented orthonormal
    frames have unit signed overlap and zero cross-axis overlap. This
    preserves self-distance and signed axis permutations even for FP32
    generated frames promoted to FP64. Merely close axes are not matched.
    """
    relative = np.einsum("wi,bwj->bij", source_rotation, rotation)
    source_axes = source_rotation.T[None, :, None, :]
    target_axes = rotation.transpose(0, 2, 1)[:, None, :, :]
    same = (source_axes == target_axes).all(axis=-1)
    opposite = (source_axes == -target_axes).all(axis=-1)
    matches = same | opposite
    shared = matches.any(axis=1, keepdims=True) | matches.any(axis=2, keepdims=True)
    return np.where(shared, same.astype(np.float64) - opposite, relative)


def _center_projection(delta, rotation):
    """Project actual center differences onto the target column axes."""
    return np.einsum("bi,bij->bj", delta, rotation)


def _local_transform(source_center, source_rotation, center, rotation):
    """Prepare the ordinary FP64 source-to-target transform once per block."""
    center_local = _finite(_center_projection(source_center - center, rotation),
                           "local center displacement")
    relative = _finite(_relative_frame(source_rotation, rotation), "relative rotation")
    return center_local, relative


def _apply_local_transform(local, center_local, relative):
    q = np.einsum("pi,bij->pbj", local, relative)
    q += center_local[None]
    return _finite(q, "local coordinates")


def _local_coordinates(source_center, local, source_rotation, center, rotation):
    """q = (c_source-c_target) @ R_t + local @ (R_s.T @ R_t).

    Avoid forming absolute world points: source-local offsets can be much
    smaller than a common translation. Keep center and local geometry in
    FP64, with no tolerance, frame fitting, or compensated dot products.
    """
    return _apply_local_transform(
        local, *_local_transform(source_center, source_rotation, center, rotation))


def _local_abs_interval(center_local, relative, source_half):
    """Conservative lower bounds on |q| for |local_i| <= source_half_i.

    The existing broad-phase search bounds the native rounded transform.
    An unrepresentable interval remains uncertain and cannot reject a target.
    """
    def add_up(a, b):
        return np.nextafter(a + b, np.inf)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        products = np.nextafter(
            np.abs(relative) * source_half[None, :, None], np.inf)
        a, b, c = products[:, 0], products[:, 1], products[:, 2]
        reach = np.maximum(
            np.maximum(add_up(add_up(a, b), c), add_up(add_up(a, c), b)),
            add_up(add_up(b, c), a))
        lower = np.nextafter(np.abs(center_local) - reach, -np.inf)
    certain = np.isfinite(reach).all(axis=1) & np.isfinite(lower).all(axis=1)
    return lower, reach, certain


def _local_abs_lower(center_local, relative, source_half):
    lower, _, certain = _local_abs_interval(center_local, relative, source_half)
    return lower, certain


def _local_box_residual(local, center_local, relative, half):
    """Signed FP64 box-face residuals in a bounded point/target block.

    For a rectangle, only x/y have faces and z stays signed. For a solid
    box, all three axes use |q| - half. Zero residual is inclusive.
    Reuse the private coordinate workspace instead of allocating a second
    full three-channel pair tensor.
    """
    q = _apply_local_transform(local, center_local, relative)
    box = q[..., :half.shape[-1]]
    np.abs(box, out=box)
    np.subtract(box, half[None], out=box)
    return q


def _surface_distances(local, center_local, relative, half):
    """Distance to the finite target midplane rectangle, not its plane."""
    q = _local_box_residual(local, center_local, relative, half)
    np.maximum(q[..., :2], 0., out=q[..., :2])
    return _finite(_norm3(q), "finite rectangle distance")


# Internal resource policy only. The formal midpoint grid, point/plate
# chunks and reductions are unchanged. Avoid extra interval work for
# small blocks or similarly sized overlapping plates.
_SURFACE_TILE_POINTS = 32
_SURFACE_TILE_MIN_PAIRS = 8192
# A single actual-query interval needs less work to amortize than
# spatial sorting and repeated leaf queries. Admit moderate dense
# banks independently; this is not a geometry or integration limit.
_SURFACE_DENSE_MIN_PAIRS = 2048
# Only screen ancestors with enough leaves and candidate work to amortize
# a further interval contraction. This is a workspace policy, not a limit.
_SURFACE_TREE_MIN_LEAVES = 4
# Split by already known point minima only when there is enough exact
# work to amortize another compact query. These are work policies, not
# geometric thresholds or limits on points/plates.
_SURFACE_UPPER_MIN_PAIRS = 1024
_SURFACE_UPPER_MIN_SAVED = 256
_SURFACE_UPPER_MAX_BANDS = 4
# Bound each reached exact distance workspace independently of the caller's
# point/plate chunks. This does not limit the midpoint grid or target set.
_SURFACE_DENSE_MAX_PAIRS = 65536


def _surface_residual_lower(planar, normal):
    """Conservative multi-axis lower bound candidate for residual components.

    The residual components are nonnegative lower bounds in the target
    frame. In addition to their maximum, project onto the two strongest
    axes with equal weights 45/64 and all three axes with weights 36/64.
    Both projection vectors have Euclidean length strictly below one
    (2*(45/64)**2 < 1 and 3*(36/64)**2 < 1). Their deliberate slack is
    far larger than the few binary64 rounding steps in the projections
    or the ordinary nested hypot narrow phase. No distance is estimated
    from these bounds; they only reject strictly worse candidates.

    At subnormal component scales the relative slack cannot dominate
    absolute rounding. Retain the original single-axis bound there.
    The caller must certify a finite norm upper bound before using a
    strengthened value for rejection. Fall back to the original bound
    if a projection is nonfinite.
    """
    x, y = planar[:, 0], planar[:, 1]
    xy_max = np.maximum(x, y)
    largest = np.maximum(xy_max, normal)
    second = np.maximum(np.minimum(x, y), np.minimum(xy_max, normal))
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        pair = largest * (45. / 64.) + second * (45. / 64.)
        triple = (x * (36. / 64.) + y * (36. / 64.)) + normal * (36. / 64.)
        stronger = np.maximum(pair, triple)
        usable = (largest >= np.finfo(np.float64).tiny) & np.isfinite(stronger)
        bound = np.where(usable, np.maximum(largest, stronger), largest)
        return np.nextafter(bound, 0.)


def _surface_source_lower(center_local, relative, half, source_half):
    """Original seed bound and stronger certified whole-source rejection bound.

    The old maximum-axis bound still selects the first real seed, including
    across target blocks. Strengthening only rejection keeps that seed and
    the order of surviving blocks unchanged. Reuse the symmetric source
    interval; no point samples need
    to be generated to screen a target.

    A stronger bound may skip a rectangle the old search would have read.
    Certify that its projection, translated coordinates and distance have
    finite upper bounds first. This certification is per target, and only
    needed for genuinely improved bounds. Uncertain ranges retain the old
    bound, not a new rejection or a newly forced narrow phase.
    """
    local_lower, reach, certain = _local_abs_interval(
        center_local, relative, source_half)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        residual = np.maximum(np.maximum(local_lower[:, :2], 0.) - half, 0.)
        normal = np.maximum(local_lower[:, 2], 0.)
        axis = np.nextafter(np.maximum(residual.max(axis=1), normal), 0.)
        seed_lower = np.where(certain, axis, 0.)
        # The original residual subtraction may have rounded up; round
        # down before combining axes. Keep the old axis bound separately.
        projected = _surface_residual_lower(
            np.nextafter(residual, 0.), normal)
        improved = np.flatnonzero(certain & (projected > seed_lower))
        if not len(improved):
            return seed_lower, seed_lower

        upper = np.nextafter(np.abs(center_local[improved]) + reach[improved],
                             np.inf)
        # Bound even the unclamped local coordinate norm, as in the
        # point-tile screen. A finite residual alone is insufficient to
        # certify the preceding projection/translation arithmetic.
        norm_upper = np.nextafter(_norm3(upper), np.inf)
        safe = np.isfinite(upper).all(axis=1) & np.isfinite(norm_upper)
        lower = seed_lower.copy()
        ids = improved[safe]
        lower[ids] = projected[ids]
    return seed_lower, lower


def _surface_tile_lower(local, center_local, relative, half):
    """Conservative bounds for a source-local *midplane* point tile.

    The caller supplies z=0. Bound the two actual products and their
    sum outward, then add the unchanged center displacement outward.
    This encloses the rounded narrow phase, including a fused product and sum. Do not
    construct world coordinates or change the rotation.
    Return nonnegative rejection bounds for certified rows and -inf for
    uncertain rows, which must remain exact candidates. Return None when
    no row can be certified. The sentinel is never a seed distance.
    """
    lo, hi = local[:, :2].min(axis=0), local[:, :2].max(axis=0)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        a = lo[None, :, None] * relative[:, :2, :]
        b = hi[None, :, None] * relative[:, :2, :]
        low = np.nextafter(np.minimum(a, b), -np.inf)
        high = np.nextafter(np.maximum(a, b), np.inf)
        lower = np.nextafter(low[:, 0] + low[:, 1], -np.inf)
        upper = np.nextafter(high[:, 0] + high[:, 1], np.inf)
        lower = np.nextafter(lower + center_local, -np.inf)
        upper = np.nextafter(upper + center_local, np.inf)
        # Certify the full coordinate and norm range per target. One
        # uncertain rectangle must not disable independent certificates
        # for every other rectangle in this tile.
        max_abs = np.maximum(np.abs(lower), np.abs(upper))
        norm_upper = np.nextafter(_norm3(max_abs), np.inf)
        certain = (np.isfinite(low).all(axis=(1, 2))
                   & np.isfinite(high).all(axis=(1, 2))
                   & np.isfinite(lower).all(axis=1)
                   & np.isfinite(upper).all(axis=1)
                   & np.isfinite(norm_upper))
        if not certain.any():
            return None
        all_certain = certain.all()
        if not all_certain:
            # Do not pass nonfinite intervals into the residual bound
            # calculation. Restore the bounds at their original indices.
            lower, upper, half = lower[certain], upper[certain], half[certain]
        # The interval's minimum absolute value is zero if it crosses
        # zero, otherwise the nearer endpoint. Combine the independent
        # residual lower bounds conservatively in the Euclidean metric.
        absolute = np.maximum(np.maximum(lower, -upper), 0.)
        planar = np.maximum(
            np.nextafter(absolute[:, :2] - half, -np.inf), 0.)
        bound = _surface_residual_lower(planar, absolute[:, 2])
        if all_certain:
            return bound
        result = np.full(len(certain), -np.inf, dtype=np.float64)
        result[certain] = bound
        return result


def _surface_select_targets(bank, index):
    """Keep target order and aligned transform coefficients."""
    return tuple(a[index] for a in bank)


def _surface_dense_minimum(points, bank, cancelled):
    """Reduce every reached exact point/rectangle pair in bounded slabs.

    The native FP64 narrow phase determines each distance. Splitting is solely a workspace policy:
    all pairs in the reached bank are evaluated, even after a zero
    distance, since an uncertain later rectangle may still fail. Return
    an independent point-wise minimum; callers do not publish a partial
    dense result if a subsequent slab raises.
    """
    n_points, n_targets = len(points), len(bank[2])
    budget = _SURFACE_DENSE_MAX_PAIRS
    if n_points * n_targets <= budget:
        return _surface_distances(points, *bank).min(axis=1)

    # Retain the full target bank when it fits a useful point slab.
    # Otherwise slice both axes, including the case of a target bank
    # wider than the entire pair budget. A short final point slab can
    # consume wider target slices without changing any pair identity.
    width = min(n_targets, max(1, budget // min(n_points, _SURFACE_TILE_POINTS)))
    slab_size = max(1, budget // width)
    minimum = np.empty(n_points, dtype=np.float64)
    for first in range(0, n_points, slab_size):
        stop = min(first + slab_size, n_points)
        query = points[first:stop]
        current = minimum[first:stop]
        current.fill(np.inf)
        step = max(1, budget // len(query))
        for begin in range(0, n_targets, step):
            _check_cancelled(cancelled)
            end = min(begin + step, n_targets)
            distances = _surface_distances(
                query, *_surface_select_targets(bank, slice(begin, end)))
            np.minimum(current, distances.min(axis=1), out=current)
            del distances
            _check_cancelled(cancelled)
            # No zero-minimum short circuit inside an already reached
            # exact bank: preserve its coordinate and norm error contract.
    return minimum


def _surface_point_tiles(local, cancelled, bank=None, nearest=None):
    """Yield compact planar leaves and their inherited target banks.

    Retain the original stable widest-axis partition and ceil(N / tile_size)
    leaf budget. A parent may reject a rectangle only when the existing
    certified interval proves that it cannot improve *any* current point
    minimum in that parent. Descendants share the surviving bank, including
    the original transform arrays until a further strict rejection occurs.
    With no nearest array, perform only the original point partition.
    """
    pending = [(np.arange(len(local), dtype=np.intp), bank)]
    while pending:
        _check_cancelled(cancelled)
        ids, candidates = pending.pop()
        groups = (len(ids) + _SURFACE_TILE_POINTS - 1) // _SURFACE_TILE_POINTS
        if groups <= 1:
            yield ids, candidates
            continue
        # The caller has checked that the full planar span is finite.
        points = local[ids]
        if (nearest is not None and groups >= _SURFACE_TREE_MIN_LEAVES
                and len(candidates[2]) >= 32
                and len(ids) * len(candidates[2]) >= _SURFACE_TILE_MIN_PAIRS):
            # Current minima are actual distances to already visited
            # rectangles, not lower bounds or estimates. Their maximum
            # bounds every point in this subtree, and later minima can
            # only decrease. Uncertain rows have no rejection bound;
            # inherit them alongside any certified possible improvers.
            upper = nearest[ids].max()
            if np.isfinite(upper):
                lower = _surface_tile_lower(points, *candidates)
                _check_cancelled(cancelled)
                if lower is not None:
                    keep = lower <= upper
                    if not keep.any():
                        # No descendant can improve an existing minimum.
                        continue
                    if not keep.all():
                        candidates = _surface_select_targets(candidates, keep)
        planar = points[:, :2]
        span = planar.max(axis=0) - planar.min(axis=0)
        axis = int(np.argmax(span))
        order = ids[np.argsort(planar[:, axis], kind="stable")]
        del planar, points
        if span[1 - axis] <= float(span[axis]) / groups:
            # Keep the original contiguous leaf traversal in narrow
            # strips, including its final non-full tile.
            for start in range(0, len(order), _SURFACE_TILE_POINTS):
                _check_cancelled(cancelled)
                yield order[start:start + _SURFACE_TILE_POINTS], candidates
            continue
        left_groups = groups // 2
        mid = len(ids) * left_groups // groups
        pending.append((order[mid:], candidates))
        pending.append((order[:mid], candidates))


def _surface_upper_plan(current, lower, cancelled):
    """Choose a bounded set of cuts in the existing point upper bounds.

    Counts refer to the *original* certified target bank. For a band
    ending at upper u, only targets with lower <= u can improve its
    points. The last band keeps the entire incoming bank, as in the
    original two-band path. Distinct uppers are never split.

    First retain the EC-334 optimal two-band cut and work admission.
    Refine admitted bands greedily by their greatest additional exact
    pair savings; no more than four bands may be executed. A refinement
    must independently amortize a compact exact query. Sorting/rank
    counting is shared by all refinements, without a point/target matrix.
    """
    pairs = len(current) * len(lower)
    if pairs < _SURFACE_UPPER_MIN_PAIRS or len(current) <= 1:
        return ()
    low_upper, high_upper = float(current.min()), float(current.max())
    if not (math.isfinite(low_upper) and math.isfinite(high_upper)
            and low_upper < high_upper and lower.max() > low_upper):
        return ()

    _check_cancelled(cancelled)
    ordered = np.sort(current)
    # Include only ends of complete equal-upper runs. Search on scalar
    # copies; the physical point and target banks remain in input order.
    ends = np.flatnonzero(ordered[:-1] < ordered[1:]).astype(np.int64) + 1
    thresholds = ordered[ends - 1]
    retained = np.searchsorted(np.sort(lower), thresholds, side="right")
    savings = ends * (len(lower) - retained)
    best = int(np.argmax(savings))
    saved = int(savings[best])
    _check_cancelled(cancelled)
    if saved < _SURFACE_UPPER_MIN_SAVED or saved * 4 < pairs:
        return ()

    # Each endpoint is the inclusive end of a band in sorted upper
    # order. The final sentinel represents all points and all candidates.
    # Monotone prefix counts permit each candidate cut to be scored with
    # a single rank difference, without re-sorting or building pair masks.
    ends = np.append(ends, len(current))
    retained = np.append(retained, len(lower))
    boundaries = [best, len(thresholds)]
    while len(boundaries) < _SURFACE_UPPER_MAX_BANDS:
        _check_cancelled(cancelled)
        best_gain, best_band, best_cut = 0, -1, -1
        previous = -1
        for band, end in enumerate(boundaries):
            first_count = 0 if previous < 0 else int(ends[previous])
            band_pairs = (int(ends[end]) - first_count) * int(retained[end])
            if (end > previous + 1
                    and band_pairs >= _SURFACE_UPPER_MIN_PAIRS):
                lo = previous + 1
                gains = ((ends[lo:end] - first_count)
                         * (retained[end] - retained[lo:end]))
                cut = lo + int(np.argmax(gains))
                gain = int(gains[cut - lo])
                # A second cut is not an independent full-block query:
                # require substantial *local* savings, but permit a
                # smaller relative gain than the initial two-band split.
                # A strict comparison preserves the lowest cut on ties.
                if (gain >= _SURFACE_UPPER_MIN_SAVED
                        and gain * 8 >= band_pairs and gain > best_gain):
                    best_gain, best_band, best_cut = gain, band, cut
                del gains
            previous = end
        if best_band < 0:
            break
        boundaries.insert(best_band, best_cut)
    _check_cancelled(cancelled)
    return tuple(float(thresholds[end]) for end in boundaries[:-1])


def _surface_certified_minimum(points, current, bank, lower, cancelled):
    """Exact nearest distance with bounded, certified upper-bound bands.

    Each target lower bound applies to *every* supplied point. A target
    is rejected only when its bound strictly exceeds the band's stored
    maximum. Uncertified rows never enter this routine. A band's exact
    kernel can only decrease current, so classify the original upper
    bounds once before writing any results. Keep point and target order,
    and release each compact bank
    and distance workspace before processing the next band.
    """
    pivots = _surface_upper_plan(current, lower, cancelled)
    if not pivots:
        return np.minimum(current, _surface_dense_minimum(points, bank, cancelled),
                          out=current)

    # Classify against the unchanged minima, including equality in the
    # lower band. Subsequent exact writes must not change group membership.
    groups = np.searchsorted(pivots, current, side="left")
    for band in range(len(pivots) + 1):
        _check_cancelled(cancelled)
        point_mask = groups == band
        candidates = bank
        if band < len(pivots):
            keep = lower <= pivots[band]
            if not keep.any():
                continue
            if not keep.all():
                candidates = _surface_select_targets(bank, keep)
        distances = _surface_dense_minimum(points[point_mask], candidates, cancelled)
        current[point_mask] = np.minimum(current[point_mask], distances)
        del distances, candidates
    return current


def _surface_block_minimum(local, nearest, center_local, relative, half, cancelled):
    """Update exact minima for one already screened target block.

    For broad source surfaces and many small target rectangles, use
    bounded spatially coherent query tiles. Certified parent rejections
    are inherited, and each remaining leaf reads a real target to tighten
    its point-wise upper bounds before evaluating every possible improver.
    Only search work changes, never sample order or distance math.
    """
    bank = (center_local, relative, half)

    # Single-interval screening and the spatial tree have distinct
    # costs. A moderate bank (e.g. 23 targets on the default 16x16
    # grid), or a partially resolved point chunk, may already justify
    # an interval without justifying sorting and multiple leaf queries.
    # The interval is defined only for midplane points. Tiny/nonplanar
    # queries keep the original direct dense narrow phase.
    pairs = len(local) * len(half)
    if (pairs < _SURFACE_DENSE_MIN_PAIRS or len(local) <= 1
            or np.any(local[:, 2] != 0.)):
        return np.minimum(nearest, _surface_dense_minimum(local, bank, cancelled),
                          out=nearest)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        span = local[:, :2].max(axis=0) - local[:, :2].min(axis=0)
        finite_span = np.isfinite(span).all()
        # Preserve the spatial tree's original admission independently.
        # Compare in half units to avoid scaling up large finite extents.
        useful = (finite_span and pairs >= _SURFACE_TILE_MIN_PAIRS
                  and len(local) > _SURFACE_TILE_POINTS and len(half) >= 32
                  and np.count_nonzero(half.max(axis=1) < span.max() * .125)
                  >= len(half) // 2)
    if not useful:
        # The original whole-active-query screen is equally valid for
        # moderate banks and short active tails. Use exactly the same
        # certificate and upper-band path as large comparable-size banks.
        # No new finite-range assumptions are made.
        if finite_span:
            _check_cancelled(cancelled)
            lower = _surface_tile_lower(local, *bank)
            _check_cancelled(cancelled)
            if lower is not None:
                keep = lower <= nearest.max()
                if not keep.any():
                    return nearest
                if not keep.all():
                    bank = _surface_select_targets(bank, keep)
                    lower = lower[keep]
                # A mixed or uncertain block keeps EC-332's exact
                # fallback, including its zero-minimum points.
                if np.isfinite(lower).all():
                    return _surface_certified_minimum(
                        local, nearest, bank, lower, cancelled)
        return np.minimum(nearest, _surface_dense_minimum(local, bank, cancelled),
                          out=nearest)

    result = nearest
    for ids, candidates in _surface_point_tiles(local, cancelled, bank, result):
        points = local[ids]
        current = result[ids]
        lower = _surface_tile_lower(points, *candidates)
        _check_cancelled(cancelled)
        if lower is None:
            # Uncertain arithmetic must not change the error contract.
            # Ancestors removed only certified finite non-improvers.
            result[ids] = np.minimum(current, _surface_dense_minimum(
                points, candidates, cancelled))
            continue
        keep = lower <= current.max()
        if not keep.any():
            continue
        if np.any(lower == -np.inf):
            # A mixed certificate retains the old dense fallback for all
            # uncertain rows and certified possible improvers. In
            # particular, do not choose a new seed or drop zero-minimum
            # points: their reached uncertain distances may still fail.
            if not keep.all():
                candidates = _surface_select_targets(candidates, keep)
            result[ids] = np.minimum(current, _surface_dense_minimum(
                points, candidates, cancelled))
            continue
        seed = int(np.argmin(lower))
        sl = slice(seed, seed+1)
        np.minimum(current, _surface_dense_minimum(
            points, _surface_select_targets(candidates, sl), cancelled), out=current)
        _check_cancelled(cancelled)
        active = current > 0.
        if active.any():
            keep &= lower <= current.max()
            keep[seed] = False
            if keep.any():
                current[active] = _surface_certified_minimum(
                    points[active], current[active],
                    _surface_select_targets(candidates, keep), lower[keep], cancelled)
        result[ids] = current
    return result


# Internal workspace policies, not geometry or point-grid limits.
_SURFACE_STREAM_TARGETS = 4096
_SURFACE_BLOCK_CACHE = 4


class _SurfaceDistance:
    """Per-source exact minimum over finite target rectangles.

    Validate all target transforms and choose the same first minimum-bound
    seed before scoring. Small target sets retain the eager transform bank.
    Large sets retain scalar bounds, one independent seed and bounded cached
    transform blocks, reconstructing surviving blocks in their original order.
    Seed the point-wise upper bounds with one promising real rectangle,
    then visit all remaining target blocks in their original order.
    A zero minimum is final; a target whose lower bound is strictly
    greater than every unresolved upper bound cannot improve any point.
    """

    def __init__(self, source: _PlateSet, i: int, target: _PlateSet,
                 plate_chunk: int, cancelled):
        self.cancelled = cancelled
        self.blocks = []
        self.seed = None
        self._source_center = source.center[i]
        self._source_rotation = source.rotation[i]
        self._target = target
        self._plate_chunk = plate_chunk
        target_count = len(target)
        self._bounds = np.empty(target_count, dtype=np.float64)
        self._streamed = (target_count > _SURFACE_STREAM_TARGETS
                          and target_count > 2 * _SURFACE_BLOCK_CACHE * plate_chunk)
        # No self-capturing cached closure: eviction and destruction
        # release physical arrays without waiting for cyclic GC.
        self._cache = OrderedDict()
        best_lower = math.inf
        source_half = np.array([source.extent[i, 0] * 0.5,
                                source.extent[i, 1] * 0.5, 0.0], dtype=np.float64)
        for first in range(0, target_count, plate_chunk):
            _check_cancelled(cancelled)
            block = self._transform_block(first // plate_chunk)
            center_local, relative, half = block
            if target_count == 1:
                # No competing rectangle: no bounding arithmetic needed.
                seed_lower = lower = np.zeros(1, dtype=np.float64)
            else:
                seed_lower, lower = _surface_source_lower(
                    center_local, relative, half, source_half)
            index = first // plate_chunk
            j = int(np.argmin(seed_lower))
            if seed_lower[j] < best_lower:
                best_lower = float(seed_lower[j])
                self.seed = index, j
                if self._streamed:
                    # The seed survives cache eviction independently. Keep
                    # its full original block for the first candidate query.
                    self._cache.clear()
                    self._cache[index] = block
                    self._seed_data = tuple(a[j:j + 1].copy() for a in block)
            bound_slice = self._bounds[first:first + plate_chunk]
            bound_slice[...] = lower
            if not self._streamed:
                self.blocks.append((center_local, relative, half, bound_slice))
            # Nonwinning physical blocks do not survive to the next slice
            # through loop-local aliases.
            del block, center_local, relative, half
        if self.seed is None:
            raise GeometryEvaluationError("target midplanes must be nonempty")

    def _transform_block(self, index):
        first = index * self._plate_chunk
        sl = slice(first, first + self._plate_chunk)
        center_local, relative = _local_transform(
            self._source_center, self._source_rotation,
            self._target.center[sl], self._target.rotation[sl])
        half = self._target.extent[sl] * 0.5
        return center_local, relative, half

    def _get_block(self, index):
        if not self._streamed:
            c, r, h, _ = self.blocks[index]
            return c, r, h
        block = self._cache.get(index)
        if block is None:
            _check_cancelled(self.cancelled)
            # Reproduce the original full slice before compacting candidates.
            block = self._transform_block(index)
            self._cache[index] = block
            if len(self._cache) > _SURFACE_BLOCK_CACHE:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(index)
        return block

    def nearest(self, local):
        _check_cancelled(self.cancelled)
        block_index, j = self.seed
        if self._streamed:
            seed_data = self._seed_data
        else:
            sl = slice(j, j + 1)
            seed_data = tuple(a[sl] for a in self._get_block(block_index))
        nearest = _surface_dense_minimum(local, seed_data, self.cancelled)
        # In the common single-target case the seed is the entire set.
        if len(self._bounds) == 1:
            _check_cancelled(self.cancelled)
            return nearest
        for i, first in enumerate(range(0, len(self._bounds), self._plate_chunk)):
            _check_cancelled(self.cancelled)
            lower = self._bounds[first:first + self._plate_chunk]
            active = nearest > 0.0
            if not active.any():
                break
            keep = lower <= nearest.max()
            if i == block_index:
                # The actual seed distances are already included.
                keep[j] = False
            if not keep.any():
                continue
            center_local, relative, half = self._get_block(i)
            if not keep.all():
                center_local, relative, half = (
                    center_local[keep], relative[keep], half[keep])
            if active.all():
                nearest = _surface_block_minimum(
                    local, nearest, center_local, relative, half, self.cancelled)
            else:
                nearest[active] = _surface_block_minimum(
                    local[active], nearest[active], center_local, relative, half,
                    self.cancelled)
            del center_local, relative, half
        return nearest


def _surface_direction(source: _PlateSet, target: _PlateSet, *,
                       g: int, epsilon: float, chunks: GeometryChunks,
                       cancelled=None):
    # Each board's own midpoint integral, then source area weighting.
    # Retain positive measures as mantissa/exponent pairs; a tiny relative
    # area must not disappear before multiplying by its mean distance.
    measures = _measure_parts(source.extent)
    total = _measure_sum(measures, np.ones(len(source), dtype=np.float64))
    count = g * g
    hits_by_plate, distance_sums = [], []
    for i in range(len(source)):
        hits = 0
        chunk_sums = []
        distance = _SurfaceDistance(source, i, target, chunks.plates, cancelled)
        for start in range(0, count, chunks.points):
            index = np.arange(start, min(start+chunks.points, count), dtype=np.int64)
            uv = np.column_stack((index // g, index % g)).astype(np.float64)
            uv = ((uv + 0.5) / g - 0.5) * source.extent[i]
            local = np.zeros((len(index), 3), dtype=np.float64)
            local[:, :2] = uv
            distances = distance.nearest(local)
            hits += int(np.count_nonzero(distances <= epsilon))
            chunk_sums.append(_distance_sum(distances))
        hits_by_plate.append(hits / count)
        distance_sums.append(_sum_parts(*zip(*chunk_sums)))
        # Release this source's bank before constructing the next one.
        del distance
    coverage = _measure_ratio(_measure_sum(measures, hits_by_plate), total)
    # Sum(A_i * sum_j d_ij) / (sum(A_i) * g^2), still in binary-scaled
    # form. Do not round an individual board's average (or a tiny area
    # contribution) before the directional and normalized reductions.
    mantissas, powers = zip(*distance_sums)
    numerator = _sum_parts(measures[0] * np.asarray(mantissas),
                           measures[1] + np.asarray(powers, dtype=np.int64))
    count_m, count_e = math.frexp(count)
    denominator = (total[0] * count_m, total[1] + count_e)
    return coverage, _ratio_parts(numerator, denominator)


def _material_block(source_center, source_rotation, source_half,
                    center, rotation, half):
    """Conservative source-box rejection in the actual target local frames.

    Only a strict separation on at least one axis can reject a target:
    touching boxes remain candidates. No world AABB, tolerance, approximate
    rotation comparison or change to the narrow-phase test. Reuse the
    same transform coefficients after candidate compaction.
    """
    center_local, relative = _local_transform(
        source_center, source_rotation, center, rotation)
    lower, certain = _local_abs_lower(
        center_local, relative, source_half)
    separated = certain & (lower > half).any(axis=1)
    keep = ~separated
    if keep.all():
        return center_local, relative, half
    return center_local[keep], relative[keep], half[keep]


# Material membership can revisit the same source/target slices for every
# point chunk. Retain a bounded amount of actual candidate coefficients;
# these are internal workspace policies, not limits on any plate set.
_MATERIAL_CACHE_BYTES = 1024 * 1024
_MATERIAL_CACHE_BLOCKS = 64
_MATERIAL_EMPTY_CACHE_RANGES = 64



# Internal work-selection policy only: tiles never change the sampling
# grid, the plate order, or the number of integral samples.
_MATERIAL_TILE_POINTS = 64
_MATERIAL_TILE_MIN_PAIRS = 16384
# Parent screens amortize their interval work across at least four
# nominal leaf tiles; the existing pair threshold also applies.
_MATERIAL_TREE_MIN_LEAVES = 4
# A small exact prefix can settle many points in overlapping target banks.
# Only attempt it after certifying the entire reached coordinate range.
# These are internal work thresholds, not limits on boards or samples.
_MATERIAL_PREFIX_MIN_PAIRS = 8192
_MATERIAL_PREFIX_MIN_TARGETS = 16
_MATERIAL_PREFIX_TARGETS = 4
# Re-screen the suffix only when the exact prefix removed a meaningful
# fraction of points and the remaining pair work still warrants a screen.
# One extra screen at most per admitted prefix; no recursive re-screening.
_MATERIAL_SUFFIX_SHRINK_DIVISOR = 8
# Bound each certified suffix narrow-phase call by its actual point/target
# pair work, independently of the caller's outer geometry chunks. This is
# a temporary workspace policy, not a limit on the integral or board set.
_MATERIAL_SUFFIX_MAX_PAIRS = 32768
# The ordinary exact path also needs a bounded temporary pair workspace.
# In particular, mixed/uncertain banks may not short-circuit covered points
# or skip later targets. This separate budget bounds each exact call while
# preserving the reached bank's exhaustive member/error semantics.
_MATERIAL_DENSE_MAX_PAIRS = 65536


def _material_tile_candidates(points, center_local, relative, half):
    """Return (possible target mask, complete coverage, all rows certified).

    Work in the *actual* three-dimensional target frames. Outward bounds
    enclose the ordinary projection and translation. All three associations of
    the length-three sum are included; a potentially nonfinite intermediate is never screened out
    even if a different coordinate would prove separation.

    If every reached row has finite coordinate/intermediate bounds, a
    single target with the entire outward interval strictly inside its
    box establishes membership for every point. Strict interior avoids
    relying on any rounded face contact. A covering target must never
    suppress the original exact evaluation of a range-uncertain row.
    """
    lo, hi = points.min(axis=0), points.max(axis=0)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        a = lo[None, :, None] * relative
        b = hi[None, :, None] * relative
        low = np.nextafter(np.minimum(a, b), -np.inf)
        high = np.nextafter(np.maximum(a, b), np.inf)
        certain = np.isfinite(low).all(axis=(1, 2)) & np.isfinite(high).all(axis=(1, 2))
        lower = np.full_like(center_local, np.inf)
        upper = np.full_like(center_local, -np.inf)
        for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            partial_low = np.nextafter(low[:, i] + low[:, j], -np.inf)
            partial_high = np.nextafter(high[:, i] + high[:, j], np.inf)
            certain &= (np.isfinite(partial_low).all(axis=1)
                        & np.isfinite(partial_high).all(axis=1))
            sum_low = np.nextafter(partial_low + low[:, k], -np.inf)
            sum_high = np.nextafter(partial_high + high[:, k], np.inf)
            certain &= (np.isfinite(sum_low).all(axis=1)
                        & np.isfinite(sum_high).all(axis=1))
            np.minimum(lower, sum_low, out=lower)
            np.maximum(upper, sum_high, out=upper)
        lower = np.nextafter(lower + center_local, -np.inf)
        upper = np.nextafter(upper + center_local, np.inf)
        certain &= np.isfinite(lower).all(axis=1) & np.isfinite(upper).all(axis=1)
        # Contact is inclusive. In particular, never prune a box whose
        # boundary merely coincides with an outward interval endpoint.
        separated = ((lower > half) | (upper < -half)).any(axis=1)
        # The outward intervals enclose the rounded coordinates. Strict interior
        # proves all signed face residuals nonpositive. All rows must be range-certified: the old dense
        # query would read even a disjoint, uncertain row in this block.
        all_certain = bool(certain.all())
        covered = bool(all_certain and
                       np.any(((lower > -half) & (upper < half)).all(axis=1)))
    return ~(certain & separated), covered, all_certain


def _material_dense_hits(points, candidates, cancelled):
    """Exhaustive reached-bank membership, with bounded exact workspaces.

    Unlike the certified suffix, an ordinary dense bank may contain a
    range-uncertain target. Every point must reach every target, even
    after its membership is true. Keep both axes in original order,
    preserve all three aligned transform arrays, and only OR exact hit
    masks. Never discard a later arithmetic failure behind an earlier
    hit. This bounds the pair dimensions of the narrow phase, not the
    coefficient bank, total integral samples, or process memory.
    """
    n_points, n_targets = len(points), len(candidates[2])
    budget = _MATERIAL_DENSE_MAX_PAIRS

    def exact(query, bank):
        residual = _local_box_residual(query, *bank)
        return (residual <= 0.).all(axis=-1).any(axis=1)

    if n_points * n_targets <= budget:
        # Preserve the existing vectorized kernel for small work.
        return exact(points, candidates)

    # Prefer complete target banks when they leave room for a useful
    # point slab. A very wide bank must also be sliced along the target
    # axis, rather than allowing even a single point to exceed the budget.
    width = min(n_targets, max(1, budget // min(n_points, _MATERIAL_TILE_POINTS)))
    slab_size = max(1, budget // width)
    hit = np.zeros(n_points, dtype=bool)
    for first in range(0, n_points, slab_size):
        stop = min(first + slab_size, n_points)
        query = points[first:stop]
        slab_hit = hit[first:stop]
        # The last short slab can consume wider target slices. In all
        # cases, the complete Cartesian product is visited exactly once.
        step = max(1, budget // len(query))
        for begin in range(0, n_targets, step):
            _check_cancelled(cancelled)
            end = min(begin + step, n_targets)
            slab_hit |= exact(query, tuple(a[begin:end] for a in candidates))
            _check_cancelled(cancelled)
            # Do NOT break when slab_hit.all(): an uncertain later row
            # can still produce a real error for any already covered point.
    return hit


def _material_block_hits(local, block, cancelled):
    """Exact hit mask in original point order for one reached target slice."""
    half = block[2]

    def dense(points, candidates=block):
        return _material_dense_hits(points, candidates, cancelled)

    # Small blocks benefit from the original dense vectorized path.
    # These thresholds select work only, never integral sample counts.
    if (len(local) <= _MATERIAL_TILE_POINTS or len(half) < 16
            or len(local) * len(half) < _MATERIAL_TILE_MIN_PAIRS):
        return dense(local)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        span = local.max(axis=0) - local.min(axis=0)
        finite_span = np.isfinite(span).all()
        useful = (finite_span and
                  np.count_nonzero(half.max(axis=1) < span.max() * .125)
                  >= len(half) // 2)
    if not finite_span:
        return dense(local)

    def screen(points, candidates):
        keep, covered, all_certain = _material_tile_candidates(points, *candidates)
        _check_cancelled(cancelled)
        if covered:
            # Do not compact an unused bank for an already solved subtree.
            return None, True, all_certain
        if not keep.any():
            return None, False, all_certain
        if keep.all():
            return candidates, False, all_certain
        # The original transform arrays and target order are preserved.
        # Any uncertain row is necessarily in the retained bank.
        return tuple(a[keep] for a in candidates), False, all_certain

    def suffix_hits(points, candidates, all_certain):
        """Stream exact certified pairs; only unresolved points advance.

        The interval certificate belongs to the whole reached point/target
        bank. Subsets cannot introduce a coordinate range failure that it
        excluded. Uncertain banks retain the original dense evaluation, so
        that a hit in an earlier slice cannot conceal a later range error.
        """
        n_targets = len(candidates[2])
        budget = _MATERIAL_SUFFIX_MAX_PAIRS
        if not all_certain or len(points) * n_targets <= budget:
            return dense(points, candidates)

        hit = np.zeros(len(points), dtype=bool)
        # Also handle a caller's unusually large point chunk. Keep enough
        # room for a useful target slice while bounding every exact suffix
        # call, even when there are more points than the pair budget.
        slab_size = max(1, budget // min(n_targets, _MATERIAL_PREFIX_TARGETS))
        for start in range(0, len(points), slab_size):
            stop = min(start + slab_size, len(points))
            active = points[start:stop]
            slab_hit = hit[start:stop]
            # Until the first partial hit, the original point view is
            # sufficient. No index bank or point copy on an all-miss slab.
            ids = None
            first = 0
            while first < n_targets:
                _check_cancelled(cancelled)
                width = max(1, budget // len(active))
                end = min(first + width, n_targets)
                found = dense(active, tuple(a[first:end] for a in candidates))
                _check_cancelled(cancelled)
                if found.any():
                    if ids is None:
                        slab_hit[:] = found
                    else:
                        slab_hit[ids[found]] = True
                    if found.all() or end == n_targets:
                        break
                    missing = ~found
                    ids = np.flatnonzero(missing) if ids is None else ids[missing]
                    active = active[missing]
                # Each target slice is visited once, in original order.
                # A smaller active set can use a wider next slice.
                first = end
        return hit

    def screened_hits(points, candidates, all_certain):
        # Membership is an existential query. Once a point is covered by
        # an exact prefix, none of the remaining *range-certified* rows
        # can change its result. Never apply this to mixed or uncertain
        # banks: even an already covered point must reach those rows so
        # that a genuine local-coordinate failure is still observable.
        n_targets = len(candidates[2])
        if (not all_certain or n_targets < _MATERIAL_PREFIX_MIN_TARGETS
                or n_targets <= _MATERIAL_PREFIX_TARGETS
                or len(points) * n_targets < _MATERIAL_PREFIX_MIN_PAIRS):
            return dense(points, candidates)
        prefix = tuple(a[:_MATERIAL_PREFIX_TARGETS] for a in candidates)
        rest = tuple(a[_MATERIAL_PREFIX_TARGETS:] for a in candidates)
        hit = dense(points, prefix)
        _check_cancelled(cancelled)
        if hit.all():
            return hit
        if not hit.any():
            # No compaction or extra point copy on a poor prefix.
            return suffix_hits(points, rest, all_certain)
        # Keep the original point order and all three aligned coefficient
        # arrays. The prefix pairs are never evaluated a second time.
        missing = ~hit
        unresolved = points[missing]
        # The exact prefix can remove one spatial side of the tile. Its
        # old interval is then unnecessarily wide for the suffix. Reuse
        # the same conservative screen on the *actual* unresolved points,
        # never a guessed sub-box or an approximate hit. The original
        # full-bank certificate is essential: a solved point cannot hide
        # a genuinely range-uncertain row.
        if (len(rest[2]) >= _MATERIAL_PREFIX_MIN_TARGETS
                and len(unresolved) * len(rest[2]) >= _MATERIAL_PREFIX_MIN_PAIRS
                and (len(points) - len(unresolved)) * _MATERIAL_SUFFIX_SHRINK_DIVISOR
                    >= len(points)):
            rest, covered, all_certain = screen(unresolved, rest)
            if rest is None:
                if covered:
                    hit[missing] = True
                return hit
        # Any remaining or uncertain row from the new screen goes through
        # the original narrow phase, with the three aligned stored arrays.
        # Only certified suffixes can advance in bounded exact slices;
        # never repeat prefix pairs or run another interval screen.
        hit[missing] = suffix_hits(unresolved, rest, all_certain)
        return hit

    if not useful:
        # Comparable-size boxes may touch the entire source box but not
        # any actual random sample in this reached point chunk. Screen
        # without sorting and retain the original exact dense fallback.
        _check_cancelled(cancelled)
        candidates, covered, all_certain = screen(local, block)
        if candidates is None:
            return np.full(len(local), covered, dtype=bool)
        return screened_hits(local, candidates, all_certain)

    # Spatially coherent tiles retain original point indices. A target
    # certified disjoint from every point in an ancestor cannot contain
    # any of its descendants. Propagate only such exclusions; an
    # uncertain row is retained, even if another row covers every point.
    # Both children share the same compact coefficient bank until a
    # further rejection actually warrants a new bank. No per-target
    # transforms are recomputed, and no dense point/target bank is held
    # across nodes. Small subtrees still use the original leaf screen.
    hit = np.zeros(len(local), dtype=bool)
    pending = [(np.arange(len(local), dtype=np.intp), block)]
    while pending:
        _check_cancelled(cancelled)
        ids, candidates = pending.pop()
        points = local[ids]
        leaf = len(ids) <= _MATERIAL_TILE_POINTS
        n_targets = len(candidates[2])
        if (leaf or
                (len(ids) >= _MATERIAL_TREE_MIN_LEAVES * _MATERIAL_TILE_POINTS
                 and n_targets >= 16
                 and len(ids) * n_targets >= _MATERIAL_TILE_MIN_PAIRS)):
            candidates, covered, all_certain = screen(points, candidates)
            if candidates is None:
                # Resolve a certified empty or completely covered subtree
                # in original point order, without sorting or exact pairs.
                if covered:
                    hit[ids] = True
                continue
        if leaf:
            # Every leaf was screened above, independently of its parent.
            hit[ids] = screened_hits(points, candidates, all_certain)
        else:
            spread = points.max(axis=0) - points.min(axis=0)
            axis = int(np.argmax(spread))
            order = ids[np.argsort(points[:, axis], kind="stable")]
            mid = len(order) // 2
            pending.append((order[mid:], candidates))
            pending.append((order[:mid], candidates))
    return hit


class _MaterialMembership:
    """Lazy, bounded per-source cache for the ordered first-cover integral.

    Only reached ranges are prepared. Remember fully rejected ranges by
    their exact (first, end) key, without retaining three empty arrays.
    Admit nonempty blocks while the byte and entry budgets permit; later
    blocks are evaluated in their original slices and released after use.
    Keep admitted blocks rather than evicting them on each sequential scan:
    an unresolved sample always visits the earlier ranges first.
    """

    def __init__(self, center, rotation, half, source, plate_chunk, cancelled,
                 *, reuse=True, reference=None):
        # Global IDs remain prediction-first. In the production integral the
        # original prediction and reference center/frame banks stay separate;
        # half is the shared, globally indexed three-axis size bank. A single
        # physical bank is also supported for direct membership queries.
        self.center = center
        self.rotation = rotation
        self.half = half
        self.source = source
        self._reference = reference
        self._split = len(center)
        if reference is not None and source >= self._split:
            j = source - self._split
            self._source_center = reference[0][j]
            self._source_rotation = reference[1][j]
        else:
            self._source_center = center[source]
            self._source_rotation = rotation[source]
        self.plate_chunk = plate_chunk
        self.cancelled = cancelled
        self._reuse = reuse
        self.blocks = {}
        # Empty-range certificates are useful across point chunks, but unlike
        # physical blocks they consume Python-object overhead per entry. Keep
        # them in a small LRU so very large target banks cannot grow metadata
        # in proportion to every rejected plate range.
        self._empty_ranges = OrderedDict()
        self._cached_bytes = 0

    def _target_geometry(self, first, end):
        """Resolve one original target range without joining whole banks.

        A range crossing the prediction/reference boundary must still be
        evaluated as ONE original block. Splitting its membership query
        could let an early hit suppress a later range error, or change the
        certified/dense decision for the reached candidate group.
        """
        if self._reference is None or end <= self._split:
            return self.center[first:end], self.rotation[first:end]
        center, rotation = self._reference
        if first >= self._split:
            sl = slice(first - self._split, end - self._split)
            return center[sl], rotation[sl]
        tail = end - self._split
        return (np.concatenate((self.center[first:], center[:tail]), axis=0),
                np.concatenate((self.rotation[first:], rotation[:tail]), axis=0))

    def _get_block(self, first, end):
        key = first, end
        if key in self._empty_ranges:
            self._empty_ranges.move_to_end(key)
            return None
        block = self.blocks.get(key)
        if block is not None:
            return block
        center, rotation = self._target_geometry(first, end)
        block = _material_block(
            self._source_center, self._source_rotation, self.half[self.source],
            center, rotation, self.half[first:end])
        if not len(block[2]):
            # Record only a fully computed, conservatively rejected slice.
            # A partial range with the same start is a different key.
            if self._reuse and _MATERIAL_EMPTY_CACHE_RANGES > 0:
                self._empty_ranges[key] = None
                self._empty_ranges.move_to_end(key)
                if len(self._empty_ranges) > _MATERIAL_EMPTY_CACHE_RANGES:
                    self._empty_ranges.popitem(last=False)
            return None
        if self._reuse and len(self.blocks) < _MATERIAL_CACHE_BLOCKS:
            size = sum(a.nbytes for a in block)
            if size <= _MATERIAL_CACHE_BYTES - self._cached_bytes:
                self.blocks[key] = block
                self._cached_bytes += size
        return block

    def uncovered(self, local, start, stop):
        """Return source-local samples outside every box in [start, stop)."""
        remaining = local
        for first in range(start, stop, self.plate_chunk):
            _check_cancelled(self.cancelled)
            if not len(remaining):
                break
            end = min(first + self.plate_chunk, stop)
            block = self._get_block(first, end)
            if block is None:
                continue
            hit = _material_block_hits(remaining, block, self.cancelled)
            # Preserve EC-32 point short-circuit: solved points never
            # enter later blocks, and disjoint blocks need no point copy.
            if hit.any():
                remaining = remaining[~hit]
            # Unadmitted transforms and pair workspaces must not survive
            # into preparation of the next target range.
            del block, hit
        return remaining


def _material_size_bank(pred, ref, plate_chunk, cancelled):
    """Build only the shared half-size and scaled volume fields, in order.

    The original full dimensions are needed for the volume weights and the
    random source points, even if halving a very small dimension rounds it
    to zero. Do not reconstruct full dimensions from the rounded half bank.
    """
    _check_cancelled(cancelled)
    total = len(pred) + len(ref)
    half = np.empty((total, 3), dtype=np.float64)
    mantissa = np.empty(total, dtype=np.float64)
    exponent = np.empty(total, dtype=np.int64)
    for part, offset in ((pred, 0), (ref, len(pred))):
        for first in range(0, len(part), plate_chunk):
            _check_cancelled(cancelled)
            end = min(first + plate_chunk, len(part))
            sl = slice(first, end)
            dest = slice(offset + first, offset + end)
            # Preserve the original row-major three-factor measure kernel,
            # with only one target-sized temporary full-dimension bank.
            sizes = np.empty((end - first, 3), dtype=np.float64)
            sizes[:, :2] = part.extent[sl]
            sizes[:, 2:] = part.thickness[sl]
            np.multiply(sizes, 0.5, out=half[dest])
            mantissa[dest], exponent[dest] = _measure_parts(sizes)
            del sizes
    return half, (mantissa, exponent)


def _volume_integral(pred: _PlateSet, ref: _PlateSet, *, samples: int,
                     seed: int, chunks: GeometryChunks, cancelled=None) -> float:
    """Ordered first-cover union and intersection estimates, common points.

    PCG64 is reset once per object; every source board consumes its original
    K triples in order, including fully covered boards. A source sample
    belongs to its own local box by construction.

    With prediction boxes first, unique samples of a prediction board are
    already in the prediction union; only the reference union remains to
    be queried for intersection. Unique samples of a reference board are
    outside *all* prediction boxes (otherwise an earlier box covers them),
    so they can contribute to the union but never to the intersection.
    This is the original first-cover estimator, not a new integration rule.
    """
    split = len(pred)
    total = split + len(ref)
    half, measures = _material_size_bank(pred, ref, chunks.plates, cancelled)
    rng = np.random.Generator(np.random.PCG64(derive_seed(seed, "eval_integral")))
    union_parts = np.empty(total, dtype=np.float64)
    intersection_parts = np.empty(total, dtype=np.float64)
    # Production JSON/snapshot fields are C-contiguous. Preserve the old
    # concatenation layout for unusual external strided/Fortran frames,
    # rather than changing the traversal order of their float64 einsums.
    if all(a.flags.c_contiguous for a in
           (pred.center, pred.rotation, ref.center, ref.rotation)):
        center, rotation = pred.center, pred.rotation
        reference = (ref.center, ref.rotation)
    else:
        center = np.concatenate((pred.center, ref.center), axis=0)
        rotation = np.concatenate((pred.rotation, ref.rotation), axis=0)
        reference = None
    for part, offset in ((pred, 0), (ref, split)):
        for j in range(len(part)):
            i = offset + j
            _check_cancelled(cancelled)
            sizes = np.empty(3, dtype=np.float64)
            sizes[:2] = part.extent[j]
            sizes[2] = part.thickness[j, 0]
            union_count = intersection_count = 0
            membership = _MaterialMembership(
                center, rotation, half, i, chunks.plates, cancelled,
                reuse=samples > chunks.points, reference=reference)
            for start in range(0, samples, chunks.points):
                # Even if every point is covered, consume exactly the original
                # random block. Never skip a source board's RNG draws.
                _check_cancelled(cancelled)
                n = min(chunks.points, samples-start)
                local = (rng.random((n, 3), dtype=np.float64) - 0.5) * sizes
                unique = membership.uncovered(local, 0, i)
                union_count += len(unique)
                if i < split and len(unique):
                    intersection_count += len(unique) - len(
                        membership.uncovered(unique, split, total))
            # Neither candidate banks nor empty-range metadata cross source boards.
            del membership
            union_parts[i] = union_count / samples
            intersection_parts[i] = intersection_count / samples
    union = _measure_sum(measures, union_parts)
    intersection = _measure_sum(measures, intersection_parts)
    if union[0] <= 0:
        raise GeometryEvaluationError("material union estimate must be finite and positive")
    _check_cancelled(cancelled)
    return _measure_ratio(intersection, union)


def _validate_rules(rules: Mapping):
    for key in ("surface_grid_size", "volume_samples_per_plate", "seed"):
        value = rules[key]
        if type(value) is not int or value < (0 if key == "seed" else 1):
            raise ValueError(f"invalid evaluation {key}")
    ratio = rules["surface_tolerance_ratio"]
    if (type(ratio) not in (float, int) or not math.isfinite(ratio)
            or ratio <= 0):
        raise ValueError("invalid surface_tolerance_ratio")
    if type(rules["volume_iou"]) is not bool:
        raise ValueError("volume_iou must be boolean")


def failed_geometry_metrics(rules: Mapping, *, status: str) -> dict:
    """Common zero/null failure record for independent and fixed evaluation.

    Termination and board counts are owned by the caller, not inferred from
    these metrics. In particular, F=0 does not imply a failed generation.
    """
    if status not in ("empty_prediction", "generation_failed", "input_error",
                      "numerical_error", "resource_error", "runtime_error"):
        raise ValueError("invalid failed geometry status")
    result = {
        "geometry_status": status,
        "C": 0.0, "Q": 0.0, "F": 0.0,
        "mean_distance": None, "mean_normalized_distance": None,
        "reference_diameter": None, "surface_tolerance": None,
    }
    if rules["volume_iou"]:
        result["volume_iou"] = 0.0
    return result


def evaluate_geometry(prediction: Mapping, reference: Mapping, rules: Mapping,
                      *, termination: str | None = None,
                      chunks: GeometryChunks = _DEFAULT_CHUNKS,
                      cancelled=None) -> dict:
    """Evaluate the same geometry for generated snapshots and independent JSON.

    `termination=None` denotes pure geometry (no EOS assumption).
    Non-EOS and empty predictions receive zero/null metrics without scoring
    the partial geometry. A reference diameter is still checked. A geometry
    numeric failure raises GeometryEvaluationError; the evaluator can record
    a failed sample while retaining its actual generation termination.
    """
    return _evaluate_geometry(prediction, reference, rules, termination=termination,
                              chunks=chunks, cancelled=cancelled)


def _evaluate_geometry(prediction, reference, rules, *, termination=None,
                       chunks=_DEFAULT_CHUNKS, cancelled=None,
                       validated_failed_prediction=False):
    # Only the strict independent JSON reader can establish that an omitted
    # prediction was fully validated. Keep the public mapping API unchanged.
    if validated_failed_prediction and (
            prediction is not None or not isinstance(termination, str)
            or not termination or termination == "eos"):
        raise ValueError("omitted prediction requires a validated non-EOS termination")
    _validate_rules(rules)
    if cancelled is not None and not callable(cancelled):
        raise TypeError("cancelled must be callable or None")
    _check_cancelled(cancelled)
    if termination is not None and (type(termination) is not str or not termination):
        raise ValueError("termination must be a nonempty string or None")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            pred = None if validated_failed_prediction else _PlateSet.read(prediction)
            ref = _PlateSet.read(reference, reference=True)
            diameter = _reference_diameter(ref, chunks.corners, cancelled)
            epsilon = float(rules["surface_tolerance_ratio"]) * diameter
            if not math.isfinite(epsilon) or epsilon <= 0:
                raise GeometryEvaluationError("surface tolerance is not finite and positive")
            if termination is not None and termination != "eos":
                result = failed_geometry_metrics(rules, status="generation_failed")
            elif len(pred) == 0:
                result = failed_geometry_metrics(rules, status="empty_prediction")
            else:
                g = rules["surface_grid_size"]
                C, d_forward = _surface_direction(
                    ref, pred, g=g, epsilon=epsilon, chunks=chunks, cancelled=cancelled)
                Q, d_reverse = _surface_direction(
                    pred, ref, g=g, epsilon=epsilon, chunks=chunks, cancelled=cancelled)
                # Stable harmonic mean: C*Q can underflow even when F
                # is positive and representable. Do not change its rule.
                lo, hi = min(C, Q), max(C, Q)
                F = lo * (2.0 / (1.0 + lo / hi)) if hi else 0.0
                # Average the two represented directional distances before
                # materializing float64. Normalize the same mathematical
                # mean independently: it can be representable even when
                # the unnormalized distance rounds to zero.
                mean_m, mean_e = _sum_parts(
                    (d_forward[0], d_reverse[0]), (d_forward[1], d_reverse[1]))
                mean_parts = (mean_m, mean_e - 1)
                result = {
                    "geometry_status": "scored", "C": C, "Q": Q, "F": F,
                    "mean_distance": math.ldexp(*mean_parts),
                    "mean_normalized_distance": _measure_ratio(
                        mean_parts, math.frexp(diameter)),
                }
                if rules["volume_iou"]:
                    result["volume_iou"] = _volume_integral(
                        pred, ref, samples=rules["volume_samples_per_plate"],
                        seed=rules["seed"], chunks=chunks, cancelled=cancelled)
            result.update(reference_diameter=diameter, surface_tolerance=epsilon)
            for key, value in result.items():
                if isinstance(value, float) and not math.isfinite(value):
                    raise GeometryEvaluationError(f"non-finite metric {key}")
            _check_cancelled(cancelled)
            return result
    except (FloatingPointError, OverflowError) as exc:
        raise GeometryEvaluationError(f"float64 geometry arithmetic failed: {exc}") from exc


def run_json_evaluation(*, config: Path, prediction: Path,
                        reference: Path, output: Path, export_reference: bool = False) -> None:
    """Independent evaluation, no database, weights, scan, or training config.

    Reference PLY is an explicit optional diagnostic, preserving original
    float64 geometry; it is never used in scoring.
    """
    with reserve_evaluation_directory(output) as output:
        rules = load_json_evaluation_config(config)
        parameters, document, prediction_count = _read_evaluation_prediction(prediction)
        ref = read_geometry_json(reference, reference=True, retain_patches=False)
        termination = document.get("termination")
        record = {
            "prediction": str(Path(prediction).resolve()),
            "reference": str(Path(reference).resolve()),
            "generation": document.get("generation"),
            "termination": termination,
            "prediction_plate_count": prediction_count,
            "reference_plate_count": len(ref.parameters["center"]),
            "evaluation_rules": rules,
        }
        if rules["volume_iou"]:
            record["eval_integral_seed"] = derive_seed(rules["seed"], "eval_integral")
        try:
            if parameters is None:
                record.update(_evaluate_geometry(
                    None, ref.parameters, rules, termination=termination,
                    validated_failed_prediction=True))
            else:
                record.update(evaluate_geometry(parameters, ref.parameters, rules,
                                                termination=termination))
        except GeometryEvaluationError as exc:
            # Preserve actual EOS metadata even when geometry cannot be scored.
            record.update(failed_geometry_metrics(rules, status="numerical_error"))
            record.update(error_type=type(exc).__name__, error_message=str(exc))
            write_json_result(output / "metrics.json", record)
            raise
        if export_reference:
            write_plate_ply(output / "reference.ply", ref.parameters)
        write_json_result(output / "metrics.json", record)
