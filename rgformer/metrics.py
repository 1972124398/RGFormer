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
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from ._fp64_words import exact_dyadic_dot as _exact_dyadic_dot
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
_FIELDS = ("center", "rotation", "extent", "thickness")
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
        for key, tail in zip(_FIELDS, ((3,), (3, 3), (2,), (1,))):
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
              for key, tail in zip(_FIELDS, ((3,), (3, 3), (2,), (1,)))}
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
    """Euclidean norm of stored float64 coordinates, with tiny-range recovery.

    Nested hypot protects the ordinary path from squared-distance range
    failures, but its intermediate two-axis norm is itself rounded. Near
    the subnormal range that rounding can change a three-axis distance by
    a whole representable unit, in either direction. Recover only tiny
    three-nonzero-axis candidates; a zero axis requires just one hypot.

    Every finite binary64 component in the candidate range is an integer
    multiple of 2**-1074. Sum their integer squares before taking the
    square root, then round once to the nearest representable quantum.
    No coordinate rescaling, geometric tolerance or new approximation is
    introduced. The ordinary vectorized path and its range errors remain.
    """
    ordinary = np.hypot(np.hypot(v[..., 0], v[..., 1]), v[..., 2])
    # Include the lowest normal binade, whose spacing is still the
    # subnormal quantum. At the upper endpoint a rounded candidate may
    # reach 2**53 quanta, which is also exactly convertible to float64.
    tiny = np.finfo(np.float64).tiny
    candidates = (ordinary > 0.) & (ordinary < 2. * tiny)
    if not np.any(candidates):
        return ordinary
    candidates &= (v != 0.).all(axis=-1)
    if not np.any(candidates):
        return ordinary
    # All candidate magnitudes are below 2*tiny. With the sign removed,
    # the binary64 bit pattern is their exact integer count of minimum
    # subnormal units (including the lowest normal binade).
    counts = np.abs(v[candidates]).view(np.uint64)
    recovered = np.empty(len(counts), dtype=np.float64)
    for i, row in enumerate(counts):
        square = sum(int(x)**2 for x in row)
        whole = math.isqrt(square)
        # The exact halfway test is (whole + 1/2)**2. Since square is
        # integral, ties cannot occur; square - whole**2 > whole is
        # equivalent to rounding up. Conversion to float is exact here.
        rounded = whole + (square - whole**2 > whole)
        recovered[i] = math.ldexp(float(rounded), -1074)
    result = np.array(ordinary, copy=True)
    result[candidates] = recovered
    return result[()] if result.ndim == 0 else result


def _corner_block_diameter(left_centers, left_offsets,
                           right_centers, right_offsets) -> float:
    """Original relative-corner narrow phase; neither input is an absolute corner."""
    try:
        delta = left_offsets[:, None, :] - right_offsets[None, :, :]
        delta += left_centers[:, None, :] - right_centers[None, :, :]
        dist = _finite(_norm3(delta), "reference corner distance")
    except FloatingPointError as exc:
        raise GeometryEvaluationError(
            f"float64 reference diameter arithmetic failed: {exc}") from exc
    return float(dist.max())


# Internal exact-kernel workspace budget, independent of GeometryChunks.corners.
# It limits simultaneous corner pairs, not reference size or searched pairs.
_CORNER_DENSE_MAX_PAIRS = 65536


def _corner_dense_maximum(left_centers, left_offsets,
                          right_centers, right_offsets, cancelled):
    """Reduce one reached block pair without expanding its full Cartesian bank.

    Retain the original relative-corner arithmetic and tiny-norm recovery
    for every pair, including both halves of a reached diagonal block.
    Subdivision is not another pruning stage: a later tile can raise a range
    error even if an earlier tile has already established a large maximum.
    Only return the complete block maximum to the caller.
    """
    n_left, n_right = len(left_centers), len(right_centers)
    budget = _CORNER_DENSE_MAX_PAIRS
    if n_left * n_right <= budget:
        return _corner_block_diameter(left_centers, left_offsets,
                                      right_centers, right_offsets)

    # Aim for balanced tiles on two long axes, but use the full short axis
    # when possible. Tail tiles can use a wider right slice. Slicing keeps
    # the center/offset identities aligned and creates no copied corner bank.
    left_step = max(1, budget // min(n_right, math.isqrt(budget)))
    maximum = 0.
    for first in range(0, n_left, left_step):
        left = slice(first, min(first + left_step, n_left))
        lc, lo = left_centers[left], left_offsets[left]
        right_step = max(1, budget // len(lc))
        for begin in range(0, n_right, right_step):
            _check_cancelled(cancelled)
            right = slice(begin, min(begin + right_step, n_right))
            value = _corner_block_diameter(
                lc, lo, right_centers[right], right_offsets[right])
            maximum = max(maximum, value)
            _check_cancelled(cancelled)
    return maximum


def _corner_block_bounds(centers, offsets):
    """Keep independent center and relative-corner bounds for each block."""
    return (centers.min(axis=0), centers.max(axis=0),
            offsets.min(axis=0), offsets.max(axis=0))


def _corner_block_upper(left, right):
    """Upper bounds for the *rounded* narrow-phase distances to right blocks.

    Subtraction and addition in float64 are monotone. Applying the same
    ordered arithmetic as _corner_block_diameter to the component extrema
    therefore encloses every rounded delta (including small offsets at a
    large common center). Do not bound rounded absolute world corners.
    The two hypot stages are padded upward to guard their rounding; a
    nonfinite interval or bound is uncertain, never a pruning decision.
    """
    c_lo, c_hi, o_lo, o_hi = left
    rc_lo, rc_hi, ro_lo, ro_hi = right
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        lower = (o_lo - ro_hi) + (c_lo - rc_hi)
        upper = (o_hi - ro_lo) + (c_hi - rc_lo)
        absolute = np.maximum(np.abs(lower), np.abs(upper))
        # An overflowing intermediate subtraction cannot be hidden by
        # the following addition (it remains inf or becomes nan).
        xy = np.hypot(absolute[..., 0], absolute[..., 1])
        xy = np.nextafter(np.nextafter(xy, np.inf), np.inf)
        bound = np.hypot(xy, absolute[..., 2])
        bound = np.nextafter(np.nextafter(bound, np.inf), np.inf)
    certain = (np.isfinite(lower).all(axis=-1) &
               np.isfinite(upper).all(axis=-1) & np.isfinite(bound))
    return np.where(certain, bound, np.inf)


def _corner_search_order(centers, offsets):
    """Group spatially close corners for pruning, not for distance arithmetic.

    Half-scaled, centered keys avoid avoidable overflow and loss of small
    offsets under a common translation. Key rounding/ties can only affect
    search efficiency: the paired original center and offset are retained.
    """
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        lo, hi = centers.min(axis=0), centers.max(axis=0)
        anchor = lo * 0.5 + hi * 0.5
        keys = (centers * 0.5 - anchor * 0.5) + offsets * 0.5
        # Also scale the span computation so opposing finite keys cannot
        # overflow when choosing the sort axis.
        span = keys.max(axis=0) * 0.5 - keys.min(axis=0) * 0.5
    if not np.isfinite(span).all() or not np.isfinite(keys).all():
        return np.arange(len(centers))
    axis = int(np.argmax(span))
    return np.argsort(keys[:, axis], kind="stable")


# Each internal node covers a consecutive group of spatially ordered
# corner blocks. Fanout is a search-workspace choice, not a geometry limit.
_CORNER_BOUND_FANOUT = 16


def _corner_bound_levels(bounds, cancelled):
    """Bottom-up conservative bounds for contiguous groups of fine blocks.

    Keep centers and offsets separate at EVERY level. Merging their extrema
    (rather than constructing rounded absolute world corners) preserves the
    enclosure of the existing relative-corner narrow phase, including its
    intermediate range errors. Total retained bounds are linear in the
    number of fine blocks; no block-pair matrix is constructed.
    """
    levels = [bounds]
    while len(bounds) > _CORNER_BOUND_FANOUT:
        _check_cancelled(cancelled)
        starts = np.arange(0, len(bounds), _CORNER_BOUND_FANOUT)
        parent = np.empty((len(starts), 4, 3), dtype=np.float64)
        for field in (0, 2):
            parent[:, field] = np.minimum.reduceat(bounds[:, field], starts, axis=0)
        for field in (1, 3):
            parent[:, field] = np.maximum.reduceat(bounds[:, field], starts, axis=0)
        levels.append(parent)
        bounds = parent
    _check_cancelled(cancelled)
    return levels


def _corner_hierarchical_maximum(bounds, seed, diameter, exact, cancelled):
    """Visit only block pairs whose conservative upper bound can still win.

    At the top, traverse the unordered node pairs once. A same-node pair
    expands to a triangular child tile; distinct-node pairs expand to the
    full Cartesian child tile. Since groups partition contiguous fine
    blocks, each unordered fine pair has exactly one ancestor path.
    An infinite/uncertain bound MUST descend, so a true narrow-phase
    arithmetic failure cannot be suppressed by broad-phase pruning.
    """
    levels = _corner_bound_levels(bounds, cancelled)
    fanout = _CORNER_BOUND_FANOUT

    def visit(recurse, level, a0, a1, b0, b1, diagonal):
        nonlocal diameter
        values = levels[level]
        for a in range(a0, a1):
            _check_cancelled(cancelled)
            first = a if diagonal else b0
            # At most one bounded child row, or a small top-level row.
            upper = _corner_block_upper(
                values[a], values[first:b1].transpose(1, 0, 2))
            _check_cancelled(cancelled)
            for offset in np.flatnonzero(upper >= diameter):
                # A previously visited descendant may have raised the
                # exact lower bound. Do not descend on a stale candidate.
                if upper[offset] < diameter:
                    continue
                b = first + int(offset)
                if level == 0:
                    if (a, b) != seed:
                        diameter = max(diameter, exact(a, b))
                else:
                    child_count = len(levels[level - 1])
                    recurse(recurse, level - 1,
                          a * fanout, min((a + 1) * fanout, child_count),
                          b * fanout, min((b + 1) * fanout, child_count),
                          a == b)

    top = len(levels) - 1
    count = len(levels[top])
    visit(visit, top, 0, count, 0, count, True)
    return diameter


# Large references retain only a stable integer corner permutation and
# bounded physical corner blocks, not repeated/sorted full XYZ banks.
# This is an internal workspace policy, not a limit on reference geometry.
_CORNER_STREAM_PLATES = 4096
_CORNER_BLOCK_CACHE = 4


def _reference_corner_offsets(extent, rotation):
    """The original relative midplane corners, in board/sign order."""
    uv = extent[:, None, :] * 0.5 * _MIDPLANE_SIGNS[None, :, :]
    return _finite(np.einsum("nki,nji->nkj", uv, rotation[:, :, :2]),
                   "reference midplane corner offsets")


def _reference_corner_order(ref, cancelled):
    """Two bounded passes reproduce the original stable spatial ordering.

    First determine the three global key spans and validate EVERY corner.
    Then write only the winning axis to a one-dimensional sort bank.
    A nonfinite key selects the original unsorted fallback, but does not
    bypass validation of any remaining relative corner offsets.
    """
    count = len(ref)
    signs = len(_MIDPLANE_SIGNS)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        anchor = ref.center.min(axis=0) * 0.5 + ref.center.max(axis=0) * 0.5
    low = np.full(3, np.inf, dtype=np.float64)
    high = np.full(3, -np.inf, dtype=np.float64)
    certain = True
    for start in range(0, count, _CORNER_STREAM_PLATES):
        _check_cancelled(cancelled)
        sl = slice(start, start + _CORNER_STREAM_PLATES)
        offsets = _reference_corner_offsets(ref.extent[sl], ref.rotation[sl])
        # All actual offsets are validated even if an earlier sort key
        # could not be represented.
        if not certain:
            continue
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            keys = ((ref.center[sl, None, :] * 0.5 - anchor * 0.5)
                    + offsets * 0.5).reshape(-1, 3)
            if not np.isfinite(keys).all():
                certain = False
            else:
                np.minimum(low, keys.min(axis=0), out=low)
                np.maximum(high, keys.max(axis=0), out=high)
        del keys
    del offsets
    _check_cancelled(cancelled)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        span = high * 0.5 - low * 0.5
    if not certain or not np.isfinite(span).all():
        return None
    axis = int(np.argmax(span))
    keys = np.empty(count * signs, dtype=np.float64)
    for start in range(0, count, _CORNER_STREAM_PLATES):
        _check_cancelled(cancelled)
        end = min(start + _CORNER_STREAM_PLATES, count)
        sl = slice(start, end)
        # Keep the original two-term einsum, including its float64
        # rounding, instead of evaluating an alternative corner formula.
        offsets = _reference_corner_offsets(ref.extent[sl], ref.rotation[sl])
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            keys[start * signs:end * signs] = (
                (ref.center[sl, axis, None] * 0.5 - anchor[axis] * 0.5)
                + offsets[:, :, axis] * 0.5).reshape(-1)
        del offsets
    _check_cancelled(cancelled)
    order = np.argsort(keys, kind="stable")
    _check_cancelled(cancelled)
    return order


def _reference_corner_block(ref, ids):
    """Materialize one ordered block by exact source board/sign identity.

    Multiple corners of a board may be scattered across sorted blocks.
    Compute its original four offsets together, then gather the requested
    signs. Unique board indices avoid redundant per-corner rotations.
    Neither the board's center nor its offset is ever folded into an
    absolute world coordinate.
    """
    signs = len(_MIDPLANE_SIGNS)
    boards, inverse = np.unique(ids // signs, return_inverse=True)
    offsets = _reference_corner_offsets(ref.extent[boards], ref.rotation[boards])
    return ref.center[boards[inverse]], offsets[inverse, ids % signs]


def _reference_diameter(ref: _PlateSet, chunk: int, cancelled=None) -> float:
    # Keep the parent center and the relative corner separate. Forming
    # absolute corners first can collapse a valid small rectangle when
    # its dimensions are below the spacing of its world coordinates.
    _check_cancelled(cancelled)
    count = len(ref) * len(_MIDPLANE_SIGNS)
    # Small searches retain the original vectorized direct path.
    prune = count > max(2 * chunk, 64)
    block_count = (count + chunk - 1) // chunk
    if prune and len(ref) > _CORNER_STREAM_PLATES and count > 8 * chunk:
        order = _reference_corner_order(ref, cancelled)

        @lru_cache(maxsize=_CORNER_BLOCK_CACHE)
        def get_block(index):
            _check_cancelled(cancelled)
            first, end = index * chunk, min((index + 1) * chunk, count)
            ids = (np.arange(first, end, dtype=np.intp) if order is None
                   else order[first:end])
            return _reference_corner_block(ref, ids)
    else:
        offsets = _reference_corner_offsets(ref.extent, ref.rotation).reshape(-1, 3)
        centers = np.repeat(ref.center, len(_MIDPLANE_SIGNS), axis=0)
        _check_cancelled(cancelled)
        if prune:
            order = _corner_search_order(centers, offsets)
            centers, offsets = centers[order], offsets[order]
            _check_cancelled(cancelled)

        def get_block(index):
            sl = slice(index * chunk, (index + 1) * chunk)
            return centers[sl], offsets[sl]

    def exact(a, b):
        _check_cancelled(cancelled)
        left_c, left_o = get_block(a)
        right_c, right_o = get_block(b)
        return _corner_dense_maximum(left_c, left_o, right_c, right_o, cancelled)

    diameter = 0.0
    if prune:
        # A real opposite-end block pair supplies an initial lower bound,
        # never an approximate projected/box distance used as the answer.
        seed = (0, block_count - 1)
        diameter = exact(*seed)
        bounds = np.empty((block_count, 4, 3), dtype=np.float64)
        for index in range(block_count):
            _check_cancelled(cancelled)
            bounds[index] = _corner_block_bounds(*get_block(index))
        # Small block sets use the same flat triangular upper-bound rows
        # (one level); large sets descend through conservative parent
        # groups rather than comparing every pair of fine block bounds.
        diameter = _corner_hierarchical_maximum(
            bounds, seed, diameter, exact, cancelled)
    else:
        for a in range(block_count):
            _check_cancelled(cancelled)
            for b in range(a, block_count):
                diameter = max(diameter, exact(a, b))
    _check_cancelled(cancelled)
    if not math.isfinite(diameter) or diameter <= 0:
        raise GeometryEvaluationError("reference diameter must be finite and positive")
    return diameter


def _restore_dot_tails(ordinary, left, right, *, addends=None, include_unmixed=None):
    """Recover small finite dots of stored float64 operands.

    Inputs are compact candidate arrays: one value and two equal-width
    vectors per candidate (three or six products). Keep ordinary values
    for noncompeting normal terms. Wide exponent spans and final subnormal
    rounding use a single exact dyadic reduction; genuinely out-of-range
    results retain the existing failure semantics. The returned array is privately owned
    by the caller (advanced indexing); neither operand is modified.
    Optional stored scalar addends join the same compensated sum, rather
    than first rounding the dot and then adding the shift or face.
    """
    active = (left != 0.) & (right != 0.)
    negative = np.signbit(left) ^ np.signbit(right)
    has_negative = (active & negative).any(axis=1)
    has_positive = (active & ~negative).any(axis=1)
    if addends is not None:
        has_negative |= (addends < 0.).any(axis=1)
        has_positive |= (addends > 0.).any(axis=1)
    mixed = has_negative & has_positive
    if include_unmixed is not None:
        # A supplied center residual can be the only surviving term,
        # even when the original stored high terms were all zero.
        mixed |= include_unmixed & (has_negative | has_positive)
    # Same-sign tiny products can individually round to zero even when
    # their sum is representable. Only consider this at the subnormal
    # boundary of an already selected candidate, never for normal dots.
    mixed |= ((np.abs(ordinary) < np.finfo(np.float64).tiny)
              & (has_negative | has_positive))
    mixed &= np.isfinite(ordinary)
    if not mixed.any():
        return ordinary
    indices = np.flatnonzero(mixed)
    left, right, active = left[mixed], right[mixed], active[mixed]

    # Split bounded mantissas rather than the physical values: Dekker's
    # splitter (2**27+1) and all partial products stay in float64 range.
    lm, le = np.frexp(left)
    rm, re = np.frexp(right)

    def split(x):
        temp = (2.**27 + 1.) * x
        high = temp - (temp - x)
        return high, x - high

    lh, ll = split(lm)
    rh, rl = split(rm)
    high = lm * rm
    error = ((high - lh * rh) - ll * rh) - lh * rl
    low = ll * rl - error
    powers = le.astype(np.int64) + re.astype(np.int64)
    largest = np.where(active, powers, -4096).max(axis=1)
    smallest = np.where(active, powers, 4096).min(axis=1)
    if addends is not None:
        am, ae = np.frexp(addends[mixed])
        add_active = am != 0.
        largest = np.maximum(largest, np.where(add_active, ae, -4096).max(axis=1))
        smallest = np.minimum(smallest, np.where(add_active, ae, 4096).min(axis=1))
    # A common binary unit preserves both words exactly for bounded
    # exponent spans. For wider spans, materializing each word in physical
    # units can lose subnormal products BEFORE large terms cancel. Use a
    # dyadic integer sum for those rare rows rather than discarding tails.
    wide = largest - smallest > 900
    unit = largest
    shifts = np.where(active & ~wide[:, None], powers - unit[:, None], 0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        high = np.ldexp(high, shifts)
        low = np.ldexp(low, shifts)
        if addends is not None:
            extra = np.ldexp(am, np.where(add_active & ~wide[:, None],
                                         ae - unit[:, None], 0))
    finite = np.isfinite(high).all(axis=1) & np.isfinite(low).all(axis=1)
    if addends is not None:
        finite &= np.isfinite(extra).all(axis=1)
    selected_addends = None if addends is None else addends[mixed]
    tiny = np.finfo(np.float64).tiny
    for i in np.flatnonzero(finite):
        try:
            if wide[i]:
                value = _exact_dyadic_dot(
                    left[i], right[i],
                    None if selected_addends is None else selected_addends[i])
            else:
                words = (*high[i], *low[i])
                if addends is not None:
                    words += tuple(extra[i])
                scaled = math.fsum(words)
                value = math.ldexp(scaled, int(unit[i]))
                # Scaling a rounded 53-bit sum into the subnormal range
                # can round a second time (including just at min-normal).
                # Recover the final physical result with ONE rounding.
                if scaled != 0. and abs(value) <= tiny:
                    value = _exact_dyadic_dot(
                        left[i], right[i],
                        None if selected_addends is None else selected_addends[i])
        except (OverflowError, ValueError):
            # Do not turn an uncertain or truly unrepresentable result
            # into a fabricated finite value.
            continue
        if math.isfinite(value):
            ordinary[indices[i]] = value
    return ordinary


def _relative_frame(source_rotation, rotation, *, with_tail=False):
    """Source-local to target-local row-vector coefficients, R_s^T R_t.

    Both inputs represent orthonormal frames under the geometry contract.
    Exact shared (or opposite) stored axes have dot product +1 (or -1)
    and are perpendicular to all other axes of either frame. Exploit that
    identity, including signed axis permutations, without using a tolerance,
    fitting/projecting rotations, or treating merely close axes as equal.
    In particular, a generated FP32 rotation promoted to float64 must not
    introduce spurious normal offsets when evaluated in its own frame.
    """
    relative = np.einsum("wi,bwj->bij", source_rotation, rotation)
    source_axes = source_rotation.T[None, :, None, :]
    target_axes = rotation.transpose(0, 2, 1)[:, None, :, :]
    same = (source_axes == target_axes).all(axis=-1)
    opposite = (source_axes == -target_axes).all(axis=-1)
    matches = same | opposite
    shared = matches.any(axis=1, keepdims=True) | matches.any(axis=2, keepdims=True)
    exact = same.astype(np.float64) - opposite.astype(np.float64)
    # The shared-axis identity takes precedence over stored-product
    # arithmetic: even an FP32 frame promoted to float64 is exactly
    # aligned with its own stored axes under the geometry contract.
    # For other axes, do not discard a real tiny coupling just because
    # the ordinary three-product sum cancels. Only repair the small
    # finite signed competing dots, without a geometric tolerance.
    scale = np.abs(source_rotation).max(axis=0)[None, :, None]
    candidate = (~shared & np.isfinite(relative) & (scale > 0.)
                 & (np.abs(relative) <= scale * (16. * np.finfo(np.float64).eps)))
    rows, source_axis, target_axis = np.nonzero(candidate)
    if len(rows):
        relative[rows, source_axis, target_axis] = _restore_dot_tails(
            relative[rows, source_axis, target_axis],
            source_rotation.T[source_axis], rotation[rows, :, target_axis])
    relative = np.where(shared, exact, relative)
    if not with_tail:
        return relative

    # The rounded relative coefficient is itself a dot product. Its low
    # word is needed when a local point cancels a translated center or a
    # target face. Shared/opposite axes remain exact contract identities;
    # never reintroduce the stored-frame orthogonality error on those axes.
    tail = np.zeros_like(relative)
    rows, source_axis, target_axis = np.nonzero(~shared & np.isfinite(relative))
    if len(rows):
        high = relative[rows, source_axis, target_axis]
        tail[rows, source_axis, target_axis] = _restore_dot_tails(
            tail[rows, source_axis, target_axis],
            source_rotation.T[source_axis], rotation[rows, :, target_axis],
            addends=-high[:, None], include_unmixed=high == 0.)
    return relative, tail


def _center_projection(delta, rotation, *, centers=None):
    """Project center differences, retaining near-cancelling product tails.

    The ordinary einsum remains the answer outside the cancellation band.
    A thin tilted board can have a real normal separation even if the
    three rounded products sum to zero. If original centers are available
    (the production transform), recover each center subtraction's low
    word as well. Evaluate the high and low differences in one compensated
    dot rather than rounding their projections separately.

    Work is bounded by the current target block, with subtraction tails
    constructed only for candidate axes. Using the difference expansion
    rather than six absolute-center products preserves small differences
    under common translations. No geometry tolerance or rotation fitting
    is introduced. This does not retain a two-word projected center for
    later point/face arithmetic or guarantee every subnormal/range case.
    """
    ordinary = np.einsum("bi,bij->bj", delta, rotation)
    # A rotation coefficient has magnitude at most one (up to the
    # existing rotation-input precision). This conservative band selects
    # potential cancellation, not a zero-distance or equality threshold.
    scale = np.abs(delta).max(axis=1, keepdims=True)
    candidate = (np.isfinite(ordinary) & (scale > 0.)
                 & (np.abs(ordinary) <= scale * (16. * np.finfo(np.float64).eps)))
    rows, axes = np.nonzero(candidate)
    if not len(rows):
        return ordinary
    high = delta[rows]
    coeff = rotation[rows, :, axes]
    restored = ordinary[rows, axes]
    if centers is None:
        restored = _restore_dot_tails(restored, high, coeff)
    else:
        # FastTwoSum on (source + (-target)), ordered by magnitude.
        # For a finite rounded subtraction, major and minor retain the
        # original operands; minor - (high - major) is its signed tail.
        source_center, target_centers = centers
        neg_target = -target_centers[rows]
        source_major = np.abs(source_center) >= np.abs(neg_target)
        major = np.where(source_major, source_center, neg_target)
        minor = np.where(source_major, neg_target, source_center)
        low = minor - (high - major)
        # Zero-tail rows still use the original EC-118 three-product
        # repair. Include every nonzero subtraction tail in the same
        # fsum as the original products, including tails that are the
        # sole surviving term of an otherwise exact cancellation.
        extended = (low != 0.).any(axis=1)
        if (~extended).any():
            restored[~extended] = _restore_dot_tails(
                restored[~extended], high[~extended], coeff[~extended])
        if extended.any():
            values = np.concatenate((high[extended], low[extended]), axis=1)
            coefficients = np.concatenate((coeff[extended], coeff[extended]), axis=1)
            restored[extended] = _restore_dot_tails(
                restored[extended], values, coefficients)
    ordinary[rows, axes] = restored
    return ordinary


def _center_projection_tail(source, target, delta, rotation, projected):
    """One residual word of the stored center difference and its projection.

    Keep the existing projected high word (including EC-121 recovery).
    Compute the residual of that high word, not a separately rounded
    projection of the subtraction tail. A single signed unit coefficient
    needs only the subtraction tail; other axes use the same compensated
    product reduction as the center projection. Work is per target block,
    independent of the number of sampled points.
    """
    neg_target = -target
    source_major = np.abs(source) >= np.abs(neg_target)
    major = np.where(source_major, source, neg_target)
    minor = np.where(source_major, neg_target, source)
    low = minor - (delta - major)
    coeff = rotation.transpose(0, 2, 1)
    nonzero = coeff != 0.
    unit = ((nonzero.sum(axis=-1) == 1)
            & (np.abs(coeff).max(axis=-1) == 1.))
    tail = np.zeros_like(projected)
    rows, axes = np.nonzero(unit)
    if len(rows):
        component = np.argmax(np.abs(coeff[rows, axes]), axis=1)
        tail[rows, axes] = low[rows, component] * coeff[rows, axes, component]
    # A zero center difference is exactly zero for every target axis.
    # For other non-unit axes include both difference words and subtract
    # the actual stored high projection in one compensated reduction.
    rows, axes = np.nonzero(~unit & ((delta != 0.) | (low != 0.)).any(axis=1)[:, None])
    if len(rows):
        r = coeff[rows, axes]
        tail[rows, axes] = _restore_dot_tails(
            tail[rows, axes],
            np.concatenate((delta[rows], low[rows]), axis=1),
            np.concatenate((r, r), axis=1),
            addends=-projected[rows, axes, None],
            include_unmixed=projected[rows, axes] == 0.)
    return tail


def _local_transform(source_center, source_rotation, center, rotation, *,
                     with_tails=False):
    """Source-to-target transform shared by surface and material evaluation.

    Scoring requests residual words for both the center and relative frame;
    ordinary coordinate-only callers retain the two-array rounded interface.
    """
    delta = source_center - center
    center_local = _center_projection(delta, rotation,
                                      centers=(source_center, center))
    if with_tails:
        _finite(center_local, "local center displacement")
        relative, relative_tail = _relative_frame(
            source_rotation, rotation, with_tail=True)
        center_tail = _center_projection_tail(
            source_center, center, delta, rotation, center_local)
        return center_local, relative, center_tail, relative_tail
    return center_local, _relative_frame(source_rotation, rotation)


def _apply_local_transform(local, center_local, relative):
    return _finite(np.einsum("pi,bij->pbj", local, relative) + center_local[None],
                   "local coordinates")


def _local_coordinates(source_center, local, source_rotation, center, rotation):
    """Transform original source-local samples directly to target frames.

    q = (c_source-c_target)^T R_t + local^T R_s^T R_t (row vectors).
    Do not form absolute world points or round-trip the sample through a
    world offset: both can erase very thin local dimensions. Keep actual
    center displacement separate and use the actual relative orientation.
    No geometry, distances, half-extents or membership tolerances are changed.
    """
    return _apply_local_transform(
        local, *_local_transform(source_center, source_rotation, center, rotation))


def _local_abs_interval(center_local, relative, source_half, center_tail=None,
                        relative_tail=None):
    """Conservative lower bounds on |q| and outward projection reach.

    Applies for |p_i| <= source_half_i.

    Outward-round each nonnegative product and addition, including all
    three associations of a length-three sum, then round |center|-reach
    downward. This bounds the rounded local transform as well as its
    exact counterpart. An unrepresentable interval is uncertain: callers
    must not use it to reject a target.
    """
    def add_up(a, b):
        return np.nextafter(a + b, np.inf)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        magnitude = np.abs(relative)
        if relative_tail is not None:
            # Bound both the rounded coefficient and its compensated form.
            magnitude = np.where(relative_tail != 0.,
                np.nextafter(magnitude + np.abs(relative_tail), np.inf),
                magnitude)
        products = np.nextafter(
            magnitude * source_half[None, :, None], np.inf)
        a, b, c = products[:, 0], products[:, 1], products[:, 2]
        reach = np.maximum(
            np.maximum(add_up(add_up(a, b), c), add_up(add_up(a, c), b)),
            add_up(add_up(b, c), a))
        lower = np.nextafter(np.abs(center_local) - reach, -np.inf)
        if center_tail is not None:
            # Enclose the high-only and high+tail narrow phases. The
            # rounded center residual is never grounds for a rejection.
            lower = np.where(center_tail != 0.,
                             np.nextafter(lower - np.abs(center_tail), -np.inf),
                             lower)
    certain = np.isfinite(reach).all(axis=1) & np.isfinite(lower).all(axis=1)
    return lower, reach, certain


def _local_abs_lower(center_local, relative, source_half, center_tail=None,
                     relative_tail=None):
    lower, _, certain = _local_abs_interval(
        center_local, relative, source_half, center_tail, relative_tail)
    return lower, certain


def _restore_local_residuals(local, center_local, relative, half, q, residual,
                             center_tail=None, relative_tail=None):
    """Repair signed cancellation in the actual point/box narrow phase.

    The source-local projection may lose product or sum tails *before*
    the final translation. For example, a rounded p*r equal to -center
    gives a false zero normal distance. Likewise a rounded projection
    can land exactly on a planar or material face. In the small residual
    band, evaluate the stored products, center shift and (for a face)
    signed half-size as one compensated sum. This is not a contact
    tolerance and does not change any frame or source sample.

    Work stays within the existing point/target block; use per-axis
    screening and compact, bounded groups of candidates. An exact
    shared/axis-aligned projection (at most one nonzero unit product)
    needs no extra compensation unless the center has a residual word:
    EC-117 already preserves its addition tail at a face. EC-122 includes
    that center word even for unit/zero point projections. EC-123 also
    retains each non-shared relative coefficient's residual; a translated
    point's correction must include *both* transforms or compensation
    itself can turn exact contact into a spurious gap.
    """
    if not len(local) or not len(center_local):
        return
    eps = 16. * np.finfo(np.float64).eps
    local_abs = np.abs(local)
    point_scale = local_abs.max(axis=1)
    # Exclude identically zero source components, e.g. midplane z.
    used = (local != 0.).any(axis=0)
    for axis in range(3):
        coeff = relative[:, :, axis]
        effective = coeff[:, used]
        nontrivial = ((np.count_nonzero(effective, axis=1) > 1)
                      | ((effective != 0.) & (np.abs(effective) != 1.)).any(axis=1))
        if center_tail is not None:
            nontrivial |= center_tail[:, axis] != 0.
        coeff_tail = None if relative_tail is None else relative_tail[:, :, axis]
        if coeff_tail is not None:
            tail_targets = (coeff_tail[:, used] != 0.).any(axis=1)
            if tail_targets.any():
                nontrivial |= tail_targets
            else:
                coeff_tail = None
        targets = np.flatnonzero(nontrivial)
        if not len(targets):
            continue
        face_axis = axis < half.shape[1]
        dest = residual[..., axis] if face_axis else q[..., axis]
        offset = center_local[targets, axis]
        coeff_scale = np.abs(coeff[targets]).max(axis=1)
        # A cheap separable upper bound, then a tighter test using the
        # actual three products only for compact candidates. Neither
        # bound depends on other points in the current chunk.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scale = point_scale[:, None] * coeff_scale[None, :]
            np.maximum(scale, np.abs(offset)[None, :], out=scale)
            if face_axis:
                np.maximum(scale, half[targets, axis][None, :], out=scale)
            scale *= eps
            if center_tail is not None:
                # A center dot outside the original near-zero band can
                # still have a residual larger than eps * its high word.
                # Screen by that actual word as well, never by a contact
                # tolerance. Any sign-changing correction must be read.
                scale += np.abs(center_tail[targets, axis])[None, :]
            if coeff_tail is not None:
                # A coefficient's high word can be zero or very small.
                # Include a separable upper bound on the residual products
                # before compacting candidates, not just eps * |high|.
                tail_scale = np.abs(coeff_tail[targets]).max(axis=1)
                scale += point_scale[:, None] * (3. * tail_scale[None, :])
        rows, cols = np.nonzero(np.abs(dest[:, targets]) <= scale)
        del scale
        for first in range(0, len(rows), 4096):
            sl = slice(first, first + 4096)
            point, target = rows[sl], targets[cols[sl]]
            left, right = local[point], coeff[target]
            shift = center_local[target, axis]
            ordinary = dest[point, target]
            tail = (center_tail[target, axis] if center_tail is not None
                    else np.zeros_like(shift))
            active = (left != 0.) & (right != 0.)
            complex_dot = (active.sum(axis=1) > 1) | (
                active & (np.abs(right) != 1.)).any(axis=1)
            complex_dot |= tail != 0.
            low_right = None if coeff_tail is None else coeff_tail[target]
            relative_active = (np.zeros(len(point), dtype=bool) if low_right is None
                               else ((left != 0.) & (low_right != 0.)).any(axis=1))
            complex_dot |= relative_active
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                magnitude = np.maximum((np.abs(left) * np.abs(right)).max(axis=1),
                                       np.maximum(np.abs(shift), np.abs(tail)))
                if face_axis:
                    magnitude = np.maximum(magnitude, half[target, axis])
                band = magnitude * eps + np.abs(tail)
                if low_right is not None:
                    band += (np.abs(left) * np.abs(low_right)).sum(axis=1)
                keep = (complex_dot & np.isfinite(magnitude)
                        & (np.abs(ordinary) <= band))
            if not keep.any():
                continue
            point, target = point[keep], target[keep]
            left, right, shift, tail = left[keep], right[keep], shift[keep], tail[keep]
            ordinary = ordinary[keep]
            relative_active = relative_active[keep]
            if relative_active.any():
                # Recover the products of the actual point with each
                # relative high/low word in the SAME compensated sum as
                # the center and face. Rounding a separate dot correction
                # would lose the very cancellation we are restoring.
                left = np.concatenate((left, left), axis=1)
                right = np.concatenate((right, low_right[keep]), axis=1)
            include_unmixed = (tail != 0.) | relative_active
            if not face_axis:
                dest[point, target] = _restore_dot_tails(
                    ordinary, left, right, addends=np.column_stack((shift, tail)),
                    include_unmixed=include_unmixed)
                continue

            # |q| - half = max(q - half, -q - half). Normally the
            # original coordinate chooses the correct side. If the
            # corrected signed coordinate crossed zero, recompute the
            # other face directly, never by subtracting two rounded
            # residuals (which could erase its small positive gap).
            face = half[target, axis]
            side = np.where(q[point, target, axis] < 0., -1., 1.)
            signed_right = right * side[:, None]
            signed_shift = shift * side
            signed_tail = tail * side
            restored = _restore_dot_tails(
                ordinary.copy(), left, signed_right,
                addends=np.column_stack((signed_shift, signed_tail, -face)),
                include_unmixed=include_unmixed)
            crossed = restored < -face
            if crossed.any():
                other = _restore_dot_tails(
                    ordinary[crossed].copy(), left[crossed], -signed_right[crossed],
                    addends=np.column_stack((-signed_shift[crossed],
                                             -signed_tail[crossed], -face[crossed])),
                    include_unmixed=include_unmixed[crossed])
                restored[crossed] = np.maximum(restored[crossed], other)
            dest[point, target] = restored


def _local_box_residual(local, center_local, relative, half, center_tail=None,
                        relative_tail=None):
    """Local signed box residuals, preserving the final addition's boundary tail.

    A target face is inclusive, but a rounded coordinate equal to a face
    does not establish contact. For example, 1 + 2**-58 rounds to 1:
    the actual residual to the positive unit face is still 2**-58.

    Keep the two original float64 transform terms until the boundary
    comparison. Only coordinates rounded exactly onto a box face need
    the addition's low word to distinguish inside, contact and outside.
    FastTwoSum with magnitude-ordered operands recovers that word without
    forming an absolute world point or changing the transform coefficients.
    EC-120 additionally repairs near cancellation in the combined
    projection/translation/face expression, including the normal axis.
    Outside these small candidate bands the ordinary arithmetic remains.
    """
    projection = np.einsum("pi,bij->pbj", local, relative)
    q = _finite(projection + center_local[None], "local coordinates")
    # For a midplane, only the two planar axes have box faces. Leave the
    # signed normal coordinate untouched. Material membership uses all three.
    box = q[..., :half.shape[-1]]
    residual = np.abs(box) - half[None, :, :]
    boundary = residual == 0.
    if boundary.any():
        point, target, axis = np.nonzero(boundary)
        high = box[point, target, axis]
        left = projection[point, target, axis]
        right = center_local[target, axis]
        left_major = np.abs(left) >= np.abs(right)
        major = np.where(left_major, left, right)
        minor = np.where(left_major, right, left)
        low = minor - (high - major)
        # At a negative face abs(q) reverses the signed low word.
        # At a zero face a finite sum rounded to zero is exact in IEEE
        # float64 with gradual underflow; the recovered low word is zero.
        residual[point, target, axis] = np.where(high < 0., -low, low)
    _restore_local_residuals(local, center_local, relative, half, q, residual,
                             center_tail, relative_tail)
    box[...] = residual
    return q


def _surface_distances(local, center_local, relative, half, center_tail=None,
                       relative_tail=None):
    """Finite-rectangle narrow phase, including rounded face contacts."""
    q = _local_box_residual(local, center_local, relative, half, center_tail,
                            relative_tail)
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


def _surface_source_lower(center_local, relative, half, source_half,
                          center_tail=None, relative_tail=None):
    """Original seed bound and stronger certified whole-source rejection bound.

    The old maximum-axis bound still selects the first real seed, including
    across target blocks. Strengthening only rejection keeps that seed and
    the order of surviving blocks unchanged. Reuse the symmetric source
    interval (including high/low transform words); no point samples need
    to be generated to screen a target.

    A stronger bound may skip a rectangle the old search would have read.
    Certify that its projection, translated coordinates and distance have
    finite upper bounds first. This certification is per target, and only
    needed for genuinely improved bounds. Uncertain ranges retain the old
    bound, not a new rejection or a newly forced narrow phase.
    """
    local_lower, reach, certain = _local_abs_interval(
        center_local, relative, source_half, center_tail, relative_tail)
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
        if center_tail is not None:
            tail = np.abs(center_tail[improved])
            upper = np.where(tail != 0., np.nextafter(upper + tail, np.inf),
                             upper)
        # Bound even the unclamped local coordinate norm, as in the
        # point-tile screen. A finite residual alone is insufficient to
        # certify the preceding projection/translation arithmetic.
        norm_upper = np.nextafter(_norm3(upper), np.inf)
        safe = np.isfinite(upper).all(axis=1) & np.isfinite(norm_upper)
        lower = seed_lower.copy()
        ids = improved[safe]
        lower[ids] = projected[ids]
    return seed_lower, lower


def _surface_tile_lower(local, center_local, relative, half, center_tail=None,
                        relative_tail=None):
    """Conservative bounds for a source-local *midplane* point tile.

    The caller supplies z=0. Bound the two actual products and their
    sum outward, then add the unchanged center displacement outward.
    This encloses both the rounded narrow phase and the final addition's
    exact boundary residual, including a fused product and sum. Do not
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
        if relative_tail is not None:
            # Enclose the high-only and high+low point products. Bound
            # each correction independently so its sign cannot make a
            # pruning bound exclude a genuinely nearer rectangle.
            tail = relative_tail[:, :2, :]
            ta = lo[None, :, None] * tail
            tb = hi[None, :, None] * tail
            low = np.where(tail != 0., np.nextafter(
                low + np.minimum(np.nextafter(np.minimum(ta, tb), -np.inf), 0.),
                -np.inf), low)
            high = np.where(tail != 0., np.nextafter(
                high + np.maximum(np.nextafter(np.maximum(ta, tb), np.inf), 0.),
                np.inf), high)
        lower = np.nextafter(low[:, 0] + low[:, 1], -np.inf)
        upper = np.nextafter(high[:, 0] + high[:, 1], np.inf)
        lower = np.nextafter(lower + center_local, -np.inf)
        upper = np.nextafter(upper + center_local, np.inf)
        if center_tail is not None:
            lower = np.where(center_tail < 0.,
                             np.nextafter(lower + center_tail, -np.inf), lower)
            upper = np.where(center_tail > 0.,
                             np.nextafter(upper + center_tail, np.inf), upper)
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
    """Keep target order and aligned high/low coefficients."""
    return tuple(None if a is None else a[index] for a in bank)


def _surface_dense_minimum(points, bank, cancelled):
    """Reduce every reached exact point/rectangle pair in bounded slabs.

    The original narrow phase (including both stored compensation words)
    determines each distance. Splitting is solely a workspace policy:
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
    both compensation words, until a further strict rejection occurs.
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
    including both compensation words, and release each compact bank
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


def _surface_block_minimum(local, nearest, center_local, relative, half, cancelled,
                           center_tail=None, relative_tail=None):
    """Update exact minima for one already screened target block.

    For broad source surfaces and many small target rectangles, use
    bounded spatially coherent query tiles. Certified parent rejections
    are inherited, and each remaining leaf reads a real target to tighten
    its point-wise upper bounds before evaluating every possible improver.
    Only search work changes, never sample order or distance math.
    """
    bank = (center_local, relative, half, center_tail, relative_tail)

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
            center_local, relative, half, center_tail, relative_tail = block
            if target_count == 1:
                # No competing rectangle: no bounding arithmetic needed.
                seed_lower = lower = np.zeros(1, dtype=np.float64)
            else:
                seed_lower, lower = _surface_source_lower(
                    center_local, relative, half, source_half,
                    center_tail, relative_tail)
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
                self.blocks.append((center_local, relative, half, bound_slice,
                                    center_tail, relative_tail))
            # Nonwinning physical blocks do not survive to the next slice
            # through loop-local aliases.
            del block, center_local, relative, half, center_tail, relative_tail
        if self.seed is None:
            raise GeometryEvaluationError("target midplanes must be nonempty")

    def _transform_block(self, index):
        first = index * self._plate_chunk
        sl = slice(first, first + self._plate_chunk)
        center_local, relative, center_tail, relative_tail = _local_transform(
            self._source_center, self._source_rotation,
            self._target.center[sl], self._target.rotation[sl], with_tails=True)
        _finite(center_local, "local center displacement")
        _finite(relative, "relative rotation")
        half = self._target.extent[sl] * 0.5
        return center_local, relative, half, center_tail, relative_tail

    def _get_block(self, index):
        if not self._streamed:
            c, r, h, _, ct, rt = self.blocks[index]
            return c, r, h, ct, rt
        block = self._cache.get(index)
        if block is None:
            _check_cancelled(self.cancelled)
            # Reproduce the original full slice and all compensation tails
            # before compacting the actual surviving candidate indices.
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
            center_local, relative, half, center_tail, relative_tail = self._get_block(i)
            if not keep.all():
                center_local, relative, half, center_tail, relative_tail = (
                    center_local[keep], relative[keep], half[keep],
                    center_tail[keep], relative_tail[keep])
            if active.all():
                nearest = _surface_block_minimum(
                    local, nearest, center_local, relative, half, self.cancelled,
                    center_tail, relative_tail)
            else:
                nearest[active] = _surface_block_minimum(
                    local[active], nearest[active], center_local, relative, half,
                    self.cancelled, center_tail, relative_tail)
            del center_local, relative, half, center_tail, relative_tail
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
    center_local, relative, center_tail, relative_tail = _local_transform(
        source_center, source_rotation, center, rotation, with_tails=True)
    _finite(center_local, "local center displacement")
    _finite(relative, "relative rotation")
    lower, certain = _local_abs_lower(
        center_local, relative, source_half, center_tail, relative_tail)
    separated = certain & (lower > half).any(axis=1)
    keep = ~separated
    if keep.all():
        return center_local, relative, half, center_tail, relative_tail
    return (center_local[keep], relative[keep], half[keep],
            center_tail[keep], relative_tail[keep])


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


def _material_tile_candidates(points, center_local, relative, half,
                              center_tail, relative_tail):
    """Return (possible target mask, complete coverage, all rows certified).

    Work in the *actual* three-dimensional target frames. Outward bounds
    enclose both the ordinary projection and its compensated coefficients
    and translation. All three associations of the length-three sum are
    included; a potentially nonfinite intermediate is never screened out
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
        if relative_tail is not None:
            a = lo[None, :, None] * relative_tail
            b = hi[None, :, None] * relative_tail
            low = np.where(relative_tail != 0., np.nextafter(
                low + np.minimum(np.nextafter(np.minimum(a, b), -np.inf), 0.),
                -np.inf), low)
            high = np.where(relative_tail != 0., np.nextafter(
                high + np.maximum(np.nextafter(np.maximum(a, b), np.inf), 0.),
                np.inf), high)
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
        if center_tail is not None:
            # A NaN residual word compares false against both signs. Without
            # this explicit check it could be silently omitted from the
            # outward interval and let a false separation/coverage certificate
            # bypass the exact narrow phase.
            certain &= np.isfinite(center_tail).all(axis=1)
            lower = np.where(center_tail < 0.,
                             np.nextafter(lower + center_tail, -np.inf), lower)
            upper = np.where(center_tail > 0.,
                             np.nextafter(upper + center_tail, np.inf), upper)
        certain &= np.isfinite(lower).all(axis=1) & np.isfinite(upper).all(axis=1)
        # Contact is inclusive. In particular, never prune a box whose
        # boundary merely coincides with an outward interval endpoint.
        separated = ((lower > half) | (upper < -half)).any(axis=1)
        # The same outward intervals enclose the ordinary and compensated
        # coordinates. Strict interior proves both signed face residuals
        # nonpositive. All rows must be range-certified: the old dense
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
    preserve all five aligned transform arrays, and only OR exact hit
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
    center, relative, half, center_tail, relative_tail = block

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
    # Zero tails need not enter interval arithmetic. Still pass the
    # original stored arrays to the exact narrow phase. The two flags
    # are valid for all descendants (which only take subsets).
    has_center_tail = bool(np.any(center_tail))
    has_relative_tail = bool(np.any(relative_tail))

    def screen(points, candidates):
        c, r, h, ct, rt = candidates
        keep, covered, all_certain = _material_tile_candidates(
            points, c, r, h, ct if has_center_tail else None,
            rt if has_relative_tail else None)
        _check_cancelled(cancelled)
        if covered:
            # Do not compact an unused bank for an already solved subtree.
            return None, True, all_certain
        if not keep.any():
            return None, False, all_certain
        if keep.all():
            return candidates, False, all_certain
        # The original high/low words and target order are preserved.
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
        # Keep the original point order and all five aligned coefficient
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
        # the original narrow phase, with the five aligned stored arrays.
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
    their exact (first, end) key, without retaining five empty arrays.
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
