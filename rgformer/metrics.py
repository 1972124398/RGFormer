"""Shared CPU float64 geometry evaluation (DESIGN §7.1–7.3).

The only inputs to scoring are normalized plate parameters and evaluation
rules. No scan, training thickness scale, supplied correspondence, or geometry repair.
Midplane integrals use canonical D4-unique source/target banks, coplanar
first-cover ownership on each side and one distance per owned sample for three
tolerance bands. Material integrals use canonical full solid keys, original
full dimensions, and one PCG64 stream per object in prediction-first order.
Raw-row D4 legal matching is a separate decomposition diagnostic, not an
integral or training correspondence. Bounded temporary pair blocks do not alter
the mathematical rule.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .config import load_json_evaluation_config
from .data import derive_seed, read_geometry_json, _read_evaluation_prediction
from .export import reserve_evaluation_directory, write_json_result, write_plate_ply
from .runtime_errors import classify_execution_error
from .geometry import (PLATE_FIELDS, MIDPLANE_CORNER_SIGNS, D4_AXIS_CHOICES,
                       Plate, full_dimensions, half_dimensions, midplane_corner_offsets,
                       read_plate_parameter_arrays, snapshot_parameter_arrays, d4_frame)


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

# Identify the surface mathematics independently of model architecture and
# the complete formal-best protocol. Historical tags remain loadable as
# metadata, but cannot be compared with scores under the current algorithm.
SURFACE_PROTOCOL = "midplane-d4-first-cover-v2"
KNOWN_SURFACE_PROTOCOLS = ("midplane-d4-unique-v1", SURFACE_PROTOCOL)
SURFACE_BANDS = ("strict", "main", "wide")
# Material preparation changes independently of the unchanged midplane score.
MATERIAL_PROTOCOL = "solid-d4-local-volume-v1"
PLATE_MATCH_PROTOCOL = "raw-d4-max-cardinality-v1"
DUPLICATE_PROTOCOL = "raw-d4-greedy-solid-v1"
REFERENCE_COVERAGE_PROTOCOL = "raw-reference-midpoint-main-v1"
GEOMETRY_PAIR_PROTOCOL = "geometry-pair-v1"


def geometry_protocols(rules: Mapping) -> dict:
    """Current scoring identities, independent of the checkpoint's historical tags."""
    identities = {
        "surface_protocol": SURFACE_PROTOCOL,
        "plate_match_protocol": PLATE_MATCH_PROTOCOL,
        "duplicate_protocol": DUPLICATE_PROTOCOL,
        "reference_coverage_protocol": REFERENCE_COVERAGE_PROTOCOL,
    }
    if rules["volume_iou"]:
        identities["material_protocol"] = MATERIAL_PROTOCOL
    return identities


REFERENCE_SIZE_GROUPS = ("small", "large")
PLATE_MATCH_ERRORS = (
    "center_error", "normalized_center_error", "mean_corner_error",
    "max_axis_angle_deg", "length_error", "relative_length_error",
    "width_error", "relative_width_error", "thickness_error",
    "relative_thickness_error",
)
PLATE_MATCH_MEAN_ERRORS = tuple(
    f"mean_{name.removeprefix('mean_')}" for name in PLATE_MATCH_ERRORS)
_MATCH_AXIS_LIMIT_DEG = 5.0


@dataclass(frozen=True)
class _PlateSet:
    """CPU evaluation view of the existing four-field Plate contract."""
    center: np.ndarray
    rotation: np.ndarray
    extent: np.ndarray
    thickness: np.ndarray
    # Canonical banks retain representative original-row identities. Raw
    # parameter banks have implicit row identities 0..N-1.
    original_rows: np.ndarray | None = None

    @classmethod
    def read(cls, parameters: Mapping, *, reference: bool = False):
        try:
            arrays = read_plate_parameter_arrays(parameters)
        except ValueError as exc:
            raise GeometryEvaluationError(str(exc)) from exc
        if reference and len(arrays[0]) == 0:
            raise GeometryEvaluationError("reference plates must be nonempty")
        return cls(*arrays)

    def __len__(self):
        return len(self.center)


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        # Fixed evaluation retains the actual EOS and any completed rows.
        # Cancellation is not a recoverable geometry error or a timeout.
        raise KeyboardInterrupt("geometry evaluation cancelled")


_CANONICAL_PLATE_BLOCK = 4096


def _canonical_plate_keys(part: _PlateSet, *, entity: bool, cancelled=None):
    """One exact key per input row, in its original order.

    (center, full L/W, column-major R[, full h]). The same eight
    right-handed signed axis choices serve both measures. No fitting,
    tolerance, or modification of the original parameter bank.
    """
    _check_cancelled(cancelled)
    count = len(part)
    keys = np.empty((count, 15 if entity else 14), dtype=np.float64)
    for start in range(0, count, _CANONICAL_PLATE_BLOCK):
        _check_cancelled(cancelled)
        sl = slice(start, start + _CANONICAL_PLATE_BLOCK)
        block = keys[sl]
        block[:, :3] = part.center[sl]
        if entity:
            block[:, 14:] = part.thickness[sl]
        best = block[:, 3:14]
        for option in range(len(D4_AXIS_CHOICES)):
            extent, rotation = d4_frame(part.extent[sl], part.rotation[sl], option)
            candidate = np.concatenate(
                (extent, rotation.transpose(0, 2, 1).reshape(len(block), 9)),
                axis=1)
            if option == 0:
                best[:] = candidate
                continue
            undecided = np.ones(len(block), dtype=bool)
            better = np.zeros(len(block), dtype=bool)
            for column in range(candidate.shape[1]):
                better |= undecided & (candidate[:, column] < best[:, column])
                undecided &= candidate[:, column] == best[:, column]
                if not undecided.any():
                    break
            best[better] = candidate[better]
        # Both signed zeros denote the same stored numeric geometry.
        block[block == 0.] = 0.
    _check_cancelled(cancelled)
    return keys


def _canonical_unique_plates(part: _PlateSet, *, entity: bool,
                             cancelled=None, return_inverse=False, ordered=None):
    """Sorted exact representatives; optionally map each input row to its bank row.

    The material integral can consume the same full entity keys/order as
    raw-row matching and duplicate diagnosis. Midplanes retain their own
    thickness-blind keys and stable original-row representatives.
    """
    if ordered is None:
        keys = _canonical_plate_keys(part, entity=entity, cancelled=cancelled)
        order = np.lexsort(keys.T[::-1])
    else:
        keys, order = ordered
    _check_cancelled(cancelled)
    count = len(keys)
    if not count:
        return (part, np.empty(0, dtype=np.intp)) if return_inverse else part
    keep = np.ones(count, dtype=bool)
    for start in range(1, count, _CANONICAL_PLATE_BLOCK):
        _check_cancelled(cancelled)
        end = min(start + _CANONICAL_PLATE_BLOCK, count)
        keep[start:end] = np.any(
            keys[order[start:end]] != keys[order[start-1:end-1]], axis=1)
    ids = order[keep]
    canonical = keys[ids]
    original_rows = ids if part.original_rows is None else part.original_rows[ids]
    _check_cancelled(cancelled)
    bank = _PlateSet(
        np.ascontiguousarray(canonical[:, :3]),
        np.ascontiguousarray(canonical[:, 5:14].reshape(-1, 3, 3)
                             .transpose(0, 2, 1)),
        np.ascontiguousarray(canonical[:, 3:5]),
        np.ascontiguousarray(canonical[:, 14:15]) if entity else part.thickness[ids],
        original_rows)
    if not return_inverse:
        return bank
    # The same exact equality and order define the representative and every
    # raw member. No approximate lookup, second canonicalization or lost rows.
    inverse = np.empty(count, dtype=np.intp)
    inverse[order] = np.cumsum(keep, dtype=np.intp) - 1
    _check_cancelled(cancelled)
    return bank, inverse


def _canonical_midplanes(part: _PlateSet, cancelled=None, *, return_inverse=False):
    """Thickness is not part of a midplane identity or its integral."""
    return _canonical_unique_plates(part, entity=False, cancelled=cancelled,
                                    return_inverse=return_inverse)


def _canonical_entities(part: _PlateSet, cancelled=None, *, ordered=None) -> _PlateSet:
    """Full solid identity, including actual positive thickness.

    In contrast to midplanes, different thicknesses at an identical
    center/frame/extent remain different material sources. Only exactly
    equal full keys are collapsed; cross-side identity is never collapsed.
    """
    return _canonical_unique_plates(part, entity=True, cancelled=cancelled,
                                    ordered=ordered)


def _ordered_entity_keys(part: _PlateSet, cancelled=None):
    """Stable full-key order; retain all original rows for raw diagnostics."""
    keys = _canonical_plate_keys(part, entity=True, cancelled=cancelled)
    order = np.lexsort(keys.T[::-1])
    _check_cancelled(cancelled)
    return keys, order


def _unit_axes(rotation):
    """Normalize each stored axis for direction angles, never repair geometry."""
    norm = np.hypot.reduce(rotation, axis=-2, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm <= 0.):
        raise GeometryEvaluationError("plate direction axis must have finite positive norm")
    return rotation / norm


def _aligned_pair_geometry(pred, ref, pi, ri, center_delta, option):
    """Paired rows in raw geometry; D4 acts on the prediction, not reference.

    Return the actual aligned full extent, corner difference vectors,
    corner distances, and largest of the three unsigned direction angles.
    All arrays are one bounded set of *corresponding* pairs; no D4 bank.
    Center differences are formed independently of relative corner offsets.
    The vectors will also serve the distinct near-duplicate normal test.
    """
    extent, pr = d4_frame(pred.extent[pi], pred.rotation[pi], option)
    rr = ref.rotation[ri]
    # Subtract corresponding half-axis vectors before summing the two
    # signed contributions. This avoids both absolute-world cancellation
    # and losing a thin dimension against an identical long dimension.
    offsets = (half_dimensions(extent)[:, None, :] * pr[:, :, :2]
               - half_dimensions(ref.extent[ri])[:, None, :] * rr[:, :, :2])
    corners = center_delta[:, None, :] + (
        offsets[:, None, :, :] * np.asarray(MIDPLANE_CORNER_SIGNS)[None, :, None, :]
    ).sum(axis=-1)
    distances = np.hypot.reduce(corners, axis=-1)
    pu = _unit_axes(pr).transpose(0, 2, 1)
    ru = _unit_axes(rr).transpose(0, 2, 1)
    cross = np.hypot.reduce(np.cross(pu, ru), axis=-1)
    dot = (pu * ru).sum(axis=-1)
    angle = np.degrees(np.arctan2(cross, dot)).max(axis=-1)
    if not np.isfinite(distances).all() or not np.isfinite(angle).all():
        raise GeometryEvaluationError("non-finite plate correspondence geometry")
    return extent, corners, distances, angle


def _best_plate_alignment(pred, ref, pi, ri, center_delta, delta, cancelled=None):
    """Minimax cost over legal D4 choices; exact ties keep the first choice."""
    hp, hr = pred.thickness[pi, 0], ref.thickness[ri, 0]
    thickness_cost = np.abs(hp - hr) / np.maximum(hp, hr)
    cost = np.full(len(pi), np.inf, dtype=np.float64)
    choice = np.full(len(pi), -1, dtype=np.int8)
    for option in range(len(D4_AXIS_CHOICES)):
        _check_cancelled(cancelled)
        _, _, distances, angle = _aligned_pair_geometry(
            pred, ref, pi, ri, center_delta, option)
        e = distances.max(axis=-1)
        legal = (e <= delta) & (angle <= _MATCH_AXIS_LIMIT_DEG)
        # Divide only legal edges: large illegal distances need not form
        # potentially overflowing dimensionless costs.
        idx = np.flatnonzero(legal)
        candidate = np.maximum.reduce((e[idx] / delta[idx],
                                      angle[idx] / _MATCH_AXIS_LIMIT_DEG,
                                      thickness_cost[idx]))
        improve = candidate < cost[idx]
        selected = idx[improve]
        cost[selected] = candidate[improve]
        choice[selected] = option
    return cost, choice


def _match_plate_pairs(pred, ref, epsilon, chunks, cancelled=None, *, orders=None):
    """Maximal legal cardinality then minimal total legal cost.

    Work on original rows in canonical-key order, never on unique integral
    representatives. The smaller side supplies the rows. One host FP64
    assignment matrix (including its dummy columns) is filled in bounded
    tiles; only chosen edges are recomputed for the final D4 correspondence.
    """
    if orders is None:
        # Standalone raw matching needs only the original-row permutations.
        po = _ordered_entity_keys(pred, cancelled)[1]
        ro = _ordered_entity_keys(ref, cancelled)[1]
    else:
        po, ro = orders
    pred_rows = len(po) <= len(ro)
    rows, cols = (po, ro) if pred_rows else (ro, po)
    s, n = len(rows), len(cols)
    penalty = s + 1.
    matrix = np.empty((s, n + s), dtype=np.float64)
    # Cap the pair tile independently of user-supplied resource block length.
    block = min(chunks.plates, 256)
    for a in range(0, s, block):
        _check_cancelled(cancelled)
        row = rows[a:a+block]
        matrix[a:a+len(row), n:] = penalty
        for b in range(0, n, block):
            _check_cancelled(cancelled)
            col = cols[b:b+block]
            pi, ri = ((row[:, None], col[None, :]) if pred_rows else
                      (col[None, :], row[:, None]))
            center_delta = pred.center[pi] - ref.center[ri]
            delta = np.minimum(epsilon, .1 * np.minimum(
                pred.extent[pi].min(axis=-1), ref.extent[ri].min(axis=-1)))
            if np.any(delta <= 0.):
                raise GeometryEvaluationError("plate matching tolerance is not representable")
            # Each center difference is the midpoint of two opposite corner
            # differences. If a component alone exceeds delta, at least one
            # corresponding corner must exceed it. Inclusive boundaries stay.
            possible = np.all(np.abs(center_delta) <= delta[..., None], axis=-1)
            tile = matrix[a:a+len(row), b:b+len(col)]
            tile.fill(2. * penalty)
            ii, jj = np.nonzero(possible)
            if len(ii):
                p, r = (row[ii], col[jj]) if pred_rows else (col[jj], row[ii])
                cost, option = _best_plate_alignment(
                    pred, ref, p, r, center_delta[ii, jj], delta[ii, jj], cancelled)
                legal = option >= 0
                tile[ii[legal], jj[legal]] = cost[legal]
    _check_cancelled(cancelled)
    row_idx, col_idx = linear_sum_assignment(matrix)
    _check_cancelled(cancelled)
    legal = col_idx < n
    row_idx, col_idx = row_idx[legal], col_idx[legal]
    if np.any(matrix[row_idx, col_idx] > 1.):
        raise GeometryEvaluationError("assignment selected an illegal plate edge")
    p, r = ((po[row_idx], ro[col_idx]) if pred_rows else
            (po[col_idx], ro[row_idx]))
    # The dense solver working set is no longer needed for diagnostics.
    del matrix
    return p, r


def _plate_match_record(pred_count, ref_count, pairs):
    """Per-object rates over all original rows, errors over actual pairs."""
    m = len(pairs)
    matched_predictions = {pair["prediction_index"] for pair in pairs}
    matched_references = {pair["reference_index"] for pair in pairs}
    record = dict(
        matched_count=m, unmatched_prediction_count=pred_count-m,
        unmatched_reference_count=ref_count-m,
        precision=m/pred_count if pred_count else 0.,
        recall=m/ref_count, f1=2*m/(pred_count+ref_count),
        pairs=pairs,
        unmatched_prediction_indices=[i for i in range(pred_count)
                                      if i not in matched_predictions],
        unmatched_reference_indices=[i for i in range(ref_count)
                                     if i not in matched_references],
    )
    for name, mean_key in zip(PLATE_MATCH_ERRORS, PLATE_MATCH_MEAN_ERRORS, strict=True):
        # Scale by the actual denominator first to avoid an otherwise
        # unnecessary overflowing sum of large finite nonnegative errors.
        if not m:
            record[mean_key] = None
            continue
        # The scale-first path prevents overflow, but dividing a subnormal
        # error before summing can erase every positive matched error.
        # In that rare case sum the small terms in their original units.
        peak = max(pair[name] for pair in pairs)
        if 0. < peak and peak / m < np.finfo(np.float64).tiny:
            mean = math.fsum(pair[name] for pair in pairs) / m
        else:
            mean = math.fsum(pair[name] / m for pair in pairs)
        if peak > 0. and mean == 0.:
            raise GeometryEvaluationError("positive mean matched plate error is not representable")
        record[mean_key] = mean
    return record


def _plate_match(pred, ref, diameter, epsilon, chunks, cancelled=None, *, orders=None):
    """Raw one-to-one D4 diagnosis, independent of both union integrals."""
    if not len(pred):
        return _plate_match_record(0, len(ref), [])
    p, r = _match_plate_pairs(pred, ref, epsilon, chunks, cancelled, orders=orders)
    pairs = []
    # Recompute only selected edges, in original prediction-row order for
    # easy lookup. Reuse precisely the same D4 chooser and aligned geometry.
    order = np.argsort(p, kind="stable")
    for a in range(0, len(order), min(chunks.plates, _CANONICAL_PLATE_BLOCK)):
        _check_cancelled(cancelled)
        idx = order[a:a+min(chunks.plates, _CANONICAL_PLATE_BLOCK)]
        pi, ri = p[idx], r[idx]
        cd = pred.center[pi] - ref.center[ri]
        delta = np.minimum(epsilon, .1 * np.minimum(
            pred.extent[pi].min(axis=-1), ref.extent[ri].min(axis=-1)))
        cost, choices = _best_plate_alignment(pred, ref, pi, ri, cd, delta, cancelled)
        if np.any(choices < 0):
            raise GeometryEvaluationError("selected plate edge lost its legal alignment")
        center_error = np.hypot.reduce(cd, axis=-1)
        hp, hr = pred.thickness[pi, 0], ref.thickness[ri, 0]
        thickness_error = np.abs(hp-hr)
        records = [None] * len(pi)
        for option in range(len(D4_AXIS_CHOICES)):
            selected = np.flatnonzero(choices == option)
            if not len(selected):
                continue
            i, j = pi[selected], ri[selected]
            extent, _, distances, angle = _aligned_pair_geometry(
                pred, ref, i, j, cd[selected], option)
            size_error = np.abs(extent - ref.extent[j])
            rel_size_error = size_error / ref.extent[j]
            errors = np.column_stack((
                center_error[selected], center_error[selected]/diameter,
                distances.mean(axis=-1), angle,
                size_error[:, 0], rel_size_error[:, 0],
                size_error[:, 1], rel_size_error[:, 1],
                thickness_error[selected], thickness_error[selected]/hr[selected],
            ))
            if not np.isfinite(errors).all():
                raise GeometryEvaluationError("non-finite matched plate error")
            for k, at in enumerate(selected):
                records[at] = dict(
                    prediction_index=int(pi[at]), reference_index=int(ri[at]),
                    d4_index=option, cost=float(cost[at]),
                    match_tolerance=float(delta[at]),
                    max_corner_error=float(distances[k].max()),
                    **dict(zip(PLATE_MATCH_ERRORS, map(float, errors[k]), strict=True)))
        pairs.extend(records)
    _check_cancelled(cancelled)
    return _plate_match_record(len(pred), len(ref), pairs)


def _near_duplicate(part, current, representatives, epsilon, cancelled=None):
    """Same D4 must satisfy all three geometric guards.

    The candidate list is in accepted-representative order. Relative corner
    vectors come from the shared matching geometry, never world vertices.
    The normal guard uses both actual stored unit normals (sign irrelevant).
    """
    cd = part.center[current] - part.center[representatives]
    h = part.thickness[current, 0]
    hr = part.thickness[representatives, 0]
    short = np.minimum(part.extent[current].min(),
                       part.extent[representatives].min(axis=-1))
    delta = np.minimum(epsilon / 10., .01 * short)
    possible = (np.all(np.abs(cd) <= delta[:, None], axis=-1)
                & (np.abs(h-hr) / np.maximum(h, hr) <= .01))
    candidates = np.flatnonzero(possible)
    if not len(candidates):
        return None
    # Preserve accepted-order priority across D4 options. An earlier
    # representative that matches a later option must beat a later one
    # that matches the first option.
    hits = np.zeros(len(candidates), dtype=bool)
    for option in range(len(D4_AXIS_CHOICES)):
        _check_cancelled(cancelled)
        pending = np.flatnonzero(~hits)
        if not len(pending):
            break
        idx = candidates[pending]
        ri = representatives[idx]
        pi = np.full(len(idx), current, dtype=np.intp)
        _, vectors, distances, angles = _aligned_pair_geometry(
            part, part, pi, ri, cd[idx], option)
        close = np.flatnonzero((distances.max(axis=-1) <= delta[idx])
                               & (angles <= 1.))
        if not len(close):
            continue
        # D4 only flips the third column; absolute projections are
        # unchanged. Normalize for physical distance, not to repair R.
        pn = _unit_axes(part.rotation[pi[close]])[:, :, 2]
        rn = _unit_axes(part.rotation[ri[close]])[:, :, 2]
        v = vectors[close]
        projection = np.maximum(
            np.abs(np.einsum("nki,ni->nk", v, pn)).max(axis=-1),
            np.abs(np.einsum("nki,ni->nk", v, rn)).max(axis=-1))
        if not np.isfinite(projection).all():
            raise GeometryEvaluationError("non-finite duplicate normal projection")
        # Compare in units of the thinner full thickness. First reject
        # projections > h_min, so division cannot overflow; no absolute
        # tolerance floor and no underflowed 0.01*h_min threshold.
        thinner = np.minimum(h, hr[idx[close]])
        within = np.flatnonzero(projection <= thinner)
        ok = within[projection[within] / thinner[within] <= .01]
        hits[pending[close[ok]]] = True
        if hits[0]:
            break
    matched = np.flatnonzero(hits)
    return int(representatives[candidates[matched[0]]]) if len(matched) else None


def _duplicate_record(count, pairs):
    """Raw row identities; one record per extra, never one per matching edge."""
    return dict(duplicate_protocol=DUPLICATE_PROTOCOL,
                duplicate_extra_count=len(pairs),
                duplicate_rate=len(pairs)/count if count else 0.,
                duplicate_pairs=pairs)


def _duplicate_diagnostics(pred, epsilon, chunks, cancelled=None, *, ordered=None):
    """Greedy non-transitive whole-solid repeats, with bounded pair blocks.

    Use canonical representations of every original row (only exact signed
    axis permutations), so D4-equivalent encodings share the same numerical
    comparison path. Equal keys are adjacent; reuse the previous decision
    even if that row was rejected by an earlier accepted representative.
    Rejected rows never become representatives.
    """
    if not len(pred):
        return _duplicate_record(0, [])
    keys, order = (_ordered_entity_keys(pred, cancelled)
                   if ordered is None else ordered)
    # Views of the full raw-row key bank, not the unique integration bank.
    part = _PlateSet(keys[:, :3], keys[:, 5:14].reshape(-1, 3, 3).transpose(0, 2, 1),
                     keys[:, 3:5], keys[:, 14:15])
    accepted = np.empty(len(pred), dtype=np.intp)
    size = 0
    first_candidate = 0
    pairs = []
    previous = None
    previous_representative = None
    block = min(chunks.plates, _CANONICAL_PLATE_BLOCK)
    for row in order:
        _check_cancelled(cancelled)
        row = int(row)
        if previous is not None and np.array_equal(keys[row], keys[previous]):
            representative = previous_representative
        else:
            representative = None
            # Centers are ordered lexicographically, with x first. Once a
            # representative is farther in x than the global corner cap,
            # it can never match this or a later row. Use the actual
            # difference, not a rounded world-coordinate search bound.
            while (first_candidate < size and
                   part.center[row, 0] - part.center[accepted[first_candidate], 0]
                   > epsilon / 10.):
                first_candidate += 1
                if first_candidate % block == 0:
                    _check_cancelled(cancelled)
            for start in range(first_candidate, size, block):
                _check_cancelled(cancelled)
                representative = _near_duplicate(
                    part, row, accepted[start:min(start+block, size)], epsilon, cancelled)
                if representative is not None:
                    break
        if representative is None:
            accepted[size] = row
            size += 1
            previous_representative = row
        else:
            pairs.append(dict(prediction_index=row, representative_index=representative))
            previous_representative = representative
        previous = row
    _check_cancelled(cancelled)
    pairs.sort(key=lambda pair: pair["prediction_index"])
    return _duplicate_record(len(pred), pairs)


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
    arrays = snapshot_parameter_arrays(
        plates, check_cancelled=(None if cancelled is None
                                 else lambda: _check_cancelled(cancelled)))
    return dict(zip(PLATE_FIELDS, arrays))


def _finite(a, what):
    if not np.isfinite(a).all():
        raise GeometryEvaluationError(f"non-finite {what}")
    return a


def _norm3(v):
    """Native FP64 Euclidean distance without squaring physical coordinates."""
    return np.hypot(np.hypot(v[..., 0], v[..., 1]), v[..., 2])


# Limit the actual Cartesian workspace, even when a caller requests
# a larger corner chunk. Geometry size and searched pairs are not capped.
_CORNER_DENSE_MAX_PAIRS = 65536
_CORNER_BUILD_PLATES = 4096
_CORNER_BOUND_ROW = 256


def _reference_corner_offsets(extent, rotation):
    """Shared cyclic offsets with the evaluation-specific finite guard."""
    return _finite(midplane_corner_offsets(extent, rotation),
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
    signs = len(MIDPLANE_CORNER_SIGNS)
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
    distance = np.hypot(q[..., 0], q[..., 1])
    np.hypot(distance, q[..., 2], out=distance)
    return _finite(distance, "finite rectangle distance")


# Workspace policies, not limits on source samples or target plates.
_SURFACE_DENSE_MAX_PAIRS = 65536
_SURFACE_BOUND_TARGETS = 4096
_SURFACE_SCREEN_MIN_PAIRS = 2048
_SURFACE_TILE_POINTS = 32
_SURFACE_TILE_MIN_PAIRS = 8192


def _surface_select_targets(bank, index):
    return tuple(a[index] for a in bank)


def _surface_dense_minimum(points, bank, cancelled, *,
                           plate_chunk=_DEFAULT_CHUNKS.plates):
    """Exact FP64 rectangle minima with bounded point and target slabs."""
    n_points, n_targets = len(points), len(bank[2])
    minimum = np.full(n_points, np.inf, dtype=np.float64)
    if not n_points or not n_targets:
        return minimum
    width = min(n_targets, plate_chunk, _SURFACE_DENSE_MAX_PAIRS)
    height = max(1, _SURFACE_DENSE_MAX_PAIRS // width)
    for first in range(0, n_points, height):
        query = points[first:first + height]
        current = minimum[first:first + len(query)]
        for begin in range(0, n_targets, width):
            _check_cancelled(cancelled)
            block = _surface_select_targets(bank, slice(begin, begin + width))
            distances = _surface_distances(query, *block)
            np.minimum(current, distances.min(axis=1), out=current)
            del distances
            _check_cancelled(cancelled)
    return minimum


def _surface_interval_lower(lo, hi, center_local, relative, half):
    """One conservative lower bound for a midplane query's local AABB.

    Bound each of the two source-local products, their sum and the center
    translation outward. The interval encloses the ordinary rounded
    narrow-phase coordinates; source z is zero. The largest lower box
    residual (including the normal) cannot exceed the Euclidean distance
    of any point in the box. This is a rejection bound, never a distance
    estimate. Nonrepresentable coordinate or norm ranges cannot reject.
    """
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        a = lo[None, :, None] * relative[:, :2, :]
        b = hi[None, :, None] * relative[:, :2, :]
        low = np.nextafter(np.minimum(a, b), -np.inf)
        high = np.nextafter(np.maximum(a, b), np.inf)
        qlo = np.nextafter(np.nextafter(low[:, 0] + low[:, 1], -np.inf)
                           + center_local, -np.inf)
        qhi = np.nextafter(np.nextafter(high[:, 0] + high[:, 1], np.inf)
                           + center_local, np.inf)
        # Uncertain ranges must reach the actual distance kernel, even
        # when a different target has already supplied a zero minimum.
        max_abs = np.maximum(np.abs(qlo), np.abs(qhi))
        finite = (np.isfinite(low).all(axis=(1, 2))
                  & np.isfinite(high).all(axis=(1, 2))
                  & np.isfinite(qlo).all(axis=1)
                  & np.isfinite(qhi).all(axis=1)
                  & np.isfinite(np.nextafter(_norm3(max_abs), np.inf)))
        absolute = np.maximum(np.maximum(qlo, -qhi), 0.)
        absolute[:, :2] = np.maximum(
            np.nextafter(absolute[:, :2] - half, -np.inf), 0.)
        bound = absolute.max(axis=1)
        return np.where(finite, bound, -np.inf)


def _surface_lower_bounds(points, bank, cancelled):
    """Linear target bounds; no point-by-target broad-phase matrix."""
    lo, hi = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    lower = np.empty(len(bank[2]), dtype=np.float64)
    for first in range(0, len(lower), _SURFACE_BOUND_TARGETS):
        _check_cancelled(cancelled)
        sl = slice(first, first + _SURFACE_BOUND_TARGETS)
        lower[sl] = _surface_interval_lower(
            lo, hi, *_surface_select_targets(bank, sl))
    _check_cancelled(cancelled)
    return lower


def _surface_screen(points, current, bank, cancelled, plate_chunk):
    """Tighten a real point-wise upper bound and return possible improvers.

    A single actual rectangle is used as a seed. Reject a target only
    when its lower bound exceeds every stored point minimum. Equality
    and uncertain ranges remain candidates. All retained targets still
    require the actual finite-rectangle distance kernel.
    """
    lower = _surface_lower_bounds(points, bank, cancelled)
    seed = int(np.argmin(lower))
    # A previous query-wide seed may already give better minima.
    np.minimum(current, _surface_dense_minimum(
        points, _surface_select_targets(bank, slice(seed, seed + 1)),
        cancelled, plate_chunk=plate_chunk), out=current)
    keep = lower <= current.max()
    keep[seed] = False
    return _surface_select_targets(bank, keep)


def _surface_tiles(local, span):
    """Flat spatial tiles; no recursive groups or inherited certificates."""
    axis = int(np.argmax(span))
    other = 1 - axis
    order = np.argsort(local[:, axis], kind="stable")
    # Long strips need only the dominant-axis sort. For broad surfaces,
    # split the sorted points into coarse stripes and order each across
    # its width. Tiles are disjoint, and results retain input order.
    stripe_size = len(order)
    if span[other] >= .25 * span[axis]:
        stripe_size = _SURFACE_TILE_POINTS * math.ceil(
            math.sqrt(len(order) / _SURFACE_TILE_POINTS))
    for first in range(0, len(order), stripe_size):
        stripe = order[first:first + stripe_size]
        if stripe_size < len(order):
            stripe = stripe[np.argsort(local[stripe, other], kind="stable")]
        for begin in range(0, len(stripe), _SURFACE_TILE_POINTS):
            yield stripe[begin:begin + _SURFACE_TILE_POINTS]


def _surface_block_minimum(local, nearest, center_local, relative, half, cancelled,
                           *, plate_chunk=_DEFAULT_CHUNKS.plates):
    """Exact minimum with one optional AABB screen and flat query tiling."""
    bank = (center_local, relative, half)
    if not len(local) or not len(half):
        return nearest
    pairs = len(local) * len(half)
    # The interval screen is valid for finite source-midplane queries.
    # Tiny or nonplanar calls use the same direct rectangle kernel.
    if (len(half) == 1 or pairs < _SURFACE_SCREEN_MIN_PAIRS
            or not np.isfinite(local).all() or np.any(local[:, 2] != 0.)):
        return np.minimum(nearest, _surface_dense_minimum(
            local, bank, cancelled, plate_chunk=plate_chunk), out=nearest)

    current = nearest.copy()
    candidates = _surface_screen(local, current, bank, cancelled, plate_chunk)
    count = len(candidates[2])
    if not count:
        nearest[...] = current
        return nearest

    # A broad surface with many small candidates benefits from a tighter
    # point box. Reuse exactly the same lower bound on disjoint flat
    # tiles, rather than a search tree or sorted upper-bound bands.
    with np.errstate(over="ignore", invalid="ignore"):
        span = local[:, :2].max(axis=0) - local[:, :2].min(axis=0)
    tiled = (len(local) > _SURFACE_TILE_POINTS and count >= 16
             and len(local) * count >= _SURFACE_TILE_MIN_PAIRS
             and np.isfinite(span).all()
             and np.count_nonzero(candidates[2].max(axis=1) < span.max() * .125)
                 >= count // 2)
    if tiled:
        for ids in _surface_tiles(local, span):
            _check_cancelled(cancelled)
            points = local[ids]
            values = current[ids]
            remaining = _surface_screen(
                points, values, candidates, cancelled, plate_chunk)
            np.minimum(values, _surface_dense_minimum(
                points, remaining, cancelled, plate_chunk=plate_chunk), out=values)
            current[ids] = values
    else:
        np.minimum(current, _surface_dense_minimum(
            local, candidates, cancelled, plate_chunk=plate_chunk), out=current)
    nearest[...] = current
    return nearest


class _SurfaceDistance:
    """One per-source linear transform bank and bounded exact searches.

    Prepare each target transform once, in bounded slices, so all point
    chunks reuse it. There is no eager/streamed variant, block LRU, or
    recursively cached candidate bank. Validate the complete target set
    before any scoring, including a late invalid transform behind a
    zero-distance target. The bank is released with this source.
    """

    def __init__(self, source: _PlateSet, i: int, target: _PlateSet,
                 plate_chunk: int, cancelled):
        self.cancelled = cancelled
        self.plate_chunk = plate_chunk
        count = len(target)
        if not count:
            raise GeometryEvaluationError("target midplanes must be nonempty")
        self.bank = (np.empty((count, 3), dtype=np.float64),
                     np.empty((count, 3, 3), dtype=np.float64),
                     np.empty((count, 2), dtype=np.float64))
        # The transform preparation is linear, with a separate bounded
        # target slab. Pair kernels also honor the caller's plate chunk.
        step = min(plate_chunk, _SURFACE_BOUND_TARGETS)
        for first in range(0, count, step):
            _check_cancelled(cancelled)
            sl = slice(first, first + step)
            center_local, relative = _local_transform(
                source.center[i], source.rotation[i],
                target.center[sl], target.rotation[sl])
            self.bank[0][sl] = center_local
            self.bank[1][sl] = relative
            self.bank[2][sl] = half_dimensions(target.extent[sl])
        _check_cancelled(cancelled)

    def nearest(self, local):
        _check_cancelled(self.cancelled)
        return _surface_block_minimum(
            local, np.full(len(local), np.inf, dtype=np.float64),
            *self.bank, self.cancelled, plate_chunk=self.plate_chunk)


# The coplanarity tolerance is an FP64 expression-relative roundoff
# allowance, not an angular/length tolerance for merging nearby geometry.
_COPLANAR_ROUNDOFF = 32. * np.finfo(np.float64).eps


def _roundoff_zero(value, products):
    # Scaling each absolute term before summing avoids overflow of the
    # absolute-product sum when the roundoff bound itself is representable.
    bound = np.sum(np.abs(products) * _COPLANAR_ROUNDOFF, axis=-1)
    return np.abs(value) <= bound


def _center_in_plane(delta, normal):
    """Test an actual center difference against one stored plane normal."""
    products = delta * normal
    value = np.sum(products, axis=-1)
    zero = _roundoff_zero(value, products)
    # A projection with strictly same-sign nonzero terms cannot cancel.
    # Preserve that fact even if all products underflow to zero. In
    # particular an axis-aligned nonzero normal gap is never merged.
    active = (delta != 0.) & (normal != 0.)
    negative = np.signbit(delta) != np.signbit(normal)
    positive_term = (active & ~negative).any(axis=-1)
    negative_term = (active & negative).any(axis=-1)
    return zero & ~(positive_term ^ negative_term)


def _coplanar_pairs(source_center, source_rotation, centers, rotations):
    """Symmetric, pairwise plane test; no thickness, scale or transitivity.

    Exact shared/opposite stored normals establish the direction relation
    even for promoted FP32 frames. Otherwise test each cross component and
    both pairs of in-plane axes with expression-relative FP64 allowances.
    The actual center difference must lie in both planes in every case.
    """
    normal = source_rotation[:, 2]
    normals = rotations[:, :, 2]
    shared = ((normals == normal).all(axis=1)
              | (normals == -normal).all(axis=1))
    possible = shared.copy()
    other = np.flatnonzero(~shared)
    if len(other):
        n = normals[other]
        a = normal[[1, 2, 0]] * n[:, [2, 0, 1]]
        b = normal[[2, 0, 1]] * n[:, [1, 2, 0]]
        possible[other] = _roundoff_zero(
            a - b, np.stack((a, b), axis=-1)).all(axis=1)
    ids = np.flatnonzero(possible)
    if len(ids):
        delta = source_center - centers[ids]
        possible[ids] = (_center_in_plane(delta, normal)
                         & _center_in_plane(delta, normals[ids]))
    ids = np.flatnonzero(possible & ~shared)
    if len(ids):
        frames = rotations[ids]
        relative = _relative_frame(source_rotation, frames)
        # _relative_frame honors exact stored axis permutations, including
        # their orthogonality. For the remaining dot products the bound
        # uses the actual absolute products, separately in each direction.
        source_products = (source_rotation[:, :2].T[None]
                           * frames[:, :, 2][:, None, :])
        target_products = frames[:, :, :2].transpose(0, 2, 1) * normal
        possible[ids] = (
            _roundoff_zero(relative[:, :2, 2], source_products).all(axis=1)
            & _roundoff_zero(relative[:, 2, :2], target_products).all(axis=1))
    return possible


class _SurfaceOwnership:
    """First-cover membership against earlier finite rectangles on this side.

    Prepare only real pairwise coplanar candidates, in bounded target slabs.
    Each retained range is reused for all midpoint chunks of the source.
    A source-local bounding box may reject disjoint rectangles, but only
    an inclusive two-axis local membership test can remove a sample.
    """

    def __init__(self, source: _PlateSet, i: int, plate_chunk: int, cancelled):
        self.cancelled = cancelled
        self.blocks = []
        center, rotation = source.center[i], source.rotation[i]
        source_half = np.zeros(3, dtype=np.float64)
        source_half[:2] = half_dimensions(source.extent[i])
        step = min(plate_chunk, _SURFACE_BOUND_TARGETS, _SURFACE_DENSE_MAX_PAIRS)
        for first in range(0, i, step):
            _check_cancelled(cancelled)
            sl = slice(first, min(first + step, i))
            centers, frames = source.center[sl], source.rotation[sl]
            ids = _coplanar_pairs(center, rotation, centers, frames)
            if not ids.any():
                continue
            offset, relative = _local_transform(
                center, rotation, centers[ids], frames[ids])
            half = half_dimensions(source.extent[sl][ids])
            # The existing outward-rounded box interval routine also works
            # on two target coordinates. Ignore the target normal here:
            # the separate symmetric pair test already established its plane.
            offset, relative = offset[:, :2], relative[:, :, :2]
            keep, _ = _material_candidates(
                -source_half, source_half, offset, relative, half)
            if keep.any():
                self.blocks.append((offset[keep], relative[keep], half[keep]))
        _check_cancelled(cancelled)

    def owned_mask(self, local):
        """Ownership in the original grid order, also usable on distances."""
        owned = np.ones(len(local), dtype=bool)
        for offset, relative, half in self.blocks:
            _check_cancelled(self.cancelled)
            remaining = np.flatnonzero(owned)
            if not len(remaining):
                break
            height = max(1, _SURFACE_DENSE_MAX_PAIRS // len(half))
            for start in range(0, len(remaining), height):
                _check_cancelled(self.cancelled)
                ids = remaining[start:start + height]
                q = _local_box_residual(local[ids], offset, relative, half)
                covered = (q <= 0.).all(axis=2).any(axis=1)
                owned[ids[covered]] = False
        _check_cancelled(self.cancelled)
        return owned

    def uncovered(self, local):
        """Return only source-owned samples in their original grid order."""
        return local[self.owned_mask(local)]


def _surface_areas(source):
    areas = source.extent[:, 0] * source.extent[:, 1]
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise GeometryEvaluationError("surface areas must be finite and positive in float64")
    return areas


def _surface_direction(source: _PlateSet, target: _PlateSet, *,
                       g: int, tolerances: tuple[float, float, float],
                       chunks: GeometryChunks, cancelled=None, reference_hits=None):
    """One first-cover area denominator for all three hits and distance.

    Both source and target are the canonical unique midplane banks. Only
    earlier same-side coplanar rectangles affect ownership; nearest distance
    still queries the full opposite-side finite rectangle bank. A source
    with no owned midpoints contributes zero, not its original area.

    In the reference direction, collect one full-grid main-band hit count
    per unique source. Its complete distance query is shared by the owned
    area integral and the local diagnostic, even for a fully covered source.
    The reverse direction retains the owned-only query.
    """
    _check_cancelled(cancelled)
    areas = _surface_areas(source)

    count = g * g
    owned_area = np.empty_like(areas)
    covered_area = np.empty((len(SURFACE_BANDS), len(source)), dtype=np.float64)
    distance_integral = np.empty_like(areas)
    for i, area in enumerate(areas):
        owned = 0
        full_hits = 0
        hits = [0] * len(SURFACE_BANDS)
        distance_sum = np.float64(0.)
        ownership = _SurfaceOwnership(source, i, chunks.plates, cancelled)
        distance = None
        for start in range(0, count, chunks.points):
            index = np.arange(start, min(start + chunks.points, count), dtype=np.int64)
            local = np.zeros((len(index), 3), dtype=np.float64)
            uv = local[:, :2]
            uv[:, 0] = index // g
            uv[:, 1] = index % g
            uv += 0.5
            uv /= g
            uv -= 0.5
            uv *= source.extent[i]
            del index, uv
            mask = ownership.owned_mask(local)
            owned_count = int(np.count_nonzero(mask))
            owned += owned_count
            if reference_hits is None and owned_count != len(local):
                local = local[mask]
            if not len(local):
                continue
            if distance is None:
                distance = _SurfaceDistance(source, i, target, chunks.plates, cancelled)
            distances = distance.nearest(local)
            if reference_hits is not None:
                _finite(distances, "reference full-grid surface distances")
                full_hits += int(np.count_nonzero(distances <= tolerances[1]))
                if owned_count != len(distances):
                    distances = distances[mask]
            for band, tolerance in enumerate(tolerances):
                hits[band] += int(np.count_nonzero(distances <= tolerance))
            distance_sum += np.sum(distances, dtype=np.float64)
        # Use the full original grid count, not the number of owned samples.
        # Hit weights are a literal subset of the same owned-area weights.
        owned_area[i] = area * (owned / count)
        if owned and owned_area[i] == 0.:
            raise GeometryEvaluationError("positive owned surface area is not representable")
        for band, n in enumerate(hits):
            covered_area[band, i] = area * (n / count)
            if n and covered_area[band, i] == 0.:
                raise GeometryEvaluationError("positive covered surface area is not representable")
        mean_over_grid = distance_sum / count
        if distance_sum > 0. and mean_over_grid < np.finfo(np.float64).tiny:
            # Avoid an underflowed intermediate mean when the absolute
            # weighted distance itself is still representable.
            dm, de = math.frexp(float(distance_sum))
            am, ae = math.frexp(float(area))
            distance_integral[i] = math.ldexp(dm * am / count, de + ae)
        else:
            distance_integral[i] = area * mean_over_grid
        if distance_sum > 0. and distance_integral[i] == 0.:
            raise GeometryEvaluationError("positive surface distance integral is not representable")
        if reference_hits is not None:
            reference_hits.append(full_hits)
        del distance, ownership

    total_area = float(np.sum(owned_area, dtype=np.float64))
    if not math.isfinite(total_area) or total_area <= 0:
        raise GeometryEvaluationError("surface owned area must be finite and positive")
    hit_areas = tuple(float(np.sum(row, dtype=np.float64)) for row in covered_area)
    coverage = tuple(float(value / total_area) for value in hit_areas)
    distance_total = float(np.sum(distance_integral, dtype=np.float64))
    mean_distance = distance_total / total_area
    if any(area > 0. and ratio == 0. for area, ratio in zip(hit_areas, coverage, strict=True)):
        raise GeometryEvaluationError("positive surface coverage is not representable")
    if distance_total > 0. and mean_distance == 0.:
        raise GeometryEvaluationError("positive directional surface distance is not representable")
    if not all(math.isfinite(c) and 0. <= c <= 1. for c in coverage) or not math.isfinite(mean_distance):
        raise GeometryEvaluationError("invalid surface integral")
    _check_cancelled(cancelled)
    return coverage, mean_distance

def _reference_coverage_record(areas, hits, g, cancelled=None):
    """Full-grid hits in raw reference order and object-local area strata.

    Every raw reference row has equal weight, including exact duplicate
    midplanes. For observed areas, comparison with the lower middle order
    statistic is exactly membership at/below the mathematical median:
    no observed value lies strictly between the two middle values. This
    also avoids overflow or rounded-up ties in an even-sized median.
    """
    _check_cancelled(cancelled)
    n = len(areas)
    count = g * g
    if not n or len(hits) != n:
        raise GeometryEvaluationError("reference coverage requires every raw reference row")
    boundary = np.partition(areas, (n - 1) // 2)[(n - 1) // 2]
    _check_cancelled(cancelled)
    plates = []
    totals = {name: 0 for name in REFERENCE_SIZE_GROUPS}
    counts = dict(totals)
    for i, (area, value) in enumerate(zip(areas, hits, strict=True)):
        if i % _CANONICAL_PLATE_BLOCK == 0:
            _check_cancelled(cancelled)
        h = int(value)
        if not 0 <= h <= count:
            raise GeometryEvaluationError("invalid reference grid hit count")
        plates.append(dict(hits=h, coverage=h / count))
        name = "small" if area <= boundary else "large"
        totals[name] += h
        counts[name] += 1
    groups = {
        name: dict(count=counts[name],
                   mean_coverage=(totals[name] / (counts[name] * count)
                                  if counts[name] else None))
        for name in REFERENCE_SIZE_GROUPS
    }
    _check_cancelled(cancelled)
    return dict(
        reference_coverage_protocol=REFERENCE_COVERAGE_PROTOCOL,
        reference_plate_coverage=plates,
        reference_equal_coverage=sum(totals.values()) / (n * count),
        reference_size_groups=groups)


# Material membership uses the same native FP64 local transform as surface
# distance. Bounds only reject impossible candidates; a hit always comes from
# the actual inclusive three-axis box test.
_MATERIAL_CACHE_BYTES = 1024 * 1024
_MATERIAL_CACHE_BLOCKS = 128
_MATERIAL_DENSE_MAX_PAIRS = 65536
_MATERIAL_HIT_TARGETS = 8
_MATERIAL_TILE_POINTS = 64
_MATERIAL_TILE_MIN_PAIRS = 16384


def _material_candidates(lo, hi, center_local, relative, half):
    """Conservative target-local AABB rejection for a source-local box.

    Round interval endpoints outward to enclose the native FP64 dot and
    translation, including all associations of the three-term sum.
    Uncertain (possibly overflowing) intervals are never rejected.
    This is only a broad phase: contact and possible overlap need the
    actual box test, and no bound declares a point covered.
    """
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        a = lo[None, :, None] * relative
        b = hi[None, :, None] * relative
        low = np.nextafter(np.minimum(a, b), -np.inf)
        high = np.nextafter(np.maximum(a, b), np.inf)
        lower = np.full_like(center_local, np.inf)
        upper = np.full_like(center_local, -np.inf)
        certain = (np.isfinite(low).all(axis=(1, 2))
                   & np.isfinite(high).all(axis=(1, 2)))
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
        certain &= (np.isfinite(lower).all(axis=1)
                    & np.isfinite(upper).all(axis=1))
        separated = ((lower > half) | (upper < -half)).any(axis=1)
    return ~(certain & separated), bool(certain.all())


def _material_select_targets(bank, keep):
    return bank if keep.all() else tuple(a[keep] for a in bank)


def _material_block(source_center, source_rotation, source_half,
                    center, rotation, half):
    """Prepare one reached target range; reject only disjoint source boxes."""
    center_local, relative = _local_transform(
        source_center, source_rotation, center, rotation)
    bank = center_local, relative, half
    keep, _ = _material_candidates(-source_half, source_half, *bank)
    return _material_select_targets(bank, keep)


def _material_tile_candidates(points, bank):
    """Return possible targets and finite-coordinate status for actual points."""
    keep, finite_range = _material_candidates(
        points.min(axis=0), points.max(axis=0), *bank)
    return _material_select_targets(bank, keep), finite_range


def _material_dense_hits(points, candidates, cancelled, *, finite_range=False):
    """Exact FP64 any over bounded point/target slabs.

    A finite interval for the actual points permits the ordinary
    existential short-circuit: covered points need no later box test.
    Otherwise all retained pairs are evaluated, so a later arithmetic
    failure in the reached bank cannot disappear behind an earlier hit.
    """
    n_points, n_targets = len(points), len(candidates[2])
    budget = _MATERIAL_DENSE_MAX_PAIRS
    _check_cancelled(cancelled)
    hit = np.zeros(n_points, dtype=bool)
    if not n_points or not n_targets:
        return hit

    # Both axes can be split. A fixed small target slab on screened
    # banks permits real early coverage without rank/prefix planning.
    width = min(n_targets, max(1, budget // min(n_points, _MATERIAL_TILE_POINTS)))
    if finite_range:
        width = min(width, _MATERIAL_HIT_TARGETS)
    for begin in range(0, n_targets, width):
        _check_cancelled(cancelled)
        end = min(begin + width, n_targets)
        bank = tuple(a[begin:end] for a in candidates)
        active = np.flatnonzero(~hit) if finite_range and hit.any() else None
        count = n_points if active is None else len(active)
        if not count:
            break
        slab_size = max(1, budget // (end - begin))
        for first in range(0, count, slab_size):
            _check_cancelled(cancelled)
            stop = min(first + slab_size, count)
            ids = slice(first, stop) if active is None else active[first:stop]
            residual = _local_box_residual(points[ids], *bank)
            hit[ids] |= (residual <= 0.).all(axis=-1).any(axis=1)
            del residual
            _check_cancelled(cancelled)
    return hit


def _material_tiles(local, span):
    """Disjoint flat tiles, with stable original point identities."""
    axes = np.argsort(-span, kind="stable")
    first, second = axes[:2]
    order = np.argsort(local[:, first], kind="stable")
    stripe_size = len(order)
    if span[second] >= .25 * span[first]:
        stripe_size = _MATERIAL_TILE_POINTS * math.ceil(
            math.sqrt(len(order) / _MATERIAL_TILE_POINTS))
    for start in range(0, len(order), stripe_size):
        stripe = order[start:start + stripe_size]
        if stripe_size < len(order):
            stripe = stripe[np.argsort(local[stripe, second], kind="stable")]
        for begin in range(0, len(stripe), _MATERIAL_TILE_POINTS):
            yield stripe[begin:begin + _MATERIAL_TILE_POINTS]


def _material_block_hits(local, block, cancelled):
    """One optional query AABB screen and flat tiles, then exact any."""
    _check_cancelled(cancelled)
    count = len(block[2])
    if (len(local) <= _MATERIAL_TILE_POINTS or count < 16
            or len(local) * count < _MATERIAL_TILE_MIN_PAIRS):
        return _material_dense_hits(local, block, cancelled)

    candidates, finite_range = _material_tile_candidates(local, block)
    _check_cancelled(cancelled)
    count = len(candidates[2])
    if not count:
        return np.zeros(len(local), dtype=bool)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        span = local.max(axis=0) - local.min(axis=0)
    # Many small boxes distributed over a broad source benefit from
    # tighter point boxes. Reuse the same screen on disjoint flat tiles,
    # without a recursive tree, coverage certificate, or prefix/suffix plan.
    tiled = (count >= 16 and len(local) * count >= _MATERIAL_TILE_MIN_PAIRS
             and np.isfinite(span).all()
             and np.count_nonzero(candidates[2].max(axis=1) < span.max() * .125)
                 >= count // 2)
    if not tiled:
        return _material_dense_hits(local, candidates, cancelled,
                                    finite_range=finite_range)

    hit = np.zeros(len(local), dtype=bool)
    for ids in _material_tiles(local, span):
        _check_cancelled(cancelled)
        points = local[ids]
        bank, finite_range = _material_tile_candidates(points, candidates)
        hit[ids] = _material_dense_hits(points, bank, cancelled,
                                        finite_range=finite_range)
    return hit


class _MaterialMembership:
    """Ordered first-cover queries using one bounded, lazy range cache.

    A single cache admits reached candidate banks (including empty ranges)
    until its byte or entry budget is full. Unadmitted banks are released
    after use. Original ranges are still processed in order; an already
    covered point never enters a later range. No cache crosses a source.
    """

    def __init__(self, center, rotation, half, source, plate_chunk, cancelled,
                 *, reference=None):
        # Global IDs remain prediction-first. Keep the original geometry
        # banks separate; only a range straddling the split needs a copy.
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
        self.blocks = {}
        self._cached_bytes = 0

    def _target_geometry(self, first, end):
        """Keep a crossing range intact, including its failure boundary."""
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
        if key in self.blocks:
            return self.blocks[key]
        center, rotation = self._target_geometry(first, end)
        block = _material_block(
            self._source_center, self._source_rotation, self.half[self.source],
            center, rotation, self.half[first:end])
        _check_cancelled(self.cancelled)
        size = sum(a.nbytes for a in block)
        # Empty ranges use the same entry policy as physical banks, but
        # retain no empty arrays. Exact range keys preserve original order.
        if not len(block[2]):
            block = None
        if (len(self.blocks) < _MATERIAL_CACHE_BLOCKS
                and size <= _MATERIAL_CACHE_BYTES - self._cached_bytes):
            self.blocks[key] = block
            self._cached_bytes += size
        return block

    def uncovered(self, local, start, stop):
        """Return samples outside every box in [start, stop), in input order."""
        _check_cancelled(self.cancelled)
        remaining = local
        for first in range(start, stop, self.plate_chunk):
            if not len(remaining):
                break
            _check_cancelled(self.cancelled)
            end = min(first + self.plate_chunk, stop)
            block = self._get_block(first, end)
            if block is not None:
                hit = _material_block_hits(remaining, block, self.cancelled)
                if hit.any():
                    remaining = remaining[~hit]
                del hit
            del block
        return remaining


def _material_size_bank(pred, ref, plate_chunk, cancelled):
    """Physical half sizes and full FP64 volumes in canonical joint order.

    Use all three original full dimensions. For extreme products, avoid
    avoidable intermediate under/overflow (or a subnormal area losing
    significant bits) with a bounded mantissa/exponent calculation. The
    final absolute volume must itself be representable, not just its ratio
    to other volumes. No rescaled measure or imposed thickness floor.
    """
    _check_cancelled(cancelled)
    total = len(pred) + len(ref)
    half = np.empty((total, 3), dtype=np.float64)
    volumes = np.empty(total, dtype=np.float64)
    tiny = np.finfo(np.float64).tiny
    for part, offset in ((pred, 0), (ref, len(pred))):
        for first in range(0, len(part), plate_chunk):
            _check_cancelled(cancelled)
            end = min(first + plate_chunk, len(part))
            sl = slice(first, end)
            dest = slice(offset + first, offset + end)
            sizes = full_dimensions(part.extent[sl], part.thickness[sl])
            with np.errstate(under="ignore"):
                halves = half_dimensions(sizes)
            # A subnormal dimension can have no exact positive half in
            # FP64. A rounded half must not silently represent a different
            # physical box from the full dimensions used for its weight.
            if (not np.isfinite(halves).all() or np.any(halves <= 0.)
                    or np.any(halves * 2. != sizes)):
                raise GeometryEvaluationError(
                    "material half dimensions must be representable and positive")
            half[dest] = halves
            volume = volumes[dest]
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                area = sizes[:, 0] * sizes[:, 1]
                np.multiply(area, sizes[:, 2], out=volume)
                # Keep the established multiplication for ordinary area
                # values. Recompute only rows whose intermediate product
                # is not normal, before accepting or rejecting the volume.
                extreme = (area < tiny) | ~np.isfinite(area)
                if extreme.any():
                    mantissa, exponent = np.frexp(sizes[extreme])
                    volume[extreme] = np.ldexp(
                        (mantissa[:, 0] * mantissa[:, 1]) * mantissa[:, 2],
                        exponent.sum(axis=1))
            if not np.isfinite(volume).all() or np.any(volume <= 0.):
                raise GeometryEvaluationError(
                    "material plate volume must be finite and positive")
    return half, volumes


def _volume_integral(pred: _PlateSet, ref: _PlateSet, *, samples: int,
                     seed: int, chunks: GeometryChunks, cancelled=None,
                     entity_orders=None) -> float:
    """Ordered first-cover union and intersection estimates, common points.

    Each side uses the exact canonical full-solid bank. PCG64 is reset once
    per object; every unique source consumes K triples in canonical joint
    order, including fully covered sources. A sample belongs to its own
    local box by construction.

    With prediction boxes first, unique samples of a prediction board are
    already in the prediction union; only the reference union remains to
    be queried for intersection. Unique samples of a reference board are
    outside *all* prediction boxes (otherwise an earlier box covers them),
    so they can contribute to the union but never to the intersection.
    This is the original first-cover estimator, not a new integration rule.
    """
    pred_order, ref_order = ((None, None) if entity_orders is None else entity_orders)
    pred = _canonical_entities(pred, cancelled, ordered=pred_order)
    ref = _canonical_entities(ref, cancelled, ordered=ref_order)
    del pred_order, ref_order, entity_orders
    split = len(pred)
    total = split + len(ref)
    half, volumes = _material_size_bank(pred, ref, chunks.plates, cancelled)
    rng = np.random.Generator(np.random.PCG64(derive_seed(seed, "eval_integral")))
    union_volume = np.empty(total, dtype=np.float64)
    intersection_volume = np.empty(total, dtype=np.float64)
    # Canonical banks are contiguous, separate sides. Cross-boundary
    # candidate ranges alone need to assemble both side frames.
    center, rotation = pred.center, pred.rotation
    reference = (ref.center, ref.rotation)
    for part, offset in ((pred, 0), (ref, split)):
        for j in range(len(part)):
            i = offset + j
            _check_cancelled(cancelled)
            sizes = full_dimensions(part.extent[j], part.thickness[j])
            union_count = intersection_count = 0
            membership = _MaterialMembership(
                center, rotation, half, i, chunks.plates, cancelled,
                reference=reference)
            for start in range(0, samples, chunks.points):
                # Every canonical source consumes its complete fixed K,
                # regardless of previous ownership or point chunk length.
                _check_cancelled(cancelled)
                n = min(chunks.points, samples-start)
                local = rng.random((n, 3), dtype=np.float64)
                local -= 0.5
                local *= sizes
                unique = membership.uncovered(local, 0, i)
                union_count += len(unique)
                if i < split and len(unique):
                    intersection_count += len(unique) - len(
                        membership.uncovered(unique, split, total))
                del local, unique
            # Neither candidate banks nor empty-range metadata cross source boards.
            del membership
            # Count over the entire board's K samples, including the actual
            # tail block. A covered board contributes zero, but still draws K.
            union_volume[i] = volumes[i] * (union_count / samples)
            intersection_volume[i] = volumes[i] * (intersection_count / samples)
            # Count before weighting, so a tiny per-point weight need not
            # be representable. A positive *aggregate* contribution that
            # nevertheless rounds to zero is an actual FP64 measure error.
            if ((union_count and union_volume[i] <= 0.)
                    or (intersection_count and intersection_volume[i] <= 0.)):
                raise GeometryEvaluationError(
                    "positive material contribution is not representable")

    # Identical native FP64 reductions preserve an identical union and
    # intersection exactly (IoU=1), without clipping or exponent recovery.
    union = np.sum(union_volume, dtype=np.float64)
    intersection = np.sum(intersection_volume, dtype=np.float64)
    if not np.isfinite(union) or union <= 0.:
        raise GeometryEvaluationError("material union estimate must be finite and positive")
    if not np.isfinite(intersection) or not 0.0 <= intersection <= union:
        raise GeometryEvaluationError("material intersection estimate must be within the union")
    iou = float(intersection / union)
    if intersection > 0.0 and iou == 0.0:
        raise GeometryEvaluationError("positive material IoU is not representable")
    _check_cancelled(cancelled)
    return iou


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


def surface_tolerance_ratios(rules: Mapping) -> tuple:
    """Fixed derived bands; an unrepresentable ratio is null in failure reports."""
    r = float(rules["surface_tolerance_ratio"])
    values = (r * 0.5, r, r * 2.)
    return tuple(v if math.isfinite(v) and v > 0. else None for v in values)


@dataclass
class ReferenceScale:
    """Per-object evidence, committed only after each FP64 measure is known.

    This contains no prediction, partial diameter bound, or observation proxy.
    A caller may retain it across an exception without retaining the scorer's
    reference banks or accepting any partial prediction quality.
    """
    diameter: float | None = None
    tolerances: tuple = (None, None, None)

    def fields(self):
        return dict(reference_diameter=self.diameter,
                    surface_tolerance=self.tolerances[1])


def _prepare_reference(reference, rules, chunks, cancelled, scale, *,
                       return_inverse):
    """Shared reference geometry and exact scale for all evaluation paths."""
    ref = _PlateSet.read(reference, reference=True)
    canonical = _canonical_midplanes(ref, cancelled, return_inverse=return_inverse)
    if return_inverse:
        surface_ref, inverse = canonical
    else:
        surface_ref, inverse = canonical, None
    # Commit the completed diameter before deriving any tolerance. A failed
    # corner search has no reliable diameter, even if it found a lower bound.
    scale.diameter = _reference_diameter(surface_ref, chunks.corners, cancelled)
    ratios = surface_tolerance_ratios(rules)
    bands = tuple(r * scale.diameter if r is not None else None for r in ratios)
    scale.tolerances = tuple(t if t is not None and math.isfinite(t) and t > 0.
                             else None for t in bands)
    # Keep independently representable bands even if another band fails.
    if any(r is None for r in ratios):
        raise GeometryEvaluationError("surface tolerance ratio band is not finite and positive")
    if any(t is None for t in scale.tolerances):
        raise GeometryEvaluationError("surface tolerance band is not finite and positive")
    _check_cancelled(cancelled)
    return ref, surface_ref, inverse


def measure_reference_scale(reference: Mapping, rules: Mapping, *,
                            scale: ReferenceScale,
                            chunks: GeometryChunks = _DEFAULT_CHUNKS,
                            cancelled=None) -> None:
    """Reference-only path for a failed input/generation/prediction conversion.

    No prediction bank, coverage, material integral or decomposition
    diagnostic is constructed. Do not retry a failed reference calculation.
    """
    _validate_rules(rules)
    _check_cancelled(cancelled)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            _prepare_reference(reference, rules, chunks, cancelled, scale,
                               return_inverse=False)
    except (FloatingPointError, OverflowError) as exc:
        raise GeometryEvaluationError(f"float64 geometry arithmetic failed: {exc}") from exc


def _surface_records(rules, tolerances=(None, None, None),
                     forward=(0., 0., 0.), reverse=(0., 0., 0.)):
    """Single row contract for scored, empty and failed geometry."""
    records = []
    for ratio, tolerance, C, Q in zip(surface_tolerance_ratios(rules),
                                      tolerances, forward, reverse, strict=True):
        lo, hi = min(C, Q), max(C, Q)
        F = lo * (2.0 / (1.0 + lo / hi)) if hi else 0.0
        records.append(dict(ratio=ratio, tolerance=tolerance, C=C, Q=Q, F=F))
    return records


def failed_geometry_metrics(rules: Mapping, *, status: str,
                            scale: ReferenceScale | None = None) -> dict:
    """Common zero/null failure record for independent and fixed evaluation.

    Termination and board counts are owned by the caller, not inferred from
    these metrics. In particular, F=0 does not imply a failed generation.
    """
    if status not in ("empty_prediction", "generation_failed", "input_error",
                      "numerical_error", "resource_error", "runtime_error"):
        raise ValueError("invalid failed geometry status")
    scale = ReferenceScale() if scale is None else scale
    result = {
        "geometry_status": status,
        "surface_protocol": SURFACE_PROTOCOL,
        "surface_by_tolerance": _surface_records(rules, scale.tolerances),
        "C": 0.0, "Q": 0.0, "F": 0.0,
        "mean_distance": None, "mean_normalized_distance": None,
        **scale.fields(),
        "plate_match_protocol": PLATE_MATCH_PROTOCOL, "plate_match": None,
        "duplicate_protocol": DUPLICATE_PROTOCOL, "duplicate_extra_count": None,
        "duplicate_rate": None, "duplicate_pairs": None,
        "reference_coverage_protocol": REFERENCE_COVERAGE_PROTOCOL,
        "reference_equal_coverage": 0.0,
        "reference_plate_coverage": None, "reference_size_groups": None,
    }
    if rules["volume_iou"]:
        result["material_protocol"] = MATERIAL_PROTOCOL
        result["volume_iou"] = 0.0
    return result


def evaluate_geometry(prediction: Mapping, reference: Mapping, rules: Mapping,
                      *, termination: str | None = None,
                      chunks: GeometryChunks = _DEFAULT_CHUNKS,
                      cancelled=None, scale: ReferenceScale | None = None) -> dict:
    """Evaluate the same geometry for generated snapshots and independent JSON.

    `termination=None` denotes pure geometry (no EOS assumption).
    Non-EOS and empty predictions receive zero/null metrics without scoring
    the partial geometry. A reference diameter is still checked. A geometry
    numeric failure raises GeometryEvaluationError; an optional fresh scale
    retains completed reference-only evidence even when later scoring fails.
    """
    return _evaluate_geometry(prediction, reference, rules, termination=termination,
                              chunks=chunks, cancelled=cancelled, scale=scale)


def _evaluate_geometry(prediction, reference, rules, *, termination=None,
                       chunks=_DEFAULT_CHUNKS, cancelled=None,
                       validated_failed_prediction=False, scale=None):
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
    scale = ReferenceScale() if scale is None else scale
    non_eos = termination is not None and termination != "eos"
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            # Establish reference evidence independently and before touching
            # prediction parameters. Non-EOS never needs an inverse map.
            ref, surface_ref, reference_inverse = _prepare_reference(
                reference, rules, chunks, cancelled, scale, return_inverse=not non_eos)
            diameter, tolerances = scale.diameter, scale.tolerances
            epsilon = tolerances[1]
            pred = None if validated_failed_prediction else _PlateSet.read(prediction)
            if non_eos:
                result = failed_geometry_metrics(rules, status="generation_failed", scale=scale)
            elif len(pred) == 0:
                result = failed_geometry_metrics(rules, status="empty_prediction", scale=scale)
                result["plate_match"] = _plate_match_record(0, len(ref), [])
                result.update(_duplicate_record(0, []))
                result.update(_reference_coverage_record(
                    _surface_areas(ref), [0] * len(ref),
                    rules["surface_grid_size"], cancelled))
            else:
                g = rules["surface_grid_size"]
                surface_pred = _canonical_midplanes(pred, cancelled)
                reference_hits = []
                forward, d_forward = _surface_direction(
                    surface_ref, surface_pred, g=g, tolerances=tolerances,
                    chunks=chunks, cancelled=cancelled, reference_hits=reference_hits)
                local_coverage = _reference_coverage_record(
                    _surface_areas(ref),
                    [reference_hits[i] for i in reference_inverse], g, cancelled)
                reverse, d_reverse = _surface_direction(
                    surface_pred, surface_ref, g=g, tolerances=tolerances,
                    chunks=chunks, cancelled=cancelled)
                bands = _surface_records(rules, tolerances, forward, reverse)
                main = bands[1]
                # Both directional means are nonnegative. Only split
                # the multiplication when the ordinary sum would overflow,
                # so ordinary scores and subnormal addition keep their path.
                if d_forward > np.finfo(np.float64).max - d_reverse:
                    mean_distance = d_forward * .5 + d_reverse * .5
                else:
                    mean_distance = (d_forward + d_reverse) * .5
                normalized_distance = mean_distance / diameter
                if ((d_forward > 0. or d_reverse > 0.) and mean_distance == 0.) or (
                        mean_distance > 0. and normalized_distance == 0.):
                    raise GeometryEvaluationError("positive bidirectional surface distance is not representable")
                result = {
                    "geometry_status": "scored",
                    "surface_protocol": SURFACE_PROTOCOL,
                    "plate_match_protocol": PLATE_MATCH_PROTOCOL,
                    "surface_by_tolerance": bands,
                    "C": main["C"], "Q": main["Q"], "F": main["F"],
                    "mean_distance": mean_distance,
                    "mean_normalized_distance": normalized_distance,
                    **local_coverage,
                }
                # Material builds its own full-solid bank from the raw
                # rows, never from the thickness-blind midplane bank.
                del surface_pred, surface_ref, reference_inverse, reference_hits
                # The same stable full-key raw order serves material identity,
                # matching and duplicate diagnosis, but none of the raw-row
                # consumers uses the unique material representatives.
                pred_order = _ordered_entity_keys(pred, cancelled)
                ref_order = _ordered_entity_keys(ref, cancelled)
                if rules["volume_iou"]:
                    result["material_protocol"] = MATERIAL_PROTOCOL
                    result["volume_iou"] = _volume_integral(
                        pred, ref, samples=rules["volume_samples_per_plate"],
                        seed=rules["seed"], chunks=chunks, cancelled=cancelled,
                        entity_orders=(pred_order, ref_order))
                # Matching needs only reference row order, not its full keys.
                ref_indices = ref_order[1]
                del ref_order
                result["plate_match"] = _plate_match(
                    pred, ref, diameter, epsilon, chunks, cancelled,
                    orders=(pred_order[1], ref_indices))
                del ref_indices
                result.update(_duplicate_diagnostics(
                    pred, epsilon, chunks, cancelled, ordered=pred_order))
                del pred_order
            result.update(scale.fields())
            for key, value in result.items():
                if isinstance(value, float) and not math.isfinite(value):
                    raise GeometryEvaluationError(f"non-finite metric {key}")
            _check_cancelled(cancelled)
            return result
    except (FloatingPointError, OverflowError) as exc:
        raise GeometryEvaluationError(f"float64 geometry arithmetic failed: {exc}") from exc


def run_json_evaluation(*, config: Path, prediction: Path,
                        reference: Path, output: Path, export_reference: bool = False,
                        cancelled=None) -> dict:
    """Independent evaluation, no database, weights, scan, or training config.

    Reference PLY is an explicit optional diagnostic, preserving original
    float64 geometry; it is never used in scoring.
    """
    if cancelled is not None and not callable(cancelled):
        raise TypeError("cancelled must be callable or None")
    with reserve_evaluation_directory(output) as output:
        _check_cancelled(cancelled)
        rules = load_json_evaluation_config(config)
        _check_cancelled(cancelled)
        parameters, document, prediction_count = _read_evaluation_prediction(prediction)
        _check_cancelled(cancelled)
        ref = read_geometry_json(reference, reference=True, retain_patches=False)
        termination = document.get("termination")
        record = {
            "evaluation_mode": "geometry",
            "evaluation_protocol": GEOMETRY_PAIR_PROTOCOL,
            "ranking_protocol": None,
            "protocol_relation": "not_applicable",
            "protocol_differences": [],
            "geometry_protocols": geometry_protocols(rules),
            "device": "cpu",
            "prediction": str(Path(prediction).resolve()),
            "reference": str(Path(reference).resolve()),
            "generation": document.get("generation"),
            "termination": termination,
            "prediction_plate_count": prediction_count,
            "reference_plate_count": len(ref.parameters["center"]),
            "evaluation_rules": rules,
            "evaluation_purpose": "geometry_only",
            "formal_best_eligible": False,
        }
        if rules["volume_iou"]:
            record["eval_integral_seed"] = derive_seed(rules["seed"], "eval_integral")
        scale = ReferenceScale()
        started = perf_counter()
        try:
            if parameters is None:
                record.update(_evaluate_geometry(
                    None, ref.parameters, rules, termination=termination,
                    validated_failed_prediction=True, scale=scale, cancelled=cancelled))
            else:
                record.update(evaluate_geometry(parameters, ref.parameters, rules,
                                                termination=termination, scale=scale,
                                                cancelled=cancelled))
            _check_cancelled(cancelled)
        except (Exception, KeyboardInterrupt) as exc:
            # A failed integral or allocation must not erase completed
            # reference evidence or the actual generation termination.
            status = ("numerical_error" if isinstance(exc, GeometryEvaluationError)
                      else classify_execution_error(exc, torch.device("cpu"))[0])
            if status == "cancelled":
                record["evaluation_cancelled"] = True
                status = "runtime_error"
            record.update(failed_geometry_metrics(rules, status=status, scale=scale))
            elapsed = perf_counter() - started
            record.update(status="cancelled" if isinstance(exc, KeyboardInterrupt) else "aborted",
                          error_type=type(exc).__name__, error_message=str(exc),
                          error_notes=list(getattr(exc, "__notes__", ())),
                          geometry_seconds=elapsed, evaluation_seconds=elapsed)
            try:
                write_json_result(output / "metrics.json", record)
            except BaseException as publication_error:
                exc.add_note(f"failure report publication also failed: {publication_error!r}")
            raise
        record["geometry_seconds"] = perf_counter() - started
        # The final cancellation check above is the pre-publication boundary.
        # Once optional PLY/metrics publication starts, do not split it on the
        # first cooperative request. Native I/O errors still propagate.
        if export_reference:
            write_plate_ply(output / "reference.ply", ref.parameters)
        record.update(status="completed", evaluation_seconds=perf_counter() - started)
        write_json_result(output / "metrics.json", record)
        return record
