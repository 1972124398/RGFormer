"""FP32 unordered plate supervision and balanced EOS (DESIGN §5, §6.1).

The assignment is a discrete, per-sample CPU decision. Both its detached
cost matrix and the differentiable matched costs share the ordinary FP32
corner difference, radial kernel and D4 reduction. Only the selected four
vectors are live; no geometric auxiliary targets are used.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from ._precision import fp32, sample_autocast
from .components import fp32_softplus, _softplus_jacobian_action
from ._fp32_words import (_carry_product_digits, _radix_magnitude, _round_fp32_radix)
from .measurement import phase
from .numeric_contract import require_fp32_scalar
from .geometry import (D4_PERMUTATIONS, Plate, midplane_corners,
                       require_finite_predictions, stack_plates, take_plates,
                       validate_eos_logit, spatial_norm)


# Internal scratch-space budget (plate pairs, not a plate-count limit).
# The N x N assignment matrix itself is required by the Hungarian solver.
DEFAULT_PAIR_CHUNK = 8192

# Keep the original single-transfer path for small matrices. For larger
# assignments, write the exact FP32 cost tiles to the host solver's
# contiguous float64 matrix, avoiding a second full matrix on the device.
# This threshold is a workspace policy, not a limit on the plate count.
_HOST_ASSIGNMENT_MIN_PAIRS = 512 * 512
_HOST_ASSIGNMENT_CHECK_PAIRS = 1 << 20


class PlateCostTerms(NamedTuple):
    """Paired FP32 corner, weighted thickness and normalized-coordinate MAE.

    Thickness MAE is the absolute error in normalized coordinates, before
    division by h0. The total is the same two terms used for assignment.
    """

    corner: torch.Tensor
    weighted_thickness: torch.Tensor
    thickness_mae_normalized: torch.Tensor

    @property
    def total(self) -> torch.Tensor:
        return self.corner + self.weighted_thickness


class PlateMatch(NamedTuple):
    row_indices: torch.Tensor
    col_indices: torch.Tensor
    terms: PlateCostTerms


@dataclass(frozen=True)
class SampleLoss:
    """One live, unscaled loss and detached FP32 scalar logging values.

    Only `loss` needs to survive until backward. Metrics do not keep the
    sample's autoregressive computation graph alive across accumulation.
    """
    loss: torch.Tensor
    metrics: dict[str, torch.Tensor]


def _cost_parameters(beta: float, h0: float, thickness_weight: float):
    # FP32 tensor arithmetic can otherwise turn a finite Python scalar
    # into zero or infinity without raising, silently changing supervision.
    beta = require_fp32_scalar(beta, "smooth_l1_beta", positive=True)
    h0 = require_fp32_scalar(h0, "h0", positive=True)
    thickness_weight = require_fp32_scalar(
        thickness_weight, "thickness_weight", nonnegative=True)
    return beta, h0, thickness_weight


def _validate_pair(pred: Plate, target: Plate, *, matched: bool = False):
    pred.validate_shapes()
    target.validate_shapes(device=pred.center.device,
                           count=pred.center.shape[0] if matched else None)
    if pred.center.shape[0] == 0 or target.center.shape[0] == 0:
        raise ValueError("plate supervision requires nonempty predictions and targets")


def _d4_indices(device: torch.device):
    return (torch.arange(4, device=device, dtype=torch.long),
            torch.tensor(D4_PERMUTATIONS, device=device, dtype=torch.long))


def _rho_forward(distance: torch.Tensor, beta_t: torch.Tensor) -> torch.Tensor:
    """Stable native FP32 SmoothL1 for a nonnegative distance."""
    small = distance < beta_t
    x = torch.where(small, distance, 0.0)
    quadratic = x * (0.5 * (x / beta_t))
    linear = distance - 0.5 * beta_t
    return torch.where(small, quadratic, linear)


def _rho(distance: torch.Tensor, beta: float) -> torch.Tensor:
    """Ordinary FP32 SmoothL1 of a nonnegative radial distance.

    Mask the quadratic branch before evaluating it, and form the bounded
    ratio first. The same native operations serve matrix construction and
    the selected live corners; no radial-specific backward is needed.
    """
    with fp32(distance):
        distance = distance.float()
        return _rho_forward(distance, distance.new_tensor(beta))


def _restore_fp32_units(mantissa, exponent):
    """Restore signed FP32 terms with one final range-limited rounding.

    Normalize first so an exponent outside [-150,129] can only give
    a genuine zero or overflow. Split normal powers of two: ldexp must
    not construct an infinite or subnormal power before multiplication.
    """
    m, shift = torch.frexp(mantissa)
    e = (exponent + shift).clamp(-150, 129)
    e = e.masked_fill(m == 0, 0)
    tail = e.clamp(-126, 126)
    return torch.ldexp(torch.ldexp(m, e - tail), tail)


def _weighted_thickness_rho(distance: torch.Tensor, beta: float, h0: float,
                            weight: float) -> torch.Tensor:
    """Native FP32 weighted SmoothL1 of |h - h*| / h0 (DESIGN §5.2).

    Scalars are validated by the cost entry points. The disabled term
    retains a zero-gradient edge without evaluating an unnecessary ratio.
    The same ordinary expression is used for detached tiles and live pairs.
    """
    with fp32(distance):
        distance = distance.float()
        if weight == 0.0:
            return distance * 0.0
        return weight * _rho_forward(distance / h0, distance.new_tensor(beta))


def _scaled_nonnegative_mean(values: torch.Tensor, dim: int) -> torch.Tensor:
    """Legacy scaled set reduction, pending the stage reduction migration."""
    count = values.shape[dim]
    # At this conservative threshold, even FP32 reduction rounding has
    # ample headroom. Scale only the affected reduction, not other rows.
    # A power of two preserves the significand of normal FP32 terms.
    high = torch.amax(values.detach(), dim=dim, keepdim=True) > (
        torch.finfo(torch.float32).max / (2 * count))
    factor = float(1 << (count - 1).bit_length())
    scale = 1.0 + high.to(dtype=values.dtype) * (factor - 1.0)
    scaled = values / scale
    return scaled.mean(dim=dim) * scale.squeeze(dim)


class _NonnegativeMean(torch.autograd.Function):
    """Keep the forward reduction units out of the mathematical mean VJP."""

    @staticmethod
    def forward(ctx, values, dim):
        ctx.dim = dim
        ctx.shape = values.shape
        return _scaled_nonnegative_mean(values, dim)

    @staticmethod
    def backward(ctx, grad_output):
        with fp32(grad_output):
            grad = grad_output / ctx.shape[ctx.dim]
            return grad.unsqueeze(ctx.dim).expand(ctx.shape), None


def _mean_nonnegative(values: torch.Tensor, dim: int) -> torch.Tensor:
    """Stable FP32 nonnegative mean and direct equal-weight derivative."""
    if values.shape[dim] == 1:
        # A squeeze view can retain requires_grad inside no_grad (the metric
        # path). A true reduction preserves the caller's autograd mode.
        return values.mean(dim=dim)
    if torch.is_grad_enabled() and values.requires_grad:
        return _NonnegativeMean.apply(values, dim)
    return _scaled_nonnegative_mean(values, dim)


def _radial_corner_terms(delta: torch.Tensor, beta: float) -> torch.Tensor:
    """Radial, not componentwise, SmoothL1 with the native zero-safe norm."""
    return _rho(spatial_norm(delta), beta)


def _gather_d4_corners(ref_offsets, selection, permutations):
    """Gather four original reference offsets in the chosen D4 order."""
    columns = permutations[selection]
    offsets = ref_offsets.expand(*selection.shape, 4, 3)
    return offsets.gather(-2, columns[..., None].expand(*columns.shape, 3))


def _d4_mean(values):
    """Ordinary FP32 four-term mean in cyclic corner order.

    Opposite-pair grouping also makes the sum invariant to D4 reindexing
    of the prediction, without sorting, extra candidates or rescaling.
    """
    a, b, c, d = values.unbind(-1)
    return ((a + c) + (b + d)) * 0.25


@torch.no_grad()
def _d4_minimum(delta, beta, corner_indices, permutations):
    """Detached 4x4 radial table and minimum over the eight D4 orders."""
    radial = _radial_corner_terms(delta.detach(), beta)
    means = _d4_mean(radial[..., corner_indices, permutations])
    return means.min(dim=-1)


def _corner_difference(center_delta, pred_offsets, ref_offsets):
    """World-corner difference in relative coordinates, in ordinary FP32."""
    return center_delta + (pred_offsets - ref_offsets)


def _pair_terms(pred_centers: torch.Tensor, ref_centers: torch.Tensor,
                pred_offsets: torch.Tensor, ref_offsets: torch.Tensor,
                pred_h: torch.Tensor, ref_h: torch.Tensor, *,
                corner_indices: torch.Tensor, permutations: torch.Tensor,
                beta: float, h0: float, thickness_weight: float,
                recompute: bool) -> PlateCostTerms:
    """Shared matrix/matched cost, with only four live selected vectors.

    Matrix tiles broadcast the plate axes and never build a backward graph.
    Matched pairs select D4 on detached geometry, then gather the original
    reference offsets and recompute just the chosen four radial terms.
    Both paths subtract centers and relative offsets separately, preserving
    common-translation invariance without world-corner rounding or repair.
    The caller supplies FP32 tensors with autocast disabled.
    """
    center_delta = pred_centers - ref_centers
    with torch.no_grad():
        delta = _corner_difference(
            center_delta.detach()[..., None, None, :],
            pred_offsets.detach().unsqueeze(-2),
            ref_offsets.detach().unsqueeze(-3))
        best = _d4_minimum(delta, beta, corner_indices, permutations)
        del delta
    if recompute:
        chosen_ref = _gather_d4_corners(ref_offsets, best.indices, permutations)
        chosen = _corner_difference(center_delta[..., None, :], pred_offsets, chosen_ref)
        corner = _d4_mean(_radial_corner_terms(chosen, beta))
    else:
        corner = best.values

    abs_h = (pred_h - ref_h).abs()
    weighted_h = _weighted_thickness_rho(abs_h, beta, h0, thickness_weight)
    return PlateCostTerms(corner, weighted_h, abs_h)


def plate_cost_matrix(pred: Plate, target: Plate, beta: float, h0: float,
                      thickness_weight: float, *,
                      pair_chunk: int = DEFAULT_PAIR_CHUNK) -> torch.Tensor:
    """Detached FP32 [N,M] costs on the input device."""
    _validate_pair(pred, target)
    beta, h0, thickness_weight = _cost_parameters(beta, h0, thickness_weight)
    return _plate_cost_matrix(pred, target, beta, h0, thickness_weight,
                              pair_chunk=pair_chunk, host_assignment=False)


@torch.no_grad()
def _plate_cost_matrix(pred: Plate, target: Plate, beta: float, h0: float,
                       thickness_weight: float, *, pair_chunk: int,
                       host_assignment: bool):
    """Compute the same detached FP32 costs in bounded pair tiles.

    The public matrix stays FP32 on the input device. The private host
    assignment path instead owns one C-contiguous float64 matrix for
    SciPy: each already-computed FP32 tile is transferred and widened
    exactly, never recomputed in float64. Corner geometry is constructed
    once per set in both paths. Plates and cost scalars have already been
    validated at the public matching or sample-training boundary.
    """
    n, m = pred.center.shape[0], target.center.shape[0]
    if type(pair_chunk) is not int or pair_chunk < 1:
        raise ValueError("pair_chunk must be a positive integer")
    # The Hungarian matrix is genuinely detached in both AD modes.
    # no_grad alone leaves forward directions active, which can pollute
    # discrete D4 selection and perform needless directional work per tile.
    pred = Plate(*(x.detach() for x in pred.tensors()))
    target = Plate(*(x.detach() for x in target.tensors()))
    with fp32(pred.center):
        a = midplane_corners(pred, relative=True)
        b = midplane_corners(target, relative=True)
        pred_h, ref_h = pred.thickness[:, 0], target.thickness[:, 0]
        corner_indices, permutations = _d4_indices(a.device)
        costs = (np.empty((n, m), dtype=np.float64, order="C") if host_assignment
                 else a.new_empty((n, m), dtype=torch.float32))
        cols = min(m, pair_chunk)
        rows = max(1, pair_chunk // cols)
        for i in range(0, n, rows):
            for j in range(0, m, cols):
                si, sj = slice(i, i + rows), slice(j, j + cols)
                terms = _pair_terms(
                    pred.center[si, None], target.center[None, sj],
                    a[si, None], b[None, sj], pred_h[si, None], ref_h[None, sj],
                    corner_indices=corner_indices, permutations=permutations,
                    beta=beta, h0=h0, thickness_weight=thickness_weight,
                    recompute=False)
                tile = terms.total
                if host_assignment:
                    # Blocking transfer makes CPU reads safe and does not
                    # retain a bank of pending device copies. NumPy widens
                    # the FP32 words directly into the solver matrix.
                    with phase("match.to_cpu", device_time=False):
                        costs[si, sj] = tile.cpu().numpy()
                else:
                    costs[si, sj] = tile
                del tile, terms
        return costs


def _require_finite_assignment_costs(costs: np.ndarray) -> None:
    """Check all solver costs without allocating a full quadratic mask."""
    flat = costs.reshape(-1)  # contiguous on both production paths
    for start in range(0, flat.size, _HOST_ASSIGNMENT_CHECK_PAIRS):
        if not np.isfinite(flat[start:start + _HOST_ASSIGNMENT_CHECK_PAIRS]).all():
            raise FloatingPointError("non-finite matching cost")


def _matched_plate_terms(pred: Plate, target: Plate, beta: float, h0: float,
                         thickness_weight: float) -> PlateCostTerms:
    """Elementwise costs for already validated original live pairs."""
    with fp32(pred.center):
        corner_indices, permutations = _d4_indices(pred.center.device)
        a = midplane_corners(pred, relative=True)
        b = midplane_corners(target, relative=True)
        return _pair_terms(
            pred.center, target.center, a, b,
            pred.thickness[:, 0], target.thickness[:, 0],
            corner_indices=corner_indices, permutations=permutations,
            beta=beta, h0=h0, thickness_weight=thickness_weight, recompute=True)


def matched_plate_terms(pred: Plate, target: Plate, beta: float, h0: float,
                        thickness_weight: float) -> PlateCostTerms:
    """Elementwise paired FP32 costs [N], retaining original gradients."""
    _validate_pair(pred, target, matched=True)
    beta, h0, thickness_weight = _cost_parameters(beta, h0, thickness_weight)
    return _matched_plate_terms(pred, target, beta, h0, thickness_weight)


def matched_plate_cost(pred: Plate, target: Plate, beta: float, h0: float,
                       thickness_weight: float) -> torch.Tensor:
    return matched_plate_terms(pred, target, beta, h0, thickness_weight).total


def _match_plate_set(pred: Plate, target: Plate, beta: float, h0: float,
                     thickness_weight: float, *, pair_chunk: int) -> PlateMatch:
    """One complete Hungarian assignment, then differentiable recompute.

    Small matrices cross to CPU once; large matrices are assembled directly
    in the contiguous host solver buffer, with identical FP32 tile costs.
    The original live plates are gathered only after the discrete solve.
    """
    n = pred.center.shape[0]
    host_assignment = n * n >= _HOST_ASSIGNMENT_MIN_PAIRS
    with torch.no_grad():
        with phase("match.cost_matrix"):
            cost_cpu = _plate_cost_matrix(
                pred, target, beta, h0, thickness_weight,
                pair_chunk=pair_chunk, host_assignment=host_assignment)
        if not host_assignment:
            with phase("match.to_cpu", device_time=False):
                cost_cpu = cost_cpu.cpu().numpy()
        with phase("match.hungarian", device_time=False):
            _require_finite_assignment_costs(cost_cpu)
            row, col = linear_sum_assignment(cost_cpu)
            del cost_cpu
        with phase("match.indices_to_device"):
            row_idx = torch.as_tensor(row, device=pred.center.device, dtype=torch.long)
            col_idx = torch.as_tensor(col, device=pred.center.device, dtype=torch.long)
    with phase("match.matched_recompute"):
        terms = _matched_plate_terms(
            take_plates(pred, row_idx), take_plates(target, col_idx),
            beta, h0, thickness_weight)
    return PlateMatch(row_idx, col_idx, terms)


def match_plate_set(pred: Plate, target: Plate, beta: float, h0: float,
                    thickness_weight: float, *,
                    pair_chunk: int = DEFAULT_PAIR_CHUNK) -> PlateMatch:
    """One global Hungarian assignment and live FP32 matched recompute."""
    _validate_pair(pred, target, matched=True)
    beta, h0, thickness_weight = _cost_parameters(beta, h0, thickness_weight)
    return _match_plate_set(pred, target, beta, h0, thickness_weight,
                            pair_chunk=pair_chunk)


def _eos_vector(eos_logits: Sequence[torch.Tensor]) -> torch.Tensor:
    # The sequence guard or standalone EOS boundary already checked metadata.
    # Stack the original tensors so EOS supervision remains differentiable.
    return torch.stack([x.reshape(()) for x in eos_logits])


class _RecoveredForwardValue(torch.autograd.Function):
    """Transitional value recovery for the independent Plate/EOS reductions."""

    @staticmethod
    def forward(ctx, live, value):
        return value

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class _LossReduction(NamedTuple):
    metric: torch.Tensor
    value: torch.Tensor


def _weighted_plate_values(values: torch.Tensor, weight: float):
    result = _reduce_plate_values(values, weight)
    return result.metric, result.value


def _reduce_plate_values(values: torch.Tensor, weight: float):
    """Return the ordinary Plate metric and its live stage-weighted mean.

    The detached Hungarian matrix and matched per-plate costs are FP32.
    A mean of those finite nonnegative stored costs can round to zero (or
    lose most of its significand) before a nonunit stage weight restores
    a representable contribution. Keep that contribution in binary
    working units until *after* the mean and the stage multiplication.

    Only subnormal unweighted means are eligible. Normal means, a unit
    weight, a single stored cost, true all-zero costs and nonfinite costs
    retain the original path. The metric is still the original rounded
    unweighted mean. This does not recover information already lost in
    a corner, thickness term or matched cost, change matching, or
    promise correctly rounded results at every FP32 midpoint.
    """
    ordinary = _mean_nonnegative(values, 0)
    stored_weight = float(np.float32(weight))
    live = ordinary if stored_weight == 1.0 else ordinary * weight
    if stored_weight == 1.0 or values.shape[0] == 1:
        return _LossReduction(ordinary.detach(), live)

    with torch.no_grad():
        peak = values.amax()
        active = (torch.isfinite(peak) & (peak > 0)
                  & torch.isfinite(ordinary)
                  & (ordinary < torch.finfo(torch.float32).tiny))
        # Neutral inactive lanes, including NaN and Inf. The entire
        # candidate is device-local: no per-sample host scalar decision.
        safe_peak = torch.where(active, peak, 1.0)
        _, exponent = torch.frexp(safe_peak)
        shift = -exponent
        first = shift.clamp(-126, 126)
        safe_values = torch.where(active, values, 0.0)
        scaled = torch.ldexp(torch.ldexp(safe_values, first), shift - first)
        # Each scaled term is < 1; mean cannot overflow and the largest
        # selected term is >= 1/2. No subnormal mean is formed here.
        mean = scaled.mean()
        wm, we = math.frexp(stored_weight)
        restored = _restore_fp32_units(mean * wm, exponent + we)
        value = torch.where(active, restored, live)
    if torch.is_grad_enabled() and live.requires_grad:
        value = _RecoveredForwardValue.apply(live, value)
    return _LossReduction(ordinary.detach(), value)


def _reduce_matched_plate(terms: PlateCostTerms, weight: float) -> _LossReduction:
    """Reduce the actual selected live pair totals, with no pair metadata."""
    return _reduce_plate_values(terms.total, weight)


def _eos_tail_value(mantissa, exponent, weight):
    # Use the same stored FP32 scalar as native tensor multiplication.
    # Restore the physical exponent only after the group mean and weight.
    # Splitting ldexp keeps its powers of two in the normal FP32 range
    # whenever the final result can be represented, including subnormals.
    wm, we = math.frexp(float(np.float32(weight)))
    exponent = exponent + we
    outer = exponent.clamp(-126, 126)
    return torch.ldexp(torch.ldexp(mantissa * wm, exponent - outer), outer)


class _StageEOSVJP(torch.autograd.Function):
    """Balanced BCE VJP before the stage/half/ADD mean rounds.

    For an exceptionally small stage coefficient, the FP32 chain
    lambda -> lambda/2 -> lambda/(2*N) -> sigmoid can round more than
    once in the subnormal range. Use the actual stored stage weight,
    count, upstream and Softplus slope in binary working units. The
    original forward value and the detached metric are passed through.
    This is a first-order range repair, not a new objective.
    """

    @staticmethod
    def forward(ctx, value, logits, weight):
        ctx.save_for_backward(logits)
        ctx.weight = float(np.float32(weight))
        ctx.count = logits.numel() - 1
        return value

    @staticmethod
    def backward(ctx, grad_output):
        logits, = ctx.saved_tensors
        with fp32(logits):
            signed = torch.cat((logits[:-1], -logits[-1:]))
            # Match the existing FP32 Softplus derivative, including the
            # threshold=20 linear branch and the extreme negative tail.
            tail = signed < -80.0
            slope = torch.where(signed > 20.0, 1.0, torch.sigmoid(signed))
            factor = torch.exp(torch.where(tail, signed, 0.0) * 0.25)
            finite_g = torch.isfinite(grad_output)
            finite = torch.isfinite(signed) & finite_g

            gm, ge = torch.frexp(torch.where(finite_g, grad_output, 0.0))
            wm, we = math.frexp(ctx.weight)
            nm, ne = math.frexp(ctx.count)
            common_m = gm * wm
            common_e = ge + we - 1  # factor 1/2 for each group
            base_m = torch.cat(((common_m / nm).expand(ctx.count),
                                common_m.reshape(1)))
            base_e = torch.cat(((common_e - ne).expand(ctx.count),
                                common_e.reshape(1)))

            # Never form a physical subnormal group coefficient or
            # sigmoid tail. The normalized product is restored once.
            sm, se = torch.frexp(torch.where(finite & ~tail, slope, 1.0))
            fm, fe = torch.frexp(torch.where(finite & tail, factor, 1.0))
            f2 = fm * fm
            recovered = _restore_fp32_units(
                base_m * torch.where(tail, f2 * f2, sm),
                base_e + torch.where(tail, 4 * fe, se))

            # Keep the previous propagation for nonfinite logits or
            # upstreams (the formal sample guard rejects nonfinite logits).
            half = (grad_output * ctx.weight) * 0.5
            upstream = torch.cat(((half / ctx.count).expand(ctx.count),
                                  half.reshape(1)))
            ordinary = torch.where(tail,
                (((upstream * factor) * factor) * factor) * factor,
                upstream * slope)
            derivative = torch.where(finite, recovered, ordinary)
            return None, torch.cat((derivative[:-1], -derivative[-1:])), None


def _balanced_eos_values(logits: torch.Tensor, weight: float = 1.0):
    result = _reduce_balanced_eos(logits, weight)
    return result.metric, result.value


# EOS directions have an arbitrary ADD axis, unlike the fixed corner bank.
# A separate signed accumulator retains normalized slope products until
# after ADD/EOS balancing and the stage weight. Units of 2**-832 cover
# even exp(-400) times the smallest stored direction, with 36 limbs
# leaving headroom for an int64-sized count and the stage significand.
_EOS_DIRECTION_UNIT = -832
_EOS_DIRECTION_LIMBS = 36
_EOS_DIRECTION_CHUNK = 4096


def _accumulate_direction_products(digits, direction, slope, exponent, *,
                              unit_exponent=_EOS_DIRECTION_UNIT):
    """Accumulate exact products of the *stored* factors times 2**exponent.

    Both factors are actual stored FP32 values. An EOS slope may be
    an approximate transcendental value; a thickness factor is an exact
    stored distance or coefficient. The binary product and sum are exact.
    Inputs are finite and masked for inactive lanes; each bank row
    receives its own group of terms (one row for a global reduction).
    """
    def unpack(x):
        bits = x.resolve_neg().contiguous().view(torch.int32).to(torch.int64)
        exp = (bits >> 23) & 255
        mantissa = ((bits & ((1 << 23) - 1))
                    | ((exp != 0).to(torch.int64) << 23))
        return mantissa, exp.clamp_min(1), bits < 0

    a, ae, sa = unpack(direction)
    b, be, sb = unpack(slope)
    product = a * b
    shift = ae + be - 300 + exponent - unit_exponent
    # A zero term has no exponent; neutralize its index as well.
    shift = torch.where(product != 0, shift, 0)
    index, offset = shift // 30, shift % 30
    mask = (1 << 30) - 1
    lo = (product & mask) << offset
    hi = (product >> 30) << offset
    sign = torch.where(sa ^ sb, -1, 1)
    rows = digits.shape[0]
    indices = (index, index + 1, index + 2)
    values = ((lo & mask) * sign,
              ((lo >> 30) | (hi & mask)) * sign,
              (hi >> 30) * sign)
    digits.scatter_add_(1, torch.cat(tuple(v.reshape(rows, -1) for v in indices), dim=-1),
                        torch.cat(tuple(v.reshape(rows, -1) for v in values), dim=-1))


def _eos_direction_group(digits, signed, direction):
    """Accumulate signed sigmoid actions without rounding each physical term."""
    for start in range(0, signed.numel(), _EOS_DIRECTION_CHUNK):
        x = signed[start:start + _EOS_DIRECTION_CHUNK]
        d = direction[start:start + _EOS_DIRECTION_CHUNK]
        finite = torch.isfinite(x) & torch.isfinite(d)
        x = torch.where(finite, x, 0.)
        d = torch.where(finite, d, 0.)
        # Preserve the nonlinear side of the native threshold. In its
        # upper branch represent sigmoid as 1-complement, not as a rounded
        # probability which may equal one and erase a signed residual.
        upper = (x >= 8.) & (x <= 20.)
        tail = (x < -80.) & (x >= -400.)
        exp_x = torch.exp(torch.where(tail, x, 0.) * 0.125)
        m, e = torch.frexp(exp_x)
        m2 = m * m
        m4 = m2 * m2
        slope = torch.where(x > 20., 1., torch.sigmoid(x))
        slope = torch.where(upper, 1., slope)
        slope = torch.where(tail, m4 * m4, slope)
        # For x < -400, even maximal finite direction and stage weight
        # yield < 2**-321 before the group mean. The omitted tail is far
        # below a representable quantum; this is not a transcendental
        # correct-rounding claim at arbitrary exact midpoints.
        slope = torch.where(x < -400., 0., slope)
        exponent = torch.where(tail, e.to(torch.int64) * 8, 0)
        _accumulate_direction_products(digits, d, slope, exponent)
        t = torch.exp(-torch.where(upper, x, 8.))
        complement = torch.where(upper, -t / (1. + t), 0.)
        _accumulate_direction_products(digits, d, complement,
                                  torch.zeros_like(exponent))
        _carry_product_digits(digits)


def _divide_direction_radix(magnitude, count):
    """Exact unsigned radix division by a positive integer divisor."""
    remainder = torch.zeros_like(magnitude[:, 0])
    quotient = torch.empty_like(magnitude)
    # Normal tensor sizes allow a full radix digit per int64 dividend.
    if count <= (1 << 33):
        for i in range(magnitude.shape[-1] - 1, -1, -1):
            dividend = (remainder << 30) | magnitude[:, i]
            q = torch.div(dividend, count, rounding_mode="floor")
            remainder = dividend - q * count
            quotient[:, i] = q
    else:
        # No artificial plate-count cap: binary division for an axis so
        # large that shifting the remainder by 30 could overflow int64.
        # Subtract half the divisor before doubling on quotient-one lanes.
        half, odd = divmod(count, 2)
        for i in range(magnitude.shape[-1] - 1, -1, -1):
            q = torch.zeros_like(remainder)
            for bit in range(29, -1, -1):
                incoming = (magnitude[:, i] >> bit) & 1
                take = ((remainder > half)
                        | ((remainder == half) & (incoming >= odd)))
                reduced = torch.where(take, remainder - half - odd, remainder)
                remainder = (reduced << 1) + incoming + take.to(torch.int64) * odd
                q = (q << 1) | take.to(torch.int64)
            quotient[:, i] = q
    return quotient, remainder != 0


@torch.no_grad()
def _balanced_eos_direction_numerator(signed, direction):
    """ADD sum plus N times the signed terminal action, before lambda/(2*N)."""
    count = signed.numel() - 1
    bank = torch.zeros((2, _EOS_DIRECTION_LIMBS), dtype=torch.int64,
                       device=signed.device)
    _eos_direction_group(bank[:1], signed[:-1], direction[:-1])
    _eos_direction_group(bank[1:], signed[-1:], direction[-1:])
    terminal, negative = _radix_magnitude(bank[1:])
    terminal = torch.where(negative[:, None], -terminal, terminal)
    # Put the ADD sum and N times the terminal action in one numerator.
    # Split the Python count into radix digits so every int64 multiply
    # fits; this preserves cancellations across the two groups.
    remaining, shift = count, 0
    while remaining:
        digit = remaining & ((1 << 30) - 1)
        bank[:1, shift:].add_(terminal[:, :_EOS_DIRECTION_LIMBS-shift] * digit)
        remaining >>= 30
        shift += 1
    numerator = bank[:1]
    _carry_product_digits(numerator)
    return numerator


@torch.no_grad()
def _recover_balanced_eos_direction(signed, direction, weight):
    """Balance and stage-scale the unrounded signed normalized product bank."""
    count = signed.numel() - 1
    numerator = _balanced_eos_direction_numerator(signed, direction)
    # Actual stored FP32 lambda/2, without an intermediate physical
    # half or count coefficient. A 24-bit significand times a carried
    # radix limb is within int64.
    wm, we = math.frexp(float(np.float32(weight)))
    numerator = numerator * int(wm * (1 << 24))
    magnitude, negative = _radix_magnitude(numerator)
    quotient, sticky = _divide_direction_radix(magnitude, count)
    rounded = _round_fp32_radix(quotient, _EOS_DIRECTION_UNIT + we - 25,
                                extra_sticky=sticky)
    bits = rounded.view(torch.int32) | (negative.to(torch.int32) << 31)
    return bits.view(torch.float32).reshape(())


def _signed_eos_direction(logits, tangent):
    return (torch.cat((logits[:-1], -logits[-1:])),
            torch.cat((tangent[:-1], -tangent[-1:])).float())


def _ordinary_eos_direction(signed, direction, weight):
    action = _softplus_jacobian_action(signed, direction)
    return (0.5 * action[:-1].mean() + 0.5 * action[-1]) * weight


def _balanced_eos_direction(logits, tangent, weight):
    """JVP of lambda/2 * (mean(softplus(ADD)) + softplus(-EOS)).

    Use the existing live Softplus action for ordinary mixed derivatives.
    The finite-value correction postpones physical rounding of signed
    terms, ADD count, half coefficient and stage weight. True nonfinite
    operands keep ordinary propagation; no finiteization or new objective.
    """
    with fp32(logits):
        signed, direction = _signed_eos_direction(logits, tangent)
        ordinary = _ordinary_eos_direction(signed, direction, weight)
        if not math.isfinite(float(np.float32(weight))):
            return ordinary
        with torch.no_grad():
            recovered = _recover_balanced_eos_direction(
                signed.detach(), direction.detach(), weight)
            finite = torch.isfinite(signed).all() & torch.isfinite(direction).all()
            value = torch.where(finite, recovered, ordinary.detach())
        if torch.is_grad_enabled() and ordinary.requires_grad:
            return _RecoveredForwardValue.apply(ordinary, value)
        return value


def _reduce_balanced_eos(logits: torch.Tensor, weight: float = 1.0):
    # The independent EOS direction/recovery is transitional until R23.
    primal, tangent = torch.autograd.forward_ad.unpack_dual(logits)
    if tangent is None:
        return _reduce_balanced_eos_primal(logits, weight)
    result = _reduce_balanced_eos_primal(primal, weight)
    direction = _balanced_eos_direction(primal, tangent, weight)
    value = torch.autograd.forward_ad.make_dual(result.value, direction)
    return _LossReduction(result.metric, value)


def _reduce_balanced_eos_primal(logits: torch.Tensor, weight: float = 1.0):
    """Detached unweighted metric and live weighted balanced BCE.

    Preserve the ordinary FP32 path. If *all* signed BCE logits are in
    the negative tail and the unweighted or weighted value is near the
    subnormal range, do not separately round the ADD mean, terminal half,
    and stage-scaled result at the physical underflow boundary.

    For x < -80, softplus(x) differs from exp(x) by far less than FP32
    relative precision. With p = max(x), factor out exp(p) and compute
    the balanced mean of exp(x-p). Keep exp(p) in binary working units
    using exp(p/4) and its mantissa/exponent. The unweighted and weighted
    results are restored independently, not by weighting a rounded metric.
    No FP64 device computation, scalar synchronization, or saved recovery
    intermediates are needed. Ordinary stage coefficients use the native
    Softplus VJP. Only when the stored ADD group coefficient is subnormal
    do we attach the joint stage/half/count VJP.
    """
    # Host-only configuration/count test; no device scalar synchronization.
    # The terminal coefficient can be normal even when the ADD coefficient
    # is subnormal. Joint arithmetic handles both without double rounding.
    joint = (torch.is_grad_enabled() and logits.requires_grad
             and 0.0 < float(np.float32(weight)) / (2 * (logits.numel() - 1))
                 < torch.finfo(torch.float32).tiny)
    source = logits.detach() if joint else logits
    # Half weights before adding protect the ordinary wide finite range.
    ordinary = (0.5 * _mean_nonnegative(fp32_softplus(source[:-1]), 0)
                + 0.5 * fp32_softplus(-source[-1]))
    live = ordinary if weight == 1.0 else ordinary * weight
    with torch.no_grad():
        signed = torch.cat((logits[:-1], -logits[-1:]))
        peak = signed.amax()
        finite_tail = torch.isfinite(signed).all() & (peak < -80.0)
        band = 4.0 * torch.finfo(torch.float32).tiny
        base_risk = finite_tail & (ordinary <= band)
        weighted_risk = finite_tail & ((live <= band) | base_risk)
        # Keep inactive rows neutral, including NaN/Inf. Work remains
        # device-local; no additional host decision per training sample.
        active = base_risk | weighted_risk
        safe = torch.where(active, signed, -80.0)
        peak = safe.amax()
        relative = torch.exp(safe - peak)
        relative_mean = 0.5 * relative[:-1].mean() + 0.5 * relative[-1]
        m, e = torch.frexp(torch.exp(peak * 0.25))
        m2 = m * m
        mantissa = (m2 * m2) * relative_mean
        exponent = e * 4
        metric = torch.where(base_risk, _eos_tail_value(mantissa, exponent, 1.0),
                             ordinary)
        if weight == 1.0:
            value = metric
        else:
            value = torch.where(weighted_risk,
                                _eos_tail_value(mantissa, exponent, weight), live)
    if joint:
        value = _StageEOSVJP.apply(value, logits, weight)
    elif torch.is_grad_enabled() and live.requires_grad:
        value = _RecoveredForwardValue.apply(live, value)
    return _LossReduction(metric, value)


def _reduce_sample_objective(terms, logits, plate_weight, eos_weight):
    """The only two formal loss components, using the selected live totals."""
    plate = _reduce_matched_plate(terms, plate_weight)
    eos = _reduce_balanced_eos(logits, eos_weight)
    return plate.value + eos.value, plate.metric, eos.metric


def _balanced_eos(logits: torch.Tensor) -> torch.Tensor:
    return _balanced_eos_values(logits)[1]


def balanced_eos_bce(eos_logits: Sequence[torch.Tensor]) -> torch.Tensor:
    """Equal weight for the ADD group and the single terminal EOS."""
    if len(eos_logits) < 2:
        raise ValueError("balanced EOS requires at least one ADD and one EOS")
    if not isinstance(eos_logits[0], torch.Tensor):
        raise ValueError("expected FP32 EOS logits")
    for logit in eos_logits:
        validate_eos_logit(logit, eos_logits[0].device)
    with fp32(eos_logits[0]):
        return _balanced_eos(_eos_vector(eos_logits))


def sample_training_loss(model, points: torch.Tensor, point_mask: torch.Tensor,
                         target_plates: Plate, *, amp: str, h0: float,
                         effective_loss: Mapping[str, float],
                         pair_chunk: int = DEFAULT_PAIR_CHUNK) -> SampleLoss:
    """One sample's only formal objective (DESIGN §6.1).

    `effective_loss` is StageConfig.effective_loss: beta and the two loss
    weights already include stage multipliers. The caller controls train/
    freeze modes, runtime configuration and backward/optimizer lifecycle.
    `h0` comes from the run's database metadata, never the current sample.

    N determines only the loop length. Neither targets nor the EOS decision
    feed back into the model. The terminal candidate is not an ADD.
    """
    target_plates.validate_shapes(device=points.device)
    n = target_plates.center.shape[0]
    if n < 1:
        raise ValueError("training requires at least one reference plate")
    if (points.ndim != 3 or points.shape[0] != 1 or points.shape[-1] != 3
            or points.dtype != torch.float32 or point_mask.shape != points.shape[:2]
            or point_mask.dtype != torch.bool or point_mask.device != points.device):
        raise ValueError("expected one FP32 [1,M,3] sample, bool mask and FP32 targets on one device")
    if amp not in ("fp32", "bf16"):
        raise ValueError("amp must be fp32 or bf16")
    beta, h0, thickness_weight = _cost_parameters(
        effective_loss["smooth_l1_beta"], h0, effective_loss["thickness_weight"])
    lambda_plate = require_fp32_scalar(effective_loss["plate"], "effective loss.plate",
                                       positive=True)
    lambda_eos = require_fp32_scalar(effective_loss["eos"], "effective loss.eos",
                                     positive=True)

    pred_plates, pred_raw, eos_logits = [], [], []
    # A fresh autocast scope for exactly one encode and all N+1 steps.
    # The same implementation also runs small CPU diagnostics.
    with sample_autocast(points, amp):
        with phase("train.encode"):
            memory = model.encode(points, point_mask)
            state = model.init_decode_state(memory)
        with phase("train.decode"):
            prev = None
            for t in range(n + 1):
                with phase("train.decode_step"):
                    out, state = model.decode_step(memory, state, prev_plate=prev)
                eos_logits.append(out.eos_logits)
                if t < n:
                    prev = out.plate
                    pred_plates.append(prev)
                    pred_raw.append(out.geometry_raw)
    # Do not inspect terminal geometry: even a non-finite unused terminal
    # candidate is not an ADD. Every EOS logit is checked, including t=N.
    with phase("train.finite_sync", device_time=False):
        require_finite_predictions(pred_raw, pred_plates, eos_logits, device=points.device)
    # Drop the outer references to the final cache and unused terminal head.
    # The autograd graph still owns everything needed by the actual losses.
    del memory, state, out, prev, pred_raw

    with fp32(points):
        pred = stack_plates(pred_plates)
        del pred_plates
        with phase("train.match"):
            match = _match_plate_set(
                pred, target_plates, beta, h0, thickness_weight,
                pair_chunk=pair_chunk)
        with phase("train.loss_reduce"):
            terms = match.terms
            logits = _eos_vector(eos_logits)
            loss, plate_loss, eos_loss = _reduce_sample_objective(
                terms, logits, lambda_plate, lambda_eos)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("non-finite training loss")
            if not loss.requires_grad:
                raise RuntimeError("training loss has no gradient path")

            # Metrics are sample means, not plate-count-weighted window means.
            # The fixed 0-logit logging threshold does not affect the loss.
            with torch.no_grad():
                metrics = {
                    "loss": loss.detach(),
                    "loss_plate": plate_loss.detach(),
                    "loss_eos": eos_loss.detach(),
                    "corner_loss": _mean_nonnegative(terms.corner.detach(), 0),
                    "weighted_thickness_loss": _mean_nonnegative(terms.weighted_thickness.detach(), 0),
                    "thickness_mae_normalized": _mean_nonnegative(terms.thickness_mae_normalized.detach(), 0),
                    "add_accuracy": (logits[:-1] < 0).float().mean(),
                    "eos_accuracy": (logits[-1] >= 0).float(),
                }
    return SampleLoss(loss, metrics)
