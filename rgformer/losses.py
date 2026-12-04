"""FP32 unordered plate supervision and balanced EOS (DESIGN §5, §6.1).

The assignment is a discrete, per-sample CPU decision. Both its detached
cost matrix and the differentiable matched costs use the same 4x4 corner
distance kernel and D4 reduction. No geometric auxiliary targets are used.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from .components import fp32_softplus, _softplus_jacobian_action
from ._fp32_words import (_exact_six_product_sum, _exact_four_term_sum, _carry_product_digits,
                          _radix_magnitude, _round_fp32_radix)
from .measurement import phase
from .numeric_contract import require_fp32_scalar
from .geometry import (D4_PERMUTATIONS, MIDPLANE_CORNER_SIGNS, Plate, midplane_corners,
                       require_finite_predictions, stack_plates, take_plates,
                       spatial_norm_half_units, _scaled_norm_parts, _norm_vjp)


# Internal scratch-space budget (plate pairs, not a plate-count limit).
# The N x N assignment matrix itself is required by the Hungarian solver.
DEFAULT_PAIR_CHUNK = 8192

# Keep the original single-transfer path for small matrices. For larger
# assignments, write the exact FP32 cost tiles to the host solver's
# contiguous float64 matrix, avoiding a second full matrix on the device.
# This threshold is a workspace policy, not a limit on the plate count.
_HOST_ASSIGNMENT_MIN_PAIRS = 512 * 512
_HOST_ASSIGNMENT_CHECK_PAIRS = 1 << 20


class _PlateCostFields(NamedTuple):
    corner: torch.Tensor
    weighted_thickness: torch.Tensor
    thickness_mae_normalized: torch.Tensor


class PlateCostTerms(_PlateCostFields):
    """Three public component tensors, with an optional joint forward value.

    The separately rounded components remain useful diagnostics. In the
    tiny joint-cost band their sum need not equal the correctly scaled
    combined objective. Keep that detached numerical value separately;
    the live sum of the same components still defines the gradient.

    Ordinary tuple construction, unpacking and field replacement keep
    their original three-field semantics. A general _replace must not
    carry a stale recovery to changed values. The internal thickness
    detach below explicitly preserves it because only the VJP changes.
    With simultaneous actual geometry/thickness duals, a separate private
    selected-geometry workspace permits one rounding of the total JVP.
    It is not a public field and is never carried into replacement tuples.
    """

    def __new__(cls, corner, weighted_thickness, thickness_mae_normalized, *,
                _recovered_total=None):
        terms = super().__new__(cls, corner, weighted_thickness,
                                thickness_mae_normalized)
        if _recovered_total is not None:
            terms._recovered_total = _recovered_total.detach()
        return terms

    @property
    def total(self) -> torch.Tensor:
        live = self.corner + self.weighted_thickness
        recovered = getattr(self, "_recovered_total", None)
        parameters = getattr(self, "_joint_pair_parameters", None)
        if recovered is None and parameters is None:
            return live
        # The selected numerical value has no derivative. no_grad is not
        # a forward-AD barrier: keep the live primal graph and compute the
        # joint physical direction before either component is rounded.
        ad = torch.autograd.forward_ad
        primal, tangent = ad.unpack_dual(live)
        if recovered is None:
            value = primal
        elif torch.is_grad_enabled() and primal.requires_grad:
            value = _RecoveredForwardValue.apply(primal, recovered)
        else:
            value = recovered
        if tangent is not None:
            # Metadata is private to this live matched call. Require both
            # actual duals: a tuple replacement, detach or expired dual
            # level must not resurrect a direction.
            if parameters is not None:
                _, corner_tangent = ad.unpack_dual(self.corner)
                _, thickness_tangent = ad.unpack_dual(self.weighted_thickness)
                distance, physical = ad.unpack_dual(self.thickness_mae_normalized)
                if (corner_tangent is not None and thickness_tangent is not None
                        and physical is not None):
                    tangent = _joint_plate_pair_direction(
                        self._corner_direction, distance, physical, tangent, *parameters)
            value = ad.make_dual(value, tangent)
        return value

    def _detach_weighted_thickness(self):
        return PlateCostTerms(
            self.corner, self.weighted_thickness.detach(),
            self.thickness_mae_normalized,
            _recovered_total=getattr(self, "_recovered_total", None))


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
    target.validate_shapes()
    n, m = pred.center.shape[0], target.center.shape[0]
    if n == 0 or m == 0:
        raise ValueError("plate supervision requires nonempty predictions and targets")
    if pred.center.device != target.center.device:
        raise ValueError("predicted and target plates must be on the same device")
    if matched and n != m:
        raise ValueError("one-to-one plate supervision requires equal plate counts")
    return n, m


def _d4_indices(device: torch.device):
    return (torch.arange(4, device=device, dtype=torch.long),
            torch.tensor(D4_PERMUTATIONS, device=device, dtype=torch.long))


def _rho_forward(distance: torch.Tensor, beta_t: torch.Tensor) -> torch.Tensor:
    """Original stable FP32 radial SmoothL1 forward."""
    small = distance < beta_t
    x = torch.where(small, distance, 0.0)
    quadratic = x * (0.5 * (x / beta_t))
    linear = distance - 0.5 * beta_t
    return torch.where(small, quadratic, linear)


def _quadratic_vjp(x: torch.Tensor, beta: torch.Tensor,
                   upstream: torch.Tensor) -> torch.Tensor:
    """Evaluate upstream*x/beta, including very small nonzero slopes.

    Normally form the bounded slope before multiplying by the incoming
    gradient. If the slope itself is subnormal (or rounded to zero),
    exponent arithmetic postpones that rounding until the final product.
    The inactive fallback lanes use x=beta and upstream=0, so the extra
    arithmetic has no contribution. No device-to-host branch is needed.
    """
    slope = x / beta
    tiny = (x != 0) & (slope.abs() < torch.finfo(torch.float32).tiny)
    xm, xe = torch.frexp(torch.where(tiny, x, beta))
    gm, ge = torch.frexp(upstream.masked_fill(~tiny, 0))
    bm, be = torch.frexp(beta)
    mantissa = (xm * gm) / bm
    exponent = xe + ge - be
    # In a tiny-slope lane a finite FP32 upstream gives an exponent at
    # most a few units above zero. Split off a normal power of two so
    # ldexp does not round a subnormal *scale* before multiplying by the
    # mantissa. Values below final FP32 representability may still be zero.
    tail = exponent.clamp(-126, 0)
    recovered = torch.ldexp(torch.ldexp(mantissa, exponent - tail), tail)
    return torch.where(tiny, recovered, upstream * slope)


class _RadialSmoothL1(torch.autograd.Function):
    """Analytic radial derivative, not the VJP of forward factorization."""

    @staticmethod
    def forward(ctx, distance, beta_t):
        ctx.save_for_backward(distance, beta_t)
        return _rho_forward(distance, beta_t)

    @staticmethod
    def backward(ctx, grad_output):
        distance, beta_t = ctx.saved_tensors
        with torch.autocast(device_type=distance.device.type, enabled=False):
            small = distance < beta_t
            x = distance.masked_fill(~small, 0)
            upstream = grad_output.masked_fill(~small, 0)
            quadratic = _quadratic_vjp(x, beta_t, upstream)
            return torch.where(small, quadratic, grad_output), None


def _rho(distance: torch.Tensor, beta: float) -> torch.Tensor:
    """Radial SmoothL1 for nonnegative FP32 distances.

    Keep the stable forward x*(x/beta)/2, with the inactive quadratic
    branch masked before division. Its factorized floating-point VJP is
    not reliable for extreme inputs: half-products may round away a
    representable derivative. The analytic derivative is x/beta below
    beta and 1 otherwise, including the continuous slope at beta.
    """
    beta_t = distance.new_tensor(beta)
    if torch.is_grad_enabled() and distance.requires_grad:
        return _RadialSmoothL1.apply(distance, beta_t)
    return _rho_forward(distance, beta_t)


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


def _thickness_binary_parts(distance, beta, h0, weight, recover):
    """Binary units for the actual stored FP32 ratio and coefficients.

    Only finite selected lanes enter the alternate calculation. No
    normalized ratio or squared ratio is materialized in original units.
    The branch comparison also works for ratios outside FP32 range.
    """
    dm, de = torch.frexp(distance.masked_fill(~recover, 0.))
    hm, he = torch.frexp(h0)
    bm, be = torch.frexp(beta)
    wm, we = torch.frexp(weight)
    rm, adjust = torch.frexp(dm / hm)
    re = de - he + adjust
    small = (rm == 0) | (re < be) | ((re == be) & (rm < bm))
    return rm, re, bm, be, hm, he, wm, we, small


def _weighted_thickness_forward(distance, beta, h0, weight):
    """Evaluate w*rho_beta(distance/h0) without a false range failure."""
    ratio = distance / h0
    radial = _rho_forward(ratio, beta)
    ordinary = weight * radial
    tiny = torch.finfo(torch.float32).tiny
    recover = (torch.isfinite(distance) & (distance > 0)
               & ((ratio < tiny) | ~torch.isfinite(ratio)
                  | (radial < tiny) | ~torch.isfinite(radial)
                  | ~torch.isfinite(ordinary)))
    mantissa, exponent = _weighted_thickness_binary_value(
        distance, beta, h0, weight, recover)
    alternate = _restore_fp32_units(mantissa, exponent)
    return torch.where(recover, alternate, ordinary)


def _weighted_thickness_binary_value(distance, beta, h0, weight, recover):
    """Unrounded weighted radial term as FP32 mantissa and binary exponent.

    Used both for the physical thickness cost's range repair and for the
    selected stage-only workspace. Inactive lanes represent zero.
    """
    rm, re, bm, be, _, _, wm, we, small = _thickness_binary_parts(
        distance, beta, h0, weight, recover)

    # Quadratic: w*r^2/(2*beta). Linear: w*r*(1-beta/(2*r)).
    # The latter correction is at most 1/2. A shift below -126 cannot
    # affect the FP32 subtraction from one. Neutralize the quadratic
    # lanes before division, including zero distance and unused lanes.
    quad_m = (0.5 * wm * rm * rm) / bm
    quad_e = we + 2 * re - be
    correction = torch.ldexp(
        0.5 * bm / rm.masked_fill(small, 1.),
        (be - re).masked_fill(small, 0).clamp(-126, 2))
    linear_m = wm * rm * (1. - correction)
    linear_e = we + re
    return (torch.where(small, quad_m, linear_m),
            torch.where(small, quad_e, linear_e))


class _WeightedThicknessRho(torch.autograd.Function):
    """Analytic VJP of the *whole* weighted normalized thickness cost.

    The ordinary expression uses the original FP32 operations. A finite
    upstream can overflow or underflow when multiplied by the weight or
    the radial slope, before division by h0 recovers the actual gradient.
    Keep those products and quotients in binary units until the result.
    """

    @staticmethod
    def forward(ctx, distance, beta, h0, weight):
        ctx.save_for_backward(distance, beta, h0, weight)
        return _weighted_thickness_forward(distance, beta, h0, weight)

    @staticmethod
    def backward(ctx, grad_output):
        distance, beta, h0, weight = ctx.saved_tensors
        return (_weighted_thickness_action(distance, beta, h0, weight, grad_output),
                None, None, None)


def _weighted_thickness_action(distance, beta, h0, weight, direction):
    """Analytic scalar Jacobian action shared by the original VJP and JVP.

    For finite stored directions, keep w*direction/h0 and the normalized
    radial slope in binary units when a physical intermediate loses range.
    The arithmetic and the continuous linear/quadratic branch are exactly
    those of the established thickness VJP; do not differentiate the
    detached numerical value recovery.
    """
    with torch.autocast(device_type=distance.device.type, enabled=False):
        ratio = distance / h0
        small = ratio < beta
        slope = torch.where(small, ratio.masked_fill(~small, 0.) / beta, 1.)
        weighted = direction * weight
        radial = weighted * slope
        ordinary = radial / h0
        tiny = torch.finfo(torch.float32).tiny
        recover = (torch.isfinite(distance) & torch.isfinite(direction)
                   & ((~torch.isfinite(ratio))
                      | ((distance > 0) & ((ratio < tiny) | (slope < tiny)))
                      | (~torch.isfinite(weighted)) | (~torch.isfinite(radial))
                      | ((direction != 0) & (weighted.abs() < tiny))
                      | ((distance > 0) & (direction != 0)
                         & (radial.abs() < tiny))
                      | (~torch.isfinite(ordinary))))
        rm, re, bm, be, hm, he, wm, we, small = _thickness_binary_parts(
            distance, beta, h0, weight, recover)
        gm, ge = torch.frexp(direction.masked_fill(~recover, 0.))
        # g*w/h0 times min(distance/(h0*beta), 1).
        # All nonzero mantissas have ordinary magnitude; no reciprocal
        # h0, weighted upstream or tiny slope is rounded separately.
        base_m = gm * wm / hm
        base_e = ge + we - he
        alternate = _restore_fp32_units(
            torch.where(small, base_m * rm / bm, base_m),
            torch.where(small, base_e + re - be, base_e))
        return torch.where(recover, alternate, ordinary)


def _weighted_thickness_rho(distance: torch.Tensor, beta: float, h0: float,
                            weight: float) -> torch.Tensor:
    """Shared FP32 thickness term for matching and differentiable recompute.

    Positive scalars have already passed _cost_parameters. The disabled
    term is handled by its caller; this helper never evaluates weight=0.
    """
    primal, tangent = torch.autograd.forward_ad.unpack_dual(distance)
    b, h, w = (primal.new_tensor(v) for v in (beta, h0, weight))
    if torch.is_grad_enabled() and primal.requires_grad:
        value = _WeightedThicknessRho.apply(primal, b, h, w)
    else:
        value = _weighted_thickness_forward(primal, b, h, w)
    if tangent is None:
        return value
    direction = _weighted_thickness_action(primal, b, h, w, tangent)
    return torch.autograd.forward_ad.make_dual(value, direction)


def _scaled_nonnegative_mean(values: torch.Tensor, dim: int, *,
                             opposite_pairs: bool = False) -> torch.Tensor:
    """FP32 nonnegative mean, optionally invariant to cyclic D4 reindexing."""
    count = values.shape[dim]
    # At this conservative threshold, even FP32 reduction rounding has
    # ample headroom. Scale only the affected reduction, not other rows.
    # A power of two preserves the significand of normal FP32 terms.
    high = torch.amax(values.detach(), dim=dim, keepdim=True) > (
        torch.finfo(torch.float32).max / (2 * count))
    factor = float(1 << (count - 1).bit_length())
    scale = 1.0 + high.to(dtype=values.dtype) * (factor - 1.0)
    scaled = values / scale
    if opposite_pairs:
        # The four terms follow the *prediction's* cyclic corner order.
        # Every D4 reindexing either swaps members of an opposite pair or
        # swaps the two pairs. Both operations preserve the finite FP32
        # sum, unlike a generic reduction whose grouping depends on order.
        # Keep the same overflow protection, and apply the net mean scale
        # once. With four terms scale is 1 or 4, so the final multiplier
        # is exactly 1/4 or 1. No sort, new permutation or extra matching.
        a, b, c, d = scaled.unbind(dim)
        return ((a + c) + (b + d)) * (scale.squeeze(dim) * 0.25)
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
        with torch.autocast(device_type=grad_output.device.type, enabled=False):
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



def _corner_mean_in_original_units(values, half_units):
    """Four radial terms per D4 candidate; restore units only after mean."""
    # In a wide candidate, every term is in common half units. A finite
    # norm of a three-component FP32 vector is at most sqrt(3)*FP32_MAX;
    # hence each half term is representable. Ordinary candidates keep
    # their original units and the same mathematical mean. The final mean
    # can still legitimately overflow and is not clipped.
    wide = half_units.any(dim=-1, keepdim=True)
    common_values = torch.where(wide & ~half_units, values * 0.5, values)
    # Unit selection and the scale are permutation invariant; pair
    # opposite corners after converting to common units. The analytic
    # _MixedUnitCornerMean VJP below is still g/4 or g/2 per input.
    mean = _scaled_nonnegative_mean(common_values, -1, opposite_pairs=True)
    return torch.where(wide.squeeze(-1), mean * 2., mean)


class _MixedUnitCornerMean(torch.autograd.Function):
    """The mathematical mean VJP, not a derivative of the unit changes."""

    @staticmethod
    def forward(ctx, values, half_units):
        ctx.save_for_backward(half_units)
        return _corner_mean_in_original_units(values, half_units)

    @staticmethod
    def backward(ctx, grad_output):
        half_units, = ctx.saved_tensors
        with torch.autocast(device_type=grad_output.device.type, enabled=False):
            g = grad_output.unsqueeze(-1)
            # Avoid multiplying g by 2 before dividing by the four
            # corners: that can overflow for an otherwise finite VJP.
            # The half-unit norm's VJP restores the remaining factor 1/2.
            return torch.where(half_units, g * 0.5, g * 0.25), None


# In this band the rounded norm can have very few significant bits.
# Above the beta cutoff, every quadratic value in the band rounds to
# zero even before the corner mean; the detached matrix need not perform
# additional work. The live VJP can still be representable.
_TINY_CORNER_UNIT = 2.0 ** -126
_TINY_CORNER_BAND = 2.0 ** -125
_TINY_CORNER_FORWARD_BETA = 2.0 ** -100


def _tiny_corner_mask(delta, distance, half_units):
    return ((distance < _TINY_CORNER_BAND) & ~half_units
            & (delta != 0).any(dim=-1))


def _tiny_corner_work(delta, active, beta):
    """Normal working units for finite nonzero near-subnormal vectors."""
    x = delta.masked_fill(~active[..., None], 0.0)
    work = x / _TINY_CORNER_UNIT
    # On active rows each coordinate has magnitude < 2 and every
    # nonzero stored coordinate is at least 2**-23 in these units.
    # A large beta is necessarily on the quadratic branch; capping the
    # comparison value above the entire band avoids overflowing beta/u.
    beta_units = min(float(np.float32(beta)) / _TINY_CORNER_UNIT, 4.0)
    return x, work, beta_units


def _tiny_corner_forward(delta, active, beta):
    """Evaluate rho of the unrounded length in common binary units.

    In the quadratic region use sum(x_i**2)/(2*beta), not a rounded
    physical norm followed by a square. In the linear region subtract
    half beta in work units before restoring the physical result.
    """
    _, work, beta_units = _tiny_corner_work(delta, active, beta)
    squares = work.square().sum(dim=-1)
    length = squares.sqrt()
    bm, be = math.frexp(float(np.float32(beta)))
    quadratic = _restore_fp32_units(
        squares / (2.0 * bm),
        torch.full_like(squares, -252 - be, dtype=torch.int32))
    linear = (length - 0.5 * beta_units) * _TINY_CORNER_UNIT
    return torch.where(length < beta_units, quadratic, linear)


def _tiny_corner_vjp(delta, active, beta, upstream):
    """Physical radial VJP without a rounded subnormal norm or slope."""
    x, work, beta_units = _tiny_corner_work(delta, active, beta)
    length = torch.linalg.vector_norm(work, dim=-1, keepdim=True)
    small = length < beta_units
    g = upstream.masked_fill(~active[..., None], 0.0)
    beta_t = x.new_tensor(beta)
    # d rho(||x||)/dx = x/beta in the quadratic region, including
    # the origin. No norm or unit direction is needed for that branch.
    quad = _quadratic_vjp(x.masked_fill(~small, 0.0), beta_t,
                          g.expand_as(x).masked_fill(~small, 0.0))
    direction = work / length.masked_fill(length == 0, 1.0)
    return torch.where(small, quad, g * direction)


class _TinyCornerRadial(torch.autograd.Function):
    """Replace only selected values and VJPs; preserve ordinary live graph."""

    @staticmethod
    def forward(ctx, delta, radial, active, beta):
        ctx.save_for_backward(delta, active)
        ctx.beta = beta
        if beta > _TINY_CORNER_FORWARD_BETA:
            return radial
        return torch.where(active, _tiny_corner_forward(delta, active, beta), radial)

    @staticmethod
    def backward(ctx, grad_output):
        delta, active = ctx.saved_tensors
        with torch.autocast(device_type=delta.device.type, enabled=False):
            grad = _tiny_corner_vjp(delta, active, ctx.beta, grad_output[..., None])
            return grad, grad_output.masked_fill(active, 0.0), None, None


def _radial_corner_terms(delta, beta):
    """The same FP32 radial cost and numerical units for every corner."""
    distance, half_units = spatial_norm_half_units(delta)
    # A finite norm that overflowed FP32 necessarily lies in the linear
    # segment (beta itself is representable). In half units the radial
    # cost is distance/2 - beta/4, including the actual beta correction.
    radial = torch.where(half_units, distance - 0.25 * beta, _rho(distance, beta))
    live = torch.is_grad_enabled() and delta.requires_grad
    if live or beta <= _TINY_CORNER_FORWARD_BETA:
        with torch.no_grad():
            active = _tiny_corner_mask(delta, distance, half_units)
        if live:
            radial = _TinyCornerRadial.apply(delta, radial, active, beta)
        else:
            radial = torch.where(active, _tiny_corner_forward(delta, active, beta), radial)
    return radial, half_units


def _gather_d4_corners(delta, selection, corner_indices, permutations):
    """Read the four chosen live vectors, without a full radial backward graph."""
    shape = delta.shape[:-3]
    flat = delta.reshape(-1, 4, 4, 3)
    columns = permutations[selection.reshape(-1)]
    rows = torch.arange(flat.shape[0], device=delta.device)[:, None]
    return flat[rows, corner_indices, columns, :].reshape(*shape, 4, 3)


# A near-subnormal four-corner mean can lose a full FP32 quantum if
# each radial term is rounded in physical units before averaging.
# The band selects numerical work, not a tolerance or a matching rule.
_CORNER_MEAN_REPAIR_BAND = 2.0 ** -125
_CORNER_MEAN_REPAIR_CHUNK = 4096


def _corner_radial_work_units(delta, beta, *, unit_exponent=-126):
    """Four finite corner vectors -> rho in the specified binary unit.

    Selected rows have a tiny physical radial mean, not necessarily a tiny radius:
    with an ordinary beta, the quadratic penalty can be subnormal even
    when all coordinates and the norm are normal. Normalize each vector
    with a power of two, retain its squared radius for the quadratic
    branch, and postpone physical-unit rounding until after the mean.
    """
    # A normal binary scale also covers nonzero subnormal coordinates;
    # their smallest nonzero work coordinate is at least 2**-23.
    scale_exponent = torch.frexp(delta.abs().amax(dim=-1)).exponent.clamp_min(-126)
    work = _restore_fp32_units(delta, -scale_exponent[..., None])
    squares = work.square().sum(dim=-1)
    length = squares.sqrt()
    bm, be = math.frexp(float(np.float32(beta)))
    lm, le = torch.frexp(length)
    radius_exponent = le + scale_exponent
    quadratic = ((length == 0.) | (radius_exponent < be)
                 | ((radius_exponent == be) & (lm < bm)))

    # Inactive lanes are neutral before restoring their exponents. A
    # perfectly ordinary radius in the quadratic branch can overflow
    # if converted directly to the tiny radial working unit.
    quad = _restore_fp32_units(
        squares.masked_fill(~quadratic, 0.) / (2.0 * bm),
        2 * scale_exponent - be - unit_exponent)
    beta_work = _restore_fp32_units(
        torch.full_like(length, bm).masked_fill(quadratic, 0.),
        be - scale_exponent)
    linear = _restore_fp32_units(
        length.masked_fill(quadratic, 0.) - 0.5 * beta_work,
        scale_exponent - unit_exponent)
    return torch.where(quadratic, quad, linear)


class _JointThicknessInputs(NamedTuple):
    distance: torch.Tensor
    physical: torch.Tensor
    h0: float
    weight: float


class _D4CostSelection(NamedTuple):
    values: torch.Tensor
    indices: torch.Tensor
    joint_total: torch.Tensor | None = None


@torch.no_grad()
def _repair_tiny_d4_means(delta, means, beta, corner_indices, permutations,
                         joint_thickness: _JointThicknessInputs | None = None):
    """Restore a tiny candidate's four-term mean with one physical rounding.

    `delta` is the existing corrected [..,4,4,3] corner geometry. Do not
    create a dense [...,8,4,3] tensor or run new geometry arithmetic on
    ordinary candidates. Compact original pair/permutation indices;
    each work block is bounded independently of the caller's pair tile.
    Nonfinite vectors (including extended-range sentinels) are not
    eligible. Exact all-zero candidates already have the correct corner
    value.

    If thickness supervision is enabled, reuse these same compact
    candidates and their unrounded corner means. Combine a tiny positive
    thickness cost in the same normal working units *before* the final
    physical FP32 rounding. The optional workspace stores only detached
    combined candidate values; a negative sentinel means no recovery.
    There is no second candidate compaction or extra device-host sync.
    """
    flat = delta.reshape(-1, 4, 4, 3)
    values = means.reshape(-1, permutations.shape[0])
    candidates = ((values < _CORNER_MEAN_REPAIR_BAND)
                  & (values >= 0.)).nonzero(as_tuple=True)
    joint_values = None
    if joint_thickness is not None and candidates[0].numel():
        # Work once per plate pair, not once per D4 permutation. All
        # inactive values are neutral; the original nonfinite costs
        # remain on the ordinary path.
        distance = joint_thickness.distance.reshape(-1)
        physical = joint_thickness.physical.reshape(-1)
        valid_h = (torch.isfinite(distance) & (distance > 0.)
                   & (physical >= 0.) & (physical < _CORNER_MEAN_REPAIR_BAND)
                   & ((values >= 0.) & (values < _CORNER_MEAN_REPAIR_BAND)).any(-1))
        b, h, w = (distance.new_tensor(v) for v in
                   (beta, joint_thickness.h0, joint_thickness.weight))
        hm, he = _weighted_thickness_binary_value(distance, b, h, w, valid_h)
        h_work = _restore_fp32_units(hm, he + 126)
        valid_h &= torch.isfinite(h_work) & (h_work > 0.)
        h_work = h_work.masked_fill(~valid_h, 0.)
        joint_values = values.new_full(values.shape, -1.)
    # `means` is a fresh, detached reduction buffer, owned by the caller.
    for start in range(0, candidates[0].numel(), _CORNER_MEAN_REPAIR_CHUNK):
        pair, perm = (ids[start:start + _CORNER_MEAN_REPAIR_CHUNK]
                      for ids in candidates)
        vectors = flat[pair[:, None], corner_indices, permutations[perm]]
        finite = torch.isfinite(vectors).all(dim=(-2, -1))
        nonzero = (vectors != 0.).any(dim=(-2, -1))
        valid = finite & nonzero
        radial = _corner_radial_work_units(
            vectors.masked_fill(~valid[:, None, None], 0.), beta)
        # Preserve the existing opposite-pair D4 invariant grouping.
        a, b, c, d = radial.unbind(-1)
        mean_work = ((a + c) + (b + d)) * 0.25
        corrected = mean_work * _TINY_CORNER_UNIT
        # A correction may not replace a finite cost with an arithmetic
        # failure of the recovery path.
        valid &= torch.isfinite(corrected)
        values[pair, perm] = torch.where(valid, corrected, values[pair, perm])
        if joint_values is not None:
            combined = (mean_work + h_work[pair]) * _TINY_CORNER_UNIT
            joint_valid = (valid & (mean_work > 0.)
                           & (corrected < _CORNER_MEAN_REPAIR_BAND)
                           & valid_h[pair] & torch.isfinite(combined))
            joint_values[pair, perm] = torch.where(joint_valid, combined, -1.)
    return values.reshape_as(means), (None if joint_values is None
                                     else joint_values.reshape_as(means))


@torch.no_grad()
def _select_d4_mean(means, joint_values, joint_thickness):
    """Keep the corner minimum; resolve its rounded ties by joint cost.

    Thickness is permutation-independent. For a strict stored corner
    minimum the old D4 selection is unchanged. If tiny corner costs
    tie, their jointly rounded sums can distinguish them. Select the
    lowest complete cost within that tie, keeping the first minimum
    when the complete costs also tie. Nonfinite cases retain the old
    selection and propagate their original value.
    """
    best = means.min(dim=-1)
    if joint_values is None:
        return _D4CostSelection(best.values, best.indices)
    physical_h = joint_thickness.physical
    ordinary = best.values + physical_h
    # All candidates tied at the stored corner minimum have the same
    # ordinary total. Reuse the owned, detached recovery workspace
    # instead of allocating several more [pairs,8] floating buffers.
    torch.where(joint_values >= 0., joint_values, ordinary.unsqueeze(-1),
                out=joint_values)
    joint_values.masked_fill_(means != best.values.unsqueeze(-1), float("inf"))
    joint_best = joint_values.min(dim=-1)
    # A strictly ordered ordinary corner row needs no new permutation.
    # In an exact stored tie, the smallest complete value is the correct
    # representable cost; the same chosen index drives live recompute.
    finite = (torch.isfinite(best.values) & torch.isfinite(physical_h)
              & torch.isfinite(joint_best.values))
    index = torch.where(finite, joint_best.indices, best.indices)
    total = torch.where(finite, joint_best.values, ordinary)
    return _D4CostSelection(best.values, index, total)


# Keep potentially restorable unweighted costs in normal working units.
# Even the smallest positive cost that could yield a nonzero FP32
# result after the largest finite stage coefficient is about 2**-278;
# relative to 2**-160 it lies within the normal FP32 range. This unit
# belongs only to the stage workspace, not the matrix or public costs.
_STAGE_PLATE_UNIT_EXPONENT = -160


class _TermStageUnits(NamedTuple):
    valid: torch.Tensor
    value: torch.Tensor


class _SelectedCornerVJP(NamedTuple):
    """The original live D4 selection, only for the joint stage VJP."""
    delta: torch.Tensor
    beta: float
    scaled: torch.Tensor | None = None
    wide: torch.Tensor | None = None


class _PlateStageUnits(NamedTuple):
    corner: _TermStageUnits | None
    thickness: _TermStageUnits | None
    corner_vjp: _SelectedCornerVJP | None = None
    total_candidate: bool = False


class _CornerCost(NamedTuple):
    value: torch.Tensor
    stage_units: _TermStageUnits | None
    stage_vjp: _SelectedCornerVJP | None = None
    joint_total: torch.Tensor | None = None
    selection: torch.Tensor | None = None


class _SelectedCornerDirection(NamedTuple):
    """The fixed D4 physical vector and its stored physical tangent."""
    vector: torch.Tensor
    tangent: torch.Tensor
    beta: float
    wide: torch.Tensor | None = None


@torch.no_grad()
def _selected_corner_stage_units(chosen, physical, beta):
    """Only the selected D4 permutation, in detached stage working units.

    A matrix tie remains a tie in the original stored FP32 costs; this
    workspace cannot change the assignment, permutation or their VJP.
    Use the already corrected live corner differences, not new geometry.
    """
    valid = ((physical >= 0.) & (physical < _CORNER_MEAN_REPAIR_BAND)
             & torch.isfinite(chosen).all(dim=(-2, -1)))
    radial = _corner_radial_work_units(
        chosen.masked_fill(~valid[..., None, None], 0.), beta,
        unit_exponent=_STAGE_PLATE_UNIT_EXPONENT)
    a, b, c, d = radial.unbind(-1)
    mean = ((a + c) + (b + d)) * 0.25
    valid &= torch.isfinite(mean)
    return _TermStageUnits(valid, mean.masked_fill(~valid, 0.))


@torch.no_grad()
def _selected_thickness_stage_units(distance, physical, beta, h0, weight):
    """Keep a selected tiny thickness penalty before physical rounding.

    `distance` is the original stored FP32 absolute thickness difference;
    the public matching cost and its analytic VJP remain unchanged.
    A disabled term is never evaluated by this helper. Only finite,
    positive differences with a finite tiny physical cost are eligible.
    """
    valid = (torch.isfinite(distance) & (distance > 0.)
             & (physical >= 0.) & (physical < _CORNER_MEAN_REPAIR_BAND))
    b, h, w = (distance.new_tensor(v) for v in (beta, h0, weight))
    mantissa, exponent = _weighted_thickness_binary_value(
        distance, b, h, w, valid)
    working = _restore_fp32_units(
        mantissa, exponent - _STAGE_PLATE_UNIT_EXPONENT)
    valid &= torch.isfinite(working) & (working >= 0.)
    return _TermStageUnits(valid, working.masked_fill(~valid, 0.))


def _d4_corner_result(delta, beta, corner_indices, permutations, *,
                      collect_stage_units=False, collect_stage_vjp=False,
                      joint_thickness=None, collect_direction=False):
    """Select the exact D4 minimum; differentiate only its four corners.

    The discrete permutation has no derivative (DESIGN §5.3). Keep the
    complete 4x4 selection, original opposite-pair reduction, range units
    and first-minimum tie rule, but do not retain radial/norm autograd
    state for the twelve unselected corner pairs. This applies only to
    matched differentiable recompute; detached matrix construction still
    executes exactly the original numerical work.
    """
    with torch.no_grad():
        radial, half_units = _radial_corner_terms(delta, beta)
        selected = radial[..., corner_indices, permutations]
        units = half_units[..., corner_indices, permutations]
        means = _corner_mean_in_original_units(selected, units)
        means, joint_values = _repair_tiny_d4_means(
            delta, means, beta, corner_indices, permutations, joint_thickness)
        best = _select_d4_mean(means, joint_values, joint_thickness)
        del joint_values
    selection = best.indices if collect_direction else None
    live_required = torch.is_grad_enabled() and delta.requires_grad
    if not live_required and not collect_stage_units:
        return _CornerCost(best.values, None, joint_total=best.joint_total, selection=selection)
    del radial, half_units, selected, units, means

    # The permutation belongs to the original live relative-corner
    # difference, including its cancellation correction. Advanced indexing
    # saves indices rather than a second copy of the full delta for its VJP.
    # Reshape just the leading pair axes, so the helper also works on a
    # broadcast matrix of pairs if called differentiably.
    chosen = _gather_d4_corners(delta, best.indices, corner_indices, permutations)
    stage_units = (_selected_corner_stage_units(chosen, best.values, beta)
                   if collect_stage_units else None)
    if not live_required:
        return _CornerCost(best.values, stage_units, joint_total=best.joint_total, selection=selection)
    if collect_stage_vjp:
        # Keep the actual selected geometry edge, not a rounded per-pair
        # gradient. The complete weighted sample reduction attaches it.
        return _CornerCost(best.values, stage_units,
                           _SelectedCornerVJP(chosen, beta), best.joint_total, selection)

    # Use the original norm, SmoothL1, mixed-unit mean and analytic VJPs.
    # All chosen values are read from live delta; selection alone is
    # detached. No derivative of the permutation, no detach of geometry,
    # no approximation to the global assignment or to the corner loss.
    radial, half_units = _radial_corner_terms(chosen, beta)
    live = _MixedUnitCornerMean.apply(radial, half_units)
    # Selection and matched recompute share the corrected value. The
    # numerical mean repair changes no derivative of the live four-corner
    # objective, and saves no extra tensor for backward.
    return _CornerCost(_RecoveredForwardValue.apply(live, best.values), stage_units,
                           joint_total=best.joint_total, selection=selection)


def _d4_corner_cost(delta, beta, corner_indices, permutations):
    return _d4_corner_result(delta, beta, corner_indices, permutations).value


@torch.no_grad()
def _difference_roundoff(left, right, difference):
    """Low part of a finite FP32 subtraction (error-free TwoDiff).

    Under ordinary round-to-nearest arithmetic, left - right is the
    exact real sum of difference and this residual. The caller limits
    recovery to finite intermediates; overflow/FTZ are not repaired here.

    The two scratch tensors are private and have the broadcast output
    shape. Reuse their storage for the last three subtractions, instead
    of allocating three further full pair/corner arrays. Preserve the
    exact operation order (including left minus right, not neg/add).
    Inputs may be broadcast views or live geometry: never write to them.
    """
    virtual_right = left - difference
    virtual_left = difference + virtual_right
    torch.sub(left, virtual_left, out=virtual_left)
    torch.sub(right, virtual_right, out=virtual_right)
    return virtual_left.sub_(virtual_right)


def _corner_delta(pred_centers, ref_centers, pred_offsets, ref_offsets):
    """World-space corner differences with cancellation-aware FP32 sums.

    Keep the original translation-invariant relative geometry. When a
    rounded center difference almost cancels a rounded offset difference,
    either subtraction may have discarded the remaining corner error.
    For opposite-sign differences within a factor of two the addition
    itself is exact (Sterbenz); recover the low parts of both preceding
    subtractions, not a new world-coordinate subtraction.

    The low parts are numerical corrections only. The VJP remains that
    of (pred_center-ref_center)+(pred_offset-ref_offset), including
    gradients to rotation/extent through the original relative corners.
    """
    center_delta = pred_centers - ref_centers
    pred_local = pred_offsets.unsqueeze(-2)
    ref_local = ref_offsets.unsqueeze(-3)
    offset_delta = pred_local - ref_local
    center = center_delta[..., None, None, :]
    delta = center + offset_delta
    with torch.no_grad():
        # Retain the ordinary expression outside the cancellation region.
        # Opposite signs and |a+b| <= min(|a|,|b|) are the factor-two
        # condition; require finite, nonzero operands. No host branch.
        a, b = center.abs(), offset_delta.abs()
        cancels = ((center < 0) != (offset_delta < 0)) & (a > 0) & (b > 0)
        cancels &= torch.isfinite(delta)
        cancels &= delta.abs() <= torch.minimum(a, b)
        del a, b
        center_low = _difference_roundoff(
            pred_centers, ref_centers, center_delta)[..., None, None, :]
        offset_low = _difference_roundoff(pred_local, ref_local, offset_delta)
        del offset_delta
        low = center_low + offset_low
        # Preserve a residual of the low-part addition as well: if its
        # rounded high part cancels delta, a smaller low part can remain.
        # offset_low is a private, detached scratch array. Its positive
        # form is no longer needed after the sum.
        tail = _difference_roundoff(center_low, offset_low.neg_(), low)
        del center_low, offset_low
        cancels &= torch.isfinite(low)
        cancels &= torch.isfinite(tail)
        rejected = ~cancels
        low.masked_fill_(rejected, 0.)
        tail.masked_fill_(rejected, 0.)
    if not (torch.is_grad_enabled() and delta.requires_grad):
        # Only the detached cost matrix (or a genuinely detached caller)
        # owns this writable result. The matched path retains its
        # original additive graph, including higher derivatives.
        return delta.add_(low).add_(tail)
    return (delta + low) + tail



class _RecoveredForwardValue(torch.autograd.Function):
    """Select a corrected FP32 value while retaining the original live VJP.

    The ordinary graph implements the mathematical corner difference or
    the original weighted reduction. Downstream calculations (including
    D4 selection and Hungarian matching) see the corrected forward value.
    Gradients follow the original differentiable formula, not the detached
    numerical recovery. No recovery intermediates are saved for backward.
    """

    @staticmethod
    def forward(ctx, live, value):
        return value

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


# Scalar corner-component candidates, not a limit on plates or D4 pairs.
_CORNER_PRODUCT_REPAIR_CHUNK = 4096


class _CornerProducts(NamedTuple):
    """Detached original local factors, shared by all pair tiles."""
    half_extent: torch.Tensor
    axes: torch.Tensor
    scale: torch.Tensor
    risky: torch.Tensor
    valid: torch.Tensor

    def select(self, index):
        return _CornerProducts(*(field[index] for field in self))


@torch.no_grad()
def _prepare_corner_products(plate: Plate) -> _CornerProducts:
    extent = plate.extent.detach()
    half = extent * 0.5
    axes = plate.rotation.detach()[..., :2]
    scale = (axes * half[:, None, :]).abs().amax(dim=-1)
    # A coordinate with only zero or one signed unit-axis contribution
    # has an exact relative offset whenever halving the extent is exact.
    # Such pairs need no extra local-product correction.
    risky = ((axes != 0).sum(dim=-1) > 1) | (
        (axes != 0) & (axes.abs() != 1)).any(dim=-1)
    valid = (torch.isfinite(plate.center.detach()).all(dim=-1)
             & torch.isfinite(axes).all(dim=(-2, -1))
             & torch.isfinite(extent).all(dim=-1)
             & (extent > 0).all(dim=-1)
             & (half * 2 == extent).all(dim=-1))
    return _CornerProducts(half, axes.detach(), scale, risky, valid)


def _recover_corner_products(delta, pred_centers, ref_centers,
                             pred_products, ref_products):
    """Recover small finite world-corner differences from original factors.

    Even a compensated difference of rounded *relative* corners can
    discard a narrow side change or a small rotation/extent residual.
    Select only finite near-cancellation components whose original
    signed axis products or local sums can have incurred rounding.
    Both halves must exactly represent half the original stored extent.
    For each selected scalar, reduce the two centers and the four signed
    local products together and round once to FP32. The integer fallback
    is bounded by scalar candidates and shared with the existing history
    geometry numerical kernel. No FP64 network arithmetic.

    The original D4 offsets, ordinary paths, nonfinite and wide-component
    handling stay live. Only the forward value changes; its VJP is the
    original affine/bilinear corner difference, not an integer derivative.
    """
    live = torch.is_grad_enabled() and delta.requires_grad
    with torch.no_grad():
        p, r = pred_products, ref_products
        scale = torch.maximum(p.scale, r.scale)
        # The local-product roundoff is proportional to the largest
        # original local term, not the rounded offset (which may itself
        # have cancelled) or a large common world translation.
        bound = scale * (8 * torch.finfo(torch.float32).eps)
        eligible = (p.valid & r.valid)[..., None] & (p.risky | r.risky)
        eligible &= torch.isfinite(scale) & (scale >= torch.finfo(torch.float32).tiny)
        candidates = (eligible[..., None, None, :]
                      & torch.isfinite(delta)
                      & (delta.abs() <= bound[..., None, None, :]))

        # Identical local factors at the same corner cancel exactly.
        # Skip this common case (including self-pairs) even if the centers
        # differ. The ordinary center subtraction already has its own path.
        same = ((p.half_extent == r.half_extent).all(dim=-1)[..., None]
                & (p.axes == r.axes).all(dim=-1))
        diagonal = torch.eye(4, dtype=torch.bool, device=delta.device)
        candidates &= ~(same[..., None, None, :] & diagonal[..., None])
        indices = candidates.nonzero(as_tuple=True)
        if indices[0].numel() == 0:
            return delta

        pair_shape = delta.shape[:-3]
        pc = pred_centers.expand(*pair_shape, 3)
        rc = ref_centers.expand(*pair_shape, 3)
        pa = p.axes.expand(*pair_shape, 3, 2)
        ra = r.axes.expand(*pair_shape, 3, 2)
        ph = p.half_extent.expand(*pair_shape, 2)
        rh = r.half_extent.expand(*pair_shape, 2)
        signs = delta.new_tensor(MIDPLANE_CORNER_SIGNS)
        result = delta.detach().clone() if live else delta
        for start in range(0, indices[0].numel(), _CORNER_PRODUCT_REPAIR_CHUNK):
            stop = start + _CORNER_PRODUCT_REPAIR_CHUNK
            ix = tuple(index[start:stop] for index in indices)
            pair, i, j, axis = ix[:-3], ix[-3], ix[-2], ix[-1]
            cp = pc[(*pair, axis)]
            cr = rc[(*pair, axis)]
            ap = pa[(*pair, axis)] * signs[i]
            ar = ra[(*pair, axis)] * signs[j]
            hp, hr = ph[pair], rh[pair]
            left = torch.cat((cp[:, None], -cr[:, None], ap, -ar), dim=-1)
            right = torch.cat((torch.ones_like(left[:, :2]), hp, hr), dim=-1)
            result[ix] = _exact_six_product_sum(left, right)

    if live:
        return _RecoveredForwardValue.apply(delta, result)
    return result


def _corner_range_risk(*fields):
    """One per-set decision, not a synchronization for every pair tile.

    A corner difference combines four FP32 operands. Below this conservative
    bound none of the ordinary component sums/subtractions can overflow.
    Nonfinite inputs are still handled by the existing loss failure path.
    """
    limit = torch.finfo(torch.float32).max * 0.125
    with torch.no_grad():
        values = torch.cat(tuple(field.reshape(-1) for field in fields))
        return bool((values.abs() > limit).any().item())


def _extended_corner_vectors(delta, pred_centers, ref_centers, pred_offsets, ref_offsets):
    """Use eighth units only for vectors with an overflowing component.

    Four finite FP32 components, divided by eight before subtraction and
    addition, have total magnitude at most FP32_MAX/2 along each axis.
    Their 3D norm also fits in these units. Reuse the existing compensated
    relative-corner formula, not rounded absolute world corners.

    A truly nonfinite input is not a candidate for recovery. Keep original
    finite components when possible, including their compensated rounding.
    The scaled vector stays live for higher derivatives in the wide VJP.
    """
    with torch.no_grad():
        finite_pair = (torch.isfinite(pred_centers).all(dim=-1)
                       & torch.isfinite(ref_centers).all(dim=-1)
                       & torch.isfinite(pred_offsets).all(dim=(-2, -1))
                       & torch.isfinite(ref_offsets).all(dim=(-2, -1)))
        finite_components = torch.isfinite(delta)
        wide = (~finite_components.all(dim=-1)) & finite_pair[..., None, None]
    scaled = _corner_delta(pred_centers * 0.125, ref_centers * 0.125,
                           pred_offsets * 0.125, ref_offsets * 0.125)
    scaled = torch.where(finite_components, delta * 0.125, scaled)
    # The branch is used only on exceptional corners. Mask other values
    # before norm operations, rather than trying to hide NaN after a norm.
    return scaled.masked_fill(~wide[..., None], 0.0), wide


def _extended_corner_radials(delta, scaled, wide, beta):
    """Ordinary, half-unit, and exceptional eighth-unit radial costs.

    Existing finite vectors retain the exact original radial path. For an
    overflowing component, the recovered vector may in fact have a finite
    physical length after cancellation. In that case use the original
    beta and radial formula before converting its cost to eighth units.
    Otherwise the physical length exceeds every representable beta and
    its cost is linear: (distance - beta/2)/8.
    """
    ordinary, half = _radial_corner_terms(
        delta.masked_fill(wide[..., None], 0.0), beta)
    scale, _, length = _scaled_norm_parts(scaled)
    distance = (scale * length).squeeze(-1)
    physical = distance * 8.0
    beta_t = physical.new_tensor(beta)
    eighth = torch.where(torch.isfinite(physical),
                         _rho_forward(physical, beta_t) * 0.125,
                         distance - beta_t * 0.0625)
    return ordinary, half, eighth


def _extended_corner_mean(ordinary, half, eighth, wide):
    """Restore physical units only after each D4 candidate's four-term mean."""
    regular = _corner_mean_in_original_units(ordinary, half)
    common = torch.where(wide, eighth,
                         torch.where(half, ordinary * 0.25, ordinary * 0.125))
    extended = _scaled_nonnegative_mean(common, -1, opposite_pairs=True) * 8.0
    return torch.where(wide.any(dim=-1), extended, regular)


class _ExtendedSelectedCornerMean(torch.autograd.Function):
    """Physical VJP of a selected four-corner mean with extended range.

    The unscaled delta can have nonfinite values from its FP32 additions,
    but its additive VJP to the input centers and offsets is still exact.
    Return the physical corner gradient to that graph, not to an artificial
    eight-times-upstream / one-eighth-input chain (which could itself
    overflow). The live scaled vector supplies direction and higher-order
    dependence, never a second first-order gradient to the same geometry.
    """

    @staticmethod
    def forward(ctx, delta, scaled, wide, beta):
        ctx.save_for_backward(delta, scaled, wide)
        ctx.beta = beta
        ordinary, half, eighth = _extended_corner_radials(delta, scaled, wide, beta)
        return _extended_corner_mean(ordinary, half, eighth, wide)

    @staticmethod
    def backward(ctx, grad_output):
        delta, scaled, wide = ctx.saved_tensors
        with torch.autocast(device_type=delta.device.type, enabled=False):
            vector = torch.where(wide[..., None], scaled, delta)
            scale, direction_units, length = _scaled_norm_parts(vector)
            distance = scale * length
            physical = torch.where(wide[..., None], distance * 8.0, distance)
            beta_t = distance.new_tensor(ctx.beta)
            small = physical < beta_t
            upstream = grad_output[..., None, None] * 0.25
            quadratic = _quadratic_vjp(
                physical.masked_fill(~small, 0.0), beta_t,
                upstream.expand_as(physical).masked_fill(~small, 0.0))
            radial_grad = torch.where(small, quadratic, upstream)
            grad = _norm_vjp(vector, scale, direction_units, length, radial_grad)
            with torch.no_grad():
                active = _tiny_corner_mask(delta, physical.squeeze(-1), wide)
            tiny_grad = _tiny_corner_vjp(delta, active, ctx.beta, upstream)
            grad = torch.where(active[..., None], tiny_grad, grad)
            return grad, None, None, None


def _extended_d4_corner_result(delta, scaled, wide, beta, corner_indices, permutations,
                               *, collect_stage_units=False, collect_stage_vjp=False,
                               joint_thickness=None, collect_direction=False):
    """Same D4 selection, including the first-minimum rule, in physical units."""
    with torch.no_grad():
        ordinary, half, eighth = _extended_corner_radials(delta, scaled, wide, beta)
        means = _extended_corner_mean(
            ordinary[..., corner_indices, permutations],
            half[..., corner_indices, permutations],
            eighth[..., corner_indices, permutations],
            wide[..., corner_indices, permutations])
        means, joint_values = _repair_tiny_d4_means(
            delta, means, beta, corner_indices, permutations, joint_thickness)
        best = _select_d4_mean(means, joint_values, joint_thickness)
        del joint_values
    selection = best.indices if collect_direction else None
    live_required = torch.is_grad_enabled() and delta.requires_grad
    if not live_required and not collect_stage_units:
        return _CornerCost(best.values, None, joint_total=best.joint_total, selection=selection)
    del ordinary, half, eighth, means
    chosen = _gather_d4_corners(delta, best.indices, corner_indices, permutations)
    stage_units = (_selected_corner_stage_units(chosen, best.values, beta)
                   if collect_stage_units else None)
    if not live_required:
        return _CornerCost(best.values, stage_units, joint_total=best.joint_total, selection=selection)
    chosen_scaled = _gather_d4_corners(scaled, best.indices, corner_indices, permutations)
    # Use exactly the same selected indices for the unit indicator.
    chosen_wide = _gather_d4_corners(
        wide[..., None].expand(*wide.shape, 3), best.indices,
        corner_indices, permutations)[..., 0]
    if collect_stage_vjp:
        return _CornerCost(best.values, stage_units,
                           _SelectedCornerVJP(chosen, beta, chosen_scaled, chosen_wide),
                           best.joint_total, selection)

    # A wide input may select four ordinary corners (e.g. identical very
    # large rectangles). Keep their original graph, not an inactive wide
    # VJP at a zero vector. Compact the exceptional selected rows only in
    # this rare range path; ordinary training never constructs these indices.
    use_extended = chosen_wide.any(dim=-1).reshape(-1)
    extended_rows = use_extended.nonzero(as_tuple=True)[0]
    if extended_rows.numel() == 0:
        radial, half = _radial_corner_terms(chosen, beta)
        live = _MixedUnitCornerMean.apply(radial, half)
        return _CornerCost(_RecoveredForwardValue.apply(live, best.values), stage_units,
                           joint_total=best.joint_total, selection=selection)
    if extended_rows.numel() == use_extended.numel():
        live = _ExtendedSelectedCornerMean.apply(chosen, chosen_scaled, chosen_wide, beta)
        return _CornerCost(_RecoveredForwardValue.apply(live, best.values), stage_units,
                           joint_total=best.joint_total, selection=selection)

    normal_rows = (~use_extended).nonzero(as_tuple=True)[0]
    flat = chosen.reshape(-1, 4, 3)
    radial, half = _radial_corner_terms(flat[normal_rows], beta)
    regular = _MixedUnitCornerMean.apply(radial, half)
    extended = _ExtendedSelectedCornerMean.apply(
        flat[extended_rows], chosen_scaled.reshape(-1, 4, 3)[extended_rows],
        chosen_wide.reshape(-1, 4)[extended_rows], beta)
    result = chosen.new_zeros(use_extended.shape)
    live = (result.index_copy(0, normal_rows, regular)
            .index_copy(0, extended_rows, extended).reshape(best.values.shape))
    return _CornerCost(_RecoveredForwardValue.apply(live, best.values), stage_units,
                           joint_total=best.joint_total, selection=selection)


def _extended_d4_corner_cost(delta, scaled, wide, beta, corner_indices, permutations):
    return _extended_d4_corner_result(
        delta, scaled, wide, beta, corner_indices, permutations).value


def _selected_corner_tangent(unpacked, selection, permutations):
    """Combine four stored center/relative-corner directions once.

    Numerical compensation uses primal-only geometry. Its differential is
    the original affine difference, with the same selected permutation.
    Recover cancellation from the four finite stored directional factors;
    preserve the ordinary live graph for normal mixed derivatives.
    """
    pc, rc, po, ro = (u.tangent if u.tangent is not None
                      else torch.zeros_like(u.primal) for u in unpacked)
    shape = selection.shape
    pc = pc[..., None, :].expand(*shape, 4, 3)
    rc = rc[..., None, :].expand(*shape, 4, 3)
    po = po.expand(*shape, 4, 3)
    cols = permutations[selection]
    ro = ro.expand(*shape, 4, 3).gather(
        -2, cols[..., None].expand(*shape, 4, 3))
    ordinary = (pc - rc) + (po - ro)
    with torch.no_grad():
        factors = torch.stack((pc, -rc, po, -ro), dim=-1).detach().reshape(-1, 4)
        out = []
        original_flat = ordinary.detach().reshape(-1)
        for start in range(0, factors.shape[0], _CORNER_MEAN_REPAIR_CHUNK):
            block = factors[start:start + _CORNER_MEAN_REPAIR_CHUNK]
            finite = torch.isfinite(block).all(-1)
            recovered = _exact_four_term_sum(block.masked_fill(~finite[:, None], 0.))
            original = original_flat[start:start + block.shape[0]]
            out.append(torch.where(finite, recovered, original))
        value = torch.cat(out).reshape(ordinary.shape)
    if torch.is_grad_enabled() and ordinary.requires_grad:
        return _RecoveredForwardValue.apply(ordinary, value)
    return value


def _pair_terms(pred_centers: torch.Tensor, ref_centers: torch.Tensor,
                pred_offsets: torch.Tensor, ref_offsets: torch.Tensor,
                pred_h: torch.Tensor, ref_h: torch.Tensor, *,
                pred_products: _CornerProducts, ref_products: _CornerProducts,
                corner_indices: torch.Tensor, permutations: torch.Tensor,
                beta: float, h0: float, thickness_weight: float,
                protect_wide: bool = False,
                collect_stage_units: bool = False,
                collect_stage_vjp: bool = False) -> tuple[PlateCostTerms, _PlateStageUnits | None]:
    """Broadcast over paired dimensions; last corner dimensions are [4,3].

    Form D[k,l] only once, never an eight-permutation distance tensor.
    `min(dim=...)` selects one minimum in a tie (permitted by §5.3).
    Caller explicitly disables autocast and supplies FP32 tensors.
    """
    # Each corner is center + relative corner. Subtract the centers and
    # the local offsets separately before combining them; forming absolute
    # FP32 corners first can erase small extents/orientation differences
    # when two plates share a large common translation. This is exactly
    # the same world-space corner difference, not a center-aligned loss.
    ad = torch.autograd.forward_ad
    fields = (pred_centers, ref_centers, pred_offsets, ref_offsets)
    unpacked = tuple(ad.unpack_dual(field) for field in fields)
    has_corner_direction = any(field.tangent is not None for field in unpacked)
    if has_corner_direction:
        pred_centers, ref_centers, pred_offsets, ref_offsets = (
            field.primal for field in unpacked)
    delta = _corner_delta(pred_centers, ref_centers, pred_offsets, ref_offsets)
    delta = _recover_corner_products(delta, pred_centers, ref_centers,
                                     pred_products, ref_products)
    abs_h = (pred_h - ref_h).abs()
    if thickness_weight == 0.0:
        # A disabled loss must not evaluate an unneeded, potentially
        # unrepresentable ratio. Keep a zero-gradient edge to thickness so
        # direct callers can still backpropagate to the disabled head.
        # abs_h is finite for finite positive FP32 plate dimensions.
        weighted_h = abs_h * 0.0
    else:
        # Keep the whole weighted normalized term together: the
        # intermediate ratio or radial derivative need not fit in FP32
        # when the actual weighted cost and VJP do.
        weighted_h = _weighted_thickness_rho(abs_h, beta, h0, thickness_weight)
    joint_thickness = (_JointThicknessInputs(abs_h.detach(), weighted_h.detach(),
                                               h0, thickness_weight)
                       if thickness_weight != 0.0 else None)
    # [...,4,4] radial SmoothL1, NOT componentwise. A finite corner
    # norm may exceed FP32 although the selected four-corner mean fits.
    if protect_wide:
        scaled, wide = _extended_corner_vectors(
            delta, pred_centers, ref_centers, pred_offsets, ref_offsets)
        corner = _extended_d4_corner_result(
            delta, scaled, wide, beta, corner_indices, permutations,
            collect_stage_units=collect_stage_units, collect_stage_vjp=collect_stage_vjp,
            joint_thickness=joint_thickness, collect_direction=has_corner_direction)
    else:
        corner = _d4_corner_result(delta, beta, corner_indices, permutations,
                                   collect_stage_units=collect_stage_units,
                                   collect_stage_vjp=collect_stage_vjp,
                                   joint_thickness=joint_thickness,
                                   collect_direction=has_corner_direction)
    value = corner.value
    if has_corner_direction:
        # Use the identical indices selected by the complete original
        # primal kernel, including tiny joint-cost recovery and wide units.
        chosen = _gather_d4_corners(
            delta, corner.selection, corner_indices, permutations)
        chosen_wide = None
        if protect_wide:
            chosen_scaled = _gather_d4_corners(
                scaled, corner.selection, corner_indices, permutations)
            chosen_wide = _gather_d4_corners(
                wide[..., None].expand(*wide.shape, 3), corner.selection,
                corner_indices, permutations)[..., 0]
            chosen = torch.where(chosen_wide[..., None], chosen_scaled, chosen)
        tangent = _selected_corner_tangent(unpacked, corner.selection, permutations)
        direction = _SelectedCornerDirection(chosen, tangent, beta, chosen_wide)
        value = ad.make_dual(value, _corner_direction_action(direction))
    terms = PlateCostTerms(value, weighted_h, abs_h,
                           _recovered_total=corner.joint_total)
    if has_corner_direction:
        # Private, per-call metadata. Tuple replacement cannot retain a
        # stale direction, and stage dispatch requires an actual dual.
        terms._corner_direction = direction
        if thickness_weight != 0. and ad.unpack_dual(abs_h).tangent is not None:
            # The public total is evaluated lazily. The formal stage and
            # sample reducers continue to use their own unrounded banks.
            terms._joint_pair_parameters = (beta, h0, thickness_weight)
    if not collect_stage_units:
        if corner.stage_vjp is not None:
            return terms, _PlateStageUnits(None, None, corner.stage_vjp)
        return terms, None
    # Only after the existing CPU matching prefilter, never in a matrix
    # tile. The two terms have independent eligibility: one can be tiny
    # while the other is an ordinary stored cost or a disabled term.
    thickness_units = (_selected_thickness_stage_units(
        abs_h.detach(), weighted_h.detach(), beta, h0, thickness_weight)
        if thickness_weight != 0.0 else None)
    # Both D4 paths always collect the selected corner workspace when
    # requested, even when the selected corner is ineligible.
    assert corner.stage_units is not None
    return terms, _PlateStageUnits(corner.stage_units, thickness_units, corner.stage_vjp)


@torch.no_grad()
def plate_cost_matrix(pred: Plate, target: Plate, beta: float, h0: float,
                      thickness_weight: float, *,
                      pair_chunk: int = DEFAULT_PAIR_CHUNK) -> torch.Tensor:
    """Detached FP32 [N,M] costs on the input device."""
    return _plate_cost_matrix(pred, target, beta, h0, thickness_weight,
                              pair_chunk=pair_chunk, host_assignment=False)


def _plate_cost_matrix(pred: Plate, target: Plate, beta: float, h0: float,
                       thickness_weight: float, *, pair_chunk: int,
                       host_assignment: bool):
    """Compute the same detached FP32 costs in bounded pair tiles.

    The public matrix stays FP32 on the input device. The private host
    assignment path instead owns one C-contiguous float64 matrix for
    SciPy: each already-computed FP32 tile is transferred and widened
    exactly, never recomputed in float64. Corner geometry is constructed
    once per set in both paths.
    """
    n, m = _validate_pair(pred, target)
    beta, h0, thickness_weight = _cost_parameters(beta, h0, thickness_weight)
    if type(pair_chunk) is not int or pair_chunk < 1:
        raise ValueError("pair_chunk must be a positive integer")
    # The Hungarian matrix is genuinely detached in both AD modes.
    # no_grad alone leaves forward directions active, which can pollute
    # discrete D4 selection and perform needless directional work per tile.
    pred = Plate(*(x.detach() for x in pred.as_dict().values()))
    target = Plate(*(x.detach() for x in target.as_dict().values()))
    with torch.autocast(device_type=pred.center.device.type, enabled=False):
        a = midplane_corners(pred, relative=True)
        b = midplane_corners(target, relative=True)
        pred_h, ref_h = pred.thickness[:, 0], target.thickness[:, 0]
        corner_indices, permutations = _d4_indices(a.device)
        protect_wide = _corner_range_risk(pred.center, target.center, a, b)
        pred_products = _prepare_corner_products(pred)
        ref_products = _prepare_corner_products(target)
        costs = (np.empty((n, m), dtype=np.float64, order="C") if host_assignment
                 else a.new_empty((n, m), dtype=torch.float32))
        cols = min(m, pair_chunk)
        rows = max(1, pair_chunk // cols)
        for i in range(0, n, rows):
            for j in range(0, m, cols):
                si, sj = slice(i, i + rows), slice(j, j + cols)
                terms, stage_units = _pair_terms(
                    pred.center[si, None], target.center[None, sj],
                    a[si, None], b[None, sj], pred_h[si, None], ref_h[None, sj],
                    pred_products=pred_products.select((si, None)),
                    ref_products=ref_products.select((None, sj)),
                    corner_indices=corner_indices, permutations=permutations,
                    beta=beta, h0=h0, thickness_weight=thickness_weight,
                    protect_wide=protect_wide)
                tile = terms.total
                if host_assignment:
                    # Blocking transfer makes CPU reads safe and does not
                    # retain a bank of pending device copies. NumPy widens
                    # the FP32 words directly into the solver matrix.
                    with phase("match.to_cpu", device_time=False):
                        costs[si, sj] = tile.cpu().numpy()
                else:
                    costs[si, sj] = tile
                del tile, terms, stage_units
        return costs


def _require_finite_assignment_costs(costs: np.ndarray) -> None:
    """Check all solver costs without allocating a full quadratic mask."""
    flat = costs.reshape(-1)  # contiguous on both production paths
    for start in range(0, flat.size, _HOST_ASSIGNMENT_CHECK_PAIRS):
        if not np.isfinite(flat[start:start + _HOST_ASSIGNMENT_CHECK_PAIRS]).all():
            raise FloatingPointError("non-finite matching cost")


def _matched_plate_terms(pred: Plate, target: Plate, beta: float, h0: float,
                         thickness_weight: float, *, collect_stage_units=False,
                         collect_stage_vjp=False):
    """Elementwise paired costs, optionally with private stage working units."""
    _validate_pair(pred, target, matched=True)
    beta, h0, thickness_weight = _cost_parameters(beta, h0, thickness_weight)
    with torch.autocast(device_type=pred.center.device.type, enabled=False):
        corner_indices, permutations = _d4_indices(pred.center.device)
        a = midplane_corners(pred, relative=True)
        b = midplane_corners(target, relative=True)
        return _pair_terms(
            pred.center, target.center, a, b,
            pred.thickness[:, 0], target.thickness[:, 0],
            pred_products=_prepare_corner_products(pred),
            ref_products=_prepare_corner_products(target),
            corner_indices=corner_indices, permutations=permutations,
            beta=beta, h0=h0, thickness_weight=thickness_weight,
            protect_wide=_corner_range_risk(pred.center, target.center, a, b),
            collect_stage_units=collect_stage_units, collect_stage_vjp=collect_stage_vjp)


def matched_plate_terms(pred: Plate, target: Plate, beta: float, h0: float,
                        thickness_weight: float) -> PlateCostTerms:
    """Elementwise paired FP32 costs [N], retaining original gradients."""
    return _matched_plate_terms(pred, target, beta, h0, thickness_weight)[0]


def matched_plate_cost(pred: Plate, target: Plate, beta: float, h0: float,
                       thickness_weight: float) -> torch.Tensor:
    return matched_plate_terms(pred, target, beta, h0, thickness_weight).total


def _match_plate_set(pred: Plate, target: Plate, beta: float, h0: float,
                     thickness_weight: float, *, pair_chunk: int,
                     collect_stage_units=False, corner_stage_weight: float | None = None,
                     collect_total_units=False):
    """Exactly one global Hungarian assignment, then differentiable recompute.

    Only detached FP32 cost values cross to CPU. Large assignments fill
    the solver's host matrix tile by tile instead of retaining a full
    device matrix. The matched gather reads the original live FP32 plates.
    """
    n, _ = _validate_pair(pred, target, matched=True)
    if collect_total_units and corner_stage_weight is None:
        raise ValueError("total loss workspace requires the stage Plate weight")
    total_candidate = False
    # Only the formal weighted training objective supplies this weight.
    # The public per-pair API keeps its original independent live graph.
    collect_stage_vjp = (
        corner_stage_weight is not None and torch.is_grad_enabled()
        and 0.0 < float(np.float32(corner_stage_weight)) / (4 * n)
                  < torch.finfo(torch.float32).tiny)
    host_assignment = n * n >= _HOST_ASSIGNMENT_MIN_PAIRS
    with torch.no_grad():
        with phase("match.cost_matrix"):
            if host_assignment:
                cost_cpu = _plate_cost_matrix(
                    pred, target, beta, h0, thickness_weight,
                    pair_chunk=pair_chunk, host_assignment=True)
            else:
                cost = plate_cost_matrix(pred, target, beta, h0, thickness_weight,
                                         pair_chunk=pair_chunk)
        if not host_assignment:
            with phase("match.to_cpu", device_time=False):
                cost_cpu = cost.cpu().numpy()
                del cost
        with phase("match.hungarian", device_time=False):
            _require_finite_assignment_costs(cost_cpu)
            row, col = linear_sum_assignment(cost_cpu)
            if collect_stage_units or collect_total_units:
                # The matrix is already on CPU for the assignment. Use
                # its selected FP32 costs to avoid stage-only arithmetic
                # on ordinary samples, without another device sync.
                # A factor-two margin leaves the final decision to the
                # actual matched recompute, not to this detached prefilter.
                selected_mean = float(cost_cpu[row, col].mean(dtype=np.float64))
                if collect_total_units:
                    # A tiny nonnegative total requires a tiny weighted
                    # Plate contribution. Even ordinary unweighted costs
                    # can be candidates with a small stage coefficient.
                    total_candidate = (
                        selected_mean * float(np.float32(corner_stage_weight))
                        < 2.0 * _CORNER_MEAN_REPAIR_BAND)
                collect_stage_units = (
                    (collect_stage_units or total_candidate)
                    and selected_mean < 2.0 * _CORNER_MEAN_REPAIR_BAND)
            del cost_cpu
        with phase("match.indices_to_device"):
            row_idx = torch.as_tensor(row, device=pred.center.device, dtype=torch.long)
            col_idx = torch.as_tensor(col, device=pred.center.device, dtype=torch.long)
    with phase("match.matched_recompute"):
        terms, stage_units = _matched_plate_terms(
            take_plates(pred, row_idx), take_plates(target, col_idx),
            beta, h0, thickness_weight, collect_stage_units=collect_stage_units,
            collect_stage_vjp=collect_stage_vjp)
    if total_candidate:
        # The scalar total may need recovery even when no tiny geometric
        # workspace or joint VJP was requested by the matched recompute.
        if stage_units is None:
            stage_units = _PlateStageUnits(None, None)
        stage_units = stage_units._replace(total_candidate=True)
    return PlateMatch(row_idx, col_idx, terms), stage_units


def match_plate_set(pred: Plate, target: Plate, beta: float, h0: float,
                    thickness_weight: float, *,
                    pair_chunk: int = DEFAULT_PAIR_CHUNK) -> PlateMatch:
    """One global Hungarian assignment and live FP32 matched recompute."""
    return _match_plate_set(pred, target, beta, h0, thickness_weight,
                            pair_chunk=pair_chunk)[0]


def _eos_vector(eos_logits: Sequence[torch.Tensor]) -> torch.Tensor:
    if len(eos_logits) < 2 or any(x.numel() != 1 for x in eos_logits):
        raise ValueError("expected N+1 single-sample EOS logits with N >= 1")
    return torch.stack([x.float().reshape(()) for x in eos_logits])



class _LossReduction(NamedTuple):
    metric: torch.Tensor
    value: torch.Tensor
    tiny_units: torch.Tensor | None


@torch.no_grad()
def _weighted_loss_tiny_units(mantissa, exponent, weight, physical):
    """A detached weighted contribution in the shared 2**-160 unit.

    Only finite nonnegative physical values in the final tiny band need
    this scalar. Normalize the input before applying the stored FP32
    stage coefficient; do not multiply a physical subnormal by it.
    Inactive values (including nonfinite ones) cannot contaminate the
    final correction. The caller still checks the original physical loss.
    """
    active = (torch.isfinite(physical) & (physical >= 0.)
              & (physical < _CORNER_MEAN_REPAIR_BAND))
    m, e = torch.frexp(torch.where(active, mantissa, 0.))
    wm, we = math.frexp(float(np.float32(weight)))
    return _restore_fp32_units(
        m * wm, e + exponent + we - _STAGE_PLATE_UNIT_EXPONENT)


def _weighted_plate_values(values: torch.Tensor, weight: float):
    result = _reduce_plate_values(values, weight)
    return result.metric, result.value


def _reduce_plate_values(values: torch.Tensor, weight: float, *,
                         collect_total_units=False):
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
    units = (_weighted_loss_tiny_units(ordinary.detach(), 0, weight, live.detach())
             if collect_total_units else None)
    if stored_weight == 1.0 or values.shape[0] == 1:
        return _LossReduction(ordinary.detach(), live, units)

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
        if collect_total_units:
            recovered_units = _weighted_loss_tiny_units(mean, exponent, weight, value)
            units = torch.where(active, recovered_units, units)
    if torch.is_grad_enabled() and live.requires_grad:
        value = _RecoveredForwardValue.apply(live, value)
    return _LossReduction(ordinary.detach(), value, units)



class _StageCornerVJP(torch.autograd.Function):
    """Selected physical corner derivative with an unrounded stage coefficient.

    For a selected corner difference d, the derivative of radial SmoothL1
    is d / max(beta, ||d||), including zero at the origin. The complete
    sample coefficient is upstream * lambda_p / (4*N). Keep its factors
    together with the numerator and denominator in binary units until the
    individual physical corner-difference gradient is stored as FP32.
    This does not change D4, matching, forward values or geometry's live
    Jacobian. Subsequent geometry and network gradient sums remain FP32.
    """

    @staticmethod
    def forward(ctx, value, delta, scaled, wide, beta, stage_weight):
        ctx.save_for_backward(delta, scaled, wide)
        ctx.beta = float(np.float32(beta))
        ctx.stage_weight = float(np.float32(stage_weight))
        ctx.count = delta.shape[0]
        return value

    @staticmethod
    def backward(ctx, grad_output):
        delta, scaled, wide = ctx.saved_tensors
        with torch.autocast(device_type=delta.device.type, enabled=False):
            # Reuse exactly the same selected eighth-unit vector for
            # overflowing components as the original extended D4 VJP.
            # Its units affect the slope, not the physical gradient edge.
            if wide is None:
                vector = delta
                shift = 0
            else:
                vector = torch.where(wide[..., None], scaled, delta)
                shift = wide[..., None].to(torch.int32) * 3
            scale, units, length = _scaled_norm_parts(vector)
            finite = (torch.isfinite(scale) & torch.isfinite(length)
                      & torch.isfinite(grad_output))

            # Work with a normalized representation of the physical norm.
            # A norm may exceed FP32 or lie in its subnormal range. Never
            # round it to a physical value before comparing with beta.
            sm, se = torch.frexp(scale.masked_fill(~finite, 1.))
            lm, le = torch.frexp(sm * length.masked_fill(~finite, 0.))
            norm_e = se + le + shift
            bm, be = math.frexp(ctx.beta)
            small = ((length == 0.) | (norm_e < be)
                     | ((norm_e == be) & (lm < bm)))
            # Neutralize nonfinite rows for the binary arithmetic; those
            # rows explicitly use the nonfinite propagation below.
            dm = torch.where(small, bm, lm).masked_fill(~finite, 1.)
            de = torch.where(small, be, norm_e).masked_fill(~finite, 0)

            gm, ge = torch.frexp(grad_output.masked_fill(
                ~torch.isfinite(grad_output), 0.))
            wm, we = math.frexp(ctx.stage_weight)
            nm, ne = math.frexp(ctx.count)
            xm, xe = torch.frexp(vector.masked_fill(~finite, 0.))
            recovered = _restore_fp32_units(
                ((gm * wm) * xm) / (nm * dm),
                ge + we - ne - 2 + xe + shift - de)

            # Nonfinite inputs/upstreams must not be repaired into a
            # finite answer. The formal sample rejects nonfinite costs;
            # preserve an ordinary analytic propagation for this edge.
            beta = delta.new_tensor(ctx.beta)
            direction = units / length.masked_fill(length == 0., 1.)
            if wide is None:
                ratio = vector / beta
            else:
                ratio = torch.where(wide[..., None], (vector / beta) * 8.,
                                    vector / beta)
            slope = torch.where(small & torch.isfinite(length), ratio, direction)
            ordinary = (((grad_output * ctx.stage_weight) / ctx.count) * .25) * slope
            gradient = torch.where(finite, recovered, ordinary)
        # Only the physical delta has a first-order geometry edge. The
        # selected scaled vector is numerical information, not a second
        # contribution to the same predicted/reference geometry.
        return grad_output, gradient, None, None, None, None


class _StageThicknessVJP(torch.autograd.Function):
    """Attach the thickness derivative before a tiny sample-mean VJP rounds.

    `value` already contains the complete original weighted Plate forward,
    but its weighted-thickness input is detached. The original live corner
    graph still receives grad_output unchanged. This edge differentiates
    the same selected thickness differences, with the stage coefficient
    and the plate count retained in binary units through the whole VJP.
    No matching, metric, or public per-pair forward value is changed.
    """

    @staticmethod
    def forward(ctx, value, distance, stage_weight, beta, h0, weight):
        ctx.save_for_backward(distance, *(distance.new_tensor(v)
                                          for v in (beta, h0, weight)))
        ctx.stage_weight = float(np.float32(stage_weight))
        ctx.count = distance.numel()
        return value

    @staticmethod
    def backward(ctx, grad_output):
        distance, beta, h0, weight = ctx.saved_tensors
        with torch.autocast(device_type=distance.device.type, enabled=False):
            finite = torch.isfinite(distance) & torch.isfinite(grad_output)
            rm, re, bm, be, hm, he, wm, we, small = _thickness_binary_parts(
                distance, beta, h0, weight, finite)
            gm, ge = torch.frexp(torch.where(finite, grad_output, 0.))
            sm, se = math.frexp(ctx.stage_weight)
            nm, ne = math.frexp(ctx.count)
            # g * lambda / N * w / h0 * min(distance/(h0*beta), 1).
            # The stage factor and N never form a physical FP32 quotient.
            # Products of normalized mantissas stay comfortably in range.
            base_m = ((gm * sm) * wm) / (nm * hm)
            base_e = ge + se - ne + we - he
            recovered = _restore_fp32_units(
                torch.where(small, base_m * rm / bm, base_m),
                torch.where(small, base_e + re - be, base_e))

            # Nonfinite inputs retain the original propagation instead
            # of being converted into a finite derivative. Actual finite
            # training samples use the joint expression above.
            ratio = distance / h0
            quadratic = ratio < beta
            slope = torch.where(quadratic, ratio.masked_fill(~quadratic, 0.) / beta, 1.)
            original = (((grad_output * ctx.stage_weight) / ctx.count)
                        * weight * slope) / h0
            derivative = torch.where(finite, recovered, original)
        return grad_output, derivative, None, None, None, None


def _weighted_matched_plate_values(terms: PlateCostTerms, weight: float,
                                   stage_units: _PlateStageUnits | None, *,
                                   thickness_parameters: tuple[float, float, float] | None = None):
    result = _reduce_matched_plate(
        terms, weight, stage_units, thickness_parameters=thickness_parameters)
    return result.metric, result.value


def _reduce_matched_plate(terms: PlateCostTerms, weight: float,
                          stage_units: _PlateStageUnits | None, *,
                          thickness_parameters: tuple[float, float, float] | None = None,
                          collect_total_units=False, _defer_direction=False):
    # Preserve the complete old primal/reverse graph, then attach the
    # selected physical actions before per-pair/stage rounding. A dual
    # corner without our private selection metadata must not be silently
    # substituted for a selected physical direction.
    ad = torch.autograd.forward_ad
    distance, tangent = ad.unpack_dual(terms.thickness_mae_normalized)
    corner, corner_tangent = ad.unpack_dual(terms.corner)
    weighted_h, weighted_h_tangent = ad.unpack_dual(terms.weighted_thickness)
    selected = (getattr(terms, "_corner_direction", None)
                if corner_tangent is not None else None)
    if (selected is None and corner_tangent is None and
            (tangent is None or thickness_parameters is None) and
            weighted_h_tangent is None):
        return _reduce_matched_plate_primal(
            terms, weight, stage_units, thickness_parameters=thickness_parameters,
            collect_total_units=collect_total_units)
    if corner_tangent is not None and selected is None:
        raise NotImplementedError("stage corner forward AD requires selected geometry")
    if weighted_h_tangent is not None and (tangent is None or thickness_parameters is None):
        raise NotImplementedError("stage thickness forward AD requires thickness parameters")
    primal_terms = PlateCostTerms(
        corner, weighted_h, distance,
        _recovered_total=getattr(terms, "_recovered_total", None))
    result = _reduce_matched_plate_primal(
        primal_terms, weight, stage_units, thickness_parameters=thickness_parameters,
        collect_total_units=collect_total_units)
    if _defer_direction:
        # The sample-level caller already has the unrounded joint action.
        # Do not first round the Plate action, even as an unused tangent.
        return result
    direction = None
    if (selected is not None and tangent is not None and
            thickness_parameters is not None and thickness_parameters[2] != 0.):
        direction = _joint_plate_stage_direction(
            selected, distance, tangent, weight, *thickness_parameters)
    else:
        if selected is not None:
            direction = _corner_direction_action(selected, stage_weight=weight)
        if tangent is not None and thickness_parameters is not None:
            h_direction = _thickness_stage_direction(
                distance, tangent, weight, *thickness_parameters)
            direction = h_direction if direction is None else direction + h_direction
    if direction is None:
        return result
    return _LossReduction(result.metric, ad.make_dual(result.value, direction),
                          result.tiny_units)


def _reduce_matched_plate_primal(terms: PlateCostTerms, weight: float,
                                 stage_units: _PlateStageUnits | None, *,
                                 thickness_parameters: tuple[float, float, float] | None = None,
                                 collect_total_units=False):
    """Formal weighted Plate reduction with optional joint selected VJPs.

    A subnormal lambda/N can lose its significand before the thickness
    w/h0; a subnormal lambda/(4*N) can likewise round before the corner
    radial slope. The paths are selected using host configuration and
    plate count; ordinary weights and public unweighted matching stay intact.
    """
    distance = terms.thickness_mae_normalized
    joint = (thickness_parameters is not None
             and thickness_parameters[2] > 0.
             and torch.is_grad_enabled() and distance.requires_grad
             and float(np.float32(weight)) / distance.numel()
                 < torch.finfo(torch.float32).tiny)
    if joint:
        # Detach only the thickness penalty's old derivative edge, not the
        # actual selected distance or the corner/own-history computation.
        # Reuse exactly the same forward, including any stage recovery.
        result = _weighted_matched_plate_reduction(
            terms._detach_weighted_thickness(),
            weight, stage_units, collect_total_units=collect_total_units)
        live = _StageThicknessVJP.apply(
            result.value, distance, weight, *thickness_parameters)
    else:
        result = _weighted_matched_plate_reduction(
            terms, weight, stage_units, collect_total_units=collect_total_units)
        live = result.value

    # Matched recompute has retained only the selected live delta for this
    # path; its original per-pair value is detached. Attach precisely one
    # corner VJP, alongside any ordinary or joint thickness edge.
    if stage_units is not None and stage_units.corner_vjp is not None:
        selected = stage_units.corner_vjp
        live = _StageCornerVJP.apply(
            live, selected.delta, selected.scaled, selected.wide, selected.beta, weight)
    return _LossReduction(result.metric, live, result.tiny_units)


def _weighted_matched_plate_reduction(terms: PlateCostTerms, weight: float,
                                      stage_units: _PlateStageUnits | None, *,
                                      collect_total_units=False):
    """Reduce tiny selected Plate terms before physical FP32 rounding.

    Assignment, D4 selection and public per-pair costs remain unchanged.
    On eligible samples, use each selected term's unrounded binary units
    when available and convert its companion from stored physical units
    otherwise. Reduce the selected rows in that common unit, then restore
    the unweighted sample metric and stage-weighted loss independently.
    A one-plate metric remains exactly its public per-pair cost. The
    original live objective supplies the VJP, including both analytic
    radial derivatives and the complete autoregressive graph.
    """
    values = terms.total
    result = _reduce_plate_values(values, weight, collect_total_units=collect_total_units)
    metric, live, units = result
    # Keep a single unit-weight plate's original public forward value.
    # For the final total, however, its unrounded contribution is useful.
    restore_component = values.numel() > 1 or float(np.float32(weight)) != 1.0
    if (stage_units is None or stage_units.corner is None
            or (not restore_component and not collect_total_units)):
        return result

    with torch.no_grad():
        active = (torch.isfinite(values).all() & (values >= 0.).all()
                  & torch.isfinite(metric) & (metric < _CORNER_MEAN_REPAIR_BAND))
        corner = stage_units.corner
        thickness = stage_units.thickness
        chosen_c = corner.valid & active
        chosen_h = (thickness.valid & active if thickness is not None
                    else torch.zeros_like(chosen_c))
        chosen = chosen_c | chosen_h
        # Only split rows where at least one term has valid recovery.
        # Keep ordinary rows' stored total, including its original rounding.
        # Neutralize unused values before converting to the tiny unit.
        shift = torch.full_like(values, -_STAGE_PLATE_UNIT_EXPONENT,
                                dtype=torch.int32)
        stored = _restore_fp32_units(values.masked_fill(~active, 0.), shift)
        stored_c = _restore_fp32_units(
            terms.corner.masked_fill(~(chosen & ~chosen_c), 0.), shift)
        stored_h = _restore_fp32_units(
            terms.weighted_thickness.masked_fill(~(chosen & ~chosen_h), 0.), shift)
        work_c = torch.where(chosen_c, corner.value, stored_c)
        work_h = (torch.where(chosen_h, thickness.value, stored_h)
                  if thickness is not None else stored_h)
        working = torch.where(chosen, work_c + work_h, stored)
        # The physical per-pair cost has already rounded; averaging
        # those rounded values is not equivalent to rounding the sample
        # mean once. This matters even at the default stage weight 1.
        # Share the normal-unit mean, never weight a rounded metric.
        mean_work = working.mean()
        eligible = active & chosen.any() & torch.isfinite(mean_work)
        unit = shift.new_full((), _STAGE_PLATE_UNIT_EXPONENT)
        if values.numel() > 1:
            restored_metric = _restore_fp32_units(mean_work, unit)
            metric = torch.where(eligible & torch.isfinite(restored_metric),
                                 restored_metric, metric)
        wm, we = math.frexp(float(np.float32(weight)))
        restored = _restore_fp32_units(mean_work * wm, unit + we)
        eligible = eligible & torch.isfinite(restored)
        value = torch.where(eligible, restored, live) if restore_component else live
        if collect_total_units:
            recovered_units = _weighted_loss_tiny_units(mean_work, unit, weight, value)
            units = torch.where(eligible, recovered_units, units)
    if torch.is_grad_enabled() and live.requires_grad and restore_component:
        value = _RecoveredForwardValue.apply(live, value)
    return _LossReduction(metric, value, units)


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
        with torch.autocast(device_type=logits.device.type, enabled=False):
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


# Selected radial action: sum(d_i*x_i/max(beta,||x||)) over the chosen
# four corners, then apply lambda/(4*N). For wide vectors x is stored in
# eighth units; its direction is always physical. Use beta as a common
# exact divisor. Quadratic lanes have multiplier one; linear lanes use
# a normalized FP32 approximation to beta/physical_norm, common to all
# three components. No individual coordinate product or corner dot is
# rounded before the final signed reduction.
_CORNER_DIRECTION_UNIT = -640
_CORNER_DIRECTION_LIMBS = 40


def _accumulate_corner_direction(digits, x, d, coefficient, exponent):
    """Exact three stored-FP32 factor products with a binary exponent.

    Split the 48-bit first product at 24 bits before multiplying the
    third significand, so no intermediate exceeds signed int64. Inputs
    are finite [rows,terms]; inactive products have a safe zero index.
    """
    def unpack(v):
        bits = v.resolve_neg().contiguous().view(torch.int32).to(torch.int64)
        exp = (bits >> 23) & 255
        mantissa = ((bits & ((1 << 23) - 1))
                    | ((exp != 0).to(torch.int64) << 23))
        return mantissa, exp.clamp_min(1), bits < 0

    a, ae, sa = unpack(x)
    b, be, sb = unpack(d)
    c, ce, sc = unpack(coefficient)
    ab = a * b
    shift = ae + be + ce - 450 + exponent - _CORNER_DIRECTION_UNIT
    sign = torch.where(sa ^ sb ^ sc, -1, 1)
    mask = (1 << 30) - 1
    for product, offset_bits in (((ab & ((1 << 24) - 1)) * c, 0),
                                 ((ab >> 24) * c, 24)):
        sh = torch.where(product != 0, shift + offset_bits, 0)
        index, offset = sh // 30, sh % 30
        lo = (product & mask) << offset
        hi = (product >> 30) << offset
        digits.scatter_add_(1, torch.cat((index, index + 1, index + 2), dim=-1),
            torch.cat(((lo & mask) * sign,
                       ((lo >> 30) | (hi & mask)) * sign,
                       (hi >> 30) * sign), dim=-1))


def _corner_direction_norm(vector, wide, beta):
    """Normalized physical length; compare without overflow or subnormal rounding."""
    scale, units, length = _scaled_norm_parts(vector)
    sm, se = torch.frexp(scale)
    lm, le = torch.frexp(sm * length)
    shift = (torch.zeros_like(se) if wide is None
             else wide[..., None].to(torch.int32) * 3)
    norm_e = se + le + shift
    bm, be = math.frexp(float(np.float32(beta)))
    small = ((length == 0.) | (norm_e < be)
             | ((norm_e == be) & (lm < bm)))
    return units, length, shift, lm, norm_e, small


def _finish_corner_direction(digits, beta, weight, count):
    """Exact stored stage factor and integer count/beta division, then RN-even."""
    bm, be = math.frexp(float(np.float32(beta)))
    wm, we = math.frexp(float(np.float32(weight)))
    bi, wi = int(bm * (1 << 24)), int(wm * (1 << 24))
    _carry_product_digits(digits)
    digits.mul_(wi)
    magnitude, negative = _radix_magnitude(digits)
    sticky = torch.zeros_like(negative)
    for divisor in (count, bi):
        magnitude, remainder = _divide_direction_radix(magnitude, divisor)
        sticky |= remainder
    unit = _CORNER_DIRECTION_UNIT + we - be - 2
    rounded = _round_fp32_radix(magnitude, unit, extra_sticky=sticky)
    bits = rounded.view(torch.int32) | (negative.to(torch.int32) << 31)
    return bits.view(torch.float32)


def _accumulate_corner_direction_block(bank, a, t, w, beta):
    """Accumulate one bounded block into independent or shared signed rows."""
    finite = torch.isfinite(a).all(-1, keepdim=True) & torch.isfinite(t).all(-1, keepdim=True)
    a, t = a.masked_fill(~finite, 0.), t.masked_fill(~finite, 0.)
    _, _, shift, lm, ne, small = _corner_direction_norm(a, w, beta)
    bm, be = math.frexp(float(np.float32(beta)))
    c = torch.where(small, 1., bm / lm.masked_fill(small, 1.))
    e = torch.where(small, shift, shift + be - ne).to(torch.int64)
    # For a one-axis linear radius the physical slope is exactly
    # sign(x), regardless of the length or beta. Use signed beta as
    # its common numerator rather than a rounded reciprocal. Inspect
    # storage words so the axis test does not depend on FP32 FTZ.
    words = a.contiguous().view(torch.int32)
    nonzero = (words & 0x7fffffff) != 0
    axis = ~small & (nonzero.sum(-1, keepdim=True) == 1)
    beta_word = int(np.float32(beta).view(np.int32))
    signed_beta = ((words & (-2147483648)) | beta_word).view(torch.float32)
    a = torch.where(axis, signed_beta.masked_fill(~nonzero, 0.), a)
    c = torch.where(axis, 1., c)
    e = torch.where(axis, 0, e)
    rows = bank.shape[0]
    _accumulate_corner_direction(
        bank, a.reshape(rows, -1), t.reshape(rows, -1),
        c.expand_as(a).reshape(rows, -1), e.expand_as(a).reshape(rows, -1))
    _carry_product_digits(bank)


@torch.no_grad()
def _recover_corner_direction(selected, stage_weight, *, return_stage_bank=False):
    """Bounded signed product banks; stage path never rounds per-pair actions.

    A normalized beta/norm ratio has a mantissa in [0.5,2] and its
    exponent can be as low as -280. With two FP32 factors, -640 units
    leave room for the smallest nonzero product. Forty 30-bit limbs
    cover the maximal products, int64-sized count, stage significand,
    and the final subnormal rounding cut.
    """
    x = selected.vector.detach()
    d = selected.tangent.detach()
    shape = x.shape[:-2]
    x, d = x.reshape(-1, 4, 3), d.reshape(-1, 4, 3)
    wide = None if selected.wide is None else selected.wide.reshape(-1, 4)
    count = x.shape[0]
    weight = 1. if stage_weight is None else stage_weight
    stage = stage_weight is not None
    if return_stage_bank and not stage:
        raise ValueError("a joint corner numerator requires stage reduction")
    bank = (torch.zeros((1, _CORNER_DIRECTION_LIMBS), dtype=torch.int64,
                        device=x.device) if stage else None)
    values = []
    # At most 4092 scalar coordinate products per block. Per-pair banks
    # are bounded independently; the stage has one cumulative bank.
    rows = max(1, _EOS_DIRECTION_CHUNK // 12)
    for start in range(0, count, rows):
        a, t = x[start:start + rows], d[start:start + rows]
        w = None if wide is None else wide[start:start + rows]
        if not stage:
            bank = torch.zeros((a.shape[0], _CORNER_DIRECTION_LIMBS), dtype=torch.int64,
                               device=x.device)
        _accumulate_corner_direction_block(bank, a, t, w, selected.beta)
        if not stage:
            values.append(_finish_corner_direction(bank, selected.beta, weight, 1))
    if stage:
        if return_stage_bank:
            # Signed numerator in 2**_CORNER_DIRECTION_UNIT, before
            # dividing by 4*N*beta or multiplying by stage weight.
            return bank
        return _finish_corner_direction(bank, selected.beta, weight, count).reshape(())
    return torch.cat(values).reshape(shape)


def _ordinary_corner_direction(selected, stage_weight):
    """Live selected action for mixed AD and nonfinite propagation."""
    x, d, beta, wide = selected
    units, length, _, _, _, small = _corner_direction_norm(x, wide, beta)
    ratio = x.masked_fill(~small, 0.) / beta
    if wide is not None:
        ratio = torch.where(wide[..., None], ratio * 8., ratio)
    linear = units / length.masked_fill(length == 0., 1.)
    slope = torch.where(small, ratio, linear)
    ordinary = (slope * d).sum(dim=(-2, -1)) * .25
    finite = torch.isfinite(x).all(dim=(-2, -1)) & torch.isfinite(d).all(dim=(-2, -1))
    if stage_weight is not None:
        ordinary = ordinary.mean() * stage_weight
        finite = finite.all()
    return ordinary, finite


def _corner_direction_action(selected, *, stage_weight=None):
    """Fixed-selection JVP retaining the ordinary live mixed-AD graph."""
    with torch.autocast(device_type=selected.vector.device.type, enabled=False):
        ordinary, finite = _ordinary_corner_direction(selected, stage_weight)
        with torch.no_grad():
            recovered = _recover_corner_direction(selected, stage_weight)
            value = torch.where(finite, recovered, ordinary.detach())
        if torch.is_grad_enabled() and ordinary.requires_grad:
            return _RecoveredForwardValue.apply(ordinary, value)
        return value


# The thickness stage has a rational derivative, unlike sigmoid. For a
# finite stored distance x and direction d its common numerator is
# d*x (quadratic) or d*h0*beta (linear). Multiply the signed sum by the
# two stored weights and divide by N*h0*h0*beta. No intermediate rounded
# slope, physical derivative, stage factor, or mean is required.
_THICKNESS_DIRECTION_UNIT = -900
_THICKNESS_DIRECTION_LIMBS = 50


def _thickness_quadratic_mask(distance, beta, h0):
    """Compare stored FP32 distances with the exact binary product h0*beta.

    Python binary64 represents a product of two binary32 significands
    exactly (at most 48 bits, exponent safely inside binary64). Round the
    positive threshold *upward* to the next FP32 lattice point so the
    strict comparison is exact on the stored FP32 distance lattice.
    No FP64 device tensor or floating-point device division is involved.
    """
    threshold = float(np.float32(beta)) * float(np.float32(h0))
    if threshold > torch.finfo(torch.float32).max:
        return torch.isfinite(distance)
    rounded = np.float32(threshold)
    if float(rounded) < threshold:
        rounded = np.nextafter(rounded, np.float32(np.inf), dtype=np.float32)
    # Positive FP32 words are monotonically ordered as signed int32;
    # negative zero also compares below every positive threshold. Compare
    # storage bits instead of relying on subnormal FP comparisons.
    word = int(rounded.view(np.int32))
    return distance.resolve_neg().contiguous().view(torch.int32) < word


def _accumulate_thickness_direction_block(quadratic_bank, linear_bank, a, t,
                                          beta, h0, he, beta_word):
    """Store d*x or d*h0*beta, with one group per destination row."""
    finite = torch.isfinite(a) & torch.isfinite(t)
    a = torch.where(finite, a, 0.)
    t = torch.where(finite, t, 0.)
    quadratic = _thickness_quadratic_mask(a, beta, h0)
    _accumulate_direction_products(
        quadratic_bank, t.masked_fill(~quadratic, 0.), a, 0,
        unit_exponent=_THICKNESS_DIRECTION_UNIT)
    # Multiply the linear bank by h0's integer significand below.
    # Its power of two is included here, so both banks share units.
    _accumulate_direction_products(
        linear_bank, t.masked_fill(quadratic, 0.),
        torch.full_like(t, beta_word, dtype=torch.int32).view(torch.float32),
        he - 24, unit_exponent=_THICKNESS_DIRECTION_UNIT)
    _carry_product_digits(quadratic_bank)
    _carry_product_digits(linear_bank)


@torch.no_grad()
def _thickness_direction_numerator(distance, tangent, beta, h0):
    """Signed sum of d*x or d*h0*beta in 2**-900 units, unweighted.

    Fifty radix-2**30 limbs cover the full finite FP32 factor range
    and an int64-sized element count. Carry each bounded block before
    multiplying by the stored h0 significand.
    """
    x = distance.reshape(-1)
    d = tangent.reshape(-1)
    hm, he = math.frexp(float(np.float32(h0)))
    hi = int(hm * (1 << 24))
    beta_word = int(np.float32(beta).view(np.int32))
    bank = torch.zeros((2, _THICKNESS_DIRECTION_LIMBS), dtype=torch.int64,
                       device=x.device)
    for start in range(0, x.numel(), _EOS_DIRECTION_CHUNK):
        a = x[start:start + _EOS_DIRECTION_CHUNK]
        t = d[start:start + _EOS_DIRECTION_CHUNK]
        _accumulate_thickness_direction_block(
            bank[:1], bank[1:], a, t, beta, h0, he, beta_word)
    bank[1:].mul_(hi)
    _carry_product_digits(bank[1:])
    numerator = bank[:1] + bank[1:]
    _carry_product_digits(numerator)
    return numerator


@torch.no_grad()
def _recover_thickness_stage_direction(distance, tangent, stage_weight, beta, h0, weight):
    """One final FP32 round of the signed rational thickness stage action."""
    bm, be = math.frexp(float(np.float32(beta)))
    hm, he = math.frexp(float(np.float32(h0)))
    wm, we = math.frexp(float(np.float32(weight)))
    sm, se = math.frexp(float(np.float32(stage_weight)))
    bi, hi, wi, si = (int(m * (1 << 24)) for m in (bm, hm, wm, sm))
    numerator = _thickness_direction_numerator(distance, tangent, beta, h0)
    numerator.mul_(wi)
    _carry_product_digits(numerator)
    numerator.mul_(si)
    magnitude, negative = _radix_magnitude(numerator)
    # Sequential exact integer division is floor of the product divisor;
    # any discarded remainder contributes the sticky bit, not another
    # intermediate rounding. All divisors individually fit int64.
    sticky = torch.zeros_like(negative)
    for divisor in (distance.numel(), hi, hi, bi):
        magnitude, remainder = _divide_direction_radix(magnitude, divisor)
        sticky |= remainder
    unit = _THICKNESS_DIRECTION_UNIT + we + se - 2 * he - be + 24
    rounded = _round_fp32_radix(magnitude, unit, extra_sticky=sticky)
    bits = rounded.view(torch.int32) | (negative.to(torch.int32) << 31)
    return bits.view(torch.float32).reshape(())


def _ordinary_thickness_stage_direction(distance, tangent, stage_weight, beta, h0, weight):
    if weight == 0.:
        return (tangent * 0.).mean() * stage_weight
    b, h, w = (distance.new_tensor(v) for v in (beta, h0, weight))
    return (_weighted_thickness_action(distance, b, h, w, tangent)
            .mean() * stage_weight)


def _thickness_stage_direction(distance, tangent, stage_weight, beta, h0, weight):
    """Joint thickness action with a live ordinary mixed-AD graph."""
    with torch.autocast(device_type=distance.device.type, enabled=False):
        ordinary = _ordinary_thickness_stage_direction(
            distance, tangent, stage_weight, beta, h0, weight)
        if weight == 0.:
            return ordinary
        with torch.no_grad():
            recovered = _recover_thickness_stage_direction(
                distance.detach(), tangent.detach(), stage_weight, beta, h0, weight)
            finite = torch.isfinite(distance).all() & torch.isfinite(tangent).all()
            value = torch.where(finite, recovered, ordinary.detach())
        if torch.is_grad_enabled() and ordinary.requires_grad:
            return _RecoveredForwardValue.apply(ordinary, value)
        return value


# Cross-term stage derivative. Let C be the unweighted corner numerator
# (including its normalized radial factors), H the unweighted thickness
# numerator, N the matched count, and w the stored thickness weight:
#
#    lambda * (C*h0**2/4 + H*w) / (N*h0**2*beta).
#
# Both C and H are signed integer sums in different binary units. Align
# their *undivided* magnitudes to a common unit; a sticky bit from a
# separate division cannot preserve cancellation with the opposite term.
_JOINT_PLATE_DIRECTION_UNIT = -1100
_JOINT_PLATE_DIRECTION_LIMBS = 68


def _add_shifted_direction_bank(destination, source, shift, factors):
    """Add a signed radix bank times nonnegative integer factors and 2**shift.

    Decode the original sign before extending the bank; copying a
    negative carried top limb as an unsigned digit would corrupt the
    cancellation. Each 24-bit scalar multiplication follows a carry.
    The source is not modified, and the destination is carried on return.
    """
    magnitude, negative = _radix_magnitude(source)
    whole, part = divmod(shift, 30)
    width = magnitude.shape[-1]
    mask = (1 << 30) - 1
    work = torch.zeros_like(destination)
    work[:, whole:whole + width].add_((magnitude << part) & mask)
    if part:
        work[:, whole + 1:whole + width + 1].add_(magnitude >> (30 - part))
    for factor in factors:
        work.mul_(factor)
        _carry_product_digits(work)
    destination.add_(torch.where(negative[:, None], -work, work))
    _carry_product_digits(destination)


@torch.no_grad()
def _finish_joint_plate_direction(corners, thickness, stage_weight, beta, h0, weight, count):
    """One signed rational rounding, independently for each numerator row.

    count is the number of plates represented by each row (one for public
    paired costs, N for the formal stage). The existing 68-limb range
    covers both uses, including extreme stored scalar coefficients.
    """
    bm, be = math.frexp(float(np.float32(beta)))
    hm, he = math.frexp(float(np.float32(h0)))
    wm, we = math.frexp(float(np.float32(weight)))
    sm, se = math.frexp(float(np.float32(stage_weight)))
    bi, hi, wi, si = (int(m * (1 << 24)) for m in (bm, hm, wm, sm))
    unit = _JOINT_PLATE_DIRECTION_UNIT
    numerator = torch.zeros((corners.shape[0], _JOINT_PLATE_DIRECTION_LIMBS),
                            dtype=torch.int64, device=corners.device)
    # h0**2/4 = hi**2 * 2**(2*he-50).
    _add_shifted_direction_bank(numerator, corners,
        _CORNER_DIRECTION_UNIT + 2 * he - 50 - unit, (hi, hi))
    _add_shifted_direction_bank(numerator, thickness,
        _THICKNESS_DIRECTION_UNIT + we - 24 - unit, (wi,))
    numerator.mul_(si)
    magnitude, negative = _radix_magnitude(numerator)
    sticky = torch.zeros_like(negative)
    for divisor in (count, hi, hi, bi):
        if divisor != 1:
            magnitude, remainder = _divide_direction_radix(magnitude, divisor)
            sticky |= remainder
    # lambda/(h0**2*beta) = si/(hi**2*bi) * 2**(se-2*he-be+48).
    output_unit = unit + se - 2 * he - be + 48
    rounded = _round_fp32_radix(magnitude, output_unit, extra_sticky=sticky)
    bits = rounded.view(torch.int32) | (negative.to(torch.int32) << 31)
    return bits.view(torch.float32)


@torch.no_grad()
def _recover_joint_plate_stage_direction(selected, distance, tangent, stage_weight,
                                         beta, h0, weight):
    """Joint signed Plate stage action with one final rational FP32 rounding."""
    corners = _recover_corner_direction(selected, stage_weight, return_stage_bank=True)
    thickness = _thickness_direction_numerator(distance, tangent, beta, h0)
    return _finish_joint_plate_direction(
        corners, thickness, stage_weight, beta, h0, weight, distance.numel()).reshape(())


@torch.no_grad()
def _recover_joint_plate_pair_direction(selected, distance, tangent, fallback,
                                        beta, h0, weight):
    """Independent signed numerator banks, bounded by the coordinate budget.

    A nonfinite input invalidates only its pair, not neighboring finite
    pairs. Preserve the actual previous component direction on that row.
    No global row compaction or device-to-host finite check is required.
    """
    x = selected.vector.detach().reshape(-1, 4, 3)
    d = selected.tangent.detach().reshape(-1, 4, 3)
    wide = None if selected.wide is None else selected.wide.reshape(-1, 4)
    h, dh = distance.detach().reshape(-1), tangent.detach().reshape(-1)
    fallback = fallback.detach().reshape(-1)
    hm, he = math.frexp(float(np.float32(h0)))
    hi = int(hm * (1 << 24))
    beta_word = int(np.float32(beta).view(np.int32))
    rows = max(1, _EOS_DIRECTION_CHUNK // 12)
    values = []
    for start in range(0, h.numel(), rows):
        stop = start + rows
        a, t = x[start:stop], d[start:stop]
        v, dv = h[start:stop], dh[start:stop]
        w = None if wide is None else wide[start:stop]
        finite = (torch.isfinite(a).all((-2, -1)) & torch.isfinite(t).all((-2, -1))
                  & torch.isfinite(v) & torch.isfinite(dv))
        corners = torch.zeros((v.numel(), _CORNER_DIRECTION_LIMBS),
                              dtype=torch.int64, device=v.device)
        quadratic = torch.zeros((v.numel(), _THICKNESS_DIRECTION_LIMBS),
                                dtype=torch.int64, device=v.device)
        linear = torch.zeros_like(quadratic)
        _accumulate_corner_direction_block(corners, a, t, w, beta)
        _accumulate_thickness_direction_block(
            quadratic, linear, v, dv, beta, h0, he, beta_word)
        linear.mul_(hi)
        _carry_product_digits(linear)
        quadratic.add_(linear)
        _carry_product_digits(quadratic)
        recovered = _finish_joint_plate_direction(
            corners, quadratic, 1., beta, h0, weight, 1)
        values.append(torch.where(finite, recovered, fallback[start:stop]))
    return torch.cat(values).reshape(distance.shape)


def _joint_plate_pair_direction(selected, distance, tangent, live, beta, h0, weight):
    """Correct only the public total JVP, preserving its original mixed graph."""
    if (selected.vector.shape != (*distance.shape, 4, 3)
            or selected.tangent.shape != selected.vector.shape
            or distance.shape != tangent.shape or distance.shape != live.shape
            or float(np.float32(selected.beta)) != float(np.float32(beta))):
        raise ValueError("joint paired direction requires aligned selected geometry")
    with torch.autocast(device_type=distance.device.type, enabled=False):
        recovered = _recover_joint_plate_pair_direction(
            selected, distance, tangent, live, beta, h0, weight)
        if torch.is_grad_enabled() and live.requires_grad:
            return _RecoveredForwardValue.apply(live, recovered)
        return recovered


def _joint_plate_stage_direction(selected, distance, tangent, stage_weight,
                                 beta, h0, weight):
    """Finite simultaneous corner/thickness JVP; retain the ordinary live graph."""
    if (float(np.float32(selected.beta)) != float(np.float32(beta)) or
            selected.vector.numel() != 12 * distance.numel() or
            distance.shape != tangent.shape):
        raise ValueError("joint Plate direction requires matching stage geometry and beta")
    with torch.autocast(device_type=distance.device.type, enabled=False):
        corner, finite = _ordinary_corner_direction(selected, stage_weight)
        finite = finite & torch.isfinite(distance).all() & torch.isfinite(tangent).all()
        # Explicitly preserve the previous per-term propagation for genuine
        # nonfinite inputs. This branch introduces a device scalar read
        # only for the simultaneous-dual path, never for ordinary training.
        if not bool(finite.item()):
            return (_corner_direction_action(selected, stage_weight=stage_weight)
                    + _thickness_stage_direction(distance, tangent, stage_weight,
                                                 beta, h0, weight))
        ordinary = corner + _ordinary_thickness_stage_direction(
            distance, tangent, stage_weight, beta, h0, weight)
        value = _recover_joint_plate_stage_direction(
            selected, distance, tangent, stage_weight, beta, h0, weight)
        if torch.is_grad_enabled() and ordinary.requires_grad:
            return _RecoveredForwardValue.apply(ordinary, value)
        return value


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
    with torch.autocast(device_type=logits.device.type, enabled=False):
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


def _reduce_balanced_eos(logits: torch.Tensor, weight: float = 1.0, *,
                         collect_total_units=False, _defer_direction=False):
    # no_grad does NOT disable forward AD. Feed only the primal into the
    # existing numerical recovery and VJP, including its joint tiny-stage
    # custom Function; detached metrics and unit metadata stay non-dual.
    primal, tangent = torch.autograd.forward_ad.unpack_dual(logits)
    if tangent is None:
        return _reduce_balanced_eos_primal(
            logits, weight, collect_total_units=collect_total_units)
    result = _reduce_balanced_eos_primal(
        primal, weight, collect_total_units=collect_total_units)
    if _defer_direction:
        return result
    direction = _balanced_eos_direction(primal, tangent, weight)
    value = torch.autograd.forward_ad.make_dual(result.value, direction)
    return _LossReduction(result.metric, value, result.tiny_units)


def _reduce_balanced_eos_primal(logits: torch.Tensor, weight: float = 1.0, *,
                         collect_total_units=False):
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
    intermediates are needed. Ordinary stage coefficients retain the
    original live analytic VJP. Only when the stored ADD group coefficient
    is subnormal do we attach the joint stage/half/count VJP.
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
        units = None
        if collect_total_units:
            stored_units = _weighted_loss_tiny_units(ordinary, 0, weight, value)
            recovered_units = _weighted_loss_tiny_units(
                mantissa, exponent, weight, value)
            units = torch.where(weighted_risk, recovered_units, stored_units)
    if joint:
        value = _StageEOSVJP.apply(value, logits, weight)
    elif torch.is_grad_enabled() and live.requires_grad:
        value = _RecoveredForwardValue.apply(live, value)
    return _LossReduction(metric, value, units)


def _combine_sample_loss(plate: _LossReduction, eos: _LossReduction) -> torch.Tensor:
    """Round the sum of tiny weighted terms once, with the original VJP.

    The two public terms/metrics remain independently rounded. Their
    unrounded stage contributions can together span a different FP32
    quantum than the sum of those rounded terms. Recovery is restricted
    to the tiny final band, never substitutes for a nonfinite loss, and
    retains no workspace in the backward graph.
    """
    live = plate.value + eos.value
    if plate.tiny_units is None or eos.tiny_units is None:
        return live
    # Keep recovery metadata out of forward AD, just as it is out of the
    # reverse graph. Preserve the incoming sum of the component tangents.
    primal, tangent = torch.autograd.forward_ad.unpack_dual(live)
    if tangent is not None:
        live = primal
    with torch.no_grad():
        work = (torch.autograd.forward_ad.unpack_dual(plate.tiny_units).primal
                + torch.autograd.forward_ad.unpack_dual(eos.tiny_units).primal)
        active = (torch.isfinite(live) & (live >= 0.)
                  & (live < _CORNER_MEAN_REPAIR_BAND)
                  & torch.isfinite(work) & (work >= 0.))
        safe = torch.where(active, work, 0.)
        exponent = torch.full_like(safe, _STAGE_PLATE_UNIT_EXPONENT,
                                   dtype=torch.int32)
        restored = _restore_fp32_units(safe, exponent)
        value = torch.where(active, restored, live)
    if torch.is_grad_enabled() and live.requires_grad:
        value = _RecoveredForwardValue.apply(live, value)
    if tangent is not None:
        value = torch.autograd.forward_ad.make_dual(value, tangent)
    return value


@torch.no_grad()
def _recover_sample_joint_direction(selected, distance, tangent, signed, direction,
                                    plate_weight, eos_weight, beta, h0, thickness_weight):
    """Combine the actual stored finite factors before any branch division.

    For N matched plates, let C, H and E be the existing signed corner,
    thickness and balanced-EOS numerators in their own binary units:
        lambda_p*C/(4*N*beta)
      + lambda_p*w*H/(N*h0**2*beta)
      + lambda_e*E/(2*N).
    Write every positive FP32 scalar as i*2**(e-24). A shared integer
    denominator N*hi*hi*bi preserves even cancellation between terms
    with different stage weights and non-power-of-two coefficients.
    The exponent shifts below include all corresponding powers of two.

    Banks and factors remain on-device int64 (except scalar metadata).
    The host-derived common unit and width cover entire source banks,
    all scalar multipliers, signed carry and the adjacent rounding digit.
    No per-branch division, physical rounding, or FP64 tensor is needed.
    """
    def parts(value):
        m, e = math.frexp(float(np.float32(value)))
        return int(m * (1 << 24)), e

    bi, be = parts(beta)
    hi, he = parts(h0)
    pi, pe = parts(plate_weight)
    ei, ee = parts(eos_weight)
    count = signed.numel() - 1
    contributions = []
    if selected is not None:
        corners = _recover_corner_direction(selected, plate_weight, return_stage_bank=True)
        contributions.append((corners, _CORNER_DIRECTION_UNIT + pe - be - 2,
                              (pi, hi, hi)))
    if tangent is not None and thickness_weight != 0.:
        wi, we = parts(thickness_weight)
        thickness = _thickness_direction_numerator(distance, tangent, beta, h0)
        contributions.append((thickness,
                              _THICKNESS_DIRECTION_UNIT + pe + we - 2*he - be + 24,
                              (pi, wi)))
    eos = _balanced_eos_direction_numerator(signed, direction)
    contributions.append((eos, _EOS_DIRECTION_UNIT + ee - 25, (ei, hi, hi, bi)))

    # At least one guard bit below the smallest FP32 output quantum,
    # and never shift a participating source to the right. Two spare
    # radix limbs cover sum/carry and the adjacent final rounding digit.
    unit = min(-150, *(exponent for _, exponent, _ in contributions))
    limbs = max(
        (-149 - unit) // 30 + 2,
        *((bank.shape[-1]*30 + exponent - unit + 24*len(factors) + 89) // 30
          for bank, exponent, factors in contributions))
    numerator = torch.zeros((1, limbs), dtype=torch.int64, device=signed.device)
    for bank, exponent, factors in contributions:
        _add_shifted_direction_bank(numerator, bank, exponent - unit, factors)

    magnitude, negative = _radix_magnitude(numerator)
    sticky = torch.zeros_like(negative)
    for divisor in (count, hi, hi, bi):
        magnitude, remainder = _divide_direction_radix(magnitude, divisor)
        sticky |= remainder
    rounded = _round_fp32_radix(magnitude, unit, extra_sticky=sticky)
    bits = rounded.view(torch.int32) | (negative.to(torch.int32) << 31)
    return bits.view(torch.float32).reshape(())


def _sample_joint_direction(selected, distance, tangent, logits, eos_tangent,
                            plate_weight, eos_weight, beta, h0, thickness_weight):
    """Finite simultaneous Plate/EOS action, or None for the old fallback.

    Only called for actual geometry and EOS duals in the formal sample
    objective. Keep the ordinary analytic mixed-AD graph; genuine
    nonfinite operands must still propagate through the original branch
    reducers rather than being silently masked in the integer banks.
    """
    count = logits.numel() - 1
    if (count < 1 or logits.shape != eos_tangent.shape or distance.numel() != count
            or (tangent is not None and tangent.shape != distance.shape)
            or (selected is not None and
                (selected.vector.numel() != 12*count or
                 selected.vector.shape != selected.tangent.shape or
                 float(np.float32(selected.beta)) != float(np.float32(beta))))):
        raise ValueError("joint sample direction requires the same matched and ADD count")
    with torch.autocast(device_type=logits.device.type, enabled=False):
        signed, direction = _signed_eos_direction(logits, eos_tangent)
        finite = torch.isfinite(signed).all() & torch.isfinite(direction).all()
        if selected is not None:
            finite = (finite & torch.isfinite(selected.vector).all()
                      & torch.isfinite(selected.tangent).all())
        if tangent is not None:
            finite = finite & torch.isfinite(distance).all() & torch.isfinite(tangent).all()
        if not bool(finite.item()):
            return None
        ordinary = _ordinary_eos_direction(signed, direction, eos_weight)
        if selected is not None:
            corner, _ = _ordinary_corner_direction(selected, plate_weight)
            ordinary = ordinary + corner
        if tangent is not None:
            ordinary = ordinary + _ordinary_thickness_stage_direction(
                distance, tangent, plate_weight, beta, h0, thickness_weight)
        recovered = _recover_sample_joint_direction(
            selected, distance, tangent, signed, direction,
            plate_weight, eos_weight, beta, h0, thickness_weight)
        if torch.is_grad_enabled() and ordinary.requires_grad:
            return _RecoveredForwardValue.apply(ordinary, recovered)
        return recovered


def _reduce_sample_objective(terms, stage_units, logits, plate_weight, eos_weight,
                             thickness_parameters, *, collect_total_units=False):
    """Formal primal/VJP and, when needed, a single joint sample JVP."""
    ad = torch.autograd.forward_ad
    eos_primal, eos_tangent = ad.unpack_dual(logits)
    joint = None
    if eos_tangent is not None:
        distance, tangent = ad.unpack_dual(terms.thickness_mae_normalized)
        _, corner_tangent = ad.unpack_dual(terms.corner)
        selected = (getattr(terms, "_corner_direction", None)
                    if corner_tangent is not None else None)
        if (selected is not None or
                (tangent is not None and thickness_parameters[2] != 0.)):
            joint = _sample_joint_direction(
                selected, distance, tangent, eos_primal, eos_tangent,
                plate_weight, eos_weight, *thickness_parameters)
    # Defer only if a valid joint action was actually computed. This keeps
    # the ordinary and all one-branch/nonfinite paths exactly as before,
    # including the existing primal recovery and custom reverse rules.
    plate = _reduce_matched_plate(
        terms, plate_weight, stage_units, thickness_parameters=thickness_parameters,
        collect_total_units=collect_total_units, _defer_direction=joint is not None)
    eos = _reduce_balanced_eos(
        logits, eos_weight, collect_total_units=collect_total_units,
        _defer_direction=joint is not None)
    value = _combine_sample_loss(plate, eos)
    if joint is not None:
        value = ad.make_dual(value, joint)
    return value, plate.metric, eos.metric


def _balanced_eos(logits: torch.Tensor) -> torch.Tensor:
    return _balanced_eos_values(logits)[1]


def balanced_eos_bce(eos_logits: Sequence[torch.Tensor]) -> torch.Tensor:
    """Equal weight for the ADD group and the single terminal EOS."""
    if len(eos_logits) < 2:
        raise ValueError("balanced EOS requires at least one ADD and one EOS")
    with torch.autocast(device_type=eos_logits[0].device.type, enabled=False):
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
    target_plates.validate_shapes()
    n = target_plates.center.shape[0]
    if n < 1:
        raise ValueError("training requires at least one reference plate")
    if (points.ndim != 3 or points.shape[0] != 1 or points.shape[-1] != 3
            or points.dtype != torch.float32 or point_mask.shape != points.shape[:2]
            or point_mask.dtype != torch.bool or point_mask.device != points.device
            or target_plates.center.device != points.device):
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
    with torch.autocast(device_type=points.device.type, dtype=torch.bfloat16,
                        enabled=(amp == "bf16")):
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
        require_finite_predictions(pred_raw, pred_plates, eos_logits)
    # Drop the outer references to the final cache and unused terminal head.
    # The autograd graph still owns everything needed by the actual losses.
    del memory, state, out, prev, pred_raw

    with torch.autocast(device_type=points.device.type, enabled=False):
        pred = stack_plates(pred_plates)
        del pred_plates
        with phase("train.match"):
            match, stage_units = _match_plate_set(
                pred, target_plates, beta, h0, thickness_weight,
                pair_chunk=pair_chunk,
                # Even a single unit-weight plate can contribute an
                # unrounded tiny value to the final Plate+EOS total.
                # The existing CPU assignment prefilter skips ordinary
                # samples without additional device synchronization.
                collect_stage_units=(n > 1 or float(np.float32(lambda_plate)) != 1.0),
                corner_stage_weight=lambda_plate, collect_total_units=True)
        with phase("train.loss_reduce"):
            terms = match.terms
            collect_total_units = stage_units is not None and stage_units.total_candidate
            logits = _eos_vector(eos_logits)
            loss, plate_loss, eos_loss = _reduce_sample_objective(
                terms, stage_units, logits, lambda_plate, lambda_eos,
                (beta, h0, thickness_weight), collect_total_units=collect_total_units)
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
