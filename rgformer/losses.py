"""FP32 unordered plate supervision and balanced EOS (DESIGN §5, §6.1).

The assignment is a discrete, per-sample CPU decision. Both its detached
cost matrix and the differentiable matched costs share the radial
kernel and D4 reduction; only the selected four vectors are live. No geometric auxiliary targets are used.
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
from ._fp32_words import (_exact_six_product_sum, _exact_four_term_sum, _carry_product_digits,
                          _radix_magnitude, _round_fp32_radix)
from .measurement import phase
from .numeric_contract import require_fp32_scalar
from .geometry import (D4_PERMUTATIONS, MIDPLANE_CORNER_SIGNS, Plate, midplane_corners,
                       require_finite_predictions, stack_plates, take_plates,
                       validate_eos_logit, spatial_norm, _scaled_norm_parts)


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
    """Paired FP32 corner, weighted thickness and normalized-coordinate MAE.

    Thickness MAE is the absolute error in normalized coordinates, before
    division by h0. The total is the same two terms used for assignment.
    """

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


def _gather_d4_corners(delta, selection, permutations):
    """Gather the chosen reference column for each of the four live rows."""
    columns = permutations[selection]  # [..., 4], one column per predicted corner
    indices = columns[..., None, None].expand(*columns.shape, 1, 3)
    return delta.gather(-2, indices).squeeze(-2)  # [..., 4, 3]


def _d4_mean(values):
    """Ordinary FP32 four-term mean in cyclic corner order.

    Opposite-pair grouping also makes the sum invariant to D4 reindexing
    of the prediction, without sorting, extra candidates or rescaling.
    """
    a, b, c, d = values.unbind(-1)
    return ((a + c) + (b + d)) * 0.25


# These thresholds now belong only to the legacy stage/direction paths,
# not to the D4 cost or its discrete permutation selection.
_STAGE_TINY_COST_BAND = 2.0 ** -125
_CORNER_DIRECTION_REPAIR_CHUNK = 4096


def _corner_radial_work_units(delta, beta, *, unit_exponent):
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


# Keep potentially restorable unweighted costs in normal working units.
# Even the smallest positive cost that could yield a nonzero FP32
# result after the largest finite stage coefficient is about 2**-278;
# relative to 2**-160 it lies within the normal FP32 range. This unit
# belongs only to the stage workspace, not the matrix or public costs.
_STAGE_PLATE_UNIT_EXPONENT = -160


class _TermStageUnits(NamedTuple):
    valid: torch.Tensor
    value: torch.Tensor


class _PlateStageUnits(NamedTuple):
    corner: _TermStageUnits | None
    total_candidate: bool = False


class _CornerCost(NamedTuple):
    value: torch.Tensor
    stage_units: _TermStageUnits | None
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
    valid = ((physical >= 0.) & (physical < _STAGE_TINY_COST_BAND)
             & torch.isfinite(chosen).all(dim=(-2, -1)))
    radial = _corner_radial_work_units(
        chosen.masked_fill(~valid[..., None, None], 0.), beta,
        unit_exponent=_STAGE_PLATE_UNIT_EXPONENT)
    mean = _d4_mean(radial)
    valid &= torch.isfinite(mean)
    return _TermStageUnits(valid, mean.masked_fill(~valid, 0.))


def _d4_corner_result(delta, beta, corner_indices, permutations, *,
                      collect_stage_units=False, collect_direction=False):
    """DESIGN §5.3: a 4x4 cost table, eight four-term means, one minimum.

    Only the permutation decision is detached. Matched training gathers
    four original live vectors and recomputes the same native radial mean.
    Matrix tiles never build a radial backward graph or eight copies of
    the corner vectors.
    """
    with torch.no_grad():
        radial = _radial_corner_terms(delta.detach(), beta)  # [..., 4, 4]
        means = _d4_mean(radial[..., corner_indices, permutations])  # [..., 8]
        best = means.min(dim=-1)

    selection = best.indices if collect_direction else None
    live_required = torch.is_grad_enabled() and delta.requires_grad
    if not live_required and not collect_stage_units:
        return _CornerCost(best.values, None, selection)

    chosen = _gather_d4_corners(delta, best.indices, permutations)
    stage_units = (_selected_corner_stage_units(chosen, best.values, beta)
                   if collect_stage_units else None)
    value = (_d4_mean(_radial_corner_terms(chosen, beta))
             if live_required else best.values)
    return _CornerCost(value, stage_units, selection)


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
        for start in range(0, factors.shape[0], _CORNER_DIRECTION_REPAIR_CHUNK):
            block = factors[start:start + _CORNER_DIRECTION_REPAIR_CHUNK]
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
                collect_stage_units: bool = False) -> tuple[PlateCostTerms, _PlateStageUnits | None]:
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
    weighted_h = _weighted_thickness_rho(abs_h, beta, h0, thickness_weight)
    corner = _d4_corner_result(
        delta, beta, corner_indices, permutations,
        collect_stage_units=collect_stage_units,
        collect_direction=has_corner_direction)
    value = corner.value
    if has_corner_direction:
        # Explicit legacy forward-mode callers remain transitional until
        # the later matched/stage direction migrations. Ordinary reverse
        # mode uses the native norm and radial operations above.
        chosen = _gather_d4_corners(
            delta, corner.selection, permutations)
        tangent = _selected_corner_tangent(unpacked, corner.selection, permutations)
        direction = _SelectedCornerDirection(chosen, tangent, beta)
        value = ad.make_dual(value, _corner_direction_action(direction))
    terms = PlateCostTerms(value, weighted_h, abs_h)
    if has_corner_direction:
        # Private, per-call metadata. Tuple replacement cannot retain a
        # stale direction, and stage dispatch requires an actual dual.
        terms._corner_direction = direction
    if not collect_stage_units:
        return terms, None
    # Only the legacy corner workspace remains until the stage migration.
    assert corner.stage_units is not None
    return terms, _PlateStageUnits(corner.stage_units)


@torch.no_grad()
def plate_cost_matrix(pred: Plate, target: Plate, beta: float, h0: float,
                      thickness_weight: float, *,
                      pair_chunk: int = DEFAULT_PAIR_CHUNK) -> torch.Tensor:
    """Detached FP32 [N,M] costs on the input device."""
    _validate_pair(pred, target)
    beta, h0, thickness_weight = _cost_parameters(beta, h0, thickness_weight)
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
                    beta=beta, h0=h0, thickness_weight=thickness_weight)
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
                         thickness_weight: float, *, collect_stage_units=False):
    """Elementwise costs for already validated pairs and cost scalars."""
    with fp32(pred.center):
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
            collect_stage_units=collect_stage_units)


def matched_plate_terms(pred: Plate, target: Plate, beta: float, h0: float,
                        thickness_weight: float) -> PlateCostTerms:
    """Elementwise paired FP32 costs [N], retaining original gradients."""
    _validate_pair(pred, target, matched=True)
    beta, h0, thickness_weight = _cost_parameters(beta, h0, thickness_weight)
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
    Called with equal, nonempty plate sets and validated cost scalars.
    """
    n = pred.center.shape[0]
    if collect_total_units and corner_stage_weight is None:
        raise ValueError("total loss workspace requires the stage Plate weight")
    total_candidate = False
    host_assignment = n * n >= _HOST_ASSIGNMENT_MIN_PAIRS
    with torch.no_grad():
        with phase("match.cost_matrix"):
            cost = _plate_cost_matrix(
                pred, target, beta, h0, thickness_weight,
                pair_chunk=pair_chunk, host_assignment=host_assignment)
            if host_assignment:
                cost_cpu = cost
                del cost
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
                        < 2.0 * _STAGE_TINY_COST_BAND)
                collect_stage_units = (
                    (collect_stage_units or total_candidate)
                    and selected_mean < 2.0 * _STAGE_TINY_COST_BAND)
            del cost_cpu
        with phase("match.indices_to_device"):
            row_idx = torch.as_tensor(row, device=pred.center.device, dtype=torch.long)
            col_idx = torch.as_tensor(col, device=pred.center.device, dtype=torch.long)
    with phase("match.matched_recompute"):
        terms, stage_units = _matched_plate_terms(
            take_plates(pred, row_idx), take_plates(target, col_idx),
            beta, h0, thickness_weight, collect_stage_units=collect_stage_units)
    if total_candidate:
        # The scalar total may need recovery even when no tiny geometric
        # workspace or joint VJP was requested by the matched recompute.
        if stage_units is None:
            stage_units = _PlateStageUnits(None)
        stage_units = stage_units._replace(total_candidate=True)
    return PlateMatch(row_idx, col_idx, terms), stage_units


def match_plate_set(pred: Plate, target: Plate, beta: float, h0: float,
                    thickness_weight: float, *,
                    pair_chunk: int = DEFAULT_PAIR_CHUNK) -> PlateMatch:
    """One global Hungarian assignment and live FP32 matched recompute."""
    _validate_pair(pred, target, matched=True)
    beta, h0, thickness_weight = _cost_parameters(beta, h0, thickness_weight)
    return _match_plate_set(pred, target, beta, h0, thickness_weight,
                            pair_chunk=pair_chunk)[0]


def _eos_vector(eos_logits: Sequence[torch.Tensor]) -> torch.Tensor:
    # The sequence guard or standalone EOS boundary already checked metadata.
    # Stack the original tensors so EOS supervision remains differentiable.
    return torch.stack([x.reshape(()) for x in eos_logits])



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
              & (physical < _STAGE_TINY_COST_BAND))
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



def _weighted_matched_plate_values(terms: PlateCostTerms, weight: float,
                                   stage_units: _PlateStageUnits | None):
    result = _reduce_matched_plate(terms, weight, stage_units)
    return result.metric, result.value


def _reduce_matched_plate(terms: PlateCostTerms, weight: float,
                          stage_units: _PlateStageUnits | None, *,
                          collect_total_units=False, _defer_direction=False):
    """Reduce live terms; native thickness keeps its ordinary derivative.

    The old corner-only forward-AD selection remains transitional. Any
    thickness tangent is taken from the native weighted term, never rebuilt
    from the physical error or combined in a separate integer workspace.
    """
    ad = torch.autograd.forward_ad
    corner, corner_tangent = ad.unpack_dual(terms.corner)
    weighted_h, weighted_h_tangent = ad.unpack_dual(terms.weighted_thickness)
    if corner_tangent is None and weighted_h_tangent is None:
        return _weighted_matched_plate_reduction(
            terms, weight, stage_units, collect_total_units=collect_total_units)

    selected = (getattr(terms, "_corner_direction", None)
                if corner_tangent is not None else None)
    if corner_tangent is not None and selected is None:
        raise NotImplementedError("stage corner forward AD requires selected geometry")
    distance = ad.unpack_dual(terms.thickness_mae_normalized).primal
    primal_terms = PlateCostTerms(corner, weighted_h, distance)
    result = _weighted_matched_plate_reduction(
        primal_terms, weight, stage_units, collect_total_units=collect_total_units)
    if _defer_direction:
        # Only the remaining corner/EOS joint caller may defer this action.
        return result

    direction = (_corner_direction_action(selected, stage_weight=weight)
                 if selected is not None else None)
    if weighted_h_tangent is not None:
        h_direction = weighted_h_tangent.mean() * weight
        direction = h_direction if direction is None else direction + h_direction
    if direction is None:
        return result
    return _LossReduction(result.metric, ad.make_dual(result.value, direction),
                          result.tiny_units)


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
    original live objective supplies the VJP, including the native
    corner gradient and the complete autoregressive graph.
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
                  & torch.isfinite(metric) & (metric < _STAGE_TINY_COST_BAND))
        corner = stage_units.corner
        chosen = corner.valid & active
        # Only selected legacy corner rows have a separate workspace.
        # Thickness contributes its already computed FP32 physical term.
        # Keep all other rows' stored total and neutralize unused lanes.
        shift = torch.full_like(values, -_STAGE_PLATE_UNIT_EXPONENT,
                                dtype=torch.int32)
        stored = _restore_fp32_units(values.masked_fill(~active, 0.), shift)
        stored_h = _restore_fp32_units(
            terms.weighted_thickness.masked_fill(~chosen, 0.), shift)
        working = torch.where(chosen, corner.value + stored_h, stored)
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
    with fp32(selected.vector):
        ordinary, finite = _ordinary_corner_direction(selected, stage_weight)
        with torch.no_grad():
            recovered = _recover_corner_direction(selected, stage_weight)
            value = torch.where(finite, recovered, ordinary.detach())
        if torch.is_grad_enabled() and ordinary.requires_grad:
            return _RecoveredForwardValue.apply(ordinary, value)
        return value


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
                  & (live < _STAGE_TINY_COST_BAND)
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
def _recover_sample_joint_direction(selected, signed, direction,
                                    plate_weight, eos_weight):
    """Legacy corner/EOS-only joint action, pending the R23 migration.

    No thickness contribution is reconstructed here: a native thickness
    tangent uses the ordinary component sum in _reduce_sample_objective.
    """
    def parts(value):
        m, e = math.frexp(float(np.float32(value)))
        return int(m * (1 << 24)), e

    bi, be = parts(selected.beta)
    pi, pe = parts(plate_weight)
    ei, ee = parts(eos_weight)
    count = signed.numel() - 1
    corners = _recover_corner_direction(selected, plate_weight, return_stage_bank=True)
    eos = _balanced_eos_direction_numerator(signed, direction)
    # Common denominator N*bi for lambda_p*C/(4*N*beta)
    # and lambda_e*E/(2*N).
    contributions = (
        (corners, _CORNER_DIRECTION_UNIT + pe - be - 2, (pi,)),
        (eos, _EOS_DIRECTION_UNIT + ee - 25, (ei, bi)),
    )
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
    for divisor in (count, bi):
        magnitude, remainder = _divide_direction_radix(magnitude, divisor)
        sticky |= remainder
    rounded = _round_fp32_radix(magnitude, unit, extra_sticky=sticky)
    bits = rounded.view(torch.int32) | (negative.to(torch.int32) << 31)
    return bits.view(torch.float32).reshape(())


def _sample_joint_direction(selected, logits, eos_tangent, plate_weight, eos_weight):
    """Remaining finite corner/EOS-only joint action, or None for fallback."""
    count = logits.numel() - 1
    if (count < 1 or logits.shape != eos_tangent.shape
            or selected.vector.numel() != 12*count
            or selected.vector.shape != selected.tangent.shape):
        raise ValueError("joint sample direction requires the same matched and ADD count")
    with fp32(logits):
        signed, direction = _signed_eos_direction(logits, eos_tangent)
        finite = (torch.isfinite(signed).all() & torch.isfinite(direction).all()
                  & torch.isfinite(selected.vector).all()
                  & torch.isfinite(selected.tangent).all())
        if not bool(finite.item()):
            return None
        corner, _ = _ordinary_corner_direction(selected, plate_weight)
        ordinary = corner + _ordinary_eos_direction(signed, direction, eos_weight)
        recovered = _recover_sample_joint_direction(
            selected, signed, direction, plate_weight, eos_weight)
        if torch.is_grad_enabled() and ordinary.requires_grad:
            return _RecoveredForwardValue.apply(ordinary, recovered)
        return recovered


def _reduce_sample_objective(terms, stage_units, logits, plate_weight, eos_weight,
                             *, collect_total_units=False):
    """Formal primal/VJP and transitional corner/EOS-only direction."""
    ad = torch.autograd.forward_ad
    eos_primal, eos_tangent = ad.unpack_dual(logits)
    joint = None
    if eos_tangent is not None:
        _, h_tangent = ad.unpack_dual(terms.weighted_thickness)
        _, corner_tangent = ad.unpack_dual(terms.corner)
        selected = (getattr(terms, "_corner_direction", None)
                    if corner_tangent is not None else None)
        if selected is not None and h_tangent is None:
            joint = _sample_joint_direction(
                selected, eos_primal, eos_tangent, plate_weight, eos_weight)
    # When thickness carries a native tangent, sum the component actions
    # instead of reconstructing or replacing its derivative.
    plate = _reduce_matched_plate(
        terms, plate_weight, stage_units,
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
                collect_total_units=collect_total_units)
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
