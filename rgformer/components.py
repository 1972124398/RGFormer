"""Shared neural primitives for DESIGN §3, §4, §8.3 and §9.1.

Feature Linear/Conv/MLP operations follow the caller's autocast. Geometry
and reductions explicitly disable autocast; callers own residual order.
"""
from __future__ import annotations

from collections.abc import Sequence
import math

import torch
from torch import nn
from torch.nn import functional as F

from ._fp32_words import (_mantissa_product_parts, _two_sum, add_words, sum_words,
                          _accumulate_fp32_products, _carry_product_digits,
                          _round_fp32_radix, _round_scaled_fp32_radix,
                          _accumulate_fp32_mean_terms, _round_fp32_mean_digits,
                          _normalized_fp32_radix, _round_fp32_population_std,
                          _population_integer_moments, _round_fp32_joint_moment_vjp,
                          _round_fp32_std_vjp, _round_fp32_std_jvp,
                          _radix_magnitude, _unsigned_radix_product, _fp32_word_integer)


def fp32(x: torch.Tensor):
    return torch.autocast(device_type=x.device.type, enabled=False)


def _activation_needs_analytic_ad(x: torch.Tensor) -> bool:
    """A local dual needs the stable derivative even without a reverse graph."""
    return ((torch.is_grad_enabled() and x.requires_grad)
            or torch.autograd.forward_ad.unpack_dual(x).tangent is not None)


def _softplus_jacobian_action(x, grad_output):
    """Shared diagonal Jacobian action for reverse and forward AD."""
    with fp32(x):
        # Match the default Softplus linear branch (x > 20).
        # Form the bounded slope before multiplying by g: exp(x)*g
        # can overflow in SoftplusBackward even if g*sigmoid(x) fits.
        slope = torch.where(x > 20.0, 1.0, torch.sigmoid(x))
        normal = grad_output * slope

        # On the positive, still nonlinear branch, sigma(x) =
        # 1 - exp(-x)/(1+exp(-x)). Native sigmoid first rounds its
        # denominator 1+exp(-x); that can round the slope to one
        # prematurely and erase its live curvature. Apply the small
        # complement to the incoming gradient *before* subtraction.
        # Restrict this evaluation to the well-conditioned upper
        # branch (complement <= exp(-8)), so there is no large
        # cancellation of the incoming gradient. Keep the exact
        # native Softplus threshold: x==20 is nonlinear, x>20 linear.
        # Nonfinite upstream values retain the original propagation;
        # neutralize inactive operands before the extra arithmetic.
        upper = ((x >= 8.0) & (x <= 20.0)
                 & torch.isfinite(grad_output))
        upper_x = torch.where(upper, x, 8.0)
        upper_g = torch.where(upper, grad_output, 0.0)
        t = torch.exp(-upper_x)
        complement = t / (1.0 + t)
        corrected = torch.addcmul(upper_g, upper_g, complement,
                                 value=-1.0)
        # A subtraction of equal signed zeros may produce +0. Use
        # the equivalent product at zero to preserve its sign and
        # the live derivative with respect to the upstream gradient.
        corrected = torch.where(upper_g == 0.0,
                                upper_g * (1.0 - complement),
                                corrected)
        normal = torch.where(upper, corrected, normal)

        # In the very negative tail, sigmoid(x) == exp(x) to far
        # better than FP32 precision, but exp(x) can itself round
        # to zero before a large finite upstream gradient is applied.
        # Quarter the exponent (exact binary scaling) and multiply
        # the upstream first. Each factor is <= 1, so no intermediate
        # overflows; if the final product is representable, the
        # earlier products have larger magnitude. For x so negative
        # that even exp(x/4) underflows, any finite FP32 g*exp(x)
        # is already unrepresentable. Neutral inactive lanes keep
        # large positive x out of the exponential.
        tail = x < -80.0
        factor = torch.exp(torch.where(tail, x, 0.0) * 0.25)
        recovered = (((grad_output * factor) * factor) * factor) * factor
        return torch.where(tail, recovered, normal)


class _FP32Softplus(torch.autograd.Function):
    """Default Softplus forward, with a bounded and range-safe analytic VJP and JVP."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        ctx.save_for_forward(x)
        return F.softplus(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return _softplus_jacobian_action(x, grad_output)

    @staticmethod
    def jvp(ctx, tangent):
        (x,) = ctx.saved_tensors
        return _softplus_jacobian_action(x, tangent)


def fp32_softplus(x: torch.Tensor) -> torch.Tensor:
    """Shared FP32 Softplus for positive geometry sizes and EOS BCE.

    Keep PyTorch's default forward (beta=1, threshold=20), including its
    rounding, no-grad behavior and non-finite input semantics. The local
    VJP and JVP are reordered to preserve finite upstream-weighted derivatives.
    """
    with fp32(x):
        x = x.float()
        if _activation_needs_analytic_ad(x):
            return _FP32Softplus.apply(x)
        return F.softplus(x)




def _layer_norm_work_moments(delta, unit, eps, *, return_scaled=False):
    """Same FP32 translated population moments used by the protected path."""
    scaled = delta / unit
    centered = scaled - scaled.mean(dim=-1, keepdim=True)
    # var(delta) + eps = unit**2 * (var(scaled) + eps/unit**2).
    # Avoid forming unit**2. A genuine constant row uses unit=1.
    eps_scaled = math.sqrt(eps) / unit
    denom = (centered.square().mean(dim=-1, keepdim=True)
             + eps_scaled.square()).sqrt()
    normalized = centered / denom
    if return_scaled:
        return normalized, denom, scaled
    return normalized, denom


def _layer_norm_affine_direction(upstream, weight):
    """Represent finite wide or uniformly tiny g*weight in a row unit.

    Select by actual paired operand exponents, not separate maxima. No
    product is formed before the decision. A large product is scaled down
    before multiplication; uniformly tiny nonzero products are scaled up
    before they can lose bits that the inverse standard deviation would
    otherwise amplify. Keep both factors live for mixed derivatives.
    """
    with torch.no_grad():
        g = upstream.detach()
        w = weight.detach()
        _, ge = torch.frexp(g.abs())
        _, we = torch.frexp(w.abs())
        gn = _stored_fp32_nonzero(g)
        wn = _stored_fp32_nonzero(w)
        nonzero = gn & wn
        finite = (torch.isfinite(g).all(dim=-1, keepdim=True)
                  & torch.isfinite(w).all())
        # A zero pair must not set the maximum of a negative exponent
        # bank to zero. -512 is below the sum of any two stored FP32
        # nonzero frexp exponents, including subnormals.
        product_exponent = torch.where(nonzero, ge + we, -512)
        peak_exponent = product_exponent.amax(dim=-1, keepdim=True)
        shift = torch.where(finite & (peak_exponent > 128),
                            (peak_exponent - 64).clamp(0, 192), 0)
        # The paired exponent sum bounds the product from above. Only
        # uniformly small products enter this recovery; ordinary rows
        # and true zero directions retain their old arithmetic. Aim for
        # a work exponent of -32, with at most 120 bits of amplification.
        # The cap also lets a structural-zero pair assign the *entire*
        # scale to its zero operand without overflowing its other factor.
        tiny = finite & (peak_exponent != -512) & (peak_exponent <= -120)
        shift = torch.where(tiny, (peak_exponent + 32).clamp(-120, 0), shift)

        # The two divisors must be normal FP32 powers of two. Balance
        # live nonzero operands wherever possible. Negative shifts use
        # divisors <= 1, positive shifts divisors >= 1.
        gshift = torch.div(shift + ge - we, 2, rounding_mode="floor")
        lower = torch.where(shift < 0, shift, (shift - 120).clamp_min(0))
        upper = torch.where(shift < 0, 0, shift.clamp_max(120))
        gshift = torch.maximum(gshift, lower)
        gshift = torch.minimum(gshift, upper)
        # In the tiny bank a zero pair may contain an arbitrarily large
        # finite other operand. Scale only the zero, not that operand:
        # this avoids a false 0*Inf and retains both live AD operands.
        gshift = torch.where(tiny & ~gn, shift, gshift)
        gshift = torch.where(tiny & gn & ~wn, 0, gshift)
        gunit = torch.ldexp(torch.ones_like(upstream), gshift)
        wunit = torch.ldexp(torch.ones_like(upstream), shift - gshift)
    return (upstream / gunit) * (weight / wunit), shift


def _layer_norm_restore_work(value, shift):
    """Combine a finite work mantissa with a physical binary exponent.

    Split the final exponent into normal FP32 powers, including when the
    total scale itself cannot be represented. Clamp only beyond the
    rounding range of the normalized mantissa, not the value's magnitude.
    """
    mantissa, exponent = torch.frexp(value)
    exponent = (exponent + shift).clamp(-151, 129)
    first = exponent.clamp(-100, 100)
    return torch.ldexp(torch.ldexp(mantissa, first), exponent - first)


def _layer_norm_post_affine(ordinary, numerator, denominator, shift, weight,
                            *, force=None):
    """Apply an output affine factor without rounding the bare JVP first.

    Only exceptional lanes (a nonnormal or nonfinite bare value) use
    separate normal binary work units for the live numerator, denominator
    and learned weight. A zero weight can then annihilate a finite real
    derivative even when its unweighted FP32 representation is infinite.
    The ordinary path, including genuine nonfinite operands, is unchanged.
    """
    with torch.no_grad():
        bad = (~torch.isfinite(ordinary)
               | (ordinary.abs() < torch.finfo(torch.float32).tiny))
        if force is not None:
            bad = bad | force
        repair = (bad & torch.isfinite(numerator)
                  & torch.isfinite(denominator) & (denominator > 0.)
                  & torch.isfinite(weight))
        # Exponents are detached, while all multiplicands stay live.
        # Normal powers of two also lift stored subnormals into a normal
        # working range before multiplication/division.
        def binary_unit(value):
            exponent = _stored_fp32_frexp(value.detach())[1]
            exponent = exponent.clamp(-120, 120)
            return torch.ldexp(torch.ones_like(value), exponent), exponent

        # Neutralize inactive operands before computing their work units.
        nv = torch.where(repair, numerator.detach(), 0.)
        dv = torch.where(repair, denominator.detach(), 1.)
        wv = torch.where(repair, weight.detach(), 1.)
        nu, ne = binary_unit(nv)
        du, de = binary_unit(dv)
        wu, we = binary_unit(wv)
    n = torch.where(repair, numerator, 0.) / nu
    d = torch.where(repair, denominator, 1.) / du
    w = torch.where(repair, weight, 1.) / wu
    restored = _layer_norm_restore_work((n / d) * w,
                                        shift + ne - de + we)
    # Do not feed an overflowing bare value into a zero affine lane.
    native = (torch.where(repair, 0., ordinary)
              * torch.where(repair, 1., weight))
    return torch.where(repair, restored, native)


def _layer_norm_radial_recovery(ordinary, scaled, normalized, denom, unit,
                                direction, centered, tangent, direction_shift,
                                affine_shift, eps, post_weight=None):
    """Recover severely cancelled protected-row radial directions.

    For v=delta/unit, c=v-mean(v), d=sqrt(mean(c*c)+eps/unit**2),
    write the working direction h as r + a*v + constant. Then

      J(h) = (r_center - n*mean(n*r_center))/(unit*d)
             + a*n*eps/(unit**3*d**2),  n=c/d.

    The second term must not be formed from 1-mean(n*n): the stored
    n may already have rounded away every bit of epsilon. Anchor a at
    the extrema of v. Recover the numerator of r from a six-product
    determinant of the actual stored working operands, rather than
    subtracting two rounded nearly equal directions. The original live
    determinant expression supplies its analytic derivatives.

    Only severely cancelled, finite, well-scaled rows enter this path.
    One compact row selection avoids running integer contractions on
    every protected or inactive row.
    """
    with torch.no_grad():
        cpeak = centered.detach().abs().amax(-1, keepdim=True)
        tpeak = tangent.detach().abs().amax(-1, keepdim=True)
        lo, hi = torch.aminmax(scaled.detach(), dim=-1, keepdim=True)
        candidate = (torch.isfinite(cpeak) & torch.isfinite(tpeak)
                     & torch.isfinite(denom) & torch.isfinite(lo)
                     & torch.isfinite(hi)
                     & (cpeak >= 2.**-64)
                     & (tpeak <= cpeak * (64 * torch.finfo(torch.float32).eps))
                     & (hi - lo >= 2.**-16) & (denom >= 2.**-16))
        rows = candidate.reshape(-1).nonzero(as_tuple=True)[0]
    if rows.numel() == 0:
        return ordinary

    width = scaled.shape[-1]
    def row_bank(value):
        return value.reshape(-1, value.shape[-1]).index_select(0, rows)

    v, h = row_bank(scaled), row_bank(direction)
    n, d = row_bank(normalized), row_bank(denom)
    with torch.no_grad():
        low = v.detach().argmin(-1, keepdim=True)
        high = v.detach().argmax(-1, keepdim=True)
    v0, v1 = v.gather(-1, low), v.gather(-1, high)
    h0, h1 = h.gather(-1, low), h.gather(-1, high)
    span, hspan = v1 - v0, h1 - h0

    # (h-h0)*(v1-v0) - (h1-h0)*(v-v0)
    # = h*v1 - h*v0 - h0*v1 - h1*v + h1*v0 + h0*v.
    # Keep the analytic graph; only the first-order stored value of
    # this determinant is repaired by the shared bounded integer sum.
    det = (h - h0) * span - hspan * (v - v0)
    with torch.no_grad():
        lanes = torch.arange(det.numel(), device=det.device)
        factors = tuple(x.detach().unsqueeze(-1) for x in
                        (h, v1, -h, v0, -h0, v1,
                         -h1, v, h1, v0, h0, v))
    det = _SelectedProductReduction.apply(det, lanes, *factors)
    residual = det / span
    residual = residual - residual.mean(-1, keepdim=True)
    residual = residual - n * (residual * n).mean(-1, keepdim=True)
    residual = residual - residual.mean(-1, keepdim=True)

    with torch.no_grad():
        feature_shift = torch.frexp(row_bank(unit))[1] - 1
        work_shift = row_bank(direction_shift)
        if affine_shift is not None:
            work_shift = work_shift + row_bank(affine_shift)
        eps_mantissa, eps_shift = math.frexp(eps)

    transverse_shift = work_shift - feature_shift
    transverse = _layer_norm_restore_work(residual / d, transverse_shift)
    # Epsilon is a normal mantissa plus an integer exponent. Its square
    # scaled by the feature unit would underflow for large feature rows.
    # Restore the complete physical exponent only after computing the
    # bounded working radial coefficient. Re-center n as in the original
    # final projection, preventing a common-direction leakage.
    radial = (((hspan / span) / d) / d) * eps_mantissa
    radial = radial * (n - n.mean(-1, keepdim=True))
    radial_shift = work_shift - 3 * feature_shift + eps_shift
    radial_work = radial
    radial = _layer_norm_restore_work(radial_work, radial_shift)
    recovered = transverse + radial
    if post_weight is not None:
        # If the sum is outside normal FP32 range, apply the output
        # weight to both physical components before their final addition.
        # Otherwise retain the original radial sum and affine ordering.
        with torch.no_grad():
            risky = ((~torch.isfinite(recovered)
                      | (recovered.abs() < torch.finfo(torch.float32).tiny))
                     & torch.isfinite(residual) & torch.isfinite(d)
                     & (d > 0.) & torch.isfinite(radial_work)
                     & torch.isfinite(post_weight))
        weighted_transverse = _layer_norm_post_affine(
            transverse, residual, d, transverse_shift, post_weight, force=risky)
        weighted_radial = _layer_norm_post_affine(
            radial, radial_work, torch.ones_like(d), radial_shift,
            post_weight, force=risky)
        native = (torch.where(risky, 0., recovered)
                  * torch.where(risky, 1., post_weight))
        recovered = torch.where(risky, weighted_transverse + weighted_radial,
                                native)
    return ordinary.reshape(-1, width).index_copy(0, rows, recovered).reshape_as(ordinary)


def _layer_norm_constant_recovery(ordinary, delta, denom, work_direction,
                                  tangent, direction_peak, upstream, affine_weight,
                                  *, post_weight=None, bare_ordinary=None):
    """Repair the centered Jacobian of selected constant feature rows.

    A true constant row has J(h)_i = (C*h_i - sum(h))/(C*sqrt(eps)).
    When large opposite-sign directions coexist with tiny lanes, two
    floating point centerings may both lose the small common component.
    The same loss occurs for same-sign directions with a lane close to
    their mean, even if no opposite-sign cancellation is present. Rounded
    affine products can also make a genuinely nonconstant direction look
    exactly constant. Select on the centered residual in its working
    unit, not on the rounded physical VJP (which can itself overflow).
    Recover the signed numerator from the original stored factors, not
    from the rounded/scaled h. With affine, h_i is the exact product
    g_i*w_i, which need not itself be representable in FP32.

    The row sum is accumulated once. Reuse its signed radix digits in
    bounded lane blocks; multiply each exact lane product by C before
    subtracting the sum. Apply a normal reciprocal mantissa and its
    separate exponent directly to the integer numerator. This avoids
    rounding the centered direction before epsilon amplification.
    For an affine JVP the weight instead belongs AFTER the centered
    numerator. Incorporate its stored mantissa and exponent at writeback
    so a bare derivative cannot overflow or lose a subnormal lane first.
    Keep the existing analytic graph for mixed derivatives/JVP.
    """
    width = delta.shape[-1]
    # The production feature widths are much smaller. The integer count
    # must be exactly representable in FP32 and in the limb products.
    if width < 2 or width > 2**24:
        return ordinary

    with torch.no_grad():
        h = work_direction.detach()
        lo, hi = torch.aminmax(h, dim=-1, keepdim=True)
        peak = torch.maximum(lo.abs(), hi.abs())
        # Preserve EC-211's opposite-sign, wide-lane-spread selection.
        mixed = ((lo < 0.) & (hi > 0.)
                 & (h.abs().amin(-1, keepdim=True) <= peak * 2.**-16))

        # Centering is also ill-conditioned when *any* lane is close to
        # the mean relative to the direction peak. Use the already
        # projected tangent and peak in the same binary working unit so
        # large/small physical exponents do not affect the comparison.
        # A uniform rounded product is not proof of a constant exact
        # product: inspect the original live factors before excluding
        # an otherwise trivial row. Equal source AND weight across the
        # feature axis really do imply a constant direction.
        source = upstream.detach()
        varies = lo != hi
        if affine_weight is not None:
            w = affine_weight.detach()
            varies = (varies | (source != source[..., :1]).any(-1, keepdim=True)
                      | (w != w[:1]).any())
        near_center = (varies & (direction_peak > 0.)
                       & torch.isfinite(direction_peak)
                       & (tangent.detach().abs().amin(-1, keepdim=True)
                          <= direction_peak * (64 * torch.finfo(torch.float32).eps)))
        selected = mixed | near_center
        if post_weight is not None:
            # A nonnormal bare JVP can be representable after the output
            # affine. Include these rows even when centering is well
            # conditioned. A truly constant direction needs no repair.
            bare = bare_ordinary.detach()
            range_risk = (~torch.isfinite(bare)
                          | (bare.abs() < torch.finfo(torch.float32).tiny))
            selected |= varies & range_risk.any(-1, keepdim=True)
        _, de = torch.frexp(denom.detach())
        candidates = ((delta.detach() == 0).all(-1, keepdim=True)
                      & selected & torch.isfinite(peak)
                      & torch.isfinite(denom.detach()) & (denom.detach() > 0.)
                      & (de >= -64) & (de <= 64)
                      & torch.isfinite(source).all(-1, keepdim=True))
        if affine_weight is not None:
            candidates &= torch.isfinite(w).all()
        rows = candidates.reshape(-1).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return ordinary

        source = upstream.detach().resolve_neg().reshape(-1, width)
        weight = (None if affine_weight is None else
                  affine_weight.detach().resolve_neg())
        std = denom.detach().reshape(-1)
        # As in the shared product accumulator, this is a term budget,
        # not a global allocator bound. Stream both row and lane axes.
        budget = _WEIGHTED_REPAIR_ITEMS
        row_chunk = max(1, budget // width)
        repaired = []
        locations = []
        for start in range(0, rows.numel(), row_chunk):
            ids = rows[start:start + row_chunk]
            count = ids.numel()
            term_chunk = max(1, budget // count)
            sums = torch.zeros((count, 21), dtype=torch.int64,
                               device=source.device)
            for k in range(0, width, term_chunk):
                stop = min(k + term_chunk, width)
                g = source[ids, k:stop]
                w = (torch.ones_like(g) if weight is None else
                     weight[k:stop].expand_as(g))
                _accumulate_fp32_products(sums, g, w)
                _carry_product_digits(sums)

            dm, dex = torch.frexp(std[ids])
            reciprocal = 1. / (width * dm)
            for k in range(0, width, term_chunk):
                stop = min(k + term_chunk, width)
                g = source[ids, k:stop]
                w = (torch.ones_like(g) if weight is None else
                     weight[k:stop].expand_as(g))
                lanes = stop - k
                numerators = sums.new_zeros((count * lanes, 21))
                _accumulate_fp32_products(numerators, g.reshape(-1, 1),
                                           w.reshape(-1, 1))
                _carry_product_digits(numerators)
                # 21 limbs cover two finite FP32 factors, the exact
                # count (<=2**24), and the signed difference.
                numerators.mul_(width)
                numerators.sub_(sums[:, None, :].expand(-1, lanes, -1)
                                .reshape(-1, 21))
                factor = reciprocal[:, None].expand(-1, lanes)
                exponent = -dex[:, None].expand(-1, lanes)
                if post_weight is not None:
                    lane_weight = post_weight[k:stop].detach()
                    finite_weight = torch.isfinite(lane_weight)
                    # A genuine nonfinite affine factor keeps its original
                    # propagation from the repaired *bare* derivative.
                    # Other lanes must not lose their independent repair.
                    wm, we = _stored_fp32_frexp(
                        torch.where(finite_weight, lane_weight, 1.))
                    factor = factor * wm
                    exponent = exponent + we
                values = _round_scaled_fp32_radix(
                    numerators, factor.reshape(-1), -298 + exponent.reshape(-1))
                if post_weight is not None:
                    values = torch.where(finite_weight, values.reshape(count, lanes),
                                         values.reshape(count, lanes) * lane_weight
                                         ).reshape(-1)
                keys = torch.arange(k, stop, device=source.device)
                locations.append((ids[:, None] * width + keys).reshape(-1))
                repaired.append(values)
        indices = torch.cat(locations)
        values = torch.cat(repaired)
    return _SelectedGradientValues.apply(ordinary, indices, values)


def _layer_norm_work_direction(delta, unit, eps, upstream, affine_weight=None,
                               *, post_weight=None):
    """Evaluate the protected row's Jacobian in two binary work units.

    The normalization Jacobian is symmetric. Center the incoming direction,
    remove its normalized radial component and divide by the physical
    standard deviation. A large finite direction must not overflow either
    reduction before the (potentially very large) feature unit is applied.
    """
    normalized, denom, scaled = _layer_norm_work_moments(
        delta, unit, eps, return_scaled=True)
    # Retain original stored factors for selected constant-row recovery.
    # The common work product may already have lost mixed-scale lanes.
    source_upstream = upstream
    affine_shift = None
    if affine_weight is not None:
        upstream, affine_shift = _layer_norm_affine_direction(upstream, affine_weight)
    with torch.no_grad():
        peak = upstream.detach().abs().amax(dim=-1, keepdim=True)
        peak = torch.where(torch.isfinite(peak), peak, 0.0)
        _, exponent = torch.frexp(peak)
        # Only scale unusually large directions. The minimal binary shift
        # to put the largest magnitude below 2**64 leaves ample headroom
        # for the feature reductions while retaining more small lanes
        # than normalizing the largest direction all the way to one.
        direction_shift = (exponent - 64).clamp(0, 64)
        # Uniformly tiny *stored* directions also need their own unit.
        # A subnormal mean can round away the common component before
        # division by a small physical standard deviation amplifies it.
        # And a tiny but representable radial VJP must not miss EC-209's
        # recovery merely because the entire direction is small. Bring
        # such a row toward exponent -32 using a normal power of two.
        # The negative shift is detached; the scaled direction stays live.
        tiny_direction = (peak > 0.0) & (exponent <= -64)
        direction_shift = torch.where(
            tiny_direction, (exponent + 32).clamp(-120, 0), direction_shift)
        direction_unit = torch.ldexp(torch.ones_like(peak), direction_shift)
    direction = upstream / direction_unit
    centered = direction - direction.mean(dim=-1, keepdim=True)
    radial = (centered * normalized).mean(dim=-1, keepdim=True)
    tangent = centered - normalized * radial
    # The Jacobian of the original centering is a projection. Applying
    # it also prevents rounding of sum(normalized) from leaking the
    # common upstream direction into the physical VJP.
    tangent = tangent - tangent.mean(dim=-1, keepdim=True)
    # Restore all physical units after the centered/radial projection
    # and inverse-standard-deviation amplification. For ordinary bare
    # rows the combined exponent is in [-120, 64], equivalent to the
    # previous exact power-of-two ratio. Affine rows keep their previous
    # first/second-factor order unless the new tiny-direction unit is
    # active. The combined negative exponent can now reach -360
    # (affine, direction, feature units), so two factors are insufficient.
    # Never materialize a subnormal/zero scale independently of its
    # live multiplicand. For newly scaled tiny rows defer the largest
    # remaining attenuation until the last nontrivial factor to reduce
    # premature subnormal rounding.
    with torch.no_grad():
        feature_shift = torch.frexp(unit)[1] - 1
        physical_shift = direction_shift - feature_shift
        if affine_shift is not None:
            physical_shift = physical_shift + affine_shift
        first_shift = torch.where(
            tiny_direction, (physical_shift + 120).clamp(-120, 0),
            physical_shift.clamp(-120, 120))
        remaining = physical_shift - first_shift
        second_shift = remaining.clamp(-120, 120)
        first = torch.ldexp(torch.ones_like(unit), first_shift)
        second = torch.ldexp(torch.ones_like(unit), second_shift)
        third = torch.ldexp(torch.ones_like(unit), remaining - second_shift)
    bare = (((tangent / denom) * first) * second) * third
    ordinary = bare
    if post_weight is not None:
        ordinary = _layer_norm_post_affine(
            bare, tangent, denom, physical_shift, post_weight)
    ordinary = _layer_norm_constant_recovery(
        ordinary, delta, denom, upstream, tangent, peak / direction_unit,
        source_upstream, affine_weight, post_weight=post_weight,
        bare_ordinary=bare if post_weight is not None else None)
    return _layer_norm_radial_recovery(
        ordinary, scaled, normalized, denom, unit, direction, centered,
        tangent, direction_shift, affine_shift, eps, post_weight)


class _RangeSafeNormalized(torch.autograd.Function):
    """Protected LayerNorm core with a live range-safe VJP and local JVP."""

    @staticmethod
    def forward(delta, unit, eps):
        return _layer_norm_work_moments(delta, unit, eps)[0]

    @staticmethod
    def setup_context(ctx, inputs, output):
        delta, unit, eps = inputs
        ctx.eps = eps
        ctx.save_for_backward(delta, unit)
        ctx.save_for_forward(delta, unit)

    @staticmethod
    def backward(ctx, grad_output):
        delta, unit = ctx.saved_tensors
        # Recompute from the live delta, not a detached forward statistic.
        # This keeps mixed derivatives with respect to both the input and
        # the incoming direction/learned affine weight.
        with fp32(delta):
            return (_layer_norm_work_direction(delta, unit, ctx.eps, grad_output),
                    None, None)

    @staticmethod
    def jvp(ctx, ddelta, _dunit, _deps):
        delta, unit = ctx.saved_tensors
        if ddelta is None:
            return torch.zeros_like(delta)
        with fp32(delta):
            return _layer_norm_work_direction(delta, unit, ctx.eps, ddelta)


def _layer_norm_affine_sum_candidates(ordinary, terms, active, axes, count):
    """Select exceptional parameter contractions in their original layout.

    ``active`` means at least one nonzero stored factor pair, not a
    nonzero rounded product. Preserve normal native reductions and avoid
    selecting the structural zeros of the unused protected branch.
    """
    info = torch.finfo(torch.float32)
    magnitude = terms.detach().abs()
    peak = magnitude.amax(dim=axes) if axes else magnitude
    tiny = peak < info.tiny
    candidate = tiny & active
    if count > 1:
        absolute_sum = magnitude.sum(dim=axes)
        total = ordinary.detach()
        candidate |= (~tiny &
                      (~torch.isfinite(absolute_sum) | ~torch.isfinite(total) |
                       ((absolute_sum > 0) &
                        (total.abs() <= absolute_sum * (32 * info.eps)))))
    return candidate


def _layer_norm_affine_parameter_vjps(upstream, normalized, shape, need_bias):
    """Learned protected-row affine VJPs with selected exact FP32 sums.

    Keep the original product/broadcast-sum graph and its reduction order
    for ordinary channels. For exceptional channels only, reuse the
    bounded signed-product accumulator on the actual stored normalized
    factor and upstream, not on already rounded/overflowed products.
    Bias is the same contraction with a unit factor. Both parameters
    share one candidate-index extraction; flatten the token banks only
    if recovery is necessary. The exact value replacement is identity
    in AD, so the original mixed-derivative graph remains live.
    """
    channels = shape[0]
    axes = tuple(range(upstream.ndim - 1))
    count = upstream.numel() // channels
    dw = db = None
    weight_candidate = bias_candidate = None
    if normalized is not None:
        products = upstream * normalized
        dw = products.sum_to_size(shape)
        with torch.no_grad():
            active = (_stored_fp32_nonzero(upstream)
                      & _stored_fp32_nonzero(normalized))
            if axes:
                active = active.any(dim=axes)
            weight_candidate = _layer_norm_affine_sum_candidates(
                dw, products, active, axes, count)
        del products, active
    if need_bias:
        db = upstream.sum_to_size(shape)
        # Without a token reduction the bias VJP already is the incoming
        # stored value; there is no intermediate to recover.
        if count > 1:
            with torch.no_grad():
                active = _stored_fp32_nonzero(upstream).any(dim=axes)
                bias_candidate = _layer_norm_affine_sum_candidates(
                    db, upstream, active, axes, count)
            del active

    with torch.no_grad():
        if weight_candidate is None and bias_candidate is None:
            return dw, db
        candidate = (bias_candidate if weight_candidate is None else
                     weight_candidate if bias_candidate is None else
                     weight_candidate | bias_candidate)
        indices = candidate.nonzero(as_tuple=True)[0]
    if indices.numel() == 0:
        return dw, db

    bank = upstream.detach().reshape(-1, channels).transpose(0, 1)
    if weight_candidate is not None:
        factor = normalized.detach().reshape(-1, channels).transpose(0, 1)
        recovered = _SelectedProductReduction.apply(dw, indices, bank, factor)
        dw = torch.where(weight_candidate, recovered, dw)
    if bias_candidate is not None:
        recovered = _SelectedProductReduction.apply(
            db, indices, bank, bank.new_ones((1, 1)))
        db = torch.where(bias_candidate, recovered, db)
    return dw, db


class _RangeSafeAffineNormalized(torch.autograd.Function):
    """Protected normalization and learned affine, fused only for the VJP.

    The forward is the original FP32 normalization followed by addcmul
    (or multiplication without bias). Weight/bias gradients retain the
    ordinary affine reduction except for selected exceptional contractions;
    the input VJP can represent g*weight outside FP32 until the physical
    feature scale has been applied.
    """

    @staticmethod
    def forward(delta, unit, eps, weight, bias):
        normalized = _layer_norm_work_moments(delta, unit, eps)[0]
        if bias is not None:
            return torch.addcmul(bias, normalized, weight)
        return normalized * weight

    @staticmethod
    def setup_context(ctx, inputs, output):
        delta, unit, eps, weight, bias = inputs
        ctx.eps = eps
        ctx.save_for_backward(delta, unit, weight)
        ctx.save_for_forward(delta, unit, weight)

    @staticmethod
    def backward(ctx, grad_output):
        delta, unit, weight = ctx.saved_tensors
        with fp32(delta):
            dx = dw = db = None
            if ctx.needs_input_grad[0]:
                dx = _layer_norm_work_direction(delta, unit, ctx.eps,
                                                grad_output, weight)
            if ctx.needs_input_grad[3] or ctx.needs_input_grad[4]:
                # Recompute a live normalized feature only if learning
                # weight, retaining EC-205's VJP for mixed derivatives.
                normalized = (_RangeSafeNormalized.apply(delta, unit, ctx.eps)
                              if ctx.needs_input_grad[3] else None)
                dw, db = _layer_norm_affine_parameter_vjps(
                    grad_output, normalized, weight.shape, ctx.needs_input_grad[4])
        return dx, None, None, dw, db

    @staticmethod
    def jvp(ctx, ddelta, _dunit, _deps, dweight, dbias):
        delta, unit, weight = ctx.saved_tensors
        with fp32(delta):
            # JVP = weight * J(delta) ddelta, not J(delta)(weight*ddelta).
            # Carry the output weight through physical writeback so an
            # unrepresentable bare derivative need not be stored first.
            tangent = (_layer_norm_work_direction(
                delta, unit, ctx.eps, ddelta, post_weight=weight)
                if ddelta is not None else torch.zeros_like(delta))
            if dweight is not None:
                normalized = _layer_norm_work_moments(delta, unit, ctx.eps)[0]
                tangent = tangent + normalized * dweight
            if dbias is not None:
                tangent = tangent + dbias
            return tangent


class RangeSafeLayerNorm(nn.LayerNorm):
    """Last-axis LayerNorm with finite range and common-offset guards.

    Keep native LayerNorm for ordinary and genuinely non-finite rows,
    including its autocast/output dtype, affine parameters and checkpoint
    names. Finite rows at risk of overflowing FP32 moment reductions or
    losing their centered signal under a large common offset use an
    equivalent translated and binary-scaled population variance, with a
    separately scaled analytic input VJP for finite wide directions.

    This is deliberately a row-local feature operation: no CUDA host decision,
    cross-token statistics, persistent state or alternative model backend.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # RGFormer uses a single normalized feature dimension and positive
        # native epsilon. Preserve the native implementation for any other
        # use of the inherited LayerNorm interface.
        if (x.dtype not in (torch.float32, torch.bfloat16)
                or len(self.normalized_shape) != 1
                or x.ndim == 0 or x.shape[-1] != self.normalized_shape[0]
                or x.numel() == 0 or not math.isfinite(self.eps)
                or self.eps <= 0.0
                or any(p is not None and p.dtype not in
                       (torch.float32, torch.bfloat16)
                       for p in (self.weight, self.bias))):
            return super().forward(x)

        with fp32(x):
            # A conservative bound for an implementation accumulating
            # squared differences of up to twice the largest magnitude.
            # Detached extrema only select a numerically safe representation;
            # they are not part of the mathematical normalization.
            limit = math.sqrt(torch.finfo(torch.float32).max /
                              (16.0 * self.normalized_shape[0]))
            lo, hi = torch.aminmax(x.detach(), dim=-1, keepdim=True)
            # Compare the actual stored extrema in FP32, even for BF16
            # features: do not quantize the selection thresholds to BF16.
            lo, hi = lo.float(), hi.float()
            finite = torch.isfinite(lo) & torch.isfinite(hi)
            largest = torch.maximum(lo.abs(), hi.abs())
            wide = finite & (largest > limit)

            # A large common offset can destroy x-mean(x) in the native
            # forward, and can also amplify cancellation in the native
            # VJP even when its forward happens to round correctly.
            # For same-sign rows, min(abs(x)) >= (63/64)*max(abs(x))
            # is equivalent to span <= max(abs(x))/64 without forming
            # a potentially overflowing difference on opposite-sign rows.
            # Require the offset to dominate sqrt(eps) as well; epsilon-
            # dominated small rows do not need the translated path.
            close = (finite & (((lo >= 0.5 * hi) & (hi > 0.0))
                               | ((hi <= 0.5 * lo) & (lo < 0.0))))
            near = (close
                    & (torch.minimum(lo.abs(), hi.abs()) >= largest * (63.0 / 64.0))
                    & (largest >= 64.0 * math.sqrt(self.eps)))
            protect = wide | near

        # CPU is already synchronous; avoid building the unused recovery
        # graph on ordinary CPU workloads. Do not make a device-to-host
        # decision on CUDA (especially in the incremental decoder).
        if x.device.type == "cpu" and not bool(protect.any()):
            return super().forward(x)

        # Isolate protected rows before native moment/backward kernels:
        # masking their *output* would not isolate 0*Inf in backward.
        # Keep the call in the caller's autocast scope.
        native = super().forward(x.masked_fill(protect, 0.0))

        with fp32(x):
            # The other branch must likewise never see an inactive
            # NaN/Inf. For a near-constant same-sign row, translate by a
            # stored channel before computing the moments. The subtraction
            # is exact by Sterbenz, and it handles huge constant rows
            # without squaring their common offset.
            value = x.float().masked_fill(~protect, 0.0)
            with torch.no_grad():
                pivot = torch.where(protect & close, value[..., :1].detach(), 0.0)
            delta = value - pivot
            with torch.no_grad():
                # A normal power-of-two work unit, capped at 2**120
                # so its reciprocal is also normal on the device. The
                # scaled magnitude is then < 256 even at FP32 max.
                # Use the translated range, NOT the original magnitude:
                # constant rows must keep epsilon in its original units.
                largest = delta.detach().abs().amax(dim=-1, keepdim=True)
                _, exponent = torch.frexp(largest)
                unit = torch.ldexp(torch.ones_like(largest),
                                   (exponent - 1).clamp(0, 120))
            if self.weight is not None:
                bias = self.bias.float() if self.bias is not None else None
                normalized = _RangeSafeAffineNormalized.apply(
                    delta, unit, self.eps, self.weight.float(), bias)
            else:
                normalized = _RangeSafeNormalized.apply(delta, unit, self.eps)
                if self.bias is not None:
                    normalized = normalized + self.bias.float()
            corrected = normalized.to(native.dtype)
        return torch.where(protect, corrected, native)


def _tanh_jacobian_action(stored, grad_output):
    """Shared diagonal Jacobian action for reverse and forward AD."""
    with fp32(stored):
        x = stored.float()
        g = grad_output.float()
        # sech(x)^2 = [2*exp(-|x|)/(1+exp(-2*|x|))]^2.
        # Unlike 1 - tanh(x)^2, this retains the nonzero slope after
        # the native forward has rounded to +/-1. Form the bounded
        # factors before applying the incoming gradient.
        magnitude = x.abs()
        half_exp = torch.exp(-0.5 * magnitude)
        exp_neg = half_exp * half_exp
        sech = (2.0 * exp_neg) / (1.0 + exp_neg * exp_neg)

        # Beyond 80 the denominator differs from 1 by far less than
        # FP32 precision. exp(-|x|) may be subnormal there; keeping
        # exp(-|x|/2) as four factors preserves a representable
        # upstream-weighted derivative. The factors are <= 1 on
        # this tail, and no large 4*g intermediate is formed.
        tail = magnitude > 80.0
        first = torch.where(tail, 2.0 * half_exp, sech)
        last = torch.where(tail, half_exp, 1.0)
        grad = (((g * first) * first) * last) * last

        if torch.is_grad_enabled():
            # For higher derivatives around zero, use the smooth
            # ordinary formula instead of differentiating abs(x)
            # at its cusp. In this interval it is well conditioned.
            ordinary = magnitude <= 1.0
            safe_x = torch.where(ordinary, x, 0.0)
            y = torch.tanh(safe_x)
            grad = torch.where(ordinary,
                               g * (1.0 - y * y), grad)
        # The affine/conv backward must receive the original input dtype.
        return grad.to(stored.dtype)


class _LearnedTanh(torch.autograd.Function):
    """Shared native tanh forward and input-based FP32 VJP/JVP/JVP for FP32/BF16."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        ctx.save_for_forward(x)
        return torch.tanh(x)

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
        return _tanh_jacobian_action(stored, grad_output)

    @staticmethod
    def jvp(ctx, tangent):
        (stored,) = ctx.saved_tensors
        return _tanh_jacobian_action(stored, tangent)


def learned_tanh(x: torch.Tensor) -> torch.Tensor:
    """Feature tanh, preserving native forward, dtype and no-grad execution.

    Differentiate the stored FP32/BF16 input using the shared bounded
    sech-squared factors, not the rounded output. BF16 feature inputs and
    gradients stay BF16 at the surrounding affine/conv boundary. Other
    dtypes retain their native behavior; no feature autocast override.
    """
    if (x.dtype in (torch.float32, torch.bfloat16)
            and _activation_needs_analytic_ad(x)):
        return _LearnedTanh.apply(x)
    return torch.tanh(x)


def fp32_geometry_tanh(x: torch.Tensor) -> torch.Tensor:
    """FP32 tanh for geometric message kernels and continuous U updates.

    Geometry callers retain the same explicit FP32 scope and the same
    input-based bounded VJP as before. Feature callers use learned_tanh
    directly so their native dtype is not changed.
    """
    with fp32(x):
        return learned_tanh(x.float())


class _LearnedTanhActivation(nn.Module):
    """Stateless tanh for configurable feature MLPs and causal convolutions."""

    def forward(self, x):
        return learned_tanh(x)


def _sigmoid_slope_factor(x):
    """Stored FP32 square-root factor of the analytic sigmoid slope."""
    # Choose a smooth signed half-line rather than abs() at its cusp.
    negative_magnitude = torch.where(x >= 0, -x, x)
    half_exp = torch.exp(0.5 * negative_magnitude)
    return half_exp / (1.0 + half_exp * half_exp)


def _sigmoid_jacobian_action(logits, grad_output):
    """Shared diagonal Jacobian action for reverse and forward AD."""
    with fp32(logits):
        # sigma'(x) = exp(-|x|)/(1+exp(-|x|))**2.
        # Apply the two bounded factors before rounding the small slope.
        # Do not differentiate a rounded, saturated forward output.
        factor = _sigmoid_slope_factor(logits.float())
        grad = (grad_output.float() * factor) * factor
        # Respect actual affine/logit dtype, including feature autocast.
        return grad.to(logits.dtype)


class _LearnedGateSigmoid(torch.autograd.Function):
    """Native sigmoid forward; input-based VJP/JVP for FP32/BF16 learned gates."""

    @staticmethod
    def forward(ctx, logits):
        ctx.save_for_backward(logits)
        ctx.save_for_forward(logits)
        return torch.sigmoid(logits)

    @staticmethod
    def backward(ctx, grad_output):
        (logits,) = ctx.saved_tensors
        return _sigmoid_jacobian_action(logits, grad_output)

    @staticmethod
    def jvp(ctx, tangent):
        (logits,) = ctx.saved_tensors
        return _sigmoid_jacobian_action(logits, tangent)


def learned_gate_sigmoid(logits: torch.Tensor) -> torch.Tensor:
    """Sigmoid for learned scalar/group/channel/edge gates.

    Preserve native forward and dtype, including no-grad inference.
    FP32/BF16 VJP and JVP use the analytic slope of the stored logits rather
    than y*(1-y) of a rounded y. This is not a straight-through estimator.
    Other dtypes retain native behavior (e.g. FP64 reference calculations).
    Explicit FP32 callers remain responsible for their forward scope.
    """
    if (logits.dtype in (torch.float32, torch.bfloat16)
            and _activation_needs_analytic_ad(logits)):
        return _LearnedGateSigmoid.apply(logits)
    return torch.sigmoid(logits)


def _silu_jacobian_action(stored, grad_output):
    """Shared diagonal Jacobian action for reverse and forward AD."""
    with fp32(stored):
        x = stored.float()
        g = grad_output.float()
        # SiLU'(x) = sigma(x) * (1 + x * (1 - sigma(x))).
        # Avoid 1-sigma(x) on the positive side, and avoid exp(-x)
        # overflow on the negative side. The two half-line formulas
        # agree at zero, including ordinary higher derivatives.
        tail = x < -80.0
        ordinary_x = torch.where(tail, 0.0, x)
        positive = ordinary_x >= 0
        t = torch.exp(torch.where(positive, -ordinary_x, ordinary_x))
        den = 1.0 + t
        sigmoid = torch.where(positive, 1.0 / den, t / den)
        # The negative numerator N(x)=1+x+exp(x) has a unique
        # stationary-root zero r=-1-W(exp(-1)). Directly adding its
        # O(1) terms loses the slope at nearby stored FP32 inputs.
        # Since N(r)=0, N(r+d)=d+exp(r)*expm1(d) exactly. Split r
        # into its nearest FP32 word and the residual; x-root_hi
        # is exact in the local interval (Sterbenz). The two new
        # terms have the same sign, including at the closest word.
        # This is the same analytic slope, with a live derivative
        # through expm1; no forward or feature-dtype change.
        root_hi = -1.2784645557403564
        root_lo = 1.2979282650203141e-8
        exp_root = 0.2784645427610738
        offset = ordinary_x - root_hi
        near = offset.abs() <= 0.03125
        # Neutralize inactive lanes before expm1 to prevent
        # overflow/NaN from the unused local branch in higher VJPs.
        d = torch.where(near, offset - root_lo, 0.0)
        local_numerator = d + exp_root * torch.expm1(d)
        negative_numerator = torch.where(
            near, local_numerator, 1.0 + ordinary_x + t)
        term = torch.where(positive, 1.0 + (ordinary_x * t) / den,
                           negative_numerator / den)
        normal = g * (sigmoid * term)

        # For x < -80, SiLU'(x) = (1+x)*exp(x) to FP32
        # precision. Even x*exp(x) may underflow before a large
        # upstream gradient arrives. Split the exponent into four
        # factors, and pair the polynomial with one factor: both
        # exp(x/4) and |(1+x)*exp(x/4)| are <= 1 on this tail.
        # This avoids both g*x overflow and early slope underflow.
        # Neutral inactive lanes avoid an unbounded exp(+x/4).
        tail_x = torch.where(tail, x, 0.0)
        factor = torch.exp(0.25 * tail_x)
        polynomial = (1.0 + tail_x) * factor
        recovered = (((g * factor) * polynomial) * factor) * factor
        # Native SiLU's non-finite behavior is not sanitized:
        # +/-Inf logits still encounter the undefined Inf*0 term.
        return torch.where(tail, recovered, normal).to(stored.dtype)


class _LearnedSiLU(torch.autograd.Function):
    """Native SiLU forward with an input-based, range-safe analytic VJP/JVP."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        ctx.save_for_forward(x)
        return F.silu(x)

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
        return _silu_jacobian_action(stored, grad_output)

    @staticmethod
    def jvp(ctx, tangent):
        (stored,) = ctx.saved_tensors
        return _silu_jacobian_action(stored, tangent)


def learned_silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU for SwiGLU and configurable MLPs, with native forward/dtype.

    Preserve the FP32/BF16 feature autocast boundary. The shared
    analytic VJP/JVP is evaluated for the stored input, including its negative tail.
    FP64 reference and other dtypes, as well as no-grad inference, keep
    native SiLU. This is not a straight-through gradient estimator.
    """
    if (x.dtype in (torch.float32, torch.bfloat16)
            and _activation_needs_analytic_ad(x)):
        return _LearnedSiLU.apply(x)
    return F.silu(x)


class _LearnedSiLUActivation(nn.Module):
    """Stateless MLP activation; the same primitive as the SwiGLU gate."""

    def forward(self, x):
        return learned_silu(x)


def _gelu_stationary_slope(x: torch.Tensor, ordinary: torch.Tensor):
    """Evaluate the exact-GELU slope near its negative stationary point.

    Phi(x) + x*phi(x) has a unique finite zero r near -0.75179.
    Subtracting the two O(1) terms (even via erfcx) loses most of the
    slope there. Use a local Taylor expansion of that same analytic
    slope, with r split into a nearest FP32 word and its residual.
    The first subtraction is exact by Sterbenz; the low word keeps the
    nonzero slope of the FP32 input nearest the mathematical root.

    Coefficients are derivatives of Phi(x)+x*phi(x) at r divided by
    k!, k=1..6. Within 1/32 of r the omitted terms are below FP32
    relative precision for the slope. This is a differentiable local
    evaluation, not a new activation or a straight-through derivative.
    """
    root_hi = -0.7517915368080139
    root_lo = 1.211444945855772e-8
    offset = x - root_hi
    near = offset.abs() <= 0.03125
    # Inactive lanes must not evaluate a polynomial on huge/Inf/NaN
    # inputs: even a masked infinity can contaminate higher derivatives.
    d = torch.where(near, offset, 0.0) - root_lo
    polynomial = (0.4314939923140469 + d * (
        0.3882849829905520 + d * (
            -0.01819967639867109 + d * (
                -0.1140082332972217 + d * (
                    -0.01477152214824434 + d * 0.01942167983818907)))))
    return torch.where(near, d * polynomial, ordinary)


def _gelu_jacobian_action(stored, grad_output):
    """Shared diagonal Jacobian action for reverse and forward AD."""
    with fp32(stored):
        x = stored.float()
        g = grad_output.float()
        # For m >= 0, GELU'(-m) = Phi(-m) - m*phi(m)
        # = exp(-m*m/2) * (erfcx(m/sqrt(2))/2 - m/sqrt(2*pi)).
        # erfcx avoids both the cancellation of 1-erf and division
        # by an already underflowed Gaussian density. The positive
        # half-line follows GELU'(m) = 1 - GELU'(-m).
        # A signed half-line (not abs) also keeps the correct smooth
        # derivatives at zero when create_graph=True.
        positive = x >= 0
        m = torch.where(positive, x, -x)
        f = torch.exp((-0.125 * m) * m)
        polynomial = (0.5 * torch.special.erfcx(m * math.sqrt(0.5))
                      - m * (1.0 / math.sqrt(2.0 * math.pi))) * f
        negative_slope = ((polynomial * f) * f) * f
        slope = torch.where(positive, 1.0 - negative_slope, negative_slope)
        slope = _gelu_stationary_slope(x, slope)
        normal = g * slope

        # In the negative tail the full slope may be subnormal or
        # zero, even though its product with g is representable.
        # Keep four Gaussian factors and apply g before completing
        # the small product. f <= 1 and |polynomial| <= 1 for finite
        # m, so there is no overflowing g*m intermediate. For huge
        # finite m, exp(-Inf) correctly yields zero; +/-Inf inputs
        # still have the undefined Inf*0 derivative, as in native GELU.
        recovered = (((g * f) * polynomial) * f) * f
        return torch.where(x < -10.0, recovered, normal).to(stored.dtype)


class _LearnedGELU(torch.autograd.Function):
    """Exact GELU forward, with a stable input-based analytic VJP/JVP."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        ctx.save_for_forward(x)
        return F.gelu(x, approximate="none")

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
        return _gelu_jacobian_action(stored, grad_output)

    @staticmethod
    def jvp(ctx, tangent):
        (stored,) = ctx.saved_tensors
        return _gelu_jacobian_action(stored, tangent)


def learned_gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU for feature MLPs and causal Conv1d activations.

    Keep native exact GELU forward, dtype and inference path; only FP32
    and BF16 differentiable inputs use the range-safe analytic VJP/JVP.
    Other dtypes keep their native forward and backward. No parameters,
    approximation mode, clipping or straight-through estimator is added.
    """
    if (x.dtype in (torch.float32, torch.bfloat16)
            and _activation_needs_analytic_ad(x)):
        return _LearnedGELU.apply(x)
    return F.gelu(x, approximate="none")


class _LearnedGELUActivation(nn.Module):
    """Stateless exact GELU with the shared input-based VJP."""

    def forward(self, x):
        return learned_gelu(x)


def activation(name: str) -> nn.Module:
    """Ordinary elementwise activations; SwiGLU is a separate FFN."""
    choices = {"gelu": _LearnedGELUActivation, "relu": nn.ReLU, "silu": _LearnedSiLUActivation,
               "tanh": _LearnedTanhActivation, "identity": nn.Identity}
    try:
        return choices[name]()
    except KeyError:
        raise ValueError(f"unsupported MLP activation: {name!r}") from None


class MLP(nn.Module):
    """Hidden layers: Linear -> activation -> dropout; final Linear only."""
    def __init__(self, in_dim: int, hidden_dims: Sequence[int], out_dim: int,
                 *, act: str = "gelu", dropout: float = 0.0):
        super().__init__()
        dims = [in_dim, *hidden_dims, out_dim]
        self.linears = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.activation = activation(act)
        self.dropout = nn.Dropout(dropout)

    @property
    def first(self) -> nn.Linear:
        return self.linears[0]

    @property
    def last(self) -> nn.Linear:
        return self.linears[-1]

    def after_first(self, x: torch.Tensor, *, valid: torch.Tensor | None = None,
                    _defer_final_mask: bool = False) -> torch.Tensor:
        """Continue from the first affine, masking ignored rows before activation.

        `valid`, when supplied, broadcasts over all non-channel dimensions.
        Mask every hidden affine before activation: a discarded non-finite
        hidden value can otherwise poison backward (0*Inf). By default the
        final affine is masked too. Only the spatial Attention reader may
        defer that final mask to its immediately following SDPA mask builder.
        The same dense shapes and dropout calls are retained.
        """
        invalid = ~valid[..., None] if valid is not None else None
        last = len(self.linears) - 1
        if invalid is not None and (last or not _defer_final_mask):
            x = x.masked_fill(invalid, 0)
        for index, layer in enumerate(self.linears[1:], 1):
            x = layer(self.dropout(self.activation(x)))
            if invalid is not None and (index != last or not _defer_final_mask):
                x = x.masked_fill(invalid, 0)
        return x

    def forward(self, x: torch.Tensor, *, valid: torch.Tensor | None = None,
                _input_masked: bool = False,
                _defer_final_mask: bool = False) -> torch.Tensor:
        """Apply the dense MLP with optional ignored-row isolation.

        Internal producers of already masked geometry may certify that
        every ignored input row is exactly zero with an isolated gradient.
        Only the redundant input mask is skipped. The private final-mask
        deferral is valid solely when the caller immediately masks the raw
        final affine (including its VJP) before using it in any computation
        other than a layout/dtype copy. Every hidden affine remains masked.
        Ordinary callers retain both defensive input and output masks.
        """
        if valid is not None and not _input_masked:
            x = x.masked_fill(~valid[..., None], 0)
        return self.after_first(self.first(x), valid=valid,
                                _defer_final_mask=_defer_final_mask)


def feature_stack(in_dim: int, widths: Sequence[int], *, act="gelu", dropout=0.0):
    """For corner/shared-head stacks the last width is the output dimension."""
    if not widths:
        return nn.Identity()
    return MLP(in_dim, widths[:-1], widths[-1], act=act, dropout=dropout)


def zero_invalid(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Token mask [B,M] for features [B,M,C] or grouped [B,G,M,C]."""
    if x.ndim == 4:
        mask = mask[:, None, :]
    return x.masked_fill(~mask[..., None], 0)


def gather_tokens(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather [B,M,C] or [B,G,M,C] with [B,Q] / [B,Q,K] indices.

    Grouped results are [B,G,Q,C] or [B,G,Q,K,C]. No expand of the
    complete source-feature bank to Q x M.
    """
    if indices.ndim not in (2, 3) or x.ndim not in (3, 4):
        raise ValueError("expected token bank and batched indices")
    batch = torch.arange(x.shape[0], device=x.device).view(
        x.shape[0], *([1] * (indices.ndim - 1)))
    if x.ndim == 3:
        return x[batch, indices]
    return x.transpose(1, 2)[batch, indices].movedim(-2, 1)


def _softmax_jacobian_action(p, direction, dim):
    """Apply the symmetric softmax Jacobian in stable FP32 coordinates.

    The same stored probabilities and numerical recovery rules serve VJP
    and JVP. A direction is never used to alter the primal probabilities.
    """
    with fp32(p):
        g = direction.float()
        if p.numel() == 0:
            # Match native empty-axis/batch behavior. Shape metadata
            # requires no synchronization or data-dependent branching.
            return g
        if p.ndim == 0:
            # Native scalar softmax has value one for finite logits. Retain
            # native propagation for genuinely nonfinite stored factors.
            return p * (g - p * g)
        # The exact Jacobian action is p_i * (g_i - sum_j(p_j*g_j)).
        # Subtracting a common upstream scalar does not change it.
        # Peaked rows must be centered at their maximum-probability
        # component to retain small competitors. Diffuse rows also
        # need centering when their contributing upstreams share a
        # sign: even an exactly constant upstream can otherwise
        # create a spurious gradient (or overflow the weighted dot).
        # Mixed signs alone do not imply cancellation: many equally
        # strong keys can carry one message, with a tiny probability
        # on an opposite message. A zero origin then loses the strong
        # keys' genuine competition gradient.
        peak, index = p.max(dim=dim, keepdim=True)
        active = p > 0
        mixed = ((active & (g > 0)).any(dim=dim, keepdim=True)
                 & (active & (g < 0)).any(dim=dim, keepdim=True))
        representative = g.gather(dim, index)

        # Only extend centering to diffuse mixed rows when the actual
        # weighted upstream has a coherent sign and its estimate is
        # close to the representative. Use the actual upstream value,
        # NOT the rounded estimate, as the origin, and recompute the
        # dot below. This preserves even tiny opposite competitors.
        # Strongly cancelling/uncertain rows retain the zero origin.
        # The two half-magnitude tests select numerical coordinates,
        # not a change to the analytic Jacobian or the probabilities.
        contribution = p * g
        estimate = contribution.sum(dim=dim, keepdim=True)
        mass = contribution.abs().sum(dim=dim, keepdim=True)
        coherent = (torch.isfinite(estimate) & torch.isfinite(mass)
                    & (estimate.abs() > 0)
                    & (estimate.abs() >= 0.5 * mass)
                    & ((estimate - representative).abs()
                       <= 0.5 * estimate.abs()))
        anchor = torch.where((peak >= 0.5) | ~mixed | coherent,
                             representative, 0.0)
        delta = g - anchor

        # Same-sign contributing upstreams have representable
        # differences, even in a diffuse row. Opposite finite
        # upstreams can still exceed FP32 range in centered mixed
        # rows or zero-probability lanes. Weight before subtraction:
        # every non-anchor p in a peaked row and every p in a
        # diffuse row is <= 1/2.
        # Non-finite upstreams are not repaired.
        wide_delta = (torch.isinf(delta) & torch.isfinite(g)
                      & torch.isfinite(anchor))
        weighted = p * delta.masked_fill(wide_delta, 0.0)
        weighted = torch.where(wide_delta, contribution - p * anchor, weighted)

        # All weighted differences may be tiny, including products
        # that already rounded to zero. Enlarging FP32 products and
        # later restoring their units still permits double rounding
        # and cancellation across a subnormal midpoint. Use the same
        # exact shared-row residual/product repair as the near-mean
        # path below, with the unscaled analytic expression as AD.
        info = torch.finfo(torch.float32)
        magnitude = weighted.detach().abs()
        tiny = magnitude.amax(dim=dim, keepdim=True) < info.tiny
        absolute_sum = (magnitude.sum(dim=dim, keepdim=True)
                        if p.shape[dim] > 1 else None)
        del magnitude
        with torch.no_grad():
            stored_active = _stored_fp32_nonzero(p)
            # Compare stored upstreams, not the rounded delta (which
            # may itself have been flushed). Signed zeros are equal.
            g_bits = g.detach().resolve_neg().view(torch.int32)
            a_bits = anchor.detach().view(torch.int32)
            different = ((g_bits != a_bits)
                         & (((g_bits | a_bits) & 0x7fffffff) != 0))
            competing = (stored_active & different).any(
                dim=dim, keepdim=True)
            tiny_lanes = tiny & competing & stored_active
            del g_bits, a_bits, different, competing
        # A wide finite difference at a zero-probability key does not
        # participate in a tiny row. Isolate its distributed product
        # in the live graph as the old scaled path did.
        weighted = weighted.masked_fill(tiny & wide_delta & ~stored_active, 0.)
        dot = weighted.sum(dim=dim, keepdim=True)
        if absolute_sum is not None:
            wide_row = wide_delta.any(dim=dim, keepdim=True)
            # Preserve the existing normal-scale dot candidates.
            candidate = (~tiny & ~wide_row
                         & (absolute_sum > 0) & torch.isfinite(absolute_sum)
                         & torch.isfinite(dot)
                         & (dot.detach().abs()
                            <= absolute_sum * (32 * info.eps)))
            del absolute_sum
            dot = _repair_softmax_dot_cancellation(
                p, g, anchor, dot, candidate, dim)

        # Prefer one final product after centering (rather than
        # subtracting two already weighted, possibly tiny products).
        # If the finite difference overflows, use the distributed
        # product. Non-finite upstreams/probabilities are not repaired.
        centered = delta - dot
        # Preserve the distributed analytic expression wherever the
        # native centered difference already exceeded FP32 range.
        wide = wide_delta | (torch.isinf(centered)
                             & torch.isfinite(delta)
                             & torch.isfinite(dot))
        exact_lanes = exact_values = None
        if p.shape[dim] > 1:
            # A nonzero dot can be correctly rounded and still erase
            # a lane's gradient when it rounds to that lane's delta.
            # Recover the entire residual directly from the stored
            # probabilities and upstreams for finite near-equality
            # candidates, without a rounded intermediate dot.
            near = (~tiny & ~wide_row
                    & active & torch.isfinite(dot) & (dot != 0)
                    & torch.isfinite(centered)
                    & (centered.detach().abs()
                       <= dot.detach().abs() * (32 * torch.finfo(torch.float32).eps)))
            # Weight-before-subtract prevents an intermediate overflow,
            # but its rounded products and dot can still erase a real
            # competing gradient. A single wide key also used to exclude
            # *every* other key from the near-mean repair. Reuse the
            # unrounded row accumulator for all active lanes of a range
            # row, including finite centered overflow without wide_delta.
            # If the native dot is nonfinite, include zero-probability
            # lanes as well: finite inputs must not create 0*Inf NaNs.
            # The repair itself rejects rows with any genuine NaN/Inf.
            with torch.no_grad():
                bad_dot = ~torch.isfinite(dot)
                range_row = ~tiny & (wide.any(dim=dim, keepdim=True) | bad_dot)
                range_lanes = range_row & (stored_active | bad_dot)
            centered, exact_lanes, exact_values = _repair_softmax_residual(
                p, g, anchor, centered, near | tiny_lanes | range_lanes,
                dim, weighted=True, pairwise_rows=range_row)
        # A correctly rounded recovered residual can itself overflow
        # even when its probability-scaled value is finite. Keep the
        # live distributed product for these lanes too.
        wide = wide | (torch.isinf(centered)
                       & torch.isfinite(delta)
                       & torch.isfinite(dot))
        grad = p * centered.masked_fill(wide, 0.0)
        result = torch.where(wide, weighted - p * dot, grad)
        if exact_lanes is not None and exact_lanes.numel():
            # The exact selected product must not round the residual
            # before multiplying by p_i. Preserve the complete live
            # analytic product graph (including its corrected residual)
            # for higher-order derivatives.
            result = _SelectedGradientValues.apply(
                result.movedim(dim, -1), exact_lanes, exact_values
            ).movedim(-1, dim)
        return result



class _FP32Softmax(torch.autograd.Function):
    """Native FP32 probabilities with a shared stable VJP and local JVP."""

    @staticmethod
    def forward(ctx, logits, dim):
        probabilities = torch.softmax(logits, dim=dim)
        ctx.save_for_backward(probabilities)
        ctx.save_for_forward(probabilities)
        ctx.dim = dim
        return probabilities

    @staticmethod
    def backward(ctx, grad_output):
        (p,) = ctx.saved_tensors
        return _softmax_jacobian_action(p, grad_output, ctx.dim), None

    @staticmethod
    def jvp(ctx, dlogits, _ddim):
        (p,) = ctx.saved_tensors
        if dlogits is None:
            return torch.zeros_like(p)
        return _softmax_jacobian_action(p, dlogits, ctx.dim)


def fp32_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Explicit FP32 learned weights; native forward and no-grad path.

    Preserve the original probability values, including masked -Inf
    logits. Only derivative actions are reordered; do not clip/renormalize
    weights or replace the separate native SDPA attention backend.
    """
    with fp32(logits):
        logits = logits.float()
        if (torch.is_grad_enabled() and logits.requires_grad
                or torch.autograd.forward_ad.unpack_dual(logits).tangent is not None):
            return _FP32Softmax.apply(logits, dim)
        return torch.softmax(logits, dim=dim)


def masked_softmax(logits: torch.Tensor, valid: torch.Tensor, dim: int = -1):
    """FP32 softmax. Fully masked rows are exactly zero, including gradients."""
    with fp32(logits):
        logits = logits.float()
        masked = logits.masked_fill(~valid, -torch.inf)
        safe = torch.where(valid.any(dim=dim, keepdim=True), masked, 0.0)
        return fp32_softmax(safe, dim=dim).masked_fill(~valid, 0.0)


# The repair's per-edge temporary work is bounded independently of the
# convolution's query/message chunk. At least one complete channel is needed.
_WEIGHTED_REPAIR_ITEMS = 65536


def _compensated_product_words(left, right):
    """Selected FP32 dots as two words in a shared binary exponent.

    Retaining the words and exponent lets callers perform a subsequent
    subtraction without first rounding the dot to a single FP32 value.
    """
    high, low, exponent = _mantissa_product_parts(left, right)
    active = (left != 0) & (right != 0)
    common = exponent.masked_fill(~active, -512).amax(-1, keepdim=True)
    shift = torch.where(active, exponent - common, 0)
    # A product of two FP32 mantissas has at most 48 significant bits.
    # Keep its nonzero low word within the normal working range.
    safe = (shift >= -76).all(-1) & torch.isfinite(high).all(-1)
    shift = shift.clamp_min(-76)
    high = torch.ldexp(high, shift)
    low = torch.ldexp(low, shift)
    high, low = sum_words(high, low)
    return high, low, common.squeeze(-1), safe


def _product_row_digits(banks, ix, width, device):
    """Accumulate selected rows of signed FP32 dots in bounded term blocks.

    Banks are broadcast views with the product axis last; ix selects
    rows only. Keep the unrounded signed limbs for callers that also
    need a small residual of this shared dot.
    """
    rows = ix[0].numel()
    term_chunk = max(1, _WEIGHTED_REPAIR_ITEMS // rows)
    # Two full dots of a maximum signed-int64 tensor axis, plus a few
    # individual FP32 terms, fit in 21 limbs in units of 2**-298.
    digits = torch.zeros((rows, 21), dtype=torch.int64, device=device)
    finite = torch.ones(rows, dtype=torch.bool, device=device)
    first = True
    for left, right in zip(banks[::2], banks[1::2]):
        for k in range(0, width, term_chunk):
            if not first:
                _carry_product_digits(digits)
            first = False
            at = ix + (slice(k, min(k + term_chunk, width)),)
            a, b = left[at], right[at]
            good = torch.isfinite(a) & torch.isfinite(b)
            finite &= good.all(-1)
            # Never decode a genuine NaN/Inf as a finite significand.
            _accumulate_fp32_products(digits, a.masked_fill(~good, 0.),
                                       b.masked_fill(~good, 0.))
    return digits, finite


class _SelectedProductReduction(torch.autograd.Function):
    """Exact selected dot values, with the original analytic expression's AD.

    All factor banks are detached stored FP32 values. They broadcast as
    views to [*ordinary.shape, K]; each pair contributes one signed dot.
    Select only exceptional output lanes and gather their terms in bounded
    blocks. Real nonfinite factors retain the native result, including
    zero times infinity. A true finite-input overflow remains signed Inf.
    """

    @staticmethod
    def forward(ctx, ordinary, indices, *factors):
        ctx.factor_count = len(factors)
        repaired = ordinary.clone()
        width = max(x.shape[-1] for x in factors)
        banks = tuple(x.expand(*ordinary.shape, width) for x in factors)
        row_chunk = max(1, _WEIGHTED_REPAIR_ITEMS // width)
        for start in range(0, indices.numel(), row_chunk):
            ix = torch.unravel_index(indices[start:start + row_chunk], ordinary.shape)
            digits, finite = _product_row_digits(banks, ix, width, ordinary.device)
            value = _round_fp32_radix(digits, -298)
            repaired[ix] = torch.where(finite, value, ordinary[ix])
        return repaired

    @staticmethod
    def backward(ctx, grad_output):
        return (grad_output, None, *(None,) * ctx.factor_count)

    @staticmethod
    def jvp(ctx, dordinary, _indices, *dfactors):
        return dordinary


def _repair_selected_product_sum(ordinary, candidates, *factors):
    """One final rounding for selected signed reductions, native graph AD."""
    with torch.no_grad():
        indices = candidates.detach().reshape(-1).nonzero(as_tuple=True)[0]
    if indices.numel() == 0:
        return ordinary
    return _SelectedProductReduction.apply(
        ordinary, indices, *(x.detach() for x in factors))


def _gate_affine_candidates(ordinary, terms, active):
    """Range/cancellation candidates, not an all-input rounding bound."""
    peak = terms[0].abs()
    for term in terms[1:]:
        peak = torch.maximum(peak, term.abs())
    word = ordinary.resolve_neg().view(torch.int32) & 0x7fffffff
    return active & ((word < 0x01000000) | (word >= 0x7f7fffbf)
                     | ~torch.isfinite(peak)
                     | (ordinary.abs() <= peak * (2.0 ** -18)))


def _gate_affine_broadcast_values(upstream, factor, ids, keep, axes, count):
    """Stream only selected broadcast contractions in bounded term blocks.

    Do not permute/flatten the entire token bank: when batch and token
    dimensions straddle the learned group axis, that can copy all rows.
    Map the flat parameter and reduction coordinates to original axes.
    """
    values = upstream.new_empty(ids.numel())
    kept_shape = tuple(upstream.shape[i] for i in keep)
    reduced_shape = tuple(upstream.shape[i] for i in axes)
    row_chunk = min(1024, max(1, _WEIGHTED_REPAIR_ITEMS // count))
    for start in range(0, ids.numel(), row_chunk):
        chosen = ids[start:start + row_chunk]
        rows = chosen.numel()
        terms_per_block = max(1, _WEIGHTED_REPAIR_ITEMS // rows)
        row_indices = (torch.unravel_index(chosen, kept_shape) if keep else ())
        fixed = {axis: index[:, None] for axis, index in zip(keep, row_indices)}
        digits = torch.zeros((rows, 21), dtype=torch.int64, device=upstream.device)
        for offset in range(0, count, terms_per_block):
            if offset:
                _carry_product_digits(digits)
            term_ids = torch.arange(offset, min(offset + terms_per_block, count),
                                    device=upstream.device, dtype=torch.int64)
            term_indices = torch.unravel_index(term_ids, reduced_shape)
            moving = {axis: index[None, :] for axis, index in zip(axes, term_indices)}
            at = tuple(fixed[i] if i in fixed else moving[i]
                       for i in range(upstream.ndim))
            # The selector has checked every stored source in these rows.
            _accumulate_fp32_products(digits, upstream[at], factor[at])
        values[start:start + rows] = _round_fp32_radix(digits, -298)
    return values


def _gate_affine_broadcast_vjp(ordinary, upstream, factor, shape, valid):
    """Recover an exceptional broadcast contraction from stored FP32 terms.

    The native unbroadcast graph supplies both the ordinary value and its
    higher derivatives. The exact bank is constructed only for selected
    parameter lanes; it spans every axis broadcast by that operand,
    including leading dimensions. A bias is a product with a unit factor.
    The valid mask is a repair policy, not a new derivative mask.
    """
    if upstream.numel() == 0 or ordinary.numel() == 0:
        return ordinary
    count = upstream.numel() // ordinary.numel()
    if count <= 1:
        return ordinary
    padded = (1,) * (upstream.ndim - len(shape)) + tuple(shape)
    axes = tuple(i for i, (n, k) in enumerate(zip(upstream.shape, padded))
                 if k == 1 and n != 1)
    keep = tuple(i for i in range(upstream.ndim) if i not in axes)
    with torch.no_grad():
        u = upstream.detach().resolve_neg()
        f = (u.new_ones(()) if factor is None else factor.detach().resolve_neg())
        f = f.expand_as(u)
        terms = u if factor is None else u * f
        active_terms = _stored_fp32_nonzero(u) & _stored_fp32_nonzero(f)
        active = active_terms.any(dim=axes).reshape(shape)
        magnitude = terms.abs()
        absolute_sum = magnitude.sum(dim=axes).reshape(shape)
        peak = magnitude.amax(dim=axes).reshape(shape)
        total = ordinary.detach().resolve_neg()
        word = total.view(torch.int32) & 0x7fffffff
        candidates = (active | ~torch.isfinite(total)) & (
            ~torch.isfinite(absolute_sum) | ~torch.isfinite(peak)
            | (total.abs() <= absolute_sum * (2. ** -18))
            | (word < 0x01000000) | (word >= 0x7f7fffbf))
        candidates &= (torch.isfinite(u) & torch.isfinite(f)).all(dim=axes).reshape(shape)
        if valid is not None:
            # An invalid lane with an actual nonzero contribution belongs
            # to the original caller's arithmetic, not to the repair.
            blocked = (active_terms & ~valid.expand_as(u)).any(dim=axes).reshape(shape)
            candidates &= ~blocked
        ids = candidates.reshape(-1).nonzero(as_tuple=True)[0]
        if not ids.numel():
            return ordinary
        del terms, magnitude, active_terms, absolute_sum, peak
        values = _gate_affine_broadcast_values(u, f, ids, keep, axes, count)
    return _SelectedGradientValues.apply(
        ordinary.reshape(-1), ids, values).reshape(shape)


class _GateAffineVJP(torch.autograd.Function):
    """Attach stable parameter contractions to the stored affine primal."""

    @staticmethod
    def forward(ctx, primal, score, scale, bias, valid):
        ctx.score_shape, ctx.scale_shape, ctx.bias_shape = score.shape, scale.shape, bias.shape
        ctx.product_shape = torch.broadcast_shapes(score.shape, scale.shape)
        ctx.save_for_backward(score if ctx.needs_input_grad[2] else None,
                              scale if ctx.needs_input_grad[1] else None, valid)
        ctx.set_materialize_grads(False)
        return primal

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return None, None, None, None, None
        score, scale, valid = ctx.saved_tensors
        ds = dg = db = None
        with fp32(upstream):
            # Preserve the original multiply/add broadcast order, even
            # when bias introduces additional output dimensions.
            if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
                gp = upstream.sum_to_size(ctx.product_shape)
            if ctx.needs_input_grad[1]:
                ds = (gp * scale).sum_to_size(ctx.score_shape)
            if ctx.needs_input_grad[2]:
                dg = (gp * score).sum_to_size(ctx.scale_shape)
                dg = _gate_affine_broadcast_vjp(
                    dg, upstream, score, ctx.scale_shape, valid)
            if ctx.needs_input_grad[3]:
                db = upstream.sum_to_size(ctx.bias_shape)
                db = _gate_affine_broadcast_vjp(
                    db, upstream, None, ctx.bias_shape, valid)
        return None, ds, dg, db, None


def _attach_gate_affine_vjp(primal, tangent, score, scale, bias, valid):
    ad = torch.autograd.forward_ad
    if torch.is_grad_enabled() and any(v.requires_grad for v in (score, scale, bias)):
        primal = _GateAffineVJP.apply(primal.detach(), score, scale, bias, valid)
    return ad.make_dual(primal, tangent) if tangent is not None else primal


def fp32_gate_affine(score, scale, bias, *, valid=None):
    """Stored-FP32 gate logit ``score*scale+bias`` and its local JVP.

    Keep the original multiply/add graph and parameter broadcasting.
    The parameter VJPs additionally protect exceptional broadcast sums.
    Selected finite lanes round the two primal terms, or the three
    directional terms, together in the existing compact product bank.
    Neither a rounded intermediate product nor a rounded partial
    direction is used as an operand in that bank. Padding may be
    excluded from repair without changing the caller's mask semantics.
    """
    ad = torch.autograd.forward_ad
    with fp32(score):
        product = score * scale
        result = product + bias
        primal, tangent = ad.unpack_dual(result)
        s, ds = ad.unpack_dual(score)
        g, dg = ad.unpack_dual(scale)
        b, db = ad.unpack_dual(bias)
        # Use only stored factors in the numerical selector. In particular,
        # comparisons of a subnormal product must not rely on a floating
        # nonzero test on a device with FTZ.
        with torch.no_grad():
            p, _ = ad.unpack_dual(product)
            finite = torch.isfinite(s) & torch.isfinite(g) & torch.isfinite(b)
            active = ((_stored_fp32_nonzero(s.resolve_neg())
                       & _stored_fp32_nonzero(g.resolve_neg()))
                      | _stored_fp32_nonzero(b.resolve_neg()))
            candidates = _gate_affine_candidates(primal, (p, b), active) & finite
            if valid is not None:
                candidates &= valid
            one = torch.ones((), dtype=torch.float32, device=score.device)
        primal = _repair_selected_product_sum(
            primal, candidates, s.resolve_neg().unsqueeze(-1),
            g.resolve_neg().unsqueeze(-1), b.resolve_neg().unsqueeze(-1),
            one.unsqueeze(-1))
        if tangent is None:
            return _attach_gate_affine_vjp(primal, None, s, g, b, valid)

        # Native AD already supplies the live tangent graph. Missing
        # directions are absent terms, not synthetic zero*Inf products.
        # Explicitly retain the additive bias as a unit product.
        pairs = []
        if ds is not None:
            pairs.append((ds, g))
        if dg is not None:
            pairs.append((s, dg))
        if db is not None:
            pairs.append((db, one))
        if not pairs:
            return _attach_gate_affine_vjp(primal, tangent, s, g, b, valid)
        with torch.no_grad():
            terms = tuple(left * right for left, right in pairs)
            active = torch.zeros_like(tangent, dtype=torch.bool)
            for left, right in pairs:
                active |= (_stored_fp32_nonzero(left.resolve_neg())
                           & _stored_fp32_nonzero(right.resolve_neg()))
                finite = finite & torch.isfinite(left) & torch.isfinite(right)
            candidates = _gate_affine_candidates(tangent, terms, active) & finite
            if valid is not None:
                candidates &= valid
        repaired = _repair_selected_product_sum(
            tangent, candidates,
            *(factor.resolve_neg().unsqueeze(-1) for pair in pairs for factor in pair))
        return _attach_gate_affine_vjp(primal, repaired, s, g, b, valid)


def _repair_softmax_dot_cancellation(p, g, anchor, dot, candidates, dim):
    """Recover the centered dot from stored p*g and -p*a, without loss of
    an upstream subtraction low word or a small signed product residual.

    The native centered dot still supplies its analytic derivative.
    Keep the singleton output axis for rank-one and nonfinal-axis softmax.
    """
    pr = p.movedim(dim, -1).unsqueeze(-2)
    gr = g.movedim(dim, -1).unsqueeze(-2)
    ar = anchor.movedim(dim, -1).unsqueeze(-1)
    result = _repair_selected_product_sum(
        dot.movedim(dim, -1), candidates.movedim(dim, -1),
        pr, gr, pr, -ar)
    return result.movedim(-1, dim)


def _accumulate_probability_mass_product(digits, mass, factor):
    """Add unrounded sum(p_j)*factor in units of 2**-298.

    The carried mass is in 2**-149 units: eight limbs for native softmax
    probabilities and ten for GC nonnegative weights with finite D.
    A limb times a 24-bit FP32 significand fits int64; each shifted
    product occupies at most three adjacent output limbs. The caller's
    21-limb residual accumulator has room for both mass representations.
    """
    bits = factor.contiguous().view(torch.int32).to(torch.int64)
    exponent = (bits >> 23) & 255
    significand = ((bits & ((1 << 23) - 1))
                   | ((exponent != 0).to(torch.int64) << 23))
    shift = exponent.clamp_min(1) - 1
    mask = (1 << 30) - 1
    index = (torch.arange(mass.shape[-1], device=digits.device, dtype=torch.int64)
             + (shift // 30)[:, None])
    offset = (shift % 30)[:, None]
    product = mass * significand[:, None]
    lo = (product & mask) << offset
    hi = (product >> 30) << offset
    sign = torch.where(bits < 0, -1, 1)[:, None]
    digits.scatter_add_(1, torch.cat((index, index + 1, index + 2), dim=-1),
                        torch.cat(((lo & mask) * sign,
                                   ((lo >> 30) | (hi & mask)) * sign,
                                   (hi >> 30) * sign), dim=-1))


class _ExactSoftmaxResidual(torch.autograd.Function):
    """Selected centered residuals and optional single-rounded VJP values.

    Accumulate the two signed dots only once per exceptional row. Add
    the actual stored g_i and -a to copies of its *unrounded* limbs
    for selected lanes. When requested, multiply those same limbs by
    the stored p_i before rounding the final gradient, avoiding a
    second rounding of a tiny or midpoint residual.
    The corrected residual remains live through the original expression's
    analytic graph; compact gradient values are numerical metadata only.
    """

    @staticmethod
    def forward(ctx, ordinary, candidates, indices, p, g, anchor, weighted,
                pairwise_rows):
        result = ordinary.clone()
        width = ordinary.shape[-1]
        # A stored FP32 softmax row need not sum exactly to one. For
        # range repairs use the origin-independent pairwise identity
        # p_i * (g_i*sum(p_j) - sum(p_j*g_j)), not an exact evaluation of
        # a centered formula that assumes sum(p_j) == 1. Keep existing
        # near-mean/tiny rows on their original centered convention.
        dot_anchor = (anchor if pairwise_rows is None
                      else anchor.masked_fill(pairwise_rows, 0.))
        banks = (p, g, p, (-dot_anchor).expand_as(p))
        # The stored minsub bit pattern converts the product accumulator's
        # 2**-298 unit into the probability mass's 2**-149 unit. No
        # subnormal floating multiplication or division is performed.
        mass_factor = (None if pairwise_rows is None else
                       p.new_ones((), dtype=torch.int32).view(torch.float32).expand_as(p))
        row_chunk = max(1, _WEIGHTED_REPAIR_ITEMS // width)
        lane_indices, lane_values = [], []
        for start in range(0, indices.numel(), row_chunk):
            selected_rows = indices[start:start + row_chunk]
            ix = torch.unravel_index(selected_rows, ordinary.shape[:-1])
            digits, finite = _product_row_digits(banks, ix, width, ordinary.device)
            mass = pairwise = None
            if pairwise_rows is not None:
                pairwise = pairwise_rows[ix + (0,)]
                mass_rows = (pairwise & finite).nonzero(as_tuple=True)[0]
                if mass_rows.numel():
                    mass_ix = tuple(i[mass_rows] for i in ix)
                    mass_digits, _ = _product_row_digits(
                        (p, mass_factor), mass_ix, width, ordinary.device)
                    _carry_product_digits(mass_digits)
                    mass = digits.new_zeros((digits.shape[0], 8))
                    mass[mass_rows] = mass_digits[:, :8]
            # Bound each gather even when a legal axis exceeds the work
            # budget. Each selected lane adds two single products. Rows
            # containing any genuine nonfinite factor stay entirely native.
            lane_chunk = max(1, _WEIGHTED_REPAIR_ITEMS // (2 * ix[0].numel()))
            for k in range(0, width, lane_chunk):
                eligible = candidates[ix + (slice(k, min(k + lane_chunk, width)),)]
                rows, keys = (eligible & finite[:, None]).nonzero(as_tuple=True)
                if rows.numel() == 0:
                    continue
                at_row = tuple(i[rows] for i in ix)
                at = at_row + (keys + k,)
                terms = torch.stack((g[at], -anchor[at_row + (0,)]), -1)
                residual_digits = -digits[rows]
                if mass is not None:
                    pairwise_lanes = pairwise[rows]
                    terms = terms.masked_fill(pairwise_lanes[:, None], 0.)
                    _accumulate_probability_mass_product(
                        residual_digits, mass[rows],
                        g[at].masked_fill(~pairwise_lanes, 0.))
                _accumulate_fp32_products(residual_digits, terms, torch.ones_like(terms))
                result[at] = _round_fp32_radix(residual_digits, -298)
                if weighted:
                    lane_indices.append(selected_rows[rows] * width + keys + k)
                    lane_values.append(_round_scaled_fp32_radix(
                        residual_digits, p[at], -298))
        flat = (torch.cat(lane_indices) if lane_indices
                else indices.new_empty(0))
        values = (torch.cat(lane_values) if lane_values
                  else ordinary.new_empty(0))
        ctx.mark_non_differentiable(flat, values)
        return result, flat, values

    @staticmethod
    def backward(ctx, grad_output, _indices, _values):
        return grad_output, None, None, None, None, None, None, None

    @staticmethod
    def jvp(ctx, dordinary, _candidates, _indices, _p, _g, _anchor, _weighted,
            _pairwise_rows):
        return dordinary, None, None


class _SelectedGradientValues(torch.autograd.Function):
    """Write compact repaired values while preserving the live analytic VJP."""

    @staticmethod
    def forward(ctx, ordinary, indices, values):
        result = ordinary.clone()
        result[torch.unravel_index(indices, result.shape)] = values
        return result

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None

    @staticmethod
    def jvp(ctx, dordinary, _indices, _values):
        return dordinary


def _repair_softmax_residual(p, g, anchor, ordinary, candidates, dim, *,
                             weighted=False, pairwise_rows=None):
    """Recover selected residuals, optionally with compact exact products.

    The final product uses the same unrounded row digits; the caller writes
    it only after constructing the original live analytic gradient. The
    compact indices address the original shape with its item axis last.
    """
    with torch.no_grad():
        # Retain a singleton row axis for rank-one softmax. Select only
        # on primal metadata; the numerical factors are read-only views.
        lanes = candidates.detach().movedim(dim, -1).unsqueeze(-2)
        indices = lanes.any(-1).reshape(-1).nonzero(as_tuple=True)[0]
        if pairwise_rows is not None:
            pairwise_rows = pairwise_rows.detach().movedim(dim, -1).unsqueeze(-2)
    if indices.numel() == 0:
        return (ordinary, None, None) if weighted else ordinary
    original = ordinary.movedim(dim, -1).unsqueeze(-2)
    result, flat, values = _ExactSoftmaxResidual.apply(
        original, lanes, indices,
        p.detach().movedim(dim, -1).unsqueeze(-2),
        g.detach().movedim(dim, -1).unsqueeze(-2),
        anchor.detach().movedim(dim, -1).unsqueeze(-2), weighted, pairwise_rows)
    result = result.squeeze(-2).movedim(-1, dim)
    return (result, flat, values) if weighted else result


def _stored_fp32_nonzero(x: torch.Tensor):
    """Test the stored magnitude, including subnormals on FTZ devices.

    Both signed zeros are inactive. The product repair independently checks
    finiteness, so a real NaN/Inf is never reinterpreted as a valid factor.
    The same-size dtype view preserves noncontiguous/broadcast layouts.
    """
    return (x.detach().view(torch.int32) & 0x7fffffff) != 0


def _weighted_product_reduction(left, right, dim):
    """Native product sum with exact exceptional FP32 contractions.

    All-tiny lanes cannot safely use a floating enlarged sum: rounding the
    enlarged product (even for one term), or cancellation in its reduction,
    can cross a subnormal midpoint when restoring the physical units.
    Select every such lane with a nonzero stored factor pair, including
    products that already rounded to zero. Structurally zero lanes need no
    integer work. Retain the existing normal cancellation/range candidates.

    The *native* product sum is the live analytic graph. Only the selected
    value is replaced by the exact signed integer contraction, so no work
    scale participates in higher-order derivatives of the weight VJP.
    """
    products = left * right
    ordinary = products.sum(dim=dim)
    if products.shape[dim] == 0:
        return ordinary
    info = torch.finfo(torch.float32)
    with torch.no_grad():
        magnitude = products.detach().abs()
        tiny = magnitude.amax(dim=dim) < info.tiny
        active = (_stored_fp32_nonzero(left)
                  & _stored_fp32_nonzero(right)).any(dim=dim)
        candidate = tiny & active
        if products.shape[dim] > 1:
            absolute_sum = magnitude.sum(dim=dim)
            total = ordinary.detach()
            candidate |= (~tiny &
                          (~torch.isfinite(absolute_sum) | ~torch.isfinite(total) |
                           ((absolute_sum > 0) &
                            (total.abs() <= absolute_sum * (32 * info.eps)))))
            del absolute_sum, total
        del magnitude, tiny, active
    del products
    return _repair_selected_product_sum(
        ordinary, candidate, left.movedim(dim, -1), right.movedim(dim, -1))


def _weighted_sum_forward(weights: torch.Tensor, messages: torch.Tensor):
    """Reduce stored FP32 normalized weights times features over items.

    Weights are nonnegative, bounded by one; their sum need not be one
    (GC epsilon mass and fully masked rows).
    """
    return _weighted_product_reduction(weights.unsqueeze(-1), messages, -2)


def _weighted_sum_weight_vjp(upstream: torch.Tensor, messages: torch.Tensor):
    """Channel contraction for the weight VJP, with arbitrary FP32 factors.

    The upstream is [...,1,C] and messages are [...,K,C]. Even for a
    valid zero weight the derivative is the same stored-product dot.
    """
    return _weighted_product_reduction(upstream, messages, -1)


def _weighted_sum_direction(weights, messages, dweights, dmessages):
    """Bilinear JVP, with one selected contraction across both directions.

    In the two-direction case summing independently rounded contractions
    can lose a real residual (or form Inf-Inf). Keep their live combined
    expression, but recover selected values from both stored factor pairs
    before the final FP32 rounding. Single-direction/static-weight
    interpolation uses the existing shared product-reduction path.
    """
    if dweights is None:
        if dmessages is None:
            return torch.zeros_like(_weighted_sum_forward(weights, messages))
        return _weighted_sum_forward(weights, dmessages)
    if dmessages is None:
        return _weighted_sum_forward(dweights, messages)

    dw = dweights.unsqueeze(-1)
    w = weights.unsqueeze(-1)
    left, right = dw * messages, w * dmessages
    ordinary = (left + right).sum(dim=-2)
    if left.shape[-2] == 0:
        return ordinary

    # Select using the two original products, not their rounded sum.
    # In particular, both tiny products or two individually overflowing
    # contractions may still have a representable combined derivative.
    info = torch.finfo(torch.float32)
    with torch.no_grad():
        lm, rm = left.detach().abs(), right.detach().abs()
        peak = torch.maximum(lm.amax(-2), rm.amax(-2))
        mass = lm.sum(-2) + rm.sum(-2)
        active = ((_stored_fp32_nonzero(dw) & _stored_fp32_nonzero(messages))
                  | (_stored_fp32_nonzero(w) & _stored_fp32_nonzero(dmessages))).any(-2)
        tiny = peak < info.tiny
        total = ordinary.detach()
        candidates = ((tiny & active)
                      | (~tiny & (~torch.isfinite(mass) | ~torch.isfinite(total)
                                 | ((mass > 0) &
                                    (total.abs() <= mass * (32 * info.eps))))))
    del left, right, lm, rm, peak, mass, active, tiny, total
    return _repair_selected_product_sum(
        ordinary, candidates, dw.movedim(-2, -1), messages.movedim(-2, -1),
        w.movedim(-2, -1), dmessages.movedim(-2, -1))


class _FP32WeightedSum(torch.autograd.Function):
    """Analytic VJP and JVP of sum_k p_k*m_k, independent of working units."""

    @staticmethod
    def forward(ctx, weights, messages):
        # Static interpolation weights do not require a weight VJP. In
        # that case retain only the weights, not the gathered feature bank.
        ctx.save_for_backward(weights if ctx.needs_input_grad[1] else None,
                              messages if ctx.needs_input_grad[0] else None)
        # Forward-mode directions have independent requirements from
        # requires_grad; keep both primals for the local JVP only. Do not
        # materialize absent tangents: interpolation has static weights.
        ctx.set_materialize_grads(False)
        ctx.save_for_forward(weights, messages)
        return _weighted_sum_forward(weights, messages)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None
        weights, messages = ctx.saved_tensors
        with fp32(grad_output):
            g = grad_output.unsqueeze(-2)
            # The forward's work units are not part of the Jacobian.
            # Use the true bilinear VJP, including the derivative with
            # respect to an effective zero weight. The channel dot has
            # its own tiny, wide and finite near-cancellation protection;
            # the message VJP has no reduction to recover.
            dw = (_weighted_sum_weight_vjp(g, messages)
                  if ctx.needs_input_grad[0] else None)
            dm = g * weights.unsqueeze(-1) if ctx.needs_input_grad[1] else None
        return dw, dm

    @staticmethod
    def jvp(ctx, dweights, dmessages):
        weights, messages = ctx.saved_tensors
        with fp32(messages):
            return _weighted_sum_direction(weights, messages, dweights, dmessages)


def fp32_weighted_sum(weights: torch.Tensor, messages: torch.Tensor):
    """Weighted FP32 feature sum, inputs [...,K] and [...,K,C].

    Callers supply the actual normalized weights and finite zero placeholders
    for rejected items. A valid zero weight still has its bilinear derivative;
    masking and interpolation's zero-distance selection remain caller policy.
    """
    with fp32(messages):
        if (torch.is_grad_enabled() and (weights.requires_grad or messages.requires_grad)
                or torch.autograd.forward_ad.unpack_dual(weights).tangent is not None
                or torch.autograd.forward_ad.unpack_dual(messages).tangent is not None):
            return _FP32WeightedSum.apply(weights, messages)
        return _weighted_sum_forward(weights, messages)



def _gate_slope_product_digits(bank, logits, power):
    """Multiply an unrounded signed 2**-298 dot by stored slope factors.

    The two representations match EC-241: square-root factors for the
    ordinary range, quarter-exponential factors for the remote tail.
    Return signed digits in units of 2**(-298-149*power).
    """
    f = (torch.exp(-logits.abs() * .25) if power == 4
         else _sigmoid_slope_factor(logits))
    factor = _fp32_word_integer(
        f.contiguous().view(torch.int32).to(torch.int64))[:, :5]
    magnitude, negative = _radix_magnitude(bank)
    for _ in range(power):
        magnitude = _unsigned_radix_product(factor, magnitude)
    return torch.where(negative[:, None], -magnitude, magnitude)


@torch.no_grad()
def _complementary_gate_direction_values(logits, dlogits, a, z, ca, cz,
                                         da, dz, candidates):
    """Selected JVP of ca*a+cz*z with a shared analytic sigmoid direction.

    Compute dlogit*(z-a)*f**2 + ca*da + cz*dz from the stored factors,
    where f is the same FP32 square-root slope factor as the gate JVP.
    Beyond |logit|=160, use four quarter-exponential factors instead:
    the denominator differs from one by far below FP32 precision, and
    the half-exponential can itself underflow before a large feature
    and a large dlogit have both been applied.

    Work in signed radix-2**30 integer units, with a single final FP32
    RN-even rounding. No prematurely rounded dgate or feature difference
    is a numerical operand. Direct feature terms keep the actual stored
    forward coefficients, not a recomputed complementary sigmoid.
    """
    ids = candidates.reshape(-1).nonzero(as_tuple=True)[0]
    if ids.numel() == 0:
        return ids, a.new_empty(0)
    values = a.new_empty(ids.numel())
    # Output shape includes channels; expand scalar factors as read-only
    # views. Gather only the selected lanes, not a dense integer tensor.
    def gather(x, ix):
        return x.expand_as(a)[ix].resolve_neg()

    for start in range(0, ids.numel(), 1024):
        part = ids[start:start + 1024]
        ix = torch.unravel_index(part, a.shape)
        x = gather(logits[..., None], ix)
        dl = gather(dlogits[..., None], ix)
        aa, zz = gather(a, ix), gather(z, ix)
        c0, c1 = gather(ca, ix), gather(cz, ix)
        daa = None if da is None else gather(da, ix)
        dzz = None if dz is None else gather(dz, ix)
        # Partition by slope representation, not by rounded dgate.
        tail = x.abs() > 160.
        for use_tail, power in ((False, 2), (True, 4)):
            chosen = (tail if use_tail else ~tail).nonzero(as_tuple=True)[0]
            if chosen.numel() == 0:
                continue
            xx, dd = x[chosen], dl[chosen]
            bank = torch.zeros((chosen.numel(), 21), dtype=torch.int64,
                               device=a.device)
            _accumulate_fp32_products(
                bank, torch.stack((dd, dd), -1),
                torch.stack((zz[chosen], -aa[chosen]), -1))
            total = _gate_slope_product_digits(bank, xx, power)
            if da is not None or dz is not None:
                direct = torch.zeros_like(bank)
                if da is not None:
                    _accumulate_fp32_products(
                        direct, c0[chosen, None],
                        daa[chosen, None])
                if dz is not None:
                    _accumulate_fp32_products(
                        direct, c1[chosen, None],
                        dzz[chosen, None])
                _carry_product_digits(direct)
                # Align the 2**-298 direct bank to the gate bank's
                # 2**(-298-149*power) unit. Canonical low limbs and
                # the signed top limb remain within int64 on the shift.
                limb, shift = divmod(149 * power, 30)
                total[:, limb:limb + 21].add_(direct << shift)
            values[start + chosen] = _round_fp32_radix(total, -298 - 149 * power)
    return ids, values


@torch.no_grad()
def _complementary_gate_vjp_values(logits, a, z, g, candidates):
    """Selected logit VJP: sigma'(x) * sum_c g_c * (z_c-a_c).

    Never form a rounded branch difference or materialize a rounded
    channel dot as an integer operand. Stream both signed product banks,
    multiply the unrounded sum by the same slope factors as the JVP,
    then round once. The term budget and 1024-row limit bound scratch
    space independently of the actual number of tokens or channels.
    """
    ids = candidates.reshape(-1).nonzero(as_tuple=True)[0]
    values = logits.new_empty(ids.numel())
    if ids.numel() == 0:
        return ids, values
    # The caller has checked the finite source rows. Resolve lazy negative
    # views before inspecting their FP32 words. Keep noncontiguous storage.
    banks = (g.resolve_neg(), z.resolve_neg(), g.resolve_neg(), -a)
    width = a.shape[-1]
    chunk = min(1024, max(1, _WEIGHTED_REPAIR_ITEMS // width))
    for start in range(0, ids.numel(), chunk):
        part = ids[start:start + chunk]
        ix = torch.unravel_index(part, logits.shape)
        x = logits[ix]
        bank, _ = _product_row_digits(banks, ix, width, a.device)
        tail = x.abs() > 160.
        for power, use_tail in ((2, False), (4, True)):
            chosen = (tail if use_tail else ~tail).nonzero(as_tuple=True)[0]
            if chosen.numel():
                total = _gate_slope_product_digits(bank[chosen], x[chosen], power)
                values[start + chosen] = _round_fp32_radix(total, -298 - 149 * power)
    return ids, values


def _complementary_gate_logit_vjp(logits, a, z, g, valid):
    """Preserve the analytic local VJP; repair finite exceptional rows."""
    # Match the old weighted sum's two independently rounded branch dots
    # and the standalone sigmoid's two-factor analytic backward.
    dots = _weighted_sum_weight_vjp(g.unsqueeze(-2), torch.stack((a, z), -2))
    d0, d1 = dots.unbind(-1)
    delta = d1 - d0
    ordinary = _sigmoid_jacobian_action(logits, delta)
    if a.shape[-1] == 0:
        return ordinary
    with torch.no_grad():
        # The selector reads primals only, including if a caller takes a
        # forward direction through this reverse computation.
        x, aa, zz, gg = (v.detach().resolve_neg() for v in (logits, a, z, g))
        peak = torch.maximum(d0.detach().abs(), d1.detach().abs())
        diff = delta.detach()
        word = ordinary.detach().resolve_neg().view(torch.int32) & 0x7fffffff
        active = (_stored_fp32_nonzero(gg) &
                  (_stored_fp32_nonzero(aa) | _stored_fp32_nonzero(zz))).any(-1)
        finite = (torch.isfinite(x) & torch.isfinite(aa).all(-1)
                  & torch.isfinite(zz).all(-1) & torch.isfinite(gg).all(-1))
        candidates = active & finite & (
            ~torch.isfinite(peak) | ~torch.isfinite(diff)
            | (diff.abs() <= peak * (2. ** -18))
            | (word < 0x01000000) | (word >= 0x7f7fffbf))
        if valid is not None:
            candidates &= valid
        ids, values = _complementary_gate_vjp_values(x, aa, zz, gg, candidates)
    if ids.numel():
        # Keep the live ordinary analytic graph for normal higher AD.
        ordinary = _SelectedGradientValues.apply(ordinary, ids, values)
    return ordinary


class _ComplementaryGateVJP(torch.autograd.Function):
    """Attach the joint logit VJP without changing the stored primal.

    The direct feature VJPs retain the actual stored sigmoid and
    complement. Only the shared logit derivative spans the two dots
    and sigmoid slope. Recompute the sigmoid from the live logits for
    the analytic graph when create_graph=True.
    """

    @staticmethod
    def forward(ctx, primal, logits, a, z, valid):
        need_logit = ctx.needs_input_grad[1]
        ctx.save_for_backward(logits, a if need_logit else None,
                              z if need_logit else None, valid)
        ctx.set_materialize_grads(False)
        return primal

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return None, None, None, None, None
        logits, a, z, valid = ctx.saved_tensors
        with fp32(g):
            dl = (_complementary_gate_logit_vjp(logits, a, z, g, valid)
                  if ctx.needs_input_grad[1] else None)
            gate = (learned_gate_sigmoid(logits)[..., None]
                    if ctx.needs_input_grad[2] or ctx.needs_input_grad[3] else None)
            da = g * (1. - gate) if ctx.needs_input_grad[2] else None
            dz = g * gate if ctx.needs_input_grad[3] else None
        return None, dl, da, dz, None


def _attach_complementary_gate_vjp(primal, tangent, logits, a, z, valid):
    ad = torch.autograd.forward_ad
    x, aa, zz = (ad.unpack_dual(v).primal for v in (logits, a, z))
    if torch.is_grad_enabled() and any(v.requires_grad for v in (x, aa, zz)):
        primal = _ComplementaryGateVJP.apply(primal.detach(), x, aa, zz, valid)
    return ad.make_dual(primal, tangent) if tangent is not None else primal


def fp32_complementary_gate_fusion(logits, a, z, *, valid=None):
    """FP32 Geometry EMA fusion with joint exceptional JVP and logit VJP.

    The stored sigmoid, complement, direct feature derivatives and
    ordinary well-conditioned path are unchanged. Recover the joint
    logit derivative from finite stored factors before the intermediate
    branch dots or sigmoid slope can lose a representable result.
    """
    # Internally a token row has at least one index (also support a
    # scalar logit and a single channel vector for direct callers).
    if logits.ndim == 0:
        return fp32_complementary_gate_fusion(
            logits[None], a[None], z[None],
            valid=None if valid is None else valid[None]).squeeze(0)
    ad = torch.autograd.forward_ad
    with fp32(a):
        has_dual = any(ad.unpack_dual(v).tangent is not None for v in (logits, a, z))
        # Ordinary training/inference needs only the compact fused
        # backward context, not the old weighted sum's reverse graph.
        if not has_dual:
            with torch.no_grad():
                gate = torch.sigmoid(logits)[..., None]
                primal = fp32_weighted_sum(torch.cat((1. - gate, gate), -1),
                                            torch.stack((a, z), -2))
            return _attach_complementary_gate_vjp(primal, None, logits, a, z, valid)
        # The EC-241 live analytic tangent is independent of the fused
        # primal VJP. Keep it intact for mixed differentiation.
        gate = learned_gate_sigmoid(logits)[..., None]
        complement = 1. - gate
        ordinary = fp32_weighted_sum(torch.cat((complement, gate), -1),
                                     torch.stack((a, z), -2))
        x, dx = ad.unpack_dual(logits)
        primal, tangent = ad.unpack_dual(ordinary)
        if dx is None or tangent is None:
            return _attach_complementary_gate_vjp(primal, tangent, logits, a, z, valid)
        aa, da = ad.unpack_dual(a)
        zz, dz = ad.unpack_dual(z)
        c0, _ = ad.unpack_dual(complement)
        c1, dp = ad.unpack_dual(gate)
        with torch.no_grad():
            # Only actual logit-direction lanes need this cross-boundary
            # repair. Use storage bits even if a device flushes a tiny
            # floating value. A zero dgate is NOT proof of inactivity.
            active = (_stored_fp32_nonzero(dx.resolve_neg())[..., None]
                      & (_stored_fp32_nonzero(aa.resolve_neg())
                         | _stored_fp32_nonzero(zz.resolve_neg())))
            finite = (torch.isfinite(x)[..., None] & torch.isfinite(dx)[..., None]
                      & torch.isfinite(aa) & torch.isfinite(zz)
                      & torch.isfinite(c0) & torch.isfinite(c1))
            terms = [dp * aa, dp * zz]
            if da is not None:
                finite &= torch.isfinite(da)
                terms.append(c0 * da)
            if dz is not None:
                finite &= torch.isfinite(dz)
                terms.append(c1 * dz)
            dpword = dp.resolve_neg().view(torch.int32) & 0x7fffffff
            # A tiny or lost local dgate can be amplified into a strong
            # output; select it independently of the output-scale test.
            # The remaining thresholds are conservative risk candidates,
            # not a full-domain error or correct-rounding bound.
            candidates = active & finite & (
                (dpword < 0x00800000) | (dpword >= 0x7f800000)
                | _gate_affine_candidates(tangent, terms, active))
            if valid is not None:
                candidates &= valid[..., None]
            ids, values = _complementary_gate_direction_values(
                x, dx, aa, zz, c0, c1, da, dz, candidates)
        if ids.numel():
            tangent = _SelectedGradientValues.apply(tangent, ids, values)
        return _attach_complementary_gate_vjp(primal, tangent, x, aa, zz, valid)


def _reduction_scale(values: torch.Tensor) -> torch.Tensor:
    """Power-of-two numerical units, independently per feature/reduction row.

    Ordinary feature magnitudes use exactly 1. Extreme rows are rescaled
    before centering or summation. Bound the exponent to keep the units
    and forward rescaling representable. No host sync, epsilon added to
    features, or clipping of features/results. Numerical units have no
    mathematical derivative in the homogeneous reductions below.
    """
    magnitude = values.detach().abs().amax(dim=-2, keepdim=True)
    _, exponent = torch.frexp(magnitude)
    shift = torch.where(exponent.abs() > 32, exponent.clamp(-96, 96), 0)
    return torch.ldexp(torch.ones_like(magnitude), shift)


# Bound the gathered term workspace, not the number of real tokens or
# candidate channels. Very wide rows are streamed in term blocks too.
_MEAN_REPAIR_ITEMS = 65536


@torch.no_grad()
def _repair_mean_rows(result, original, count, candidates):
    """Evaluate selected means of original stored operands, not scaled tails."""
    ids = candidates.nonzero(as_tuple=True)
    if ids[-1].numel() == 0:
        return result
    bank = original.transpose(-2, -1)
    counts = count.expand_as(result)
    width = bank.shape[-1]
    row_chunk = max(1, _MEAN_REPAIR_ITEMS // width)
    for start in range(0, ids[-1].numel(), row_chunk):
        ix = tuple(i[start:start + row_chunk] for i in ids)
        rows = ix[0].numel()
        d = counts[ix]
        finite = torch.isfinite(d) & (d >= 1.)
        digits = torch.zeros((rows, 13), dtype=torch.int64,
                             device=original.device)
        term_chunk = max(1, _MEAN_REPAIR_ITEMS // rows)
        for k in range(0, width, term_chunk):
            if k:
                _carry_product_digits(digits)
            terms = bank[ix + (slice(k, min(k + term_chunk, width)),)]
            good = torch.isfinite(terms)
            finite &= good.all(-1)
            _accumulate_fp32_mean_terms(digits, terms.masked_fill(~good, 0.))
        repaired = _round_fp32_mean_digits(digits, torch.where(finite, d, 1.))
        # Do not reinterpret genuinely nonfinite real tokens as numbers.
        result[ix] = torch.where(finite, repaired, result[ix])
    return result


def _mean_in_units_forward(values, count, opposite_pairs, *, original=None,
                           units=None):
    """Native scaled mean, exact stored-factor recovery on exceptional rows.

    Keep the original opposite-pair tree for ordinary cyclic corner means.
    Strong cancellation may have erased a tail even *before* summation
    during working-unit conversion. Repair selected means directly from
    original FP32 tokens, dividing the exact sum before rounding. Tiny
    or upper-binade final results also need a single rounding, not
    scale/divide/rescale.
    """
    def reduce(x):
        if opposite_pairs:
            return ((x[..., 0, :] + x[..., 2, :])
                    + (x[..., 1, :] + x[..., 3, :]))
        return x.sum(dim=-2)

    total = reduce(values)
    result = total / count
    if units is not None:
        result = result * units
    source = values if original is None else original
    info = torch.finfo(torch.float32)
    absolute_sum = reduce(values.abs())
    candidates = ((absolute_sum > 0.)
                  & (total.abs() <= absolute_sum * (32 * info.eps)))
    candidates |= (~torch.isfinite(total) | ~torch.isfinite(absolute_sum)
                   | ~torch.isfinite(result))
    # Include tiny or rounded-to-zero results, but exclude structural
    # zero rows. Read stored magnitude bits (including subnormals) rather
    # than relying on an arithmetic nonzero test on an FTZ device.
    tiny_result = result.abs() <= 2 * info.tiny
    candidates |= tiny_result & _stored_fp32_nonzero(
        source.resolve_neg()).any(dim=-2)
    # At the upper FP32 binade, even a same-sign finite sum followed by
    # division may lose an endpoint (e.g. five copies of max float).
    # Keep that rare boundary in the same exact quotient path.
    candidates |= result.abs() >= 2.**127
    return _repair_mean_rows(result, source, count, candidates)


def _scaled_mean(values: torch.Tensor, count: torch.Tensor, *,
                 opposite_pairs: bool = False) -> torch.Tensor:
    scale = _reduction_scale(values)
    return _mean_in_units_forward(values / scale, count, opposite_pairs,
                                  original=values, units=scale.squeeze(-2))


class _PooledMean(torch.autograd.Function):
    """Numerically scaled forward, analytic mean VJP and JVP in input units."""

    @staticmethod
    def forward(ctx, values, count, opposite_pairs, rescale):
        ctx.save_for_backward(count)
        ctx.save_for_forward(count)
        ctx.input_shape = values.shape
        ctx.opposite_pairs = opposite_pairs
        ctx.rescale = rescale
        ctx.set_materialize_grads(False)
        if rescale:
            return _scaled_mean(values, count, opposite_pairs=opposite_pairs)
        return _mean_in_units_forward(values, count, opposite_pairs)

    @staticmethod
    def backward(ctx, grad_output):
        (count,) = ctx.saved_tensors
        if grad_output is None:
            return None, None, None, None
        with fp32(grad_output):
            # Count is static geometry/mask metadata. Neither numerical
            # units, candidate selection nor low words enter the Jacobian.
            grad = (grad_output / count).unsqueeze(-2).expand(ctx.input_shape)
            return grad, None, None, None

    @staticmethod
    def jvp(ctx, dvalues, _dcount, _dpairs, _drescale):
        if dvalues is None:
            return None
        (count,) = ctx.saved_tensors
        with fp32(dvalues):
            # The mean is linear in the input, not in its numerical
            # scale or discrete count. Apply the same stable reduction
            # to the actual tangent and retain its analytic reverse graph.
            return _PooledMean.apply(dvalues, count, ctx.opposite_pairs, ctx.rescale)


def _mean_in_units(values, count):
    # The moment path is already scaled. During higher-order backward
    # recomputation it needs the true linear mean derivative, not the
    # derivative of frexp, indexed repair, or rounding-error arithmetic.
    if _activation_needs_analytic_ad(values):
        return _PooledMean.apply(values, count, False, False)
    return _mean_in_units_forward(values, count, False)


def _stable_mean(values, count, *, opposite_pairs=False):
    with fp32(values):
        safe = values.float()
        if _activation_needs_analytic_ad(safe):
            return _PooledMean.apply(safe, count, opposite_pairs, True)
        return _scaled_mean(safe, count, opposite_pairs=opposite_pairs)


def zero_masked_mean(values: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """FP32 mean along the penultimate axis; invalid entries already zero.

    `count` is nondifferentiable mask metadata, broadcasts over the reduced
    result and is at least one. This also serves GC's optional unweighted
    neighbor mean without materializing a repeated group/channel mask.
    Scaling and exact selected mean recovery protect the forward result,\n    while the VJP divides the incoming
    gradient directly by count instead of multiplying/dividing by scale.
    The caller's existing mask supplies zero gradient to invalid entries.
    """
    return _stable_mean(values, count)


def four_corner_mean(values: torch.Tensor) -> torch.Tensor:
    """FP32 mean of four cyclic rectangle corner features.

    Pair opposite corners to make the reduction order consistent under D4.
    Share the existing scaled mean and analytic VJP (g/4 for every corner).
    This does not change the MLP, max pool or the geometry of any corner.
    """
    if values.ndim < 2 or values.shape[-2] != 4:
        raise ValueError("four_corner_mean expects four cyclic corner tokens")
    return _stable_mean(values, values.new_full((), 4, dtype=torch.float32),
                        opposite_pairs=True)


def _token_count(x: torch.Tensor, mask: torch.Tensor):
    shape = [x.shape[0]] + [1] * (x.ndim - 2)
    return mask.sum(-1).clamp_min(1).float().reshape(shape)


def masked_mean(x: torch.Tensor, mask: torch.Tensor):
    """FP32 token mean for [B,M,C] and [B,G,M,C]."""
    with fp32(x):
        return zero_masked_mean(zero_invalid(x.float(), mask), _token_count(x, mask))


def _stored_fp32_frexp(value):
    """Normalize finite stored FP32, including subnormals, by bit decoding."""
    bits = value.resolve_neg().contiguous().view(torch.int32).to(torch.int64)
    stored_exponent = (bits >> 23) & 255
    exponent = stored_exponent.clamp_min(1)
    significand = ((bits & ((1 << 23) - 1))
                   | ((stored_exponent != 0).to(torch.int64) << 23))
    # The integer conversion is exact (at most 24 bits) and normal.
    mantissa, shift = torch.frexp(significand.float())
    return torch.where(bits < 0, -mantissa, mantissa), shift.to(torch.int64) + exponent - 150


def _std_gradient_from_numerator(digits, upstream, count, root_count,
                                 length, scale):
    """Combine an exact centered numerator with bounded FP32 mantissas.

    N = count*x_i - sum(x). The analytic std VJP is
    g*N/(count*sqrt(count)*length*scale), where length and scale are the
    existing forward numerical units. The exact integer N need not be
    representable in FP32, nor need its unweighted direction be nonzero
    in FP32. Do all multiply/divide operations on normal mantissas,
    combine exponents separately, and scale only the final result.
    The saved norm and mantissa arithmetic remain FP32, so this is a
    range/cancellation repair, not a correctly-rounded irrational VJP.
    """
    nm, ne = _normalized_fp32_radix(digits, -298)
    gm, ge = _stored_fp32_frexp(upstream)
    cm, ce = _stored_fp32_frexp(count)
    rm, re = _stored_fp32_frexp(root_count)
    lm, le = _stored_fp32_frexp(length)
    sm, se = _stored_fp32_frexp(scale)
    value = (nm * gm) / ((cm * rm) * (lm * sm))
    mantissa, exponent = torch.frexp(value)
    exponent = (exponent.to(torch.int64) + ne + ge - ce - re - le - se)
    # Keep the first ldexp strictly normal and the second factor finite.
    # Exponents outside this interval necessarily round to zero or Inf.
    exponent = exponent.clamp(-151, 129)
    first = exponent.clamp(-100, 100)
    return torch.ldexp(torch.ldexp(mantissa, first), exponent - first)


@torch.no_grad()
def _std_gradient_repairs(safe, mask, count, root_count, centered, length,
                          scale, grad_std, mean_active):
    """Gather compact selected std VJP values from original token storage.

    Near the mean, the original numerical-unit conversion or rounded
    center can erase a nonzero direction even when applying a finite
    upstream makes the final gradient representable. Sum -x once per
    selected feature row, then add count*x_i separately for each selected
    lane. Avoid K-by-K differences, FP64 arithmetic and repeated full
    row sums. Both term and lane work blocks are bounded.
    """
    valid = mask[:, None, :, None] if safe.ndim == 4 else mask[..., None]
    # EC-199: independent std lanes are recovered from the exact
    # population moments below, rather than this approximate norm path.
    active = (mean_active & torch.isfinite(length) & (length > 0)
              & torch.isfinite(grad_std)
              & _stored_fp32_nonzero(grad_std.resolve_neg()))
    near = centered.abs() <= (length * (32 * torch.finfo(torch.float32).eps)).unsqueeze(-2)
    lanes = (valid & near & active.unsqueeze(-2)).transpose(-2, -1)
    bank = safe.transpose(-2, -1)
    width = bank.shape[-1]
    row_shape = bank.shape[:-1]
    selected = lanes.any(-1).reshape(-1).nonzero(as_tuple=True)[0]
    if selected.numel() == 0:
        return None, None
    count = count.expand_as(length)
    root_count = root_count.expand_as(length)
    row_chunk = max(1, _MEAN_REPAIR_ITEMS // width)
    output_indices, output_values = [], []
    for start in range(0, selected.numel(), row_chunk):
        flat = selected[start:start + row_chunk]
        ix = torch.unravel_index(flat, row_shape)
        rows = flat.numel()
        term_chunk = max(1, _MEAN_REPAIR_ITEMS // rows)
        c, r, l, sc, g = (v[ix] for v in (count, root_count, length, scale, grad_std))
        finite = (torch.isfinite(c) & (c >= 1.) & torch.isfinite(r)
                  & (r > 0.) & torch.isfinite(sc) & (sc > 0.))
        digits = torch.zeros((rows, 21), dtype=torch.int64, device=safe.device)
        for k in range(0, width, term_chunk):
            if k:
                _carry_product_digits(digits)
            terms = bank[ix + (slice(k, min(k + term_chunk, width)),)]
            good = torch.isfinite(terms)
            finite &= good.all(-1)
            terms = terms.masked_fill(~good, 0.)
            _accumulate_fp32_products(digits, terms,
                                       terms.new_full((), -1.).expand_as(terms))
        _carry_product_digits(digits)
        # Gather only the eligible lanes, in the same bounded token
        # blocks even when a legal row is wider than the work limit.
        for k in range(0, width, term_chunk):
            stop = min(k + term_chunk, width)
            row, col = (lanes[ix + (slice(k, stop),)]
                        & finite[:, None]).nonzero(as_tuple=True)
            if row.numel() == 0:
                continue
            col = col + k
            lane_ix = tuple(i[row] for i in ix) + (col,)
            values = bank[lane_ix]
            numerator = digits[row]  # independent lane scratch
            _accumulate_fp32_products(numerator, values[:, None], c[row, None])
            repaired = _std_gradient_from_numerator(
                numerator, g[row], c[row], r[row], l[row], sc[row])
            output_indices.append(flat[row] * width + col)
            output_values.append(repaired)
    if not output_indices:
        return None, None
    return torch.cat(output_indices), torch.cat(output_values)



@torch.no_grad()
def _moment_gradient_repairs(safe, mask, centered, length, grad_mean, grad_std,
                              mean_grad, std_grad, ordinary):
    """Repair exceptional std-only and joint VJP lanes from stored operands.

    A missing mean upstream and a stored +/-0 mean upstream are the
    same independent std derivative (the latter occurs in MLP CA).
    Select the original joint exceptional lanes unchanged. For std-only
    also select the old near-mean lanes, tiny/range-exceptional final
    products and potentially lost variance. The exact centered direction
    and the actual upstream are rounded together using the same integer
    population moments, with a squared-ratio midpoint comparison for
    std-only and the original signed surd for genuinely joint lanes.
    Real nonfinite tokens/upstreams keep their native semantics. Each
    selected row shares S, Q and the actual int64 count across lanes.
    """
    valid = mask[:, None, :, None] if safe.ndim == 4 else mask[..., None]
    count = mask.sum(-1, dtype=torch.int64)
    count_view = count.reshape((count.shape[0],) + (1,) * (length.ndim - 1))
    active = ((count_view > 1) & torch.isfinite(grad_std)
              & _stored_fp32_nonzero(grad_std.resolve_neg()))
    if not bool(active.any()):
        return None, None
    if grad_mean is None:
        std_only = active
        joint = None
    else:
        finite_mean = torch.isfinite(grad_mean)
        nonzero_mean = _stored_fp32_nonzero(grad_mean.resolve_neg())
        joint = active & finite_mean & nonzero_mean
        std_only = active & finite_mean & ~nonzero_mean
    info = torch.finfo(torch.float32)
    # Use the unweighted centered direction for the original near-mean
    # band, and the final stored gradient for the under/overflow bands.
    # In particular, a native zero after rounding the coefficient is not
    # proof that the weighted derivative is exactly zero.
    near_std = centered.abs() <= (length * (32 * info.eps)).unsqueeze(-2)
    std_exceptional = (near_std | (std_grad.abs() <= 2 * info.tiny)
                       | (std_grad.abs() >= 2.**127)
                       | ~torch.isfinite(std_grad)
                       | ~torch.isfinite(length).unsqueeze(-2))
    exceptional = valid & std_only.unsqueeze(-2) & std_exceptional
    lost_norm = (length == 0).unsqueeze(-2)
    lanes = exceptional | (valid & std_only.unsqueeze(-2) & lost_norm)
    if joint is not None:
        magnitude = torch.maximum(mean_grad.abs(), std_grad.abs())
        near = ordinary.abs() <= magnitude * (32 * info.eps)
        tiny = ordinary.abs() <= 2 * info.tiny
        wide = ((ordinary.abs() >= 2.**127) | ~torch.isfinite(ordinary)
                | ~torch.isfinite(mean_grad) | ~torch.isfinite(std_grad))
        joint_exceptional = valid & joint.unsqueeze(-2) & (tiny | near | wide)
        exceptional = exceptional | joint_exceptional
        lanes = lanes | joint_exceptional | (valid & joint.unsqueeze(-2) & lost_norm)
    exceptional_rows = exceptional.any(-2)
    lanes = lanes.transpose(-2, -1)
    bank = safe.transpose(-2, -1)
    estimate = ordinary.transpose(-2, -1)
    shape, width = bank.shape[:-1], bank.shape[-1]
    selected = lanes.any(-1).reshape(-1).nonzero(as_tuple=True)[0]
    if selected.numel() == 0:
        return None, None

    # Limit each moment bank and each surd-comparison bank separately.
    # The largest comparison bank has 48 limbs per lane.
    lane_chunk = max(1, _MEAN_REPAIR_ITEMS // 48)
    row_chunk = max(1, min(_MEAN_REPAIR_ITEMS // width, lane_chunk))
    output_indices, output_values = [], []
    for start in range(0, selected.numel(), row_chunk):
        flat = selected[start:start + row_chunk]
        ix = torch.unravel_index(flat, shape)
        # Only a lost-norm candidate needs a stored distinctness check.
        # Ordinary constant feature rows keep their zero std subgradient
        # without running the expensive integer variance/search.
        # For a pure std derivative a true constant row is zero even
        # with a tiny upstream. A joint row may still have a nonzero
        # mean derivative, so keep its original exceptional selection.
        check = ((length[ix] == 0)
                 & (std_only[ix] | ~exceptional_rows[ix])).nonzero(as_tuple=True)[0]
        if check.numel():
            check_ix = tuple(i[check] for i in ix)
            batch = check_ix[0]
            first = mask.to(torch.int32).argmax(-1)
            anchor = bank[check_ix + (first[batch],)]
            anchor = anchor.resolve_neg().contiguous().view(torch.int32)[:, None]
            distinct = torch.zeros_like(check, dtype=torch.bool)
            check_chunk = max(1, _MEAN_REPAIR_ITEMS // check.numel())
            for k in range(0, width, check_chunk):
                stop = min(k + check_chunk, width)
                values = bank[check_ix + (slice(k, stop),)]
                bits = values.resolve_neg().contiguous().view(torch.int32)
                distinct |= ((bits != anchor)
                             & (((bits | anchor) & 0x7fffffff) != 0)
                             & mask[batch, k:stop]).any(-1)
            keep = torch.ones_like(flat, dtype=torch.bool)
            keep[check] = distinct
            keep = keep.nonzero(as_tuple=True)[0]
            if keep.numel() == 0:
                continue
            ix = tuple(i[keep] for i in ix)
            flat = flat[keep]
        rows = flat.numel()
        term_chunk = max(1, _MEAN_REPAIR_ITEMS // rows)
        finite = torch.ones(rows, dtype=torch.bool, device=safe.device)
        sums = torch.zeros((rows, 13), dtype=torch.int64, device=safe.device)
        squares = torch.zeros((rows, 21), dtype=torch.int64, device=safe.device)
        for k in range(0, width, term_chunk):
            if k:
                _carry_product_digits(sums)
                _carry_product_digits(squares)
            terms = bank[ix + (slice(k, min(k + term_chunk, width)),)]
            good = torch.isfinite(terms)
            finite &= good.all(-1)
            terms = terms.masked_fill(~good, 0.)
            _accumulate_fp32_mean_terms(sums, terms)
            _accumulate_fp32_products(squares, terms, terms)
        keep = finite.nonzero(as_tuple=True)[0]
        if keep.numel() == 0:
            continue
        ix = tuple(i[keep] for i in ix)
        flat = flat[keep]
        signed_sum, n, variance = _population_integer_moments(
            sums[keep], squares[keep], count[ix[0]])
        gs = grad_std[ix]
        gm = None if grad_mean is None else grad_mean[ix]
        independent = std_only[ix]

        for k in range(0, width, term_chunk):
            stop = min(k + term_chunk, width)
            row, col = lanes[ix + (slice(k, stop),)].nonzero(as_tuple=True)
            col = col + k
            for offset in range(0, row.numel(), lane_chunk):
                rr = row[offset:offset + lane_chunk]
                cc = col[offset:offset + lane_chunk]
                # The independent derivative has a fixed sign and a
                # shared squared ratio; avoid the more expensive joint
                # surd search on those lanes. Keep mixed-row ordering
                # through their explicit flattened destination indices.
                pure = independent[rr]
                for is_pure in (True, False):
                    part = (pure if is_pure else ~pure).nonzero(as_tuple=True)[0]
                    if part.numel() == 0:
                        continue
                    pr, pc = rr[part], cc[part]
                    lane_ix = tuple(i[pr] for i in ix) + (pc,)
                    args = (signed_sum[pr], n[pr], variance[pr], bank[lane_ix])
                    if is_pure:
                        repaired = _round_fp32_std_vjp(
                            *args, gs[pr], estimate[lane_ix])
                    else:
                        repaired = _round_fp32_joint_moment_vjp(
                            *args, gm[pr], gs[pr], estimate[lane_ix])
                    output_indices.append(flat[pr] * width + pc)
                    output_values.append(repaired)
    if not output_indices:
        return None, None
    return torch.cat(output_indices), torch.cat(output_values)


@torch.no_grad()
def _repair_std_rows(result, safe, mask, length, first):
    """Restore finite population std at the upper and tiny FP32 boundaries.

    The native vector_norm, sqrt(count) and rescaling can round in
    different directions. Even alternating +/-max finite may yield Inf;
    a subnormal result at an exact midpoint can round to the odd word.
    Recompute only selected finite rows from the original stored tokens.
    A true nonfinite token is never interpreted as a finite significand.
    """
    info = torch.finfo(torch.float32)
    upper = (result >= 2.**127) | ~torch.isfinite(result)
    tiny = result <= 2 * info.tiny
    bank = safe.transpose(-2, -1)
    counts = mask.sum(dim=-1, dtype=torch.int64).clamp_min(1)
    shape = bank.shape[:-1]
    n_view = counts.reshape((counts.shape[0],) + (1,) * (len(shape) - 1))
    # A finite singleton has exactly zero population variance. Keep
    # nonfinite native results for separate filtering instead of silently
    # replacing them with zero.
    candidates = upper | (tiny & (n_view > 1))
    selected = candidates.reshape(-1).nonzero(as_tuple=True)[0]
    if selected.numel() == 0:
        return result
    width = bank.shape[-1]
    # Bound both the gathered token terms and the integer row workspace.
    row_chunk = max(1, min(_MEAN_REPAIR_ITEMS // width,
                           _MEAN_REPAIR_ITEMS // 26))
    for start in range(0, selected.numel(), row_chunk):
        ix = torch.unravel_index(selected[start:start + row_chunk], shape)
        # A zero native norm may be a true constant or a rounded/FTZ
        # zero. Inspect stored token words only for those selected rows,
        # in bounded blocks, rather than allocating a full-bank mask on
        # every ordinary CA call. Treat signed zeros as equal.
        active = upper[ix] | (length[ix] > 0)
        check = (~active).nonzero(as_tuple=True)[0]
        if check.numel():
            check_ix = tuple(i[check] for i in ix)
            batch = check_ix[0]
            anchor = bank[check_ix + (first[batch, 0],)]
            anchor = anchor.resolve_neg().contiguous().view(torch.int32)[:, None]
            distinct = torch.zeros_like(check, dtype=torch.bool)
            check_chunk = max(1, _MEAN_REPAIR_ITEMS // check.numel())
            for k in range(0, width, check_chunk):
                stop = min(k + check_chunk, width)
                terms = bank[check_ix + (slice(k, stop),)]
                bits = terms.resolve_neg().contiguous().view(torch.int32)
                differs = ((bits != anchor) & (((bits | anchor) & 0x7fffffff) != 0)
                           & mask[batch, k:stop])
                distinct |= differs.any(-1)
            active[check] = distinct
        active_rows = active.nonzero(as_tuple=True)[0]
        if active_rows.numel() == 0:
            continue
        ix = tuple(i[active_rows] for i in ix)
        rows = ix[0].numel()
        finite = torch.ones(rows, dtype=torch.bool, device=safe.device)
        sums = torch.zeros((rows, 13), dtype=torch.int64, device=safe.device)
        squares = torch.zeros((rows, 21), dtype=torch.int64, device=safe.device)
        term_chunk = max(1, _MEAN_REPAIR_ITEMS // rows)
        for k in range(0, width, term_chunk):
            if k:
                _carry_product_digits(sums)
                _carry_product_digits(squares)
            terms = bank[ix + (slice(k, min(k + term_chunk, width)),)]
            good = torch.isfinite(terms)
            finite &= good.all(-1)
            terms = terms.masked_fill(~good, 0.)
            _accumulate_fp32_mean_terms(sums, terms)
            _accumulate_fp32_products(squares, terms, terms)
        valid_rows = finite.nonzero(as_tuple=True)[0]
        if valid_rows.numel() == 0:
            continue
        dest = tuple(i[valid_rows] for i in ix)
        result[dest] = _round_fp32_population_std(
            sums[valid_rows], squares[valid_rows], counts[dest[0]], result[dest])
    return result


def _scaled_token_moments(safe, mask, count, *, repair_std=True):
    """Original stable forward, plus bounded-direction inputs for the VJP."""
    scale = _reduction_scale(safe)
    scaled = safe / scale
    # The public mean must use original tokens: converting to numerical
    # units can underflow a small term before the centered sum cancels.
    # Its derivative is provided by _PooledMeanStd, not this recomputation.
    with torch.no_grad():
        mean = _mean_in_units_forward(scaled, count, False, original=safe,
                                      units=scale.squeeze(-2))
    first = mask.to(torch.int32).argmax(dim=-1, keepdim=True)
    detached = scaled.detach()
    origin = gather_tokens(detached, first)
    # Translating by a real token keeps a clustered, nonzero feature
    # channel accurate even when its mean rounds back to a token value.
    # But an arbitrary first token is NOT a safe origin for a broad or
    # mixed-sign channel. For example [A, -A, small] can lose `small`
    # when shifted by A, making its true nonzero std gradient zero.
    #
    # Retain the translation only when every real token can be
    # subtracted from the origin exactly (same sign and within a
    # factor of two, by Sterbenz's lemma). Otherwise center in the
    # original scaled coordinates. Padding cannot veto the translation.
    # The choice is detached numerical metadata, not a model parameter.
    valid = mask[:, None, :, None] if safe.ndim == 4 else mask[..., None]
    magnitude = detached.abs()
    anchor_magnitude = origin.abs()
    exact = ((detached >= 0) == (origin >= 0))
    exact = (exact & (magnitude >= anchor_magnitude * 0.5)
             & (magnitude * 0.5 <= anchor_magnitude))
    translate = (exact | ~valid).all(dim=-2, keepdim=True) & torch.isfinite(origin)
    origin = origin.masked_fill(~translate, 0.0)
    shifted = zero_invalid(scaled - origin, mask)
    shifted_mean = _mean_in_units(shifted, count)
    centered = zero_invalid(shifted - shifted_mean.unsqueeze(-2), mask)
    length = torch.linalg.vector_norm(centered, dim=-2)
    std = length / count.sqrt()
    units = scale.squeeze(-2)
    std = std * units
    if repair_std:
        std = _repair_std_rows(std, safe, mask, length, first)
    return mean, std, centered, length, units


@torch.no_grad()
def _std_direction_repairs(safe, tangent, mask, candidates, seed):
    """Stream the selected original feature/tangent rows into exact moments.

    The 13-limb sums and 21-limb product banks share the existing bounded
    token workspace. One result per channel is recovered, not an expanded
    Jacobian or per-token rounded derivative. Invalid tokens are already
    zero on both banks. Genuine nonfinite rows retain the analytic path.
    """
    selected = candidates.reshape(-1).nonzero(as_tuple=True)[0]
    if selected.numel() == 0:
        return None, None
    bank = safe.transpose(-2, -1)
    directions = tangent.transpose(-2, -1)
    shape, width = bank.shape[:-1], bank.shape[-1]
    counts = mask.sum(-1, dtype=torch.int64).clamp_min(1)
    row_chunk = max(1, min(_MEAN_REPAIR_ITEMS // width,
                           _MEAN_REPAIR_ITEMS // 48))
    output_indices, output_values = [], []
    for start in range(0, selected.numel(), row_chunk):
        flat = selected[start:start + row_chunk]
        ix = torch.unravel_index(flat, shape)
        rows = flat.numel()
        sums = bank.new_zeros((rows, 13), dtype=torch.int64)
        dsums = torch.zeros_like(sums)
        squares = bank.new_zeros((rows, 21), dtype=torch.int64)
        cross = torch.zeros_like(squares)
        finite = torch.ones(rows, dtype=torch.bool, device=bank.device)
        term_chunk = max(1, _MEAN_REPAIR_ITEMS // rows)
        for k in range(0, width, term_chunk):
            if k:
                for digits in (sums, dsums, squares, cross):
                    _carry_product_digits(digits)
            sel = ix + (slice(k, min(k + term_chunk, width)),)
            x, d = bank[sel], directions[sel]
            good = torch.isfinite(x) & torch.isfinite(d)
            finite &= good.all(-1)
            x, d = x.masked_fill(~good, 0.), d.masked_fill(~good, 0.)
            _accumulate_fp32_mean_terms(sums, x)
            _accumulate_fp32_mean_terms(dsums, d)
            _accumulate_fp32_products(squares, x, x)
            _accumulate_fp32_products(cross, x, d)
        keep = finite.nonzero(as_tuple=True)[0]
        if keep.numel() == 0:
            continue
        dest = tuple(i[keep] for i in ix)
        values = _round_fp32_std_jvp(
            sums[keep], dsums[keep], squares[keep], cross[keep],
            counts[dest[0]], seed[dest])
        output_indices.append(flat[keep])
        output_values.append(values)
    if not output_indices:
        return None, None
    return torch.cat(output_indices), torch.cat(output_values)


def _std_direction(safe, tangent, mask, count, centered, length, scale):
    """Population std JVP, using the same analytic direction as the VJP.

    Work in independent binary tangent units to avoid overflow in the
    contraction. For extreme scales, cancellation, tiny/upper results or
    a lost norm, reconstruct the exact covariance numerator from original
    stored features and directions. Value-only repair retains the live
    analytic mixed-derivative graph, as in the existing VJP.
    """
    tangent = zero_invalid(tangent, mask)
    zero = length == 0
    coeff = (centered / length.masked_fill(zero, 1).unsqueeze(-2)
             ).masked_fill(zero.unsqueeze(-2), 0.) / count.sqrt().unsqueeze(-2)
    units = _reduction_scale(tangent)
    terms = coeff * (tangent / units)
    total = terms.sum(dim=-2)
    result = total * units.squeeze(-2)
    with torch.no_grad():
        info = torch.finfo(torch.float32)
        absolute = terms.abs().sum(dim=-2)
        active = _stored_fp32_nonzero(tangent.resolve_neg()).any(dim=-2)
        candidates = active & (
            (scale.squeeze(-2) != 1.) | (units.squeeze(-2) != 1.)
            | (total.abs() <= absolute * (32 * info.eps))
            | (result.abs() <= 2 * info.tiny) | (result.abs() >= 2.**127)
            | ~torch.isfinite(result) | ~torch.isfinite(absolute) | zero)
        indices, values = _std_direction_repairs(
            safe, tangent, mask, candidates, result)
    if indices is not None:
        result = _SelectedGradientValues.apply(result, indices, values)
    return result


class _PooledMeanStd(torch.autograd.Function):
    """FP32 population moments without scale arithmetic in their VJP.

    For n valid tokens, d(mean)/dx_i = 1/n and
    d(std)/dx_i = (x_i-mean)/(sqrt(n)*||x-mean||).
    Numerical units cancel from both derivatives. In particular, do not
    multiply an incoming gradient by the forward scale, which can be far
    outside the gradient's usable range. A genuinely constant row uses
    the zero standard-deviation subgradient. Masked rows remain excluded.
    """

    @staticmethod
    def forward(ctx, safe, mask, count):
        mean, std, centered, length, scale = _scaled_token_moments(safe, mask, count)
        ctx.save_for_backward(safe, mask, count, centered, length, scale)
        ctx.save_for_forward(safe, mask, count, centered, length, scale)
        ctx.set_materialize_grads(False)
        return mean, std

    @staticmethod
    def backward(ctx, grad_mean, grad_std):
        safe, mask, count, centered, length, scale = ctx.saved_tensors
        with fp32(safe):
            grad = None
            if grad_mean is not None:
                grad = (grad_mean / count).unsqueeze(-2).expand_as(safe)
            if grad_std is not None:
                # Saved forward intermediates have no autograd graph.
                # Recompute only when constructing higher-order derivatives.
                if torch.is_grad_enabled():
                    _, _, centered, length, scale = _scaled_token_moments(
                        safe, mask, count, repair_std=False)
                zero = length == 0
                direction = centered / length.masked_fill(zero, 1).unsqueeze(-2)
                direction = direction.masked_fill(zero.unsqueeze(-2), 0)
                # Form the bounded coefficient before multiplying upstream:
                # no extraneous scale or large reciprocal enters backward.
                root_count = count.sqrt()
                coeff = direction / root_count.unsqueeze(-2)
                std_grad = coeff * grad_std.unsqueeze(-2)
                # Only numerical values are repaired. Higher derivatives
                # retain the original live analytic graph, including the
                # dependence of the centered norm on the source features.
                if grad_mean is not None:
                    # Keep EC-196's intermediate std correction for
                    # genuinely joint rows (including their existing
                    # nonfinite-mean behavior). Independent rows need
                    # only the one exact moment recovery below.
                    mean_active = _stored_fp32_nonzero(grad_mean.resolve_neg())
                    indices, values = _std_gradient_repairs(
                        safe, mask, count, root_count, centered, length,
                        scale, grad_std, mean_active)
                    if indices is not None:
                        std_grad = _SelectedGradientValues.apply(
                            std_grad.transpose(-2, -1), indices, values).transpose(-2, -1)
                mean_grad = grad
                grad = std_grad if mean_grad is None else mean_grad + std_grad
                indices, values = _moment_gradient_repairs(
                    safe, mask, centered, length, grad_mean, grad_std,
                    mean_grad, std_grad, grad)
                if indices is not None:
                    grad = _SelectedGradientValues.apply(
                        grad.transpose(-2, -1), indices, values).transpose(-2, -1)
            return (None if grad is None else zero_invalid(grad, mask)), None, None

    @staticmethod
    def jvp(ctx, dsafe, _dmask, _dcount):
        if dsafe is None:
            return None, None
        safe, mask, count, centered, length, scale = ctx.saved_tensors
        with fp32(safe):
            dsafe = zero_invalid(dsafe, mask)
            mean = _PooledMean.apply(dsafe, count, False, True)
            # Recompute the live centered direction only for mixed AD.
            # In no_grad use the already saved forward numerical units.
            if torch.is_grad_enabled():
                _, _, centered, length, scale = _scaled_token_moments(
                    safe, mask, count, repair_std=False)
            std = _std_direction(safe, dsafe, mask, count, centered, length, scale)
            return mean, std


def masked_mean_std(x: torch.Tensor, mask: torch.Tensor):
    """FP32 valid-token mean and population std with analytic VJP/JVP.

    True constant rows use the zero std subgradient. Forward directions
    use the linear mean and centered covariance contraction, including
    exact selected stored-factor recovery before final FP32 rounding.

    Forward retains signed mean tails in safe numerical units, translating clustered rows
    by a real token only when every valid subtraction is exact. Broad
    or mixed-sign rows retain the original scaled coordinates. Backward uses the
    homogeneous population-moment derivatives in the original units.
    Selected upper-range and tiny standard deviations use exact stored
    variance midpoint comparisons; the ordinary vector_norm stays native.
    Selected independent std gradients (including a stored zero mean
    upstream) compare the exact centered direction times its upstream to
    FP32 midpoints before a single rounding. Genuinely joint rows retain
    the near-mean intermediate repair and the exact exceptional joint
    mean/std recovery.
    True nonfinite inputs retain the native path; unselected lanes keep
    the ordinary FP32 norm and final-result limits.
    """
    with fp32(x):
        safe = zero_invalid(x.float(), mask)
        count = _token_count(x, mask)
        if _activation_needs_analytic_ad(safe):
            return _PooledMeanStd.apply(safe, mask, count)
        mean, std, _, _, _ = _scaled_token_moments(safe, mask, count)
        return mean, std


class LayerScale(nn.Module):
    def __init__(self, dim: int, initial: float):
        super().__init__()
        self.weight = nn.Parameter(torch.full((dim,), float(initial)))

    def forward(self, x):
        return x * self.weight


class DropPath(nn.Module):
    """One survival draw per sample per branch, broadcast across tokens/channels."""
    def __init__(self, probability: float):
        super().__init__()
        if not 0 <= probability < 1:
            raise ValueError("DropPath probability must be in [0,1)")
        self.probability = probability

    def forward(self, x):
        if not self.training or self.probability == 0:
            return x
        keep = 1.0 - self.probability
        draw = torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device)
        return x * (draw < keep).to(x.dtype) / keep


class SwiGLU(nn.Module):
    def __init__(self, dim: int, cfg: dict):
        super().__init__()
        if cfg["activation"] != "swiglu":
            raise ValueError("FFN activation must be swiglu")
        hidden = cfg["hidden_dim"]
        if hidden is None:
            hidden = max(1, math.floor(dim * cfg["expansion"]))
        self.gate = nn.Linear(dim, hidden)
        self.value = nn.Linear(dim, hidden)
        self.dropout = nn.Dropout(cfg["dropout"])
        self.out = nn.Linear(hidden, dim)

    def forward(self, x, *, valid: torch.Tensor | None = None):
        # The unmasked path is used by the all-real Structure/Decoder.
        # For observation padding, mask both affine branches before SiLU
        # and the product. Masking the final FFN output alone is too late
        # for the output projection and the two branches' weight gradients.
        if valid is None:
            return self.out(self.dropout(learned_silu(self.gate(x)) * self.value(x)))
        x = zero_invalid(x, valid)
        gate = zero_invalid(self.gate(x), valid)
        value = zero_invalid(self.value(x), valid)
        y = self.out(self.dropout(learned_silu(gate) * value))
        return zero_invalid(y, valid)


class GroupResidualGate(nn.Module):
    """Sigmoid group gate for a normalized input and its residual update."""
    def __init__(self, dim: int, cfg: dict):
        super().__init__()
        self.groups = cfg["groups"]
        self.dim = dim
        if dim % self.groups:
            raise ValueError("gate groups must divide residual channels")
        self.enabled = cfg["enabled"]
        if self.enabled:
            widths = cfg["hidden_dims"]
            if widths is None:
                widths = [max(1, math.floor(dim * cfg["hidden_ratio"]))]
            self.mlp = MLP(2 * dim, widths, self.groups)
            nn.init.constant_(self.mlp.last.bias, cfg["bias_init"])

    def forward(self, normalized, update, *, valid: torch.Tensor | None = None):
        if valid is not None:
            # A discarded residual must not reach the multiplicative gate
            # with an invalid value. MLP also isolates ignored hidden rows.
            update = zero_invalid(update, valid)
        if not self.enabled:
            return update
        logits = self.mlp(torch.cat((normalized, update), dim=-1), valid=valid)
        gate = learned_gate_sigmoid(logits).repeat_interleave(self.dim // self.groups, dim=-1)
        return update * gate.to(update.dtype)


class ChannelAttention(nn.Module):
    """ECA or MLP CA; pooling is FP32 across valid tokens only."""
    def __init__(self, dim: int, cfg: dict):
        super().__init__()
        self.enabled = cfg["enabled"]
        self.kind = cfg["type"]
        if not self.enabled:
            return
        if self.kind == "eca":
            k = cfg["kernel_size"]
            if k < 1 or k % 2 == 0:
                raise ValueError("ECA requires a positive odd kernel")
            self.conv = nn.Conv1d(1, 1, k, padding=(k-1)//2, bias=False)
            nn.init.zeros_(self.conv.weight)
        elif self.kind == "mlp":
            widths = cfg["hidden_dims"]
            if widths is None:
                widths = [max(1, dim // cfg["reduction"])] * (cfg["layers"] - 1)
            self.mlp = MLP(2 * dim, widths, dim, act=cfg["activation"])
        else:
            raise ValueError(f"unknown channel attention: {self.kind!r}")

    def forward(self, x, mask):
        if not self.enabled:
            return x
        if self.kind == "eca":
            mean = masked_mean(x, mask)
            logits = self.conv(mean[:, None, :]).squeeze(1)
        else:
            mean, std = masked_mean_std(x, mask)
            # An all-padding sample has no channel-gated token. Its pooled
            # zeros still pass learned biases unless the hidden rows are
            # masked before activation.
            logits = self.mlp(torch.cat((mean, std), dim=-1), valid=mask.any(dim=-1))
        with fp32(x):
            gate = 2 * learned_gate_sigmoid(logits.float())
            output = zero_invalid(x.float(), mask) * gate[:, None, :]
        return zero_invalid(output.to(x.dtype), mask)
