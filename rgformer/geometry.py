"""Differentiable FP32 plate geometry (DESIGN §1.1, §4.1–4.3, §5.2).

The reference reader preserves its original float64 arrays separately for
CPU evaluation. No geometry is clipped to a scan bounding box.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import torch
from torch.nn import functional as F

from .components import (fp32_softplus, _repair_selected_product_sum,
                         _stored_fp32_nonzero, _SelectedGradientValues)
from ._fp32_words import (_two_sum, _mantissa_product_parts, add_words, sum_words,
                          _exact_six_product_sum, _accumulate_fp32_products,
                          _carry_product_digits, _radix_magnitude,
                          _unsigned_radix_product, _round_signed_std_ratio,
                          _round_fp32_radix)
from .numeric_contract import require_fp32_scalar

EPS = 1e-6


def _scaled_norm_parts(x: torch.Tensor):
    """FP32 numerical units and scaled Euclidean length, trailing dim kept."""
    # The scale is a choice of units, not a geometric parameter. Its
    # derivative cancels in the exact homogeneous norm.
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(
        torch.finfo(torch.float32).tiny)
    scaled = x / scale
    length = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    return scale, scaled, length


def _norm_direction(scaled: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    # A real zero vector uses the same zero subgradient as vector_norm.
    # Do not turn non-finite lengths into zero or hide invalid coordinates.
    zero = length == 0
    return (scaled / length.masked_fill(zero, 1)).masked_fill(zero, 0)


def _norm_vjp(x: torch.Tensor, scale: torch.Tensor, scaled: torch.Tensor,
              length: torch.Tensor, upstream: torch.Tensor) -> torch.Tensor:
    """Compute g*x/||x|| without prematurely rounding a tiny direction.

    The normal direction is bounded and is the inexpensive numerical
    expression for ordinary components. A nonzero component of a very
    anisotropic vector can, however, have a subnormal (even rounded-to-zero)
    direction. Its product with g can still be representable. On those
    lanes combine the original component, g and the forward units in
    mantissa/exponent form before rounding the final FP32 gradient.
    """
    direction = _norm_direction(scaled, length)
    normal = upstream * direction
    # Preserve the existing zero-vector convention and the propagation
    # of genuinely non-finite operands. Only finite nonzero components
    # with a subnormal direction need the alternate expression.
    finite_row = ((length > 0) & torch.isfinite(length)
                  & torch.isfinite(scale) & torch.isfinite(upstream))
    recover = (finite_row & (x != 0)
               & (direction.abs() < torch.finfo(torch.float32).tiny))
    active = recover.any(dim=-1, keepdim=True)

    # Decompose the shared per-vector units and upstream once, not once
    # per component. Inactive rows use finite neutral values, including
    # when another row in the same batch has non-finite geometry.
    xm, xe = torch.frexp(x.masked_fill(~recover, 0.0))
    gm, ge = torch.frexp(upstream.masked_fill(~active, 0.0))
    sm, se = torch.frexp(scale.masked_fill(~active, 1.0))
    safe_length = length.masked_fill(~active, 1.0)
    mantissa = (xm * gm) / (sm * safe_length)
    exponent = (xe + ge - se).masked_fill(~recover, 0)
    # For a tiny direction and finite g the final magnitude is bounded
    # by a few units. Split the exponent so ldexp does not first round
    # a subnormal power of two; only the final product may be subnormal.
    tail = exponent.clamp(-126, 0)
    recovered = torch.ldexp(torch.ldexp(mantissa, exponent - tail), tail)
    return torch.where(recover, recovered, normal)


def _norm_jvp(x, dx, half_units=None):
    """Apply the Euclidean derivative in the selected forward units.

    Keep the ordinary analytic graph. For finite, risky rows, accumulate
    C=sum(x_i*dx_i) and Q=sum(x_i*x_i) from the original FP32 words.
    The derivative in minsub units is C/sqrt(Q), or C/(2*sqrt(Q))
    for the packed half-unit result. Compare squared integer midpoints
    directly, avoiding an overflowing dot, rounded direction components,
    premature halving, or an independently rounded numerator/norm.
    """
    scale, scaled, length = _scaled_norm_parts(x)
    # The VJP kernel accepts one upstream per component here, preserving
    # representable products of even very small unit-vector components.
    terms = _norm_vjp(x, scale, scaled, length, dx)
    if half_units is not None:
        terms = torch.where(half_units, terms * 0.5, terms)
    ordinary = terms.sum(-1, keepdim=True)
    with torch.no_grad():
        info = torch.finfo(torch.float32)
        mass = terms.detach().abs().sum(-1, keepdim=True)
        magnitude = ordinary.detach().abs()
        stored_x = _stored_fp32_nonzero(x)
        active = stored_x & _stored_fp32_nonzero(dx)
        finite = (torch.isfinite(x).all(-1, keepdim=True)
                  & torch.isfinite(dx).all(-1, keepdim=True))
        tiny_term = (active & (terms.detach().abs() <= info.tiny)).any(-1, keepdim=True)
        candidates = (finite & stored_x.any(-1, keepdim=True)
                      & (tiny_term | ~torch.isfinite(mass)
                         | ~torch.isfinite(magnitude)
                         | ((mass > 0) & (magnitude <= mass / 3))
                         | (magnitude >= 2.0 ** 127)
                         | ((length == 0) & active.any(-1, keepdim=True))))
        ids = candidates.reshape(-1).nonzero(as_tuple=True)[0]
        if not ids.numel():
            return ordinary

        # 21 limbs in units of 2**-298 allow the full finite FP32
        # product range and an int64-sized vector length. Split both rows
        # and terms; do not flatten a noncontiguous expanded input bank.
        width = x.shape[-1]
        budget = 65536
        values = []
        for block in ids.split(max(1, min(4096, budget // width))):
            ix = (torch.unravel_index(block, x.shape[:-1])
                  if x.ndim > 1 else None)
            q = torch.zeros((block.numel(), 21), dtype=torch.int64, device=x.device)
            c = torch.zeros_like(q)
            for start in range(0, width, max(1, budget // block.numel())):
                stop = start + max(1, budget // block.numel())
                av = (x[ix + (slice(start, stop),)] if ix is not None
                      else x[None, start:stop])
                dv = (dx[ix + (slice(start, stop),)] if ix is not None
                      else dx[None, start:stop])
                _accumulate_fp32_products(q, av, av)
                _accumulate_fp32_products(c, av, dv)
                _carry_product_digits(q)
                _carry_product_digits(c)
            qm, _ = _radix_magnitude(q)
            cm, negative = _radix_magnitude(c)
            # The midpoint helper rounds sqrt(N/D)/2 in minsub units.
            # Double C only for the full-unit output, *before* squaring.
            if half_units is None:
                twice = cm * 2
            else:
                packed = half_units.reshape(-1).index_select(0, block)
                twice = torch.where(packed[:, None], cm, cm * 2)
            _carry_product_digits(twice)
            numerator = _unsigned_radix_product(twice, twice)
            seed = ordinary.detach().reshape(-1).index_select(0, block)
            # All candidate rows contain at least one nonzero finite x,
            # hence Q>0 in the exact integer representation.
            values.append(_round_signed_std_ratio(numerator, qm, negative, seed))
    return _SelectedGradientValues.apply(ordinary, ids, torch.cat(values))


def _needs_spatial_ad(x):
    return ((torch.is_grad_enabled() and x.requires_grad)
            or torch.autograd.forward_ad.unpack_dual(x).tangent is not None)


class _SpatialNorm(torch.autograd.Function):
    """Scaled FP32 forward with a scale-independent Euclidean VJP.

    Differentiating scale * norm(x / scale) through ordinary FP32
    intermediates first multiplies the incoming gradient by scale, then
    divides by scale. That intermediate may underflow or overflow even
    when every final gradient component is representable. Differentiating
    the amax scale additionally creates a numerical cancellation on its
    winning component. Instead apply the exact derivative g * x / ||x||
    via the already scaled, bounded direction, recovering very small\n    nonzero directional components before the final product is rounded.\n    No FP64 network path,
    gradient clipping, or additional epsilon in the norm.
    """

    @staticmethod
    def forward(ctx, x):
        scale, scaled, length = _scaled_norm_parts(x)
        ctx.save_for_backward(x, scale, scaled, length)
        ctx.save_for_forward(x)
        return length * scale

    @staticmethod
    def backward(ctx, grad_output):
        x, scale, scaled, length = ctx.saved_tensors
        with torch.autocast(device_type=x.device.type, enabled=False):
            # Saved intermediates from custom forward do not carry an
            # autograd graph. Recompute only for higher-order derivatives,
            # so ordinary training reuses the forward numerical units.
            if torch.is_grad_enabled():
                scale, scaled, length = _scaled_norm_parts(x)
            return _norm_vjp(x, scale, scaled, length, grad_output)

    @staticmethod
    def jvp(ctx, dx):
        (x,) = ctx.saved_tensors
        with torch.autocast(device_type=x.device.type, enabled=False):
            return _norm_jvp(x, dx)


def spatial_norm(delta: torch.Tensor, *, keepdim: bool = False) -> torch.Tensor:
    """FP32 Euclidean norm and stable first derivative along the last axis.

    Scale before vector_norm to avoid unnecessary squared-component
    under/overflow. For a differentiable input, use the homogeneous norm's
    analytic VJP rather than backpropagating through the scale arithmetic.
    Zero vectors have zero gradient. Subnormal directions are combined\n    with the upstream gradient before final rounding. Actual FP32 input\n    and result limits still apply; non-finite forward values remain visible.
    This does not replace the configured cdist/topk neighbor selection.
    """
    with torch.autocast(device_type=delta.device.type, enabled=False):
        x = delta.float()
        if _needs_spatial_ad(x):
            result = _SpatialNorm.apply(x)
        else:
            scale, _, length = _scaled_norm_parts(x)
            result = length * scale
        return result if keepdim else result.squeeze(-1)



def _norm_with_half_units(scale, length):
    """Keep an overflowing finite norm in half units, not as a saturated value."""
    ordinary = length * scale
    # With finite x and three components, length <= sqrt(3) (up to
    # rounding), so half the norm fits even if the actual norm does not.
    # Nonfinite input must not be disguised as an extended finite distance.
    half_units = (torch.isposinf(ordinary) & torch.isfinite(scale)
                  & torch.isfinite(length))
    value = torch.where(half_units, length * (scale * 0.5), ordinary)
    return value, half_units


class _SpatialNormHalfUnits(torch.autograd.Function):
    """Per-vector numerical units for a downstream range-safe reduction."""

    @staticmethod
    def forward(ctx, x):
        scale, scaled, length = _scaled_norm_parts(x)
        value, half_units = _norm_with_half_units(scale, length)
        ctx.save_for_backward(x, scale, scaled, length, half_units)
        ctx.save_for_forward(x, half_units)
        ctx.mark_non_differentiable(half_units)
        return value, half_units

    @staticmethod
    def backward(ctx, grad_output, _grad_units):
        x, scale, scaled, length, half_units = ctx.saved_tensors
        with torch.autocast(device_type=x.device.type, enabled=False):
            if torch.is_grad_enabled():
                scale, scaled, length = _scaled_norm_parts(x)
            # Use the original components, including tiny directions that
            # could disappear if the actual input vector were halved.
            upstream = torch.where(half_units, grad_output * 0.5, grad_output)
            return _norm_vjp(x, scale, scaled, length, upstream)

    @staticmethod
    def jvp(ctx, dx):
        x, half_units = ctx.saved_tensors
        with torch.autocast(device_type=x.device.type, enabled=False):
            return _norm_jvp(x, dx, half_units), None


def spatial_norm_half_units(delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 3D norm, with a bool identifying exceptional half-unit results.

    Only a finite vector whose original norm overflows uses half units.
    The caller must restore the units in its reduction; these packed
    values are not standalone physical distances. The ordinary public
    spatial_norm contract, neighbor selection and other callers are unchanged.
    """
    if delta.shape[-1] != 3:
        raise ValueError("half-unit spatial norm requires three components")
    with torch.autocast(device_type=delta.device.type, enabled=False):
        x = delta.float()
        if _needs_spatial_ad(x):
            value, half_units = _SpatialNormHalfUnits.apply(x)
        else:
            scale, _, length = _scaled_norm_parts(x)
            value, half_units = _norm_with_half_units(scale, length)
        return value.squeeze(-1), half_units.squeeze(-1)


def _validate_floor(size_floor: float) -> None:
    require_fp32_scalar(size_floor, "size_floor", positive=True)
MIDPLANE_CORNER_SIGNS = ((-1, -1), (1, -1), (1, 1), (-1, 1))
D4_PERMUTATIONS = tuple(
    tuple((start + direction * k) % 4 for k in range(4))
    for direction in (1, -1) for start in range(4)
)


@dataclass(frozen=True)
class Plate:
    center: torch.Tensor
    rotation: torch.Tensor
    extent: torch.Tensor
    thickness: torch.Tensor

    @classmethod
    def from_mapping(cls, value: Mapping[str, torch.Tensor]) -> Plate:
        return cls(*(value[k] for k in ("center", "rotation", "extent", "thickness")))

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {k: getattr(self, k) for k in ("center", "rotation", "extent", "thickness")}

    def to(self, device, *, non_blocking=False) -> Plate:
        return Plate(*(x.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
                       for x in self.as_dict().values()))

    def validate_shapes(self) -> None:
        if self.center.ndim != 2 or self.center.shape[-1] != 3:
            raise ValueError("plate center must have shape [N,3]")
        n = self.center.shape[0]
        if (self.rotation.shape != (n, 3, 3) or self.extent.shape != (n, 2)
                or self.thickness.shape != (n, 1)):
            raise ValueError("invalid plate tensor shapes")
        if any(v.device != self.center.device or v.dtype != torch.float32
               for v in self.as_dict().values()):
            raise ValueError("plate parameters must be FP32 on one device")


def _add_binary_terms(left, le, right, re):
    """Add two signed mantissa/exponent terms without materializing their scale.

    Zero terms must not select the numerical units of a nonzero term.
    An inactive zero mantissa can have an arbitrary larger exponent;
    bound its shift to avoid 0 * inf. Ordinary shifts also retain the
    differentiable zero terms needed for higher-order derivatives.
    """
    common = torch.maximum(torch.where(left != 0, le, re),
                           torch.where(right != 0, re, le))
    a = torch.ldexp(left, (le - common).clamp_max(126))
    b = torch.ldexp(right, (re - common).clamp_max(126))
    return a + b, common


def _unitize_binary_determinant(a, b, ab_e, c, d, cd_e):
    """Difference of two mantissa products in common binary units.

    Do not materialize g_i*x_j or x_i*g_j in physical units: either
    can overflow or underflow although the final tangent is representable.
    In the near-radial region the rounded mantissa products themselves
    may agree, losing the determinant even in these scaled units.
    Recover the two product tails before multiplication by x_j.

    The returned exponent and the ordinary differentiable expression
    retain _add_binary_terms' handling of zero factors. In the selected
    region only the numerical value is corrected, not the bilinear VJP.
    """
    ab, cd = a * b, c * d
    det, common = _add_binary_terms(ab, ab_e, -cd, cd_e)
    with torch.no_grad():
        # Nonzero frexp mantissas have magnitude in [1/2, 1), so close
        # products can differ by at most two in their physical exponent.
        # Bound the inactive shifts as well; avoid scaling the original
        # raw inputs and keep all selected factors normal.
        sa, sc = ab_e - common, cd_e - common
        aa = torch.ldexp(a, sa.clamp(-2, 0))
        cc = torch.ldexp(c, sc.clamp(-2, 0))
        p, q = aa * b, cc * d
        ap, aq = p.abs(), q.abs()
        smaller = torch.minimum(ap, aq)
        near = ((sa >= -2) & (sa <= 0) & (sc >= -2) & (sc <= 0)
                & (smaller > 0)
                & (torch.signbit(p) == torch.signbit(q))
                & ((ap - aq).abs() <= smaller))
        # Reuse the same FP32 TwoProduct implementation as the cross
        # and corner paths. Its result is in the common *mantissa*
        # units, not the potentially extreme physical product units.
        recovered = _recover_product_pair(
            torch.stack((aa, cc), -1), torch.stack((b, d), -1), near, True)
    if torch.is_grad_enabled() and det.requires_grad:
        # Near lanes contain only finite small mantissas. The live zero
        # retains the original first and higher derivatives without
        # differentiating numerical masks, frexp tails or rounding.
        live = det.masked_fill(~near, 0.0)
        recovered = recovered + (live - live.detach())
    return torch.where(near, recovered, det), common


def _unitize_vjp(x, units, length, grad):
    """Three-dimensional tangent projection, with original FP32 components.

    For nonzero x the i-th derivative is

        sum_{j != i} x_j * (g_i*x_j - g_j*x_i) / ||x||**3.

    The pair form avoids subtracting the full radial component from g_i.
    In particular, the winning axis retains the contribution of tiny
    transverse components even if x_j/units rounded to zero in forward.
    Keep the two pair contributions in binary units until their sum is
    divided by the scaled norm. This also avoids a large, unrepresentable
    intermediate derivative of the arbitrary forward units. Only the
    final component is rounded at its actual exponent.
    """
    finite = (torch.isfinite(x).all(dim=-1, keepdim=True)
              & torch.isfinite(grad).all(dim=-1, keepdim=True)
              & torch.isfinite(length) & (length > 0)
              & torch.isfinite(units) & (units > 0))
    # Non-finite rows use the ordinary projection to preserve invalid
    # arithmetic; keep them out of the exponent decomposition.
    xm, xe = torch.frexp(x.masked_fill(~finite, 0))
    gm, ge = torch.frexp(grad.masked_fill(~finite, 0))
    dm, de = torch.frexp(units.masked_fill(~finite, 1))
    norm = dm * length.masked_fill(~finite, 1)

    # The two cyclic neighbors of each component are exactly j != i.
    # Their mantissas/exponents are paired, not a full 3x3 Jacobian.
    def neighbors(t):
        return torch.stack((t.roll(1, dims=-1), t.roll(-1, dims=-1)), dim=-1)

    mj, ej = neighbors(xm), neighbors(xe)
    gj, gje = neighbors(gm), neighbors(ge)
    det, det_e = _unitize_binary_determinant(
        gm.unsqueeze(-1), mj, ge.unsqueeze(-1) + ej,
        xm.unsqueeze(-1), gj, xe.unsqueeze(-1) + gje,
    )
    terms, terms_e = det * mj, det_e + ej
    numerator, exponent = _add_binary_terms(
        terms[..., 0], terms_e[..., 0], terms[..., 1], terms_e[..., 1],
    )
    # ||x|| = norm * 2**de. norm stays in ordinary FP32 range.
    mantissa, shift = torch.frexp(numerator / (norm * norm * norm))
    exponent = exponent - 3 * de + shift
    # ldexp can overflow an intermediate power of two, or round it to
    # zero, before multiplying by the mantissa. Split at normal powers.
    tail = exponent.clamp(-126, 126)
    head = exponent - tail
    head = torch.where(mantissa == 0, head.clamp(-126, 126), head)
    tangent = torch.ldexp(torch.ldexp(mantissa, head), tail)

    bad_x = x.masked_fill(finite, 0)
    bad_g = grad.masked_fill(finite, 0)
    bad_units = units.masked_fill(finite, 1)
    bad_length = length.masked_fill(finite, 1)
    bad_u = (bad_x / bad_units) / bad_length
    bad = (bad_g - bad_u * (bad_g * bad_u).sum(-1, keepdim=True))
    bad = (bad / bad_length) / bad_units
    return torch.where(finite, tangent, bad)


class _ScaledUnitize(torch.autograd.Function):
    """Original scaled forward, analytic tangent VJP in the input units."""

    @staticmethod
    def forward(ctx, x, units, safe):
        length = torch.linalg.vector_norm(safe, dim=-1, keepdim=True)
        ctx.save_for_backward(x, units, length)
        ctx.save_for_forward(x, units, length)
        return safe / length

    @staticmethod
    def backward(ctx, grad_output):
        x, units, length = ctx.saved_tensors
        with torch.autocast(device_type=x.device.type, enabled=False):
            if torch.is_grad_enabled():
                # Forward intermediates are detached inside custom autograd.
                # Recompute the norm for ordinary higher-order derivatives.
                length = torch.linalg.vector_norm(x / units, dim=-1, keepdim=True)
            return _unitize_vjp(x, units, length, grad_output), None, None

    @staticmethod
    def jvp(ctx, dx, _dunits, _dsafe):
        x, units, length = ctx.saved_tensors
        with torch.autocast(device_type=x.device.type, enabled=False):
            # The normalization Jacobian is symmetric. Use the same
            # original-component tangent projection, not derivatives of
            # the detached scale or the rounded normalized output.
            if torch.is_grad_enabled():
                length = torch.linalg.vector_norm(x / units, dim=-1, keepdim=True)
            return _unitize_vjp(x, units, length, dx)


def _safe_unitize(x: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    # Preserve the DESIGN's scale, strict epsilon test and fallback axis.
    # The units and discrete fallback choice are numerical, not learned
    # geometry. The analytic VJP acts directly on the selected input.
    with torch.no_grad():
        # no_grad disables reverse AD only. Strip duals from the
        # numerical units and the discrete branch decision as well.
        primal = x.detach()
        d = primal.abs().amax(dim=-1, keepdim=True).clamp_min(EPS)
        y = primal / d
        small = torch.linalg.vector_norm(y, dim=-1, keepdim=True) < EPS / d
        safe = torch.where(small, fallback.detach(), y)
    if (torch.is_grad_enabled() and (x.requires_grad or fallback.requires_grad)
            or torch.autograd.forward_ad.unpack_dual(x).tangent is not None
            or torch.autograd.forward_ad.unpack_dual(fallback).tangent is not None):
        selected = torch.where(small, fallback, x)
        units = d.masked_fill(small, 1)
        return _ScaledUnitize.apply(selected, units, safe)
    return safe / torch.linalg.vector_norm(safe, dim=-1, keepdim=True)


def rotation_6d_to_matrix(raw: torch.Tensor) -> torch.Tensor:
    """Columns are u, v, n; ties in fallback axes are resolved x/y/z."""
    if raw.ndim < 1 or raw.shape[-1] != 6:
        raise ValueError("rotation raw must end in six components")
    with torch.autocast(device_type=raw.device.type, enabled=False):
        raw = raw.float()
        a, b = raw[..., :3], raw[..., 3:]
        x_axis = torch.zeros_like(a)
        x_axis[..., 0] = 1
        u = _safe_unitize(a, x_axis)
        # argmin returns the first occurrence. For non-finite raw input, the
        # outer guard checks raw; parameterization must not throw on an
        # otherwise unused terminal geometry candidate.
        axis = F.one_hot(u.abs().argmin(dim=-1), num_classes=3).to(u.dtype)
        bhat = _safe_unitize(b, axis)
        # The first cross is solely a discrete fallback decision. In the
        # differentiable path recompute with the selected b, as before.
        # This keeps the unselected direction out of the live cross VJP.
        with torch.no_grad():
            q = _rotation_cross(u.detach(), bhat.detach())
            parallel = torch.linalg.vector_norm(q, dim=-1, keepdim=True) < EPS
        bhat = torch.where(parallel, axis, bhat)
        q = _rotation_cross(u, bhat)
        # For a finite u, selecting the least-parallel coordinate axis makes
        # the recomputed cross product nondegenerate.
        n0 = _safe_unitize(q, axis)
        v = _safe_unitize(_rotation_cross(n0, u), axis)
        n = _rotation_cross(u, v)
        return torch.stack((u, v, n), dim=-1)


def positive_size(raw: torch.Tensor, size_floor: float) -> torch.Tensor:
    _validate_floor(size_floor)
    with torch.autocast(device_type=raw.device.type, enabled=False):
        return fp32_softplus(raw) + size_floor


def size_initial_bias(size: torch.Tensor, size_floor: float) -> torch.Tensor:
    """Stable inverse Softplus with the specified floor-relative bias."""
    _validate_floor(size_floor)
    with torch.autocast(device_type=size.device.type, enabled=False):
        size = size.float()
        if not bool(torch.isfinite(size).all() & (size > 0).all()):
            raise ValueError("initial sizes must be finite and positive")
        x = (size - size_floor).clamp_min(size_floor)
        return x + torch.log(-torch.expm1(-x))


def parameterize_plate(raw: torch.Tensor, size_floor: float) -> Plate:
    """Raw order: center3, rotation a/b6, extent2, thickness1.

    Keep raw in the caller for the finite guard; terminal geometry is unused.
    """
    if raw.ndim != 2 or raw.shape[-1] != 12:
        raise ValueError("geometry_raw must be [B,12]")
    with torch.autocast(device_type=raw.device.type, enabled=False):
        raw = raw.float()
        return Plate(raw[:, :3], rotation_6d_to_matrix(raw[:, 3:9]),
                     positive_size(raw[:, 9:11], size_floor),
                     positive_size(raw[:, 11:12], size_floor))


def stack_plates(plates: Sequence[Plate]) -> Plate:
    """Concatenate ADD results along plate dimension without detaching."""
    if not plates:
        raise ValueError("stack_plates requires at least one plate")
    return Plate(*(torch.cat([getattr(p, key) for p in plates], dim=0)
                   for key in ("center", "rotation", "extent", "thickness")))


def take_plates(plates: Plate, indices: torch.Tensor) -> Plate:
    return Plate(*(value[indices] for value in plates.as_dict().values()))


def local_to_world(plate: Plate, points: torch.Tensor) -> torch.Tensor:
    """Local points [...,K,3] to world; R stores column axes."""
    with torch.autocast(device_type=points.device.type, enabled=False):
        return points.float() @ plate.rotation.float().transpose(-1, -2) + plate.center.float().unsqueeze(-2)


def world_to_local(plate: Plate, points: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=points.device.type, enabled=False):
        return (points.float() - plate.center.float().unsqueeze(-2)) @ plate.rotation.float()


def _recover_product_pair(left: torch.Tensor, right: torch.Tensor,
                          active: torch.Tensor, subtract: bool | torch.Tensor):
    """Recover a cancelling pair of finite normal products in common units.

    The final dimension of left/right indexes the two products. `active`
    identifies their close-magnitude cancellation, not a learned mask.
    `subtract` may be a fixed operation or a per-coordinate choice. Inactive
    lanes are neutralized before the exponent/TwoProduct arithmetic.
    """
    mask = active[..., None]
    high, low, exponent = _mantissa_product_parts(
        torch.where(mask, left, 0.0), right.masked_fill(~mask, 0.0))
    common = exponent.amax(-1)
    shift = exponent - common[..., None]
    hi0, hi1 = torch.ldexp(high, shift).unbind(-1)
    lo0, lo1 = torch.ldexp(low, shift).unbind(-1)
    if isinstance(subtract, bool):
        if subtract:
            hi1, lo1 = -hi1, -lo1
    else:
        hi1 = torch.where(subtract, -hi1, hi1)
        lo1 = torch.where(subtract, -lo1, lo1)
    # High terms in the selected region have a close, opposing magnitude.
    # Add their exact subtraction to the low-part difference before one
    # restoration of the original scale.
    mantissa = (hi0 + hi1) + (lo0 + lo1)
    outer = common.clamp(-126, 126)
    return torch.ldexp(torch.ldexp(mantissa, common - outer), outer)


@torch.no_grad()
def spatial_squared_distance_key(points: torch.Tensor, centers: torch.Tensor,
                                 power: torch.Tensor):
    """Two-word FP32 squared-distance key in shared per-group binary units.

    Used to order close candidates in the static spatial sampler and
    close positive-distance groups in static KNN. ``power`` is a
    common frexp exponent for the group's displacement scale (from the
    largest candidate displacement in sampling, or the common positive
    rounded distance scale in KNN). Every candidate uses the SAME units; returning
    a single rounded squared norm would recreate the original false tie.

    TwoSum retains the low part of the subtraction from the stored FP32
    grid center. TwoProduct retains the three square tails. The final
    normalized high/low pair can be compared lexicographically without
    converting either word to FP64. Sorting the absolute components (and
    their signed corrections) makes axis permutations use the same sum
    order. This is a compensated key, not arbitrary precision arithmetic.
    """
    with torch.autocast(device_type=points.device.type, enabled=False):
        delta, tail = _two_sum(points.float(), -centers.float())
        shift = -power[..., None]
        outer = shift.clamp(-126, 126)

        def scaled(value):
            return torch.ldexp(torch.ldexp(value, outer), shift - outer)

        d = scaled(delta)
        e = scaled(tail)
        # Use a canonical positive coordinate representation, including
        # the sign of the low word when the rounded coordinate is negative.
        negative = torch.signbit(d)
        e = torch.where(negative, -e, e)
        d = d.abs()
        order = e.argsort(dim=-1, stable=True)
        order = order.gather(-1, d.gather(-1, order).argsort(dim=-1, stable=True))
        d, e = d.gather(-1, order), e.gather(-1, order)

        def product_parts(left, right):
            mantissa, remainder, exponent = _mantissa_product_parts(left, right)
            outer = exponent.clamp(-126, 126)
            return (torch.ldexp(torch.ldexp(mantissa, exponent - outer), outer),
                    torch.ldexp(torch.ldexp(remainder, exponent - outer), outer))

        square, square_tail = product_parts(d, d)
        # (d+e)^2 = d^2 + 2*d*e + e^2. Keep subtraction and product
        # corrections separate until the final compensated sum. The cross
        # term is already small, but its product rounding can still matter
        # in a two-word comparison.
        cross, cross_tail = product_parts(2.0 * d, e)
        tiny_square = e.square()
        h0, h1, h2 = square.unbind(-1)
        main, a0 = _two_sum(h0, h1)
        main, a1 = _two_sum(main, h2)
        terms = (*square_tail.unbind(-1), *cross.unbind(-1),
                 *cross_tail.unbind(-1), *tiny_square.unbind(-1), a0, a1)
        correction = torch.zeros_like(main)
        remainder = torch.zeros_like(main)
        for term in terms:
            correction, rounding = _two_sum(correction, term)
            remainder = remainder + rounding
        high, low = _two_sum(main, correction)
        high, low = _two_sum(high, low + remainder)
        return high, low


@torch.no_grad()
def spatial_distance_from_key(high: torch.Tensor, low: torch.Tensor,
                              power: torch.Tensor) -> torch.Tensor:
    """Restore a compensated static squared-distance key to physical FP32 units.

    Near KNN candidates share a binary unit in which their squared
    distances are ordinary finite numbers. The high word alone is
    insufficient near a square-root rounding boundary. Correct its root
    with the residual against the *two-word* square of that root, then
    restore the exponent in stages. This is a local FP32 refinement, not
    an arbitrary-precision or differentiable distance implementation.
    The caller rejects unsafe keys as a group; do not clamp a real norm.
    """
    with torch.autocast(device_type=high.device.type, enabled=False):
        h = high.float()
        valid = (h > 0) & torch.isfinite(h) & torch.isfinite(low)
        h = torch.where(valid, h, 1.0)
        l = low.float().masked_fill(~valid, 0)
        r = h.sqrt()
        main, tail, exponent = _mantissa_product_parts(r, r)
        square = torch.ldexp(main, exponent)
        square_tail = torch.ldexp(tail, exponent)
        correction = ((h - square) + (l - square_tail)) / (2.0 * r)
        refined = r + correction
        outer = power.clamp(-126, 126)
        distance = torch.ldexp(torch.ldexp(refined, power - outer), outer)
        return distance.masked_fill(~valid, float("nan"))


class _SpatialDotValue(torch.autograd.Function):
    """Select numerical dot values without a floating zero-add correction.

    Both branches represent the same bilinear map. In particular, adding
    a live zero to a corrected subnormal can flush it on some backends or
    lose its signed zero. Route the VJP to the live ordinary dot directly.
    No saved tensors or rounding metadata are needed in backward.
    """

    @staticmethod
    def forward(ctx, ordinary, corrected):
        return corrected

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def _recover_spatial_dot_candidates(a, b, products, ordinary, finite_mixed,
                                    finite_inputs, tiny_risk, tail):
    """Existing FP32 compensation on an already compacted block.

    Return both the bounded result and the mask that still requires the
    exact integer reduction. The caller owns candidate selection and
    compaction; no data-dependent host read is needed inside this block.
    """
    nonzero = (a != 0) & (b != 0)
    magnitude = products.abs()
    tiny = torch.finfo(torch.float32).tiny
    normal = (~nonzero) | (magnitude >= tiny)
    near = finite_mixed & normal.all(-1)
    # Include the potentially subnormal third product in the
    # exponent metadata. The original bounded compensation still
    # requires normal products; only exact leading cancellation
    # may use this extra candidate.
    active = finite_mixed[..., None] & nonzero
    high, low, exponent = _mantissa_product_parts(
        a.masked_fill(~active, 0.0), b.masked_fill(~active, 0.0))
    # A zero product cannot set the common units. Nonzero FP32
    # frexp product exponents lie strictly above -512.
    common = exponent.masked_fill(~active, -512).amax(-1)
    common = common.masked_fill(~finite_mixed, 0)
    shift = (exponent - common[..., None]).masked_fill(~active, 0)
    # Each exact product of FP32 frexp mantissas is a multiple
    # of 2**-48. Within this range even its smallest nonzero low
    # part stays normal in the common units.
    small = active & (shift < -78)
    near = near & ~small.any(-1)
    shift = shift.clamp(-78, 0)
    scaled_high = torch.ldexp(high, shift)
    scaled_low = torch.ldexp(low, shift)
    h0, h1, h2 = scaled_high.unbind(-1)
    l0, l1, l2 = scaled_low.unbind(-1)

    # A wide third term must never be scaled by the leading pair's
    # units before their cancellation. First prove that their
    # rounded high words are opposite, then inspect both low words.
    wide_pair = (finite_mixed & (small.sum(-1) == 1)
                 & (scaled_high.masked_fill(small, 0.0).sum(-1) == 0))
    pair_value = scaled_low.masked_fill(small, 0.0).sum(-1)
    wide_exact = wide_pair & (pair_value == 0)
    # Only one product survives exact cancellation. Its native
    # multiplication already rounded in physical units.
    wide_value = products.masked_fill(~small, 0.0).sum(-1)

    # Equal nonzero leading high words have mantissa exponents
    # differing by at most one. With equal exponents the product
    # tails are multiples of 2**-48 and their sum has magnitude
    # at most one high-word ULP (<= 2**-24). With adjacent
    # exponents the common high word is < 0.5 in magnitude;
    # the corresponding bounds are 2**-49 and 2**-25.
    # Consequently the two-tail sum fits exactly in FP32.
    # Its nonzero magnitude is >= 2**-49, while the third term
    # is < 2**-79 in these units. The latter cannot change the
    # rounding of an exactly representable normal residual.
    # Do not extend this proof to subnormal physical results.
    main, e0 = _two_sum(h0, h1)
    main, e1 = _two_sum(main, h2)
    # The main sum and these five corrections describe the
    # exact dot in the chosen units. Compensate the correction
    # itself to avoid reintroducing a zero after cancellation.
    correction, f0 = _two_sum(l0, l1)
    correction, f1 = _two_sum(correction, l2)
    correction, f2 = _two_sum(correction, e0)
    correction, f3 = _two_sum(correction, e1)
    value, f4 = _two_sum(main, correction)
    outer = common.clamp(-126, 126)
    rounded = value + ((f0 + f1) + (f2 + f3) + f4)
    recovered = torch.ldexp(torch.ldexp(rounded, common - outer), outer)
    pair_physical = torch.ldexp(
        torch.ldexp(pair_value, common - outer), outer)
    # Exclude the lowest normal boundary as well: a subnormal
    # exact residual could round upward to tiny during scaling.
    wide_residual = (wide_pair & (pair_value != 0)
                     & torch.isfinite(pair_physical)
                     & (pair_physical.abs() > torch.finfo(torch.float32).tiny))
    # An exact FP32 mantissa product has a quantum of at least
    # 2**(exponent-48). Above exponent -77, a nonzero sum of
    # such terms cannot be in the lowest normal binade or below.
    # Avoid an integer reduction for ordinary exact zero rows
    # with no such small quantum.
    small_lattice = (active & (exponent <= -77)).any(-1)
    exact_tail = torch.zeros_like(finite_mixed)
    if tail is not None:
        tail_nonzero = (a != 0) & (tail != 0)
        # EC-127's joint compensation is unchanged. Outside its
        # common-unit range, neither separate wide-pair recovery
        # may discard an additional low-word product.
        no_tail = torch.isfinite(tail).all(-1) & ~tail_nonzero.any(-1)
        wide_exact = wide_exact & no_tail
        wide_residual = wide_residual & no_tail
        joint = (near & torch.isfinite(tail).all(-1)
                 & tail_nonzero.any(-1))
        tail_active = joint[..., None] & tail_nonzero
        th, tl, te = _mantissa_product_parts(
            a.masked_fill(~tail_active, 0.0),
            tail.masked_fill(~tail_active, 0.0))
        ts = (te - common[..., None]).masked_fill(~tail_active, 0)
        # The coordinate low word cannot exceed its high word
        # for an ordinary finite subtraction. Keep the same safe
        # common-unit bound as the original product compensation.
        joint = joint & ((ts >= -78) & (ts <= 0)).all(-1)
        ts = ts.clamp(-78, 0)
        tail_h, tail_l = sum_words(torch.ldexp(th, ts), torch.ldexp(tl, ts))
        # Retain the low word of the original projection too. A
        # rounded high projection plus a rounded tail projection
        # could otherwise cancel to another false zero. Combine
        # the two compensated sums before restoring physical units.
        extra = torch.stack((f0, f1, f2, f3), dim=-1)
        eh, el = sum_words(extra, torch.zeros_like(extra))
        base_h, base_l = add_words(value, f4, eh, el)
        combined_h, combined_l = add_words(base_h, base_l, tail_h, tail_l)
        combined = torch.ldexp(torch.ldexp(combined_h + combined_l,
                                           common - outer), outer)
        joint_ok = joint & torch.isfinite(combined)
        recovered = torch.where(joint_ok, combined, recovered)
        # A real center-subtraction low word may be much smaller
        # than the leading products. Scaling it before cancellation
        # would discard it (or clamp it to the wrong units).
        # Unlike the no-tail wide-pair shortcuts, these rows need
        # one joint reduction of all six products. Only compact the
        # unsafe finite candidates; ordinary and bounded joint rows
        # keep their existing arithmetic and rounding.
        exact_tail = (finite_mixed & torch.isfinite(tail).all(-1)
                      & tail_nonzero.any(-1) & ~joint_ok
                      & torch.isfinite(a).all(-1)
                      & torch.isfinite(b).all(-1))
        small_lattice = small_lattice | (tail_active & (te <= -77)).any(-1)
    recovered = torch.where(wide_exact, wide_value, recovered)
    recovered = torch.where(wide_residual, pair_physical, recovered)
    selected = near | wide_exact | wide_residual
    # Scaling a compensated sum back to physical FP32 can itself
    # double round in the lowest binade. Use the original stored
    # products, not the rounded common-unit sum, at that boundary.
    tiny_result = selected & small_lattice & (recovered.abs() <= 2 * tiny)
    # A wide term rules out the common-unit compensation, but
    # equal leading high words are not necessary for severe
    # cancellation. If neither leading-pair shortcut proved a
    # safe result, reduce the original products together. Even
    # a term below the precision of the leading residual may
    # decide its nearest-even midpoint. In the tail case the
    # same reduction includes all three subtraction low words.
    wide_unresolved = (finite_mixed & small.any(-1)
                       & ~(wide_exact | wide_residual))
    exact_rows = exact_tail | (finite_inputs
                               & (tiny_risk | tiny_result | wide_unresolved))
    selected = selected | exact_rows
    return torch.where(selected, recovered, ordinary), exact_rows


def _dot_candidate_rows(value, ids, shape):
    """Gather flat row IDs without materializing a broadcasted input."""
    if value.shape == shape and value.is_contiguous():
        return value.view(-1, 3).index_select(0, ids)
    expanded = value.expand(shape)
    if len(shape) == 1:
        return expanded.unsqueeze(0).index_select(0, ids)
    return expanded[torch.unravel_index(ids, shape[:-1])]


def _stored_nonzero_fp32(value):
    # Bitwise detection is needed when native comparisons flush subnormals.
    return (value.contiguous().view(torch.int32) & 0x7fffffff) != 0


def _spatial_dot_direction(a, b, da, db, *, pairwise_sum=False):
    """Joint signed reduction of da*b + a*db on the live FP32 operands.

    The detached subtraction tail is primal rounding metadata only,
    matching the existing bilinear VJP. Restore selected finite products
    together, rather than rounding the two directional dots separately.
    """
    pairs = []
    if da is not None:
        pairs.append((da, b))
    if db is not None:
        pairs.append((a, db))
    if not pairs:
        return torch.zeros_like((a * b).sum(-1))
    products = [l * r for l, r in pairs]
    if len(products) == 2 and pairwise_sum:
        # Squared norms historically add both product directions per
        # coordinate before reducing the three coordinates. Keep that
        # native rounding order for ordinary lanes of that consumer.
        ordinary = (products[0] + products[1]).sum(-1)
    else:
        ordinary = products[0].sum(-1)
        if len(products) == 2:
            ordinary = ordinary + products[1].sum(-1)
    with torch.no_grad():
        mass = products[0].detach().abs().sum(-1)
        if len(products) == 2:
            mass = mass + products[1].detach().abs().sum(-1)
        result = ordinary.detach().abs()
        tiny = torch.finfo(torch.float32).tiny
        tiny_product = torch.zeros_like(result, dtype=torch.bool)
        for (l, r), product in zip(pairs, products):
            tiny_product |= (_stored_fp32_nonzero(l) & _stored_fp32_nonzero(r)
                             & (product.detach().abs() <= tiny)).any(-1)
        candidates = (tiny_product | ~torch.isfinite(mass)
                      | ~torch.isfinite(result)
                      | ((mass > 0) & (result <= mass / 3))
                      | (result >= 2.0 ** 127))
    # The shared selected-product operator expects a prefix with at least
    # one axis for unravel_index, including scalar public dot results.
    factors = tuple(v for pair in pairs for v in pair)
    if ordinary.ndim == 0:
        return _repair_selected_product_sum(
            ordinary[None], candidates[None],
            *(v.unsqueeze(0) for v in factors)).squeeze(0)
    return _repair_selected_product_sum(ordinary, candidates, *factors)


class _SpatialSquaredNormForwardAD(torch.autograd.Function):
    """Dual-only CGC squared norm: native value/VJP, joint signed JVP.

    The two directional product banks must be reduced together before
    rounding. Doubling an individual product can overflow even when the
    sum is finite; conversely each product may round to zero while their
    doubled sum is representable.
    """

    @staticmethod
    def forward(ctx, relative):
        ctx.save_for_backward(relative)
        ctx.save_for_forward(relative)
        ctx.set_materialize_grads(False)
        return (relative * relative).sum(-1)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None
        relative, = ctx.saved_tensors
        with torch.autocast(device_type=relative.device.type, enabled=False):
            # Match the original multiplication graph, not 2*x first:
            # saturated remote edges can receive an exactly zero VJP.
            term = grad_output.unsqueeze(-1) * relative
            return term + term

    @staticmethod
    def jvp(ctx, direction):
        relative, = ctx.saved_tensors
        with torch.autocast(device_type=relative.device.type, enabled=False):
            return _spatial_dot_direction(relative, relative, direction, direction,
                                          pairwise_sum=True)


def _spatial_squared_norm(relative: torch.Tensor) -> torch.Tensor:
    """FP32 three-axis squared distance, with stable live dual reduction."""
    with torch.autocast(device_type=relative.device.type, enabled=False):
        relative = relative.float()
        if torch.autograd.forward_ad.unpack_dual(relative).tangent is not None:
            return _SpatialSquaredNormForwardAD.apply(relative)
        # Do not route ordinary reverse training through a new Function.
        return (relative * relative).sum(-1)


class _SpatialDotForwardAD(torch.autograd.Function):
    """Dual-only entry; ordinary training retains its original dot graph."""

    @staticmethod
    def forward(ctx, a, b, tail):
        ctx.save_for_backward(a, b)
        ctx.save_for_forward(a, b)
        ctx.set_materialize_grads(False)
        return spatial_dot3(a, b, right_tail=tail)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None
        a, b = ctx.saved_tensors
        with torch.autocast(device_type=a.device.type, enabled=False):
            g = grad_output.unsqueeze(-1)
            ga = (g * b).sum_to_size(a.shape) if ctx.needs_input_grad[0] else None
            gb = (g * a).sum_to_size(b.shape) if ctx.needs_input_grad[1] else None
        return ga, gb, None

    @staticmethod
    def jvp(ctx, da, db, _dtail):
        a, b = ctx.saved_tensors
        with torch.autocast(device_type=a.device.type, enabled=False):
            return _spatial_dot_direction(a, b, da, db)


def spatial_dot3(left: torch.Tensor, right: torch.Tensor, *,
                 right_tail: torch.Tensor | None = None) -> torch.Tensor:
    """FP32 three-component dot, protecting finite near cancellation.

    The absolute normal projections used by the historical relation bias
    are sensitive to a wrong zero or sign: abs has a zero subgradient at
    zero and changes the sign of its derivative across it. A dot of
    stored FP32 geometry can have a nonzero residual even when the three
    separately rounded products sum to zero.

    Repair close, mixed-sign rows with normal finite products in shared
    binary units. TwoProduct gives the product tails; TwoSum also retains
    the rounding of the two additions and of the correction sum. Do not
    rescale physical coordinates or replace the dot's bilinear VJP.
    If the two leading exact products cancel and the third lies outside
    the shared working range, retain that third product in its original
    physical units. If only their rounded high words cancel, contract the
    two low words before restoring the normal physical residual. Their
    nonzero sum is exactly representable in the common units and the
    distant third product cannot change its normal FP32 rounding.
    Exact cancellation also covers a
    representable subnormal third product on backends with gradual
    underflow. A nonzero contribution from right_tail must not be dropped
    by these separate recoveries. For finite mixed-sign rows whose
    effective center tail cannot use the bounded joint compensation,
    reduce all six stored products exactly in device-local integer units
    and round once to FP32. Use that same reduction for finite rows
    with individually tiny products and a small or cancelling sum,
    even when the rounded products have lost every nonzero sign.
    For a selected compensated result near the subnormal boundary,
    also round directly if the product lattice can reach that range.
    Wide-span mixed rows not covered by either proven leading-pair
    shortcut also use the exact reduction. A distant term can break a
    rounding tie even when the leading products do not cancel exactly;
    dropping it or summing only the rounded leading products is unsafe.
    Other out-of-range rows and nonfinite arithmetic retain the
    original fallback. Screen ordinary rows before allocating the
    compensation workspace. Candidate IDs are gathered in bounded blocks,
    and exact reductions are compacted once across those blocks.

    ``right_tail`` is optional detached rounding metadata from the original
    subtraction of stored FP32 coordinates, not an additional live input.
    For selected cancellation lanes, incorporate its products in the same
    binary units before rounding the physical projection. The live right
    operand must still be connected to the original subtraction.
    """
    if right_tail is not None and right_tail.shape != right.shape:
        raise ValueError("spatial_dot3 right_tail must match right")
    if left.shape[-1] != 3 or right.shape[-1] != 3:
        raise ValueError("spatial_dot3 requires three-component vectors")
    with torch.autocast(device_type=left.device.type, enabled=False):
        a, b = left.float(), right.float()
        # no_grad alone does not disable forward AD. The center-difference
        # low word is rounding metadata and must not carry a tangent.
        right_tail = None if right_tail is None else right_tail.detach()
        if (torch.autograd.forward_ad.unpack_dual(a).tangent is not None
                or torch.autograd.forward_ad.unpack_dual(b).tangent is not None):
            return _SpatialDotForwardAD.apply(a, b, right_tail)
        products = a * b
        ordinary = products.sum(dim=-1)
        with torch.no_grad():
            magnitude = products.abs()
            tiny = torch.finfo(torch.float32).tiny
            finite_mixed = (torch.isfinite(products).all(-1)
                            & torch.isfinite(ordinary)
                            & (products > 0).any(-1)
                            & (products < 0).any(-1)
                            & (ordinary.abs() <= magnitude.amax(-1) * 0.5))
            # Preserve the EC-131 bit-level tiny-product and tail
            # screening even for rows with no rounded nonzero sign.
            stored_a = _stored_nonzero_fp32(a)
            tiny_product = (stored_a & _stored_nonzero_fp32(b)
                            & (magnitude <= tiny)).any(-1)
            small_sum = ordinary.abs() <= 4 * tiny
            tiny_risk = tiny_product & (finite_mixed | small_sum)
            finite_inputs = (torch.isfinite(a).all(-1) & torch.isfinite(b).all(-1)
                             & torch.isfinite(ordinary))
            tail = None if right_tail is None else right_tail.float()
            if tail is not None:
                tail_nonzero = (a != 0) & (tail != 0)
                stored_tail = stored_a & _stored_nonzero_fp32(tail)
                tiny_risk = tiny_risk | (stored_tail.any(-1) & small_sum)
                tiny_risk = tiny_risk | (finite_mixed
                                         & (stored_tail & ~tail_nonzero).any(-1))
                finite_inputs = finite_inputs & torch.isfinite(tail).all(-1)

            # Every bounded, wide or tail-only recovery in the previous
            # dense implementation required finite_mixed or tiny_risk.
            # Keep finite_mixed even with an invalid tail: the original
            # high-word-only branch could still apply in that case.
            candidates = finite_mixed | (finite_inputs & tiny_risk)
            ids = candidates.reshape(-1).nonzero(as_tuple=True)[0]
            if not ids.numel():
                return ordinary

            # Only the unavoidable ordinary values and screening masks
            # are full-prefix tensors. TwoProduct/TwoSum, their low words,
            # and integer limbs are bounded by the original 4096-row
            # exceptional-workspace granularity.
            shape = products.shape
            flat_products = products.reshape(-1, 3)
            flat_ordinary = ordinary.reshape(-1)
            mixed_flat = finite_mixed.reshape(-1)
            finite_flat = finite_inputs.reshape(-1)
            tiny_flat = tiny_risk.reshape(-1)
            corrected = flat_ordinary.clone()
            exact_mask = torch.empty_like(ids, dtype=torch.bool)
            for start in range(0, ids.numel(), 4096):
                block = ids[start:start + 4096]
                av = _dot_candidate_rows(a, block, shape)
                bv = _dot_candidate_rows(b, block, shape)
                tv = (_dot_candidate_rows(tail, block, shape)
                      if tail is not None else None)
                values, exact = _recover_spatial_dot_candidates(
                    av, bv, flat_products.index_select(0, block),
                    flat_ordinary.index_select(0, block),
                    mixed_flat.index_select(0, block),
                    finite_flat.index_select(0, block),
                    tiny_flat.index_select(0, block), tv)
                corrected.index_copy_(0, block, values)
                exact_mask[start:start + block.numel()] = exact

            # At most one more compaction for all exact rows, rather
            # than a data-dependent host synchronization per block.
            exact_ids = ids.index_select(
                0, exact_mask.nonzero(as_tuple=True)[0])
            for block in exact_ids.split(4096):
                if not block.numel():
                    continue
                av = _dot_candidate_rows(a, block, shape)
                bv = _dot_candidate_rows(b, block, shape)
                if tail is not None:
                    tv = _dot_candidate_rows(tail, block, shape)
                    av = torch.cat((av, av), dim=-1)
                    bv = torch.cat((bv, tv), dim=-1)
                corrected.index_copy_(0, block, _exact_six_product_sum(av, bv))
            corrected = corrected.reshape_as(ordinary)
        if torch.is_grad_enabled() and ordinary.requires_grad:
            return _SpatialDotValue.apply(ordinary, corrected)
        return corrected


def _cross_value(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Three-dimensional FP32 cross product with close determinants repaired.

    A native cross product may round the two products separately (or fuse
    only one). Near collinearity this error can dominate the small determinant
    and change the DESIGN's strict fallback decision. Use the same finite,
    normal product-pair compensation as the rotated rectangle corners.
    Retain native arithmetic for all other components, including nonfinite
    inputs and truly out-of-range products.
    """
    ordinary = torch.cross(a, b, dim=-1)
    # For component i, j=i+1 and k=i+2 (cyclic): a_j*b_k - a_k*b_j.
    left = torch.stack((a.roll(-1, -1), a.roll(1, -1)), dim=-1)
    right = torch.stack((b.roll(1, -1), b.roll(-1, -1)), dim=-1)
    p0, p1 = (left * right).unbind(-1)
    ap0, ap1 = p0.abs(), p1.abs()
    smaller = torch.minimum(ap0, ap1)
    near = (torch.isfinite(p0) & torch.isfinite(p1)
            & (torch.signbit(p0) == torch.signbit(p1))
            & (smaller >= torch.finfo(torch.float32).tiny)
            & ((ap0 - ap1).abs() <= smaller))
    recovered = _recover_product_pair(left, right, near, True)
    return torch.where(near, recovered, ordinary)


def _cross_direction(a, b, da, db):
    """Bilinear JVP with joint signed products before selected rounding.

    Each component is da_j*b_k - da_k*b_j + a_j*db_k - a_k*db_j.
    A separately rounded pair of crosses can lose the residual, form
    Inf-Inf or drop two half-subnormal contributions. Keep the ordinary
    analytic expression live; repair selected lanes from the stored
    factors using the shared bounded FP32 product accumulator.
    """
    factors = []
    products = []
    for left, right in ((da, b), (a, db)):
        if left is None or right is None:
            continue
        l = torch.stack((left.roll(-1, -1), -left.roll(1, -1)), -1)
        r = torch.stack((right.roll(1, -1), right.roll(-1, -1)), -1)
        factors.extend((l, r))
        products.append(l * r)
    if not products:
        return torch.zeros_like(a)
    ordinary = products[0].sum(-1)
    if len(products) == 2:
        ordinary = ordinary + products[1].sum(-1)
    # Metadata only: the exact accumulator rejects genuinely nonfinite
    # factors, retaining the ordinary result for those components.
    info = torch.finfo(torch.float32)
    with torch.no_grad():
        magnitude = torch.cat([p.detach().abs() for p in products], -1)
        mass = magnitude.sum(-1)
        result = ordinary.detach().abs()
        # A nonzero pair rounded to a subnormal/zero can affect the
        # final rounding even if another contribution is normal.
        tiny_product = torch.zeros_like(result, dtype=torch.bool)
        for l, r, p in zip(factors[::2], factors[1::2], products):
            # Stored-word nonzero also recognizes subnormals on FTZ
            # devices; actual nonfinite values are handled downstream.
            ln = _stored_fp32_nonzero(l)
            rn = _stored_fp32_nonzero(r)
            tiny_product |= (ln & rn & (p.detach().abs() < info.tiny)).any(-1)
        candidates = (tiny_product | ~torch.isfinite(mass)
                      | ~torch.isfinite(result)
                      | ((mass > 0) & (result <= mass / 3))
                      | (result >= 2.0 ** 127))
    return _repair_selected_product_sum(ordinary, candidates, *factors)


class _RotationCross(torch.autograd.Function):
    """Bilinear cross product; analytic VJP/JVP independent of rounding."""

    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        ctx.save_for_forward(a, b)
        ctx.set_materialize_grads(False)
        return _cross_value(a, b)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None
        a, b = ctx.saved_tensors
        with torch.autocast(device_type=a.device.type, enabled=False):
            # g·(da×b + a×db) = da·(b×g) + db·(g×a).
            # Reuse the compensated operation for finite cancelling VJPs;
            # apply recursively only through autograd when a higher
            # derivative is requested. No derivative of the numerical
            # selection or of the mantissa decomposition is introduced.
            da = _rotation_cross(b, grad_output) if ctx.needs_input_grad[0] else None
            db = _rotation_cross(grad_output, a) if ctx.needs_input_grad[1] else None
        return da, db

    @staticmethod
    def jvp(ctx, da, db):
        a, b = ctx.saved_tensors
        with torch.autocast(device_type=a.device.type, enabled=False):
            return _cross_direction(a, b, da, db)


def _rotation_cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Internal equal-shape FP32 vectors; all callers are inside the explicit
    # geometry FP32 context. The backward also enters that context.
    if (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad)
            or torch.autograd.forward_ad.unpack_dual(a).tangent is not None
            or torch.autograd.forward_ad.unpack_dual(b).tangent is not None):
        return _RotationCross.apply(a, b)
    return _cross_value(a, b)


def _corner_diagonals(half_extent: torch.Tensor, axes: torch.Tensor):
    """The two signed diagonals of the relative four-corner rectangle.

    For a normal finite near-cancellation, two rounded axis products can
    agree although the actual represented inputs give a nonzero
    residual. Recover their low parts in common binary units before
    rounding the cancelled diagonal. This protects real rotated
    rectangles at ordinary normalized scales, not only wide geometry.
    Ordinary components retain the FP32 two-product sum/difference.

    The numerical correction is graph-free; the derivative remains that
    of the original bilinear expression in the two extents and axes.
    Explicit signed pairs also give central symmetry and equivariance to
    signed axis exchange, independently of the chosen matmul precision.
    """
    half = half_extent[:, None, :]
    products = half * axes
    u, v = products.unbind(-1)
    plus, minus = u + v, u - v

    with torch.no_grad():
        au, av = u.abs(), v.abs()
        smaller = torch.minimum(au, av)
        # Both products must be finite and normal. In the close range the
        # subtraction of magnitudes is exact (Sterbenz); a signed diagonal
        # is the cancelling one, irrespective of which axis is listed first.
        near = (torch.isfinite(products).all(-1)
                & (smaller >= torch.finfo(torch.float32).tiny)
                & ((au - av).abs() <= smaller))
        opposite = torch.signbit(u) != torch.signbit(v)
        recovered = _recover_product_pair(half, axes, near, ~opposite)

    if torch.is_grad_enabled() and products.requires_grad:
        # Attach exactly the ordinary signed-product VJP (and its higher
        # derivatives). Subtract identical finite values, not a rounded
        # correction from the recovered answer. Inactive nonfinite lanes
        # must never enter the auxiliary zero-valued expression.
        live = torch.where(opposite, plus, minus).masked_fill(~near, 0.0)
        recovered = recovered + (live - live.detach())
    return (torch.where(near & opposite, recovered, plus),
            torch.where(near & ~opposite, recovered, minus))


def _midplane_corner_value(plate: Plate, relative: bool) -> torch.Tensor:
    plus, minus = _corner_diagonals(
        plate.extent.float() * 0.5, plate.rotation.float()[..., :, :2])
    corners = torch.stack((-plus, minus, plus, -minus), dim=-2)
    return corners if relative else corners + plate.center.float().unsqueeze(-2)


def _solid_corner_value(plate: Plate) -> torch.Tensor:
    middle = _midplane_corner_value(plate, False)
    offset = 0.5 * plate.thickness.float() * plate.rotation.float()[..., :, 2]
    return torch.cat((middle - offset.unsqueeze(-2),
                      middle + offset.unsqueeze(-2)), dim=-2)


# A local term budget, not a bound on total allocator use.
_CORNER_JVP_REPAIR_ITEMS = 65536


def _corner_direction(rotation, extent, thickness, dc, dr, de, dt,
                      relative, solid):
    """Analytic tangent of the signed physical corner coordinates.

    Work from the *full* stored extents and directions. For each coordinate
    the derivative is dc + 1/2 sum_j s_j (de_j R_j + e_j dR_j).
    The half-unit is applied only after the joint signed reduction, including
    dc for world coordinates. Selected finite factors are accumulated
    exactly in 2**-298 units, then rounded in 2**-299 physical units.
    Neither the primal corner repair nor its detached metadata is AD input.
    """
    signs = rotation.new_tensor(((-1., -1.), (1., -1.),
                                 (1., 1.), (-1., 1.)))
    axes = 3 if solid else 2
    if solid:
        signs = torch.cat((
            torch.cat((signs, -torch.ones_like(signs[:, :1])), -1),
            torch.cat((signs, torch.ones_like(signs[:, :1])), -1)), 0)
        extent = torch.cat((extent, thickness), -1)
    rotation = rotation[..., :axes]
    # A missing direction is not a tensor of zero factors: avoid inventing
    # zero*Inf for inputs which do not participate in the local derivative.
    if solid and (de is not None or dt is not None):
        # Separate missing in-plane/thickness directions below.
        sizes_and_directions = (
            (slice(0, 2), de), (slice(2, 3), dt))
    else:
        sizes_and_directions = ((slice(0, 2), de),)
    if relative:
        dc = None
    banks = []
    axis_terms = [None] * axes

    def add_bank(left, right, start, stop):
        # Inputs have shape [N,1,1,A] and [N,1,3,A]. Sign by
        # negation rather than multiplication to preserve tiny factor words.
        signed = torch.where(signs[None, :, None, start:stop] < 0,
                             -right, right)
        left, signed = torch.broadcast_tensors(left, signed)
        products = left * signed
        banks.append((left, signed, products))
        for j, term in enumerate(products.unbind(-1), start):
            axis_terms[j] = (term if axis_terms[j] is None
                             else axis_terms[j] + term)

    for sl, direction in sizes_and_directions:
        if direction is not None:
            add_bank(direction[:, None, None, :],
                     rotation[:, None, :, sl], sl.start, sl.stop)
    if dr is not None:
        add_bank(extent[:, None, None, :], dr[:, None, :, :axes], 0, axes)

    # Keep the in-plane pair tree invariant under a signed axis exchange.
    def add_optional(left, right):
        if left is None:
            return right
        if right is None:
            return left
        return left + right

    plane = add_optional(axis_terms[0], axis_terms[1])
    total = add_optional(plane, axis_terms[2]) if solid else plane
    if dc is not None:
        center = dc[:, None, :].expand(-1, signs.shape[0], -1)
    else:
        center = None
    if total is None:
        return (center if center is not None else
                rotation.new_zeros((rotation.shape[0], signs.shape[0], 3)))
    ordinary = add_optional(total * 0.5, center)

    # All arithmetic below is selection/rounding metadata only. An exact
    # signed sum includes twice dc before the final half-unit, but the
    # ordinary analytic path never doubles a representable center direction.
    with torch.no_grad():
        info = torch.finfo(torch.float32)
        mass = torch.zeros_like(ordinary)
        tiny_product = torch.zeros_like(ordinary, dtype=torch.bool)
        finite = torch.ones_like(tiny_product)
        for left, right, product in banks:
            mass = mass + product.detach().abs().sum(-1)
            tiny_product |= (_stored_fp32_nonzero(left)
                             & _stored_fp32_nonzero(right)
                             & (product.detach().abs() <= 2 * info.tiny)).any(-1)
            finite &= (torch.isfinite(left) & torch.isfinite(right)).all(-1)
        if center is not None:
            c = center.detach().unsqueeze(-1)
            two = torch.full((), 2., device=c.device, dtype=c.dtype).expand_as(c)
            banks.append((c, two, None))
            mass = mass + 2 * center.detach().abs()
            finite &= torch.isfinite(center)
        result = ordinary.detach().abs()
        # Compare the *physical* result with the numerator's mass/2.
        # Include every nonzero tiny product, early overflow and upper
        # binade, and near cancellation (including center/normal terms).
        risk = (tiny_product | ~torch.isfinite(mass)
                | ~torch.isfinite(result)
                | ((mass > 0) & (result <= mass / 6))
                | ((mass > 0) & (result <= info.tiny))
                | (result >= 2.0 ** 127))
        indices = (finite & risk).reshape(-1).nonzero(as_tuple=True)[0]
        if indices.numel() == 0:
            return ordinary
        terms = sum(left.shape[-1] for left, _, _ in banks)
        row_chunk = max(1, _CORNER_JVP_REPAIR_ITEMS // terms)
        values = []
        for start in range(0, indices.numel(), row_chunk):
            ids = indices[start:start + row_chunk]
            ix = torch.unravel_index(ids, ordinary.shape)
            digits = torch.zeros((ids.numel(), 21), device=rotation.device,
                                 dtype=torch.int64)
            for left, right, _ in banks:
                _accumulate_fp32_products(digits, left.detach()[ix],
                                          right.detach()[ix])
            values.append(_round_fp32_radix(digits, -299))
        repaired = torch.cat(values)
    # Ordinary live expression supplies reverse-on-forward mixed derivatives.
    return _SelectedGradientValues.apply(ordinary, indices, repaired)


class _CornerForwardAD(torch.autograd.Function):
    """Attach an analytic direction without replacing the original VJP.

    The first argument is the corner value computed from unpacked primals
    with its original reverse graph intact. No numerical recovery code
    sees a dual; the remaining inputs supply the independent corner JVP.
    """

    @staticmethod
    def forward(ctx, value, center, rotation, extent, thickness, relative, solid):
        ctx.save_for_forward(rotation, extent, thickness)
        ctx.set_materialize_grads(False)
        ctx.relative, ctx.solid = relative, solid
        return value.clone()

    @staticmethod
    def backward(ctx, grad_output):
        # Only the already-connected primal graph receives the VJP.
        return grad_output, None, None, None, None, None, None

    @staticmethod
    def jvp(ctx, _dvalue, dc, dr, de, dt, _relative, _solid):
        rotation, extent, thickness = ctx.saved_tensors
        with torch.autocast(device_type=rotation.device.type, enabled=False):
            return _corner_direction(rotation, extent, thickness, dc, dr, de, dt,
                                     ctx.relative, ctx.solid)


def _plate_corners(plate: Plate, *, relative: bool, solid: bool):
    # Preserve the original no-dual graph, including its compensation and
    # checkpoint VJP. Only participating geometry fields can select the
    # dual entry. Cast before unpacking so the FP32 precision boundary
    # applies consistently to the stored primal and tangent.
    fields = (plate.center, plate.rotation, plate.extent, plate.thickness)
    active = (not relative, True, True, solid)
    if not any(use and torch.autograd.forward_ad.unpack_dual(x).tangent is not None
               for use, x in zip(active, fields)):
        return (_solid_corner_value(plate) if solid else
                _midplane_corner_value(plate, relative))
    fields = tuple(x.float() for x in fields)
    primal = Plate(*(torch.autograd.forward_ad.unpack_dual(x).primal
                     for x in fields))
    value = (_solid_corner_value(primal) if solid else
             _midplane_corner_value(primal, relative))
    return _CornerForwardAD.apply(value, *fields, relative, solid)


def midplane_corners(plate: Plate, *, relative: bool = False) -> torch.Tensor:
    """[N,4,3], cyclic (-,-),(+,-),(+,+),(-,+)."""
    with torch.autocast(device_type=plate.center.device.type, enabled=False):
        return _plate_corners(plate, relative=relative, solid=False)


def solid_corners(plate: Plate) -> torch.Tensor:
    """[N,8,3]: cyclic four corners on -normal side, then +normal side."""
    with torch.autocast(device_type=plate.center.device.type, enabled=False):
        return _plate_corners(plate, relative=False, solid=True)


def history_geometry(plate: Plate) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed invariant 12 features and the four relative corners, §4.1."""
    with torch.autocast(device_type=plate.center.device.type, enabled=False):
        n = plate.rotation.float()[..., :, 2]
        nx, ny, nz = n.unbind(dim=-1)
        normal_outer = torch.stack((nx*nx, ny*ny, nz*nz, nx*ny, nx*nz, ny*nz), dim=-1)
        fixed = torch.cat((plate.center.float(),
                           plate.extent.float().sort(dim=-1, descending=True).values,
                           plate.thickness.float(), normal_outer), dim=-1)
        return fixed, midplane_corners(plate, relative=True)


@torch.no_grad()
def geometry_is_finite(raw: torch.Tensor, plate: Plate) -> bool:
    checks = [torch.isfinite(raw).all()]
    checks.extend(torch.isfinite(v).all() for v in plate.as_dict().values())
    return bool(torch.stack(checks).all().item())


# One guard block contains at most 256 decode steps, or 7168 FP32
# values (raw12 + parameterized15 + logit1 per ADD). This is a scratch
# bound, not a maximum number of supervised or generated plates.
_PREDICTION_CHECK_STEPS = 256


@torch.no_grad()
def require_finite_predictions(raw: Sequence[torch.Tensor], plates: Sequence[Plate],
                               eos_logits: Sequence[torch.Tensor]) -> None:
    """Check all ADD geometries and all N+1 logits with one host decision.

    Coalesce the many tiny device checks into bounded FP32 packs. No
    arithmetic or dtype conversion precedes isfinite, no checked values
    enter the loss through the detached pack, and terminal geometry is
    absent. The caller still stacks the original differentiable plates.
    """
    n = len(plates)
    if len(raw) != n or len(eos_logits) != n + 1:
        raise ValueError("expected N ADD predictions and N+1 EOS logits")
    device = eos_logits[0].device
    checks = []
    with torch.autocast(device_type=device.type, enabled=False):
        for start in range(0, n + 1, _PREDICTION_CHECK_STEPS):
            stop = min(start + _PREDICTION_CHECK_STEPS, n + 1)
            values = []
            for t in range(start, stop):
                logit = eos_logits[t]
                if (logit.numel() != 1 or logit.dtype != torch.float32
                        or logit.device != device):
                    raise ValueError("expected one FP32 EOS logit per step on one device")
                values.append(logit.reshape(-1))
                if t == n:
                    continue
                r, p = raw[t], plates[t]
                # Validate metadata before cat can promote an invalid dtype
                # or flatten away an invalid per-step tensor shape.
                p.validate_shapes()
                if (r.shape != (1, 12) or r.dtype != torch.float32
                        or r.device != device or p.center.shape[0] != 1
                        or p.center.device != device):
                    raise ValueError("expected one FP32 ADD prediction per step on one device")
                values.append(r.reshape(-1))
                values.extend(v.reshape(-1) for v in p.as_dict().values())
            checks.append(torch.isfinite(torch.cat(values)).all())
            del values
        # Keep only one scalar per block, and perform one blocking read
        # for the whole sequence, just as before. All blocks are checked
        # even if an earlier block contains an invalid value.
        finite = torch.stack(checks).all()
    if not bool(finite.item()):
        raise FloatingPointError("non-finite ADD geometry or EOS logit")
