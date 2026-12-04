"""Differentiable FP32 plate geometry (DESIGN §1.1, §4.1–4.3, §5.2).

The reference reader preserves its original float64 arrays separately for
CPU evaluation. No geometry is clipped to a scan bounding box.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import torch
from torch.nn import functional as F

from ._precision import fp32
from .components import (_repair_selected_product_sum,
                         _stored_fp32_nonzero, _SelectedGradientValues)
from ._fp32_words import (_two_sum, _mantissa_product_parts, add_words, sum_words,
                          _exact_six_product_sum, _accumulate_fp32_products,
                          _carry_product_digits, _radix_magnitude,
                          _unsigned_radix_product, _round_signed_std_ratio)
from .numeric_contract import require_fp32_scalar

EPS = 1e-6


def spatial_norm(delta: torch.Tensor, *, keepdim: bool = False) -> torch.Tensor:
    """Euclidean norm on the last axis in FP32, with zero gradient at zero.

    Keep the coordinate graph live for continuous references and history.
    No epsilon or clipping belongs in the distance itself; callers guard
    their own denominators and mask invalid edges before using the norm.
    """
    with fp32(delta):
        return torch.linalg.vector_norm(delta.float(), dim=-1, keepdim=keepdim)


def _spatial_squared_norm(delta: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distance in FP32, without a sqrt or custom AD."""
    with fp32(delta):
        return delta.float().square().sum(dim=-1)


# Transitional range/half-unit helpers used by losses.py only. The ordinary
# distance paths above never enter these helpers; R24 removes them with the
# remaining legacy radial-loss consumers.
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


def _half_units_norm_jvp(x, dx, half_units):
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
        with fp32(x):
            if torch.is_grad_enabled():
                scale, scaled, length = _scaled_norm_parts(x)
            # Use the original components, including tiny directions that
            # could disappear if the actual input vector were halved.
            upstream = torch.where(half_units, grad_output * 0.5, grad_output)
            return _norm_vjp(x, scale, scaled, length, upstream)

    @staticmethod
    def jvp(ctx, dx):
        x, half_units = ctx.saved_tensors
        with fp32(x):
            return _half_units_norm_jvp(x, dx, half_units), None


def spatial_norm_half_units(delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 3D norm, with a bool identifying exceptional half-unit results.

    Only a finite vector whose original norm overflows uses half units.
    The caller must restore the units in its reduction; these packed
    values are not standalone physical distances. This is an interim
    loss-only representation, not the ordinary spatial_norm path.
    """
    if delta.shape[-1] != 3:
        raise ValueError("half-unit spatial norm requires three components")
    with fp32(delta):
        x = delta.float()
        if _needs_spatial_ad(x):
            value, half_units = _SpatialNormHalfUnits.apply(x)
        else:
            scale, _, length = _scaled_norm_parts(x)
            value, half_units = _norm_with_half_units(scale, length)
        return value.squeeze(-1), half_units.squeeze(-1)


MIDPLANE_CORNER_SIGNS = ((-1, -1), (1, -1), (1, 1), (-1, 1))
D4_PERMUTATIONS = tuple(
    tuple((start + direction * k) % 4 for k in range(4))
    for direction in (1, -1) for start in range(4)
)


# Canonical field order is also the raw/parameterized prediction payload order.
_PLATE_FIELDS = ("center", "rotation", "extent", "thickness")


@dataclass(frozen=True)
class Plate:
    """Live FP32 geometry: [N,3], [N,3,3], [N,2], [N,1].

    Construction and tensor transforms do not scan or synchronize values.
    Validate metadata at a consumer boundary; an unused EOS candidate need
    not be inspected. N=0 is a legal structure, independent of whether a
    particular consumer requires a nonempty set.
    """
    center: torch.Tensor
    rotation: torch.Tensor
    extent: torch.Tensor
    thickness: torch.Tensor

    @classmethod
    def from_mapping(cls, value: Mapping[str, torch.Tensor]) -> Plate:
        return cls(*(value[k] for k in _PLATE_FIELDS))

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return self.center, self.rotation, self.extent, self.thickness

    def as_dict(self) -> dict[str, torch.Tensor]:
        return dict(zip(_PLATE_FIELDS, self.tensors()))

    def to(self, device, *, non_blocking=False) -> Plate:
        return Plate(*(x.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
                       for x in self.tensors()))

    def validate_shapes(self, *, count: int | None = None,
                        device: torch.device | None = None) -> None:
        """Metadata only: no casts, value checks, or device synchronization."""
        fields = self.tensors()
        if not all(isinstance(v, torch.Tensor) for v in fields):
            raise ValueError("plate parameters must be tensors")
        if self.center.ndim != 2 or self.center.shape[-1] != 3:
            raise ValueError("plate center must have shape [N,3]")
        n = self.center.shape[0]
        if (self.rotation.shape != (n, 3, 3) or self.extent.shape != (n, 2)
                or self.thickness.shape != (n, 1)):
            raise ValueError("invalid plate tensor shapes")
        if count is not None and n != count:
            raise ValueError(f"expected {count} plate(s), got {n}")
        expected_device = self.center.device if device is None else device
        if any(v.device != expected_device or v.dtype != torch.float32 for v in fields):
            raise ValueError("plate parameters must be FP32 on the expected device")


def _safe_unitize(x: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    """DESIGN §4.3: scale first and replace small vectors before dividing.

    The positive scale is numerical only; treating it as constant preserves
    the ordinary normalization derivative without differentiating a max-axis
    selection. The supplied fallback is a unit coordinate axis.
    """
    d = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(EPS)
    y = x / d
    small = torch.linalg.vector_norm(y, dim=-1, keepdim=True) < EPS / d
    safe = torch.where(small, fallback, y)
    return safe / torch.linalg.vector_norm(safe, dim=-1, keepdim=True)


def rotation_6d_to_matrix(raw: torch.Tensor) -> torch.Tensor:
    """FP32 right-handed rotation with columns u, v, n (DESIGN §4.3)."""
    if raw.ndim < 1 or raw.shape[-1] != 6:
        raise ValueError("rotation raw must end in six components")
    with fp32(raw):
        a, b = raw.float().split(3, dim=-1)
        x_axis = torch.zeros_like(a)
        x_axis[..., 0] = 1
        u = _safe_unitize(a, x_axis)

        # argmin resolves ties in x/y/z order. A finite unit u cannot be
        # parallel to its least-aligned coordinate axis.
        axis = F.one_hot(u.abs().argmin(dim=-1), num_classes=3).to(u.dtype)
        bhat = _safe_unitize(b, axis)
        q = _rotation_cross(u, bhat)
        parallel = torch.linalg.vector_norm(q, dim=-1, keepdim=True) < EPS
        bhat = torch.where(parallel, axis, bhat)
        q = _rotation_cross(u, bhat)

        n0 = _safe_unitize(q, axis)
        v = _safe_unitize(_rotation_cross(n0, u), axis)
        n = _rotation_cross(u, v)
        return torch.stack((u, v, n), dim=-1)


def positive_size(raw: torch.Tensor, size_floor: float) -> torch.Tensor:
    """DESIGN §4.3: one FP32 Softplus and a positive floor, no upper cap.

    The scalar guard also supports standalone geometry calls; parameterization
    passes all three size channels together, not one validation per head.
    """
    floor = require_fp32_scalar(size_floor, "size_floor", positive=True)
    with fp32(raw):
        return F.softplus(raw.float()) + floor


def size_initial_bias(size: torch.Tensor, size_floor: float) -> torch.Tensor:
    """Stable inverse Softplus with the specified floor-relative bias."""
    floor = require_fp32_scalar(size_floor, "size_floor", positive=True)
    with fp32(size):
        size = size.float()
        if not bool(torch.isfinite(size).all() & (size > 0).all()):
            raise ValueError("initial sizes must be finite and positive")
        x = (size - floor).clamp_min(floor)
        return x + torch.log(-torch.expm1(-x))


def parameterize_plate(raw: torch.Tensor, size_floor: float) -> Plate:
    """Raw order: center3, rotation a/b6, extent2, thickness1.

    Keep raw in the caller for the finite guard; terminal geometry is unused.
    """
    if raw.ndim != 2 or raw.shape[-1] != 12:
        raise ValueError("geometry_raw must be [B,12]")
    # The helpers own their FP32 arithmetic scopes. Casting and slicing do
    # not need an additional autocast context. One Softplus covers L/W/h.
    raw = raw.float()
    rotation = rotation_6d_to_matrix(raw[:, 3:9])
    sizes = positive_size(raw[:, 9:12], size_floor)
    extent, thickness = sizes.split((2, 1), dim=-1)
    return Plate(raw[:, :3], rotation, extent, thickness)


def stack_plates(plates: Sequence[Plate]) -> Plate:
    """Concatenate validated ADD results without detaching."""
    if not plates:
        raise ValueError("stack_plates requires at least one plate")
    return Plate(*(torch.cat(fields, dim=0)
                   for fields in zip(*(p.tensors() for p in plates))))


def take_plates(plates: Plate, indices: torch.Tensor) -> Plate:
    return Plate(*(value[indices] for value in plates.tensors()))


def local_to_world(plate: Plate, points: torch.Tensor) -> torch.Tensor:
    """Local points [...,K,3] to world; R stores column axes."""
    with fp32(points):
        return torch.matmul(points.float(), plate.rotation.float().transpose(-1, -2)) + plate.center.float().unsqueeze(-2)


def world_to_local(plate: Plate, points: torch.Tensor) -> torch.Tensor:
    with fp32(points):
        return torch.matmul(points.float() - plate.center.float().unsqueeze(-2), plate.rotation.float())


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
    with fp32(points):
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
    with fp32(high):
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


def _spatial_dot_direction(a, b, da, db):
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
        with fp32(a):
            g = grad_output.unsqueeze(-1)
            ga = (g * b).sum_to_size(a.shape) if ctx.needs_input_grad[0] else None
            gb = (g * a).sum_to_size(b.shape) if ctx.needs_input_grad[1] else None
        return ga, gb, None

    @staticmethod
    def jvp(ctx, da, db, _dtail):
        a, b = ctx.saved_tensors
        with fp32(a):
            return _spatial_dot_direction(a, b, da, db)


def _spatial_dot3_with_tail(left: torch.Tensor, right: torch.Tensor, *,
                            right_tail: torch.Tensor) -> torch.Tensor:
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
    with fp32(left):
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


def spatial_dot3(left: torch.Tensor, right: torch.Tensor, *,
                 right_tail: torch.Tensor | None = None) -> torch.Tensor:
    """Return the FP32 three-vector dot product with native autograd.

    Ordinary callers use the direct multiply-and-reduce formula.  The
    optional subtraction tail remains isolated for the legacy Decoder
    relation-bias path until its planned migration; it is not used by new
    geometry/projection callers.
    """
    if left.shape[-1] != 3 or right.shape[-1] != 3:
        raise ValueError("spatial_dot3 requires three-component vectors")
    if right_tail is not None:
        if right_tail.shape != right.shape:
            raise ValueError("spatial_dot3 right_tail must match right")
        return _spatial_dot3_with_tail(left, right, right_tail=right_tail)
    with fp32(left):
        return (left.float() * right.float()).sum(dim=-1)


def _rotation_cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Native FP32 3D cross product used by rotation parameterization."""
    with fp32(a):
        return torch.linalg.cross(a.float(), b.float(), dim=-1)


def _relative_midplane_corners(plate: Plate) -> torch.Tensor:
    """FP32 signed half-extents projected onto the two column axes."""
    half = plate.extent.float() * 0.5
    signs = half.new_tensor(MIDPLANE_CORNER_SIGNS)
    local = half.unsqueeze(-2) * signs  # [N,4,2]
    axes = plate.rotation.float()[..., :, :2]
    # Elementwise products keep geometry in ordinary FP32, independent of
    # feature autocast or CUDA matmul precision. Sum the two axis terms.
    return (local.unsqueeze(-2) * axes.unsqueeze(-3)).sum(dim=-1)


def midplane_corners(plate: Plate, *, relative: bool = False) -> torch.Tensor:
    """[N,4,3], cyclic (-,-),(+,-),(+,+),(-,+)."""
    with fp32(plate.center):
        corners = _relative_midplane_corners(plate)
        return corners if relative else corners + plate.center.float().unsqueeze(-2)


def solid_corners(plate: Plate) -> torch.Tensor:
    """[N,8,3]: cyclic four corners on -normal side, then +normal side.

    Thickness is the full physical size; each face is h/2 from the middle.
    """
    with fp32(plate.center):
        middle = _relative_midplane_corners(plate)
        offset = (plate.thickness.float() * 0.5
                  * plate.rotation.float()[..., :, 2]).unsqueeze(-2)
        corners = torch.cat((middle - offset, middle + offset), dim=-2)
        return corners + plate.center.float().unsqueeze(-2)


def history_geometry(plate: Plate) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed invariant 12 features and the four relative corners, §4.1."""
    with fp32(plate.center):
        n = plate.rotation.float()[..., :, 2]
        nx, ny, nz = n.unbind(dim=-1)
        normal_outer = torch.stack((nx*nx, ny*ny, nz*nz, nx*ny, nx*nz, ny*nz), dim=-1)
        fixed = torch.cat((plate.center.float(),
                           plate.extent.float().sort(dim=-1, descending=True).values,
                           plate.thickness.float(), normal_outer), dim=-1)
        return fixed, _relative_midplane_corners(plate)


def prediction_geometry_fields(raw: torch.Tensor, plate: Plate, *,
                               count: int | None = None,
                               device: torch.device | None = None) -> tuple[torch.Tensor, ...]:
    """One metadata contract for an ADD's raw12 and four parameter tensors.

    Return the original tensors, in transport order, without inspecting
    values or changing dtype, layout, device or autograd connectivity.
    """
    if not isinstance(plate, Plate):
        raise ValueError("expected a Plate for ADD geometry")
    plate.validate_shapes(count=count, device=device)
    if (not isinstance(raw, torch.Tensor)
            or raw.shape != (plate.center.shape[0], 12)
            or raw.dtype != torch.float32 or raw.device != plate.center.device):
        raise ValueError("ADD raw geometry must be FP32 [N,12] on the plate device")
    return (raw, *plate.tensors())


def validate_eos_logit(logit: torch.Tensor, device: torch.device) -> None:
    """A single-sample logit: [1] (or a scalar), FP32 on the sample device."""
    if (not isinstance(logit, torch.Tensor) or logit.ndim > 1
            or logit.numel() != 1 or logit.dtype != torch.float32
            or logit.device != device):
        raise ValueError("expected one FP32 EOS logit per step on the sample device")


@torch.no_grad()
def pack_prediction_geometry(raw: torch.Tensor, plate: Plate, *,
                             count: int | None = None,
                             device: torch.device | None = None) -> torch.Tensor:
    """Detached FP32 transport buffer, with fresh storage even on CPU."""
    fields = prediction_geometry_fields(raw, plate, count=count, device=device)
    return torch.cat([x.reshape(-1) for x in fields])


def prediction_payload_is_finite(payload: torch.Tensor) -> bool:
    """One host decision for an already packed prediction."""
    return bool(torch.isfinite(payload).all().item())


def geometry_is_finite(raw: torch.Tensor, plate: Plate) -> bool:
    """Check raw and parameterized geometry with one host decision."""
    return prediction_payload_is_finite(pack_prediction_geometry(raw, plate))


# Bounded scratch, not a plate-count limit. Each full block has at most
# 256 * (raw12 + parameterized15 + logit1) FP32 values.
_PREDICTION_CHECK_STEPS = 256


@torch.no_grad()
def require_finite_predictions(raw: Sequence[torch.Tensor], plates: Sequence[Plate],
                               eos_logits: Sequence[torch.Tensor], *,
                               device: torch.device | None = None) -> None:
    """All N ADD geometries and N+1 logits, one synchronized host decision.

    Validate metadata before packing, so cat cannot hide invalid dtypes or
    shapes. The original live tensors are untouched. No terminal geometry
    is supplied; zero ADDs and a single EOS logit are also valid here.
    """
    n = len(plates)
    if len(raw) != n or len(eos_logits) != n + 1:
        raise ValueError("expected N ADD predictions and N+1 EOS logits")
    if not isinstance(eos_logits[0], torch.Tensor):
        raise ValueError("expected one FP32 EOS logit per step on the sample device")
    device = eos_logits[0].device if device is None else device
    checks = []
    for start in range(0, n + 1, _PREDICTION_CHECK_STEPS):
        values = []
        for t in range(start, min(start + _PREDICTION_CHECK_STEPS, n + 1)):
            logit = eos_logits[t]
            validate_eos_logit(logit, device)
            values.append(logit.reshape(-1))
            if t < n:
                fields = prediction_geometry_fields(raw[t], plates[t], count=1, device=device)
                values.extend(x.reshape(-1) for x in fields)
        checks.append(torch.isfinite(torch.cat(values)).all())
    if not bool(torch.stack(checks).all().item()):
        raise FloatingPointError("non-finite ADD geometry or EOS logit")
