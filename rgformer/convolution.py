"""GC and CGC, DESIGN §3.2 and §3.5.

One implementation for ordinary features and shared-weight groups:
[B,M,C] or [B,G,M,C]. Geometry and static kernel/position messages are
computed once per scale/chunk and broadcast over G. Each group retains its
own dynamic weights, messages and scale gate. Learned tensors are never
cached between layer calls.
"""
from __future__ import annotations

from collections.abc import Sequence
import math
import struct

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ._activation_checkpoint import checkpoint_allowed
from .components import (MLP, fp32, fp32_geometry_tanh, gather_tokens,
                         learned_gate_sigmoid, fp32_softmax, masked_softmax, zero_invalid,
                         zero_masked_mean, fp32_weighted_sum as _weighted_message_sum,
                         _product_row_digits, _accumulate_probability_mass_product,
                         _WEIGHTED_REPAIR_ITEMS, _stored_fp32_nonzero,
                          _softmax_jacobian_action)
from ._fp32_words import (_two_sum, _exact_four_term_sum, _exact_six_product_sum,
                          _accumulate_fp32_products, _carry_product_digits,
                          _round_fp32_radix_divide_square, _radix_magnitude,
                           _round_scaled_fp32_radix, _unsigned_radix_product,
                           _fp32_word_integer, _round_fp32_radix)
from .geometry import EPS
from .numeric_contract import require_fp32_scalar
from .measurement import geometry_phase
from .neighborhood import (Neighborhood, PreparedNeighborhood, ContinuousGeometry)


def _bottleneck(out_dim: int, cfg: dict) -> int:
    explicit = cfg["bottleneck_dim"]
    return explicit if explicit is not None else max(1, math.floor(out_dim * cfg["bottleneck_ratio"]))


# Repair strong cancellation, intermediate overflow and the finite upper
# range boundary of the four *stored* projection terms. The three projections
# themselves, including their optional BF16 rounding, remain exactly the
# prescribed projections.
_EDGE_AFFINE_REPAIR_ITEMS = 65536
# Three finite FP32 additions have at most three half-ULPs of absolute
# rounding error at the top binade. Include two ULPs below max as a
# conservative guard for a true sum that reaches the overflow midpoint.
_EDGE_AFFINE_UPPER_BOUND = torch.finfo(torch.float32).max - 2.**105


class _EdgeAffineForward(torch.autograd.Function):
    """Selected exact forward values with the original additive derivative.

    Only the ordinary sum carries derivatives. The detached stored operands
    and lane indices are used solely for the primal correction. Construct
    independent output storage here (not a returned view of a detached
    argument), so both VJP and JVP can pass through the native addition
    graph, including the original broadcast reductions and tangent order.
    """
    @staticmethod
    def forward(ctx, ordinary, indices, left, right, geometric, bias):
        repaired = ordinary.clone()
        operands = torch.broadcast_tensors(left, right, geometric, bias)
        for start in range(0, indices.numel(), _EDGE_AFFINE_REPAIR_ITEMS):
            ix = torch.unravel_index(
                indices[start:start + _EDGE_AFFINE_REPAIR_ITEMS], ordinary.shape)
            terms = torch.stack(tuple(term[ix] for term in operands), dim=-1)
            # Every selected operand is finite. The exact result may be
            # finite OR genuinely overflow; neither is replaced by a
            # misleading value from the original rounded association.
            repaired[ix] = _exact_four_term_sum(terms)
        return repaired

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None, None, None

    @staticmethod
    def jvp(ctx, dordinary, _indices, _left, _right, _geometric, _bias):
        return dordinary


def _sum_edge_affine(left, right, geometric, bias, valid=None):
    """FP32 split-affine sum with bounded cancellation/range repair (§3.2).

    Normal lanes retain the original association and rounding. For
    selected finite operands, sum the four stored FP32 terms exactly in a
    bounded integer accumulator, then round once to FP32 (including true
    overflow). Even an entirely finite native sum can miss overflow when
    several increments individually round away near FP32.max.
    Nonfinite input projections are not sanitized; rejected GC edges
    are not repaired. This repairs the sum, not the individual projections.
    """
    ordinary = left + right + geometric + bias
    with torch.no_grad():
        # no_grad alone does not disable forward-mode AD. Use only the
        # primal values for the discrete candidate selection and recovery.
        operands = tuple(x.detach() for x in (left, right, geometric, bias))
        a, b, c, d = operands
        largest = torch.maximum(
            torch.maximum(a.abs(), b.abs()),
            torch.maximum(c.abs(), d.abs()))
        magnitude = ordinary.detach().abs()
        selected = (torch.isfinite(largest) & (largest > 0) &
                    ((magnitude <= largest * (2.0 ** -8)) |
                     ~torch.isfinite(magnitude) |
                     (magnitude >= _EDGE_AFFINE_UPPER_BOUND)))
        if valid is not None:
            selected &= valid[..., None]
        indices = selected.reshape(-1).nonzero(as_tuple=True)[0]
        del largest, magnitude, selected
    if indices.numel() == 0:
        return ordinary
    return _EdgeAffineForward.apply(ordinary, indices, *operands)


class DynamicEdgeMLP(nn.Module):
    """Original affine parameters for [v_i, v_j-v_i, eta].

    Split only the first Linear into three terms; no independently learned
    substitute projections. Both projected point banks are computed once
    per scale per layer, before gathering edges. Weight subtraction and the
    affine sum are FP32, even inside BF16 autocast.
    """
    def __init__(self, dim: int, hidden_dims: Sequence[int], *, act, dropout):
        super().__init__()
        self.dim = dim
        self.mlp = MLP(2 * dim + 5, hidden_dims, 1, act=act, dropout=dropout)

    def project_points(self, v: torch.Tensor):
        first = self.mlp.first
        with fp32(v):
            w1, w2, _ = first.weight.float().split((self.dim, self.dim, 5), dim=1)
            wdiff = w1 - w2
        # Return point projections in the current feature autocast dtype.
        return F.linear(v, wdiff), F.linear(v, w2)

    def from_projections(self, left, right, eta, *, valid=None):
        """left [B,G,Q,1,H], right [B,G,Q or 1,K,H], eta [B,Q,K,5].

        GC supplies [B,1,Q,K] validity. The split affine sum may be
        unrepresentable on a rejected pair even with finite point banks.
        Mask it before any hidden nonlinearities or subsequent Linear.
        CGC reads all pairs and supplies no mask.
        """
        first = self.mlp.first
        w3 = first.weight[:, 2*self.dim:]
        geometric = F.linear(eta, w3)
        with fp32(eta):
            first_value = _sum_edge_affine(
                left.float(), right.float(), geometric[:, None].float(),
                first.bias.float(), valid)
        return self.mlp.after_first(first_value, valid=valid).squeeze(-1)


def _mask_owned_edges(value: torch.Tensor, invalid: torch.Tensor) -> torch.Tensor:
    """Mask a freshly allocated arithmetic result before its first consumer.

    Subtraction, addcmul and multiplication do not save their *output*
    for backward. When contiguous, reuse that owned allocation and keep
    the native masked_fill VJP (and forward tangent). A strided result
    retains the old out-of-place mask and its layout. Never pass a view,
    a cached descriptor, or the result of an arbitrary learned module.
    """
    if value.is_contiguous():
        return value.masked_fill_(invalid, 0)
    return value.masked_fill(invalid, 0)


# Finite FP32 values below 2**127 in magnitude cannot produce an
# overflowing difference. Test the point bank once, not every normal edge
# block. The threshold is exactly representable in FP32 and BF16.
def _may_have_wide_message_difference(v: torch.Tensor) -> bool:
    with torch.no_grad():
        return bool((v.detach().abs() >= 2.**127).any())


_WIDE_MESSAGE_REPAIR_ITEMS = 65536


class _SelectedDifferenceProduct(torch.autograd.Function):
    """Exact selected-lane g*(neighbor-center), with the analytic VJP.

    The endpoints are finite stored FP32. Form the two products in integer
    units rather than first rounding (or overflowing) the difference.
    Nonfinite upstreams retain the original IEEE propagation. Explicit
    derivatives also keep higher mixed derivatives independent of the
    integer representation and of a possibly overflowing doubled scale.
    """

    @staticmethod
    def forward(ctx, center, neighbor, multiplier):
        ctx.save_for_backward(center, neighbor, multiplier)
        ctx.save_for_forward(center, neighbor, multiplier)
        with fp32(multiplier):
            finite = torch.isfinite(multiplier)
            g = multiplier.masked_fill(~finite, 0.)
            recovered = _exact_six_product_sum(
                torch.stack((neighbor, -center), -1),
                torch.stack((g, g), -1))
            return torch.where(finite, recovered, multiplier * (neighbor-center))

    @staticmethod
    def backward(ctx, grad_output):
        center, neighbor, multiplier = ctx.saved_tensors
        with fp32(multiplier):
            endpoint = (grad_output * multiplier
                        if any(ctx.needs_input_grad[:2]) else None)
            grad_multiplier = (_SelectedDifferenceProduct.apply(
                center, neighbor, grad_output) if ctx.needs_input_grad[2] else None)
            return (-endpoint if ctx.needs_input_grad[0] else None,
                    endpoint if ctx.needs_input_grad[1] else None,
                    grad_multiplier)

    @staticmethod
    def jvp(ctx, dc, dn, dg):
        center, neighbor, multiplier = ctx.saved_tensors
        dc, dn, dg = (torch.zeros_like(x) if dx is None else dx
                      for x, dx in zip((center, neighbor, multiplier), (dc, dn, dg)))
        with fp32(multiplier):
            return _selected_message_tangent(center, neighbor, multiplier,
                                             dc, dn, dg, torch.zeros_like(multiplier))


def _selected_message_tangent(center, neighbor, kernel, dc, dn, dk, dp):
    """The original differential, including finite wide endpoint terms.

    Called on gathered rows only. Zero tangents must not multiply a
    rounded overflowing delta; finite tangent terms are summed exactly.
    Actual nonfinite operands/tangents follow the native expression.
    """
    left = torch.stack((dn, -dc, neighbor, -center, dp), -1)
    right = torch.stack((kernel, kernel, dk, dk, torch.ones_like(dp)), -1)
    finite = (torch.isfinite(left) & torch.isfinite(right)).all(-1)
    repaired = _exact_six_product_sum(
        left.masked_fill(~finite[:, None], 0.),
        right.masked_fill(~finite[:, None], 0.))
    ordinary = dp + kernel * (dn-dc) + dk * (neighbor-center)
    return torch.where(finite, repaired, ordinary)


class _SelectedEdgeMessage(torch.autograd.Function):
    """One FP32 rounding of k*n - k*c + p on selected finite lanes.

    A fused addcmul cannot recover a low bit already discarded by
    n-c. The half-difference overflow workaround has the same issue.
    Reuse the bounded exact product accumulator with the original stored
    operands, and retain the analytic message derivatives.
    """

    @staticmethod
    def forward(ctx, center, neighbor, kernel, position):
        ctx.save_for_backward(center, neighbor, kernel)
        ctx.save_for_forward(center, neighbor, kernel, position)
        with fp32(kernel):
            return _exact_six_product_sum(
                torch.stack((neighbor, -center, position), -1),
                torch.stack((kernel, kernel, torch.ones_like(kernel)), -1))

    @staticmethod
    def backward(ctx, grad_output):
        center, neighbor, kernel = ctx.saved_tensors
        with fp32(kernel):
            grad_feature = (grad_output * kernel
                            if any(ctx.needs_input_grad[:2]) else None)
            grad_kernel = (_SelectedDifferenceProduct.apply(
                center, neighbor, grad_output) if ctx.needs_input_grad[2] else None)
            return (-grad_feature if ctx.needs_input_grad[0] else None,
                    grad_feature if ctx.needs_input_grad[1] else None,
                    grad_kernel,
                    grad_output if ctx.needs_input_grad[3] else None)

    @staticmethod
    def jvp(ctx, dc, dn, dk, dp):
        center, neighbor, kernel, position = ctx.saved_tensors
        dc, dn, dk, dp = (torch.zeros_like(x) if dx is None else dx
                          for x, dx in zip((center, neighbor, kernel, position),
                                           (dc, dn, dk, dp)))
        with fp32(kernel):
            return _selected_message_tangent(center, neighbor, kernel, dc, dn, dk, dp)


def _edge_message(position, kernel, difference, center, neighbor, *,
                  repair_wide: bool, valid=None):
    """Original fused message with selected finite endpoint repairs.

    Inputs are FP32; difference is an owned subtraction result, already
    masked on rejected GC edges. Wide finite differences must be removed
    before the native addcmul (its VJP saves the difference). Also repair
    strong cancellation and range-boundary rounding of finite differences:
    a lost subtraction tail can move a tiny product across a subnormal
    midpoint, or a sum across the finite/overflow boundary. All selected
    rows use the original endpoints, not the rounded difference; ordinary
    rows and genuine nonfinite operands retain native semantics.
    """
    wide = None
    if repair_wide:
        with torch.no_grad():
            wide = (torch.isinf(difference)
                    & torch.isfinite(center) & torch.isfinite(neighbor)
                    & torch.isfinite(kernel) & torch.isfinite(position))
            if valid is not None:
                wide &= valid
        # This branch is entered only for a point bank at overflow risk.
        difference = _mask_owned_edges(difference, wide)
    result = torch.addcmul(position, kernel, difference)
    with torch.no_grad():
        # The position magnitude supplies a cancellation scale without
        # materializing k*delta or another full feature product. A fused
        # addcmul still consumes an already-rounded FP32 difference:
        # even without a position term, that lost tail can flip the final
        # subnormal/lowest-binade rounding. At the opposite boundary,
        # a native +/-max or infinity can misclassify a finite sum (or
        # hide a true overflow). Only finite *operands* are eligible;
        # a genuinely nonfinite operand must keep native propagation.
        magnitude = result.abs()
        limits = torch.finfo(torch.float32)
        selected = ((magnitude <= position.abs() * (2. ** -8))
                    & (position != 0.) & torch.isfinite(result))
        selected |= magnitude <= 2. * limits.tiny
        selected |= magnitude >= limits.max
        del magnitude
        selected &= ((kernel != 0.) & (difference != 0.)
                     & torch.isfinite(difference)
                     & torch.isfinite(center) & torch.isfinite(neighbor)
                     & torch.isfinite(kernel) & torch.isfinite(position))
        if valid is not None:
            selected &= valid
        if wide is not None:
            selected |= wide
        flat = selected.reshape(-1).nonzero(as_tuple=True)[0]
    if flat.numel() == 0:
        return result
    # Broadcast views only. Gather the exceptional lanes in bounded
    # blocks; retain their live gradient paths and shared-group reduction.
    operands = torch.broadcast_tensors(center, neighbor, kernel, position)
    pieces = []
    for start in range(0, flat.numel(), _WIDE_MESSAGE_REPAIR_ITEMS):
        ix = torch.unravel_index(flat[start:start + _WIDE_MESSAGE_REPAIR_ITEMS],
                                difference.shape)
        pieces.append(_SelectedEdgeMessage.apply(*(operand[ix] for operand in operands)))
    repaired = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    # One write keeps the original normal-lane VJP. addcmul does not save
    # its output. Its result is fresh storage, not a descriptor or bank.
    if result.is_contiguous():
        result.view(-1).index_copy_(0, flat, repaired)
    else:
        result[torch.unravel_index(flat, difference.shape)] = repaired
    return result


class _ScaleMessages(nn.Module):
    def __init__(self, dim, cfg, weight_hidden_dims):
        super().__init__()
        options = {"act": cfg["activation"], "dropout": cfg["dropout"]}
        self.kernel = MLP(5, cfg["kernel_hidden_dims"], dim, **options)
        self.position = MLP(5, cfg["position_hidden_dims"], dim, **options)
        self.weight = DynamicEdgeMLP(dim, weight_hidden_dims, **options)

    def message(self, center, neighbor, eta, *, valid=None, _eta_masked=False,
                _repair_wide=True):
        # Spatial kernel and position branch are shared across groups;
        # keep the group dimension out of these learned edge MLPs.
        # GC's valid mask is [B,Q,K]; continuous CGC has no ignored pairs.
        # The production Neighborhood yields a descriptor already masked
        # with this exact scale's real-edge mask, including its live VJP.
        # Share it across the independent first affines instead of making
        # two identical five-channel copies. Other callers retain MLP's
        # defensive input mask; hidden and final masks are NEVER skipped.
        raw_kernel = self.kernel(eta, valid=valid, _input_masked=_eta_masked)
        position = self.position(eta, valid=valid, _input_masked=_eta_masked)
        with fp32(eta):
            kernel = fp32_geometry_tanh(raw_kernel)[:, None]
            neighbor = neighbor.float()
            center = center.float()[..., None, :]
            difference = neighbor - center
            if valid is not None:
                # Subtraction itself has a constant Jacobian. Erase unused
                # differences immediately, before multiplying by the learned
                # kernel. A rejected neighbor or safe-index placeholder
                # can have a very different real feature from the anchor.
                difference = _mask_owned_edges(difference, ~valid[:, None, ..., None])
            # Preserve the residual of k*(v_j-v_i)+p when the product
            # nearly cancels the learned position term. Native addcmul
            # permits a fused FP32 multiply-add instead of rounding and
            # allocating a separate product tensor. Its native VJP keeps
            # both feature, kernel and position gradients (including the
            # existing broadcast reductions for shared groups).
            return _edge_message(position.float()[:, None], kernel, difference,
                                 center, neighbor, repair_wide=_repair_wide,
                                 valid=None if valid is None else valid[:, None, ..., None])


def _as_grouped(x: torch.Tensor, channels: int):
    if x.ndim not in (3, 4) or x.shape[-1] != channels:
        raise ValueError("features must be [B,M,C] or [B,G,M,C] with configured channels")
    return (x[:, None], True) if x.ndim == 3 else (x, False)


# Split the stored host EPS into exact FP32 words (two for current EPS).
# No decimal reinterpretation or FP64 device arithmetic.
def _gc_epsilon_words():
    remainder = EPS
    words = []
    while remainder:
        word = struct.unpack("f", struct.pack("f", remainder))[0]
        if word == 0.:
            raise RuntimeError("GC EPS cannot be split into FP32 words")
        words.append(word)
        remainder -= word
    return tuple(words)


_GC_EPS_WORDS = _gc_epsilon_words()


def _gc_exact_quotient(dot_digits, mass, target, denominator):
    """Exact numerator, then single FP32 quotient rounding with stored D.

    N_i = g_i * sum(w_j) - sum(w_j*g_j) + EPS*g_i.
    No centered FP32 subtraction or rounded p is used in the numerator.
    The analytic backward graph is supplied separately by the caller.
    """
    digits = -dot_digits
    _accumulate_probability_mass_product(digits, mass, target)
    eps = target.new_tensor(_GC_EPS_WORDS).expand(target.shape[0], -1)
    _accumulate_fp32_products(digits, eps, target[:, None].expand_as(eps))
    return _round_fp32_radix_divide_square(digits, denominator)


def _gc_distinct_stored_upstream(a, b):
    """Distinguish stored FP32 values without flushing subnormals.

    Signed zeros are the same upstream for the exact numerator. Inputs
    are finite on selected rows; resolve a lazy negative view before
    reinterpreting its bits.
    """
    ai = a.detach().resolve_neg().view(torch.int32)
    bi = b.detach().resolve_neg().view(torch.int32)
    return ((ai != bi)
            & (((ai | bi) & 0x7fffffff) != 0))


def _repair_gc_weight_vjp(weights, g, denominator, ordinary, candidates):
    """Recover selected near-root, all-tiny and finite-range VJPs in blocks.

    Share each row's exact weight mass and weighted-upstream sum across
    its selected lanes. The first selected upstream also supplies the
    quotient for identical selected upstreams. No K-by-K intermediate.
    Invalid/true nonfinite rows retain the original result.
    """
    row_ids = candidates.any(-1, keepdim=True).nonzero(as_tuple=True)
    if row_ids[-1].numel() == 0:
        return ordinary
    width = weights.shape[-1]
    wbank, gbank = weights.unsqueeze(-2), g.unsqueeze(-2)
    cbank = candidates.unsqueeze(-2)
    first = candidates.to(torch.uint8).argmax(-1, keepdim=True)
    # The minsub bit pattern converts a product accumulator in 2**-298
    # units to an exact weight mass in 2**-149 units, without floating
    # subnormal arithmetic. Ten limbs suffice for nonnegative weights
    # with a finite FP32 denominator (including weights beyond [0,1]).
    mass_factor = weights.new_ones((), dtype=torch.int32).view(
        torch.float32).expand_as(wbank)
    row_chunk = max(1, _WEIGHTED_REPAIR_ITEMS // width)
    result = ordinary.clone()
    for start in range(0, row_ids[-1].numel(), row_chunk):
        ix = tuple(i[start:start + row_chunk] for i in row_ids)
        dot, finite = _product_row_digits((wbank, gbank), ix, width, weights.device)
        mass, mass_finite = _product_row_digits(
            (wbank, mass_factor), ix, width, weights.device)
        _carry_product_digits(mass)
        # A finite denominator for nonnegative weights bounds the mass.
        # Retain a defensive high-limb check before extracting it.
        finite = finite & mass_finite & (mass[:, 10:] == 0).all(-1)
        rows = finite.nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            continue
        ix = tuple(i[rows] for i in ix)
        dot, mass = dot[rows], mass[rows, :10]
        d = denominator[ix]
        first_key = first[ix]
        first_target = gbank[ix + (first_key,)]
        shared = _gc_exact_quotient(dot, mass, first_target, d)
        # Bound the per-lane gathers even for an unusually wide axis.
        lane_chunk = max(1, _WEIGHTED_REPAIR_ITEMS // rows.numel())
        for k in range(0, width, lane_chunk):
            selected = cbank[ix + (slice(k, min(k + lane_chunk, width)),)]
            rr, keys = selected.nonzero(as_tuple=True)
            if rr.numel() == 0:
                continue
            at_row = tuple(i[rr] for i in ix)
            target = gbank[at_row + (keys + k,)]
            value = shared[rr]
            different = _gc_distinct_stored_upstream(
                target, first_target[rr]).nonzero(as_tuple=True)[0]
            if different.numel():
                r = rr[different]
                value[different] = _gc_exact_quotient(
                    dot[r], mass[r], target[different], d[r])
            result[at_row[:-1] + (keys + k,)] = value
    return result


class _RepairedGCWeightVJP(torch.autograd.Function):
    """Evaluate the original analytic quotient VJP with repaired rounding.

    The ordinary expression retains its differentiable denominator and
    probabilities. Higher derivatives follow that same expression rather
    than differentiating candidate selection or compensated word arithmetic.
    """

    @staticmethod
    def forward(ctx, ordinary, repaired):
        return repaired

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


@torch.no_grad()
def _repair_gc_weight_jvp(weights, direction, denominator, ordinary, rows, valid):
    """Exact selected-row JVP with the same stored-D contract as the VJP.

    Share W=sum(w) and T=sum(dw) across the row. In 2**-298 units the
    numerator is dw_i*(W+EPS) - w_i*T, not (dw_i-p_i*T)*rounded_D.
    T is signed and can be much wider than FP32 even with finite D.
    Decode the two mass banks from actual FP32 storage; never construct a
    rounded FP32 T or a K-by-K Jacobian in the repair.
    """
    ix_all = rows.nonzero(as_tuple=True)
    if ix_all[0].numel() == 0:
        return ordinary
    width = weights.shape[-1]
    wbank, dbank = weights.unsqueeze(-2), direction.unsqueeze(-2)
    vbank = valid.expand_as(weights).unsqueeze(-2)
    # A single stored minimum subnormal turns the product accumulator
    # into a sum in 2**-149 units, including subnormal inputs on FTZ devices.
    unit = weights.new_ones((), dtype=torch.int32).view(torch.float32).expand_as(wbank)
    row_chunk = max(1, _WEIGHTED_REPAIR_ITEMS // width)
    repaired = ordinary.detach().clone()
    for start in range(0, ix_all[0].numel(), row_chunk):
        ix = tuple(i[start:start + row_chunk] for i in ix_all)
        weight_mass, wf = _product_row_digits((wbank, unit), ix, width, weights.device)
        direction_mass, df = _product_row_digits((dbank, unit), ix, width, weights.device)
        wm, wn = _radix_magnitude(weight_mass)
        tm, tn = _radix_magnitude(direction_mass)
        # W is nonnegative and bounded by finite D (10 limbs). T can
        # contain up to 2**63 finite FP32 terms (12 limbs). The defensive
        # guards also keep scatter indices within the allocated numerator.
        good = (wf & df & ~wn & (wm[:, 10:] == 0).all(-1)
                & (tm[:, 12:] == 0).all(-1))
        live = good.nonzero(as_tuple=True)[0]
        if live.numel() == 0:
            continue
        ix = tuple(i[live] for i in ix)
        wm, tm, tn = wm[live, :10], tm[live, :12], tn[live]
        den = denominator[ix]
        lane_chunk = max(1, _WEIGHTED_REPAIR_ITEMS // live.numel())
        for k in range(0, width, lane_chunk):
            rr, key = vbank[ix + (slice(k, min(k + lane_chunk, width)),)].nonzero(
                as_tuple=True)
            if rr.numel() == 0:
                continue
            at = tuple(i[rr] for i in ix)
            lane = at + (key + k,)
            dw, w = dbank[lane], wbank[lane]
            # 22 limbs also accommodate the last *zero* scatter word
            # of a 12-limb mass times the largest FP32 significand.
            numerator = torch.zeros((rr.numel(), 22), dtype=torch.int64,
                                    device=weights.device)
            _accumulate_probability_mass_product(numerator, wm[rr], dw)
            _accumulate_probability_mass_product(
                numerator, tm[rr], torch.where(tn[rr], w, -w))
            eps = dw.new_tensor(_GC_EPS_WORDS).expand(dw.numel(), -1)
            _accumulate_fp32_products(numerator, eps, dw[:, None].expand_as(eps))
            value = _round_fp32_radix_divide_square(numerator, den[rr])
            repaired[at[:-1] + (key + k,)] = value
    return repaired


def _gc_weight_direction(weights, valid, dweights):
    """Analytic GC JVP with value-only recovery of exceptional rows.

    J is not symmetric: the reduction in a JVP is sum(dw), not the
    probability-weighted upstream dot used by the VJP. Retain a live
    quotient expression for ordinary mixed derivatives.
    """
    with fp32(weights):
        d = dweights.float().masked_fill(~valid, 0.)
        denominator = EPS + weights.sum(-1, keepdim=True)
        normalized = weights / denominator
        if weights.shape[-1] == 0:
            return d / denominator
        with torch.no_grad():
            # A finite direction sum can overflow even when the final
            # quotient is representable. Keep the live mixed-derivative
            # graph in a fixed binary working unit on wide rows; exact
            # recovery below still reads the *original* direction bank.
            wide = (torch.isfinite(d).all(-1, keepdim=True)
                    & (d.detach().abs().amax(-1, keepdim=True) >= 2.**96))
            scale_down = torch.where(wide, 2.**-96, 1.)
            scale_up = torch.where(wide, 2.**96, 1.)
        work = d * scale_down
        total = work.sum(-1, keepdim=True)
        correction = normalized * total
        residual = work - correction
        ordinary = ((residual / denominator) * scale_up).masked_fill(~valid, 0.)
        with torch.no_grad():
            info = torch.finfo(torch.float32)
            mass = work.detach().abs().sum(-1, keepdim=True)
            scale = work.detach().abs() + correction.detach().abs()
            active = _stored_fp32_nonzero(d)
            weighted = _stored_fp32_nonzero(weights) & active.any(-1, keepdim=True)
            finite = (torch.isfinite(weights).all(-1, keepdim=True)
                      & (weights >= 0.).all(-1, keepdim=True)
                      & torch.isfinite(d).all(-1, keepdim=True)
                      & torch.isfinite(denominator) & (denominator >= EPS))
            # A risky direction sum affects even lanes with dw_i=0.
            # Also repair near roots, tiny intermediate/final products
            # and finite upper-boundary values before losing EPS or a tail.
            risky_sum = (~torch.isfinite(total) | ~torch.isfinite(mass)
                         | ((mass > 0.) & (total.abs() <= mass * (32 * info.eps))))
            risky_lane = ((~torch.isfinite(scale) | ~torch.isfinite(ordinary))
                          | ((scale > 0.) & (residual.abs() <= scale * (32 * info.eps)))
                          | ((ordinary.abs() <= 2 * info.tiny) & (active | weighted))
                          | ((correction.abs() <= 2 * info.tiny) & weighted)
                          | (ordinary.abs() >= info.max - 2.**105))
            rows = (finite & active.any(-1, keepdim=True)
                    & (wide | risky_sum | (valid & risky_lane).any(-1, keepdim=True)))
            repaired = _repair_gc_weight_jvp(weights.detach(), d.detach(),
                                             denominator.detach(), ordinary, rows, valid)
        if repaired is ordinary:
            return ordinary
        # As in the existing VJP repair, only the analytic expression
        # owns derivatives. Integer selection never enters the live graph.
        return (_RepairedGCWeightVJP.apply(ordinary, repaired)
                if torch.is_grad_enabled() and ordinary.requires_grad else repaired)


class _GCWeightNormalization(torch.autograd.Function):
    """Normalize nonnegative masked edge weights with the specified EPS mass.

    For D = EPS + sum(w) and p = w / D, the exact VJP is
    (g_i - sum_j p_j*g_j) / D. Unlike Softmax, a constant upstream
    is NOT a null direction: its derivative is EPS*g_i / D**2.
    Keep that contribution explicit instead of subtracting two nearly
    equal FP32 values (or assuming that the rounded p sums to one).
    """

    @staticmethod
    def forward(ctx, weights, valid):
        denominator = EPS + weights.sum(dim=-1, keepdim=True)
        normalized = weights / denominator
        ctx.save_for_backward(weights, valid, denominator, normalized)
        ctx.save_for_forward(weights, valid)
        return normalized

    @staticmethod
    def jvp(ctx, dweights, _valid):
        weights, valid = ctx.saved_tensors
        if dweights is None:
            return torch.zeros_like(weights)
        return _gc_weight_direction(weights, valid, dweights)

    @staticmethod
    def backward(ctx, grad_output):
        weights, valid, denominator, normalized = ctx.saved_tensors
        with fp32(weights):
            if torch.is_grad_enabled():
                # Preserve the differentiable denominator and probabilities
                # for ordinary higher derivatives; saved forward temporaries
                # alone do not carry this graph.
                denominator = EPS + weights.sum(dim=-1, keepdim=True)
                normalized = weights / denominator
            g = grad_output.float().masked_fill(~valid, 0)
            lo = g.masked_fill(~valid, torch.inf).amin(dim=-1, keepdim=True)
            hi = g.masked_fill(~valid, -torch.inf).amax(dim=-1, keepdim=True)
            # The original least-magnitude reference is a safe fallback
            # for same-sign rows, especially when EPS is a substantial
            # fraction of D or the final division can amplify a tiny g.
            # A zero reference is safer for strongly cancelling mixed rows.
            anchor = torch.where(lo >= 0, lo, torch.where(hi <= 0, hi, 0.0))
            anchor = torch.where(torch.isfinite(anchor), anchor, 0.0)

            # A low-weight outlier can make the minimum-magnitude reference
            # very far from the messages carrying almost all the mass.
            # Then delta - dot again loses the dominant lanes' EPS/weak-edge
            # gradients. Estimate a better origin from the actual weighted
            # upstream, then RECOMPUTE the centered dot from the original g.
            # The estimate need not be accurate: any common origin has the
            # same analytic VJP when the EPS term is kept explicitly.
            contribution = normalized * g
            estimate = contribution.sum(dim=-1, keepdim=True)
            candidate = torch.maximum(torch.minimum(estimate, hi), lo)
            same_sign = (lo >= 0) | (hi <= 0)
            # Center mixed signs only when the estimated mean is well away
            # from the cancellation region relative to its own sign's
            # extreme. Retain the zero origin for opposing large terms.
            coherent_mixed = (((estimate > 0) & (estimate >= 0.5 * hi))
                              | ((estimate < 0) & (estimate <= 0.5 * lo)))
            # A wide opposite-sign outlier need not veto this reference:
            # its weighted difference can be computed before subtraction.
            # This matters even at D < 1 when an effective zero-weight
            # edge has an enormous opposite message.
            finite_endpoints = torch.isfinite(lo) & torch.isfinite(hi)
            wide_candidate = (finite_endpoints
                              & (torch.isinf(lo - candidate)
                                 | torch.isinf(hi - candidate)))
            # D < 1 does not by itself make the least-magnitude origin
            # safe: weak/zero-weight outliers can move it far from the
            # actual mean, losing or even reversing a small residual.
            # Permit the same centered expression when real weights
            # carry at least half the denominator and the explicit EPS
            # numerator at the candidate is normal. For EPS-dominated
            # or very tiny messages retain the previous small-D origin;
            # the existing combined-numerator path below still handles
            # large upstreams before dividing by a small D.
            eps_fraction = EPS / denominator
            small_center = ((denominator < 1.)
                            & (eps_fraction <= .5)
                            & ((candidate.abs() * eps_fraction)
                               >= torch.finfo(torch.float32).tiny))
            use_estimate = (((denominator >= 1.) | wide_candidate | small_center)
                            & torch.isfinite(denominator)
                            & torch.isfinite(estimate)
                            & torch.isfinite(candidate)
                            & (same_sign | coherent_mixed)
                            & finite_endpoints)
            anchor = torch.where(use_estimate, candidate, anchor)
            delta = (g - anchor).masked_fill(~valid, 0)
            wide_delta = (valid & torch.isinf(delta)
                          & torch.isfinite(g) & torch.isfinite(anchor))
            # For a wide difference at this coherent reference, weighting
            # first avoids the false Inf (and zero * Inf on zero weights).
            # Preserve tiny ordinary deltas by not distributing their
            # products. Do not sanitize genuinely non-finite real inputs.
            weighted = normalized * delta.masked_fill(wide_delta, 0.)
            weighted = torch.where(wide_delta,
                                   contribution - normalized * anchor, weighted)
            # Normally divide the residual and EPS contribution separately,
            # so a tiny common gradient is rounded only at the final scale.
            # For a small D and very large upstream, combine in numerator
            # units first to avoid two overflowing, cancelling quotients.
            limit = (torch.finfo(torch.float32).max * .25) * denominator.clamp(max=1.)
            wide = (denominator < 1.) & (torch.maximum(lo.abs(), hi.abs()) > limit)
            first_divisor = torch.where(wide, 1., denominator)
            last_divisor = torch.where(wide, denominator, 1.)
            # A small D amplifies its numerator. When all centered
            # weighted products are subnormal (or rounded to zero),
            # forming their dot before division can erase a representable
            # quotient. Recompute those products in final quotient units:
            # p/D is bounded since 0 <= p <= 1 and D >= EPS. Ordinary
            # products, normal-product cancellation and the wide
            # combined-numerator path retain their original arithmetic.
            tiny_products = (weighted.abs().amax(dim=-1, keepdim=True)
                             < torch.finfo(torch.float32).tiny)
            amplified = ((denominator < 1.) & (denominator > 0.)
                         & torch.isfinite(denominator) & ~wide
                         & finite_endpoints & tiny_products
                         & ~wide_delta.any(dim=-1, keepdim=True))
            # Neutralize unused operands before arithmetic, including
            # nonfinite inputs on other rows, for higher-order backward.
            amplified_d = torch.where(amplified, denominator, 1.)
            amplified_delta = delta.masked_fill(~amplified, 0.)
            amplified_p = normalized.masked_fill(~amplified, 0.)
            # A quotient product can itself be subnormal while many
            # such terms have a representable sum. Carry the dot in
            # binary units of 2**-24 until after the reduction. Even the
            # largest p/D times 2**24 is bounded by 2**24 / EPS;
            # selected products have tiny magnitude by construction.
            quotient_weighted = ((amplified_p / amplified_d) * (2.**24)
                                 * amplified_delta)
            # Both branches use one neighbor-axis dot reduction.
            dot = torch.where(amplified, quotient_weighted, weighted).sum(
                dim=-1, keepdim=True)
            dot = torch.where(amplified, dot * (2.**-24), dot)
            centered = torch.where(amplified, amplified_delta / amplified_d,
                                   delta) - dot
            # A finite centered difference may exceed FP32 *before* the
            # division by D, even though the final quotient is finite.
            # This occurs, for example, when one positive message competes
            # with many negative messages and D > 1. Recover only those
            # lanes. Their numerator is already enormous, so the original
            # (uncentered) weighted estimate is well conditioned here;
            # keep the centered/EPS expression on all small residuals.
            # Halve both original operands AND D, rather than materializing
            # the overflowing difference. No clipping or change to p.
            wide_residual = (valid & (denominator > 0.)
                             & torch.isfinite(denominator)
                             & (wide_delta | (torch.isinf(centered)
                                             & torch.isfinite(delta)))
                             & torch.isfinite(dot)
                             & torch.isfinite(g) & torch.isfinite(estimate))
            # Neutralize the unused quotient before division. In particular
            # its Inf numerator must not enter a higher-order D derivative.
            residual_divisor = torch.where(amplified, 1., first_divisor)
            residual = centered.masked_fill(wide_residual, 0.) / residual_divisor
            common = anchor * (eps_fraction / first_divisor)
            grad = (residual + common.masked_fill(wide_residual, 0.)) / last_divisor
            half_g = g.masked_fill(~wide_residual, 0.) * .5
            half_estimate = estimate.masked_fill(~wide_residual, 0.) * .5
            half_d = torch.where(wide_residual, denominator * .5, 1.)
            recovered = (half_g - half_estimate) / half_d
            grad = torch.where(wide_residual, recovered, grad)
            # The scaled all-tiny expression above remains the live analytic
            # graph, but it still rounds p/D, each enlarged product, their
            # sum and the final quotient separately. Even opposite equal
            # products can erase a representable signed tail. Use the same
            # exact stored-factor quotient as the near-root repair for
            # meaningful all-tiny rows, including D >= 1 (no amplification).
            # Exclude structural zero upstreams and ordinary constant rows
            # with no centered product or tiny EPS contribution; they need
            # no expensive integer reduction. A valid zero-weight lane can
            # still have a nonzero derivative and must not be masked out.
            with torch.no_grad():
                finite_inputs = (finite_endpoints & torch.isfinite(denominator)
                                 & (denominator > 0.)
                                 & torch.isfinite(weights).all(-1, keepdim=True)
                                 & (weights >= 0.).all(-1, keepdim=True))
                # The half-scale and combined-numerator paths protect the
                # range of individual operations, not cancellation in the
                # weighted sum or the EPS pseudo-mass. A wide lane can also
                # invalidate a *different*, otherwise small lane in its row.
                # Recover the whole valid row with the stored-factor quotient
                # (including zero weights), even if its true VJP overflows.
                # A nonfinite denominator or actual nonfinite input is not
                # recoverable under the stored-D contract.
                range_row = (wide | wide_delta.any(-1, keepdim=True)
                             | wide_residual.any(-1, keepdim=True)
                             | ~torch.isfinite(estimate)
                             | ~torch.isfinite(dot)
                             | (valid & ~torch.isfinite(grad)).any(-1, keepdim=True))
                finite_row = (finite_inputs & ~wide
                              & ~wide_delta.any(-1, keepdim=True)
                              & ~wide_residual.any(-1, keepdim=True))
                nonzero_g = _stored_fp32_nonzero(g)
                competition = (valid & _stored_fp32_nonzero(weights.resolve_neg())
                               & _gc_distinct_stored_upstream(g, anchor)).any(
                                   -1, keepdim=True)
                tiny = torch.finfo(torch.float32).tiny
                tiny_upstream = (g.abs().amax(-1, keepdim=True) <= 2 * tiny)
                tiny_common = ((common.abs() <= 2 * tiny)
                               & _stored_fp32_nonzero(anchor))
                tiny_rows = (finite_row & tiny_products
                             & (valid & nonzero_g).any(-1, keepdim=True)
                             & (competition | tiny_upstream | tiny_common))
                candidates = valid & tiny_rows
                if weights.shape[-1] > 1:
                    # The original near-root selection is unchanged. Use
                    # the centered scale rather than the raw common origin.
                    scale = ((delta.abs() + weighted.abs().sum(-1, keepdim=True))
                             / denominator + common.abs())
                    eligible = finite_row & ~amplified & ~tiny_products
                    candidates = candidates | (
                        valid & eligible & (scale > 0.)
                        & torch.isfinite(scale) & torch.isfinite(grad)
                        & (grad.abs() <= scale * (32 * torch.finfo(torch.float32).eps)))
                # Keep the original near-root and all-tiny selection, then
                # add finite-range rows. The integer repair is value-only;
                # the original live analytic VJP above still owns derivatives.
                candidates = candidates | (valid & finite_inputs & range_row)
                repaired = _repair_gc_weight_vjp(
                    weights, g, denominator, grad, candidates)
            if repaired is not grad:
                grad = (_RepairedGCWeightVJP.apply(grad, repaired)
                        if torch.is_grad_enabled() and grad.requires_grad else repaired)
            return grad.masked_fill(~valid, 0), None


def _normalize_gc_weights(weights: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """FP32 GC normalization; caller has already zeroed invalid weights."""
    if ((torch.is_grad_enabled() and weights.requires_grad)
            or torch.autograd.forward_ad.unpack_dual(weights).tangent is not None):
        return _GCWeightNormalization.apply(weights, valid)
    return weights / (EPS + weights.sum(dim=-1, keepdim=True))


class GeometryConvolution(nn.Module):
    """True spatial multiscale GC. No residual/normalization inside GC.

    Source indices are always provided by Neighborhood, not inferred
    using nearest positions (coincident points can carry distinct features).
    """
    def __init__(self, in_dim: int, out_dim: int, neighbors: Sequence[int], cfg: dict):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.neighbors = tuple(neighbors)
        if not self.neighbors or min(self.neighbors) < 1:
            raise ValueError("GC requires positive configured neighbor counts")
        self.radius_factor = cfg["radius_factor"]
        self.use_eigenvalues = cfg["use_eigenvalues"]
        self.include_unweighted_mean = cfg["include_unweighted_mean"]
        d = self.bottleneck_dim = _bottleneck(out_dim, cfg)
        options = {"act": cfg["activation"], "dropout": cfg["dropout"]}
        self.source = nn.Linear(in_dim, d)
        self.scales = nn.ModuleList(_ScaleMessages(d, cfg, cfg["weight_hidden_dims"])
                                    for _ in self.neighbors)
        s = len(self.neighbors)
        self.statistics = MLP(s * (15 if self.use_eigenvalues else 12),
                              cfg["stats_hidden_dims"], d, **options)
        self.scale_gate = MLP((s + 1) * d, cfg["scale_gate_hidden_dims"], s, **options)
        self.out = nn.Linear((4 if self.include_unweighted_mean else 3) * d, out_dim)

    def prepare(self, geometry: Neighborhood, message_chunk: int) -> PreparedNeighborhood:
        return geometry.prepare(self.neighbors, radius_factor=self.radius_factor,
                                use_eigenvalues=self.use_eigenvalues, message_chunk=message_chunk)

    def _aggregate_chunk(self, v, center_v, projected, geometry, prepared,
                         repair_wide, start, end, max_k):
        """All scales, full neighbor prefixes and output for one anchor block."""
        indices = geometry.indices[:, start:end, :max_k]
        center = center_v[:, :, start:end]
        neighbor = gather_tokens(v, indices)
        center_idx = geometry.center_indices[:, start:end]
        messages, means, validity, stats = [], [], [], []
        scale_geometry = geometry.iter_message_geometry(prepared, start, end, max_k)
        for (eta, radial), scale, static, (left_bank, right_bank) in zip(
                scale_geometry, self.scales, prepared.scales, projected):
            length = static.mask.shape[-1]
            mask = static.mask[:, start:end]
            m = scale.message(center, neighbor[..., :length, :], eta,
                              valid=mask, _eta_masked=True, _repair_wide=repair_wide)
            left = gather_tokens(left_bank, center_idx)[..., None, :]
            right = gather_tokens(right_bank, indices[..., :length])
            logits = scale.weight.from_projections(left, right, eta, valid=mask[:, None])
            with fp32(eta):
                valid_edge = mask[:, None]
                # Invalid values do not enter any reduction; in particular
                # the empty case has a finite denominator EPS.
                # The message is the fresh addcmul result, and the
                # weight product also owns its storage. Keep both explicit
                # isolation steps before either normalized or unweighted
                # reduction; do not modify any operand saved by autograd.
                m = _mask_owned_edges(m, ~valid_edge[..., None])
                w = _mask_owned_edges(
                    radial[:, None] * learned_gate_sigmoid(logits.float()),
                    ~valid_edge)
                # Normalize before multiplying/reducing messages:
                # an unnormalized weighted numerator can overflow even
                # when the specified normalized aggregate is finite.
                # Keep the exact epsilon denominator and gradients to w.
                normalized = _normalize_gc_weights(w, valid_edge)
                messages.append(_weighted_message_sum(normalized, m))
                if self.include_unweighted_mean:
                    count = mask.sum(dim=-1).clamp_min(1)[:, None, :, None].float()
                    means.append(zero_masked_mean(m, count))
            validity.append(mask.any(dim=-1))
            stats.append(static.stats[:, start:end])
        valid_scale = torch.stack(validity, dim=-1)[:, None]
        # Neither the gate nor the statistics branch contributes on a
        # fully empty row. Mask before their learned transforms too.
        # A valid anchor with no neighbors still retains its center
        # feature in the final W_o[v_i,0,0].
        has_scale = valid_scale.any(dim=-1)
        logits = self.scale_gate(torch.cat((center.float(), *messages), dim=-1),
                                 valid=has_scale)
        stat = self.statistics(torch.cat(stats, dim=-1), valid=has_scale[:, 0])
        with fp32(v):
            alpha = masked_softmax(logits, valid_scale)
            fused = _scale_gate_weighted_messages(
                logits, alpha, torch.stack(messages, dim=-2), valid=valid_scale)
            # A biased stats MLP must not introduce a nonzero empty-neighborhood feature.
            stat = stat.float().masked_fill(~valid_scale[:, 0].any(dim=-1)[..., None], 0)
            stat = stat[:, None].expand(-1, v.shape[1], -1, -1)
            parts = [center.float(), fused, stat]
            if self.include_unweighted_mean:
                parts.append(_scale_gate_weighted_messages(
                    logits, alpha, torch.stack(means, dim=-2), valid=valid_scale))
        y = self.out(torch.cat(parts, dim=-1))
        return zero_invalid(y, geometry.anchor_mask[:, start:end])

    @geometry_phase("gc")
    def forward(self, features: torch.Tensor, geometry: Neighborhood, *, message_chunk: int,
                checkpoint_chunks: bool = False):
        if message_chunk < 1:
            raise ValueError("message_chunk must be positive")
        x, ungrouped = _as_grouped(features, self.in_dim)
        if x.shape[0] != geometry.source_mask.shape[0] or x.shape[-2] != geometry.source_mask.shape[1]:
            raise ValueError("GC features do not match source geometry")
        prepared = self.prepare(geometry, message_chunk)
        v = zero_invalid(self.source(zero_invalid(x, geometry.source_mask)), geometry.source_mask)
        # A padding anchor's safe index zero may be a real source token.
        # It must not enter the scale gate or the final output projection.
        center_v = zero_invalid(gather_tokens(v, geometry.center_indices), geometry.anchor_mask)
        # One point-projection pair per scale, shared over anchor chunks.
        # These live point banks are inputs to each chunk's checkpoint;
        # do not recompute the banks separately for each anchor block.
        repair_wide = _may_have_wide_message_difference(v)
        projected = tuple(scale.weight.project_points(v) for scale in self.scales)
        outputs = []
        max_k = max(self.neighbors)
        replay_chunks = checkpoint_allowed(checkpoint_chunks)
        for start in range(0, geometry.anchor_count, message_chunk):
            end = min(start + message_chunk, geometry.anchor_count)
            args = (v, center_v, projected, geometry, prepared, repair_wide,
                    start, end, max_k)
            if replay_chunks:
                outputs.append(checkpoint(self._aggregate_chunk, *args,
                                          use_reentrant=False, preserve_rng_state=True))
            else:
                outputs.append(self._aggregate_chunk(*args))
        result = torch.cat(outputs, dim=-2)
        return result[:, 0] if ungrouped else result


# The absolute spacing of FP32 scores at 2**8 is 2**-15. At larger
# common row offsets, rounding bias-distance before softmax can discard
# a meaningful part (or all) of a competing key's distance penalty.
# Preserve the native path for normal-scale rows.
_CGC_LOGIT_SHIFT_MIN = 2.**8
_CGC_LOGIT_REPAIR_ITEMS = 65536


class _CenteredCGCLogits(torch.autograd.Function):
    """Recover relative CGC log scores from the stored FP32 operands.

    Softmax is invariant to a common row offset. Select the *exact*
    maximum of the unrounded bias-distance scores, then round each
    difference from that maximum once. The reference is a numerical
    origin, not an additional learned term: VJP and JVP pass through the
    native bias-distance graph (including the shared geometry broadcast).
    """

    @staticmethod
    def forward(ctx, ordinary, rows, bias, distance):
        repaired = ordinary.clone()
        keys = ordinary.shape[-1]
        distance = distance.expand_as(ordinary)
        row_chunk = max(1, _CGC_LOGIT_REPAIR_ITEMS // keys)
        for start in range(0, rows.numel(), row_chunk):
            ix = torch.unravel_index(rows[start:start + row_chunk],
                                     ordinary.shape[:-1])
            high, b, d = ordinary[ix], bias[ix], distance[ix]
            # A learned nonfinite bias is not a numerical origin. Keep
            # the entire original row in that case. A finite bias with
            # +Inf distance is the original saturated distance kernel.
            finite_bias = torch.isfinite(b).all(-1, keepdim=True)
            ties = (high == high.amax(-1, keepdim=True)) & finite_bias
            # Rounding is monotonic; only equal *rounded* maxima can
            # conceal a different exact maximum. FastTwoSum, with the
            # larger-magnitude operand first, recovers the low word
            # without overflowing the finite top score. Isolate all
            # non-tied lanes before arithmetic, including -Inf scores.
            a = b.masked_fill(~ties, 0.)
            c = -d.masked_fill(~ties, 0.)
            h = high.masked_fill(~ties, 0.)
            a_first = a.abs() >= c.abs()
            large = torch.where(a_first, a, c)
            small = torch.where(a_first, c, a)
            low = small - (h - large)
            origin = low.masked_fill(~ties, -torch.inf).argmax(-1, keepdim=True)
            del a, c, h, a_first, large, small, low, ties
            b0 = b.gather(-1, origin).masked_fill(~finite_bias, 0.)
            d0 = d.gather(-1, origin).masked_fill(~finite_bias, 0.)

            # Recenter in the exact integer units of the four stored
            # terms, rather than subtracting an already-rounded score.
            # The exact origin matters: using an arbitrary tied key can
            # leave another huge common offset among the best keys.
            # Bound the integer workspace even if a legal row is wider
            # than the repair block. Row selection itself still uses a
            # complete key row, as required by the all-pairs kernel.
            key_chunk = max(1, _CGC_LOGIT_REPAIR_ITEMS // b.shape[0])
            for k in range(0, keys, key_chunk):
                stop = min(k + key_chunk, keys)
                bj, dj = b[:, k:stop], d[:, k:stop]
                finite = finite_bias & torch.isfinite(dj)
                terms = torch.stack((
                    bj.masked_fill(~finite, 0.),
                    -dj.masked_fill(~finite, 0.),
                    -b0.expand_as(bj),
                    d0.expand_as(dj)), dim=-1)
                value = _exact_four_term_sum(terms.reshape(-1, 4)).reshape_as(bj)
                value = value.masked_fill(~finite, -torch.inf)
                repaired[ix + (slice(k, stop),)] = torch.where(
                    finite_bias, value, high[:, k:stop])
        return repaired

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None

    @staticmethod
    def jvp(ctx, dordinary, _rows, _bias, _distance):
        return dordinary


def _cgc_log_weights(bias: torch.Tensor, squared_distance: torch.Tensor):
    """Stable FP32 CGC log weights before the existing native softmax.

    Bias is [B,G,Q,K]; squared_distance is [B,Q,K], shared over groups.
    Only large finite top-score rows need the relative-score repair.
    Genuine nonfinite learned biases / NaN scores keep native behavior;
    +Inf distance with finite bias remains a zero-probability key.
    The stored dynamic bias and stored squared distance themselves are
    not recomputed. Normal rows keep their original FP32 score bits.
    """
    distance = squared_distance[:, None]
    ordinary = -distance + bias
    with torch.no_grad():
        # no_grad does not disable forward AD; discrete selection uses
        # primal values only. A NaN or +Inf maximum is never repaired.
        top = ordinary.detach().amax(-1)
        selected = torch.isfinite(top) & (top.abs() >= _CGC_LOGIT_SHIFT_MIN)
        rows = selected.reshape(-1).nonzero(as_tuple=True)[0]
    if rows.numel() == 0:
        return ordinary
    return _CenteredCGCLogits.apply(ordinary, rows, bias.detach(), distance.detach())



class _CGCJointDirectionValues(torch.autograd.Function):
    """Joint finite bias/distance softmax direction, with live analytic AD.

    For stored probabilities p and the two stored directional banks b,d,
    use p_i * (sum(p_j)*(b_i-d_i) - sum(p_j*b_j) + sum(p_j*d_j)).
    Never materialize or round b_i-d_i before the competition reduction.
    The pairwise convention, also used by the shared softmax range repair,
    preserves invariance to either bank's common direction even when the
    stored probabilities do not sum to exactly one.
    """

    @staticmethod
    def forward(ctx, ordinary, p, db, dd):
        # dd is geometry-only [B,1,Q,K]; expand as a view over groups.
        negative_dd = (-dd).expand_as(p)
        dd = dd.expand_as(p)
        width = p.shape[-1]
        # A single nonzero bank already uses the existing softmax JVP.
        # Preserve genuine nonfinite propagation, including at p == 0.
        finite = (torch.isfinite(p) & torch.isfinite(db)
                  & torch.isfinite(dd)).all(-1)
        selected = (finite & _stored_fp32_nonzero(db).any(-1)
                    & _stored_fp32_nonzero(dd).any(-1))
        indices = selected.reshape(-1).nonzero(as_tuple=True)[0]
        repaired = ordinary.clone()
        if indices.numel() == 0:
            return repaired
        # The bit pattern of the least FP32 subnormal is a unit converter
        # for the integer accumulator, not a floating arithmetic operand.
        unit = p.new_ones((), dtype=torch.int32).view(torch.float32).expand_as(p)
        banks = (p, db, p, negative_dd)
        row_chunk = max(1, min(256, _WEIGHTED_REPAIR_ITEMS // width))
        for start in range(0, indices.numel(), row_chunk):
            ids = indices[start:start + row_chunk]
            ix = torch.unravel_index(ids, p.shape[:-1])
            dot, _ = _product_row_digits(banks, ix, width, p.device)
            _carry_product_digits(dot)
            mass, _ = _product_row_digits((p, unit), ix, width, p.device)
            _carry_product_digits(mass)
            # Nonnegative probabilities <=1, even an int64-sized row fits
            # in 8 limbs in units 2**-149. The signed dot uses 21 limbs in
            # units 2**-298, with headroom for both directional banks.
            mass = mass[:, :8]
            count = ids.numel()
            # Independently bound final per-lane integer scratch; a legal
            # key row can be wider than the shared product block budget.
            lane_chunk = max(1, 2048 // count)
            for k in range(0, width, lane_chunk):
                stop = min(k + lane_chunk, width)
                at = ix + (slice(k, stop),)
                size = stop - k
                residual = (-dot[:, None, :]).expand(-1, size, -1).reshape(
                    -1, dot.shape[-1]).clone()
                lane_mass = mass[:, None, :].expand(-1, size, -1).reshape(-1, 8)
                _accumulate_probability_mass_product(
                    residual, lane_mass, db[at].reshape(-1))
                _accumulate_probability_mass_product(
                    residual, lane_mass, -dd[at].reshape(-1))
                repaired[at] = _round_scaled_fp32_radix(
                    residual, p[at].reshape(-1), -298).reshape(count, size)
        return repaired

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None

    @staticmethod
    def jvp(ctx, dordinary, _dp, _db, _dd):
        return dordinary


class _CGCJointSoftmaxForwardAD(torch.autograd.Function):
    """Keep the original CGC probability graph; replace only the joint JVP."""

    @staticmethod
    def forward(ctx, probabilities, bias, squared_distance):
        ctx.save_for_forward(probabilities)
        ctx.set_materialize_grads(False)
        return probabilities.clone()

    @staticmethod
    def backward(ctx, grad_output):
        # All reverse gradients already flow through the original probability
        # graph (including bias-distance and the shared geometry broadcast).
        return grad_output, None, None

    @staticmethod
    def jvp(ctx, _dprobabilities, db, dd):
        (p,) = ctx.saved_tensors
        with fp32(p):
            # Both directions are present at the only production entry.
            # Keep the native analytic JVP graph for ordinary mixed AD.
            if db is None and dd is None:
                return torch.zeros_like(p)
            if db is None:
                return _softmax_jacobian_action(p, -dd[:, None].expand_as(p), -1)
            if dd is None:
                return _softmax_jacobian_action(p, db, -1)
            dd = dd[:, None]
            ordinary = _softmax_jacobian_action(p, -dd + db, -1)
            return _CGCJointDirectionValues.apply(
                ordinary, p.detach(), db.detach().resolve_neg(),
                dd.detach().resolve_neg())


def _cgc_softmax_weights(bias: torch.Tensor, squared_distance: torch.Tensor):
    """CGC learned bias minus squared distance, then existing FP32 softmax.

    Only simultaneous dual directions use the fused directional boundary.
    No new reverse-only graph, softmax primal, parameters, or persistent
    geometry state. Nonfinite source tangents remain outside exact recovery.
    """
    with fp32(bias):
        ad = torch.autograd.forward_ad
        b, db = ad.unpack_dual(bias)
        d, dd = ad.unpack_dual(squared_distance)
        if db is None or dd is None:
            return fp32_softmax(_cgc_log_weights(bias, squared_distance), dim=-1)
        probabilities = fp32_softmax(_cgc_log_weights(b, d), dim=-1)
        return _CGCJointSoftmaxForwardAD.apply(probabilities, bias, squared_distance)


class _CGCWideDistanceDirectionValues(torch.autograd.Function):
    """Recover selected finite-source squared-distance competition JVPs.

    For stored coordinates r, directions dr and learned bias direction b,
    the exact score direction is g = b - 2*sum(r*dr). Never materialize
    g as a float. The pairwise softmax derivative is
        p_i * (sum_j(p_j)*g_i - sum_j(p_j*g_j)).
    The score bank uses units 2**-298, probability units 2**-149,
    and their products 2**-447. Round only the final scaled residual.
    """

    @staticmethod
    def _lane_score(p, bias_direction, relative, direction, ix, start, stop):
        at = ix + (slice(start, stop),)
        b = bias_direction[at].reshape(-1, 1)
        q = p[at].reshape(-1)
        # Twice three finite coordinate products and one finite bias fit within
        # 19 signed radix-2**30 limbs: < 2**259 in units of 2**-298.
        # The scale gate uses the same bank with a direct logit direction
        # and no geometry, without allocating fictitious coordinates.
        score = torch.zeros((q.numel(), 19), dtype=torch.int64, device=p.device)
        if relative is not None:
            # Geometry belongs to B,Q,K and is shared, not repeated over G.
            geom_at = (ix[0], ix[2], slice(start, stop), slice(None))
            r = relative[geom_at].reshape(-1, 3)
            dr = direction[geom_at].reshape(-1, 3)
            _accumulate_fp32_products(score, -r, dr)
            score.mul_(2)
        _accumulate_fp32_products(score, b, torch.ones_like(b))
        magnitude, negative = _radix_magnitude(score)
        return q, magnitude, negative

    @staticmethod
    def _row_moments(p, bias_direction, relative, direction, ix, count, key_chunk):
        width = p.shape[-1]
        mass = torch.zeros((count, 8), dtype=torch.int64, device=p.device)
        dot = torch.zeros((count, 27), dtype=torch.int64, device=p.device)
        for k in range(0, width, key_chunk):
            stop = min(k + key_chunk, width)
            q, score, negative = _CGCWideDistanceDirectionValues._lane_score(
                p, bias_direction, relative, direction, ix, k, stop)
            # Probability <= 1: six limbs in units 2**-149.
            prob = _fp32_word_integer(
                q.contiguous().view(torch.int32).to(torch.int64) & 0x7fffffff
            )[:, :6]
            mass[:, :6].add_(prob.reshape(count, stop-k, 6).sum(1))
            _carry_product_digits(mass)
            weighted = _unsigned_radix_product(prob, score)
            signed = torch.where(negative[:, None], -weighted, weighted)
            dot[:, :weighted.shape[-1]].add_(
                signed.reshape(count, stop-k, -1).sum(1))
            _carry_product_digits(dot)
        return mass, dot

    @staticmethod
    def _lane_residual(p, bias_direction, relative, direction, ix, k, stop, mass, dot):
        size = stop-k
        q, score, negative = _CGCWideDistanceDirectionValues._lane_score(
            p, bias_direction, relative, direction, ix, k, stop)
        lane_mass = mass[:, None, :].expand(-1, size, -1).reshape(-1, 8)
        product = _unsigned_radix_product(lane_mass, score)
        residual = torch.where(negative[:, None], -product, product)
        residual.sub_(dot[:, None, :].expand(-1, size, -1).reshape(-1, 27))
        return q, residual

    @staticmethod
    def forward(ctx, ordinary, p, bias_direction, relative, direction, rows):
        result = ordinary.clone()
        width = p.shape[-1]
        row_chunk = max(1, min(256, 2048 // width))
        for start in range(0, rows.numel(), row_chunk):
            ids = rows[start:start + row_chunk]
            ix = torch.unravel_index(ids, p.shape[:-1])
            count = ids.numel()
            key_chunk = max(1, 2048 // count)
            mass, dot = _CGCWideDistanceDirectionValues._row_moments(
                p, bias_direction, relative, direction, ix, count, key_chunk)
            for k in range(0, width, key_chunk):
                stop = min(k + key_chunk, width)
                q, residual = _CGCWideDistanceDirectionValues._lane_residual(
                    p, bias_direction, relative, direction, ix, k, stop, mass, dot)
                result[ix + (slice(k, stop),)] = _round_scaled_fp32_radix(
                    residual, q, -447).reshape(count, stop-k)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        # Preserve the ordinary analytic tangent graph, as for the
        # existing selected-value repairs. Extreme mixed derivatives
        # of a nonfinite intermediate are not repaired here.
        return grad_output, None, None, None, None, None

    @staticmethod
    def jvp(ctx, dordinary, _dp, _db, _dr, _ddr, _rows):
        return dordinary


# Allow for rounding of three local coordinate products, their reduction
# and the native directional score/softmax arithmetic. This is a risk
# selector, not an error bound or a promise of full-domain rounding.
_CGC_DISTANCE_DIRECTION_RISK = 2.0 ** -18


def _cgc_distance_direction_risk(p, ordinary, r, dr):
    """Find finite-distance rows with weak competition at local error scale.

    A finite rounded 2*dot(r,dr) can erase a weak term *before* the
    softmax removes a shared large direction. Test the original product
    magnitudes on keys with stored nonzero probability, not the already
    rounded distance derivative (which can itself be zero). A direction
    at zero probability contributes nothing to the pairwise action.
    Work in [B,Q,K,3] before broadcasting over independent groups.
    """
    supported = _stored_fp32_nonzero(p)
    active = (_stored_fp32_nonzero(r) & _stored_fp32_nonzero(dr)).any(-1)
    live = (active[:, None] & supported).any(-1)
    # May overflow/underflow even for finite stored factors. Overflow
    # is itself a candidate, and a stored nonzero product below the
    # normal range is a candidate even when native arithmetic flushes it.
    product_peak = (r.abs() * dr.abs()).amax(-1)
    peak = product_peak[:, None].masked_fill(~supported, 0.).amax(-1, keepdim=True)
    threshold = (peak * _CGC_DISTANCE_DIRECTION_RISK) * p
    near = (supported & (ordinary.abs() <= threshold)).any(-1)
    wide = (~torch.isfinite(peak) |
            (peak < torch.finfo(torch.float32).tiny)).squeeze(-1)
    return live & (near | wide | (~torch.isfinite(ordinary)).any(-1))


def _cgc_geometry_softmax_weights(bias, squared_distance, relative):
    """Actual CGC boundary with access to live, pre-square geometry factors.

    Keep the EC-230 probability/analytic direction graph intact.
    Recover from finite pre-square factors when the local JVP is
    nonfinite (EC-231), or a finite local JVP risks hiding weak
    probability competition at its rounding scale (EC-232).
    The public squared norm still returns its own FP32 derivative;
    neither its local overflow nor its rounding constrains this
    selected downstream action.
    """
    with fp32(bias):
        ad = torch.autograd.forward_ad
        result = _cgc_softmax_weights(bias, squared_distance)
        r, dr = ad.unpack_dual(relative)
        if dr is None:
            return result
        _, dd = ad.unpack_dual(squared_distance)
        if dd is None:
            return result
        probabilities, ordinary = ad.unpack_dual(result)
        if ordinary is None:
            return result
        b_primal, db = ad.unpack_dual(bias)
        with torch.no_grad():
            # Preserve the existing wide-distance domain and genuine
            # nonfinite-source propagation. Finite local distance
            # directions may also have lost a weak pre-square term.
            lost = (~torch.isfinite(dd)).any(-1)
            finite_geometry = (torch.isfinite(r) & torch.isfinite(dr)).all(-1).all(-1)
            eligible = (finite_geometry[:, None]
                        & torch.isfinite(probabilities).all(-1)
                        & torch.isfinite(b_primal).all(-1))
            if db is not None:
                eligible &= torch.isfinite(db).all(-1)
            risk = _cgc_distance_direction_risk(
                probabilities.detach(), ordinary.detach(),
                r.detach(), dr.detach())
            selected = eligible & (lost[:, None] | risk)
            rows = selected.reshape(-1).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return result
        b = (probabilities.new_zeros(()).expand_as(probabilities)
             if db is None else db.detach().resolve_neg())
        repaired = _CGCWideDistanceDirectionValues.apply(
            ordinary, probabilities.detach(), b,
            r.detach().resolve_neg(), dr.detach().resolve_neg(), rows)
        return ad.make_dual(probabilities, repaired)


class _CGCWideMessageDirectionValues(torch.autograd.Function):
    """Contract a range-risk softmax direction with its actual edge messages.

    The score and row moments are those of the geometry softmax, or of
    a direct learned scale gate when no geometry is supplied. For each
    output channel, sum p_i*(mass*g_i-dot)*m_i + p_i*dm_i, where g_i is
    the unrounded score direction. The first term's integer unit is
    2**-745; align the direct message term (2**-298) before rounding.
    A nonfinite *source* is not an exact-recovery operand.
    """

    @staticmethod
    def forward(ctx, ordinary, p, bias_direction, relative, direction,
                messages, dmessages, selected):
        result = ordinary.clone()
        width, channels = messages.shape[-2:]
        # One row-moment bank per selected probability row, not per channel.
        # Bound each key/channel product scratch independently.
        rows = selected.any(-1).reshape(-1).nonzero(as_tuple=True)[0]
        row_chunk = max(1, min(64, 2048 // width))
        for start in range(0, rows.numel(), row_chunk):
            ids = rows[start:start + row_chunk]
            ix = torch.unravel_index(ids, p.shape[:-1])
            count = ids.numel()
            mass, dot = _CGCWideDistanceDirectionValues._row_moments(
                p, bias_direction, relative, direction, ix, count,
                max(1, 2048 // count))
            for c in range(0, channels, 16):
                end = min(c+16, channels)
                size = end-c
                out_at = ix + (slice(c, end),)
                live = selected[out_at]
                if not live.any():
                    continue
                # A 44-limb signed bank covers the products, a signed
                # int64-sized key axis, and the final rounding guard.
                total = torch.zeros((count*size, 44), device=p.device, dtype=torch.int64)
                direct = (torch.zeros((count*size, 21), device=p.device, dtype=torch.int64)
                          if dmessages is not None else None)
                key_chunk = max(1, 2048 // (count*size))
                for k in range(0, width, key_chunk):
                    stop = min(k+key_chunk, width)
                    nk = stop-k
                    q, residual = _CGCWideDistanceDirectionValues._lane_residual(
                        p, bias_direction, relative, direction, ix, k, stop, mass, dot)
                    magnitude, negative = _radix_magnitude(residual)
                    prob = _fp32_word_integer(
                        q.contiguous().view(torch.int32).to(torch.int64) & 0x7fffffff
                    )[:, :6]
                    weighted = _unsigned_radix_product(prob, magnitude)
                    at = ix + (slice(k, stop), slice(c, end))
                    # Invalid channels retain the original result. Zero
                    # their scratch factors before decoding FP32 storage.
                    m = messages[at].masked_fill(~live[:, None, :], 0.)
                    bits = m.contiguous().view(torch.int32).to(torch.int64).reshape(-1)
                    word = _fp32_word_integer(bits & 0x7fffffff)
                    factors = weighted[:, None, :].expand(-1, size, -1).reshape(-1, 33)
                    term = _unsigned_radix_product(word, factors)
                    sign = (negative[:, None] ^ (bits.reshape(-1, size) < 0)).reshape(-1)
                    term = torch.where(sign[:, None], -term, term)
                    total[:, :43].add_(
                        term.reshape(count, nk, size, 43).sum(1).reshape(-1, 43))
                    _carry_product_digits(total)
                    if direct is not None:
                        dm = dmessages[at].masked_fill(~live[:, None, :], 0.)
                        qrows = q.reshape(count, 1, nk).expand(-1, size, -1)
                        _accumulate_fp32_products(
                            direct, qrows.reshape(-1, nk),
                            dm.transpose(1, 2).reshape(-1, nk))
                        _carry_product_digits(direct)
                if direct is not None:
                    # 447 = 14*30+27. Canonical low limbs shifted by 27
                    # still fit int64; keep the signed top limb.
                    total[:, 14:35].add_(direct << 27)
                    _carry_product_digits(total)
                rounded = _round_fp32_radix(total, -745).reshape(count, size)
                result[out_at] = torch.where(live, rounded, result[out_at])
        return result

    @staticmethod
    def backward(ctx, grad_output):
        # Keep the original analytic tangent graph (ordinary mixed AD);
        # this is a selected-value repair, not a new reverse-only graph.
        return grad_output, None, None, None, None, None, None, None

    @staticmethod
    def jvp(ctx, dordinary, _dp, _db, _dr, _ddr, _dm, _ddm, _selected):
        return dordinary


# A conservative output-scale selector, not a full-domain rounding bound.
_CGC_MESSAGE_DIRECTION_RISK = 2.0 ** -18


def _cgc_normal_message_direction_risk(p, dp, messages, dmessages, ordinary,
                                       supported):
    """Per-channel risk of losing a normal weight JVP's low word.

    Contraction can expose the rounded-off tail by cancellation, by
    rounding a tiny final product, or by crossing the overflow midpoint.
    The relative cancellation threshold alone can underflow, and a
    result near FP32 max need not be small relative to its factors.
    Use stored magnitude words for the absolute range guards, including
    subnormal messages on FTZ devices. These guards are candidates,
    not a full-domain error bound.
    """
    dp_peak = dp.abs().masked_fill(~supported, 0.).amax(-1, keepdim=True)
    # FP32 nonnegative magnitude words have the same ordering as
    # their finite values. This also avoids losing subnormal activity
    # in a floating-point max/min reduction.
    m_peak_word = (messages.resolve_neg().view(torch.int32)
                   & 0x7fffffff).amax(-2)
    m_peak = m_peak_word.view(torch.float32)
    peak = dp_peak * m_peak
    if dmessages is not None:
        p_peak = p.abs().amax(-1, keepdim=True)
        dm_peak = torch.maximum(dmessages.amax(-2), -dmessages.amin(-2))
        peak = torch.maximum(peak, p_peak * dm_peak)
    magnitude_word = ordinary.resolve_neg().view(torch.int32) & 0x7fffffff
    # Include the normal/subnormal transition (the first normal binade)
    # and a relative guard of 64 ULPs below the maximum finite word.
    # The latter uses the same approximate scale as 2**-18 at FP32 max.
    # Nonfinite ordinary results remain candidates as before.
    edge = ((magnitude_word < 0x01000000)
            | (magnitude_word >= 0x7f7fffbf))
    return ((m_peak_word != 0)
            & (edge | (ordinary.abs() <= peak * _CGC_MESSAGE_DIRECTION_RISK)))


def _cgc_weighted_messages(bias, squared_distance, relative, messages):
    """CGC's probability-to-message boundary, preserving its original primal.

    A genuine FP32 overflow at the exposed weight JVP need not overflow
    the weighted message sum. Conversely, a zero/subnormal stored weight
    JVP can hide a nonzero product with a large message (or lose the low
    word needed for a joint message direction). Even finite normal weight
    directions can lose a tail exposed by near-cancellation or a final
    message range boundary. Re-read the live score factors in these
    cases and round only after the full contraction.
    """
    with fp32(bias):
        ad = torch.autograd.forward_ad
        weights = _cgc_geometry_softmax_weights(bias, squared_distance, relative)
        result = _weighted_message_sum(weights, messages)
        p, dp = ad.unpack_dual(weights)
        if dp is None:
            return result
        primal, ordinary = ad.unpack_dual(result)
        if ordinary is None:
            return result
        b, db = ad.unpack_dual(bias)
        r, dr = ad.unpack_dual(relative)
        m, dm = ad.unpack_dual(messages)
        # Geometry and/or the actual bias direction must be available;
        # do not infer an upstream direction from a rounded local Inf.
        if dr is None and db is None:
            return result
        with torch.no_grad():
            wide = (~torch.isfinite(dp)).any(-1)
            # The exposed FP32 tangent may have already rounded to signed
            # zero, so inspect its storage rather than dp != 0. Only keys
            # with stored nonzero probability can participate in the
            # pairwise action. A genuinely absent source direction or
            # a single supported key cannot produce a hidden competition.
            supported = _stored_fp32_nonzero(p)
            tiny_lane = ((dp.detach().view(torch.int32) & 0x7fffffff)
                         < 0x00800000) & supported
            active = torch.zeros_like(supported)
            if db is not None:
                active |= _stored_fp32_nonzero(db)
            if dr is not None:
                active |= (_stored_fp32_nonzero(r)
                           & _stored_fp32_nonzero(dr)).any(-1)[:, None]
            active_competition = ((supported.sum(-1) > 1)
                                  & (active & supported).any(-1))
            tiny_competition = tiny_lane.any(-1) & active_competition
            range_risk = wide | tiny_competition
            eligible = ((range_risk | active_competition)
                        & torch.isfinite(p).all(-1)
                        & torch.isfinite(b).all(-1)
                        & torch.isfinite(r).all(-1).all(-1)[:, None])
            if dr is not None:
                eligible &= torch.isfinite(dr).all(-1).all(-1)[:, None]
            if db is not None:
                eligible &= torch.isfinite(db).all(-1)
            if not eligible.any():
                return result
            normal_rows = eligible & active_competition & ~range_risk
            selected = (eligible & range_risk)[..., None].expand_as(ordinary).clone()
            if normal_rows.any():
                # Only the selected channels enter the existing exact
                # 44-limb contraction; normal strong outputs are untouched.
                selected |= normal_rows[..., None] & _cgc_normal_message_direction_risk(
                    p, dp, m, dm, ordinary, supported)
            selected &= torch.isfinite(m).all(-2)
            if dm is not None:
                selected &= torch.isfinite(dm).all(-2)
        if not selected.any():
            return result
        db = (p.new_zeros(()).expand_as(p) if db is None else db.detach().resolve_neg())
        dr = (r.new_zeros(()).expand_as(r) if dr is None else dr.detach().resolve_neg())
        repaired = _CGCWideMessageDirectionValues.apply(
            ordinary, p.detach(), db, r.detach().resolve_neg(), dr,
            m.detach().resolve_neg(), None if dm is None else dm.detach().resolve_neg(),
            selected)
        return ad.make_dual(primal, repaired)


def _scale_gate_weighted_messages(logits, weights, messages, *, valid=None):
    """Fuse actual scale messages without prematurely rounding the gate JVP.

    GC supplies its existing masked probabilities (also reused by its
    optional mean branch), CGC its unmasked probabilities. Preserve the
    original weighted primal and VJP. Only selected finite-source output
    channels re-read the stored gate direction before the softmax
    contraction, in the same pairwise convention as the edge softmax.
    """
    result = _weighted_message_sum(weights, messages)
    ad = torch.autograd.forward_ad
    p, dp = ad.unpack_dual(weights)
    if dp is None:
        return result
    primal, ordinary = ad.unpack_dual(result)
    if ordinary is None:
        return result
    with fp32(weights):
        # The existing softmax consumes FP32 logits, including in BF16
        # autocast; use precisely the same stored direction here.
        g, dg = ad.unpack_dual(logits.float())
        if dg is None:
            return result
        m, dm = ad.unpack_dual(messages)
        with torch.no_grad():
            if valid is not None:
                # Invalid logits/directions do not participate in the
                # masked softmax. Do not turn an ignored NaN into a
                # nonfinite integer operand, or revive an empty row.
                g = g.masked_fill(~valid, 0.)
                dg = dg.masked_fill(~valid, 0.)
            supported = _stored_fp32_nonzero(p)
            active = ((supported.sum(-1) > 1)
                      & (supported & _stored_fp32_nonzero(dg)).any(-1))
            eligible = (active & torch.isfinite(p).all(-1)
                        & torch.isfinite(g).all(-1)
                        & torch.isfinite(dg).all(-1))
            if not eligible.any():
                return result
            tiny = (((dp.detach().resolve_neg().view(torch.int32) & 0x7fffffff)
                     < 0x00800000) & supported).any(-1)
            wide = (~torch.isfinite(dp)).any(-1)
            risky = eligible & (tiny | wide)
            normal = eligible & ~risky
            selected = risky[..., None].expand_as(ordinary).clone()
            if normal.any():
                selected |= normal[..., None] & _cgc_normal_message_direction_risk(
                    p, dp, m, dm, ordinary, supported)
            selected &= torch.isfinite(m).all(-2)
            if dm is not None:
                selected &= torch.isfinite(dm).all(-2)
        if not selected.any():
            return result
        repaired = _CGCWideMessageDirectionValues.apply(
            ordinary, p.detach(), dg.detach().resolve_neg(), None, None,
            m.detach().resolve_neg(), None if dm is None else dm.detach().resolve_neg(),
            selected)
        return ad.make_dual(primal, repaired)


class ContinuousGeometryConvolution(nn.Module):
    """All-pairs differentiable continuous kernel, without discrete KNN.

    No observation-specific radius, eigenvalue, density or unweighted
    mean path is constructed. The geometry object can be shared by all
    CGCs using current-layer references U; replace it after reference update.
    """
    def __init__(self, in_dim: int, out_dim: int, kernel_scales: Sequence[float],
                 cfg: dict, bias_hidden_dims: Sequence[int]):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.kernel_scales = tuple(kernel_scales)
        if not self.kernel_scales:
            raise ValueError("CGC requires nonempty continuous kernel scales")
        for i, scale in enumerate(self.kernel_scales):
            require_fp32_scalar(scale, f"CGC kernel scale[{i}]", positive=True)
        d = self.bottleneck_dim = _bottleneck(out_dim, cfg)
        options = {"act": cfg["activation"], "dropout": cfg["dropout"]}
        self.source = nn.Linear(in_dim, d)
        self.scales = nn.ModuleList(_ScaleMessages(d, cfg, bias_hidden_dims)
                                    for _ in self.kernel_scales)
        self.scale_gate = MLP((len(self.scales) + 1) * d, cfg["scale_gate_hidden_dims"],
                              len(self.scales), **options)
        self.out = nn.Linear(2 * d, out_dim)

    @geometry_phase("cgc")
    def forward(self, features: torch.Tensor, geometry: ContinuousGeometry, *, message_chunk: int):
        if message_chunk < 1:
            raise ValueError("message_chunk must be positive")
        x, ungrouped = _as_grouped(features, self.in_dim)
        if x.shape[0] != geometry.references.shape[0] or x.shape[-2] != geometry.token_count:
            raise ValueError("CGC features do not match continuous references")
        v = self.source(x)
        repair_wide = _may_have_wide_message_difference(v)
        projected = tuple(scale.weight.project_points(v) for scale in self.scales)
        outputs = []
        for start in range(0, geometry.token_count, message_chunk):
            end = min(start + message_chunk, geometry.token_count)
            center = v[:, :, start:end]
            neighbor = v[:, :, None, :, :]
            messages = []
            scale_geometry = geometry.iter_scale_geometry(start, end, self.kernel_scales)
            for (eta, squared_distance), scale, (left, right) in zip(
                    scale_geometry, self.scales, projected):
                m = scale.message(center, neighbor, eta, _repair_wide=repair_wide)
                bias = scale.weight.from_projections(left[:, :, start:end, None],
                                                    right[:, :, None], eta)
                with fp32(eta):
                    messages.append(_cgc_weighted_messages(
                        bias.float(), squared_distance, eta[..., :3], m))
            logits = self.scale_gate(torch.cat((center.float(), *messages), dim=-1))
            with fp32(v):
                alpha = fp32_softmax(logits, dim=-1)
                fused = _scale_gate_weighted_messages(
                    logits, alpha, torch.stack(messages, dim=-2))
            outputs.append(self.out(torch.cat((center.float(), fused), dim=-1)))
        result = torch.cat(outputs, dim=-2)
        return result[:, 0] if ungrouped else result
