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

from ._precision import fp32
from ._fp32_words import (_mantissa_product_parts, sum_words,
                          _accumulate_fp32_products, _carry_product_digits,
                          _round_fp32_radix, _round_scaled_fp32_radix,
                          _radix_magnitude, _unsigned_radix_product, _fp32_word_integer)


def _softplus_jacobian_action(x, grad_output):
    """Legacy EOS direction helper, retained until loss migration."""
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


def fp32_softplus(x: torch.Tensor) -> torch.Tensor:
    """Default Softplus (beta=1, threshold=20) in FP32 for sizes and EOS."""
    with fp32(x):
        return F.softplus(x.float())


# Historical import compatibility only. Production callers use nn.LayerNorm
# directly, retaining its native autocast, affine parameters and gradients.
RangeSafeLayerNorm = nn.LayerNorm


def learned_tanh(x: torch.Tensor) -> torch.Tensor:
    """Native feature tanh, with the caller's dtype and autocast policy."""
    return torch.tanh(x)


def fp32_geometry_tanh(x: torch.Tensor) -> torch.Tensor:
    """FP32 tanh for geometric message kernels and continuous U updates."""
    with fp32(x):
        return torch.tanh(x.float())


def _sigmoid_slope_factor(x):
    """Legacy complementary-gate recovery factor; not a native sigmoid path."""
    # Choose a smooth signed half-line rather than abs() at its cusp.
    negative_magnitude = torch.where(x >= 0, -x, x)
    half_exp = torch.exp(0.5 * negative_magnitude)
    return half_exp / (1.0 + half_exp * half_exp)


def _sigmoid_jacobian_action(logits, grad_output):
    """Legacy complementary-gate logit derivative until fusion migration."""
    with fp32(logits):
        # sigma'(x) = exp(-|x|)/(1+exp(-|x|))**2.
        # Apply the two bounded factors before rounding the small slope.
        # Do not differentiate a rounded, saturated forward output.
        factor = _sigmoid_slope_factor(logits.float())
        grad = (grad_output.float() * factor) * factor
        # Respect actual affine/logit dtype, including feature autocast.
        return grad.to(logits.dtype)


def learned_gate_sigmoid(logits: torch.Tensor) -> torch.Tensor:
    """Native sigmoid; callers own any explicit FP32 boundary."""
    return torch.sigmoid(logits)


def learned_silu(x: torch.Tensor) -> torch.Tensor:
    """Native SiLU for feature activations."""
    return F.silu(x)


def learned_gelu(x: torch.Tensor) -> torch.Tensor:
    """Native exact GELU for feature activations."""
    return F.gelu(x, approximate="none")


def activation(name: str) -> nn.Module:
    """Ordinary elementwise activations; SwiGLU is a separate FFN."""
    choices = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU,
               "tanh": nn.Tanh, "identity": nn.Identity}
    try:
        return choices[name](approximate="none") if name == "gelu" else choices[name]()
    except KeyError:
        raise ValueError(f"unsupported MLP activation: {name!r}") from None


class MLP(nn.Module):
    """Hidden Linear -> activation -> dropout, then one output Linear.

    Feature affines follow the caller's autocast. Prediction heads select
    an explicit FP32 output affine without registering a different model.
    """
    def __init__(self, in_dim: int, hidden_dims: Sequence[int], out_dim: int,
                 *, act: str = "gelu", dropout: float = 0.0,
                 final_fp32: bool = False):
        super().__init__()
        dims = [in_dim, *hidden_dims, out_dim]
        self.linears = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.activation = activation(act)
        self.dropout = nn.Dropout(dropout)
        self.final_fp32 = final_fp32

    @property
    def first(self) -> nn.Linear:
        return self.linears[0]

    @property
    def last(self) -> nn.Linear:
        return self.linears[-1]

    def _run(self, x: torch.Tensor, invalid: torch.Tensor | None, *,
             first_done: bool = False, defer_final_mask: bool = False) -> torch.Tensor:
        # The factorized edge projection supplies its first affine directly.
        # Both entry points use exactly the same hidden and output sequence.
        last = len(self.linears) - 1
        for index, layer in enumerate(self.linears):
            if not (first_done and index == 0):
                if index == last and self.final_fp32:
                    with fp32(x):
                        x = layer(x.float())
                else:
                    x = layer(x)
            if invalid is not None and (index != last or not defer_final_mask):
                x = x.masked_fill(invalid, 0)
            if index != last:
                x = self.dropout(self.activation(x))
        return x

    def after_first(self, x: torch.Tensor, *, valid: torch.Tensor | None = None,
                    _defer_final_mask: bool = False) -> torch.Tensor:
        """Continue an externally computed first affine (GC/CGC).

        If there are no hidden layers, that affine is already the output;
        its producer owns the precision and no activation/dropout follows.
        """
        invalid = ~valid[..., None] if valid is not None else None
        return self._run(x, invalid, first_done=True,
                         defer_final_mask=_defer_final_mask)

    def forward(self, x: torch.Tensor, *, valid: torch.Tensor | None = None,
                _input_masked: bool = False,
                _defer_final_mask: bool = False) -> torch.Tensor:
        """Mask ignored rows before learned affines and hidden activations.

        The two private mask options avoid large redundant allocations:
        GC/spatial attention can supply already isolated input descriptors,
        and spatial attention masks the final affine in its SDPA mask.
        Neither option bypasses hidden-row isolation.
        """
        invalid = ~valid[..., None] if valid is not None else None
        if invalid is not None and not _input_masked:
            x = x.masked_fill(invalid, 0)
        return self._run(x, invalid, defer_final_mask=_defer_final_mask)


def feature_stack(in_dim: int, widths: Sequence[int], *,
                  act: str = "gelu", dropout: float = 0.0) -> nn.Module:
    """A feature stack ends at its last width; an empty stack is identity."""
    if not widths:
        return nn.Identity()
    return MLP(in_dim, widths[:-1], widths[-1], act=act, dropout=dropout)


def zero_invalid(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Clear invalid tokens and their gradients without multiplying by zero.

    The boolean mask [B,M] is shared across channels (and groups for
    [B,G,M,C]); the feature dtype is unchanged.
    """
    if x.ndim == 4:
        mask = mask[:, None, :]
    return x.masked_fill(~mask[..., None], 0)


def gather_tokens(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather [B,M,C] or [B,G,M,C] with [B,Q] / [B,Q,K] indices.

    Grouped results are [B,G,Q,C] or [B,G,Q,K,C]. Batch indices select
    directly from the bank; no Q x M source expansion is needed. Callers
    supply safe indices for padding and own the corresponding validity mask.
    """
    if indices.ndim not in (2, 3) or x.ndim not in (3, 4):
        raise ValueError("expected token bank and batched indices")
    batch = torch.arange(x.shape[0], device=x.device).view(
        x.shape[0], *([1] * (indices.ndim - 1)))
    if x.ndim == 3:
        return x[batch, indices]
    return x.transpose(1, 2)[batch, indices].movedim(-2, 1)


def _softmax_jacobian_action(p, direction, dim):
    """Legacy Jacobian action retained for the unmigrated contractions.

    The same stored probabilities and numerical recovery rules serve VJP
    and JVP. Ordinary fp32_softmax/masked_softmax use native autograd;
    remove this private path when its remaining contraction consumers migrate.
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



def fp32_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Learned weights in FP32, with native softmax and ordinary backward."""
    with fp32(logits):
        return torch.softmax(logits.float(), dim=dim)


def masked_softmax(logits: torch.Tensor, valid: torch.Tensor,
                   dim: int = -1) -> torch.Tensor:
    """Normalize over valid lanes; an empty row has zero weights and gradients.

    The boolean mask may broadcast over batches, groups or queries. Empty
    rows must receive finite logits before softmax, not be repaired after it.
    Nonfinite logits on genuinely valid lanes are not silently repaired.
    """
    with fp32(logits):
        invalid = ~valid
        masked = logits.float().masked_fill(invalid, -torch.inf)
        has_valid = valid.expand_as(masked).any(dim=dim, keepdim=True)
        safe = masked.masked_fill(~has_valid, 0.0)
        return torch.softmax(safe, dim=dim).masked_fill(invalid, 0.0)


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
            gate = (torch.sigmoid(logits)[..., None]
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
        gate = torch.sigmoid(logits)[..., None]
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


def _token_count(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Valid-token count shaped to broadcast over pooled feature dimensions."""
    shape = (x.shape[0],) + (1,) * (x.ndim - 2)
    return mask.sum(dim=-1).clamp_min(1).float().reshape(shape)


def zero_masked_mean(values: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """FP32 mean over the penultimate axis; invalid entries must already be zero.

    ``count`` is mask metadata and may broadcast over any leading feature
    dimensions. Clamping it to one makes empty neighborhoods return zero
    without introducing a divide-by-zero or a special autograd path.
    """
    with fp32(values):
        safe_count = count.detach().to(
            device=values.device, dtype=torch.float32).clamp_min(1.0)
        return values.float().sum(dim=-2) / safe_count


def four_corner_mean(values: torch.Tensor) -> torch.Tensor:
    """FP32 mean of the four cyclic rectangle-corner features."""
    if values.ndim < 2 or values.shape[-2] != 4:
        raise ValueError("four_corner_mean expects four cyclic corner tokens")
    with fp32(values):
        return values.float().mean(dim=-2)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """FP32 token mean for ``[B,M,C]`` and grouped ``[B,G,M,C]`` features."""
    with fp32(x):
        safe = zero_invalid(x.float(), mask)
        return zero_masked_mean(safe, _token_count(x, mask))


def masked_mean_std(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 valid-token mean and population standard deviation.

    Invalid tokens are removed before either reduction. The standard
    deviation is the centered population norm divided by ``sqrt(count)``;
    ``vector_norm`` supplies the native zero subgradient for constant rows.
    """
    with fp32(x):
        safe = zero_invalid(x.float(), mask)
        count = _token_count(x, mask)
        mean = zero_masked_mean(safe, count)
        centered = zero_invalid(safe - mean.unsqueeze(-2), mask)
        std = torch.linalg.vector_norm(centered, dim=-2) / count.sqrt()
        return mean, std


class LayerScale(nn.Module):
    """An independently learned multiplier for each residual channel."""
    def __init__(self, dim: int, initial: float):
        super().__init__()
        self.weight = nn.Parameter(torch.full((dim,), float(initial)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


class DropPath(nn.Module):
    """One survival draw per sample per branch, broadcast across tokens/channels."""
    def __init__(self, probability: float):
        super().__init__()
        if not 0 <= probability < 1:
            raise ValueError("DropPath probability must be in [0,1)")
        self.probability = probability

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.probability == 0:
            return x
        keep = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        survives = torch.rand(shape, device=x.device) < keep
        # A discarded branch contributes exactly zero, not NaN * 0.
        return x.masked_fill(~survives, 0) / keep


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

    def forward(self, x: torch.Tensor, *,
                valid: torch.Tensor | None = None) -> torch.Tensor:
        if valid is not None:
            x = zero_invalid(x, valid)
        gate, value = self.gate(x), self.value(x)
        if valid is not None:
            # Isolate actual observation padding before the nonlinear product.
            gate = zero_invalid(gate, valid)
            value = zero_invalid(value, valid)
        y = self.out(self.dropout(F.silu(gate) * value))
        return zero_invalid(y, valid) if valid is not None else y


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
        gate = torch.sigmoid(logits).repeat_interleave(self.dim // self.groups, dim=-1)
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
            gate = 2 * torch.sigmoid(logits.float())
            output = zero_invalid(x.float(), mask) * gate[:, None, :]
        return zero_invalid(output.to(x.dtype), mask)
