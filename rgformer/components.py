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

from ._fp32_words import _mantissa_product_parts, _two_sum, add_words, sum_words


def fp32(x: torch.Tensor):
    return torch.autocast(device_type=x.device.type, enabled=False)


class _FP32Softplus(torch.autograd.Function):
    """Default Softplus forward, with a bounded and range-safe analytic VJP."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return F.softplus(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        with fp32(x):
            # Match the default Softplus linear branch (x > 20).
            # Form the bounded slope before multiplying by g: exp(x)*g
            # can overflow in SoftplusBackward even if g*sigmoid(x) fits.
            slope = torch.where(x > 20.0, 1.0, torch.sigmoid(x))
            normal = grad_output * slope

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
    """Shared FP32 Softplus for positive geometry sizes and EOS BCE.

    Keep PyTorch's default forward (beta=1, threshold=20), including its
    rounding, no-grad behavior and non-finite input semantics. Only the
    VJP is reordered to preserve finite upstream-weighted derivatives.
    """
    with fp32(x):
        x = x.float()
        if torch.is_grad_enabled() and x.requires_grad:
            return _FP32Softplus.apply(x)
        return F.softplus(x)



class _LearnedTanh(torch.autograd.Function):
    """Shared native tanh forward and input-based FP32 VJP for FP32/BF16."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.tanh(x)

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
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


def learned_tanh(x: torch.Tensor) -> torch.Tensor:
    """Feature tanh, preserving native forward, dtype and no-grad execution.

    Differentiate the stored FP32/BF16 input using the shared bounded
    sech-squared factors, not the rounded output. BF16 feature inputs and
    gradients stay BF16 at the surrounding affine/conv boundary. Other
    dtypes retain their native behavior; no feature autocast override.
    """
    if (x.dtype in (torch.float32, torch.bfloat16)
            and torch.is_grad_enabled() and x.requires_grad):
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


class _LearnedGateSigmoid(torch.autograd.Function):
    """Native sigmoid forward; input-based VJP for FP32/BF16 learned gates."""

    @staticmethod
    def forward(ctx, logits):
        ctx.save_for_backward(logits)
        return torch.sigmoid(logits)

    @staticmethod
    def backward(ctx, grad_output):
        (logits,) = ctx.saved_tensors
        with fp32(logits):
            x = logits.float()
            # sigma'(x) = exp(-|x|)/(1+exp(-|x|))**2.
            # Use its square-root factor, so a finite incoming gradient
            # reaches the tail before the small slope is rounded to zero.
            # Both factors are <= 1/2. No large exp(+|x|), reciprocal,
            # clamping, or differentiation of a saturated forward output.
            #
            # Choose a signed half-line, rather than abs() at its cusp:
            # each branch is a smooth representation of the same slope
            # and gives the correct ordinary higher derivatives at zero.
            negative_magnitude = torch.where(x >= 0, -x, x)
            half_exp = torch.exp(0.5 * negative_magnitude)
            factor = half_exp / (1.0 + half_exp * half_exp)
            grad = (grad_output.float() * factor) * factor
            # Respect the actual affine/logit dtype. In particular, do not
            # silently replace feature autocast by an FP32 forward gate.
            return grad.to(logits.dtype)


def learned_gate_sigmoid(logits: torch.Tensor) -> torch.Tensor:
    """Sigmoid for learned scalar/group/channel/edge gates.

    Preserve native forward and dtype, including no-grad inference.
    FP32/BF16 backward uses the analytic slope of the stored logits rather
    than y*(1-y) of a rounded y. This is not a straight-through estimator.
    Other dtypes retain native behavior (e.g. FP64 reference calculations).
    Explicit FP32 callers remain responsible for their forward scope.
    """
    if (logits.dtype in (torch.float32, torch.bfloat16)
            and torch.is_grad_enabled() and logits.requires_grad):
        return _LearnedGateSigmoid.apply(logits)
    return torch.sigmoid(logits)


class _LearnedSiLU(torch.autograd.Function):
    """Native SiLU forward with an input-based, range-safe analytic VJP."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return F.silu(x)

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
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
            term = torch.where(positive, 1.0 + (ordinary_x * t) / den,
                               (1.0 + ordinary_x + t) / den)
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


def learned_silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU for SwiGLU and configurable MLPs, with native forward/dtype.

    Preserve the FP32/BF16 feature autocast boundary. The only change is
    the analytic VJP for the stored input, including its negative tail.
    FP64 reference and other dtypes, as well as no-grad inference, keep
    native SiLU. This is not a straight-through gradient estimator.
    """
    if (x.dtype in (torch.float32, torch.bfloat16)
            and torch.is_grad_enabled() and x.requires_grad):
        return _LearnedSiLU.apply(x)
    return F.silu(x)


class _LearnedSiLUActivation(nn.Module):
    """Stateless MLP activation; the same primitive as the SwiGLU gate."""

    def forward(self, x):
        return learned_silu(x)


class _LearnedGELU(torch.autograd.Function):
    """Exact GELU forward, with a stable input-based analytic VJP."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return F.gelu(x, approximate="none")

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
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


def learned_gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU for feature MLPs and causal Conv1d activations.

    Keep native exact GELU forward, dtype and inference path; only FP32
    and BF16 differentiable inputs use the range-safe analytic VJP.
    Other dtypes keep their native forward and backward. No parameters,
    approximation mode, clipping or straight-through estimator is added.
    """
    if (x.dtype in (torch.float32, torch.bfloat16)
            and torch.is_grad_enabled() and x.requires_grad):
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


class _FP32Softmax(torch.autograd.Function):
    """Native FP32 softmax with a centered analytic vector-Jacobian product."""

    @staticmethod
    def forward(ctx, logits, dim):
        probabilities = torch.softmax(logits, dim=dim)
        ctx.save_for_backward(probabilities)
        ctx.dim = dim
        return probabilities

    @staticmethod
    def backward(ctx, grad_output):
        (p,) = ctx.saved_tensors
        dim = ctx.dim
        with fp32(p):
            g = grad_output.float()
            if p.numel() == 0:
                # Match native empty-axis/batch behavior. Shape metadata
                # requires no synchronization or data-dependent branching.
                return g, None
            # The exact VJP is p_i * (g_i - sum_j(p_j*g_j)).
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

            # A dominant key can compete with many weak keys whose individual
            # p_j*delta_j products are below FP32's representable range,
            # even though their sum and the dominant-key VJP are not.
            # Select work units only when *all* actual weighted differences
            # in the row are tiny and finite. Carry these units through the
            # final p_i*dot as well: restoring a subnormal dot first can
            # double-round a representable strong-key gradient to zero.
            # p is bounded by one, so its binary enlargement is safe.
            # A finite wide difference can belong to a tiny row only at
            # zero probability (even the smallest positive FP32 p times
            # a wide difference is normal); its scaled product is zero.
            magnitude = weighted.detach().abs()
            tiny = (magnitude.amax(dim=dim, keepdim=True)
                    < torch.finfo(torch.float32).tiny)
            absolute_sum = (magnitude.sum(dim=dim, keepdim=True)
                            if p.shape[dim] > 1 else None)
            del magnitude
            units = 2. ** 24
            tiny_p = p.masked_fill(~tiny, 0.)
            scaled = delta.masked_fill(~tiny | wide_delta, 0.) * (tiny_p * units)
            working_dot = torch.where(tiny, scaled, weighted).sum(dim=dim, keepdim=True)
            if absolute_sum is not None:
                wide_row = wide_delta.any(dim=dim, keepdim=True)
                # The ordinary centered dot can lose a signed residual in
                # either the upstream subtraction, the product, or the sum.
                # Repair only finite normal-scale cancellation candidates;
                # keep the distinct tiny/wide paths and native probabilities.
                candidate = (~tiny & ~wide_row
                             & (absolute_sum > 0) & torch.isfinite(absolute_sum)
                             & torch.isfinite(working_dot)
                             & (working_dot.detach().abs()
                                <= absolute_sum * (32 * torch.finfo(torch.float32).eps)))
                del absolute_sum
                working_dot = _repair_softmax_dot_cancellation(
                    p, g, anchor, working_dot, candidate, dim)
            tiny_grad = (scaled - tiny_p * working_dot.masked_fill(~tiny, 0.)) / units
            dot = working_dot.masked_fill(tiny, 0.)

            # Prefer one final product after centering (rather than
            # subtracting two already weighted, possibly tiny products).
            # If the finite difference overflows, use the distributed
            # product. Non-finite upstreams/probabilities are not repaired.
            centered = delta - dot
            if p.shape[dim] > 1:
                # A nonzero dot can be correctly rounded and still erase
                # a lane's gradient when it rounds to that lane's delta.
                # Keep the subtraction in the same two-word working units
                # as the underlying dot for finite near-equality candidates.
                near = (~tiny & ~wide_row
                        & active & torch.isfinite(dot) & (dot != 0)
                        & torch.isfinite(centered)
                        & (centered.detach().abs()
                           <= dot.detach().abs() * (32 * torch.finfo(torch.float32).eps)))
                centered = _repair_softmax_residual(p, g, anchor, centered, near, dim)
            wide = wide_delta | (torch.isinf(centered)
                                 & torch.isfinite(delta)
                                 & torch.isfinite(dot))
            grad = p * centered.masked_fill(wide, 0.0)
            ordinary = torch.where(wide, weighted - p * dot, grad)
            return torch.where(tiny, tiny_grad, ordinary), None


def fp32_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Explicit FP32 learned weights; native forward and no-grad path.

    Preserve the original probability values, including masked -Inf
    logits. Only the VJP is reordered; do not clip/renormalize weights
    or replace the separate native SDPA attention backend.
    """
    with fp32(logits):
        logits = logits.float()
        if torch.is_grad_enabled() and logits.requires_grad:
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


def _compensated_product_sum(left, right):
    """Selected finite dots in common binary units; return value and safety.

    Both item-axis and channel-axis contractions use these same words.
    Inputs are the stored FP32 operands, with the reduction axis last.
    The caller owns candidate selection and the fallback for unsafe spans.
    """
    high, low, common, safe = _compensated_product_words(left, right)
    outer = common.clamp(-126, 126)
    recovered = torch.ldexp(torch.ldexp(high + low, common - outer), outer)
    return recovered, safe & torch.isfinite(recovered)


def _compensated_centered_dot(probabilities, upstream, anchor):
    """Recover sum(p * (g - a)) without rounding away the subtraction tail.

    The candidate selector has excluded nonfinite and overflowing centered
    differences. TwoSum retains the low word of each stored g - a. Treat
    both words as products in the same binary units, so their cancellation
    with one another survives until the final rounding. Unsafe exponent
    spans (or any nonfinite intermediate) fall back to the original dot.
    """
    high, low = _two_sum(upstream, -anchor)
    return _compensated_product_sum(
        torch.cat((probabilities, probabilities), dim=-1),
        torch.cat((high, low), dim=-1))


class _CompensatedCenteredDot(torch.autograd.Function):
    """Centered dot with its analytic VJP for differentiable backward."""

    @staticmethod
    def forward(ctx, probabilities, upstream, anchor, ordinary):
        recovered, safe = _compensated_centered_dot(probabilities, upstream, anchor)
        ctx.save_for_backward(probabilities, upstream, anchor, safe)
        return torch.where(safe, recovered, ordinary)

    @staticmethod
    def backward(ctx, grad_output):
        p, g, anchor, safe = ctx.saved_tensors
        with fp32(p):
            factor = grad_output.masked_fill(~safe, 0.).unsqueeze(-1)
            weighted = factor * p
            return (factor * (g - anchor), weighted,
                    -weighted.sum(dim=-1, keepdim=True),
                    grad_output.masked_fill(safe, 0.))


def _repair_softmax_dot_cancellation(p, g, anchor, dot, candidates, dim):
    """Recompute only candidate softmax rows in bounded FP32 working blocks.

    Keep a singleton reduction axis in the index bank: even a one-dimensional
    softmax has a one-dimensional candidate mask. Moving the axis and adding
    an item dimension are views, including for non-contiguous upstreams.
    """
    ids = candidates.movedim(dim, -1).nonzero(as_tuple=True)
    if ids[-1].numel() == 0:
        return dot
    p = p.movedim(dim, -1).unsqueeze(-2)
    g = g.movedim(dim, -1).unsqueeze(-2)
    anchor = anchor.movedim(dim, -1)
    original = dot.movedim(dim, -1)
    result = original.clone()
    # Two words per input term. At least one entire softmax row is needed.
    chunk = max(1, _WEIGHTED_REPAIR_ITEMS // (2 * p.shape[-1]))
    differentiable = torch.is_grad_enabled()
    for start in range(0, ids[-1].numel(), chunk):
        index = tuple(i[start:start+chunk] for i in ids)
        pr, gr, ar = p[index], g[index], anchor[index].unsqueeze(-1)
        ordinary = original[index]
        if differentiable and (pr.requires_grad or gr.requires_grad or ar.requires_grad):
            repaired = _CompensatedCenteredDot.apply(pr, gr, ar, ordinary)
        else:
            recovered, safe = _compensated_centered_dot(pr, gr, ar)
            repaired = torch.where(safe, recovered, ordinary)
        result[index] = repaired
    return result.movedim(-1, dim)


def _compensated_softmax_residual(p, g, anchor, ordinary, candidates):
    """Evaluate (g_i-a) - sum_j p_j*(g_j-a) before final FP32 rounding.

    All arguments have the item axis last; candidates selects individual
    lanes, while the shared dot is computed once per selected row. Both
    the upstream difference and the dot retain low words. Use original
    stored probabilities, not a renormalized distribution or a surrogate.
    """
    dh, dl = _two_sum(g, -anchor)
    sh, sl, exponent, safe = _compensated_product_words(
        torch.cat((p, p), dim=-1), torch.cat((dh, dl), dim=-1))
    exponent = exponent.unsqueeze(-1)
    # Only selected lanes need to be aligned to the dot's binary unit.
    # Guard each word independently, including a small subtraction tail.
    # A positive shift up to 32 is comfortably within the normal FP32
    # working range; a wider difference is not repaired.
    def align(word):
        mantissa, power = torch.frexp(word.masked_fill(~candidates, 0.))
        shift = torch.where(mantissa != 0, power - exponent, 0)
        good = torch.isfinite(mantissa) & (shift >= -76) & (shift <= 32)
        aligned = torch.ldexp(mantissa.masked_fill(~good, 0.),
                              shift.clamp(-76, 32))
        return aligned, good

    h, h_ok = align(dh)
    l, l_ok = align(dl)
    high, low = add_words(h, l, -sh.unsqueeze(-1), -sl.unsqueeze(-1))
    outer = exponent.clamp(-126, 126)
    recovered = torch.ldexp(torch.ldexp(high + low, exponent - outer), outer)
    use = (candidates & safe.unsqueeze(-1) & h_ok & l_ok
           & torch.isfinite(recovered))
    return torch.where(use, recovered, ordinary)


class _CompensatedSoftmaxResidual(torch.autograd.Function):
    """Numerical evaluation of the same analytic centered residual.

    The ordinary input is the differentiable expression (g-a)-dot, not
    an unrelated proxy. It already carries the analytic VJP, including
    EC-87's compensated dot derivative. Reuse that derivative for both
    repaired and fallback lanes; do not differentiate word arithmetic,
    exponent selection, candidate masks or floating-point rounding.
    """

    @staticmethod
    def forward(ctx, p, g, anchor, ordinary, candidates):
        return _compensated_softmax_residual(p, g, anchor, ordinary, candidates)

    @staticmethod
    def backward(ctx, grad_output):
        return None, None, None, grad_output, None


def _repair_softmax_residual(p, g, anchor, ordinary, candidates, dim):
    """Repair selected rows in bounded blocks, preserving axis layout."""
    lanes = candidates.movedim(dim, -1)
    # Keep a singleton row axis so rank-one softmax also has an index
    # tuple; the item bank remains a view even with a nonfinal item axis.
    ids = lanes.any(-1, keepdim=True).nonzero(as_tuple=True)
    if ids[-1].numel() == 0:
        return ordinary
    p = p.movedim(dim, -1).unsqueeze(-2)
    g = g.movedim(dim, -1).unsqueeze(-2)
    anchor = anchor.movedim(dim, -1)
    lanes = lanes.unsqueeze(-2)
    original = ordinary.movedim(dim, -1).unsqueeze(-2)
    result = original.clone()
    chunk = max(1, _WEIGHTED_REPAIR_ITEMS // (2 * p.shape[-1]))
    differentiable = torch.is_grad_enabled()
    for start in range(0, ids[-1].numel(), chunk):
        index = tuple(i[start:start+chunk] for i in ids)
        pr, gr, ar = p[index], g[index], anchor[index].unsqueeze(-1)
        before, selected = original[index], lanes[index]
        if differentiable and before.requires_grad:
            repaired = _CompensatedSoftmaxResidual.apply(pr, gr, ar, before, selected)
        else:
            repaired = _compensated_softmax_residual(pr, gr, ar, before, selected)
        result[index] = repaired
    return result.squeeze(-2).movedim(-1, dim)


def _repair_weighted_cancellation(weights, messages, result, candidates):
    """Recompute selected signed sums from the actual stored operands.

    A rounded product can lose its tail before a positive and a negative
    term cancel. Even exact FP32 products can lose a small intervening
    term during their reduction. Work in a common binary unit per output
    channel, keep the TwoProduct tail, and reduce both words together.
    No full copy of a (possibly transposed) feature bank is needed.
    """
    ids = candidates.nonzero(as_tuple=True)
    if ids[-1].numel() == 0:
        return result

    # Broadcasting creates views, including for shared group weights.
    # Move the item axis last so advanced indexing gathers just [R,K]
    # candidate terms, regardless of the original tensor strides.
    k = messages.shape[-2]
    bank = messages.transpose(-2, -1)
    chunk = max(1, _WEIGHTED_REPAIR_ITEMS // k)
    for start in range(0, ids[-1].numel(), chunk):
        index = tuple(x[start:start+chunk] for x in ids)
        m = bank[index]
        w = weights[index[:-1]] if index[:-1] else weights.expand_as(m)
        recovered, safe = _compensated_product_sum(w, m)
        result[index] = torch.where(safe, recovered, result[index])
    return result


def _weighted_sum_forward(weights: torch.Tensor, messages: torch.Tensor):
    """Reduce stored FP32 normalized weights times features over the item axis.

    Keep ordinary products on normal-scale channels. If all products of a
    channel are tiny (possibly already rounded to zero), carry that channel
    in exact binary units until after the item reduction. For finite normal
    mixed-sign near-cancellation, repair product and addition tails on
    compact candidate channels. Weights are nonnegative, bounded by one;
    their sum need not be one (GC epsilon mass and fully masked rows).
    """
    p = weights.unsqueeze(-1)
    products = p * messages
    magnitude = products.abs()
    tiny = magnitude.amax(dim=-2, keepdim=True) < torch.finfo(torch.float32).tiny
    absolute_sum = magnitude.sum(dim=-2) if products.shape[-2] > 1 else None
    del magnitude
    # Mask the other channels before multiplying by the enlarged weight:
    # their values may be large or nonfinite. Only the actual tiny
    # products are evaluated in the alternate units. A nonfinite real
    # product makes the comparison false and follows the original path.
    scaled = messages.masked_fill(~tiny, 0.)
    scaled.mul_(p * (2. ** 24))
    total = torch.where(tiny, scaled, products).sum(dim=-2)
    result = torch.where(tiny.squeeze(-2), total * (2. ** -24), total)
    if absolute_sum is None:
        return result
    # Preserve the original tiny path and true nonfinite products. The
    # finite absolute-sum band selects work, not a tolerance on outputs.
    candidate = (~tiny.squeeze(-2) & (absolute_sum > 0)
                 & torch.isfinite(absolute_sum) & torch.isfinite(total)
                 & (total.abs() <= absolute_sum * (32 * torch.finfo(torch.float32).eps)))
    weights = weights.expand(products.shape[:-1])
    messages = messages.expand(products.shape)
    del products, scaled, total, absolute_sum
    return _repair_weighted_cancellation(weights, messages, result, candidate)


def _wide_weight_dot(upstream: torch.Tensor, messages: torch.Tensor,
                     ordinary: torch.Tensor) -> torch.Tensor:
    """Recover finite channel dots whose FP32 product or sum overflowed.

    Use the exponent of the largest *actual nonzero product* in each
    affected item, not the separate maxima of g and m (which can belong
    to different channels). Keep enough headroom for the full channel
    reduction, then restore the original binary units. No new clipping,
    tolerance, FP64 feature tensor or host/device synchronization.

    This is range protection, not exact summation of arbitrary severely
    cancelling products. Nonfinite operands retain the original result.
    """
    wide = (~torch.isfinite(ordinary)
            & torch.isfinite(upstream).all(dim=-1)
            & torch.isfinite(messages).all(dim=-1))
    active = wide.any(dim=-1, keepdim=True).unsqueeze(-1)
    # Use finite neutral values outside the selected rows. The upstream
    # is shared over items, so its decomposition stays singleton-sized.
    gm, ge = torch.frexp(upstream.masked_fill(~active, 0.))
    mm, me = torch.frexp(messages.masked_fill(~wide.unsqueeze(-1), 0.))
    exponent = ge + me
    # Zero products must not select the common exponent. For C terms
    # with mantissas below one, this upper bound also protects partial
    # same-sign sums, not just the final signed result.
    largest = exponent.masked_fill((gm == 0) | (mm == 0), -512).amax(
        dim=-1, keepdim=True)
    headroom = (messages.shape[-1] - 1).bit_length()
    units = (largest - (126 - headroom)).clamp_min(0)
    # FP32 products in these units have exponent at most 126. Extremely
    # small shifted terms below 2^-150 cannot round to a nonzero FP32
    # product. Split ldexp into normal powers so the implementation never
    # first constructs an overflowing or prematurely rounded power of two.
    shift = (exponent - units).clamp(-151, 126)
    tail = shift.clamp(-126, 126)
    scaled = torch.ldexp(torch.ldexp(gm * mm, shift - tail), tail)
    reduced = scaled.sum(dim=-1)
    units = units.squeeze(-1)
    tail = units.clamp_max(126)
    restored = torch.ldexp(torch.ldexp(reduced, units - tail), tail)
    return torch.where(wide, restored, ordinary)


class _CompensatedChannelDot(torch.autograd.Function):
    """Numerical repair of selected weight VJP dots with a bilinear Jacobian.

    Only used when backward itself is differentiable. Neither the selected
    binary working units nor frexp/TwoProduct rounding are part of the
    derivative. Unsafe candidates keep their original value and graph.
    """

    @staticmethod
    def forward(ctx, left, right, ordinary):
        recovered, safe = _compensated_product_sum(left, right)
        ctx.save_for_backward(left, right, safe)
        return torch.where(safe, recovered, ordinary)

    @staticmethod
    def backward(ctx, grad_output):
        left, right, safe = ctx.saved_tensors
        with fp32(grad_output):
            repaired = grad_output.masked_fill(~safe, 0.).unsqueeze(-1)
            return (repaired * right, repaired * left,
                    grad_output.masked_fill(safe, 0.))


def _repair_weight_dot_cancellation(upstream, messages, result, candidates):
    """Repair compact [...,K] candidate channel dots, not the full bank.

    The upstream broadcasts over item rows. Expanding to the result's
    shape is a view; advanced indexing materializes only a bounded block
    of candidate channel vectors. First-order backward saves no extra
    graph. Higher-order backward uses the same bilinear dot derivative.
    """
    ids = candidates.nonzero(as_tuple=True)
    if ids[-1].numel() == 0:
        return result
    shape = (*result.shape, messages.shape[-1])
    upstream = upstream.expand(shape)
    messages = messages.expand(shape)
    chunk = max(1, _WEIGHTED_REPAIR_ITEMS // messages.shape[-1])
    differentiable = torch.is_grad_enabled()
    for start in range(0, ids[-1].numel(), chunk):
        index = tuple(i[start:start+chunk] for i in ids)
        g, m = upstream[index], messages[index]
        ordinary = result[index]
        if differentiable and (g.requires_grad or m.requires_grad):
            repaired = _CompensatedChannelDot.apply(g, m, ordinary)
        else:
            recovered, safe = _compensated_product_sum(g, m)
            repaired = torch.where(safe, recovered, ordinary)
        result[index] = repaired
    return result


def _weighted_sum_weight_vjp(upstream: torch.Tensor, messages: torch.Tensor):
    """Channel dot product for the weight VJP of a weighted feature sum.

    The upstream is [...,1,C] and the messages are [...,K,C]. Individual
    FP32 products may round to zero although their channel sum is
    representable. Use binary working units for rows whose products are
    all tiny, as in the forward item reduction. Unlike normalized weights,
    the upstream is not bounded by one: choose which multiplicand to
    enlarge independently per channel, without overflowing a large
    finite upstream (including a valid zero-message channel).
    Finite normal near-cancellation dots additionally retain the stored
    operands' multiplication and addition tails in bounded common units.
    """
    products = upstream * messages
    if messages.shape[-1] == 0:
        return products.sum(dim=-1)
    info = torch.finfo(torch.float32)
    scale = 2. ** 24
    # Candidate selection is numerical metadata, not a differentiable
    # operation. Reuse the magnitude for the ordinary tiny-row selection.
    magnitude = products.detach().abs()
    tiny = magnitude.amax(dim=-1, keepdim=True) < info.tiny
    absolute_sum = magnitude.sum(dim=-1) if messages.shape[-1] > 1 else None
    del magnitude

    # The upstream has a singleton item dimension. Compute its factors
    # before broadcasting over K. When it cannot safely be enlarged,
    # enlarge the message instead. In a selected row this product is
    # tiny, so a large upstream cannot be paired with a large message.
    # Non-finite operands stay on the original path; neutralize the
    # alternate calculation on unselected rows before multiplication.
    finite = torch.isfinite(upstream)
    raise_upstream = finite & (upstream.abs() <= info.max / scale)
    upstream_factor = torch.ones_like(upstream).masked_fill(raise_upstream, scale)
    message_factor = torch.ones_like(upstream).masked_fill(~raise_upstream, scale)
    enlarged_upstream = upstream.masked_fill(~finite, 0.) * upstream_factor
    # Reuse the temporary message buffer instead of retaining two dense
    # alternate product tensors. The factors themselves are [...,1,C].
    scaled = messages.masked_fill(~tiny, 0.)
    scaled.mul_(message_factor)
    scaled.mul_(enlarged_upstream)
    total = torch.where(tiny, scaled, products).sum(dim=-1)
    ordinary = torch.where(tiny.squeeze(-1), total * (1. / scale), total)
    # Ordinary finite near-cancelling rows can lose actual product and
    # addition tails just as in the forward item reduction. Leave all-tiny
    # rows, nonfinite operands and the separate wide-dot path unchanged.
    if absolute_sum is not None:
        candidate = (~tiny.squeeze(-1) & (absolute_sum > 0)
                     & torch.isfinite(absolute_sum) & torch.isfinite(total)
                     & (total.detach().abs() <= absolute_sum * (32 * info.eps)))
    # These dense buffers are no longer needed by first-order backward.
    del products, scaled, total
    if absolute_sum is not None:
        del absolute_sum
        ordinary = _repair_weight_dot_cancellation(upstream, messages,
                                                   ordinary, candidate)
    return _wide_weight_dot(upstream, messages, ordinary)


class _FP32WeightedSum(torch.autograd.Function):
    """Analytic VJP of sum_k p_k*m_k, independent of working units."""

    @staticmethod
    def forward(ctx, weights, messages):
        # Static interpolation weights do not require a weight VJP. In
        # that case retain only the weights, not the gathered feature bank.
        ctx.save_for_backward(weights if ctx.needs_input_grad[1] else None,
                              messages if ctx.needs_input_grad[0] else None)
        return _weighted_sum_forward(weights, messages)

    @staticmethod
    def backward(ctx, grad_output):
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


def fp32_weighted_sum(weights: torch.Tensor, messages: torch.Tensor):
    """Weighted FP32 feature sum, inputs [...,K] and [...,K,C].

    Callers supply the actual normalized weights and finite zero placeholders
    for rejected items. A valid zero weight still has its bilinear derivative;
    masking and interpolation's zero-distance selection remain caller policy.
    """
    with fp32(messages):
        if torch.is_grad_enabled() and (weights.requires_grad or messages.requires_grad):
            return _FP32WeightedSum.apply(weights, messages)
        return _weighted_sum_forward(weights, messages)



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


# Limit the gathered repair bank, not the number of actual tokens or
# candidates. At least one whole reduction row is required.
_MEAN_REPAIR_ITEMS = 65536


def _mean_in_units_forward(values, count, opposite_pairs):
    """Mean in the caller's FP32 working units, preserving signed tails.

    The ordinary reduction stays in place outside the finite cancellation
    band. For selected channels, sum the stored operands (not the rounded
    total) in common binary units with a second word. Four cyclic corners
    use the same opposite-pair tree for both selection and repair, so the
    correction cannot introduce a D4-dependent reduction order.
    """
    def reduce(x):
        if opposite_pairs:
            return ((x[..., 0, :] + x[..., 2, :])
                    + (x[..., 1, :] + x[..., 3, :]))
        return x.sum(dim=-2)

    total = reduce(values)
    result = total / count
    items = values.shape[-2]
    if items <= 2:
        return result
    absolute_sum = reduce(values.abs())
    candidates = ((absolute_sum > 0) & torch.isfinite(absolute_sum)
                  & torch.isfinite(total)
                  & (total.abs() <= absolute_sum * (32 * torch.finfo(torch.float32).eps)))
    ids = candidates.nonzero(as_tuple=True)
    if ids[-1].numel() == 0:
        return result

    bank = values.transpose(-2, -1)
    counts = count.expand_as(result)
    chunk = max(1, _MEAN_REPAIR_ITEMS // items)
    for start in range(0, ids[-1].numel(), chunk):
        index = tuple(i[start:start+chunk] for i in ids)
        row = bank[index]
        if opposite_pairs:
            row = row[..., (0, 2, 1, 3)]
        mantissa, exponent = torch.frexp(row)
        active = row != 0
        common = exponent.masked_fill(~active, -512).amax(-1, keepdim=True)
        shift = torch.where(active, exponent - common, 0)
        # A single FP32 significand has at most 24 bits. Bound the
        # exponent alignment so its low bit remains in normal units.
        safe = (shift >= -100).all(-1) & torch.isfinite(row).all(-1)
        high = torch.ldexp(mantissa, shift.clamp_min(-100))
        high, low = sum_words(high, torch.zeros_like(high))
        mean = (high + low) / counts[index]
        common = common.squeeze(-1)
        outer = common.clamp(-126, 126)
        repaired = torch.ldexp(torch.ldexp(mean, common - outer), outer)
        result[index] = torch.where(safe & torch.isfinite(repaired),
                                    repaired, result[index])
    return result


def _scaled_mean(values: torch.Tensor, count: torch.Tensor, *,
                 opposite_pairs: bool = False) -> torch.Tensor:
    scale = _reduction_scale(values)
    return (_mean_in_units_forward(values / scale, count, opposite_pairs)
            * scale.squeeze(-2))


class _PooledMean(torch.autograd.Function):
    """Numerically scaled forward, analytic mean VJP in the input units."""

    @staticmethod
    def forward(ctx, values, count, opposite_pairs, rescale):
        ctx.save_for_backward(count)
        ctx.input_shape = values.shape
        if rescale:
            return _scaled_mean(values, count, opposite_pairs=opposite_pairs)
        return _mean_in_units_forward(values, count, opposite_pairs)

    @staticmethod
    def backward(ctx, grad_output):
        (count,) = ctx.saved_tensors
        with fp32(grad_output):
            # Count is static geometry/mask metadata. Neither numerical
            # units, candidate selection nor low words enter the Jacobian.
            grad = (grad_output / count).unsqueeze(-2).expand(ctx.input_shape)
            return grad, None, None, None


def _mean_in_units(values, count):
    # The moment path is already scaled. During higher-order backward
    # recomputation it needs the true linear mean derivative, not the
    # derivative of frexp, indexed repair, or rounding-error arithmetic.
    if torch.is_grad_enabled() and values.requires_grad:
        return _PooledMean.apply(values, count, False, False)
    return _mean_in_units_forward(values, count, False)


def _stable_mean(values, count, *, opposite_pairs=False):
    with fp32(values):
        safe = values.float()
        if torch.is_grad_enabled() and safe.requires_grad:
            return _PooledMean.apply(safe, count, opposite_pairs, True)
        return _scaled_mean(safe, count, opposite_pairs=opposite_pairs)


def zero_masked_mean(values: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """FP32 mean along the penultimate axis; invalid entries already zero.

    `count` is nondifferentiable mask metadata, broadcasts over the reduced
    result and is at least one. This also serves GC's optional unweighted
    neighbor mean without materializing a repeated group/channel mask.
    Scaling and selected two-word cancellation repair protect the forward sum,\n    while the VJP divides the incoming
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


def _scaled_token_moments(safe, mask, count):
    """Original stable forward, plus bounded-direction inputs for the VJP."""
    scale = _reduction_scale(safe)
    scaled = safe / scale
    mean = _mean_in_units(scaled, count)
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
    return mean * units, std * units, centered, length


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
        mean, std, centered, length = _scaled_token_moments(safe, mask, count)
        ctx.save_for_backward(safe, mask, count, centered, length)
        ctx.set_materialize_grads(False)
        return mean, std

    @staticmethod
    def backward(ctx, grad_mean, grad_std):
        safe, mask, count, centered, length = ctx.saved_tensors
        with fp32(safe):
            grad = None
            if grad_mean is not None:
                grad = (grad_mean / count).unsqueeze(-2).expand_as(safe)
            if grad_std is not None:
                # Saved forward intermediates have no autograd graph.
                # Recompute only when constructing higher-order derivatives.
                if torch.is_grad_enabled():
                    _, _, centered, length = _scaled_token_moments(safe, mask, count)
                zero = length == 0
                direction = centered / length.masked_fill(zero, 1).unsqueeze(-2)
                direction = direction.masked_fill(zero.unsqueeze(-2), 0)
                # Form the bounded coefficient before multiplying upstream:
                # no extraneous scale or large reciprocal enters backward.
                coeff = direction / count.sqrt().unsqueeze(-2)
                std_grad = coeff * grad_std.unsqueeze(-2)
                grad = std_grad if grad is None else grad + std_grad
            return (None if grad is None else zero_invalid(grad, mask)), None, None


def masked_mean_std(x: torch.Tensor, mask: torch.Tensor):
    """FP32 valid-token mean and population std; zero std has zero gradient.

    Forward retains signed mean tails in safe numerical units, translating clustered rows
    by a real token only when every valid subtraction is exact. Broad
    or mixed-sign rows retain the original scaled coordinates. Backward uses the
    homogeneous population-moment derivatives in the original units.
    True non-finite forward values are not repaired; FP32 input, direction
    and final-result representability limits still apply.
    """
    with fp32(x):
        safe = zero_invalid(x.float(), mask)
        count = _token_count(x, mask)
        if torch.is_grad_enabled() and safe.requires_grad:
            return _PooledMeanStd.apply(safe, mask, count)
        mean, std, _, _ = _scaled_token_moments(safe, mask, count)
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
