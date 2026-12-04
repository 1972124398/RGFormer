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
from ._fp32_words import (_accumulate_fp32_products,
                          _carry_product_digits, _round_fp32_radix)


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


# Only the Decoder's remaining spatial-dot tail path uses this repair.
# Retain its bounded selected-product work until that caller is migrated.
_WEIGHTED_REPAIR_ITEMS = 65536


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


def fp32_gate_affine(score, scale, bias, *, valid=None):
    """FP32 group affine ``score * scale + bias`` with native broadcasting.

    ``valid`` is retained for callers; padding is isolated by the producer
    and consumer, not by changing the affine (including its learned bias).
    """
    with fp32(score):
        return score.float() * scale.float() + bias.float()


def _stored_fp32_nonzero(x: torch.Tensor):
    """Test the stored magnitude, including subnormals on FTZ devices.

    Both signed zeros are inactive. The product repair independently checks
    finiteness, so a real NaN/Inf is never reinterpreted as a valid factor.
    The same-size dtype view preserves noncontiguous/broadcast layouts.
    """
    return (x.detach().view(torch.int32) & 0x7fffffff) != 0


def fp32_weighted_sum(weights: torch.Tensor, messages: torch.Tensor):
    """FP32 weighted feature sum for weights [..., K] and messages [..., K, C].

    Masking and interpolation's zero-distance selection belong to callers;
    zero weights retain the ordinary bilinear derivative.
    """
    with fp32(messages):
        return (weights.float().unsqueeze(-1) * messages.float()).sum(dim=-2)


@torch.no_grad()


def fp32_complementary_gate_fusion(logits, a, z, *, valid=None):
    """FP32 ``(1 - sigmoid(logits)) * a + sigmoid(logits) * z``.

    One scalar gate per feature row, with ordinary broadcast gradients to
    both branches and the logits. Callers own padding isolation; ``valid``
    remains an accepted compatibility keyword, not a second masking rule.
    """
    with fp32(a):
        gate = torch.sigmoid(logits.float()).unsqueeze(-1)
        return (1.0 - gate) * a.float() + gate * z.float()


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
        # Feature gates follow the MLP's autocast dtype, unlike Geometry
        # EMA's FP32 scalar fusion. Broadcast within each contiguous group.
        gate = torch.sigmoid(logits).to(update.dtype).unsqueeze(-1)
        grouped = update.reshape(*update.shape[:-1], self.groups, self.dim // self.groups)
        return (grouped * gate).reshape_as(update)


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
