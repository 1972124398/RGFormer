"""Run-local AdamW, update-window reduction and Weight EMA (DESIGN §8.3–8.5).

No network math, loss scaling, data sampling or checkpoint serialization lives
here. The same FP32 parameters are retained across all training stages.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from weakref import ref

import torch

from .config import MODULE_GROUPS
from ._fp32_words import _exact_weight_ema_blend


def stage_learning_rate(updates: int, update: int, train: dict) -> float:
    """Learning rate used *before* the given 1-based stage optimizer step."""
    if not 1 <= update <= updates:
        raise ValueError("stage update must be in [1, updates]")
    maximum = float(train["optimizer"]["lr"])
    if updates == 1:
        return maximum
    schedule = train["scheduler"]
    ratio = float(schedule["min_lr_ratio"])
    warmup = min(updates - 1, round(updates * schedule["warmup_ratio"]))
    if update <= warmup:
        return maximum * (update / warmup)
    if update == updates:
        return maximum * ratio

    # The cosine fraction is cos(pi*u/2)**2. Compute its small
    # complement at the peak and its small value at the floor. In
    # particular, form the remaining update count *before* division:
    # neither 1-cos near zero nor 1-u near one preserves the tail of a
    # long integer budget. Apply the LR scale only at the end; halving
    # a tiny LR range first can prematurely round it to zero.
    duration = updates - warmup if warmup else updates - 1
    elapsed = update - warmup if warmup else update - 1
    if elapsed == 0 or ratio == 1.0:
        return maximum
    if 2 * elapsed == duration:
        # The exact cosine fraction at the midpoint is 1/2. This is
        # reached at most once per stage. Use the stored host scalars
        # as exact rationals here, including a subnormal half-ulp tie.
        return float(Fraction(maximum) * (1 + Fraction(ratio)) / 2)
    elif 2 * elapsed < duration:
        lost = math.sin((math.pi / 2) * (elapsed / duration)) ** 2
        factor = 1.0 - (1.0 - ratio) * lost
    else:
        remaining = duration - elapsed
        kept = math.sin((math.pi / 2) * (remaining / duration)) ** 2
        factor = ratio + (1.0 - ratio) * kept
    return maximum * factor


def _fixed_groups(model):
    """Build the six AdamW groups once, including frozen/empty modules."""
    groups = [{"name": name, "params": list(module.parameters())}
              for name, module in model.parameter_modules()]
    if tuple(group["name"] for group in groups) != MODULE_GROUPS:
        raise RuntimeError("unexpected RGFormer parameter module order")
    ids = [id(param) for group in groups for param in group["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters()}:
        raise RuntimeError("optimizer modules must partition all model parameters")
    if any(p.dtype != torch.float32 for group in groups for p in group["params"]):
        raise TypeError("training model parameters must be FP32")
    return groups


def apply_stage_freeze(model, freeze_modules) -> None:
    """Freeze weights and stochastic behavior, not the input gradient path."""
    modules = model.parameter_modules()
    frozen = set(freeze_modules)
    if not frozen <= set(MODULE_GROUPS):
        raise ValueError("unknown frozen parameter module")
    # Check actual parameters, not just names: an optional module can be empty.
    if not any(next(module.parameters(), None) is not None
               for name, module in modules if name not in frozen):
        raise RuntimeError("stage has no trainable parameters")

    # Restore training mode after the preceding stage/evaluation, then put
    # frozen children in eval. No no_grad wrapper around their forward.
    model.train()
    for name, module in modules:
        enabled = name not in frozen
        if not enabled:
            module.eval()
        for param in module.parameters():
            param.requires_grad_(enabled)
            param.grad = None


def set_optimizer_lr(optimizer, base_lr: float, multipliers: Mapping) -> dict[str, float]:
    """Set all group rates, including frozen groups and zero multipliers."""
    rates = {group["name"]: float(base_lr * multipliers.get(group["name"], 1.0))
             for group in optimizer.param_groups}
    if any(not math.isfinite(rate) or rate < 0 for rate in rates.values()):
        raise ValueError("invalid effective parameter group learning rate")
    for group in optimizer.param_groups:
        group["lr"] = rates[group["name"]]
    return rates


def configure_adamw(model, train: dict, previous=None, *, reset=False):
    """Construct native AdamW or inherit it for the same fixed run model.

    The network and parameter ownership are fixed for the entire run.
    Validate the full partition only when creating an optimizer, not again
    at each freeze/inherit boundary. AdamW skips grad=None parameters and
    keeps their existing state until they receive gradients again.
    """
    cfg = train["optimizer"]
    betas = tuple(cfg["betas"])
    if previous is None or reset:
        optimizer = torch.optim.AdamW(
            _fixed_groups(model), lr=cfg["lr"], betas=betas,
            weight_decay=cfg["weight_decay"])
        # An inexpensive owner identity guard, not another optimizer state
        # store. Do not keep a second strong reference to the model.
        optimizer._rgformer_model = ref(model)
    else:
        optimizer = previous
        if (not isinstance(optimizer, torch.optim.AdamW)
                or getattr(optimizer, "_rgformer_model", lambda: None)() is not model
                or tuple(g["name"] for g in optimizer.param_groups) != MODULE_GROUPS):
            raise RuntimeError("incompatible inherited optimizer for the fixed model")
        if any(tuple(g["betas"]) != betas for g in optimizer.param_groups):
            raise ValueError("AdamW betas change requires reset_optimizer")

    # Reapply the effective stage (not the preceding stage's overrides).
    # Validate all LR products before changing the inherited weight decay.
    set_optimizer_lr(optimizer, cfg["lr"], train["module_lr_multipliers"])
    for group in optimizer.param_groups:
        group["weight_decay"] = cfg["weight_decay"]
    optimizer.defaults.update(lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    optimizer.zero_grad(set_to_none=True)
    return optimizer


METRIC_NAMES = ("loss", "loss_plate", "loss_eos", "corner_loss",
                "weighted_thickness_loss", "thickness_mae_normalized",
                "add_accuracy", "eos_accuracy")


class WindowMetrics:
    """Equal weight per actual sample, constant-size detached scalar reduction."""
    def __init__(self):
        self.count = 0
        self._sum = None

    @torch.no_grad()
    def add(self, metrics: Mapping[str, torch.Tensor]) -> None:
        if set(metrics) != set(METRIC_NAMES):
            raise ValueError("unexpected sample metric fields")
        values = [metrics[key] for key in METRIC_NAMES]
        if any(v.ndim != 0 or v.requires_grad for v in values):
            raise ValueError("sample metrics must be detached scalars")
        # Accumulate eight log scalars only, with no per-sample graph or host
        # synchronization. FP64 log reduction does not change FP32 training.
        row = torch.stack(values).to(dtype=torch.float64)
        if self._sum is None:
            self._sum = row
        else:
            self._sum.add_(row)
        self.count += 1

    def mean(self) -> dict[str, float]:
        if self.count == 0:
            raise RuntimeError("empty accumulation window")
        values = (self._sum / self.count).cpu().tolist()
        if not all(math.isfinite(value) for value in values):
            raise FloatingPointError("non-finite window training metrics")
        return dict(zip(METRIC_NAMES, values))


@torch.no_grad()
def _clip_window_gradients(params, max_norm: float) -> float:
    """Native global L2 clipping with range-safe exceptional arithmetic.

    Retain PyTorch's native norm and clipping for ordinary FP32 windows.
    Inspect the norm *before* modifying gradients. A finite FP32 norm can
    still hide underflow in its squared reduction, and a positive clipping
    coefficient (or the configured threshold itself) can round to zero
    before multiplication by a large, finite gradient.

    For exceptional ranges only, recompute the global L2 and the guarded
    clipping coefficient in float64, then multiply and cast each gradient
    once. As in EC-69, this is optimizer-side temporary arithmetic, not a
    change to network precision, parameter/gradient storage or AdamW state.
    """
    grads = [param.grad for param in params]
    native = torch.nn.utils.get_total_norm(
        grads, norm_type=2.0, error_if_nonfinite=False)
    norm = float(native.item())
    if math.isnan(norm):
        # A NaN cannot arise from a squared reduction of finite FP32
        # elements. Reject it before modifying any gradient.
        raise RuntimeError("non-finite gradient norm (NaN); cannot clip")

    max_norm = float(max_norm)
    fp32 = torch.finfo(torch.float32)
    if math.isfinite(norm):
        # If every squared element is below the normal range, the L2
        # can still be as large as sqrt(numel * tiny). Include that low
        # global-norm band, not only a native zero: individual or outer
        # squared reductions can have lost nonzero small contributions.
        low_norm = math.sqrt(fp32.tiny * sum(g.numel() for g in grads))
        coefficient = max_norm / (norm + 1e-6)
        # Native clipping converts the threshold and coefficient to FP32.
        # Below the normal range, that conversion may erase a coefficient
        # whose product with a stored gradient is quite representable.
        # Do not force ordinary windows through the wide reduction.
        if (norm > low_norm
                and fp32.tiny <= max_norm <= fp32.max
                and coefficient >= fp32.tiny):
            torch.nn.utils.clip_grads_with_norm_(params, max_norm, native)
            return norm

    # An infinite native norm may be actual nonfinite data or a range
    # failure. The wide reduction also resolves small finite native norms
    # and small coefficients. A finite FP32 element's square and their
    # sum over any addressable parameter set fit in float64.
    # Keep temporary storage local to one parameter, as in EC-69.
    device = native.device
    norms = [torch.linalg.vector_norm(grad, ord=2, dtype=torch.float64).to(device)
             for grad in grads]
    norm = float(torch.linalg.vector_norm(torch.stack(norms), ord=2).item())
    if not math.isfinite(norm):
        raise RuntimeError("non-finite gradients; cannot clip")

    # Retain the original global formula and PyTorch's 1e-6 guard.
    # Compute the scalar on the host without first rounding it to FP32.
    # Do not amplify gradients, even when the norm is exactly zero.
    coefficient = min(1.0, max_norm / (norm + 1e-6))
    if coefficient < 1.0:
        for grad in grads:
            grad.copy_(grad.to(dtype=torch.float64).mul_(coefficient))
    return norm


@torch.no_grad()
def _require_finite_adamw_update(optimizer, params) -> None:
    """Reject a non-finite native AdamW result before committing an update.

    A finite gradient and a finite global norm do not imply finite FP32
    moments or parameters after AdamW. In particular an unrepresentable
    second moment can silently suppress future updates while the loss
    remains finite. Check the actual written state, not a predicted
    magnitude bound or a modified optimizer formula.

    The infinity norm is just max(abs(x)); unlike a squared L2 reduction,
    it cannot overflow for finite FP32 values or erase a nonfinite value
    by a scaling factor. Use the public native grouped norm operation.
    Group by device and dtype so CPU step counters never cause thousands
    of scalar transfers to the training GPU. No full-sized packed state,
    graph, persistent extra tensors or per-parameter host reads.
    """
    groups = {}
    for param in params:
        state = optimizer.state[param]
        values = (param, state["exp_avg"], state["exp_avg_sq"], state["step"])
        for value in values:
            if value.numel():
                groups.setdefault((value.device, value.dtype), []).append(value)
    for tensors in groups.values():
        maximum = torch.nn.utils.get_total_norm(
            tensors, norm_type=math.inf, error_if_nonfinite=False)
        if not math.isfinite(float(maximum.item())):
            # Native step is in-place. Do not retry or publish a corrupted
            # partial update; the single-use engine must abort this run.
            # Detailed scalar inspection happens only on the failure path.
            for param in params:
                state = optimizer.state[param]
                for name, value in (("parameter", param), *state.items()):
                    if value.numel() and not bool(torch.isfinite(value).all().item()):
                        raise FloatingPointError(
                            f"non-finite AdamW {name} after step; "
                            "update not committed; training must stop")
            raise FloatingPointError(
                "non-finite AdamW result after step; update not committed; training must stop")


def adamw_window_step(optimizer, *, sample_count: int, base_lr: float,
                      train: dict) -> tuple[float, dict[str, float]]:
    """Reduce and clip a complete window, then perform exactly one AdamW step.

    Return success only after the native step and its finite-result guard.
    The caller then advances counters/EMA and clears gradients. Any
    exception aborts the run; native in-place writes are not rolled back,
    and this window must never be retried.
    """
    if type(sample_count) is not int or sample_count < 1:
        raise ValueError("positive actual accumulated sample count required")
    params = []
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is not None:
                if not param.requires_grad:
                    raise RuntimeError("frozen parameter unexpectedly has a gradient")
                params.append(param)
    # Required in the first window of every stage; checking subsequent
    # windows too avoids a silent no-op optimizer step.
    if not params:
        raise RuntimeError("no optimizer-owned trainable parameter has a gradient")
    with torch.no_grad():
        for param in params:
            param.grad.div_(sample_count)
    rates = set_optimizer_lr(optimizer, base_lr, train["module_lr_multipliers"])
    # The native norm/clipping operations retain the prescribed global L2
    # semantics. Reject actual nonfinite gradients before the AdamW step;
    # a range failure of the FP32 norm alone is not a nonfinite gradient.
    # Small finite norms/coefficients also need range-safe arithmetic.
    grad_norm = _clip_window_gradients(params, train["optimizer"]["grad_clip"])
    optimizer.step()
    _require_finite_adamw_update(optimizer, params)
    return grad_norm, rates


# Bound the exact integer workspace independently of the full state and
# the EMA pack. The widest legal binary64 decay needs at most 47 limbs.
_EMA_EXACT_CHUNK = 4096


def _repair_ema_candidates(shadow, source, result, candidates, decay):
    """Round every selected finite blend once from its stored operands.

    A common-exponent safety bound only proves that product words survive
    scaling; summing them into two FP32 words can still erase a third,
    rounding-critical sticky bit. Use the already bounded integer kernel
    for all selected wide or finer-grid blends, including the original
    near-cancellation and tiny-result cases.

    Compact the mask once and process bounded blocks on the shadow device.
    Unselected lanes retain the native blend bit patterns. The kernel uses
    the actual binary64 decay and stored FP32 endpoints, not the rounded
    scalar coefficient or an approximate complement. Its result is copied
    without further floating arithmetic.
    """
    a, b, out, mask = map(torch.atleast_1d,
                          (shadow, source, result, candidates))
    indices = mask.nonzero(as_tuple=True)
    for start in range(0, indices[0].numel(), _EMA_EXACT_CHUNK):
        index = tuple(i[start:start + _EMA_EXACT_CHUNK] for i in indices)
        out[index] = _exact_weight_ema_blend(a[index], b[index], decay)


# At and below the half-gap immediately below FP32 one, the larger
# coefficient rounds to 1. A native two-term blend can then lose its
# contribution to the correction even when the final result is normal.
_EMA_UNIT_COEFFICIENT_LIMIT = 2.0 ** -25


@torch.no_grad()
def _blend_near_endpoint_ema_(shadow, source, decay):
    """Correctly round finite EMA blends when a major coefficient rounds to 1.

    Work from the dominant stored endpoint and the *actual* smaller
    binary64 coefficient. This covers the previous subnormal-decay path
    as well as normal decays close to either endpoint of [0, 1).
    Preserve the legacy native propagation for nonfinite inputs.

    A strict bound rules out changes smaller than half the nearer
    adjacent FP32 spacing, without relying on a rounded FP32 difference
    or a device subnormal comparison. Remaining rows use the existing
    exact kernel, with original operand order and decay.
    """
    a, b = torch.atleast_1d(shadow), torch.atleast_1d(source)
    near, far, fraction = ((b, a, decay) if decay <= 0.5
                           else (a, b, 1.0 - decay))
    finite = torch.isfinite(a) & torch.isfinite(b)
    result = a.mul(decay).add_(b, alpha=1.0 - decay)
    result = torch.where(finite, near, result)

    # For a nonzero dominant endpoint, the correction is
    # fraction*(far-near). With stored exponent E (subnormal E=1),
    # |x| < 2**(E-126), so its magnitude is strictly below
    # 2**(max(Enear,Efar)-125+frexp(fraction).exponent).
    # The smaller adjacent half-gap of near is at least
    # 2**max(-150,Enear-152). Equal bounds are safe because the
    # correction bound is strict. Zero dominant endpoints remain
    # candidates, including opposite signed zeros, to preserve the
    # exact underflow sign. Equal bit patterns remain untouched.
    nbits, fbits = near.view(torch.int32), far.view(torch.int32)
    ne = ((nbits >> 23) & 255).clamp_min(1)
    fe = ((fbits >> 23) & 255).clamp_min(1)
    upper = torch.maximum(ne, fe) - 125 + math.frexp(fraction)[1]
    half_gap = (ne - 152).clamp_min(-150)
    nmag, fmag = nbits & 0x7fffffff, fbits & 0x7fffffff
    zero_near = nmag == 0
    # In a common normal binade, same-sign endpoints differ by less
    # than 2**(E-127), even when far is larger. For E=1 the combined
    # subnormal/lowest-normal binade has width < 2**-125, and its
    # half-gap is 2**-150. At fraction <= 2**-25 neither case can
    # reach the smaller half-gap. If far is closer to zero, the
    # correction is bounded by fraction*abs(near); for non-power-of-two
    # normal near this is strictly less than half its spacing. At a
    # power of two the only possible tie (far=0) rounds back to the
    # even near endpoint. Subnormals also cannot move in this case.
    possible = upper > half_gap
    if fraction <= _EMA_UNIT_COEFFICIENT_LIMIT:
        same_sign = (nbits < 0) == (fbits < 0)
        stable = same_sign & ((ne == fe) | (fmag <= nmag))
        possible = possible & ~stable
    candidates = finite & (nbits != fbits) & (possible | zero_near)
    _repair_ema_candidates(a, b, result, candidates, decay)
    a.copy_(result)


# The common-binade path needs only a fixed number of int64 vectors, not
# a radix accumulator per row. Bound that arithmetic workspace separately
# from the exceptional radix chunk and from the full-state index arrays.
_EMA_LATTICE_CHUNK = 262144


# A cross-binade pair with an effective exponent gap <= 9 has
# aligned magnitudes and a distance below 2**33. Multiplication by
# one 30-bit coefficient word is strictly below signed int64 max.
_EMA_CROSS_LATTICE_SPAN = 9
_EMA_CROSS_LATTICE_CHUNK = 65536
# For opposite signs the aligned distance is the *sum* of magnitudes.
# At span eight it is < (2**8+1)*2**24 < 2**33. Span nine would
# exceed the signed-int64 product bound for some mantissas.
_EMA_OPPOSITE_LATTICE_SPAN = 8


def _ema_lattice_quotient(distance, numerator, shift):
    """Exact integer part and half/sticky tests of D*p/2**shift.

    D < 2**33, p has at most 53 bits, and 1 <= shift <= 77 in the
    normal-coefficient branch. Splitting p at bit 30 avoids int64
    overflow even for an aligned distance spanning nine binades.
    """
    if shift <= 30:
        product = distance * numerator
        integer = product >> shift
        remainder = product & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        above = remainder > half
        tie = remainder == half
        nonzero = remainder != 0
    else:
        mask = (1 << 30) - 1
        low_product = distance * (numerator & mask)
        high = distance * (numerator >> 30) + (low_product >> 30)
        low = low_product & mask
        upper_shift = shift - 30
        integer = high >> upper_shift
        remainder = high & ((1 << upper_shift) - 1)
        half = 1 << (upper_shift - 1)
        sticky = low != 0
        above = (remainder > half) | ((remainder == half) & sticky)
        tie = (remainder == half) & ~sticky
        nonzero = (remainder != 0) | sticky
    return integer, above, tie, nonzero


def _round_ema_lattice(near_bits, far_bits, numerator, shift):
    """Exact nearest-even blend on one signed FP32 exponent lattice.

    Both inputs have the same sign and stored exponent (including zero
    exponent for subnormals). Round the *final* stored mantissa, not
    the correction in isolation: at a tie parity is that of the near
    endpoint plus/minus the integer part of the correction.
    """
    offset = far_bits - near_bits
    distance = offset.abs().to(torch.int64)
    integer, above, tie, _ = _ema_lattice_quotient(distance, numerator, shift)
    odd = ((near_bits & 1) ^ (integer & 1)) != 0
    rounded = integer + (above | (tie & odd)).to(torch.int64)
    return near_bits + (offset.sign() * rounded).to(torch.int32)


def _ema_aligned_magnitudes(near_bits, far_bits):
    """Unsigned endpoint significands on the smaller effective exponent."""
    def unpack(bits):
        exponent = (bits >> 23) & 255
        significand = ((bits & 0x7fffff).to(torch.int64)
                       | ((exponent != 0).to(torch.int64) << 23))
        return significand, exponent.clamp_min(1)

    nm, ne = unpack(near_bits)
    fm, fe = unpack(far_bits)
    base = torch.minimum(ne, fe)
    return nm << (ne - base), fm << (fe - base), base


def _round_ema_magnitude_floor(floor, base, above, tie, fractional):
    """Round an exact nonnegative local floor plus a fractional unit.

    The caller guarantees that the output grid is no finer than the
    local unit (or that the exact value is zero). Fractional half and
    sticky bits survive selection of a coarser grid; a carry can enter
    the next binade or the lowest normal binade. All lanes have
    floor < 2**33, with at most nine grid bits to discard.
    """
    q = floor
    drop = torch.zeros_like(floor)
    for step in (8, 4, 2, 1):
        advance = torch.where(q >= (1 << (23 + step)), step, 0)
        q = q >> advance
        drop = drop + advance
    low = floor & ((1 << drop) - 1)
    half = 1 << (drop - 1).clamp_min(0)
    odd = (q & 1) != 0
    round_fine = above | (tie & odd)
    round_coarse = (low > half) | ((low == half) & (fractional | odd))
    q = q + torch.where(drop == 0, round_fine, round_coarse).to(torch.int64)
    carry = q == (1 << 24)
    q = torch.where(carry, q >> 1, q)
    exponent = base + drop + carry.to(torch.int64)
    magnitude = torch.where(q >= (1 << 23),
                            (exponent << 23) | (q & 0x7fffff), q)
    return magnitude.to(torch.int32)


def _round_ema_cross_lattice(near_bits, far_bits, numerator, shift):
    """Round a finite same-sign blend across nearby FP32 exponent grids.

    The exact magnitude is n +/- D*p/2**shift, on the smaller
    effective endpoint exponent. Keep the integer floor and fractional
    half/sticky tests, including the reversed fraction for downward
    motion. A same-sign convex combination cannot fall below the
    smaller endpoint's grid. No rounded subtraction or product.
    """
    n, f, base = _ema_aligned_magnitudes(near_bits, far_bits)
    distance = (f - n).abs()
    integer, above, tie, fractional = _ema_lattice_quotient(
        distance, numerator, shift)
    down = f < n
    floor = n + torch.where(down, -integer - fractional.to(torch.int64), integer)
    above = torch.where(down, fractional & ~above & ~tie, above)
    magnitude = _round_ema_magnitude_floor(floor, base, above, tie, fractional)
    return magnitude | (near_bits & -(1 << 31))


def _round_ema_opposite_lattice(near_bits, far_bits, numerator, shift):
    """Round opposite-sign endpoints on a bounded aligned integer grid.

    Relative to the near endpoint's sign the exact value is
    n - (n+f)*p/2**shift. If that crosses zero, the magnitude is
    integer-n + r, rather than n-integer-1 + (1-r). Determine sign
    before rounding: exact cancellation produces +0; a nonzero
    residual rounded to zero retains its sign. The magnitude can
    require a finer normal grid after cancellation; return a mask
    for exact radix recovery instead of rounding such lanes early.
    """
    n, f, base = _ema_aligned_magnitudes(near_bits, far_bits)
    integer, above, tie, fractional = _ema_lattice_quotient(
        n + f, numerator, shift)
    near_floor = n - integer - fractional.to(torch.int64)
    crossed = near_floor < 0
    floor = torch.where(crossed, integer - n, near_floor)
    above = torch.where(crossed, above, fractional & ~above & ~tie)
    nonzero = (floor != 0) | fractional
    negative = ((near_bits < 0) ^ crossed) & nonzero
    finer = (base > 1) & (floor < (1 << 23)) & nonzero
    # Use a neutral zero placeholder for finer lanes. Their actual
    # output is restored from the original endpoints, not this value.
    magnitude = _round_ema_magnitude_floor(
        torch.where(finer, 0, floor), base, above & ~finer,
        tie & ~finer, fractional & ~finer)
    bits = magnitude | (negative.to(torch.int32) << 31)
    return bits, finer


def _repair_ema_opposite_lattice(near_bits, far_bits, result_bits, mask, fraction):
    """Use bounded signed local work, with a finer-grid exact fallback.

    Near/far can be swapped relative to shadow/raw. The chosen smaller
    binary64 coefficient is exact: for decay > 1/2, 1-decay is exact
    by Sterbenz. Therefore near+t*(far-near) is the same rational
    blend in both the local and radix paths, including when it crosses
    zero. Keep writable non-contiguous storage and bitwise writeback.
    """
    numerator, denominator = fraction.as_integer_ratio()
    shift = denominator.bit_length() - 1
    near, far, out, selected = map(torch.atleast_1d,
                                 (near_bits, far_bits, result_bits, mask))
    indices = selected.nonzero(as_tuple=True)
    for start in range(0, indices[0].numel(), _EMA_CROSS_LATTICE_CHUNK):
        index = tuple(i[start:start + _EMA_CROSS_LATTICE_CHUNK] for i in indices)
        n, f = near[index], far[index]
        bits, finer = _round_ema_opposite_lattice(n, f, numerator, shift)
        # Only residuals below the local normal grid need the full
        # radix precision. The exact kernel's inner chunk limit applies.
        _repair_ema_candidates(f.view(torch.float32), n.view(torch.float32),
                               bits.view(torch.float32), finer, fraction)
        out[index] = bits


def _repair_ema_lattice(near_bits, far_bits, result_bits, mask, fraction,
                        *, cross=False):
    """Write selected finite same-sign rows in bounded integer work blocks.

    The normal-coefficient branch has fraction > 2**-25 and <= 1/2,
    so its reduced binary64 denominator needs at most 77 bits. The
    cross-binade kernel is restricted by its caller to the proven
    effective exponent span; wider rows use the general exact kernel.

    Compact once per mask, without flattening writable non-contiguous
    storage. No floating arithmetic or further rounding is used.
    """
    numerator, denominator = fraction.as_integer_ratio()
    shift = denominator.bit_length() - 1
    near, far, out, selected = map(torch.atleast_1d,
                                 (near_bits, far_bits, result_bits, mask))
    indices = selected.nonzero(as_tuple=True)
    kernel = _round_ema_cross_lattice if cross else _round_ema_lattice
    chunk = _EMA_CROSS_LATTICE_CHUNK if cross else _EMA_LATTICE_CHUNK
    for start in range(0, indices[0].numel(), chunk):
        index = tuple(i[start:start + chunk] for i in indices)
        out[index] = kernel(near[index], far[index], numerator, shift)


def _blend_weight_ema_tile_(shadow: torch.Tensor, source: torch.Tensor,
                            decay: float) -> bool:
    """FP32 convex update from stored endpoints and binary64 decay.

    Normal coefficients use integer classification and exact rounding
    for finite, differing nonzero endpoint pairs. Equal finite values
    need no arithmetic; a completely inert tile needs no writeback.
    Retain the legacy native computation for nonfinite and signed-zero
    exceptional lanes, using the original tile shape/backend (scalar
    and vectorized native kernels need not choose the same zero sign).
    Near-unit coefficients keep their existing strict endpoint prefilter.

    Return False only when no write was needed. True means the caller
    must consume the resulting tile; it does not imply that the rounded
    value of every active lane changed. No persistent scratch or FP64.
    """
    if decay == 0.0:
        shadow.copy_(source)
        return True
    # If the major coefficient rounds to FP32 one, retain the symmetric
    # EC-147/151 endpoint prefilter and exact exceptional rounding.
    if max(decay, 1.0 - decay) >= 1.0 - _EMA_UNIT_COEFFICIENT_LIMIT:
        _blend_near_endpoint_ema_(shadow, source, decay)
        return True

    # Inspect stored bits before doing any floating arithmetic. In
    # particular, equality must not confuse subnormal values with zero
    # on an FTZ backend. A pair of +0 values is a native +0; pairs with
    # any -0 and no nonzero magnitude, and all NaN/Inf pairs, must keep
    # the native convention rather than an integer approximation.
    abits, bbits = shadow.view(torch.int32), source.view(torch.int32)
    finite = ((abits & 0x7fffffff) < 0x7f800000) & (
        (bbits & 0x7fffffff) < 0x7f800000)
    combined = abits | bbits
    nonzero = (combined & 0x7fffffff) != 0
    different = abits != bbits
    exceptional = ~finite | (~nonzero & (combined != 0))
    del combined

    # Read both decisions together (one host transfer on CUDA). This
    # avoids all interpolation, compaction and copies for an equal
    # finite tile, including positive-zero initialized parameters.
    changed, has_exception = torch.stack(
        (different.any(), exceptional.any())).tolist()
    if not changed and not has_exception:
        return False

    if decay <= 0.5:
        near, far, fraction = source, shadow, decay
        near_bits, far_bits = bbits, abits
    else:
        near, far, fraction = shadow, source, 1.0 - decay
        near_bits, far_bits = abits, bbits
    same_sign = (abits ^ bbits) >= 0

    if has_exception:
        # Keep the original vectorized operations on the original shape
        # for exceptional lanes only. Gathering those lanes into another
        # layout can change the native lerp/FMA signed-zero convention.
        # Select the native result by bits so even identical subnormals
        # in the same tile retain their original exact representation.
        interpolated = torch.lerp(near, far, fraction)
        weighted_shadow = shadow.mul(decay)
        direct = weighted_shadow.add(source, alpha=1.0 - decay)
        native = torch.where(same_sign & finite, interpolated, direct)
        rbits = torch.where(exceptional, native.view(torch.int32), abits)
        del interpolated, weighted_shadow, direct, native
        result = rbits.view(torch.float32)
    else:
        # All active finite lanes will be overwritten by one of the
        # exact integer paths. Do not compute an unused native blend.
        result = shadow.clone()
        rbits = result.view(torch.int32)

    # Equal finite nonzero endpoints are already exact in result.
    # The three mutually exclusive local masks and the wide fallback
    # cover every other finite nonzero pair, including one zero endpoint.
    active = finite & nonzero & different
    del finite, nonzero, different, exceptional
    same_binade = ((near_bits ^ far_bits) & 0x7f800000) == 0
    lattice = same_sign & same_binade & active
    _repair_ema_lattice(near_bits, far_bits, rbits, lattice, fraction)
    cross_binade = same_sign & ~same_binade & active
    ne = ((near_bits >> 23) & 255).clamp_min(1)
    fe = ((far_bits >> 23) & 255).clamp_min(1)
    gap = (ne - fe).abs()
    cross_local = cross_binade & (gap <= _EMA_CROSS_LATTICE_SPAN)
    _repair_ema_lattice(near_bits, far_bits, rbits, cross_local, fraction,
                        cross=True)
    opposite = ~same_sign & active
    opposite_local = opposite & (gap <= _EMA_OPPOSITE_LATTICE_SPAN)
    _repair_ema_opposite_lattice(near_bits, far_bits, rbits,
                                 opposite_local, fraction)
    _repair_ema_candidates(shadow, source, result,
                           (cross_binade & ~cross_local)
                           | (opposite & ~opposite_local), decay)
    shadow.copy_(result)
    return True


# Bound classification, candidate indices, native intermediates and
# source conversion as well as the integer arithmetic itself. This is a
# per-state work limit, independent of packing and the smaller radix
# and cross-lattice blocks. A state can have any legal shape/size.
_EMA_STATE_CHUNK = 262144


def _ema_state_tiles(shadow, source):
    """Yield matching writable/borrowed views, without a full reshape copy.

    The common contiguous case takes flat slices, including a short tail.
    For non-contiguous states split along a logical dimension, so a
    transposed or strided shadow is written through its original storage.
    A large single slab is split again; every recursion reduces a
    non-singleton dimension. No tensor data is inspected on the host.
    """
    if shadow.numel() <= _EMA_STATE_CHUNK:
        yield shadow, source
        return
    if shadow.is_contiguous() and source.is_contiguous():
        a, b = shadow.view(-1), source.view(-1)
        for start in range(0, a.numel(), _EMA_STATE_CHUNK):
            yield a[start:start + _EMA_STATE_CHUNK], b[start:start + _EMA_STATE_CHUNK]
        return

    # Pick the largest dimension to maximize the number of whole
    # slabs per tile. Avoid flattening a non-contiguous state into a
    # potentially state-sized copy or replacing the owned shadow.
    dim = max(range(shadow.ndim), key=lambda d: shadow.shape[d])
    length = shadow.shape[dim]
    slab = shadow.numel() // length
    step = max(1, _EMA_STATE_CHUNK // slab)
    for start in range(0, length, step):
        width = min(step, length - start)
        yield from _ema_state_tiles(shadow.narrow(dim, start, width),
                                    source.narrow(dim, start, width))


@torch.no_grad()
def _blend_weight_ema_(shadow: torch.Tensor, source: torch.Tensor,
                       decay: float) -> bool:
    """Blend independent, equal-shaped state tensors in bounded tiles.

    The owned shadow is FP32; raw may be on another device or have a
    different floating dtype. Conversion must precede the exact blend
    (as before), but now operates on only the current tile. Every lane
    uses the existing coefficient, finite/nonfinite and rounding
    kernels, with no cross-tile reduction or change to the state layout.
    Return whether any tile required writeback; every tile is visited.
    """
    if shadow.shape != source.shape:
        raise ValueError("Weight EMA requires equal-shaped state tensors")
    if decay == 0.0:
        shadow.copy_(source)
        return True
    if shadow.numel() == 0:
        return False
    wrote = False
    for target, raw in _ema_state_tiles(shadow, source):
        converted = raw.to(device=target.device, dtype=torch.float32)
        # Never short-circuit: a preceding active tile must not skip a
        # later tile in the same legal large state.
        if _blend_weight_ema_tile_(target, converted, decay):
            wrote = True
        # Do not retain the previous conversion while allocating the
        # next one (notably for cross-device or non-FP32 raw states).
        del converted
    return wrote


# Batch small independent FP32 states to amortize launch/compaction
# overhead. Bound the *additional* packed scratch, not the size of a
# legal individual state tensor or the total model. Larger states use
# the existing direct path. The compensation chunk limit is independent.
_EMA_PACK_ELEMENTS = 262144
_EMA_PACK_TENSORS = 128


def _blend_ema_pack_(pairs, decay):
    """Run the existing elementwise blend once on a bounded FP32 pack.

    Each pair is (owned shadow, borrowed raw). Packing is temporary:
    neither shadow objects nor their storage/layout are replaced. All
    lanes still use the same blend and selected numerical repairs.
    No reduction or numerical decision is shared between state entries.
    """
    if len(pairs) == 1:
        shadow, source = pairs[0]
        _blend_weight_ema_(shadow, source, decay)
        return
    # All raw entries in a pack are FP32 on the same source device.
    # This also coalesces their transfer when EMA is on another device.
    shadow_pack = torch.cat([shadow.reshape(-1) for shadow, _ in pairs])
    source_pack = torch.cat([source.reshape(-1) for _, source in pairs]).to(
        device=shadow_pack.device, dtype=torch.float32)
    # A completely inert pack already matches the owned shadows.
    # Do not write the packed copy back or bump their version counters.
    if not _blend_weight_ema_(shadow_pack, source_pack, decay):
        return
    sizes = [shadow.numel() for shadow, _ in pairs]
    for (shadow, _), updated in zip(pairs, shadow_pack.split(sizes)):
        shadow.copy_(updated.reshape(shadow.shape))


class WeightEMA:
    """Independent run-wide FP32 shadow state, not the network's Geometry EMA.

    The shadow is updated only after successful AdamW steps. Floating buffers
    follow the same EMA formula; non-floating buffers are copied on scheduled
    updates. No parameters are replaced and no autograd graph is retained.
    """
    def __init__(self, model, config: dict):
        if not config["enabled"]:
            raise ValueError("disabled Weight EMA must not allocate shadow state")
        self.device = torch.device(config["device"])
        self.decay = float(config["decay"])
        if not math.isfinite(self.decay) or not 0 <= self.decay < 1:
            raise ValueError("Weight EMA decay must be in [0, 1)")
        self.warmup_steps = config["warmup_steps"]
        self.update_every = config["update_every"]
        self.last_update = 0
        self._state = {
            name: value.detach().to(
                device=self.device,
                dtype=torch.float32 if value.is_floating_point() else value.dtype,
                copy=True)
            for name, value in model.state_dict().items()
        }

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Borrowed detached shadow tensors (read-only, like Module.state_dict)."""
        return dict(self._state)

    def snapshot(self, device="cpu") -> dict[str, torch.Tensor]:
        """Independent snapshot for evaluation or eventual serialization."""
        return {name: value.detach().to(device=device, copy=True)
                for name, value in self._state.items()}

    @torch.no_grad()
    def update(self, model, global_update: int) -> bool:
        if global_update != self.last_update + 1:
            raise ValueError("Weight EMA requires consecutive successful global updates")
        copy_raw = global_update <= self.warmup_steps
        scheduled = copy_raw or global_update % self.update_every == 0
        if scheduled:
            raw = model.state_dict()
            if raw.keys() != self._state.keys():
                raise RuntimeError("model state structure changed within the run")
            # Verify state metadata before any writes. Warmup, integer
            # buffers and decay=0 retain their original copy semantics.
            for name, shadow in self._state.items():
                if raw[name].shape != shadow.shape:
                    raise RuntimeError(f"model state shape changed: {name}")
            if copy_raw or self.decay == 0.0:
                for name, shadow in self._state.items():
                    shadow.copy_(raw[name].detach())
            else:
                pairs, elements, source_device = [], 0, None

                def flush():
                    nonlocal elements, source_device
                    if pairs:
                        _blend_ema_pack_(pairs, self.decay)
                        pairs.clear()
                    elements, source_device = 0, None

                for name, shadow in self._state.items():
                    source = raw[name].detach()
                    size = shadow.numel()
                    if not shadow.is_floating_point():
                        flush()
                        shadow.copy_(source)
                    elif (source.dtype != torch.float32 or
                          size > _EMA_PACK_ELEMENTS or size == 0):
                        # Individual states bypass the pack, but their
                        # conversion and complete work arrays are tiled too.
                        flush()
                        _blend_weight_ema_(shadow, source, self.decay)
                    else:
                        if (source.device != source_device or
                                elements + size > _EMA_PACK_ELEMENTS or
                                len(pairs) == _EMA_PACK_TENSORS):
                            flush()
                        source_device = source.device
                        pairs.append((shadow, source))
                        elements += size
                flush()
        self.last_update = global_update
        return scheduled
