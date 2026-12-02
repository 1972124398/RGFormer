"""Run-local AdamW, update-window reduction and Weight EMA (DESIGN §8.3–8.5).

No network math, loss scaling, data sampling or checkpoint serialization lives
here. The same FP32 parameters are retained across all training stages.
"""
from __future__ import annotations

import math
import struct
from collections.abc import Mapping

import torch

from .config import MODULE_GROUPS
from ._fp32_words import _mantissa_product_parts, add_words, _exact_weight_ema_blend


def stage_learning_rate(updates: int, update: int, train: dict) -> float:
    """Learning rate used *before* the given 1-based stage optimizer step."""
    if not 1 <= update <= updates:
        raise ValueError("stage update must be in [1, updates]")
    maximum = train["optimizer"]["lr"]
    if updates == 1:
        return float(maximum)
    schedule = train["scheduler"]
    minimum = maximum * schedule["min_lr_ratio"]
    warmup = min(updates - 1, round(updates * schedule["warmup_ratio"]))
    if update <= warmup:
        return maximum * (update / warmup)
    if update == updates:
        return float(minimum)
    u = ((update - warmup) / (updates - warmup) if warmup
         else (update - 1) / (updates - 1))
    return minimum + 0.5 * (maximum - minimum) * (1.0 + math.cos(math.pi * u))


def _fixed_groups(model):
    modules = model.parameter_modules()
    if tuple(name for name, _ in modules) != MODULE_GROUPS:
        raise RuntimeError("unexpected RGFormer parameter module order")
    groups = [(name, list(module.parameters())) for name, module in modules]
    ids = [id(p) for _, params in groups for p in params]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters()}:
        raise RuntimeError("optimizer modules must partition all model parameters")
    if any(p.dtype != torch.float32 for _, params in groups for p in params):
        raise TypeError("training model parameters must be FP32")
    return groups


def apply_stage_freeze(model, freeze_modules) -> None:
    """Freeze weights and stochastic behavior, but preserve input gradients.

    No no_grad wrapper is used: a frozen module can still transmit a
    differentiable signal to an earlier trainable module.
    """
    groups = _fixed_groups(model)
    frozen = set(freeze_modules)
    if not frozen <= set(MODULE_GROUPS):
        raise ValueError("unknown frozen parameter module")
    if not any(params for name, params in groups if name not in frozen):
        raise RuntimeError("stage has no trainable parameters")
    model.train()
    for name, module in model.parameter_modules():
        enabled = name not in frozen
        module.train(enabled)
        for param in module.parameters():
            param.requires_grad_(enabled)
            param.grad = None


def set_optimizer_lr(optimizer, base_lr: float, multipliers: Mapping) -> dict[str, float]:
    rates = {group["name"]: float(base_lr * multipliers.get(group["name"], 1.0))
             for group in optimizer.param_groups}
    if any(not math.isfinite(rate) or rate < 0 for rate in rates.values()):
        raise ValueError("invalid effective parameter group learning rate")
    for group in optimizer.param_groups:
        group["lr"] = rates[group["name"]]
    return rates


def configure_adamw(model, train: dict, previous=None, *, reset=False):
    """Create all six fixed groups, or retain the existing optimizer and moments."""
    groups = _fixed_groups(model)
    cfg = train["optimizer"]
    betas = tuple(cfg["betas"])
    if previous is None or reset:
        optimizer = torch.optim.AdamW(
            [{"name": name, "params": params} for name, params in groups],
            lr=cfg["lr"], betas=betas, weight_decay=cfg["weight_decay"])
    else:
        optimizer = previous
        if (not isinstance(optimizer, torch.optim.AdamW)
                or len(optimizer.param_groups) != len(groups)):
            raise RuntimeError("incompatible inherited optimizer")
        for group, (name, params) in zip(optimizer.param_groups, groups):
            if (group["name"] != name
                    or [id(p) for p in group["params"]] != [id(p) for p in params]):
                raise RuntimeError("parameter groups changed within the run")
            if tuple(group["betas"]) != betas:
                raise ValueError("AdamW betas change requires reset_optimizer")
        # Do not re-create groups or touch moment tensors, including frozen ones.
        for group in optimizer.param_groups:
            group["weight_decay"] = cfg["weight_decay"]
        optimizer.defaults.update(lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    set_optimizer_lr(optimizer, cfg["lr"], train["module_lr_multipliers"])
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


# Bound the exceptional contraction by elements, not parameter tensor size.
_EMA_REPAIR_CHUNK = 65536


def _float32_scalar(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def _scalar_binary_words(value: float):
    """A host binary64 scalar as up to three FP32 mantissas and an exponent.

    Keep the exponent separate so a very small configured coefficient does
    not disappear during conversion to the tensor's FP32 scalar type.
    Three words suffice for the stored binary64 significand.
    """
    mantissa, exponent = math.frexp(value)
    words = []
    for _ in range(3):
        if mantissa == 0.:
            break
        head = _float32_scalar(mantissa)
        words.append((head, exponent))
        mantissa -= head
    return words


def _ema_coefficient_words(fraction: float):
    """Split f and (1-f) without losing the complement's small correction.

    The smaller endpoint coefficient f is the run's decay or its exact
    binary64 complement (decay >= 1/2). Compute the residual of 1-f from
    the rounded *FP32* high word; subtracting f from 1 first could erase
    it when f is tiny. Keep both primary products first so their
    cancellation is resolved before the smaller coefficient corrections.
    """
    near_high = _float32_scalar(1. - fraction)
    near_tail = (1. - near_high) - fraction
    near = [(near_high, 0)] + _scalar_binary_words(near_tail)
    far = _scalar_binary_words(fraction)
    terms = []
    for k in range(max(len(near), len(far))):
        for i, words in enumerate((near, far)):
            if k < len(words):
                word, exponent = words[k]
                terms.append((i, word, exponent))
    return terms


def _sum_ema_words(parts):
    """Sum product words in a common exponent, ignoring exact zero terms."""
    active = [(high != 0.) | (low != 0.) for high, low, _ in parts]
    common = parts[0][2].masked_fill(~active[0], -4096)
    for (_, _, exponent), used in zip(parts[1:], active[1:]):
        common = torch.maximum(common, exponent.masked_fill(~used, -4096))
    common = common.masked_fill(common == -4096, 0)
    safe = torch.ones_like(active[0])
    total_high = torch.zeros_like(parts[0][0])
    total_low = torch.zeros_like(total_high)
    for (high, low, exponent), used in zip(parts, active):
        shift = torch.where(used, exponent - common, 0)
        # Leave room for the low word of a full FP32 mantissa product.
        safe &= shift >= -76
        shift = shift.clamp_min(-76)
        total_high, total_low = add_words(
            total_high, total_low, torch.ldexp(high, shift),
            torch.ldexp(low, shift))
    return total_high, total_low, common, safe


def _ema_cancelling_pair(near, far, coefficients):
    """Evaluate a finite, sign-changing convex combination in FP32 words.

    The input values are the stored FP32 endpoints, not rounded products.
    TwoProduct retains each product's error; add_words retains the
    cancellation residual in a shared binary unit. First contract the two
    leading products. Renormalize that residual before adding coefficient
    corrections: if the leading products cancel exactly, a much smaller
    complement correction must not be excluded by their old exponent.
    """
    parts = []
    for endpoint, coefficient, shift in coefficients:
        value = near if endpoint == 0 else far
        high, low, exponent = _mantissa_product_parts(
            value, value.new_tensor(coefficient))
        parts.append((high, low, exponent + shift))
    high, low, common, safe = _sum_ema_words(parts[:2])
    if len(parts) > 2:
        mantissa, exponent = torch.frexp(high)
        # add_words returns a leading word (or exact zero). The difference
        # of two bounded FP32 mantissa products at comparable exponents
        # can cancel at product precision; the leading word determines
        # the new working exponent without rounding away the low word.
        residual = (mantissa, torch.ldexp(low, -exponent), common + exponent)
        high, low, common, safe_tail = _sum_ema_words([residual] + parts[2:])
        safe &= safe_tail
    outer = common.clamp(-126, 126)
    recovered = torch.ldexp(torch.ldexp(high + low, common - outer), outer)
    return recovered, safe & torch.isfinite(recovered)


# Independent of the ordinary EMA cancellation and packing bounds.
# The widest legal binary64 decay needs at most 47 radix limbs per row.
_EMA_SMALL_DECAY_CHUNK = 4096
# Include the lowest normal binade as well as the subnormal range.
_EMA_TINY_RESULT_LIMIT = 2.0 ** -125


def _repair_ema_candidates(near, far, ordinary, cancellation, tiny_result,
                           fraction, decay):
    """Preserve the original cancellation repair and round tiny blends once.

    Share one full-state candidate compaction. Partition only within the
    bounded candidate chunks: ordinary opposite-sign cancellations retain
    the existing word arithmetic while its shared-exponent bounds hold.
    If those bounds fail, the ordinary rounded blend is not a valid
    replacement for the compensated residual: a distant coefficient tail
    can invalidate the bound even when other, closer tails change a normal
    result substantially. Use the exact stored endpoint/decay contraction
    for those unsafe rows as well as tiny results (including a tiny
    residual discovered by compensation). Never perform physical FP32
    arithmetic on the integer-rounded result.
    """
    near, far, ordinary, cancellation, tiny_result = map(
        torch.atleast_1d, (near, far, ordinary, cancellation, tiny_result))
    indices = (cancellation | tiny_result).nonzero(as_tuple=True)
    size = indices[-1].numel()
    if size == 0:
        return
    coefficients = _ema_coefficient_words(fraction)
    for start in range(0, size, _EMA_REPAIR_CHUNK):
        index = tuple(i[start:start + _EMA_REPAIR_CHUNK] for i in indices)
        n, f = near[index], far[index]
        values = ordinary[index]
        exact = tiny_result[index]
        # Initial tiny candidates need no approximate product arithmetic.
        regular = (~exact).nonzero(as_tuple=True)[0]
        if regular.numel():
            recovered, safe = _ema_cancelling_pair(
                n[regular], f[regular], coefficients)
            values[regular] = torch.where(safe, recovered, values[regular])
            # A failed common-exponent proof must not discard the
            # coefficient/product corrections and silently fall back to
            # direct. Even normal results can be wrong by many ulps.
            # The same bounded exact kernel covers both risk classes.
            exact[regular] = (~safe
                              | (values[regular].abs() <= _EMA_TINY_RESULT_LIMIT))

        rows = exact.nonzero(as_tuple=True)[0]
        for offset in range(0, rows.numel(), _EMA_SMALL_DECAY_CHUNK):
            selected = rows[offset:offset + _EMA_SMALL_DECAY_CHUNK]
            # The integer kernel uses the actual configured decay, not
            # the rounded FP32 fraction or an approximate complement.
            a, b = ((f[selected], n[selected]) if decay <= 0.5
                    else (n[selected], f[selected]))
            values[selected] = _exact_weight_ema_blend(a, b, decay)
        ordinary[index] = values


@torch.no_grad()
def _blend_small_decay_ema_(shadow, source, decay):
    """Preserve representable contributions of a tiny configured decay.

    Do not let native scalar conversion round the decay to zero or a
    different subnormal before multiplying a finite FP32 endpoint.
    Retain the old nonfinite propagation, and commit the new shadow only
    after processing the finite rows. Scalar/strided state works without
    flattening or replacing the owned shadow storage.
    """
    a, b = torch.atleast_1d(shadow), torch.atleast_1d(source)
    finite = torch.isfinite(a) & torch.isfinite(b)
    result = a.mul(decay).add_(b, alpha=1.0 - decay)
    result = torch.where(finite, b, result)
    # For nonzero source, skip only when the exact correction is strictly
    # below half the smaller adjacent FP32 spacing. With stored exponent E
    # (subnormal E=1), |x| < 2**(E-126). Therefore
    # |d*(a-b)| < 2**(max(Ea,Eb)-125+frexp(d).exponent).
    # The source's half-gap is at least 2**max(-150,Eb-152).
    # Equality of these bounds is safe because the correction bound is
    # strict. Zero sources remain candidates to preserve underflow sign.
    abits, bbits = a.view(torch.int32), b.view(torch.int32)
    ae = ((abits >> 23) & 255).clamp_min(1)
    be = ((bbits >> 23) & 255).clamp_min(1)
    upper = torch.maximum(ae, be) - 125 + math.frexp(decay)[1]
    half_gap = (be - 152).clamp_min(-150)
    zero_source = (bbits & 0x7fffffff) == 0
    candidates = finite & (abits != bbits) & ((upper > half_gap) | zero_source)
    indices = candidates.nonzero(as_tuple=True)
    for start in range(0, indices[0].numel(), _EMA_SMALL_DECAY_CHUNK):
        index = tuple(i[start:start + _EMA_SMALL_DECAY_CHUNK] for i in indices)
        result[index] = _exact_weight_ema_blend(a[index], b[index], decay)
    a.copy_(result)


@torch.no_grad()
def _blend_weight_ema_(shadow: torch.Tensor, source: torch.Tensor, decay: float) -> None:
    """FP32 convex update, preserving constant states and cancelling tails.

    Interpolate from the more heavily weighted endpoint for finite
    same-sign states, using the smaller coefficient directly. Keep the
    two-term convex formula for opposite signs to avoid a wide endpoint
    subtraction. For finite opposite-sign near-cancellations, the rounded
    first product and scalar coefficients can erase or reverse the real
    residual. Repair only selected lanes, keeping coefficient and product
    low words through the final addition. If the common-exponent bounds
    fail, or for tiny result lanes, use stored bits and exact integer
    rounding (including same-sign tiny blends).
    Nonfinite inputs retain the original propagation semantics for positive
    decay. State remains FP32; no device FP64 arithmetic is introduced.
    """
    if decay == 0.0:
        shadow.copy_(source)
        return
    # A tiny host coefficient needs the EC-147 exponent prefilter.
    # Normal decays instead use the usual blend and only repair selected
    # low-range results or existing opposite-sign cancellation candidates.
    if 0.0 < decay < torch.finfo(torch.float32).tiny:
        _blend_small_decay_ema_(shadow, source, decay)
        return
    if decay <= 0.5:
        near, far, fraction = source, shadow, decay
    else:
        near, far, fraction = shadow, source, 1.0 - decay
    same_sign = torch.signbit(shadow) == torch.signbit(source)
    finite = torch.isfinite(shadow) & torch.isfinite(source)
    use_delta = same_sign & finite
    interpolated = torch.lerp(near, far, fraction)
    weighted_shadow = shadow.mul(decay)
    direct = weighted_shadow.add(source, alpha=1.0 - decay)
    # In the cancellation band both contributions have comparable
    # magnitudes, so the first rounded product is a sufficient scale.
    # Also include the subnormal band where that product may already have
    # rounded to zero. Exclude exact zero endpoints and actual nonfinite
    # inputs; neither needs cancellation compensation.
    magnitude = weighted_shadow.abs_()
    tiny = torch.finfo(torch.float32).tiny
    tolerance = 32 * torch.finfo(torch.float32).eps
    candidates = (~same_sign & finite & (shadow != 0.) & (source != 0.)
                  & ((direct.abs() <= magnitude * tolerance)
                     | ((magnitude < tiny) & (direct.abs() < tiny))))
    result = torch.where(use_delta, interpolated, direct)
    # A normal configured decay does not guarantee a normal product or
    # result. Lerp and the multiply-add can discard a half-ulp, including
    # with same-sign endpoints or one zero endpoint. Use stored bit
    # identities, not a floating zero/equality test: an FTZ backend may
    # otherwise mistake nonzero subnormal endpoints for zero. Keep the
    # native signed-zero convention for pairs of exact zero endpoints,
    # and avoid the integer workspace for unchanged constant lanes.
    abits, bbits, rbits = (x.view(torch.int32) for x in (shadow, source, result))
    nonzero = ((abits | bbits) & 0x7fffffff) != 0
    changed = (rbits != abits) | (rbits != bbits)
    tiny_result = (finite & nonzero & changed
                   & (result.abs() <= _EMA_TINY_RESULT_LIMIT))
    _repair_ema_candidates(near, far, result, candidates, tiny_result,
                           fraction, decay)
    shadow.copy_(result)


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
        _blend_weight_ema_(shadow, source.to(device=shadow.device,
                                             dtype=torch.float32), decay)
        return
    # All raw entries in a pack are FP32 on the same source device.
    # This also coalesces their transfer when EMA is on another device.
    shadow_pack = torch.cat([shadow.reshape(-1) for shadow, _ in pairs])
    source_pack = torch.cat([source.reshape(-1) for _, source in pairs]).to(
        device=shadow_pack.device, dtype=torch.float32)
    _blend_weight_ema_(shadow_pack, source_pack, decay)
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
                        # Retain conversion/layout semantics for uncommon
                        # dtypes and individual states above the pack bound.
                        flush()
                        _blend_weight_ema_(shadow, source.to(
                            device=shadow.device, dtype=torch.float32), self.decay)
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
