"""Run-local AdamW, update-window reduction and Weight EMA (DESIGN §8.3–8.5).

No network math, loss scaling, data sampling or checkpoint serialization lives
here. The same FP32 parameters are retained across all training stages.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from weakref import ref

import torch

from .config import MODULE_GROUPS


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

    # Half-angle form of the specified cosine schedule. Compute the
    # remaining fraction directly to avoid cancellation near the floor.
    # The warmup-free first update and the final update are exact endpoints.
    duration = updates - warmup if warmup else updates - 1
    if not warmup and update == 1:
        return maximum
    remaining = (updates - update) / duration
    cosine_fraction = math.sin(math.pi * 0.5 * remaining) ** 2
    return maximum * (ratio + (1.0 - ratio) * cosine_fraction)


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
        if len(metrics) != len(METRIC_NAMES):
            raise ValueError("unexpected sample metric fields")
        try:
            values = tuple(metrics[key] for key in METRIC_NAMES)
        except KeyError as exc:
            raise ValueError("unexpected sample metric fields") from exc
        if any(v.ndim != 0 or v.requires_grad for v in values):
            raise ValueError("sample metrics must be detached scalars")
        # One fixed-size FP64 accumulator for the entire window. Subsequent
        # FP32 rows are promoted by add_, not materialized as a second FP64
        # row. No per-sample scalar transfer or retained graph.
        row = torch.stack(values)
        if self._sum is None:
            self._sum = row.to(dtype=torch.float64)
        else:
            self._sum.add_(row)
        self.count += 1

    def mean(self) -> dict[str, float]:
        if not self.count:
            raise RuntimeError("empty accumulation window")
        # Transfer the eight accumulated scalars together at the window
        # boundary, then reduce/check on the host before AdamW can advance.
        values = [total / self.count for total in self._sum.cpu().tolist()]
        if not all(math.isfinite(value) for value in values):
            raise FloatingPointError("non-finite window training metrics")
        return dict(zip(METRIC_NAMES, values))


@torch.no_grad()
def _clip_window_gradients(params, max_norm: float) -> float:
    """Clip the averaged gradients once; return the native pre-clip L2 norm.

    A non-finite gradient or native norm (including FP32 norm overflow)
    is a failed window, not a request to recover or rescale in wider precision.
    """
    norm = torch.nn.utils.clip_grad_norm_(
        params, max_norm, norm_type=2.0, error_if_nonfinite=True)
    return float(norm.item())


def adamw_window_step(optimizer, *, sample_count: int, base_lr: float,
                      train: dict) -> tuple[float, dict[str, float]]:
    """Reduce and clip a complete window, then perform exactly one AdamW step.

    Return after the native step succeeds, without scanning parameters or
    optimizer state. A normal return is not proof that every written
    value is finite; subsequent required numerical boundaries still apply.
    A step exception propagates before counters/EMA advance. Native
    in-place writes are not rolled back and the failed run must not retry.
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
    if sample_count != 1:
        with torch.no_grad():
            for param in params:
                param.grad.div_(sample_count)
    rates = set_optimizer_lr(optimizer, base_lr, train["module_lr_multipliers"])
    # Global L2 is measured after division by the actual number of draws.
    # Native clipping rejects a nonfinite norm before writing clipped
    # gradients; in that case neither AdamW nor the caller's EMA can advance.
    grad_norm = _clip_window_gradients(params, train["optimizer"]["grad_clip"])
    optimizer.step()
    return grad_norm, rates


class WeightEMA:
    """Independent run-wide FP32 shadow state, not the network's Geometry EMA.

    The shadow is updated only after successful AdamW steps. Floating buffers
    follow the same EMA formula; non-floating buffers are copied on scheduled
    updates. Native FP32 lerp uses ordinary floating-point rounding, not
    an exact real-arithmetic rounding guarantee. No parameters are replaced
    and no autograd graph is retained.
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
            # A single native FP32 interpolation per floating state.
            # Same-device FP32 sources need no conversion allocation;
            # different devices/dtypes need at most one converted state,
            # never a second model-sized bank or packed integer workspace.
            weight = 1.0 - self.decay
            for name, shadow in self._state.items():
                source = raw[name]
                if copy_raw or self.decay == 0.0 or not shadow.is_floating_point():
                    shadow.copy_(source)
                else:
                    source = source.to(device=shadow.device, dtype=torch.float32)
                    shadow.lerp_(source, weight)
                del source
        self.last_update = global_update
        return scheduled
