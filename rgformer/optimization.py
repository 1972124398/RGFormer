"""Run-local AdamW, update-window reduction and Weight EMA (DESIGN §8.3–8.5).

No network math, loss scaling, data sampling or checkpoint serialization lives
here. The same FP32 parameters are retained across all training stages.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from weakref import ref

import torch

from .config import MODULE_GROUPS
from .device import execution_device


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


def configure_adamw(model, train: dict, previous=None, *, reset=False,
                    base_lr: float | None = None):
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
    set_optimizer_lr(optimizer, cfg["lr"] if base_lr is None else base_lr,
                     train["module_lr_multipliers"])
    for group in optimizer.param_groups:
        group["weight_decay"] = cfg["weight_decay"]
    optimizer.defaults.update(lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    optimizer.zero_grad(set_to_none=True)
    return optimizer


def snapshot_model_state(model) -> dict:
    """Independent detached CPU model state, including persistent buffers."""
    return {name: value.detach().to(device="cpu", copy=True)
            for name, value in model.state_dict().items()}


def snapshot_adamw(optimizer) -> dict:
    """Independent CPU snapshot of native AdamW state, without model weights.

    Only call at a complete update boundary. Native state_dict borrows its
    tensors; copy each directly to CPU, not via a second GPU optimizer bank.
    """
    state = optimizer.state_dict()
    return {
        "state": {
            key: {name: (value.detach().to(device="cpu", copy=True)
                         if isinstance(value, torch.Tensor) else deepcopy(value))
                  for name, value in fields.items()}
            for key, fields in state["state"].items()
        },
        "param_groups": deepcopy(state["param_groups"]),
    }


def restore_adamw(model, stage, completed_updates: int, state: dict, *,
                  parameter_names=None):
    """Rebind saved native moments to the already restored fixed model.

    The caller supplies the saved effective stage and successful local update
    count, not a second scheduler cursor. A stage's reset flag applies only
    when entering it, never when restoring its already completed updates.
    Native load_state_dict may reuse supplied tensor storage (e.g. CPU step
    scalars); ownership of this deserialized optimizer state passes to the
    restored optimizer. No step, EMA or RNG advancement occurs here.
    """
    if type(completed_updates) is not int or not 1 <= completed_updates <= stage.updates:
        raise ValueError("optimizer restoration requires a completed stage update")
    train = stage.config["train"]
    base_lr = stage_learning_rate(stage.updates, completed_updates, train)
    apply_stage_freeze(model, train["freeze_modules"])
    optimizer = configure_adamw(model, train, base_lr=base_lr)

    # Native load_state_dict maps parameters by group position, not name.
    # Reject a different group order or stage policy before that mapping.
    saved_groups = state["param_groups"]
    if tuple(group["name"] for group in saved_groups) != MODULE_GROUPS:
        raise ValueError("saved AdamW parameter group order differs")
    for saved, current in zip(saved_groups, optimizer.param_groups):
        if (len(saved["params"]) != len(current["params"])
                or tuple(saved["betas"]) != tuple(current["betas"])
                or saved["weight_decay"] != current["weight_decay"]
                or not math.isclose(saved["lr"], current["lr"], rel_tol=1e-12, abs_tol=0.0)):
            raise ValueError("saved AdamW groups do not match the completed stage update")
        # The run only configures LR, betas and decay; all other native
        # AdamW policies must retain the actual default semantics. Do not
        # silently adopt a different epsilon, maximization, AMSGrad or
        # execution mode through native load_state_dict. Older native
        # state dictionaries may omit subsequently introduced defaults.
        if saved.get("eps") != current["eps"]:
            raise ValueError("saved AdamW eps differs from the native run policy")
        for key in ("amsgrad", "maximize", "capturable",
                    "differentiable", "foreach", "fused"):
            if key in saved and (key not in current or saved[key] != current[key]):
                raise ValueError(f"saved AdamW {key} differs from the native run policy")
        if saved.get("decoupled_weight_decay", True) is not True:
            raise ValueError("saved AdamW must use decoupled weight decay")
    if parameter_names is not None:
        names = {id(param): name for name, param in model.named_parameters()}
        current_names = [[names[id(param)] for param in group["params"]]
                         for group in optimizer.param_groups]
        if current_names != parameter_names:
            raise ValueError("saved AdamW parameter names/order differ from the live model")
    optimizer.load_state_dict(state)
    return optimizer


# All raw errors use detached FP64 scalars (including TensorBoard storage).
ERROR_METRIC_NAMES = ("corner_mae_normalized", "corner_mae_relative",
                      "thickness_mae_normalized", "thickness_mae_relative",
                      "thickness_mae_over_h0")
METRIC_NAMES = ("loss", "loss_plate", "loss_eos", "corner_loss",
                "weighted_thickness_loss", "loss_eos_add", "loss_eos_terminal",
                *ERROR_METRIC_NAMES, "add_accuracy", "eos_accuracy")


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
        # One fixed-size FP64 accumulator for the entire window. Stacking
        # promotes mixed FP32/FP64 detached scalars without narrowing raw
        # errors. No per-sample scalar transfer or retained graph.
        row = torch.stack(values)
        if self._sum is None:
            self._sum = row.to(dtype=torch.float64)
        else:
            self._sum.add_(row)
        self.count += 1

    def mean(self) -> dict[str, float]:
        if not self.count:
            raise RuntimeError("empty accumulation window")
        # Transfer the accumulated scalars together at the window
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
                      train: dict) -> tuple[float, dict[str, float], dict[str, int]]:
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
    trainable_count = 0
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.requires_grad:
                trainable_count += 1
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
    # Global L2 is measured after division by the actual number of draws.
    # Native clipping rejects a nonfinite norm before writing clipped
    # gradients; in that case neither AdamW nor the caller's EMA can advance.
    grad_norm = _clip_window_gradients(params, train["optimizer"]["grad_clip"])
    rates = set_optimizer_lr(optimizer, base_lr, train["module_lr_multipliers"])
    optimizer.step()
    # Counts refer to tensors, not individual elements or nonzero gradients.
    # They reuse the existing optimizer-owned parameter traversal.
    return grad_norm, rates, {"grad_tensor_count": len(params),
                             "trainable_tensor_count": trainable_count}


def _weight_ema_policy(config: dict) -> dict:
    """Resolve the run-wide policy once, including the actual shadow device."""
    if config["enabled"] is not True:
        raise ValueError("disabled Weight EMA must not allocate shadow state")
    decay = config["decay"]
    if (isinstance(decay, bool) or not isinstance(decay, (int, float))
            or not math.isfinite(decay) or not 0 <= decay < 1):
        raise ValueError("Weight EMA decay must be in [0, 1)")
    warmup, every = config["warmup_steps"], config["update_every"]
    if type(warmup) is not int or warmup < 0:
        raise ValueError("Weight EMA warmup_steps must be a nonnegative integer")
    if type(every) is not int or every < 1:
        raise ValueError("Weight EMA update_every must be a positive integer")
    return {"decay": float(decay), "warmup_steps": warmup,
            "update_every": every, "device": str(execution_device(config["device"]))}


def _ema_dtype(value: torch.Tensor) -> torch.dtype:
    return torch.float32 if value.is_floating_point() else value.dtype


def _check_ema_state(raw, shadow, *, device: torch.device) -> None:
    """Check state metadata before writing or allocating the shadow bank.

    No tensor-value scan, host synchronization or raw parameter copy is
    required to establish the state structure. Floating raw state is
    intentionally represented in FP32; integer/bool state retains its dtype.
    """
    if not isinstance(shadow, Mapping) or raw.keys() != shadow.keys():
        raise RuntimeError("model state structure changed or saved Weight EMA keys differ")
    for name, source in raw.items():
        target = shadow[name]
        if not isinstance(target, torch.Tensor):
            raise ValueError(f"Weight EMA state is not a tensor: {name}")
        if source.shape != target.shape:
            raise RuntimeError(f"model state shape changed or saved Weight EMA shape differs: {name}")
        if target.dtype != _ema_dtype(source):
            raise ValueError(f"Weight EMA state dtype differs: {name}")
        if (target.device != device or target.layout != source.layout
                or target.requires_grad or target.grad_fn is not None):
            raise ValueError(f"Weight EMA state device/layout/autograd metadata differs: {name}")


class WeightEMA:
    """Independent run-wide FP32 shadow state, not the network's Geometry EMA.

    The shadow is updated only after successful AdamW steps. Floating buffers
    follow the same EMA formula; non-floating buffers are copied on scheduled
    updates. Native FP32 lerp uses ordinary floating-point rounding, not
    an exact real-arithmetic rounding guarantee. No parameters are replaced
    and no autograd graph is retained.
    """
    def __init__(self, model, config: dict):
        self._policy = _weight_ema_policy(config)
        self._last_update = 0
        self._state = {
            name: value.detach().to(
                device=self.device, dtype=_ema_dtype(value), copy=True)
            for name, value in model.state_dict().items()
        }

    @property
    def device(self) -> torch.device:
        return torch.device(self._policy["device"])

    @property
    def decay(self) -> float:
        return self._policy["decay"]

    @property
    def warmup_steps(self) -> int:
        return self._policy["warmup_steps"]

    @property
    def update_every(self) -> int:
        return self._policy["update_every"]

    @property
    def last_update(self) -> int:
        """Last consumed successful global update, including skipped EMA steps."""
        return self._last_update

    def require_position(self, global_update: int) -> None:
        if type(global_update) is not int or global_update != self.last_update:
            raise RuntimeError("Weight EMA has not consumed the current update")

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Borrowed detached shadow tensors (read-only, like Module.state_dict)."""
        return dict(self._state)

    def snapshot(self, device="cpu") -> dict[str, torch.Tensor]:
        """Independent weights-only snapshot for evaluation or deployment."""
        return {name: value.detach().to(device=device, copy=True)
                for name, value in self._state.items()}

    def capture_training_state(self) -> dict:
        """Independent CPU shadow plus run-wide policy and consumed update.

        Unlike snapshot(), this constituent is sufficient to restore EMA
        cadence; it is not a deployment state_dict or a complete resume file.
        The engine must call it only at a completed training update boundary.
        """
        if self.last_update < 1:
            raise RuntimeError("Weight EMA training snapshot requires a completed update")
        return {"policy": dict(self._policy), "last_update": self.last_update,
                "shadow": self.snapshot("cpu")}

    @classmethod
    def from_training_state(cls, model, config: dict, state: dict, *,
                            completed_updates: int) -> WeightEMA:
        """Restore the full shadow directly, without initializing it from raw.

        The model is already constructed and raw weights restored. State
        tensors must be independent CPU snapshots of the same model schema.
        No EMA step, RNG operation, parameter replacement or second device
        shadow bank is involved. The saved state remains caller-owned.
        """
        policy = _weight_ema_policy(config)
        if type(completed_updates) is not int or completed_updates < 1:
            raise ValueError("Weight EMA restoration requires a completed global update")
        if not isinstance(state, dict) or state.keys() != {"policy", "last_update", "shadow"}:
            raise ValueError("invalid saved Weight EMA training state")
        saved_policy = state["policy"]
        if (not isinstance(saved_policy, dict) or saved_policy != policy
                or any(type(saved_policy[key]) is not type(value)
                       for key, value in policy.items())):
            raise ValueError("saved Weight EMA policy differs from the run configuration")
        if type(state["last_update"]) is not int or state["last_update"] != completed_updates:
            raise ValueError("saved Weight EMA update position differs from completed global update")
        shadow = state["shadow"]
        _check_ema_state(model.state_dict(), shadow, device=torch.device("cpu"))
        result = cls.__new__(cls)
        result._policy = policy
        result._last_update = completed_updates
        device = result.device
        result._state = {name: value.detach().to(device=device, copy=True)
                         for name, value in shadow.items()}
        return result

    @torch.no_grad()
    def update(self, model, global_update: int) -> bool:
        if type(global_update) is not int or global_update != self.last_update + 1:
            raise ValueError("Weight EMA requires consecutive successful global updates")
        copy_raw = global_update <= self.warmup_steps
        scheduled = copy_raw or global_update % self.update_every == 0
        if scheduled:
            raw = model.state_dict()
            _check_ema_state(raw, self._state, device=self.device)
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
        # Even skipped updates consume the successful global update; the
        # next schedule decision must never use a count of actual blends.
        self._last_update = global_update
        return scheduled


def restore_weight_ema(model, config: dict, completed_updates: int,
                       state: dict | None) -> WeightEMA | None:
    """Restore enabled EMA or verify that the disabled run saved no shadow."""
    if type(completed_updates) is not int or completed_updates < 1:
        raise ValueError("Weight EMA restoration requires a completed global update")
    if config["enabled"] is False:
        if state is not None:
            raise ValueError("disabled Weight EMA must have null saved training state")
        return None
    if state is None:
        raise ValueError("enabled Weight EMA requires saved training state")
    return WeightEMA.from_training_state(model, config, state,
                                         completed_updates=completed_updates)
