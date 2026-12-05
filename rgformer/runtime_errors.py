"""Shared recoverability policy for sample execution, not process/loader failures."""
from __future__ import annotations

import torch


def restore_actions(actions, failure: BaseException | None = None) -> None:
    """Attempt every independent restoration, without masking the primary error.

    A failed restore is fatal to a surrounding transaction even if its body
    completed. During unwinding, retain the original exception (including
    KeyboardInterrupt) and attach secondary failures as diagnostic notes.
    Actions are named so callers can distinguish the affected state.
    """
    cleanup_failure = None
    for name, restore in actions:
        try:
            restore()
        except BaseException as exc:
            if failure is not None:
                failure.add_note(f"{name} also failed: {exc!r}")
            elif cleanup_failure is None:
                cleanup_failure = exc
                cleanup_failure.add_note(f"{name} failed")
            else:
                cleanup_failure.add_note(f"{name} also failed: {exc!r}")
    if cleanup_failure is not None:
        raise cleanup_failure


def classify_execution_error(exc: BaseException, device: torch.device) -> tuple[str, bool]:
    if isinstance(exc, KeyboardInterrupt):
        return "cancelled", False
    if isinstance(exc, FloatingPointError):
        return "numerical_error", True
    if isinstance(exc, (MemoryError, torch.OutOfMemoryError)):
        return "resource_error", True
    if isinstance(exc, RuntimeError):
        message = str(exc).lower()
        # CPU allocator failures and older runtime backends can report a
        # plain RuntimeError instead of the PyTorch OOM subclass.
        if any(marker in message for marker in (
                "out of memory", "can't allocate memory", "cannot allocate memory",
                "not enough memory", "std::bad_alloc", "cublas_status_alloc_failed",
                "cudnn_status_alloc_failed")):
            return "resource_error", True
        # An unclassified CUDA execution error may leave a poisoned device
        # context (e.g. illegal address/device assert). Do not keep evaluating
        # on that context or falsely mark the fixed evaluation complete.
        return "runtime_error", device.type == "cpu"
    # Unexpected contract/programming errors are recorded with the partial
    # result, but never treated as a recoverable single-object failure.
    return "runtime_error", False


def execution_device(value, *, bf16=False):
    try:
        device = torch.device(value)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"invalid device {value!r}; use cuda:0 (or cuda:N) "
                         "or explicit cpu") from exc
    if device.type == "cpu":
        # Explicit CPU diagnostic only. Never silently substitute for CUDA.
        return torch.device("cpu")
    if device.type != "cuda":
        raise ValueError(f"unsupported device {value!r}; RGFormer supports CUDA "
                         "or explicit CPU diagnostics")
    # Some Torch builds store DeviceIndex in a narrow signed integer.
    # In particular, parsing "cuda:256" can silently produce cuda:0 and
    # "cuda:255" can produce index=None. Never let an explicit string
    # select a different physical device through that conversion.
    if ((isinstance(value, str) and value.startswith("cuda:")
         and str(device.index) != value[len("cuda:"):])
            or (device.index is not None and device.index < 0)):
        raise ValueError(f"invalid or unrepresentable CUDA device index: {value!r}")
    if not torch.cuda.is_available():
        reason = ("this PyTorch build has no CUDA support" if torch.version.cuda is None
                  else "CUDA is not available to this Python process; check the GPU and driver")
        raise RuntimeError(f"configured device {value!r} requires CUDA: {reason}. "
                           "See README.md; use explicit CPU only for diagnostics.")
    device = torch.device("cuda", device.index if device.index is not None else 0)
    if device.index >= torch.cuda.device_count():
        raise RuntimeError(f"configured CUDA device does not exist: {device}; "
                           "check the visible GPU indices")
    if bf16:
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"native BF16 is unavailable on {device}; "
                                   "use a native BF16-capable CUDA device or explicitly "
                                   "configure FP32 for a separate diagnostic")
    return device

