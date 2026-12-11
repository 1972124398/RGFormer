"""Native autocast boundaries shared by training, generation and geometry.

Parameters remain FP32. A runner owns one feature scope per sample;
geometry helpers temporarily leave that scope without changing its cache.
The explicit matmul policy remains a separate native numerical setting.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from .device import execution_device


def require_outside_autocast() -> None:
    """A sample/run cannot inherit another CPU or CUDA autocast scope.

    Even a CUDA sample has CPU observation work and may use CPU Weight EMA.
    Nested samples could otherwise reuse an outer cast-weight cache across
    weight updates, or run backward/AdamW in a caller's autocast scope.
    Native checkpoint replay and local geometry scopes are not sample entry
    points and retain their own PyTorch-managed autocast semantics.
    """
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError("RGFormer sample/run execution must start outside CPU and CUDA autocast")


def set_matmul_precision(precision: str) -> None:
    """Apply the configured native FP32 matmul policy, never a warning fallback.

    Use the same PyTorch policy API for stage setup, deployment and restore.
    Incompatible external backend precision APIs are native errors; do not
    silently replace them with another policy.
    """
    if type(precision) is not str or precision not in ("highest", "high", "medium"):
        raise ValueError("matmul_precision must be highest, high or medium")
    torch.set_float32_matmul_precision(precision)
    if torch.get_float32_matmul_precision() != precision:
        raise RuntimeError(f"could not apply requested FP32 matmul precision {precision!r}")


def sample_autocast(x: torch.Tensor | torch.device, amp: str):
    """Validate and create the feature scope for one complete sample.

    CPU BF16 is an explicit PyTorch diagnostic mode; CUDA BF16 requires
    native support on the actual model device. FP32 never enables autocast.
    Check configuration before entering a generation failure transaction.
    Keep the native weight cache and non-reentrant checkpoint replay.
    """
    require_outside_autocast()
    if type(amp) is not str or amp not in ("fp32", "bf16"):
        raise ValueError("amp must be fp32 or bf16")
    device = x if isinstance(x, torch.device) else x.device
    device = execution_device(device, bf16=amp == "bf16")
    return _checked_sample_autocast(device, amp)


@contextmanager
def _checked_sample_autocast(device: torch.device, amp: str):
    enabled = amp == "bf16"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled):
        # A backend warning that disables autocast is not a successful
        # BF16 run. Check thread-local mode, not the dtype of every operator.
        if (torch.is_autocast_enabled(device.type) != enabled
                or (enabled and torch.get_autocast_dtype(device.type) != torch.bfloat16)):
            raise RuntimeError(f"requested {amp} autocast could not be established on {device}")
        yield


def fp32(x: torch.Tensor | torch.device):
    """Disable autocast locally; explicitly cast geometric operands as needed.

    This context alone does not promote a BF16 tensor or demote CPU float64.
    Nor does it change the configured internal FP32 matmul policy. Keeping
    conversions at operation sites preserves their dtype contracts.
    """
    device = x if isinstance(x, torch.device) else x.device
    return torch.autocast(device_type=device.type, enabled=False)
