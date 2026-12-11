"""Shared device names and explicit native execution selection.

Syntax parsing is standard-library-only so CLI help, YAML validation and
saved configuration inspection do not initialize a numerical backend.
"""
from __future__ import annotations

import re


def normalize_device_name(value: str) -> str:
    """Canonicalize the documented CUDA shorthand; never infer another device."""
    if type(value) is str:
        if value == "cpu":
            return value
        if value == "cuda":
            return "cuda:0"
        if re.fullmatch(r"cuda:(?:0|[1-9][0-9]*)", value):
            return value
    raise ValueError(f"invalid device {value!r}; expected cpu, cuda, or cuda:N (N >= 0)")


def execution_device(value, *, bf16=False):
    import torch

    if not isinstance(value, (str, torch.device)):
        raise ValueError(f"invalid device {value!r}; use cuda:0 (or cuda:N) or explicit cpu")
    name = normalize_device_name(str(value))
    try:
        device = torch.device(name)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"invalid device {value!r}; use cuda:0 (or cuda:N) "
                         "or explicit cpu") from exc
    if device.type == "cpu":
        # CPU is a single explicit diagnostic target, not an indexed alias.
        if bf16 and not torch.amp.autocast_mode.is_autocast_available("cpu"):
            raise RuntimeError("CPU BF16 autocast is unavailable in this PyTorch build; "
                               "use explicit FP32 for a separate diagnostic")
        return device
    if device.type != "cuda":
        raise ValueError(f"unsupported device {value!r}; RGFormer supports CUDA "
                         "or explicit CPU diagnostics")
    # Some Torch builds store DeviceIndex in a narrow signed integer.
    # In particular, parsing "cuda:256" can silently produce cuda:0 and
    # "cuda:255" can produce index=None. Never let an explicit string
    # select a different physical device through that conversion.
    if str(device) != name or device.index is None or device.index < 0:
        raise ValueError(f"invalid or unrepresentable CUDA device index: {value!r}")
    if not torch.cuda.is_available():
        reason = ("this PyTorch build has no CUDA support" if torch.version.cuda is None
                  else "CUDA is not available to this Python process; check the GPU and driver")
        raise RuntimeError(f"configured device {value!r} requires CUDA: {reason}. "
                           "See README.md; use explicit CPU only for diagnostics.")
    if device.index >= torch.cuda.device_count():
        raise RuntimeError(f"configured CUDA device does not exist: {device}; "
                           "check the visible GPU indices")
    if bf16:
        if not torch.amp.autocast_mode.is_autocast_available("cuda"):
            raise RuntimeError(f"CUDA BF16 autocast is unavailable on {device} in this PyTorch build")
        # Native support must be queried on the selected visible device,
        # not the embedding process's current device. No emulation probe.
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"native BF16 is unavailable on {device}; "
                                   "use a native BF16-capable CUDA device or explicitly "
                                   "configure FP32 for a separate diagnostic")
    return device
