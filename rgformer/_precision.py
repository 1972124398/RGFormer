"""Autocast boundaries shared by training, generation and geometry.

Parameters remain FP32. The runner owns one feature scope per sample;
geometry helpers temporarily leave that scope without changing its cache.
"""
from __future__ import annotations

import torch


def sample_autocast(points: torch.Tensor, amp: str):
    """Feature scope for one encode and all decode steps, not loss/backward.

    Callers validate amp and enter this at the sample boundary (outside any
    other sample scope). Keep PyTorch's default weight-cache policy; native
    non-reentrant checkpoint restores the forward autocast settings on replay.
    """
    return torch.autocast(device_type=points.device.type, dtype=torch.bfloat16,
                          enabled=(amp == "bf16"))


def fp32(x: torch.Tensor | torch.device):
    """Disable autocast locally; explicitly cast geometric operands as needed.

    This context alone does not promote a BF16 tensor or demote CPU float64.
    Keeping conversions at the operation sites preserves their dtype contracts.
    """
    device = x if isinstance(x, torch.device) else x.device
    return torch.autocast(device_type=device.type, enabled=False)
