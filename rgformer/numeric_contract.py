"""Scalar contracts shared by config and FP32 training/geometry paths.

Validation is host-only: no tensor allocation, device synchronization,
implicit clipping or change to ordinary FP32 arithmetic.
"""
from __future__ import annotations

import math

MAX_SEED = (1 << 63) - 1
MIN_POSITIVE_FP32 = 2.0 ** -149
MAX_FINITE_FP32 = (2.0 - 2.0 ** -23) * 2.0 ** 127


def require_fp32_scalar(value, name: str, *, positive: bool = False,
                        nonnegative: bool = False) -> float:
    """Reject scalars outside finite FP32 range before implicit conversion.

    A nonzero magnitude must be at least the smallest FP32 subnormal.
    This does not require exact FP32 representation or guarantee that
    subsequent operations cannot overflow/underflow. Return the original
    Python float, not a clipped or pre-rounded value.
    """
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name}: expected finite real number")
    x = float(value)
    if positive and x <= 0:
        raise ValueError(f"{name}: expected positive number")
    if nonnegative and x < 0:
        raise ValueError(f"{name}: expected nonnegative number")
    if x != 0.0 and not MIN_POSITIVE_FP32 <= abs(x) <= MAX_FINITE_FP32:
        raise ValueError(f"{name}: nonzero magnitude outside finite FP32 range")
    return x
