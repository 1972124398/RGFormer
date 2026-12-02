"""Shared FP32 compensated arithmetic in bounded binary working units.

These primitives preserve low words for selected cancellation repairs.
They do not select candidates, sanitize nonfinite operands, or promise
arbitrary precision for unbounded exponent spreads or reductions.
"""
from __future__ import annotations

import torch


def _two_sum(left: torch.Tensor, right: torch.Tensor):
    """FP32 sum and its rounding residue in safe common numerical units."""
    total = left + right
    part = total - left
    return total, (left - (total - part)) + (right - part)


def _mantissa_product_parts(left: torch.Tensor, right: torch.Tensor):
    """FP32 TwoProduct in normal mantissa units, plus the binary exponent.

    Splitting with 2**12+1 gives short significands whose component
    products are exact in FP32. Working on frexp mantissas prevents the
    splitter or intermediate products from overflowing/underflowing for
    finite inputs. No fused multiply-add behavior is assumed.
    """
    a, ae = torch.frexp(left)
    b, be = torch.frexp(right)

    def split(x):
        expanded = x * 4097.0
        hi = expanded - (expanded - x)
        return hi, x - hi

    ah, al = split(a)
    bh, bl = split(b)
    product = a * b
    low = (((ah * bh - product) + al * bh) + ah * bl) + al * bl
    return product, low, ae + be


def add_words(ah, al, bh, bl):
    """Add two compensated FP32 values in common, bounded working units."""
    main, error = _two_sum(ah, bh)
    tail, tail_error = _two_sum(al, bl)
    correction, correction_error = _two_sum(error, tail)
    high, low = _two_sum(main, correction)
    return _two_sum(high, low + (tail_error + correction_error))


def sum_words(high, low):
    """Pairwise reduction, keeping each addition's low word until the root."""
    while high.shape[-1] > 1:
        pairs = high.shape[-1] // 2
        stop = 2 * pairs
        h, l = add_words(
            high[..., :stop:2], low[..., :stop:2],
            high[..., 1:stop:2], low[..., 1:stop:2])
        if stop != high.shape[-1]:
            h = torch.cat((h, high[..., -1:]), dim=-1)
            l = torch.cat((l, low[..., -1:]), dim=-1)
        high, low = h, l
    return high.squeeze(-1), low.squeeze(-1)
