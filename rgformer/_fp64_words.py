"""Private scalar binary64 range/cancellation recovery for CPU geometry."""
from __future__ import annotations


def exact_dyadic_dot(left, right, addends=None, *, product_shift=0):
    """Round an exact sum of stored binary64 products and scalar addends once.

    Each finite float is an integer divided by a power of two. Multiply
    the integer numerators, align the denominator exponents, then sum
    signed integers before converting the single ratio to float64.
    The optional power-of-two product factor is applied exactly before
    rounding, including when halving an original subnormal dimension.
    Callers use this on short, selected compensation candidates only.
    It avoids both physical-word underflow and intermediate fsum overflow.
    """
    terms = []

    def parts(value):
        numerator, denominator = float(value).as_integer_ratio()
        return numerator, denominator.bit_length() - 1

    for x, y in zip(left, right):
        if x == 0. or y == 0.:
            continue
        xn, xe = parts(x)
        yn, ye = parts(y)
        terms.append((xn * yn, xe + ye - product_shift))
    if addends is not None:
        terms.extend(parts(value) for value in addends if value != 0.)
    if not terms:
        return 0.
    exponent = max(0, max(power for _, power in terms))
    numerator = sum(n << (exponent - power) for n, power in terms)
    # Python integer true division rounds the ratio directly to binary64;
    # converting the numerator or denominator independently could overflow.
    return numerator / (1 << exponent)
