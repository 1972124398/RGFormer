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


def _accumulate_fp32_products(digits: torch.Tensor, left: torch.Tensor,
                              right: torch.Tensor) -> None:
    """Add one bounded block of finite stored-FP32 products to signed limbs.

    The accumulator uses radix 2**30 in units of 2**-298. Inputs have
    shape [R,T]. Each product occupies at most three adjacent digits.
    The caller bounds T and propagates carries between successive blocks.
    """
    radix_bits = 30
    mask = (1 << radix_bits) - 1

    def unpack(x):
        bits = x.contiguous().view(torch.int32).to(torch.int64)
        exponent = (bits >> 23) & 255
        significand = (bits & ((1 << 23) - 1)) | ((exponent != 0).to(torch.int64) << 23)
        return significand, exponent.clamp_min(1), bits < 0

    ma, ea, sa = unpack(left)
    mb, eb, sb = unpack(right)
    product = ma * mb
    shift = ea + eb - 2
    index = shift // radix_bits
    offset = shift % radix_bits
    lo = (product & mask) << offset
    hi = (product >> radix_bits) << offset
    d0 = lo & mask
    d1 = (lo >> radix_bits) | (hi & mask)
    d2 = hi >> radix_bits
    sign = torch.where(sa ^ sb, -1, 1)
    digits.scatter_add_(1, torch.cat((index, index + 1, index + 2), dim=-1),
                        torch.cat((d0 * sign, d1 * sign, d2 * sign), dim=-1))


def _carry_product_digits(digits: torch.Tensor) -> None:
    """Bound the lower digits between blocks, keeping the top limb signed.

    Dropping the last signed carry would turn a negative partial sum into
    a large positive integer. Keep that sign until the shared final round.
    """
    for i in range(digits.shape[-1] - 1):
        limb = digits[:, i]
        carry = limb >> 30
        limb.bitwise_and_((1 << 30) - 1)
        digits[:, i + 1].add_(carry)


@torch.no_grad()
def _exact_six_product_sum(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Round a finite, stored-FP32 dot of at most six terms exactly once.

    Internal exceptional-path helper. Inputs are equal-shaped contiguous
    rows [R,T], 1 <= T <= 6, on one device, with finite FP32 entries.
    Use integer significands only; no FP64 device operations or transfers.
    Six products fit in 19 radix-2**30 limbs (570 bits), including the
    adjacent rounding digit. The original small-dot workspace is unchanged.
    """
    digits = torch.zeros((left.shape[0], 19), dtype=torch.int64, device=left.device)
    _accumulate_fp32_products(digits, left, right)
    return _round_fp32_radix(digits, -298)


@torch.no_grad()
def _exact_four_term_sum(terms: torch.Tensor) -> torch.Tensor:
    """Round finite stored FP32 affine terms once, including wide cancellation.

    Exceptional rows only: [R,T], 1 <= T <= 4, finite FP32, one device.
    A stored finite float is signed M * 2**(E-150), where M has at most
    24 bits and E is the stored exponent clamped to at least one.
    In units of 2**-150, each term is an integer with at most 278 bits;
    four terms and their signed carries fit in ten radix-2**30 limbs.
    This unit also leaves one guard bit below the minimum FP32 subnormal.
    Each term contributes to at most two adjacent limbs, with a signed
    int64 scatter sum bounded by four radix digits per limb. Reuse the
    shared integer rounding routine, without FP64 or CPU transfers.
    """
    radix_bits = 30
    mask = (1 << radix_bits) - 1
    bits = terms.contiguous().view(torch.int32).to(torch.int64)
    exponent = (bits >> 23) & 255
    significand = ((bits & ((1 << 23) - 1))
                   | ((exponent != 0).to(torch.int64) << 23))
    shift = exponent.clamp_min(1)
    index, offset = shift // radix_bits, shift % radix_bits
    shifted = significand << offset
    sign = torch.where(bits < 0, -1, 1)
    digits = torch.zeros((terms.shape[0], 10), dtype=torch.int64,
                         device=terms.device)
    digits.scatter_add_(1, torch.cat((index, index + 1), dim=-1),
                        torch.cat(((shifted & mask) * sign,
                                   (shifted >> radix_bits) * sign), dim=-1))
    return _round_fp32_radix(digits, -150)


def _radix_magnitude(digits):
    """Canonical magnitude and sign of a sufficiently wide signed radix sum."""
    radix_bits = 30
    radix = 1 << radix_bits
    mask = radix - 1
    count = digits.shape[-1]
    # Canonical signed radix representation. Arithmetic right shift is
    # floor division, including for negative digits. The extra high bits
    # ensure the final carry is exactly 0 (nonnegative) or -1 (negative).
    carry = torch.zeros_like(digits[:, 0])
    canonical = []
    for limb in digits.unbind(-1):
        total = limb + carry
        canonical.append(total & mask)
        carry = total >> radix_bits
    digits = torch.stack(canonical, dim=-1)
    negative = carry < 0
    positions = torch.arange(count, dtype=torch.int64, device=digits.device)
    # Magnitude of a negative two's-complement number: below the first
    # nonzero limb the digits remain zero, at it take radix-digit, above
    # it take radix-1-digit. No second sequential carry chain is needed.
    first = torch.where(digits != 0, positions, count).amin(-1, keepdim=True)
    neg_digits = torch.where(positions < first, 0,
                             torch.where(positions == first, radix - digits, mask - digits))
    magnitude = torch.where(negative[:, None], neg_digits, digits)

    return magnitude, negative


def _round_fp32_radix(digits, unit_exponent, extra_sticky=None):
    """Round signed radix-2**30 sums in units of 2**unit_exponent.

    The caller supplies sufficient high limbs for signed carries, the
    rounding cut, and its adjacent digit. All input rows are finite
    integer sums; no floating intermediate participates in rounding.
    An optional fractional remainder below the lowest limb contributes
    only a sticky bit (the rounding cut must be strictly above that unit).
    """
    magnitude, negative = _radix_magnitude(digits)
    return _round_fp32_radix_magnitude(
        magnitude, negative, unit_exponent, extra_sticky)


def _round_fp32_radix_magnitude(magnitude, negative, unit_exponent,
                               extra_sticky=None):
    """Round a canonical magnitude with an explicit sign and sticky bit."""
    radix_bits = 30
    count = magnitude.shape[-1]
    positions = torch.arange(count, dtype=torch.int64, device=magnitude.device)

    # Locate the leading bit with integer operations; converting a limb
    # to float would mislocate a value just below a power of two.
    top = torch.where(magnitude != 0, positions, 0).amax(-1)
    leading = magnitude.gather(1, top[:, None]).squeeze(-1)
    bit = torch.zeros_like(top)
    for step in (16, 8, 4, 2, 1):
        advance = torch.where(leading >= (1 << step), step, 0)
        leading = leading >> advance
        bit = bit + advance
    highest = top * radix_bits + bit

    # For a normal FP32 output retain 24 significant bits. For a
    # subnormal retain integer multiples of 2**-149 in the given units. This performs one direct rounding even at the normal /
    # subnormal boundary; no floating intermediate can double-round it.
    cut = (highest - 23).clamp_min(-149 - unit_exponent)
    k, offset = cut // radix_bits, cut % radix_bits
    q = ((magnitude.gather(1, k[:, None]).squeeze(-1) >> offset)
         | (magnitude.gather(1, (k + 1)[:, None]).squeeze(-1) << (radix_bits - offset)))
    q = q & ((1 << 24) - 1)
    guard_pos = cut - 1
    gk, go = guard_pos // radix_bits, guard_pos % radix_bits
    guard_limb = magnitude.gather(1, gk[:, None]).squeeze(-1)
    guard = ((guard_limb >> go) & 1) != 0
    sticky = ((magnitude != 0) & (positions < gk[:, None])).any(-1)
    sticky = sticky | ((guard_limb & ((1 << go) - 1)) != 0)
    if extra_sticky is not None:
        sticky = sticky | extra_sticky
    q = q + (guard & (sticky | ((q & 1) != 0))).to(torch.int64)

    normal = highest >= -126 - unit_exponent
    rounded_up = q == (1 << 24)
    exponent = highest + unit_exponent + 127 + rounded_up.to(torch.int64)
    significand = torch.where(rounded_up, q >> 1, q)
    normal_bits = ((exponent.clamp(1, 255) << 23)
                   | (significand & ((1 << 23) - 1)))
    normal_bits = torch.where(exponent >= 255, 255 << 23, normal_bits)
    # q == 2**23 on the subnormal path is exactly the minimum normal.
    result = torch.where(normal, normal_bits, q)
    result = result | (negative.to(torch.int64) << 31)
    return result.to(torch.int32).view(torch.float32)


@torch.no_grad()
def _normalized_fp32_radix(digits, unit_exponent):
    """Return a signed FP32 mantissa and a separate integer exponent.

    For the centered-numerator accumulator the nonzero integer has at
    least 24 significant bit positions (its lowest possible set bit is
    149 in 2**-298 units). Rescale the *integer rounding unit*, rather
    than rounding the possibly unrepresentable value and then using
    frexp. A zero sum has an explicit safe rounding unit. The mantissa
    can round to +/-1; its separate exponent still represents the value.
    """
    magnitude, _ = _radix_magnitude(digits)
    positions = torch.arange(digits.shape[-1], device=digits.device,
                             dtype=torch.int64)
    top = torch.where(magnitude != 0, positions, 0).amax(-1)
    leading = magnitude.gather(1, top[:, None]).squeeze(-1)
    nonzero = leading != 0
    bit = torch.zeros_like(top)
    for step in (16, 8, 4, 2, 1):
        advance = torch.where(leading >= (1 << step), step, 0)
        leading = leading >> advance
        bit = bit + advance
    highest = top * 30 + bit
    normalized_unit = torch.where(nonzero, -highest - 1, -150)
    mantissa = _round_fp32_radix(digits, normalized_unit)
    exponent = torch.where(nonzero, highest + 1 + unit_exponent, 0)
    return mantissa, exponent


def _accumulate_fp32_mean_terms(digits, values):
    """Accumulate finite stored FP32 terms in units of 2**-174.

    Each value occupies at most two radix-2**30 limbs. With thirteen
    limbs, even the signed sum over a maximum int64 tensor axis fits
    (302 significant bits per term, plus at most 63 count bits).
    The 25 extra low bits below minsub permit a subsequent exact division
    by the stored count's 24-bit significand with a sticky remainder.
    The caller bounds term blocks and carries between them.
    """
    bits = values.resolve_neg().contiguous().view(torch.int32).to(torch.int64)
    exponent = (bits >> 23) & 255
    significand = ((bits & ((1 << 23) - 1))
                   | ((exponent != 0).to(torch.int64) << 23))
    shift = exponent.clamp_min(1) + 24
    index, offset = shift // 30, shift % 30
    shifted = significand << offset
    sign = torch.where(bits < 0, -1, 1)
    digits.scatter_add_(1, torch.cat((index, index + 1), dim=-1),
                        torch.cat(((shifted & ((1 << 30) - 1)) * sign,
                                   (shifted >> 30) * sign), dim=-1))


@torch.no_grad()
def _round_fp32_mean_digits(digits, count):
    """One FP32 nearest-even rounding of the exact stored sum / count.

    ``count`` is finite stored FP32 metadata >= 1. Divide the unsigned
    magnitude by its integer significand in radix 2**30; a partial
    dividend is below 2**54, so int64 long division is exact. Absorb
    the count's binary exponent into the result unit (<= 2**-151).
    The fractional remainder is sticky, and the original sum sign is
    retained even for a quotient rounded to signed zero.
    """
    return _round_fp32_radix_divide(digits, count, -174)



def _unsigned_radix_product(left, right):
    """Multiply two canonical nonnegative radix-2**30 integers per row.

    Split every 60-bit limb product before accumulation. Even the largest
    bank used by the moment repair has only 24 limbs, so the sum of the
    split contributions is far below signed int64 capacity. Keep the
    output's extra high limb for carries.
    """
    out = left.new_zeros((left.shape[0], left.shape[1] + right.shape[1]))
    mask = (1 << 30) - 1
    width = right.shape[1]
    for i in range(left.shape[1]):
        product = left[:, i:i + 1] * right
        out[:, i:i + width].add_(product & mask)
        out[:, i + 1:i + width + 1].add_(product >> 30)
    _carry_product_digits(out)
    return out


def _std_above_midpoint(numerator, count_square, lower_bits):
    """Compare exact variance with the square of a positive FP32 midpoint.

    ``numerator`` is 4*(n*sum(x*x)-sum(x)**2) in integer units, where x
    is measured in 2**-149. For float word b, the midpoint to b+1 is
    (2*M+1)*2**(E-151), including zero, subnormals and binade boundaries.
    Compare nonnegative integers, choosing the even word on exact ties.
    """
    radix_mask = (1 << 30) - 1
    exponent = ((lower_bits >> 23) & 255).clamp_min(1)
    significand = ((lower_bits & ((1 << 23) - 1))
                   | (((lower_bits >> 23) != 0).to(torch.int64) << 23))
    middle_square = (2 * significand + 1).square()
    multiplier = torch.stack((middle_square & radix_mask, middle_square >> 30), -1)
    # Only two limbs in the multiplier; the count square is shared across
    # the midpoint comparisons. No floating sqrt or divide is involved.
    rhs = _unsigned_radix_product(multiplier, count_square)
    shift = 2 * (exponent - 1)
    offset = (shift % 30)[:, None]
    words = rhs << offset
    index = (shift // 30)[:, None] + torch.arange(
        rhs.shape[1], device=rhs.device, dtype=torch.int64)
    threshold = torch.zeros_like(numerator)
    threshold.scatter_add_(1, index, words & radix_mask)
    threshold.scatter_add_(1, index + 1, words >> 30)
    # The shifted low/high pieces occupy disjoint bit ranges. The highest
    # differing canonical limb decides the unsigned integer comparison.
    different = numerator != threshold
    positions = torch.arange(numerator.shape[1], device=rhs.device, dtype=torch.int64)
    highest = torch.where(different, positions, 0).amax(-1, keepdim=True)
    a = numerator.gather(1, highest).squeeze(-1)
    b = threshold.gather(1, highest).squeeze(-1)
    return (a > b) | ((a == b) & ((lower_bits & 1) != 0))



def _population_integer_moments(sum_digits, square_digits, count):
    """Exact S, n and n*Q-S**2 in units of minsub and minsub squared.

    Twelve limbs cover signed S for a legal int64 token count, three
    cover n and twenty-four cover the nonnegative variance numerator.
    The mean accumulator has 25 extra low bits, all zero here.
    """
    mask = (1 << 30) - 1
    magnitude, negative = _radix_magnitude(sum_digits)
    s = ((magnitude[:, :12] >> 25)
         | ((magnitude[:, 1:13] & ((1 << 25) - 1)) << 5))
    q, _ = _radix_magnitude(square_digits)
    n = torch.stack((count & mask, (count >> 30) & mask, count >> 60), -1)
    variance = _unsigned_radix_product(n, q) - _unsigned_radix_product(s, s)
    _carry_product_digits(variance)
    signed_sum = torch.where(negative[:, None], -s, s)
    return signed_sum, n, variance


def _fp32_word_integer(word, *, twice=False, midpoint=False):
    """Decode finite FP32 magnitude in 2**-149 integer units.

    For midpoint, return twice the midpoint between word and word+1.
    The last finite word uses the virtual 2**128 endpoint: its midpoint
    is the IEEE overflow rounding threshold, not infinity itself.
    """
    exponent = (word >> 23) & 255
    significand = ((word & ((1 << 23) - 1))
                   | ((exponent != 0).to(torch.int64) << 23))
    if twice or midpoint:
        significand = 2 * significand + int(midpoint)
    shift = exponent.clamp_min(1) - 1
    index = (shift // 30)[:, None]
    shifted = significand << (shift % 30)
    digits = word.new_zeros((word.numel(), 10))
    digits.scatter_(1, index, (shifted & ((1 << 30) - 1))[:, None])
    digits.scatter_(1, index + 1, (shifted >> 30)[:, None])
    return digits


def _compare_unsigned_radix(left, right):
    """Return the sign of the difference of equal-width canonical banks."""
    positions = torch.arange(left.shape[-1], device=left.device, dtype=torch.int64)
    top = torch.where(left != right, positions, 0).amax(-1, keepdim=True)
    a = left.gather(1, top).squeeze(-1)
    b = right.gather(1, top).squeeze(-1)
    return (a > b).to(torch.int64) - (a < b).to(torch.int64)


@torch.no_grad()
def _round_fp32_std_vjp(signed_sum, n, variance, token, grad_std, seed):
    """Round an independent population-std VJP from stored operands.

    In minsub units the result is H*C/(n*sqrt(V)), C=n*X-S.
    Its sign is known before rounding, so one squared ratio is shared
    across every midpoint comparison. Reuse the two-limb midpoint
    multiplier of the forward std repair instead of evaluating the
    more general joint surd (and squaring its full threshold) repeatedly.
    The legal int64 count and finite FP32 words fit the 48-limb bank.
    """
    def words(value):
        bits = value.resolve_neg().contiguous().view(torch.int32).to(torch.int64)
        return bits & 0x7fffffff, bits < 0

    xword, xneg = words(token)
    hword, hneg = words(grad_std)
    x = _fp32_word_integer(xword)
    nx = _unsigned_radix_product(n, x)[:, :12]
    c, cneg = _radix_magnitude(torch.where(xneg[:, None], -nx, nx) - signed_sum)
    # Exact zero centered directions/true constant rows require no
    # square or search. A nonzero direction that rounds to zero below
    # still retains its mathematical sign.
    active = (c.any(-1) & variance.any(-1) & (hword != 0))
    result = torch.zeros_like(seed)
    ix = active.nonzero(as_tuple=True)[0]
    if ix.numel() == 0:
        return result
    c, n, variance = c[ix], n[ix], variance[ix]
    h = _fp32_word_integer(hword[ix], twice=True)
    b = _unsigned_radix_product(h, c)
    numerator = _unsigned_radix_product(b, b)
    numerator = torch.cat((numerator, numerator.new_zeros((ix.numel(), 4))), -1)
    # n**2 * V needs at most 806 bits for finite FP32 tokens and a
    # legal int64 count. 28 limbs leave room for the midpoint helper's
    # two-limb multiplier and its largest binary shift in 48 limbs.
    denominator = _unsigned_radix_product(
        _unsigned_radix_product(n, n), variance)[:, :28]

    result[ix] = _round_signed_std_ratio(numerator, denominator,
                                         (hneg ^ cneg)[ix], seed[ix])
    return result


def _round_signed_std_ratio(numerator, denominator, negative, seed):
    """Round a signed sqrt(numerator/denominator)/2 in minsub units.

    Exact midpoint comparisons include subnormals and the overflow
    threshold. The FP32 seed only accelerates the search; it never
    decides the result.
    """
    max_word, inf_word = 0x7f7fffff, 0x7f800000
    estimate = (seed.resolve_neg().contiguous().view(torch.int32).to(torch.int64)
                & 0x7fffffff)
    estimate = estimate.clamp_max(inf_word)
    lo = (estimate - 4).clamp_min(0)
    hi = (estimate + 4).clamp_max(inf_word)

    def above(bits):
        return _std_above_midpoint(numerator, denominator, bits.clamp_max(max_word))

    bracketed = ((lo == 0) | above((lo - 1).clamp_min(0))) & (
        (hi == inf_word) | ~above(hi))
    if bool(bracketed.all()):
        steps = 4
    else:
        lo = torch.where(bracketed, lo, 0)
        hi = torch.where(bracketed, hi, inf_word)
        steps = 31
    for _ in range(steps):
        mid = (lo + hi) >> 1
        up = above(mid) & (lo < hi)
        hi = torch.where(up, hi, mid)
        lo = torch.where(up, mid + 1, lo)
    return (lo | (negative.to(torch.int64) << 31)).to(torch.int32).view(torch.float32)


@torch.no_grad()
def _round_fp32_std_jvp(sum_x, sum_d, squares, cross, count, seed):
    """Exact selected population-std directional derivative.

    With X,D in minsub units, V=n*sum(X^2)-sum(X)^2 and
    C=n*sum(X*D)-sum(X)*sum(D), the derivative in minsub units is
    C/(n*sqrt(V)). A constant primal row uses the zero subgradient.
    All sums come from the actual stored operands, not from centered
    or scaled float products. Squaring 2*C removes the irrational
    denominator for a single nearest-even FP32 rounding.
    """
    signed_x, n, variance = _population_integer_moments(sum_x, squares, count)
    magnitude_d, negative_d = _radix_magnitude(sum_d)
    d = ((magnitude_d[:, :12] >> 25)
         | ((magnitude_d[:, 1:13] & ((1 << 25) - 1)) << 5))
    cross_magnitude, cross_negative = _radix_magnitude(cross)
    nc = _unsigned_radix_product(n, cross_magnitude)
    xd = _unsigned_radix_product(signed_x.abs(), d)
    xd_negative = (signed_x < 0).any(-1) ^ negative_d
    covariance, negative = _radix_magnitude(
        torch.where(cross_negative[:, None], -nc, nc)
        - torch.where(xd_negative[:, None], -xd, xd))
    result = torch.zeros_like(seed)
    ix = (variance.any(-1) & covariance.any(-1)).nonzero(as_tuple=True)[0]
    if ix.numel() == 0:
        return result
    # For finite FP32 words and a legal int64 count, |C| has at most
    # 682 bits. The 24-limb bank includes the doubling and signed carry.
    twice = covariance[ix] * 2
    _carry_product_digits(twice)
    numerator = _unsigned_radix_product(twice, twice)
    denominator = _unsigned_radix_product(
        _unsigned_radix_product(n[ix], n[ix]), variance[ix])[:, :28]
    result[ix] = _round_signed_std_ratio(numerator, denominator, negative[ix], seed[ix])
    return result



@torch.no_grad()
def _round_fp32_joint_moment_vjp(signed_sum, n, variance, token,
                                 grad_mean, grad_std, seed):
    """Correctly round selected mean/population-std VJP lanes.

    A zero stored mean upstream also gives the independent std VJP;
    this uses the exact same midpoint comparison with G=0.

    Let delta=2**-149; X, G, H are stored token and upstreams in delta
    units, S=sum(X), V=n*sum(X**2)-S**2, C=n*X-S. The joint derivative
    in delta units is (G + H*C/sqrt(V))/n. At a constant row C=0, use
    V=1 to express the existing zero std subgradient without 0/0.

    To compare with a candidate midpoint T, compare the sign of
    (2*G - 2*n*T)*sqrt(V) + 2*H*C. Compare magnitudes by squaring only
    after recording the signs. This avoids both premature rounding of
    the two branches and loss of an arbitrarily small cancellation
    residual, even at a subnormal/overflow tie. The largest scratch
    (48 radix limbs) covers A**2*V: |A|<2**342 and V<2**680.
    No floating sqrt, division, signed overflow or FP64 arithmetic
    participates in the rounding decision. The native seed merely
    narrows a bracket; the full word search is a correctness fallback.
    """
    def words(value):
        bits = value.resolve_neg().contiguous().view(torch.int32).to(torch.int64)
        return bits & 0x7fffffff, bits < 0

    xword, xneg = words(token)
    gword, gneg = words(grad_mean)
    hword, hneg = words(grad_std)
    x = _fp32_word_integer(xword)
    nx = _unsigned_radix_product(n, x)[:, :12]
    c, cneg = _radix_magnitude(torch.where(xneg[:, None], -nx, nx) - signed_sum)
    h = _fp32_word_integer(hword, twice=True)
    b = _unsigned_radix_product(h, c)
    bsign = torch.where(b.any(-1), torch.where(hneg ^ cneg, -1, 1), 0)
    b_square = _unsigned_radix_product(b, b)
    b_square = torch.cat((b_square, b_square.new_zeros((b.shape[0], 4))), -1)
    constant = ~variance.any(-1)
    # Clone: each lane owns its comparison scratch; shared row moments
    # remain unchanged for other selected lanes.
    variance = variance.clone()
    variance[:, 0] = torch.where(constant, 1, variance[:, 0])

    g = _fp32_word_integer(gword, twice=True)
    g = torch.cat((g, g.new_zeros((g.shape[0], 2))), -1)
    g = torch.where(gneg[:, None], -g, g)

    def sign_of_surd(a, sign_b):
        a, aneg = _radix_magnitude(a)
        sign_a = torch.where(a.any(-1), torch.where(aneg, -1, 1), 0)
        a_square = _unsigned_radix_product(a, a)
        av = _unsigned_radix_product(a_square, variance)
        cmp = _compare_unsigned_radix(av, b_square)
        # Equal signs need no magnitude comparison. For opposite
        # signs the larger squared magnitude determines the sign.
        return torch.where(sign_a == sign_b, sign_a,
                           torch.where(sign_a == 0, sign_b,
                                       torch.where(sign_b == 0, sign_a, cmp * sign_a)))

    sign = sign_of_surd(g, bsign)
    if bool((sign == 0).all()):
        return torch.zeros_like(seed)
    negative = sign < 0
    g = torch.where(negative[:, None], -g, g)
    bsign = torch.where(negative, -bsign, bsign)
    max_word, inf_word = 0x7f7fffff, 0x7f800000

    def above(lower_bits):
        # The upper search endpoint is the infinity word. Evaluate its
        # unused midpoint at the last finite word instead of decoding Inf.
        middle = _fp32_word_integer(lower_bits.clamp_max(max_word), midpoint=True)
        threshold = _unsigned_radix_product(n, middle)[:, :12]
        cmp = sign_of_surd(g - threshold, bsign)
        return (cmp > 0) | ((cmp == 0) & ((lower_bits & 1) != 0))

    estimate, _ = words(seed)
    estimate = estimate.clamp_max(inf_word)
    estimate = torch.where(sign == 0, 0, estimate)
    lo = (estimate - 4).clamp_min(0)
    hi = (estimate + 4).clamp_max(inf_word)
    bracketed = ((lo == 0) | above((lo - 1).clamp_min(0))) & (
        (hi == inf_word) | ~above(hi))
    if bool(bracketed.all()):
        steps = 4
    else:
        lo = torch.where(bracketed, lo, 0)
        hi = torch.where(bracketed, hi, inf_word)
        steps = 31
    for _ in range(steps):
        mid = (lo + hi) >> 1
        up = above(mid) & (lo < hi)
        hi = torch.where(up, hi, mid)
        lo = torch.where(up, mid + 1, lo)
    return (lo | (negative.to(torch.int64) << 31)).to(torch.int32).view(torch.float32)


@torch.no_grad()
def _round_fp32_population_std(sum_digits, square_digits, count, seed):
    """Round selected finite stored-token population std to nearest-even.

    The signed sum has unit 2**-174, its low 25 bits are zero; the square
    sum has unit 2**-298. Recover both in units of the smallest FP32
    subnormal and its square, respectively. With the actual int64 valid
    count n, the exact variance is (n*Q-S*S)/n**2 * 2**-298.
    A finite FP32 token has at most 277 bits in these units, and a legal
    tensor axis at most 63 count bits; 24 limbs cover 4*(n*Q-S*S).
    Use 26 limbs for midpoint scratch to allow the highest scatter
    address even when the corresponding high pieces are zero.

    Search adjacent FP32 words around the native norm estimate first;
    the exact midpoint comparisons establish the bracket. Fall back to
    the full finite positive word range if the estimate is farther away.
    No approximation or upper-end clipping decides the returned word.
    """
    _, n, variance = _population_integer_moments(sum_digits, square_digits, count)
    numerator = variance * 4
    _carry_product_digits(numerator)
    numerator = torch.cat((numerator, numerator.new_zeros((count.numel(), 2))), -1)
    count_square = _unsigned_radix_product(n, n)

    max_word = 0x7f7fffff
    estimate = (seed.resolve_neg().contiguous().view(torch.int32).to(torch.int64)
                & 0x7fffffff).clamp_max(max_word)
    lo = (estimate - 4).clamp_min(0)
    hi = (estimate + 4).clamp_max(max_word)

    def above(bits):
        return _std_above_midpoint(numerator, count_square, bits)

    bracketed = ((lo == 0) | above((lo - 1).clamp_min(0))) & (
        (hi == max_word) | ~above(hi))
    # The usual exceptional estimate is within a few ulps. Limit the
    # cost to four binary decisions in that case; any unexpectedly
    # inaccurate estimate gets a proven full-range bracket instead.
    if bool(bracketed.all()):
        steps = 4
    else:
        lo = torch.where(bracketed, lo, 0)
        hi = torch.where(bracketed, hi, max_word)
        steps = 31
    for _ in range(steps):
        mid = (lo + hi) >> 1
        go_up = above(mid) & (lo < hi)
        hi = torch.where(go_up, hi, mid)
        lo = torch.where(go_up, mid + 1, lo)
    return lo.to(torch.int32).view(torch.float32)


@torch.no_grad()
def _round_fp32_radix_divide(digits, denominator, unit_exponent):
    """Round a signed radix numerator / positive normal stored FP32.

    The caller supplies enough signed high limbs and a numerator unit
    fine enough that the quotient rounding cut is above the lowest limb.
    Long division by the 24-bit significand is exact in int64; the
    remainder becomes sticky, never an intermediate floating quotient.
    """
    magnitude, negative = _radix_magnitude(digits)
    quotient, remainder, exponent = _divide_fp32_radix_magnitude(
        magnitude, denominator)
    return _round_fp32_radix_magnitude(
        quotient, negative, unit_exponent + 150 - exponent,
        extra_sticky=remainder != 0)


def _divide_fp32_radix_magnitude(magnitude, denominator):
    """Exact unsigned long division by a positive normal FP32 significand.

    Return canonical quotient limbs, the integer remainder, and the
    biased FP32 exponent separately. No floating-point quotient exists.
    """
    bits = denominator.contiguous().view(torch.int32).to(torch.int64)
    exponent = (bits >> 23) & 255
    divisor = (bits & ((1 << 23) - 1)) | (1 << 23)
    remainder = torch.zeros_like(divisor)
    quotient = torch.empty_like(magnitude)
    for i in range(magnitude.shape[-1] - 1, -1, -1):
        dividend = (remainder << 30) | magnitude[:, i]
        q = torch.div(dividend, divisor, rounding_mode="floor")
        remainder = dividend - q * divisor
        quotient[:, i] = q
    return quotient, remainder, exponent


def _round_fp32_radix_floor(digits, unit_exponent, fractional):
    """Round a signed integer floor plus a fractional part in [0, 1).

    ``fractional`` records whether that part is strictly positive.
    The rounding cut must be above the integer unit. For a negative
    nonintegral total, its magnitude floor is |floor| - 1, with a
    nonzero fractional complement. Retain the negative sign even if
    that magnitude floor is zero (negative rounded zero).
    """
    magnitude, negative = _radix_magnitude(digits)
    borrow = negative & fractional
    positions = torch.arange(magnitude.shape[-1], dtype=torch.int64,
                             device=magnitude.device)
    first = torch.where(magnitude != 0, positions, magnitude.shape[-1]
                        ).amin(-1, keepdim=True)
    magnitude = torch.where(
        borrow[:, None] & (positions < first), (1 << 30) - 1,
        magnitude - (borrow[:, None] & (positions == first)).to(torch.int64))
    return _round_fp32_radix_magnitude(
        magnitude, negative, unit_exponent, extra_sticky=fractional)


@torch.no_grad()
def _round_fp32_radix_divide_square(digits, denominator):
    """Round a signed 2**-298-unit sum divided by stored FP32 D squared.

    GC guarantees finite normal D >= EPS (1e-6) on selected rows.
    Unpack D = M*2**(E-150), so the quotient in units of 2**(2-2E)
    is the signed integer numerator divided by M**2. Divide magnitude
    limbs in base 2**15: M**2 is < 2**48, and remainder*2**15 plus a
    digit is strictly below 2**63. The final fractional remainder is
    sticky, not a second floating-point rounding. Since D >= EPS,
    the unit is strictly below 2**-150, including at the smallest D.
    Keep the original numerator sign even when the quotient rounds to
    signed zero. This routine does not change the native forward D.
    """
    magnitude, negative = _radix_magnitude(digits)
    bits = denominator.contiguous().view(torch.int32).to(torch.int64)
    exponent = (bits >> 23) & 255
    significand = (bits & ((1 << 23) - 1)) | (1 << 23)
    divisor = significand * significand
    remainder = torch.zeros_like(divisor)
    quotient = torch.empty_like(magnitude)
    for i in range(magnitude.shape[-1] - 1, -1, -1):
        limb = magnitude[:, i]
        high = (remainder << 15) | (limb >> 15)
        qh = torch.div(high, divisor, rounding_mode="floor")
        remainder = high - qh * divisor
        low = (remainder << 15) | (limb & ((1 << 15) - 1))
        ql = torch.div(low, divisor, rounding_mode="floor")
        remainder = low - ql * divisor
        quotient[:, i] = (qh << 15) | ql
    rounded = _round_fp32_radix(quotient, 2 - 2 * exponent,
                                extra_sticky=remainder != 0)
    return (rounded.view(torch.int32) |
            (negative.to(torch.int32) << 31)).view(torch.float32)


@torch.no_grad()
def _round_scaled_fp32_radix(digits, factor, unit_exponent):
    """Round a signed, unrounded radix sum times one stored finite FP32.

    ``digits`` is an owned scratch accumulator with enough high limbs for
    its signed sum; ``factor`` contains one finite scalar per row. Carry
    first so multiplying each limb by a 24-bit significand fits int64.
    Keep the factor's exponent as a per-row binary unit instead of shifting
    the entire integer bank. Two extra high limbs accommodate the product
    and its rounding digit. No residual is rounded to FP32 before scaling.
    The input scratch is normalized in place, never an operand/cache view.
    """
    _carry_product_digits(digits)
    bits = factor.contiguous().view(torch.int32).to(torch.int64)
    exponent = (bits >> 23) & 255
    significand = ((bits & ((1 << 23) - 1))
                   | ((exponent != 0).to(torch.int64) << 23))
    significand = torch.where(bits < 0, -significand, significand)
    product = torch.cat((digits * significand[:, None],
                         digits.new_zeros((digits.shape[0], 2))), dim=-1)
    return _round_fp32_radix(
        product, unit_exponent + exponent.clamp_min(1) - 150)


@torch.no_grad()
def _exact_weight_ema_blend(shadow: torch.Tensor, source: torch.Tensor,
                            decay: float) -> torch.Tensor:
    """One FP32 rounding of source + decay*(shadow-source).

    Exceptional Weight EMA paths only: finite, equal-shaped 1-D FP32
    rows, 0 < decay < 1. The validated Python float
    decay is binary64; keep its exact integer numerator and denominator
    instead of first converting the coefficient to FP32. Work is local
    to the caller's bounded chunk and stays on the shadow device.

    Each stored FP32 endpoint is signed M*2**(E-150), with 1<=E<=254.
    If decay=D/2**k, use integer units 2**(-149-k). The source term is
    M_source shifted by E_source-1+k; the two correction terms multiply
    M by D and shift by E-1. D has at most 53 bits, so two radix-2**30
    words suffice. Each word product fits signed int64; all scatter
    contributions and carries are bounded independently of tensor size.
    """
    numerator, denominator = decay.as_integer_ratio()
    k = denominator.bit_length() - 1
    radix_bits = 30
    mask = (1 << radix_bits) - 1
    # The convex result is finite. Bound both the signed value/carry
    # range and every scatter address, including a zero third digit.
    # The source shift is at most 253+k. A coefficient's second word
    # (shift 30) exists only when k >= 31, so this also bounds the
    # correction shifts. scatter_add_ checks index+2 even for d2=0;
    # rounding the value's bit capacity up alone can leave that index
    # outside the allocation at certain denominator residues.
    count = max((k + 277 + radix_bits - 1) // radix_bits + 1,
                (k + 253) // radix_bits + 3)
    digits = torch.zeros((shadow.numel(), count), dtype=torch.int64,
                         device=shadow.device)

    def unpack(x):
        bits = x.contiguous().view(torch.int32).to(torch.int64)
        exponent = (bits >> 23) & 255
        significand = ((bits & ((1 << 23) - 1))
                       | ((exponent != 0).to(torch.int64) << 23))
        sign = torch.where(bits < 0, -1, 1)
        return significand, exponent.clamp_min(1) - 1, sign

    def accumulate(product, shift, sign):
        index, offset = shift // radix_bits, shift % radix_bits
        lo = (product & mask) << offset
        hi = (product >> radix_bits) << offset
        d0 = lo & mask
        d1 = (lo >> radix_bits) | (hi & mask)
        d2 = hi >> radix_bits
        digits.scatter_add_(1, torch.stack((index, index + 1, index + 2), -1),
                            torch.stack((d0 * sign, d1 * sign, d2 * sign), -1))

    sm, se, ss = unpack(source)
    hm, he, hs = unpack(shadow)
    accumulate(sm, se + k, ss)
    # Use exact source + d*shadow - d*source, without rounding 1-d to 1.
    for i, word in enumerate((numerator & mask, numerator >> radix_bits)):
        if word:
            shift = i * radix_bits
            accumulate(hm * word, he + shift, hs)
            accumulate(sm * word, se + shift, -ss)
    return _round_fp32_radix(digits, -149 - k)
