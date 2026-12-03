"""Shared selected-value recovery across softmax and weighted contractions.

Used by GC/CGC, ObservationMemory and GeometryEMA. Keep the ordinary
probabilities and analytic AD graph; reconstruct only selected directional
values from the actual FP32 stored factors, in bounded integer workspaces.
No module parameters, caches or device FP64 arithmetic.
"""
from __future__ import annotations

import torch

from .components import fp32, fp32_weighted_sum, _stored_fp32_nonzero
from ._fp32_words import (
    _accumulate_fp32_products, _carry_product_digits, _radix_magnitude,
    _round_scaled_fp32_radix, _unsigned_radix_product, _fp32_word_integer,
    _round_fp32_radix,
)


class _WideSoftmaxDirectionValues(torch.autograd.Function):
    """Recover selected finite-source direct or squared-distance softmax JVPs.

    For stored coordinates r, directions dr and learned bias direction b,
    the exact score direction is g = b - 2*sum(r*dr). Never materialize
    g as a float. The pairwise softmax derivative is
        p_i * (sum_j(p_j)*g_i - sum_j(p_j*g_j)).
    The score bank uses units 2**-298, probability units 2**-149,
    and their products 2**-447. Round only the final scaled residual.
    """

    @staticmethod
    def _lane_score(p, bias_direction, relative, direction, ix, start, stop):
        at = ix + (slice(start, stop),)
        b = bias_direction[at].reshape(-1, 1)
        q = p[at].reshape(-1)
        # Twice three finite coordinate products and one finite bias fit within
        # 19 signed radix-2**30 limbs: < 2**259 in units of 2**-298.
        # Direct softmax contractions use the same bank with a logit direction
        # and no geometry, without allocating fictitious coordinates.
        score = torch.zeros((q.numel(), 19), dtype=torch.int64, device=p.device)
        if relative is not None:
            # Geometry belongs to B,Q,K and is shared, not repeated over G.
            geom_at = (ix[0], ix[2], slice(start, stop), slice(None))
            r = relative[geom_at].reshape(-1, 3)
            dr = direction[geom_at].reshape(-1, 3)
            _accumulate_fp32_products(score, -r, dr)
            score.mul_(2)
        _accumulate_fp32_products(score, b, torch.ones_like(b))
        magnitude, negative = _radix_magnitude(score)
        return q, magnitude, negative

    @staticmethod
    def _row_moments(p, bias_direction, relative, direction, ix, count, key_chunk):
        width = p.shape[-1]
        mass = torch.zeros((count, 8), dtype=torch.int64, device=p.device)
        dot = torch.zeros((count, 27), dtype=torch.int64, device=p.device)
        for k in range(0, width, key_chunk):
            stop = min(k + key_chunk, width)
            q, score, negative = _WideSoftmaxDirectionValues._lane_score(
                p, bias_direction, relative, direction, ix, k, stop)
            # Probability <= 1: six limbs in units 2**-149.
            prob = _fp32_word_integer(
                q.contiguous().view(torch.int32).to(torch.int64) & 0x7fffffff
            )[:, :6]
            mass[:, :6].add_(prob.reshape(count, stop-k, 6).sum(1))
            _carry_product_digits(mass)
            weighted = _unsigned_radix_product(prob, score)
            signed = torch.where(negative[:, None], -weighted, weighted)
            dot[:, :weighted.shape[-1]].add_(
                signed.reshape(count, stop-k, -1).sum(1))
            _carry_product_digits(dot)
        return mass, dot

    @staticmethod
    def _lane_residual(p, bias_direction, relative, direction, ix, k, stop, mass, dot):
        size = stop-k
        q, score, negative = _WideSoftmaxDirectionValues._lane_score(
            p, bias_direction, relative, direction, ix, k, stop)
        lane_mass = mass[:, None, :].expand(-1, size, -1).reshape(-1, 8)
        product = _unsigned_radix_product(lane_mass, score)
        residual = torch.where(negative[:, None], -product, product)
        residual.sub_(dot[:, None, :].expand(-1, size, -1).reshape(-1, 27))
        return q, residual

    @staticmethod
    def forward(ctx, ordinary, p, bias_direction, relative, direction, rows):
        result = ordinary.clone()
        width = p.shape[-1]
        row_chunk = max(1, min(256, 2048 // width))
        for start in range(0, rows.numel(), row_chunk):
            ids = rows[start:start + row_chunk]
            ix = torch.unravel_index(ids, p.shape[:-1])
            count = ids.numel()
            key_chunk = max(1, 2048 // count)
            mass, dot = _WideSoftmaxDirectionValues._row_moments(
                p, bias_direction, relative, direction, ix, count, key_chunk)
            for k in range(0, width, key_chunk):
                stop = min(k + key_chunk, width)
                q, residual = _WideSoftmaxDirectionValues._lane_residual(
                    p, bias_direction, relative, direction, ix, k, stop, mass, dot)
                result[ix + (slice(k, stop),)] = _round_scaled_fp32_radix(
                    residual, q, -447).reshape(count, stop-k)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        # Preserve the ordinary analytic tangent graph, as for the
        # existing selected-value repairs. Extreme mixed derivatives
        # of a nonfinite intermediate are not repaired here.
        return grad_output, None, None, None, None, None

    @staticmethod
    def jvp(ctx, dordinary, _dp, _db, _dr, _ddr, _rows):
        return dordinary


class _WideSoftmaxMessageDirectionValues(torch.autograd.Function):
    """Contract a range-risk softmax direction with its actual messages.

    The score and row moments are those of the geometry softmax, or of
    a direct learned logit direction when no geometry is supplied. For each
    output channel, sum p_i*(mass*g_i-dot)*m_i + p_i*dm_i, where g_i is
    the unrounded score direction. The first term's integer unit is
    2**-745; align the direct message term (2**-298) before rounding.
    A nonfinite *source* is not an exact-recovery operand.
    """

    @staticmethod
    def forward(ctx, ordinary, p, bias_direction, relative, direction,
                messages, dmessages, selected):
        result = ordinary.clone()
        width, channels = messages.shape[-2:]
        # One row-moment bank per selected probability row, not per channel.
        # Bound each key/channel product scratch independently.
        rows = selected.any(-1).reshape(-1).nonzero(as_tuple=True)[0]
        row_chunk = max(1, min(64, 2048 // width))
        for start in range(0, rows.numel(), row_chunk):
            ids = rows[start:start + row_chunk]
            ix = torch.unravel_index(ids, p.shape[:-1])
            count = ids.numel()
            mass, dot = _WideSoftmaxDirectionValues._row_moments(
                p, bias_direction, relative, direction, ix, count,
                max(1, 2048 // count))
            for c in range(0, channels, 16):
                end = min(c+16, channels)
                size = end-c
                out_at = ix + (slice(c, end),)
                live = selected[out_at]
                if not live.any():
                    continue
                # A 44-limb signed bank covers the products, a signed
                # int64-sized key axis, and the final rounding guard.
                total = torch.zeros((count*size, 44), device=p.device, dtype=torch.int64)
                direct = (torch.zeros((count*size, 21), device=p.device, dtype=torch.int64)
                          if dmessages is not None else None)
                key_chunk = max(1, 2048 // (count*size))
                for k in range(0, width, key_chunk):
                    stop = min(k+key_chunk, width)
                    nk = stop-k
                    q, residual = _WideSoftmaxDirectionValues._lane_residual(
                        p, bias_direction, relative, direction, ix, k, stop, mass, dot)
                    magnitude, negative = _radix_magnitude(residual)
                    prob = _fp32_word_integer(
                        q.contiguous().view(torch.int32).to(torch.int64) & 0x7fffffff
                    )[:, :6]
                    weighted = _unsigned_radix_product(prob, magnitude)
                    at = ix + (slice(k, stop), slice(c, end))
                    # Invalid channels retain the original result. Zero
                    # their scratch factors before decoding FP32 storage.
                    m = messages[at].masked_fill(~live[:, None, :], 0.)
                    bits = m.contiguous().view(torch.int32).to(torch.int64).reshape(-1)
                    word = _fp32_word_integer(bits & 0x7fffffff)
                    factors = weighted[:, None, :].expand(-1, size, -1).reshape(-1, 33)
                    term = _unsigned_radix_product(word, factors)
                    sign = (negative[:, None] ^ (bits.reshape(-1, size) < 0)).reshape(-1)
                    term = torch.where(sign[:, None], -term, term)
                    total[:, :43].add_(
                        term.reshape(count, nk, size, 43).sum(1).reshape(-1, 43))
                    _carry_product_digits(total)
                    if direct is not None:
                        dm = dmessages[at].masked_fill(~live[:, None, :], 0.)
                        qrows = q.reshape(count, 1, nk).expand(-1, size, -1)
                        _accumulate_fp32_products(
                            direct, qrows.reshape(-1, nk),
                            dm.transpose(1, 2).reshape(-1, nk))
                        _carry_product_digits(direct)
                if direct is not None:
                    # 447 = 14*30+27. Canonical low limbs shifted by 27
                    # still fit int64; keep the signed top limb.
                    total[:, 14:35].add_(direct << 27)
                    _carry_product_digits(total)
                rounded = _round_fp32_radix(total, -745).reshape(count, size)
                result[out_at] = torch.where(live, rounded, result[out_at])
        return result

    @staticmethod
    def backward(ctx, grad_output):
        # Keep the original analytic tangent graph (ordinary mixed AD);
        # this is a selected-value repair, not a new reverse-only graph.
        return grad_output, None, None, None, None, None, None, None

    @staticmethod
    def jvp(ctx, dordinary, _dp, _db, _dr, _ddr, _dm, _ddm, _selected):
        return dordinary


# A conservative output-scale selector, not a full-domain rounding bound.
_SOFTMAX_MESSAGE_DIRECTION_RISK = 2.0 ** -18


def _softmax_message_direction_risk(p, dp, messages, dmessages, ordinary,
                                       supported):
    """Per-channel risk of losing a normal weight JVP's low word.

    Contraction can expose the rounded-off tail by cancellation, by
    rounding a tiny final product, or by crossing the overflow midpoint.
    The relative cancellation threshold alone can underflow, and a
    result near FP32 max need not be small relative to its factors.
    Use stored magnitude words for the absolute range guards, including
    subnormal messages on FTZ devices. These guards are candidates,
    not a full-domain error bound.
    """
    dp_peak = dp.abs().masked_fill(~supported, 0.).amax(-1, keepdim=True)
    # FP32 nonnegative magnitude words have the same ordering as
    # their finite values. This also avoids losing subnormal activity
    # in a floating-point max/min reduction.
    m_peak_word = (messages.resolve_neg().view(torch.int32)
                   & 0x7fffffff).amax(-2)
    m_peak = m_peak_word.view(torch.float32)
    peak = dp_peak * m_peak
    if dmessages is not None:
        p_peak = p.abs().amax(-1, keepdim=True)
        dm_peak = torch.maximum(dmessages.amax(-2), -dmessages.amin(-2))
        peak = torch.maximum(peak, p_peak * dm_peak)
    magnitude_word = ordinary.resolve_neg().view(torch.int32) & 0x7fffffff
    # Include the normal/subnormal transition (the first normal binade)
    # and a relative guard of 64 ULPs below the maximum finite word.
    # The latter uses the same approximate scale as 2**-18 at FP32 max.
    # Nonfinite ordinary results remain candidates as before.
    edge = ((magnitude_word < 0x01000000)
            | (magnitude_word >= 0x7f7fffbf))
    return ((m_peak_word != 0)
            & (edge | (ordinary.abs() <= peak * _SOFTMAX_MESSAGE_DIRECTION_RISK)))


def softmax_weighted_sum(logits, weights, messages, *, valid=None):
    """Contract a direct softmax with messages before rounding its JVP.

    Inputs are logits [..., K], the actual corresponding stored FP32
    probabilities [..., K], and FP32 messages [..., K, C]. The caller
    supplies any validity mask used for those probabilities and zeroes
    rejected messages/directions under its existing masking contract.
    The same probabilities may be reused for multiple contractions.

    Keep the original weighted primal, VJP and ordinary analytic tangent.
    Only selected finite-source output channels re-read the stored logit
    direction and joint message direction before the final contraction.
    This is risk-selected recovery, not full-domain exact softmax or AD.
    """
    result = fp32_weighted_sum(weights, messages)
    ad = torch.autograd.forward_ad
    p, dp = ad.unpack_dual(weights)
    if dp is None:
        return result
    primal, ordinary = ad.unpack_dual(result)
    if ordinary is None:
        return result
    with fp32(weights):
        # The existing softmax consumes FP32 logits, including in BF16
        # autocast; use precisely the same stored direction here.
        g, dg = ad.unpack_dual(logits.float())
        if dg is None:
            return result
        m, dm = ad.unpack_dual(messages)
        with torch.no_grad():
            if valid is not None:
                # Invalid logits/directions do not participate in the
                # masked softmax. Do not turn an ignored NaN into a
                # nonfinite integer operand, or revive an empty row.
                g = g.masked_fill(~valid, 0.)
                dg = dg.masked_fill(~valid, 0.)
            supported = _stored_fp32_nonzero(p)
            active = ((supported.sum(-1) > 1)
                      & (supported & _stored_fp32_nonzero(dg)).any(-1))
            eligible = (active & torch.isfinite(p).all(-1)
                        & torch.isfinite(g).all(-1)
                        & torch.isfinite(dg).all(-1))
            if not eligible.any():
                return result
            tiny = (((dp.detach().resolve_neg().view(torch.int32) & 0x7fffffff)
                     < 0x00800000) & supported).any(-1)
            wide = (~torch.isfinite(dp)).any(-1)
            risky = eligible & (tiny | wide)
            normal = eligible & ~risky
            selected = risky[..., None].expand_as(ordinary).clone()
            if normal.any():
                selected |= normal[..., None] & _softmax_message_direction_risk(
                    p, dp, m, dm, ordinary, supported)
            selected &= torch.isfinite(m).all(-2)
            if dm is not None:
                selected &= torch.isfinite(dm).all(-2)
        if not selected.any():
            return result
        repaired = _WideSoftmaxMessageDirectionValues.apply(
            ordinary, p.detach(), dg.detach().resolve_neg(), None, None,
            m.detach().resolve_neg(), None if dm is None else dm.detach().resolve_neg(),
            selected)
        return ad.make_dual(primal, repaired)
