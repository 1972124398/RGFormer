"""Shared selected-value recovery across softmax and weighted contractions.

Used by GC/CGC, ObservationMemory and GeometryEMA. Keep the ordinary
probabilities and analytic AD graph; reconstruct only selected directional
and joint primal values from actual FP32 stored factors, in bounded integer workspaces.
No module parameters, caches or device FP64 arithmetic.
"""
from __future__ import annotations

import torch

from .components import (fp32, fp32_weighted_sum, _stored_fp32_nonzero,
                         _product_row_digits, _SelectedGradientValues,
                         _WEIGHTED_REPAIR_ITEMS, _weighted_sum_weight_vjp,
                         _softmax_jacobian_action, _gate_slope_product_digits)
from ._fp32_words import (
    _accumulate_fp32_products, _carry_product_digits, _radix_magnitude,
    _round_scaled_fp32_radix, _unsigned_radix_product, _fp32_word_integer,
    _round_fp32_radix,
    _divide_fp32_radix_magnitude, _round_fp32_radix_floor,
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
    def _channel_bank(p, bias_direction, relative, direction, messages, dmessages,
                      ix, count, mass, dot, c, end, live):
        width = p.shape[-1]
        size = end-c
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
        return total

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
                total = _WideSoftmaxMessageDirectionValues._channel_bank(
                    p, bias_direction, relative, direction, messages, dmessages,
                    ix, count, mass, dot, c, end, live)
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


class _JointSoftmaxContractionDirectionValues(torch.autograd.Function):
    """One rounding for the sum of two direct softmax contractions.

    Each probability row has its own mass and logit moment. Accumulate
    both unrounded message banks in the same 2**-745 integer unit;
    neither a rounded finite partial nor a partial Inf is an operand.
    """

    @staticmethod
    def forward(ctx, ordinary, pa, ga, ma, dma, pb, gb, mb, dmb, selected):
        result = ordinary.clone()
        channels = ordinary.shape[-1]
        width = max(pa.shape[-1], pb.shape[-1])
        rows = selected.any(-1).reshape(-1).nonzero(as_tuple=True)[0]
        row_chunk = max(1, min(64, 2048 // width))
        for start in range(0, rows.numel(), row_chunk):
            ids = rows[start:start + row_chunk]
            ix = torch.unravel_index(ids, pa.shape[:-1])
            count = ids.numel()
            banks = ((pa, ga, ma, dma), (pb, gb, mb, dmb))
            moments = tuple(_WideSoftmaxDirectionValues._row_moments(
                p, g, None, None, ix, count, max(1, 2048 // count))
                for p, g, _, _ in banks)
            for c in range(0, channels, 16):
                end = min(c + 16, channels)
                at = ix + (slice(c, end),)
                live = selected[at]
                if not live.any():
                    continue
                total = None
                for (p, g, m, dm), (mass, dot) in zip(banks, moments):
                    part = _WideSoftmaxMessageDirectionValues._channel_bank(
                        p, g, None, None, m, dm, ix, count, mass, dot,
                        c, end, live)
                    if total is None:
                        total = part
                    else:
                        # The existing 44-limb bank has ample guard bits
                        # for two direct (no squared-distance) contractions.
                        total.add_(part)
                        _carry_product_digits(total)
                rounded = _round_fp32_radix(total, -745).reshape(count, end-c)
                result[at] = torch.where(live, rounded, result[at])
        return result

    @staticmethod
    def backward(ctx, grad_output):
        return (grad_output,) + (None,) * 9

    @staticmethod
    def jvp(ctx, dordinary, *_):
        return dordinary


def _direct_contraction_factors(logits, weights, messages):
    """Stored factors and per-output eligibility for a direct contraction.

    Missing directions contribute exact zero. A direct message direction
    also matters on a single-probability row; only competition requires
    multiple supported keys. Never decode a genuinely nonfinite source.
    """
    ad = torch.autograd.forward_ad
    p, _ = ad.unpack_dual(weights)
    g, dg = ad.unpack_dual(logits.float())
    m, dm = ad.unpack_dual(messages)
    if dg is None:
        dg = torch.zeros_like(g)
    supported = _stored_fp32_nonzero(p)
    competitive = ((supported.sum(-1) > 1)
                   & (supported & _stored_fp32_nonzero(dg)).any(-1))
    active = competitive[..., None] & (
        supported[..., None] & _stored_fp32_nonzero(m)).any(-2)
    finite = (torch.isfinite(p).all(-1) & torch.isfinite(g).all(-1)
              & torch.isfinite(dg).all(-1))[..., None]
    finite = finite & torch.isfinite(m).all(-2)
    if dm is not None:
        active |= (supported[..., None] & _stored_fp32_nonzero(dm)).any(-2)
        finite &= torch.isfinite(dm).all(-2)
    factors = (p.detach().resolve_neg(), dg.detach().resolve_neg(),
               m.detach().resolve_neg(),
               None if dm is None else dm.detach().resolve_neg())
    return factors, active & finite


def _joint_contraction_primal(ordinary, first, second, pa, ma, pb, mb, valid):
    """Round selected sums of two stored probability/message dots once.

    The two key axes can have different lengths. Gather from their original
    layouts and accumulate signed products in the same 2**-298 unit, never
    concatenate full banks or add independently rounded dot values. The
    original expression supplies the derivative; neither the selection
    nor the integer arithmetic belongs to the analytic graph.
    """
    if ordinary.numel() == 0 or pa.shape[-1] == 0 or pb.shape[-1] == 0:
        return ordinary
    with torch.no_grad():
        peak = torch.maximum(first.detach().abs(), second.detach().abs())
        total = ordinary.detach().resolve_neg()
        word = total.view(torch.int32) & 0x7fffffff
        candidates = ((word < 0x01000000) | (word >= 0x7f7fffbf)
                      | ~torch.isfinite(peak)
                      | (total.abs() <= peak * _SOFTMAX_MESSAGE_DIRECTION_RISK))
        if valid is not None:
            candidates &= valid
        if not candidates.any():
            return ordinary
        # In particular, two stored zero partials can hide two half-minsub
        # products. Only skip lanes without a nonzero stored factor pair.
        # Compute this activity over the key axis, without multiplying.
        def active(p, m):
            return (_stored_fp32_nonzero(p.detach().resolve_neg())[..., None]
                    & _stored_fp32_nonzero(m.detach().resolve_neg())).any(-2)

        candidates &= active(pa, ma) & active(pb, mb)
        ids = candidates.reshape(-1).nonzero(as_tuple=True)[0]
        if not ids.numel():
            return ordinary
        del peak, word, candidates
        # Last axis is the dot axis, all leading axes are output lanes.
        # expand is a view, including shared probabilities across tokens.
        banks = []
        for p, m in ((pa, ma), (pb, mb)):
            width = p.shape[-1]
            factors = (p.detach().resolve_neg().unsqueeze(-2),
                       m.detach().resolve_neg().transpose(-2, -1))
            banks.append((tuple(v.expand(*ordinary.shape, width)
                                for v in factors), width))
        width = max(pa.shape[-1], pb.shape[-1])
        row_chunk = min(1024, max(1, _WEIGHTED_REPAIR_ITEMS // width))
        values = ordinary.new_empty(ids.numel())
        for start in range(0, ids.numel(), row_chunk):
            chosen = ids[start:start + row_chunk]
            ix = torch.unravel_index(chosen, ordinary.shape)
            left, fa = _product_row_digits(banks[0][0], ix,
                                           banks[0][1], ordinary.device)
            right, fb = _product_row_digits(banks[1][0], ix,
                                            banks[1][1], ordinary.device)
            left.add_(right)
            rounded = _round_fp32_radix(left, -298)
            # Genuine NaN/Inf factors retain the original result. The
            # shared accumulator substitutes safe zero scratch for them.
            values[start:start + chosen.numel()] = torch.where(
                fa & fb, rounded, total[ix])
    return _SelectedGradientValues.apply(ordinary, ids, values)


def joint_softmax_contraction_sum(logits_a, weights_a, messages_a,
                                  logits_b, weights_b, messages_b, *,
                                  valid=None):
    """Sum two direct contractions with joint primal and directional recovery.

    Both have matching leading/output axes; their probability/key axes
    are independent. ``valid`` optionally masks output channels for
    recovery only (callers retain their original mask contract).
    Ordinary lanes and the analytic derivative graph are unchanged.
    """
    first = softmax_weighted_sum(logits_a, weights_a, messages_a)
    second = softmax_weighted_sum(logits_b, weights_b, messages_b)
    result = first + second
    ad = torch.autograd.forward_ad
    first_value, da = ad.unpack_dual(first)
    second_value, db = ad.unpack_dual(second)
    primal, ordinary = ad.unpack_dual(result)
    with fp32(weights_a):
        primal = _joint_contraction_primal(
            primal, first_value, second_value,
            ad.unpack_dual(weights_a).primal, ad.unpack_dual(messages_a).primal,
            ad.unpack_dual(weights_b).primal, ad.unpack_dual(messages_b).primal,
            valid)
        result = ad.make_dual(primal, ordinary) if ordinary is not None else primal
        if da is None or db is None:
            return result
        with torch.no_grad():
            # Joint cancellation/range guards use the actual independently
            # rounded directions; both may be zero or nonfinite. The
            # stored-source checks below distinguish these from absent
            # contributions and genuine nonfinite inputs.
            peak = torch.maximum(da.abs(), db.abs())
            word = ordinary.resolve_neg().view(torch.int32) & 0x7fffffff
            selected = ((word < 0x01000000) | (word >= 0x7f7fffbf)
                        | ~torch.isfinite(da) | ~torch.isfinite(db)
                        | (ordinary.abs() <= peak * _SOFTMAX_MESSAGE_DIRECTION_RISK))
            if valid is not None:
                selected &= valid
            if not selected.any():
                return result
            a, live_a = _direct_contraction_factors(logits_a, weights_a, messages_a)
            b, live_b = _direct_contraction_factors(logits_b, weights_b, messages_b)
            selected &= live_a & live_b
        if not selected.any():
            return result
        repaired = _JointSoftmaxContractionDirectionValues.apply(
            ordinary, *a, *b, selected)
        return ad.make_dual(primal, repaired)


def _cross_pool_common_rows(p, messages, g, ix):
    """Prove a zero weighted mean/logit term using only stored FP32 words.

    With at most one supported key, or identical messages on all
    supported keys at every token with nonzero upstream, the exact
    p_i * (P*D_i-W) vanishes for every key. No assumption that P=1
    is needed. Zero-probability keys and signed-zero upstream tokens
    cannot affect that identity; subnormal words remain supported.

    Inspect bounded key/token tiles of the selected finite-source rows.
    Once a row differs, stop inspecting it and let the exact streamed
    contraction handle it. This is a sufficient structural proof only,
    not a tolerance or a test of the rounded dot products.
    """
    width, tokens = messages.shape[-2:]
    support = _stored_fp32_nonzero(p[ix])
    count = support.shape[0]
    common = torch.ones(count, dtype=torch.bool, device=p.device)
    live = (support.sum(-1) > 1).nonzero(as_tuple=True)[0]
    if not live.numel():
        return common
    anchor = support.to(torch.int32).argmax(-1)
    key_chunk = max(1, 1024 // count)
    # At most 1024 key lanes x 64 tokens per comparison tile.
    for t in range(0, tokens, 64):
        end = min(t + 64, tokens)
        active = _stored_fp32_nonzero(g[ix + (slice(t, end),)])
        if not active[live].any():
            continue
        for k in range(0, width, key_chunk):
            stop = min(k + key_chunk, width)
            at = tuple(v[live] for v in ix)
            ref = messages[at + (anchor[live], slice(t, end))]
            ref = ref.contiguous().view(torch.int32).unsqueeze(-2)
            words = messages[at + (slice(k, stop), slice(t, end))]
            words = words.contiguous().view(torch.int32)
            same = (words == ref) | (((words | ref) & 0x7fffffff) == 0)
            different = ((~same) & support[live, k:stop, None]
                         & active[live, None, :]).any(dim=(-2, -1))
            common[live[different]] = False
            live = live[~different]
            if not live.numel():
                return common
    return common


def _cross_pool_residual_blocks(p, messages, g, rows):
    """Stream unrounded private channel-softmax residuals.

    For each key i, D_i = sum_t g_t*m_it. Keep D_i in signed 2**-298
    units, form P=sum(p), W=sum(p_i*D_i) in integer units, and round
    p_i*(P*D_i-W) only once. A 21-limb D and 8-limb P leave room for
    signed int64-sized axes; the 29-limb moment/residual uses 2**-447.

    EC-262/269: compute D, the weighted moment, and the residual only
    on stored nonzero probability support (both signed zeros are absent;
    subnormals are live). Sparse blocks retain sorted original flat key
    indices, never a padded wide-integer bank. Reuse one bounded canonical
    D bank for a single-block row; wider rows retain two streamed passes.
    A dense block uses support=None; a sparse block returns its original
    flat support indices. Both consumers apply the original probability
    before rounding, so absent keys have exactly zero weighted residual.

    EC-264: split structurally zero-competition rows before building
    the dot/moment banks. A None residual denotes an exactly zero
    *weighted* mean/logit term on that block, including unsupported
    keys whose unweighted residual need not be zero. Both consumers
    can bypass integer residual rounding without altering their
    independent direct/fusion terms.
    """
    width, tokens = messages.shape[-2:]
    g_bank = g.unsqueeze(-2).expand_as(messages)
    row_chunk = min(64, max(1, 1024 // width))
    for start in range(0, rows.numel(), row_chunk):
        ids = rows[start:start + row_chunk]
        ix = torch.unravel_index(ids, p.shape[:-1])
        common = _cross_pool_common_rows(p, messages, g, ix)
        zero_ids = ids[common]
        if zero_ids.numel():
            zero_ix = torch.unravel_index(zero_ids, p.shape[:-1])
            zero_chunk = max(1, 1024 // zero_ids.numel())
            for k in range(0, width, zero_chunk):
                stop = min(k + zero_chunk, width)
                q = p[zero_ix + (slice(k, stop),)].reshape(-1)
                yield zero_ix, k, stop, q, None, None
        ids = ids[~common]
        if not ids.numel():
            continue
        ix = torch.unravel_index(ids, p.shape[:-1])
        count = ids.numel()
        key_chunk = max(1, 1024 // count)
        mass = torch.zeros((count, 8), dtype=torch.int64, device=p.device)
        moment = torch.zeros((count, 29), dtype=torch.int64, device=p.device)

        def block(k, stop):
            n = stop-k
            at = tuple(v[:, None].expand(count, n).reshape(-1) for v in ix)
            at += (torch.arange(k, stop, device=p.device)[None, :]
                   .expand(count, n).reshape(-1),)
            q = p[at]
            words = q.contiguous().view(torch.int32) & 0x7fffffff
            support = words.nonzero(as_tuple=True)[0]
            if not support.numel():
                return q, support, None, None, None
            if support.numel() == q.numel():
                support = None
            else:
                at = tuple(v[support] for v in at)
                words = words[support]
            prob = _fp32_word_integer(words.to(torch.int64))[:, :6]
            dot, _ = _product_row_digits(
                (g_bank, messages), at, tokens, p.device)
            magnitude, negative = _radix_magnitude(dot)
            return q, support, prob, magnitude, negative

        # Cache only the original compact (or dense) D bank when all
        # keys fit in one block. Empty support blocks allocate no limbs.
        cached = None
        for k in range(0, width, key_chunk):
            stop = min(k + key_chunk, width)
            q, support, prob, magnitude, negative = block(k, stop)
            if stop == width and k == 0:
                cached = (q, support, prob, magnitude, negative)
            if prob is None:
                continue
            weighted = _unsigned_radix_product(prob, magnitude)
            signed = torch.where(negative[:, None], -weighted, weighted)
            n = stop-k
            if support is None:
                mass[:, :6].add_(prob.reshape(count, n, 6).sum(1))
                moment[:, :weighted.shape[-1]].add_(
                    signed.reshape(count, n, -1).sum(1))
            else:
                # Original row identity, not the compact support slot.
                # Each block has <=1024 key lanes; exact signed integer
                # additions are bounded before carry and order independent.
                row = support // n
                mass[:, :6].scatter_add_(0, row[:, None].expand_as(prob), prob)
                moment[:, :weighted.shape[-1]].scatter_add_(
                    0, row[:, None].expand_as(signed), signed)
            _carry_product_digits(mass)
            _carry_product_digits(moment)

        for k in range(0, width, key_chunk):
            stop = min(k + key_chunk, width)
            n = stop-k
            q, support, _, magnitude, negative = (
                cached if cached is not None else block(k, stop))
            if magnitude is None:
                # All probabilities in this block are stored zeros.
                # Independent direct/fusion terms still need the keys.
                yield ix, k, stop, q, support, None
                continue
            if support is None:
                expanded_mass = mass[:, None, :].expand(count, n, 8).reshape(-1, 8)
                expanded_moment = moment[:, None, :].expand(count, n, 29).reshape(-1, 29)
            else:
                row = support // n
                expanded_mass = mass[row]
                expanded_moment = moment[row]
            residual = _unsigned_radix_product(expanded_mass, magnitude)
            residual = torch.where(negative[:, None], -residual, residual)
            residual.sub_(expanded_moment)
            yield ix, k, stop, q, support, residual


@torch.no_grad()
def _cross_pool_logit_values(p, messages, g, rows, ordinary):
    """EC-245: round the selected private logit VJP in logit units."""
    result = ordinary.clone()
    for ix, k, stop, q, support, residual in _cross_pool_residual_blocks(p, messages, g, rows):
        at = ix + (slice(k, stop),)
        if residual is None:
            # Exact real zero has the same positive-zero representation
            # as the integer bank's final rounding.
            result[at] = 0.
        else:
            if support is None:
                values = _round_scaled_fp32_radix(residual, q, -447)
            else:
                # Unsupported logits are exact +0, not rounded residuals
                # and not a reason to skip independent feature gradients.
                values = torch.zeros_like(q)
                values[support] = _round_scaled_fp32_radix(
                    residual, q[support], -447)
            result[at] = values.reshape(q.numel() // (stop-k), stop-k)
    return result


def _cross_pool_logit_vjp(p, messages, g, valid):
    """Keep ordinary Softmax VJP; repair finite risk rows from source dots."""
    dw = _weighted_sum_weight_vjp(g.unsqueeze(-2), messages)
    ordinary = _softmax_jacobian_action(p, dw, -1)
    if not ordinary.numel() or not messages.shape[-1]:
        return ordinary
    with torch.no_grad():
        pp, mm, gg = (torch.autograd.forward_ad.unpack_dual(v).primal
                      .detach().resolve_neg() for v in (p, messages, g))
        d = torch.autograd.forward_ad.unpack_dual(dw).primal.detach().resolve_neg()
        o = torch.autograd.forward_ad.unpack_dual(ordinary).primal.detach().resolve_neg()
        supported = _stored_fp32_nonzero(pp)
        # A rounded zero dot can still be nonzero, or two rounded dots
        # can hide a real difference. Activity is measured before either
        # product or dot rounds. Include one-supported-key range rows:
        # the Jacobian there is exactly zero, even if a dot overflowed.
        pairs = (_stored_fp32_nonzero(gg)[..., None, :]
                 & _stored_fp32_nonzero(mm)).any(-1)
        active = pairs & supported
        dword = d.view(torch.int32) & 0x7fffffff
        oword = o.view(torch.int32) & 0x7fffffff
        peak = d.abs().masked_fill(~supported, 0.).amax(-1, keepdim=True)
        bad = ~torch.isfinite(d).all(-1) | ~torch.isfinite(o).all(-1)
        risk = ((active & ((dword < 0x01000000) | (dword >= 0x7f7fffbf))).any(-1)
                | (supported & ((oword < 0x01000000) | (oword >= 0x7f7fffbf)
                   | (o.abs() <= (pp * peak) * _SOFTMAX_MESSAGE_DIRECTION_RISK))).any(-1))
        finite = (torch.isfinite(pp).all(-1) & torch.isfinite(gg).all(-1)
                  & torch.isfinite(mm).all(dim=(-2, -1)))
        # A finite one-hot row with finite dots has no competition.
        # But overflow at an unsupported key can poison its native VJP;
        # allow repair in that case even if every supported dot is zero.
        eligible = finite & supported.any(-1) & (
            (bad & pairs.any(-1))
            | ((supported.sum(-1) > 1) & active.any(-1) & risk))
        if valid is not None:
            # valid is a repair guard, not a different mathematical mask.
            eligible &= ~(~valid & _stored_fp32_nonzero(gg)).any(-1)
        rows = eligible.reshape(-1).nonzero(as_tuple=True)[0]
        if not rows.numel():
            return ordinary
        repaired = _cross_pool_logit_values(pp, mm, gg, rows, o)
    # The ordinary expression still supplies higher derivatives. Integer
    # recovery is numerical metadata, not a separate differentiable model.
    return _CrossPoolLogitValues.apply(ordinary, repaired)


class _CrossPoolLogitValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ordinary, repaired):
        return repaired

    @staticmethod
    def backward(ctx, g):
        return g, None

    @staticmethod
    def jvp(ctx, dg, _):
        return dg


class _GeometryCrossPoolVJP(torch.autograd.Function):
    """Reverse only the two private, actual Geometry EMA channel softmaxes.

    The saved probabilities are the original graph inputs (not recomputed
    probabilities); using them in backward preserves the ordinary analytic
    higher-order connection. The logits are the sole producer of these
    private probabilities. They must not be independent weight inputs.
    """

    @staticmethod
    def forward(ctx, primal, ga, pa, ma, gb, pb, mb, valid):
        ctx.save_for_backward(pa, ma if ctx.needs_input_grad[1] else None,
                              pb, mb if ctx.needs_input_grad[4] else None, valid)
        ctx.set_materialize_grads(False)
        return primal

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return (None,) * 8
        pa, ma, pb, mb, valid = ctx.saved_tensors
        with fp32(g):
            dga = (_cross_pool_logit_vjp(pa, ma, g, valid)
                   if ctx.needs_input_grad[1] else None)
            dgb = (_cross_pool_logit_vjp(pb, mb, g, valid)
                   if ctx.needs_input_grad[4] else None)
            dma = g.unsqueeze(-2) * pa.unsqueeze(-1) if ctx.needs_input_grad[3] else None
            dmb = g.unsqueeze(-2) * pb.unsqueeze(-1) if ctx.needs_input_grad[6] else None
        return None, dga, None, dma, dgb, None, dmb, None


def attach_geometry_cross_pool_vjp(score, ga, pa, ma, gb, pb, mb, *, valid=None):
    """Attach the local reverse recovery without changing EC-239/244 AD values.

    Only GeometryEMA's exclusive softmax producers use this entry. The
    general contraction API continues to accept independently live weights.
    Leading axes of these private [B,G,K,T] banks agree exactly.
    """
    ad = torch.autograd.forward_ad
    primal, tangent = ad.unpack_dual(score)
    args = tuple(ad.unpack_dual(v).primal for v in (ga, pa, ma, gb, pb, mb))
    if torch.is_grad_enabled() and any(args[i].requires_grad for i in (0, 2, 3, 5)):
        primal = _GeometryCrossPoolVJP.apply(primal.detach(), *args, valid)
    return ad.make_dual(primal, tangent) if tangent is not None else primal

@torch.no_grad()
def _cross_pool_feature_values(p, other_p, messages, g, count, candidates, ordinary,
                               fusion_g=None, fusion_coeff=None, row_scale=None):
    """Recover private mean, opposite direct, and optional fusion VJPs.

    For feature key i and token t the joint numerator is
        p_i * (P*D_i - W) +
        count * (other_p_i * g_t + fusion_coeff_t * fusion_g_it).
    With the private Geometry EMA's token-constant gate scale s, g is
    the stored logit VJP *before* the affine product, and both private
    terms (not the direct fusion term) are multiplied by s. Factor s
    out of the streamed token contractions rather than materializing
    an overflowing or underflowing FP32 score gradient.

    The unscaled logit term has four factors (2**-596 units). With s
    it has five (2**-745). The private mean is token-constant: divide its
    signed integer numerator by the stored count significand once per
    selected key with a nonzero exact mean (EC-261/263), retaining its
    floor and fractional remainder. Strict zero means use the direct
    product unit without a quotient, including in mixed key blocks.
    In the quotient's binary unit, the direct and fusion products are
    exact integers; add them before the sole final nearest-even rounding.
    Each row uses its own actual stored count exponent, including counts
    rounded by the original FP32 conversion. Without row_scale this
    retains EC-246/247's existing contract.

    EC-268: a selected lane with structurally zero local products is
    mean-only. Reuse a lazily rounded mean per key across token tiles;
    zero means write exact +0. Nonzero stored factors (including
    subnormals) stay in the joint integer rounding path. Neither the
    candidate mask nor the full probability moments/count are changed.
    """
    result = ordinary.clone()
    selected_keys = candidates.any(-1)
    rows = selected_keys.any(-1).reshape(-1).nonzero(as_tuple=True)[0]
    tokens = messages.shape[-1]
    for ix, k, stop, q, support, residual in _cross_pool_residual_blocks(p, messages, g, rows):
        n = stop - k
        r = q.numel() // n
        # A selected row need not have a candidate in every key block.
        # Keep probability moments over all keys, but divide only those
        # whose mean will actually be consumed by a selected token.
        key_row, key_id = selected_keys[ix + (slice(k, stop),)].nonzero(as_tuple=True)
        if not key_row.numel():
            continue
        chosen = key_row * n + key_id
        # EC-263: a selected feature may need direct/fusion recovery
        # even though its private mean is exactly zero. Check stored
        # zero factors first, then the *canonical integer* residual.
        # Never classify a nonzero residual by its rounded FP32 value.
        potential = _stored_fp32_nonzero(q[chosen])
        if row_scale is not None:
            scale_word = row_scale[ix].contiguous().view(torch.int32).to(torch.int64)
            scale_int = _fp32_word_integer(scale_word)
            scale_neg = scale_word < 0
            potential &= (scale_word[key_row] & 0x7fffffff) != 0
        # The upstream common-row proof has already eliminated the
        # entire weighted mean, including when p or scale is nonzero.
        live = (chosen.new_empty(0) if residual is None else
                potential.nonzero(as_tuple=True)[0])
        if live.numel():
            # Dense residuals retain original flat identity. In a sparse
            # block, every potential lane has a stored nonzero p and
            # therefore occurs exactly once in the sorted support.
            positions = chosen[live]
            if support is not None:
                positions = torch.searchsorted(support, positions)
            magnitude, negative = _radix_magnitude(residual[positions])
            nonzero = magnitude.ne(0).any(-1).nonzero(as_tuple=True)[0]
            live = live[nonzero]
            magnitude, negative = magnitude[nonzero], negative[nonzero]
        mean_count = live.numel()
        if mean_count:
            mean_rows, mean_keys = key_row[live], key_id[live]
            prob = _fp32_word_integer(
                q[chosen[live]].contiguous().view(torch.int32).to(torch.int64))[:, :6]
            logit = _unsigned_radix_product(prob, magnitude)
            unit_exponent = -596
            if row_scale is not None:
                logit = _unsigned_radix_product(logit, scale_int[mean_rows])
                negative = negative ^ scale_neg[mean_rows]
                unit_exponent = -745
            logit = torch.where(negative[:, None], -logit, logit)
            # The 35/45-limb bank fits four/five finite factors and
            # int64-sized axes. Retain exact signed floor and remainder
            # until addition of the direct/fusion integer products.
            magnitude, negative = _radix_magnitude(logit)
            quotient, remainder, exponent = _divide_fp32_radix_magnitude(
                magnitude, count[ix][mean_rows])
            mean_fractional = remainder != 0
            mean_floor = torch.where(negative[:, None], -quotient, quotient)
            mean_floor[:, 0].sub_((negative & mean_fractional).to(torch.int64))
            quotient_unit = unit_exponent + 150 - exponent
            # Original row/key identities; -1 denotes a strictly zero
            # mean, not an unselected token. Only candidates are written.
            key_slot = torch.full((r, n), -1, dtype=torch.int64, device=p.device)
            key_slot[mean_rows, mean_keys] = torch.arange(mean_count, device=p.device)
        mixed = mean_count != chosen.numel()
        direct_unit = -447 if row_scale is not None else -298
        # Cache only rounded scalars and readiness bits, local to this
        # key block. Keep exact floor/remainder untouched for lanes that
        # still have local products. Allocate lazily for sparse rows.
        mean_values = mean_ready = None
        token_chunk = max(1, _WEIGHTED_REPAIR_ITEMS // (r*n))
        for t in range(0, tokens, token_chunk):
            end = min(t + token_chunk, tokens)
            at = ix + (slice(k, stop), slice(t, end))
            selected = candidates[at].nonzero(as_tuple=False)
            for j in range(0, selected.shape[0], 1024):
                lane = selected[j:j+1024]
                row, key, token = lane.unbind(-1)
                leading = tuple(v[row] for v in ix)
                key_at = leading + (key+k,)
                g_at = leading + (token+t,)
                write_at = key_at + (token+t,)
                upstream = g[g_at]
                direct_p = other_p[key_at]
                # All factors on selected rows are finite. Prove a zero
                # product from stored magnitude words, not from a
                # rounded multiply (which could underflow). A zero
                # affine scale annihilates the private terms only.
                local = (_stored_fp32_nonzero(upstream)
                         & _stored_fp32_nonzero(direct_p))
                if row_scale is not None:
                    local &= (scale_word[row] & 0x7fffffff) != 0
                if fusion_g is not None:
                    fg = fusion_g[write_at]
                    fc = fusion_coeff.expand_as(messages)[write_at]
                    local |= (_stored_fp32_nonzero(fg)
                              & _stored_fp32_nonzero(fc))
                quiet = (~local).nonzero(as_tuple=True)[0]
                if quiet.numel():
                    quiet_at = tuple(v[quiet] for v in write_at)
                    # Strict zero mean and zero products give exact +0;
                    # keep a possible negative rounded zero for a true
                    # nonzero mean. Unselected lanes are never written.
                    value = upstream.new_zeros(quiet.numel())
                    if mean_count:
                        slot = key_slot[row[quiet], key[quiet]]
                        has_mean = (slot >= 0).nonzero(as_tuple=True)[0]
                        if has_mean.numel():
                            slots = slot[has_mean]
                            if mean_values is None:
                                mean_values = upstream.new_empty(mean_count)
                                mean_ready = torch.zeros_like(mean_values, dtype=torch.bool)
                            missing = slots[~mean_ready[slots]].unique()
                            if missing.numel():
                                mean_values[missing] = _round_fp32_radix_floor(
                                    mean_floor[missing], quotient_unit[missing],
                                    mean_fractional[missing])
                                mean_ready[missing] = True
                            value[has_mean] = mean_values[slots]
                    result[quiet_at] = value
                    if quiet.numel() == lane.shape[0]:
                        continue
                    # Only genuinely local lanes need wide integer
                    # products and alignment. Gather scalar factors
                    # before allocating the large banks.
                    live_lanes = local.nonzero(as_tuple=True)[0]
                    row, key = row[live_lanes], key[live_lanes]
                    write_at = tuple(v[live_lanes] for v in write_at)
                    upstream, direct_p = upstream[live_lanes], direct_p[live_lanes]
                    if fusion_g is not None:
                        fg, fc = fg[live_lanes], fc[live_lanes]
                lanes = upstream.numel()
                direct = torch.zeros((lanes, 21), dtype=torch.int64,
                                     device=p.device)
                _accumulate_fp32_products(direct, upstream[:, None], direct_p[:, None])
                if row_scale is not None:
                    dm, dn = _radix_magnitude(direct)
                    direct = _unsigned_radix_product(dm, scale_int[row])
                    direct = torch.where((dn ^ scale_neg[row])[:, None],
                                         -direct, direct)
                if fusion_g is not None:
                    # Fusion is independent of the learned affine scale.
                    if row_scale is None:
                        _accumulate_fp32_products(direct, fg[:, None], fc[:, None])
                    else:
                        fusion = direct.new_zeros((lanes, 21))
                        _accumulate_fp32_products(fusion, fg[:, None], fc[:, None])
                        # Two factors in 2**-298 units -> three-factor
                        # bank in 2**-447 units (149 = 4*30 + 29).
                        # Canonicalize before shifting signed digits.
                        fm, fn = _radix_magnitude(fusion)
                        fs = torch.where(fn[:, None], -fm, fm)
                        direct[:, 4:4+fs.shape[-1]].add_(fs << 29)
                # A zero mean needs no division or exponent alignment.
                # Round the full signed direct/fusion sum once in its
                # native binary unit, preserving even negative tiny values.
                if not mean_count:
                    result[write_at] = _round_fp32_radix(direct, direct_unit)
                    continue
                slot = key_slot[row, key]
                if mixed:
                    zero = (slot < 0).nonzero(as_tuple=True)[0]
                    if zero.numel():
                        result[tuple(v[zero] for v in write_at)] = _round_fp32_radix(
                            direct[zero], direct_unit)
                    live_lanes = (slot >= 0).nonzero(as_tuple=True)[0]
                    if not live_lanes.numel():
                        continue
                    direct = direct[live_lanes]
                    slot = slot[live_lanes]
                    write_at = tuple(v[live_lanes] for v in write_at)
                direct_mag, direct_neg = _radix_magnitude(direct)
                signed = torch.where(direct_neg[:, None], -direct_mag, direct_mag)
                numerator = mean_floor[slot]
                unit = quotient_unit[slot]
                # Align each lane to its own quotient unit. Positive
                # normal counts >=1 ensure a nonnegative shift; with
                # int64-sized token axes the 35/45-limb banks still
                # accommodate the shifted 21/31-limb direct product.
                # Canonical magnitude limbs fit a signed int64 even
                # after a shift of up to 29 bits. Each scatter index is
                # unique within a lane; no cross-lane atomic sum.
                shift = direct_unit - unit
                position = (shift // 30)[:, None] + torch.arange(
                    signed.shape[-1], device=p.device)
                numerator.scatter_add_(
                    1, position, signed << (shift % 30)[:, None])
                values = _round_fp32_radix_floor(
                    numerator, unit, mean_fractional[slot])
                result[write_at] = values
    return result


def _cross_pool_feature_vjp(p, other_p, messages, g, valid):
    """Actual private Geometry EMA feature VJP, in [B,G,K,T] layout.

    The mean path uses the same count and mask as masked_mean; the other
    private pool's direct-message path is a distinct contribution. Keep
    the native analytic graph and repair finite-source risk lanes only.
    """
    count = valid.sum(-1).clamp_min(1).float()
    dlogit = _cross_pool_logit_vjp(p, messages, g, valid)
    mean = (dlogit / count.unsqueeze(-1)).unsqueeze(-1)
    mean = mean.masked_fill(~valid.unsqueeze(-2), 0.)
    direct = other_p.unsqueeze(-1) * g.unsqueeze(-2)
    ordinary = mean + direct
    if not ordinary.numel():
        return ordinary
    with torch.no_grad():
        ad = torch.autograd.forward_ad
        pp, qq, mm, gg, m, d, o = (
            ad.unpack_dual(v).primal.detach().resolve_neg()
            for v in (p, other_p, messages, g, mean, direct, ordinary))
        supported = _stored_fp32_nonzero(pp)
        pair = (_stored_fp32_nonzero(gg).unsqueeze(-2)
                & _stored_fp32_nonzero(mm) & supported.unsqueeze(-1)).any(dim=(-2,-1))
        mean_active = (supported & (supported.sum(-1, keepdim=True) > 1)
                       & pair.unsqueeze(-1)).unsqueeze(-1)
        direct_active = (_stored_fp32_nonzero(qq).unsqueeze(-1)
                         & _stored_fp32_nonzero(gg).unsqueeze(-2))
        finite = (torch.isfinite(pp).all(-1) & torch.isfinite(qq).all(-1)
                  & torch.isfinite(mm).all(dim=(-2,-1)) & torch.isfinite(gg).all(-1)
                  & ~(~valid & _stored_fp32_nonzero(gg)).any(-1))
        word = o.view(torch.int32) & 0x7fffffff
        peak = torch.maximum(m.abs(), d.abs())
        risk = ((word < 0x01000000) | (word >= 0x7f7fffbf)
                | ~torch.isfinite(m) | ~torch.isfinite(d)
                | (o.abs() <= peak * _SOFTMAX_MESSAGE_DIRECTION_RISK))
        selected = (valid.unsqueeze(-2) & finite[...,None,None]
                    & (mean_active | direct_active) & risk)
        if not selected.any():
            return ordinary
        repaired = _cross_pool_feature_values(pp, qq, mm, gg, count, selected, o)
    return _CrossPoolLogitValues.apply(ordinary, repaired)


def joint_cross_pool_fusion_feature_vjp(p, other_p, messages, score_grad,
                                        fused_grad, coefficient, valid, *,
                                        gate_scale=None):
    """Geometry EMA's complete feature VJP after both gate and cross-pool paths.

    ``messages`` is the *opposite* pool's original feature bank [B,G,K,T].
    ``coefficient`` is the stored fusion coefficient (sigmoid or its
    complement) [B,G,1,T], and ``fused_grad`` is [B,G,K,T].
    If gate_scale is supplied (broadcastable to [B,G,1]), score_grad
    is the stored logit VJP before the affine product. The scale is
    constant along the token axis, so it factors out of both private
    pool contributions, but never out of the direct fusion VJP.
    Preserve the ordinary analytic graph; selected finite-source
    gradients are reconstructed before rounding the affine product.
    This is a private Geometry EMA boundary, not an independently
    learnable softmax API.
    """
    raw_grad = score_grad
    row_scale = None
    if gate_scale is not None:
        row_scale = torch.broadcast_to(gate_scale, p.shape[:-1] + (1,)).squeeze(-1)
        score_grad = raw_grad * row_scale.unsqueeze(-1)
    private = _cross_pool_feature_vjp(p, other_p, messages, score_grad, valid)
    direct = coefficient * fused_grad
    ordinary = private + direct
    if not ordinary.numel():
        return ordinary
    with torch.no_grad():
        ad = torch.autograd.forward_ad
        pp, qq, mm, gs, fg, cf, first, second, out, raw = (
            ad.unpack_dual(v).primal.detach().resolve_neg()
            for v in (p, other_p, messages, score_grad, fused_grad,
                      coefficient, private, direct, ordinary, raw_grad))
        active_score = _stored_fp32_nonzero(raw)
        scale_finite = True
        affine_risk = False
        scale = None
        if row_scale is not None:
            scale = ad.unpack_dual(row_scale).primal.detach().resolve_neg()
            active_score = active_score & _stored_fp32_nonzero(scale).unsqueeze(-1)
            scale_finite = torch.isfinite(scale)
            # A rounded score product can be zero/subnormal/Inf even
            # when its original factors are finite. Its lost value can
            # be amplified by the following pool, so inspect the product
            # itself, not merely the final output's range.
            sw = gs.view(torch.int32) & 0x7fffffff
            affine_risk = (active_score & ((sw < 0x01000000)
                                           | (sw >= 0x7f7fffbf))).any(-1)
            affine_risk = affine_risk[..., None, None]
        finite = (torch.isfinite(pp).all(-1)
                  & torch.isfinite(qq).all(-1)
                  & torch.isfinite(mm).all(dim=(-2, -1))
                  & torch.isfinite(raw).all(-1)
                  & scale_finite
                  & torch.isfinite(fg).all(dim=(-2, -1))
                  & torch.isfinite(cf).all(dim=(-2, -1))
                  & ~(~valid & active_score).any(-1))
        private_active = (_stored_fp32_nonzero(pp).any(-1)
                          & (active_score.unsqueeze(-2)
                             & _stored_fp32_nonzero(mm)).any(dim=(-2, -1)))
        direct_active = (_stored_fp32_nonzero(qq).unsqueeze(-1)
                         & active_score.unsqueeze(-2))
        pool_active = private_active[..., None, None] | direct_active
        fusion_active = _stored_fp32_nonzero(cf) & _stored_fp32_nonzero(fg)
        # A finite-source overflowing affine product can contaminate
        # mathematically inactive lanes via Inf*0 inside a private dot.
        # Recover those nonfinite zero contributions as well.
        active = pool_active | fusion_active | affine_risk
        # A representable final residual can be invisible in both of
        # the pre-rounded inputs, including when neither input overflows.
        word = out.view(torch.int32) & 0x7fffffff
        peak = torch.maximum(first.abs(), second.abs())
        risk = ((word < 0x01000000) | (word >= 0x7f7fffbf)
                | ~torch.isfinite(first) | ~torch.isfinite(second)
                | (out.abs() <= peak * _SOFTMAX_MESSAGE_DIRECTION_RISK)
                | (pool_active & affine_risk))
        selected = valid.unsqueeze(-2) & finite[..., None, None] & active & risk
        if not selected.any():
            return ordinary
        count = valid.sum(-1).clamp_min(1).float()
        repaired = _cross_pool_feature_values(
            pp, qq, mm, raw, count, selected, out, fusion_g=fg,
            fusion_coeff=cf, row_scale=scale)
    return _CrossPoolLogitValues.apply(ordinary, repaired)



def _gate_token_digits(logits, negative_a, z, upstream, ix):
    """Unrounded gate logit VJPs in common signed 2**-894 units.

    Both stored slope regimes use the same factors as EC-242/249. The
    44-limb bank holds a signed two-dot contraction and four slope
    factors, including the int64-sized channel reduction headroom.
    """
    dot, _ = _product_row_digits(
        (upstream, z, upstream, negative_a), ix, negative_a.shape[-1], logits.device)
    x = logits[ix]
    out = dot.new_zeros((dot.shape[0], 44))
    tail = x.abs() > 160.
    for power, use_tail in ((2, False), (4, True)):
        chosen = (tail if use_tail else ~tail).nonzero(as_tuple=True)[0]
        if chosen.numel():
            digits = _gate_slope_product_digits(dot[chosen], x[chosen], power)
            limb, shift = divmod(149 * (4 - power), 30)
            out[chosen, limb:limb+digits.shape[-1]] = digits << shift
    _carry_product_digits(out)
    return out


def _signed_bank_product(digits, factor, *, width=10):
    """Multiply a signed bank by a finite stored FP32 factor per row."""
    word = factor.contiguous().reshape(-1).view(torch.int32).to(torch.int64)
    magnitude, negative = _radix_magnitude(digits)
    integer = _fp32_word_integer(word)[:, :width]
    product = _unsigned_radix_product(integer, magnitude)
    return torch.where((negative ^ (word < 0))[:, None], -product, product)


def _gate_feature_direct_block(result, b, group, other, g, c, t,
                               direct_keys, fusion_keys, h):
    """Round lanes with no private mean, using the shared token bank h*s.

    For a supported direct key, h*s*q is in 2**-1192 units and c*g is
    in 2**-298 units. Align them in one signed bank, then round once.
    Fusion-only keys need just the exact two-factor product. No division
    or floating-point intermediate participates in either reconstruction.
    The caller partitions actual key identities; h may be None only
    when no direct key is present.
    """
    n = t.numel()
    kc = max(1, 1024 // n)
    for keys, with_direct in ((fusion_keys, False), (direct_keys, True)):
        for k in range(0, keys.numel(), kc):
            ix = keys[k:k+kc]
            nk = ix.numel()
            fusion = torch.zeros((nk*n, 21), dtype=torch.int64,
                                 device=result.device)
            _accumulate_fp32_products(
                fusion, g[ix[:, None], t].reshape(-1, 1),
                c[t].repeat(nk).reshape(-1, 1))
            if with_direct:
                numerator = _signed_bank_product(
                    h.repeat(nk, 1), other[ix].repeat_interleave(n), width=6)
                # 894 = 29*30 + 24; signed digits fit safely in int64.
                numerator[:, 29:29+fusion.shape[-1]].add_(fusion << 24)
                value = _round_fp32_radix(numerator, -1192)
            else:
                value = _round_fp32_radix(fusion, -298)
            result[b, group, ix[:, None], t] = value.reshape(nk, n)


def _gate_feature_no_mean_values(result, b, group, other, g, c, s,
                                 tokens, token_bank):
    """Recover exact direct VJPs when the private mean is identically zero.

    A zero stored scale, fewer than two nonzero stored probabilities,
    or identical exact D_i on the probability support makes
    s*p_i*(P*D_i-W) exactly zero, regardless of the stored mass P.
    No mean contraction or count division is needed. Partition by actual
    opposite-pool support (including stored subnormals) so a fusion-only
    key does not build a gate slope bank or multiply it by zero.
    """
    direct = _stored_fp32_nonzero(other) & _stored_fp32_nonzero(s)
    direct_keys = direct.nonzero(as_tuple=True)[0]
    fusion_keys = (~direct).nonzero(as_tuple=True)[0]
    all_keys = torch.arange(other.numel(), device=other.device)

    for start in range(0, tokens.numel(), 128):
        t = tokens[start:start+128]
        if not direct_keys.numel():
            _gate_feature_direct_block(result, b, group, other, g, c, t,
                                       direct_keys, fusion_keys, None)
            continue
        # A zero h_t removes the opposite-pool term, not the fusion
        # term. Retain original token indices and round fusion on every
        # valid token, including those excluded from the gate bank.
        live, dead, h = token_bank(t)
        if live.numel():
            h = _signed_bank_product(h, s.expand(live.numel()))
            _gate_feature_direct_block(result, b, group, other, g, c, live,
                                       direct_keys, fusion_keys, h)
        if dead.numel():
            _gate_feature_direct_block(result, b, group, other, g, c, dead,
                                       direct_keys[:0], all_keys, None)



def _gate_mean_messages_common(messages, keys, tokens):
    """True only for identical stored messages on the actual mean support.

    If every supported key has the same message at every token that
    can contribute to D, every exact D_i is identical and P*D_i-W is
    zero, even
    when the stored probability mass is not one. Compare FP32 words
    (opposite signed zeros are equal); never subtract or use a tolerance.
    Bound the gathered workspace and stop at the first differing block.
    The caller passes only valid, structurally contributing tokens;
    omitted tokens have identically zero h. This is used only in
    already selected finite-source recovery rows.
    """
    for start in range(0, tokens.numel(), 128):
        t = tokens[start:start+128]
        anchor = messages[keys[0], t].contiguous().view(torch.int32)
        kc = max(1, 65536 // t.numel())
        for k in range(1, keys.numel(), kc):
            ix = keys[k:k+kc]
            words = messages[ix[:, None], t].contiguous().view(torch.int32)
            same = ((words == anchor)
                    | (((words | anchor) & 0x7fffffff) == 0))
            if not same.all():
                return False
    return True


def _gate_feature_row_values(result, p, other_p, messages, logits,
                             a, z, upstream, coefficient, valid,
                             scale, row, *, active=None):
    """Recover one selected batch/group row without rounding dlogit.

    Let h_t be the exact stored channel difference times stored sigmoid
    slope, D_i=sum_t h_t*m_it, P=sum_i p_i and W=sum_i p_i*D_i.
    The desired lane is s*p_i*(P*D_i-W)/count + s*q_i*h_t + c_t*g_it.
    Use 54-limb D (2**-1043), 62-limb moments, and a common
    78-limb numerator (2**-1490). Each bank allows both int64-sized
    reduction axes. Divide the token-constant mean once per supported
    key by the stored count significand (EC-257). Its signed integer
    floor and nonzero fractional remainder survive until the final
    addition with the exactly aligned direct and fusion products.

    Only O(keys) signed banks survive a token block, never a persistent
    [keys,tokens,limbs] tensor. A second token pass recovers direct terms.
    When the private mean is structurally absent, use one direct-only
    pass without mean banks or long division (EC-255). In competing
    rows, allocate D/mean banks and divide only for stored nonzero p
    (EC-256/257); all other keys share the second-pass direct token bank.
    EC-259 also removes the mean when all supported messages are
    identical on contributing tokens, or the canonical exact D banks agree.
    EC-260 excludes structurally zero channel contractions before building
    a token bank and exact-zero contractions after canonical accumulation.
    EC-265 retains quotient banks only for keys with a nonzero exact
    residual, even in a competing row. The other keys use the shared
    direct/fusion reconstruction in its native units. EC-266 also
    partitions nonzero-mean banks by stored q support so a zero q never
    builds a wide direct-product lane, even on a nonzero-h token.
    EC-267 partitions valid tokens with an entirely zero stored upstream
    before either pass. Their local direct and fusion terms are exactly
    zero, but the private mean still reaches them. Round that constant
    once per nonzero-mean key, then broadcast it without per-token banks.
    Every valid token still participates in the stored count and receives
    its complete VJP.
    """
    b, group = row.unbind()
    prob, other = p[b, group], other_p[b, group]
    m = messages[b, group]
    row_upstream = upstream[b, group]
    g = row_upstream.transpose(-2, -1)
    # Slice once; never negate the entire batch for each selected block.
    negative_a = -a[b, group]
    row_z, row_logits = z[b, group], logits[b, group]
    c = coefficient[b, group, 0]
    s = scale[b, group]
    tokens = valid[b, group].nonzero(as_tuple=True)[0]
    keys = prob.numel()
    if not tokens.numel() or not keys:
        return
    # Production already computed this finite-source structural mask
    # in the selector. The direct row helper also supports standalone
    # calls: use the same stored-word criterion, never a rounded dot.
    if active is None:
        row_a = a[b, group]
        support = _stored_fp32_nonzero(row_upstream) & (
            _stored_fp32_nonzero(row_a) | _stored_fp32_nonzero(row_z))
        active_row = (support & (row_a.view(torch.int32)
                                 != row_z.view(torch.int32))).any(-1)
    else:
        active_row = active[b, group]
    # EC-267: an exactly zero upstream vector annihilates BOTH local
    # terms (h_t and c_t*g_it), but not the shared private mean.
    # An active gate token already proves some upstream is nonzero.
    # Inspect only the remaining valid tokens, in bounded feature tiles.
    # Test storage words so signed zeros are inactive and subnormal
    # upstreams (even on FTZ devices) are never silently dropped.
    local = active_row[tokens].clone()
    inactive_slots = (~local).nonzero(as_tuple=True)[0]
    if inactive_slots.numel():
        scan_chunk = max(1, min(128, _WEIGHTED_REPAIR_ITEMS // keys))
        for start in range(0, inactive_slots.numel(), scan_chunk):
            slot = inactive_slots[start:start+scan_chunk]
            local[slot] = _stored_fp32_nonzero(
                row_upstream[tokens[slot]]).any(-1)
    quiet_tokens = tokens[~local]
    if quiet_tokens.numel():
        # Exact +0 for keys without a private mean. Nonzero-mean keys
        # will overwrite these lanes with their once-rounded mean,
        # including a possible negative rounded zero. Do not touch
        # padding, or change the divisor (still the full valid count).
        result[b, group].index_fill_(-1, quiet_tokens, 0.)
        tokens = tokens[local]
        if not tokens.numel():
            return
    active_tokens = tokens[active_row[tokens]]

    def token_bank(t):
        """Partition a valid block into exact nonzero h and zero h."""
        present = active_row[t]
        live = t[present]
        if not live.numel():
            return live, t, None
        h = _gate_token_digits(row_logits, negative_a, row_z,
                               row_upstream, (live,))
        # The bank is canonical with a signed top limb. This detects
        # exact cross-channel cancellation and exactly zero stored slope,
        # not a rounded zero or a subnormal threshold.
        nonzero = (h != 0).any(-1)
        keep = present.clone()
        keep[present] = nonzero
        return live[nonzero], t[~keep], h[nonzero]

    # EC-255/256: exact stored support, not a rounded probability sum
    # or a magnitude threshold. The caller has already checked finite
    # sources and inactive invalid tokens. Retain every subnormal p.
    support = _stored_fp32_nonzero(prob)
    mean_keys = support.nonzero(as_tuple=True)[0]
    nmean = mean_keys.numel()
    if (nmean < 2 or not _stored_fp32_nonzero(s)
            or _gate_mean_messages_common(m, mean_keys, active_tokens)):
        _gate_feature_no_mean_values(result, b, group, other, g, c, s,
                                     tokens, token_bank)
        return

    # EC-256: only p-supported keys contribute to P, W, or their own
    # mean VJP. Even in a competing row, p==0 makes that key's mean
    # identically zero. It still needs its direct and/or fusion VJP.
    # Keep original indices; do not compact the token axis or change
    # the count. No full [supported keys, all tokens] gather is needed.
    prob_mean = prob if nmean == keys else prob[mean_keys]

    d = torch.zeros((nmean, 54), dtype=torch.int64, device=p.device)
    token_chunk = 128

    # First pass: exact token contractions for supported keys only.
    for start in range(0, tokens.numel(), token_chunk):
        t, _, h = token_bank(tokens[start:start+token_chunk])
        n = t.numel()
        if not n:
            continue
        kc = max(1, 1024 // n)
        for k in range(0, nmean, kc):
            end = min(k + kc, nmean)
            nk = end - k
            ix = mean_keys[k:end]
            terms = _signed_bank_product(
                h.repeat(nk, 1), m[ix[:, None], t].reshape(-1))
            d[k:end].add_(terms.reshape(nk, n, 54).sum(1))
            _carry_product_digits(d[k:end])

    # EC-259: different messages can still have identical exact token
    # contractions (e.g. signed token cancellation). D is canonical:
    # all lower limbs are in [0, 2**30), with a signed top limb. Equality
    # of these integer banks proves zero mean for every supported key,
    # without rounding D or testing a potentially lossy floating value.
    if torch.equal(d, d[:1].expand_as(d)):
        del d
        _gate_feature_no_mean_values(result, b, group, other, g, c, s,
                                     tokens, token_bank)
        return

    divisor = valid[b, group].sum().clamp_min(1).float()
    # The count is positive, normal and token-constant. Read the actual
    # stored FP32 exponent once, rather than assuming that an integer
    # token count above 2**24 is represented exactly.
    count_exponent = (int(divisor.view(torch.int32).item()) >> 23) & 255
    quotient_unit = -1490 + 150 - count_exponent
    direct_limb, direct_shift = divmod(-1192 - quotient_unit, 30)
    fusion_limb, fusion_shift = divmod(-298 - quotient_unit, 30)

    # The two independent probability moments use the stored mass,
    # not an assumed exactly-one FP32 probability sum. Excluding
    # exact zeros preserves both integer moments, including carry.
    mass = d.new_zeros((1, 8))
    moment = d.new_zeros((1, 62))
    for k in range(0, nmean, 1024):
        end = min(k + 1024, nmean)
        q = _fp32_word_integer(prob_mean[k:end].contiguous().view(
            torch.int32).to(torch.int64))[:, :6]
        mass[:, :6].add_(q.sum(0))
        weighted = _signed_bank_product(d[k:end], prob_mean[k:end], width=6)
        moment[:, :60].add_(weighted.sum(0))
        _carry_product_digits(mass)
        _carry_product_digits(moment)

    # EC-265: p support determines the two probability moments, not
    # necessarily the support of the final private mean. Even when
    # supported D_i differ, an individual D_i can be exactly W/P.
    # Canonicalize the signed residual before testing integer zero.
    # A nonzero residual is retained even when its FP32 value (or the
    # final mean alone) would round to zero. No floating threshold is used.
    #
    # Store compact quotient blocks with their original key identities.
    # Unlike a full nmean-by-78 allocation, these banks retain only
    # actual nonzero means and need no full-width concatenation.
    mean_blocks = []
    q_support = _stored_fp32_nonzero(other)
    mean_support = torch.zeros_like(support)
    mean_count = 0
    for k in range(0, nmean, 1024):
        end = min(k + 1024, nmean)
        n = end-k
        magnitude, negative = _radix_magnitude(d[k:end])
        residual = _unsigned_radix_product(mass.expand(n, -1), magnitude)
        residual = torch.where(negative[:, None], -residual, residual)
        residual.sub_(moment)
        magnitude, negative = _radix_magnitude(residual)
        live = magnitude.ne(0).any(-1).nonzero(as_tuple=True)[0]
        if not live.numel():
            continue
        ix = mean_keys[k:end]
        q = prob_mean[k:end]
        if live.numel() != n:
            ix, q = ix[live], q[live]
            magnitude, negative = magnitude[live], negative[live]
        n = live.numel()
        word = q.contiguous().view(torch.int32).to(torch.int64)
        integer = _fp32_word_integer(word)[:, :6]
        weighted = _unsigned_radix_product(integer, magnitude)
        weighted = torch.where((negative ^ (word < 0))[:, None],
                               -weighted, weighted)
        mean = _signed_bank_product(weighted, s.expand(n))
        magnitude, negative = _radix_magnitude(mean)
        # EC-257: keep a true signed floor and a nonzero fractional
        # remainder so the exact direct/fusion terms can cross zero.
        quotient, remainder, _ = _divide_fp32_radix_magnitude(
            magnitude, divisor.expand(n))
        fractional = remainder != 0
        floor = torch.where(negative[:, None], -quotient, quotient)
        floor[:, 0].sub_((negative & fractional).to(torch.int64))
        # EC-267: the quiet tokens have no direct/fusion contribution
        # for ANY key. Round the exact mean with its original floor,
        # unit and fractional sticky bit once, not once per token.
        # Only scalar FP32 writeback is broadcast; the 78-limb bank
        # never expands across these token blocks. Nonquiet lanes
        # retain the unrounded floor for the original joint rounding.
        if quiet_tokens.numel():
            mean_value = _round_fp32_radix_floor(
                floor, quotient_unit, fractional)
            for start in range(0, quiet_tokens.numel(), token_chunk):
                t = quiet_tokens[start:start+token_chunk]
                result[b, group, ix[:, None], t] = mean_value[:, None]
        # EC-266: q controls only the direct term, independently of
        # the exact nonzero mean. Split each bounded quotient block
        # once, retaining its original key identities and sticky bits.
        # Do not gather an extra copy for an all-supported or wholly
        # unsupported block. In a mixed block the two compact banks
        # together retain exactly the same number of quotient rows.
        supported = q_support[ix]
        direct_slots = supported.nonzero(as_tuple=True)[0]
        if direct_slots.numel() == n:
            mean_blocks.append((ix, floor, fractional, True))
        elif not direct_slots.numel():
            mean_blocks.append((ix, floor, fractional, False))
        else:
            zero_slots = (~supported).nonzero(as_tuple=True)[0]
            mean_blocks.append((ix[direct_slots], floor[direct_slots],
                                fractional[direct_slots], True))
            mean_blocks.append((ix[zero_slots], floor[zero_slots],
                                fractional[zero_slots], False))
        mean_support[ix] = True
        mean_count += n
        del floor, fractional, quotient, remainder
    del d

    # Both unsupported p keys and exactly zero residual keys have no
    # private mean. Partition by q support, preserving original key
    # identity. The existing native-unit direct/fusion helper gives
    # the same final RN-even result without quotient alignment.
    if mean_count != keys:
        direct_keys = (~mean_support & q_support).nonzero(as_tuple=True)[0]
        fusion_keys = (~mean_support & ~q_support).nonzero(as_tuple=True)[0]
        nonmean_keys = (~mean_support).nonzero(as_tuple=True)[0]
    else:
        direct_keys = fusion_keys = None

    # Second pass: no per-token count multiplication or long division.
    # All keys share the same exact h*s token bank; no third token pass.
    for start in range(0, tokens.numel(), token_chunk):
        live, dead, bank = token_bank(tokens[start:start+token_chunk])
        for t, with_direct in ((live, True), (dead, False)):
            n = t.numel()
            if not n:
                continue
            h = _signed_bank_product(bank, s.expand(n)) if with_direct else None
            kc = max(1, 1024 // n)
            for block_keys, mean_floor, mean_fractional, has_direct in mean_blocks:
                for k in range(0, block_keys.numel(), kc):
                    end = min(k + kc, block_keys.numel())
                    nk = end-k
                    ix = block_keys[k:end]
                    fusion = mean_floor.new_zeros((nk*n, 21))
                    _accumulate_fp32_products(
                        fusion, g[ix[:, None], t].reshape(-1, 1),
                        c[t].repeat(nk).reshape(-1, 1))
                    numerator = mean_floor[k:end].repeat_interleave(n, dim=0)
                    if with_direct and has_direct:
                        direct = _signed_bank_product(
                            h.repeat(nk, 1), other[ix].repeat_interleave(n), width=6)
                        numerator[:, direct_limb:direct_limb+direct.shape[-1]].add_(
                            direct << direct_shift)
                    # Even an inactive gate token receives the complete
                    # nonzero mean (including its fractional remainder).
                    numerator[:, fusion_limb:fusion_limb+fusion.shape[-1]].add_(
                        fusion << fusion_shift)
                    value = _round_fp32_radix_floor(
                        numerator, quotient_unit,
                        mean_fractional[k:end].repeat_interleave(n))
                    result[b, group, ix[:, None], t] = value.reshape(nk, n)
            if direct_keys is not None:
                if with_direct:
                    _gate_feature_direct_block(result, b, group, other, g, c, t,
                                               direct_keys, fusion_keys, h)
                else:
                    _gate_feature_direct_block(
                        result, b, group, other, g, c, t, direct_keys[:0],
                        nonmean_keys, None)


def _gate_mean_cancellation_rows(p, messages, dl, scale, valid, out, eligible):
    """Select weak feature lanes against the private mean's own competition.

    For the stored (rounded) local VJP d, the mean contribution is
        s*p_i/count * sum_j p_j * sum_t d_t*(m_it-m_jt).
    Its cancellation scale is bounded, before FP32 screening roundoff, by
        |s|*p_i*P/count * sum_t |d_t|*range_j(m_jt).
    Use only probability-supported keys and valid tokens. A common
    message across supported keys, or a single supported key, contributes
    no competition. The bound sees token and key cancellation even when
    both direct contributions vanish. It selects rows, not gradient
    values: reconstruction still uses the original unrounded gate factors.

    Separate binary exponents from mantissas so a finite but wide range,
    scale or tiny probability does not turn the selector into Inf or zero.
    The rounded envelope is a risk heuristic, not a certified error bound.
    """
    supported = _stored_fp32_nonzero(p)
    rows = (eligible & (supported.sum(-1) > 1)).nonzero(as_tuple=False)
    selected = torch.zeros_like(eligible)
    # Bound additional gathered feature workspace by a small row block
    # (at least one complete row, irrespective of the configured capacity).
    block = max(1, min(32, 262144 // max(1, messages.shape[-2]*messages.shape[-1])))
    for start in range(0, rows.shape[0], block):
        b, group = rows[start:start+block].unbind(-1)
        prob = p[b, group]
        keys = supported[b, group]
        mask = valid[b, group]
        m = messages[b, group]
        lo = m.masked_fill(~keys.unsqueeze(-1), float("inf")).amin(-2)
        hi = m.masked_fill(~keys.unsqueeze(-1), -float("inf")).amax(-2)
        del m
        spread = hi - lo
        wide = torch.isinf(spread)
        # For an overflowing finite range, twice max(|lo|,|hi|) is a
        # conservative substitute, represented by one extra binary bit.
        spread = torch.where(wide, torch.maximum(lo.abs(), hi.abs()), spread)
        wm, we = torch.frexp(spread)
        dm, de = torch.frexp(dl[b, group].abs())
        active = (mask & _stored_fp32_nonzero(spread)
                  & _stored_fp32_nonzero(dl[b, group]))
        exponent = we + de + wide.to(we.dtype)
        top = exponent.masked_fill(~active, -1024).amax(-1, keepdim=True)
        shift = (exponent - top).masked_fill(~active, 0)
        products = torch.ldexp(wm * dm, shift).masked_fill(~active, 0.)
        count = mask.sum(-1).clamp_min(1).float()
        average = products.sum(-1) / count

        sm, se = torch.frexp(scale[b, group].abs())
        pm, pe = torch.frexp(prob)
        # Keep the full probability mass, including its stored rounding;
        # do not assume that the stored softmax probabilities sum to one.
        mass = prob.sum(-1)
        ref_m, ref_e = torch.frexp(
            (average * sm * mass * _SOFTMAX_MESSAGE_DIRECTION_RISK).unsqueeze(-1) * pm)
        ref_e = ref_e + top + se.unsqueeze(-1) + pe
        # One weak token is sufficient: the mean term affects every valid
        # token in its key, and the same h_t enters all competing keys.
        values = out[b, group].abs()
        minimum = values.masked_fill(
            ~mask.unsqueeze(-2) | ~torch.isfinite(values), float("inf")).amin(-1)
        vm, ve = torch.frexp(minimum)
        weak = (keys & (ref_m > 0.) & torch.isfinite(minimum)
                & (~_stored_fp32_nonzero(minimum) | (ve < ref_e)
                   | ((ve == ref_e) & (vm <= ref_m))))
        selected[b, group] = weak.any(-1)
    return selected



def _gate_feature_wide_affine_cancellation_rows(other_p, dl, scale,
                                                wide_active, out, eligible):
    """Select finite weak lanes even if the rounded affine product overflowed.

    The ordinary cancellation filter uses |q*(s*d)| as a reference. If
    finite normal d and s overflow before multiplication by q, that
    reference becomes Inf (or NaN for q==0), even when the actual
    probability-weighted term and completed VJP are finite. Compare the
    weak output against |q*d*s| times the existing relative risk factor
    in separate binary mantissa/exponent units instead.

    Only unresolved finite-source rows with active overflowing affine
    tokens enter this bounded selector. Decode q's stored significand
    so every nonzero subnormal probability retains its support and
    magnitude; no threshold product need exist in FP32 physical units.
    This remains a detached heuristic, not the recovered VJP itself.
    """
    rows = (eligible & wide_active.any(-1)).nonzero(as_tuple=False)
    selected = torch.zeros_like(eligible)
    block = max(1, min(32, 262144 // max(1, out.shape[-2]*out.shape[-1])))
    for start in range(0, rows.shape[0], block):
        b, group = rows[start:start+block].unbind(-1)
        words = other_p[b, group].view(torch.int32) & 0x7fffffff
        pe = words >> 23
        significand = ((words & 0x7fffff)
                       | torch.where(pe != 0, 1 << 23, 0))
        # q = pm * 2**pe, including subnormals and signed zero.
        # pm need not be normalized until the final reference product.
        pm = significand.float() * 2.**-24
        pe = pe.clamp_min(1) - 126
        dm, de = torch.frexp(dl[b, group].abs())
        sm, se = torch.frexp(scale[b, group].abs())
        ref_m, ref_e = torch.frexp(
            pm.unsqueeze(-1) * dm.unsqueeze(-2) * sm[:, None, None]
            * _SOFTMAX_MESSAGE_DIRECTION_RISK)
        ref_e = ref_e + pe.unsqueeze(-1) + de.unsqueeze(-2) + se[:, None, None]
        values = out[b, group].abs()
        vm, ve = torch.frexp(values)
        weak = (wide_active[b, group].unsqueeze(-2)
                & (words != 0).unsqueeze(-1) & (ref_m > 0.)
                & torch.isfinite(values)
                & (~_stored_fp32_nonzero(values) | (ve < ref_e)
                   | ((ve == ref_e) & (vm <= ref_m))))
        selected[b, group] = weak.any(dim=(-2, -1))
    return selected


def _gate_feature_upper_range_rows(p, other_p, normal_active, valid, out, eligible):
    """Select normal-logit rows whose completed VJP approaches FP32 overflow.

    The preceding contraction may correctly round its *stored* dlogit
    factors to Inf while the unrounded gate factors give a finite final
    lane (or the reverse). A finite local dlogit is not a sufficient range
    check for the complete feature gradient.

    Inspect the existing magnitude words, not an extra floating product:
    an overflowing scale*dlogit is not itself an error. A direct
    opposite-pool term can depend on a normal active token only through a
    nonzero q_i. The private mean can also propagate that token to another
    valid token through two or more supported p keys. Exclude lanes without
    either path and rows already selected by earlier recovery. True source
    nonfiniteness is filtered by the caller; the exact recovery determines
    whether the final rounded value is genuinely infinite.
    """
    if not eligible.any():
        return torch.zeros_like(eligible)
    # Bound additional selection workspace by row blocks, as for the
    # private-mean cancellation selector. Never gather all selected
    # feature rows at once or create a persistent mask for this path.
    rows = eligible.nonzero(as_tuple=False)
    selected = torch.zeros_like(eligible)
    block = max(1, min(32, 262144 // max(1, out.shape[-2]*out.shape[-1])))
    for start in range(0, rows.shape[0], block):
        b, group = rows[start:start+block].unbind(-1)
        words = out[b, group].view(torch.int32) & 0x7fffffff
        upper = (words >= 0x7f7fffbf) & valid[b, group].unsqueeze(-2)
        # Use the same upper risk band as the local gate range selector.
        # It includes finite values near the overflow boundary, Inf and
        # NaN, but does not change the ordinary path for smaller outputs.
        direct = ((upper & normal_active[b, group].unsqueeze(-2)).any(-1)
                  & _stored_fp32_nonzero(other_p[b, group])).any(-1)
        supported = _stored_fp32_nonzero(p[b, group])
        mean = ((upper.any(-1) & supported).any(-1)
                & (supported.sum(-1) > 1))
        selected[b, group] = direct | mean
    return selected

def _gate_feature_lower_range_rows(p, other_p, messages, normal_active,
                                   valid, out, eligible):
    """Select completed VJPs at risk of a second rounding near underflow.

    A correctly rounded, normal local gate derivative can still lose
    the bit that decides which subnormal (including zero) is nearest
    after scale, private pooling and fusion. Unlike the relative
    cancellation test, this absolute range test also sees a nonzero
    subnormal output whose independent contribution rounded to the
    same value, or a contribution that rounded to zero.

    Only a valid lane with a real direct or competitive mean dependency
    on an active normal gate derivative can trigger recovery. In
    particular padding, zero probability keys and a common message in
    the supported mean do not independently select a row. This is a
    detached risk filter; the existing exact bank supplies the value.
    """
    if not eligible.any():
        return torch.zeros_like(eligible)
    rows = eligible.nonzero(as_tuple=False)
    selected = torch.zeros_like(eligible)
    block = max(1, min(32, 262144 // max(1, out.shape[-2]*out.shape[-1])))
    for start in range(0, rows.shape[0], block):
        b, group = rows[start:start+block].unbind(-1)
        words = out[b, group].view(torch.int32) & 0x7fffffff
        lower = (words < 0x01000000) & valid[b, group].unsqueeze(-2)
        active = normal_active[b, group]
        direct = ((lower & active.unsqueeze(-2)).any(-1)
                  & _stored_fp32_nonzero(other_p[b, group])).any(-1)
        selected[b, group] = direct

        # A mean term can transport an active h_t to a different valid
        # token. Check competition only for unresolved rows with a
        # lower-band output on at least one supported key.
        keys = _stored_fp32_nonzero(p[b, group])
        pending = (~direct & (keys.sum(-1) > 1)
                   & (lower.any(-1) & keys).any(-1))
        if not pending.any():
            continue
        b, group, keys, active = b[pending], group[pending], keys[pending], active[pending]
        m = messages[b, group]
        lo = m.masked_fill(~keys.unsqueeze(-1), float("inf")).amin(-2)
        hi = m.masked_fill(~keys.unsqueeze(-1), -float("inf")).amax(-2)
        # Test the stored endpoints, not a possibly underflowing
        # subtraction. Opposite signed zeros represent the same value.
        different = ((hi.view(torch.int32) != lo.view(torch.int32))
                     & (_stored_fp32_nonzero(hi) | _stored_fp32_nonzero(lo)))
        selected[b, group] = (active & different).any(-1)
    return selected


def repair_geometry_ema_gate_feature_vjp(ordinary, p, other_p, messages,
                                         dl, logits, a, z, upstream,
                                         coefficient, valid, gate_scale):
    """Extend EC-248 across the earlier channel-dot/sigmoid rounding.

    EC-250 selects genuinely active local logit VJPs in the low/high
    range risk bands. EC-251 also selects normal-range local VJPs when
    the completed feature gradient nearly cancels a nonzero direct
    fusion or opposite-pool message contribution. Even an accurately
    rounded *normal* dlogit may have discarded a residual that survives
    that subsequent cancellation. EC-252 also checks the private mean's
    internal token/key competition, including lanes with both direct
    terms zero. A lost token contribution can affect every valid lane
    via the masked mean and channel softmax. EC-253 also selects upper
    final-range lanes reached by a normal active local VJP: rounding
    that local value first can change whether the complete VJP overflows.
    EC-258 retains the relative direct-term reference in exponent units
    when the intermediate affine product itself overflows.

    Keep the live EC-248 graph for ordinary and higher-order AD. The
    cancellation test is a risk selector, not a full-domain error bound.
    Genuine nonfinite inputs and active invalid tokens never enter the
    finite integer reconstruction.
    """
    if not ordinary.numel():
        return ordinary
    with torch.no_grad():
        ad = torch.autograd.forward_ad
        pp, qq, mm, d, x, aa, zz, gg, cf, out, scale = (
            ad.unpack_dual(v).primal.detach().resolve_neg()
            for v in (p, other_p, messages, dl, logits, a, z, upstream,
                      coefficient, ordinary, gate_scale))
        scale = torch.broadcast_to(scale, x.shape[:-1]+(1,)).squeeze(-1)
        word = d.view(torch.int32) & 0x7fffffff
        risk = (word < 0x01000000) | (word >= 0x7f7fffbf)
        # With a zero scale, only a nonfinite rounded local value can
        # contaminate the otherwise absent private contribution.
        scale_active = _stored_fp32_nonzero(scale)
        risk &= (scale_active.unsqueeze(-1) | ~torch.isfinite(d))

        # EC-251: EC-248 can exactly sum its own stored factors and still
        # return zero because a *normal* dlogit was rounded too early.
        # Look for a weak final lane relative to either independent direct
        # contribution. The opposite-pool direct term also detects
        # cancellation against the softmax/mean path when fusion is zero.
        # These detached FP32 magnitudes only select rows; the exact bank
        # below never consumes their products or their rounded dlogit.
        normal = ((word >= 0x01000000) & (word < 0x7f7fffbf)
                  & scale_active.unsqueeze(-1) & valid)
        cancellation = torch.zeros_like(scale_active)
        upper_range = torch.zeros_like(scale_active)
        lower_range = torch.zeros_like(scale_active)
        wide_affine = torch.zeros_like(normal)
        if normal.any():
            fusion = cf * gg.transpose(-2, -1)
            affine = d * scale.unsqueeze(-1)
            wide_affine = normal & torch.isinf(affine)
            message = qq.unsqueeze(-1) * affine.unsqueeze(-2)
            del affine
            peak = torch.maximum(fusion.abs(), message.abs())
            magnitude = out.abs()
            weak = (valid.unsqueeze(-2) & torch.isfinite(peak)
                    & _stored_fp32_nonzero(peak)
                    & (magnitude <= peak * _SOFTMAX_MESSAGE_DIRECTION_RISK))
            cancellation = weak.any(dim=(-2, -1))
            # Reuse the existing magnitude workspace for a cheap row
            # prefilter. NaN/Inf also enter this band; the bounded helper
            # below checks the actual valid, supported lanes.
            upper_word = magnitude.amax(dim=(-2, -1)).view(torch.int32) & 0x7fffffff
            upper_range = upper_word >= 0x7f7fffbf
            # EC-254: the completed value, not the magnitude of a
            # separately rounded product, determines lower-range risk.
            # Ignore padding in the row prefilter.
            lower_range = ((magnitude < 2. ** -125)
                           & valid.unsqueeze(-2)).any(dim=(-2, -1))
            del magnitude, peak, weak, fusion, message
        if not risk.any() and not normal.any():
            return ordinary
        support = _stored_fp32_nonzero(gg) & (
            _stored_fp32_nonzero(aa) | _stored_fp32_nonzero(zz))
        active = (support & (aa.view(torch.int32) != zz.view(torch.int32))).any(-1)
        normal_active_tokens = normal & active
        normal_active = normal_active_tokens.any(-1)
        candidates = ((risk & active).any(-1)
                      | (cancellation & normal_active))
        # EC-252: a weak lane may have neither direct contribution.
        # Check remaining normal rows against the private mean's own
        # competition, not against its already cancelled value.
        mean_eligible = normal_active & ~candidates
        if not (candidates | mean_eligible).any():
            return ordinary
        finite = (torch.isfinite(pp).all(-1) & torch.isfinite(qq).all(-1)
                  & torch.isfinite(mm).all(dim=(-2, -1))
                  & torch.isfinite(x).all(-1)
                  & torch.isfinite(aa).all(dim=(-2, -1))
                  & torch.isfinite(zz).all(dim=(-2, -1))
                  & torch.isfinite(gg).all(dim=(-2, -1))
                  & torch.isfinite(cf).all(dim=(-2, -1))
                  & torch.isfinite(scale)
                  & ~(~valid & (support.any(-1) | _stored_fp32_nonzero(d))).any(-1))
        # EC-258: the finite-peak filter above cannot see a weak finite
        # lane when d*scale first overflows. Restore that direct-term
        # reference without changing ordinary rows or their live graph.
        candidates |= _gate_feature_wide_affine_cancellation_rows(
            qq, d, scale, normal_active_tokens & wide_affine, out,
            mean_eligible & finite)
        # EC-253: cancellation-only selectors exclude an infinite final
        # lane (and a one-supported-key mean has no competition). Select
        # upper output range from the complete VJP before that screening.
        candidates |= _gate_feature_upper_range_rows(
            pp, qq, normal_active_tokens, valid, out,
            mean_eligible & ~candidates & finite & upper_range)
        candidates |= _gate_feature_lower_range_rows(
            pp, qq, mm, normal_active_tokens, valid, out,
            mean_eligible & ~candidates & finite & lower_range)
        candidates |= _gate_mean_cancellation_rows(
            pp, mm, d, scale, valid, out, mean_eligible & ~candidates & finite
            & torch.isfinite(d).all(-1))
        rows = (candidates & finite).nonzero(as_tuple=False)
        if not rows.numel():
            return ordinary
        repaired = out.clone()
        for row in rows:
            _gate_feature_row_values(repaired, pp, qq, mm, x, aa, zz, gg,
                                     cf, valid, scale, row, active=active)
    return _CrossPoolLogitValues.apply(ordinary, repaired)


class _GeometryCrossPoolFeatureVJP(torch.autograd.Function):
    """Reverse the two private pools to their original masked features.

    The probabilities still have live producer graphs for analytic higher
    derivatives. First-order gradients go directly to the two feature
    tensors, avoiding an independently rounded logit/mean/message sum.
    """
    @staticmethod
    def forward(ctx, primal, pa, ma, pb, mb, valid):
        ctx.save_for_backward(pa, ma, pb, mb, valid)
        ctx.set_materialize_grads(False)
        return primal

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return (None,) * 6
        pa, ma, pb, mb, valid = ctx.saved_tensors
        with fp32(g):
            # ma is z (its own pool is pb), mb is a (its own pool is pa).
            dma = (_cross_pool_feature_vjp(pb, pa, mb, g, valid)
                   if ctx.needs_input_grad[2] else None)
            dmb = (_cross_pool_feature_vjp(pa, pb, ma, g, valid)
                   if ctx.needs_input_grad[4] else None)
        return None, None, dma, None, dmb, None


def attach_geometry_cross_pool_feature_vjp(score, pa, ma, pb, mb, *, valid):
    """Attach the complete actual private mean/softmax/contraction VJP.

    ma/mb are transposed, already zero-invalid original features, and
    pa/pb are their opposite private masked-mean softmaxes. No independent
    probability inputs are supported here. EC-239/244 primal and tangent
    remain untouched. The explicit logit VJP utility remains available
    for that narrower independent boundary.
    """
    ad = torch.autograd.forward_ad
    primal, tangent = ad.unpack_dual(score)
    args = tuple(ad.unpack_dual(v).primal for v in (pa, ma, pb, mb))
    if torch.is_grad_enabled() and (args[1].requires_grad or args[3].requires_grad):
        mask = torch.broadcast_to(valid, primal.shape)
        primal = _GeometryCrossPoolFeatureVJP.apply(primal.detach(), *args, mask)
    return ad.make_dual(primal, tangent) if tangent is not None else primal
