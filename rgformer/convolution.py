"""GC and CGC, DESIGN §3.2 and §3.5.

One implementation for ordinary features and shared-weight groups:
[B,M,C] or [B,G,M,C]. Geometry and static kernel/position messages are
computed once per scale/chunk and broadcast over G. Each group retains its
own dynamic weights, messages and scale gate. Learned tensors are never
cached between layer calls.
"""
from __future__ import annotations

from collections.abc import Sequence
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ._activation_checkpoint import checkpoint_allowed
from ._precision import fp32
from .components import (MLP, fp32_geometry_tanh, gather_tokens,
                         fp32_softmax, masked_softmax, zero_invalid,
                         zero_masked_mean, fp32_weighted_sum as _weighted_message_sum,
                         _product_row_digits, _accumulate_probability_mass_product,
                         _WEIGHTED_REPAIR_ITEMS, _stored_fp32_nonzero,
                          _softmax_jacobian_action)
from ._fp32_words import (_exact_four_term_sum, _carry_product_digits,
                          _round_scaled_fp32_radix)
from ._softmax_contraction import (
    _WideSoftmaxDirectionValues as _CGCWideDistanceDirectionValues,
    _WideSoftmaxMessageDirectionValues as _CGCWideMessageDirectionValues,
    _softmax_message_direction_risk as _cgc_normal_message_direction_risk,
    softmax_weighted_sum as _scale_gate_weighted_messages,
)
from .geometry import EPS
from .numeric_contract import require_fp32_scalar
from .measurement import geometry_phase
from .neighborhood import (Neighborhood, PreparedNeighborhood, ContinuousGeometry)


def _bottleneck(out_dim: int, cfg: dict) -> int:
    explicit = cfg["bottleneck_dim"]
    return explicit if explicit is not None else max(1, math.floor(out_dim * cfg["bottleneck_ratio"]))


class DynamicEdgeMLP(nn.Module):
    """Original affine parameters for [v_i, v_j-v_i, eta].

    Split only the first Linear into three terms; no independently learned
    substitute projections. Both projected point banks are computed once
    per scale per layer, before gathering edges. Weight subtraction and the
    affine sum are FP32, even inside BF16 autocast.
    """
    def __init__(self, dim: int, hidden_dims: Sequence[int], *, act, dropout):
        super().__init__()
        self.dim = dim
        self.mlp = MLP(2 * dim + 5, hidden_dims, 1, act=act, dropout=dropout)

    def project_points(self, v: torch.Tensor):
        first = self.mlp.first
        with fp32(v):
            w1, w2, _ = first.weight.float().split((self.dim, self.dim, 5), dim=1)
            wdiff = w1 - w2
        # Return point projections in the current feature autocast dtype.
        return F.linear(v, wdiff), F.linear(v, w2)

    def from_projections(self, left, right, eta, *, valid=None):
        """left [B,G,Q,1,H], right [B,G,Q or 1,K,H], eta [B,Q,K,5].

        GC supplies [B,1,Q,K] validity and already masked descriptors.
        The shared MLP continuation masks rejected edges before hidden
        activations and further affines, including the no-hidden case.
        CGC reads all pairs and supplies no mask.
        """
        first = self.mlp.first
        w3 = first.weight[:, 2*self.dim:]
        geometric = F.linear(eta, w3)
        with fp32(eta):
            first_value = (left.float() + right.float()
                           + geometric[:, None].float() + first.bias.float())
        return self.mlp.after_first(first_value, valid=valid).squeeze(-1)


def _mask_owned_edges(value: torch.Tensor, invalid: torch.Tensor) -> torch.Tensor:
    """Mask a freshly allocated arithmetic result before its first consumer.

    Subtraction, addcmul and multiplication do not save their *output*
    for backward. When contiguous, reuse that owned allocation and keep
    the native masked_fill VJP (and forward tangent). A strided result
    retains the old out-of-place mask and its layout. Never pass a view,
    a cached descriptor, or the result of an arbitrary learned module.
    """
    if value.is_contiguous():
        return value.masked_fill_(invalid, 0)
    return value.masked_fill(invalid, 0)


class _ScaleMessages(nn.Module):
    def __init__(self, dim, cfg, weight_hidden_dims):
        super().__init__()
        options = {"act": cfg["activation"], "dropout": cfg["dropout"]}
        self.kernel = MLP(5, cfg["kernel_hidden_dims"], dim, **options)
        self.position = MLP(5, cfg["position_hidden_dims"], dim, **options)
        self.weight = DynamicEdgeMLP(dim, weight_hidden_dims, **options)

    def message(self, center, neighbor, eta, *, valid=None, _eta_masked=False):
        # Spatial kernel and position branch are shared across groups;
        # keep the group dimension out of these learned edge MLPs.
        # GC's valid mask is [B,Q,K]; continuous CGC has no ignored pairs.
        # The production Neighborhood yields a descriptor already masked
        # with this exact scale's real-edge mask, including its live VJP.
        # Share it across the independent first affines instead of making
        # two identical five-channel copies. Other callers retain MLP's
        # defensive input mask; hidden and final masks are NEVER skipped.
        raw_kernel = self.kernel(eta, valid=valid, _input_masked=_eta_masked)
        position = self.position(eta, valid=valid, _input_masked=_eta_masked)
        with fp32(eta):
            kernel = fp32_geometry_tanh(raw_kernel)[:, None]
            neighbor = neighbor.float()
            center = center.float()[..., None, :]
            difference = neighbor - center
            if valid is not None:
                # Subtraction itself has a constant Jacobian. Erase unused
                # differences immediately, before multiplying by the learned
                # kernel. A rejected neighbor or safe-index placeholder
                # can have a very different real feature from the anchor.
                difference = _mask_owned_edges(difference, ~valid[:, None, ..., None])
            # Native FP32 message: one shared kernel/position per edge,
            # broadcast across feature groups. addcmul avoids a separate
            # dense product allocation and keeps ordinary autograd paths
            # to both endpoints and both learned MLPs.
            return torch.addcmul(position.float()[:, None], kernel, difference)


def _as_grouped(x: torch.Tensor, channels: int):
    if x.ndim not in (3, 4) or x.shape[-1] != channels:
        raise ValueError("features must be [B,M,C] or [B,G,M,C] with configured channels")
    return (x[:, None], True) if x.ndim == 3 else (x, False)


def _normalize_gc_weights(weights: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Native FP32 normalization with the specified positive epsilon mass.

    Mask both sides of the division: invalid input weights do not contribute
    to the denominator, and invalid output lanes cannot feed its backward.
    The mask broadcasts over shared-weight feature groups.
    """
    with fp32(weights):
        safe = weights.float().masked_fill(~valid, 0.)
        denominator = EPS + safe.sum(dim=-1, keepdim=True)
        return (safe / denominator).masked_fill(~valid, 0.)


class GeometryConvolution(nn.Module):
    """True spatial multiscale GC. No residual/normalization inside GC.

    Source indices are always provided by Neighborhood, not inferred
    using nearest positions (coincident points can carry distinct features).
    """
    def __init__(self, in_dim: int, out_dim: int, neighbors: Sequence[int], cfg: dict):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.neighbors = tuple(neighbors)
        if not self.neighbors or min(self.neighbors) < 1:
            raise ValueError("GC requires positive configured neighbor counts")
        self.radius_factor = cfg["radius_factor"]
        self.use_eigenvalues = cfg["use_eigenvalues"]
        self.include_unweighted_mean = cfg["include_unweighted_mean"]
        d = self.bottleneck_dim = _bottleneck(out_dim, cfg)
        options = {"act": cfg["activation"], "dropout": cfg["dropout"]}
        self.source = nn.Linear(in_dim, d)
        self.scales = nn.ModuleList(_ScaleMessages(d, cfg, cfg["weight_hidden_dims"])
                                    for _ in self.neighbors)
        s = len(self.neighbors)
        self.statistics = MLP(s * (15 if self.use_eigenvalues else 12),
                              cfg["stats_hidden_dims"], d, **options)
        self.scale_gate = MLP((s + 1) * d, cfg["scale_gate_hidden_dims"], s, **options)
        self.out = nn.Linear((4 if self.include_unweighted_mean else 3) * d, out_dim)

    def prepare(self, geometry: Neighborhood, message_chunk: int) -> PreparedNeighborhood:
        return geometry.prepare(self.neighbors, radius_factor=self.radius_factor,
                                use_eigenvalues=self.use_eigenvalues, message_chunk=message_chunk)

    def _aggregate_chunk(self, v, center_v, projected, geometry, prepared,
                         start, end, max_k):
        """All scales, full neighbor prefixes and output for one anchor block."""
        indices = geometry.indices[:, start:end, :max_k]
        center = center_v[:, :, start:end]
        neighbor = gather_tokens(v, indices)
        center_idx = geometry.center_indices[:, start:end]
        messages, validity, stats = [], [], []
        means = [] if self.include_unweighted_mean else None
        scale_geometry = geometry.iter_message_geometry(prepared, start, end, max_k)
        for (eta, radial), scale, static, (left_bank, right_bank) in zip(
                scale_geometry, self.scales, prepared.scales, projected):
            length = static.mask.shape[-1]
            mask = static.mask[:, start:end]
            m = scale.message(center, neighbor[..., :length, :], eta,
                              valid=mask, _eta_masked=True)
            left = gather_tokens(left_bank, center_idx)[..., None, :]
            right = gather_tokens(right_bank, indices[..., :length])
            logits = scale.weight.from_projections(left, right, eta, valid=mask[:, None])
            with fp32(eta):
                valid_edge = mask[:, None]
                # Invalid values do not enter any reduction; in particular
                # the empty case has a finite denominator EPS.
                # The fresh message result is masked before either
                # reduction. The radial factor is exp(-0.5 * (d/r)^2),
                # computed from the same RMS-scaled geometry descriptor.
                m = _mask_owned_edges(m, ~valid_edge[..., None])
                w = radial[:, None] * torch.sigmoid(logits.float())
                # Equivalent to sum(w*m)/(EPS+sum(w)), without forming
                # an unnormalized numerator. All arithmetic and its
                # first derivatives use native FP32 operations.
                normalized = _normalize_gc_weights(w, valid_edge)
                messages.append(_weighted_message_sum(normalized, m))
                count = static.count[:, start:end]
                if means is not None:
                    means.append(zero_masked_mean(m, count[:, None]))
            # The exact static count also determines scale validity. Do not
            # reduce the neighbor mask again for every GC layer/group.
            validity.append(count.squeeze(-1) > 0)
            stats.append(static.stats[:, start:end])

        valid_scale = torch.stack(validity, dim=-1)  # [B,Q,S]
        has_scale = valid_scale.any(dim=-1)          # [B,Q]
        # One concatenation supplies the gate and a read-only view of its
        # scale messages, in original configured order (including repeats).
        center = center.float()
        gate_input = torch.cat((center, *messages), dim=-1)
        scale_values = gate_input[..., self.bottleneck_dim:].unflatten(
            -1, (len(self.scales), self.bottleneck_dim))
        # MLP masks input, hidden rows and final affine. In particular an
        # empty neighborhood gets neither a biased stats feature nor any
        # scale weight, but its center feature and W_o bias remain live.
        logits = self.scale_gate(gate_input, valid=has_scale[:, None])
        stat = self.statistics(torch.cat(stats, dim=-1), valid=has_scale)
        with fp32(v):
            alpha = masked_softmax(logits, valid_scale[:, None])
            fused = _weighted_message_sum(alpha, scale_values)
            stat = stat.float()[:, None].expand(-1, v.shape[1], -1, -1)
            parts = [center, fused, stat]
            if means is not None:
                # Reuse the *same* gate for the optional unweighted mean.
                parts.append(_weighted_message_sum(alpha, torch.stack(means, dim=-2)))
        y = self.out(torch.cat(parts, dim=-1))
        return zero_invalid(y, geometry.anchor_mask[:, start:end])

    @geometry_phase("gc")
    def forward(self, features: torch.Tensor, geometry: Neighborhood, *, message_chunk: int,
                checkpoint_chunks: bool = False):
        if message_chunk < 1:
            raise ValueError("message_chunk must be positive")
        x, ungrouped = _as_grouped(features, self.in_dim)
        if x.shape[0] != geometry.source_mask.shape[0] or x.shape[-2] != geometry.source_mask.shape[1]:
            raise ValueError("GC features do not match source geometry")
        prepared = self.prepare(geometry, message_chunk)
        v = zero_invalid(self.source(zero_invalid(x, geometry.source_mask)), geometry.source_mask)
        # A padding anchor's safe index zero may be a real source token.
        # It must not enter the scale gate or the final output projection.
        center_v = zero_invalid(gather_tokens(v, geometry.center_indices), geometry.anchor_mask)
        # One point-projection pair per scale, shared over anchor chunks.
        # These live point banks are inputs to each chunk's checkpoint;
        # do not recompute the banks separately for each anchor block.
        projected = tuple(scale.weight.project_points(v) for scale in self.scales)
        outputs = []
        max_k = max(self.neighbors)
        replay_chunks = checkpoint_allowed(checkpoint_chunks)
        for start in range(0, geometry.anchor_count, message_chunk):
            end = min(start + message_chunk, geometry.anchor_count)
            args = (v, center_v, projected, geometry, prepared,
                    start, end, max_k)
            if replay_chunks:
                outputs.append(checkpoint(self._aggregate_chunk, *args,
                                          use_reentrant=False, preserve_rng_state=True))
            else:
                outputs.append(self._aggregate_chunk(*args))
        result = torch.cat(outputs, dim=-2)
        return result[:, 0] if ungrouped else result


# The absolute spacing of FP32 scores at 2**8 is 2**-15. At larger
# common row offsets, rounding bias-distance before softmax can discard
# a meaningful part (or all) of a competing key's distance penalty.
# Preserve the native path for normal-scale rows.
_CGC_LOGIT_SHIFT_MIN = 2.**8
_CGC_LOGIT_REPAIR_ITEMS = 65536


class _CenteredCGCLogits(torch.autograd.Function):
    """Recover relative CGC log scores from the stored FP32 operands.

    Softmax is invariant to a common row offset. Select the *exact*
    maximum of the unrounded bias-distance scores, then round each
    difference from that maximum once. The reference is a numerical
    origin, not an additional learned term: VJP and JVP pass through the
    native bias-distance graph (including the shared geometry broadcast).
    """

    @staticmethod
    def forward(ctx, ordinary, rows, bias, distance):
        repaired = ordinary.clone()
        keys = ordinary.shape[-1]
        distance = distance.expand_as(ordinary)
        row_chunk = max(1, _CGC_LOGIT_REPAIR_ITEMS // keys)
        for start in range(0, rows.numel(), row_chunk):
            ix = torch.unravel_index(rows[start:start + row_chunk],
                                     ordinary.shape[:-1])
            high, b, d = ordinary[ix], bias[ix], distance[ix]
            # A learned nonfinite bias is not a numerical origin. Keep
            # the entire original row in that case. A finite bias with
            # +Inf distance is the original saturated distance kernel.
            finite_bias = torch.isfinite(b).all(-1, keepdim=True)
            ties = (high == high.amax(-1, keepdim=True)) & finite_bias
            # Rounding is monotonic; only equal *rounded* maxima can
            # conceal a different exact maximum. FastTwoSum, with the
            # larger-magnitude operand first, recovers the low word
            # without overflowing the finite top score. Isolate all
            # non-tied lanes before arithmetic, including -Inf scores.
            a = b.masked_fill(~ties, 0.)
            c = -d.masked_fill(~ties, 0.)
            h = high.masked_fill(~ties, 0.)
            a_first = a.abs() >= c.abs()
            large = torch.where(a_first, a, c)
            small = torch.where(a_first, c, a)
            low = small - (h - large)
            origin = low.masked_fill(~ties, -torch.inf).argmax(-1, keepdim=True)
            del a, c, h, a_first, large, small, low, ties
            b0 = b.gather(-1, origin).masked_fill(~finite_bias, 0.)
            d0 = d.gather(-1, origin).masked_fill(~finite_bias, 0.)

            # Recenter in the exact integer units of the four stored
            # terms, rather than subtracting an already-rounded score.
            # The exact origin matters: using an arbitrary tied key can
            # leave another huge common offset among the best keys.
            # Bound the integer workspace even if a legal row is wider
            # than the repair block. Row selection itself still uses a
            # complete key row, as required by the all-pairs kernel.
            key_chunk = max(1, _CGC_LOGIT_REPAIR_ITEMS // b.shape[0])
            for k in range(0, keys, key_chunk):
                stop = min(k + key_chunk, keys)
                bj, dj = b[:, k:stop], d[:, k:stop]
                finite = finite_bias & torch.isfinite(dj)
                terms = torch.stack((
                    bj.masked_fill(~finite, 0.),
                    -dj.masked_fill(~finite, 0.),
                    -b0.expand_as(bj),
                    d0.expand_as(dj)), dim=-1)
                value = _exact_four_term_sum(terms.reshape(-1, 4)).reshape_as(bj)
                value = value.masked_fill(~finite, -torch.inf)
                repaired[ix + (slice(k, stop),)] = torch.where(
                    finite_bias, value, high[:, k:stop])
        return repaired

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None

    @staticmethod
    def jvp(ctx, dordinary, _rows, _bias, _distance):
        return dordinary


def _cgc_log_weights(bias: torch.Tensor, squared_distance: torch.Tensor):
    """Stable FP32 CGC log weights before the existing native softmax.

    Bias is [B,G,Q,K]; squared_distance is [B,Q,K], shared over groups.
    Only large finite top-score rows need the relative-score repair.
    Genuine nonfinite learned biases / NaN scores keep native behavior;
    +Inf distance with finite bias remains a zero-probability key.
    The stored dynamic bias and stored squared distance themselves are
    not recomputed. Normal rows keep their original FP32 score bits.
    """
    distance = squared_distance[:, None]
    ordinary = -distance + bias
    with torch.no_grad():
        # no_grad does not disable forward AD; discrete selection uses
        # primal values only. A NaN or +Inf maximum is never repaired.
        top = ordinary.detach().amax(-1)
        selected = torch.isfinite(top) & (top.abs() >= _CGC_LOGIT_SHIFT_MIN)
        rows = selected.reshape(-1).nonzero(as_tuple=True)[0]
    if rows.numel() == 0:
        return ordinary
    return _CenteredCGCLogits.apply(ordinary, rows, bias.detach(), distance.detach())



class _CGCJointDirectionValues(torch.autograd.Function):
    """Joint finite bias/distance softmax direction, with live analytic AD.

    For stored probabilities p and the two stored directional banks b,d,
    use p_i * (sum(p_j)*(b_i-d_i) - sum(p_j*b_j) + sum(p_j*d_j)).
    Never materialize or round b_i-d_i before the competition reduction.
    The pairwise convention, also used by the shared softmax range repair,
    preserves invariance to either bank's common direction even when the
    stored probabilities do not sum to exactly one.
    """

    @staticmethod
    def forward(ctx, ordinary, p, db, dd):
        # dd is geometry-only [B,1,Q,K]; expand as a view over groups.
        negative_dd = (-dd).expand_as(p)
        dd = dd.expand_as(p)
        width = p.shape[-1]
        # A single nonzero bank already uses the existing softmax JVP.
        # Preserve genuine nonfinite propagation, including at p == 0.
        finite = (torch.isfinite(p) & torch.isfinite(db)
                  & torch.isfinite(dd)).all(-1)
        selected = (finite & _stored_fp32_nonzero(db).any(-1)
                    & _stored_fp32_nonzero(dd).any(-1))
        indices = selected.reshape(-1).nonzero(as_tuple=True)[0]
        repaired = ordinary.clone()
        if indices.numel() == 0:
            return repaired
        # The bit pattern of the least FP32 subnormal is a unit converter
        # for the integer accumulator, not a floating arithmetic operand.
        unit = p.new_ones((), dtype=torch.int32).view(torch.float32).expand_as(p)
        banks = (p, db, p, negative_dd)
        row_chunk = max(1, min(256, _WEIGHTED_REPAIR_ITEMS // width))
        for start in range(0, indices.numel(), row_chunk):
            ids = indices[start:start + row_chunk]
            ix = torch.unravel_index(ids, p.shape[:-1])
            dot, _ = _product_row_digits(banks, ix, width, p.device)
            _carry_product_digits(dot)
            mass, _ = _product_row_digits((p, unit), ix, width, p.device)
            _carry_product_digits(mass)
            # Nonnegative probabilities <=1, even an int64-sized row fits
            # in 8 limbs in units 2**-149. The signed dot uses 21 limbs in
            # units 2**-298, with headroom for both directional banks.
            mass = mass[:, :8]
            count = ids.numel()
            # Independently bound final per-lane integer scratch; a legal
            # key row can be wider than the shared product block budget.
            lane_chunk = max(1, 2048 // count)
            for k in range(0, width, lane_chunk):
                stop = min(k + lane_chunk, width)
                at = ix + (slice(k, stop),)
                size = stop - k
                residual = (-dot[:, None, :]).expand(-1, size, -1).reshape(
                    -1, dot.shape[-1]).clone()
                lane_mass = mass[:, None, :].expand(-1, size, -1).reshape(-1, 8)
                _accumulate_probability_mass_product(
                    residual, lane_mass, db[at].reshape(-1))
                _accumulate_probability_mass_product(
                    residual, lane_mass, -dd[at].reshape(-1))
                repaired[at] = _round_scaled_fp32_radix(
                    residual, p[at].reshape(-1), -298).reshape(count, size)
        return repaired

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None

    @staticmethod
    def jvp(ctx, dordinary, _dp, _db, _dd):
        return dordinary


class _CGCJointSoftmaxForwardAD(torch.autograd.Function):
    """Keep the original CGC probability graph; replace only the joint JVP."""

    @staticmethod
    def forward(ctx, probabilities, bias, squared_distance):
        ctx.save_for_forward(probabilities)
        ctx.set_materialize_grads(False)
        return probabilities.clone()

    @staticmethod
    def backward(ctx, grad_output):
        # All reverse gradients already flow through the original probability
        # graph (including bias-distance and the shared geometry broadcast).
        return grad_output, None, None

    @staticmethod
    def jvp(ctx, _dprobabilities, db, dd):
        (p,) = ctx.saved_tensors
        with fp32(p):
            # Both directions are present at the only production entry.
            # Keep the native analytic JVP graph for ordinary mixed AD.
            if db is None and dd is None:
                return torch.zeros_like(p)
            if db is None:
                return _softmax_jacobian_action(p, -dd[:, None].expand_as(p), -1)
            if dd is None:
                return _softmax_jacobian_action(p, db, -1)
            dd = dd[:, None]
            ordinary = _softmax_jacobian_action(p, -dd + db, -1)
            return _CGCJointDirectionValues.apply(
                ordinary, p.detach(), db.detach().resolve_neg(),
                dd.detach().resolve_neg())


def _cgc_softmax_weights(bias: torch.Tensor, squared_distance: torch.Tensor):
    """CGC learned bias minus squared distance, then existing FP32 softmax.

    Only simultaneous dual directions use the fused directional boundary.
    No new reverse-only graph, softmax primal, parameters, or persistent
    geometry state. Nonfinite source tangents remain outside exact recovery.
    """
    with fp32(bias):
        ad = torch.autograd.forward_ad
        b, db = ad.unpack_dual(bias)
        d, dd = ad.unpack_dual(squared_distance)
        if db is None or dd is None:
            return fp32_softmax(_cgc_log_weights(bias, squared_distance), dim=-1)
        probabilities = fp32_softmax(_cgc_log_weights(b, d), dim=-1)
        return _CGCJointSoftmaxForwardAD.apply(probabilities, bias, squared_distance)


# Allow for rounding of three local coordinate products, their reduction
# and the native directional score/softmax arithmetic. This is a risk
# selector, not an error bound or a promise of full-domain rounding.
_CGC_DISTANCE_DIRECTION_RISK = 2.0 ** -18


def _cgc_distance_direction_risk(p, ordinary, r, dr):
    """Find finite-distance rows with weak competition at local error scale.

    A finite rounded 2*dot(r,dr) can erase a weak term *before* the
    softmax removes a shared large direction. Test the original product
    magnitudes on keys with stored nonzero probability, not the already
    rounded distance derivative (which can itself be zero). A direction
    at zero probability contributes nothing to the pairwise action.
    Work in [B,Q,K,3] before broadcasting over independent groups.
    """
    supported = _stored_fp32_nonzero(p)
    active = (_stored_fp32_nonzero(r) & _stored_fp32_nonzero(dr)).any(-1)
    live = (active[:, None] & supported).any(-1)
    # May overflow/underflow even for finite stored factors. Overflow
    # is itself a candidate, and a stored nonzero product below the
    # normal range is a candidate even when native arithmetic flushes it.
    product_peak = (r.abs() * dr.abs()).amax(-1)
    peak = product_peak[:, None].masked_fill(~supported, 0.).amax(-1, keepdim=True)
    threshold = (peak * _CGC_DISTANCE_DIRECTION_RISK) * p
    near = (supported & (ordinary.abs() <= threshold)).any(-1)
    wide = (~torch.isfinite(peak) |
            (peak < torch.finfo(torch.float32).tiny)).squeeze(-1)
    return live & (near | wide | (~torch.isfinite(ordinary)).any(-1))


def _cgc_geometry_softmax_weights(bias, squared_distance, relative):
    """Actual CGC boundary with access to live, pre-square geometry factors.

    Keep the EC-230 probability/analytic direction graph intact.
    Recover from finite pre-square factors when the local JVP is
    nonfinite (EC-231), or a finite local JVP risks hiding weak
    probability competition at its rounding scale (EC-232).
    The public squared norm still returns its own FP32 derivative;
    neither its local overflow nor its rounding constrains this
    selected downstream action.
    """
    with fp32(bias):
        ad = torch.autograd.forward_ad
        result = _cgc_softmax_weights(bias, squared_distance)
        r, dr = ad.unpack_dual(relative)
        if dr is None:
            return result
        _, dd = ad.unpack_dual(squared_distance)
        if dd is None:
            return result
        probabilities, ordinary = ad.unpack_dual(result)
        if ordinary is None:
            return result
        b_primal, db = ad.unpack_dual(bias)
        with torch.no_grad():
            # Preserve the existing wide-distance domain and genuine
            # nonfinite-source propagation. Finite local distance
            # directions may also have lost a weak pre-square term.
            lost = (~torch.isfinite(dd)).any(-1)
            finite_geometry = (torch.isfinite(r) & torch.isfinite(dr)).all(-1).all(-1)
            eligible = (finite_geometry[:, None]
                        & torch.isfinite(probabilities).all(-1)
                        & torch.isfinite(b_primal).all(-1))
            if db is not None:
                eligible &= torch.isfinite(db).all(-1)
            risk = _cgc_distance_direction_risk(
                probabilities.detach(), ordinary.detach(),
                r.detach(), dr.detach())
            selected = eligible & (lost[:, None] | risk)
            rows = selected.reshape(-1).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return result
        b = (probabilities.new_zeros(()).expand_as(probabilities)
             if db is None else db.detach().resolve_neg())
        repaired = _CGCWideDistanceDirectionValues.apply(
            ordinary, probabilities.detach(), b,
            r.detach().resolve_neg(), dr.detach().resolve_neg(), rows)
        return ad.make_dual(probabilities, repaired)


def _cgc_weighted_messages(bias, squared_distance, relative, messages):
    """CGC's probability-to-message boundary, preserving its original primal.

    A genuine FP32 overflow at the exposed weight JVP need not overflow
    the weighted message sum. Conversely, a zero/subnormal stored weight
    JVP can hide a nonzero product with a large message (or lose the low
    word needed for a joint message direction). Even finite normal weight
    directions can lose a tail exposed by near-cancellation or a final
    message range boundary. Re-read the live score factors in these
    cases and round only after the full contraction.
    """
    with fp32(bias):
        ad = torch.autograd.forward_ad
        weights = _cgc_geometry_softmax_weights(bias, squared_distance, relative)
        result = _weighted_message_sum(weights, messages)
        p, dp = ad.unpack_dual(weights)
        if dp is None:
            return result
        primal, ordinary = ad.unpack_dual(result)
        if ordinary is None:
            return result
        b, db = ad.unpack_dual(bias)
        r, dr = ad.unpack_dual(relative)
        m, dm = ad.unpack_dual(messages)
        # Geometry and/or the actual bias direction must be available;
        # do not infer an upstream direction from a rounded local Inf.
        if dr is None and db is None:
            return result
        with torch.no_grad():
            wide = (~torch.isfinite(dp)).any(-1)
            # The exposed FP32 tangent may have already rounded to signed
            # zero, so inspect its storage rather than dp != 0. Only keys
            # with stored nonzero probability can participate in the
            # pairwise action. A genuinely absent source direction or
            # a single supported key cannot produce a hidden competition.
            supported = _stored_fp32_nonzero(p)
            tiny_lane = ((dp.detach().view(torch.int32) & 0x7fffffff)
                         < 0x00800000) & supported
            active = torch.zeros_like(supported)
            if db is not None:
                active |= _stored_fp32_nonzero(db)
            if dr is not None:
                active |= (_stored_fp32_nonzero(r)
                           & _stored_fp32_nonzero(dr)).any(-1)[:, None]
            active_competition = ((supported.sum(-1) > 1)
                                  & (active & supported).any(-1))
            tiny_competition = tiny_lane.any(-1) & active_competition
            range_risk = wide | tiny_competition
            eligible = ((range_risk | active_competition)
                        & torch.isfinite(p).all(-1)
                        & torch.isfinite(b).all(-1)
                        & torch.isfinite(r).all(-1).all(-1)[:, None])
            if dr is not None:
                eligible &= torch.isfinite(dr).all(-1).all(-1)[:, None]
            if db is not None:
                eligible &= torch.isfinite(db).all(-1)
            if not eligible.any():
                return result
            normal_rows = eligible & active_competition & ~range_risk
            selected = (eligible & range_risk)[..., None].expand_as(ordinary).clone()
            if normal_rows.any():
                # Only the selected channels enter the existing exact
                # 44-limb contraction; normal strong outputs are untouched.
                selected |= normal_rows[..., None] & _cgc_normal_message_direction_risk(
                    p, dp, m, dm, ordinary, supported)
            selected &= torch.isfinite(m).all(-2)
            if dm is not None:
                selected &= torch.isfinite(dm).all(-2)
        if not selected.any():
            return result
        db = (p.new_zeros(()).expand_as(p) if db is None else db.detach().resolve_neg())
        dr = (r.new_zeros(()).expand_as(r) if dr is None else dr.detach().resolve_neg())
        repaired = _CGCWideMessageDirectionValues.apply(
            ordinary, p.detach(), db, r.detach().resolve_neg(), dr,
            m.detach().resolve_neg(), None if dm is None else dm.detach().resolve_neg(),
            selected)
        return ad.make_dual(primal, repaired)


class ContinuousGeometryConvolution(nn.Module):
    """All-pairs differentiable continuous kernel, without discrete KNN.

    No observation-specific radius, eigenvalue, density or unweighted
    mean path is constructed. The geometry object can be shared by all
    CGCs using current-layer references U; replace it after reference update.
    """
    def __init__(self, in_dim: int, out_dim: int, kernel_scales: Sequence[float],
                 cfg: dict, bias_hidden_dims: Sequence[int]):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.kernel_scales = tuple(kernel_scales)
        if not self.kernel_scales:
            raise ValueError("CGC requires nonempty continuous kernel scales")
        for i, scale in enumerate(self.kernel_scales):
            require_fp32_scalar(scale, f"CGC kernel scale[{i}]", positive=True)
        d = self.bottleneck_dim = _bottleneck(out_dim, cfg)
        options = {"act": cfg["activation"], "dropout": cfg["dropout"]}
        self.source = nn.Linear(in_dim, d)
        self.scales = nn.ModuleList(_ScaleMessages(d, cfg, bias_hidden_dims)
                                    for _ in self.kernel_scales)
        self.scale_gate = MLP((len(self.scales) + 1) * d, cfg["scale_gate_hidden_dims"],
                              len(self.scales), **options)
        self.out = nn.Linear(2 * d, out_dim)

    @geometry_phase("cgc")
    def forward(self, features: torch.Tensor, geometry: ContinuousGeometry, *, message_chunk: int):
        if message_chunk < 1:
            raise ValueError("message_chunk must be positive")
        x, ungrouped = _as_grouped(features, self.in_dim)
        if x.shape[0] != geometry.references.shape[0] or x.shape[-2] != geometry.token_count:
            raise ValueError("CGC features do not match continuous references")
        v = self.source(x)
        projected = tuple(scale.weight.project_points(v) for scale in self.scales)
        outputs = []
        token_count = geometry.token_count
        # The same key bank serves every query block and every scale.
        # Geometry arrives as one live [B,Q,M,5] descriptor per scale,
        # independent of the feature group count.
        neighbor = v[:, :, None, :, :]
        for start in range(0, token_count, message_chunk):
            end = min(start + message_chunk, token_count)
            center = v[:, :, start:end]
            messages = []
            scale_geometry = geometry.iter_scale_geometry(start, end, self.kernel_scales)
            for (eta, squared_distance), scale, (left, right) in zip(
                    scale_geometry, self.scales, projected):
                m = scale.message(center, neighbor, eta)
                bias = scale.weight.from_projections(left[:, :, start:end, None],
                                                    right[:, :, None], eta)
                with fp32(eta):
                    messages.append(_cgc_weighted_messages(
                        bias.float(), squared_distance, eta[..., :3], m))
            logits = self.scale_gate(torch.cat((center.float(), *messages), dim=-1))
            with fp32(v):
                alpha = fp32_softmax(logits, dim=-1)
                fused = _scale_gate_weighted_messages(
                    logits, alpha, torch.stack(messages, dim=-2))
            outputs.append(self.out(torch.cat((center.float(), fused), dim=-1)))
        result = torch.cat(outputs, dim=-2)
        return result[:, 0] if ungrouped else result
