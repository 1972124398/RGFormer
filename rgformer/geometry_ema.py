"""Geometry EMA for observation GC and structure CGC (DESIGN §3.3).

A convolution factory builds the correct per-group geometry operator.
Both paths share one geometry object; no learned tensors or pooled
statistics are retained across calls. Independent group parameters are
registered separately; pooling and gating remain batched over groups.
"""
from __future__ import annotations

import torch
from torch import nn

from ._softmax_contraction import (
    attach_geometry_cross_pool_feature_vjp, joint_cross_pool_fusion_feature_vjp,
    joint_softmax_contraction_sum, repair_geometry_ema_gate_feature_vjp,
)
from ._fp32_words import (
    _carry_product_digits, _fp32_word_integer, _radix_magnitude,
    _round_fp32_radix, _unsigned_radix_product,
)
from ._precision import fp32
from .components import (
    MLP, _complementary_gate_logit_vjp, _gate_affine_broadcast_vjp,
    _gate_slope_product_digits, _product_row_digits, _SelectedGradientValues,
    _stored_fp32_nonzero, _WEIGHTED_REPAIR_ITEMS,
    fp32_complementary_gate_fusion, fp32_gate_affine, fp32_softmax,
    learned_gate_sigmoid, masked_mean, zero_invalid,
)


@torch.no_grad()
def _gate_parameter_values(logits, a, z, g, factor, active, groups):
    """Selected group contractions before the per-token logit VJP rounds.

    Each token contributes its exact stored two-dot difference, times
    the EC-242 stored slope factors, optionally times the stored score.
    Use one common signed radix bank per group for both slope regimes.
    Channel products, token rows and the integer workspace are bounded;
    no [B,G,T,C,limbs] tensor or host-side numeric reduction is formed.
    """
    values = logits.new_empty(groups.numel())
    tokens, channels = logits.shape[-1], a.shape[-1]
    row_chunk = min(1024, max(1, _WEIGHTED_REPAIR_ITEMS // max(1, channels)))
    # Four tail factors and an optional score give units 2**-894 or
    # 2**-1043. The 44/54-limb banks have ample signed carry space for
    # full-range FP32 products and the int64-bounded reduction axes.
    extra = int(factor is not None)
    unit = -894 - 149 * extra
    width = 44 + 10 * extra
    banks = (g, z, g, -a)
    mask30 = (1 << 30) - 1
    for i in range(groups.numel()):
        group = groups[i:i+1]
        selected = active.index_select(1, group).reshape(-1).nonzero(as_tuple=True)[0]
        total = torch.zeros((1, width), device=logits.device, dtype=torch.int64)
        for start in range(0, selected.numel(), row_chunk):
            rows = selected[start:start+row_chunk]
            ix = (rows // tokens, group.expand_as(rows), rows % tokens)
            dots, _ = _product_row_digits(banks, ix, channels, logits.device)
            x = logits[ix]
            tail = x.abs() > 160.
            for power, use_tail in ((2, False), (4, True)):
                chosen = (tail if use_tail else ~tail).nonzero(as_tuple=True)[0]
                if not chosen.numel():
                    continue
                digits = _gate_slope_product_digits(dots[chosen], x[chosen], power)
                if factor is not None:
                    word = factor[ix][chosen].contiguous().view(torch.int32).to(torch.int64)
                    magnitude, negative = _radix_magnitude(digits)
                    magnitude = _unsigned_radix_product(magnitude, _fp32_word_integer(word))
                    digits = torch.where((negative ^ (word < 0))[:, None],
                                         -magnitude, magnitude)
                # Align the two slope representations to the same unit.
                # Split shifted digits *before* summing rows: summing
                # 1024 shifted 58-bit limbs directly would overflow int64.
                limb, shift = divmod(149 * (4 - power), 30)
                n = digits.shape[-1]
                if shift:
                    shifted = digits << shift
                    total[:, limb:limb+n].add_((shifted & mask30).sum(0))
                    total[:, limb+1:limb+n+1].add_((shifted >> 30).sum(0))
                else:
                    total[:, :n].add_(digits.sum(0))
                _carry_product_digits(total)
        values[i:i+1] = _round_fp32_radix(total, unit)
    return values


def _geometry_ema_gate_parameter_vjp(dl, logits, a, z, g, score, valid,
                                     scale_shape, bias_shape, *,
                                     need_scale, need_bias):
    """Keep EC-243's live parameter VJP and repair only risky group values.

    A finite but unrepresentable per-token logit derivative need not be
    unrepresentable after multiplication by score or summing over tokens.
    Conversely, separately rounded normal logit derivatives can erase a
    small cross-token residual. Work from the original stored operands
    for those groups. Genuine nonfinite sources and active invalid rows
    retain the existing arithmetic, and true final overflow stays Inf.
    Geometry EMA's parameter layout is [1,G,1], shared across B and T.
    """
    ds = db = None
    if need_scale:
        ds = _gate_affine_broadcast_vjp(
            (dl * score).sum_to_size(scale_shape), dl, score, scale_shape, valid)
    if need_bias:
        db = _gate_affine_broadcast_vjp(
            dl.sum_to_size(bias_shape), dl, None, bias_shape, valid)
    if not dl.numel() or not a.shape[-1] or not (need_scale or need_bias):
        return ds, db
    repairs = []
    with torch.no_grad():
        ad = torch.autograd.forward_ad
        d, x, aa, zz, gg, ss = (
            ad.unpack_dual(v).primal.detach().resolve_neg()
            for v in (dl, logits, a, z, g, score))
        support = _stored_fp32_nonzero(gg) & (
            _stored_fp32_nonzero(aa) | _stored_fp32_nonzero(zz))
        # Equal stored features have zero exact difference, even when
        # their separate products are enormous. Signed zero is inactive.
        active = (support & (aa.view(torch.int32) != zz.view(torch.int32))).any(-1)
        finite = (torch.isfinite(x) & torch.isfinite(aa).all(-1)
                  & torch.isfinite(zz).all(-1) & torch.isfinite(gg).all(-1))
        good = (finite & ~(~valid & support.any(-1))).all(dim=(0, 2))
        dw = d.view(torch.int32) & 0x7fffffff
        local_risk = active & ((dw < 0x01000000) | (dw >= 0x7f7fffbf))
        for ordinary, factor in ((ds, ss), (db, None)):
            if ordinary is None:
                repairs.append(None)
                continue
            group_good = good
            terms = d
            if factor is not None:
                group_good = group_good & torch.isfinite(factor).all(dim=(0, 2))
                terms = d * factor
            total = ad.unpack_dual(ordinary).primal.detach().resolve_neg().reshape(-1)
            absolute = terms.abs().sum(dim=(0, 2))
            word = total.view(torch.int32) & 0x7fffffff
            risky = (local_risk.any(dim=(0, 2)) | ~torch.isfinite(absolute)
                     | (word < 0x01000000) | (word >= 0x7f7fffbf)
                     | (total.abs() <= absolute * (2. ** -18)))
            groups = (group_good & active.any(dim=(0, 2)) & risky).nonzero(as_tuple=True)[0]
            if groups.numel():
                values = _gate_parameter_values(x, aa, zz, gg, factor, active, groups)
                repairs.append((groups, values))
            else:
                repairs.append(None)
    # Keep the actual analytic graph, including ordinary mixed AD.
    def attach(ordinary, repair):
        if repair is None:
            return ordinary
        ids, values = repair
        return _SelectedGradientValues.apply(
            ordinary.reshape(-1), ids, values).reshape(ordinary.shape)
    return attach(ds, repairs[0]), attach(db, repairs[1])


class _GeometryEMAFusedFeatureVJP(torch.autograd.Function):
    """Reverse the complete private Geometry EMA gate at one feature boundary.

    Only this composite backward reaches the source features and learned
    gate scalars. The original fused primal, its analytic forward direction,
    both pooled softmaxes and the stored affine/sigmoid are left untouched.
    Prevent the *intermediate* pool VJP and complementary direct VJP from
    being separately rounded before they meet at A and B. EC-248 also
    retains the stored affine scale and logit VJP separately for this
    recovery, avoiding premature score-gradient range loss. EC-249
    extends the gate parameter reductions to retain the unrounded
    channel contraction and sigmoid slope across batch/token sums.
    EC-250 extends that earlier boundary to the actual feature VJPs.
    """

    @staticmethod
    def forward(ctx, fused, a, z, pa, pb, score, logits, scale, bias, valid):
        ctx.save_for_backward(a, z, pa, pb, score, logits, scale, valid)
        ctx.scale_shape = scale.shape
        ctx.bias_shape = bias.shape
        ctx.set_materialize_grads(False)
        return fused

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return (None,) * 10
        a, z, pa, pb, score, logits, scale, valid = ctx.saved_tensors
        with fp32(g):
            dl = _complementary_gate_logit_vjp(logits, a, z, g, valid)
            da = dz = dscale = dbias = None
            if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
                gate = learned_gate_sigmoid(logits)
                upstream = g.transpose(-2, -1)
                def feature_vjp(p, q, messages, coefficient):
                    # Keep the ordinary EC-248 path and live graph.
                    # EC-250 additionally spans the earlier rounding
                    # of the channel-dot/sigmoid local logit VJP.
                    ordinary = joint_cross_pool_fusion_feature_vjp(
                        p, q, messages, dl, upstream, coefficient, valid,
                        gate_scale=scale)
                    return repair_geometry_ema_gate_feature_vjp(
                        ordinary, p, q, messages, dl, logits, a, z, g,
                        coefficient, valid, scale).transpose(-2, -1)

                if ctx.needs_input_grad[1]:
                    da = feature_vjp(pa, pb, z.transpose(-2, -1),
                                     (1. - gate).unsqueeze(-2))
                if ctx.needs_input_grad[2]:
                    dz = feature_vjp(pb, pa, a.transpose(-2, -1),
                                     gate.unsqueeze(-2))
            # Preserve the live score/logit graph and EC-243 ordinary
            # parameter contractions; only exceptional group values span
            # the earlier channel-dot/sigmoid rounding boundary.
            dscale, dbias = _geometry_ema_gate_parameter_vjp(
                dl, logits, a, z, g, score, valid,
                ctx.scale_shape, ctx.bias_shape,
                need_scale=ctx.needs_input_grad[7],
                need_bias=ctx.needs_input_grad[8])
        # No gradient is sent through fused: that would reintroduce the
        # two independent feature paths and duplicate gate parameter VJPs.
        return None, da, dz, None, None, None, None, dscale, dbias, None


def _attach_geometry_ema_fused_feature_vjp(fused, a, z, pa, pb,
                                           score, logits, scale, bias, valid):
    ad = torch.autograd.forward_ad
    primal, tangent = ad.unpack_dual(fused)
    args = tuple(ad.unpack_dual(x).primal for x in (
        a, z, pa, pb, score, logits, scale, bias))
    if torch.is_grad_enabled() and any(args[i].requires_grad for i in (0, 1, 6, 7)):
        primal = _GeometryEMAFusedFeatureVJP.apply(
            primal, *args, torch.broadcast_to(valid, logits.shape))
    return ad.make_dual(primal, tangent) if tangent is not None else primal


class GeometryEMA(nn.Module):
    def __init__(self, dim: int, groups: int, cfg: dict, conv_factory):
        super().__init__()
        self.enabled = cfg["enabled"]
        self.groups = groups
        if groups < 1 or dim % groups:
            raise ValueError("EMA groups must divide residual channels")
        self.group_dim = dim // groups
        if not self.enabled:
            return
        self.shared = cfg["share_group_weights"]
        banks = 1 if self.shared else groups
        self.pointwise = nn.ModuleList(
            MLP(self.group_dim, cfg["pointwise_hidden_dims"], self.group_dim)
            for _ in range(banks))
        self.geometry = nn.ModuleList(nn.ModuleList(
            conv_factory(self.group_dim) for _ in range(cfg["geometry_conv_layers"]))
            for _ in range(banks))
        self.gate_scale = nn.Parameter(torch.full((groups,), float(cfg["gate_scale_init"])))
        self.gate_bias = nn.Parameter(torch.full((groups,), float(cfg["gate_bias_init"])))
        self.out = nn.Linear(dim, dim)

    @staticmethod
    def _convolve(x, layers, geometry, message_chunk, checkpoint_chunks):
        for layer in layers:
            # Only the static observation GRC caller opts into the GC
            # chunk policy. Continuous CGC retains its existing interface
            # and layer-local differentiable geometry checkpointing.
            if checkpoint_chunks:
                x = layer(x, geometry, message_chunk=message_chunk,
                          checkpoint_chunks=True)
            else:
                x = layer(x, geometry, message_chunk=message_chunk)
        return x

    def forward(self, x, mask, geometry, *, message_chunk: int,
                checkpoint_chunks: bool = False):
        if not self.enabled:
            return x
        b, m, c = x.shape
        grouped = zero_invalid(x, mask).reshape(b, m, self.groups, self.group_dim).transpose(1, 2)
        if self.shared:
            a = self.pointwise[0](grouped, valid=mask[:, None, :])
            z = self._convolve(grouped, self.geometry[0], geometry, message_chunk,
                               checkpoint_chunks)
        else:
            a = torch.stack([layer(grouped[:, g], valid=mask)
                             for g, layer in enumerate(self.pointwise)], dim=1)
            z = torch.stack([self._convolve(grouped[:, g], layers, geometry, message_chunk,
                                           checkpoint_chunks)
                             for g, layers in enumerate(self.geometry)], dim=1)
        with fp32(x):
            a = zero_invalid(a.float(), mask)
            z = zero_invalid(z.float(), mask)
            a_logits = masked_mean(a, mask)
            z_logits = masked_mean(z, mask)
            a_pool = fp32_softmax(a_logits, dim=-1)
            z_pool = fp32_softmax(z_logits, dim=-1)
            # The original stored score and its live analytic JVP remain.
            score = joint_softmax_contraction_sum(
                a_logits, a_pool, z.transpose(-2, -1),
                z_logits, z_pool, a.transpose(-2, -1),
                valid=mask[:, None, :])
            score = attach_geometry_cross_pool_feature_vjp(
                score, a_pool, z.transpose(-2, -1),
                z_pool, a.transpose(-2, -1),
                valid=mask[:, None, :])
            scale = self.gate_scale.float()[None, :, None]
            bias = self.gate_bias.float()[None, :, None]
            logits = fp32_gate_affine(score, scale, bias,
                                      valid=mask[:, None, :])
            fused = fp32_complementary_gate_fusion(
                logits, a, z, valid=mask[:, None, :])
            # EC-247 owns all feature/parameter reverse paths at this
            # point; keep live original producers for normal high-order
            # gradients and simply replace the complete local VJP.
            fused = _attach_geometry_ema_fused_feature_vjp(
                fused, a, z, a_pool, z_pool, score, logits, scale, bias,
                mask[:, None, :])
        return zero_invalid(self.out(fused.transpose(1, 2).reshape(b, m, c)), mask)
