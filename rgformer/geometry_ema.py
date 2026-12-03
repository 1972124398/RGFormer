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
    joint_softmax_contraction_sum,
)
from .components import (
    MLP, _complementary_gate_logit_vjp, _gate_affine_broadcast_vjp, fp32,
    fp32_complementary_gate_fusion, fp32_gate_affine, fp32_softmax,
    learned_gate_sigmoid, masked_mean, zero_invalid,
)


class _GeometryEMAFusedFeatureVJP(torch.autograd.Function):
    """Reverse the complete private Geometry EMA gate at one feature boundary.

    Only this composite backward reaches the source features and learned
    gate scalars. The original fused primal, its analytic forward direction,
    both pooled softmaxes and the stored affine/sigmoid are left untouched.
    Prevent the *intermediate* pool VJP and complementary direct VJP from
    being separately rounded before they meet at A and B. EC-248 also
    retains the stored affine scale and logit VJP separately for this
    recovery, avoiding premature score-gradient range loss. Reuse the
    affine's existing stable batch/token parameter reductions verbatim.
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
                if ctx.needs_input_grad[1]:
                    da = joint_cross_pool_fusion_feature_vjp(
                        pa, pb, z.transpose(-2, -1), dl, upstream,
                        (1. - gate).unsqueeze(-2), valid,
                        gate_scale=scale).transpose(-2, -1)
                if ctx.needs_input_grad[2]:
                    dz = joint_cross_pool_fusion_feature_vjp(
                        pb, pa, a.transpose(-2, -1), dl, upstream,
                        gate.unsqueeze(-2), valid,
                        gate_scale=scale).transpose(-2, -1)
            # These are the same stored-operand parameter contractions as
            # _GateAffineVJP. score and logits retain their real live
            # feature graphs for mixed higher-order differentiation.
            if ctx.needs_input_grad[7]:
                native = (dl * score).sum_to_size(ctx.scale_shape)
                dscale = _gate_affine_broadcast_vjp(
                    native, dl, score, ctx.scale_shape, valid)
            if ctx.needs_input_grad[8]:
                native = dl.sum_to_size(ctx.bias_shape)
                dbias = _gate_affine_broadcast_vjp(
                    native, dl, None, ctx.bias_shape, valid)
        # No gradient is sent through fused: that would reintroduce the
        # two independent feature paths and duplicate gate parameter VJPs.
        return None, da, dz, None, None, None, None, dscale, dbias, None


def _attach_geometry_ema_fused_feature_vjp(fused, a, z, pa, pb,
                                           score, logits, scale, bias, valid):
    ad = torch.autograd.forward_ad
    primal, tangent = ad.unpack_dual(fused)
    args = tuple(ad.unpack_dual(x).primal for x in (
        a, z, pa, pb, score, logits, scale, bias))
    if torch.is_grad_enabled() and (args[0].requires_grad or args[1].requires_grad):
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
