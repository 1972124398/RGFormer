"""Geometry EMA for observation GC and structure CGC (DESIGN §3.3).

A convolution factory builds the correct per-group geometry operator.
Both paths share one geometry object; no learned tensors or pooled
statistics are retained across calls. Independent group parameters are
registered separately; pooling and gating remain batched over groups.
"""
from __future__ import annotations

import torch
from torch import nn

from ._softmax_contraction import (attach_geometry_cross_pool_feature_vjp,
                                   joint_softmax_contraction_sum)
from .components import (MLP, fp32, fp32_complementary_gate_fusion,
                         fp32_gate_affine, fp32_softmax, masked_mean, zero_invalid)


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
            # Pool probabilities are shared across all real tokens of a
            # group. Treat channels as the item axis and tokens as the
            # feature axis, so the shared reduction also computes the
            # probability VJP across tokens without expanding probabilities
            # to [B,G,M,C/G]. Recover selected sums of the two original
            # cross-branch dots before the learned gate affine sees them.
            score = joint_softmax_contraction_sum(
                a_logits, a_pool, z.transpose(-2, -1),
                z_logits, z_pool, a.transpose(-2, -1),
                valid=mask[:, None, :])
            # The two probabilities are private to these contractions.
            # Reverse both private pools directly to their actual masked
            # features: keep the mean divisor and opposite direct term
            # in the selected joint recovery, with the primal/JVP intact.
            score = attach_geometry_cross_pool_feature_vjp(
                score, a_pool, z.transpose(-2, -1),
                z_pool, a.transpose(-2, -1),
                valid=mask[:, None, :])
            # The affine also recovers exceptional per-group parameter
            # contractions across the actual batch and token axes.
            logits = fp32_gate_affine(score, self.gate_scale.float()[None, :, None],
                                      self.gate_bias.float()[None, :, None],
                                      valid=mask[:, None, :])
            # Keep the stored sigmoid/complement and direct branch
            # derivatives. Recover the joint local gate JVP and logit
            # VJP before the intermediate contraction loses range.
            fused = fp32_complementary_gate_fusion(
                logits, a, z, valid=mask[:, None, :])
        return zero_invalid(self.out(fused.transpose(1, 2).reshape(b, m, c)), mask)
