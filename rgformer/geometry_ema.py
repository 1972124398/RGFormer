"""Geometry EMA for observation GC and structure CGC (DESIGN §3.3).

A convolution factory builds the correct per-group geometry operator.
Both paths share one geometry object; no learned tensors or pooled
statistics are retained across calls. Independent group parameters are
registered separately; pooling and gating remain batched over groups.
"""
from __future__ import annotations

import torch
from torch import nn

from ._precision import fp32
from .components import MLP, zero_invalid, zero_masked_mean


class GeometryEMA(nn.Module):
    def __init__(self, dim: int, groups: int, cfg: dict, conv_factory):
        super().__init__()
        self.enabled = cfg["enabled"]
        self.groups = groups
        if not self.enabled:
            return
        if groups < 1 or dim % groups:
            raise ValueError("EMA groups must divide residual channels")
        self.group_dim = dim // groups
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
            # Channel distributions are computed independently for each
            # group over its valid tokens. Cross the two branches: A's
            # distribution scores B, and B's distribution scores A.
            count = mask.sum(dim=-1)[:, None, None]
            a_pool = zero_masked_mean(a, count).softmax(dim=-1)
            z_pool = zero_masked_mean(z, count).softmax(dim=-1)
            score = ((z * a_pool.unsqueeze(-2)).sum(dim=-1)
                     + (a * z_pool.unsqueeze(-2)).sum(dim=-1))
            # Group-specific learned scalars broadcast over batch/tokens,
            # even when both geometry and pointwise weights are shared.
            scale = self.gate_scale.float()[None, :, None]
            bias = self.gate_bias.float()[None, :, None]
            gate = torch.sigmoid(scale * score + bias).unsqueeze(-1)
            fused = (1.0 - gate) * a + gate * z
        return zero_invalid(self.out(fused.transpose(1, 2).reshape(b, m, c)), mask)
