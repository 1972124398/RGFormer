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
                         fp32_weighted_sum as _weighted_message_sum)
from .geometry import EPS
from .numeric_contract import require_fp32_scalar
from .neighborhood import (Neighborhood, PreparedNeighborhood, ContinuousGeometry)


def _bottleneck(out_dim: int, cfg: dict) -> int:
    explicit = cfg["bottleneck_dim"]
    return explicit if explicit is not None else max(1, math.floor(out_dim * cfg["bottleneck_ratio"]))


class DynamicEdgeMLP(nn.Module):
    """Original affine parameters for [v_i, v_j-v_i, eta].

    Split only the first Linear into three terms; no independently learned
    substitute projections. Project the actual center and source banks
    once per scale per layer, before gathering edges. Weight subtraction
    and the affine sum are FP32, even inside BF16 autocast.
    """
    def __init__(self, dim: int, hidden_dims: Sequence[int], *, act, dropout):
        super().__init__()
        self.dim = dim
        self.mlp = MLP(2 * dim + 5, hidden_dims, 1, act=act, dropout=dropout)

    def project_points(self, v: torch.Tensor, *, centers: torch.Tensor | None = None):
        first = self.mlp.first
        with fp32(v):
            w1, w2, _ = first.weight.float().split((self.dim, self.dim, 5), dim=1)
            wdiff = w1 - w2
        # The two banks can have different token capacities. GC supplies
        # its already masked, explicitly mapped anchor bank; CGC and
        # same-set GC use v for both. Project each bank once, in the
        # current feature autocast dtype, outside query-chunk replay.
        return F.linear(v if centers is None else centers, wdiff), F.linear(v, w2)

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
    the native masked_fill gradient. A strided result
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


class _GCUnweightedMean(torch.autograd.Function):
    """FP32 valid-edge mean without overflow from an unnormalized sum.

    Rejected messages must already be zero. Only potentially overflowing
    channels are scaled by a power of two before accumulation. Ordinary
    channels keep the original FP32 summation and tiny values. The exact
    linear VJP divides the upstream by the real count directly, avoiding
    a transient overflow in the reverse of the rescaling operations.
    Count and the numerical scale are not learned; no message tensor or
    extra edge graph is saved by this reduction.
    """
    @staticmethod
    def forward(ctx, messages, count):
        with fp32(messages):
            values = messages.float()
            n = count.to(dtype=torch.float32).clamp_min(1.)
            low, high = torch.aminmax(values, dim=-2, keepdim=True)
            magnitude = torch.maximum(-low, high)
            # Leave a factor of two of headroom for finite accumulation.
            risk = magnitude >= (torch.finfo(torch.float32).max * 0.5 / n).unsqueeze(-2)
            divisor = torch.where(risk, torch.exp2(n.log2().ceil()).unsqueeze(-2),
                                  1.)
            result = (values / divisor).sum(dim=-2) / (n / divisor.squeeze(-2))
        ctx.save_for_backward(n)
        ctx.message_shape = messages.shape
        return result

    @staticmethod
    def backward(ctx, grad_output):
        (n,) = ctx.saved_tensors
        with fp32(grad_output):
            grad = (grad_output.float() / n).unsqueeze(-2)
        return grad.expand(ctx.message_shape), None


def _gc_unweighted_mean(messages: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    return _GCUnweightedMean.apply(messages, count)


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
        # Convert the maximum-K feature prefix once. All scales share
        # these FP32 operands; only the scale-specific difference and
        # learned kernel/position/weight are constructed per scale.
        center = center_v[:, :, start:end].float()
        neighbor = gather_tokens(v, indices).float()
        messages, validity, stats = [], [], []
        means = [] if self.include_unweighted_mean else None
        scale_geometry = geometry.iter_message_geometry(prepared, start, end, max_k)
        for (eta, radial), scale, static, (left_bank, right_bank) in zip(
                scale_geometry, self.scales, prepared.scales, projected):
            length = static.mask.shape[-1]
            mask = static.mask[:, start:end]
            m = scale.message(center, neighbor[..., :length, :], eta,
                              valid=mask, _eta_masked=True)
            left = left_bank[:, :, start:end, None, :]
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
                    means.append(_gc_unweighted_mean(m, count[:, None]))
            # The exact static count also determines scale validity. Do not
            # reduce the neighbor mask again for every GC layer/group.
            validity.append(count.squeeze(-1) > 0)
            stats.append(static.stats[:, start:end])

        valid_scale = torch.stack(validity, dim=-1)  # [B,Q,S]
        has_scale = valid_scale.any(dim=-1)          # [B,Q]
        # One concatenation supplies the gate and a read-only view of its
        # scale messages, in original configured order (including repeats).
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

    def forward(self, features: torch.Tensor, geometry: Neighborhood, *, message_chunk: int,
                checkpoint_chunks: bool = False):
        if message_chunk < 1:
            raise ValueError("message_chunk must be positive")
        x, ungrouped = _as_grouped(features, self.in_dim)
        if (x.shape[0] != geometry.source_mask.shape[0]
                or x.shape[-2] != geometry.source_mask.shape[1]
                or x.device != geometry.source_mask.device):
            raise ValueError("GC features do not match source geometry or device")
        prepared = self.prepare(geometry, message_chunk)
        v = zero_invalid(self.source(zero_invalid(x, geometry.source_mask)), geometry.source_mask)
        # A padding anchor's safe index zero may be a real source token.
        # It must not enter the scale gate or the final output projection.
        center_v = (v if geometry.identity_centers else
                    zero_invalid(gather_tokens(v, geometry.center_indices), geometry.anchor_mask))
        # Each left bank is aligned to the target capacity, each right
        # bank to the source capacity. The same-set path needs neither
        # an identity gather nor a second masked feature bank. Keep the
        # live projections outside anchor-chunk checkpoints.
        projected = tuple(scale.weight.project_points(
            v, centers=None if geometry.identity_centers else center_v)
                          for scale in self.scales)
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


def _cgc_weighted_messages(bias: torch.Tensor, squared_distance: torch.Tensor,
                           messages: torch.Tensor) -> torch.Tensor:
    """All-key CGC aggregation in ordinary FP32 (DESIGN §3.5).

    Bias [B,G,Q,K] is learned independently per group; the squared
    normalized distance [B,Q,K] is live geometry shared over groups.
    The key-axis softmax includes self and coincident tokens. There is
    no discrete neighbor mask, extra epsilon, or detached geometry.
    """
    with fp32(bias):
        logits = bias.float() - squared_distance[:, None].float()
        weights = fp32_softmax(logits, dim=-1)
        return _weighted_message_sum(weights, messages)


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
                messages.append(_cgc_weighted_messages(bias, squared_distance, m))
            # The gate sees the center and all per-scale aggregates in
            # configured order. Reuse its input as a read-only scale bank,
            # rather than allocating a second stack of the same messages.
            center = center.float()
            gate_input = torch.cat((center, *messages), dim=-1)
            scale_values = gate_input[..., self.bottleneck_dim:].unflatten(
                -1, (len(self.scales), self.bottleneck_dim))
            logits = self.scale_gate(gate_input)
            with fp32(v):
                alpha = fp32_softmax(logits, dim=-1)
                fused = _weighted_message_sum(alpha, scale_values)
            outputs.append(self.out(torch.cat((center, fused), dim=-1)))
        result = torch.cat(outputs, dim=-2)
        return result[:, 0] if ungrouped else result
