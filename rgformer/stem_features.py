"""Shared learnable point features for the complete-observation Stem.

DESIGN §2.3 C/D: one FP32 Linear--GELU--Linear for all real records,
evaluated on the parameter device. The same explicit-parameter function
is shared by the bounded reduction forward and blockwise parameter VJP.
There is no learned state on the CPU observation or its static layout.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from ._precision import fp32
from .measurement import current_encoding
from .stem_geometry import GeometryBlock, SpatialObservation, _DEFAULT_POINT_CHUNK


class PointFeatureBlock(NamedTuple):
    """Actual learned rows and the metadata needed for sparse reduction.

    features: FP32 [B',C] on the parameter device.
    group_indices/work_indices: int64 [B'] on that device, retaining
    the descriptor's row order. first_leaf + group_indices gives the
    global leaf; leaf_counts[ group_indices ] gives the COMPLETE leaf
    count, not the current block's intersection length.
    source_indices remains a read-only CPU view of the real member bank
    for provenance, never a second all-record device index.
    """

    features: torch.Tensor
    first_leaf: int
    group_indices: torch.Tensor
    leaf_counts: torch.Tensor
    work_indices: torch.Tensor
    source_indices: torch.Tensor


def learn_point_block(
    geometry: GeometryBlock,
    weight1: torch.Tensor, bias1: torch.Tensor,
    weight2: torch.Tensor, bias2: torch.Tensor,
) -> PointFeatureBlock:
    """Evaluate the exact shared point MLP on one real descriptor block.

    The four parameters are explicit tensor operands, not a captured
    Module or a copied parameter bank. Ordinary autograd for one block
    is preserved, so the same function can run without a graph during
    reduction or with a local graph during parameter-VJP replay.
    The caller owns grad mode and the current matmul-precision policy.
    In particular, retaining the graph of every block is NOT the
    bounded training backward specified in DESIGN §2.3 E.
    """
    device = weight1.device
    if any(p.device != device or p.dtype != torch.float32
           for p in (weight1, bias1, weight2, bias2)):
        raise ValueError("stem point MLP requires FP32 parameters on one device")

    # Geometry has already been constructed in FP64 on the CPU and
    # packed to FP32 by SpatialObservation. Upload only this actual
    # descriptor and the local reduction indices. Blocking copies
    # require no additional pinned-buffer or async lifetime contract.
    q = geometry.q.to(device=device)
    with fp32(weight1):
        h = F.linear(F.gelu(F.linear(q, weight1, bias1),
                            approximate="none"), weight2, bias2)
    # No clipping, sanitization, dropout, normalization or point
    # selection. Nonfinite learned values remain visible to the actual
    # reduction/training failure path.
    block = geometry.block
    span = block.span
    return PointFeatureBlock(
        h, span.first_leaf,
        block.group_indices.to(device=device),
        span.leaf_counts.to(device=device),
        block.work_indices.to(device=device),
        span.source_indices,
    )


def iter_point_features(
    observation: SpatialObservation,
    weight1: torch.Tensor, bias1: torch.Tensor,
    weight2: torch.Tensor, bias2: torch.Tensor,
    *, point_chunk: int = _DEFAULT_POINT_CHUNK,
) -> Iterator[PointFeatureBlock]:
    """Consume every actual observation row with the same four parameters.

    No prefetch, concatenation or retained collection of features.
    The consumer must reduce/replay and release each result before
    requesting the next. The underlying geometry iterator releases
    its CPU block temporaries when advanced. Grad/autocast contexts
    are not held open across a yield by this function.
    """
    for geometry in observation.iter_geometry_blocks(point_chunk):
        learned = learn_point_block(geometry, weight1, bias1, weight2, bias2)
        del geometry
        yield learned
        del learned


class PointFeatureMLP(nn.Module):
    """Own the one trainable 8 -> H -> C point transform.

    H and C come from stem.input_projection_dim and stem.dim.
    Register exactly two ordinary biased
    affines; the shared functional kernel is also the replay boundary.
    No per-leaf or per-block parameter copies are created.
    """

    def __init__(self, hidden_dim: int, out_dim: int):
        super().__init__()
        if (type(hidden_dim) is not int or hidden_dim < 1
                or type(out_dim) is not int or out_dim < 1):
            raise ValueError("stem point MLP widths must be positive integers")
        self.first = nn.Linear(8, hidden_dim, dtype=torch.float32)
        self.last = nn.Linear(hidden_dim, out_dim, dtype=torch.float32)

    def forward(self, geometry: GeometryBlock) -> PointFeatureBlock:
        return learn_point_block(geometry, self.first.weight, self.first.bias,
                                 self.last.weight, self.last.bias)

class PointReduction(NamedTuple):
    """Complete nonempty leaves in canonical order, on the parameter device.

    mean/peak are FP32 [J,C]. winner is int64 [J,C], storing the first
    canonical WORK position attaining each signed peak, not a source
    row or a position relative to a block. No raw-point padding.
    """

    mean: torch.Tensor
    peak: torch.Tensor
    winner: torch.Tensor


def _merge_point_block(sums: torch.Tensor, peaks: torch.Tensor,
                       winners: torch.Tensor, block: PointFeatureBlock,
                       record_count: int) -> None:
    """Reduce one actual intersection per local leaf and merge in place."""
    h = block.features
    groups = block.group_indices
    leaves = slice(block.first_leaf, block.first_leaf + len(block.leaf_counts))
    peak, winner = peaks[leaves], winners[leaves]

    # Sum actual FP32 learned rows in FP64, then divide ONCE after all
    # blocks. Repeated additions into an FP32 global mean drift on long
    # leaves; per-record division also rounds away representable weak
    # means. Even the sum of int64-max finite FP32 rows fits in FP64.
    # The promoted feature tile is temporary and dies before peak work.
    sums[leaves].index_add_(0, groups, h.to(torch.float64))

    # Expanded indices are views. Only the current block and intersected
    # leaves need peak candidates, never a full-observation feature bank.
    indices = groups[:, None].expand_as(h)
    local_peak = torch.full_like(peak, -torch.inf)
    local_peak.scatter_reduce_(0, indices, h, reduce="amax", include_self=True)
    candidates = torch.where(h == local_peak[groups],
                             block.work_indices[:, None], record_count)
    local_winner = torch.full_like(winner, record_count)
    local_winner.scatter_reduce_(0, indices, candidates, reduce="amin",
                                 include_self=True)

    # Explicit first-winner tie rule, including ties across block edges.
    # Keep the peak and its corresponding work index as one logical pair.
    replace = ((local_peak > peak)
               | ((local_peak == peak) & (local_winner < winner)))
    peak.copy_(torch.where(replace, local_peak, peak))
    winner.copy_(torch.where(replace, local_winner, winner))


@torch.no_grad()
def reduce_point_features(
    observation: SpatialObservation,
    weight1: torch.Tensor, bias1: torch.Tensor,
    weight2: torch.Tensor, bias2: torch.Tensor,
    *, point_chunk: int = _DEFAULT_POINT_CHUNK,
) -> PointReduction:
    """Compute the complete-leaf mean, signed max and first winner.

    This is the graph-free forward kernel for the explicit parameter VJP
    boundary. It intentionally does not supply point-MLP gradients on
    its own. It is also usable directly for inference or frozen points.
    Only one learned block and [J,C] global reduction states persist
    during the scan. Mean sums are FP64; published moments remain FP32.
    Nonfinite computed features or reductions fail;
    no sentinel, repaired feature or missing record reaches fusion.
    """
    device = weight1.device
    n = len(observation.partition.members)
    j = len(observation.partition.anchor_indices)
    c = weight2.shape[0]
    observer = current_encoding()
    records = blocks = largest_block = 0
    with fp32(weight1):
        sums = torch.zeros((j, c), device=device, dtype=torch.float64)
        peak = torch.full((j, c), -torch.inf, device=device, dtype=torch.float32)
        winner = torch.full((j, c), n, device=device, dtype=torch.int64)

        # Track failures on-device, including a nonfinite feature that
        # might otherwise be hidden by a later peak. Check once after
        # the scan rather than synchronizing the GPU for every block.
        finite = torch.ones((), dtype=torch.bool, device=device)
        for block in iter_point_features(
                observation, weight1, bias1, weight2, bias2,
                point_chunk=point_chunk):
            finite.logical_and_(torch.isfinite(block.features).all())
            _merge_point_block(sums, peak, winner, block, n)
            if observer is not None:
                size = block.features.shape[0]
                records += size
                blocks += 1
                largest_block = max(largest_block, size)
            del block
        counts = observation.partition.offsets.diff().to(device=device, dtype=torch.float64)
        sums.div_(counts[:, None])
        mean = sums.to(torch.float32)
        del sums, counts
        finite.logical_and_(torch.isfinite(mean).all())
        finite.logical_and_(torch.isfinite(peak).all())
        finite.logical_and_((winner < n).all())
        if not bool(finite.item()):
            raise FloatingPointError("non-finite stem point features or invalid leaf reduction")
    if observer is not None:
        observer.observe_point_aggregation(point_chunk=point_chunk, records=records,
                                           blocks=blocks, largest_block=largest_block)
    return PointReduction(mean, peak, winner)


def _matmul_policy(device: torch.device) -> tuple:
    """Capture the effective FP32 matrix policy without mutating globals.

    The runner owns compute.matmul_precision. PyTorch 2.10 also exposes
    backend-specific FP32 precision controls. Record the relevant backend
    settings as well, so a policy change between forward and backward
    cannot silently replay a different point transform.
    """
    common = (torch.get_float32_matmul_precision(), torch.backends.fp32_precision)
    if device.type == "cuda":
        return common + (torch.backends.cuda.matmul.fp32_precision,)
    if device.type == "cpu":
        return common + (torch.backends.mkldnn.enabled,
                         torch.backends.mkldnn.fp32_precision,
                         torch.backends.mkldnn.matmul.fp32_precision)
    return common


def _point_adjoint(block: PointFeatureBlock, winner: torch.Tensor,
                   grad_mean: torch.Tensor | None,
                   grad_peak: torch.Tensor | None) -> torch.Tensor:
    """Complete-record mean plus the saved first-winner max subgradient.

    The peak is signed and channel-specific. Never compare replayed
    feature values to a peak or recompute a winner in backward.
    """
    groups = block.group_indices
    leaves = slice(block.first_leaf, block.first_leaf + len(block.leaf_counts))
    if grad_mean is None:
        adjoint = torch.zeros_like(block.features)
    else:
        # Normalize once per intersected complete leaf, not per record.
        # FP64 division retains the actual int64 count at practical sizes;
        # the native point MLP VJP still consumes FP32 row adjoints.
        leaf_adjoint = (grad_mean[leaves].to(torch.float64)
                        / block.leaf_counts[:, None]).to(torch.float32)
        adjoint = leaf_adjoint[groups]
    if grad_peak is not None:
        selected = block.work_indices[:, None] == winner[leaves][groups]
        adjoint.add_(torch.where(selected, grad_peak[leaves][groups], 0.0))
    return adjoint


class _PointReductionVJP(torch.autograd.Function):
    """First-order, bounded replay of the shared point MLP and reduction.

    All real tensor operands, including immutable CPU geometry and the
    four trainable parameters, are explicit Function inputs. Only the
    observation, those parameters and [J,C] first winners are saved;
    no per-point descriptor/activation graph survives the forward.
    """

    @staticmethod
    def forward(ctx, xyz, members, offsets, anchors, radii, context,
                weight1, bias1, weight2, bias2, point_chunk):
        observation = SpatialObservation._from_bound_tensors(
            xyz, members, offsets, anchors, radii, context)
        ctx.point_chunk = point_chunk
        ctx.matmul_policy = _matmul_policy(weight1.device)
        ctx.set_materialize_grads(False)
        reduced = reduce_point_features(
            observation, weight1, bias1, weight2, bias2, point_chunk=point_chunk)
        ctx.save_for_backward(xyz, members, offsets, anchors, radii, context,
                              weight1, bias1, weight2, bias2, reduced.winner)
        return reduced.mean, reduced.peak

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_mean, grad_peak):
        # Accessing saved_tensors performs PyTorch's normal version checks
        # for ALL the original geometry and parameter tensors. Their
        # storage must remain read-only (including external NumPy aliases).
        (xyz, members, offsets, anchors, radii, context,
         weight1, bias1, weight2, bias2, winner) = ctx.saved_tensors
        if _matmul_policy(weight1.device) != ctx.matmul_policy:
            raise RuntimeError("stem point matmul policy changed between forward and backward")

        observation = SpatialObservation._from_bound_tensors(
            xyz, members, offsets, anchors, radii, context)
        # Use local leaves sharing the saved parameter values, not a second
        # trainable model. Only the parameters requested by this Function's
        # original input flags participate in the local VJP. Never call
        # backward() on them or modify the outer parameters' .grad.
        needs = ctx.needs_input_grad[6:10]
        replay = tuple(p.detach().requires_grad_(need) for p, need in
                       zip((weight1, bias1, weight2, bias2), needs))
        active = tuple(p for p, need in zip(replay, needs) if need)
        if not active:
            return (None,) * 11
        # Native per-block VJPs are FP32. Accumulate their parameter
        # contributions in FP64 so long replay scans do not repeatedly
        # round the running gradient; publish FP32 to the outer graph.
        totals = tuple(torch.zeros_like(p, dtype=torch.float64) for p in active)
        finite = torch.ones((), dtype=torch.bool, device=weight1.device)
        for upstream in (grad_mean, grad_peak):
            if upstream is not None:
                finite.logical_and_(torch.isfinite(upstream).all())
        del upstream

        # None is a genuinely unused output adjoint, not a missing point.
        # Rebuild exactly the forward block boundaries; the local graph is
        # consumed by autograd.grad and freed before requesting another
        # block. Cross-block parameter accumulation is graph-free FP64.
        with fp32(weight1), torch.enable_grad():
            for block in iter_point_features(
                    observation, *replay, point_chunk=ctx.point_chunk):
                with torch.no_grad():
                    adjoint = _point_adjoint(block, winner, grad_mean, grad_peak)
                    finite.logical_and_(torch.isfinite(block.features).all())
                    finite.logical_and_(torch.isfinite(adjoint).all())
                partials = torch.autograd.grad(
                    block.features, active, grad_outputs=adjoint,
                    retain_graph=False, create_graph=False)
                with torch.no_grad():
                    for total, partial in zip(totals, partials):
                        finite.logical_and_(torch.isfinite(partial).all())
                        total.add_(partial)
                del block, adjoint, partials, total, partial

        result = tuple(total.to(p.dtype) for total, p in zip(totals, active))
        del totals
        for gradient in result:
            finite.logical_and_(torch.isfinite(gradient).all())
        # One device-to-host check after the scan, just as in the forward
        # reduction. Nonfinite replay/adjoints/gradients are real failures,
        # not a reason to drop a block or return sanitized gradients.
        if not bool(finite.item()):
            raise FloatingPointError("non-finite stem point parameter VJP")
        accumulated = iter(result)
        gradients = tuple(next(accumulated) if need else None for need in needs)
        return (None,) * 6 + gradients + (None,)


def point_feature_moments(
    observation: SpatialObservation,
    weight1: torch.Tensor, bias1: torch.Tensor,
    weight2: torch.Tensor, bias2: torch.Tensor,
    *, point_chunk: int = _DEFAULT_POINT_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable complete-leaf mean/peak, or graph-free when possible.

    Use the same reduction kernel in training, frozen execution and
    inference. Only training with trainable point parameters needs saved
    replay state. The static observation is a read-only non-gradient
    input; only first-order parameter gradients are supported.
    """
    params = (weight1, bias1, weight2, bias2)
    if torch.is_grad_enabled() and any(p.requires_grad for p in params):
        return _PointReductionVJP.apply(
            observation.xyz, *observation.partition,
            observation.radii, observation.context, *params, point_chunk)
    reduced = reduce_point_features(observation, *params, point_chunk=point_chunk)
    return reduced.mean, reduced.peak


class LocalPointAggregation(nn.Module):
    """Complete-observation local features followed by one biased fusion.

    The point MLP and the [mean, peak, context] -> C affine own exactly
    one set of trainable parameters each. fuse() uses ordinary autograd
    and accepts mean/peak independently of the graph-free forward
    kernel so the explicit reduction VJP can supply their real adjoints.
    forward() uses the same graph-free reduction kernel for inference
    and frozen points, or its first-order bounded parameter VJP when
    gradients are needed. Fusion and downstream networks keep ordinary
    autograd, including their real upstream mean and peak adjoints.
    """

    def __init__(self, hidden_dim: int, out_dim: int):
        super().__init__()
        self.point_mlp = PointFeatureMLP(hidden_dim, out_dim)
        self.fusion = nn.Linear(2 * out_dim + 16, out_dim, dtype=torch.float32)

    def fuse(self, observation: SpatialObservation, mean: torch.Tensor,
             peak: torch.Tensor) -> torch.Tensor:
        """Return valid FP32 [J,C] tokens; no activation or padding."""
        weight, bias = self.fusion.weight, self.fusion.bias
        # Both moments must describe every leaf in the same canonical
        # order and use the actual configured feature width. A matching
        # total concatenation width alone does not establish this.
        shape = (observation.partition.anchor_indices.numel(), self.fusion.out_features)
        if mean.shape != shape or peak.shape != shape:
            raise ValueError("stem mean and peak must each have shape [valid leaves, channels]")
        if (weight.dtype != torch.float32 or bias.dtype != torch.float32
                or bias.device != weight.device
                or mean.dtype != torch.float32 or peak.dtype != torch.float32
                or mean.device != weight.device or peak.device != weight.device):
            raise ValueError("stem fusion requires FP32 operands on one device")
        context = observation.context.to(device=weight.device)
        with fp32(weight):
            tokens = self.fusion(torch.cat((mean, peak, context), dim=-1))
        with torch.no_grad():
            if not bool(torch.isfinite(tokens).all().item()):
                raise FloatingPointError("non-finite stem token fusion")
        return tokens

    def forward(self, observation: SpatialObservation, *,
                point_chunk: int = _DEFAULT_POINT_CHUNK) -> torch.Tensor:
        point = self.point_mlp
        mean, peak = point_feature_moments(
            observation, point.first.weight, point.first.bias,
            point.last.weight, point.last.bias, point_chunk=point_chunk)
        return self.fuse(observation, mean, peak)
