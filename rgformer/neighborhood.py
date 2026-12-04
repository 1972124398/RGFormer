"""FP32 real-space KNN and static geometry (DESIGN §3.2).

A Neighborhood belongs to ONE ordered source/anchor pair in one encoding,
not to a network layer or a persistent module. Query once at maximum K;
cache indices/distances, masks,
local scales and token statistics. Encoder-owned static same-set geometry
may additionally retain bounded FP32 message descriptors/radial factors.
Relative edge coordinates are reconstructed in bounded query chunks on
cache misses; learned edge quantities are never cached here.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
from typing import NamedTuple

import math

import torch

from ._precision import fp32
from .components import gather_tokens
from .geometry import EPS, spatial_norm

_DISTANCE_MODES = {
    "direct": "donot_use_mm_for_euclid_dist",
    "mm": "use_mm_for_euclid_dist",
    "auto": "use_mm_for_euclid_dist_if_necessary",
}


# Only the optional matrix-product backend needs a close-distance
# cancellation guard. Coordinate gathering for it is bounded separately
# from the configured query block; no [B,Q,M,3] difference bank is built.
_MM_DISTANCE_CHUNK = 65536


def _knn_distances(query, source, query_mask, source_mask, *, distance_mode):
    """FP32 cdist; correct ordinary close MM distances before selection.

    Direct is the default and uses exactly the native distance kernel.
    MM (including auto when cdist chooses MM) can lose a small positive
    separation or invent a nonzero distance for a coincident point.
    Re-evaluate only suspect valid pairs with an ordinary FP32 norm of
    the original coordinates. This guard is not an ordering tolerance
    or an exact-distance recovery scheme.
    """
    distance = torch.cdist(query, source, compute_mode=_DISTANCE_MODES[distance_mode])
    uses_mm = (distance_mode == "mm" or
               (distance_mode == "auto" and
                (query.shape[1] > 25 or source.shape[1] > 25)))
    if not uses_mm:
        return distance

    # Retain the conservative magnitude-relative guard for optional
    # reduced-precision matmul modes without changing global precision.
    factor = .01 if torch.get_float32_matmul_precision() == "highest" else .25
    qbound = query.abs().amax(dim=-1) * factor
    sbound = source.abs().amax(dim=-1) * factor
    near = ((distance <= qbound[..., None]) |
            (distance <= sbound[:, None, :]) |
            ~torch.isfinite(distance))
    near &= query_mask[..., None] & source_mask[:, None, :]

    distance = distance.contiguous()
    flat = distance.view(-1)
    queries, sources = query.shape[1], source.shape[1]
    # Compact at most one block of candidate slots at a time. Dense
    # coincident scans need no additional full int64 pair-index bank.
    near = near.reshape(-1)
    for start in range(0, near.numel(), _MM_DISTANCE_CHUNK):
        slots = near[start:start + _MM_DISTANCE_CHUNK].nonzero().flatten() + start
        if slots.numel():
            row, j = slots // sources, slots % sources
            b, i = row // queries, row % queries
            flat[slots] = spatial_norm(source[b, j] - query[b, i])
    return distance


@torch.no_grad()
def _query_knn_chunk(query, source, query_mask, source_mask, k, *, distance_mode):
    """Shared static KNN block for GC and cross-level interpolation.

    Inputs are sanitized FP32 coordinates. Check every real pair before
    topk, even outside K; invalid slots cannot hide a numerical failure.
    Native sorted topk supplies the maximum-K prefix, with no extra
    ordering for equal FP32 distances. Padding always has safe index 0
    and zero distance. The caller collects error flags across chunks.
    """
    with fp32(source):
        distance = _knn_distances(query, source, query_mask, source_mask,
                                  distance_mode=distance_mode)
        failed = (~torch.isfinite(distance) & source_mask[:, None, :] &
                  query_mask[..., None]).any()
        distance.masked_fill_(~source_mask[:, None, :], torch.inf)
        values, indices = distance.topk(k, dim=-1, largest=False, sorted=True)
        valid = (gather_tokens(source_mask[..., None], indices).squeeze(-1) &
                 query_mask[..., None])
        return (indices.masked_fill(~valid, 0), values.masked_fill(~valid, 0),
                valid, failed)


@dataclass(frozen=True)
class ScaleGeometry:
    key: tuple[int, float, bool]  # configured K, radius factor, eigenvalue mode
    radius: torch.Tensor          # [B]
    mask: torch.Tensor            # [B,M_dst,min(k,M_src)]
    rms: torch.Tensor             # [B,M_dst,1], empty -> EPS
    stats: torch.Tensor           # [B,M_dst,12 or 15], empty -> zero
    count: torch.Tensor           # [B,M_dst,1], exact valid neighbor count

    @property
    def k(self):
        return self.key[0]

    @property
    def valid(self):
        return self.count.squeeze(-1) > 0


@dataclass(frozen=True)
class PreparedNeighborhood:
    """Lightweight ordered scale selection, not another geometry cache."""

    scales: tuple[ScaleGeometry, ...]

    @property
    def local_gate_features(self):
        """Largest configured K: fraction, local RMS (EPS for empty)."""
        scale = max(self.scales, key=lambda s: s.k)
        return torch.cat((scale.stats[..., :1], scale.rms), dim=-1)


def _median_valid(values, valid):
    """Midpoint median of each sample's valid Kth distances.

    This reduction is over the complete anchor axis, never a message chunk.
    Empty samples have radius zero.
    """
    ordered = values.masked_fill(~valid, torch.inf).sort(dim=-1).values
    count = valid.sum(dim=-1)
    lo = ((count - 1).clamp_min(0) // 2).unsqueeze(-1)
    hi = (count // 2).unsqueeze(-1)
    a = ordered.gather(-1, lo).squeeze(-1)
    b = ordered.gather(-1, hi).squeeze(-1)
    # Replace infinities before arithmetic for all-empty rows.
    a = a.masked_fill(count == 0, 0)
    b = b.masked_fill(count == 0, 0)
    return a * 0.5 + b * 0.5


def _scale_statistics(delta, distance, mask, k, use_eigenvalues, *, count=None):
    """DESIGN §3.2: masked FP32 RMS and population covariance.

    Called inside disabled autocast, on one bounded anchor chunk.
    Mask before normalization/centering: even a radius-rejected real
    neighbor must not contribute to any of the moments.
    """
    valid = mask[..., None]
    if count is None:
        count = mask.sum(dim=-1, keepdim=True)
    denom = count.clamp_min(1).float()
    d = distance.masked_fill(~mask, 0)
    # RMS = ||d / sqrt(n)||_2. Dividing before the norm also avoids
    # accumulating the full unnormalized sum of squares.
    rms = torch.linalg.vector_norm(d / denom.sqrt(), dim=-1,
                                   keepdim=True).clamp_min(EPS)

    relative = delta.masked_fill(~valid, 0) / rms[..., None]
    mean = relative.sum(dim=-2) / denom
    centered = (relative - mean[..., None, :]).masked_fill(~valid, 0)
    xx, yy, zz = (centered.square().sum(dim=-2) / denom).unbind(dim=-1)
    x, y, z = centered.unbind(dim=-1)
    n = denom.squeeze(-1)
    # Three scalar reductions avoid a per-edge 3x3 outer-product bank
    # and keep geometry independent of the feature matmul precision.
    xy = (x * y).sum(dim=-1) / n
    xz = (x * z).sum(dim=-1) / n
    yz = (y * z).sum(dim=-1) / n
    moments = torch.stack((xx, yy, zz, xy, xz, yz, xx + yy + zz), dim=-1)
    stats = torch.cat((count.float() / k, rms, mean, moments), dim=-1)
    if use_eigenvalues:
        cov = torch.stack((xx, xy, xz, xy, yy, yz, xz, yz, zz), dim=-1)
        cov = cov.reshape(*xx.shape, 3, 3)
        stats = torch.cat((stats, torch.linalg.eigvalsh(cov)), dim=-1)
    return rms, stats.masked_fill(count == 0, 0)


# Budget for the coordinate-only message cache of one static same-set
# Neighborhood. Each cached edge has five FP32 descriptor values and
# one fixed radial factor. This is not a model capacity or VRAM limit.
_STATIC_MESSAGE_CACHE_ELEMENTS = 1048576


class Neighborhood:
    """One maximum-K query. Inputs [B,M,3] and [B,M] bool masks.

    center_indices maps every destination to its actual source identity,
    even for coincident source coordinates. Padding uses safe index zero.
    A later stage constructs a new Neighborhood for a different ordered
    point pair. Never retain this object across different samples.
    """
    def __init__(self, source_xyz, source_mask, anchor_xyz, anchor_mask,
                 center_indices, *, max_neighbors: int, query_chunk: int,
                 distance_mode: str = "direct", cache_static_messages: bool = False):
        if (source_xyz.ndim != 3 or source_xyz.shape[-1] != 3
                or anchor_xyz.ndim != 3 or anchor_xyz.shape[-1] != 3
                or anchor_xyz.shape[0] != source_xyz.shape[0]
                or source_mask.shape != source_xyz.shape[:2]
                or anchor_mask.shape != anchor_xyz.shape[:2]
                or center_indices.shape != anchor_mask.shape
                or source_mask.dtype != torch.bool or anchor_mask.dtype != torch.bool
                or center_indices.dtype != torch.long
                or source_xyz.shape[1] == 0 or anchor_xyz.shape[1] == 0):
            raise ValueError("invalid nonempty source/anchor geometry shapes or mask/index dtype")
        if max_neighbors < 1 or query_chunk < 1:
            raise ValueError("KNN capacity and chunk size must be positive")
        if distance_mode not in _DISTANCE_MODES:
            raise ValueError("unsupported KNN distance mode")
        self.source_mask = source_mask
        self.anchor_mask = anchor_mask
        self.center_indices = center_indices.masked_fill(~anchor_mask, 0)
        self.max_neighbors = max_neighbors
        self._scales: dict[tuple[int, float, bool], ScaleGeometry] = {}
        # The encoder constructs one static object per ordered anchor set.
        # Do not keep an autograd graph or cache across independent inputs.
        self._cache_static_messages = (
            cache_static_messages and _plain_geometry(source_xyz, anchor_xyz))
        self._message_geometry = {}
        self._message_elements = 0
        self._message_inference_mode = torch.is_inference_mode_enabled()
        with fp32(source_xyz):
            self.source_xyz = source_xyz.float().masked_fill(~source_mask[..., None], 0)
            self.anchor_xyz = anchor_xyz.float().masked_fill(~anchor_mask[..., None], 0)
            k = min(max_neighbors, source_xyz.shape[1])
            indices, distances, masks, numeric_errors = [], [], [], []
            for start in range(0, anchor_xyz.shape[1], query_chunk):
                end = min(start + query_chunk, anchor_xyz.shape[1])
                idx, d, valid, failed = _query_knn_chunk(
                    self.anchor_xyz[:, start:end], self.source_xyz,
                    anchor_mask[:, start:end], source_mask, k,
                    distance_mode=distance_mode)
                indices.append(idx)
                distances.append(d)
                masks.append(valid)
                numeric_errors.append(failed)
            if torch.stack(numeric_errors).any().item():
                raise FloatingPointError("non-finite FP32 KNN distance")
            self.indices = torch.cat(indices, dim=1)
            self.distances = torch.cat(distances, dim=1)
            self.valid = torch.cat(masks, dim=1)

    @classmethod
    def same_set(cls, xyz, mask, *, max_neighbors, query_chunk, distance_mode="direct",
                 cache_static_messages=False):
        idx = torch.arange(xyz.shape[1], device=xyz.device).expand(xyz.shape[0], -1)
        return cls(xyz, mask, xyz, mask, idx, max_neighbors=max_neighbors,
                   query_chunk=query_chunk, distance_mode=distance_mode,
                   cache_static_messages=cache_static_messages)

    @property
    def anchor_count(self):
        return self.anchor_xyz.shape[1]

    def raw_edges(self, start: int, end: int, k: int | None = None):
        """Shared raw coordinates/distances for all scale prefixes in a chunk."""
        k = self.indices.shape[-1] if k is None else min(k, self.indices.shape[-1])
        idx = self.indices[:, start:end, :k]
        valid = self.valid[:, start:end, :k]
        with fp32(self.source_xyz):
            delta = (gather_tokens(self.source_xyz, idx)
                     - self.anchor_xyz[:, start:end, None, :])
            # The subtraction owns its storage; no consumer has saved it yet.
            # A strided result retains the old mask's output layout for norm.
            if delta.is_contiguous():
                delta.masked_fill_(~valid[..., None], 0)
            else:
                delta = delta.masked_fill(~valid[..., None], 0)
            distance = spatial_norm(delta)
        return idx, delta, distance, valid

    def iter_message_geometry(self, prepared: PreparedNeighborhood, start: int,
                              end: int, max_k: int):
        """Yield each scale's original descriptor and fixed radial factor.

        Reuse only static coordinates of the same owned Neighborhood and
        scale object (including its prepared mask/RMS). Cache misses share
        one raw-edge pass at the configured maximum K. The budget covers
        actual retained arrays; excess or nonstatic consumers stream as
        before, without changing the requested scales or chunk sizes.
        """
        cache = (self._cache_static_messages and
                 torch.is_inference_mode_enabled() == self._message_inference_mode)
        delta = distance = None
        for static in prepared.scales:
            length = static.mask.shape[-1]
            # A fixed scale prefix is independent of the other scales in
            # this GC. Reuse it across overlapping scale selections, even
            # when their maximum K differs. Do not accept foreign metadata.
            key = (static.key, start, end)
            reusable = cache and self._scales.get(static.key) is static
            pair = self._message_geometry.get(key) if reusable else None
            if pair is None:
                if delta is None:
                    _, delta, distance, _ = self.raw_edges(start, end, max_k)
                eta = observation_descriptor(delta[..., :length, :],
                                             distance[..., :length],
                                             static.mask[:, start:end],
                                             static.rms[:, start:end])
                with fp32(eta):
                    radial = torch.exp(-0.5 * eta[..., 3].square())
                pair = (eta, radial)
                elements = eta.numel() + radial.numel()
                if (reusable and _plain_geometry(eta, radial)
                        and self._message_elements + elements <= _STATIC_MESSAGE_CACHE_ELEMENTS):
                    self._message_geometry[key] = pair
                    self._message_elements += elements
            yield pair

    @torch.no_grad()
    def prepare(self, neighbors: Sequence[int], *, radius_factor: float,
                use_eigenvalues: bool, message_chunk: int) -> PreparedNeighborhood:
        """Reuse each matching static scale, even for overlapping K lists.

        Cache identity includes the configured K (density uses that K),
        radius factor and statistics mode, not chunk size or layer identity.
        Only missing scales need a shared raw-edge pass. The returned tuple
        retains the caller's scale order, including repeated K entries, so
        learned scale parameters and gate inputs remain independent.
        Observation geometry is static; no feature/continuous-U graph is
        cached here. All global radii precede the message chunks.
        """
        neighbors = tuple(neighbors)
        if (not neighbors or min(neighbors) < 1 or max(neighbors) > self.max_neighbors
                or not math.isfinite(radius_factor) or radius_factor <= 0 or message_chunk < 1):
            raise ValueError("invalid scale configuration or insufficient maximum K")
        keys = tuple((k, radius_factor, use_eigenvalues) for k in neighbors)
        missing = tuple(k for k in dict.fromkeys(keys) if k not in self._scales)
        if missing:
            with fp32(self.source_xyz):
                radii = []
                lengths = [min(k[0], self.indices.shape[-1]) for k in missing]
                for length in lengths:
                    valid = self.valid[..., :length]
                    count = valid.sum(dim=-1)
                    kth = self.distances[..., :length].gather(
                        -1, (count-1).clamp_min(0)[..., None]).squeeze(-1)
                    radii.append(_median_valid(kth, count > 0) * radius_factor)
                if not torch.stack([torch.isfinite(r).all() for r in radii]).all().item():
                    raise FloatingPointError("non-finite FP32 neighborhood radius")
                masks = [[] for _ in missing]
                scales = [[] for _ in missing]
                stats = [[] for _ in missing]
                counts = [[] for _ in missing]
                for start in range(0, self.anchor_count, message_chunk):
                    end = min(start + message_chunk, self.anchor_count)
                    _, delta, distance, valid = self.raw_edges(start, end, max(lengths))
                    for i, ((k, _, _), length, radius) in enumerate(zip(missing, lengths, radii)):
                        # Preserve the configured KNN distance at the inclusive
                        # radius boundary and exact selected relative geometry.
                        mask = (valid[..., :length] &
                                (self.distances[:, start:end, :length] <= radius[:, None, None]))
                        count = mask.sum(dim=-1, keepdim=True)
                        rms, stat = _scale_statistics(delta[..., :length, :],
                                                      distance[..., :length], mask, k,
                                                      use_eigenvalues, count=count)
                        masks[i].append(mask)
                        scales[i].append(rms)
                        stats[i].append(stat)
                        counts[i].append(count)
                # Publish only after all missing scales are complete. An
                # exception leaves previously prepared scales untouched.
                new_scales = {
                    scale_key: ScaleGeometry(scale_key, radius, torch.cat(m, dim=1),
                                             torch.cat(r, dim=1), torch.cat(s, dim=1),
                                             torch.cat(count, dim=1))
                    for scale_key, radius, m, r, s, count in zip(
                        missing, radii, masks, scales, stats, counts)
                }
                self._scales.update(new_scales)
        return PreparedNeighborhood(tuple(self._scales[k] for k in keys))


def _plain_geometry(*tensors):
    """No reverse graph or forward tangent may enter static scratch writes."""
    return all(not tensor.requires_grad
               and torch.autograd.forward_ad.unpack_dual(tensor).tangent is None
               for tensor in tensors)


def observation_descriptor(delta, distance, mask, rms):
    """FP32 [delta/r, d/r, log(r+EPS)], invalid edge descriptor zero.

    For the canonical static GC block, the five-channel allocation itself
    is the scratch space. The first four channels are isolated before
    division, including radius-rejected *real* neighbors. Live coordinates
    or RMS retain the original differentiable operands and divisions.
    """
    with fp32(delta):
        invalid = ~mask
        r = rms.float()[..., None]
        if (delta.shape == (*distance.shape, 3)
                and mask.shape == distance.shape
                and rms.shape == (*distance.shape[:-1], 1)
                and _plain_geometry(delta, distance, rms)):
            # These views are disjoint, are not published until complete,
            # and never alias the raw edges shared by other scales.
            eta = delta.new_empty((*distance.shape, 5), dtype=torch.float32)
            relative = eta[..., :3]
            relative.copy_(delta)
            relative.masked_fill_(invalid[..., None], 0)
            relative.div_(r)
            normalized_distance = eta[..., 3:4]
            normalized_distance.copy_(distance[..., None])
            normalized_distance.masked_fill_(invalid[..., None], 0)
            normalized_distance.div_(r)
            eta[..., 4:5].copy_((r + EPS).log().expand(*distance.shape, 1))
        else:
            # Mask operands before division: a zero final VJP alone is
            # insufficient to isolate NaN/Inf rejected edges from rms's VJP.
            delta = delta.float().masked_fill(invalid[..., None], 0)
            distance = distance.float().masked_fill(invalid, 0)
            eta = torch.cat((delta / r, distance[..., None] / r,
                             (r + EPS).log().expand(*distance.shape, 1)), dim=-1)
        # Both branches own their final storage. The final mask also
        # clears the log-scale channel for every excluded neighbor.
        if eta.is_contiguous():
            return eta.masked_fill_(invalid[..., None], 0)
        return eta.masked_fill(invalid[..., None], 0)


class ContinuousGeometry:
    """Current layer's continuous references; all keys, no KNN or detach.

    Standalone geometry has no cache of live coordinate tensors. A layer
    can supply its fixed radii once and reuse their FP32 scalar terms.
    """
    def __init__(self, references):
        if references.ndim != 3 or references.shape[-1] != 3 or references.shape[1] == 0:
            raise ValueError("continuous references must be [B,M,3], M >= 1")
        self.references = references.float()

    @property
    def token_count(self):
        return self.references.shape[1]

    def raw_edges(self, start, end):
        with fp32(self.references):
            # Key minus query, including self and coincident pairs. Native
            # vector_norm supplies the ordinary zero derivative at zero.
            delta = self.references[:, None, :, :] - self.references[:, start:end, None, :]
            return delta, torch.linalg.vector_norm(delta, dim=-1)

    def _scale_terms(self, scales):
        # One small fixed bank, independent of U and learned features.
        # Keep the configured scale order, even for repeated radii.
        with fp32(self.references):
            radii = self.references.new_tensor(scales, dtype=torch.float32)
            logs = (radii + EPS).log()
        return tuple(zip(radii.unbind(), logs.unbind()))

    @staticmethod
    def descriptor(delta, distance, scale):
        """FP32 eta and its squared normalized distance for one radius."""
        radius, log_radius = scale
        with fp32(delta):
            relative = delta / radius
            eta = torch.cat((relative, (distance / radius)[..., None],
                             log_radius.expand(*distance.shape, 1)), dim=-1)
            # Use the same normalized vector, not the rounded scalar norm
            # squared. Both eta and radial retain their ordinary U gradient.
            return eta, relative.square().sum(dim=-1)

    def _iter_geometry(self, start, end, scale_terms):
        delta, distance = self.raw_edges(start, end)
        for scale in scale_terms:
            # No autocast context is held across yield: the consuming
            # feature MLPs must still run in their configured autocast dtype.
            yield self.descriptor(delta, distance, scale)

    def iter_scale_geometry(self, start, end, scales):
        """Stream one raw-edge block and one FP32 descriptor per scale."""
        yield from self._iter_geometry(start, end, self._scale_terms(scales))


# Bound the visible FP32 eta + squared-distance arrays retained by one
# layer to 1 MiB, not the total autograd/allocator footprint or legal M.
_CONTINUOUS_GEOMETRY_CACHE_ELEMENTS = 262144


def _continuous_geometry_reusable(references, scales, *, reuse):
    return (reuse and references.shape[0] * references.shape[1]**2
            * len(scales) * 6 <= _CONTINUOUS_GEOMETRY_CACHE_ELEMENTS)


def _continuous_chunk_index(start, end, token_count, message_chunk):
    """Canonical layer partition; None denotes a streaming-only request."""
    if (message_chunk > 0 and 0 <= start < token_count
            and start % message_chunk == 0
            and end == min(start + message_chunk, token_count)):
        return start // message_chunk
    return None


class _LayerContinuousGeometry(ContinuousGeometry):
    """Bounded, live coordinate reuse for exactly one StructureLayer call.

    Stream large geometries, or keep each small configured block once
    across local, pre/post CGC and independent/shared EMA groups. Never
    cache learned messages, logits or weights. A new layer/replay owns a
    new bank built from its own current U.
    """
    def __init__(self, references, scales, message_chunk, *, reuse):
        super().__init__(references)
        self._scales = tuple(scales)
        self._message_chunk = message_chunk
        self._reuse = _continuous_geometry_reusable(
            references, self._scales, reuse=reuse)
        self._scale_geometry = {}
        self._fixed_terms = self._scale_terms(self._scales)
        self._grad_enabled = torch.is_grad_enabled()
        self._inference_mode = torch.is_inference_mode_enabled()

    def iter_scale_geometry(self, start, end, scales):
        scales = tuple(scales)
        # Only one fixed configuration and execution mode can consume
        # this layer's scalars and graph. Other requests remain stateless.
        if (scales != self._scales
                or torch.is_grad_enabled() != self._grad_enabled
                or torch.is_inference_mode_enabled() != self._inference_mode):
            yield from super().iter_scale_geometry(start, end, scales)
            return

        index = _continuous_chunk_index(
            start, end, self.token_count, self._message_chunk)
        if not self._reuse or index is None:
            yield from self._iter_geometry(start, end, self._fixed_terms)
            return

        key = (start, end)
        block = self._scale_geometry.get(key)
        if block is None:
            block = tuple(self._iter_geometry(start, end, self._fixed_terms))
            self._scale_geometry[key] = block
        yield from block

    def release_scale_geometry(self):
        self._scale_geometry.clear()
        self._reuse = False


class _PreparedContinuousGeometry(NamedTuple):
    """Immutable live block inputs for separate residual checkpoints.

    Owned by one layer graph. Replay can read but never populate or clear
    this bank; no learned feature or detached U is stored here.
    """
    references: torch.Tensor
    scales: tuple
    message_chunk: int
    chunks: tuple

    @property
    def token_count(self):
        return self.references.shape[1]

    def iter_scale_geometry(self, start, end, scales):
        scales = tuple(scales)
        index = _continuous_chunk_index(
            start, end, self.token_count, self.message_chunk)
        if scales == self.scales and index is not None:
            yield from self.chunks[index]
        else:
            yield from ContinuousGeometry(self.references).iter_scale_geometry(
                start, end, scales)


def _prepare_continuous_checkpoint_geometry(references, scales, message_chunk):
    """Build the budget-eligible immutable bank directly, once per layer.

    The geometry construction has its own non-reentrant checkpoint.
    No second lazy descriptor cache is populated while building the
    immutable output. Residuals consume that output as an explicit input.
    """
    scales = tuple(scales)
    geometry = ContinuousGeometry(references)
    terms = geometry._scale_terms(scales)
    chunks = tuple(
        tuple(geometry._iter_geometry(
            start, min(start + message_chunk, geometry.token_count), terms))
        for start in range(0, geometry.token_count, message_chunk))
    return _PreparedContinuousGeometry(geometry.references, scales,
                                       message_chunk, chunks)
