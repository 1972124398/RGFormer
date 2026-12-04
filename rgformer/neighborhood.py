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
from ._fp32_words import (add_words as _covariance_add_words,
                         sum_words as _covariance_sum_words)
from .geometry import (EPS, _mantissa_product_parts, _two_sum,
                       spatial_norm, _spatial_squared_norm)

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
    k: int
    radius: torch.Tensor          # [B]
    mask: torch.Tensor            # [B,M_dst,min(k,M_src)]
    rms: torch.Tensor             # [B,M_dst,1], empty -> EPS
    stats: torch.Tensor           # [B,M_dst,12 or 15], empty -> zero

    @property
    def valid(self):
        return self.mask.any(dim=-1)


@dataclass(frozen=True)
class PreparedNeighborhood:
    scales: tuple[ScaleGeometry, ...]

    @property
    def local_gate_features(self):
        """Largest configured K: fraction, local RMS (EPS for empty)."""
        scale = max(self.scales, key=lambda s: s.k)
        return torch.cat((scale.stats[..., :1], scale.rms), dim=-1)


def _median_valid(values, valid):
    """Per-row midpoint median; empty rows are zero, not +/-inf."""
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


# Limit temporary compensated edge rows independently of the caller's
# message chunk. One complete neighborhood is the minimum work unit.
_COVARIANCE_REPAIR_EDGES = 65536


def _covariance_product_words(ah, al, bh, bl):
    """Product of two two-word residuals in binary working coordinates."""
    high, low, exponent = _mantissa_product_parts(ah, bh)
    outer = exponent.clamp(-126, 126)
    high = torch.ldexp(torch.ldexp(high, exponent - outer), outer)
    low = torch.ldexp(torch.ldexp(low, exponent - outer), outer)
    # The subtraction tails are already small relative to their high
    # words. Their products correct the original rounded coordinate
    # subtraction, rather than merely the subsequently rounded products.
    return _covariance_add_words(high, low, ah * bl, al * bh + al * bl)


def _work_mean_with_cancellation_repair(work, denom):
    """Preserve a small signed GC mean after cancellation of FP32 edges.

    The normalized local mean is part of the learned 12/15-value descriptor,
    not just an intermediate for the population covariance. A regular FP32
    reduction can round the signed residue of opposing neighbors to zero (or
    to the wrong multiple of an ULP). Recompute only cancellation candidates
    by pairwise TwoSum in the *same binary units* used for covariance. This
    repairs the actual stored work coordinates, not lost input precision.
    """
    summed = work.sum(dim=-2)
    magnitude = work.abs().sum(dim=-2)
    band = 32 * torch.finfo(torch.float32).eps
    candidate = ((magnitude > 0) & torch.isfinite(magnitude) &
                 torch.isfinite(summed) & (summed.abs() <= magnitude * band))
    row, axis = torch.nonzero(candidate.reshape(-1, 3), as_tuple=True)
    if row.numel() == 0:
        return summed / denom

    k = work.shape[-2]
    coordinates = work.reshape(-1, k, 3)
    flat = summed.reshape(-1, 3).clone()
    # The compensated rows stay compact; a full-sized copy of the edge
    # coordinates is not retained for the repair. The absolute-sum candidate
    # selector above is still an ordinary temporary reduction.
    chunk = max(1, _COVARIANCE_REPAIR_EDGES // k)
    for start in range(0, row.numel(), chunk):
        r, a = row[start:start + chunk], axis[start:start + chunk]
        values = coordinates[r, :, a]
        high, low = _covariance_sum_words(values, torch.zeros_like(values))
        recovered = high + low
        flat[r, a] = torch.where(torch.isfinite(recovered), recovered, flat[r, a])
    return flat.reshape(summed.shape) / denom


def _cross_covariances(work, work_mean, centered, mask, denom, normalizer):
    """Three off-diagonal population moments, with local cancellation repair.

    Most rows use the original centered FP32 products and reduction.
    Near cancellation, compute the moment from the actual binary-unit
    coordinates using error-free subtraction and compensated products
    and sums. With a,b residuals about the *rounded* working mean and
    n valid edges, the exact population covariance in those units is

        (n * sum(a*b) - sum(a) * sum(b)) / n**2.

    The residual mean correction is applied before division, not by
    rounding each edge a second time. This retains genuine small signed
    cross-axis signals and avoids inventing a covariance on exactly
    symmetric data. Geometry is static; no feature or parameter graph,
    dense per-edge 3x3 matrix, or reduced-precision matmul is involved.
    """
    count = denom.squeeze(-1)
    divisor = normalizer.squeeze(-1)
    moments, candidates = [], []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        product = centered[..., i] * centered[..., j]
        total = product.sum(dim=-1)
        magnitude = product.abs().sum(dim=-1)
        moments.append((total / count) / divisor)
        # Only an actual nonzero sum of magnitudes with a small signed
        # residual is eligible. Empty/constant axes and ordinary moments
        # retain their original value. This is a selection band, not an
        # arbitrary-precision error bound for all input ranges.
        candidates.append((magnitude > 0) & torch.isfinite(magnitude)
                          & (total.abs() <= magnitude * (32 * torch.finfo(torch.float32).eps)))
    result = torch.stack(moments, dim=-1)
    rows, pairs = torch.stack(candidates, dim=-1).reshape(-1, 3).nonzero(as_tuple=True)
    if rows.numel() == 0:
        return result.unbind(-1)

    k = work.shape[-2]
    coordinates = work.reshape(-1, k, 3)
    means = work_mean.reshape(-1, 3)
    valid = mask.reshape(-1, k)
    counts = count.reshape(-1)
    divisors = divisor.reshape(-1)
    flat = result.reshape(-1, 3)
    chunk = max(1, _COVARIANCE_REPAIR_EDGES // k)
    for start in range(0, rows.numel(), chunk):
        row, pair = rows[start:start + chunk], pairs[start:start + chunk]
        i = (pair == 2).long()
        j = (pair != 0).long() + 1
        active = valid[row]
        a, at = _two_sum(coordinates[row, :, i], -means[row, i, None])
        b, bt = _two_sum(coordinates[row, :, j], -means[row, j, None])
        a, at = a.masked_fill(~active, 0), at.masked_fill(~active, 0)
        b, bt = b.masked_fill(~active, 0), bt.masked_fill(~active, 0)

        ph, pl = _covariance_product_words(a, at, b, bt)
        # The repair operates on finite normal principal products.
        # Do not claim reliable compensation of underflowed products or
        # nonfinite data; preserve the ordinary result for unsafe rows.
        normal = ((a == 0) | (b == 0) |
                  (ph.abs() >= torch.finfo(torch.float32).tiny))
        safe = (normal & torch.isfinite(ph) & torch.isfinite(pl)).all(dim=-1)
        ph, pl = _covariance_sum_words(ph, pl)
        ah, al = _covariance_sum_words(a, at)
        bh, bl = _covariance_sum_words(b, bt)

        n = counts[row]
        nh, nl = _covariance_product_words(ph, pl, n, torch.zeros_like(n))
        ch, cl = _covariance_product_words(ah, al, bh, bl)
        h, l = _covariance_add_words(nh, nl, -ch, -cl)
        recovered = (((h + l) / n) / n) / divisors[row]
        flat[row, pair] = torch.where(safe & torch.isfinite(recovered),
                                      recovered, flat[row, pair])
    return result.unbind(-1)


def _scale_statistics(delta, distance, mask, k, use_eigenvalues):
    """All operations are called inside disabled autocast.

    Invalid positions already have finite coordinates. Mask before divisions
    and covariance. vector_norm has a defined zero-gradient at zero.
    """
    valid = mask[..., None]
    count = mask.sum(dim=-1, keepdim=True)
    denom = count.clamp_min(1).float()
    # Compute RMS without first squaring/summing potentially large finite
    # distances. The ratio is at most one; multiplying by the largest
    # distance last cannot overflow for finite inputs. Empty/zero rows use
    # a safe divisor and retain the specified EPS floor.
    d = distance.masked_fill(~mask, 0)
    largest = d.amax(dim=-1, keepdim=True)
    safe = torch.where(largest > 0, largest, 1.0)
    ratio = (torch.linalg.vector_norm(d / safe, dim=-1, keepdim=True)
             / denom.sqrt()).clamp_max(1.0)
    rms = (largest * ratio).clamp_min(EPS)
    # Dividing every edge by an arbitrary RMS before centering can round
    # distinct, nearly equal coordinates to the same value. A second
    # centering pass cannot recover variation that is already gone.
    # Use one binary unit per anchor instead: ordinary FP32 coordinates
    # retain their significand while the working range stays comparable
    # to the RMS-normalized coordinates. Cap the exponent at 126 so both
    # the unit and its reciprocal remain normal FP32 values even near
    # the largest finite RMS. The remaining mantissa is in [1, 4).
    exponent = (torch.frexp(rms).exponent - 1).clamp_max(126)
    unit = torch.ldexp(torch.ones_like(rms), exponent)
    mantissa = rms / unit
    work = delta.masked_fill(~valid, 0) / unit[..., None]
    # The mean is a learned descriptor as well as the covariance center.
    # Retain small signed residues when opposing FP32 edges nearly cancel.
    work_mean = _work_mean_with_cancellation_repair(work, denom)
    mean = work_mean / mantissa
    centered = (work - work_mean[..., None, :]).masked_fill(~valid, 0)
    # Remove the rounding residual of the first mean in the same working
    # units, before the quadratic reduction. Padding is excluded twice.
    residual_mean = centered.sum(dim=-2) / denom
    centered = (centered - residual_mean[..., None, :]).masked_fill(~valid, 0)
    # Cov(delta / rms) = Cov(delta / unit) / (rms / unit)^2.
    # Apply the bounded, non-binary divisor once to each reduced moment,
    # not to individual edges. As in EC-77, independent scalar products
    # keep critical geometry out of reduced-precision feature matmul.
    normalizer = mantissa.square()
    diagonal = (centered.square().sum(dim=-2) / denom) / normalizer
    xy, xz, yz = _cross_covariances(work, work_mean, centered, mask, denom, normalizer)
    xx, yy, zz = diagonal.unbind(dim=-1)
    moments = torch.stack((xx, yy, zz, xy, xz, yz, xx + yy + zz), dim=-1)
    stats = torch.cat((count.float() / k, rms, mean, moments), dim=-1)
    if use_eigenvalues:
        # Reuse the *same* six moments in the symmetric eigensolver input.
        # No separate Gram product or eigenvalue clamping.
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
        self._prepared: dict[tuple, PreparedNeighborhood] = {}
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
        # ScaleGeometry instances are owned by _scales for the lifetime of
        # this Neighborhood, so their identity cannot be recycled here.
        # Restrict reuse to those instances, not arbitrary caller metadata.
        owned = {id(scale) for scale in self._scales.values()} if cache else ()
        delta = distance = None
        edge_count = min(max_k, self.indices.shape[-1])
        for static in prepared.scales:
            key = (id(static), start, end, edge_count)
            reusable = cache and id(static) in owned
            pair = self._message_geometry.get(key) if reusable else None
            if pair is None:
                if delta is None:
                    _, delta, distance, _ = self.raw_edges(start, end, max_k)
                length = static.mask.shape[-1]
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
        key = (neighbors, radius_factor, use_eigenvalues)
        if key in self._prepared:
            return self._prepared[key]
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
                for start in range(0, self.anchor_count, message_chunk):
                    end = min(start + message_chunk, self.anchor_count)
                    _, delta, distance, valid = self.raw_edges(start, end, max(lengths))
                    for i, ((k, _, _), length, radius) in enumerate(zip(missing, lengths, radii)):
                        # Preserve the configured KNN distance at the inclusive
                        # radius boundary and exact selected relative geometry.
                        mask = (valid[..., :length] &
                                (self.distances[:, start:end, :length] <= radius[:, None, None]))
                        rms, stat = _scale_statistics(delta[..., :length, :],
                                                      distance[..., :length], mask, k,
                                                      use_eigenvalues)
                        masks[i].append(mask)
                        scales[i].append(rms)
                        stats[i].append(stat)
                # Publish only after all missing scales are complete. An
                # exception leaves previously prepared scales untouched.
                new_scales = {
                    scale_key: ScaleGeometry(scale_key[0], radius, torch.cat(m, dim=1),
                                             torch.cat(r, dim=1), torch.cat(s, dim=1))
                    for scale_key, radius, m, r, s in zip(missing, radii, masks, scales, stats)
                }
                self._scales.update(new_scales)
        prepared = PreparedNeighborhood(tuple(self._scales[k] for k in keys))
        self._prepared[key] = prepared
        return prepared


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
        # Both branches own their final storage. Cat's backward needs its
        # input sizes, not the unmasked output. Keep this mask in the live
        # graph (including forward-mode AD), and preserve the old layout
        # if a nonstandard input memory format yields a strided cat.
        if eta.is_contiguous():
            return eta.masked_fill_(invalid[..., None], 0)
        return eta.masked_fill(invalid[..., None], 0)


class ContinuousGeometry:
    """Current layer's continuous references; all keys, no KNN or detach."""
    def __init__(self, references):
        if references.ndim != 3 or references.shape[-1] != 3 or references.shape[1] == 0:
            raise ValueError("continuous references must be [B,M,3], M >= 1")
        self.references = references.float()

    @property
    def token_count(self):
        return self.references.shape[1]

    def raw_edges(self, start, end):
        with fp32(self.references):
            delta = self.references[:, None, :, :] - self.references[:, start:end, None, :]
            return delta, spatial_norm(delta)

    def iter_scale_geometry(self, start, end, scales):
        """One raw-edge pass; yield FP32 descriptor and squared distance per scale."""
        delta, distance = self.raw_edges(start, end)
        for scale in scales:
            eta = self.descriptor(delta, distance, scale)
            # Compute the squared normalized displacement directly;
            # do not square the rounded scalar distance or detach U.
            yield eta, _spatial_squared_norm(eta[..., :3])

    @staticmethod
    def descriptor(delta, distance, scale):
        with fp32(delta):
            r = delta.new_tensor(scale)
            eta = torch.cat((delta / r, distance[..., None] / r,
                             (r + EPS).log().expand(*distance.shape, 1)), dim=-1)
            return eta

# Limit the visible FP32 geometry arrays retained by the layer-local
# reuse path to 1 MiB. This does not bound the actual autograd/allocator
# footprint and is not a limit on legal token counts or kernel scales.
_CONTINUOUS_GEOMETRY_CACHE_ELEMENTS = 262144


class _LayerContinuousGeometry(ContinuousGeometry):
    """Coordinate-only reuse for exactly one StructureLayer invocation.

    All consumers use the same live U, configured scales and query chunk
    partition. No learned features, bias, weights, or detached geometry
    are cached. A new layer call (including checkpoint replay) constructs
    a new instance. Standalone ContinuousGeometry deliberately remains
    stateless, since it can be reused by callers across separate graphs.
    """
    def __init__(self, references, scales, message_chunk, *, reuse):
        super().__init__(references)
        self._scales = tuple(scales)
        self._message_chunk = message_chunk
        elements = references.shape[0] * self.token_count**2 * len(self._scales) * 6
        self._reuse = reuse and elements <= _CONTINUOUS_GEOMETRY_CACHE_ELEMENTS
        self._scale_geometry = {}
        # The layer owns this object only until its reference update.
        # Record execution mode as well so an incidental different-mode
        # call cannot consume tensors from an incompatible graph.
        self._grad_enabled = torch.is_grad_enabled()
        self._inference_mode = torch.is_inference_mode_enabled()

    def iter_scale_geometry(self, start, end, scales):
        scales = tuple(scales)
        # Only the layer's configured partition participates in reuse.
        # A different scale list, mode, or partition follows the ordinary
        # streaming path without adding arbitrary cache entries.
        if (not self._reuse or scales != self._scales
                or self._message_chunk < 1
                or start < 0 or start % self._message_chunk != 0
                or start >= self.token_count
                or end != min(start + self._message_chunk, self.token_count)
                or torch.is_grad_enabled() != self._grad_enabled
                or torch.is_inference_mode_enabled() != self._inference_mode):
            yield from super().iter_scale_geometry(start, end, scales)
            return
        key = (start, end)
        geometry = self._scale_geometry.get(key)
        if geometry is None:
            # Publish only a complete tuple; retain the live FP32
            # reference graph and native distance gradients.
            geometry = tuple(super().iter_scale_geometry(start, end, scales))
            self._scale_geometry[key] = geometry
        yield from geometry

    def release_scale_geometry(self):
        self._scale_geometry.clear()
        self._reuse = False

class _PreparedContinuousGeometry(NamedTuple):
    """Immutable live geometry inputs for separate residual checkpoints.

    The tuple is owned by a single StructureLayer forward graph. Unlike
    the lazy layer cache, no checkpoint consumer can publish or clear its
    entries during replay. The original differentiable reference graph is
    shared by all consumers; no detached geometry or learned feature
    becomes part of this object.
    """
    references: torch.Tensor
    scales: tuple
    message_chunk: int
    chunks: tuple

    @property
    def token_count(self):
        return self.references.shape[1]

    def iter_scale_geometry(self, start, end, scales):
        if (tuple(scales) == self.scales and start >= 0
                and start < self.token_count
                and start % self.message_chunk == 0
                and end == min(start + self.message_chunk, self.token_count)):
            yield from self.chunks[start // self.message_chunk]
        else:
            # Keep an unexpected partition/scale on the original live
            # streaming path. Never mutate the checkpoint's input bank.
            yield from ContinuousGeometry(self.references).iter_scale_geometry(
                start, end, scales)


def _prepare_continuous_checkpoint_geometry(references, scales, message_chunk):
    """Produce the bounded, differentiable bank once per layer.

    Called inside its own non-reentrant checkpoint. Backward may replay
    this construction, but not any of the learned CGC/attention branches.
    Only the caller's budget-eligible layer invokes this function.
    """
    geometry = _LayerContinuousGeometry(references, scales, message_chunk, reuse=True)
    chunks = tuple(tuple(geometry.iter_scale_geometry(
        start, min(start + message_chunk, geometry.token_count), scales))
        for start in range(0, geometry.token_count, message_chunk))
    geometry.release_scale_geometry()
    return _PreparedContinuousGeometry(geometry.references, tuple(scales),
                                       message_chunk, chunks)
