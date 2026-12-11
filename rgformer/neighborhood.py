"""FP32 real-space KNN and static geometry (DESIGN §3.2).

A Neighborhood belongs to ONE ordered source/anchor pair in one encoding,
not to a network layer or a persistent module. Query once at maximum K;
cache ordered indices/distances, masks, local scales and token statistics.
Encoder-owned static same-set geometry may additionally retain bounded FP32
message descriptors/radial factors. A live residual may create a private
view sharing only the discrete support bank with its parent and reusing
differentiable moments/descriptors within that residual. No live moment
or message cache is published to the shared encoder neighborhood.
Relative edge coordinates are reconstructed in bounded query chunks on
cache misses; learned feature-dependent edge quantities are never cached.
"""
from __future__ import annotations

from dataclasses import dataclass
from copy import copy
from collections.abc import Sequence
from typing import NamedTuple

import math

import torch

from ._precision import fp32
from .components import gather_tokens
from .geometry import EPS, _TINY_DISTANCE, stable_spatial_norm
from .measurement import observe_neighborhood

_DISTANCE_MODES = {
    "direct": "donot_use_mm_for_euclid_dist",
    "mm": "use_mm_for_euclid_dist",
}


def _prepare_token_knn(source_xyz, source_mask, query_xyz, query_mask, *,
                       neighbors, query_chunk, distance_mode):
    """Common geometry contract for GC and cross-level feature interpolation.

    The axes are compressed token banks, never the raw observation.
    Resolve auto on the whole ordered pair of banks, not on the current
    query block. Clear padding before FP32 distance computation; keep the
    real coordinate graph if a caller also needs differentiable raw edges.
    """
    if (source_xyz.ndim != 3 or query_xyz.ndim != 3
            or source_xyz.shape[-1] != 3 or query_xyz.shape[-1] != 3
            or source_xyz.shape[0] != query_xyz.shape[0]
            or source_xyz.shape[1] == 0 or query_xyz.shape[1] == 0
            or source_mask.shape != source_xyz.shape[:2]
            or query_mask.shape != query_xyz.shape[:2]
            or source_mask.dtype != torch.bool or query_mask.dtype != torch.bool
            or source_xyz.device != query_xyz.device
            or source_mask.device != source_xyz.device
            or query_mask.device != source_xyz.device):
        raise ValueError("invalid token KNN geometry or masks")
    if neighbors < 1 or query_chunk < 1:
        raise ValueError("KNN capacity and chunk size must be positive")
    if distance_mode == "auto":
        distance_mode = ("mm" if max(source_xyz.shape[1], query_xyz.shape[1]) > 25
                         else "direct")
    elif distance_mode not in _DISTANCE_MODES:
        raise ValueError("unsupported KNN distance mode")
    with fp32(source_xyz):
        source = source_xyz.float().masked_fill(~source_mask[..., None], 0)
        # A genuine same-set read has one sanitized coordinate bank.
        # Identity of both objects is required; equal values or shared
        # storage alone do not establish the same mask or live graph.
        query = (source if source_xyz is query_xyz and source_mask is query_mask
                 else query_xyz.float().masked_fill(~query_mask[..., None], 0))
    return source, query, min(neighbors, source.shape[1]), distance_mode


# Bounded repair of suspect cdist entries; live edge arithmetic lives in geometry.
_DISTANCE_REPAIR_CHUNK = 65536


def _knn_distances(query, source, query_mask, source_mask, *, distance_mode):
    """FP32 cdist with bounded repairs before ordering/radius selection.

    Both backends retain ordinary native distances and repair tiny or
    non-finite computed distances: FP32 squares can underflow or overflow
    even when the true Euclidean length is representable. MM additionally
    retains its magnitude-relative cancellation guard. Recompute only
    suspect valid pairs from original coordinates, without a dense
    [B,Q,M,3] difference bank. True non-finite lengths remain failures.
    """
    distance = torch.cdist(query, source, compute_mode=_DISTANCE_MODES[distance_mode])
    near = (distance < _TINY_DISTANCE) | ~torch.isfinite(distance)
    if distance_mode == "mm":
        # Retain the conservative magnitude-relative guard for optional
        # reduced-precision matmul modes without changing global precision.
        factor = .01 if torch.get_float32_matmul_precision() == "highest" else .25
        qbound = query.abs().amax(dim=-1) * factor
        sbound = source.abs().amax(dim=-1) * factor
        near |= ((distance <= qbound[..., None]) |
                 (distance <= sbound[:, None, :]))
    near &= query_mask[..., None] & source_mask[:, None, :]

    distance = distance.contiguous()
    flat = distance.view(-1)
    queries, sources = query.shape[1], source.shape[1]
    # Compact at most one block of candidate slots at a time. Dense
    # coincident scans need no additional full int64 pair-index bank.
    near = near.reshape(-1)
    for start in range(0, near.numel(), _DISTANCE_REPAIR_CHUNK):
        slots = near[start:start + _DISTANCE_REPAIR_CHUNK].nonzero().flatten() + start
        if slots.numel():
            row, j = slots // sources, slots % sources
            b, i = row // queries, row % queries
            flat[slots] = stable_spatial_norm(source[b, j] - query[b, i])
    return distance


@torch.no_grad()
def _query_knn_chunk(query, source, query_mask, source_mask, k, *, distance_mode):
    """Shared static KNN block for GC and cross-level interpolation.

    Inputs are sanitized FP32 coordinates. Check every real pair before
    selection, even outside K; invalid slots cannot hide a numerical
    failure. Sort by (FP32 distance, source index) so an exact tie has
    the same prefix for every requested K. Distinct coincident tokens
    remain distinct. Padding has safe index 0 and zero distance. The
    caller collects error flags across chunks.
    """
    with fp32(source):
        distance = _knn_distances(query, source, query_mask, source_mask,
                                  distance_mode=distance_mode)
        failed = (~torch.isfinite(distance) & source_mask[:, None, :] &
                  query_mask[..., None]).any()
        distance.masked_fill_(~source_mask[:, None, :], torch.inf)
        # Stable ascending sort preserves source order at exact ties,
        # including a tie at the K boundary. No distance perturbation.
        # Only the current token query block is sorted, never raw points.
        indices = torch.argsort(distance, dim=-1, stable=True)[..., :k]
        values = distance.gather(-1, indices)
        valid = (gather_tokens(source_mask[..., None], indices).squeeze(-1) &
                 query_mask[..., None])
        return (indices.masked_fill(~valid, 0), values.masked_fill(~valid, 0),
                valid, failed)


@dataclass(frozen=True)
class ScaleEvidence:
    """Actual support and RMS, sufficient for the local gate and diagnostics."""
    key: tuple[int, float, bool]  # configured K, radius factor, eigenvalue mode
    radius: torch.Tensor          # [B]
    mask: torch.Tensor            # [B,M_dst,min(k,M_src)]
    rms: torch.Tensor             # [B,M_dst,1], empty -> EPS
    count: torch.Tensor           # [B,M_dst,1], exact valid neighbor count

    @property
    def k(self):
        return self.key[0]

    @property
    def valid(self):
        return self.count.squeeze(-1) > 0

    @property
    def gate_features(self):
        # count is static; RMS retains the selected-edge coordinate adjoint.
        return torch.cat((self.count.float() / self.k, self.rms), dim=-1)


@dataclass(frozen=True)
class ScaleGeometry(ScaleEvidence):
    stats: torch.Tensor           # [B,M_dst,12 or 15], empty -> zero


@dataclass(frozen=True)
class PreparedNeighborhood:
    """Lightweight ordered scale selection, not another geometry cache."""

    scales: tuple[ScaleGeometry, ...]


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
    # Summing halves avoids overflow but loses the smallest subnormal
    # distances, even for an odd median (a == b). Add before halving
    # whenever the sum is safe; scale first only at the large end.
    half = torch.ones_like(b).masked_fill(
        b > torch.finfo(b.dtype).max * 0.5, 0.5)
    return (a * half + b * half) * (0.5 / half)


def _scale_rms(distance, mask, count):
    """The original clamped population RMS on exactly the retained edges."""
    denom = count.clamp_min(1).float()
    d = distance.masked_fill(~mask, 0)
    # Scaling by sqrt(n) alone cannot prevent the squared FP32
    # distance from overflowing. The shared stable norm also works
    # on the masked K-vector and retains its ordinary first adjoint.
    return stable_spatial_norm(d / denom.sqrt(), keepdim=True).clamp_min(EPS)


def _covariance_eigenvalues(stats):
    """Eigenvalue tail from the exact six population covariance entries."""
    xx, yy, zz, xy, xz, yz = stats[..., 5:11].unbind(dim=-1)
    cov = torch.stack((xx, xy, xz, xy, yy, yz, xz, yz, zz), dim=-1)
    return torch.linalg.eigvalsh(cov.reshape(*xx.shape, 3, 3))


def _scale_statistics(delta, distance, mask, k, use_eigenvalues, *, count=None,
                      rms=None):
    """DESIGN §3.2: masked FP32 RMS and population covariance.

    Called inside disabled autocast, on one bounded anchor chunk.
    Mask before normalization/centering: even a radius-rejected real
    neighbor must not contribute to any of the moments.
    """
    valid = mask[..., None]
    if count is None:
        count = mask.sum(dim=-1, keepdim=True)
    denom = count.clamp_min(1).float()
    # RMS = ||d / sqrt(n)||_2. A prior gate-only consumer may already
    # own this exact scale's RMS; use it without changing the formula.
    if rms is None:
        rms = _scale_rms(distance, mask, count)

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
        stats = torch.cat((stats, _covariance_eigenvalues(stats)), dim=-1)
    return rms, stats.masked_fill(count == 0, 0)


# Budget for coordinate-only message arrays in one static same-set
# Neighborhood OR one private live residual. Each edge retains five FP32
# descriptor values and one radial factor. This is not a bound on saved
# autograd intermediates, allocator peaks or model capacity.
_MESSAGE_CACHE_ELEMENTS = 1048576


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
        source, anchors, k, mode = _prepare_token_knn(
            source_xyz, source_mask, anchor_xyz, anchor_mask,
            neighbors=max_neighbors, query_chunk=query_chunk,
            distance_mode=distance_mode)
        if (center_indices.shape != anchor_mask.shape
                or center_indices.dtype != torch.long
                or center_indices.device != source.device):
            raise ValueError("invalid token KNN center indices")
        self.source_mask = source_mask
        self.anchor_mask = anchor_mask
        self.center_indices = center_indices.masked_fill(~anchor_mask, 0)
        self._identity_centers = False
        # A real query with a nonempty source bank must map to a real
        # source token, not a padding feature. Preserve the explicitly
        # supported entirely empty source bank (zero center, no edges).
        # Padding query indices are never interpreted. Check the range
        # before gathering, using only a safe temporary for validation.
        in_range = ((self.center_indices >= 0) &
                    (self.center_indices < source.shape[1]))
        mapped_valid = source_mask.gather(
            1, self.center_indices.clamp(0, source.shape[1] - 1))
        invalid_center = (anchor_mask & (
            ~in_range | (source_mask.any(dim=1, keepdim=True) & ~mapped_valid))).any()
        self.max_neighbors = max_neighbors
        self._scales: dict[tuple[int, float, bool], ScaleEvidence] = {}
        self._residual_live = False
        # Radius, membership and count depend on the discrete KNN/radius
        # decision only. They are reusable even for learned coordinates.
        self._supports = {}
        # The encoder constructs one object per ordered anchor set.
        # Its shared banks never retain live moment/message graphs.
        self._cache_static_messages = (
            cache_static_messages and _plain_geometry(source_xyz, anchor_xyz))
        self._message_geometry = {}
        self._message_elements = 0
        self._message_inference_mode = torch.is_inference_mode_enabled()
        self.source_xyz = source
        self.anchor_xyz = anchors
        # Static outputs own compact storage. Do not retain each block's
        # full sort indices or a second complete bank for concatenation.
        shape = (*anchor_mask.shape, k)
        self.indices = torch.empty(shape, dtype=torch.long, device=source.device)
        self.distances = torch.empty(shape, dtype=torch.float32, device=source.device)
        self.valid = torch.empty(shape, dtype=torch.bool, device=source.device)
        numeric_errors = torch.zeros((), dtype=torch.bool, device=source.device)
        for start in range(0, anchors.shape[1], query_chunk):
            end = min(start + query_chunk, anchors.shape[1])
            idx, d, valid, failed = _query_knn_chunk(
                anchors[:, start:end], source, anchor_mask[:, start:end],
                source_mask, k, distance_mode=mode)
            self.indices[:, start:end] = idx
            self.distances[:, start:end] = d
            self.valid[:, start:end] = valid
            numeric_errors |= failed
        # Join validation with the existing distance-error transfer,
        # avoiding an additional per-neighborhood device synchronization.
        bad_center, bad_distance = torch.stack((invalid_center, numeric_errors)).tolist()
        if bad_center:
            raise ValueError("valid GC anchor must map to an in-range real source token")
        if bad_distance:
            raise FloatingPointError("non-finite FP32 KNN distance")

    @classmethod
    def same_set(cls, xyz, mask, *, max_neighbors, query_chunk, distance_mode="direct",
                 cache_static_messages=False):
        idx = torch.arange(xyz.shape[1], device=xyz.device).expand(xyz.shape[0], -1)
        geometry = cls(xyz, mask, xyz, mask, idx, max_neighbors=max_neighbors,
                       query_chunk=query_chunk, distance_mode=distance_mode,
                       cache_static_messages=cache_static_messages)
        geometry._identity_centers = True
        return geometry

    def residual_view(self):
        """Private reuse scope for one ordinary GRC residual invocation.

        Static geometry already has its shared encoder cache. Live
        geometry must not populate that cache: create a shallow view
        with fresh moment/message banks, sharing only coordinates and
        static KNN/support metadata. Construct the view *inside* the
        residual, so each non-reentrant checkpoint replay starts with
        empty live banks and reconstructs the same graph. No chunk
        checkpoint may capture this mutable live view.
        """
        if _plain_geometry(self.source_xyz, self.anchor_xyz):
            return self
        view = copy(self)
        view._residual_live = True
        view._scales = {}
        view._message_geometry = {}
        view._message_elements = 0
        view._message_inference_mode = torch.is_inference_mode_enabled()
        return view

    @property
    def _reuse_moments(self):
        return self._residual_live or _plain_geometry(self.source_xyz, self.anchor_xyz)

    @property
    def identity_centers(self):
        """Only the same-set factory guarantees identity and identical masks."""
        return self._identity_centers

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
            distance = stable_spatial_norm(delta)
        return idx, delta, distance, valid

    def iter_message_geometry(self, prepared: PreparedNeighborhood, start: int,
                              end: int, max_k: int):
        """Yield each scale's original descriptor and fixed radial factor.

        Reuse a scale's geometry only in the same owning static
        Neighborhood or one private live residual view. Cache misses share
        one raw-edge pass at the configured maximum K. The budget covers
        actual retained descriptor arrays; excess consumers stream without
        changing the requested scales, support or chunk sizes.
        """
        cache = ((self._cache_static_messages or self._residual_live) and
                 torch.is_inference_mode_enabled() == self._message_inference_mode)
        delta = distance = None
        for static in prepared.scales:
            length = static.mask.shape[-1]
            # A fixed scale prefix is independent of the other scales in
            # this GC. Reuse it across overlapping scale selections, even
            # when their maximum K differs. Do not accept foreign metadata.
            # Optional covariance eigenvalues change the statistics
            # feature width, not the radius, RMS, eta or radial factor.
            key = (static.key[:2], start, end)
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
                if (reusable and (self._residual_live or _plain_geometry(eta, radial))
                        and self._message_elements + elements <= _MESSAGE_CACHE_ELEMENTS):
                    self._message_geometry[key] = pair
                    self._message_elements += elements
            yield pair

    def _scale_keys(self, neighbors, radius_factor, use_eigenvalues, message_chunk):
        neighbors = tuple(neighbors)
        if (not neighbors or min(neighbors) < 1 or max(neighbors) > self.max_neighbors
                or not math.isfinite(radius_factor) or radius_factor <= 0 or message_chunk < 1):
            raise ValueError("invalid scale configuration or insufficient maximum K")
        return tuple((k, radius_factor, use_eigenvalues) for k in neighbors)

    def _new_supports(self, keys):
        """Build only missing discrete radius decisions, without live moments."""
        new = {}
        radii = []
        with fp32(self.source_xyz):
            for key in keys:
                if key in self._supports or key in new:
                    continue
                k, factor, eigenvalues = key
                sibling = (k, factor, not eigenvalues)
                # Keep full keys for first-consumer diagnostics, but
                # alias the same discrete support across statistics modes.
                if sibling in self._supports:
                    new[key] = self._supports[sibling]
                    continue
                if sibling in new:
                    new[key] = new[sibling]
                    continue
                length = min(k, self.indices.shape[-1])
                valid = self.valid[..., :length]
                count = valid.sum(dim=-1)
                distances = self.distances[..., :length]
                kth = distances.gather(
                    -1, (count - 1).clamp_min(0)[..., None]).squeeze(-1)
                radius = _median_valid(kth, count > 0) * factor
                mask = valid & (distances <= radius[:, None, None])
                new[key] = (radius, mask, mask.sum(dim=-1, keepdim=True))
                radii.append(radius)
            if radii and not torch.stack(
                    [torch.isfinite(radius).all() for radius in radii]).all().item():
                raise FloatingPointError("non-finite FP32 neighborhood radius")
        return new

    def _publish_scales(self, results, new_supports):
        # No live tensor is stored on the encoder-wide owner. Only a
        # private residual view may publish live results to its own bank.
        self._supports.update(new_supports)
        if self._reuse_moments:
            self._scales.update(results)
        if new_supports:
            observe_neighborhood(self, tuple(results[k] for k in new_supports))

    def local_gate_features(self, k: int, *, radius_factor: float,
                            use_eigenvalues: bool, message_chunk: int):
        """Read only count/K and the original RMS for the largest main K.

        Reuse complete GC moments if available. A gate-only scale needs
        neither a covariance nor an eigensolver. Its evidence is never
        passed off to GC as complete statistics.
        """
        key, = self._scale_keys((k,), radius_factor, use_eigenvalues, message_chunk)
        if key in self._scales:
            return self._scales[key].gate_features
        new = self._new_supports((key,))
        radius, mask, count = self._supports[key] if key in self._supports else new[key]
        sibling = self._scales.get((key[0], key[1], not key[2]))
        if sibling is not None:
            evidence = ScaleEvidence(key, radius, mask, sibling.rms, count)
            self._publish_scales({key: evidence}, new)
            return evidence.gate_features
        rms = []
        with fp32(self.source_xyz):
            for start in range(0, self.anchor_count, message_chunk):
                end = min(start + message_chunk, self.anchor_count)
                _, _, distance, _ = self.raw_edges(start, end, mask.shape[-1])
                rms.append(_scale_rms(distance, mask[:, start:end], count[:, start:end]))
            evidence = ScaleEvidence(key, radius, mask, torch.cat(rms, dim=1), count)
        self._publish_scales({key: evidence}, new)
        return evidence.gate_features

    def prepare(self, neighbors: Sequence[int], *, radius_factor: float,
                use_eigenvalues: bool, message_chunk: int) -> PreparedNeighborhood:
        """Reuse discrete support and complete moments in the owning scope.

        With live coordinates the ordinary Neighborhood remains stateless
        with respect to continuous geometry. A residual view may reuse
        the exact live RMS, moments and descriptors among its own
        consumers; it must never outlive the residual/replay invocation.
        """
        keys = self._scale_keys(neighbors, radius_factor, use_eigenvalues, message_chunk)
        missing = tuple(k for k in dict.fromkeys(keys)
                        if not isinstance(self._scales.get(k), ScaleGeometry))
        if not missing:
            return PreparedNeighborhood(tuple(self._scales[k] for k in keys))

        new_supports = self._new_supports(missing)
        results = {}
        work = []
        prior = []
        supports = []
        with fp32(self.source_xyz):
            for key in missing:
                support = self._supports[key] if key in self._supports else new_supports[key]
                sibling = self._scales.get((key[0], key[1], not key[2]))
                if isinstance(sibling, ScaleGeometry):
                    # The first twelve channels are identical. Only
                    # construct the eigensolver tail if it is requested
                    # and absent, in the ordinary bounded query chunks.
                    stat = sibling.stats[..., :12]
                    if key[2]:
                        tail = torch.cat([
                            _covariance_eigenvalues(stat[:, start:start + message_chunk])
                            for start in range(0, self.anchor_count, message_chunk)
                        ], dim=1)
                        stat = torch.cat((stat, tail), dim=-1)
                    results[key] = ScaleGeometry(key, support[0], support[1],
                                                 sibling.rms, support[2], stat)
                else:
                    work.append(key)
                    supports.append(support)
                    prior.append(self._scales.get(key, sibling))

            # Only genuinely new moments require a raw-edge pass.
            if work:
                scales = [[] for _ in work]
                stats = [[] for _ in work]
                max_k = max(support[1].shape[-1] for support in supports)
                for start in range(0, self.anchor_count, message_chunk):
                    end = min(start + message_chunk, self.anchor_count)
                    _, delta, distance, _ = self.raw_edges(start, end, max_k)
                    for i, ((k, _, eigenvalues), (_, mask, count)) in enumerate(
                            zip(work, supports)):
                        length = mask.shape[-1]
                        rms, stat = _scale_statistics(
                            delta[..., :length, :], distance[..., :length],
                            mask[:, start:end], k, eigenvalues,
                            count=count[:, start:end],
                            rms=None if prior[i] is None else prior[i].rms[:, start:end])
                        scales[i].append(rms)
                        stats[i].append(stat)
                results.update({
                    key: ScaleGeometry(key, support[0], support[1],
                                       torch.cat(r, dim=1), support[2], torch.cat(t, dim=1))
                    for key, support, r, t in zip(work, supports, scales, stats)
                })
        self._publish_scales(results, new_supports)
        return PreparedNeighborhood(tuple(
            results[key] if key in results else self._scales[key] for key in keys))


def _plain_geometry(*tensors):
    """Keep coordinates with a live reverse-mode graph off the static path."""
    return all(not tensor.requires_grad for tensor in tensors)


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
            # Key minus query, including self and coincident pairs. Use
            # the same stable Euclidean edge norm as the observation bank;
            # no KNN, radius cutoff, detach or special treatment of self.
            delta = self.references[:, None, :, :] - self.references[:, start:end, None, :]
            return delta, stable_spatial_norm(delta)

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
