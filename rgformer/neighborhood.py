"""FP32 real-space KNN and static geometry (DESIGN §3.2).

A Neighborhood belongs to ONE ordered source/anchor pair in one encoding,
not to a network layer or a persistent module. Query once at maximum K;
cache indices/distances, masks (including restored-distance flags),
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
                       spatial_distance_from_key, spatial_norm,
                       spatial_squared_distance_key, _spatial_squared_norm)

_DISTANCE_MODES = {
    "direct": "donot_use_mm_for_euclid_dist",
    "mm": "use_mm_for_euclid_dist",
    "auto": "use_mm_for_euclid_dist_if_necessary",
}


# cdist's direct kernel forms squared differences before sqrt. A nonzero
# distance near the square-root of the smallest normal FP32 number may
# therefore lose substantial relative precision (or become zero).
_KNN_TINY_DISTANCE = 2.0 * math.sqrt(torch.finfo(torch.float32).tiny)
_KNN_REPAIR_CHUNK = 65536
# If both coordinates are <= 2**62 in magnitude, each coordinate
# difference is <= 2**63 and the sum of three squared differences
# is <= 3 * 2**126, strictly inside the normal FP32 range.
_KNN_WIDE_COORDINATE = 2.0 ** 62


def _knn_uses_mm(query, source, distance_mode):
    # auto selects its backend per actual query block (including a tail).
    return (distance_mode == "mm" or
            (distance_mode == "auto" and
             (query.shape[1] > 25 or source.shape[1] > 25)))


def _knn_mm_recovery_factor():
    return .01 if torch.get_float32_matmul_precision() == "highest" else .25


@torch.no_grad()
def _direct_knn_repair_possible(query, source, distance_mode):
    """Preflight the direct kernel's squared-distance range once per pair.

    For coordinates at or above 2**-37, adjacent nonzero FP32 coordinates
    have a gap greater than _KNN_TINY_DISTANCE. Above the wide bound a
    finite Euclidean distance can instead have a nonfinite square sum.
    Zero coordinates alone do not require repair. The ordinary direct
    path keeps the existing single scalar preflight, not a dense mask
    or a synchronization for each query chunk. Padding is already zero.
    MM chunks always examine their results, including nonfinite ones.
    """
    if distance_mode == "mm" or (distance_mode == "auto" and source.shape[1] > 25):
        return False

    def outside_safe_range(x):
        a = x.abs()
        return (((a > 0) & (a < 2.0 ** -37)) |
                (a > _KNN_WIDE_COORDINATE)).any()

    return bool(outside_safe_range(query) | outside_safe_range(source))


@torch.no_grad()
def _knn_distances(query, source, query_mask, source_mask, *,
                   distance_mode, repair_direct):
    """Configured FP32 cdist with local recovery *before* topk.

    In the matrix-product formula, the difference of squared norms and
    dot product loses close separations, including actual coincidences.
    Use a conservative magnitude-relative candidate band and evaluate
    those original coordinate pairs directly with the shared scaled norm.
    The band selects work, not neighbors or distance ties. In direct mode
    examine tiny distances and nonfinite results only when the coordinate
    preflight detects a possible range problem. Nonfinite cdist results
    may be intermediate square/norm overflows, not nonfinite Euclidean
    distances. Recompute them in physical units rather than clipping.

    Both consumers use the shared physical-distance topk refinement. Truly nonfinite
    coordinates, differences or norms remain errors, including outside K.
    No FP64 production path,
    global precision change, or dense [B,Q,M,3] difference tensor.
    """
    d = torch.cdist(query, source, compute_mode=_DISTANCE_MODES[distance_mode])
    uses_mm = _knn_uses_mm(query, source, distance_mode)
    if uses_mm:
        # In highest precision, the band is much wider than the expected
        # cancellation error of a three-coordinate FP32 dot product. A
        # wider band is appropriate for reduced-precision matmul modes
        # (e.g. TF32). It is not a proof of arbitrary backend error bounds.
        factor = _knn_mm_recovery_factor()
        qbound = query.abs().amax(dim=-1) * factor
        sbound = source.abs().amax(dim=-1) * factor
        near = ((d <= qbound[..., None]) | (d <= sbound[:, None, :]) |
                (d <= _KNN_TINY_DISTANCE))
    elif repair_direct:
        near = d <= _KNN_TINY_DISTANCE
    else:
        return d
    # A direct square-sum overflow or an MM inf-inf cancellation can
    # occur even when the true FP32 norm fits. Invalid pairs are never
    # recomputed; a valid pair with a truly nonfinite norm must remain
    # visible to the caller's numeric-error check before K selection.
    near |= ~torch.isfinite(d)
    near &= query_mask[..., None] & source_mask[:, None, :]
    # Flatten the candidate index rather than retaining three dense index
    # arrays. The coordinate/norm work is bounded even for repeated scans.
    candidates = torch.nonzero(near.reshape(-1), as_tuple=False).flatten()
    d = d.contiguous()
    flat = d.view(-1)
    queries, sources = query.shape[1], source.shape[1]
    for start in range(0, candidates.numel(), _KNN_REPAIR_CHUNK):
        ids = candidates[start:start + _KNN_REPAIR_CHUNK]
        bq, j = ids // sources, ids % sources
        b, i = bq // queries, bq % queries
        flat[ids] = spatial_norm(source[b, j] - query[b, i])
    return d


# In ordinary FP32 direct cdist, subtraction, square, sum and sqrt may
# reverse very close but differently rounded distances. This narrow band
# is a candidate selector, not a tolerance for treating neighbors as
# equal. It is deliberately wider than a few normal FP32 ulps. It also
# catches local near-ULP reversals after MM/auto/near-zero recovery, but
# is not a general error bound for reduced-precision MM.
_KNN_ORDER_BAND = 8.0 * torch.finfo(torch.float32).eps


def _knn_order_upper(values, near, query_magnitude=None, mm_factor=None):
    if not near:
        return values
    relative = _KNN_ORDER_BAND
    if query_magnitude is not None:
        # In the MM identity the roundoff of squared terms depends on
        # their coordinate scale, not just the separation. A nearby
        # omitted record may therefore differ by more than a few ulps
        # of the reported distance. Use a row-local magnitude estimate
        # and the triangle relation |source| <= |query| + distance.
        # This is a candidate band, not a proof for every matmul backend.
        safe = torch.where((values > 0) & torch.isfinite(values), values, 1.0)
        ratio = (query_magnitude / safe).clamp_max(1.0 / mm_factor)
        mm_relative = _KNN_ORDER_BAND * (1.0 + ratio).square()
        # EC-75 has already recomputed pairs well inside the query's
        # near-zero recovery band. Keep the wider band at its boundary
        # so an unrepaired nearby candidate is not excluded prematurely.
        direct = values < (query_magnitude * (0.9 * mm_factor))
        relative = torch.where(direct, _KNN_ORDER_BAND, mm_relative)
    return (values + values * relative).clamp_max(
        torch.finfo(torch.float32).max)


def _knn_order_groups(d, values, indices, query_mask, k, *, near,
                      query_magnitude=None, mm_factor=None):
    """Compact selected close groups, including omitted cutoff candidates.

    A group is encoded by the flat slot of its first selected value.
    Adjacent qualifying values form a contiguous group; the last group
    additionally includes every omitted candidate within the cutoff
    band. A group with only equal raw values is exactly the EC-78 case.
    No [B,Q,M,K] comparison or dense coordinate-difference buffer.
    """
    eligible = ((values > 0) & torch.isfinite(values)
                & query_mask[..., None])
    upper = _knn_order_upper(values, near, query_magnitude, mm_factor)
    adjacent = ((values[..., 1:] <= upper[..., :-1])
                & eligible[..., 1:] & eligible[..., :-1])
    end = torch.zeros_like(eligible[..., :1])
    tied = (torch.cat((adjacent, end), dim=-1)
            | torch.cat((end, adjacent), dim=-1))
    extra = None
    sources = d.shape[-1]
    if k < sources:
        boundary = (d <= upper[..., -1:] if near else d == values[..., -1:])
        boundary &= eligible[..., -1:]
        # Every omitted finite positive value must be >= the cutoff.
        # Clear selected source identities, not just equal coordinates.
        # With a positive finite cutoff the remaining entries are valid:
        # invalid sources were set to inf and the upper bound is finite.
        boundary.scatter_(-1, indices, False)
        # Every member of a multi-slot last group is already marked.
        # Only a singleton at the cutoff still needs to be marked.
        tied[..., -1:] |= boundary.any(dim=-1, keepdim=True)
        extra = torch.nonzero(boundary.reshape(-1), as_tuple=False).flatten()
        del boundary

    slots = torch.nonzero(tied.reshape(-1), as_tuple=False).flatten()
    if slots.numel() == 0:
        return None
    starts = torch.cat((torch.ones_like(eligible[..., :1]), ~adjacent), dim=-1)
    positions = torch.arange(k, device=values.device)
    first = torch.where(starts, positions, 0).cummax(dim=-1).values.reshape(-1)
    row = slots // k
    group = row * k + first[slots]
    ids = indices.reshape(-1)[slots]
    rounded = values.reshape(-1)[slots]
    if extra is not None and extra.numel():
        extra_row, extra_id = extra // sources, extra % sources
        last = extra_row * k + (k - 1)
        group = torch.cat((group, extra_row * k + first[last]))
        row = torch.cat((row, extra_row))
        ids = torch.cat((ids, extra_id))
        rounded = torch.cat((rounded, d.reshape(-1)[extra]))
    return group, row, ids, rounded


def _knn_order_keys(query, source, values, group, row, ids):
    """Two scalar FP32 key words per candidate, bounded coordinate work."""
    # A shared exponent is required even when nearby rounded distances
    # straddle a binary exponent boundary. The first selected slot is
    # common to every member, including candidates omitted by native topk.
    power = torch.frexp(values.reshape(-1)[group]).exponent
    high = torch.empty(group.shape, dtype=values.dtype, device=values.device)
    low = torch.empty_like(high)
    queries = query.shape[1]
    for start in range(0, ids.numel(), _KNN_REPAIR_CHUNK):
        stop = min(start + _KNN_REPAIR_CHUNK, ids.numel())
        r = row[start:stop]
        b, i = r // queries, r % queries
        h, l = spatial_squared_distance_key(
            source[b, ids[start:stop]], query[b, i], power[start:stop])
        high[start:stop], low[start:stop] = h, l
    return high, low, power


def _knn_bad_groups(values, group, bad):
    flags = torch.zeros(values.numel(), dtype=torch.int32, device=values.device)
    flags.scatter_reduce_(0, group, bad.to(torch.int32),
                          reduce="amax", include_self=True)
    return flags[group] != 0


def _knn_refine_ties(query, source, values, indices, groups, k, *, keys=None):
    if groups is None:
        return values, indices
    group, row, ids, _ = groups
    if keys is None:
        high, low, _ = _knn_order_keys(query, source, values, group, row, ids)
    else:
        high, low = keys
    # If exceptional backend arithmetic makes a key nonfinite, leave
    # the entire equal-distance group in its original topk order.
    unsafe = _knn_bad_groups(values, group,
                              ~torch.isfinite(high) | ~torch.isfinite(low))
    high = high.masked_fill(unsafe, 0)
    low = low.masked_fill(unsafe, 0)

    # Stable lexicographic sort: group, high word, low word. Original
    # selected slots precede omitted records, so genuinely equal keys
    # preserve the current native topk priority.
    order = low.argsort(stable=True)
    order = order[high[order].argsort(stable=True)]
    order = order[group[order].argsort(stable=True)]
    groups = group[order]
    rank = torch.arange(order.numel(), device=values.device)
    begins = torch.cat((torch.ones_like(groups[:1], dtype=torch.bool),
                        groups[1:] != groups[:-1]))
    rank = rank - torch.where(begins, rank, 0).cummax(dim=0).values
    keep = rank < (k - groups.remainder(k))
    destination = groups[keep] + rank[keep]
    refined = indices.contiguous().view(-1)
    refined[destination] = ids[order[keep]]
    return values, refined.reshape_as(indices)


@torch.no_grad()
def _knn_topk(distance, query, source, query_mask, source_mask, k, *,
              distance_mode="direct"):
    """Repair close positive groups before K selection.

    A rounded tie need not be a tie in physical FP32 distance: cdist can
    round two different stored-coordinate norms to the same value even
    when their correctly rounded norms differ. Restore all eligible
    groups, not only groups containing different original values.
    Re-select only when a safe physical value actually changes.

    Return the selected distances, indices and a per-selected-edge flag
    identifying safely restored physical distances. The flag follows the
    source identity through the second topk and final tie refinement.
    Consumers can reuse these distances for descriptors and interpolation
    rather than discard their recovered low bits by recomputing a rounded
    coordinate difference. Ordinary edges retain their original path.
    """
    d = distance.masked_fill_(~source_mask[:, None, :], torch.inf)
    values, indices = d.topk(k, dim=-1, largest=False, sorted=True)
    uses_mm = _knn_uses_mm(query, source, distance_mode)
    qmag = query.abs().amax(dim=-1, keepdim=True) if uses_mm else None
    mm_factor = _knn_mm_recovery_factor() if uses_mm else None
    groups = _knn_order_groups(d, values, indices, query_mask, k, near=True,
                               query_magnitude=qmag, mm_factor=mm_factor)
    if groups is None:
        return values, indices, torch.zeros_like(values, dtype=torch.bool)

    group, row, ids, rounded = groups
    high, low, power = _knn_order_keys(query, source, values, group, row, ids)
    restored = torch.empty_like(high)
    for start in range(0, ids.numel(), _KNN_REPAIR_CHUNK):
        stop = min(start + _KNN_REPAIR_CHUNK, ids.numel())
        restored[start:stop] = spatial_distance_from_key(
            high[start:stop], low[start:stop], power[start:stop])
    # A nonfinite key/norm or a changed zero/positive decision makes the
    # whole group unsafe. Preserve the existing physical distances.
    unsafe = _knn_bad_groups(values, group,
        ~torch.isfinite(high) | ~torch.isfinite(low) |
        ~torch.isfinite(restored) | (restored <= 0))
    changes = (~unsafe) & (restored != rounded)
    # Retain exact original selected priorities if there is no physical
    # change. Pure rounded ties can reuse their already computed keys;
    # mixed near groups may only reorder within equal physical values.
    changed = bool(changes.any())
    pure_ties = not changed and bool((rounded == values.reshape(-1)[group]).all())
    del changes, power
    queries = query.shape[1]
    b, i = row // queries, row % queries
    if changed:
        # Update the owned buffer in source identity space, including
        # omitted cutoff candidates, before selecting the global prefix.
        d[b, i, ids] = torch.where(unsafe, rounded, restored)
    del restored, rounded, group, row
    if changed:
        del groups, high, low
        values, indices = d.topk(k, dim=-1, largest=False, sorted=True)
        ties = _knn_order_groups(d, values, indices, query_mask, k, near=False)
        values, indices = _knn_refine_ties(query, source, values, indices, ties, k)
        del ties
    elif pure_ties:
        values, indices = _knn_refine_ties(
            query, source, values, indices, groups, k, keys=(high, low))
        del groups, high, low
    else:
        del groups, high, low
        ties = _knn_order_groups(d, values, indices, query_mask, k, near=False)
        values, indices = _knn_refine_ties(query, source, values, indices, ties, k)
        del ties

    # This temporary one-byte flag per pair is allocated only for blocks
    # with candidate groups, after tie selection, and is not retained as
    # a dense matrix. Gathering by the FINAL source index is necessary:
    # neither old slot positions nor group positions survive reselection.
    marked = torch.zeros(d.shape, dtype=torch.bool, device=d.device)
    marked[b, i, ids] = ~unsafe
    return values, indices, marked.gather(-1, indices)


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
            repair_direct = _direct_knn_repair_possible(self.anchor_xyz, self.source_xyz, distance_mode)
            indices, distances, masks, refined_masks, numeric_errors = [], [], [], [], []
            for start in range(0, anchor_xyz.shape[1], query_chunk):
                end = min(start + query_chunk, anchor_xyz.shape[1])
                d = _knn_distances(self.anchor_xyz[:, start:end], self.source_xyz,
                                   anchor_mask[:, start:end], source_mask,
                                   distance_mode=distance_mode, repair_direct=repair_direct)
                # A true non-finite distance is a computation failure, not
                # an absent point. Accumulate error flags across query chunks.
                numeric_errors.append((~torch.isfinite(d) & source_mask[:, None, :] &
                                       anchor_mask[:, start:end, None]).any())
                d, idx, refined = _knn_topk(
                    d, self.anchor_xyz[:, start:end], self.source_xyz,
                    anchor_mask[:, start:end], source_mask, k,
                    distance_mode=distance_mode)
                # Use the actual source identity and mask, not its coordinate.
                src_valid = gather_tokens(source_mask[..., None], idx).squeeze(-1)
                valid = src_valid & anchor_mask[:, start:end, None]
                indices.append(idx.masked_fill(~valid, 0))
                distances.append(d.masked_fill(~valid, 0))
                masks.append(valid)
                refined_masks.append(refined & valid)
            if torch.stack(numeric_errors).any().item():
                raise FloatingPointError("non-finite FP32 KNN distance")
            self.indices = torch.cat(indices, dim=1)
            self.distances = torch.cat(distances, dim=1)
            self.valid = torch.cat(masks, dim=1)
            self.refined_distance_mask = torch.cat(refined_masks, dim=1)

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
            # Reuse safely restored physical norms. Recomputing only a
            # rounded FP32 delta would otherwise lose the key correction.
            distance = torch.where(self.refined_distance_mask[:, start:end, :k],
                                   self.distances[:, start:end, :k], distance)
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
            with fp32(eta):
                relative = eta[..., :3]
                # Keep the original product form: its VJP multiplies
                # each coordinate by the incoming gradient before adding
                # both contributions. square() may form 2*x first and
                # produce 0*Inf on a saturated continuous distance kernel.
                squared_distance = _spatial_squared_norm(relative)
            yield eta, squared_distance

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
            # Publish only a complete tuple; keep the genuine FP32
            # reference graph, including the stable spatial norm VJP.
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
