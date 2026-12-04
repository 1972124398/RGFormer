"""FP32 unordered plate supervision and balanced EOS (DESIGN §5, §6.1).

The assignment is a discrete, per-sample CPU decision. Both its detached
cost matrix and the differentiable matched costs share the ordinary FP32
corner difference, radial kernel and D4 reduction. Only the selected four
vectors are live; their paired totals use a native FP32 mean and stage
coefficient. Balanced EOS uses native signed-logit Softplus; the
sample objective is the sum of the two stage-weighted losses.
No geometric auxiliary targets are used.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from ._precision import fp32, sample_autocast
from .measurement import phase, profile_first_call
from .numeric_contract import require_fp32_scalar
from .geometry import (D4_PERMUTATIONS, Plate, midplane_corners,
                       require_finite_predictions, stack_plates, take_plates,
                       validate_eos_logit, spatial_norm)


# Internal scratch-space budget (plate pairs, not a plate-count limit).
# The N x N assignment matrix itself is required by the Hungarian solver.
DEFAULT_PAIR_CHUNK = 8192

# Keep the original single-transfer path for small matrices. For larger
# assignments, write the exact FP32 cost tiles to the host solver's
# contiguous float64 matrix, avoiding a second full matrix on the device.
# This threshold is a workspace policy, not a limit on the plate count.
_HOST_ASSIGNMENT_MIN_PAIRS = 512 * 512
_HOST_ASSIGNMENT_CHECK_PAIRS = 1 << 20


class PlateCostTerms(NamedTuple):
    """Paired FP32 corner, weighted thickness and normalized-coordinate MAE.

    Thickness MAE is the absolute error in normalized coordinates, before
    division by h0. The total is the same two terms used for assignment.
    """

    corner: torch.Tensor
    weighted_thickness: torch.Tensor
    thickness_mae_normalized: torch.Tensor

    @property
    def total(self) -> torch.Tensor:
        return self.corner + self.weighted_thickness


class PlateMatch(NamedTuple):
    row_indices: torch.Tensor
    col_indices: torch.Tensor
    terms: PlateCostTerms


@dataclass(frozen=True)
class SampleLoss:
    """One live, unscaled loss and detached FP32 scalar logging values.

    Only `loss` needs to survive until backward. Metrics do not keep the
    sample's autoregressive computation graph alive across accumulation.
    """
    loss: torch.Tensor
    metrics: dict[str, torch.Tensor]


def _cost_parameters(beta: float, h0: float, thickness_weight: float):
    # FP32 tensor arithmetic can otherwise turn a finite Python scalar
    # into zero or infinity without raising, silently changing supervision.
    beta = require_fp32_scalar(beta, "smooth_l1_beta", positive=True)
    h0 = require_fp32_scalar(h0, "h0", positive=True)
    thickness_weight = require_fp32_scalar(
        thickness_weight, "thickness_weight", nonnegative=True)
    return beta, h0, thickness_weight


@dataclass(frozen=True, init=False)
class SampleObjective:
    """Validated run h0 and effective stage coefficients, no tensor state.

    A TrainingEngine constructs one per stage; standalone loss callers may
    still pass the original mapping and receive the same validation.
    """
    beta: float
    h0: float
    thickness_weight: float
    plate: float
    eos: float

    def __init__(self, effective_loss: Mapping[str, float], h0: float):
        beta, h0, thickness_weight = _cost_parameters(
            effective_loss["smooth_l1_beta"], h0, effective_loss["thickness_weight"])
        object.__setattr__(self, "beta", beta)
        object.__setattr__(self, "h0", h0)
        object.__setattr__(self, "thickness_weight", thickness_weight)
        object.__setattr__(self, "plate", require_fp32_scalar(
            effective_loss["plate"], "effective loss.plate", positive=True))
        object.__setattr__(self, "eos", require_fp32_scalar(
            effective_loss["eos"], "effective loss.eos", positive=True))


def _validate_pair(pred: Plate, target: Plate, *, matched: bool = False):
    pred.validate_shapes()
    target.validate_shapes(device=pred.center.device,
                           count=pred.center.shape[0] if matched else None)
    if pred.center.shape[0] == 0 or target.center.shape[0] == 0:
        raise ValueError("plate supervision requires nonempty predictions and targets")


def _d4_indices(device: torch.device):
    return (torch.arange(4, device=device, dtype=torch.long),
            torch.tensor(D4_PERMUTATIONS, device=device, dtype=torch.long))


def _rho_forward(distance: torch.Tensor, beta_t: torch.Tensor) -> torch.Tensor:
    """Stable native FP32 SmoothL1 for a nonnegative distance."""
    small = distance < beta_t
    x = torch.where(small, distance, 0.0)
    quadratic = x * (0.5 * (x / beta_t))
    linear = distance - 0.5 * beta_t
    return torch.where(small, quadratic, linear)


def _rho(distance: torch.Tensor, beta: float) -> torch.Tensor:
    """Ordinary FP32 SmoothL1 of a nonnegative radial distance.

    Mask the quadratic branch before evaluating it, and form the bounded
    ratio first. The same native operations serve matrix construction and
    the selected live corners; no radial-specific backward is needed.
    """
    with fp32(distance):
        distance = distance.float()
        return _rho_forward(distance, distance.new_tensor(beta))


def _weighted_thickness_rho(distance: torch.Tensor, beta: float, h0: float,
                            weight: float) -> torch.Tensor:
    """Native FP32 weighted SmoothL1 of |h - h*| / h0 (DESIGN §5.2).

    Scalars are validated by the cost entry points. The disabled term
    retains a zero-gradient edge without evaluating an unnecessary ratio.
    The same ordinary expression is used for detached tiles and live pairs.
    """
    with fp32(distance):
        distance = distance.float()
        if weight == 0.0:
            return distance * 0.0
        return weight * _rho_forward(distance / h0, distance.new_tensor(beta))


def _mean_nonnegative(values: torch.Tensor, dim: int) -> torch.Tensor:
    """Ordinary FP32 mean; native autograd supplies equal-weight gradients."""
    return values.mean(dim=dim, dtype=torch.float32)


def _radial_corner_terms(delta: torch.Tensor, beta: float) -> torch.Tensor:
    """Radial, not componentwise, SmoothL1 with the native zero-safe norm."""
    return _rho(spatial_norm(delta), beta)


def _gather_d4_corners(ref_offsets, selection, permutations):
    """Gather four original reference offsets in the chosen D4 order."""
    columns = permutations[selection]
    offsets = ref_offsets.expand(*selection.shape, 4, 3)
    return offsets.gather(-2, columns[..., None].expand(*columns.shape, 3))


def _d4_mean(values):
    """Ordinary FP32 four-term mean in cyclic corner order.

    Opposite-pair grouping also makes the sum invariant to D4 reindexing
    of the prediction, without sorting, extra candidates or rescaling.
    """
    a, b, c, d = values.unbind(-1)
    return ((a + c) + (b + d)) * 0.25


@torch.no_grad()
def _d4_minimum(delta, beta, corner_indices, permutations):
    """Detached 4x4 radial table and minimum over the eight D4 orders."""
    radial = _radial_corner_terms(delta.detach(), beta)
    means = _d4_mean(radial[..., corner_indices, permutations])
    return means.min(dim=-1)


def _corner_difference(center_delta, pred_offsets, ref_offsets):
    """World-corner difference in relative coordinates, in ordinary FP32."""
    return center_delta + (pred_offsets - ref_offsets)


def _pair_terms(pred_centers: torch.Tensor, ref_centers: torch.Tensor,
                pred_offsets: torch.Tensor, ref_offsets: torch.Tensor,
                pred_h: torch.Tensor, ref_h: torch.Tensor, *,
                corner_indices: torch.Tensor, permutations: torch.Tensor,
                beta: float, h0: float, thickness_weight: float,
                recompute: bool) -> PlateCostTerms:
    """Shared matrix/matched cost, with only four live selected vectors.

    Matrix tiles broadcast the plate axes and never build a backward graph.
    Matched pairs select D4 on detached geometry, then gather the original
    reference offsets and recompute just the chosen four radial terms.
    Both paths subtract centers and relative offsets separately, preserving
    common-translation invariance without world-corner rounding or repair.
    The caller supplies FP32 tensors with autocast disabled.
    """
    center_delta = pred_centers - ref_centers
    with torch.no_grad():
        delta = _corner_difference(
            center_delta.detach()[..., None, None, :],
            pred_offsets.detach().unsqueeze(-2),
            ref_offsets.detach().unsqueeze(-3))
        best = _d4_minimum(delta, beta, corner_indices, permutations)
        del delta
    if recompute:
        chosen_ref = _gather_d4_corners(ref_offsets, best.indices, permutations)
        chosen = _corner_difference(center_delta[..., None, :], pred_offsets, chosen_ref)
        corner = _d4_mean(_radial_corner_terms(chosen, beta))
    else:
        corner = best.values

    abs_h = (pred_h - ref_h).abs()
    weighted_h = _weighted_thickness_rho(abs_h, beta, h0, thickness_weight)
    return PlateCostTerms(corner, weighted_h, abs_h)


def plate_cost_matrix(pred: Plate, target: Plate, beta: float, h0: float,
                      thickness_weight: float, *,
                      pair_chunk: int = DEFAULT_PAIR_CHUNK) -> torch.Tensor:
    """Detached FP32 [N,M] costs on the input device."""
    _validate_pair(pred, target)
    beta, h0, thickness_weight = _cost_parameters(beta, h0, thickness_weight)
    return _plate_cost_matrix(pred, target, beta, h0, thickness_weight,
                              pair_chunk=pair_chunk, host_assignment=False)


@torch.no_grad()
def _plate_cost_matrix(pred: Plate, target: Plate, beta: float, h0: float,
                       thickness_weight: float, *, pair_chunk: int,
                       host_assignment: bool):
    """Compute the same detached FP32 costs in bounded pair tiles.

    The public matrix stays FP32 on the input device. The private host
    assignment path instead owns one C-contiguous float64 matrix for
    SciPy: each already-computed FP32 tile is transferred and widened
    exactly, never recomputed in float64. Corner geometry is constructed
    once per set in both paths. Plates and cost scalars have already been
    validated at the public matching or sample-training boundary.
    """
    n, m = pred.center.shape[0], target.center.shape[0]
    if type(pair_chunk) is not int or pair_chunk < 1:
        raise ValueError("pair_chunk must be a positive integer")
    # The Hungarian matrix is genuinely detached in both AD modes.
    # no_grad alone leaves forward directions active, which can pollute
    # discrete D4 selection and perform needless directional work per tile.
    pred = Plate(*(x.detach() for x in pred.tensors()))
    target = Plate(*(x.detach() for x in target.tensors()))
    with fp32(pred.center):
        a = midplane_corners(pred, relative=True)
        b = midplane_corners(target, relative=True)
        pred_h, ref_h = pred.thickness[:, 0], target.thickness[:, 0]
        corner_indices, permutations = _d4_indices(a.device)
        costs = (np.empty((n, m), dtype=np.float64, order="C") if host_assignment
                 else a.new_empty((n, m), dtype=torch.float32))
        cols = min(m, pair_chunk)
        rows = max(1, pair_chunk // cols)
        for i in range(0, n, rows):
            for j in range(0, m, cols):
                si, sj = slice(i, i + rows), slice(j, j + cols)
                terms = _pair_terms(
                    pred.center[si, None], target.center[None, sj],
                    a[si, None], b[None, sj], pred_h[si, None], ref_h[None, sj],
                    corner_indices=corner_indices, permutations=permutations,
                    beta=beta, h0=h0, thickness_weight=thickness_weight,
                    recompute=False)
                tile = terms.total
                if host_assignment:
                    # Blocking transfer makes CPU reads safe and does not
                    # retain a bank of pending device copies. NumPy widens
                    # the FP32 words directly into the solver matrix.
                    costs[si, sj] = tile.cpu().numpy()
                else:
                    costs[si, sj] = tile
                del tile, terms
        return costs


def _require_finite_assignment_costs(costs: np.ndarray) -> None:
    """Check all solver costs without allocating a full quadratic mask."""
    flat = costs.reshape(-1)  # contiguous on both production paths
    for start in range(0, flat.size, _HOST_ASSIGNMENT_CHECK_PAIRS):
        if not np.isfinite(flat[start:start + _HOST_ASSIGNMENT_CHECK_PAIRS]).all():
            raise FloatingPointError("non-finite matching cost")


def _matched_plate_terms(pred: Plate, target: Plate, beta: float, h0: float,
                         thickness_weight: float) -> PlateCostTerms:
    """Elementwise costs for already validated original live pairs."""
    with fp32(pred.center):
        corner_indices, permutations = _d4_indices(pred.center.device)
        a = midplane_corners(pred, relative=True)
        b = midplane_corners(target, relative=True)
        return _pair_terms(
            pred.center, target.center, a, b,
            pred.thickness[:, 0], target.thickness[:, 0],
            corner_indices=corner_indices, permutations=permutations,
            beta=beta, h0=h0, thickness_weight=thickness_weight, recompute=True)


def matched_plate_terms(pred: Plate, target: Plate, beta: float, h0: float,
                        thickness_weight: float) -> PlateCostTerms:
    """Elementwise paired FP32 costs [N], retaining original gradients."""
    _validate_pair(pred, target, matched=True)
    beta, h0, thickness_weight = _cost_parameters(beta, h0, thickness_weight)
    return _matched_plate_terms(pred, target, beta, h0, thickness_weight)


def matched_plate_cost(pred: Plate, target: Plate, beta: float, h0: float,
                       thickness_weight: float) -> torch.Tensor:
    return matched_plate_terms(pred, target, beta, h0, thickness_weight).total


def _match_plate_set(pred: Plate, target: Plate, beta: float, h0: float,
                     thickness_weight: float, *, pair_chunk: int) -> PlateMatch:
    """One complete Hungarian assignment, then differentiable recompute.

    Small matrices cross to CPU once; large matrices are assembled directly
    in the contiguous host solver buffer, with identical FP32 tile costs.
    The original live plates are gathered only after the discrete solve.
    """
    n = pred.center.shape[0]
    host_assignment = n * n >= _HOST_ASSIGNMENT_MIN_PAIRS
    with torch.no_grad():
        # Include all cost construction and blocking D2H in a single
        # scope, regardless of which existing matrix assembly path is used.
        with phase("match.cost_matrix"):
            cost_cpu = _plate_cost_matrix(
                pred, target, beta, h0, thickness_weight,
                pair_chunk=pair_chunk, host_assignment=host_assignment)
            if not host_assignment:
                cost_cpu = cost_cpu.cpu().numpy()
        with phase("match.hungarian", device_time=False):
            _require_finite_assignment_costs(cost_cpu)
            row, col = linear_sum_assignment(cost_cpu)
            del cost_cpu
    with phase("match.matched_recompute"):
        with torch.no_grad():
            row_idx = torch.as_tensor(row, device=pred.center.device, dtype=torch.long)
            col_idx = torch.as_tensor(col, device=pred.center.device, dtype=torch.long)
        terms = _matched_plate_terms(
            take_plates(pred, row_idx), take_plates(target, col_idx),
            beta, h0, thickness_weight)
    return PlateMatch(row_idx, col_idx, terms)


def match_plate_set(pred: Plate, target: Plate, beta: float, h0: float,
                    thickness_weight: float, *,
                    pair_chunk: int = DEFAULT_PAIR_CHUNK) -> PlateMatch:
    """One global Hungarian assignment and live FP32 matched recompute."""
    _validate_pair(pred, target, matched=True)
    beta, h0, thickness_weight = _cost_parameters(beta, h0, thickness_weight)
    return _match_plate_set(pred, target, beta, h0, thickness_weight,
                            pair_chunk=pair_chunk)


def _eos_vector(eos_logits: Sequence[torch.Tensor]) -> torch.Tensor:
    # The sequence guard or standalone EOS boundary already checked metadata.
    # Stack the original tensors so EOS supervision remains differentiable.
    return torch.stack([x.reshape(()) for x in eos_logits])


def _weighted_plate_values(values: torch.Tensor, weight: float):
    """Unweighted detached Plate metric and stage-weighted live FP32 loss."""
    plate = _mean_nonnegative(values, 0)
    return plate.detach(), plate * weight


def _reduce_matched_plate(terms: PlateCostTerms, weight: float):
    """Reduce the actual selected live pair totals (DESIGN §5.3, §5.5)."""
    return _weighted_plate_values(terms.total, weight)


def _balanced_eos(logits: torch.Tensor) -> torch.Tensor:
    """Native FP32 BCE on logits: ADD target 0, terminal target 1.

    For binary targets BCE(x, 0) = softplus(x) and BCE(x, 1) =
    softplus(-x). Evaluate the signed logits directly, avoiding probability
    saturation followed by log, and give the two groups equal weight
    independently of the number of ADD steps.
    """
    with fp32(logits):
        add = F.softplus(logits[:-1]).mean(dtype=torch.float32)
        eos = F.softplus(-logits[-1])
        return 0.5 * add + 0.5 * eos


def _balanced_eos_values(logits: torch.Tensor, weight: float = 1.0):
    """Unweighted detached EOS metric and stage-weighted live FP32 loss."""
    eos = _balanced_eos(logits)
    return eos.detach(), eos * weight


def _reduce_sample_objective(terms, logits, plate_weight, eos_weight):
    """The only two formal loss components, using the selected live totals."""
    plate_metric, plate_value = _reduce_matched_plate(terms, plate_weight)
    eos_metric, eos_value = _balanced_eos_values(logits, eos_weight)
    return plate_value + eos_value, plate_metric, eos_metric


def balanced_eos_bce(eos_logits: Sequence[torch.Tensor]) -> torch.Tensor:
    """Equal weight for the ADD group and the single terminal EOS."""
    if len(eos_logits) < 2:
        raise ValueError("balanced EOS requires at least one ADD and one EOS")
    if not isinstance(eos_logits[0], torch.Tensor):
        raise ValueError("expected FP32 EOS logits")
    for logit in eos_logits:
        validate_eos_logit(logit, eos_logits[0].device)
    return _balanced_eos(_eos_vector(eos_logits))


def sample_training_loss(model, points: torch.Tensor, point_mask: torch.Tensor,
                         target_plates: Plate, *, amp: str, h0: float,
                         effective_loss: Mapping[str, float] | SampleObjective,
                         pair_chunk: int = DEFAULT_PAIR_CHUNK) -> SampleLoss:
    """One sample's only formal objective (DESIGN §6.1).

    `effective_loss` is the validated SampleObjective for this stage or
    StageConfig.effective_loss: beta and the two loss weights already
    include stage multipliers. The caller controls train/
    freeze modes, runtime configuration and backward/optimizer lifecycle.
    `h0` comes from the run's database metadata, never the current sample.

    N determines only the loop length. Neither targets nor the EOS decision
    feed back into the model. The terminal candidate is not an ADD.
    """
    target_plates.validate_shapes(device=points.device)
    n = target_plates.center.shape[0]
    if n < 1:
        raise ValueError("training requires at least one reference plate")
    if (points.ndim != 3 or points.shape[0] != 1 or points.shape[-1] != 3
            or points.dtype != torch.float32 or point_mask.shape != points.shape[:2]
            or point_mask.dtype != torch.bool or point_mask.device != points.device):
        raise ValueError("expected one FP32 [1,M,3] sample, bool mask and FP32 targets on one device")
    if amp not in ("fp32", "bf16"):
        raise ValueError("amp must be fp32 or bf16")
    objective = (effective_loss if isinstance(effective_loss, SampleObjective)
                 else SampleObjective(effective_loss, h0))
    if objective.h0 != h0:
        raise ValueError("sample objective h0 must match the run h0")

    pred_plates, pred_raw, eos_logits = [], [], []
    # Exactly one encode and N+1 self-predicted decode steps. Keep the
    # original ADD plates live both for history and for the final set loss;
    # neither targets nor any predicted EOS decision controls the rollout.
    with sample_autocast(points, amp):
        with phase("train.encode"):
            memory = model.encode(points, point_mask)
            state = model.init_decode_state(memory)
        with phase("train.decode"):
            prev = None
            decode_step = model.decode_step
            decode = profile_first_call("train.decode", decode_step)
            for t in range(n + 1):
                out, state = decode(memory, state, prev_plate=prev)
                decode = decode_step
                eos_logits.append(out.eos_logits)
                if t < n:
                    prev = out.plate
                    pred_plates.append(prev)
                    pred_raw.append(out.geometry_raw)
    # Release the outer cache and unused terminal geometry before the
    # combined guard and matching. The live ADDs and EOS logits retain
    # everything autograd needs, including the self-history graph.
    del memory, state, out, prev
    # Only ADD geometry and all N+1 EOS logits are supervised/checked.
    require_finite_predictions(pred_raw, pred_plates, eos_logits, device=points.device)
    del pred_raw

    with fp32(points):
        pred = stack_plates(pred_plates)
        logits = _eos_vector(eos_logits)
        del pred_plates, eos_logits
        with phase("train.match", device_time=False):
            match = _match_plate_set(
                pred, target_plates, objective.beta, objective.h0,
                objective.thickness_weight, pair_chunk=pair_chunk)
        with phase("train.loss_reduce"):
            terms = match.terms
            loss, plate_loss, eos_loss = _reduce_sample_objective(
                terms, logits, objective.plate, objective.eos)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("non-finite training loss")
            if not loss.requires_grad:
                raise RuntimeError("training loss has no gradient path")

            # Metrics are sample means, not plate-count-weighted window means.
            # The fixed 0-logit logging threshold does not affect the loss.
            with torch.no_grad():
                metrics = {
                    "loss": loss.detach(),
                    "loss_plate": plate_loss,
                    "loss_eos": eos_loss,
                    "corner_loss": _mean_nonnegative(terms.corner.detach(), 0),
                    "weighted_thickness_loss": _mean_nonnegative(terms.weighted_thickness.detach(), 0),
                    "thickness_mae_normalized": _mean_nonnegative(terms.thickness_mae_normalized.detach(), 0),
                    "add_accuracy": (logits[:-1] < 0).float().mean(),
                    "eos_accuracy": (logits[-1] >= 0).float(),
                }
    return SampleLoss(loss, metrics)
