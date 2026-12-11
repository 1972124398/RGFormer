"""FP32 unordered plate supervision and balanced EOS (DESIGN §5, §6.1).

The assignment is a discrete, per-sample CPU decision. Both its detached
cost matrix and the differentiable matched costs share the FP32 corner
difference, range-safe radial norm/kernel and D4 reduction. Only the selected four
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

from .stem_geometry import validate_raw_xyz
from ._precision import fp32, sample_autocast
from .measurement import (phase, profile_first_call, observe_training_rollout,
                          observe_assignment_matrix)
from .numeric_contract import require_fp32_scalar
from .generation import eos_logit_threshold
from .geometry import (D4_PERMUTATIONS, Plate, midplane_corners,
                       _PREDICTION_CHECK_STEPS, _prediction_block_validity,
                       _require_prediction_checks, stack_plates, take_plates,
                       validate_eos_logit, stable_spatial_norm)


# Internal scratch-space budget (plate pairs, not a plate-count limit).
# The N x N assignment matrix itself is required by the Hungarian solver.
DEFAULT_PAIR_CHUNK = 8192

# The solver owns one contiguous host float64 matrix.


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
    """One live, unscaled loss and detached scalar logging values.

    Loss/accuracy summaries are FP32; matched raw error summaries are FP64.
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
    """Validated run h0, stage coefficients and fixed logging cutoff.

    The cutoff affects diagnostic accuracy only, never the loss or history.

    A TrainingEngine constructs one per stage; standalone loss callers may
    still pass the original mapping and receive the same validation.
    """
    beta: float
    h0: float
    thickness_weight: float
    plate: float
    eos: float
    eos_cutoff: float

    def __init__(self, effective_loss: Mapping[str, float], h0: float, *,
                 eos_threshold: float = 0.5):
        beta, h0, thickness_weight = _cost_parameters(
            effective_loss["smooth_l1_beta"], h0, effective_loss["thickness_weight"])
        object.__setattr__(self, "beta", beta)
        object.__setattr__(self, "h0", h0)
        object.__setattr__(self, "thickness_weight", thickness_weight)
        object.__setattr__(self, "plate", require_fp32_scalar(
            effective_loss["plate"], "effective loss.plate", positive=True))
        object.__setattr__(self, "eos", require_fp32_scalar(
            effective_loss["eos"], "effective loss.eos", positive=True))
        object.__setattr__(self, "eos_cutoff", eos_logit_threshold(eos_threshold))


def _validate_pair(pred: Plate, target: Plate, *, matched: bool = False):
    pred.validate_shapes()
    target.validate_shapes(device=pred.center.device,
                           count=pred.center.shape[0] if matched else None)
    if pred.center.shape[0] == 0 or target.center.shape[0] == 0:
        raise ValueError("plate supervision requires nonempty predictions and targets")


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
    """Sample-local mean of FP32 terms with a wide sum, then FP32 output.

    A finite mean of nonnegative FP32 values cannot exceed FP32 range,
    but a native FP32 sum can overflow before division. Only the linear-size
    matched/sample reductions use FP64 accumulation; no cost matrix is widened
    on the device. Native autograd retains the equal-weight gradient.
    """
    return values.mean(dim=dim, dtype=torch.float64).float()


def _radial_corner_terms(delta: torch.Tensor, beta: float) -> torch.Tensor:
    """Radial SmoothL1 on the actual FP32 relative corner vectors.

    Share the same zero-safe, range-scaled Euclidean norm as learned
    spatial edges. A tiny nonzero vector must not become a zero-cost,
    zero-gradient coincidence merely because its squared length underflows.
    Both detached D4 selection and the selected live vectors use this path.
    """
    return _rho(stable_spatial_norm(delta), beta)


def _gather_d4_corners(ref_offsets, selection):
    """Gather four original reference offsets in the chosen D4 order."""
    permutations = torch.tensor(
        D4_PERMUTATIONS, device=selection.device, dtype=torch.long)
    columns = permutations[selection]
    offsets = ref_offsets.expand(*selection.shape, 4, 3)
    return offsets.gather(-2, columns[..., None].expand(*columns.shape, 3))


def _finish_d4_mean(total, scaled_total):
    """Keep ordinary opposite-pair arithmetic; avoid finite-mean overflow.

    The alternate sum uses quartered *original* nonnegative radial terms.
    It is needed only where the unscaled sum is not finite; neither path
    replaces an actual NaN or Inf radial term with finite data. There is no
    host synchronization or data-dependent solver/tile boundary.
    """
    return torch.where(torch.isfinite(total), total * 0.25, scaled_total)


def _d4_mean(values):
    """Four-term mean, with the same grouping in the live and matrix paths."""
    a, b, c, d = values.unbind(-1)
    total = (a + c) + (b + d)
    a, b, c, d = (values * 0.25).unbind(-1)
    return _finish_d4_mean(total, (a + c) + (b + d))


def _d4_pair_sums(radial):
    """Eight opposite-pair sums in the existing D4_PERMUTATIONS order."""
    even = radial[..., 0, :] + radial[..., 2, :].roll(2, dims=-1)
    odd = radial[..., 1, :] + radial[..., 3, :].roll(2, dims=-1)
    return torch.cat((even + odd.roll(-1, dims=-1),
                      even + odd.roll(1, dims=-1)), dim=-1)


@torch.no_grad()
def _d4_costs(delta, beta):
    """Eight detached means without an eight-by-four corner gather.

    Reuse the same opposite-pair grouping on both the ordinary and
    quartered FP32 radial bank. The latter protects the representable mean
    when its unscaled four-term sum overflows. All scratch remains within
    the current bounded pair tile.
    """
    radial = _radial_corner_terms(delta, beta)
    total = _d4_pair_sums(radial)
    return _finish_d4_mean(total, _d4_pair_sums(radial.mul_(0.25)))


def _corner_difference(center_delta, pred_offsets, ref_offsets):
    """World-corner difference in relative coordinates, in ordinary FP32."""
    return center_delta + (pred_offsets - ref_offsets)


def _pair_d4_costs(center_delta, pred_offsets, ref_offsets, beta):
    delta = _corner_difference(center_delta[..., None, None, :],
                               pred_offsets.unsqueeze(-2), ref_offsets.unsqueeze(-3))
    return _d4_costs(delta, beta)


def _pair_terms(pred_centers: torch.Tensor, ref_centers: torch.Tensor,
                pred_offsets: torch.Tensor, ref_offsets: torch.Tensor,
                pred_h: torch.Tensor, ref_h: torch.Tensor, *,
                beta: float, h0: float, thickness_weight: float,
                recompute: bool, selection_chunk: int | None = None) -> tuple[PlateCostTerms, torch.Tensor | None]:
    """Shared matrix/matched cost, with only four live selected vectors.

    Matrix tiles broadcast the plate axes and never build a backward graph.
    Matched pairs select D4 on detached geometry, then gather the original
    reference offsets and recompute just the chosen four radial terms.
    Both paths subtract centers and relative offsets separately, preserving
    common-translation invariance without world-corner rounding or repair.
    Return the selected vectors for matched diagnostics; matrix tiles return
    None and never build additional diagnostic arrays. The caller supplies
    FP32 tensors with autocast disabled.
    """
    center_delta = pred_centers - ref_centers
    chosen = None
    with torch.no_grad():
        dc, pa, rb = center_delta.detach(), pred_offsets.detach(), ref_offsets.detach()
        if recompute and selection_chunk is not None and dc.shape[0] > selection_chunk:
            # Production matched pairs are [N,...], not broadcasted matrix
            # axes. Keep just one D4 index per pair and bounded 4x4 scratch.
            selection = torch.empty(dc.shape[0], dtype=torch.long, device=dc.device)
            for start in range(0, dc.shape[0], selection_chunk):
                sl = slice(start, start + selection_chunk)
                selection[sl] = _pair_d4_costs(dc[sl], pa[sl], rb[sl], beta).argmin(dim=-1)
        elif recompute:
            selection = _pair_d4_costs(dc, pa, rb, beta).argmin(dim=-1)
        else:
            # Matrix tiles need values only, never a bank of D4 indices.
            corner = _pair_d4_costs(dc, pa, rb, beta).amin(dim=-1)
    if recompute:
        chosen_ref = _gather_d4_corners(ref_offsets, selection)
        chosen = _corner_difference(center_delta[..., None, :], pred_offsets, chosen_ref)
        corner = _d4_mean(_radial_corner_terms(chosen, beta))

    abs_h = (pred_h - ref_h).abs()
    weighted_h = _weighted_thickness_rho(abs_h, beta, h0, thickness_weight)
    return PlateCostTerms(corner, weighted_h, abs_h), chosen


@torch.no_grad()
def _plate_cost_tiles(pred: Plate, target: Plate, beta: float, h0: float,
                      thickness_weight: float, *, pair_chunk: int):
    """Yield detached FP32 costs in caller row/column order, one bounded tile at a time.

    The caller has validated the plates and cost scalars. Corner geometry
    is prepared once per set. No grad or autocast context spans a yield
    into the consumer; the generator's no_grad wrapper applies on resume.
    """
    n, m = pred.center.shape[0], target.center.shape[0]
    if type(pair_chunk) is not int or pair_chunk < 1:
        raise ValueError("pair_chunk must be a positive integer")
    pred = Plate(*(x.detach() for x in pred.tensors()))
    target = Plate(*(x.detach() for x in target.tensors()))
    with fp32(pred.center):
        a = midplane_corners(pred, relative=True)
        b = midplane_corners(target, relative=True)
        pred_h, ref_h = pred.thickness[:, 0], target.thickness[:, 0]
    cols = min(m, pair_chunk)
    rows = max(1, pair_chunk // cols)
    for i in range(0, n, rows):
        for j in range(0, m, cols):
            si, sj = slice(i, i + rows), slice(j, j + cols)
            with fp32(pred.center):
                terms, _ = _pair_terms(
                    pred.center[si, None], target.center[None, sj],
                    a[si, None], b[None, sj], pred_h[si, None], ref_h[None, sj],
                    beta=beta, h0=h0, thickness_weight=thickness_weight,
                    recompute=False)
                tile = terms.total
                del terms
            yield si, sj, tile
            del tile


def _host_assignment_costs(pred: Plate, target: Plate, beta: float, h0: float,
                           thickness_weight: float, *, pair_chunk: int) -> np.ndarray:
    """Stream the actual FP32 costs into the sole contiguous CPU solver matrix.

    Widen the transferred FP32 words exactly, check them before assignment,
    and release each tile before advancing the stream. Never allocate a
    complete device matrix or evaluate a second cost formula.
    """
    n, m = pred.center.shape[0], target.center.shape[0]
    costs = None
    tiles = largest = 0
    for si, sj, tile in _plate_cost_tiles(
            pred, target, beta, h0, thickness_weight, pair_chunk=pair_chunk):
        host_tile = tile.cpu().numpy()
        if not np.isfinite(host_tile).all():
            raise FloatingPointError("non-finite matching cost")
        if costs is None:
            costs = np.empty((n, m), dtype=np.float64, order="C")
        costs[si, sj] = host_tile
        tiles += 1
        largest = max(largest, tile.numel())
        del host_tile, tile
    # Validated matching inputs are nonempty, so at least one tile exists.
    observe_assignment_matrix(n=n, m=m, host_bytes=costs.nbytes,
                              tiles=tiles, largest_tile_pairs=largest)
    return costs


@torch.no_grad()
def _matched_error_metrics(chosen: torch.Tensor, pred: Plate, target: Plate,
                           h0: float) -> dict[str, torch.Tensor]:
    """Raw errors for exactly the selected Hungarian pairs and D4 corners.

    Reduce each plate equally within its sample. Widen before norms, thickness
    subtraction and division so small positive reference sizes or large relative
    errors do not create artificial FP32 zeros/infinities in the log. The corner
    vectors are the actual FP32 vectors selected by the loss, not a new D4
    search. All reference lengths/thicknesses are positive by the data contract.
    """
    corner = torch.linalg.vector_norm(chosen.detach().double(), dim=-1).mean(dim=-1)
    diagonal = torch.linalg.vector_norm(target.extent.detach().double(), dim=-1)
    ref_h = target.thickness[:, 0].detach().double()
    thickness = (pred.thickness[:, 0].detach().double() - ref_h).abs()
    return {
        "corner_mae_normalized": corner.mean(),
        "corner_mae_relative": (corner / diagonal).mean(),
        "thickness_mae_normalized": thickness.mean(),
        "thickness_mae_relative": (thickness / ref_h).mean(),
        "thickness_mae_over_h0": (thickness / h0).mean(),
    }


def _matched_plate_terms(pred: Plate, target: Plate, beta: float, h0: float,
                         thickness_weight: float, *,
                         diagnostics: dict[str, torch.Tensor] | None = None,
                         pair_chunk: int = DEFAULT_PAIR_CHUNK) -> PlateCostTerms:
    """Elementwise costs for already validated original live pairs."""
    with fp32(pred.center):
        a = midplane_corners(pred, relative=True)
        b = midplane_corners(target, relative=True)
        terms, chosen = _pair_terms(
            pred.center, target.center, a, b,
            pred.thickness[:, 0], target.thickness[:, 0],
            beta=beta, h0=h0, thickness_weight=thickness_weight, recompute=True,
            selection_chunk=pair_chunk)
        if diagnostics is not None:
            diagnostics.update(_matched_error_metrics(chosen, pred, target, h0))
        return terms


def matched_plate_terms(pred: Plate, target: Plate, beta: float, h0: float,
                        thickness_weight: float) -> PlateCostTerms:
    """Elementwise paired FP32 costs [N], retaining original gradients."""
    _validate_pair(pred, target, matched=True)
    beta, h0, thickness_weight = _cost_parameters(beta, h0, thickness_weight)
    return _matched_plate_terms(pred, target, beta, h0, thickness_weight)


def matched_plate_cost(pred: Plate, target: Plate, beta: float, h0: float,
                       thickness_weight: float) -> torch.Tensor:
    return matched_plate_terms(pred, target, beta, h0, thickness_weight).total


@torch.no_grad()
def _solve_plate_assignment(pred: Plate, target: Plate, beta: float, h0: float,
                            thickness_weight: float, *,
                            pair_chunk: int) -> tuple[np.ndarray, np.ndarray]:
    """Solve once on detached costs; return original prediction/reference rows.

    A reference permutation must not change which live prediction receives
    which target gradient even when several assignments have equal cost.
    Order columns by the stored reference parameters, not their input row
    numbers. This is only a solver tie convention: no geometry is changed
    and no perturbation, tolerance or extra objective is added to the costs.
    Equal parameter rows are interchangeable for prediction supervision.
    """
    n = pred.center.shape[0]
    with phase("match.cost_matrix"):
        if n > 1:
            # One linear-size detached CPU key, in field order: center,
            # rotation (row-major), extent, thickness. lexsort uses the last
            # key as primary. Preserve the original row identity for return.
            key = torch.cat([v.flatten(1) for v in target.tensors()], dim=1)
            key = key.cpu().numpy()
            order = np.lexsort(key.T[::-1])
            del key
            ordered = take_plates(
                target, torch.as_tensor(order, device=target.center.device,
                                        dtype=torch.long))
        else:
            order = np.arange(n, dtype=np.int64)
            ordered = target
        costs = _host_assignment_costs(
            pred, ordered, beta, h0, thickness_weight, pair_chunk=pair_chunk)
        del ordered
    with phase("match.hungarian", device_time=False):
        row, col = linear_sum_assignment(costs)
        del costs
        return row, order[col]


def _match_plate_set(pred: Plate, target: Plate, beta: float, h0: float,
                     thickness_weight: float, *, pair_chunk: int,
                     diagnostics: dict[str, torch.Tensor] | None = None) -> PlateMatch:
    """One complete discrete assignment, then differentiable matched costs."""
    row, col = _solve_plate_assignment(
        pred, target, beta, h0, thickness_weight, pair_chunk=pair_chunk)
    with phase("match.matched_recompute"):
        row_idx = torch.as_tensor(row, device=pred.center.device, dtype=torch.long)
        col_idx = torch.as_tensor(col, device=pred.center.device, dtype=torch.long)
        # For the complete square problem SciPy returns sorted rows 0..N-1.
        # Predictions are already in that order; only gather original targets.
        terms = _matched_plate_terms(
            pred, take_plates(target, col_idx), beta, h0, thickness_weight,
            diagnostics=diagnostics, pair_chunk=pair_chunk)
    return PlateMatch(row_idx, col_idx, terms)


def match_plate_set(pred: Plate, target: Plate, beta: float, h0: float,
                    thickness_weight: float, *,
                    pair_chunk: int = DEFAULT_PAIR_CHUNK) -> PlateMatch:
    """Global assignment in canonical reference order; original row indices."""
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


def _balanced_eos(logits: torch.Tensor, *,
                  diagnostics: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
    """Native FP32 BCE on logits: ADD target 0, terminal target 1.

    For binary targets BCE(x, 0) = softplus(x) and BCE(x, 1) =
    softplus(-x). Evaluate the signed logits directly, avoiding probability
    saturation followed by log, and give the two groups equal weight
    independently of the number of ADD steps.
    """
    with fp32(logits):
        add = _mean_nonnegative(F.softplus(logits[:-1]), 0)
        eos = F.softplus(-logits[-1])
        if diagnostics is not None:
            diagnostics["loss_eos_add"] = add.detach()
            diagnostics["loss_eos_terminal"] = eos.detach()
        # Two finite FP32 class means may have an unrepresentable sum,
        # while rounding their separate halves can erase subnormal terms.
        return ((add.double() + eos.double()) * 0.5).float()


def _balanced_eos_values(logits: torch.Tensor, weight: float = 1.0, *,
                         diagnostics: dict[str, torch.Tensor] | None = None):
    """Unweighted detached EOS metric and stage-weighted live FP32 loss."""
    eos = _balanced_eos(logits, diagnostics=diagnostics)
    return eos.detach(), eos * weight


def balanced_eos_bce(eos_logits: Sequence[torch.Tensor]) -> torch.Tensor:
    """Equal weight for the ADD group and the single terminal EOS."""
    if len(eos_logits) < 2:
        raise ValueError("balanced EOS requires at least one ADD and one EOS")
    if not isinstance(eos_logits[0], torch.Tensor):
        raise ValueError("expected FP32 EOS logits")
    for logit in eos_logits:
        validate_eos_logit(logit, eos_logits[0].device)
    return _balanced_eos(_eos_vector(eos_logits))


def _training_rollout(model, xyz: torch.Tensor, n: int, *,
                      device: torch.device, amp: str) -> tuple[Plate, torch.Tensor]:
    """Build the live N ADD plates and N+1 logits from one observation.

    Only the reference count crosses this boundary. No target geometry,
    matching result, loss weight or EOS cutoff is available to the rollout.
    Its last decode consumes the last ADD and contributes only an EOS logit;
    it cannot append a plate. Retain the original ADDs and their full history
    graph. Use the shared decode API without adding or replaying action steps.
    """
    pred_plates, pred_raw, eos_logits, checks = [], [], [], []
    with sample_autocast(device, amp):
        with phase("train.encode"):
            memory = model.encode(xyz)
            state = model.init_decode_state(memory)
        with phase("train.decode"):
            prev = None
            decode_step = model.decode_step
            decode = profile_first_call("train.decode", decode_step)
            for _ in range(n):
                out, state = decode(memory, state, prev_plate=prev)
                decode = decode_step
                # All N attempts are supervised ADDs even if the predicted
                # EOS score would stop an autonomous sequence.
                prev = out.plate
                pred_plates.append(prev)
                pred_raw.append(out.geometry_raw)
                eos_logits.append(out.eos_logits)
                if len(pred_raw) == _PREDICTION_CHECK_STEPS:
                    checks.append(_prediction_block_validity(
                        pred_raw, pred_plates[-len(pred_raw):], eos_logits[-len(pred_raw):],
                        device=device))
                    pred_raw.clear()

            # The terminal step sees the full live history, including the
            # Nth ADD. Its geometry is not inspected, matched or fed back.
            out, state = decode_step(memory, state, prev_plate=prev)
            eos_logits.append(out.eos_logits)

            # Release the outer cache and unused terminal geometry before matching.
            # The retained tensors keep all required autograd edges alive.
            del memory, state, out, prev
            remaining = len(pred_raw)
            checks.append(_prediction_block_validity(
                pred_raw, pred_plates[n - remaining:], eos_logits[n - remaining:], device=device))
            _require_prediction_checks(checks)
            observe_training_rollout(adds=len(pred_plates), steps=len(eos_logits),
                                     check_blocks=len(checks),
                                     largest_check_steps=min(n + 1, _PREDICTION_CHECK_STEPS))
            del pred_raw, checks
    with fp32(device):
        return stack_plates(pred_plates), _eos_vector(eos_logits)


def sample_training_loss(model, xyz: torch.Tensor,
                         target_plates: Plate, *, amp: str, h0: float,
                         effective_loss: Mapping[str, float] | SampleObjective,
                         pair_chunk: int = DEFAULT_PAIR_CHUNK) -> SampleLoss:
    """One sample's only formal objective (DESIGN §6.1).

    `effective_loss` is the validated SampleObjective for this stage or
    StageConfig.effective_loss: beta and the two loss weights already
    include stage multipliers. The caller controls train/
    freeze modes, runtime configuration and backward/optimizer lifecycle.
    `h0` comes from the run's database metadata, never the current sample.

    N determines only the loop length. Neither target values nor the EOS
    decision feed back into the model. Reference tensors are treated as fixed
    labels even if supplied with autograd history. The terminal candidate is
    not an ADD.
    """
    device = next(model.parameters()).device
    validate_raw_xyz(xyz)
    target_plates.validate_shapes(device=device)
    n = target_plates.center.shape[0]
    if n < 1:
        raise ValueError("training requires at least one reference plate")
    objective = (effective_loss if isinstance(effective_loss, SampleObjective)
                 else SampleObjective(effective_loss, h0))
    if objective.h0 != h0:
        raise ValueError("sample objective h0 must match the run h0")

    pred, logits = _training_rollout(model, xyz, n, device=device, amp=amp)
    # Only here does the full reference set enter the objective. Reference
    # geometry is immutable supervision, not a trainable input. Detach its
    # four fields without copying or changing their order/values. In
    # particular, a caller-supplied reference derived from another graph
    # must not provide a shortcut back to model parameters. The lower-level
    # paired-cost functions remain differentiable in either operand for
    # explicit mathematical use; the formal training objective is not.
    target_plates = Plate(*(value.detach() for value in target_plates.tensors()))
    metrics = {}
    with fp32(device):
        with phase("train.match", device_time=False):
            match = _match_plate_set(
                pred, target_plates, objective.beta, objective.h0,
                objective.thickness_weight, pair_chunk=pair_chunk,
                diagnostics=metrics)
        with phase("train.loss_reduce"):
            terms = match.terms
            plate_loss, plate_value = _weighted_plate_values(terms.total, objective.plate)
            eos_loss, eos_value = _balanced_eos_values(
                logits, objective.eos, diagnostics=metrics)
            loss = plate_value + eos_value
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("non-finite training loss")
            if not loss.requires_grad:
                raise RuntimeError("training loss has no gradient path")

            # Metrics are sample means, not plate-count-weighted window means.
            # Compare in FP64 so a non-representable cutoff is not rounded
            # to FP32 by tensor/scalar promotion. This is the same boundary
            # as the generator's Python-float comparison, including ties.
            # Only these N+1 detached diagnostic scalars are widened.
            with torch.no_grad():
                eos_decisions = logits.detach().to(torch.float64) >= objective.eos_cutoff
                metrics.update({
                    "loss": loss.detach(),
                    "loss_plate": plate_loss,
                    "loss_eos": eos_loss,
                    "corner_loss": _mean_nonnegative(terms.corner.detach(), 0),
                    "weighted_thickness_loss": _mean_nonnegative(terms.weighted_thickness.detach(), 0),
                    "add_accuracy": (~eos_decisions[:-1]).float().mean(),
                    "eos_accuracy": eos_decisions[-1].float(),
                })
    return SampleLoss(loss, metrics)
