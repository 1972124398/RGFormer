"""Fixed-set autonomous evaluation and formal raw/EMA transaction (DESIGN §7.3).

The same fixed evaluator serves training and later checkpoint diagnostics.
Only complete reports can be ranked. Neither sample errors nor partial ADD
geometry can silently disappear from the fixed denominator.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import math
import random
from time import perf_counter

import numpy as np
import torch

from .config import (inference_config, evaluation_config, BEST_RANKING_PROTOCOL,
                     FIXED_EVALUATION_PROTOCOL, MAX_RANKING_DECIMALS)
from .data import (EvaluationDataset, make_eval_loader,
                   validate_fixed_source, capture_model_rng, restore_model_rng,
                   loader_batches, SnapshotIndex, fixed_evaluation_source, derive_seed)
from .generation import (generate, generation_session, eos_logit_threshold,
                         generation_timeout_seconds, resolve_eos_threshold)
from .runtime_errors import classify_execution_error, restore_actions
from .device import execution_device
from ._precision import require_outside_autocast
from .optimization import snapshot_model_state
from .metrics import (GeometryEvaluationError, evaluate_geometry,
                      failed_geometry_metrics, parameters_from_plates,
                      ReferenceScale, measure_reference_scale,
                      SURFACE_PROTOCOL, SURFACE_BANDS, MATERIAL_PROTOCOL,
                      PLATE_MATCH_PROTOCOL, PLATE_MATCH_MEAN_ERRORS, DUPLICATE_PROTOCOL,
                      REFERENCE_COVERAGE_PROTOCOL, REFERENCE_SIZE_GROUPS,
                      surface_tolerance_ratios)


@dataclass(frozen=True)
class EvaluationProtocol:
    """Run-owned snapshot of the actual formal scoring inputs, not weight tensors.

    Construct once after selecting the fixed source. The owner keeps this
    snapshot private and hands out independent copies; stage configs never
    supply formal scoring inputs. The existing checkpoint fields serialize it.
    """
    source: dict
    inference: dict
    config: dict
    weights_kind: str

    @classmethod
    def from_run(cls, source, base, *, has_ema):
        return cls(deepcopy(source), inference_config(base), evaluation_config(base),
                   "ema" if base["evaluation"]["use_ema"] and has_ema else "raw")

    @property
    def eos_threshold(self):
        return float(self.inference["infer"]["eos_threshold"])


def execution_identity(inference, config):
    """Actual fixed evaluator's execution settings and failure contract.

    Historical saved configs can be re-scored, but this implementation always
    executes the current algorithms. Geometry/ranking identities are recorded
    separately in the reduced metrics.
    """
    return {"inference_config": deepcopy(inference),
            "evaluation_loader": deepcopy(config["loader"]),
            "fixed_protocol": FIXED_EVALUATION_PROTOCOL}


@dataclass(frozen=True)
class FixedEvaluation:
    """A completed fixed set, with JSON-safe per-object diagnostics and summary."""
    source: dict
    rules: dict
    eos_threshold: float
    weights_kind: str
    samples: tuple[dict, ...]
    metrics: dict
    # Numerical ranking_key remains useful for research comparisons, but only
    # a formal transaction may be used by the run's best publisher.
    purpose: str = "formal"
    execution: dict | None = None


@dataclass(frozen=True)
class BestIncumbent:
    """Committed formal best metadata, without weights or per-object rows.

    Construct only from a validated best publication or matching saved
    metadata. Candidates still require complete rows and their reducer.
    """
    source: dict
    rules: dict
    eos_threshold: float
    weights_kind: str
    metrics: dict
    execution: dict
    position: dict
    purpose: str = "formal"

    @classmethod
    def from_protocol(cls, protocol: EvaluationProtocol, position, metrics):
        return cls(deepcopy(protocol.source), deepcopy(protocol.config["rules"]),
                   protocol.eos_threshold, protocol.weights_kind, deepcopy(metrics),
                   execution_identity(protocol.inference, protocol.config),
                   deepcopy(position))


@dataclass(frozen=True)
class FormalEvaluation:
    """Independent CPU weight snapshots for checkpoint publication; raw model is already restored.

    No optimizer, RNG or sampler state is returned. The selected snapshot is
    the very one used for this evaluation, not a later copy of live tensors.
    """
    evaluation: FixedEvaluation
    raw: dict[str, torch.Tensor]
    ema: dict[str, torch.Tensor] | None

    @property
    def weights(self):
        return self.ema if self.evaluation.weights_kind == "ema" else self.raw


class EvaluationAborted(RuntimeError):
    """Unsafe/incomplete evaluation: diagnostic rows only, never a summary."""
    def __init__(self, message, source, samples):
        super().__init__(message)
        self.source = deepcopy(source)
        self.samples = tuple(deepcopy(samples))


class EvaluationCancelled(KeyboardInterrupt):
    """Cancellation must abort the training run, including outside generate."""
    def __init__(self, message, source, samples):
        super().__init__(message)
        self.source = deepcopy(source)
        self.samples = tuple(deepcopy(samples))


@contextmanager
def _evaluation_rng(seed, device):
    """Isolate main-process model RNGs, including setup and restoration."""
    state = capture_model_rng(device)
    failure = None
    try:
        random.seed(seed)
        np.random.seed(seed % (1 << 32))
        torch.random.default_generator.manual_seed(seed)
        if state["torch_cuda"] is not None:
            torch.cuda.manual_seed_all(seed)
        yield
    except BaseException as exc:
        failure = exc
        raise
    finally:
        restore_model_rng(state, device, failure=failure)


@contextmanager
def _evaluation_batches(index, source, inference, config):
    # The caller-owned training/validation index and training RNG are not owned here.
    # The independent reader stays live only until this finite evaluation ends.
    with index.new_reader() as own_index:
        dataset = EvaluationDataset(own_index, source)
        with loader_batches(make_eval_loader(
                dataset, config["loader"], config["rules"]["seed"])) as batches:
            yield batches


def _empty_row(sample):
    return {
        "sample_index": sample["sample_index"], "sample_id": sample["sample_id"],
        "reference_count": sample.get("reference_count"),
        "prediction_count": None, "termination": None,
        "elapsed_seconds": None, "geometry_seconds": None,
        "decode_steps": None, "eos_diagnostics": None,
        "error_type": None, "error": None, "error_phase": None,
        "recoverable": True,
    }


def _failed(row, rules, status, *, phase, scale=None, **diagnostics):
    """Attach zero/null quality without erasing completed reference evidence."""
    row.update(failed_geometry_metrics(rules, status=status, scale=scale),
               error_phase=phase, **diagnostics)
    return row


def _geometry_error(exc):
    if isinstance(exc, GeometryEvaluationError):
        return "numerical_error", True
    return classify_execution_error(exc, torch.device("cpu"))


def _failed_with_reference(row, reference, rules, status, *, phase,
                           cancelled, **diagnostics):
    """A primary failure already happened; measure only independently known ref.

    Do not replace the original error with a secondary reference error or
    perform additional work on cancelled/unsafe executions.
    """
    scale = ReferenceScale()
    row.update(error_phase=phase, **diagnostics)
    if (reference is not None and row["recoverable"]
            and row["termination"] != "cancelled"):
        started = perf_counter()
        try:
            measure_reference_scale(reference, rules, scale=scale, cancelled=cancelled)
        except (Exception, KeyboardInterrupt) as exc:
            secondary_status, recoverable = _geometry_error(exc)
            row["reference_scale_error"] = dict(
                status=secondary_status, error_type=type(exc).__name__,
                error=str(exc) or secondary_status)
            if secondary_status == "cancelled":
                row["evaluation_cancelled"] = True
            row["recoverable"] = row["recoverable"] and recoverable
        finally:
            row["geometry_seconds"] = perf_counter() - started
    return _failed(row, rules, status, phase=phase, scale=scale)


def _evaluate_sample(model, sample, *, device, inference, config, threshold, cancelled):
    """One fixed slot. Reference parameters never enter the decoder."""
    rules = config["rules"]
    row = _empty_row(sample)
    if "termination" in sample:
        status = sample["termination"]
        return _failed_with_reference(
            row, sample.get("reference_plates"), rules, status, phase="input",
            cancelled=cancelled, error_type=sample["error_type"],
            error=sample["error"], termination=status)

    reference = sample["reference_plates"]
    row["reference_count"] = len(reference["center"])
    xyz = sample.pop("xyz")
    row["input_point_count"] = len(xyz)
    try:
        result = generate(model, xyz, amp=inference["amp"],
                          eos_threshold=threshold,
                          timeout_seconds=rules["sample_timeout_seconds"],
                          cancelled=cancelled)
    finally:
        del xyz

    row.update(termination=result.termination, prediction_count=result.plate_count,
               elapsed_seconds=result.elapsed_seconds, decode_steps=result.decode_steps,
               eos_diagnostics=result.eos_record(),
               error_type=result.error_type, error=result.error_message,
               recoverable=result.recoverable)
    if not result.normal_eos:
        # Never score or convert a failed prefix. Its CPU snapshots can be
        # released before the independent reference-only calculation.
        del result
        return _failed_with_reference(
            row, reference, rules, "generation_failed", phase="generation",
            cancelled=cancelled)
    started = perf_counter()
    try:
        scale = ReferenceScale()
        scoring_started = False
        try:
            try:
                prediction = parameters_from_plates(result.plates, cancelled=cancelled)
            finally:
                # The row owns actual generation evidence; do not retain the
                # snapshots alongside the promoted bank or reference calculation.
                del result
            scoring_started = True
            row.update(evaluate_geometry(prediction, reference, rules,
                                         termination=row["termination"], cancelled=cancelled,
                                         scale=scale))
        except (Exception, KeyboardInterrupt) as exc:
            status, recoverable = _geometry_error(exc)
            message = str(exc)
            if status == "cancelled":
                # CPU scoring cancellation does not rewrite the actual generation EOS.
                row["evaluation_cancelled"] = True
                status, recoverable = "runtime_error", False
                message = message or "cancelled"
            diagnostics = dict(error_type=type(exc).__name__, error=message,
                               recoverable=recoverable)
            if scoring_started:
                return _failed(row, rules, status, phase="geometry", scale=scale,
                               **diagnostics)
        else:
            return row
        # Leave the exception handler first: its traceback may own a partially
        # allocated prediction bank. Never retry conversion or prediction scoring.
        return _failed_with_reference(row, reference, rules, status,
                                      phase="geometry", cancelled=cancelled,
                                      **diagnostics)
    finally:
        # Includes attempted conversion, scoring and any reference-only
        # fallback. Never feeds a timing value into the quality reducer.
        row["geometry_seconds"] = perf_counter() - started


def _complete_sample(row):
    count = row["prediction_count"]
    return (row["termination"] == "eos" and count is not None and count > 0
            and row["geometry_status"] == "scored")


def _sample_cancelled(row):
    return (row["termination"] == "cancelled" or row.get("evaluation_cancelled", False)
            or row.get("error_type") == "KeyboardInterrupt")


def _validate_fixed_rows(samples, source):
    """Only the complete, ordered, recoverable fixed set can be reduced or ranked."""
    k = source["actual_count"]
    if (type(k) is not int or k < 1 or len(samples) != k
            or len(source["sample_indices"]) != k or len(source["sample_ids"]) != k):
        raise ValueError("cannot reduce or rank an incomplete fixed evaluation")
    for row, index, ident in zip(samples, source["sample_indices"], source["sample_ids"]):
        if (row["sample_index"] != index or row["sample_id"] != ident
                or not row["recoverable"] or _sample_cancelled(row)):
            raise ValueError("invalid, cancelled or unsafe fixed evaluation slot")
    return k


def _mean(values, count):
    """Object-equal binary64 mean of already measured scalar diagnostics.

    Sum before division to retain representable subnormal contributions.
    A finite nonnegative mean can exist even when its intermediate sum
    exceeds binary64. In that exceptional case divide the exact sum of the
    stored binary64 values before converting back, rather than aborting an
    otherwise complete fixed evaluation or clipping the diagnostics.
    """
    if count == 0:
        return None
    values = tuple(values)
    try:
        mean = math.fsum(values) / count
    except OverflowError:
        mean = float(sum((Fraction(value) for value in values), Fraction(0)) / count)
    if not math.isfinite(mean):
        raise ValueError("non-finite fixed evaluation mean")
    return mean


def _reduce_plate_matches(samples):
    """Rates over scored/empty objects; paired errors over paired objects only."""
    valid, paired = [], []
    for row in samples:
        if row.get("plate_match_protocol") != PLATE_MATCH_PROTOCOL:
            raise ValueError("inconsistent plate matching evaluation protocol")
        record = row.get("plate_match")
        scored = (row["termination"] == "eos"
                  and row["geometry_status"] in ("scored", "empty_prediction"))
        if not scored:
            if record is not None:
                raise ValueError("failed geometry cannot have plate match evidence")
            continue
        if record is None:
            raise ValueError("scored geometry is missing plate match evidence")
        m = record["matched_count"]
        if (m + record["unmatched_prediction_count"] != row["prediction_count"]
                or m + record["unmatched_reference_count"] != row["reference_count"]
                or m != len(record["pairs"])):
            raise ValueError("plate match counts disagree with raw board counts")
        valid.append(record)
        if m:
            paired.append(record)
    nv, npair = len(valid), len(paired)
    summary = dict(
        valid_object_count=nv, paired_object_count=npair,
        total_matched_count=sum(r["matched_count"] for r in valid),
        total_unmatched_prediction_count=sum(r["unmatched_prediction_count"] for r in valid),
        total_unmatched_reference_count=sum(r["unmatched_reference_count"] for r in valid),
    )
    for name in ("precision", "recall", "f1"):
        summary[f"mean_{name}"] = _mean((r[name] for r in valid), nv)
    for key in PLATE_MATCH_MEAN_ERRORS:
        # An object with many matched boards must not carry more weight.
        summary[key] = _mean((r[key] for r in paired), npair)
    return summary


def _reduce_duplicates(samples):
    """Describe only known geometry; retain the integer total for ranking."""
    rates = []
    total = 0
    for row in samples:
        if row.get("duplicate_protocol") != DUPLICATE_PROTOCOL:
            raise ValueError("inconsistent duplicate evaluation protocol")
        count = row["duplicate_extra_count"]
        rate = row["duplicate_rate"]
        pairs = row["duplicate_pairs"]
        valid = (row["termination"] == "eos"
                 and row["geometry_status"] in ("scored", "empty_prediction"))
        if not valid:
            if any(v is not None for v in (count, rate, pairs)):
                raise ValueError("failed geometry cannot have duplicate evidence")
            continue
        pred = row["prediction_count"]
        if (type(pred) is not int or pred < 0 or type(count) is not int
                or not 0 <= count <= max(0, pred-1)
                or rate != (count/pred if pred else 0.)
                or not isinstance(pairs, list) or len(pairs) != count):
            raise ValueError("duplicate evidence disagrees with raw board count")
        rates.append(rate)
        total += count
    return dict(duplicate_protocol=DUPLICATE_PROTOCOL,
                valid_duplicate_object_count=len(rates),
                total_duplicate_extra_count=total,
                mean_duplicate_rate=_mean(rates, len(rates)))


def _reduce_reference_coverage(samples, k, rules):
    """Main local quality uses all K slots; size strata use valid objects only."""
    grid_count = rules["surface_grid_size"] ** 2
    values = []
    valid_count = 0
    groups = {name: [] for name in REFERENCE_SIZE_GROUPS}
    for row in samples:
        if row.get("reference_coverage_protocol") != REFERENCE_COVERAGE_PROTOCOL:
            raise ValueError("inconsistent reference coverage evaluation protocol")
        value = row["reference_equal_coverage"]
        plates = row["reference_plate_coverage"]
        strata = row["reference_size_groups"]
        if type(value) not in (int, float) or not 0.0 <= value <= 1.0:
            raise ValueError("invalid reference equal coverage")
        valid = (row["termination"] == "eos"
                 and row["geometry_status"] in ("scored", "empty_prediction"))
        if not valid:
            if value != 0.0 or plates is not None or strata is not None:
                raise ValueError("failed geometry cannot have local coverage evidence")
            values.append(0.0)
            continue
        n = row["reference_count"]
        if (type(n) is not int or n < 1 or not isinstance(plates, list)
                or len(plates) != n or not isinstance(strata, dict)
                or set(strata) != set(REFERENCE_SIZE_GROUPS)):
            raise ValueError("local coverage evidence disagrees with raw reference count")
        total_hits = 0
        for plate in plates:
            if (not isinstance(plate, dict) or set(plate) != {"hits", "coverage"}
                    or type(plate["hits"]) is not int
                    or not 0 <= plate["hits"] <= grid_count
                    or plate["coverage"] != plate["hits"] / grid_count):
                raise ValueError("invalid reference plate grid hit count")
            total_hits += plate["hits"]
        if value != total_hits / (n * grid_count):
            raise ValueError("reference equal coverage disagrees with grid hits")
        if row["geometry_status"] == "empty_prediction" and total_hits != 0:
            raise ValueError("empty prediction cannot cover any reference grid point")
        total_count = 0
        for name in REFERENCE_SIZE_GROUPS:
            group = strata[name]
            if not isinstance(group, dict) or set(group) != {"count", "mean_coverage"}:
                raise ValueError("invalid reference size group")
            count, mean = group["count"], group["mean_coverage"]
            if (type(count) is not int or not 0 <= count <= n
                    or (count == 0 and mean is not None)
                    or (count > 0 and (type(mean) not in (int, float)
                                       or not 0.0 <= mean <= 1.0))):
                raise ValueError("invalid reference size group count or mean")
            if count:
                if row["geometry_status"] == "empty_prediction" and mean != 0.0:
                    raise ValueError("empty prediction cannot have nonzero group coverage")
                groups[name].append(group)
            total_count += count
        # Every nonempty reference has at least half of its boards at/below
        # the median; equal-area ties can put every board in the small group.
        if total_count != n or strata["small"]["count"] < (n + 1) // 2:
            raise ValueError("reference size groups do not partition the raw reference")
        valid_count += 1
        values.append(value)
    summary = {
        name: dict(valid_object_count=len(records),
                   total_plate_count=sum(r["count"] for r in records),
                   mean_coverage=_mean((r["mean_coverage"] for r in records),
                                       len(records)))
        for name, records in groups.items()
    }
    return dict(reference_coverage_protocol=REFERENCE_COVERAGE_PROTOCOL,
                mean_reference_equal_coverage=_mean(values, k),
                valid_reference_coverage_object_count=valid_count,
                reference_size_groups=summary)


def _ranking_decimals(rules):
    d = rules["ranking_decimals"]
    if type(d) is not int or not 0 <= d <= MAX_RANKING_DECIMALS:
        raise ValueError(
            f"ranking_decimals={d!r} is incompatible with the current evaluation "
            f"protocol (expected 0..{MAX_RANKING_DECIMALS}); "
            "historical weights may still be deployed, but the saved rule cannot "
            "be silently changed")
    return d


def _ranking_components(samples, rules):
    """Exact, JSON-safe evidence for the one formal lexicographic key.

    Quantize each scored object independently; quantize each reference board
    from its actual grid hits before forming the exact object-equal fraction.
    Failures and empty EOS contribute zero to all three quality sums.
    No macro-average rounding, distance tie-break or decomposition penalty.
    """
    d = _ranking_decimals(rules)
    if not rules["volume_iou"]:
        return None
    scale = 10 ** d
    grid = rules["surface_grid_size"] ** 2
    surface_sum = material_sum = 0
    local_sum = Fraction(0)
    for row in samples:
        # Validate the bounded actual quality, not a rounded report mean.
        complete = _complete_sample(row)
        for name in ("F", "volume_iou"):
            value = row.get(name)
            if (type(value) not in (int, float) or not 0 <= value <= 1
                    or (not complete and value != 0)):
                raise ValueError(f"invalid {name} in formal ranking slot")
        if not complete:
            continue
        surface_sum += math.floor(scale * row["F"] + 0.5)
        material_sum += math.floor(scale * row["volume_iou"] + 0.5)
        plates = row["reference_plate_coverage"]
        # The reducer checks the original count, mapping and raw coverage
        # against these integer hit counts before computing the ranking.
        local_sum += Fraction(sum((2 * scale * plate["hits"] + grid) // (2 * grid)
                                  for plate in plates),
                              row["reference_count"])
    return dict(surface_sum=surface_sum, material_sum=material_sum,
                local_numerator=local_sum.numerator,
                local_denominator=local_sum.denominator)


def reduce_fixed_samples(samples, source, rules):
    """DESIGN §7.3: all K score rows, successful-only paired distances/counts."""
    k = _validate_fixed_rows(samples, source)
    terms, geometry = Counter(), Counter()
    completed = empty_eos = fewer = equal = more = 0
    distances, normalized = [], []
    for row in samples:
        termination, status = row["termination"], row["geometry_status"]
        terms[termination] += 1
        geometry[status] += 1
        if termination != "eos":
            continue
        pred, ref = row["prediction_count"], row["reference_count"]
        if pred == 0:
            empty_eos += 1
        if _complete_sample(row):
            completed += 1
            # Both distances describe the same successful object. A real zero
            # is valid; an undefined member leaves the pair out of both means.
            d, dn = row["mean_distance"], row["mean_normalized_distance"]
            if d is not None and dn is not None:
                distances.append(d)
                normalized.append(dn)
        # Empty normal EOS is a known zero-board result. A scored nonempty
        # result may have F=0 and still be a normal completion. Failed scoring
        # and failed-generation prefixes never contribute to board comparisons.
        if status in ("scored", "empty_prediction") and pred is not None and ref is not None:
            if pred < ref:
                fewer += 1
            elif pred == ref:
                equal += 1
            else:
                more += 1

    # Fixed K object slots are the denominator for every band, including
    # empty EOS and recoverable failures. Average F itself, not the harmonic
    # mean of aggregate C/Q. Tolerances are object-specific; only the ratio
    # is common to the fixed set.
    ratios = surface_tolerance_ratios(rules)
    for row in samples:
        bands = row["surface_by_tolerance"]
        if (row["surface_protocol"] != SURFACE_PROTOCOL
                or len(bands) != len(SURFACE_BANDS)
                or tuple(b["ratio"] for b in bands) != ratios
                or any(row[k] != bands[1][k] for k in ("C", "Q", "F"))):
            raise ValueError("inconsistent surface evaluation protocol or main band")
        # The same zero-quality contract applies to every tolerance band
        # and to auxiliary (material-disabled) evaluation, not just the
        # main F checked by the formal ranking reducer.
        complete = _complete_sample(row)
        for band in bands:
            for name in ("C", "Q", "F"):
                value = band[name]
                if (type(value) not in (int, float) or not 0.0 <= value <= 1.0
                        or (not complete and value != 0.0)):
                    raise ValueError(f"invalid surface {name} in fixed evaluation slot")
    surface = [
        dict(ratio=ratio, **{
            f"mean_{key.lower()}": _mean(
                (row["surface_by_tolerance"][i][key] for row in samples), k)
            for key in ("C", "Q", "F")})
        for i, ratio in enumerate(ratios)
    ]
    n = len(distances)
    metrics = {
        "sample_count": k,
        "plate_match_protocol": PLATE_MATCH_PROTOCOL,
        "plate_match": _reduce_plate_matches(samples),
        **_reduce_duplicates(samples),
        **_reduce_reference_coverage(samples, k, rules),
        "surface_protocol": SURFACE_PROTOCOL,
        "surface_by_tolerance": surface,
        "mean_c": surface[1]["mean_c"],
        "mean_q": surface[1]["mean_q"],
        "mean_f": surface[1]["mean_f"],
        "eos_count": terms["eos"], "eos_rate": terms["eos"] / k,
        "empty_eos_count": empty_eos,
        "nonempty_completion_count": completed,
        "nonempty_completion_rate": completed / k,
        "failure_count": k - completed,
        "mean_distance": _mean(distances, n),
        "mean_normalized_distance": _mean(normalized, n),
        "valid_distance_count": n,
        "valid_plate_count": fewer + equal + more,
        "prediction_fewer_count": fewer,
        "prediction_equal_count": equal,
        "prediction_more_count": more,
        "termination_counts": dict(terms), "geometry_status_counts": dict(geometry),
    }
    if rules["volume_iou"]:
        for row in samples:
            if row.get("material_protocol") != MATERIAL_PROTOCOL:
                raise ValueError("inconsistent material evaluation protocol")
            value = row.get("volume_iou")
            if (type(value) not in (int, float) or not 0.0 <= value <= 1.0
                    or (not _complete_sample(row) and value != 0.0)):
                raise ValueError("invalid material IoU in fixed evaluation slot")
        metrics["material_protocol"] = MATERIAL_PROTOCOL
        metrics["mean_volume_iou"] = _mean((row["volume_iou"] for row in samples), k)
    elif any("material_protocol" in row or "volume_iou" in row for row in samples):
        raise ValueError("material evaluation protocol is disabled")
    metrics["ranking_protocol"] = BEST_RANKING_PROTOCOL
    metrics["ranking_components"] = _ranking_components(samples, rules)
    return metrics


def ranking_key(evaluation: FixedEvaluation):
    """Return the exact formal key, or None for auxiliary/all-failed reports.

    Reuse the fixed reducer so the persisted ranking evidence and descriptive
    summary must agree with complete, ordered, recoverable sample rows.
    The local term remains rational through comparison, not a rounded float.
    """
    m = evaluation.metrics
    if m.get("ranking_protocol") != BEST_RANKING_PROTOCOL:
        raise ValueError("best candidate requires current ranking protocol")
    if reduce_fixed_samples(evaluation.samples, evaluation.source, evaluation.rules) != m:
        raise ValueError("formal evaluation summary disagrees with sample rows")
    return ranking_summary_key(m, evaluation.rules)


def ranking_summary_key(metrics, rules):
    """Exact key of an already validated summary (never a candidate by itself)."""
    if metrics.get("ranking_protocol") != BEST_RANKING_PROTOCOL:
        raise ValueError("best summary requires current ranking protocol")
    if not rules["volume_iou"] or not metrics["nonempty_completion_count"]:
        return None
    q = metrics["ranking_components"]
    return (q["surface_sum"], q["material_sum"],
            Fraction(q["local_numerator"], q["local_denominator"]),
            metrics["nonempty_completion_count"], -metrics["total_duplicate_extra_count"])


def is_better(candidate: FixedEvaluation,
              incumbent: FixedEvaluation | BestIncumbent | None):
    """Only comparable complete formal evaluations; exact key tie keeps best."""
    if candidate.purpose != "formal" or (incumbent is not None and incumbent.purpose != "formal"):
        raise ValueError("only formal evaluations may participate in best selection")
    if incumbent is not None and (
            candidate.execution != incumbent.execution
            or candidate.source != incumbent.source or candidate.rules != incumbent.rules
            or candidate.metrics.get("ranking_protocol") != incumbent.metrics.get("ranking_protocol")
            or candidate.metrics.get("surface_protocol") != incumbent.metrics.get("surface_protocol")
            or candidate.metrics.get("material_protocol") != incumbent.metrics.get("material_protocol")
            or candidate.metrics.get("plate_match_protocol") != incumbent.metrics.get("plate_match_protocol")
            or candidate.metrics.get("duplicate_protocol") != incumbent.metrics.get("duplicate_protocol")
            or candidate.metrics.get("reference_coverage_protocol") != incumbent.metrics.get("reference_coverage_protocol")
            or candidate.eos_threshold != incumbent.eos_threshold
            or candidate.weights_kind != incumbent.weights_kind):
        raise ValueError("cannot compare evaluations from different fixed settings")
    if not isinstance(candidate, FixedEvaluation):
        raise ValueError("best candidate requires a complete fixed evaluation")
    key = ranking_key(candidate)
    if key is None:
        return False
    if isinstance(incumbent, BestIncumbent):
        old = ranking_summary_key(incumbent.metrics, incumbent.rules)
        if old is None:
            raise ValueError("committed best must have an eligible ranking key")
    else:
        old = ranking_key(incumbent) if incumbent is not None else None
    return old is None or key > old


def fixed_report_context(source, inference, config, *, weights_kind, eos_threshold,
                         purpose, device):
    """Common provenance for completed and interrupted fixed-set reports.

    Actual execution settings, not a stage override or the saved checkpoint's
    historical algorithm label. The source contains the full ordered identities.
    """
    rules = config["rules"]
    return {
        "evaluation_source": deepcopy(source),
        "evaluation_rules": deepcopy(rules),
        "evaluation_loader": deepcopy(config["loader"]),
        "evaluation_protocol": FIXED_EVALUATION_PROTOCOL,
        "ranking_protocol": BEST_RANKING_PROTOCOL,
        "evaluation_purpose": purpose,
        "weights_kind": weights_kind,
        "eos_threshold": float(eos_threshold),
        "device": str(device),
        "amp": inference["amp"],
        "evaluation_compute": deepcopy(inference["compute"]),
        "timeout_seconds": rules["sample_timeout_seconds"],
    }


def fixed_result_fields(result):
    """Project a finished transaction or its diagnostic prefix, without re-scoring.

    A completed fixed evaluation may have failed slots. An interrupted
    transaction has no valid aggregate, even if all K rows were recorded
    before cancellation or restoration failure. Best eligibility is distinct
    from actually improving the incumbent and from publishing a checkpoint.
    """
    fields = {"samples": list(result.samples),
              "recorded_sample_count": len(result.samples)}
    if isinstance(result, FixedEvaluation):
        fields.update(status="completed", metrics=result.metrics,
                      formal_best_eligible=(
                          result.purpose == "formal" and result.rules["volume_iou"]
                          and result.metrics["nonempty_completion_count"] > 0))
    else:
        fields.update(status=("cancelled" if isinstance(result, EvaluationCancelled)
                              else "aborted"), metrics=None, formal_best_eligible=False,
                      error_type=type(result).__name__, error_message=str(result),
                      error_notes=list(getattr(result, "__notes__", ())))
    return fields


def _check_cancel(cancelled, source, rows, message="fixed evaluation cancelled"):
    if cancelled is not None and cancelled():
        raise EvaluationCancelled(message, source, rows)


def _fixed_evaluation(model, index, source, inference, config, *, device,
                      threshold, cancelled, rows):
    """Execute the ordered slots; the transaction owns rows through cleanup."""
    with (generation_session(model, inference),
          _evaluation_batches(index, source, inference, config) as batches):
        batch = sample = None
        try:
            for i, ident in zip(source["sample_indices"], source["sample_ids"]):
                _check_cancel(cancelled, source, rows)
                try:
                    batch = next(batches)
                except StopIteration:
                    raise RuntimeError(f"fixed evaluation loader ended before sample {i}") from None
                if not isinstance(batch, list) or len(batch) != 1:
                    raise RuntimeError("fixed evaluation requires ordered single-sample batches")
                sample = batch.pop()
                batch = None
                if sample["sample_index"] != i or sample["sample_id"] != ident:
                    raise RuntimeError("evaluation loader identity/order mismatch")
                _check_cancel(cancelled, source, rows)
                row = _evaluate_sample(model, sample, device=device, inference=inference,
                                       config=config, threshold=threshold, cancelled=cancelled)
                rows.append(row)
                sample = None
                if _sample_cancelled(row):
                    raise EvaluationCancelled("sample evaluation cancelled", source, rows)
                if not row["recoverable"]:
                    raise EvaluationAborted(
                        f"unsafe evaluation failure at sample {i}: {row['error']}", source, rows)
                _check_cancel(cancelled, source, rows)
        finally:
            # Release even a malformed delivered list, not just normally
            # consumed samples; the loader context shuts down its workers.
            if isinstance(batch, list):
                batch.clear()
            batch = sample = batches = None


def evaluation_failure(exc, source, rows):
    """Normalize an incomplete fixed evaluation once, preserving its diagnostics.

    Also used for independent evaluation's outer index/publication boundary.
    An already classified error retains identity, sample rows and cleanup notes.
    """
    if isinstance(exc, (EvaluationAborted, EvaluationCancelled)):
        return exc
    cls = EvaluationCancelled if isinstance(exc, KeyboardInterrupt) else EvaluationAborted
    message = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    error = cls(message, source, rows)
    for note in getattr(exc, "__notes__", ()):
        error.add_note(note)
    return error


def _evaluation_transaction(model, index, source, inference, config, *, device,
                            weights_kind, threshold, cancelled, formal=False, ema=None,
                            purpose="independent"):
    """Common fixed-set execution, with optional formal weight ownership.

    Rows remain available through loader, runtime, raw and RNG restoration.
    Only the training boundary needs snapshots: independent checkpoint
    evaluation already owns its loaded model and must not copy its weights.
    """
    require_outside_autocast()
    if cancelled is not None and not callable(cancelled):
        raise TypeError("cancelled must be a callable or None")
    device = execution_device(device, bf16=inference["amp"] == "bf16")
    if next(model.parameters()).device != device:
        raise ValueError("evaluation device does not match the actual model device")
    eos_logit_threshold(threshold)
    if weights_kind not in ("raw", "ema"):
        raise ValueError("invalid evaluation weights kind")
    threshold = float(threshold)
    rules = config["rules"]
    # A historical schema-5 model may still be deployable even when its
    # saved ranking precision cannot be executed by today's reducer.
    # Reject before decoding/CPU geometry work, never after all K objects.
    _ranking_decimals(rules)
    # Do not enter a fixed-set transaction with an unbounded generator,
    # even when called directly with an already-resolved Python mapping.
    generation_timeout_seconds(rules["sample_timeout_seconds"], required=True)
    rows = []
    raw = shadow = None
    try:
        with _evaluation_rng(rules["seed"], device):
            validate_fixed_source(index, source, count=rules["sample_count"])
            _check_cancel(cancelled, source, rows)
            if formal:
                raw = snapshot_model_state(model)
                shadow = ema.snapshot("cpu") if ema is not None else None

            failure = None
            try:
                if formal and weights_kind == "ema":
                    model.load_state_dict(shadow, strict=True, assign=False)
                _fixed_evaluation(model, index, source, inference, config,
                                  device=device, threshold=threshold,
                                  cancelled=cancelled, rows=rows)
                _check_cancel(cancelled, source, rows)
                report = FixedEvaluation(deepcopy(source), deepcopy(rules), threshold,
                                         weights_kind, tuple(rows),
                                         reduce_fixed_samples(rows, source, rules),
                                         purpose="formal" if formal else purpose,
                                         execution=execution_identity(inference, config))
            except BaseException as exc:
                failure = exc
                raise
            finally:
                # Restore even for raw scoring (persistent buffers), and if
                # loading EMA failed after copying only part of its state.
                if formal:
                    restore_actions((
                        ("raw model restoration",
                         lambda: model.load_state_dict(raw, strict=True, assign=False)),
                    ), failure)
        _check_cancel(cancelled, source, rows,
                      "fixed evaluation cancelled during restoration")
    except (Exception, KeyboardInterrupt) as exc:
        error = evaluation_failure(exc, source, rows)
        if error is exc:
            raise
        raise error from exc
    return FormalEvaluation(report, raw, shadow) if formal else report


def evaluate_fixed(model, index, source, inference, config, *, device,
                   weights_kind="raw", eos_threshold=None, cancelled=None,
                   purpose="independent"):
    """Score already-selected weights; never a formal best candidate."""
    if purpose not in ("independent", "diagnostic"):
        raise ValueError("fixed scoring outside a formal transaction is independent or diagnostic")
    threshold = resolve_eos_threshold(inference, eos_threshold)
    return _evaluation_transaction(
        model, index, source, inference, config, device=device,
        weights_kind=weights_kind, threshold=threshold, cancelled=cancelled,
        purpose=purpose)


def evaluate_formal(model, index, protocol, *, device, ema=None, cancelled=None):
    """Execute exactly the run-owned effective protocol, independent of stages."""
    if any(param.grad is not None for param in model.parameters()):
        raise RuntimeError("formal evaluation requires a cleared-gradient update boundary")
    if protocol.weights_kind == "ema" and ema is None:
        raise ValueError("frozen formal evaluation requires EMA weights")
    return _evaluation_transaction(
        model, index, protocol.source, protocol.inference, protocol.config,
        device=device, weights_kind=protocol.weights_kind,
        threshold=protocol.eos_threshold, cancelled=cancelled, formal=True, ema=ema)


def evaluate_training_update(engine, update_record, *, cancelled=None):
    """Production integration at TrainingEngine's successful-update boundary.

    The checkpoint callback owns last/best persistence and event logging, not model
    execution. It must not call this on a stale or uncompleted update.
    """
    # Only the engine owns the schedule and the completed update boundary.
    # This also rejects a non-evaluation update before any fixed-set work.
    engine._require_evaluation_position(update_record)
    return evaluate_formal(
        engine.model, engine.evaluation_index, engine.formal_evaluation_protocol(),
        device=engine.device, ema=engine.ema, cancelled=cancelled)


def run_checkpoint_evaluation(
    *,
    config: Path | None = None,
    database: Path | None = None,
    checkpoint: Path,
    output: Path,
    weights: str | None = None,
    eos_threshold: float | None = None,
    device: str | torch.device = "cuda:0",
    cancelled=None,
) -> dict:
    """Publish and return independent checkpoint evaluation, with no training-directory dependency.

    CUDA:0 is the default; callers and the CLI may select an explicit device.
    Never fall back silently. Select exactly one explicit scoring database,
    directly or via external YAML's data.database. Neither changes saved rules.
    """
    from .checkpoint import load_checkpoint_model
    from .config import load_checkpoint_database
    from .metrics import geometry_protocols
    from .export import reserve_evaluation_directory, write_json_result

    if (config is None) == (database is None):
        raise ValueError("checkpoint evaluation requires exactly one of config or database")
    if cancelled is not None and not callable(cancelled):
        raise TypeError("cancelled must be callable or None")
    def check_preparation_cancelled():
        if cancelled is not None and cancelled():
            raise KeyboardInterrupt("fixed evaluation cancelled before source establishment")

    with reserve_evaluation_directory(output) as output:
        check_preparation_cancelled()
        database_path = (load_checkpoint_database(config) if config is not None
                         else Path(database).resolve())
        check_preparation_cancelled()
        loaded = load_checkpoint_model(checkpoint, weights=weights, device=device)
        check_preparation_cancelled()
        inference, evaluation = loaded.inference_config, loaded.evaluation_config
        rules = evaluation["rules"]
        threshold = resolve_eos_threshold(inference, eos_threshold)
        meta = loaded.metadata
        provenance = {
            **loaded.provenance(),
            "evaluation_mode": "checkpoint",
            "database": str(database_path),
            "geometry_protocols": geometry_protocols(rules),
            # Preserve the original evidence separately even for a different
            # bank, source, threshold, or historical algorithm. Only `metrics`
            # is the result of this independent execution.
            "checkpoint_evaluation_source": deepcopy(meta["evaluation_source"]),
            "checkpoint_evaluation_metrics": deepcopy(meta["evaluation_metrics"]),
        }
        if rules["volume_iou"]:
            provenance["eval_integral_seed"] = derive_seed(rules["seed"], "eval_integral")
        source = report = None
        started = perf_counter()
        try:
            with SnapshotIndex(database_path) as index:
                saved_source = meta["evaluation_source"]
                # Same identity reuses the exact saved slots and role (including
                # unlabelled historical sources). A new explicit database is
                # external scoring, not automatically an independent validation set.
                source_kind = (None if saved_source["database_id"] == index.metadata.database_id
                               else "external")
                source = fixed_evaluation_source(index, rules["sample_count"], rules["seed"],
                                                 saved=saved_source, source_kind=source_kind)
                provenance.update(fixed_report_context(
                    source, inference, evaluation, weights_kind=loaded.weights_kind,
                    eos_threshold=threshold, purpose="independent", device=loaded.device))
                # Only effective changes matter: an explicit override equal to
                # the saved value is still the same setting. Historical labels
                # are not silently upgraded even when re-scoring their weights.
                differences = []
                if source != saved_source:
                    differences.append("evaluation_source")
                if loaded.weights_kind != meta["weights_kind"]:
                    differences.append("weights_kind")
                if float(threshold) != float(inference["infer"]["eos_threshold"]):
                    differences.append("eos_threshold")
                if evaluation.get("fixed_protocol") != FIXED_EVALUATION_PROTOCOL:
                    differences.append("fixed_protocol")
                if evaluation.get("ranking_protocol") != BEST_RANKING_PROTOCOL:
                    differences.append("ranking_protocol")
                for key, current in provenance["geometry_protocols"].items():
                    if meta["evaluation_metrics"].get(key) != current:
                        differences.append(key)
                provenance["protocol_differences"] = differences
                provenance["protocol_relation"] = (
                    "different_protocol" if differences else "same_saved_protocol")
                if cancelled is not None and cancelled():
                    raise EvaluationCancelled("fixed evaluation cancelled before generation",
                                              source, ())
                report = evaluate_fixed(
                    loaded.model, index, source, inference, evaluation, device=loaded.device,
                    weights_kind=loaded.weights_kind, eos_threshold=threshold, cancelled=cancelled)
            # The caller-owned index is also part of the success boundary.
            if cancelled is not None and cancelled():
                raise EvaluationCancelled("fixed evaluation cancelled before publication",
                                          report.source, report.samples)
        except (Exception, KeyboardInterrupt) as exc:
            if source is None:
                # An invalid database/fixed identity set cannot be represented
                # as a sample-level failure of an established evaluation.
                raise
            error = evaluation_failure(exc, source,
                                       report.samples if report is not None else ())
            # Even if all rows ran, failed index cleanup/cancellation makes them
            # diagnostic only. A failed diagnostic write must not replace the
            # execution failure (especially KeyboardInterrupt).
            try:
                write_json_result(output / "metrics.json", dict(
                    provenance, **fixed_result_fields(error),
                    evaluation_seconds=perf_counter() - started))
            except BaseException as write_error:
                error.add_note(f"evaluation diagnostic write also failed: {write_error!r}")
            if error is exc:
                raise
            raise error from exc
        published = dict(provenance, **fixed_result_fields(report),
                         evaluation_seconds=perf_counter() - started)
        write_json_result(output / "metrics.json", published)
        return published
