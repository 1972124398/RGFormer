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
import math
import random

import numpy as np
import torch

from .config import inference_config, evaluation_config
from .data import EvaluationDataset, SnapshotIdentityError, SnapshotIndex, make_eval_loader
from .generation import generate, generation_session, eos_logit_threshold
from .runtime_errors import classify_execution_error, restore_actions
from .metrics import (GeometryEvaluationError, evaluate_geometry,
                      failed_geometry_metrics, parameters_from_plates)


@dataclass(frozen=True)
class FixedEvaluation:
    """A completed fixed set, with JSON-safe per-object diagnostics and summary."""
    source: dict
    rules: dict
    eos_threshold: float
    weights_kind: str
    samples: tuple[dict, ...]
    metrics: dict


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


def _validate_source(index, source, rules):
    # Identity establishment is a separate, run-start (or checkpoint) step.
    # Do not redraw or pre-read the geometry here, including failed records.
    k = min(rules["sample_count"], len(index))
    if (source["database_id"] != index.metadata.database_id
            or type(source["sample_count"]) is not int
            or source["sample_count"] != len(index)
            or type(source["actual_count"]) is not int
            or source["actual_count"] != k):
        raise ValueError("evaluation source does not match the fixed database/count")
    indices, ids = source["sample_indices"], source["sample_ids"]
    if (type(indices) is not list or type(ids) is not list
            or len(indices) != k or len(ids) != k
            or any(type(i) is not int or not 0 <= i < len(index) for i in indices)
            or indices != sorted(set(indices))
            or any(type(i) is not str or not i for i in ids)
            or len(set(ids)) != k):
        raise ValueError("invalid fixed evaluation identity set")


@contextmanager
def _evaluation_rng(seed, device):
    """Isolate all main-process model RNGs, including loader/setup failures."""
    py = random.getstate()
    np_state = np.random.get_state()
    cpu = torch.get_rng_state()
    # The production device is one CUDA GPU. Preserve all CUDA generators
    # if CUDA has been used (even for a CPU diagnostic in that process).
    use_cuda = device.type == "cuda" or torch.cuda.is_initialized()
    cuda = torch.cuda.get_rng_state_all() if use_cuda else None
    failure = None
    try:
        random.seed(seed)
        np.random.seed(seed % (1 << 32))
        # CPU default generator only; do not lazily seed unrelated devices.
        torch.random.default_generator.manual_seed(seed)
        if cuda is not None:
            torch.cuda.manual_seed_all(seed)
        yield
    except BaseException as exc:
        failure = exc
        raise
    finally:
        # Attempt every restore even when the CUDA context or another RNG
        # fails. An unsafe restore must not make a report eligible for saving.
        actions = []
        if cuda is not None:
            actions.append(("CUDA RNG", lambda: torch.cuda.set_rng_state_all(cuda)))
        actions.extend((
            ("CPU Torch RNG", lambda: torch.set_rng_state(cpu)),
            ("NumPy RNG", lambda: np.random.set_state(np_state)),
            ("Python RNG", lambda: random.setstate(py)),
        ))
        restore_actions(((f"{name} restoration", restore) for name, restore in actions),
                        failure)


@contextmanager
def _evaluation_batches(index, source, inference, config):
    # Separate index/connection lifecycle: never close or alter the live
    # training iterator's index or consume its generator.
    dataset = loader = iterator = own_index = None
    failure = None
    try:
        own_index = SnapshotIndex(index.path)
        if own_index.metadata != index.metadata:
            raise SnapshotIdentityError("database metadata changed during fixed evaluation")
        data = inference["data"]
        dataset = EvaluationDataset(own_index, data["num_points"],
                                    data["sampling"]["grid_resolution"],
                                    inference["sampling_seed"], source)
        loader = make_eval_loader(dataset, config["loader"], config["rules"]["seed"])
        iterator = iter(loader)
        yield iterator
    except BaseException as exc:
        failure = exc
        raise
    finally:
        def close_iterator():
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if shutdown is not None:
                shutdown()

        try:
            restore_actions((
                ("evaluation loader cleanup", close_iterator),
                ("evaluation index cleanup",
                 lambda: own_index.close() if own_index is not None else None),
            ), failure)
        finally:
            del iterator, loader, dataset


def _empty_row(sample):
    return {
        "sample_index": sample["sample_index"], "sample_id": sample["sample_id"],
        "reference_count": sample.get("reference_count"),
        "prediction_count": None, "termination": None,
        "elapsed_seconds": None, "decode_steps": None,
        "error_type": None, "error": None, "error_phase": None,
        "recoverable": True,
    }


def _failed(row, rules, status, *, phase, error_type=None, error=None,
            recoverable=True, termination=None):
    row.update(failed_geometry_metrics(rules, status=status))
    row.update(error_phase=phase, error_type=error_type, error=error,
               recoverable=recoverable)
    if termination is not None:
        row["termination"] = termination
    return row


def _evaluate_sample(model, sample, *, device, inference, config, threshold, cancelled):
    """One fixed slot. Reference parameters never enter the decoder."""
    rules = config["rules"]
    row = _empty_row(sample)
    if "termination" in sample:
        status = sample["termination"]
        return _failed(row, rules, status, phase="input",
                       error_type=sample["error_type"], error=sample["error"],
                       termination=status)

    reference = sample["reference_plates"]
    row["reference_count"] = len(reference["center"])
    try:
        points = sample["points"].to(device=device, non_blocking=config["loader"]["non_blocking"]).unsqueeze(0)
        mask = sample["point_mask"].to(device=device, non_blocking=config["loader"]["non_blocking"]).unsqueeze(0)
    except (Exception, KeyboardInterrupt) as exc:
        status, recoverable = classify_execution_error(exc, device)
        return _failed(row, rules, "generation_failed", phase="transfer",
                       error_type=type(exc).__name__, error=str(exc),
                       recoverable=recoverable, termination=status)
    try:
        result = generate(model, points, mask, amp=inference["amp"],
                          eos_threshold=threshold,
                          timeout_seconds=rules["sample_timeout_seconds"],
                          cancelled=cancelled)
    finally:
        del points, mask

    row.update(termination=result.termination, prediction_count=result.plate_count,
               elapsed_seconds=result.elapsed_seconds, decode_steps=result.decode_steps,
               error_type=result.error_type, error=result.error_message,
               recoverable=result.recoverable)
    if not result.normal_eos:
        # Never score a prefix of a failed autoregressive sequence. Avoid
        # costly conversions/integrals for arbitrary long failed prefixes.
        row.update(failed_geometry_metrics(rules, status="generation_failed"))
        row["error_phase"] = "generation"
        return row
    try:
        prediction = parameters_from_plates(result.plates, cancelled=cancelled)
        # The row already owns all generation diagnostics and the float64
        # bank owns its values. Fixed evaluation never exports the original
        # snapshots: release them before the potentially expensive scoring
        # integrals instead of keeping both representations live.
        del result
        row.update(evaluate_geometry(prediction, reference, rules,
                                     termination=row["termination"], cancelled=cancelled))
    except GeometryEvaluationError as exc:
        return _failed(row, rules, "numerical_error", phase="geometry",
                       error_type=type(exc).__name__, error=str(exc))
    except (Exception, KeyboardInterrupt) as exc:
        status, recoverable = classify_execution_error(exc, torch.device("cpu"))
        # Preserve the actual EOS, not a fictional generation failure.
        # Cancel during CPU scoring is overall cancellation, not a failed EOS.
        if status == "cancelled":
            # Preserve the actual generation EOS and exception type; a
            # KeyboardInterrupt subclass must also cancel the whole run.
            row["evaluation_cancelled"] = True
            return _failed(row, rules, "runtime_error", phase="geometry",
                           error_type=type(exc).__name__, error=str(exc) or "cancelled",
                           recoverable=False)
        return _failed(row, rules, status, phase="geometry",
                       error_type=type(exc).__name__, error=str(exc),
                       recoverable=recoverable)
    return row


def _complete_sample(row):
    return (row["termination"] == "eos" and (row["prediction_count"] or 0) > 0
            and row["geometry_status"] == "scored")


def _mean(values):
    """Equal-weight mean of finite nonnegative metrics, including subnormals."""
    if not values:
        return None
    largest = max(values)
    if largest == 0.0:
        return 0.0
    # A common binary scale prevents overflow in the sum without dividing
    # each tiny metric by K before summing. Restore the scale only once.
    _, power = math.frexp(largest)
    total = math.fsum(math.ldexp(value, -power) for value in values)
    return math.ldexp(total / len(values), power)


def reduce_fixed_samples(samples, source, rules):
    """DESIGN §7.3: K-denominator scores, successful-only distances/counts.

    No prefix, reordered/missing slot, cancellation or unsafe row is eligible.
    F is the mean of per-object F, not the harmonic mean of mean C and Q.
    """
    k = source["actual_count"]
    if (k < 1 or len(samples) != k
            or len(source["sample_indices"]) != k or len(source["sample_ids"]) != k):
        raise ValueError("cannot reduce an incomplete fixed evaluation")
    for row, index, ident in zip(samples, source["sample_indices"], source["sample_ids"]):
        if (row["sample_index"] != index or row["sample_id"] != ident
                or not row["recoverable"] or row["termination"] == "cancelled"):
            raise ValueError("invalid, cancelled or unsafe fixed evaluation slot")
    completed = [row for row in samples if _complete_sample(row)]
    distances = [row for row in completed if row["mean_distance"] is not None
                 and row["mean_normalized_distance"] is not None]
    # Board-count diagnostics are not geometry-distance diagnostics.
    # A normal empty EOS is an actual prediction of zero plates, not an
    # unknown or partial count. Include it in the "fewer" category, while
    # retaining zero geometry scores and no distance/best eligibility.
    # Failed geometry scoring is not a normally completed sample.
    compared = [row for row in samples if row["termination"] == "eos"
                and row["geometry_status"] in ("scored", "empty_prediction")
                and row["reference_count"] is not None
                and row["prediction_count"] is not None]
    terms = Counter(row["termination"] for row in samples)
    geometry = Counter(row["geometry_status"] for row in samples)
    metrics = {
        "sample_count": k,
        "mean_c": _mean([row["C"] for row in samples]),
        "mean_q": _mean([row["Q"] for row in samples]),
        "mean_f": _mean([row["F"] for row in samples]),
        "eos_count": terms["eos"], "eos_rate": terms["eos"] / k,
        "empty_eos_count": sum(row["termination"] == "eos" and row["prediction_count"] == 0
                               for row in samples),
        "nonempty_completion_count": len(completed),
        "nonempty_completion_rate": len(completed) / k,
        "failure_count": k - len(completed),
        "mean_distance": _mean([row["mean_distance"] for row in distances]),
        "mean_normalized_distance": _mean([row["mean_normalized_distance"] for row in distances]),
        "valid_distance_count": len(distances),
        "valid_plate_count": len(compared),
        "prediction_fewer_count": sum(r["prediction_count"] < r["reference_count"] for r in compared),
        "prediction_equal_count": sum(r["prediction_count"] == r["reference_count"] for r in compared),
        "prediction_more_count": sum(r["prediction_count"] > r["reference_count"] for r in compared),
        "termination_counts": dict(terms), "geometry_status_counts": dict(geometry),
    }
    if rules["volume_iou"]:
        metrics["mean_volume_iou"] = _mean([row["volume_iou"] for row in samples])
    return metrics


def ranking_key(evaluation: FixedEvaluation):
    """Strict lexicographic best key after Python round, or None if ineligible."""
    m = evaluation.metrics
    if (len(evaluation.samples) != evaluation.source["actual_count"]
            or m["sample_count"] != evaluation.source["actual_count"]
            or any(not row["recoverable"] or row["termination"] == "cancelled"
                   for row in evaluation.samples)):
        raise ValueError("only complete fixed evaluations can be ranked")
    if not m["nonempty_completion_count"]:
        return None
    d = evaluation.rules["ranking_decimals"]
    distance = m["mean_normalized_distance"]
    return (round(m["mean_f"], d), round(m["nonempty_completion_rate"], d),
            -round(distance, d) if distance is not None else -math.inf)


def is_better(candidate: FixedEvaluation, incumbent: FixedEvaluation | None):
    """Only comparable complete formal evaluations; exact rounded tie keeps best."""
    if incumbent is not None and (
            candidate.source != incumbent.source or candidate.rules != incumbent.rules
            or candidate.eos_threshold != incumbent.eos_threshold
            or candidate.weights_kind != incumbent.weights_kind):
        raise ValueError("cannot compare evaluations from different fixed settings")
    key = ranking_key(candidate)
    if key is None:
        return False
    old = ranking_key(incumbent) if incumbent is not None else None
    return old is None or key > old


def _fixed_evaluation(model, index, source, inference, config, *, device,
                      weights_kind, threshold, cancelled):
    rules = config["rules"]
    rows = []
    def check_cancel():
        if cancelled is not None and cancelled():
            raise EvaluationCancelled("fixed evaluation cancelled", source, rows)

    try:
        _validate_source(index, source, rules)
        check_cancel()
        with generation_session(model, inference):
            with _evaluation_batches(index, source, inference, config) as batches:
                for i, ident in zip(source["sample_indices"], source["sample_ids"]):
                    check_cancel()
                    batch = next(batches)
                    if not isinstance(batch, list) or len(batch) != 1:
                        raise RuntimeError("fixed evaluation requires ordered single-sample batches")
                    sample = batch[0]
                    if sample["sample_index"] != i or sample["sample_id"] != ident:
                        raise RuntimeError("evaluation loader identity/order mismatch")
                    check_cancel()
                    row = _evaluate_sample(model, sample, device=device, inference=inference,
                                           config=config, threshold=threshold, cancelled=cancelled)
                    rows.append(row)
                    del sample, batch
                    if (row["termination"] == "cancelled" or row.get("evaluation_cancelled", False)
                            or row["error_type"] == "KeyboardInterrupt"):
                        raise EvaluationCancelled("sample evaluation cancelled", source, rows)
                    if not row["recoverable"]:
                        raise EvaluationAborted(
                            f"unsafe evaluation failure at sample {i}: {row['error']}", source, rows)
                    check_cancel()
        # Cleanup and restoration must also succeed before a result is eligible.
        check_cancel()
        metrics = reduce_fixed_samples(rows, source, rules)
        return FixedEvaluation(deepcopy(source), deepcopy(rules), threshold,
                               weights_kind, tuple(rows), metrics)
    except (EvaluationAborted, EvaluationCancelled):
        raise
    except (Exception, KeyboardInterrupt) as exc:
        # Cleanup may attach notes before this exception reaches the formal
        # transaction boundary. Carry them into durable aborted diagnostics.
        if isinstance(exc, KeyboardInterrupt):
            error = EvaluationCancelled(str(exc) or "fixed evaluation interrupted", source, rows)
        else:
            error = EvaluationAborted(f"{type(exc).__name__}: {exc}", source, rows)
        for note in getattr(exc, "__notes__", ()):
            error.add_note(note)
        raise error from exc


@contextmanager
def _evaluation_transaction(source):
    """Convert setup/restore failures to incomplete-evaluation diagnostics.

    The holder receives a report only after all fixed slots finish. It is
    local to this transaction and never returned to the checkpoint writer
    when cleanup fails. Existing diagnostic rows and exception notes survive.
    """
    completed = []
    try:
        yield completed
    except (EvaluationAborted, EvaluationCancelled):
        raise
    except (Exception, KeyboardInterrupt) as exc:
        rows = completed[0].samples if completed else ()
        cls = EvaluationCancelled if isinstance(exc, KeyboardInterrupt) else EvaluationAborted
        message = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        error = cls(message, source, rows)
        for note in getattr(exc, "__notes__", ()):
            error.add_note(note)
        raise error from exc


def evaluate_fixed(model, index, source, inference, config, *, device,
                   weights_kind="raw", eos_threshold=None, cancelled=None):
    """Evaluate already-selected weights (e.g. loaded last/best) using saved rules.

    The caller establishes source with fixed_evaluation_source; this function
    never selects a replacement sample or changes model weights.
    """
    device = torch.device(device)
    threshold = inference["infer"]["eos_threshold"] if eos_threshold is None else eos_threshold
    eos_logit_threshold(threshold)
    if weights_kind not in ("raw", "ema"):
        raise ValueError("invalid evaluation weights kind")
    with _evaluation_transaction(source) as completed:
        with _evaluation_rng(config["rules"]["seed"], device):
            report = _fixed_evaluation(model, index, source, inference, config, device=device,
                                       weights_kind=weights_kind, threshold=float(threshold),
                                       cancelled=cancelled)
            completed.append(report)
        # Match the formal transaction: cancellation during RNG restoration
        # cannot escape as a completed independently evaluated report.
        if cancelled is not None and cancelled():
            raise EvaluationCancelled("fixed evaluation cancelled during restoration",
                                      report.source, report.samples)
    return report


def _cpu_snapshot(model):
    # state_dict() by itself aliases live state. CPU copy=True is essential
    # even for CPU diagnostics; never replace optimizer-owned parameters.
    return {name: value.detach().to(device="cpu", copy=True)
            for name, value in model.state_dict().items()}


def evaluate_formal(model, index, source, base_config, *, device, ema=None,
                    cancelled=None):
    """At an optimizer update boundary, evaluate base settings and restore raw.

    Both last snapshots and selected best weights are returned independently
    on CPU, only after all K slots and state restoration have succeeded.
    CheckpointWriter publishes these snapshots and owns selection across updates.
    """
    device = torch.device(device)
    inference = inference_config(base_config)
    config = evaluation_config(base_config)
    if any(param.grad is not None for param in model.parameters()):
        raise RuntimeError("formal evaluation requires a cleared-gradient update boundary")
    if torch.is_autocast_enabled(device.type):
        raise RuntimeError("formal evaluation must start outside training autocast")
    if base_config["train"]["ema"]["enabled"] != (ema is not None):
        raise ValueError("formal evaluation EMA state does not match the run configuration")
    threshold = inference["infer"]["eos_threshold"]
    eos_logit_threshold(threshold)
    kind = "ema" if config["rules"]["use_ema"] and ema is not None else "raw"
    with _evaluation_transaction(source) as completed:
        with _evaluation_rng(config["rules"]["seed"], device):
            raw = _cpu_snapshot(model)
            shadow = ema.snapshot("cpu") if ema is not None else None
            failure = None
            try:
                if kind == "ema":
                    model.load_state_dict(shadow, strict=True, assign=False)
                report = _fixed_evaluation(model, index, source, inference, config,
                                           device=device, weights_kind=kind,
                                           threshold=float(threshold), cancelled=cancelled)
                completed.append(report)
            except BaseException as exc:
                failure = exc
                raise
            finally:
                # Also restore when evaluating raw (e.g. a stateful buffer).
                # A failed EMA load may have copied only part of its state.
                try:
                    model.load_state_dict(raw, strict=True, assign=False)
                except BaseException as exc:
                    if failure is None:
                        exc.add_note("raw model restoration failed")
                        raise
                    failure.add_note(f"raw model restoration also failed: {exc!r}")
        # A stop arriving during raw or RNG restoration must prevent publication.
        if cancelled is not None and cancelled():
            raise EvaluationCancelled("fixed evaluation cancelled during restoration",
                                      report.source, report.samples)
    return FormalEvaluation(report, raw, shadow)


def evaluate_training_update(engine, update_record, *, cancelled=None):
    """Production integration at TrainingEngine's successful-update boundary.

    The checkpoint callback owns last/best persistence and event logging, not model
    execution. It must not call this on a stale or uncompleted update.
    """
    p = engine.progress
    if (engine.status != "running" or update_record.global_update != p.global_update
            or update_record.stage_update != p.stage_update
            or update_record.stage_index != p.stage_index or p.global_update < 1):
        raise RuntimeError("formal evaluation requires the current successful training update")
    if engine.ema is not None and engine.ema.last_update != p.global_update:
        raise RuntimeError("Weight EMA has not consumed the current update")
    return evaluate_formal(engine.model, engine.index, engine.evaluation_source,
                           engine.base_config, device=engine.device, ema=engine.ema,
                           cancelled=cancelled)
