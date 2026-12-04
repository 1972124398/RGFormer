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
from .data import EvaluationDataset, make_eval_loader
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
        own_index = index.new_reader()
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


def _failed(row, rules, status, *, phase, **diagnostics):
    """Attach zero/null geometry without changing known counts or actual EOS."""
    row.update(failed_geometry_metrics(rules, status=status),
               error_phase=phase, **diagnostics)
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
        return _failed(row, rules, "generation_failed", phase="generation")
    try:
        prediction = parameters_from_plates(result.plates, cancelled=cancelled)
        # The row already owns all generation diagnostics and the float64
        # bank owns its values. Fixed evaluation never exports the original
        # snapshots: release them before the potentially expensive scoring
        # integrals instead of keeping both representations live.
        del result
        row.update(evaluate_geometry(prediction, reference, rules,
                                     termination=row["termination"], cancelled=cancelled))
    except (Exception, KeyboardInterrupt) as exc:
        if isinstance(exc, GeometryEvaluationError):
            status, recoverable = "numerical_error", True
        else:
            status, recoverable = classify_execution_error(exc, torch.device("cpu"))
        message = str(exc)
        if status == "cancelled":
            # CPU scoring cancellation does not rewrite the actual generation EOS.
            row["evaluation_cancelled"] = True
            status, recoverable = "runtime_error", False
            message = message or "cancelled"
        return _failed(row, rules, status, phase="geometry",
                       error_type=type(exc).__name__, error=message,
                       recoverable=recoverable)
    return row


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
    """Ordinary binary64 sum / count; no exponent scaling or invented distance."""
    if count == 0:
        return None
    mean = math.fsum(values) / count
    if not math.isfinite(mean):
        raise ValueError("non-finite fixed evaluation mean")
    return mean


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

    n = len(distances)
    metrics = {
        "sample_count": k,
        "mean_c": _mean((row["C"] for row in samples), k),
        "mean_q": _mean((row["Q"] for row in samples), k),
        "mean_f": _mean((row["F"] for row in samples), k),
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
        metrics["mean_volume_iou"] = _mean((row["volume_iou"] for row in samples), k)
    return metrics


def ranking_key(evaluation: FixedEvaluation):
    """Strict lexicographic best key after Python round, or None if ineligible."""
    k = _validate_fixed_rows(evaluation.samples, evaluation.source)
    m = evaluation.metrics
    if (m["sample_count"] != k or m["nonempty_completion_count"] !=
            sum(_complete_sample(row) for row in evaluation.samples)):
        raise ValueError("fixed evaluation summary does not match completion rows")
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
                    try:
                        batch = next(batches)
                    except StopIteration:
                        raise RuntimeError(f"fixed evaluation loader ended before sample {i}") from None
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
                    if _sample_cancelled(row):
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
