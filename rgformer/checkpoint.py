"""Schema-2 deployment/result checkpoints, never training-resume state.

DESIGN §8.5: CPU-only file contents, one atomic replacement per target,
strict reconstruction from saved config, and type-based weight selection.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
import logging
import math
from pathlib import Path
from time import perf_counter

import torch

from ._publication import directory_claim, staged_file
from .config import inference_config, evaluation_config, validate_checkpoint_configs
from .evaluation import (EvaluationAborted, EvaluationCancelled, evaluate_training_update,
                         is_better, reduce_fixed_samples)
from .model import RGFormer
from .runtime_errors import execution_device


class CheckpointError(ValueError):
    """Invalid or incompatible RGFormer model file or publication request."""


_LOGGER = logging.getLogger(__name__)

SCHEMA_VERSION = 2
_COMMON = frozenset({
    "schema_version", "checkpoint_type", "run_id", "inference_config",
    "evaluation_config", "weights_kind", "stage", "stage_index",
    "global_update", "stage_update", "evaluation_source", "evaluation_metrics",
})
_STATE_FIELDS = {"last": {"raw", "ema"}, "best": {"weights"}}


def _require(condition, message):
    if not condition:
        raise CheckpointError(message)


def _plain(value, path):
    """Metadata is an ordinary finite scalar/container tree, not pickle objects."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is dict:
        for key, item in value.items():
            _require(type(key) is str, f"{path}: mapping keys must be strings")
            _plain(item, f"{path}.{key}")
        return
    if type(value) in (list, tuple):
        for i, item in enumerate(value):
            _plain(item, f"{path}[{i}]")
        return
    raise CheckpointError(f"{path}: expected ordinary finite metadata")


def _integer(value, path, minimum=0, maximum=None):
    _require(type(value) is int and value >= minimum
             and (maximum is None or value <= maximum), f"{path}: invalid integer")
    return value


def _number(value, path, *, upper=None):
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
    except OverflowError:
        valid = False
    _require(valid and (upper is None or value <= upper), f"{path}: invalid metric")


def _check_state_entry(expected, actual, path):
    # PyTorch strict loading still permits dtype conversion; deployment does
    # not. Only inspect metadata, never scan state tensor contents.
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise CheckpointError(
            f"{path}: incompatible shape or dtype "
            f"({tuple(actual.shape)}, {actual.dtype}); "
            f"expected ({tuple(expected.shape)}, {expected.dtype})")


def _check_state_keys(expected, actual, name):
    # The normal path needs neither duplicate key sets nor sorted diagnostics.
    if expected.keys() != actual.keys():
        missing = sorted(expected.keys() - actual.keys())
        unexpected = sorted(actual.keys() - expected.keys())
        raise CheckpointError(
            f"{name}: missing keys {missing}, unexpected keys {unexpected}")


def _state(value, name, *, reference=None):
    """Validate one stored mapping; optionally compare its live tensor metadata.

    The reference, if supplied, has already passed this same validation.
    Validate EMA and compare it to raw in one tensor traversal.
    """
    _require(type(value) in (dict, OrderedDict) and bool(value),
             f"{name}: expected nonempty state mapping")
    for key, tensor in value.items():
        _require(type(key) is str and bool(key) and type(tensor) is torch.Tensor,
                 f"{name}: expected named tensors only")
        path = f"{name}.{key}"
        _require(tensor.device.type == "cpu" and tensor.layout == torch.strided
                 and not tensor.requires_grad and not tensor.is_quantized
                 and not tensor.is_nested,
                 f"{path}: expected detached dense CPU tensor")
        _require(not tensor.is_floating_point() or tensor.dtype == torch.float32,
                 f"{path}: floating state must be FP32")
        _require(not tensor.is_complex(), f"{path}: complex state is unsupported")
        if reference is not None:
            if key not in reference:
                raise CheckpointError(f"{name}: unexpected key {key!r}")
            _check_state_entry(reference[key], tensor, path)
    if reference is not None:
        _check_state_keys(reference, value, name)


def _same_structure(expected, actual, name):
    """Check an already validated selected mapping against the constructed model."""
    _check_state_keys(expected, actual, name)
    for key, tensor in actual.items():
        _check_state_entry(expected[key], tensor, f"{name}.{key}")


def _validate_source(source, rules):
    _require(type(source) is dict and set(source) == {
        "database_id", "sample_count", "actual_count", "sample_indices", "sample_ids"
    } and all(type(key) is str for key in source), "invalid evaluation_source fields")
    _require(type(source["database_id"]) is str and bool(source["database_id"]),
             "evaluation_source.database_id must be nonempty")
    s = _integer(source["sample_count"], "evaluation_source.sample_count", 1, (1 << 63) - 1)
    k = _integer(source["actual_count"], "evaluation_source.actual_count", 1, s)
    _require(k == min(s, rules["sample_count"]), "evaluation_source count disagrees with rules")
    indices, ids = source["sample_indices"], source["sample_ids"]
    _require(type(indices) is list and len(indices) == k and
             all(type(i) is int and 0 <= i < s for i in indices) and
             indices == sorted(set(indices)), "invalid evaluation_source.sample_indices")
    _require(type(ids) is list and len(ids) == k and
             all(type(i) is str and bool(i) for i in ids) and len(set(ids)) == k,
             "invalid evaluation_source.sample_ids")


def _validate_metrics(metrics, source, rules, kind):
    required = {"mean_c", "mean_q", "mean_f", "eos_rate", "nonempty_completion_rate",
                "mean_distance", "mean_normalized_distance", "valid_distance_count", "sample_count"}
    if rules["volume_iou"]:
        required.add("mean_volume_iou")
    _require(type(metrics) is dict and required <= metrics.keys(),
             "evaluation_metrics is incomplete")
    _require(rules["volume_iou"] == ("mean_volume_iou" in metrics),
             "evaluation_metrics volume IoU disagrees with saved rules")
    # Known metrics are checked by their semantic constraints below. Only
    # extension fields need a generic plain-metadata walk (schema 2 allows
    # additional summary metrics). Do not walk configs or source lists twice.
    for key, value in metrics.items():
        _require(type(key) is str, "evaluation_metrics: mapping keys must be strings")
        if key not in required:
            try:
                _plain(value, f"evaluation_metrics.{key}")
            except RecursionError as exc:
                raise CheckpointError(
                    f"evaluation_metrics.{key}: expected an ordinary metadata tree") from exc
    k = source["actual_count"]
    _require(_integer(metrics["sample_count"], "evaluation_metrics.sample_count", 1) == k,
             "evaluation_metrics count disagrees with fixed source")
    for name in ("mean_c", "mean_q", "mean_f", "eos_rate", "nonempty_completion_rate"):
        _number(metrics[name], f"evaluation_metrics.{name}", upper=1.0)
    if rules["volume_iou"]:
        _number(metrics["mean_volume_iou"], "evaluation_metrics.mean_volume_iou", upper=1.0)
    _require(metrics["nonempty_completion_rate"] <= metrics["eos_rate"],
             "completion rate cannot exceed EOS rate")
    n = _integer(metrics["valid_distance_count"], "evaluation_metrics.valid_distance_count", 0, k)
    for name in ("mean_distance", "mean_normalized_distance"):
        if n:
            _number(metrics[name], f"evaluation_metrics.{name}")
        else:
            _require(metrics[name] is None, f"evaluation_metrics.{name}: expected null")
    if kind == "best":
        _require(metrics["nonempty_completion_rate"] > 0, "best requires a valid nonempty completion")


def validate_checkpoint(document):
    """Validate schema and all stored state mappings, without constructing a model."""
    _require(type(document) is dict, "checkpoint must be a plain mapping")
    _require(type(document.get("schema_version")) is int
             and document["schema_version"] == SCHEMA_VERSION, "expected checkpoint schema_version=2")
    kind = document.get("checkpoint_type")
    _require(type(kind) is str and kind in _STATE_FIELDS, "invalid checkpoint_type")
    _require(set(document) == _COMMON | _STATE_FIELDS[kind],
             "checkpoint fields do not match schema_version=2 and checkpoint_type")
    # Every fixed field has its own typed/schema-aware validator below.
    # In particular, the complete saved configs and fixed source lists do
    # not also need a generic recursive metadata traversal.
    _require(all(type(key) is str for key in document), "checkpoint keys must be strings")
    for name in ("run_id", "stage"):
        _require(type(document[name]) is str and bool(document[name].strip()), f"{name} must be nonempty")
    _integer(document["stage_index"], "stage_index")
    total = _integer(document["global_update"], "global_update", 1)
    _integer(document["stage_update"], "stage_update", 1, total)
    weights_kind = document["weights_kind"]
    _require(type(weights_kind) is str and weights_kind in ("raw", "ema"),
             "invalid weights_kind")
    validate_checkpoint_configs(document["inference_config"], document["evaluation_config"])
    rules = document["evaluation_config"]["rules"]
    _validate_source(document["evaluation_source"], rules)
    _validate_metrics(document["evaluation_metrics"], document["evaluation_source"], rules, kind)
    if kind == "last":
        _state(document["raw"], "raw")
        if document["ema"] is not None:
            _state(document["ema"], "ema", reference=document["raw"])
        expected = "ema" if rules["use_ema"] and document["ema"] is not None else "raw"
        _require(weights_kind == expected, "last weights_kind disagrees with formal evaluation settings")
    else:
        _state(document["weights"], "weights")
        _require(weights_kind != "ema" or rules["use_ema"],
                 "EMA best disagrees with formal evaluation settings")


def _write_checkpoint(path, document, *, replace_existing, before_publish):
    """Write a validated payload; the final cancellation check precedes commit."""
    path = Path(path)
    with staged_file(path, mode="wb", prefix=f".{path.name}.",
                     permissions=0o600, logger=_LOGGER) as pending:
        torch.save(document, pending.stream)
        pending.finish()
        if before_publish is not None:
            before_publish()
        pending.publish(replace_existing=replace_existing)


def atomic_save_checkpoint(path: str | Path, document: dict, *,
                           replace_existing: bool = True,
                           before_publish=None) -> None:
    """Validate and atomically publish one complete checkpoint.

    An already owned target may be replaced; a first publication must use
    replace_existing=False. Cancellation after sync/close but before commit
    discards the private file. No cross-file transaction or training resume.
    """
    if before_publish is not None and not callable(before_publish):
        raise TypeError("before_publish must be callable or None")
    validate_checkpoint(document)
    _write_checkpoint(path, document, replace_existing=replace_existing,
                      before_publish=before_publish)


@dataclass(frozen=True)
class LoadedModel:
    """Live model plus plain metadata only; no duplicate file state_dicts."""
    model: RGFormer
    device: torch.device
    inference_config: dict
    evaluation_config: dict
    metadata: dict
    weights_kind: str
    checkpoint: Path


def load_checkpoint_model(path: str | Path, *, weights: str | None = None,
                          device: str | torch.device = "cuda:0") -> LoadedModel:
    """Common deployment/evaluation loader. CPU is explicit diagnostic only.

    Select by serialized type, not path. Release the unselected state and
    outer container before CPU construction, then the selected state before
    moving the reconstructed model. Never invoke h0 training initialization.
    """
    path = Path(path).resolve()
    try:
        document = torch.load(path, map_location="cpu", weights_only=True)
    except OSError:
        raise
    except Exception as exc:
        raise CheckpointError(f"{path}: cannot read a weights-only checkpoint: {exc}") from exc
    validate_checkpoint(document)
    kind = document["checkpoint_type"]
    if kind == "best":
        _require(weights is None, "--weights applies only to last checkpoints")
        selected = document["weights"]
        selected_kind = document["weights_kind"]
    else:
        _require(weights is None or (type(weights) is str and weights in ("raw", "ema")),
                 "last weights must be raw or ema")
        selected_kind = weights or "raw"
        selected = document[selected_kind]
        _require(selected is not None, "requested EMA weights are absent from last checkpoint")
    inference = document["inference_config"]
    evaluation = document["evaluation_config"]
    metadata = {key: document[key] for key in _COMMON
                if key not in ("inference_config", "evaluation_config")}
    del document

    target = execution_device(device, bf16=inference["amp"] == "bf16")
    # A strict load checks keys/shapes, but PyTorch can coerce dtypes.
    # Compare state metadata explicitly before copying into parameters.
    # The constructor initializes parameters before strict replacement.
    # Keep that throwaway initialization on CPU even if an embedding caller
    # has a non-CPU default device, and do not advance its model RNG.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = RGFormer(inference["model"], inference["geometry"]).to(
            device="cpu", dtype=torch.float32)
    _same_structure(model.state_dict(), selected, "selected weights")
    try:
        # Formal snapshots are already plain dicts. Preserve the historical
        # behavior for an OrderedDict by dropping any auxiliary attributes;
        # neither file metadata nor version hooks may migrate these weights.
        if type(selected) is OrderedDict:
            selected = dict(selected)
        model.load_state_dict(selected, strict=True, assign=False)
    except RuntimeError as exc:
        raise CheckpointError(f"{path}: strict model state load failed: {exc}") from exc
    del selected
    model.to(device=target)
    model.eval()
    return LoadedModel(model, target, inference, evaluation, metadata, selected_kind, path)


def prepare_training_directory(output: str | Path) -> Path:
    """Preflight only: allow a nonexistent or genuinely empty directory."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"training output directory is not empty: {output}")
    return output


_TRAINING_OWNER = ".rgformer-training-owner.json"


def _claim_training_directory(output: str | Path, run_id: str) -> Path:
    """Claim a genuinely empty new run; the owner persists after success."""
    with directory_claim(output, _TRAINING_OWNER, operation="training",
                         logger=_LOGGER, run_id=run_id) as output:
        if any(entry.name != _TRAINING_OWNER for entry in output.iterdir()):
            raise FileExistsError(f"training output directory is not empty: {output}")
    return output


class CheckpointWriter:
    """Single-run formal evaluation callback for TrainingEngine.

    Exclusively claim a new run directory on construction, before either
    last or best can be published. No state from other runs is inspected;
    no cross-run best or resume.
    Only a complete report returned after successful raw/RNG restoration can
    publish. Save best first when improved, then last at each formal boundary.
    Optional event sink receives completed evaluations and successful replaces.
    """
    def __init__(self, output, run_id, *, on_event=None, cancelled=None):
        _require(type(run_id) is str and bool(run_id.strip()), "run_id required")
        if on_event is not None and not callable(on_event):
            raise TypeError("on_event must be callable")
        if cancelled is not None and not callable(cancelled):
            raise TypeError("cancelled must be callable or None")
        self.output = _claim_training_directory(output, run_id)
        self.run_id = run_id
        self.on_event = on_event
        self.cancelled = cancelled
        self.best = None
        self.last_update = 0
        self._owned = set()

    def _emit(self, event, **fields):
        if self.on_event is not None:
            self.on_event({"event": event, "run_id": self.run_id, **fields})

    def _check_cancelled(self, report, message):
        if self.cancelled is None:
            return
        try:
            requested = self.cancelled()
        except KeyboardInterrupt as exc:
            error = EvaluationCancelled(message, report.source, report.samples)
            for note in getattr(exc, "__notes__", ()):
                error.add_note(note)
            raise error from exc
        if requested:
            raise EvaluationCancelled(message, report.source, report.samples)

    def _save(self, kind, payload, *, check_cancel=None, committed=None,
              best_report=None, validated=False):
        _require(payload.get("run_id") == self.run_id,
                 "checkpoint payload belongs to a different run")
        _require(kind in _STATE_FIELDS and payload.get("checkpoint_type") == kind,
                 "checkpoint payload type disagrees with publication target")
        if not validated:
            validate_checkpoint(payload)
        if check_cancel is not None:
            check_cancel()
        path = self.output / f"{kind}.pt"
        owned = kind in self._owned
        if not owned and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"unexpected checkpoint already exists: {path}")
        _write_checkpoint(path, payload, replace_existing=owned,
                          before_publish=check_cancel)

        # Update ownership and ranking at the real commit, before reporting.
        # A logging failure cannot undo a file already visible on disk.
        self._owned.add(kind)
        if kind == "last":
            self.last_update = payload["global_update"]
        elif best_report is not None:
            self.best = best_report
        if committed is not None:
            committed.append(kind)
        self._emit("checkpoint_saved", checkpoint_type=kind, path=str(path),
                   stage=payload["stage"], stage_index=payload["stage_index"],
                   global_update=payload["global_update"], stage_update=payload["stage_update"],
                   weights_kind=payload["weights_kind"])

    def __call__(self, engine, record):
        _require(engine.run_id == self.run_id, "checkpoint writer belongs to a different run")
        _require(record.global_update > self.last_update, "duplicate or stale checkpoint update")
        rules = engine.base_config["evaluation"]
        weights_kind = "ema" if rules["use_ema"] and engine.ema is not None else "raw"
        self._emit("evaluation_start", stage=record.stage,
                   stage_index=record.stage_index, global_update=record.global_update,
                   stage_update=record.stage_update, weights_kind=weights_kind,
                   sample_count=engine.evaluation_source["actual_count"],
                   sample_timeout_seconds=rules["sample_timeout_seconds"])
        started = perf_counter()
        try:
            formal = evaluate_training_update(engine, record, cancelled=self.cancelled)
            self._check_cancelled(formal.evaluation, "evaluation cancelled before publication")
        except (EvaluationAborted, EvaluationCancelled) as exc:
            try:
                self._emit("evaluation_aborted", stage=record.stage,
                           stage_index=record.stage_index, global_update=record.global_update,
                           stage_update=record.stage_update, evaluation_source=exc.source,
                           evaluation_seconds=perf_counter() - started,
                           samples=list(exc.samples), error_type=type(exc).__name__,
                           error_message=str(exc), error_notes=list(getattr(exc, "__notes__", ())))
            except BaseException as event_error:
                exc.add_note(f"evaluation failure logging also failed: {event_error!r}")
            raise
        self._publish(engine, record, formal, evaluation_seconds=perf_counter() - started)

    def _publish(self, engine, record, formal, *, evaluation_seconds):
        report = formal.evaluation
        inference = inference_config(engine.base_config)
        evaluation = evaluation_config(engine.base_config)
        _require(report.source == engine.evaluation_source and report.rules == evaluation["rules"]
                 and report.eos_threshold == inference["infer"]["eos_threshold"],
                 "formal evaluation does not match this run's fixed settings")
        # Reuse the formal reducer to reject partial, unsafe, reordered or
        # inconsistent reports. No alternative metric or ranking math.
        _require(reduce_fixed_samples(report.samples, report.source, report.rules) == report.metrics,
                 "formal evaluation summary disagrees with sample rows")
        position = {
            "stage": record.stage, "stage_index": record.stage_index,
            "global_update": record.global_update, "stage_update": record.stage_update,
        }
        common = {
            "schema_version": SCHEMA_VERSION, "run_id": self.run_id,
            "inference_config": inference, "evaluation_config": evaluation, **position,
            "weights_kind": report.weights_kind, "evaluation_source": deepcopy(report.source),
            "evaluation_metrics": deepcopy(report.metrics),
        }
        last = dict(common, checkpoint_type="last", raw=formal.raw, ema=formal.ema)
        # Validate the actual last payload before publishing either target.
        validate_checkpoint(last)
        improved = is_better(report, self.best)
        best = dict(common, checkpoint_type="best", weights=formal.weights) if improved else None
        if best is not None:
            validate_checkpoint(best)
        best_report = deepcopy(report) if improved else None
        if self.on_event is not None:
            self._emit("evaluation", **position,
                       weights_kind=report.weights_kind, eos_threshold=report.eos_threshold,
                       evaluation_source=deepcopy(report.source), evaluation_rules=deepcopy(report.rules),
                       metrics=deepcopy(report.metrics), samples=deepcopy(list(report.samples)),
                       evaluation_seconds=evaluation_seconds, improved=improved)
        committed = []
        pending = "best" if improved else "last"

        def check_cancel():
            self._check_cancelled(
                report, f"checkpoint publication cancelled before {pending}.pt commit")

        # The evaluation above really did finish and its event is valid.
        # Publication is a separate transaction per target, so cancellation
        # here must not emit a fictional incomplete evaluation or undo a
        # previously successful best. Preserve the exact committed prefix.
        try:
            if improved:
                self._save("best", best, check_cancel=check_cancel, committed=committed,
                           best_report=best_report, validated=True)
            pending = "last"
            self._save("last", last, check_cancel=check_cancel, committed=committed,
                       validated=True)
        except EvaluationCancelled as exc:
            try:
                self._emit(
                    "checkpoint_publication_cancelled", **position,
                    published_checkpoint_types=list(committed),
                    pending_checkpoint_type=pending,
                    error_type=type(exc).__name__, error_message=str(exc),
                    error_notes=list(getattr(exc, "__notes__", ())))
            except BaseException as event_error:
                exc.add_note(f"checkpoint publication cancellation logging also failed: {event_error!r}")
            raise
