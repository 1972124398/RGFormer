"""Run-local durable training diagnostics; no training state or metric recomputation.

The JSONL stream is authoritative. CSV and TensorBoard are scalar views of
the very same emitted records, indexed by actual successful global updates.
All writes occur on the training main process; workers never own these files.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from .cli import _write_console
from .config import MODULE_GROUPS
from .optimization import ERROR_METRIC_NAMES, METRIC_NAMES
from .metrics import SURFACE_BANDS, PLATE_MATCH_MEAN_ERRORS, REFERENCE_SIZE_GROUPS


_WINDOW_WORKLOAD_SCALARS = (
    "window_input_points", "window_reference_plates",
    "window_max_input_points", "window_max_reference_plates",
    "window_seconds", "window_data_wait_seconds",
)

UPDATE_COLUMNS = (
    "stage", "stage_index", "global_update", "stage_update",
    "global_micro_batches", "stage_micro_batches", "global_draws", "stage_draws",
    "window_samples", "window_micro_batches", "base_lr", "grad_norm",
    "grad_tensor_count", "trainable_tensor_count", "ema_updated",
    *METRIC_NAMES, *(f"lr_{name}" for name in MODULE_GROUPS),
    *_WINDOW_WORKLOAD_SCALARS,
)
_SURFACE_BAND_SCALARS = tuple(
    f"mean_{key}_{band}" for band in SURFACE_BANDS if band != "main"
    for key in ("c", "q", "f"))
_PLATE_MATCH_SCALARS = (
    "valid_object_count", "paired_object_count", "total_matched_count",
    "total_unmatched_prediction_count", "total_unmatched_reference_count",
    "mean_precision", "mean_recall", "mean_f1",
    *PLATE_MATCH_MEAN_ERRORS,
)
_REFERENCE_GROUP_SCALARS = ("valid_object_count", "total_plate_count", "mean_coverage")
EVALUATION_SCALARS = (
    "sample_count", "mean_c", "mean_q", "mean_f", "eos_count", "eos_rate",
    "empty_eos_count", "nonempty_completion_count", "nonempty_completion_rate",
    "failure_count", "mean_distance", "mean_normalized_distance", "valid_distance_count",
    "valid_plate_count", "prediction_fewer_count", "prediction_equal_count",
    "prediction_more_count", "mean_volume_iou", *_SURFACE_BAND_SCALARS,
    "valid_duplicate_object_count", "total_duplicate_extra_count", "mean_duplicate_rate",
    "mean_reference_equal_coverage", "valid_reference_coverage_object_count",
    *(f"reference_{group}_{name}" for group in REFERENCE_SIZE_GROUPS
      for name in _REFERENCE_GROUP_SCALARS),
    *(f"plate_match_{name}" for name in _PLATE_MATCH_SCALARS),
)
EVALUATION_COLUMNS = (
    "stage", "stage_index", "global_update", "stage_update", "weights_kind",
    "eos_threshold", "improved", "evaluation_seconds", "source_kind", "database_id",
    "evaluation_purpose", "evaluation_protocol", "formal_best_eligible",
    "device", "amp", "timeout_seconds", "ranking_decimals",
    "surface_protocol", "material_protocol",
    "plate_match_protocol", "duplicate_protocol", "reference_coverage_protocol",
    "ranking_protocol", "ranking_surface_sum", "ranking_material_sum",
    "ranking_local_numerator", "ranking_local_denominator",
    *EVALUATION_SCALARS,
)



_TRAIN_SCALARS = (*METRIC_NAMES, "grad_norm", "grad_tensor_count",
                  "trainable_tensor_count", "base_lr", "ema_updated", "window_samples",
                  *_WINDOW_WORKLOAD_SCALARS)
_PROGRESS_SCALARS = ("global_draws", "global_micro_batches", "stage_update", "stage_index",
                     "stage_draws", "stage_micro_batches")
_DOUBLE_SCALARS = {
    "train/grad_norm", *(f"train/{name}" for name in ERROR_METRIC_NAMES),
    # Large full-point windows can exceed the exact integer range of FP32.
    *(f"train/{name}" for name in _WINDOW_WORKLOAD_SCALARS),
    "evaluation/mean_distance", "evaluation/mean_normalized_distance",
    *(f"evaluation/plate_match_{key}" for key in PLATE_MATCH_MEAN_ERRORS),
}


def _summary_writer(path):
    # Loaded at run startup: missing TensorBoard is a visible startup failure.
    from torch.utils.tensorboard import SummaryWriter
    return SummaryWriter(log_dir=str(path))


def _number(value):
    # Human-readable only. The persisted records retain the full scalar values.
    return "null" if value is None else format(value, ".6g")


def format_fixed_summary(record):
    """Compact display of the authoritative fixed-set record, not a new score.

    Exact integer/rational ranking components remain in JSON/CSV; rounded
    display values are only descriptive. Absent measurements stay null.
    """
    m = record["metrics"]
    match = m.get("plate_match", {})
    source = record.get("evaluation_source", {})
    return (f"weights={record['weights_kind']} "
            f"source={source.get('source_kind', 'unlabelled')} "
            f"database_id={source.get('database_id', '?')} "
            f"C={_number(m.get('mean_c'))} Q={_number(m.get('mean_q'))} "
            f"F={_number(m.get('mean_f'))} IoU={_number(m.get('mean_volume_iou'))} "
            f"local={_number(m.get('mean_reference_equal_coverage'))} "
            f"nonempty={m['nonempty_completion_count']}/{m['sample_count']} "
            f"failed={m['failure_count']} "
            f"duplicates={m.get('total_duplicate_extra_count', '?')} "
            f"matched={match.get('total_matched_count', '?')} "
            f"paired_objects={match.get('paired_object_count', '?')} "
            f"thickness_rel={_number(match.get('mean_relative_thickness_error'))} "
            f"distance={_number(m.get('mean_distance'))} "
            f"normalized_distance={_number(m.get('mean_normalized_distance'))} "
            f"eligible={record.get('formal_best_eligible', '?')} "
            f"evaluation_seconds={_number(record.get('evaluation_seconds'))}")


class _ProgressText:
    """A compact live view of the same real events, never a second metric source."""
    def __init__(self, output=None):
        self.output = output
        self.total = None
        self.stage_total = None
        self.latest_evaluation = None
        self.created = False

    def _position(self, record):
        step = record["global_update"]
        total = self.total if self.total is not None else "?"
        return f"global_update={step}/{total}"

    def __call__(self, record):
        event = record["event"]
        if event == "resume_attempt_start":
            self.output = record["output"]
            self.total = record["planned_updates"]
            return (f"resume run={record['run_id']} {self._position(record)} "
                    f"last_update={record['last_update']} output={self.output}")
        if event == "run_resume":
            self.total = record["planned_updates"]
            p = record["progress"]
            return (f"restored run={record['run_id']} global_update={p['global_update']}/{self.total} "
                    f"stage_index={p['stage_index']} stage_update={p['stage_update']} "
                    f"global_draws={p['global_draws']}")
        if event in ("run_created", "run_start"):
            self.total = record["planned_updates"]
            if event == "run_created":
                self.output = record["output"]
                self.created = True
            elif self.created:
                # Initialization has actually succeeded; the budget was
                # printed at run creation, so show only the resolved inputs.
                execution = record["evaluation_execution"]
                return (f"ready device={execution['device']} "
                        f"eval_amp={execution['amp']} "
                        f"eval_matmul={execution['matmul_precision']} "
                        f"ema_device={execution['ema_device']} "
                        f"database={record['database']} samples={record['sample_count']} "
                        f"fixed_eval={record['evaluation_source']['actual_count']} "
                        f"source={record['evaluation_source'].get('source_kind', 'unlabelled')} "
                        f"evaluation_database={record.get('evaluation_database', record['database'])}")
            path = f" output={self.output}" if self.output is not None else ""
            message = f"run={record['run_id']} planned_updates={self.total}{path}"
            if event == "run_start":
                source = record["evaluation_source"]
                execution = record["evaluation_execution"]
                message += (f" device={execution['device']} eval_amp={execution['amp']} "
                            f"source={source.get('source_kind', 'unlabelled')} "
                            f"fixed_eval={source['actual_count']}")
            return message
        if event in ("stage_start", "stage_resume"):
            self.stage_total = record["updates"]
            execution = record["execution"]
            return (f"stage={record['stage']} (index={record['stage_index']}) "
                    f"planned_stage_updates={self.stage_total} "
                    f"device={execution['device']} amp={execution['amp']} "
                    f"matmul={execution['matmul_precision']} "
                    f"optimizer={record['optimizer_action']} "
                    f"samples_per_update={record['samples_per_update']}")
        if event == "update":
            m = record["metrics"]
            latest = ""
            if self.latest_evaluation is not None:
                step, score, kind = self.latest_evaluation
                latest = f" latest_eval@{step}({kind}): F={_number(score)}"
            stage_total = self.stage_total if self.stage_total is not None else "?"
            return (f"stage={record['stage']} {self._position(record)} "
                    f"stage_update={record['stage_update']}/{stage_total} "
                    f"loss={_number(m['loss'])} loss_plate={_number(m['loss_plate'])} "
                    f"loss_eos={_number(m['loss_eos'])} "
                    f"corner_MAE={_number(m['corner_mae_normalized'])} "
                    f"thickness_rel={_number(m['thickness_mae_relative'])} "
                    f"grad_norm={_number(record['grad_norm'])} "
                    f"grad_tensors={record['grad_tensor_count']}/{record['trainable_tensor_count']} "
                    f"lr={_number(record['base_lr'])} "
                    f"points={record['window_input_points']} "
                    f"plates={record['window_reference_plates']} "
                    f"max_points={record['window_max_input_points']} "
                    f"max_plates={record['window_max_reference_plates']} "
                    f"window_seconds={_number(record['window_seconds'])} "
                    f"data_wait_seconds={_number(record['window_data_wait_seconds'])}{latest}")
        if event == "evaluation_start":
            return (f"evaluation_start stage={record['stage']} {self._position(record)} "
                    f"weights={record['weights_kind']} fixed_samples={record['sample_count']} "
                    f"source={record.get('source_kind', 'unlabelled')} "
                    f"generation_guard_seconds={_number(record['sample_timeout_seconds'])}")
        if event == "evaluation":
            m = record["metrics"]
            kind = record["weights_kind"]
            self.latest_evaluation = (record["global_update"], m.get("mean_f"), kind)
            return (f"evaluation stage={record['stage']} {self._position(record)} "
                    f"{format_fixed_summary(record)} improved={record.get('improved', '?')}")
        if event == "resume_saved":
            return (f"saved resume {self._position(record)} reason={record['reason']} "
                    f"last_update={record['last_update']} best_update={record['best_update']} "
                    f"path={record['path']}")
        if event == "checkpoint_saved":
            recovered = " recovered_from_best=true" if record.get("recovered_from_best") else ""
            return (f"saved {record['checkpoint_type']} {self._position(record)} "
                    f"path={record['path']}{recovered}")
        if event == "evaluation_aborted":
            source = record["evaluation_source"]
            return (f"evaluation_aborted {self._position(record)} "
                    f"status={record['status']} weights={record['weights_kind']} "
                    f"source={source.get('source_kind', 'unlabelled')} "
                    f"recorded={record['recorded_sample_count']}/{source['actual_count']} "
                    f"evaluation_seconds={_number(record.get('evaluation_seconds'))} "
                    f"{record['error_type']}: {record['error_message']}")
        if event == "checkpoint_publication_cancelled":
            return (f"checkpoint_publication_cancelled {self._position(record)} "
                    f"published={','.join(record['published_checkpoint_types']) or 'none'} "
                    f"pending={record['pending_checkpoint_type']}")
        if event in ("run_complete", "run_failed"):
            path = f" output={self.output}" if self.output is not None else ""
            status = "completed" if event == "run_complete" else record["status"]
            detail = (f" {record['error_type']}: {record['error']}"
                      if event == "run_failed" else "")
            return f"run={record['run_id']} status={status} {self._position(record)}{path}{detail}"
        # Stage completion remains in JSONL; the final update/evaluation/save
        # already provide its useful human-facing progress.
        return None


class RunLog:
    """One exclusive event stream with CSV/TensorBoard views and optional console.

    JSONL is flushed at event boundaries. Only the affected CSV and the
    TensorBoard writer are flushed at a scalar event (configured update
    cadence, stage end, or completed evaluation). No per-micro-batch writes.
    """
    def __init__(self, output: Path, run_id: str, *, console=None, resume=False):
        self.output = Path(output)
        self.run_id = run_id
        self._sequence = 0
        self.resume_attempt = None
        self.torn_tail_bytes = 0
        path = self.output / "events.jsonl"
        if resume:
            self._sequence, self.torn_tail_bytes = self._resume_sequence(path)
            self.resume_attempt = self._sequence + 1
        self._events = path.open("a" if resume else "x", encoding="utf-8", newline="\n")
        self._aux = []
        self._tb = None
        self._update_csv = self._evaluation_csv = None
        self.failure_logged = False
        self._terminal = False
        self._console = console
        self._progress_text = _ProgressText(self.output) if console is not None else None

    def _resume_sequence(self, path):
        """Validate existing event ownership; keep all complete historical rows.

        A crash may leave an unterminated final write. Preserve its original
        bytes separately before removing only that tail from the append stream.
        Invalid *complete* rows are not repaired or silently ignored.
        """
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"resume requires the original event log: {path}")
        sequence = 0
        tail = b""
        with path.open("r+b") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    tail = line
                    break
                try:
                    row = json.loads(line)
                except (UnicodeError, ValueError) as exc:
                    raise ValueError(f"invalid complete event row after sequence {sequence}") from exc
                if (type(row) is not dict or row.get("run_id") != self.run_id
                        or type(row.get("sequence")) is not int
                        or row["sequence"] != sequence + 1
                        or type(row.get("event")) is not str):
                    raise ValueError(f"incompatible event history at sequence {sequence + 1}")
                if row["event"] == "run_complete":
                    raise ValueError("this training run already completed")
                sequence += 1
            if tail:
                preserved = self.output / f"events.torn-{sequence + 1}.bin"
                if preserved.is_symlink():
                    raise ValueError(f"unexpected symbolic link for event tail: {preserved}")
                if preserved.exists():
                    if preserved.read_bytes() != tail:
                        raise ValueError(f"conflicting saved event tail: {preserved}")
                else:
                    with preserved.open("xb") as backup:
                        backup.write(tail)
                        backup.flush()
                        import os
                        os.fsync(backup.fileno())
                stream.truncate(offset)
                stream.flush()
        return sequence, len(tail)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        # Always close all handles, including after partial initialization.
        try:
            self._close_auxiliary()
        except BaseException as cleanup_error:
            if exc is None:
                raise
            exc.add_note(f"auxiliary log cleanup also failed: {cleanup_error!r}")
        finally:
            try:
                self._events.close()
            except BaseException as cleanup_error:
                if exc is None:
                    raise
                exc.add_note(f"event log cleanup also failed: {cleanup_error!r}")
        return False

    def _csv(self, name, columns):
        stream = (self.output / name).open("x", encoding="utf-8", newline="")
        self._aux.append(stream)
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        stream.flush()
        return stream, writer

    def start_scalar_logs(self):
        # A resumed attempt may replay global updates or a pending evaluation.
        # Keep old scalar files intact; the JSONL sequence and resume marker
        # identify the rollback boundary. Do not blend two scalar histories.
        suffix = "" if self.resume_attempt is None else f".resume-{self.resume_attempt}"
        self._update_csv = self._csv(f"updates{suffix}.csv", UPDATE_COLUMNS)
        self._evaluation_csv = self._csv(f"evaluations{suffix}.csv", EVALUATION_COLUMNS)
        path = self.output / ("tensorboard" if self.resume_attempt is None
                              else f"tensorboard-resume-{self.resume_attempt}")
        path.mkdir(exist_ok=False)
        self._tb = _summary_writer(path)

    def _close_auxiliary(self):
        # Close all resources and retain the primary cleanup error.
        resources = self._aux
        self._aux = []
        if self._tb is not None:
            resources = [self._tb, *resources]
            self._tb = None
        error = None
        for resource in resources:
            try:
                resource.close()
            except BaseException as exc:
                if error is None:
                    error = exc
                else:
                    error.add_note(f"additional log cleanup failure: {exc!r}")
        if error is not None:
            raise error

    def _persist(self, record):
        row = dict(record, sequence=self._sequence + 1,
                   timestamp_utc=datetime.now(timezone.utc).isoformat())
        if self.resume_attempt is not None:
            row["resume_attempt"] = self.resume_attempt
        text = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self._events.write(text + "\n")
        self._events.flush()
        self._sequence += 1

    def _scalars(self, namespace, values, names, step):
        for name in names:
            value = values[name]
            # Null distances/disabled IoU are absent points, never zero.
            if value is None or type(value) not in (bool, int, float):
                continue
            tag = f"{namespace}/{name}"
            if tag in _DOUBLE_SCALARS:
                # Preserve wide raw errors, norms and workload scalars in DT_DOUBLE.
                self._tb.add_scalar(tag, value, global_step=step,
                                    new_style=True, double_precision=True)
            else:
                self._tb.add_scalar(tag, value, global_step=step)

    def _write_scalars(self, record, event):
        step = record["global_update"]
        if event == "update":
            columns, target = UPDATE_COLUMNS, self._update_csv
            row = {k: record[k] for k in columns if k in record}
            row.update(record["metrics"])
            module_lrs = record["module_lrs"]
            row.update((f"lr_{name}", value) for name, value in module_lrs.items())
            groups = (("train", row, _TRAIN_SCALARS),
                      ("lr", module_lrs, module_lrs),
                      ("progress", row, _PROGRESS_SCALARS))
        else:
            columns, target = EVALUATION_COLUMNS, self._evaluation_csv
            row = {k: record[k] for k in columns if k in record}
            metrics = record["metrics"]
            source = record.get("evaluation_source", {})
            row.update((k, source[k]) for k in ("source_kind", "database_id") if k in source)
            row.update((k, metrics[k]) for k in EVALUATION_SCALARS if k in metrics)
            rules = record.get("evaluation_rules", {})
            if "ranking_decimals" in rules:
                row["ranking_decimals"] = rules["ranking_decimals"]
            if "ranking_protocol" in metrics:
                row["ranking_protocol"] = metrics["ranking_protocol"]
                components = metrics["ranking_components"]
                if components is not None:
                    row.update((f"ranking_{name}", value)
                               for name, value in components.items())
            if "reference_coverage_protocol" in metrics:
                row["reference_coverage_protocol"] = metrics["reference_coverage_protocol"]
                for group in REFERENCE_SIZE_GROUPS:
                    for name in _REFERENCE_GROUP_SCALARS:
                        row[f"reference_{group}_{name}"] = metrics["reference_size_groups"][group][name]
            if "duplicate_protocol" in metrics:
                row["duplicate_protocol"] = metrics["duplicate_protocol"]
            if "plate_match_protocol" in metrics:
                row["plate_match_protocol"] = metrics["plate_match_protocol"]
                for name in _PLATE_MATCH_SCALARS:
                    row[f"plate_match_{name}"] = metrics["plate_match"][name]
            if "material_protocol" in metrics:
                row["material_protocol"] = metrics["material_protocol"]
            if "surface_protocol" in metrics:
                row["surface_protocol"] = metrics["surface_protocol"]
                for band, values in zip(SURFACE_BANDS, metrics["surface_by_tolerance"],
                                        strict=True):
                    if band != "main":
                        for key in ("c", "q", "f"):
                            row[f"mean_{key}_{band}"] = values[f"mean_{key}"]
            groups = (("evaluation", row,
                       (k for k in (*EVALUATION_SCALARS, "evaluation_seconds",
                                    "formal_best_eligible", "improved") if k in row)),)
        stream, writer = target
        writer.writerow(row)
        for namespace, values, names in groups:
            self._scalars(namespace, values, names, step)
        # Flush the CSV that actually changed, not every auxiliary stream.
        stream.flush()
        self._tb.flush()

    def __call__(self, record):
        if record["run_id"] != self.run_id or self._terminal:
            raise RuntimeError("event does not belong to an active training run")
        event = record["event"]
        if event == "run_complete":
            # A close failure becomes run_failed, not a false completion.
            self._close_auxiliary()
        # Format before the terminal commit; display only after persistence.
        message = self._progress_text(record) if self._progress_text is not None else None
        self._persist(record)
        if event in ("run_failed", "run_complete"):
            self.failure_logged = event == "run_failed"
            self._terminal = True
        elif event in ("update", "evaluation"):
            self._write_scalars(record, event)
        if message is not None and not _write_console(message, self._console, flush=True):
            # A genuinely unavailable console must not invalidate durable
            # logs. An escaped Unicode message alone is not such a failure.
            self._console = self._progress_text = None

    def record_failure(self, engine, exc):
        """Also cover failures before TrainingEngine.run starts."""
        if not self.failure_logged and not self._terminal:
            self({"event": "run_failed", "run_id": self.run_id,
                  "status": "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                  "error_type": type(exc).__name__, "error": str(exc),
                  "notes": list(getattr(exc, "__notes__", ())), **vars(engine.progress)})
