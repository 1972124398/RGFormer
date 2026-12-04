"""Run-local durable training diagnostics; no training state or metric recomputation.

The JSONL stream is authoritative. CSV and TensorBoard are scalar views of
the very same emitted records, indexed by actual successful global updates.
All writes occur on the training main process; workers never own these files.
"""
from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

from .config import MODULE_GROUPS
from .optimization import METRIC_NAMES


UPDATE_COLUMNS = (
    "stage", "stage_index", "global_update", "stage_update",
    "global_micro_batches", "stage_micro_batches", "global_draws", "stage_draws",
    "window_samples", "window_micro_batches", "base_lr", "grad_norm", "ema_updated",
    *METRIC_NAMES, *(f"lr_{name}" for name in MODULE_GROUPS),
)
EVALUATION_SCALARS = (
    "sample_count", "mean_c", "mean_q", "mean_f", "eos_count", "eos_rate",
    "empty_eos_count", "nonempty_completion_count", "nonempty_completion_rate",
    "failure_count", "mean_distance", "mean_normalized_distance", "valid_distance_count",
    "valid_plate_count", "prediction_fewer_count", "prediction_equal_count",
    "prediction_more_count", "mean_volume_iou",
)
EVALUATION_COLUMNS = (
    "stage", "stage_index", "global_update", "stage_update", "weights_kind",
    "eos_threshold", "improved", *EVALUATION_SCALARS,
)


def _summary_writer(path):
    # This dependency is deliberately loaded at run startup, not package import.
    # Missing TensorBoard is a visible startup failure, never a silent no-op.
    from torch.utils.tensorboard import SummaryWriter
    return SummaryWriter(log_dir=str(path))


class RunLog:
    """One new run's exclusive event stream and scalar projections.

    Open the authoritative event stream first so initialization/auxiliary
    logging failures can be diagnosed. Never append to a previous run.
    Flushing at each event retains completed diagnostics on ordinary errors
    or cancellation; this is not a crash-proof multi-file transaction.
    """
    def __init__(self, output: Path, run_id: str):
        self.output = Path(output)
        self.run_id = run_id
        self._events = (self.output / "events.jsonl").open("x", encoding="utf-8", newline="\n")
        self._aux = []
        self._tb = None
        self._update_csv = self._evaluation_csv = None
        self._sequence = 0
        self.failure_logged = False
        self._terminal = False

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
        return writer

    def start_scalar_logs(self):
        self._update_csv = self._csv("updates.csv", UPDATE_COLUMNS)
        self._evaluation_csv = self._csv("evaluations.csv", EVALUATION_COLUMNS)
        path = self.output / "tensorboard"
        path.mkdir(exist_ok=False)
        self._tb = _summary_writer(path)

    def _close_auxiliary(self):
        # Close each resource even if an earlier one fails. Report the first
        # failure with notes, rather than hiding it behind a later exception.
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
        text = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self._events.write(text + "\n")
        self._events.flush()
        self._sequence += 1

    def _scalars(self, namespace, values, step):
        for name, value in values.items():
            # Null distances and disabled IoU are absent points, never zero.
            if value is not None and type(value) in (bool, int, float):
                if ((namespace == "train" and name == "grad_norm")
                        or (namespace == "evaluation" and name in
                            ("mean_distance", "mean_normalized_distance"))):
                    # The optimizer's exceptional norm and CPU float64
                    # geometry distances are not bounded by the FP32 range.
                    # A legacy simple_value can turn a valid finite value
                    # into infinity or erase a positive distance to zero.
                    # Use one consistent double scalar encoding per series,
                    # including ordinary values, rather than mixing formats.
                    self._tb.add_scalar(f"{namespace}/{name}", value, global_step=step,
                                        new_style=True, double_precision=True)
                else:
                    self._tb.add_scalar(f"{namespace}/{name}", value, global_step=step)

    def _write_update(self, record):
        row = {k: record[k] for k in UPDATE_COLUMNS if k in record}
        row.update(record["metrics"])
        row.update({f"lr_{k}": v for k, v in record["module_lrs"].items()})
        self._update_csv.writerow(row)
        self._scalars("train", {k: row[k] for k in METRIC_NAMES}, record["global_update"])
        self._scalars("train", {k: row[k] for k in ("grad_norm", "base_lr", "ema_updated",
                                                   "window_samples")}, record["global_update"])
        self._scalars("lr", record["module_lrs"], record["global_update"])
        self._scalars("progress", {k: record[k] for k in (
            "global_draws", "global_micro_batches", "stage_update", "stage_index",
            "stage_draws", "stage_micro_batches")}, record["global_update"])

    def _write_evaluation(self, record):
        metrics = record["metrics"]
        row = {k: record[k] for k in EVALUATION_COLUMNS if k in record}
        row.update({k: metrics[k] for k in EVALUATION_SCALARS if k in metrics})
        self._evaluation_csv.writerow(row)
        self._scalars("evaluation", {k: metrics[k] for k in EVALUATION_SCALARS if k in metrics},
                      record["global_update"])

    def __call__(self, record):
        if record["run_id"] != self.run_id or self._terminal:
            raise RuntimeError("event does not belong to an active training run")
        event = record["event"]
        if event == "run_complete":
            # Do not announce success while scalar writers still have pending
            # output. A close failure instead becomes a run_failed event.
            self._close_auxiliary()
        self._persist(record)
        if event == "run_failed":
            self.failure_logged = True
            self._terminal = True
        elif event == "run_complete":
            self._terminal = True
        elif event in ("update", "evaluation"):
            if event == "update":
                self._write_update(record)
            else:
                self._write_evaluation(record)
            for stream in self._aux:
                stream.flush()
            self._tb.flush()

    def record_failure(self, engine, exc):
        """Also cover failures before TrainingEngine.run starts."""
        if not self.failure_logged and not self._terminal:
            self({"event": "run_failed", "run_id": self.run_id,
                  "status": "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                  "error_type": type(exc).__name__, "error": str(exc),
                  "notes": list(getattr(exc, "__notes__", ())), **asdict(engine.progress)})
