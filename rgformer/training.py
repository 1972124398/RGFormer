"""Training update engine, staged execution and formal evaluation boundary.

The update engine is production code. The actual evaluation implementation
is rgformer.evaluation.evaluate_training_update. The callback additionally
owns persistence and logging; no production no-op or fabricated best exists.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
import logging
from pathlib import Path
from traceback import clear_frames
import uuid

import torch

from .config import StageConfig, load_training_config, resolve_stages
from .data import (PlateDataset, SnapshotIndex, derive_seed,
                   fixed_evaluation_source, make_train_loader, seed_model_rng)
from .geometry import Plate
from .numeric_contract import require_fp32_scalar
from .losses import SampleObjective, sample_training_loss
from .measurement import phase, observe_sample
from .model import RGFormer
from .runtime_errors import execution_device as _execution_device, restore_actions
from .optimization import (WeightEMA, WindowMetrics, adamw_window_step,
                           apply_stage_freeze, configure_adamw, stage_learning_rate)


def _sample_failure(exc, sample):
    """Keep sample identity and stack locations, not failed activation locals."""
    note = (f"training sample_index={sample.get('sample_index')!r}, "
            f"sample_id={sample.get('sample_id')!r}")
    if note not in getattr(exc, "__notes__", ()):
        exc.add_note(note)
    # On a failed forward/backward, a retained exception can otherwise keep
    # entire unconsumed autograd graphs alive through unwound Python frames.
    # This is an error-only operation; executing frames are left untouched.
    clear_frames(exc.__traceback__)


def backward_training_sample(model, sample, *, device, amp: str, h0: float,
                             effective_loss, non_blocking: bool = False):
    """Transfer and backpropagate one Dataset sample, returning detached metrics.

    No window normalization, clipping or optimizer step belongs here.
    The complete N+1 graph lives only within this sample.
    """
    points = point_mask = target = result = None
    try:
        with phase("train.transfer"):
            points = sample["points"].to(device=device, non_blocking=non_blocking).unsqueeze(0)
            point_mask = sample["point_mask"].to(device=device, non_blocking=non_blocking).unsqueeze(0)
            target = Plate.from_mapping(sample["target_plates"]).to(
                device, non_blocking=non_blocking)
        result = sample_training_loss(
            model, points, point_mask, target, amp=amp, h0=h0,
            effective_loss=effective_loss)
        with phase("train.backward"):
            result.loss.backward()
        return result.metrics
    except BaseException as exc:
        _sample_failure(exc, sample)
        raise
    finally:
        # Also release the direct tensor/loss references if this frame is
        # kept by an exception. Backward itself uses ordinary retain_graph=False.
        del points, point_mask, target, result, sample


@dataclass
class TrainingProgress:
    """In-memory counters only; this is not a resumable checkpoint state.

    Draws count samples in full micro-batches delivered to the main process,
    including repeated indices. Prefetch and failed reads are not reported
    as consumed batches. Backward counts distinguish interrupted windows.
    """
    global_update: int = 0
    global_micro_batches: int = 0
    global_draws: int = 0
    global_backward_samples: int = 0
    stage_index: int = -1
    stage_update: int = 0
    stage_micro_batches: int = 0
    stage_draws: int = 0
    stage_backward_samples: int = 0

    def begin_stage(self, index: int) -> None:
        self.stage_index = index
        self.stage_update = 0
        self.stage_micro_batches = 0
        self.stage_draws = 0
        self.stage_backward_samples = 0

    def consume_batch(self, size: int) -> None:
        self.global_micro_batches += 1
        self.stage_micro_batches += 1
        self.global_draws += size
        self.stage_draws += size

    def backward_done(self) -> None:
        self.global_backward_samples += 1
        self.stage_backward_samples += 1

    def update_done(self) -> None:
        self.global_update += 1
        self.stage_update += 1

    def require_complete_stage(self, stage: StageConfig) -> None:
        """Check the actual delivered/processed budget at stage completion."""
        if (self.stage_update, self.stage_micro_batches, self.stage_draws,
                self.stage_backward_samples) != (
                stage.updates, stage.micro_batches, stage.draws, stage.draws):
            raise RuntimeError("stage training budget did not complete")


@dataclass(frozen=True)
class UpdateRecord:
    """One successful optimizer step and its actual window statistics."""
    stage: str
    stage_index: int
    global_update: int
    stage_update: int
    global_micro_batches: int
    stage_micro_batches: int
    global_draws: int
    stage_draws: int
    window_samples: int
    window_micro_batches: int
    base_lr: float
    module_lrs: dict[str, float]
    grad_norm: float
    metrics: dict[str, float]
    ema_updated: bool


def evaluation_due(stage: StageConfig, update: int) -> bool:
    interval = stage.config["train"]["eval_every_updates"]
    return update == stage.updates or (interval > 0 and update % interval == 0)


@contextmanager
def _stage_batches(index, stage, sampling_seed):
    """Own one bounded stage loader, including early exit and cancellation."""
    config = stage.config
    dataset = PlateDataset(index, config["data"]["num_points"],
                           config["data"]["sampling"]["grid_resolution"], sampling_seed)
    resources = ExitStack()
    resources.callback(dataset.close)
    loader = iterator = None

    def consume():
        # A closable generator, rather than exposing the underlying
        # DataLoader iterator to callers. It retains no yielded batch.
        yield from iterator

    def shutdown_workers():
        with phase("train.loader_shutdown", device_time=False):
            iterator._shutdown_workers()

    try:
        # No persistent SQLite connection is inherited by worker processes.
        index.close()
        with phase("train.loader_start", device_time=False):
            loader = make_train_loader(dataset, config, stage.updates, stage.index)
            iterator = iter(loader)
            # PyTorch has no public close for persistent DataLoader workers.
            if hasattr(iterator, "_shutdown_workers"):
                resources.callback(shutdown_workers)
        batches = consume()
        resources.callback(batches.close)
        yield batches
    except BaseException as exc:
        try:
            resources.close()
        except BaseException as cleanup_error:
            exc.add_note(f"DataLoader cleanup also failed: {cleanup_error!r}")
        raise
    else:
        resources.close()
    finally:
        # Even a retained consumer or traceback must not own the stage
        # loader's iterator/prefetch queues after the context exits.
        iterator = loader = None


class TrainingEngine:
    """Single-use in-memory training run with a required formal evaluation hook.

    Construct with a fully resolved base config from load_training_config().
    `run(on_evaluation=..., on_event=...)` builds the real model once. The
    evaluator is called at exact successful-update boundaries and must return
    only after the fixed evaluation and any required saves complete, restoring
    raw weights, modes, runtime settings and RNG (§7.3). Exceptions abort the
    run. No dummy evaluator is supplied by production code.

    Event payloads contain only plain metadata and detached scalar values.
    Use evaluation.evaluate_training_update within the callback. The CLI
    owns durable logs; CheckpointWriter owns model file publication
    and new-run directory protection. No training-resume data is written here.
    """
    def __init__(self, base_config: dict):
        self.base_config = deepcopy(base_config)
        self.stages = resolve_stages(self.base_config)
        self.run_id = uuid.uuid4().hex
        self.progress = TrainingProgress()
        self.status = "created"
        self.model = None
        self.optimizer = None
        self.ema = None
        self.index = None
        self.h0 = None
        self.evaluation_source = None
        self.device = None
        self.stage = None
        self._stage_objective = None
        self.sampling_seed = derive_seed(self.base_config["train"]["seed"], "space_sampling")

    def _resolve_device(self) -> torch.device:
        # The base AMP also controls formal evaluation/deployment; a stage
        # override cannot waive that device requirement.
        train = self.base_config["train"]
        return _execution_device(
            train["device"], bf16=(train["amp"] == "bf16" or any(
                stage.config["train"]["amp"] == "bf16" for stage in self.stages)))

    def _initialize(self, *, device: torch.device | None = None):
        """Fresh run only; a diagnostic may pass the already resolved device."""
        base = self.base_config
        train = base["train"]
        self.device = self._resolve_device() if device is None else device
        ema_config = train["ema"]
        if ema_config["enabled"]:
            ema_config = {**ema_config, "device": str(_execution_device(ema_config["device"]))}
        self.index = SnapshotIndex(base["data"]["database"])
        self.h0 = self.index.metadata.thickness_scale(
            base["geometry"]["size_floor_normalized"])
        # Explicit thickness-head initialization is not a bypass: h0 is
        # still the run-wide FP32 denominator in Hungarian/Plate loss.
        require_fp32_scalar(self.h0, "database metadata h0", positive=True)
        rules = base["evaluation"]
        self.evaluation_source = fixed_evaluation_source(
            self.index, rules["sample_count"], rules["seed"])
        seed_model_rng(train["seed"])
        self.model = RGFormer(base["model"], base["geometry"]).to(
            device=self.device, dtype=torch.float32)
        self.model.initialize_for_training(self.h0)
        if ema_config["enabled"]:
            self.ema = WeightEMA(self.model, ema_config)

    def _begin_stage(self, stage: StageConfig):
        """Apply effective execution settings to the same run model and EMA."""
        # Record the attempted stage before setup so setup failures have the
        # correct stage identity and zero stage-local update count.
        self.stage = stage
        self.progress.begin_stage(stage.index)
        cfg, train = stage.config, stage.config["train"]
        self._stage_objective = SampleObjective(stage.effective_loss, self.h0)
        torch.set_float32_matmul_precision(cfg["compute"]["matmul_precision"])
        self.model.set_runtime(
            sampling_seed=self.sampling_seed,
            grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
            compute=cfg["compute"], checkpoint=train["checkpoint"])
        apply_stage_freeze(self.model, train["freeze_modules"])
        self.optimizer = configure_adamw(
            self.model, train, self.optimizer, reset=stage.reset_optimizer)

    def _backward_batch(self, batch, metrics, effective_loss):
        """Consume the delivered list in draw order, releasing each sample."""
        config = self.stage.config
        train = config["train"]
        self.progress.consume_batch(len(batch))
        # collate_fn gives this consumer its own list. Pop without copying
        # the tensors or retaining earlier samples through the micro-batch.
        batch.reverse()
        try:
            while batch:
                sample = batch.pop()
                try:
                    observe_sample(sample)
                    values = backward_training_sample(
                        self.model, sample, device=self.device, amp=train["amp"],
                        h0=self.h0, effective_loss=effective_loss,
                        non_blocking=config["loader"]["non_blocking"])
                    self.progress.backward_done()
                    metrics.add(values)
                except BaseException as exc:
                    _sample_failure(exc, sample)
                    raise
                finally:
                    sample = values = None
        finally:
            # A failed/cancelled batch is discarded, never replayed.
            batch.clear()

    def _window(self, batches, effective_loss=None) -> UpdateRecord:
        stage = self.stage
        train = stage.config["train"]
        p = self.progress
        metrics = WindowMetrics()
        first_micro_batch = p.stage_micro_batches
        batch_size, accum_steps = train["batch_size"], train["accum_steps"]
        failure = None
        try:
            # Both formal training and diagnostic prefixes use the validated
            # stage objective. Direct callers may still supply an explicit map.
            if effective_loss is None:
                effective_loss = self._stage_objective
            elif not isinstance(effective_loss, SampleObjective):
                effective_loss = SampleObjective(effective_loss, self.h0)
            for _ in range(accum_steps):
                try:
                    with phase("train.data_wait", device_time=False):
                        batch = next(batches)
                except StopIteration as exc:
                    raise RuntimeError("training loader ended before the update budget") from exc
                if not isinstance(batch, list) or len(batch) != batch_size:
                    raise RuntimeError("training requires a full micro-batch")
                self._backward_batch(batch, metrics, effective_loss)
                del batch

            # Every requested full batch and sample backward/metric
            # addition succeeded. Normalize by the actual sample count.
            means = metrics.mean()
            base_lr = stage_learning_rate(stage.updates, p.stage_update + 1, train)
            with phase("train.adamw"):
                norm, rates = adamw_window_step(
                    self.optimizer, sample_count=metrics.count, base_lr=base_lr, train=train)
            # Only a normally returned native step advances the update.
            # No rollback, retry or extra full-state scan.
            p.update_done()
            with phase("train.weight_ema"):
                updated = self.ema.update(self.model, p.global_update) if self.ema is not None else False
        except BaseException as exc:
            failure = exc
            raise
        finally:
            # The window owns accumulated gradients, even for standalone
            # diagnostics that call _window directly instead of run().
            try:
                self.optimizer.zero_grad(set_to_none=True)
            except BaseException as cleanup_error:
                if failure is None:
                    raise
                failure.add_note(f"gradient cleanup also failed: {cleanup_error!r}")

        # Success becomes externally visible only after the complete
        # step -> counter -> EMA -> clear-grad boundary has returned.
        return UpdateRecord(
            stage=stage.name, stage_index=stage.index,
            global_update=p.global_update, stage_update=p.stage_update,
            global_micro_batches=p.global_micro_batches, stage_micro_batches=p.stage_micro_batches,
            global_draws=p.global_draws, stage_draws=p.stage_draws,
            window_samples=metrics.count,
            window_micro_batches=p.stage_micro_batches - first_micro_batch,
            base_lr=base_lr, module_lrs=rates, grad_norm=norm,
            metrics=means, ema_updated=updated)

    def _run_stage(self, stage, on_evaluation, emit):
        self._begin_stage(stage)
        train = stage.config["train"]
        effective_loss = stage.effective_loss
        emit("stage_start", stage=stage.name, stage_index=stage.index,
             updates=stage.updates, planned_draws=stage.draws,
             reset_optimizer=stage.reset_optimizer, config=deepcopy(stage.config),
             effective_loss=deepcopy(effective_loss))
        with _stage_batches(self.index, stage, self.sampling_seed) as batches:
            for _ in range(stage.updates):
                record = self._window(batches)
                if (record.stage_update % train["log_every_updates"] == 0
                        or record.stage_update == stage.updates):
                    emit("update", **asdict(record))
                if evaluation_due(stage, record.stage_update):
                    on_evaluation(self, record)
            # The sampler's finite budget contains exactly U*A batches;
            # no additional sample is requested to detect a dataset tail.
        self.progress.require_complete_stage(stage)
        emit("stage_complete", stage=stage.name, **asdict(self.progress))

    @contextmanager
    def _run_resources(self):
        """Own run-level cleanup for both formal training and diagnostics.

        The window owns its gradients and the stage owns its loader. This
        outer boundary covers initialization, stage setup, callbacks and
        early exit, without releasing the model/EMA/optimizer kept by the
        caller for in-memory inspection.
        """
        previous_precision = torch.get_float32_matmul_precision()
        failure = None
        try:
            yield
        except BaseException as exc:
            failure = exc
            raise
        finally:
            restore_actions((
                ("run gradient cleanup",
                 lambda: self.optimizer.zero_grad(set_to_none=True)
                 if self.optimizer is not None else None),
                ("run database close",
                 lambda: self.index.close() if self.index is not None else None),
                ("run matmul precision restoration",
                 lambda: torch.set_float32_matmul_precision(previous_precision)),
            ), failure)

    def run(self, *, on_evaluation, on_event=None):
        if self.status != "created":
            raise RuntimeError("TrainingEngine is single-use; no training resume")
        if not callable(on_evaluation):
            raise TypeError("a formal evaluation callback is required")
        if on_event is not None and not callable(on_event):
            raise TypeError("on_event must be callable")

        def emit(event, **fields):
            record = {"event": event, "run_id": self.run_id, **fields}
            if on_event is not None:
                on_event(record)
            else:
                logging.getLogger(__name__).info("%s", record)

        self.status = "running"
        try:
            with self._run_resources():
                self._initialize()
                emit("run_start", config=deepcopy(self.base_config),
                     h0=self.h0, evaluation_source=deepcopy(self.evaluation_source),
                     database=str(self.index.path), database_id=self.index.metadata.database_id,
                     sample_count=len(self.index), sampling_seed=self.sampling_seed,
                     planned_updates=sum(s.updates for s in self.stages),
                     planned_draws=sum(s.draws for s in self.stages))
                for stage in self.stages:
                    self._run_stage(stage, on_evaluation, emit)
            # The cleanup and the completion sink must both succeed before
            # this single-use run can be reported as completed.
            emit("run_complete", **asdict(self.progress))
            self.status = "completed"
            return self
        except BaseException as exc:
            self.status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
            exc.add_note(f"run_id={self.run_id}, stage_index={self.progress.stage_index}, "
                         f"global_update={self.progress.global_update}, "
                         f"stage_update={self.progress.stage_update}, "
                         f"global_draws={self.progress.global_draws}")
            try:
                emit("run_failed", status=self.status, error_type=type(exc).__name__,
                     error=str(exc), notes=list(getattr(exc, "__notes__", ())),
                     **asdict(self.progress))
            except BaseException as log_error:
                exc.add_note(f"failure logging also failed: {log_error!r}")
            raise


def run_training(*, config: Path, output: Path | None = None) -> None:
    """Execute a new, real training run with durable diagnostics and last/best.

    Resolve configuration/paths before touching output. The checkpoint
    writer exclusively claims the empty directory for the whole run, then
    the log opens its own exclusive event stream. No resume, external weight
    injection, or alternate training backend.
    """
    from .checkpoint import CheckpointWriter
    from .run_logging import RunLog

    base = load_training_config(config, output=output)
    engine = TrainingEngine(base)
    writer = CheckpointWriter(base["train"]["output"], engine.run_id)
    with RunLog(writer.output, engine.run_id) as logs:
        try:
            logs({"event": "run_created", "run_id": engine.run_id,
                  "config_path": str(Path(config).resolve()), "output": str(writer.output),
                  "config": deepcopy(engine.base_config),
                  "planned_updates": sum(s.updates for s in engine.stages),
                  "planned_draws": sum(s.draws for s in engine.stages)})
            logs.start_scalar_logs()
            writer.on_event = logs
            engine.run(on_evaluation=writer, on_event=logs)
        except BaseException as exc:
            try:
                logs.record_failure(engine, exc)
            except BaseException as log_error:
                exc.add_note(f"failure logging also failed: {log_error!r}")
            raise


def run_checkpoint_evaluation(
    *,
    config: Path,
    checkpoint: Path,
    output: Path,
    weights: str | None = None,
    eos_threshold: float | None = None,
    device: str | torch.device = "cuda:0",
    cancelled=None,
) -> None:
    """Independent checkpoint evaluation, with no training-directory dependency.

    The CLI chooses CUDA:0. Explicit CPU is available to in-process diagnostic
    callers; never fall back silently. External YAML chooses ONLY the DB.
    """
    from .checkpoint import load_checkpoint_model
    from .config import load_checkpoint_database
    from .evaluation import evaluate_fixed, EvaluationAborted, EvaluationCancelled
    from .export import reserve_evaluation_directory, write_json_result
    from .generation import eos_logit_threshold

    with reserve_evaluation_directory(output) as output:
        database = load_checkpoint_database(config)
        loaded = load_checkpoint_model(checkpoint, weights=weights, device=device)
        inference, evaluation = loaded.inference_config, loaded.evaluation_config
        rules = evaluation["rules"]
        threshold = inference["infer"]["eos_threshold"] if eos_threshold is None else eos_threshold
        eos_logit_threshold(threshold)
        meta = loaded.metadata
        provenance = {
            "checkpoint": str(loaded.checkpoint), "checkpoint_type": meta["checkpoint_type"],
            "run_id": meta["run_id"], "weights_kind": loaded.weights_kind,
            "stage": meta["stage"], "stage_index": meta["stage_index"],
            "global_update": meta["global_update"], "stage_update": meta["stage_update"],
            "database": str(database), "eos_threshold": float(threshold),
            "device": str(loaded.device), "amp": inference["amp"],
            "timeout_seconds": rules["sample_timeout_seconds"],
            "evaluation_rules": rules, "evaluation_loader": evaluation["loader"],
        }
        if rules["volume_iou"]:
            provenance["eval_integral_seed"] = derive_seed(rules["seed"], "eval_integral")
        source = report = None
        try:
            with SnapshotIndex(database) as index:
                source = fixed_evaluation_source(index, rules["sample_count"], rules["seed"],
                                                 saved=meta["evaluation_source"])
                provenance["evaluation_source"] = source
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
            if isinstance(exc, (EvaluationAborted, EvaluationCancelled)):
                error = exc
            else:
                cls = EvaluationCancelled if isinstance(exc, KeyboardInterrupt) else EvaluationAborted
                error = cls(f"{type(exc).__name__}: {exc}", source,
                            report.samples if report is not None else ())
                for note in getattr(exc, "__notes__", ()):
                    error.add_note(note)
            # Even if all rows ran, failed index cleanup/cancellation makes them
            # diagnostic only. A failed diagnostic write must not replace the
            # execution failure (especially KeyboardInterrupt).
            try:
                write_json_result(output / "metrics.json", dict(
                    provenance, status="cancelled" if isinstance(error, EvaluationCancelled) else "aborted",
                    metrics=None, samples=list(error.samples), error_type=type(error).__name__,
                    error_message=str(error), error_notes=list(getattr(error, "__notes__", ()))))
            except BaseException as write_error:
                error.add_note(f"evaluation diagnostic write also failed: {write_error!r}")
            if error is exc:
                raise
            raise error from exc
        write_json_result(output / "metrics.json", dict(
            provenance, status="completed", metrics=report.metrics, samples=list(report.samples)))
