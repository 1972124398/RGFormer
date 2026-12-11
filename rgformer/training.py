"""Training update engine, staged execution and formal evaluation boundary.

The update engine is production code. The actual evaluation implementation
is rgformer.evaluation.evaluate_training_update. The callback additionally
owns persistence and logging; no production no-op or fabricated best exists.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
import logging
import sys
from pathlib import Path
from time import perf_counter
from traceback import clear_frames
from types import SimpleNamespace
import uuid

import torch

from .config import (StageConfig, load_training_config, resolve_stages,
                     inference_config, evaluation_config)
from .evaluation import EvaluationProtocol
from .data import (PlateDataset, SnapshotIndex, SnapshotIdentityError, derive_seed,
                   fixed_evaluation_source, make_train_loader, seed_model_rng,
                   transfer_sample_tensor, TrainingDrawCursor, capture_model_rng,
                   loader_batches, restore_model_rng)
from .geometry import Plate
from ._precision import require_outside_autocast, set_matmul_precision
from .numeric_contract import require_fp32_scalar
from .losses import SampleObjective, sample_training_loss
from .measurement import phase, observe_sample
from .model import RGFormer
from .runtime_errors import restore_actions
from .device import execution_device
from .optimization import (WeightEMA, WindowMetrics, adamw_window_step,
                           apply_stage_freeze, configure_adamw, snapshot_adamw,
                           stage_learning_rate, restore_adamw, restore_weight_ema)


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
                             effective_loss, non_blocking: bool = False,
                             pin_memory: bool = False):
    """Transfer and backpropagate one complete raw sample, returning detached metrics.

    No window normalization, clipping or optimizer step belongs here.
    The complete N+1 graph lives only within this sample.
    """
    target = result = None
    try:
        require_outside_autocast()
        with phase("train.transfer"):
            # Only the current object's reference is transferred here.
            # Stem owns the raw CPU layout and bounded point-block transfer.
            target = Plate(*(transfer_sample_tensor(
                value.detach(), device, pin_memory=pin_memory, non_blocking=non_blocking,
                dtype=torch.float32)
                for value in Plate.from_mapping(sample["target_plates"]).tensors()))
        result = sample_training_loss(
            model, sample["xyz"], target, amp=amp, h0=h0,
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
        del target, result, sample


@dataclass
class TrainingProgress:
    """Actual progress counters; not by themselves a resumable checkpoint.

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

    def require_update_boundary(self, stage: StageConfig, *, preceding_stages=()) -> None:
        """One completed position for stage budget, LR, and global progress.

        Formal runs count all preceding stages; a standalone diagnostic
        starts with zero global progress at its explicitly selected stage.
        The preceding budget is derived from the plan, never another cursor.
        """
        train = stage.config["train"]
        batches = self.stage_update * train["accum_steps"]
        draws = batches * train["batch_size"]
        if (self.stage_index != stage.index
                or not 0 <= self.stage_update <= stage.updates
                or (self.stage_micro_batches, self.stage_draws,
                    self.stage_backward_samples) != (batches, draws, draws)):
            raise RuntimeError("training progress is not at a complete stage update boundary")
        if (self.global_update != sum(s.updates for s in preceding_stages) + self.stage_update
                or self.global_micro_batches != sum(s.micro_batches for s in preceding_stages) + batches
                or self.global_draws != sum(s.draws for s in preceding_stages) + draws
                or self.global_backward_samples != self.global_draws):
            raise RuntimeError("global progress disagrees with completed stages and active update")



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
    grad_tensor_count: int
    trainable_tensor_count: int
    metrics: dict[str, float]
    ema_updated: bool
    # Counts are for the actual successfully processed draws (including repeats),
    # not distinct database rows or padded/compressed token capacities.
    window_input_points: int
    window_reference_plates: int
    window_max_input_points: int
    window_max_reference_plates: int
    window_seconds: float
    window_data_wait_seconds: float


@contextmanager
def _stage_batches(index, stage, *, draw_cursor=None, end_update=None):
    """Own one finite training segment up to an absolute stage update.

    A fresh loader starts at the committed draw cursor. Restrict its native
    sampler to the next evaluation boundary, rather than reading objects
    that can only be used after evaluation.
    """
    dataset = PlateDataset(index)
    failure = None
    try:
        # Even a previously used main-process reader is reopened against
        # the captured snapshot. Each segment owns its complete data lifetime.
        index.close()
        with loader_batches(make_train_loader(
                dataset, stage.config, stage.updates if end_update is None else end_update,
                stage.index, draw_cursor=draw_cursor)) as batches:
            yield batches
    except BaseException as exc:
        failure = exc
        raise
    finally:
        restore_actions((("training dataset cleanup", dataset.close),), failure)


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
    and run-directory protection. Full resume restoration uses the same engine;
    file publication remains the checkpoint responsibility of the writer.
    """
    def __init__(self, base_config: dict):
        # Own the resolved run and its independent stage plan from construction.
        # Keep the public base mapping for inspection and explicit drift
        # detection, but never consume changes to it as effective settings.
        self._base_config = deepcopy(base_config)
        self.base_config = deepcopy(self._base_config)
        self._stages = tuple(resolve_stages(self._base_config))
        self.run_id = uuid.uuid4().hex
        self.progress = TrainingProgress()
        self.status = "created"
        self.model = None
        self.optimizer = None
        self.ema = None
        self.index = None  # training draws and h0 only
        self.evaluation_index = None  # fixed evaluation snapshot (may alias self.index)
        self.h0 = None
        self._formal_protocol = None
        self.device = None
        self._stage = None
        # Formal runs always start from stage zero. Only a fresh diagnostic
        # prefix may choose another origin for its own actual global counts.
        self._first_stage_index = 0
        self._stage_objective = None
        self._optimizer_action = None
        self._draw_cursor = None
        self._update_boundary_ready = False
        self._resume_state = None

    @classmethod
    def from_resume_state(cls, document):
        """Own a validated, independently loaded complete training document.

        The caller transfers ownership of the CPU state (native AdamW may
        adopt its tensors). Never use a deployment checkpoint here.
        """
        from .resume import validate_resume_state

        validate_resume_state(document)
        engine = cls(document["config"])
        engine.run_id = document["run_id"]
        engine.progress = TrainingProgress(**document["progress"])
        engine._resume_state = document
        return engine

    @property
    def stages(self) -> list[StageConfig]:
        """Independent inspection/diagnostic copies, not live stage settings."""
        return deepcopy(list(self._stages))

    @property
    def stage(self) -> StageConfig | None:
        return deepcopy(self._stage)

    def _require_run_config(self):
        if self.base_config != self._base_config:
            raise ValueError("run configuration or formal evaluation protocol changed after stage resolution")

    def _execution_record(self, *, amp, compute):
        """Resolved devices and numerical policy, not a claim of uniform tensor dtype."""
        return {
            "device": str(self.device),
            "parameter_dtype": str(next(self.model.parameters()).dtype),
            "amp": amp,
            "feature_autocast_dtype": "torch.bfloat16" if amp == "bf16" else None,
            "matmul_precision": compute["matmul_precision"],
            "knn_distance_mode": compute["knn_distance_mode"],
            "ema_device": str(self.ema.device) if self.ema is not None else None,
        }

    @property
    def evaluation_source(self):
        # No caller or event sink can edit the run-owned fixed slots in place.
        return None if self._formal_protocol is None else deepcopy(self._formal_protocol.source)

    def formal_evaluation_protocol(self) -> EvaluationProtocol:
        """Return the frozen inputs, rejecting drift even before the first best."""
        protocol = self._formal_protocol
        if protocol is None:
            raise RuntimeError("formal evaluation protocol has not been initialized")
        self._require_run_config()
        base = self._base_config
        if (inference_config(base) != protocol.inference
                or evaluation_config(base) != protocol.config
                or base["train"]["ema"]["enabled"] != (self.ema is not None)
                or ("ema" if protocol.config["rules"]["use_ema"] and self.ema is not None
                    else "raw") != protocol.weights_kind):
            raise ValueError("formal evaluation protocol changed during the run")
        return deepcopy(protocol)

    def _resolve_device(self) -> torch.device:
        # The base AMP also controls formal evaluation/deployment; a stage
        # override cannot waive that device requirement.
        self._require_run_config()
        train = self._base_config["train"]
        return execution_device(
            train["device"], bf16=(train["amp"] == "bf16" or any(
                stage.config["train"]["amp"] == "bf16" for stage in self._stages)))

    def _initialize(self, *, device: torch.device | None = None, saved=None):
        """Establish the run inputs, then construct fresh or restore native state."""
        self._require_run_config()
        if self.device is not None or self.model is not None or self.index is not None:
            raise RuntimeError("training model and run resources may only be initialized once")
        base = self._base_config
        train = base["train"]
        require_outside_autocast()
        # PyTorch constructors and CPU DataLoader internals otherwise inherit
        # ambient defaults. Post-construction .to(FP32) cannot undo a different
        # random initialization, and a non-CPU default can change its RNG bank.
        if torch.get_default_dtype() != torch.float32 or torch.get_default_device().type != "cpu":
            raise RuntimeError("training requires PyTorch's CPU/FP32 defaults; use train.device for execution")
        resolved = self._resolve_device()
        if device is not None and device != resolved:
            raise ValueError("diagnostic device does not match the resolved run device")
        self.device = resolved
        ema_config = train["ema"]
        if ema_config["enabled"]:
            ema_config = {**ema_config, "device": str(execution_device(ema_config["device"]))}
        self.index = SnapshotIndex(base["data"]["database"])
        self.h0 = self.index.metadata.thickness_scale()
        # Explicit thickness-head initialization is not a bypass: h0 is
        # still the run-wide FP32 denominator in Hungarian/Plate loss.
        require_fp32_scalar(self.h0, "database metadata h0", positive=True)
        rules = base["evaluation"]
        validation_database = base["data"]["validation_database"]
        if validation_database is None:
            self.evaluation_index = self.index
            source_kind = "training_internal"
        else:
            # A declared validation database is mandatory, never a fallback.
            # Reject aliases/copies with the same snapshot identity. Distinct
            # IDs are necessary, not proof of original-object disjointness.
            if Path(validation_database).resolve() == self.index.path:
                raise SnapshotIdentityError("data.validation_database must not be the training database")
            self.evaluation_index = SnapshotIndex(validation_database)
            if self.evaluation_index.metadata.database_id == self.index.metadata.database_id:
                raise SnapshotIdentityError(
                    "data.validation_database must have a different database_id from data.database")
            source_kind = "independent_validation"
        if saved is not None:
            if (str(self.device) != saved["device"]
                    or asdict(self.index.metadata) != saved["training_snapshot"]
                    or asdict(self.evaluation_index.metadata) != saved["evaluation_snapshot"]
                    or self.h0 != saved["h0"]):
                raise SnapshotIdentityError("resume device, snapshots or training h0 differ")
        source = fixed_evaluation_source(
            self.evaluation_index, rules["sample_count"], rules["seed"],
            saved=None if saved is None else saved["evaluation_protocol"]["source"],
            source_kind=source_kind)
        self._formal_protocol = EvaluationProtocol.from_run(
            source, base, has_ema=ema_config["enabled"])
        if saved is not None and asdict(self._formal_protocol) != saved["evaluation_protocol"]:
            raise ValueError("live formal evaluation protocol differs from saved resume")
        if saved is None:
            seed_model_rng(train["seed"])
        # Model construction consumes the seeded CPU RNG once, regardless of
        # the selected execution device. Resume replaces these initial values
        # and restores the saved RNG after all native state construction.
        with torch.device("cpu"):
            self.model = RGFormer(base["model"])
        self.model.to(device=self.device, dtype=torch.float32)
        if saved is None:
            self.model.initialize_for_training(self.h0)
            if ema_config["enabled"]:
                self.ema = WeightEMA(self.model, ema_config)
        else:
            self._restore_active_stage(saved, ema_config)

    def _restore_active_stage(self, saved, ema_config):
        """Restore an entered stage, not its entrance/reset transaction."""
        from .checkpoint import _same_structure

        p = TrainingProgress(**saved["progress"])
        stage = self._stages[p.stage_index]
        train = stage.config["train"]
        _same_structure(self.model.state_dict(), saved["raw"], "resume.raw")
        self.model.load_state_dict(saved["raw"], strict=True)
        self.model.train()
        self.progress = p
        self._stage = stage
        self._draw_cursor = TrainingDrawCursor.from_state(saved["train_draw"])
        set_matmul_precision(stage.config["compute"]["matmul_precision"])
        self.model.set_runtime(compute=stage.config["compute"], checkpoint=train["checkpoint"])
        self.optimizer = restore_adamw(
            self.model, stage, p.stage_update, saved["optimizer"],
            parameter_names=saved["optimizer_parameter_names"])
        self._optimizer_action = "restored"
        self.ema = restore_weight_ema(self.model, ema_config, p.global_update, saved["ema"])
        self._stage_objective = SampleObjective(
            stage.effective_loss, self.h0,
            eos_threshold=self.formal_evaluation_protocol().eos_threshold)
        self.optimizer.zero_grad(set_to_none=True)
        # Model construction and all native state initialization must finish
        # before resetting the model RNG; loaders use their separate generators.
        restore_model_rng(saved["model_rng"], self.device)
        self._update_boundary_ready = True
        self._require_update_boundary(completed=True)

    def _begin_stage(self, stage: StageConfig, *, fresh_diagnostic=False):
        """Enter a new stage, not an already entered stage's restoration."""
        # Record the attempted stage before setup so setup failures have the
        # correct stage identity and zero stage-local update count.
        self._require_run_config()
        if (not isinstance(stage, StageConfig) or type(stage.index) is not int
                or not 0 <= stage.index < len(self._stages)
                or stage != self._stages[stage.index]):
            raise ValueError("stage does not match the resolved run configuration")
        # A diagnostic may start a selected stage from fresh weights, but
        # a formal run may neither skip nor restart a stage. A failed or
        # incomplete stage cannot be replaced by resetting its local counters.
        if self._stage is None:
            if fresh_diagnostic:
                if self.status != "created" or self._resume_state is not None:
                    raise RuntimeError("a diagnostic prefix requires a fresh standalone training engine")
                self._first_stage_index = stage.index
            elif stage.index != 0:
                raise RuntimeError("training must start with the first stage")
        else:
            if fresh_diagnostic or stage.index != self._stage.index + 1:
                raise RuntimeError("training stages must be entered once in order")
            self._require_update_boundary()
            if self.progress.stage_update != self._stage.updates:
                raise RuntimeError("stage training budget did not complete")

        # Use the owned stage, never a mutable mapping supplied by a caller.
        self._stage = stage = self._stages[stage.index]
        self._update_boundary_ready = False
        self.progress.begin_stage(stage.index)
        cfg, train = stage.config, stage.config["train"]
        self._draw_cursor = TrainingDrawCursor(
            len(self.index), train["batch_size"], train["seed"], stage.index)
        self._stage_objective = SampleObjective(
            stage.effective_loss, self.h0,
            eos_threshold=self.formal_evaluation_protocol().eos_threshold)
        set_matmul_precision(cfg["compute"]["matmul_precision"])
        self.model.set_runtime(
            compute=cfg["compute"], checkpoint=train["checkpoint"])
        apply_stage_freeze(self.model, train["freeze_modules"])
        action = ("created" if self.optimizer is None else
                  "reset" if stage.reset_optimizer else "inherited")
        self.optimizer = configure_adamw(
            self.model, train, self.optimizer, reset=stage.reset_optimizer,
            base_lr=stage_learning_rate(stage.updates, 1, train))
        self._optimizer_action = action
        # Zero completed updates is a valid *starting* boundary, but not a
        # checkpointable completed update of this stage.
        self._update_boundary_ready = True

    def _backward_batch(self, batch, metrics, effective_loss):
        """Consume the delivered list in draw order, releasing each sample."""
        config = self._stage.config
        train = config["train"]
        # Commit the actual delivered indices before the list is destructively
        # consumed. Loader prefetch has no reference to this RNG.
        self._draw_cursor.consume([sample["sample_index"] for sample in batch])
        self.progress.consume_batch(len(batch))
        # collate_fn gives this consumer its own list. Pop without copying
        # the tensors or retaining earlier samples through the micro-batch.
        batch.reverse()
        input_points = reference_plates = max_points = max_plates = 0
        try:
            while batch:
                sample = batch.pop()
                try:
                    # Only this object's full observation is encoded.
                    observe_sample(sample)
                    points = len(sample["xyz"])
                    plates = int(sample["target_plates"]["center"].shape[0])
                    values = backward_training_sample(
                        self.model, sample, device=self.device, amp=train["amp"],
                        h0=self.h0, effective_loss=effective_loss,
                        non_blocking=config["loader"]["non_blocking"],
                        pin_memory=config["loader"]["pin_memory"])
                    self.progress.backward_done()
                    metrics.add(values)
                    # Only include a draw after its full backward and metric
                    # reduction return. Shape metadata needs no device read.
                    input_points += points
                    reference_plates += plates
                    max_points = max(max_points, points)
                    max_plates = max(max_plates, plates)
                except BaseException as exc:
                    _sample_failure(exc, sample)
                    raise
                finally:
                    sample = values = None
        finally:
            # A failed/cancelled batch is discarded, never replayed.
            batch.clear()
        return input_points, reference_plates, max_points, max_plates

    def _require_update_boundary(self, *, completed=False) -> None:
        """Shared boundary for the next step and for independent state snapshots."""
        p, cursor, stage = self.progress, self._draw_cursor, self._stage
        if (not self._update_boundary_ready or self.status in ("failed", "cancelled")
                or cursor is None or stage is None or self.optimizer is None):
            raise RuntimeError("training requires a complete update boundary")
        p.require_update_boundary(
            stage, preceding_stages=self._stages[self._first_stage_index:stage.index])
        train = stage.config["train"]
        if (p.stage_index != cursor.stage_index
                or cursor.consumed_batches != p.stage_micro_batches
                or cursor.batch_size != train["batch_size"]
                or cursor.seed != train["seed"]
                or cursor.sample_count != len(self.index)):
            raise RuntimeError("training draw cursor is not at the completed update position")
        if self._base_config["train"]["ema"]["enabled"] != (self.ema is not None):
            raise RuntimeError("Weight EMA presence differs from the run configuration")
        if self.ema is not None:
            self.ema.require_position(p.global_update)
        if completed and p.stage_update == 0:
            raise RuntimeError("training state snapshot requires a completed update")
        # The same boundary protects training, snapshots and return from
        # evaluation. In particular a frozen group's eval mode must not
        # accidentally become train (or vice versa) between two windows.
        if (self.model.runtime_settings() != {
                "compute": stage.config["compute"], "checkpoint": train["checkpoint"]}
                or (self.status != "completed"
                    and torch.get_float32_matmul_precision() != stage.config["compute"]["matmul_precision"])):
            raise ValueError("training execution settings changed within the stage")
        frozen = set(train["freeze_modules"])
        if (not self.model.training or any(module.training != (name not in frozen)
                                           for name, module in self.model.parameter_modules())):
            raise RuntimeError("training module modes differ from the active stage")

    def _require_evaluation_position(self, record) -> int:
        """A formal evaluator may only use the current scheduled update."""
        p, stage = self.progress, self._stage
        if (self.status != "running" or stage is None
                or record.stage != stage.name
                or record.stage_index != p.stage_index
                or record.stage_update != p.stage_update
                or record.global_update != p.global_update
                or not stage.evaluation_due(p.stage_update)):
            raise RuntimeError("formal evaluation requires the current scheduled training update")
        self._require_update_boundary(completed=True)
        if any(param.grad is not None for param in self.model.parameters()):
            raise RuntimeError("formal evaluation requires cleared training gradients")
        return p.global_update

    def capture_training_optimizer_state(self) -> dict:
        """Independent CPU AdamW state and actual progress, not a resume file.

        The LR schedule has no independently advanced counter: its full
        position is progress.stage_index/stage_update plus the fixed stage
        plan. Restoring the optimizer at this position uses restore_adamw;
        raw, EMA, RNG, data and formal evaluation must be restored separately
        before a complete continuation is possible.
        """
        self._require_update_boundary(completed=True)
        self._require_run_config()
        return {"progress": asdict(self.progress),
                "optimizer": snapshot_adamw(self.optimizer)}

    def capture_training_ema_state(self) -> dict:
        """CPU EMA training state at a complete successful update boundary.

        The global position is present even for disabled EMA. Deployment
        snapshots remain weights-only; complete resume combines
        this constituent with raw, optimizer, progress, RNG and run identity.
        """
        self._require_update_boundary(completed=True)
        self._require_run_config()
        return {"global_update": self.progress.global_update,
                "ema": self.ema.capture_training_state() if self.ema is not None else None}

    def capture_training_random_state(self) -> dict:
        """Snapshot the RNGs and consumed draw position at a successful update.

        This is a constituent of complete resume state, not a model
        checkpoint or a promise to recover optimizer state by itself.
        """
        self._require_update_boundary(completed=True)
        self._require_run_config()
        p, cursor = self.progress, self._draw_cursor
        return {
            "database_id": self.index.metadata.database_id,
            "global_update": p.global_update, "stage_update": p.stage_update,
            "model_rng": capture_model_rng(self.device),
            "train_draw": cursor.state_dict(),
        }

    def _window(self, batches) -> UpdateRecord:
        started = perf_counter()
        self._require_update_boundary()
        stage = self._stage
        train = stage.config["train"]
        p = self.progress
        next_update = p.stage_update + 1
        # Determine the candidate LR before consuming any batch. An exhausted
        # stage cannot read data or backpropagate even through a direct caller.
        base_lr = stage_learning_rate(stage.updates, next_update, train)
        self._update_boundary_ready = False
        metrics = WindowMetrics()
        input_points = reference_plates = max_points = max_plates = 0
        data_wait_seconds = 0.0
        first_micro_batch = p.stage_micro_batches
        batch_size, accum_steps = train["batch_size"], train["accum_steps"]
        failure = batch = None
        try:
            # Both formal training and diagnostic prefixes consume the same
            # validated stage objective. No unlogged per-window override.
            self._require_run_config()
            require_outside_autocast()
            effective_loss = self._stage_objective
            for _ in range(accum_steps):
                wait_started = perf_counter()
                try:
                    with phase("train.data_wait", device_time=False):
                        batch = next(batches)
                except StopIteration as exc:
                    raise RuntimeError("training loader ended before the update budget") from exc
                data_wait_seconds += perf_counter() - wait_started
                if not isinstance(batch, list) or len(batch) != batch_size:
                    raise RuntimeError("training requires a full micro-batch")
                points, plates, batch_max_points, batch_max_plates = self._backward_batch(
                    batch, metrics, effective_loss)
                batch = None
                input_points += points
                reference_plates += plates
                max_points = max(max_points, batch_max_points)
                max_plates = max(max_plates, batch_max_plates)

            # No partial batch/window may become an update. Equal sample
            # weight is independent of the raw point or reference plate count.
            window_samples = metrics.count
            if window_samples != batch_size * accum_steps:
                raise RuntimeError("training accumulation window did not complete")
            means = metrics.mean()
            del metrics  # release the detached device accumulator before AdamW
            with phase("train.adamw"):
                norm, rates, grad_counts = adamw_window_step(
                    self.optimizer, sample_count=window_samples, base_lr=base_lr, train=train)
            # Only a normally returned native step advances the update.
            # No rollback, retry or extra full-state scan.
            p.update_done()
            with phase("train.weight_ema"):
                updated = self.ema.update(self.model, p.global_update) if self.ema is not None else False
        except BaseException as exc:
            failure = exc
            raise
        finally:
            # A malformed delivered micro-batch can fail before the normal
            # consumer is entered. Release it too, even if the exception
            # traceback or loader still retains the list.
            if isinstance(batch, list):
                batch.clear()
            batch = None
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
        record = UpdateRecord(
            stage=stage.name, stage_index=stage.index,
            global_update=p.global_update, stage_update=p.stage_update,
            global_micro_batches=p.global_micro_batches, stage_micro_batches=p.stage_micro_batches,
            global_draws=p.global_draws, stage_draws=p.stage_draws,
            window_samples=window_samples,
            window_micro_batches=p.stage_micro_batches - first_micro_batch,
            base_lr=base_lr, module_lrs=rates, grad_norm=norm,
            metrics=means, ema_updated=updated, **grad_counts,
            window_input_points=input_points, window_reference_plates=reference_plates,
            window_max_input_points=max_points, window_max_reference_plates=max_plates,
            # Host elapsed time through gradient cleanup, including data wait.
            # Do not synchronize CUDA merely to time ordinary training.
            window_seconds=perf_counter() - started,
            window_data_wait_seconds=data_wait_seconds)
        self._update_boundary_ready = True
        return record

    def _run_stage(self, stage, on_evaluation, emit, on_resume, *, resumed=False):
        if not resumed:
            self._begin_stage(stage)
        else:
            self._require_update_boundary(completed=True)
            if self._stage != stage:
                raise RuntimeError("restored stage does not match the active stage plan")
        stage = self._stage
        train = stage.config["train"]
        # Stage settings are applied before recording success. Read the actual
        # model runtime/precision and optimizer groups, not merely the YAML.
        compute = self.model.runtime_settings()["compute"]
        compute["matmul_precision"] = torch.get_float32_matmul_precision()
        emit("stage_resume" if resumed else "stage_start",
             stage=stage.name, stage_index=stage.index,
             global_update=self.progress.global_update, stage_update=self.progress.stage_update,
             updates=stage.updates, planned_draws=stage.draws,
             planned_micro_batches=stage.micro_batches,
             samples_per_update=train["batch_size"] * train["accum_steps"],
             reset_optimizer=stage.reset_optimizer, optimizer_action=self._optimizer_action,
             module_lrs_at_setup={g["name"]: float(g["lr"]) for g in self.optimizer.param_groups},
             config=deepcopy(stage.config), effective_loss=stage.effective_loss,
             execution=self._execution_record(amp=train["amp"], compute=compute),
             train_draw=self._draw_cursor.position(),
             train_loader_seed=derive_seed(train["seed"], f"train_loader/stage/{stage.index}"))
        if resumed and stage.evaluation_due(self.progress.stage_update):
            p = self.progress
            # No optimizer update or fabricated update metrics. The writer
            # owns the recovered commit prefix and completes only what is missing.
            position = SimpleNamespace(stage=stage.name, stage_index=p.stage_index,
                                       stage_update=p.stage_update, global_update=p.global_update)
            on_evaluation.finish_resumed_evaluation(self, position)
            self._require_evaluation_position(position)
        while self.progress.stage_update < stage.updates:
            start = self.progress.stage_update
            end = stage.next_evaluation_update(start)
            with _stage_batches(self.index, stage, draw_cursor=self._draw_cursor,
                                end_update=end) as batches:
                for _ in range(start, end):
                    record = self._window(batches)
                    if (record.stage_update % train["log_every_updates"] == 0
                            or record.stage_update == stage.updates):
                        emit("update", **asdict(record))
                    # Save independent periodic boundaries without retiring
                    # the live loader. Its speculative cursor is not saved.
                    # A coincident evaluation boundary is saved once below.
                    if on_resume is not None and stage.periodic_save_due(record.stage_update):
                        on_resume(self, record, reason="periodic")
                # No extra next(): the finite sampler ends at end*A.
            # Close the training iterator, cache and SQLite reader before
            # evaluation even when workers=0 or persistent_workers=True.
            # The committed cursor (not the retired sampler) resumes training.
            if on_resume is not None:
                on_resume(self, record, reason="before_evaluation")
            on_evaluation(self, record)
            # A callback returning normally is not enough if it left training
            # in evaluation mode, changed the numerical policy or advanced
            # the position. Reject before the post-evaluation save/transition.
            self._require_evaluation_position(record)
            if on_resume is not None:
                on_resume(self, record, reason="after_evaluation")
        self._require_update_boundary(completed=True)
        if self.progress.stage_update != stage.updates:
            raise RuntimeError("stage training budget did not complete")
        emit("stage_complete", stage=stage.name, **vars(self.progress))

    @contextmanager
    def _run_resources(self):
        """Own run-level cleanup for both formal training and diagnostics.

        The window owns its gradients and the stage owns its loader. This
        outer boundary covers initialization, stage setup, callbacks and
        early exit, without releasing the model/EMA/optimizer kept by the
        caller for in-memory inspection.
        """
        require_outside_autocast()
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
                ("run evaluation database close",
                 lambda: self.evaluation_index.close()
                 if self.evaluation_index is not None and self.evaluation_index is not self.index else None),
                ("run training database close",
                 lambda: self.index.close() if self.index is not None else None),
                ("run matmul precision restoration",
                 lambda: set_matmul_precision(previous_precision)),
            ), failure)

    def run(self, *, on_evaluation, on_event=None, on_resume=None):
        if self.status != "created" or self.device is not None or self.model is not None:
            raise RuntimeError("TrainingEngine is single-use; create a new engine to resume")
        if not callable(on_evaluation):
            raise TypeError("a formal evaluation callback is required")
        if on_resume is not None and not callable(on_resume):
            raise TypeError("on_resume must be callable or None")
        if on_event is not None and not callable(on_event):
            raise TypeError("on_event must be callable")
        resumed = self._resume_state is not None
        if resumed:
            from .checkpoint import CheckpointWriter

            saved_update = self._resume_state["progress"]["global_update"]
            if (not isinstance(on_evaluation, CheckpointWriter)
                    or on_evaluation.run_id != self.run_id
                    or on_evaluation.last_resume_update != saved_update
                    or not on_evaluation._restored):
                raise ValueError("resume requires the reconciled checkpoint writer for this boundary")
            if on_resume is not None and on_resume != on_evaluation.save_resume:
                raise ValueError("resume must use its reconciled writer for state publication")
            on_resume = on_evaluation.save_resume

        if on_event is None:
            from .run_logging import _ProgressText
            progress_text = _ProgressText(self._base_config["train"]["output"])
            logger = logging.getLogger(__name__)

        def emit(event, **fields):
            record = {"event": event, "run_id": self.run_id, **fields}
            if on_event is not None:
                on_event(record)
            else:
                message = progress_text(record)
                if message is not None:
                    logger.info("%s", message)

        self.status = "running"
        try:
            with self._run_resources():
                saved = self._resume_state
                self._resume_state = None
                if resumed:
                    self._initialize(saved=saved)
                else:
                    self._initialize()
                saved_selection = None if saved is None else saved["selection"]
                del saved  # release the deserialized CPU bank before training
                protocol = self.formal_evaluation_protocol()
                resumed_fields = ({"progress": asdict(self.progress),
                                   "saved_selection": saved_selection,
                                   "selection": on_evaluation.capture_selection_state(protocol)}
                                  if resumed else {})
                emit("run_resume" if resumed else "run_start",
                     **resumed_fields, config=deepcopy(self._base_config),
                     h0=self.h0, evaluation_source=protocol.source,
                     evaluation_execution=self._execution_record(
                         amp=protocol.inference["amp"], compute=protocol.inference["compute"]),
                     evaluation_protocol=protocol.config["fixed_protocol"],
                     evaluation_weights_kind=protocol.weights_kind,
                     evaluation_eos_threshold=protocol.eos_threshold,
                     evaluation_config=protocol.config,
                     database=str(self.index.path), database_id=self.index.metadata.database_id,
                     sample_count=len(self.index), evaluation_database=str(self.evaluation_index.path),
                     planned_updates=sum(s.updates for s in self._stages),
                     planned_draws=sum(s.draws for s in self._stages))
                first = self.progress.stage_index if resumed else 0
                for stage in self._stages[first:]:
                    self._run_stage(stage, on_evaluation, emit, on_resume,
                                    resumed=resumed and stage.index == first)
                self._require_run_config()
            # The cleanup and the completion sink must both succeed before
            # this single-use run can be reported as completed.
            emit("run_complete", **vars(self.progress))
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
                     **vars(self.progress))
            except BaseException as log_error:
                exc.add_note(f"failure logging also failed: {log_error!r}")
            raise


def run_training(
    *,
    config: Path,
    output: Path | None = None,
    validation_database: Path | None = None,
    device: str | None = None,
    ema_device: str | None = None,
) -> None:
    """Execute a new run using one resolved, run-fixed effective configuration."""
    from .checkpoint import CheckpointWriter, training_run_lock

    base = load_training_config(config, output=output,
                                validation_database=validation_database,
                                device=device, ema_device=ema_device)
    engine = TrainingEngine(base)
    writer = CheckpointWriter(base["train"]["output"], engine.run_id)
    with training_run_lock(writer.output):
        _run_with_logs(engine, writer, config=Path(config))


def resume_training(*, resume: Path) -> None:
    """Continue the original run from its last durably published resume.pt.

    Saved effective settings are authoritative: no fresh YAML, output,
    optimizer reset or device override is applied. The active lock spans the
    state read, disk reconciliation, logging, training and resource cleanup.
    """
    from .checkpoint import CheckpointWriter, training_run_lock, _TRAINING_OWNER
    from .resume import RESUME_FILENAME, load_resume_state

    path = Path(resume)
    if path.name != RESUME_FILENAME or path.is_symlink() or not path.is_file():
        raise ValueError("resume must name the original run's resume.pt")
    path = path.resolve()
    owner = path.parent / _TRAINING_OWNER
    if owner.is_symlink() or not owner.is_file():
        raise ValueError("resume requires the original training directory")
    with training_run_lock(path.parent):
        if path.is_symlink():
            raise ValueError("resume.pt must not be a symbolic link")
        saved = load_resume_state(path)
        writer = CheckpointWriter.from_resume(path.parent, saved)
        engine = TrainingEngine.from_resume_state(saved)
        del saved
        _run_with_logs(engine, writer, resume=path)


def _run_with_logs(engine, writer, *, config=None, resume=None):
    from .run_logging import RunLog

    with RunLog(writer.output, engine.run_id, console=sys.stdout,
                resume=resume is not None) as logs:
        try:
            stages = engine.stages
            common = {"run_id": engine.run_id, "output": str(writer.output),
                      "planned_updates": sum(s.updates for s in stages),
                      "planned_draws": sum(s.draws for s in stages)}
            if resume is None:
                logs({"event": "run_created", **common,
                      "config_path": str(config.resolve()),
                      "config": deepcopy(engine.base_config)})
            else:
                logs({"event": "resume_attempt_start", **common,
                      "resume_path": str(resume),
                      **engine._resume_state["progress"],
                      "last_update": writer.last_update,
                      "best_update": None if writer.best is None else writer.best.position["global_update"],
                      "torn_tail_bytes": logs.torn_tail_bytes})
            del stages
            logs.start_scalar_logs()
            writer.on_event = logs
            engine.run(on_evaluation=writer, on_event=logs, on_resume=writer.save_resume)
        except BaseException as exc:
            exc.add_note(f"last committed resume update={writer.last_resume_update}; "
                         f"output={writer.output}")
            try:
                logs.record_failure(engine, exc)
            except BaseException as log_error:
                exc.add_note(f"failure logging also failed: {log_error!r}")
            raise
