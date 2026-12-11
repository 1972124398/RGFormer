"""Complete training-state format, separate from deployment checkpoints.

A resume document belongs to a single run at a completed update boundary.
The native optimizer and RNG state are owned by the file, not by live
training objects. Publication is owned by the run checkpoint writer; this module defines
the complete state and its independent reader.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import math

import torch

from ._defaults import DEFAULT_CONFIG
from ._precision import require_outside_autocast
from .checkpoint import (ARCHITECTURE_VERSION, CheckpointError, _require, _integer,
                         _plain, _state, _validate_source, _validate_metrics)
from .config import MODULE_GROUPS, resolve_stages, validate_model
from .data import SnapshotMetadata, TrainingDrawCursor
from .device import normalize_device_name
from .evaluation import EvaluationProtocol, ranking_summary_key
from .optimization import snapshot_model_state, stage_learning_rate
from .training import TrainingProgress


RESUME_SCHEMA_VERSION = 2
RESUME_FILENAME = "resume.pt"

_FIELDS = {
    "schema_version", "architecture_version", "checkpoint_type", "run_id",
    "config", "progress", "device", "h0", "training_snapshot", "evaluation_snapshot",
    "evaluation_protocol", "selection", "raw", "optimizer",
    "optimizer_parameter_names", "ema", "model_rng", "train_draw",
}


def _fields(value, keys, name):
    _require(type(value) is dict and value.keys() == keys, f"{name}: invalid fields")


def optimizer_parameter_names(model, optimizer) -> list[list[str]]:
    """Native AdamW indices bind by group order; preserve the actual names too."""
    names = {id(param): name for name, param in model.named_parameters()}
    return [[names[id(param)] for param in group["params"]]
            for group in optimizer.param_groups]


def capture_resume_state(engine, writer) -> dict:
    """Capture one independent CPU document before or after formal evaluation.

    The caller owns the synchronous update/evaluation boundary. No intermediate
    gradient, live module, optimizer, loader, speculative RNG, or second GPU
    state bank is serialized. The writer records only actual committed files.
    This function does not publish a file or advance any training clocks.
    """
    require_outside_autocast()
    engine._require_update_boundary(completed=True)
    engine._require_run_config()
    _require(engine.run_id == writer.run_id, "resume writer belongs to a different run")
    _require(writer.output == Path(engine.base_config["train"]["output"]).resolve(),
             "resume writer output differs from the resolved run directory")
    _require(engine.model.training and all(p.grad is None for p in engine.model.parameters()),
             "resume requires restored raw training mode and cleared gradients")
    protocol = engine.formal_evaluation_protocol()
    selection = writer.capture_selection_state(protocol)
    optimizer = engine.capture_training_optimizer_state()
    random = engine.capture_training_random_state()
    ema = engine.capture_training_ema_state()
    document = {
        "schema_version": RESUME_SCHEMA_VERSION,
        "architecture_version": ARCHITECTURE_VERSION,
        "checkpoint_type": "resume",
        "run_id": engine.run_id,
        "config": deepcopy(engine.base_config),
        "progress": optimizer["progress"],
        "device": str(engine.device),
        "h0": engine.h0,
        "training_snapshot": asdict(engine.index.metadata),
        "evaluation_snapshot": asdict(engine.evaluation_index.metadata),
        "evaluation_protocol": asdict(protocol),
        "selection": selection,
        "raw": snapshot_model_state(engine.model),
        "optimizer": optimizer["optimizer"],
        "optimizer_parameter_names": optimizer_parameter_names(engine.model, engine.optimizer),
        "ema": ema["ema"],
        "model_rng": random["model_rng"],
        "train_draw": random["train_draw"],
    }
    validate_resume_state(document)
    return document


def _snapshot(value, name):
    _fields(value, set(SnapshotMetadata.__dataclass_fields__), name)
    _require(type(value["schema_version"]) is int and value["schema_version"] == 1,
             f"{name}: unsupported database schema")
    _require(type(value["database_id"]) is str and bool(value["database_id"]),
             f"{name}: invalid database identity")
    _integer(value["sample_count"], f"{name}.sample_count", 1, (1 << 63) - 1)
    median = value["thickness_median_normalized"]
    _require(type(median) in (int, float) and math.isfinite(median) and median > 0,
             f"{name}: invalid thickness median")
    return SnapshotMetadata(**value)


def _progress(value, stages):
    _fields(value, set(TrainingProgress.__dataclass_fields__), "progress")
    for key, n in value.items():
        _integer(n, f"progress.{key}")
    p = TrainingProgress(**value)
    _require(0 <= p.stage_index < len(stages), "progress stage is outside saved plan")
    stage = stages[p.stage_index]
    _require(1 <= p.stage_update <= stage.updates, "resume requires a completed stage update")
    try:
        p.require_update_boundary(stage, preceding_stages=stages[:p.stage_index])
    except RuntimeError as exc:
        raise CheckpointError(str(exc)) from exc
    return p, stage


def _evaluation_position(stages, update):
    """Position of a scheduled evaluation, derived from the saved stage plan."""
    offset = 0
    for stage in stages:
        if offset < update <= offset + stage.updates:
            local = update - offset
            _require(stage.evaluation_due(local),
                     "selection position is not a formal evaluation boundary")
            return {"stage": stage.name, "stage_index": stage.index,
                    "stage_update": local, "global_update": update}
        offset += stage.updates
    raise CheckpointError("selection position is outside the stage plan")


def _selection(value, protocol, p, stage, stages):
    _fields(value, {"last_update", "best"}, "selection")
    last = _integer(value["last_update"], "selection.last_update", 0, p.global_update)
    # Every preceding stage ended with evaluation. Within this stage the
    # saved update may be before or after its own evaluation transaction.
    offset = p.global_update - p.stage_update
    interval = stage.config["train"]["eval_every_updates"]
    previous = offset + (((p.stage_update - 1) // interval) * interval if interval else 0)
    current_boundary = stage.evaluation_due(p.stage_update)
    _require(last == previous or (current_boundary and last == p.global_update),
             "selection.last_update disagrees with the formal evaluation schedule")
    best = value["best"]
    if best is None:
        return
    _fields(best, {"stage", "stage_index", "stage_update", "global_update",
                   "evaluation_metrics"}, "selection.best")
    update = _integer(best["global_update"], "selection.best.global_update", 1, p.global_update)
    _integer(best["stage_index"], "selection.best.stage_index")
    _integer(best["stage_update"], "selection.best.stage_update", 1)
    position = _evaluation_position(stages, update)
    _require(all(best[k] == v for k, v in position.items()), "invalid committed best position")
    # Best is published before last. Only a best at this very update can
    # legitimately be ahead of the last committed evaluation.
    _require(update <= last or (current_boundary and update == p.global_update),
             "committed best is ahead of the saved evaluation history")
    rules = protocol.config["rules"]
    metrics = best["evaluation_metrics"]
    _validate_metrics(metrics, protocol.source, rules, "best",
                      ranking_protocol=protocol.config["ranking_protocol"])
    _require(ranking_summary_key(metrics, rules) is not None,
             "committed best has no eligible ranking key")


def _cpu_tensor(tensor, name):
    _require(type(tensor) is torch.Tensor and tensor.device.type == "cpu"
             and tensor.layout == torch.strided and not tensor.requires_grad
             and tensor.grad_fn is None, f"{name}: expected detached CPU tensor")


def _optimizer(state, names, raw, stage, completed):
    _fields(state, {"state", "param_groups"}, "optimizer")
    groups = state["param_groups"]
    _require(type(groups) is list and len(groups) == len(MODULE_GROUPS)
             and type(names) is list and len(names) == len(groups),
             "invalid AdamW group structure")
    train = stage.config["train"]
    config = train["optimizer"]
    rate = stage_learning_rate(stage.updates, completed, train)
    parameters = {}
    used = set()
    for group, group_names, expected_name in zip(groups, names, MODULE_GROUPS, strict=True):
        _require(type(group) is dict and group.get("name") == expected_name,
                 "invalid AdamW group order")
        _plain(group, f"optimizer.{expected_name}")
        _require(group.get("betas") in (config["betas"], tuple(config["betas"]))
                 and group.get("weight_decay") == config["weight_decay"]
                 and group.get("lr") == rate * train["module_lr_multipliers"].get(expected_name, 1.0),
                 "AdamW group policy disagrees with completed stage update")
        ids = group.get("params")
        _require(type(ids) is list and type(group_names) is list and len(ids) == len(group_names),
                 "AdamW parameter name mapping differs from group")
        for param_id, name in zip(ids, group_names, strict=True):
            _integer(param_id, "AdamW parameter index")
            _require(param_id not in parameters and type(name) is str and name in raw
                     and name not in used and raw[name].dtype == torch.float32,
                     "invalid or duplicate AdamW parameter identity")
            parameters[param_id] = name
            used.add(name)
    moments = state["state"]
    _require(bool(parameters) and type(moments) is dict, "invalid native AdamW state")
    for param_id, fields in moments.items():
        _require(type(param_id) is int and param_id in parameters, "unknown AdamW state index")
        _fields(fields, {"step", "exp_avg", "exp_avg_sq"}, "AdamW moment state")
        for key, tensor in fields.items():
            _cpu_tensor(tensor, f"AdamW.{key}")
            if key == "step":
                _require(tensor.ndim == 0 and tensor.is_floating_point(),
                         "AdamW step must be a floating scalar")
            else:
                param = raw[parameters[param_id]]
                _require(tensor.shape == param.shape and tensor.dtype == param.dtype,
                         "AdamW moment differs from its named parameter")


def _byte_rng(value, name):
    _cpu_tensor(value, name)
    _require(value.dtype == torch.uint8 and value.ndim == 1 and value.numel() > 0,
             f"{name}: expected nonempty byte vector")


def _rng(value, devices):
    _fields(value, {"python", "numpy", "torch_cpu", "torch_cuda"}, "model_rng")
    # Native RNG algorithms own detailed state compatibility. Do not set
    # process-global RNG while validating a file or taking a snapshot.
    _plain(value["python"], "model_rng.python")
    _plain(value["numpy"], "model_rng.numpy")
    _require(type(value["python"]) is tuple and type(value["numpy"]) is tuple,
             "model_rng: invalid Python or NumPy state")
    _byte_rng(value["torch_cpu"], "model_rng.torch_cpu")
    cuda = value["torch_cuda"]
    cuda_indices = [torch.device(device).index for device in devices if device != "cpu"]
    if cuda is None:
        _require(not cuda_indices, "CUDA training or EMA requires saved CUDA RNG state")
    else:
        _require(type(cuda) is list and bool(cuda)
                 and all(index < len(cuda) for index in cuda_indices),
                 "invalid CUDA RNG state list for saved devices")
        for tensor in cuda:
            _byte_rng(tensor, "model_rng.torch_cuda")


def _device(value, name):
    _require(type(value) is str, f"{name}: invalid device")
    try:
        device = torch.device(value)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise CheckpointError(f"{name}: invalid device") from exc
    _require(value == "cpu" or (device.type == "cuda" and device.index is not None
                               and device.index >= 0 and str(device) == value),
             f"{name}: expected resolved CPU or CUDA device")
    return value


def validate_resume_state(document) -> None:
    """Check independent format and cross-field consistency, without live restore.

    No model, optimizer, database, CUDA context, or global RNG is constructed
    or changed. Native restoration must additionally verify model/parameter
    identity, snapshot contents and compatible device/RNG implementations.
    """
    _fields(document, _FIELDS, "resume")
    _require(document["checkpoint_type"] == "resume", "expected resume training state")
    _require(type(document["schema_version"]) is int
             and document["schema_version"] == RESUME_SCHEMA_VERSION,
             "unsupported resume schema version")
    _require(type(document["architecture_version"]) is int
             and document["architecture_version"] == ARCHITECTURE_VERSION,
             "unsupported resume model architecture")
    _require(type(document["run_id"]) is str and bool(document["run_id"].strip()),
             "resume run_id required")
    base = document["config"]
    _fields(base, DEFAULT_CONFIG.keys(), "config")
    validate_model(base["model"])
    stages = resolve_stages(base)
    p, stage = _progress(document["progress"], stages)
    device = _device(document["device"], "device")
    _require(device == normalize_device_name(base["train"]["device"]),
             "saved model device differs from resolved run configuration")

    training = _snapshot(document["training_snapshot"], "training_snapshot")
    evaluation = _snapshot(document["evaluation_snapshot"], "evaluation_snapshot")
    _require(type(document["h0"]) is float and document["h0"] == training.thickness_scale(),
             "saved h0 differs from training snapshot")
    independent = base["data"]["validation_database"] is not None
    _require((training.database_id != evaluation.database_id) if independent else training == evaluation,
             "evaluation snapshot does not match the configured source role")
    frozen = document["evaluation_protocol"]
    _fields(frozen, {"source", "inference", "config", "weights_kind"}, "evaluation_protocol")
    source = frozen["source"]
    _validate_source(source, base["evaluation"])
    _require(source.get("source_kind") == ("independent_validation" if independent else "training_internal")
             and source["database_id"] == evaluation.database_id
             and source["sample_count"] == evaluation.sample_count,
             "formal fixed source differs from saved evaluation snapshot")
    enabled = base["train"]["ema"]["enabled"]
    protocol = EvaluationProtocol.from_run(source, base, has_ema=enabled)
    _require(frozen == asdict(protocol), "saved formal evaluation protocol differs from effective config")
    _selection(document["selection"], protocol, p, stage, stages)

    raw = document["raw"]
    _state(raw, "raw")
    _optimizer(document["optimizer"], document["optimizer_parameter_names"], raw, stage, p.stage_update)
    ema = document["ema"]
    if enabled:
        _fields(ema, {"policy", "last_update", "shadow"}, "ema")
        config = base["train"]["ema"]
        expected = {"device": normalize_device_name(config["device"]),
                    "decay": float(config["decay"]), "warmup_steps": config["warmup_steps"],
                    "update_every": config["update_every"]}
        _require(ema["policy"] == expected and type(ema["last_update"]) is int
                 and ema["last_update"] == p.global_update,
                 "saved EMA policy or position differs from completed update")
        _device(expected["device"], "ema.policy.device")
        _state(ema["shadow"], "ema.shadow", reference=raw)
    else:
        _require(ema is None, "disabled EMA must not have saved training state")

    draw = document["train_draw"]
    _require(type(draw) is dict, "invalid consumed draw state")
    cursor = TrainingDrawCursor.from_state(draw)
    train = stage.config["train"]
    _require(draw.keys() == cursor.position().keys() | {"generator_state"}
             and cursor.stage_index == stage.index
             and cursor.sample_count == training.sample_count
             and cursor.seed == train["seed"] and cursor.batch_size == train["batch_size"]
             and cursor.consumed_batches == p.stage_micro_batches,
             "saved consumed draw cursor differs from completed update")
    _rng(document["model_rng"], [device, ema["policy"]["device"]] if enabled else [device])


def load_resume_state(path: str | Path) -> dict:
    """Read a complete state without constructing a model or starting a run."""
    path = Path(path).resolve()
    try:
        document = torch.load(path, map_location="cpu", weights_only=True)
    except OSError:
        raise
    except Exception as exc:
        raise CheckpointError(f"{path}: cannot read weights-only resume state: {exc}") from exc
    validate_resume_state(document)
    return document
