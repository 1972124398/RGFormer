"""Deployment checkpoints and the single-run training publication owner.

DESIGN §8.5: CPU-only file contents, one atomic replacement per target,
strict reconstruction from saved config, and type-based weight selection.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
from time import perf_counter

import torch

from ._publication import directory_claim, staged_file
from .config import (ConfigError, validate_checkpoint_configs, BEST_RANKING_PROTOCOL)
from .data import EVALUATION_SOURCE_KINDS
from .evaluation import (EvaluationAborted, EvaluationCancelled, evaluate_training_update,
                         execution_identity, is_better, fixed_report_context,
                          fixed_result_fields, BestIncumbent, EvaluationProtocol,
                          ranking_summary_key)
from .model import RGFormer
from .metrics import (KNOWN_SURFACE_PROTOCOLS, SURFACE_PROTOCOL, SURFACE_BANDS, MATERIAL_PROTOCOL,
                      PLATE_MATCH_PROTOCOL, PLATE_MATCH_MEAN_ERRORS, DUPLICATE_PROTOCOL,
                      REFERENCE_COVERAGE_PROTOCOL, REFERENCE_SIZE_GROUPS,
                      surface_tolerance_ratios)
from .device import execution_device


class CheckpointError(ValueError):
    """Invalid or incompatible RGFormer model file or publication request."""


_LOGGER = logging.getLogger(__name__)

SCHEMA_VERSION = 5
ARCHITECTURE_VERSION = 9
_COMMON = frozenset({
    "schema_version", "architecture_version", "checkpoint_type", "run_id", "inference_config",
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
    required = {"database_id", "sample_count", "actual_count", "sample_indices", "sample_ids"}
    _require(type(source) is dict and set(source) in (required, required | {"source_kind"}),
             "invalid evaluation_source fields")
    # Older schema-5 files had no role label. Do not invent one when loading.
    if "source_kind" in source:
        _require(type(source["source_kind"]) is str
                 and source["source_kind"] in EVALUATION_SOURCE_KINDS[:2],
                 "invalid formal evaluation_source.source_kind")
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


def _validate_metrics(metrics, source, rules, kind, *, ranking_protocol=None):
    required = {"mean_c", "mean_q", "mean_f", "eos_rate", "nonempty_completion_rate",
                "mean_distance", "mean_normalized_distance", "valid_distance_count", "sample_count"}
    if rules["volume_iou"]:
        required.add("mean_volume_iou")
    _require(type(metrics) is dict and required <= metrics.keys(),
             "evaluation_metrics is incomplete")
    _require(rules["volume_iou"] == ("mean_volume_iou" in metrics),
             "evaluation_metrics volume IoU disagrees with saved rules")
    # Known metrics are checked by their semantic constraints below. Only
    # extension fields need a generic plain-metadata walk (schema 5 allows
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
    # Historical optional/disabled material scores (including old best
    # files) remain readable metadata. Current publication uses ranking_key
    # to require enabled, tagged material scoring; loading never promotes
    # a historical summary to a current best candidate.
    if "material_protocol" in metrics:
        _require(rules["volume_iou"] and metrics["material_protocol"] == MATERIAL_PROTOCOL,
                 "unknown or disabled material evaluation protocol")
    # Historical schema-5 weights retain their actual untagged or known
    # tagged evaluation identity. Loading metadata never upgrades scores.
    # Every tagged summary must carry complete, consistent bands.
    tagged = "surface_protocol" in metrics or "surface_by_tolerance" in metrics
    if tagged:
        _require(metrics.get("surface_protocol") in KNOWN_SURFACE_PROTOCOLS,
                 "unknown surface evaluation protocol")
        bands = metrics.get("surface_by_tolerance")
        _require(type(bands) is list and len(bands) == len(SURFACE_BANDS),
                 "evaluation_metrics.surface_by_tolerance is incomplete")
        for ratio, band in zip(surface_tolerance_ratios(rules), bands, strict=True):
            _require(type(band) is dict
                     and set(band) == {"ratio", "mean_c", "mean_q", "mean_f"}
                     and band["ratio"] == ratio,
                     "invalid evaluation_metrics surface band")
            for key in ("mean_c", "mean_q", "mean_f"):
                _number(band[key], f"evaluation_metrics.surface_by_tolerance.{key}", upper=1.0)
        _require(all(bands[1][key] == metrics[key]
                     for key in ("mean_c", "mean_q", "mean_f")),
                 "evaluation_metrics main surface band disagrees with summary")
    if "plate_match_protocol" in metrics or "plate_match" in metrics:
        _require(metrics.get("plate_match_protocol") == PLATE_MATCH_PROTOCOL,
                 "unknown plate matching evaluation protocol")
        match = metrics.get("plate_match")
        _require(type(match) is dict, "missing plate match summary")
        nv = _integer(match.get("valid_object_count"), "plate_match.valid_object_count", 0, k)
        npair = _integer(match.get("paired_object_count"), "plate_match.paired_object_count", 0, nv)
        total = _integer(match.get("total_matched_count"), "plate_match.total_matched_count", npair)
        _require(bool(total) == bool(npair), "plate match pair count disagrees with paired objects")
        for name in ("total_unmatched_prediction_count", "total_unmatched_reference_count"):
            _integer(match.get(name), f"plate_match.{name}", 0)
        for keys, count, upper in (
                (("mean_precision", "mean_recall", "mean_f1"), nv, 1.0),
                (PLATE_MATCH_MEAN_ERRORS, npair, None)):
            for key in keys:
                _require(key in match, f"plate_match.{key} is missing")
                if count:
                    _number(match[key], f"plate_match.{key}", upper=upper)
                else:
                    _require(match[key] is None, f"plate_match.{key}: expected null")
    duplicate_fields = {"duplicate_protocol", "valid_duplicate_object_count",
                        "total_duplicate_extra_count", "mean_duplicate_rate"}
    if duplicate_fields & metrics.keys():
        _require(duplicate_fields <= metrics.keys()
                 and metrics["duplicate_protocol"] == DUPLICATE_PROTOCOL,
                 "unknown or incomplete duplicate evaluation protocol")
        nv = _integer(metrics["valid_duplicate_object_count"],
                      "valid_duplicate_object_count", 0, k)
        total = _integer(metrics["total_duplicate_extra_count"],
                         "total_duplicate_extra_count", 0)
        if nv:
            rate = metrics["mean_duplicate_rate"]
            _number(rate, "mean_duplicate_rate", upper=1.0)
            _require(bool(total) == bool(rate), "duplicate total and rate disagree")
        else:
            _require(total == 0 and metrics["mean_duplicate_rate"] is None,
                     "no valid duplicate objects: expected zero total and null rate")
        if "valid_plate_count" in metrics:
            _require(nv == metrics["valid_plate_count"],
                     "duplicate object count disagrees with valid plate count")
    local_fields = {"reference_coverage_protocol", "mean_reference_equal_coverage",
                    "valid_reference_coverage_object_count", "reference_size_groups"}
    if local_fields & metrics.keys():
        _require(local_fields <= metrics.keys()
                 and metrics["reference_coverage_protocol"] == REFERENCE_COVERAGE_PROTOCOL,
                 "unknown or incomplete reference coverage evaluation protocol")
        nv = _integer(metrics["valid_reference_coverage_object_count"],
                      "valid_reference_coverage_object_count", 0, k)
        _number(metrics["mean_reference_equal_coverage"],
                "mean_reference_equal_coverage", upper=1.0)
        if not nv:
            _require(metrics["mean_reference_equal_coverage"] == 0.0,
                     "no valid reference coverage objects: expected zero main quality")
        if "valid_plate_count" in metrics:
            _require(nv == metrics["valid_plate_count"],
                     "reference coverage object count disagrees with valid plate count")
        groups = metrics["reference_size_groups"]
        _require(type(groups) is dict and set(groups) == set(REFERENCE_SIZE_GROUPS),
                 "invalid reference size groups")
        for name in REFERENCE_SIZE_GROUPS:
            group = groups[name]
            _require(type(group) is dict and set(group) == {
                "valid_object_count", "total_plate_count", "mean_coverage"},
                f"invalid reference size group {name}")
            count = _integer(group["valid_object_count"],
                             f"reference_size_groups.{name}.valid_object_count", 0, nv)
            total = _integer(group["total_plate_count"],
                             f"reference_size_groups.{name}.total_plate_count", count)
            if count:
                _number(group["mean_coverage"],
                        f"reference_size_groups.{name}.mean_coverage", upper=1.0)
            else:
                _require(total == 0 and group["mean_coverage"] is None,
                         f"empty reference size group {name}: expected zero count and null mean")
        _require(groups["small"]["valid_object_count"] == nv
                 and groups["small"]["total_plate_count"] >= groups["large"]["total_plate_count"],
                 "reference size group totals disagree with median partition")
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
    # The new protocol is identified in both the saved settings and summary.
    # Historical schema-5 records have neither field and stay historical.
    rank_fields = {"ranking_protocol", "ranking_components"}
    if ranking_protocol is None:
        _require(not rank_fields & metrics.keys(),
                 "ranking evidence is missing its saved protocol settings")
        return
    _require(ranking_protocol == BEST_RANKING_PROTOCOL
             and rank_fields <= metrics.keys()
             and metrics["ranking_protocol"] == ranking_protocol,
             "unknown or inconsistent best ranking protocol")
    _require(metrics.get("surface_protocol") == SURFACE_PROTOCOL
             and metrics.get("plate_match_protocol") == PLATE_MATCH_PROTOCOL
             and metrics.get("duplicate_protocol") == DUPLICATE_PROTOCOL
             and metrics.get("reference_coverage_protocol") == REFERENCE_COVERAGE_PROTOCOL,
             "current best ranking requires current geometry protocols")
    completed = _integer(metrics.get("nonempty_completion_count"),
                         "nonempty_completion_count", 0, k)
    eos = _integer(metrics.get("eos_count"), "eos_count", completed, k)
    _require(metrics["nonempty_completion_rate"] == completed / k
             and metrics["eos_rate"] == eos / k
             and type(metrics.get("failure_count")) is int
             and metrics["failure_count"] == k - completed,
             "current best ranking completion counts disagree with fixed denominator")
    _require(metrics["valid_duplicate_object_count"] >= completed
             and metrics["valid_reference_coverage_object_count"] >= completed,
             "current best ranking lacks completed object evidence")
    components = metrics["ranking_components"]
    if not rules["volume_iou"]:
        _require(components is None and kind != "best",
                 "material-disabled evaluation is auxiliary and cannot publish best")
        return
    _require(metrics.get("material_protocol") == MATERIAL_PROTOCOL,
             "current best ranking requires current material protocol")
    _require(type(components) is dict and set(components) == {
        "surface_sum", "material_sum", "local_numerator", "local_denominator"},
        "invalid ranking_components")
    limit = (10 ** rules["ranking_decimals"]) * completed
    for name in ("surface_sum", "material_sum"):
        _integer(components[name], f"ranking_components.{name}", 0, limit)
    numerator = _integer(components["local_numerator"], "ranking_components.local_numerator")
    denominator = _integer(components["local_denominator"],
                           "ranking_components.local_denominator", 1)
    _require(numerator <= limit * denominator and math.gcd(numerator, denominator) == 1,
             "local ranking sum must be a reduced, bounded fraction")
    if not completed:
        _require(metrics["total_duplicate_extra_count"] == 0,
                 "no completed geometry can have extra duplicate boards")


def validate_checkpoint(document):
    """Validate schema and all stored state mappings, without constructing a model."""
    _require(type(document) is dict, "checkpoint must be a plain mapping")
    _require(document.get("checkpoint_type") != "resume",
             "resume is a training state, not a deployment checkpoint; use train.py --resume")
    schema, architecture = document.get("schema_version"), document.get("architecture_version")
    _require(type(schema) is int and schema == SCHEMA_VERSION,
             f"unsupported deployment schema_version={schema!r}; expected {SCHEMA_VERSION}")
    _require(type(architecture) is int and architecture == ARCHITECTURE_VERSION,
             f"unsupported deployment architecture_version={architecture!r}; "
             f"expected {ARCHITECTURE_VERSION}; load with the matching software or retrain")
    kind = document.get("checkpoint_type")
    _require(type(kind) is str and kind in _STATE_FIELDS, "invalid checkpoint_type")
    _require(set(document) == _COMMON | _STATE_FIELDS[kind],
             "checkpoint fields do not match schema_version=5 and checkpoint_type")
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
    _validate_metrics(document["evaluation_metrics"], document["evaluation_source"], rules, kind,
                      ranking_protocol=document["evaluation_config"].get("ranking_protocol"))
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


def _read_deployment_checkpoint(path: Path) -> dict:
    """One CPU weights-only reader for independent deployment and run recovery.

    Reading a compatible deployment file does not make its historical
    evaluation a current candidate, or make the file a training snapshot.
    """
    try:
        document = torch.load(path, map_location="cpu", weights_only=True)
    except OSError:
        raise
    except Exception as exc:
        raise CheckpointError(f"{path}: cannot read a weights-only checkpoint: {exc}") from exc
    try:
        validate_checkpoint(document)
    except (CheckpointError, ConfigError) as exc:
        raise CheckpointError(f"{path}: {exc}") from exc
    return document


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

    def provenance(self) -> dict:
        """Compact saved identity plus the weight bank actually loaded.

        In particular, last's saved metrics belong to checkpoint_weights_kind,
        not necessarily to weights_kind. Keep historical absent labels null
        in reports without editing the original checkpoint metadata.
        """
        meta = self.metadata
        source = meta["evaluation_source"]
        return {
            "checkpoint": str(self.checkpoint),
            "checkpoint_schema_version": meta["schema_version"],
            "checkpoint_architecture_version": meta["architecture_version"],
            "checkpoint_type": meta["checkpoint_type"],
            "run_id": meta["run_id"],
            "stage": meta["stage"], "stage_index": meta["stage_index"],
            "global_update": meta["global_update"], "stage_update": meta["stage_update"],
            "weights_kind": self.weights_kind,
            "checkpoint_weights_kind": meta["weights_kind"],
            "checkpoint_evaluation_database_id": source["database_id"],
            "checkpoint_evaluation_source_kind": source.get("source_kind"),
            "checkpoint_ranking_protocol": self.evaluation_config.get("ranking_protocol"),
            "checkpoint_evaluation_protocol": self.evaluation_config.get("fixed_protocol"),
            "checkpoint_eos_threshold": self.inference_config["infer"]["eos_threshold"],
            "checkpoint_evaluation_timeout_seconds":
                self.evaluation_config["rules"]["sample_timeout_seconds"],
        }


def load_checkpoint_model(path: str | Path, *, weights: str | None = None,
                          device: str | torch.device = "cuda:0") -> LoadedModel:
    """Common deployment/evaluation loader. CPU is explicit diagnostic only.

    Select by serialized type, not path. Release the unselected state and
    outer container before CPU construction, then the selected state before
    moving the reconstructed model. Never invoke h0 training initialization.
    """
    path = Path(path).resolve()
    document = _read_deployment_checkpoint(path)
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
        model = RGFormer(inference["model"]).to(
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


_TRAINING_OWNER = ".rgformer-training-owner.json"


def _claim_training_directory(output: str | Path, run_id: str) -> Path:
    """Claim a genuinely empty new run; the owner persists after success."""
    with directory_claim(output, _TRAINING_OWNER, operation="training",
                         logger=_LOGGER, run_id=run_id) as output:
        if any(entry.name != _TRAINING_OWNER for entry in output.iterdir()):
            raise FileExistsError(f"training output directory is not empty: {output}")
    return output


@contextmanager
def training_run_lock(output):
    """Exclude simultaneous formal training attempts, including after a crash.

    The permanent owner JSON identifies the run; this separate OS lock is
    released on process exit. Never delete a lock file to acquire a new lock.
    The formal entry holds it from before restore through log/loader cleanup.
    """
    import os

    path = Path(output) / ".rgformer-training-active.lock"
    if path.is_symlink():
        raise CheckpointError(f"unexpected symbolic link for training lock: {path}")
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"training directory is active or cannot be locked: {path}") from exc
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(f"training directory is active or cannot be locked: {path}") from exc
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _require_training_owner(output, run_id):
    path = Path(output) / _TRAINING_OWNER
    _require(not path.is_symlink() and path.is_file(),
             f"resume requires the original training owner: {path}")
    try:
        owner = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"cannot read training owner: {path}") from exc
    _require(owner == {"run_id": run_id}, "resume does not belong to the training directory")


def _read_committed_checkpoint(path, kind, saved, protocol, stages):
    """Read exactly one owned deployment file; no model or second GPU bank."""
    from .resume import _evaluation_position

    if path.is_symlink():
        raise CheckpointError(f"unexpected symbolic link for checkpoint: {path}")
    if not path.exists():
        return None
    # Same format/config/metadata boundary as deployment; below, recovery
    # additionally checks ownership, run position, protocol and raw/EMA state.
    try:
        document = _read_deployment_checkpoint(path)
    except OSError as exc:
        raise CheckpointError(f"cannot read committed {kind} checkpoint: {path}") from exc
    _require(document["checkpoint_type"] == kind and document["run_id"] == saved["run_id"],
             f"{path}: checkpoint type or run identity differs")
    _require(document["inference_config"] == protocol.inference
             and document["evaluation_config"] == protocol.config
             and document["evaluation_source"] == protocol.source
             and document["weights_kind"] == protocol.weights_kind,
             f"{path}: checkpoint evaluation protocol differs from resume")
    update = document["global_update"]
    boundary = saved["progress"]["global_update"]
    _require(update <= boundary, f"{path}: checkpoint is ahead of resume update {boundary}")
    position = _evaluation_position(stages, update)
    _require(all(document[key] == value for key, value in position.items()),
             f"{path}: checkpoint stage position differs from the run plan")
    expected = {"raw": saved["raw"], "ema": None if saved["ema"] is None else saved["ema"]["shadow"]}
    states = ("raw", "ema") if kind == "last" else ("weights",)
    for key in states:
        reference = expected[protocol.weights_kind if key == "weights" else key]
        actual = document[key]
        _require((actual is None) == (reference is None), f"{path}: unexpected weight bank")
        if reference is not None:
            _same_structure(reference, actual, f"{path}:{key}")
            if update == boundary:
                _require(all(torch.equal(reference[name], tensor) for name, tensor in actual.items()),
                         f"{path}: weights at the resume update differ from the saved state")
    return {**position, "evaluation_metrics": document["evaluation_metrics"]}


def _require_committed_selection_pair(last, best, rules):
    """Check the actual evaluation history, not just the maximum rank.

    At equal positions both files must describe the same completed report.
    A later best must strictly improve any earlier eligible last; a later
    last may tie the existing best without replacing it.
    """
    if last is None:
        return
    last_key = ranking_summary_key(last["evaluation_metrics"], rules)
    if best is None:
        _require(last_key is None,
                 "committed last has an eligible result not represented by best")
        return
    if best["global_update"] == last["global_update"]:
        _require(best["evaluation_metrics"] == last["evaluation_metrics"],
                 "same-update committed best and last evaluation summaries differ")
        return
    if last_key is not None:
        best_key = ranking_summary_key(best["evaluation_metrics"], rules)
        if best["global_update"] > last["global_update"]:
            _require(best_key > last_key,
                     "later committed best did not strictly improve the earlier last")
        else:
            _require(best_key >= last_key,
                     "committed last has an eligible result not represented by best")


class CheckpointWriter:
    """Single-run owner of deployment and complete training-state files.

    Claim a new run directory or explicitly reopen a validated original
    run under the formal entry's active lock. No cross-run state is adopted.
    The committed incumbent retains
    exact summary evidence and its publication position for training snapshots.
    Only a complete report returned after successful raw/RNG restoration can
    publish. Save best first when improved, then last at each formal boundary.
    Independent resume saves use the same closed, staged-file mechanism.
    Optional event sink receives completed evaluations and successful publications.
    """
    def __init__(self, output, run_id, *, on_event=None, cancelled=None):
        _require(type(run_id) is str and bool(run_id.strip()), "run_id required")
        if on_event is not None and not callable(on_event):
            raise TypeError("on_event must be callable")
        if cancelled is not None and not callable(cancelled):
            raise TypeError("cancelled must be callable or None")
        self._setup(_claim_training_directory(output, run_id), run_id,
                    on_event=on_event, cancelled=cancelled)

    def _setup(self, output, run_id, *, on_event, cancelled):
        self.output = output
        self.run_id = run_id
        self.on_event = on_event
        self.cancelled = cancelled
        self.best = None
        self.last_update = 0
        self.last_resume_update = 0
        self.last_resume_reason = None
        self._owned = set()
        self._restored = False

    @classmethod
    def from_resume(cls, output, saved, *, on_event=None, cancelled=None):
        """Reopen the original run from its validated, loaded resume document.

        The formal entry holds training_run_lock across the read and run.
        Disk commits, not event logs, determine which evaluation was finished.
        Only the same-update commit prefix can advance the saved selection.
        """
        from .config import resolve_stages
        from .resume import _progress, _selection, RESUME_FILENAME

        if on_event is not None and not callable(on_event):
            raise TypeError("on_event must be callable")
        if cancelled is not None and not callable(cancelled):
            raise TypeError("cancelled must be callable or None")
        output = Path(output).resolve()
        _require(output == Path(saved["config"]["train"]["output"]).resolve(),
                 "resume must continue in the original run directory")
        _require_training_owner(output, saved["run_id"])
        path = output / RESUME_FILENAME
        _require(path.is_file() and not path.is_symlink(), "missing original resume.pt")
        stages = resolve_stages(saved["config"])
        p, stage = _progress(saved["progress"], stages)
        protocol = EvaluationProtocol(**saved["evaluation_protocol"])
        last = _read_committed_checkpoint(output / "last.pt", "last", saved, protocol, stages)
        best = _read_committed_checkpoint(output / "best.pt", "best", saved, protocol, stages)
        last_update = 0 if last is None else last["global_update"]
        selection = {"last_update": last_update, "best": best}
        _selection(selection, protocol, p, stage, stages)
        old = saved["selection"]
        _require(last_update >= old["last_update"],
                 "committed last is missing or older than the saved selection")
        rules = protocol.config["rules"]
        old_best = old["best"]
        if old["last_update"] == p.global_update:
            # The synchronized resume already contains the final selection
            # for U. There is no remaining evaluation commit at this U.
            _require(best == old_best,
                     "committed best differs from the synchronized resume selection")
        if old_best is not None:
            _require(best is not None, "committed best is missing")
            if best != old_best:
                _require(best["global_update"] == p.global_update
                         and best["global_update"] > old_best["global_update"]
                         and ranking_summary_key(best["evaluation_metrics"], rules)
                         > ranking_summary_key(old_best["evaluation_metrics"], rules),
                         "committed best is inconsistent with the saved incumbent")
        elif best is not None:
            _require(best["global_update"] == p.global_update,
                     "unexpected earlier best absent from the saved selection")
        # If only best advanced, the still-visible old last must also be
        # consistent with the selection recorded before that evaluation.
        # A new, higher score must not conceal a missing/incorrect incumbent
        # for an earlier completed evaluation.
        if last_update == old["last_update"] and best != old_best:
            _require_committed_selection_pair(last, old_best, rules)
        _require_committed_selection_pair(last, best, rules)

        writer = cls.__new__(cls)
        writer._setup(output, saved["run_id"], on_event=on_event, cancelled=cancelled)
        writer._restored = True
        writer._owned.add("resume")
        writer.last_resume_update = p.global_update
        writer.last_update = last_update
        if last is not None:
            writer._owned.add("last")
        if best is not None:
            writer._owned.add("best")
            writer.best = BestIncumbent.from_protocol(
                protocol, {k: v for k, v in best.items() if k != "evaluation_metrics"},
                best["evaluation_metrics"])
        due = stage.evaluation_due(p.stage_update)
        writer.last_resume_reason = (
            "after_evaluation" if old["last_update"] == p.global_update else
            "before_evaluation" if due else "periodic")
        return writer

    def capture_selection_state(self, protocol):
        """Only committed publication metadata, not attempted evaluation events.

        The shared run protocol is stored once by the resume owner. The
        incumbent retains its exact integer/rational ranking evidence and
        originating update; no weight bank or object rows are copied here.
        """
        best = self.best
        if best is not None:
            _require(best.source == protocol.source
                     and best.rules == protocol.config["rules"]
                     and best.execution == execution_identity(protocol.inference, protocol.config)
                     and best.eos_threshold == protocol.eos_threshold
                     and best.weights_kind == protocol.weights_kind,
                     "committed best differs from the run evaluation protocol")
        return {"last_update": self.last_update,
                "best": None if best is None else {
                    **deepcopy(best.position), "evaluation_metrics": deepcopy(best.metrics)}}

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
              best_report=None, validated=False, recovered_from_best=False):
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
                   weights_kind=payload["weights_kind"],
                   **({"recovered_from_best": True} if recovered_from_best else {}))

    def save_resume(self, engine, record, *, reason):
        """Publish a completed update, independently of deployment snapshots.

        A scheduled evaluation has one pre-evaluation commit and, only
        after last has committed, a same-update selection synchronization.
        Other saves never move the evaluation clock. No emergency snapshot
        is taken from an unwound or incomplete training window.
        """
        from .resume import RESUME_FILENAME, capture_resume_state

        _require(reason in ("periodic", "before_evaluation", "after_evaluation"),
                 "invalid resume save reason")
        p, stage = engine.progress, engine.stage
        _require(engine.run_id == self.run_id and stage is not None
                 and record.stage == stage.name
                 and record.stage_index == p.stage_index
                 and record.stage_update == p.stage_update
                 and record.global_update == p.global_update,
                 "resume save record does not match the completed training update")
        update = p.global_update
        evaluation_due = stage.evaluation_due(p.stage_update)
        if reason == "after_evaluation":
            _require(evaluation_due and update == self.last_resume_update
                     and self.last_resume_reason == "before_evaluation"
                     and self.last_update == update,
                     "resume selection synchronization requires a committed evaluation")
        else:
            _require(update > self.last_resume_update and self.last_update < update,
                     "duplicate or stale resume save position")
            if reason == "before_evaluation":
                _require(evaluation_due, "resume save is not at a formal evaluation boundary")
            else:
                _require(stage.periodic_save_due(p.stage_update),
                         "resume save is not at an independent periodic boundary")

        path = self.output / RESUME_FILENAME
        owned = "resume" in self._owned

        def check_cancel():
            if self.cancelled is not None and self.cancelled():
                raise KeyboardInterrupt("resume publication cancelled before commit")

        try:
            check_cancel()
            if not owned and (path.exists() or path.is_symlink()):
                raise FileExistsError(f"unexpected checkpoint already exists: {path}")
            document = capture_resume_state(engine, self)
            _write_checkpoint(path, document, replace_existing=owned,
                              before_publish=check_cancel)
            # The actual file commit, not a log event, owns this position.
            self._owned.add("resume")
            self.last_resume_update = update
            self.last_resume_reason = reason
            selection = document["selection"]
            best = selection["best"]
            last_update = selection["last_update"]
            best_update = None if best is None else best["global_update"]
            # Release the independent raw/optimizer/EMA CPU bank before
            # logging or entering the next training/evaluation operation.
            del document, selection, best
            self._emit("resume_saved", checkpoint_type="resume", path=str(path),
                       stage=record.stage, stage_index=record.stage_index,
                       global_update=update, stage_update=record.stage_update,
                       reason=reason, last_update=last_update, best_update=best_update)
        except BaseException as exc:
            exc.add_note(f"last committed resume update={self.last_resume_update}; "
                         f"path={path}")
            raise

    def _require_formal_position(self, engine, record):
        _require(engine.run_id == self.run_id,
                 "formal publication requires the current training run")
        try:
            update = engine._require_evaluation_position(record)
        except RuntimeError as exc:
            raise CheckpointError(str(exc)) from exc
        return update

    def _require_pre_evaluation_save(self, update):
        # The formal training entry always owns resume.pt. Low-level callers
        # may explicitly use the writer for deployment-only evaluation.
        if "resume" in self._owned:
            _require(self.last_resume_update == update
                     and self.last_resume_reason == "before_evaluation",
                     "formal evaluation requires the corresponding pre-evaluation resume")

    def finish_resumed_evaluation(self, engine, record):
        """Finish the recovered commit prefix before any further training draws.

        A best at U proves that the fixed evaluation already finished and its
        selected weights were committed. from_resume verified those weights
        against the saved U raw/EMA bank. Reconstruct only the missing last
        using that exact report and the restored training weights, without
        decoding, rescoring, comparing a second candidate, or emitting a
        second evaluation event. If neither deployment file committed at U,
        run the still-pending evaluation normally.
        """
        update = self._require_formal_position(engine, record)
        _require(self._restored and self.last_resume_update == update
                 and self.last_resume_reason in ("before_evaluation", "after_evaluation"),
                 "evaluation recovery requires the corresponding restored resume")
        if self.last_update < update:
            self._require_pre_evaluation_save(update)
            if self.best is not None and self.best.position["global_update"] == update:
                self._restore_missing_last(engine)
            else:
                self(engine, record)
        _require(self.last_update == update,
                 "evaluation recovery did not commit the scheduled last checkpoint")
        if self.last_resume_reason == "before_evaluation":
            self.save_resume(engine, record, reason="after_evaluation")

    def _deployment_common(self, protocol, position, metrics):
        return {
            "schema_version": SCHEMA_VERSION, "architecture_version": ARCHITECTURE_VERSION,
            "run_id": self.run_id, **position,
            "inference_config": protocol.inference, "evaluation_config": protocol.config,
            "weights_kind": protocol.weights_kind, "evaluation_source": deepcopy(protocol.source),
            "evaluation_metrics": deepcopy(metrics),
        }

    def _restore_missing_last(self, engine):
        from ._precision import require_outside_autocast
        from .optimization import snapshot_model_state

        require_outside_autocast()
        engine._require_run_config()
        protocol = engine.formal_evaluation_protocol()
        best = self.capture_selection_state(protocol)["best"]
        position = {k: v for k, v in best.items() if k != "evaluation_metrics"}

        def check_cancel():
            if self.cancelled is not None and self.cancelled():
                raise KeyboardInterrupt("recovered last publication cancelled before commit")

        check_cancel()
        payload = self._deployment_common(protocol, position, best["evaluation_metrics"])
        payload.update(checkpoint_type="last", raw=snapshot_model_state(engine.model),
                       ema=engine.ema.snapshot("cpu") if engine.ema is not None else None)
        # Use the regular validation and atomic publication path. On failure
        # resume and best remain authoritative for the next recovery attempt.
        self._save("last", payload, check_cancel=check_cancel, recovered_from_best=True)

    def __call__(self, engine, record):
        update = self._require_formal_position(engine, record)
        _require(update > self.last_update, "duplicate or stale checkpoint update")
        self._require_pre_evaluation_save(update)
        protocol = engine.formal_evaluation_protocol()
        rules = protocol.config["rules"]
        weights_kind = protocol.weights_kind
        context = fixed_report_context(
            protocol.source, protocol.inference, protocol.config,
            weights_kind=weights_kind, eos_threshold=protocol.eos_threshold,
            purpose="formal", device=engine.device)
        self._emit("evaluation_start", stage=record.stage,
                   stage_index=record.stage_index, global_update=record.global_update,
                   stage_update=record.stage_update, weights_kind=weights_kind,
                   sample_count=protocol.source["actual_count"],
                   source_kind=protocol.source["source_kind"],
                   database_id=protocol.source["database_id"],
                   evaluation_protocol=context["evaluation_protocol"],
                   sample_timeout_seconds=rules["sample_timeout_seconds"])
        started = perf_counter()
        try:
            formal = evaluate_training_update(engine, record, cancelled=self.cancelled)
            self._check_cancelled(formal.evaluation, "evaluation cancelled before publication")
        except (EvaluationAborted, EvaluationCancelled) as exc:
            try:
                self._emit("evaluation_aborted", stage=record.stage,
                           stage_index=record.stage_index, global_update=record.global_update,
                           stage_update=record.stage_update, **context,
                           evaluation_seconds=perf_counter() - started,
                           **fixed_result_fields(exc))
            except BaseException as event_error:
                exc.add_note(f"evaluation failure logging also failed: {event_error!r}")
            raise
        self._publish(engine, record, formal, evaluation_seconds=perf_counter() - started)

    def _publish(self, engine, record, formal, *, evaluation_seconds):
        report = formal.evaluation
        protocol = engine.formal_evaluation_protocol()
        inference, evaluation = protocol.inference, protocol.config
        _require(report.purpose == "formal"
                 and report.execution == execution_identity(inference, evaluation)
                 and report.source == protocol.source and report.rules == evaluation["rules"]
                 and report.eos_threshold == protocol.eos_threshold
                 and report.weights_kind == protocol.weights_kind,
                 "formal evaluation does not match this run's fixed settings")
        position = {
            "stage": record.stage, "stage_index": record.stage_index,
            "global_update": record.global_update, "stage_update": record.stage_update,
        }
        common = self._deployment_common(protocol, position, report.metrics)
        last = dict(common, checkpoint_type="last", raw=formal.raw, ema=formal.ema)
        # Validate the actual last payload before publishing either target.
        validate_checkpoint(last)
        improved = is_better(report, self.best)
        best = dict(common, checkpoint_type="best", weights=formal.weights) if improved else None
        if best is not None:
            validate_checkpoint(best)
        best_report = BestIncumbent.from_protocol(protocol, position, report.metrics) if improved else None
        if self.on_event is not None:
            context = fixed_report_context(
                report.source, inference, evaluation, weights_kind=report.weights_kind,
                eos_threshold=report.eos_threshold, purpose=report.purpose, device=engine.device)
            self._emit("evaluation", **position, **context,
                       **deepcopy(fixed_result_fields(report)),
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
