"""Configuration contracts and independent stage resolution (DESIGN §8–9).

No model or device is created here. Defaults are part of the source so that
loading a self-contained checkpoint will not require the training YAML.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import yaml

from ._defaults import DEFAULT_CONFIG
from .device import normalize_device_name
from .numeric_contract import MAX_SEED, require_fp32_scalar, require_real_scalar, round_positive_fp32

FIXED_EVALUATION_PROTOCOL = "fixed-k-failure-zero-v1"
BEST_RANKING_PROTOCOL = "object-half-up-local-fraction-v1"
MAX_RANKING_DECIMALS = 15


class ConfigError(ValueError):
    """Invalid or incompatible configuration."""


MODULE_GROUPS = ("stem", "encoder", "memory", "structure_encoder", "decoder", "prediction_heads")
# Explicit allowlists: adding a future run-level field to loader/compute
# must not automatically make it an allowed stage override.
STAGE_LOADER_KEYS = frozenset((
    "num_workers", "prefetch_factor", "persistent_workers", "pin_memory",
    "non_blocking", "worker_threads",
))
STAGE_COMPUTE_KEYS = frozenset((
    "stem_point_chunk", "knn_query_chunk", "geometry_message_chunk",
    "attention_query_chunk", "knn_distance_mode", "matmul_precision",
))
STAGE_TRAIN_KEYS = frozenset((
    "batch_size", "accum_steps", "amp", "optimizer", "scheduler", "checkpoint",
    "freeze_modules", "module_lr_multipliers", "loss_scale", "smooth_l1_beta_multiplier",
    "eval_every_updates", "save_every_updates", "log_every_updates",
))


class _UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node):
    loader.flatten_mapping(node)
    out = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if type(key) is not str:
            raise ConfigError("YAML mapping keys must be strings")
        if key in out:
            raise ConfigError(f"duplicate YAML key: {key!r}")
        out[key] = loader.construct_object(value_node, deep=True)
    return out


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path: str | Path) -> dict:
    try:
        # PowerShell and Windows editors may write an initial UTF-8 BOM.
        obj = yaml.load(Path(path).read_text(encoding="utf-8-sig"), Loader=_UniqueLoader)
    except (OSError, UnicodeError, yaml.YAMLError, ConfigError, RecursionError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    if type(obj) is not dict:
        raise ConfigError(f"{path}: expected YAML mapping")
    return obj


def merge_config(base: dict, override: dict) -> dict:
    """Merge mappings recursively and replace lists, copying each chosen branch once."""
    result = {}
    for key, value in base.items():
        if key not in override:
            result[key] = deepcopy(value)
        else:
            new = override[key]
            result[key] = (merge_config(value, new)
                           if isinstance(value, dict) and isinstance(new, dict)
                           else deepcopy(new))
    for key, value in override.items():
        if key not in base:
            result[key] = deepcopy(value)
    return result


def _require(test, path, message):
    if not test:
        raise ConfigError(f"{path}: {message}")


def _int(x, path, minimum=1, maximum=None):
    bounds = f">= {minimum}" if maximum is None else f"in [{minimum}, {maximum}]"
    _require(type(x) is int and x >= minimum and (maximum is None or x <= maximum),
             path, f"expected integer {bounds}")
    return x


def _real(x, path, *, positive=False, lower=None, upper=None):
    try:
        require_real_scalar(x, path, positive=positive)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    _require(lower is None or x >= lower, path, f"expected >= {lower}")
    _require(upper is None or x <= upper, path, f"expected <= {upper}")
    return x


def _fp32_real(x, path, *, positive=False, nonnegative=False):
    try:
        return require_fp32_scalar(x, path, positive=positive, nonnegative=nonnegative)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _initial_size(x, path):
    try:
        return round_positive_fp32(x, path)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _ints(x, path, *, nonempty=False):
    _require(type(x) is list and (not nonempty or bool(x)), path, "expected integer list")
    for i, v in enumerate(x):
        _int(v, f"{path}[{i}]")


def _known(obj, allowed, path):
    _require(type(obj) is dict, path, "expected mapping")
    for k in obj:
        _require(type(k) is str and k in allowed, f"{path}.{k}", "unknown configuration field")


# Integer fields are positive by default. These counts may explicitly disable
# a stack, frequency or worker pool; stage selectors and seeds are separate.
_ZERO_COUNTS = frozenset((
    "local_conv_layers", "attention_pre_conv_layers", "attention_post_conv_layers",
    "geometry_conv_layers", "pre_layers", "post_layers", "transition_conv_layers",
    "num_workers", "eval_every_updates", "save_every_updates", "warmup_steps", "ranking_decimals",
))


def _check_encoder_stages(stages, path):
    encoder = DEFAULT_CONFIG["model"]["encoder"]
    required = encoder["stages"][0]
    template = {**encoder["block"], **required,
                "transition_conv_layers": encoder["transition_conv_layers"]}
    for i, stage in enumerate(stages):
        sub = f"{path}[{i}]"
        _check_mapping(stage, template, sub)
        _require(required.keys() <= stage.keys(), sub,
                 "missing stage tokens/channels/depth/neighbors/heads")


def _check_mapping(value, template, path, *, complete=False):
    """Validate supplied fields once; defaults are a schema, not a second pass.

    A complete saved configuration must contain every fixed mapping field.
    Encoder stage entries and module-local GC overrides are intentionally sparse.
    """
    _known(value, template, path)
    if complete:
        _require(template.keys() <= value.keys(), path,
                 "saved configuration must be fully resolved")
    for key, val in value.items():
        sub = f"{path}.{key}"
        example = template[key]
        if key == "gc" and not example:
            _check_mapping(val, DEFAULT_CONFIG["model"]["gc"], sub)
        elif key == "stages":
            _require(type(val) is list and bool(val), sub, "expected nonempty stage list")
            if path.endswith(".encoder") or path == "encoder":
                _check_encoder_stages(val, sub)
        elif key in ("loss_scale", "module_lr_multipliers"):
            allowed = ("plate", "eos") if key == "loss_scale" else MODULE_GROUPS
            _known(val, allowed, sub)
            for k, v in val.items():
                _real(v, f"{sub}.{k}", positive=key == "loss_scale", lower=0)
        elif key == "freeze_modules":
            _require(type(val) is list and all(type(x) is str and x in MODULE_GROUPS for x in val),
                     sub, "unknown parameter group")
            _require(len(set(val)) == len(val), sub, "duplicate parameter group")
        elif isinstance(example, dict):
            _check_mapping(val, example, sub, complete=complete)
        else:
            _check_value(key, val, example, sub)


def _check_value(key, val, example, path):
    # Exceptional types: an optional explicit dimension, a stage selector,
    # lists of widths/scales, and the few real options whose default is an int.
    if val is None and example is None:
        return
    if key == "validation_database":
        _require(type(val) is str and bool(val.strip()) and "\x00" not in val,
                 path, "expected null or an explicit nonempty database path")
    elif key == "groups" and example == "depthwise":
        if not (type(val) is str and val == "depthwise"):
            _int(val, path)
    elif key == "hidden_dims" or key.endswith("_hidden_dims") or key == "neighbors":
        _ints(val, path, nonempty=key == "neighbors")
    elif key in ("head_dim", "hidden_dim", "bottleneck_dim"):
        _int(val, path)
    elif key in ("fine_source_stage", "coarse_source_stage"):
        _require(type(val) is int, path, "expected integer stage index")
    elif key == "depth" or (key == "layers" and path.endswith(".structure_encoder.layers")):
        # Encoder transitions and the observation-conditioned initial
        # structure bank are real consumers even without repeated blocks.
        # Decoder depth and MLP layer counts remain strictly positive.
        _int(val, path, 0)
    elif key == "seed":
        _int(val, path, 0, MAX_SEED)
    elif key == "betas":
        _require(type(val) is list and len(val) == 2, path, "expected two AdamW betas")
        for i, beta in enumerate(val):
            _real(beta, f"{path}[{i}]", lower=0)
            _require(beta < 1, f"{path}[{i}]", "AdamW beta must be < 1")
    elif key == "continuous_kernel_scales":
        _require(type(val) is list and bool(val), path, "expected positive nonempty scales")
        for i, scale in enumerate(val):
            _fp32_real(scale, f"{path}[{i}]", positive=True)
    elif key == "init_normalized":
        if type(example) is list:
            _require(type(val) is list and len(val) == 2, path, "expected two positive extents")
            for i, size in enumerate(val):
                _initial_size(size, f"{path}[{i}]")
        else:
            _initial_size(val, path)
    elif key in ("radius_factor",
                 "reference_init_scale", "reference_step"):
        _fp32_real(val, path, positive=True)
    elif key in ("layer_scale_init", "bias_init", "gate_scale_init", "gate_bias_init"):
        _fp32_real(val, path)
    elif key in ("dropout", "attention_dropout", "projection_dropout", "drop_path_max", "decay"):
        _real(val, path, lower=0)
        _require(val < 1, path, "expected value in [0, 1)")
    elif key in ("warmup_ratio", "min_lr_ratio"):
        _real(val, path, lower=0, upper=1)
    elif key == "eos_threshold":
        _real(val, path)
        _require(0 < val < 1, path, "expected sigmoid-score threshold strictly between 0 and 1")
    elif key in ("bottleneck_ratio", "hidden_ratio", "expansion",
                 "smooth_l1_beta", "smooth_l1_beta_multiplier", "lr", "grad_clip",
                 "surface_tolerance_ratio", "sample_timeout_seconds", "plate", "eos"):
        _real(val, path, positive=True)
    elif key in ("weight_decay", "thickness_weight"):
        _real(val, path, lower=0)
    elif key == "device":
        try:
            normalize_device_name(val)
        except ValueError as exc:
            raise ConfigError(f"{path}: {exc}") from exc
    elif key == "amp":
        _require(type(val) is str and val in ("bf16", "fp32"), path, "expected bf16/fp32")
    elif key == "name":
        _require(val == "cosine_annealing", path, "unsupported scheduler")
    elif key == "knn_distance_mode":
        _require(type(val) is str and val in ("direct", "mm", "auto"), path,
                 "expected direct/mm/auto")
    elif key == "matmul_precision":
        _require(type(val) is str and val in ("highest", "high", "medium"), path,
                 "invalid PyTorch matmul precision")
    elif type(example) is bool:
        _require(type(val) is bool, path, "expected boolean")
    elif type(example) is int:
        _int(val, path, 0 if key in _ZERO_COUNTS else 1)
    elif type(example) is float:
        _real(val, path)
    elif type(example) is str:
        _require(type(val) is str and bool(val), path, "expected nonempty string")
    else:
        raise ConfigError(f"{path}: unsupported configuration type")


def validate_model_runtime(compute: dict, checkpoint: dict) -> None:
    """Validate the resolved, scalar-only network execution settings."""
    _check_mapping(compute, DEFAULT_CONFIG["compute"], "compute", complete=True)
    _check_mapping(checkpoint, DEFAULT_CONFIG["train"]["checkpoint"],
                   "checkpoint", complete=True)


def effective_encoder_stage(model: dict, stage_index: int) -> dict:
    encoder = model["encoder"]
    stage = encoder["stages"][stage_index]
    effective = merge_config(encoder["block"], stage)
    effective["gc"] = merge_config(model["gc"], effective["gc"])
    effective.setdefault("transition_conv_layers", encoder["transition_conv_layers"])
    return effective


def effective_module_gc(model: dict, module: str) -> dict:
    if module not in ("stem", "structure_encoder"):
        raise ConfigError("use effective_encoder_stage for Encoder GC")
    return merge_config(model["gc"], model[module]["gc"])


def _attention(c, heads, cfg, path):
    if cfg["head_dim"] is None:
        _require(c % heads == 0, path, "auto head_dim requires divisible channels")


def _group(c, groups, path):
    _require(c % groups == 0, path, f"{groups} groups do not divide {c} channels")


def _ca(cfg, path):
    _require(cfg["type"] in ("eca", "mlp"), path, "CA type must be eca or mlp")
    if cfg["enabled"] and cfg["type"] == "eca":
        _require(cfg["kernel_size"] % 2 == 1, path, "ECA kernel must be odd")


def _validate_model_structure(model):
    """Check relations between already validated fields after default merging."""
    enc = model["encoder"]
    prev = model["stem"]["tokens"]
    for i, stage in enumerate(enc["stages"]):
        path = f"model.encoder.stages[{i}]"
        tokens, c = stage["tokens"], stage["channels"]
        _require(tokens <= prev, path, "configured encoder token capacity must be nonincreasing")
        effective = effective_encoder_stage(model, i)
        if tokens < prev:
            _require(effective["transition_conv_layers"] > 0,
                     path+".transition_conv_layers", "token reduction requires a transition convolution")
        if stage["depth"]:
            if effective["global_attention"]["enabled"]:
                _attention(c, stage["heads"], effective["global_attention"],
                           path+".global_attention")
                if effective["global_gate"]["enabled"]:
                    _group(c, effective["global_gate"]["groups"],
                           path+".global_gate.groups")
            if effective["geometry_ema"]["enabled"]:
                _group(c, effective["ema_groups"], path+".ema_groups")
            _ca(effective["channel_attention"], path+".channel_attention")
        prev = tokens
    for name in ("fine_source_stage", "coarse_source_stage"):
        idx = model["memory"][name]
        _require(-len(enc["stages"]) <= idx < len(enc["stages"]),
                 "model.memory."+name, "stage index out of range")
    st = model["structure_encoder"]
    if st["layers"]:
        _attention(st["dim"], st["heads"], st["attention"], "model.structure_encoder.attention")
        if st["geometry_ema"]["enabled"]:
            _group(st["dim"], st["ema_groups"], "model.structure_encoder.ema_groups")
        if st["gate"]["enabled"]:
            _group(st["dim"], st["gate"]["groups"], "model.structure_encoder.gate.groups")
        _ca(st["channel_attention"], "model.structure_encoder.channel_attention")
    dec = model["decoder"]
    _attention(dec["dim"], dec["heads"], dec, "model.decoder")
    for key in ("self_attention_gate", "memory_gate"):
        if dec[key]["enabled"]:
            _group(dec["dim"], dec[key]["groups"], "model.decoder."+key+".groups")
    conv = dec["causal_conv"]
    if (conv["pre_layers"] or conv["post_layers"]) and conv["groups"] != "depthwise":
        _group(dec["dim"], conv["groups"], "model.decoder.causal_conv.groups")


def validate_model(model: dict) -> None:
    """Validate a complete model configuration before constructing a network."""
    _check_mapping(model, DEFAULT_CONFIG["model"], "model", complete=True)
    _validate_model_structure(model)


def resolve_model_config(model: dict) -> dict:
    """Resolve construction mappings, retaining module-local sparse overrides."""
    _check_mapping(model, DEFAULT_CONFIG["model"], "model")
    resolved = merge_config(DEFAULT_CONFIG["model"], model)
    _validate_model_structure(resolved)
    return resolved


def _effective_loss(loss, train):
    values = dict(loss)
    for key in ("plate", "eos"):
        values[key] *= train["loss_scale"].get(key, 1)
    values["smooth_l1_beta"] *= train["smooth_l1_beta_multiplier"]
    return values


def _validate_effective_loss(values, path):
    # Validate the product, not the unscaled coefficients: stage multipliers
    # may legitimately bring a host-side coefficient into usable FP32 range.
    for key in ("plate", "eos", "smooth_l1_beta"):
        _fp32_real(values[key], f"{path}.effective loss.{key}", positive=True)
    _fp32_real(values["thickness_weight"], f"{path}.loss.thickness_weight", nonnegative=True)


@dataclass(frozen=True)
class StageConfig:
    name: str
    index: int
    updates: int
    reset_optimizer: bool
    config: dict

    def evaluation_due(self, completed: int) -> bool:
        """Formal evaluation uses successful stage-local updates, including the end."""
        interval = self.config["train"]["eval_every_updates"]
        return 0 < completed <= self.updates and (
            completed == self.updates or (interval > 0 and completed % interval == 0))

    def next_evaluation_update(self, completed: int) -> int:
        """End of the next finite training-loader segment."""
        if not 0 <= completed < self.updates:
            raise ValueError("no remaining stage updates before evaluation")
        interval = self.config["train"]["eval_every_updates"]
        return (min(self.updates, (completed // interval + 1) * interval)
                if interval else self.updates)

    def periodic_save_due(self, completed: int) -> bool:
        """Only non-evaluation saves; coincident boundaries share the pre-save."""
        interval = self.config["train"]["save_every_updates"]
        return (0 < completed < self.updates and interval > 0
                and completed % interval == 0 and not self.evaluation_due(completed))

    @property
    def micro_batches(self) -> int:
        return self.updates * self.config["train"]["accum_steps"]

    @property
    def draws(self) -> int:
        return self.micro_batches * self.config["train"]["batch_size"]

    @property
    def effective_loss(self):
        return _effective_loss(self.config["loss"], self.config["train"])


# Raw observation and model/evaluation are fixed across stages.
# Resource chunking does not change the selected point mathematics.
_STAGE_SECTIONS = ("loader", "compute", "train")


def _iter_stage_settings(base):
    template = DEFAULT_CONFIG
    stage_templates = {
        "loader": {k: template["loader"][k] for k in STAGE_LOADER_KEYS},
        "compute": {k: template["compute"][k] for k in STAGE_COMPUTE_KEYS},
        "train": {k: template["train"][k] for k in STAGE_TRAIN_KEYS},
    }
    train = base["train"]
    # Each stage starts from the same base, never from the preceding stage.
    # Overlay only the supplied, permitted stage fields.
    # Do not copy all stage definitions while resolving one stage.
    stage_base = {
        "loader": base["loader"],
        "compute": base["compute"],
        "train": {k: v for k, v in train.items() if k in STAGE_TRAIN_KEYS},
    }
    previous_betas = train["optimizer"]["betas"]
    names = set()
    for i, raw in enumerate(train["stages"]):
        path = f"train.stages[{i}]"
        _known(raw, {"name", "updates", "reset_optimizer", *_STAGE_SECTIONS}, path)
        name = raw.get("name")
        _require(type(name) is str and bool(name.strip()) and name not in names,
                 path+".name", "expected unique nonempty name")
        names.add(name)
        updates = _int(raw.get("updates"), path+".updates")
        reset = raw.get("reset_optimizer", train["reset_optimizer_default"])
        _require(type(reset) is bool, path+".reset_optimizer", "expected boolean")
        overrides = {k: raw[k] for k in _STAGE_SECTIONS if k in raw}
        for k, v in overrides.items():
            _check_mapping(v, stage_templates[k], path+"."+k)
        effective = merge_config(stage_base, overrides)
        t = effective["train"]
        _require(set(t["freeze_modules"]) != set(MODULE_GROUPS),
                 path+".train.freeze_modules", "all parameter groups frozen")
        betas = t["optimizer"]["betas"]
        if i and betas != previous_betas and not reset:
            raise ConfigError(f"{path}: AdamW betas change requires reset_optimizer")
        previous_betas = betas
        _validate_effective_loss(_effective_loss(base["loss"], t), path)
        yield name, i, updates, reset, effective


def resolve_stages(base: dict) -> list[StageConfig]:
    """Expand independent stages from a resolved base, checking runtime fields.

    The network mapping is validated at model construction, not per stage.
    """
    _known(base, DEFAULT_CONFIG, "config")
    _require("model" in base, "config.model", "resolved model configuration required")
    runtime_template = {k: v for k, v in DEFAULT_CONFIG.items() if k != "model"}
    _check_mapping({k: base[k] for k in runtime_template if k in base},
                   runtime_template, "config", complete=True)
    _int(base["evaluation"]["ranking_decimals"], "evaluation.ranking_decimals",
         0, MAX_RANKING_DECIMALS)
    static = {k: v for k, v in base.items() if k not in _STAGE_SECTIONS}
    result = []
    for name, i, updates, reset, effective in _iter_stage_settings(base):
        # Keep the public full, independent stage config (also used in logs).
        # Run-fixed train fields are copied only here, not during override
        # validation or effective-loss calculation.
        train = effective["train"]
        effective["train"] = {
            k: train[k] if k in STAGE_TRAIN_KEYS else deepcopy(v)
            for k, v in base["train"].items()
        }
        config = deepcopy(static)
        config.update(effective)
        result.append(StageConfig(name, i, updates, reset, config))
    return result


def _yaml_relative(path: Path, value: str, field: str) -> str:
    location = f"{path}: {field}"
    _require(type(value) is str and bool(value.strip()), location,
             "expected an explicit nonempty path")
    try:
        # Absolute values remain absolute; a relative value follows the
        # resolved YAML location, never the process working directory.
        return str((path.resolve().parent / value).resolve())
    except (OSError, RuntimeError, ValueError) as exc:
        raise ConfigError(f"{location}: cannot resolve {value!r}: {exc}") from exc


def load_training_config(
    path: str | Path, *,
    output: str | Path | None = None,
    validation_database: str | Path | None = None,
    device: str | None = None,
    ema_device: str | None = None,
) -> dict:
    """Resolve a new run's settings and stages; no DB or model is opened.

    Explicit path overrides use the caller's working directory; values from
    YAML use the YAML directory. Devices are independent run-fixed settings.
    Resume never calls this new-run loader.
    """
    path = Path(path)
    raw = read_yaml(path)
    _check_mapping(raw, DEFAULT_CONFIG, "config")
    # Require the data source and actual stage budget to be explicit. Do not
    # silently use a fixture or launch the example 10,000-update run.
    _require("database" in raw.get("data", {}), "data.database", "explicit database required")
    _require("stages" in raw.get("train", {}), "train.stages", "explicit stage budgets required")
    base = merge_config(DEFAULT_CONFIG, raw)
    _int(base["evaluation"]["ranking_decimals"], "evaluation.ranking_decimals",
         0, MAX_RANKING_DECIMALS)
    _validate_model_structure(base["model"])
    base["data"]["database"] = _yaml_relative(path, base["data"]["database"], "data.database")
    if validation_database is not None:
        base["data"]["validation_database"] = str(Path(validation_database).resolve())
    elif base["data"]["validation_database"] is not None:
        base["data"]["validation_database"] = _yaml_relative(
            path, base["data"]["validation_database"], "data.validation_database")
    base["train"]["output"] = (str(Path(output).resolve()) if output is not None
                               else _yaml_relative(path, base["train"]["output"], "train.output"))
    if device is not None:
        _check_value("device", device, DEFAULT_CONFIG["train"]["device"], "train.device")
        base["train"]["device"] = device
    if ema_device is not None:
        _check_value("device", ema_device, DEFAULT_CONFIG["train"]["ema"]["device"],
                     "train.ema.device")
        base["train"]["ema"]["device"] = ema_device
    # New runs store canonical device names. Historical resume documents
    # may still contain the documented CUDA shorthand; their saved config
    # is not rewritten during stage resolution.
    base["train"]["device"] = normalize_device_name(base["train"]["device"])
    base["train"]["ema"]["device"] = normalize_device_name(base["train"]["ema"]["device"])
    # Validate stage relationships without materializing full stage/model copies.
    for _ in _iter_stage_settings(base):
        pass
    return base


def load_checkpoint_database(path: str | Path) -> Path:
    """Explicit checkpoint scoring target, always data.database (not a training validation override)."""
    path = Path(path)
    data = read_yaml(path).get("data")
    _require(type(data) is dict and "database" in data, "data.database", "explicit database required")
    return Path(_yaml_relative(path, data["database"], "data.database"))


def load_json_evaluation_config(path: str | Path) -> dict:
    """Pure geometry evaluation does not parse model or training settings."""
    raw = read_yaml(path)
    rules = raw.get("evaluation", {})
    _check_mapping(rules, DEFAULT_CONFIG["evaluation"], "evaluation")
    resolved = merge_config(DEFAULT_CONFIG["evaluation"], rules)
    _int(resolved["ranking_decimals"], "evaluation.ranking_decimals",
         0, MAX_RANKING_DECIMALS)
    return resolved


def inference_config(base: dict) -> dict:
    """Project base (not stage) settings for schema-5 deployment/evaluation.

    All observation geometry is derived from the complete input and model.
    No training database, data sampling, optimizer or stage budget belongs here.
    """
    return deepcopy({
        "model": base["model"],
        "compute": base["compute"], "amp": base["train"]["amp"],
        "infer": base["infer"], "runtime": base["runtime"],
    })


def evaluation_config(base: dict) -> dict:
    return deepcopy({"rules": base["evaluation"], "loader": base["loader"],
                     "fixed_protocol": FIXED_EVALUATION_PROTOCOL,
                     "ranking_protocol": BEST_RANKING_PROTOCOL})


def validate_checkpoint_configs(inference: dict, evaluation: dict) -> None:
    """Validate the exact saved mappings; never merge or supply defaults.

    The projection defines the allowed fixed fields for both directions.
    _check_mapping checks the ordinary container/leaf types as well as the
    field contracts, retaining only the documented sparse module overrides.
    """
    _check_mapping(inference, inference_config(DEFAULT_CONFIG),
                   "inference_config", complete=True)
    template = evaluation_config(DEFAULT_CONFIG)
    if type(evaluation) is dict and "ranking_protocol" not in evaluation:
        # Historical schema-5 deployment files remain readable, but their
        # evaluation records never acquire the new ranking identity.
        del template["ranking_protocol"]
    if type(evaluation) is dict and "fixed_protocol" not in evaluation:
        # Older model files retain their historical identity; no retroactive
        # claim that their run used the frozen protocol.
        del template["fixed_protocol"]
    _check_mapping(evaluation, template, "evaluation_config", complete=True)
    if "fixed_protocol" in evaluation:
        _require(evaluation["fixed_protocol"] == FIXED_EVALUATION_PROTOCOL,
                 "evaluation_config.fixed_protocol", "unknown fixed evaluation protocol")
        _require("ranking_protocol" in evaluation,
                 "evaluation_config.ranking_protocol", "required by fixed evaluation protocol")
    if "ranking_protocol" in evaluation:
        _require(evaluation["ranking_protocol"] == BEST_RANKING_PROTOCOL,
                 "evaluation_config.ranking_protocol", "unknown best ranking protocol")
        _int(evaluation["rules"]["ranking_decimals"],
             "evaluation_config.rules.ranking_decimals", 0, MAX_RANKING_DECIMALS)
    _validate_model_structure(inference["model"])
