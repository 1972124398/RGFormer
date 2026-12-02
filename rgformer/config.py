"""Configuration contracts and independent stage resolution (DESIGN §8–9).

No model or device is created here. Defaults are part of the source so that
loading a self-contained checkpoint will not require the training YAML.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path

import yaml

from ._defaults import DEFAULT_CONFIG
from .numeric_contract import MAX_SEED, require_fp32_scalar


class ConfigError(ValueError):
    """Invalid or incompatible configuration."""


MODULE_GROUPS = ("stem", "encoder", "memory", "structure_encoder", "decoder", "prediction_heads")
STAGE_TRAIN_KEYS = frozenset((
    "batch_size", "accum_steps", "amp", "optimizer", "scheduler", "checkpoint",
    "freeze_modules", "module_lr_multipliers", "loss_scale", "smooth_l1_beta_multiplier",
    "eval_every_updates", "log_every_updates",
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
        obj = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_UniqueLoader)
    except (OSError, UnicodeError, yaml.YAMLError, ConfigError, RecursionError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    if type(obj) is not dict:
        raise ConfigError(f"{path}: expected YAML mapping")
    return obj


def merge_config(base: dict, override: dict) -> dict:
    """Recursive mapping merge, list replacement; neither argument mutated."""
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_config(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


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
        valid = type(x) in (int, float) and math.isfinite(x)
    except OverflowError:
        valid = False
    _require(valid, path, "expected finite real number")
    _require(not positive or x > 0, path, "expected positive number")
    _require(lower is None or x >= lower, path, f"expected >= {lower}")
    _require(upper is None or x <= upper, path, f"expected <= {upper}")
    return x


def _fp32_real(x, path, *, positive=False, nonnegative=False):
    try:
        return require_fp32_scalar(x, path, positive=positive, nonnegative=nonnegative)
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


def _check_patch(patch, template, path):
    """Check known keys and value shapes, allowing documented sparse overrides."""
    _known(patch, template, path)
    for key, val in patch.items():
        sub = f"{path}.{key}"
        example = template[key]
        if key == "gc" and type(example) is dict and not example:
            _check_patch(val, DEFAULT_CONFIG["model"]["gc"], sub)
        elif key == "stages":
            _require(type(val) is list and bool(val), sub, "expected nonempty stage list")
        elif key in ("loss_scale", "module_lr_multipliers"):
            allowed = ("plate", "eos") if key == "loss_scale" else MODULE_GROUPS
            _known(val, allowed, sub)
            for k, v in val.items():
                _real(v, f"{sub}.{k}", positive=key == "loss_scale", lower=0)
        elif key == "freeze_modules":
            _require(type(val) is list and all(type(x) is str and x in MODULE_GROUPS for x in val),
                     sub, "unknown parameter group")
            _require(len(set(val)) == len(val), sub, "duplicate parameter group")
        elif key == "groups" and example == "depthwise":
            _require(val == "depthwise" or (type(val) is int and val > 0),
                     sub, "expected depthwise or positive integer")
        elif isinstance(example, dict):
            _check_patch(val, example, sub)
        elif key == "hidden_dims" or key.endswith("_hidden_dims"):
            if val is None and example is None:
                continue
            _ints(val, sub)
        elif key == "neighbors":
            if val is None and example is None:
                continue
            _ints(val, sub, nonempty=True)
        elif key == "sample_timeout_seconds":
            if val is not None or example is not None:
                _real(val, sub, positive=True)
        elif example is None:
            if val is None:
                continue
            if key in ("head_dim", "hidden_dim", "bottleneck_dim"):
                _int(val, sub)
            elif key in ("init_normalized", "sample_timeout_seconds"):
                _real(val, sub, positive=True)
            else:
                raise ConfigError(f"{sub}: unsupported nullable field")
        elif type(example) is bool:
            _require(type(val) is bool, sub, "expected boolean")
        elif key == "expansion":
            _real(val, sub, positive=True)
        elif type(example) is int:
            _require(type(val) is int, sub, "expected integer")
        elif type(example) is float:
            _real(val, sub)
        elif type(example) is str:
            _require(type(val) is str and bool(val), sub, "expected nonempty string")
        elif isinstance(example, list):
            _require(type(val) is list, sub, "expected list")
            if key in ("betas", "init_normalized", "continuous_kernel_scales"):
                for i, v in enumerate(val):
                    _real(v, f"{sub}[{i}]")
            else:
                _ints(val, sub)
        else:
            raise ConfigError(f"{sub}: unsupported configuration type")


def _check_scalar_ranges(obj, path):
    # These are generic component invariants, not alternate architecture rules.
    for key, val in obj.items():
        sub = f"{path}.{key}"
        if isinstance(val, dict):
            _check_scalar_ranges(val, sub)
        elif type(val) is int and key not in ("fine_source_stage", "coarse_source_stage"):
            minimum = 0 if key in (
                "local_conv_layers", "attention_pre_conv_layers", "attention_post_conv_layers",
                "geometry_conv_layers", "pre_layers", "post_layers", "transition_conv_layers", "num_workers",
                "eval_every_updates", "warmup_steps", "ranking_decimals", "seed",
            ) else 1
            # Float-valued options may be supplied as an integer (e.g. dropout=0).
            if key in ("tokens", "dim", "channels", "depth", "layers", "heads", "head_dim",
                       "hidden_dim", "bottleneck_dim", "input_projection_dim", "groups",
                       "ema_groups", "kernel_size", "dilation", "conv_layers",
                       "transition_conv_layers", "fine_tokens", "coarse_tokens",
                       "interpolation_neighbors", "num_points", "grid_resolution",
                       "num_workers", "prefetch_factor", "worker_threads", "batch_size",
                       "accum_steps", "update_every", "warmup_steps", "eval_every_updates",
                       "log_every_updates", "seed", "ranking_decimals", "sample_count",
                       "surface_grid_size", "volume_samples_per_plate", "knn_query_chunk",
                       "geometry_message_chunk", "attention_query_chunk", "reduction",
                       "local_conv_layers", "attention_pre_conv_layers", "attention_post_conv_layers",
                       "geometry_conv_layers", "pre_layers", "post_layers"):
                _int(val, sub, minimum)
        if key in ("dropout", "attention_dropout", "projection_dropout"):
            _real(val, sub, lower=0)
            _require(val < 1, sub, "dropout must be < 1")
        elif key == "drop_path_max":
            _real(val, sub, lower=0)
            _require(val < 1, sub, "DropPath must be < 1")
        elif key in ("bottleneck_ratio", "radius_factor", "hidden_ratio", "expansion",
                     "size_floor_normalized", "smooth_l1_beta", "smooth_l1_beta_multiplier",
                     "reference_init_scale", "reference_step", "lr", "grad_clip",
                     "surface_tolerance_ratio"):
            _real(val, sub, positive=True)
        elif key in ("warmup_ratio", "min_lr_ratio"):
            _real(val, sub, lower=0, upper=1)
        elif key == "decay":
            _real(val, sub, lower=0)
            _require(val < 1, sub, "Weight EMA decay must be in [0, 1)")
        elif key == "seed":
            _int(val, sub, 0, MAX_SEED)
        elif key in ("weight_decay", "thickness_weight"):
            _real(val, sub, lower=0)
        elif key == "eos_threshold":
            _real(val, sub)
            _require(0 < val < 1, sub, "expected probability strictly between 0 and 1")
        elif key == "sample_timeout_seconds" and val is not None:
            _real(val, sub, positive=True)
        elif key == "betas":
            _require(len(val) == 2 and all(0 <= v < 1 for v in val), sub, "invalid AdamW betas")
        elif key == "continuous_kernel_scales":
            _require(bool(val), sub, "expected positive nonempty scales")
            for i, scale in enumerate(val):
                _fp32_real(scale, f"{sub}[{i}]", positive=True)
        elif key == "init_normalized" and val is not None:
            if isinstance(val, list):
                _require(len(val) == 2, sub, "expected two positive extents")
                for i, size in enumerate(val):
                    _fp32_real(size, f"{sub}[{i}]", positive=True)
            else:
                _fp32_real(val, sub, positive=True)

        # These values enter FP32 geometry or initialize FP32 parameters.
        # Keep FP64 evaluation tolerances/timeouts and host-side scheduler
        # values out of this check. Loss coefficients are checked after
        # effective stage multiplication, not against their unscaled base.
        if key in ("size_floor_normalized", "radius_factor",
                   "reference_init_scale", "reference_step"):
            _fp32_real(val, sub, positive=True)
        elif key in ("layer_scale_init", "bias_init", "gate_scale_init", "gate_bias_init"):
            _fp32_real(val, sub)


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
    _int(heads, path + ".heads")
    if cfg["head_dim"] is None:
        _require(c % heads == 0, path, "auto head_dim requires divisible channels")


def _group(c, groups, path):
    _int(groups, path)
    _require(c % groups == 0, path, f"{groups} groups do not divide {c} channels")


def _ca(cfg, path):
    _require(cfg["type"] in ("eca", "mlp"), path, "CA type must be eca or mlp")
    if cfg["type"] == "eca":
        _require(cfg["kernel_size"] % 2 == 1, path, "ECA kernel must be odd")


def validate_model(model: dict, geometry: dict) -> None:
    """Validate structural constraints before constructing any network."""
    _check_patch(model, DEFAULT_CONFIG["model"], "model")
    _check_patch(geometry, DEFAULT_CONFIG["geometry"], "geometry")
    _check_scalar_ranges(model, "model")
    _check_scalar_ranges(geometry, "geometry")
    enc = model["encoder"]
    prev = model["stem"]["tokens"]
    required = {"tokens", "channels", "depth", "neighbors", "heads"}
    allowed = required | set(enc["block"]) | {"transition_conv_layers"}
    for i, stage in enumerate(enc["stages"]):
        path = f"model.encoder.stages[{i}]"
        _known(stage, allowed, path)
        _require(required <= set(stage), path, "missing stage tokens/channels/depth/neighbors/heads")
        _check_patch({k: v for k, v in stage.items() if k in enc["block"]},
                     DEFAULT_CONFIG["model"]["encoder"]["block"], path)
        for k in ("tokens", "channels", "depth", "heads"):
            _int(stage[k], f"{path}.{k}")
        _ints(stage["neighbors"], path+".neighbors", nonempty=True)
        tokens, c = stage["tokens"], stage["channels"]
        _require(tokens <= prev, path, "configured encoder token capacity must be nonincreasing")
        effective = effective_encoder_stage(model, i)
        _int(effective["transition_conv_layers"], path+".transition_conv_layers", 1 if tokens < prev else 0)
        _check_scalar_ranges(effective, path)
        _attention(c, stage["heads"], effective["global_attention"], path+".global_attention")
        _group(c, effective["ema_groups"], path+".ema_groups")
        _group(c, effective["global_gate"]["groups"], path+".global_gate.groups")
        _ca(effective["channel_attention"], path+".channel_attention")
        prev = tokens
    for name in ("fine_source_stage", "coarse_source_stage"):
        idx = model["memory"][name]
        _require(type(idx) is int and -len(enc["stages"]) <= idx < len(enc["stages"]),
                 "model.memory."+name, "stage index out of range")
    st = model["structure_encoder"]
    _attention(st["dim"], st["heads"], st["attention"], "model.structure_encoder.attention")
    _group(st["dim"], st["ema_groups"], "model.structure_encoder.ema_groups")
    _group(st["dim"], st["gate"]["groups"], "model.structure_encoder.gate.groups")
    _ca(st["channel_attention"], "model.structure_encoder.channel_attention")
    dec = model["decoder"]
    _attention(dec["dim"], dec["heads"], dec, "model.decoder")
    for key in ("self_attention_gate", "memory_gate"):
        _group(dec["dim"], dec[key]["groups"], "model.decoder."+key+".groups")
    groups = dec["causal_conv"]["groups"]
    if groups != "depthwise":
        _group(dec["dim"], groups, "model.decoder.causal_conv.groups")


def resolve_model_config(model: dict, geometry: dict) -> tuple[dict, dict]:
    """Resolve the fixed construction mappings, retaining local overrides."""
    _check_patch(model, DEFAULT_CONFIG["model"], "model")
    _check_patch(geometry, DEFAULT_CONFIG["geometry"], "geometry")
    resolved = merge_config(DEFAULT_CONFIG["model"], model)
    g = merge_config(DEFAULT_CONFIG["geometry"], geometry)
    validate_model(resolved, g)
    return resolved, g


def _validate_runtime(config):
    _check_scalar_ranges(config, "config")
    t = config["train"]
    _require(t["amp"] in ("bf16", "fp32"), "train.amp", "expected bf16/fp32")
    _require(t["scheduler"]["name"] == "cosine_annealing", "train.scheduler.name", "unsupported scheduler")
    _real(config["loss"]["plate"], "loss.plate", positive=True)
    _real(config["loss"]["eos"], "loss.eos", positive=True)
    _real(config["evaluation"]["sample_timeout_seconds"], "evaluation.sample_timeout_seconds", positive=True)
    _require(config["compute"]["knn_distance_mode"] in ("direct", "mm", "auto"),
             "compute.knn_distance_mode", "expected direct/mm/auto")
    _require(config["compute"]["matmul_precision"] in ("highest", "high", "medium"),
             "compute.matmul_precision", "invalid PyTorch matmul precision")


@dataclass(frozen=True)
class StageConfig:
    name: str
    index: int
    updates: int
    reset_optimizer: bool
    config: dict

    @property
    def draws(self):
        return self.updates * self.config["train"]["batch_size"] * self.config["train"]["accum_steps"]

    @property
    def effective_loss(self):
        values = deepcopy(self.config["loss"])
        t = self.config["train"]
        for key in ("plate", "eos"):
            values[key] *= t["loss_scale"].get(key, 1)
            _fp32_real(values[key], f"train.stages[{self.index}].effective loss.{key}",
                       positive=True)
        values["smooth_l1_beta"] *= t["smooth_l1_beta_multiplier"]
        _fp32_real(values["smooth_l1_beta"],
                   f"train.stages[{self.index}].effective smooth_l1_beta", positive=True)
        _fp32_real(values["thickness_weight"],
                   f"train.stages[{self.index}].loss.thickness_weight", nonnegative=True)
        return values


def resolve_stages(base: dict) -> list[StageConfig]:
    stages = base["train"]["stages"]
    _require(type(stages) is list and bool(stages), "train.stages", "expected nonempty list")
    result, names = [], set()
    previous_betas = base["train"]["optimizer"]["betas"]
    for i, raw in enumerate(stages):
        path = f"train.stages[{i}]"
        _known(raw, {"name", "updates", "reset_optimizer", "data", "loader", "compute", "train"}, path)
        name = raw.get("name")
        _require(type(name) is str and bool(name.strip()) and name not in names, path+".name", "expected unique nonempty name")
        names.add(name)
        u = _int(raw.get("updates"), path+".updates")
        reset = raw.get("reset_optimizer", base["train"]["reset_optimizer_default"])
        _require(type(reset) is bool, path+".reset_optimizer", "expected boolean")
        over = {k: v for k, v in raw.items() if k in ("data", "loader", "compute", "train")}
        template = DEFAULT_CONFIG
        if "data" in over:
            _check_patch(over["data"], {"num_points": template["data"]["num_points"]}, path+".data")
        for k in ("loader", "compute"):
            if k in over:
                _check_patch(over[k], template[k], path+"."+k)
        if "train" in over:
            _check_patch(over["train"], {k: template["train"][k] for k in STAGE_TRAIN_KEYS}, path+".train")
        effective = merge_config(base, over)
        _validate_runtime(effective)
        t = effective["train"]
        _require(set(t["freeze_modules"]) != set(MODULE_GROUPS), path+".train.freeze_modules", "all parameter groups frozen")
        betas = t["optimizer"]["betas"]
        if i and betas != previous_betas and not reset:
            raise ConfigError(f"{path}: AdamW betas change requires reset_optimizer")
        previous_betas = betas
        stage = StageConfig(name, i, u, reset, effective)
        _ = stage.effective_loss
        result.append(stage)
    return result


def _yaml_relative(path: Path, value: str) -> str:
    _require(type(value) is str and bool(value), str(path), "expected explicit nonempty path")
    return str((path.resolve().parent / value).resolve())


def load_training_config(path: str | Path, *, output: str | Path | None = None) -> dict:
    """Read base config and validate all stages; no DB or model is opened."""
    path = Path(path)
    raw = read_yaml(path)
    _check_patch(raw, DEFAULT_CONFIG, "config")
    # Require the data source and actual stage budget to be explicit. Do not
    # silently use a fixture or launch the example 10,000-update run.
    _require("database" in raw.get("data", {}), "data.database", "explicit database required")
    _require("stages" in raw.get("train", {}), "train.stages", "explicit stage budgets required")
    base = merge_config(DEFAULT_CONFIG, raw)
    base["model"], base["geometry"] = resolve_model_config(base["model"], base["geometry"])
    base["data"]["database"] = _yaml_relative(path, base["data"]["database"])
    base["train"]["output"] = (str(Path(output).resolve()) if output is not None
                               else _yaml_relative(path, base["train"]["output"]))
    _validate_runtime(base)
    resolve_stages(base)
    return base


def load_checkpoint_database(path: str | Path) -> Path:
    """External YAML for checkpoint evaluation only chooses a database."""
    path = Path(path)
    data = read_yaml(path).get("data")
    _require(type(data) is dict and "database" in data, "data.database", "explicit database required")
    return Path(_yaml_relative(path, data["database"]))


def load_json_evaluation_config(path: str | Path) -> dict:
    """Pure geometry evaluation does not parse model or training settings."""
    raw = read_yaml(path)
    rules = raw.get("evaluation", {})
    _check_patch(rules, DEFAULT_CONFIG["evaluation"], "evaluation")
    result = merge_config(DEFAULT_CONFIG["evaluation"], rules)
    _check_scalar_ranges(result, "evaluation")
    _real(result["sample_timeout_seconds"], "evaluation.sample_timeout_seconds", positive=True)
    return result


def inference_config(base: dict) -> dict:
    from .data import derive_seed
    return deepcopy({
        "model": base["model"], "geometry": base["geometry"],
        "data": {k: base["data"][k] for k in ("num_points", "sampling")},
        "sampling_seed": derive_seed(base["train"]["seed"], "space_sampling"),
        "compute": base["compute"], "amp": base["train"]["amp"],
        "infer": base["infer"], "runtime": base["runtime"],
    })


def evaluation_config(base: dict) -> dict:
    return deepcopy({"rules": base["evaluation"], "loader": base["loader"]})


def validate_checkpoint_configs(inference: dict, evaluation: dict) -> None:
    """Validate the complete schema-2 saved configs without filling missing fields.

    Only the documented inference fields are accepted. The default templates
    validate types/allowed overrides, not supply deployment-time defaults.
    """
    template = {
        "model": DEFAULT_CONFIG["model"], "geometry": DEFAULT_CONFIG["geometry"],
        "data": {k: DEFAULT_CONFIG["data"][k] for k in ("num_points", "sampling")},
        "sampling_seed": 0, "compute": DEFAULT_CONFIG["compute"],
        "amp": DEFAULT_CONFIG["train"]["amp"], "infer": DEFAULT_CONFIG["infer"],
        "runtime": DEFAULT_CONFIG["runtime"],
    }
    eval_template = {"rules": DEFAULT_CONFIG["evaluation"], "loader": DEFAULT_CONFIG["loader"]}

    def complete(value, expected, path):
        _check_patch(value, expected, path)
        # Sparse module-local GC overrides are intentionally retained by
        # resolve_model_config; empty override templates need not be expanded.
        _require(merge_config(expected, value) == value, path,
                 "saved configuration must be fully resolved")

    complete(inference, template, "inference_config")
    complete(evaluation, eval_template, "evaluation_config")
    resolve_model_config(inference["model"], inference["geometry"])
    _check_scalar_ranges(inference, "inference_config")
    _check_scalar_ranges(evaluation, "evaluation_config")
    _int(inference["sampling_seed"], "inference_config.sampling_seed", 0, MAX_SEED)
    _require(inference["amp"] in ("bf16", "fp32"), "inference_config.amp", "expected bf16/fp32")
    _require(inference["compute"]["knn_distance_mode"] in ("direct", "mm", "auto"),
             "inference_config.compute.knn_distance_mode", "expected direct/mm/auto")
    _require(inference["compute"]["matmul_precision"] in ("highest", "high", "medium"),
             "inference_config.compute.matmul_precision", "invalid PyTorch matmul precision")
    _real(evaluation["rules"]["sample_timeout_seconds"],
          "evaluation_config.rules.sample_timeout_seconds", positive=True)
