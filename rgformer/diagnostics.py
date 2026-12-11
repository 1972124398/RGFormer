"""Performance measurements of the existing training and deployment backends.

This is a separate diagnostic run, never a formal train/evaluation run. A
selected stage is started with fresh weights/optimizer/EMA, using its real
sampler, effective config and original LR schedule for a prefix of windows.
No diagnostic weights, best scores, alternate losses or plate limits exist.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
import math
import platform
import sys

import numpy as np
import scipy
import torch

from . import __version__
from .checkpoint import load_checkpoint_model
from .config import evaluation_config, inference_config, load_training_config
from .data import read_xyz
from .export import prepare_result_directory, write_json_result
from .evaluation import EvaluationAborted, EvaluationCancelled, evaluate_fixed
from .generation import (GenerationAttempt, generation_timeout_seconds,
                         validate_generation_overrides, deployment_generation_options)
from .measurement import Measurement, phase
from .device import execution_device
from .training import TrainingEngine, _stage_batches


def _environment():
    return {
        "rgformer": __version__, "python": sys.version.split()[0],
        "platform": platform.platform(), "torch": str(torch.__version__),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "torch_cpu_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }


def _device_info(device):
    info = {"device": str(device)}
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        info.update(name=p.name, capability=[p.major, p.minor],
                    total_memory_bytes=p.total_memory)
    return info


def _model_info(model):
    groups = {name: {
        "parameters": sum(p.numel() for p in module.parameters()),
        "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
    } for name, module in model.parameter_modules()}
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "buffer_bytes": sum(b.numel() * b.element_size() for b in model.buffers()),
        "groups": groups,
    }


@contextmanager
def _interval(report, name, device, *, profile_sdpa=False):
    """Publish partial host evidence on failure, without querying a bad GPU."""
    m = Measurement(device, profile_sdpa=profile_sdpa,
                    geometry_positions=report["measurement_contract"]["geometry_positions_requested"])
    row = {"name": name}
    report["measurements"].append(row)
    try:
        m.begin()
        with m.activate():
            yield m
        m.finish()
    finally:
        row.update(m.report())


@contextmanager
def _publish(output, mode, profile_sdpa, *, geometry_positions=False):
    output = prepare_result_directory(output, ("performance.json",))
    report = {
        "schema_version": 1, "mode": mode, "status": "running",
        "environment": {}, "measurements": [],
        "measurement_contract": {
            "profile_sdpa": profile_sdpa,
            "host_seconds": "host elapsed scope, includes launches, CPU work and waits",
            "device_stream_seconds": "CUDA event elapsed on the measured current stream, including possible idle/host gaps; not summed kernel time",
            "wall_seconds": "whole interval wall time including final device synchronization, if CUDA",
            "nested_intervals": "train.match includes cost construction, Hungarian and matched recompute; host/device and parent/child timings overlap and must not be summed",
            "cuda_memory": "PyTorch measured-device allocator bytes, baseline and peak; null for CPU-only intervals; excludes other devices and non-allocator memory",
            "train.decode": "one complete N+1 supervised rollout and prediction validity decision per sample; calls count rollouts, not individual steps",
            "infer.decode": "complete guarded decode loop, including logit read, ADD transfer, validation and snapshot; actual attempted steps and accepted plates are in generation",
            "match.cost_matrix": "complete detached cost construction including all blocking D2H, tile finiteness checks and host assembly",
            "training_rollouts": "completed validated ADD counts and N+1 actual decode steps, bounded guard blocks; no backward replay or per-step trace",
            "assignment_matrices": "completed solver input construction; exact FP32 costs widened to one host float64 matrix; bytes describe matrix payload, not host or solver peak",
            "sdpa_operator_events": "optional actual CPU dispatcher operator names/counts; first selected encode/backward scope and first actual decode step per interval, not a full-run trace or inference from backend flags",
            "geometry_encodings": "train/infer measurements only: one actual shared encoding from Stem through both unprojected memory banks (scope dual_memory); standalone levels calls use scope levels; encoding_ordinal is zero-based, draw_ordinal links to samples or is null; incomplete encodings retain completed evidence; excludes Decoder K/V projection and backward replay",
            "stem_layout": "accepted original CPU XYZ records including duplicates, organized CSR members, nonempty leaf size/radius ranges and logical tensor payload bytes (not process memory or allocator peaks)",
            "point_aggregation": "rows from actual successful forward point-feature block merges, actual block count and maximum block size; excludes backward replay; null until finite reduction completes",
            "levels": "actual valid output Token counts and capacity at Stem and every Encoder stage, including zero-depth and equal-capacity stages; compression describes the full-member map consumed by a completed weighted transition, not GC edge counts",
            "geometry_positions_requested": geometry_positions,
            "observation_memory": "actual completed fine/coarse slices of the fused bank, designated source stage, valid counts, finite XYZ bounds (min/max) and nonfinite position counts; positions are learned centroids or unchanged real source coordinates, not source identities",
            "structure_memory": "actual initial state (layer_index null) and each completed layer's updated continuous reference state, valid counts and finite XYZ bounds (min/max); output records actual feature shape/valid counts after output norm and references the final state; no inferred collapse diagnosis or feature arrays",
            "positions": "opt-in valid Token slots and actual normalized XYZ; only Stem/Encoder include real source/input row identities, which identify original anchors, not learned centroids or all members; observation slots are absolute within the combined bank; structure slots are latent queries with no original row identity, may leave observation bounds; nonfinite memory coordinate components are null; no raw cloud, feature arrays or padded rows",
            "neighborhoods": "train/infer measurements only: per-object actual newly prepared GC scale keys, valid-anchor count distributions before/after the global radius, zero-distance edges and distance/RMS ranges; draw_ordinal is zero-based within the interval, null without a draw; encoding_ordinal and first_consumer identify first preparation inside Stem/Encoder, null outside it; a shared scale can serve later levels; no density-based model decisions",
            "instrumentation": "coarse events, compact geometry/neighborhood summaries, optional positions and profiler perturb elapsed time; compare like settings; generation guard uses actual instrumented wall time",
        },
    }
    try:
        report["environment"] = _environment()
        yield report
        if report["status"] == "running":
            report["status"] = "completed"
    except BaseException as exc:
        report.update(status="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error_type=type(exc).__name__, error_message=str(exc),
                      error_notes=list(getattr(exc, "__notes__", ())))
        try:
            write_json_result(output / "performance.json", report)
        except BaseException as write_error:
            exc.add_note(f"diagnostic report publication also failed: {write_error!r}")
        raise
    else:
        write_json_result(output / "performance.json", report)


def _generation(report, model, device, cfg, scan, *, threshold=None,
                timeout_seconds=None, profile_sdpa=False, cancelled=None):
    threshold, timeout = deployment_generation_options(
        cfg, eos_threshold=threshold, timeout_seconds=timeout_seconds)
    info = report["generation"] = {
        "input": str(Path(scan).resolve()), "amp": cfg["amp"],
        "eos_threshold": float(threshold), "timeout_seconds": timeout,
        "config": cfg, "termination": None, "eos_diagnostics": None,
    }
    if cancelled is not None and cancelled():
        raise KeyboardInterrupt("diagnostic cancelled before input reading")
    with _interval(report, "inference_input", device):
        with phase("infer.input_prepare", device_time=False):
            xyz = read_xyz(scan)
            info["input_points"] = int(xyz.shape[0])
    with _interval(report, "autonomous_generation", device, profile_sdpa=profile_sdpa):
        attempt = GenerationAttempt()
        try:
            attempt.run(model, xyz, cfg, eos_threshold=threshold,
                        timeout_seconds=timeout, cancelled=cancelled,
                        propagate_session_failure=True)
        finally:
            result = attempt.result
            if result is not None:
                info.update(
                    termination=result.termination, normal_eos=result.normal_eos,
                    elapsed_seconds=result.elapsed_seconds, decode_steps=result.decode_steps,
                    eos_diagnostics=result.eos_record(),
                    accepted_plates=result.plate_count, recoverable=result.recoverable,
                    error_type=result.error_type, error_message=result.error_message,
                    **attempt.diagnostic,
                )
            del result, attempt, xyz  # no accepted geometry or caches in the report
        if info["termination"] == "cancelled":
            raise KeyboardInterrupt(info["error_message"])
        if not info["recoverable"]:
            # Avoid synchronizing/collecting allocator peaks from an unsafe
            # execution context. The original generation diagnosis is retained.
            raise RuntimeError(f"generation aborted: {info['error_type']}: {info['error_message']}")
    if not info["normal_eos"]:
        report["status"] = "generation_failed"


def run_training_diagnostic(*, config: Path, output: Path, stage_index=0,
                            updates=1, device=None, ema_device=None,
                            skip_generation=False, infer_sample_index=None,
                            timeout_seconds=None, profile_sdpa=False,
                            geometry_positions=False):
    """One fresh, bounded training diagnostic plus optional raw inference.

    `updates` is a diagnostic prefix of the selected stage, NOT a generation
    limit or a changed stage LR budget. A later stage is intentionally not an
    inherited state; this fact is written into the report.
    """
    with _publish(output, "training", profile_sdpa,
                  geometry_positions=geometry_positions) as report:
        base = load_training_config(
            config, device=None if device is None else str(device),
            ema_device=None if ema_device is None else str(ema_device))
        if skip_generation and (infer_sample_index is not None or timeout_seconds is not None):
            raise ValueError("generation options require generation to be enabled")
        generation_timeout_seconds(timeout_seconds)
        engine = TrainingEngine(base)
        if type(stage_index) is not int or not 0 <= stage_index < len(engine.stages):
            raise ValueError("stage_index must select an existing zero-based stage")
        stage = engine.stages[stage_index]
        if type(updates) is not int or not 1 <= updates <= stage.updates:
            raise ValueError("updates must be a positive prefix of the configured stage budget")
        report.update(
            config_path=str(Path(config).resolve()), base_config=deepcopy(base),
            stage_config=deepcopy(stage.config), stage_index=stage.index,
            stage=stage.name, original_stage_updates=stage.updates,
            requested_updates=updates, requested_draws=updates *
            stage.config["train"]["batch_size"] * stage.config["train"]["accum_steps"],
            fresh_diagnostic_state=True, effective_loss=stage.effective_loss,
            generation_requested=not skip_generation, completed_updates=[],
        )
        target = engine._resolve_device()
        report["execution_device"] = _device_info(target)
        with engine._run_resources():
            try:
                with _interval(report, "training_setup", target):
                    engine._initialize(device=target)
                    engine._begin_stage(stage, fresh_diagnostic=True)
                    report.update(
                        model=_model_info(engine.model), h0=engine.h0,
                        database_id=engine.index.metadata.database_id,
                        database_samples=len(engine.index),
                        ema_device=str(engine.ema.device) if engine.ema is not None else None,
                    )
                # Bound worker prefetch to the requested prefix, but keep the
                # original stage on the engine for LR and effective settings.
                prefix = replace(stage, updates=updates)
                last_index = None
                with ExitStack() as stack:
                    # Worker startup/teardown are host-only measurements;
                    # do not reset CUDA peaks or synchronize for these scopes.
                    with _interval(report, "training_loader_start", torch.device("cpu")):
                        batches = stack.enter_context(
                            _stage_batches(engine.index, prefix, draw_cursor=engine._draw_cursor))
                    for i in range(updates):
                        with _interval(report, f"training_update_{i+1}", target,
                                       profile_sdpa=profile_sdpa and i == 0) as m:
                            record = engine._window(batches)
                            report["completed_updates"].append(asdict(record))
                            last_index = m.samples[-1]["sample_index"]
                    with _interval(report, "training_loader_close", torch.device("cpu")):
                        stack.close()
                    del batches
                if not skip_generation:
                    selected = last_index if infer_sample_index is None else infer_sample_index
                    record = engine.index.lookup(selected)
                    report["generation_source"] = {
                        "sample_index": record.sample_index, "sample_id": record.sample_id,
                        "weights_kind": "fresh_diagnostic_raw_after_updates",
                    }
                    # No training graphs or optimizer/EMA tensors are needed
                    # for deployment. Reserved allocator cache may remain;
                    # baseline allocated/reserved bytes make that explicit.
                    engine.optimizer = None
                    engine.ema = None
                    engine.index.close()
                    _generation(report, engine.model, target, inference_config(base),
                                record.scan, timeout_seconds=timeout_seconds,
                                profile_sdpa=profile_sdpa)
            finally:
                report["progress"] = asdict(engine.progress)
    return report


def _learning_window(updates):
    """Describe actual completed update records, without another model forward.

    Loss and matched errors describe the supervised N+1 rollout BEFORE
    each optimizer step; the autonomous observation is AFTER the last step.
    These are equal-update means of the already reduced window metrics.
    """
    if not updates:
        return None
    first, last = updates[0], updates[-1]
    count = len(updates)
    return {
        "first_update": first["global_update"],
        "last_update": last["global_update"],
        "update_count": count,
        "mean_metrics": {
            name: math.fsum(u["metrics"][name] for u in updates) / count
            for name in first["metrics"]
        },
        "last_metrics": dict(last["metrics"]),
        "grad_norm_min": min(u["grad_norm"] for u in updates),
        "grad_norm_max": max(u["grad_norm"] for u in updates),
        "last_grad_norm": last["grad_norm"],
        "last_grad_tensor_count": last["grad_tensor_count"],
        "last_trainable_tensor_count": last["trainable_tensor_count"],
        "last_base_lr": last["base_lr"],
    }


def _learning_summary(report):
    """Evidence only: no convergence threshold, early stopping or best ranking."""
    updates = report["completed_updates"]
    observations = report["observations"]
    any_eos = [o["global_update"] for o in observations
               if o["metrics"]["nonempty_completion_count"] > 0]
    all_eos = [o["global_update"] for o in observations
               if o["metrics"]["nonempty_completion_count"] == o["metrics"]["sample_count"]]

    def endpoint(record):
        return {
            "global_update": record["global_update"],
            "metrics": dict(record["metrics"]),
            "grad_norm": record["grad_norm"],
            "grad_tensor_count": record["grad_tensor_count"],
            "trainable_tensor_count": record["trainable_tensor_count"],
            "base_lr": record["base_lr"],
        }

    # Track each fixed identity independently: a strong result on one object
    # must not conceal a timeout, empty EOS or wrong count on another.
    by_sample = []
    source = report.get("evaluation_source")
    if source is not None:
        for position, (index, ident) in enumerate(zip(
                source["sample_indices"], source["sample_ids"])):
            observed = []
            last = None
            for observation in observations:
                row = observation["samples"][position]
                last = row
                if (row["termination"] == "eos" and row["geometry_status"] == "scored"
                        and row["prediction_count"] is not None and row["prediction_count"] > 0):
                    observed.append(observation["global_update"])
            by_sample.append({
                "sample_index": index, "sample_id": ident,
                "observed_nonempty_eos_updates": observed,
                "first_observed_scored_nonempty_eos_update": observed[0] if observed else None,
                "last_observation": last,
            })

    return {
        "completed_update_records": len(updates),
        "first_training_update": endpoint(updates[0]) if updates else None,
        "last_training_update": endpoint(updates[-1]) if updates else None,
        # Backward-compatible keys: for S=1, any and all are identical.
        "observed_nonempty_eos_updates": any_eos,
        "first_observed_scored_nonempty_eos_update": any_eos[0] if any_eos else None,
        "observed_all_nonempty_eos_updates": all_eos,
        "first_observed_all_nonempty_eos_update": all_eos[0] if all_eos else None,
        "per_sample": by_sample,
        "last_completed_observation_update": (
            observations[-1]["global_update"] if observations else None),
        # A failed/cancelled observation must not make a previous geometry
        # score look like an evaluation of later, unevaluated weights.
        "updates_after_last_completed_observation": (
            sum(u["global_update"] > observations[-1]["global_update"]
                for u in updates) if observations else len(updates)),
    }


def run_learning_diagnostic(*, config: Path, output: Path, device=None,
                            ema_device=None, on_observation=None):
    """Observe raw learning on an independent 1–3 object paired snapshot.

    The full configured training run uses TrainingEngine.run, its normal
    stage/update schedule and evaluation callbacks. The existing fixed
    evaluator measures raw weights before training and at each scheduled
    evaluation (including the stage end). An empty EOS, timeout or other
    recoverable sample failure is a measured outcome, never scored as a
    successful nonempty generation. No weights or formal best are written.
    `on_observation`, if provided, receives each completed observation for
    live reporting; it neither controls training nor changes EOS decisions.
    """
    with _publish(output, "small_snapshot_learning", False) as report:
        base = load_training_config(
            config, device=None if device is None else str(device),
            ema_device=None if ema_device is None else str(ema_device))
        # This diagnostic measures memorization of the same 1–3 objects, not
        # generalization. A separate validation set belongs to formal training.
        if base["data"]["validation_database"] is not None:
            raise ValueError("learning diagnostic requires data.validation_database: null; "
                             "use formal training for independent validation")
        # Every update is needed to observe the learning curve. This is a
        # diagnostic logging override only, not a model or training rule.
        base["train"]["log_every_updates"] = 1
        base["evaluation"]["use_ema"] = False
        for stage in base["train"]["stages"]:
            if "train" in stage:
                stage["train"]["log_every_updates"] = 1
        engine = TrainingEngine(base)
        inference = inference_config(engine.base_config)
        evaluation = evaluation_config(engine.base_config)
        # The diagnostic always observes raw, even with an enabled shadow.
        report.update(config_path=str(Path(config).resolve()),
                      base_config=deepcopy(engine.base_config),
                      evaluation_rules=deepcopy(evaluation["rules"]),
                      weights_kind="raw", evaluation_purpose="diagnostic",
                      formal_best_eligible=False, completed_updates=[], observations=[],
                      learning_metric_contract={
                          "training_window": "actual update records since the previous completed observation; null before training",
                          "loss_and_matched_errors": "pre-AdamW N+1 supervision on self-predicted ADDs; errors use the selected Hungarian pairs and D4 corners, not autonomous generation",
                          "relative_errors": "per matched plate: mean corner distance / reference full midplane diagonal; absolute thickness error / reference thickness or run h0; dimensionless ratios, no denominator floor",
                          "mean_metrics": "equal-update means of the existing sample-averaged window metrics",
                          "grad_norm": "native finite global L2 after actual-sample averaging, before clipping",
                          "gradient_counts": "optimizer-owned trainable tensors with grad not None / all trainable tensors; zero-valued gradients count, not a nonzero-element test",
                          "observations": "post-update raw autonomous fixed evaluation; failed prefixes are not scored, empty EOS is not a nonempty completion",
                          "learning_summary": "any/all scored nonempty EOS observations and per-sample evidence, not a convergence verdict or a formal best",
                      })
        if on_observation is not None and not callable(on_observation):
            raise TypeError("on_observation must be callable")

        observed_update_records = 0

        def observe(update, stage_index):
            nonlocal observed_update_records
            try:
                result = evaluate_fixed(
                    engine.model, engine.evaluation_index, engine.evaluation_source,
                    inference, evaluation, device=engine.device, weights_kind="raw",
                    purpose="diagnostic")
            except (EvaluationAborted, EvaluationCancelled) as exc:
                # Incomplete fixed evaluation is evidence, not a score.
                report["failed_observation"] = {
                    "global_update": update, "stage_index": stage_index,
                    "source": exc.source, "samples": list(exc.samples),
                    "error_type": type(exc).__name__, "error": str(exc),
                }
                raise
            window = report["completed_updates"][observed_update_records:]
            observation = {
                "global_update": update, "stage_index": stage_index,
                **{key: value for key, value in vars(result).items() if key != "execution"},
                "training_window": _learning_window(window),
            }
            report["observations"].append(observation)
            observed_update_records = len(report["completed_updates"])
            if on_observation is not None:
                on_observation(observation)

        def on_event(event):
            kind = event["event"]
            if kind == "run_start":
                count = len(engine.index)
                if not 1 <= count <= 3:
                    raise ValueError("learning diagnostic requires an independent 1–3 object snapshot")
                if engine.evaluation_source["actual_count"] != count:
                    raise ValueError("learning diagnostic requires evaluation.sample_count >= snapshot size")
                if count == 1:
                    report["mode"] = "single_sample_learning"  # preserve S=1 reports
                report.update(
                    database_samples=count,
                    execution_device=_device_info(engine.device),
                    model=_model_info(engine.model), h0=engine.h0,
                    database_id=engine.index.metadata.database_id,
                    evaluation_source=deepcopy(engine.evaluation_source),
                    ema_device=str(engine.ema.device) if engine.ema is not None else None)
                observe(0, -1)
            elif kind == "update":
                report["completed_updates"].append(event)

        def on_evaluation(current, record):
            observe(record.global_update, record.stage_index)

        try:
            engine.run(on_evaluation=on_evaluation, on_event=on_event)
        finally:
            report["progress"] = asdict(engine.progress)
            report["training_status"] = engine.status
            report["learning_summary"] = _learning_summary(report)
    return report


def run_inference_diagnostic(*, checkpoint: Path, input_path: Path, output: Path,
                             weights=None, device="cuda:0", eos_threshold=None,
                             timeout_seconds=None, profile_sdpa=False,
                             geometry_positions=False, cancelled=None):
    """Strict real checkpoint deployment measurement, without a database."""
    with _publish(output, "inference", profile_sdpa,
                  geometry_positions=geometry_positions) as report:
        report.update(checkpoint=str(Path(checkpoint).resolve()),
                      input=str(Path(input_path).resolve()), requested_weights=weights)
        validate_generation_overrides(eos_threshold, timeout_seconds, cancelled)
        if cancelled is not None and cancelled():
            raise KeyboardInterrupt("diagnostic cancelled before checkpoint loading")
        target = execution_device(device)
        report["execution_device"] = _device_info(target)
        with _interval(report, "checkpoint_load", target):
            loaded = load_checkpoint_model(checkpoint, weights=weights, device=target)
            report.update(loaded.provenance())
            report.update(model=_model_info(loaded.model),
                          checkpoint_run_id=loaded.metadata["run_id"],
                          checkpoint_global_update=loaded.metadata["global_update"])
        _generation(report, loaded.model, loaded.device, loaded.inference_config,
                    input_path, threshold=eos_threshold, timeout_seconds=timeout_seconds,
                    profile_sdpa=profile_sdpa, cancelled=cancelled)
    return report
