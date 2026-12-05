"""Independent deployment: saved weights + normalized XYZ inputs.

No training YAML, database, reference geometry, h0, or alternate generator.
Only accepted CPU snapshots enter prediction exports, even on failure.
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
from dataclasses import replace
import math
from pathlib import Path
from time import perf_counter

import torch

from .checkpoint import load_checkpoint_model
from .data import DataError, read_xyz
from .export import (_stage_xyz_ply, reserve_batch_inference_directory,
                     reserve_inference_directory,
                     write_inference_geometry_exports, write_json_result)
from .generation import (GenerationResult, eos_logit_threshold, generate,
                         generation_session, sample_inference_input)
from .runtime_errors import classify_execution_error


def _timeout(value):
    if value is None:
        return None
    if type(value) not in (int, float):
        raise ValueError("timeout_seconds must be a finite positive number")
    try:
        seconds = float(value)
    except OverflowError as exc:
        raise ValueError("timeout_seconds must be a finite positive number") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("timeout_seconds must be a finite positive number")
    return seconds


def _failed_execution(exc, phase, device, result):
    """Describe a failure outside the shared generator without losing its prefix."""
    termination, recoverable = classify_execution_error(
        exc, torch.device("cpu") if phase == "sampling" else device)
    error_type = type(exc).__name__
    error_message = str(exc) or error_type
    notes = list(getattr(exc, "__notes__", ()))
    diagnostic = {"failure_phase": phase}
    if notes:
        diagnostic["error_notes"] = notes
    if phase in ("runtime_setup", "runtime_restore"):
        recoverable = False
    if result is None:
        result = GenerationResult((), termination, 0.0, 0,
                                  error_type, error_message, recoverable)
    else:
        diagnostic["previous_generation_termination"] = result.termination
        if phase == "runtime_restore":
            diagnostic["runtime_restore_error"] = {
                "error_type": error_type, "error_message": error_message,
                "error_notes": notes,
            }
            # A failed restore cannot turn a failure into EOS or hide an
            # existing cancellation. A new cancellation also takes priority.
            if not result.normal_eos and (termination != "cancelled"
                                          or result.termination == "cancelled"):
                termination = result.termination
                error_type = result.error_type
                error_message = ((result.error_message or termination)
                                 + f"; runtime restoration also failed: {error_message}")
        result = replace(result, termination=termination, error_type=error_type,
                         error_message=error_message, recoverable=recoverable)
    return result, diagnostic


def _validate_options(eos_threshold, timeout_seconds, cancelled):
    if eos_threshold is not None:
        eos_logit_threshold(eos_threshold)
    timeout = _timeout(timeout_seconds)
    if cancelled is not None and not callable(cancelled):
        raise TypeError("cancelled must be a callable or None")
    return timeout


def _effective_options(loaded, eos_threshold, timeout):
    cfg = loaded.inference_config
    threshold = float(cfg["infer"]["eos_threshold"] if eos_threshold is None
                      else eos_threshold)
    if timeout is None:
        timeout = _timeout(cfg["runtime"]["sample_timeout_seconds"])
    return threshold, timeout


def _prepare_inference(loaded, input_path, output, threshold, timeout, cancelled,
                       stack, read_scan):
    """Generate one object; keep only CPU plates, provenance and staged input PLY.

    The stack owns the unpublished input PLY. The original scan is released
    before generation, and the per-object device tensors/cache are released
    before geometry publication. No decode state is shared across objects.
    """
    cfg = loaded.inference_config
    options = cfg["infer"]
    xyz = read_scan(input_path)
    input_point_count = len(xyz)

    # Stage from the exact same scan used for sampling, before releasing
    # it. A failed input export is an I/O error, not a model termination.
    publish_input = stack.enter_context(
        _stage_xyz_ply(output / "input_xyz.ply", xyz)
        if options["export_input_xyz"] else nullcontext())
    sample = points = mask = result = None
    sampled_count = None
    phase = "sampling"
    try:
        try:
            sample = sample_inference_input(xyz, cfg)
            sampled_count = int(sample.mask.sum().item())
        finally:
            # The sampler owns an independent fixed-capacity bank.
            del xyz
        phase = "runtime_setup"
        with generation_session(loaded.model, cfg):
            phase = "device_transfer"
            points = sample.points.unsqueeze(0).to(loaded.device)
            mask = sample.mask.unsqueeze(0).to(loaded.device)
            phase = "generation"
            result = generate(loaded.model, points, mask, amp=cfg["amp"],
                              eos_threshold=threshold, timeout_seconds=timeout,
                              cancelled=cancelled)
            phase = "runtime_restore"
    except (Exception, KeyboardInterrupt) as exc:
        result, diagnostic = _failed_execution(exc, phase, loaded.device, result)
    else:
        diagnostic = {"failure_phase": None if result.normal_eos else "generation"}

    meta = loaded.metadata
    record = {
        "checkpoint": str(loaded.checkpoint),
        "checkpoint_type": meta["checkpoint_type"],
        "run_id": meta["run_id"], "weights_kind": loaded.weights_kind,
        "stage": meta["stage"], "stage_index": meta["stage_index"],
        "global_update": meta["global_update"], "stage_update": meta["stage_update"],
        "input": str(Path(input_path).resolve()),
        "input_point_count": input_point_count,
        "sampled_point_count": sampled_count,
        "amp": cfg["amp"], "device": str(loaded.device),
        "eos_threshold": threshold, "timeout_seconds": timeout,
        "runtime": {"sample_timeout_seconds": timeout},
        "export_options": {k: options[k] for k in
                           ("export_midplanes", "export_input_xyz", "color_by_patch")},
        "elapsed_seconds": result.elapsed_seconds,
        "decode_steps": result.decode_steps,
        "plate_count": result.plate_count, "termination": result.termination,
        "error_type": result.error_type, "error_message": result.error_message,
        "recoverable": result.recoverable, **diagnostic,
    }
    return result, record, publish_input


def _publish_inference(output, result, record, publish_input):
    options = record["export_options"]
    write_inference_geometry_exports(
        output / "patches.json", output / "model.ply", result.plates,
        result.termination,
        midplanes_path=(output / "midplanes.ply"
                        if options["export_midplanes"] else None),
        color_by_patch=options["color_by_patch"],
    )
    if publish_input is not None:
        publish_input()
    write_json_result(output / "run.json", record)


def run_inference(*, checkpoint: Path, input_path: Path, output: Path,
                  weights: str | None = None, eos_threshold: float | None = None,
                  timeout_seconds: float | None = None,
                  device: str | torch.device = "cuda:0", cancelled=None) -> GenerationResult:
    """Load, sample, generate and publish one object (default CUDA:0).

    Invalid setup/read/export errors propagate. Execution failures after a
    valid model and input produce diagnostic exports of the accepted prefix.
    Optional input PLY contains the entire original scan, not sampled points.
    run.json is the last publication; no existing result is overwritten.
    """
    with reserve_inference_directory(output) as output, ExitStack() as stack:
        timeout = _validate_options(eos_threshold, timeout_seconds, cancelled)
        loaded = load_checkpoint_model(checkpoint, weights=weights, device=device)
        threshold, timeout = _effective_options(loaded, eos_threshold, timeout)
        result, record, publish_input = _prepare_inference(
            loaded, input_path, output, threshold, timeout, cancelled, stack, read_xyz)
        # Preserve the single-object memory lifetime: release the model
        # before promoting the accepted CPU geometry in bounded chunks.
        del loaded
        _publish_inference(output, result, record, publish_input)
        return result


class _InvalidBatchInput(Exception):
    """Only a DataError from the strict input reader, not an export failure."""


def _read_batch_scan(path):
    try:
        return read_xyz(path)
    except DataError as exc:
        raise _InvalidBatchInput(str(exc)) from exc


def _batch_error(exc):
    return {"error_type": type(exc).__name__, "error_message": str(exc) or type(exc).__name__,
            "error_notes": list(getattr(exc, "__notes__", ()))}


def run_batch_inference(*, checkpoint: Path, input_dir: Path, output: Path,
                        weights: str | None = None, eos_threshold: float | None = None,
                        timeout_seconds: float | None = None,
                        device: str | torch.device = "cuda:0", cancelled=None) -> dict:
    """Deploy a single checkpoint over direct TXT children in deterministic order.

    The output root must be empty. Numbered child directories avoid name
    collisions across platforms; batch.json maps each input to its own
    normal deployment outputs. Process one scan at a time. Invalid input
    and recoverable generation failures stay explicit; cancellation,
    unsafe execution or publication failure stops further model work.
    """
    started = perf_counter()
    timeout = _validate_options(eos_threshold, timeout_seconds, cancelled)
    input_dir = Path(input_dir).resolve(strict=True)
    if not input_dir.is_dir():
        raise NotADirectoryError(str(input_dir))
    paths = sorted(
        (path for path in input_dir.iterdir()
         if path.suffix.lower() == ".txt" and path.is_file()),
        key=lambda path: (path.name.casefold(), path.name))
    if not paths:
        raise ValueError(f"no TXT scan files in {input_dir}")

    with reserve_batch_inference_directory(output) as output:
        loaded = load_checkpoint_model(checkpoint, weights=weights, device=device)
        threshold, timeout = _effective_options(loaded, eos_threshold, timeout)
        meta = loaded.metadata
        rows = [{"input": str(path), "output": f"{i:06d}", "status": "not_attempted",
                 "run_json": None, "termination": None, "plate_count": None}
                for i, path in enumerate(paths, start=1)]
        status = "completed"
        failure = None
        active = None
        result = record = publish_input = None
        try:
            for path, row in zip(paths, rows):
                if cancelled is not None and cancelled():
                    status = "cancelled"
                    failure = {"error_type": None, "error_message": "batch cancelled before next scan"}
                    break
                active = row
                row["status"] = "running"
                item_output = output / row["output"]
                # Do not adopt even an empty directory created by a competitor.
                item_output.mkdir(exist_ok=False)
                try:
                    with reserve_inference_directory(item_output) as item_output, ExitStack() as stack:
                        result, record, publish_input = _prepare_inference(
                            loaded, path, item_output, threshold, timeout, cancelled,
                            stack, _read_batch_scan)
                        _publish_inference(item_output, result, record, publish_input)
                        row.update(
                            status="eos" if result.normal_eos else "generation_failed",
                            run_json=f"{row['output']}/run.json",
                            termination=result.termination, plate_count=result.plate_count,
                            decode_steps=result.decode_steps, elapsed_seconds=result.elapsed_seconds,
                            recoverable=result.recoverable, error_type=result.error_type,
                            error_message=result.error_message)
                except _InvalidBatchInput as exc:
                    row.update(status="input_error", **_batch_error(exc.__cause__))
                    active = None
                    continue
                stop = result.termination == "cancelled" or not result.recoverable
                if stop:
                    status = "cancelled" if result.termination == "cancelled" else "aborted"
                    failure = {"error_type": result.error_type, "error_message": result.error_message}
                # No per-object tensors or accepted plate snapshots in the
                # summary; release before reading or encoding the next scan.
                result = record = publish_input = None
                active = None
                if stop:
                    break
        except (Exception, KeyboardInterrupt) as exc:
            status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "aborted"
            failure = _batch_error(exc)
            if active is not None and active["status"] == "running":
                active.update(status=status, **failure)

        finally:
            result = record = publish_input = None

        report = {
            "checkpoint": str(loaded.checkpoint), "checkpoint_type": meta["checkpoint_type"],
            "run_id": meta["run_id"], "weights_kind": loaded.weights_kind,
            "stage": meta["stage"], "stage_index": meta["stage_index"],
            "global_update": meta["global_update"], "stage_update": meta["stage_update"],
            "input_dir": str(input_dir), "device": str(loaded.device),
            "amp": loaded.inference_config["amp"], "eos_threshold": threshold,
            "timeout_seconds": timeout, "status": status, "failure": failure,
            "sample_count": len(rows), "attempted_count": sum(r["status"] != "not_attempted" for r in rows),
            "eos_count": sum(r["status"] == "eos" for r in rows),
            "nonempty_eos_count": sum(r["status"] == "eos" and r["plate_count"] > 0
                                      for r in rows),
            "failed_count": sum(r["status"] not in ("eos", "not_attempted") for r in rows),
            "not_attempted_count": sum(r["status"] == "not_attempted" for r in rows),
            "samples": rows, "wall_seconds": perf_counter() - started,
        }
        del loaded
        write_json_result(output / "batch.json", report)
        return report
