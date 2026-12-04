"""Independent deployment: saved weights + one normalized XYZ input.

No training YAML, database, reference geometry, h0, or alternate generator.
Only accepted CPU snapshots enter prediction exports, even on failure.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import math
from pathlib import Path

import torch

from .checkpoint import load_checkpoint_model
from .data import read_xyz
from .export import (_stage_xyz_ply, reserve_inference_directory,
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


def run_inference(*, checkpoint: Path, input_path: Path, output: Path,
                  weights: str | None = None, eos_threshold: float | None = None,
                  timeout_seconds: float | None = None,
                  device: str | torch.device = "cuda:0", cancelled=None) -> GenerationResult:
    """Load, sample, generate and publish one object (CLI uses CUDA:0).

    Invalid setup/read/export errors propagate. Execution failures after a
    valid model and input produce diagnostic exports of the accepted prefix.
    Optional input PLY contains the entire original scan, not sampled points.
    run.json is the last publication; no existing result is overwritten.
    """
    with reserve_inference_directory(output) as output:
        if eos_threshold is not None:
            eos_logit_threshold(eos_threshold)
        timeout = _timeout(timeout_seconds)
        if cancelled is not None and not callable(cancelled):
            raise TypeError("cancelled must be a callable or None")

        loaded = load_checkpoint_model(checkpoint, weights=weights, device=device)
        cfg = loaded.inference_config
        options = cfg["infer"]
        threshold = float(options["eos_threshold"] if eos_threshold is None
                          else eos_threshold)
        if timeout is None:
            timeout = _timeout(cfg["runtime"]["sample_timeout_seconds"])
        xyz = read_xyz(input_path)
        input_point_count = len(xyz)

        # Stage from the exact same scan used for sampling, before releasing
        # it. A failed input export is an I/O error, not a model termination.
        with (_stage_xyz_ply(output / "input_xyz.ply", xyz)
              if options["export_input_xyz"] else nullcontext()) as publish_input:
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
            # No more device work: release the model and sampled input before
            # promoting accepted CPU snapshots in bounded export chunks.
            del loaded, points, mask, sample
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
            return result
