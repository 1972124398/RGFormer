"""Independent deployment adapter: saved weights + one normalized XYZ input.

No training YAML, database, reference geometry, h0, or alternate generator.
Only CPU accepted snapshots are used for export, including failed generations.
"""
from __future__ import annotations

from contextlib import nullcontext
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


def run_inference(*, checkpoint: Path, input_path: Path, output: Path,
                  weights: str | None = None, eos_threshold: float | None = None,
                  timeout_seconds: float | None = None,
                  device: str | torch.device = "cuda:0", cancelled=None) -> GenerationResult:
    """Generate one object and publish its result; CLI uses CUDA:0.

    The explicit device argument exists for in-process CPU diagnostics only.
    Setup/read/serialization errors propagate; a returned non-EOS result is
    still a failed generation, with its accepted finite plates exported.
    The optional full input PLY is prepared privately before generation;
    its final name is still published after prediction geometry.
    run.json is written last so it cannot claim a completed export before the
    requested geometry files have been written. No file is overwritten.
    """
    # Claim the entire inference namespace before expensive model/input
    # loading; a competing invocation cannot run an unusable generation.
    # Hold it through run.json (the final completion record), also for
    # diagnostic exports and every exceptional exit.
    with reserve_inference_directory(output) as reserved:
        return _run_reserved_inference(
            checkpoint=checkpoint, input_path=input_path, output=reserved,
            weights=weights, eos_threshold=eos_threshold,
            timeout_seconds=timeout_seconds, device=device, cancelled=cancelled)


def _run_reserved_inference(*, checkpoint: Path, input_path: Path, output: Path,
                            weights: str | None, eos_threshold: float | None,
                            timeout_seconds: float | None,
                            device: str | torch.device, cancelled) -> GenerationResult:
    """Execute one deployment while the caller owns its result namespace."""
    if eos_threshold is not None:
        eos_logit_threshold(eos_threshold)
    _timeout(timeout_seconds)
    if cancelled is not None and not callable(cancelled):
        raise TypeError("cancelled must be a callable or None")

    loaded = load_checkpoint_model(checkpoint, weights=weights, device=device)
    cfg = loaded.inference_config
    options = cfg["infer"]
    threshold = options["eos_threshold"] if eos_threshold is None else eos_threshold
    threshold = float(threshold)
    timeout = _timeout(cfg["runtime"]["sample_timeout_seconds"]
                       if timeout_seconds is None else timeout_seconds)
    xyz = read_xyz(input_path)
    input_point_count = len(xyz)
    # Stage from the SAME strictly read scan, not from a second TXT read
    # after generation. No public result is visible yet. An input PLY write
    # failure is a serialization/setup failure (not a generation failure);
    # stop before the model runs. The private file is cleaned if later
    # prediction/metadata publication fails or the invocation is interrupted.
    with (_stage_xyz_ply(output / "input_xyz.ply", xyz)
          if options["export_input_xyz"] else nullcontext()) as publish_input:
        sample = points = mask = None
        result = None
        sampled_count = None
        failure_phase = None
        phase = "sampling"
        previous_termination = None
        restore_error = None
        error_notes = []
        try:
            try:
                sample = sample_inference_input(xyz, cfg)
                sampled_count = int(sample.mask.sum().item())
            finally:
                # spatial_sample returns an independent fixed-capacity point
                # bank. Neither generation nor its CPU exports need the full
                # scan now, including when the optional input PLY is disabled.
                del xyz
            phase = "runtime_setup"
            # Shared generator owns the timed single-sample encode/decode,
            # inference mode, AMP, cooperative guard and failure classification.
            # Input sampling/transfer and CPU export are outside its timer.
            with generation_session(loaded.model, cfg):
                phase = "device_transfer"
                points = sample.points.unsqueeze(0).to(loaded.device)
                mask = sample.mask.unsqueeze(0).to(loaded.device)
                phase = "generation"
                result = generate(loaded.model, points, mask, amp=cfg["amp"],
                                  eos_threshold=threshold, timeout_seconds=timeout,
                                  cancelled=cancelled)
                phase = "runtime_restore"
            if not result.normal_eos:
                failure_phase = "generation"
        except (Exception, KeyboardInterrupt) as exc:
            # Setup after a valid model/input may fail before the timed generator,
            # or its enclosing runtime scope may fail after generation. Preserve
            # any already accepted CPU snapshots; never claim a normal result.
            # CPU input preparation must not be classified as a CUDA failure.
            error_device = torch.device("cpu") if phase == "sampling" else loaded.device
            termination, recoverable = classify_execution_error(exc, error_device)
            failure_phase = phase
            error_notes = list(getattr(exc, "__notes__", ()))
            previous_termination = None if result is None else result.termination
            error_type, error_message = type(exc).__name__, str(exc) or type(exc).__name__
            if phase in ("runtime_setup", "runtime_restore"):
                # A failure of the execution scope itself is not a safely
                # recoverable sample failure, even on a CPU diagnostic.
                recoverable = False
            if result is not None and phase == "runtime_restore":
                restore_error = {"error_type": error_type, "error_message": error_message,
                                 "error_notes": error_notes}
                # Preserve an already failed generation's primary termination and
                # diagnostics. A new interruption also requires cancelled status.
                # In particular, a restore error must never turn cancellation into
                # a generic failure (CLI exit 1 instead of 130).
                if not result.normal_eos and (termination != "cancelled"
                                              or result.termination == "cancelled"):
                    termination = result.termination
                    error_type = result.error_type
                    error_message = (result.error_message or result.termination) + (
                        f"; runtime restoration also failed: {restore_error['error_message']}")
            result = GenerationResult(
                () if result is None else result.plates, termination,
                0.0 if result is None else result.elapsed_seconds,
                0 if result is None else result.decode_steps,
                error_type, error_message, recoverable)
        # Do not perform further GPU computation after an unsafe generation error.
        # Preserve only CPU ADD snapshots; release live model/input references
        # before building potentially large output geometry.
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
            "recoverable": result.recoverable, "failure_phase": failure_phase,
        }
        if previous_termination is not None:
            record["previous_generation_termination"] = previous_termination
        if error_notes:
            record["error_notes"] = error_notes
        if restore_error is not None:
            record["runtime_restore_error"] = restore_error
        del loaded, points, mask, sample

        # Reuse each bounded FP64 chunk for JSON, solid PLY and optional midplanes;
        # never materialize a second full-sequence parameter bank for export.
        write_inference_geometry_exports(
            output / "patches.json", output / "model.ply", result.plates,
            result.termination,
            midplanes_path=(output / "midplanes.ply" if options["export_midplanes"] else None),
            color_by_patch=options["color_by_patch"],
        )
        if publish_input is not None:
            publish_input()
        write_json_result(output / "run.json", record)
        return result
