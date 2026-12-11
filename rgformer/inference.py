"""Independent deployment: saved weights + normalized XYZ inputs.

No training YAML, database, reference geometry, h0, or alternate generator.
Only accepted CPU snapshots enter prediction exports, even on failure.
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
from pathlib import Path
from time import perf_counter

import torch

from .checkpoint import load_checkpoint_model
from .data import DataError, read_xyz
from .geometry import GEOMETRY_METADATA
from .export import (stage_xyz_ply, reserve_batch_inference_directory,
                     reserve_inference_directory,
                     write_inference_geometry_exports, write_json_result)
from .generation import (GenerationAttempt, GenerationResult,
                         validate_generation_overrides, deployment_generation_options)


def _effective_export_options(loaded, *, export_midplanes, export_input_xyz,
                              color_by_patch):
    """Resolve deployment-only visualization overrides; never alter weights/config."""
    overrides = {"export_midplanes": export_midplanes,
                 "export_input_xyz": export_input_xyz, "color_by_patch": color_by_patch}
    saved = loaded.inference_config["infer"]
    for key, value in overrides.items():
        if value is not None and type(value) is not bool:
            raise ValueError(f"{key} must be bool or None")
    return {key: saved[key] if value is None else value
            for key, value in overrides.items()}


def _prepare_inference(loaded, input_path, output, threshold, timeout, cancelled,
                       stack, read_scan, options):
    """Generate one object; keep only CPU plates, provenance and staged input PLY.

    The stack owns the unpublished input PLY. The full CPU scan is used
    by the same encoder as training; device buffers and raw input are
    released before geometry publication. No state is shared across objects.
    """
    cfg = loaded.inference_config
    xyz = read_scan(input_path)
    input_point_count = len(xyz)

    # Stage from the exact same scan used for encoding, before releasing
    # it. A failed input export is an I/O error, not a model termination.
    publish_input = stack.enter_context(
        stage_xyz_ply(output / "input_xyz.ply", xyz)
        if options["export_input_xyz"] else nullcontext())
    try:
        result, diagnostic = GenerationAttempt().run(
            loaded.model, xyz, cfg, eos_threshold=threshold,
            timeout_seconds=timeout, cancelled=cancelled)
    finally:
        del xyz

    record = {
        **loaded.provenance(),
        "input": str(Path(input_path).resolve()),
        "input_point_count": input_point_count,
        "amp": cfg["amp"], "device": str(loaded.device),
        "compute": dict(cfg["compute"]),
        "eos_threshold": threshold, "timeout_seconds": timeout,
        "runtime": {"sample_timeout_seconds": timeout},
        "frame": GEOMETRY_METADATA["frame"],
        "export_options": dict(options),
        "elapsed_seconds": result.elapsed_seconds,
        "decode_steps": result.decode_steps,
        "eos_diagnostics": result.eos_record(),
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
                  device: str | torch.device = "cuda:0", cancelled=None,
                  export_midplanes: bool | None = None,
                  export_input_xyz: bool | None = None,
                  color_by_patch: bool | None = None) -> GenerationResult:
    """Load, encode, generate and publish one object (default CUDA:0).

    Invalid setup/read/export errors propagate. Execution failures after a
    valid model and input produce diagnostic exports of the accepted prefix.
    Optional input PLY contains the entire original scan.
    run.json is the last publication; no existing result is overwritten.
    """
    with reserve_inference_directory(output) as output, ExitStack() as stack:
        validate_generation_overrides(eos_threshold, timeout_seconds, cancelled)
        loaded = load_checkpoint_model(checkpoint, weights=weights, device=device)
        threshold, timeout = deployment_generation_options(
            loaded.inference_config, eos_threshold=eos_threshold,
            timeout_seconds=timeout_seconds)
        options = _effective_export_options(
            loaded, export_midplanes=export_midplanes, export_input_xyz=export_input_xyz,
            color_by_patch=color_by_patch)
        result, record, publish_input = _prepare_inference(
            loaded, input_path, output, threshold, timeout, cancelled, stack, read_xyz,
            options)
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
                        device: str | torch.device = "cuda:0", cancelled=None,
                        export_midplanes: bool | None = None,
                        export_input_xyz: bool | None = None,
                        color_by_patch: bool | None = None) -> dict:
    """Deploy a single checkpoint over direct TXT children in deterministic order.

    The output root must be empty. Numbered child directories avoid name
    collisions across platforms; batch.json maps each input to its own
    normal deployment outputs. Process one scan at a time. Invalid input
    and recoverable generation failures stay explicit; cancellation,
    unsafe execution or publication failure stops further model work.
    """
    started = perf_counter()
    validate_generation_overrides(eos_threshold, timeout_seconds, cancelled)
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
        threshold, timeout = deployment_generation_options(
            loaded.inference_config, eos_threshold=eos_threshold,
            timeout_seconds=timeout_seconds)
        options = _effective_export_options(
            loaded, export_midplanes=export_midplanes, export_input_xyz=export_input_xyz,
            color_by_patch=color_by_patch)
        rows = [{"input": str(path), "output": f"{i:06d}", "status": "not_attempted",
                 "run_json": None, "termination": None, "plate_count": None,
                 "input_point_count": None, "decode_steps": None,
                 "elapsed_seconds": None, "eos_diagnostics": None,
                 "failure_phase": None}
                for i, path in enumerate(paths, start=1)]
        status = "completed"
        failure = None
        active = None
        phase = None
        result = record = publish_input = None
        try:
            for path, row in zip(paths, rows):
                if cancelled is not None and cancelled():
                    status = "cancelled"
                    failure = {"error_type": None, "error_message": "batch cancelled before next scan"}
                    break
                active = row
                row["status"] = "running"
                phase = "output_setup"
                item_output = output / row["output"]
                # Do not adopt even an empty directory created by a competitor.
                item_output.mkdir(exist_ok=False)
                try:
                    with reserve_inference_directory(item_output) as item_output, ExitStack() as stack:
                        phase = "preparation"
                        result, record, publish_input = _prepare_inference(
                            loaded, path, item_output, threshold, timeout, cancelled,
                            stack, _read_batch_scan, options)
                        # Generation and publication are separate boundaries.
                        # Retain actual generation evidence even if a subsequent
                        # output write fails; count EOS success only after run.json.
                        row.update({key: record[key] for key in (
                            "input_point_count", "termination", "plate_count",
                            "decode_steps", "elapsed_seconds", "eos_diagnostics",
                            "recoverable", "error_type", "error_message", "failure_phase",
                            "error_notes", "previous_generation_termination",
                            "runtime_restore_error",
                        ) if key in record})
                        phase = "publication"
                        _publish_inference(item_output, result, record, publish_input)
                        row.update(
                            status="eos" if result.normal_eos else "generation_failed",
                            run_json=f"{row['output']}/run.json")
                except _InvalidBatchInput as exc:
                    row.update(status="input_error", failure_phase="input",
                               **_batch_error(exc.__cause__))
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
            # The last row has no next-iteration cancellation check. A stop
            # requested during its publication (or input read) still stops
            # the batch, without rewriting an already published object EOS.
            if status == "completed" and cancelled is not None and cancelled():
                status = "cancelled"
                failure = {"error_type": None,
                           "error_message": "batch cancelled before completion"}
        except (Exception, KeyboardInterrupt) as exc:
            status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "aborted"
            failure = _batch_error(exc)
            if active is not None and active["status"] == "running":
                if active["termination"] is not None:
                    # A generated prefix can exist on disk without a committed
                    # run.json. Preserve its generation error separately from
                    # the publication failure that aborted the batch.
                    active["generation_error"] = {
                        "error_type": active["error_type"],
                        "error_message": active["error_message"],
                        "error_notes": active.pop("error_notes", []),
                        "failure_phase": active["failure_phase"],
                    }
                active.update(status=status, failure_phase=phase, **failure)

        finally:
            result = record = publish_input = None

        report = {
            **loaded.provenance(),
            "input_dir": str(input_dir), "device": str(loaded.device),
            "amp": loaded.inference_config["amp"],
            "compute": dict(loaded.inference_config["compute"]),
            "eos_threshold": threshold,
            "timeout_seconds": timeout, "status": status, "failure": failure,
            "frame": GEOMETRY_METADATA["frame"], "export_options": dict(options),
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
