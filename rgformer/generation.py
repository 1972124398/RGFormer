"""Shared autonomous generation (DESIGN §6.2, §7.3, §8.5).

Callers own weight selection, input loading, device transfer and output/scoring.
No database, references, training thickness statistics or board-count budget
enter the generator. Only a finite EOS logit can normally end a sequence.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import math
import time
from typing import Literal

import torch

from ._precision import sample_autocast
from .data import derive_seed, spatial_sample
from .geometry import (Plate, pack_prediction_geometry, validate_eos_logit,
                       prediction_payload_is_finite as _geometry_payload_is_finite)
from .measurement import phase
from .runtime_errors import classify_execution_error as _classify_error, restore_actions

Termination = Literal["eos", "timeout", "cancelled", "numerical_error",
                      "resource_error", "runtime_error"]
CancellationCheck = Callable[[], bool]


@dataclass(frozen=True)
class GenerationResult:
    """Accepted plates only, in ADD order, each an independent CPU FP32 Plate.

    `decode_steps` counts attempted calls (including the terminal/failed step).
    Error details are plain strings, never traceback objects retaining GPU
    memories/caches. `recoverable` refers to continuing with another sample:
    the evaluator must stop on cancellation or an unsafe execution failure.
    Even a recoverable non-EOS result is a failed generation for scoring.
    """
    plates: tuple[Plate, ...]
    termination: Termination
    elapsed_seconds: float
    decode_steps: int
    error_type: str | None = None
    error_message: str | None = None
    recoverable: bool = True

    @property
    def plate_count(self) -> int:
        return len(self.plates)

    @property
    def normal_eos(self) -> bool:
        return self.termination == "eos"


def _finite_real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def eos_logit_threshold(probability: float) -> float:
    """Compare the FP32 logit directly; do not round a sigmoid probability."""
    p = _finite_real(probability, "eos_threshold")
    if not 0.0 < p < 1.0:
        raise ValueError("eos_threshold must lie in (0,1)")
    return math.log(p) - math.log1p(-p)


class RuntimeGuard:
    """Cooperative per-sample wall-clock protection using a monotonic clock.

    Cancellation takes precedence if both conditions are present at a check.
    Neither condition is EOS. This does not preempt a running kernel.
    """
    def __init__(self, timeout_seconds: float | None,
                 cancelled: CancellationCheck | None = None):
        if timeout_seconds is not None:
            timeout_seconds = _finite_real(timeout_seconds, "timeout_seconds")
            if timeout_seconds <= 0:
                raise ValueError("timeout_seconds must be positive or None")
        if cancelled is not None and not callable(cancelled):
            raise TypeError("cancelled must be a callable or None")
        self.timeout_seconds = timeout_seconds
        self.cancelled = cancelled
        self.started = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    @property
    def active(self) -> bool:
        """Whether a completed-work boundary can stop this sequence."""
        return self.timeout_seconds is not None or self.cancelled is not None

    def check(self) -> Termination | None:
        if self.cancelled is not None and self.cancelled():
            return "cancelled"
        if self.timeout_seconds is not None and self.elapsed() >= self.timeout_seconds:
            return "timeout"
        return None


def sample_inference_input(xyz: torch.Tensor, config: Mapping):
    """Same input grid sampler and fixed input seed as PlateDataset.

    Accepts the already read normalized XYZ on CPU. File reading and initial
    input sampling are outside the generation timer, as for evaluation.
    Return the complete SpaceSample (including source indices and mask).
    """
    if xyz.device.type != "cpu" or xyz.dtype != torch.float32:
        raise ValueError("expected already read CPU FP32 XYZ")
    data = config["data"]
    return spatial_sample(xyz, data["num_points"], data["sampling"]["grid_resolution"],
                          derive_seed(config["sampling_seed"], "input"))


@contextmanager
def generation_session(model, config: Mapping):
    """Use saved/base execution settings, with no activation checkpointing.

    Scope this around a single deployment or the whole fixed evaluation.
    Restore exact prior per-module modes (including frozen submodules),
    model runtime settings and global matmul precision even on failure.
    Weight selection/snapshots and RNG restoration belong to the enclosing
    formal evaluation transaction. No model parameters are replaced here.
    `generate` owns per-sample inference_mode and autocast.
    """
    old_runtime = model.runtime_settings()
    modes = tuple((module, module.training) for module in model.modules())
    old_precision = torch.get_float32_matmul_precision()
    failure = None
    try:
        torch.set_float32_matmul_precision(config["compute"]["matmul_precision"])
        model.set_runtime(
            sampling_seed=config["sampling_seed"],
            grid_resolution=config["data"]["sampling"]["grid_resolution"],
            compute=config["compute"],
            checkpoint={"encoder": False, "structure": False, "decoder": False})
        model.eval()
        yield model
    except BaseException as exc:
        failure = exc
        raise
    finally:
        # Restore every independent state, including frozen submodule modes,
        # even if runtime restoration or a mode assignment itself fails.
        # Do not call train(old_mode), which recursively changes child modes.
        def restorations():
            yield "model runtime restoration", lambda: model.set_runtime(**old_runtime)
            for module, was_training in modes:
                yield ("module training mode restoration",
                       lambda m=module, flag=was_training: setattr(m, "training", flag))
            yield ("matmul precision restoration",
                   lambda: torch.set_float32_matmul_precision(old_precision))

        restore_actions(restorations(), failure)


def _validate_call(model, points, point_mask, amp):
    if (points.ndim != 3 or points.shape[0] != 1 or points.shape[1] < 1
            or points.shape[-1] != 3 or points.dtype != torch.float32
            or point_mask.shape != points.shape[:2] or point_mask.dtype != torch.bool
            or point_mask.device != points.device):
        raise ValueError("generation requires one FP32 [1,M,3] sample and bool mask")
    if points.device.type not in ("cpu", "cuda"):
        raise ValueError("generation supports CUDA or explicit CPU diagnostics")
    if amp not in ("fp32", "bf16"):
        raise ValueError("amp must be fp32 or bf16")
    if any(module.training for module in model.modules()):
        raise ValueError("generation requires eval mode for every module")


def _sync_encoding(device: torch.device):
    # Encoding launches asynchronous CUDA kernels. Before any early guard
    # return, include their execution time and surface asynchronous errors.
    # Only the current stream is needed for the eager RGFormer network.
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()


def _copy_add_geometry(raw: torch.Tensor, plate: Plate,
                       device: torch.device) -> torch.Tensor:
    """One blocking host transfer of the complete, unchanged FP32 ADD payload.

    The action has already been decided from its synchronized EOS logit.
    Transfer the raw geometry and all four parameter tensors together:
    [raw12, center3, rotation9 (row-major), extent2, thickness1].
    Validate metadata first so concatenation cannot hide an invalid shape,
    dtype or device through implicit promotion. The resulting CPU tensor is
    private storage, including when the diagnostic model runs on CPU.
    """
    packed = pack_prediction_geometry(raw, plate, count=1, device=device)
    # cat owns fresh storage even on CPU. No dtype conversion, asynchronous
    # host read, per-field D2H copy, or separate GPU finite-check scalar.
    # The caller validates and prepares the private snapshot before its
    # completed-ADD guard; copying alone never accepts a candidate.
    return packed.detach().to(device="cpu", non_blocking=False)


def _accepted_snapshot(payload: torch.Tensor) -> Plate:
    # Keep only the 15 accepted parameter values in independent host storage.
    # The raw 12 values and temporary transfer buffer must not be retained
    # through views of their storage in a long generated sequence.
    center, rotation, extent, thickness = payload[12:].clone().split((3, 9, 2, 1))
    return Plate(center.reshape(1, 3), rotation.reshape(1, 3, 3),
                 extent.reshape(1, 2), thickness.reshape(1, 1))


def generate(model, points: torch.Tensor, point_mask: torch.Tensor, *,
             amp: str, eos_threshold: float, timeout_seconds: float | None,
             cancelled: CancellationCheck | None = None) -> GenerationResult:
    """One sample, one encode, an unbounded incremental ADD/EOS loop.

    Model/runtime setup (normally `generation_session`) and CPU input
    preparation/device transfer precede this call. Geometry is checked only
    for ADD; a finite terminal EOS logit is sufficient even if its unused
    candidate geometry is non-finite. On a failed step, no candidate is
    appended or passed back to the decoder. Only completed ADD snapshots
    survive. No hidden limit, teacher forcing or reference-based stopping.

    Invalid call configuration raises before running the network. Exceptions
    arising during the active sequence are classified with explicit failure
    status and partial plates; unsafe failures require the caller to abort.
    """
    threshold = eos_logit_threshold(eos_threshold)
    _validate_call(model, points, point_mask, amp)
    guard = RuntimeGuard(timeout_seconds, cancelled)
    plates: list[Plate] = []
    steps = 0
    termination: Termination | None = None
    error_type = error_message = None
    recoverable = True

    # All graph/cache references are local to this call; neither the result
    # nor error diagnostics retain them after return, even for OOM.
    try:
        termination = guard.check()
        if termination is None:
            with torch.inference_mode(), sample_autocast(points, amp):
                with phase("infer.encode"):
                    memory = model.encode(points, point_mask)
                    state = model.init_decode_state(memory)
                # When the guard can stop after encoding, wait for the
                # actual encode work before deciding whether BOS may run.
                # Without a guard the first logit read is sufficient: the
                # eager decode uses the same stream and depends on memory.
                if guard.active:
                    with phase("infer.encoding_sync", device_time=False):
                        _sync_encoding(points.device)
                prev = None
                while (termination := guard.check()) is None:
                    steps += 1
                    with phase("infer.decode"):
                        out, next_state = model.decode_step(memory, state, prev_plate=prev)
                    # The old functional state is no longer needed, even if
                    # this candidate fails. Do not retain two full K/V prefixes
                    # across the blocking host transfer and snapshot work.
                    del state
                    # Scalar read synchronizes this step's CUDA computation.
                    with phase("infer.logit_sync", device_time=False):
                        validate_eos_logit(out.eos_logits, points.device)
                        logit = out.eos_logits.item()
                    termination = guard.check()
                    if termination is not None:
                        break
                    if not math.isfinite(logit):
                        raise FloatingPointError("non-finite EOS logit")
                    if logit >= threshold:
                        termination = "eos"
                        break
                    # Only an ADD reads candidate geometry. The blocking
                    # packed transfer includes everything needed for both
                    # finite validation and the independent CPU snapshot.
                    # Neither a rejected candidate nor its raw geometry
                    # enters the history or survives in the result.
                    with phase("infer.snapshot_sync", device_time=False):
                        payload = _copy_add_geometry(out.geometry_raw, out.plate,
                                                     points.device)
                    with phase("infer.geometry_sync", device_time=False):
                        if not _geometry_payload_is_finite(payload):
                            raise FloatingPointError("non-finite ADD raw or parameterized geometry")
                    with phase("infer.snapshot_commit", device_time=False):
                        snapshot = _accepted_snapshot(payload)
                    # Copy, finite check and private snapshot are preparation,
                    # not acceptance. One check at the completed ADD boundary
                    # covers all three, including cancellation during clone.
                    termination = guard.check()
                    if termination is not None:
                        break
                    plates.append(snapshot)
                    state, prev = next_state, out.plate
                    # Only a committed ADD supplies state/geometry to the
                    # next decode. No raw payload or old state is retained.
                    del next_state, out, payload, snapshot
    except (Exception, KeyboardInterrupt) as exc:
        termination, recoverable = _classify_error(exc, points.device)
        error_type = type(exc).__name__
        error_message = str(exc) or error_type

    # Any termination other than finite EOS remains an explicit failure.
    assert termination is not None
    if termination == "cancelled":
        recoverable = False
        if error_message is None:
            error_message = "single-sample generation cancelled"
    elif termination == "timeout" and error_message is None:
        error_message = "single-sample generation time guard expired"
    return GenerationResult(tuple(plates), termination, guard.elapsed(), steps,
                            error_type, error_message, recoverable)
