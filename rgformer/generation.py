"""Shared autonomous generation (DESIGN §6.2, §7.3, §8.5).

Callers own weight selection, input loading, device transfer and output/scoring.
No database, references, training thickness statistics or board-count budget
enter the generator. Only a finite EOS logit can normally end a sequence.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
import math
import time

import torch

from ._precision import sample_autocast, require_outside_autocast, set_matmul_precision
from .stem_geometry import validate_raw_xyz
from .geometry import (Plate, PLATE_FIELD_SHAPES, PLATE_RAW_WIDTH,
                       PLATE_PARAMETER_WIDTHS, GenerationTermination as Termination,
                       pack_prediction_geometry, validate_eos_logit,
                       prediction_payload_is_valid as _geometry_payload_is_valid)
from .measurement import phase, profile_first_call
from .runtime_errors import classify_execution_error as _classify_error, restore_actions

CancellationCheck = Callable[[], bool]


@dataclass(frozen=True)
class EOSDiagnostics:
    """Finite scalar observations, not probabilities or extra stop decisions.

    Step numbers are one-based attempted decoder calls. A finite read may
    precede a guard stop or failed geometry; only committed actions update
    max_accepted_add_logit and terminal_eos_logit. No per-step trace or
    additional device transfer is retained.
    """
    threshold_logit: float
    bos_logit: float | None
    last_finite_logit: float | None
    last_finite_step: int | None
    max_accepted_add_logit: float | None
    terminal_eos_logit: float | None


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
    eos_diagnostics: EOSDiagnostics | None = None

    def eos_record(self) -> dict | None:
        """JSON-safe evidence; None if generation was never entered."""
        return asdict(self.eos_diagnostics) if self.eos_diagnostics is not None else None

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


def eos_logit_threshold(score_threshold: float) -> float:
    """Map a sigmoid-score cutoff to logit space, without probability rounding.

    The balanced training objective does not guarantee calibrated scores.
    Keep the Python float cutoff; generation compares the exact FP32 logit
    read as a Python float, including equality on the EOS side.
    """
    p = _finite_real(score_threshold, "eos_threshold")
    if not 0.0 < p < 1.0:
        raise ValueError("eos_threshold must lie in (0,1)")
    return math.log(p) - math.log1p(-p)


def generation_timeout_seconds(value, *, required: bool = False) -> float | None:
    """Resolve the same wall-clock limit for all autonomous consumers.

    Deployment may explicitly use no time limit; fixed evaluation must
    always have a finite, positive per-object guard, even at its Python
    entry point (not only when its configuration came from YAML).
    """
    if value is None and not required:
        return None
    seconds = _finite_real(value, "sample_timeout_seconds")
    if seconds <= 0:
        raise ValueError("sample_timeout_seconds must be positive")
    return seconds


def validate_generation_overrides(eos_threshold, timeout_seconds, cancelled):
    """Check explicit requests before loading a model or reading an object."""
    if eos_threshold is not None:
        eos_logit_threshold(eos_threshold)
    generation_timeout_seconds(timeout_seconds)
    if cancelled is not None and not callable(cancelled):
        raise TypeError("cancelled must be a callable or None")


def resolve_eos_threshold(config: Mapping, override=None) -> float:
    value = config["infer"]["eos_threshold"] if override is None else override
    eos_logit_threshold(value)
    return float(value)


def deployment_generation_options(config: Mapping, *, eos_threshold=None,
                                  timeout_seconds=None) -> tuple[float, float | None]:
    """One saved/base deployment policy; fixed evaluation uses its own guard."""
    threshold = resolve_eos_threshold(config, eos_threshold)
    timeout = generation_timeout_seconds(
        config["runtime"]["sample_timeout_seconds"] if timeout_seconds is None
        else timeout_seconds)
    return threshold, timeout


class RuntimeGuard:
    """Cooperative per-sample wall-clock protection using a monotonic clock.

    Cancellation takes precedence if both conditions are present at a check.
    Neither condition is EOS. This does not preempt a running kernel.
    """
    def __init__(self, timeout_seconds: float | None,
                 cancelled: CancellationCheck | None = None):
        timeout_seconds = generation_timeout_seconds(timeout_seconds)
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
    require_outside_autocast()
    old_runtime = model.runtime_settings()
    modes = tuple((module, module.training) for module in model.modules())
    old_precision = torch.get_float32_matmul_precision()
    failure = None
    try:
        set_matmul_precision(config["compute"]["matmul_precision"])
        model.set_runtime(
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
                   lambda: set_matmul_precision(old_precision))

        restore_actions(restorations(), failure)


def generation_execution_failure(exc: BaseException, phase: str,
                                 device: torch.device, result: GenerationResult | None
                                 ) -> tuple[GenerationResult, dict]:
    """Record a session failure, retaining any previously committed prefix.

    Deployment and raw-generation diagnostics share this projection.
    Fixed evaluation owns a wider transaction and aborts on setup/restore
    failures rather than treating them as recoverable sample scores.
    """
    termination, _ = _classify_error(exc, device)
    error_type = type(exc).__name__
    error_message = str(exc) or error_type
    notes = list(getattr(exc, "__notes__", ()))
    diagnostic = {"failure_phase": phase}
    if notes:
        diagnostic["error_notes"] = notes
    # An exception escaping generate is not a returned, recoverable sample
    # failure. In particular, a body exception may carry secondary runtime
    # restoration failures in its notes. Never reuse that execution session.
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


@dataclass
class GenerationAttempt:
    """One standalone execution session and its outcome, even on failure.

    Deployment publishes the returned outcome; raw diagnostics also need the
    original exception to abort measurement without querying an unsafe device.
    Both use the same phase tracking and failure projection. Only the outcome
    and plain diagnostic evidence are retained, never an exception/traceback.
    Fixed evaluation deliberately owns one wider session for all fixed slots.
    """
    result: GenerationResult | None = field(default=None, init=False)
    diagnostic: dict = field(default_factory=dict, init=False)

    def run(self, model, xyz: torch.Tensor, config: Mapping, *,
            eos_threshold: float, timeout_seconds: float | None,
            cancelled: CancellationCheck | None = None,
            propagate_session_failure: bool = False) -> tuple[GenerationResult, dict]:
        # An attempt owns only this object's session and accepted CPU prefix.
        self.result = None
        self.diagnostic = {}
        device = next(model.parameters()).device
        failure_phase = "runtime_setup"
        try:
            with generation_session(model, config):
                failure_phase = "generation"
                self.result = generate(model, xyz, amp=config["amp"],
                                       eos_threshold=eos_threshold,
                                       timeout_seconds=timeout_seconds,
                                       cancelled=cancelled)
                failure_phase = "runtime_restore"
        except (Exception, KeyboardInterrupt) as exc:
            self.result, self.diagnostic = generation_execution_failure(
                exc, failure_phase, device, self.result)
            if propagate_session_failure:
                # Keep a previous cancellation authoritative even when the
                # new exception is a failure to restore execution settings.
                if (self.result.termination == "cancelled"
                        and not isinstance(exc, KeyboardInterrupt)):
                    raise KeyboardInterrupt(self.result.error_message) from exc
                raise
        else:
            self.diagnostic = {
                "failure_phase": None if self.result.normal_eos else "generation"}
        return self.result, self.diagnostic


def _validate_call(model, xyz, device, amp):
    validate_raw_xyz(xyz)
    if any(module.training for module in model.modules()):
        raise ValueError("generation requires eval mode for every module")
    # Validate the actual parameter device and precision before the active
    # sequence. An unsupported requested precision is not a failed ADD.
    return sample_autocast(device, amp)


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
    fields = payload[PLATE_RAW_WIDTH:].clone().split(PLATE_PARAMETER_WIDTHS)
    return Plate(*(value.reshape(1, *shape) for value, (_, shape)
                   in zip(fields, PLATE_FIELD_SHAPES)))


def generate(model, xyz: torch.Tensor, *,
             amp: str, eos_threshold: float, timeout_seconds: float | None,
             cancelled: CancellationCheck | None = None) -> GenerationResult:
    """One sample, one encode, an unbounded incremental ADD/EOS loop.

    Model/runtime setup (normally `generation_session`) and CPU input
    reading precedes this call; full-point organization and bounded transfer
    are part of encoding. Geometry is checked only
    for ADD; a finite terminal EOS logit is sufficient even if its unused
    candidate geometry is non-finite. On a failed step, no candidate is
    appended or passed back to the decoder. Only completed ADD snapshots
    survive. No hidden limit, teacher forcing or reference-based stopping.

    Invalid call configuration raises before running the network. Exceptions
    arising during the active sequence are classified with explicit failure
    status and partial plates; unsafe failures require the caller to abort.
    """
    threshold = eos_logit_threshold(eos_threshold)
    device = next(model.parameters()).device
    autocast = _validate_call(model, xyz, device, amp)
    guard = RuntimeGuard(timeout_seconds, cancelled)
    plates: list[Plate] = []
    steps = 0
    termination: Termination | None = None
    error_type = error_message = None
    recoverable = True
    bos_logit = last_finite_logit = last_finite_step = None
    max_accepted_add_logit = terminal_eos_logit = None
    memory = state = prev = out = next_state = payload = snapshot = None

    # All graph/cache references are local to this call; neither the result
    # nor error diagnostics retain them after return, even for OOM.
    scope_entered = False
    try:
        termination = guard.check()
        if termination is None:
            with torch.inference_mode(), autocast:
                scope_entered = True
                try:
                    with phase("infer.encode"):
                        memory = model.encode(xyz)
                        state = model.init_decode_state(memory)
                        # Preserve the existing completed-encode guard boundary.
                        # Without a guard the first logit read synchronizes its
                        # dependent encode/decode work on the same stream.
                        if guard.active:
                            _sync_encoding(device)
                    prev = None
                    with phase("infer.decode"):
                        decode_step = model.decode_step
                        decode = profile_first_call("infer.decode", decode_step)
                        while (termination := guard.check()) is None:
                            steps += 1
                            out, next_state = decode(memory, state, prev_plate=prev)
                            decode = decode_step
                            # Release the previous logical state before host
                            # transfer; inference appends to spare capacity or
                            # grows it, without retaining the old allocation.
                            del state
                            # Scalar read synchronizes this step's CUDA computation.
                            validate_eos_logit(out.eos_logits, device)
                            logit = out.eos_logits.item()
                            finite_logit = math.isfinite(logit)
                            if finite_logit:
                                # Observe the actual completed read, even if the
                                # next guard rejects the action. Never serialize
                                # NaN/Inf or substitute an invented score.
                                last_finite_logit, last_finite_step = logit, steps
                                if steps == 1:
                                    bos_logit = logit
                            termination = guard.check()
                            if termination is not None:
                                break
                            if not finite_logit:
                                raise FloatingPointError("non-finite EOS logit")
                            if logit >= threshold:
                                terminal_eos_logit = logit
                                termination = "eos"
                                break
                            # Only ADD reads candidate geometry. Copy, finite check
                            # and independent snapshot all precede the commit guard.
                            payload = _copy_add_geometry(out.geometry_raw, out.plate,
                                                         device)
                            if not _geometry_payload_is_valid(payload):
                                # As with a completed EOS-logit read, observe a
                                # stop requested during this completed CPU check
                                # before deciding the action's numerical status.
                                termination = guard.check()
                                if termination is not None:
                                    break
                                raise FloatingPointError("non-finite ADD raw or parameterized geometry, or nonpositive ADD size")
                            snapshot = _accepted_snapshot(payload)
                            termination = guard.check()
                            if termination is not None:
                                break
                            plates.append(snapshot)
                            max_accepted_add_logit = (logit if max_accepted_add_logit is None
                                                      else max(max_accepted_add_logit, logit))
                            state, prev = next_state, out.plate
                            # Only a committed ADD supplies the next step's history.
                            del next_state, out, payload, snapshot
                except (Exception, KeyboardInterrupt) as exc:
                    termination, recoverable = _classify_error(exc, device)
                    error_type = type(exc).__name__
                    error_message = str(exc) or error_type
    except (Exception, KeyboardInterrupt) as exc:
        # Failure outside the active sequence means the guard or the sample
        # inference/precision context itself could not be established/restored.
        # A CPU RuntimeError here is not safe to retry on the next object.
        failure, _ = _classify_error(exc, device)
        failure_type = type(exc).__name__
        boundary = ("sample runtime restoration" if scope_entered
                    else "sample runtime setup or initial guard")
        message = f"{boundary} failed: {str(exc) or failure_type}"
        if (termination not in (None, "eos")
                and (failure != "cancelled" or termination == "cancelled")):
            # Keep the previously observed failure (especially cancellation)
            # and its prefix; the secondary failure makes continuation unsafe.
            error_message = f"{error_message or termination}; {message}"
        else:
            termination = failure
            error_type = failure_type
            error_message = message
        recoverable = False
    finally:
        # Drop even the uncommitted EOS/failed-step output and grown state.
        # A result carries only private CPU ADD snapshots and scalar evidence.
        memory = state = prev = out = next_state = payload = snapshot = None

    # Any termination other than finite EOS remains an explicit failure.
    assert termination is not None
    if termination == "cancelled":
        recoverable = False
        if error_message is None:
            error_message = "single-sample generation cancelled"
    elif termination == "timeout" and error_message is None:
        error_message = "single-sample generation time guard expired"
    evidence = EOSDiagnostics(threshold, bos_logit, last_finite_logit,
                              last_finite_step, max_accepted_add_logit,
                              terminal_eos_logit)
    return GenerationResult(tuple(plates), termination, guard.elapsed(), steps,
                            error_type, error_message, recoverable, evidence)
