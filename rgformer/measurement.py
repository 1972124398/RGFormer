"""Opt-in diagnostic timing of the real eager backend.

The ordinary training/deployment path installs no collector. In particular,
there are no extra synchronizations, CUDA events or profiler sessions there.
Wall times describe host elapsed intervals, CUDA events describe elapsed time
on the current device stream (not summed kernel durations). Nested scopes and
blocking copies overlap; their values must not be added to obtain totals.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
import time

import torch

_ACTIVE = ContextVar("rgformer_measurement", default=None)
# Decode profiling is limited to the first actual step, separately from the
# timing of the complete rollout. Other selected scopes occur once per sample.
_PROFILE_PHASES = frozenset(("train.encode", "train.backward", "infer.encode"))
# Bound outstanding events even with unusually large accumulation windows.
_MAX_PENDING = 2048


def phase(name: str, *, device_time: bool = True):
    active = _ACTIVE.get()
    return nullcontext() if active is None else active.phase(name, device_time=device_time)


def profile_first_call(name: str, fn):
    """Return a profiler-wrapped first decode call only when requested.

    The caller uses the ordinary callable for subsequent steps. No per-step
    CUDA event or profiler check is needed in an autoregressive loop.
    """
    active = _ACTIVE.get()
    if active is None or not active.wants_profile(name):
        return fn

    @wraps(fn)
    def observed(*args, **kwargs):
        with active.profile(name):
            return fn(*args, **kwargs)
    return observed


def observe_sample(sample):
    active = _ACTIVE.get()
    if active is not None:
        active.samples.append({
            "sample_index": int(sample["sample_index"]),
            "sample_id": sample["sample_id"],
            "allocated_points": int(sample["points"].shape[0]),
            "valid_points": int(sample["point_mask"].sum().item()),
            "reference_plate_count": int(sample["target_plates"]["center"].shape[0]),
        })


def _sdpa_events(profiler):
    # CPU dispatcher operator names expose the actually executed ATen path,
    # including CUDA fused operators; CUDA profiler/CUPTI is not required.
    # Unknown/future implementations are reported, not guessed from flags.
    events = []
    for event in profiler.key_averages():
        key = event.key
        if ("scaled_dot_product" in key or "flash_attention" in key
                or "efficient_attention" in key or "cudnn_attention" in key):
            events.append({"operator": key, "calls": int(event.count)})
    return sorted(events, key=lambda row: row["operator"])


class Measurement:
    """Aggregate one explicitly selected diagnostic interval, without tensors."""
    def __init__(self, device: torch.device, *, profile_sdpa=False):
        self.device = torch.device(device)
        self.profile_sdpa = profile_sdpa
        self.stats = {}
        self.pending = deque()
        self.samples = []
        self.sdpa = {}
        self.event_backpressure_syncs = 0
        self.memory = None
        self.elapsed_seconds = None
        self.started = None
        self.complete = False

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def begin(self):
        self._sync()
        if self.device.type == "cuda":
            self.memory = {
                "baseline_allocated_bytes": torch.cuda.memory_allocated(self.device),
                "baseline_reserved_bytes": torch.cuda.memory_reserved(self.device),
            }
            torch.cuda.reset_peak_memory_stats(self.device)
        self.started = time.perf_counter()

    @contextmanager
    def activate(self):
        if _ACTIVE.get() is not None:
            raise RuntimeError("nested diagnostic measurements are unsupported")
        token = _ACTIVE.set(self)
        try:
            yield self
        finally:
            _ACTIVE.reset(token)

    def _record_event(self):
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device))
        return event

    def _drain_ready(self, *, all_complete=False):
        # A nested inner span can end before an outer span; insertion is by
        # end event, so completed events can be retired in stream order.
        while self.pending:
            name, start, end = self.pending[0]
            if not all_complete and not end.query():
                break
            self.pending.popleft()
            row = self.stats[name]
            row["device_stream_seconds"] += start.elapsed_time(end) / 1000.0
            row["device_timed_calls"] += 1

    def wants_profile(self, name):
        return self.profile_sdpa and name not in self.sdpa

    @contextmanager
    def profile(self, name):
        # CPU dispatcher traces expose actual ATen SDPA operators on CPU
        # and CUDA without requiring a CUDA/CUPTI profiling session.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
            yield
        self.sdpa[name] = _sdpa_events(p)

    @contextmanager
    def phase(self, name, *, device_time=True):
        gpu = device_time and self.device.type == "cuda"
        row = self.stats.setdefault(name, {
            "calls": 0, "interrupted_calls": 0, "host_seconds": 0.0,
            "device_stream_seconds": 0.0 if gpu else None,
            "device_timed_calls": 0,
        })
        row["calls"] += 1
        profile = name in _PROFILE_PHASES and self.wants_profile(name)
        start = self._record_event() if gpu else None
        started = time.perf_counter()
        completed = False
        try:
            with self.profile(name) if profile else nullcontext():
                yield
            completed = True
        finally:
            row["host_seconds"] += time.perf_counter() - started
            if not completed:
                # Preserve partial host evidence; never query CUDA while
                # unwinding an execution failure.
                row["interrupted_calls"] += 1
            elif gpu:
                end = self._record_event()
                self.pending.append((name, start, end))
                if len(self.pending) >= _MAX_PENDING:
                    self._drain_ready()
                    if len(self.pending) >= _MAX_PENDING:
                        self.pending[0][2].synchronize()
                        self.event_backpressure_syncs += 1
                        self._drain_ready()

    def finish(self):
        self._sync()
        self.elapsed_seconds = time.perf_counter() - self.started
        self._drain_ready(all_complete=True)
        if self.memory is not None:
            self.memory.update(
                peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
                end_allocated_bytes=torch.cuda.memory_allocated(self.device),
                end_reserved_bytes=torch.cuda.memory_reserved(self.device),
            )
        self.complete = True

    def report(self):
        # On failure do not query/synchronize CUDA or turn uncollected times
        # into measured zeroes. Host intervals may still be useful.
        rows = {}
        for name, row in self.stats.items():
            value = dict(row)
            if not value["device_timed_calls"]:
                value["device_stream_seconds"] = None
            rows[name] = value
        return {
            "complete": self.complete, "measurement_device": str(self.device),
            "wall_seconds": self.elapsed_seconds if self.complete else (
                None if self.started is None else time.perf_counter() - self.started),
            "timings": rows, "cuda_memory": self.memory,
            "samples": self.samples, "sdpa_profile_requested": self.profile_sdpa,
            "sdpa_operator_events": self.sdpa,
            "unresolved_device_events": len(self.pending),
            "event_backpressure_syncs": self.event_backpressure_syncs,
        }
