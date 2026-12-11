"""Opt-in diagnostic timing of the real eager backend.

The ordinary training/deployment path installs no collector. In particular,
there are no extra synchronizations, CUDA events or profiler sessions there.
Wall times describe host elapsed intervals, CUDA events describe elapsed time
on the current device stream (not summed kernel durations). Nested scopes and
blocking copies overlap; their values must not be added to obtain totals.
"""
from __future__ import annotations

from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
import math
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
            "input_point_count": len(sample["xyz"]),
            "reference_plate_count": int(sample["target_plates"]["center"].shape[0]),
        })


def observe_training_rollout(*, adds, steps, check_blocks, largest_check_steps):
    """Record one completed, validated rollout; no per-step trace or D2H."""
    active = _ACTIVE.get()
    if active is not None:
        active.training_rollouts.append({
            "draw_ordinal": len(active.samples) - 1 if active.samples else None,
            "validated_add_count": adds,
            "decode_step_count": steps,
            "prediction_check_blocks": check_blocks,
            "largest_check_steps": largest_check_steps,
        })


def observe_assignment_matrix(*, n, m, host_bytes, tiles, largest_tile_pairs):
    """Record the complete actual solver input, not allocator or solver peak."""
    active = _ACTIVE.get()
    if active is not None:
        active.assignment_matrices.append({
            "draw_ordinal": len(active.samples) - 1 if active.samples else None,
            "prediction_plate_count": n,
            "reference_plate_count": m,
            "cost_entries": n * m,
            "host_matrix_bytes": host_bytes,
            "tiles": tiles,
            "largest_tile_pairs": largest_tile_pairs,
        })


def observe_neighborhood(geometry, scales):
    """Record real prepared scales only during an explicit measurement.

    Normal training/inference has no diagnostic reductions, copies, or
    synchronization. The prepared scale cache calls this only for new
    scale keys, not for subsequent consumers or checkpoint replay.
    """
    active = _ACTIVE.get()
    if active is not None:
        active.observe_neighborhood(geometry, scales)


def geometry_encoding(*, scope="levels"):
    """One real encoding; a nested levels call shares its dual-memory row."""
    active = _ACTIVE.get()
    if active is None or active.encoding_row is not None:
        return nullcontext()
    return active.encoding(scope=scope)


def current_encoding():
    """Return the collector only inside the owning actual forward."""
    active = _ACTIVE.get()
    return active if active is not None and active.encoding_row is not None else None


def _count_histogram(counts):
    return dict(sorted(Counter(counts).items()))


def _range(values):
    return [min(values), max(values)] if values else None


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
    def __init__(self, device: torch.device, *, profile_sdpa=False, geometry_positions=False):
        self.device = torch.device(device)
        self.profile_sdpa = profile_sdpa
        self.geometry_positions = geometry_positions
        self.stats = {}
        self.pending = deque()
        self.samples = []
        self.training_rollouts = []
        self.assignment_matrices = []
        self.neighborhoods = []
        self.geometry_encodings = []
        self.encoding_row = None
        self.sdpa = {}
        self.event_backpressure_syncs = 0
        self.memory = None
        self.elapsed_seconds = None
        self.started = None
        self.complete = False

    @contextmanager
    def encoding(self, *, scope):
        # Outside residual and point-reduction backward replay. A standalone
        # levels call has its own row; the full model owns the wider scope.
        row = {
            "encoding_ordinal": len(self.geometry_encodings),
            "scope": scope,
            "draw_ordinal": len(self.samples) - 1 if self.samples else None,
            "complete": False,
            "stem_layout": None,
            "point_aggregation": None,
            "levels": [],
            "observation_memory": None,
            "structure_memory": None,
        }
        self.geometry_encodings.append(row)
        self.encoding_row = row
        try:
            yield
            row["complete"] = True
        finally:
            self.encoding_row = None

    @torch.no_grad()
    def observe_stem_layout(self, observation):
        """Describe the actual CPU layout, without another raw XYZ scan."""
        partition = observation.partition
        counts = partition.offsets.diff().tolist()
        tensors = (*partition, observation.radii, observation.context)
        self.encoding_row["stem_layout"] = {
            "valid_raw_points": int(observation.xyz.shape[0]),
            "organized_member_count": partition.members.numel(),
            "leaf_count": len(counts),
            "leaf_member_count_range": _range(counts),
            "singleton_leaves": sum(n == 1 for n in counts),
            "leaf_radius_range": _range(observation.radii.tolist()),
            "raw_xyz_bytes": observation.xyz.numel() * observation.xyz.element_size(),
            "static_layout_geometry_bytes": sum(t.numel() * t.element_size() for t in tensors),
        }

    def observe_point_aggregation(self, *, point_chunk, records, blocks, largest_block):
        """Count actual successful forward merges, not the scheduled N."""
        self.encoding_row["point_aggregation"] = {
            "aggregated_records": records,
            "point_chunk": point_chunk,
            "work_blocks": blocks,
            "largest_work_block": largest_block,
        }

    @torch.no_grad()
    def observe_token_level(self, tokens, compression=None):
        """Only valid output rows, with optional actual positions/provenance.

        Compression counts describe the real member map consumed by the
        successful weighted reduction, not the number of GC edges.
        """
        levels = self.encoding_row["levels"]
        stage_index = len(levels) - 1
        masks = tokens.mask.cpu()
        source_masks = compression.source_mask.cpu() if compression is not None else None
        counts = compression.counts.cpu() if compression is not None else None
        objects = []
        for b, valid in enumerate(masks):
            obj = {"batch_index": b, "valid_tokens": int(valid.sum())}
            if compression is not None:
                member_counts = counts[b, valid].tolist()
                obj["compression"] = {
                    "source_capacity": compression.source_mask.shape[1],
                    "valid_source_tokens": int(source_masks[b].sum()),
                    "aggregated_source_tokens": sum(member_counts),
                    "target_member_count_range": _range(member_counts),
                    "singleton_targets": sum(n == 1 for n in member_counts),
                }
            if self.geometry_positions:
                # Transfer only the compact, valid token bank; never export
                # raw observations, padded slots, feature or edge arrays.
                device_mask = tokens.mask[b]
                obj["positions"] = {
                    "token_slots": valid.nonzero(as_tuple=True)[0].tolist(),
                    "xyz": tokens.xyz[b, device_mask].detach().cpu().tolist(),
                    "source_indices": tokens.source_indices[b, device_mask].cpu().tolist(),
                    "input_indices": tokens.input_indices[b, device_mask].cpu().tolist(),
                }
            objects.append(obj)
        levels.append({
            "level": "stem" if stage_index < 0 else "encoder",
            "stage_index": None if stage_index < 0 else stage_index,
            "capacity": tokens.mask.shape[1],
            "feature_dim": tokens.features.shape[-1],
            "objects": objects,
        })

    @torch.no_grad()
    def _memory_positions(self, xyz, mask, *, slot_offset=0):
        """Summarize only real memory rows; optional positions have no fake provenance.

        Default D2H payload is a count and a finite XYZ bounding box per
        object. Non-finite coordinates remain visible in the evidence but
        never become non-standard JSON numbers or change model decisions.
        """
        objects = []
        for b, valid in enumerate(mask.cpu()):
            positions = xyz[b, mask[b]].detach().float()
            finite = torch.isfinite(positions).all(dim=-1)
            finite_count = int(finite.sum())
            bounds = None
            if finite_count:
                good = positions[finite]
                bounds = torch.stack((good.amin(dim=0), good.amax(dim=0))).cpu().tolist()
            obj = {
                "batch_index": b,
                "valid_tokens": positions.shape[0],
                "nonfinite_position_tokens": positions.shape[0] - finite_count,
                "xyz_bounds": bounds,
            }
            if self.geometry_positions:
                obj["positions"] = {
                    "token_slots": (valid.nonzero(as_tuple=True)[0] + slot_offset).tolist(),
                    "xyz": [[v if math.isfinite(v) else None for v in row]
                            for row in positions.cpu().tolist()],
                }
            objects.append(obj)
        return objects

    @torch.no_grad()
    def observe_observation_memory(self, bank, *, fine_capacity, fine_source, coarse_source):
        """The two actual slices of the completed fused Observation Memory."""
        slices = (("fine", 0, fine_capacity, fine_source),
                  ("coarse", fine_capacity, bank.mask.shape[1], coarse_source))
        self.encoding_row["observation_memory"] = {
            "capacity": bank.mask.shape[1],
            "feature_dim": bank.features.shape[-1],
            "banks": [{
                "name": name, "source_stage": source, "slot_offset": start,
                "capacity": end - start,
                "objects": self._memory_positions(
                    bank.xyz[:, start:end], bank.mask[:, start:end], slot_offset=start),
            } for name, start, end, source in slices],
        }

    @torch.no_grad()
    def observe_structure_state(self, features, xyz, mask, *, layer_index):
        """One actual initial state or completed layer, never a replay."""
        if layer_index is None:
            self.encoding_row["structure_memory"] = {"states": [], "output": None}
        self.encoding_row["structure_memory"]["states"].append({
            "layer_index": layer_index,
            "capacity": mask.shape[1],
            "feature_dim": features.shape[-1],
            "objects": self._memory_positions(xyz, mask),
        })

    @torch.no_grad()
    def observe_structure_output(self, bank):
        """Record the actual final feature bank after optional output norm.

        The reference positions are those of the last state, also for a
        zero-layer encoder; don't copy them into a second position array.
        """
        structure = self.encoding_row["structure_memory"]
        finite = torch.isfinite(bank.features).all(dim=-1)
        counts = bank.mask.sum(dim=-1).cpu().tolist()
        nonfinite = (bank.mask & ~finite).sum(dim=-1).cpu().tolist()
        structure["output"] = {
            "capacity": bank.mask.shape[1],
            "feature_dim": bank.features.shape[-1],
            "reference_state_index": len(structure["states"]) - 1,
            "objects": [{
                "batch_index": b, "valid_tokens": count,
                "nonfinite_feature_tokens": bad,
            } for b, (count, bad) in enumerate(zip(counts, nonfinite))],
        }

    @torch.no_grad()
    def observe_neighborhood(self, geometry, scales):
        """Per-object density evidence before and after the actual radius.

        Transfer only compact anchor-level summaries, never raw points,
        learned features or full edge banks. Padding does not participate.
        A short candidate prefix (too few real sources) is distinguished
        from radius pruning. Empty and true zero-distance cases stay
        visible; no model decision is made from these observations.
        """
        sources = geometry.source_mask.sum(dim=-1).cpu().tolist()
        anchors = geometry.anchor_mask.cpu()
        rows = []
        for scale in scales:
            length = scale.mask.shape[-1]
            candidates = geometry.valid[..., :length]
            distances = geometry.distances[..., :length]
            available = candidates.sum(dim=-1)
            kth = distances.gather(-1, (available - 1).clamp_min(0)[..., None])
            coincident = candidates & (distances == 0)
            # All long-lived report values are Python data. These copies
            # are intentionally limited to the explicit diagnostic path.
            pre = available.cpu()
            post = scale.count.squeeze(-1).cpu()
            farthest = kth.squeeze(-1).cpu()
            rms = scale.rms.squeeze(-1).cpu()
            radii = scale.radius.cpu().tolist()
            zeros = coincident.sum(dim=(-2, -1)).cpu().tolist()
            retained_zeros = (coincident & scale.mask).sum(dim=(-2, -1)).cpu().tolist()
            for b, valid in enumerate(anchors):
                before = pre[b, valid].tolist()
                after = post[b, valid].tolist()
                rows.append({
                    "batch_index": b, "configured_k": scale.k,
                    "radius_factor": scale.key[1], "use_eigenvalues": scale.key[2],
                    "source_valid_count": sources[b],
                    "anchor_valid_count": len(before),
                    "radius": radii[b],
                    "candidate_count_histogram": _count_histogram(before),
                    "retained_count_histogram": _count_histogram(after),
                    "short_candidate_anchors": sum(n < scale.k for n in before),
                    "radius_pruned_anchors": sum(a < p for p, a in zip(before, after)),
                    "empty_anchors": sum(n == 0 for n in after),
                    "short_retained_anchors": sum(n < scale.k for n in after),
                    "zero_distance_candidate_edges": zeros[b],
                    "zero_distance_retained_edges": retained_zeros[b],
                    "farthest_candidate_distance_range": _range(
                        farthest[b, valid & (pre[b] > 0)].tolist()),
                    "nonempty_rms_range": _range(
                        rms[b, valid & (post[b] > 0)].tolist()),
                })
        encoding = self.encoding_row
        stage_index = len(encoding["levels"]) - 1 if encoding is not None else None
        self.neighborhoods.append({
            # This is the first actual scale consumer, not an exclusive
            # owner: same-set geometry may also serve later levels.
            "encoding_ordinal": encoding["encoding_ordinal"] if encoding is not None else None,
            "first_consumer": ("stem" if stage_index == -1 else
                               f"encoder_stage_{stage_index}" if stage_index is not None else None),
            # Training observe_sample precedes the single-object encoding;
            # independent inference has no dataset draw identity.
            "draw_ordinal": (len(self.samples) - 1
                             if self.samples and len(sources) == 1 else None),
            "source_capacity": geometry.source_mask.shape[1],
            "anchor_capacity": geometry.anchor_mask.shape[1],
            "scales": rows,
        })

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
            "samples": self.samples, "neighborhoods": self.neighborhoods,
            "training_rollouts": self.training_rollouts,
            "assignment_matrices": self.assignment_matrices,
            "geometry_encodings": self.geometry_encodings,
            "geometry_positions_requested": self.geometry_positions,
            "sdpa_profile_requested": self.profile_sdpa,
            "sdpa_operator_events": self.sdpa,
            "unresolved_device_events": len(self.pending),
            "event_backpressure_syncs": self.event_backpressure_syncs,
        }
