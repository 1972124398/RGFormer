"""Autonomous generation decisions, runtime guard and real RGFormer integration."""
from pathlib import Path
from threading import Event
import math
import unittest
from unittest.mock import patch

import torch
from torch import nn

from rgformer.config import inference_config, load_training_config
from rgformer.data import PlateDataset, SnapshotIndex, read_xyz
from rgformer.decoder import DecodeOutput
from rgformer.generation import (eos_logit_threshold, generate,
                                 generation_session, sample_inference_input)
from rgformer.geometry import Plate, parameterize_plate
from rgformer.model import RGFormer

ROOT = Path(__file__).resolve().parents[1]


class Clock:
    def __init__(self):
        self.value = 10.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class ScriptedDecoder(nn.Module):
    """Only for controlling actions and injecting errors at precise boundaries."""
    def __init__(self, actions, *, on_encode=None, on_step=None):
        super().__init__()
        self.actions = actions
        self.on_encode = on_encode
        self.on_step = on_step
        self.encodes = self.inits = self.steps = 0
        self.memory = object()
        self.last = None
        self.first = None  # test-only reference to the first emitted candidate
        self.eval()

    def encode(self, points, mask):
        assert torch.is_inference_mode_enabled()
        self.encodes += 1
        if self.on_encode:
            self.on_encode()
        return self.memory

    def init_decode_state(self, memory):
        assert memory is self.memory
        self.inits += 1
        return 0

    def decode_step(self, memory, state, prev_plate=None):
        assert torch.is_inference_mode_enabled()
        assert memory is self.memory and state == self.steps
        assert prev_plate is self.last
        self.steps += 1
        if self.on_step:
            self.on_step(state)
        action = self.actions(state)
        if isinstance(action, BaseException):
            raise action
        logit, bad = action
        raw = torch.tensor([[float(state), 0., 0., 1., 0., 0.,
                             0., 1., 0., 0., 0., 0.]])
        plate = parameterize_plate(raw, 1e-5)
        if bad == "raw":
            raw[0, 3] = float("nan")
        if bad == "plate":
            plate.rotation[0, 0, 0] = float("inf")
        self.last = plate
        if state == 0:
            self.first = plate
        return DecodeOutput(raw, plate, torch.tensor([logit], dtype=torch.float32)), state + 1


class TestGeneration(unittest.TestCase):
    def run_model(self, model, **kwargs):
        options = dict(amp="fp32", eos_threshold=.5, timeout_seconds=None)
        options.update(kwargs)
        return generate(model, torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool),
                        **options)

    def test_threshold_and_empty_eos_ignores_terminal_geometry(self):
        self.assertEqual(eos_logit_threshold(.5), 0.)
        self.assertAlmostEqual(eos_logit_threshold(.8), math.log(4.))
        for p in (0., 1., float("nan"), float("inf"), True):
            with self.subTest(p=p), self.assertRaises(ValueError):
                eos_logit_threshold(p)
        model = ScriptedDecoder(lambda i: (0., "raw"))
        result = self.run_model(model)
        self.assertTrue(result.normal_eos)
        self.assertEqual(result.plate_count, 0)
        self.assertEqual((model.encodes, model.inits, result.decode_steps), (1, 1, 1))
        # Higher threshold converts a positive but subthreshold logit to ADD.
        model = ScriptedDecoder(lambda i: (1., None) if i == 0 else (2., "plate"))
        result = self.run_model(model, eos_threshold=.8)
        self.assertEqual((result.termination, result.plate_count), ("eos", 1))

    def test_long_add_sequence_and_independent_cpu_snapshots(self):
        # No maximum plate count in the algorithm. Exercise a long scripted
        # sequence with a genuine EOS after 513 accepted candidates.
        model = ScriptedDecoder(lambda i: (-1., None) if i < 513 else (1., "raw"))
        result = self.run_model(model)
        self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                         ("eos", 513, 514))
        self.assertEqual((model.encodes, model.inits), (1, 1))
        self.assertEqual([p.center[0, 0].item() for p in result.plates], list(range(513)))
        for plate in result.plates:
            plate.validate_shapes()
            self.assertEqual(plate.center.device.type, "cpu")
            self.assertFalse(plate.center.requires_grad)
        # Snapshot does not alias a decoder output, even on CPU.
        model = ScriptedDecoder(lambda i: (-1., None) if i == 0 else (0., None))
        result = self.run_model(model)
        self.assertNotEqual(result.plates[0].center.data_ptr(), model.first.center.data_ptr())

    def test_raw_parameterized_and_eos_nonfinite_preserve_prior_add(self):
        for action in ((float("nan"), None), (float("inf"), None),
                       (-float("inf"), None), (-1., "raw"), (-1., "plate")):
            with self.subTest(action=action):
                model = ScriptedDecoder(lambda i: (-1., None) if i == 0 else action)
                result = self.run_model(model)
                self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                                 ("numerical_error", 1, 2))
                self.assertEqual(result.error_type, "FloatingPointError")
                self.assertTrue(result.recoverable)
                self.assertEqual(result.plates[0].center[0, 0].item(), 0.)

    def test_prediction_metadata_and_unused_terminal_geometry(self):
        # The actual action boundary must not promote a malformed logit
        # or read terminal geometry, even when that geometry is absent.
        for invalid in (torch.tensor([1.], dtype=torch.float64),
                        torch.ones(1, 1), torch.ones(2),
                        torch.empty(1, device="meta")):
            with self.subTest(dtype=invalid.dtype, shape=invalid.shape,
                              device=invalid.device):
                model = ScriptedDecoder(lambda i: (1., None))
                step = model.decode_step
                def bad_logit(*args, **kwargs):
                    out, state = step(*args, **kwargs)
                    return out._replace(eos_logits=invalid), state
                with patch.object(model, "decode_step", side_effect=bad_logit):
                    result = self.run_model(model)
                self.assertFalse(result.normal_eos)
                self.assertEqual((result.plate_count, result.error_type),
                                 (0, "ValueError"))

        model = ScriptedDecoder(lambda i: (-1., None) if i == 0 else (0., None))
        step = model.decode_step
        def unused_terminal(*args, **kwargs):
            out, state = step(*args, **kwargs)
            if state == 2:
                out = out._replace(geometry_raw=None, plate=None)
            return out, state
        with patch.object(model, "decode_step", side_effect=unused_terminal):
            result = self.run_model(model)
        self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                         ("eos", 1, 2))

    def test_pre_cancel_and_timeout_before_encoding(self):
        event = Event()
        event.set()
        model = ScriptedDecoder(lambda i: (1., None))
        result = self.run_model(model, cancelled=event.is_set)
        self.assertEqual((result.termination, result.plate_count, model.encodes),
                         ("cancelled", 0, 0))
        self.assertFalse(result.recoverable)
        clock = Clock()
        def delay_first_check():
            clock.advance(2.)
            return False
        with patch("rgformer.generation.time.monotonic", clock):
            result = self.run_model(model, timeout_seconds=1., cancelled=delay_first_check)
        self.assertEqual((result.termination, model.encodes), ("timeout", 0))

    def test_timeout_in_encoding_and_after_decode_even_on_eos(self):
        clock = Clock()
        model = ScriptedDecoder(lambda i: (1., None), on_encode=lambda: clock.advance(2.))
        with patch("rgformer.generation.time.monotonic", clock):
            result = self.run_model(model, timeout_seconds=1.)
        self.assertEqual((result.termination, result.decode_steps, result.elapsed_seconds),
                         ("timeout", 0, 2.))
        clock = Clock()
        model = ScriptedDecoder(lambda i: (-1., None) if i == 0 else (1., None),
                                on_step=lambda i: clock.advance(2.) if i == 1 else None)
        with patch("rgformer.generation.time.monotonic", clock):
            result = self.run_model(model, timeout_seconds=1.)
        self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                         ("timeout", 1, 2))

    def test_guard_after_geometry_and_after_snapshot_prevents_add(self):
        from rgformer import generation as gen
        for boundary in ("_copy_add_geometry", "_geometry_payload_is_finite", "_accepted_snapshot"):
            with self.subTest(boundary=boundary):
                clock = Clock()
                original = getattr(gen, boundary)
                def delayed(*args):
                    value = original(*args)
                    clock.advance(2.)
                    return value
                model = ScriptedDecoder(lambda i: (-1., None))
                with patch("rgformer.generation.time.monotonic", clock), patch.object(gen, boundary, delayed):
                    result = self.run_model(model, timeout_seconds=1.)
                self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                                 ("timeout", 0, 1))

    def test_completed_boundaries_cancel_before_commit_and_eos(self):
        from rgformer import generation as gen
        # Cancellation and expiry arrive together on a second ADD or on the
        # synchronized terminal logit. Keep the first committed plate only.
        for boundary in ("_copy_add_geometry", "_geometry_payload_is_finite",
                         "_accepted_snapshot", "validate_eos_logit"):
            with self.subTest(boundary=boundary):
                event, clock = Event(), Clock()
                original = getattr(gen, boundary)
                calls = 0

                def finish(*args, **kwargs):
                    nonlocal calls
                    value = original(*args, **kwargs)
                    calls += 1
                    if calls == 2:
                        clock.advance(2.)
                        event.set()
                    return value

                model = ScriptedDecoder(
                    lambda i: (1., "raw") if i == 1 and boundary == "validate_eos_logit"
                    else (-1., None))
                with (patch.object(gen, boundary, side_effect=finish),
                      patch.object(gen.time, "monotonic", clock)):
                    result = self.run_model(model, timeout_seconds=1., cancelled=event.is_set)
                self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                                 ("cancelled", 1, 2))
                self.assertFalse(result.recoverable)
                self.assertEqual(result.elapsed_seconds, 2.)
                self.assertEqual(result.plates[0].center[0, 0].item(), 0.)
                self.assertEqual(model.steps, 2)

    def test_encoding_completion_guard_and_unguarded_path(self):
        from rgformer import generation as gen
        # No guard means the mandatory logit read will synchronize the
        # dependent encode/decode work; do not request an extra encode sync.
        model = ScriptedDecoder(lambda i: (1., None))
        with patch.object(gen, "_sync_encoding", wraps=gen._sync_encoding) as sync:
            result = self.run_model(model)
        self.assertTrue(result.normal_eos)
        sync.assert_not_called()
        # If encoding may stop the sample, its actual completion is a guard
        # boundary, including a cancellation arriving during the sync.
        event = Event()
        model = ScriptedDecoder(lambda i: (1., None))
        with patch.object(gen, "_sync_encoding", side_effect=lambda device: event.set()) as sync:
            result = self.run_model(model, cancelled=event.is_set)
        sync.assert_called_once_with(torch.device("cpu"))
        self.assertEqual((result.termination, result.decode_steps, model.encodes, model.inits),
                         ("cancelled", 0, 1, 1))
        self.assertFalse(result.recoverable)

    def test_packed_add_geometry_exact_cpu_storage_and_metadata(self):
        from rgformer import generation as gen
        # The raw values and all four parameter tensors survive transport
        # exactly, including signed zero, a tiny finite value and a
        # non-contiguous rotation matrix. No precision conversion.
        for device in [torch.device("cpu")] + (
                [torch.device("cuda:0")] if torch.cuda.is_available() else []):
            with self.subTest(device=device), torch.inference_mode():
                raw = torch.arange(12, dtype=torch.float32, device=device).reshape(1, 12)
                raw[0, 1] = -0.
                raw[0, 2] = 2.**-100
                plate = Plate(
                    torch.tensor([[-0., .125, -2.**-100]], device=device),
                    torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]],
                                 device=device).transpose(1, 2),
                    torch.tensor([[.125, .25]], device=device),
                    torch.tensor([[.015625]], device=device))
                self.assertFalse(plate.rotation.is_contiguous())
                expected = torch.cat((raw.flatten(),
                                      *(v.flatten() for v in plate.as_dict().values()))).cpu()
                payload = gen._copy_add_geometry(raw, plate, device)
                self.assertEqual((payload.device.type, payload.dtype, payload.shape),
                                 ("cpu", torch.float32, torch.Size([27])))
                self.assertTrue(gen._geometry_payload_is_finite(payload))
                self.assertTrue(torch.equal(payload.view(torch.int32),
                                            expected.view(torch.int32)))
                saved = gen._accepted_snapshot(payload)
                saved.validate_shapes()
                saved_values = torch.cat(tuple(v.flatten() for v in saved.as_dict().values()))
                self.assertTrue(torch.equal(saved_values.view(torch.int32),
                                            expected[12:].view(torch.int32)))
                for v in saved.as_dict().values():
                    self.assertFalse(v.requires_grad)
                    self.assertEqual(v.untyped_storage().nbytes(), 15*4)
                    self.assertNotEqual(v.untyped_storage().data_ptr(),
                                        payload.untyped_storage().data_ptr())
                # Each accepted candidate owns its own storage, not the raw
                # payload, input tensors or a later accepted candidate.
                second = gen._accepted_snapshot(payload)
                raw.zero_()
                for v in plate.as_dict().values():
                    v.zero_()
                payload.fill_(float("nan"))
                self.assertTrue(torch.equal(
                    torch.cat(tuple(v.flatten() for v in saved.as_dict().values())).view(torch.int32),
                    expected[12:].view(torch.int32)))
                saved.center.fill_(9.)
                self.assertTrue(torch.equal(second.center.flatten().view(torch.int32),
                                            expected[12:15].view(torch.int32)))
                self.assertTrue(torch.equal(saved.rotation.flatten().view(torch.int32),
                                            expected[15:24].view(torch.int32)))
                # A bad raw dtype/shape or malformed parameter tensor
                # cannot become an apparently valid packed FP32 candidate.
                for bad_raw in (raw.double(), raw[:, :11], raw.reshape(12)):
                    with self.assertRaises(ValueError):
                        gen._copy_add_geometry(bad_raw, plate, device)
                malformed = Plate(plate.center, plate.rotation, plate.extent[:, :1],
                                  plate.thickness)
                with self.assertRaises(ValueError):
                    gen._copy_add_geometry(raw, malformed, device)

    def test_packed_add_checks_every_field_and_never_reads_terminal_candidate(self):
        from rgformer import generation as gen
        # Actual shared generator: one packed transfer and one CPU finite
        # check per ADD; terminal geometry is not copied or inspected.
        model = ScriptedDecoder(lambda i: (-1., None) if i < 2 else (1., "raw"))
        with patch.object(gen, "_copy_add_geometry", wraps=gen._copy_add_geometry) as copied, \
             patch.object(gen, "_geometry_payload_is_finite",
                          wraps=gen._geometry_payload_is_finite) as checked, \
             patch.object(gen, "_accepted_snapshot", wraps=gen._accepted_snapshot) as accepted:
            result = self.run_model(model)
        self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                         ("eos", 2, 3))
        self.assertEqual((copied.call_count, checked.call_count, accepted.call_count), (2, 2, 2))
        for call in checked.call_args_list:
            self.assertEqual(call.args[0].device.type, "cpu")
            self.assertEqual(call.args[0].numel(), 27)
        # Inject each type of actual non-finite FP32 output on the second
        # ADD. The first accepted plate remains intact, and no invalid
        # candidate is committed or becomes history.
        for field in ("raw", "center", "rotation", "extent", "thickness"):
            with self.subTest(field=field):
                model = ScriptedDecoder(lambda i: (-1., None))
                step = model.decode_step
                def bad_second(*args, **kwargs):
                    out, state = step(*args, **kwargs)
                    if state == 2:
                        value = out.geometry_raw if field == "raw" else getattr(out.plate, field)
                        value.fill_(float("inf"))
                    return out, state
                with patch.object(model, "decode_step", side_effect=bad_second):
                    result = self.run_model(model)
                self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                                 ("numerical_error", 1, 2))
                self.assertEqual(result.error_type, "FloatingPointError")
                self.assertEqual(result.plates[0].center[0, 0].item(), 0.)

    def test_packed_transfer_failure_and_cancellation_keep_prior_add(self):
        from rgformer import generation as gen
        for failure in ("oom", "cancel"):
            with self.subTest(failure=failure):
                event = Event()
                calls = 0
                real_copy = gen._copy_add_geometry
                def second_copy(*args):
                    nonlocal calls
                    calls += 1
                    if calls == 2 and failure == "oom":
                        raise torch.OutOfMemoryError("injected packed transfer failure")
                    payload = real_copy(*args)
                    if calls == 2:
                        event.set()
                    return payload
                model = ScriptedDecoder(lambda i: (-1., None))
                with patch.object(gen, "_copy_add_geometry", side_effect=second_copy):
                    result = self.run_model(model, cancelled=event.is_set)
                self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                                 ("resource_error" if failure == "oom" else "cancelled", 1, 2))
                self.assertEqual(result.recoverable, failure == "oom")
                self.assertEqual(result.plates[0].center[0, 0].item(), 0.)

    def test_cancellation_after_decode_and_keyboard_interrupt(self):
        event = Event()
        model = ScriptedDecoder(lambda i: (-1., None),
                                on_step=lambda i: event.set() if i == 1 else None)
        result = self.run_model(model, cancelled=event.is_set)
        self.assertEqual((result.termination, result.plate_count), ("cancelled", 1))
        model = ScriptedDecoder(lambda i: (-1., None) if i == 0 else KeyboardInterrupt())
        result = self.run_model(model)
        self.assertEqual((result.termination, result.plate_count, result.error_type),
                         ("cancelled", 1, "KeyboardInterrupt"))
        self.assertFalse(result.recoverable)

    def test_exception_classes_and_partial_results(self):
        for exc, status, recoverable in (
            (torch.OutOfMemoryError("injected OOM"), "resource_error", True),
            (MemoryError("injected host allocation"), "resource_error", True),
            (RuntimeError("DefaultCPUAllocator: can't allocate memory"), "resource_error", True),
            (FloatingPointError("bad numerical kernel"), "numerical_error", True),
            (RuntimeError("injected runtime failure"), "runtime_error", True),
            (ValueError("unexpected model contract failure"), "runtime_error", False),
        ):
            with self.subTest(exc=exc):
                model = ScriptedDecoder(lambda i: (-1., None) if i == 0 else exc)
                result = self.run_model(model)
                self.assertEqual((result.termination, result.plate_count), (status, 1))
                self.assertEqual(result.error_type, type(exc).__name__)
                self.assertEqual(result.error_message, str(exc))
                self.assertEqual(result.recoverable, recoverable)
        def fail_encode():
            raise torch.OutOfMemoryError("encoder OOM")
        result = self.run_model(ScriptedDecoder(lambda i: (1., None), on_encode=fail_encode))
        self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                         ("resource_error", 0, 0))

    def test_unsafe_cuda_runtime_classification(self):
        from rgformer.generation import _classify_error
        device = torch.device("cuda:0")
        for message in ("CUDA error: an illegal memory access was encountered",
                        "CUDA error: device-side assert triggered"):
            self.assertEqual(_classify_error(RuntimeError(message), device),
                             ("runtime_error", False))
        self.assertEqual(_classify_error(torch.OutOfMemoryError("CUDA out of memory"), device),
                         ("resource_error", True))

    def test_invalid_configuration_is_not_a_sample_failure(self):
        model = ScriptedDecoder(lambda i: (1., None))
        for kw in (dict(timeout_seconds=0), dict(timeout_seconds=float("nan")),
                   dict(eos_threshold=1), dict(amp="fp16")):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.run_model(model, **kw)
        model.train()
        with self.assertRaises(ValueError):
            self.run_model(model)
        self.assertEqual(model.encodes, 0)


class TestRealGeneration(unittest.TestCase):
    def _run(self, device, amp):
        torch.manual_seed(326)
        base = load_training_config(ROOT / "configs/smoke.yaml")
        cfg = inference_config(base)
        cfg["amp"] = amp
        xyz = read_xyz(ROOT / "examples/database/scans/sample_002.txt")
        sampled = sample_inference_input(xyz, cfg)
        # Prove identical input sampling in the DB-backed caller and the
        # independent TXT caller; the generator itself never opens the DB.
        with SnapshotIndex(base["data"]["database"]) as index:
            dataset = PlateDataset(index, cfg["data"]["num_points"],
                                   cfg["data"]["sampling"]["grid_resolution"],
                                   cfg["sampling_seed"])
            sample = dataset[1]
        torch.testing.assert_close(sampled.points, sample["points"])
        self.assertTrue(torch.equal(sampled.mask, sample["point_mask"]))
        x = sampled.points[None].to(device)
        mask = sampled.mask[None].to(device)
        # No h0 initialization: as in deployment after model construction.
        model = RGFormer(cfg["model"], cfg["geometry"]).to(device)
        model.train()
        model.decoder.eval()
        model.decoder.requires_grad_(False)
        old_modes = tuple(m.training for m in model.modules())
        runtime = model.runtime_settings()
        runtime["checkpoint"] = dict.fromkeys(runtime["checkpoint"], True)
        model.set_runtime(**runtime)
        old_precision = torch.get_float32_matmul_precision()
        cfg["compute"]["matmul_precision"] = "highest"
        actual_geometries, projection_calls = [], []
        handles = []
        for layer in model.decoder.layers:
            for branch in (layer.structure_read, layer.observation_read):
                for module in (branch.attention.k, branch.attention.v):
                    handles.append(module.register_forward_hook(lambda *args: projection_calls.append(1)))

        # The true network, memory, caches, and geometry heads execute. Only
        # the EOS logit is injected to ensure a deterministic 2-ADD+EOS
        # integration sequence; no claim about learned EOS/geometry quality.
        def control_eos(module, inputs, output):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(torch.is_autocast_enabled(device), amp == "bf16")
            self.assertEqual(output.geometry_raw.dtype, torch.float32)
            self.assertEqual(output.eos_logits.dtype, torch.float32)
            actual_geometries.append({k: v.detach().cpu().clone()
                                      for k, v in output.plate.as_dict().items()})
            logit = -2. if len(actual_geometries) <= 2 else 2.
            return output._replace(eos_logits=torch.full_like(output.eos_logits, logit))
        handles.append(model.prediction_heads.register_forward_hook(control_eos))
        try:
            with generation_session(model, cfg):
                self.assertTrue(all(not m.training for m in model.modules()))
                self.assertTrue(all(not x for x in model.runtime_settings()["checkpoint"].values()))
                result = generate(model, x, mask, amp=amp, eos_threshold=.5, timeout_seconds=30.)
                self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                                 ("eos", 2, 3), result.error_message)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(len(projection_calls), 4 * len(model.decoder.layers))
        self.assertEqual(len(actual_geometries), 3)
        for plate, geometry in zip(result.plates, actual_geometries):
            for name, value in plate.as_dict().items():
                self.assertTrue(torch.equal(value.contiguous().view(torch.int32),
                                            geometry[name].contiguous().view(torch.int32)), name)
            self.assertEqual(plate.center.device.type, "cpu")
            self.assertFalse(plate.center.requires_grad)
        self.assertEqual(model.runtime_settings(), runtime)
        self.assertEqual(tuple(m.training for m in model.modules()), old_modes)
        self.assertEqual(torch.get_float32_matmul_precision(), old_precision)
        # Real unmodified action decision, using a constant EOS Head bias.
        with torch.no_grad():
            model.prediction_heads.eos.last.weight.zero_()
            model.prediction_heads.eos.last.bias.fill_(1.)
        with generation_session(model, cfg):
            result = generate(model, x, mask, amp=amp, eos_threshold=.5, timeout_seconds=30.)
            self.assertEqual((result.termination, result.plate_count), ("eos", 0), result.error_message)

        # Even caller-side scoring/other exceptions restore mixed modes
        # and execution settings; weights and RNG are a separate transaction.
        with self.assertRaisesRegex(RuntimeError, "caller failure"):
            with generation_session(model, cfg):
                raise RuntimeError("caller failure")
        self.assertEqual(model.runtime_settings(), runtime)
        self.assertEqual(tuple(m.training for m in model.modules()), old_modes)
        self.assertEqual(torch.get_float32_matmul_precision(), old_precision)
        self.assertTrue(all(not p.requires_grad for p in model.decoder.parameters()))

    def test_cpu_fp32(self):
        self._run("cpu", "fp32")

    def test_cpu_bf16(self):
        self._run("cpu", "bf16")

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "target CUDA BF16 device unavailable")
    def test_cuda_bf16(self):
        self._run("cuda", "bf16")


if __name__ == "__main__":
    unittest.main()
