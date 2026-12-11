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
                                 generation_session)
from rgformer.geometry import parameterize_plate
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
        self.register_parameter("device_marker", nn.Parameter(torch.zeros(()), requires_grad=False))
        self.actions = actions
        self.on_encode = on_encode
        self.on_step = on_step
        self.encodes = self.inits = self.steps = 0
        self.memory = object()
        self.last = None
        self.first = None  # test-only reference to the first emitted candidate
        self.eval()

    def encode(self, xyz):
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
        plate = parameterize_plate(raw)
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
        return generate(model, torch.zeros(2, 3),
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
        self.assertEqual(result.eos_record(), {
            "threshold_logit": 0., "bos_logit": 0., "last_finite_logit": 0.,
            "last_finite_step": 1, "max_accepted_add_logit": None,
            "terminal_eos_logit": 0.})
        # Higher threshold converts a positive but subthreshold logit to ADD.
        model = ScriptedDecoder(lambda i: (1., None) if i == 0 else (2., "plate"))
        result = self.run_model(model, eos_threshold=.8)
        self.assertEqual((result.termination, result.plate_count), ("eos", 1))
        self.assertEqual(result.eos_diagnostics.threshold_logit, eos_logit_threshold(.8))
        self.assertEqual(result.eos_diagnostics.max_accepted_add_logit, 1.)
        self.assertEqual(result.eos_diagnostics.terminal_eos_logit, 2.)

    def test_long_add_sequence_and_independent_cpu_snapshots(self):
        # No maximum plate count in the algorithm. Exercise a long scripted
        # sequence with a genuine EOS after 513 accepted candidates.
        model = ScriptedDecoder(lambda i: (-1., None) if i < 513 else (1., "raw"))
        result = self.run_model(model)
        self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                         ("eos", 513, 514))
        self.assertEqual((model.encodes, model.inits), (1, 1))
        self.assertEqual(result.eos_diagnostics.last_finite_step, 514)
        self.assertEqual(result.eos_diagnostics.max_accepted_add_logit, -1.)
        self.assertEqual(result.eos_diagnostics.terminal_eos_logit, 1.)
        self.assertEqual([p.center[0, 0].item() for p in result.plates], list(range(513)))
        for plate in result.plates:
            plate.validate_shapes()
            self.assertEqual(plate.center.device.type, "cpu")
            self.assertFalse(plate.center.requires_grad)
        # Snapshot does not alias a decoder output, even on CPU.
        model = ScriptedDecoder(lambda i: (-1., None) if i == 0 else (0., None))
        result = self.run_model(model)
        self.assertNotEqual(result.plates[0].center.data_ptr(), model.first.center.data_ptr())

    def test_duplicate_adds_keep_actual_history_and_order(self):
        # Identical geometry is not an EOS decision, and not a reason to
        # drop an ADD or replace the live Plate consumed at the next step.
        model = ScriptedDecoder(lambda i: (-1., None) if i < 5 else (1., None))
        step = model.decode_step

        def identical(*args, **kwargs):
            out, state = step(*args, **kwargs)
            raw = out.geometry_raw.clone()
            raw[:, :3] = 0.
            plate = parameterize_plate(raw)
            model.last = plate
            return out._replace(geometry_raw=raw, plate=plate), state

        with patch.object(model, "decode_step", side_effect=identical):
            result = self.run_model(model)
        self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                         ("eos", 5, 6))
        self.assertEqual((model.encodes, model.inits), (1, 1))
        for plate in result.plates:
            for actual, expected in zip(plate.tensors(), result.plates[0].tensors()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(len({plate.center.data_ptr() for plate in result.plates}), 5)

    def test_sample_runtime_scope_failure_is_unsafe_and_preserves_prefix(self):
        from contextlib import contextmanager
        from rgformer import generation as gen

        @contextmanager
        def failed_enter():
            raise RuntimeError("injected sample scope setup failure")
            yield

        model = ScriptedDecoder(lambda i: (1., None))
        with patch.object(gen, "_validate_call", return_value=failed_enter()):
            result = self.run_model(model)
        self.assertEqual((result.termination, result.recoverable, result.decode_steps,
                          model.encodes), ("runtime_error", False, 0, 0))
        self.assertIn("sample runtime setup", result.error_message)
        self.assertIsNone(result.eos_diagnostics.bos_logit)

        @contextmanager
        def failed_exit():
            yield
            raise RuntimeError("injected sample scope restoration failure")

        for last, expected in (((1., None), "runtime_error"),
                               ((-1., "raw"), "numerical_error"),
                               (KeyboardInterrupt("primary interrupt"), "cancelled")):
            with self.subTest(expected=expected):
                model = ScriptedDecoder(lambda i: (-1., None) if i == 0 else last)
                with patch.object(gen, "_validate_call", return_value=failed_exit()):
                    result = self.run_model(model)
                self.assertEqual((result.termination, result.recoverable,
                                  result.plate_count, result.decode_steps),
                                 (expected, False, 1, 2))
                self.assertIn("sample runtime restoration failed", result.error_message)
                self.assertIn("injected sample scope restoration failure", result.error_message)
                self.assertEqual(result.plates[0].center[0, 0].item(), 0.)
                self.assertEqual(result.eos_diagnostics.terminal_eos_logit,
                                 1. if expected == "runtime_error" else None)
                if expected == "cancelled":
                    self.assertIn("primary interrupt", result.error_message)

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

    def test_eos_evidence_distinguishes_reads_from_commits(self):
        import json
        from rgformer.generation import generation_execution_failure
        # The rejected second ADD has a closer-to-EOS score, but is not
        # included in the accepted-ADD maximum.
        result = self.run_model(ScriptedDecoder(
            lambda i: (-2., None) if i == 0 else (-.25, "raw")))
        self.assertEqual((result.termination, result.plate_count), ("numerical_error", 1))
        self.assertEqual(result.eos_record(), {
            "threshold_logit": 0., "bos_logit": -2., "last_finite_logit": -.25,
            "last_finite_step": 2, "max_accepted_add_logit": -2.,
            "terminal_eos_logit": None})
        # NaN/Inf are not evidence. The earlier finite score and its step survive.
        for value in (float("nan"), float("inf"), -float("inf")):
            result = self.run_model(ScriptedDecoder(
                lambda i: (-2., None) if i == 0 else (value, None)))
            self.assertEqual(result.eos_diagnostics.last_finite_step, 1)
            self.assertEqual(result.eos_diagnostics.last_finite_logit, -2.)
            self.assertIsNone(result.eos_diagnostics.terminal_eos_logit)
            json.dumps(result.eos_record(), allow_nan=False)
        # A threshold-crossing read followed by timeout is not EOS.
        clock = Clock()
        model = ScriptedDecoder(lambda i: (3., "raw"),
                                on_step=lambda i: clock.advance(2.))
        with patch("rgformer.generation.time.monotonic", clock):
            result = self.run_model(model, timeout_seconds=1.)
        self.assertEqual(result.termination, "timeout")
        self.assertEqual(result.eos_diagnostics.bos_logit, 3.)
        self.assertIsNone(result.eos_diagnostics.terminal_eos_logit)
        self.assertIsNone(result.eos_diagnostics.max_accepted_add_logit)
        # Actual EOS survives as historical evidence if runtime restoration fails.
        result = self.run_model(ScriptedDecoder(lambda i: (3., "raw")))
        failed, extra = generation_execution_failure(RuntimeError("restore"),
                                                     "runtime_restore",
                                                     torch.device("cpu"), result)
        self.assertFalse(failed.normal_eos)
        self.assertEqual(extra["previous_generation_termination"], "eos")
        self.assertEqual(failed.eos_record(), result.eos_record())
        self.assertEqual(failed.eos_diagnostics.terminal_eos_logit, 3.)
        # No decoder call: never fabricate a BOS or terminal score.
        result = self.run_model(ScriptedDecoder(lambda i: (3., None)), cancelled=lambda: True)
        self.assertEqual(result.decode_steps, 0)
        self.assertIsNone(result.eos_diagnostics.last_finite_step)
        self.assertIsNone(result.eos_diagnostics.bos_logit)
        self.assertIsNone(result.eos_diagnostics.terminal_eos_logit)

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
        for boundary in ("_copy_add_geometry", "_accepted_snapshot"):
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
        for boundary in ("_copy_add_geometry", "_geometry_payload_is_valid",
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

    def test_guard_after_invalid_add_validation(self):
        from rgformer import generation as gen
        # The completed validation is a stop boundary even if its result is
        # invalid. A concurrent cancellation takes precedence over timeout;
        # no invalid second candidate can enter the history or result.
        for cancel, expected in ((False, "timeout"), (True, "cancelled")):
            event, clock = Event(), Clock()
            original = gen._geometry_payload_is_valid

            def validate(payload):
                valid = original(payload)
                if not valid:
                    clock.advance(2.)
                    if cancel:
                        event.set()
                return valid

            model = ScriptedDecoder(lambda i: (-1., None if i == 0 else "raw"))
            with (patch.object(gen, "_geometry_payload_is_valid", side_effect=validate),
                  patch.object(gen.time, "monotonic", clock)):
                result = self.run_model(model, timeout_seconds=1., cancelled=event.is_set)
            self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                             (expected, 1, 2))
            self.assertEqual(result.recoverable, not cancel)

    def test_packed_add_checks_every_field_and_never_reads_terminal_candidate(self):
        from rgformer import generation as gen
        # Actual shared generator: one packed transfer and one CPU finite
        # check per ADD; terminal geometry is not copied or inspected.
        model = ScriptedDecoder(lambda i: (-1., None) if i < 2 else (1., "raw"))
        with patch.object(gen, "_copy_add_geometry", wraps=gen._copy_add_geometry) as copied, \
             patch.object(gen, "_geometry_payload_is_valid",
                          wraps=gen._geometry_payload_is_valid) as checked, \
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

    def test_packed_transfer_failure_keeps_prior_add(self):
        from rgformer import generation as gen
        calls = 0
        real_copy = gen._copy_add_geometry

        def second_copy(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise torch.OutOfMemoryError("injected packed transfer failure")
            return real_copy(*args)

        model = ScriptedDecoder(lambda i: (-1., None))
        with patch.object(gen, "_copy_add_geometry", side_effect=second_copy):
            result = self.run_model(model)
        self.assertEqual((result.termination, result.plate_count, result.decode_steps),
                         ("resource_error", 1, 2))
        self.assertTrue(result.recoverable)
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
        # Prove identical full input in the DB-backed caller and the
        # independent TXT caller; the generator itself never opens the DB.
        with SnapshotIndex(base["data"]["database"]) as index:
            dataset = PlateDataset(index)
            sample = dataset[1]
        torch.testing.assert_close(xyz, sample["xyz"], rtol=0, atol=0)
        # No h0 initialization: as in deployment after model construction.
        model = RGFormer(cfg["model"]).to(device)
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
                result = generate(model, xyz, amp=amp, eos_threshold=.5, timeout_seconds=30.)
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
            result = generate(model, xyz, amp=amp, eos_threshold=.5, timeout_seconds=30.)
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
