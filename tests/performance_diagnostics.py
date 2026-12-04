"""EC-16: actual backend measurements, not mock performance numbers."""
from dataclasses import asdict
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

import diagnose
from rgformer.checkpoint import atomic_save_checkpoint
from rgformer.diagnostics import run_inference_diagnostic, run_training_diagnostic
from rgformer.measurement import Measurement
from rgformer.model import RGFormer
from rgformer.training import TrainingEngine, _stage_batches
from tests.checkpoint_files import make_last
from tests.training_engine import smoke_config, ROOT


class TestPerformanceDiagnostics(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)
        precision = torch.get_float32_matmul_precision()
        self.addCleanup(torch.set_float32_matmul_precision, precision)

    def _actual_window(self, measured):
        engine = TrainingEngine(smoke_config())
        m = Measurement(torch.device("cpu"))
        try:
            engine._initialize()
            stage = engine.stages[0]
            engine._begin_stage(stage)
            with _stage_batches(engine.index, stage, engine.sampling_seed) as batches:
                if measured:
                    m.begin()
                    with m.activate():
                        record = engine._window(batches, stage.effective_loss)
                    m.finish()
                else:
                    record = engine._window(batches, stage.effective_loss)
            return (asdict(record), engine.model.state_dict(), engine.ema.state_dict(),
                    torch.get_rng_state().clone(), m.report())
        finally:
            engine.index.close()

    def test_measurement_preserves_real_update_and_rng(self):
        plain = self._actual_window(False)
        timed = self._actual_window(True)
        self.assertEqual(plain[0], timed[0])
        for expected, actual in zip(plain[1:3], timed[1:3]):
            self.assertEqual(expected.keys(), actual.keys())
            for name in expected:
                self.assertTrue(torch.equal(expected[name], actual[name]), name)
        self.assertTrue(torch.equal(plain[3], timed[3]))
        m = timed[4]
        self.assertTrue(m["complete"])
        self.assertIsNone(m["cuda_memory"])
        rows = m["timings"]
        # One coarse encode/decode per actual sample, not per layer or token.
        self.assertEqual(rows["train.encode"]["calls"], len(m["samples"]))
        self.assertEqual(rows["train.decode"]["calls"], len(m["samples"]))
        for name in ("train.data_wait", "train.transfer", "train.match",
                     "match.cost_matrix", "match.hungarian",
                     "match.matched_recompute", "train.backward",
                     "train.adamw", "train.weight_ema"):
            self.assertGreater(rows[name]["calls"], 0)
            self.assertIsNone(rows[name]["device_stream_seconds"])
        for retired in ("encode.fixed_memory_kv", "train.decode_step",
                        "train.encode.gc", "train.encode.cgc", "match.to_cpu"):
            self.assertNotIn(retired, rows)
        self.assertEqual(m["sdpa_operator_events"], {})
        self.assertEqual(m["measurement_device"], "cpu")

    def _yaml(self):
        cfg = yaml.safe_load((ROOT / "configs/smoke.yaml").read_text(encoding="utf-8"))
        cfg["data"]["database"] = str(ROOT / "examples/database/index.sqlite3")
        # An explicitly diagnostic configuration: genuine network output,
        # with positive initial EOS bias so the test need not wait for timeout.
        cfg["model"]["prediction_heads"]["eos"]["bias_init"] = 5.0
        cfg["train"]["stages"][0]["updates"] = 4
        path = self.tmp / "diagnostic.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return path

    def test_training_cli_prefix_and_real_generation(self):
        cfg = self._yaml()
        out = self.tmp / "train"
        self.assertEqual(diagnose.main(["train", "--config", str(cfg), "--output", str(out),
                                        "--device", "cpu", "--ema-device", "cpu",
                                        "--timeout-seconds", "10"]), 0)
        p = out / "performance.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(doc["status"], "completed")
        self.assertEqual(doc["original_stage_updates"], 4)
        self.assertEqual(doc["progress"]["global_update"], 1)
        self.assertEqual(doc["progress"]["global_draws"], 2)
        self.assertEqual(doc["progress"]["global_backward_samples"], 2)
        self.assertEqual(len(doc["completed_updates"]), 1)
        self.assertEqual(doc["generation"]["termination"], "eos")
        self.assertEqual(doc["generation"]["decode_steps"], 1)
        self.assertEqual(doc["generation"]["accepted_plates"], 0)
        self.assertEqual({x.name for x in out.iterdir()}, {"performance.json"})
        before = p.read_bytes()
        with self.assertRaises(FileExistsError):
            run_training_diagnostic(config=cfg, output=out, device="cpu", ema_device="cpu")
        self.assertEqual(p.read_bytes(), before)

    def test_independent_checkpoint_and_timeout(self):
        cfg = smoke_config()
        cfg["evaluation"]["sample_count"] = 1
        path = self.tmp / "relocated.pt"
        atomic_save_checkpoint(path, make_last(cfg, ema=True))
        scan = ROOT / "examples/database/scans/sample_001.txt"
        with patch.object(RGFormer, "initialize_for_training",
                          side_effect=AssertionError("independent load may not initialize training")):
            doc = run_inference_diagnostic(checkpoint=path, input_path=scan,
                                           output=self.tmp / "infer", device="cpu", weights="ema")
            failed = run_inference_diagnostic(checkpoint=path, input_path=scan,
                                              output=self.tmp / "timeout", device="cpu",
                                              timeout_seconds=1e-9)
        self.assertEqual(doc["weights_kind"], "ema")
        self.assertEqual(doc["generation"]["termination"], "eos")
        rows = doc["measurements"][-1]["timings"]
        self.assertEqual(rows["infer.decode"]["calls"], 1)
        self.assertEqual(doc["generation"]["decode_steps"], 1)
        self.assertEqual(set(rows), {"infer.encode", "infer.decode"})
        self.assertEqual(failed["status"], "generation_failed")
        self.assertEqual(failed["generation"]["termination"], "timeout")
        self.assertFalse(failed["generation"]["normal_eos"])

    def test_opt_in_sdpa_observes_actual_first_steps(self):
        doc = run_training_diagnostic(config=self._yaml(), output=self.tmp / "profile",
                                      device="cpu", ema_device="cpu",
                                      profile_sdpa=True, timeout_seconds=10)
        self.assertEqual(doc["status"], "completed")
        update = next(r for r in doc["measurements"] if r["name"] == "training_update_1")
        self.assertTrue(update["sdpa_profile_requested"])
        self.assertEqual(set(update["sdpa_operator_events"]),
                         {"train.encode", "train.decode", "train.backward"})
        self.assertTrue(any("scaled_dot_product" in x["operator"] and x["calls"] > 0
                            for x in update["sdpa_operator_events"]["train.decode"]))
        generation = doc["measurements"][-1]
        self.assertEqual(set(generation["sdpa_operator_events"]),
                         {"infer.encode", "infer.decode"})
        self.assertTrue(any("scaled_dot_product" in x["operator"] and x["calls"] > 0
                            for x in generation["sdpa_operator_events"]["infer.decode"]))

    @unittest.skipUnless(torch.cuda.is_available(), "target CUDA unavailable")
    def test_cuda_actual_timing_and_peaks(self):
        doc = run_training_diagnostic(config=self._yaml(), output=self.tmp / "gpu",
                                      device="cuda:0", ema_device="cuda:0",
                                      skip_generation=True)
        row = next(r for r in doc["measurements"] if r["name"] == "training_update_1")
        self.assertGreater(row["timings"]["train.encode"]["device_stream_seconds"], 0)
        self.assertGreater(row["timings"]["train.backward"]["device_stream_seconds"], 0)
        self.assertEqual(row["unresolved_device_events"], 0)
        mem = row["cuda_memory"]
        self.assertGreaterEqual(mem["peak_allocated_bytes"], mem["baseline_allocated_bytes"])
        self.assertGreaterEqual(mem["peak_reserved_bytes"], mem["peak_allocated_bytes"])
