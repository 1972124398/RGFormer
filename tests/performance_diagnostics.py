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
from rgformer.diagnostics import run_inference_diagnostic, run_training_diagnostic
from rgformer.measurement import Measurement
from rgformer.model import RGFormer
from rgformer.training import TrainingEngine, _stage_batches
from tests.checkpoint_files import make_last, save_checkpoint_fixture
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
            with _stage_batches(engine.index, stage, draw_cursor=engine._draw_cursor) as batches:
                if measured:
                    m.begin()
                    with m.activate():
                        record = engine._window(batches)
                    m.finish()
                else:
                    record = engine._window(batches)
            return (asdict(record), engine.model.state_dict(), engine.ema.state_dict(),
                    torch.get_rng_state().clone(), m.report())
        finally:
            engine.index.close()

    def test_measurement_preserves_real_update_and_rng(self):
        plain = self._actual_window(False)
        timed = self._actual_window(True)
        # Measurement must preserve the actual update, not wall-clock
        # observations of two separate executions.
        timing_fields = {"window_seconds", "window_data_wait_seconds"}
        self.assertEqual({k: v for k, v in plain[0].items() if k not in timing_fields},
                         {k: v for k, v in timed[0].items() if k not in timing_fields})
        for record in (plain[0], timed[0]):
            self.assertGreaterEqual(record["window_data_wait_seconds"], 0.)
            self.assertGreaterEqual(record["window_seconds"],
                                    record["window_data_wait_seconds"])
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
        self.assertEqual(len(m["training_rollouts"]), len(m["samples"]))
        self.assertEqual(len(m["assignment_matrices"]), len(m["samples"]))
        for i, (sample, rollout, assignment) in enumerate(zip(
                m["samples"], m["training_rollouts"], m["assignment_matrices"])):
            n = sample["reference_plate_count"]
            self.assertEqual((rollout["draw_ordinal"], assignment["draw_ordinal"]), (i, i))
            self.assertEqual((rollout["validated_add_count"], rollout["decode_step_count"]),
                             (n, n + 1))
            self.assertGreaterEqual(rollout["prediction_check_blocks"], 1)
            self.assertEqual(assignment["prediction_plate_count"], n)
            self.assertEqual(assignment["reference_plate_count"], n)
            self.assertEqual(assignment["cost_entries"], n * n)
            self.assertEqual(assignment["host_matrix_bytes"], 8 * n * n)
            self.assertGreaterEqual(assignment["tiles"], 1)
            self.assertLessEqual(assignment["largest_tile_pairs"], 8192)
        self.assertEqual(m["sdpa_operator_events"], {})
        self.assertEqual(m["measurement_device"], "cpu")
        self.assertFalse(m["geometry_positions_requested"])
        self.assertEqual(len(m["geometry_encodings"]), len(m["samples"]))
        for i, (encoding, sample) in enumerate(zip(m["geometry_encodings"], m["samples"])):
            self.assertTrue(encoding["complete"])
            self.assertEqual(encoding["scope"], "dual_memory")
            self.assertEqual((encoding["encoding_ordinal"], encoding["draw_ordinal"]), (i, i))
            layout = encoding["stem_layout"]
            self.assertEqual(layout["valid_raw_points"], sample["input_point_count"])
            self.assertEqual(layout["organized_member_count"], sample["input_point_count"])
            self.assertEqual(encoding["point_aggregation"]["aggregated_records"],
                             sample["input_point_count"])
            self.assertEqual(encoding["levels"][0]["objects"][0]["valid_tokens"],
                             layout["leaf_count"])
            self.assertEqual([level["stage_index"] for level in encoding["levels"]],
                             [None, 0, 1, 2])
            for level in encoding["levels"]:
                obj = level["objects"][0]
                self.assertNotIn("positions", obj)
                self.assertLessEqual(obj["valid_tokens"], level["capacity"])
                if "compression" in obj:
                    c = obj["compression"]
                    self.assertEqual(c["aggregated_source_tokens"], c["valid_source_tokens"])
            observation = encoding["observation_memory"]
            fine, coarse = observation["banks"]
            self.assertEqual([fine["name"], coarse["name"]], ["fine", "coarse"])
            self.assertEqual(observation["capacity"], fine["capacity"] + coarse["capacity"])
            for bank in (fine, coarse):
                obj = bank["objects"][0]
                source = encoding["levels"][bank["source_stage"] + 1]["objects"][0]
                self.assertEqual(obj["valid_tokens"], min(source["valid_tokens"], bank["capacity"]))
                self.assertNotIn("positions", obj)
                self.assertEqual(obj["nonfinite_position_tokens"], 0)
            structure = encoding["structure_memory"]
            self.assertEqual([state["layer_index"] for state in structure["states"]], [None, 0])
            for state in structure["states"]:
                obj = state["objects"][0]
                self.assertEqual(obj["valid_tokens"], state["capacity"])
                self.assertNotIn("positions", obj)
                self.assertEqual(obj["nonfinite_position_tokens"], 0)
            self.assertEqual(structure["output"]["reference_state_index"], 1)
            self.assertEqual(structure["output"]["objects"][0]["nonfinite_feature_tokens"], 0)
        for neighborhood in m["neighborhoods"]:
            if neighborhood["encoding_ordinal"] is not None:
                self.assertEqual(neighborhood["encoding_ordinal"], neighborhood["draw_ordinal"])
                self.assertIsNotNone(neighborhood["first_consumer"])

    def _yaml(self):
        cfg = yaml.safe_load((ROOT / "configs/smoke.yaml").read_text(encoding="utf-8"))
        cfg["data"]["database"] = str(ROOT / "examples/database/index.sqlite3")
        # An explicitly diagnostic configuration: genuine network output,
        # with positive initial EOS bias so the test need not wait for timeout.
        cfg["model"]["prediction_heads"]["eos"]["bias_init"] = 5.0
        cfg["train"]["stages"][0]["updates"] = 4
        cfg["compute"]["stem_point_chunk"] = 7
        path = self.tmp / "diagnostic.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return path

    def test_training_cli_prefix_and_profiled_generation(self):
        cfg = self._yaml()
        out = self.tmp / "train"
        self.assertEqual(diagnose.main(["train", "--config", str(cfg), "--output", str(out),
                                        "--device", "cpu", "--ema-device", "cpu",
                                        "--timeout-seconds", "10", "--profile-sdpa",
                                        "--geometry-positions"]), 0)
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
        update = next(row for row in doc["measurements"] if row["name"] == "training_update_1")
        self.assertTrue(update["sdpa_profile_requested"])
        self.assertEqual(set(update["sdpa_operator_events"]),
                         {"train.encode", "train.decode", "train.backward"})
        generation = doc["measurements"][-1]
        self.assertTrue(doc["measurement_contract"]["geometry_positions_requested"])
        for measurement in (update, generation):
            self.assertTrue(measurement["geometry_positions_requested"])
            for encoding in measurement["geometry_encodings"]:
                reduction = encoding["point_aggregation"]
                n = encoding["stem_layout"]["valid_raw_points"]
                self.assertEqual(reduction["aggregated_records"], n)
                self.assertEqual(reduction["work_blocks"], (n + 6) // 7)
                self.assertEqual(reduction["largest_work_block"], min(n, 7))
                for level in encoding["levels"]:
                    obj = level["objects"][0]
                    self.assertEqual(len(obj["positions"]["xyz"]), obj["valid_tokens"])
                    self.assertEqual(len(obj["positions"]["input_indices"]), obj["valid_tokens"])
                    self.assertTrue(all(0 <= index < n for index in obj["positions"]["input_indices"]))
                    self.assertTrue(all(0 <= slot < level["capacity"]
                                        for slot in obj["positions"]["token_slots"]))
                structure = encoding["structure_memory"]
                for bank in (*encoding["observation_memory"]["banks"], *structure["states"]):
                    obj = bank["objects"][0]
                    positions = obj["positions"]
                    self.assertEqual(len(positions["xyz"]), obj["valid_tokens"])
                    offset = bank.get("slot_offset", 0)
                    self.assertTrue(all(offset <= slot < offset + bank["capacity"]
                                        for slot in positions["token_slots"]))
                    self.assertNotIn("source_indices", positions)
                    self.assertNotIn("input_indices", positions)
                    if positions["xyz"]:
                        xyz = torch.tensor(positions["xyz"])
                        self.assertEqual(obj["xyz_bounds"],
                                         torch.stack((xyz.amin(0), xyz.amax(0))).tolist())
                self.assertEqual(structure["output"]["reference_state_index"],
                                 len(structure["states"]) - 1)
        self.assertIsNone(generation["geometry_encodings"][0]["draw_ordinal"])
        self.assertEqual(set(generation["sdpa_operator_events"]),
                         {"infer.encode", "infer.decode"})
        for measurement, scope in ((update, "train.decode"), (generation, "infer.decode")):
            self.assertTrue(any("scaled_dot_product" in event["operator"] and event["calls"] > 0
                                for event in measurement["sdpa_operator_events"][scope]))
        self.assertEqual({x.name for x in out.iterdir()}, {"performance.json"})
        before = p.read_bytes()
        with self.assertRaises(FileExistsError):
            run_training_diagnostic(config=cfg, output=out, device="cpu", ema_device="cpu")
        self.assertEqual(p.read_bytes(), before)

    def test_independent_checkpoint_and_timeout(self):
        cfg = smoke_config()
        cfg["evaluation"]["sample_count"] = 1
        path = self.tmp / "relocated.pt"
        save_checkpoint_fixture(path, make_last(cfg, ema=True))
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
        evidence = doc["generation"]["eos_diagnostics"]
        self.assertEqual(evidence["last_finite_step"], 1)
        self.assertEqual(evidence["bos_logit"], evidence["terminal_eos_logit"])
        self.assertGreaterEqual(evidence["terminal_eos_logit"], evidence["threshold_logit"])
        self.assertEqual(set(rows), {"infer.encode", "infer.decode",
                                     "stem.static_geometry", "stem.point_aggregation"})
        encoding, = doc["measurements"][-1]["geometry_encodings"]
        self.assertIsNone(encoding["draw_ordinal"])
        self.assertTrue(encoding["complete"])
        self.assertEqual(encoding["stem_layout"]["valid_raw_points"],
                         doc["generation"]["input_points"])
        self.assertEqual(encoding["point_aggregation"]["aggregated_records"],
                         doc["generation"]["input_points"])
        self.assertEqual(failed["status"], "generation_failed")
        self.assertEqual(failed["generation"]["termination"], "timeout")
        self.assertFalse(failed["generation"]["normal_eos"])
        self.assertIsNone(failed["generation"]["eos_diagnostics"]["terminal_eos_logit"])

    def test_diagnostic_session_restore_failure_is_not_success(self):
        from contextlib import contextmanager
        from rgformer.generation import generation_session, GenerationResult
        path = self.tmp / "restore.pt"
        save_checkpoint_fixture(path, make_last(smoke_config(), ema=True))
        scan = ROOT / "examples/database/scans/sample_001.txt"

        @contextmanager
        def failed_restore(model, cfg):
            with generation_session(model, cfg):
                yield model
            raise RuntimeError("injected diagnostic restore failure")

        for term, expected, exc in (
                ("eos", "runtime_error", RuntimeError),
                ("cancelled", "cancelled", KeyboardInterrupt)):
            out = self.tmp / ("restore_" + term)
            primary = GenerationResult((), term, .1, 1, None,
                                       None if term == "eos" else "primary cancellation",
                                       term == "eos")
            with (patch("rgformer.generation.generation_session", failed_restore),
                  patch("rgformer.generation.generate", return_value=primary),
                  self.assertRaises(exc)):
                run_inference_diagnostic(checkpoint=path, input_path=scan,
                                         output=out, device="cpu")
            report = json.loads((out / "performance.json").read_text())
            info = report["generation"]
            self.assertEqual(info["termination"], expected)
            self.assertEqual(info["previous_generation_termination"], term)
            self.assertFalse(info["normal_eos"])
            self.assertFalse(info["recoverable"])
            self.assertEqual(info["failure_phase"], "runtime_restore")
            self.assertEqual(info["runtime_restore_error"]["error_message"],
                             "injected diagnostic restore failure")
            self.assertEqual(report["status"], "cancelled" if term == "cancelled" else "failed")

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
