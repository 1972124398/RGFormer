"""EC-13: actual train CLI, persistent event/CSV records and failure semantics."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

import train
from rgformer import training
from rgformer.optimization import ERROR_METRIC_NAMES, METRIC_NAMES
from tests.training_engine import smoke_config


class RecordingWriter:
    """Test substitute for the optional-in-this-environment TensorBoard dependency."""
    def __init__(self):
        self.scalars = {}
        self.scalar_options = {}
        self.closed = False

    def add_scalar(self, tag, value, global_step, **kwargs):
        assert not self.closed
        self.scalars[tag, global_step] = value
        self.scalar_options[tag, global_step] = kwargs

    def flush(self):
        assert not self.closed

    def close(self):
        self.closed = True


class TestTrainingCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = smoke_config()
        self.cfg["model"]["prediction_heads"]["eos"]["bias_init"] = 5.0
        self.cfg["evaluation"].update(sample_count=1, surface_grid_size=4)
        self.cfg["train"]["stages"] = [{"name": "first", "updates": 1},
                                       {"name": "second", "updates": 1}]
        self.cfg["train"]["output"] = "default-run"
        self.path = self.root / "诊断 config.yaml"
        self.path.write_text(yaml.safe_dump(self.cfg, allow_unicode=True), encoding="utf-8")
        self.out = self.root / "训练 output"
        self.writer = RecordingWriter()

    def cli(self, *, override=True, extra=()):
        args = ["--config", str(self.path)]
        if override:
            args += ["--output", str(self.out)]
        with redirect_stderr(io.StringIO()):
            return train.main([*args, *extra])

    def events(self, directory=None):
        directory = directory or self.out
        return [json.loads(line) for line in
                (directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]

    def csv_rows(self, name):
        with (self.out / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_cli_resume_appends_history_and_continues_global_position(self):
        from rgformer.checkpoint import CheckpointWriter
        from rgformer.resume import load_resume_state

        # Distinct packaged snapshot identities exercise the real independent
        # evaluation path; these fixtures are not an independent industrial split.
        validation = Path(__file__).resolve().parents[1] / "examples/single_sample/index.sqlite3"
        self.cfg["data"]["validation_database"] = "unused YAML validation.sqlite3"
        self.cfg["train"]["device"] = "cuda:0"
        self.cfg["train"]["ema"]["device"] = "cuda:0"
        self.path.write_text(yaml.safe_dump(self.cfg, allow_unicode=True), encoding="utf-8")
        try:
            validation_arg = str(validation.relative_to(Path.cwd()))
        except ValueError:
            validation_arg = str(validation)
        overrides = ("--device", "cpu", "--ema-device", "cpu",
                     "--validation-database", validation_arg)

        original = CheckpointWriter.save_resume
        def interrupt(engine_writer, engine, record, *, reason):
            original(engine_writer, engine, record, reason=reason)
            if reason == "after_evaluation" and record.global_update == 1:
                raise RuntimeError("interrupted after durable state")

        with patch("rgformer.checkpoint.CheckpointWriter.save_resume", new=interrupt), \
             patch("rgformer.run_logging._summary_writer", return_value=self.writer):
            self.assertEqual(self.cli(extra=overrides), 1)
        first = self.events()
        self.assertEqual(first[-1]["event"], "run_failed")
        saved = load_resume_state(self.out / "resume.pt")
        effective = saved["config"]
        self.assertEqual(effective["train"]["device"], "cpu")
        self.assertEqual(effective["train"]["ema"]["device"], "cpu")
        self.assertEqual(effective["train"]["output"], str(self.out.resolve()))
        self.assertEqual(effective["data"]["validation_database"], str(validation.resolve()))
        self.assertEqual(first[0]["config"], effective)
        start = next(row for row in first if row["event"] == "run_start")
        self.assertEqual(start["evaluation_source"]["source_kind"], "independent_validation")
        self.assertEqual(start["evaluation_source"]["database_id"], "rgformer_r32_sample_004_v1")
        self.assertNotEqual(start["evaluation_source"]["database_id"],
                            "rgformer_construction_fixture_v1")
        # Resuming must not re-read the new-run YAML or reapply CLI overrides.
        self.path.unlink()
        before = (self.out / "updates.csv").read_bytes()
        # A killed process can leave a partial final JSONL record.
        tail = b'{"event":"unfinished"'
        with (self.out / "events.jsonl").open("ab") as f:
            f.write(tail)
        resumed_scalars = RecordingWriter()
        with patch("rgformer.run_logging._summary_writer", return_value=resumed_scalars):
            self.assertEqual(train.main(["--resume", str(self.out / "resume.pt")]), 0)
        rows = self.events()
        self.assertEqual(rows[:len(first)], first)
        self.assertEqual([r["sequence"] for r in rows], list(range(1, len(rows) + 1)))
        self.assertEqual({r["run_id"] for r in rows}, {first[0]["run_id"]})
        attempt = rows[len(first)]
        self.assertEqual(attempt["event"], "resume_attempt_start")
        self.assertEqual(attempt["global_update"], 1)
        self.assertEqual(attempt["torn_tail_bytes"], len(tail))
        seq = attempt["sequence"]
        self.assertEqual((self.out / f"events.torn-{seq}.bin").read_bytes(), tail)
        self.assertEqual((self.out / "updates.csv").read_bytes(), before)
        self.assertEqual([int(r["global_update"]) for r in
                          self.csv_rows(f"updates.resume-{seq}.csv")], [2])
        self.assertEqual([r["global_update"] for r in rows[len(first):]
                          if r["event"] == "evaluation_start"], [2])
        self.assertEqual(rows[-1]["event"], "run_complete")
        final = load_resume_state(self.out / "resume.pt")
        self.assertEqual(final["progress"]["global_update"], 2)
        self.assertEqual(final["config"], effective)
        for row in rows:
            if row["event"] == "evaluation":
                self.assertEqual(row["evaluation_source"], start["evaluation_source"])
        self.assertTrue(resumed_scalars.closed)

    def test_native_step_exception_preserves_previous_checkpoint_and_log(self):
        configure = training.configure_adamw
        calls = 0
        saved = {}
        hooked = set()
        failure = RuntimeError("native AdamW step failed")

        def configure_with_failure(*args, **kwargs):
            optimizer = configure(*args, **kwargs)
            if optimizer not in hooked:
                def after_step(opt, args, kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        # A valid first update always has last. Best is
                        # conditional on the formal evaluation's eligibility.
                        for name in ("last.pt", "best.pt"):
                            path = self.out / name
                            saved[name] = path.read_bytes() if path.exists() else None
                        raise failure
                optimizer.register_step_post_hook(after_step)
                hooked.add(optimizer)
            return optimizer

        with (patch("rgformer.training.configure_adamw",
                    side_effect=configure_with_failure),
              patch("rgformer.run_logging._summary_writer", return_value=self.writer)):
            self.assertEqual(self.cli(), 1)
        self.assertEqual(calls, 2)
        events = self.events()
        self.assertEqual([e["global_update"] for e in events
                          if e["event"] == "update"], [1])
        self.assertEqual(events[-1]["event"], "run_failed")
        self.assertEqual(events[-1]["global_update"], 1)
        self.assertEqual(events[-1]["stage_update"], 0)
        self.assertEqual(events[-1]["global_backward_samples"], 2)
        self.assertIn(str(failure), events[-1]["error"])
        self.assertFalse(any(e["event"] == "run_complete" for e in events))
        self.assertEqual(len(self.csv_rows("updates.csv")), 1)
        self.assertNotIn(("train/grad_norm", 2), self.writer.scalars)
        self.assertEqual(set(saved), {"last.pt", "best.pt"})
        self.assertIsNotNone(saved["last.pt"])
        for name, original in saved.items():
            path = self.out / name
            self.assertEqual(path.exists(), original is not None)
            if original is not None:
                self.assertEqual(path.read_bytes(), original)
        last = torch.load(self.out / "last.pt", map_location="cpu", weights_only=True)
        self.assertEqual(last["global_update"], 1)
        self.assertTrue(self.writer.closed)

    def _write_distance_evaluations(self):
        import numpy as np
        from rgformer.evaluation import reduce_fixed_samples
        from rgformer.metrics import evaluate_geometry, failed_geometry_metrics
        from rgformer.run_logging import RunLog

        def plate(z, width):
            return {"center": np.array([[0., 0., z]], dtype=np.float64),
                    "rotation": np.eye(3, dtype=np.float64)[None],
                    "extent": np.array([[width, width]], dtype=np.float64),
                    "thickness": np.array([[width]], dtype=np.float64)}

        rules = self.cfg["evaluation"]
        rules.update(surface_grid_size=2, volume_iou=False)
        source = {"actual_count": 1, "sample_indices": [0], "sample_ids": ["p"]}
        ref = plate(0., 1.)
        pairs = (
            (plate(1., 1.), ref),                 # ordinary value
            (plate(1., 1.), plate(0., 1e-40)),    # normalized overflow in FP32
            (plate(1e-50, 1.), ref),              # positive underflow in FP32
            (plate(1e40, 1.), ref),               # both exceed FP32 range
            (ref, ref),                          # genuine zero
        )
        self.out.mkdir()
        with RunLog(self.out, "distance-range") as log:
            log.start_scalar_logs()
            for step in range(1, len(pairs) + 2):
                # Use the actual evaluator and fixed-set reducer; the last
                # slot is a real failed-geometry metric with undefined distances.
                complete = step <= len(pairs)
                geometry = (evaluate_geometry(*pairs[step - 1], rules, termination="eos")
                            if complete else failed_geometry_metrics(
                                rules, status="generation_failed"))
                row = dict(geometry, sample_index=0, sample_id="p",
                           termination="eos" if complete else "timeout",
                           prediction_count=1 if complete else 0,
                           reference_count=1, recoverable=True)
                metrics = reduce_fixed_samples([row], source, rules)
                log({"event": "evaluation", "run_id": "distance-range",
                     "stage": "one", "stage_index": 0, "global_update": step,
                     "stage_update": step, "weights_kind": "raw",
                     "eos_threshold": .5, "improved": False, "metrics": metrics})
        records = self.events()
        rows = self.csv_rows("evaluations.csv")
        self.assertEqual(len(records), 6)
        self.assertEqual(len(rows), 6)
        names = ("mean_distance", "mean_normalized_distance")
        for record, row in zip(records, rows, strict=True):
            self.assertEqual(row["duplicate_protocol"], record["metrics"]["duplicate_protocol"])
            self.assertEqual(row["reference_coverage_protocol"],
                             record["metrics"]["reference_coverage_protocol"])
            for group, summary in record["metrics"]["reference_size_groups"].items():
                for key, value in summary.items():
                    self.assertEqual(row[f"reference_{group}_{key}"],
                                     "" if value is None else str(value))
            for key in ("valid_duplicate_object_count", "total_duplicate_extra_count",
                         "mean_duplicate_rate", "mean_reference_equal_coverage",
                         "valid_reference_coverage_object_count"):
                value = record["metrics"][key]
                self.assertEqual(row[key], "" if value is None else str(value))
            for name in names:
                value = record["metrics"][name]
                if value is None:
                    self.assertEqual(row[name], "")
                else:
                    self.assertTrue(math.isfinite(value))
                    self.assertEqual(float(row[name]), value)
        self.assertGreater(records[1]["metrics"][names[1]], torch.finfo(torch.float32).max)
        for name in names:
            tiny = records[2]["metrics"][name]
            self.assertGreater(tiny, 0.)
            self.assertEqual(torch.tensor(tiny, dtype=torch.float32).item(), 0.)
            self.assertGreater(records[3]["metrics"][name], torch.finfo(torch.float32).max)
            self.assertEqual(records[4]["metrics"][name], 0.)
            self.assertIsNone(records[5]["metrics"][name])
        return records

    def test_evaluation_distances_use_consistent_double_scalar_projection(self):
        with patch("rgformer.run_logging._summary_writer", return_value=self.writer):
            records = self._write_distance_evaluations()
        for record in records:
            step = record["global_update"]
            for name in ("mean_distance", "mean_normalized_distance"):
                key = ("evaluation/" + name, step)
                value = record["metrics"][name]
                if value is None:
                    self.assertNotIn(key, self.writer.scalars)
                else:
                    self.assertEqual(self.writer.scalars[key], value)
                    self.assertEqual(self.writer.scalar_options[key],
                                     {"new_style": True, "double_precision": True})
            match = record["metrics"]["plate_match"]
            for name in ("mean_center_error", "mean_corner_error", "mean_thickness_error"):
                key = ("evaluation/plate_match_" + name, step)
                if match[name] is None:
                    self.assertNotIn(key, self.writer.scalars)
                else:
                    self.assertEqual(self.writer.scalars[key], match[name])
                    self.assertEqual(self.writer.scalar_options[key],
                                     {"new_style": True, "double_precision": True})
            for group, summary in record["metrics"]["reference_size_groups"].items():
                for name, value in summary.items():
                    key = (f"evaluation/reference_{group}_{name}", step)
                    if value is None:
                        self.assertNotIn(key, self.writer.scalars)
                    else:
                        self.assertEqual(self.writer.scalars[key], value)
            for name in ("valid_duplicate_object_count", "total_duplicate_extra_count",
                         "mean_duplicate_rate", "mean_reference_equal_coverage",
                         "valid_reference_coverage_object_count"):
                key = ("evaluation/" + name, step)
                value = record["metrics"][name]
                if value is None:
                    self.assertNotIn(key, self.writer.scalars)
                else:
                    self.assertEqual(self.writer.scalars[key], value)
            # Other series retain their existing encoding.
            self.assertEqual(self.writer.scalar_options["evaluation/mean_f", step], {})
        self.assertTrue(self.writer.closed)

    @unittest.skipUnless(importlib.util.find_spec("tensorboard"), "TensorBoard not installed")
    def test_actual_tensorboard_distance_event_readback(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from tensorboard.util.tensor_util import make_ndarray

        records = self._write_distance_evaluations()
        acc = EventAccumulator(str(self.out / "tensorboard"))
        acc.Reload()
        for name in ("mean_distance", "mean_normalized_distance"):
            tag = "evaluation/" + name
            self.assertNotIn(tag, acc.Tags()["scalars"])
            values = acc.Tensors(tag)
            self.assertEqual([scalar.step for scalar in values], [1, 2, 3, 4, 5])
            for scalar, record in zip(values, records[:-1], strict=True):
                value = make_ndarray(scalar.tensor_proto)
                self.assertEqual(str(value.dtype), "float64")
                self.assertEqual(value.item(), record["metrics"][name])
                self.assertTrue(math.isfinite(value.item()))
        self.assertIn("evaluation/mean_f", acc.Tags()["scalars"])

    def test_actual_training_cli_and_scalar_projections(self):
        console = io.StringIO()
        with (patch("rgformer.run_logging._summary_writer", return_value=self.writer),
              redirect_stdout(console)):
            self.assertEqual(self.cli(), 0)
            events = self.events()
            self.assertEqual(self.cli(), 1)  # No overwrite, no continuation.
        text = console.getvalue()
        for field in ("planned_updates=2", "stage=first", "stage=second",
                      "global_update=1/2", "global_update=2/2", "loss_plate=",
                      "loss_eos=", "grad_norm=", "lr=", "latest_eval@1(",
                      "points=", "plates=", "max_points=", "max_plates=",
                      "window_seconds=", "data_wait_seconds=",
                      "evaluation stage=second", "distance=null", "IoU=0",
                      "local=0", "failed=1", "duplicates=0",
                      "paired_objects=0", "thickness_rel=null", "eligible=False",
                      f"path={self.out / 'last.pt'}", "status=completed"):
            self.assertIn(field, text)
        self.assertNotIn("saved best", text)
        self.assertEqual(text.count("planned_updates=2"), 1)
        self.assertEqual(events, self.events())
        self.assertFalse((self.root / "default-run").exists())
        self.assertEqual([e["sequence"] for e in events], list(range(1, len(events)+1)))
        self.assertEqual(len({e["run_id"] for e in events}), 1)
        owner = json.loads((self.out / ".rgformer-training-owner.json").read_bytes())
        self.assertEqual(owner, {"run_id": events[0]["run_id"]})
        self.assertEqual(events[0]["event"], "run_created")
        start = next(e for e in events if e["event"] == "run_start")
        self.assertGreater(start["h0"], 0)
        self.assertEqual(start["planned_updates"], 2)
        self.assertEqual(start["planned_draws"], 2)
        self.assertEqual(start["evaluation_source"]["actual_count"], 1)
        self.assertEqual(start["evaluation_source"]["source_kind"], "training_internal")
        self.assertEqual(start["evaluation_database"], start["database"])
        self.assertEqual(start["evaluation_execution"]["device"], "cpu")
        self.assertEqual(start["evaluation_execution"]["parameter_dtype"], "torch.float32")
        self.assertEqual(start["evaluation_execution"]["amp"], start["config"]["train"]["amp"])
        self.assertEqual(start["evaluation_execution"]["ema_device"], "cpu")
        stages = [e for e in events if e["event"] == "stage_start"]
        self.assertEqual([e["optimizer_action"] for e in stages], ["created", "inherited"])
        self.assertEqual([e["samples_per_update"] for e in stages], [1, 1])
        self.assertIn("source=training_internal", text)
        self.assertEqual(events[-1]["event"], "run_complete")
        self.assertEqual(events[-1]["global_update"], 2)
        self.assertEqual(events[-1]["global_draws"], 2)
        updates = [e for e in events if e["event"] == "update"]
        self.assertEqual([e["global_update"] for e in updates], [1, 2])
        self.assertEqual([e["stage_update"] for e in updates], [1, 1])
        evaluations = [e for e in events if e["event"] == "evaluation"]
        starts = [e for e in events if e["event"] == "evaluation_start"]
        self.assertEqual([e["global_update"] for e in starts], [1, 2])
        self.assertEqual([e["sample_count"] for e in starts], [1, 1])
        self.assertTrue(all(e["source_kind"] == "training_internal" for e in starts))
        self.assertTrue(all(e["evaluation_seconds"] >= 0 for e in evaluations))
        self.assertEqual(len(evaluations), 2)
        self.assertEqual([e["checkpoint_type"] for e in events if e["event"] == "checkpoint_saved"],
                         ["last", "last"])
        self.assertFalse((self.out / "best.pt").exists())
        saves = [e for e in events if e["event"] == "resume_saved"]
        self.assertEqual([(e["global_update"], e["reason"], e["last_update"]) for e in saves],
                         [(1, "before_evaluation", 0), (1, "after_evaluation", 1),
                          (2, "before_evaluation", 1), (2, "after_evaluation", 2)])
        from rgformer.resume import load_resume_state
        resume = load_resume_state(self.out / "resume.pt")
        self.assertEqual(resume["progress"]["global_update"], 2)
        self.assertEqual(resume["selection"], {"last_update": 2, "best": None})
        last = torch.load(self.out / "last.pt", map_location="cpu", weights_only=True)
        self.assertEqual(last["global_update"], 2)
        self.assertEqual(last["evaluation_metrics"], evaluations[-1]["metrics"])
        for record, row in zip(updates, self.csv_rows("updates.csv"), strict=True):
            norm = record["grad_norm"]
            self.assertTrue(math.isfinite(norm) and norm >= 0.)
            self.assertEqual(float(row["grad_norm"]), norm)
            key = ("train/grad_norm", record["global_update"])
            self.assertEqual(self.writer.scalars[key], norm)
            self.assertEqual(self.writer.scalar_options[key],
                             {"new_style": True, "double_precision": True})
            self.assertGreater(record["grad_tensor_count"], 0)
            self.assertLessEqual(record["grad_tensor_count"], record["trainable_tensor_count"])
            for name in ("grad_tensor_count", "trainable_tensor_count"):
                self.assertEqual(int(row[name]), record[name])
                self.assertEqual(self.writer.scalars["train/"+name, record["global_update"]],
                                 record[name])
            for name in ("window_input_points", "window_reference_plates",
                         "window_max_input_points", "window_max_reference_plates",
                         "window_seconds", "window_data_wait_seconds"):
                self.assertEqual(float(row[name]), record[name])
                key = ("train/"+name, record["global_update"])
                self.assertEqual(self.writer.scalars[key], record[name])
                self.assertEqual(self.writer.scalar_options[key],
                                 {"new_style": True, "double_precision": True})
            for name in METRIC_NAMES:
                self.assertEqual(float(row[name]), record["metrics"][name])
                key = ("train/"+name, record["global_update"])
                self.assertEqual(self.writer.scalars[key], record["metrics"][name])
                if name in ERROR_METRIC_NAMES:
                    self.assertEqual(self.writer.scalar_options[key],
                                     {"new_style": True, "double_precision": True})
        for record, row in zip(evaluations, self.csv_rows("evaluations.csv"), strict=True):
            self.assertEqual(row["source_kind"], "training_internal")
            self.assertEqual(row["database_id"], record["evaluation_source"]["database_id"])
            self.assertEqual(len(record["samples"]), 1)
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["recorded_sample_count"], record["metrics"]["sample_count"])
            self.assertFalse(record["formal_best_eligible"])
            self.assertFalse(record["improved"])
            self.assertEqual(record["evaluation_purpose"], "formal")
            for name in ("device", "amp", "evaluation_protocol", "evaluation_purpose",
                         "formal_best_eligible", "timeout_seconds"):
                self.assertEqual(row[name], str(record[name]))
            self.assertEqual(int(row["ranking_decimals"]), record["evaluation_rules"]["ranking_decimals"])
            for name, value in record["metrics"]["ranking_components"].items():
                self.assertEqual(int(row["ranking_" + name]), value)
            for name in ("formal_best_eligible", "improved"):
                self.assertEqual(self.writer.scalars["evaluation/" + name, record["global_update"]],
                                 record[name])
            self.assertEqual(float(row["evaluation_seconds"]), record["evaluation_seconds"])
            self.assertEqual(self.writer.scalars["evaluation/evaluation_seconds",
                                                 record["global_update"]],
                             record["evaluation_seconds"])
            self.assertEqual(record["samples"][0]["termination"], "eos")
            self.assertEqual(row["mean_distance"], "")
            self.assertIsNone(record["metrics"]["plate_match"]["mean_relative_thickness_error"])
            self.assertEqual(row["plate_match_mean_relative_thickness_error"], "")
            self.assertNotIn(("evaluation/plate_match_mean_relative_thickness_error",
                              record["global_update"]), self.writer.scalars)
            self.assertEqual(float(row["mean_volume_iou"]), 0.)
            self.assertEqual(record["metrics"]["mean_volume_iou"], 0.)
            self.assertEqual(self.writer.scalars["evaluation/mean_volume_iou",
                                                  record["global_update"]], 0.)
            self.assertNotIn(("evaluation/mean_distance", record["global_update"]), self.writer.scalars)
        self.assertTrue(self.writer.closed)

    def test_real_update_cadence_and_evaluation_between_log_updates(self):
        self.cfg["train"]["stages"] = [{"name": "cadence", "updates": 3}]
        self.cfg["train"].update(log_every_updates=2, eval_every_updates=1)
        self.path.write_text(yaml.safe_dump(self.cfg, allow_unicode=True), encoding="utf-8")
        console = io.StringIO()
        with (patch("rgformer.run_logging._summary_writer", return_value=self.writer),
              redirect_stdout(console)):
            self.assertEqual(self.cli(), 0)
        events = self.events()
        updates = [e for e in events if e["event"] == "update"]
        evaluations = [e for e in events if e["event"] == "evaluation"]
        self.assertEqual([e["global_update"] for e in updates], [2, 3])
        self.assertEqual([e["global_update"] for e in evaluations], [1, 2, 3])
        self.assertEqual([int(r["global_update"]) for r in self.csv_rows("updates.csv")], [2, 3])
        self.assertEqual([int(r["global_update"]) for r in self.csv_rows("evaluations.csv")], [1, 2, 3])
        self.assertEqual(sorted(step for tag, step in self.writer.scalars
                                if tag == "train/loss"), [2, 3])
        self.assertEqual(sorted(step for tag, step in self.writer.scalars
                                if tag == "evaluation/mean_f"), [1, 2, 3])
        update_lines = [line for line in console.getvalue().splitlines()
                        if "loss_plate=" in line]
        self.assertEqual(len(update_lines), 2)
        self.assertIn("global_update=2/3", update_lines[0])
        self.assertIn("latest_eval@1(", update_lines[0])
        self.assertIn("global_update=3/3", update_lines[1])
        self.assertIn("latest_eval@2(", update_lines[1])
        self.assertEqual(events[-1]["event"], "run_complete")
        self.assertEqual(events[-1]["global_update"], 3)
        self.assertEqual(torch.load(self.out / "last.pt", weights_only=True)["global_update"], 3)

    def test_cancelled_second_stage_preserves_last_and_actual_counts(self):
        original = training.backward_training_sample
        calls = 0
        def interrupt(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt("diagnostic cancellation")
            return original(*args, **kwargs)
        with patch("rgformer.run_logging._summary_writer", return_value=self.writer), \
             patch("rgformer.training.backward_training_sample", side_effect=interrupt):
            self.assertEqual(self.cli(), 130)
        events = self.events()
        self.assertFalse(any(e["event"] == "run_complete" for e in events))
        failure = events[-1]
        self.assertEqual(failure["event"], "run_failed")
        self.assertEqual(failure["status"], "cancelled")
        self.assertEqual(failure["global_update"], 1)
        self.assertEqual(failure["global_draws"], 2)
        self.assertEqual(failure["global_backward_samples"], 1)
        self.assertEqual(torch.load(self.out / "last.pt", weights_only=True)["global_update"], 1)
        self.assertTrue(self.writer.closed)

    def test_tensorboard_startup_failure_logged_without_fake_success(self):
        with patch("rgformer.run_logging._summary_writer",
                   side_effect=ModuleNotFoundError("tensorboard unavailable")):
            self.assertEqual(self.cli(override=False), 1)
        out = self.root / "default-run"
        events = self.events(out)
        self.assertEqual([e["event"] for e in events], ["run_created", "run_failed"])
        self.assertEqual(events[-1]["global_update"], 0)
        self.assertEqual(events[-1]["error_type"], "ModuleNotFoundError")
        self.assertFalse((out / "last.pt").exists())

    @unittest.skipUnless(importlib.util.find_spec("tensorboard"), "TensorBoard not installed")
    def test_actual_tensorboard_event_readback(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        self.assertEqual(self.cli(), 0)
        acc = EventAccumulator(str(self.out / "tensorboard"))
        acc.Reload()
        events = self.events()
        records = [e for e in events if e["event"] == "update"]
        scalars = acc.Scalars("train/loss")
        self.assertEqual([s.step for s in scalars], [r["global_update"] for r in records])
        for scalar, record in zip(scalars, records, strict=True):
            self.assertAlmostEqual(scalar.value, record["metrics"]["loss"], places=5)
        self.assertNotIn("evaluation/mean_distance", acc.Tags()["scalars"])
        from tensorboard.util.tensor_util import make_ndarray
        norms = acc.Tensors("train/grad_norm")
        self.assertEqual([s.step for s in norms], [r["global_update"] for r in records])
        for scalar, record in zip(norms, records, strict=True):
            value = make_ndarray(scalar.tensor_proto)
            self.assertEqual(str(value.dtype), "float64")
            self.assertEqual(value.item(), record["grad_norm"])
            self.assertTrue(math.isfinite(value.item()))
        for name in ERROR_METRIC_NAMES:
            values = acc.Tensors("train/" + name)
            self.assertEqual([s.step for s in values], [r["global_update"] for r in records])
            for scalar, record in zip(values, records, strict=True):
                value = make_ndarray(scalar.tensor_proto)
                self.assertEqual(str(value.dtype), "float64")
                self.assertEqual(value.item(), record["metrics"][name])
