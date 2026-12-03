"""EC-13: actual train CLI, persistent event/CSV records and failure semantics."""
from contextlib import redirect_stderr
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
from rgformer.optimization import METRIC_NAMES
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

    def cli(self, *, override=True):
        args = ["--config", str(self.path)]
        if override:
            args += ["--output", str(self.out)]
        with redirect_stderr(io.StringIO()):
            return train.main(args)

    def events(self, directory=None):
        directory = directory or self.out
        return [json.loads(line) for line in
                (directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]

    def csv_rows(self, name):
        with (self.out / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def _wide_gradient_backward(self, model, sample, **kwargs):
        # Complete the real N+1 loss and backward first. Force a wide
        # finite norm at the optimizer boundary, without a fake network,
        # optimizer, metrics, evaluation or checkpoint implementation.
        result = self._real_backward(model, sample, **kwargs)
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        target = next(g for g in grads if g.numel() >= 2 and g.is_contiguous())
        target.view(-1)[:2] = torch.tensor(
            [torch.finfo(torch.float32).max, -torch.finfo(torch.float32).max],
            device=target.device)
        flattened = torch.cat([g.reshape(-1).double() for g in grads])
        self.wide_norms.append(flattened.square().sum().sqrt().item())
        return result

    def test_wide_finite_gradient_update_and_durable_logs(self):
        self._real_backward = training.backward_training_sample
        self.wide_norms = []
        with patch("rgformer.training.backward_training_sample",
                   side_effect=self._wide_gradient_backward), \
             patch("rgformer.run_logging._summary_writer", return_value=self.writer):
            self.assertEqual(self.cli(), 0)
        events = self.events()
        records = [e for e in events if e["event"] == "update"]
        self.assertEqual(len(records), 2)
        self.assertEqual(events[-1]["event"], "run_complete")
        self.assertEqual(events[-1]["global_update"], 2)
        self.assertEqual(events[-1]["global_backward_samples"], 2)
        rows = self.csv_rows("updates.csv")
        for record, expected, row in zip(records, self.wide_norms, rows, strict=True):
            norm = record["grad_norm"]
            self.assertTrue(math.isfinite(norm))
            self.assertGreater(norm, torch.finfo(torch.float32).max)
            self.assertAlmostEqual(norm / expected, 1., places=14)
            self.assertEqual(float(row["grad_norm"]), norm)
            key = ("train/grad_norm", record["global_update"])
            self.assertEqual(self.writer.scalars[key], norm)
            self.assertEqual(self.writer.scalar_options[key],
                             {"new_style": True, "double_precision": True})
        last = torch.load(self.out / "last.pt", map_location="cpu", weights_only=True)
        self.assertEqual(last["global_update"], 2)
        # The existing actual checkpoint test covers strict round-trip
        # loading; here require both stored weight sets to remain finite.
        for key in ("raw", "ema"):
            self.assertIsInstance(last[key], dict)
            self.assertTrue(all(torch.isfinite(v).all() for v in last[key].values()))

    def test_cli_rejects_directory_claimed_by_direct_training_callback(self):
        from rgformer.checkpoint import CheckpointWriter
        owner = CheckpointWriter(self.out, "direct-run")
        marker = owner.output / ".rgformer-training-owner.json"
        before = marker.read_bytes()
        with patch("rgformer.run_logging._summary_writer") as scalar_writer, \
             patch.object(training.TrainingEngine, "_initialize") as initialize:
            self.assertEqual(self.cli(), 1)
        scalar_writer.assert_not_called()
        initialize.assert_not_called()
        self.assertEqual(marker.read_bytes(), before)
        self.assertEqual(list(owner.output.iterdir()), [marker])

    def test_actual_training_cli_and_scalar_projections(self):
        with patch("rgformer.run_logging._summary_writer", return_value=self.writer):
            self.assertEqual(self.cli(), 0)
            events = self.events()
            self.assertEqual(self.cli(), 1)  # No overwrite, no continuation.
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
        self.assertEqual(events[-1]["event"], "run_complete")
        self.assertEqual(events[-1]["global_update"], 2)
        self.assertEqual(events[-1]["global_draws"], 2)
        updates = [e for e in events if e["event"] == "update"]
        self.assertEqual([e["global_update"] for e in updates], [1, 2])
        self.assertEqual([e["stage_update"] for e in updates], [1, 1])
        evaluations = [e for e in events if e["event"] == "evaluation"]
        self.assertEqual(len(evaluations), 2)
        self.assertEqual([e["checkpoint_type"] for e in events if e["event"] == "checkpoint_saved"],
                         ["last", "last"])
        self.assertFalse((self.out / "best.pt").exists())
        last = torch.load(self.out / "last.pt", map_location="cpu", weights_only=True)
        self.assertEqual(last["global_update"], 2)
        self.assertEqual(last["evaluation_metrics"], evaluations[-1]["metrics"])
        for record, row in zip(updates, self.csv_rows("updates.csv"), strict=True):
            for name in METRIC_NAMES:
                self.assertEqual(float(row[name]), record["metrics"][name])
                self.assertEqual(self.writer.scalars["train/"+name, record["global_update"]],
                                 record["metrics"][name])
        for record, row in zip(evaluations, self.csv_rows("evaluations.csv"), strict=True):
            self.assertEqual(len(record["samples"]), 1)
            self.assertEqual(record["samples"][0]["termination"], "eos")
            self.assertEqual(row["mean_distance"], "")
            self.assertEqual(row["mean_volume_iou"], "")
            self.assertNotIn(("evaluation/mean_distance", record["global_update"]), self.writer.scalars)
        self.assertTrue(self.writer.closed)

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

    def test_scalar_close_failure_is_not_run_complete(self):
        with patch("rgformer.run_logging._summary_writer", return_value=self.writer), \
             patch.object(self.writer, "close", side_effect=OSError("diagnostic log close failure")):
            self.assertEqual(self.cli(), 1)
        events = self.events()
        self.assertEqual(events[-1]["event"], "run_failed")
        self.assertEqual(events[-1]["error_type"], "OSError")
        self.assertEqual(events[-1]["global_update"], 2)
        self.assertFalse(any(e["event"] == "run_complete" for e in events))
        self.assertEqual(torch.load(self.out / "last.pt", weights_only=True)["global_update"], 2)

    @unittest.skipUnless(importlib.util.find_spec("tensorboard"), "TensorBoard not installed")
    def test_actual_tensorboard_event_readback(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        self._real_backward = training.backward_training_sample
        self.wide_norms = []
        with patch("rgformer.training.backward_training_sample",
                   side_effect=self._wide_gradient_backward):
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
        wide = acc.Tensors("train/grad_norm")
        self.assertEqual([s.step for s in wide], [r["global_update"] for r in records])
        for scalar, record in zip(wide, records, strict=True):
            value = make_ndarray(scalar.tensor_proto)
            self.assertEqual(str(value.dtype), "float64")
            self.assertEqual(value.item(), record["grad_norm"])
            self.assertTrue(math.isfinite(value.item()))
