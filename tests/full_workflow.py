"""One real small-capacity run consumed by every deployment path (R75).

CPU is an explicit diagnostic device. The only optional test substitute is
the TensorBoard event writer; model updates, checkpoints, generation, geometry
and JSON/PLY publication always execute the production implementation.
"""
from contextlib import nullcontext
import importlib.util
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

import evaluate
import infer
import train
from rgformer.checkpoint import load_checkpoint_model
from rgformer.data import read_geometry_json, read_xyz, SnapshotIndex
from tests.training_cli import RecordingWriter
from tests.inference_exports import read_ply


ROOT = Path(__file__).resolve().parents[1]


class TestFullWorkflow(unittest.TestCase):
    def test_real_small_capacity_deployment_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = yaml.safe_load((ROOT / "configs/smoke.yaml").read_text(encoding="utf-8"))
            database = ROOT / "examples/database/index.sqlite3"
            cfg["data"]["database"] = str(database)
            cfg["train"]["device"] = "cpu"
            cfg["train"]["ema"]["device"] = "cpu"
            # Keep the complete smoke network, sample set and update budget.
            # A shorter wall-clock guard bounds CPU diagnostic duration only.
            cfg["evaluation"]["sample_timeout_seconds"] = 1.0
            cfg["runtime"]["sample_timeout_seconds"] = 1.0
            config = folder / "diagnostic.yaml"
            config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            training = folder / "training"
            old_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                writer = (nullcontext() if importlib.util.find_spec("tensorboard") is not None
                          else patch("rgformer.run_logging._summary_writer",
                                     return_value=RecordingWriter()))
                with writer:
                    self.assertEqual(train.main(["--config", str(config), "--output", str(training)]), 0)
                events = [json.loads(s) for s in (training / "events.jsonl").read_text(
                    encoding="utf-8").splitlines()]
                self.assertEqual(events[-1]["event"], "run_complete")
                self.assertEqual(events[-1]["global_update"], 2)
                self.assertEqual(events[-1]["global_draws"], 4)
                updates = [e for e in events if e["event"] == "update"]
                evaluations = [e for e in events if e["event"] == "evaluation"]
                self.assertEqual([e["global_update"] for e in updates], [1, 2])
                self.assertEqual([e["global_draws"] for e in updates], [2, 4])
                for event in updates:
                    self.assertEqual(event["window_samples"], 2)
                    self.assertEqual(event["window_micro_batches"], 2)
                    self.assertTrue(event["ema_updated"])
                    self.assertTrue(math.isfinite(event["grad_norm"]))
                    self.assertGreater(event["grad_norm"], 0.)
                    for key in ("loss", "loss_plate", "loss_eos"):
                        self.assertTrue(math.isfinite(event["metrics"][key]))
                self.assertEqual(len(evaluations), 1)
                formal = evaluations[0]
                self.assertEqual(formal["weights_kind"], "ema")
                self.assertEqual(formal["global_update"], 2)
                self.assertEqual(formal["metrics"]["sample_count"], 5)
                self.assertEqual(len(formal["samples"]), 5)
                self.assertEqual((training / "best.pt").is_file(), formal["improved"])
                # The durable scalar view must represent the actual updates.
                with (training / "updates.csv").open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), len(updates))
                for row, event in zip(rows, updates):
                    self.assertEqual(int(row["global_update"]), event["global_update"])
                    self.assertEqual(float(row["grad_norm"]), event["grad_norm"])
                    self.assertEqual(float(row["loss"]), event["metrics"]["loss"])
                last = training / "last.pt"
                self.assertTrue(last.is_file())
                # Move a real file away from its training output; last defaults
                # to raw, formal evaluation selected EMA in the smoke config.
                moved = folder / "portable.pt"
                last.rename(moved)
                loaded = load_checkpoint_model(moved, weights="ema", device="cpu")
                self.assertEqual(loaded.metadata["global_update"], 2)
                self.assertEqual(loaded.weights_kind, "ema")
                source = loaded.metadata["evaluation_source"]
                self.assertEqual(source["actual_count"], 5)
                self.assertEqual(source, formal["evaluation_source"])
                self.assertEqual(loaded.metadata["evaluation_metrics"], formal["metrics"])
                # A real last defaults to raw even when EMA was evaluated.
                raw = load_checkpoint_model(moved, device="cpu")
                self.assertEqual(raw.weights_kind, "raw")
                self.assertEqual(raw.metadata, loaded.metadata)
                self.assertTrue(any(
                    not torch.equal(a, b)
                    for a, b in zip(raw.model.parameters(), loaded.model.parameters())))
                del raw, loaded

                eval_config = folder / "database_only.yaml"
                eval_config.write_text(yaml.safe_dump({"data": {"database": str(database)}}),
                                       encoding="utf-8")
                fixed = folder / "fixed"
                self.assertEqual(evaluate.main([
                    "--config", str(eval_config), "--checkpoint", str(moved),
                    "--output", str(fixed), "--weights", "ema", "--device", "cpu"]), 0)
                fixed_report = json.loads((fixed / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(fixed_report["status"], "completed")
                self.assertEqual(fixed_report["evaluation_source"], source)
                self.assertEqual(fixed_report["weights_kind"], "ema")
                self.assertEqual(fixed_report["device"], "cpu")
                self.assertEqual(fixed_report["metrics"]["sample_count"], 5)
                self.assertEqual(set(p.name for p in fixed.iterdir()), {"metrics.json"})

                # Deployment cannot depend on the original run YAML. Select
                # actual input/reference from the fixed source by primary key.
                with SnapshotIndex(database) as index:
                    record = index.lookup(source["sample_indices"][0])
                config.unlink()
                eval_config.unlink()
                inference = folder / "inference"
                exit_code = infer.main([
                    "--checkpoint", str(moved), "--input", str(record.scan),
                    "--output", str(inference), "--weights", "ema", "--device", "cpu"])
                pred = read_geometry_json(inference / "patches.json", reference=False)
                run = json.loads((inference / "run.json").read_text(encoding="utf-8"))
                termination = run["termination"]
                self.assertEqual(pred.document["termination"], termination)
                self.assertEqual(exit_code, 0 if termination == "eos" else
                                 130 if termination == "cancelled" else 1)
                self.assertEqual(len(pred.parameters["center"]), run["plate_count"])
                self.assertEqual(run["weights_kind"], "ema")
                self.assertEqual(run["device"], "cpu")
                # Read the actual published bytes, not only file existence.
                # Reuse the existing independent reader from the export tests.
                count = run["plate_count"]
                for name, vertices, faces in (("model.ply", 8, 12),
                                               ("midplanes.ply", 4, 2)):
                    points, triangles, colors = read_ply(inference / name)
                    self.assertEqual(points.shape, (count * vertices, 3))
                    self.assertEqual(triangles.shape, (count * faces, 3))
                    self.assertEqual(colors.shape, points.shape)
                    self.assertTrue(np.isfinite(points).all())
                    if count:
                        np.testing.assert_allclose(
                            points.reshape(count, vertices, 3).mean(axis=1),
                            pred.parameters["center"], rtol=1e-8, atol=1e-8)
                points, triangles, colors = read_ply(inference / "input_xyz.ply")
                self.assertEqual(len(points), run["input_point_count"])
                np.testing.assert_array_equal(points, read_xyz(record.scan).numpy())
                self.assertEqual(triangles.shape, (0, 3))
                self.assertIsNone(colors)

                # The geometry CLI consumes the actual exported prediction,
                # not a fixture or a fabricated completed result.
                rules = folder / "rules_only.yaml"
                rules.write_text(yaml.safe_dump({"evaluation": cfg["evaluation"]}),
                                 encoding="utf-8")
                geometry = folder / "geometry"
                self.assertEqual(evaluate.main([
                    "--config", str(rules), "--prediction", str(inference / "patches.json"),
                    "--reference", str(record.model), "--output", str(geometry),
                    "--export-reference"]), 0)
                metrics = json.loads((geometry / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(metrics["termination"], termination)
                self.assertEqual(metrics["prediction_plate_count"], count)
                if termination != "eos" or count == 0:
                    self.assertEqual((metrics["C"], metrics["Q"], metrics["F"]), (0., 0., 0.))
                    self.assertIsNone(metrics["mean_distance"])
                self.assertTrue((geometry / "reference.ply").is_file())
                print("R75 workflow: updates=2 draws=4 K=5 "
                      f"best={(training / 'best.pt').is_file()} "
                      f"fixed={fixed_report['metrics']['termination_counts']} "
                      f"inference={termination} plates={count} "
                      f"JSON_F={metrics['F']}", flush=True)
            finally:
                torch.set_num_threads(old_threads)
