"""EC-14: one real small-capacity run consumed by every deployment path.

CPU is an explicit diagnostic device. The only optional test substitute is
the TensorBoard event writer; model updates, checkpoints, generation, geometry
and JSON/PLY publication always execute the production implementation.
"""
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

import evaluate
import train
from rgformer.checkpoint import load_checkpoint_model
from rgformer.data import read_geometry_json, SnapshotIndex
from rgformer.inference import run_inference
from rgformer.training import run_checkpoint_evaluation
from tests.training_cli import RecordingWriter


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
                del loaded

                eval_config = folder / "database_only.yaml"
                eval_config.write_text(yaml.safe_dump({"data": {"database": str(database)}}),
                                       encoding="utf-8")
                fixed = folder / "fixed"
                run_checkpoint_evaluation(config=eval_config, checkpoint=moved, output=fixed,
                                          weights="ema", device="cpu")
                fixed_report = json.loads((fixed / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(fixed_report["status"], "completed")
                self.assertEqual(fixed_report["evaluation_source"], source)
                self.assertEqual(fixed_report["weights_kind"], "ema")
                self.assertEqual(fixed_report["metrics"]["sample_count"], 5)
                self.assertEqual(set(p.name for p in fixed.iterdir()), {"metrics.json"})

                # Deployment cannot depend on the original run YAML. Select
                # actual input/reference from the fixed source by primary key.
                with SnapshotIndex(database) as index:
                    record = index.lookup(source["sample_indices"][0])
                config.unlink()
                eval_config.unlink()
                inference = folder / "inference"
                result = run_inference(checkpoint=moved, input_path=record.scan,
                                       output=inference, weights="ema", device="cpu")
                pred = read_geometry_json(inference / "patches.json", reference=False)
                run = json.loads((inference / "run.json").read_text(encoding="utf-8"))
                self.assertEqual(pred.document["termination"], result.termination)
                self.assertEqual(run["termination"], result.termination)
                self.assertEqual(len(pred.parameters["center"]), result.plate_count)
                self.assertEqual(run["weights_kind"], "ema")
                self.assertTrue((inference / "model.ply").is_file())
                self.assertTrue((inference / "midplanes.ply").is_file())
                self.assertTrue((inference / "input_xyz.ply").is_file())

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
                self.assertEqual(metrics["termination"], result.termination)
                self.assertEqual(metrics["prediction_plate_count"], result.plate_count)
                if not result.normal_eos or result.plate_count == 0:
                    self.assertEqual((metrics["C"], metrics["Q"], metrics["F"]), (0., 0., 0.))
                    self.assertIsNone(metrics["mean_distance"])
                self.assertTrue((geometry / "reference.ply").is_file())
                print("EC-14 workflow: updates=2 draws=4 K=5 "
                      f"best={(training / 'best.pt').is_file()} "
                      f"fixed={fixed_report['metrics']['termination_counts']} "
                      f"inference={result.termination} plates={result.plate_count} "
                      f"JSON_F={metrics['F']}", flush=True)
            finally:
                torch.set_num_threads(old_threads)
