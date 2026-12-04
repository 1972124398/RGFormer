"""Unified RGFormer core tests. Round 1: real data/config/geometry and CLI contracts."""

from contextlib import redirect_stderr
import importlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import evaluate
import infer
import train
from rgformer.data import collate_fn


class TestProjectStructure(unittest.TestCase):
    def test_required_modules_import(self):
        for name in (
            "data", "geometry", "encoder", "memory", "structure", "decoder", "model",
            "losses", "metrics", "export", "training", "generation", "evaluation", "checkpoint", "run_logging", "measurement", "diagnostics",
        ):
            with self.subTest(module=name):
                self.assertIsNotNone(importlib.import_module(f"rgformer.{name}"))

    def test_variable_length_collate(self):
        samples = [
            {"sample_id": "a", "target_plates": [1]},
            {"sample_id": "b", "target_plates": [1, 2]},
        ]
        self.assertIs(collate_fn(samples), samples)


class TestCLIContracts(unittest.TestCase):
    """Only CLI parsing and dispatch; runtime adapters are mocked."""

    def assert_invalid(self, fn, args):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            fn(args)
        self.assertEqual(exc.exception.code, 2)

    def test_train_dispatch(self):
        with patch("rgformer.training.run_training") as run:
            self.assertEqual(train.main(["--config", "config.yaml"]), 0)
            run.assert_called_once_with(config=Path("config.yaml"), output=None)

    def test_train_output_override(self):
        with patch("rgformer.training.run_training") as run:
            self.assertEqual(train.main(["--config", "a.yaml", "--output", "runs/new"]), 0)
            run.assert_called_once_with(config=Path("a.yaml"), output=Path("runs/new"))

    def test_train_requires_config(self):
        self.assert_invalid(train.main, [])

    def test_inference_defaults(self):
        with patch("rgformer.model.run_inference") as run:
            run.return_value.normal_eos = True
            self.assertEqual(infer.main([
                "--checkpoint", "model.pt", "--input", "scan.txt", "--output", "out"
            ]), 0)
            run.assert_called_once_with(
                checkpoint=Path("model.pt"), input_path=Path("scan.txt"),
                output=Path("out"), weights=None, eos_threshold=None,
                timeout_seconds=None,
            )

    def test_inference_overrides(self):
        with patch("rgformer.model.run_inference") as run:
            run.return_value.normal_eos = True
            self.assertEqual(infer.main([
                "--checkpoint", "last.pt", "--input", "scan.txt", "--output", "out",
                "--weights", "ema", "--eos-threshold", "0.7", "--timeout-seconds", "12.5"
            ]), 0)
            run.assert_called_once_with(
                checkpoint=Path("last.pt"), input_path=Path("scan.txt"),
                output=Path("out"), weights="ema", eos_threshold=0.7,
                timeout_seconds=12.5,
            )

    def test_inference_rejects_invalid_options(self):
        base = ["--checkpoint", "model.pt", "--input", "scan.txt", "--output", "out"]
        for flag, value in [
            ("--eos-threshold", "0"), ("--eos-threshold", "1"),
            ("--eos-threshold", "nan"), ("--eos-threshold", "inf"),
            ("--timeout-seconds", "0"), ("--timeout-seconds", "-1"),
            ("--timeout-seconds", "nan"), ("--timeout-seconds", "inf"),
            ("--weights", "other"), ("--max-plates", "100"),
        ]:
            with self.subTest(flag=flag, value=value):
                self.assert_invalid(infer.main, base + [flag, value])

    def test_checkpoint_evaluation_dispatch(self):
        with patch("rgformer.training.run_checkpoint_evaluation") as run:
            self.assertEqual(evaluate.main([
                "--config", "a.yaml", "--checkpoint", "last.pt", "--output", "out",
                "--weights", "raw", "--eos-threshold", "0.6",
            ]), 0)
            run.assert_called_once_with(
                config=Path("a.yaml"), checkpoint=Path("last.pt"),
                output=Path("out"), weights="raw", eos_threshold=0.6,
            )

    def test_json_evaluation_dispatch(self):
        with patch("rgformer.metrics.run_json_evaluation") as run:
            self.assertEqual(evaluate.main([
                "--config", "a.yaml", "--prediction", "pred.json",
                "--reference", "ref.json", "--output", "out"
            ]), 0)
            run.assert_called_once_with(
                config=Path("a.yaml"), prediction=Path("pred.json"),
                reference=Path("ref.json"), output=Path("out"), export_reference=False,
            )

    def test_evaluation_modes_are_exclusive(self):
        base = ["--config", "a.yaml", "--output", "out"]
        for tail in [
            [], ["--checkpoint", "last.pt", "--prediction", "pred.json"],
            ["--checkpoint", "last.pt", "--reference", "ref.json"],
            ["--prediction", "pred.json"],
            ["--prediction", "pred.json", "--reference", "ref.json", "--weights", "raw"],
            ["--prediction", "pred.json", "--reference", "ref.json", "--eos-threshold", "0.5"],
        ]:
            with self.subTest(args=tail):
                self.assert_invalid(evaluate.main, base + tail)


def load_tests(loader, tests, pattern):
    for module in ("tests.foundation_config", "tests.foundation_data", "tests.foundation_geometry", "tests.geometry_convolution", "tests.feature_components", "tests.observation_encoder", "tests.dual_memory", "tests.incremental_decoder", "tests.memory_residuals", "tests.set_supervision", "tests.training_engine", "tests.generation", "tests.geometry_metrics", "tests.fixed_evaluation", "tests.checkpoint_files", "tests.inference_exports", "tests.training_cli", "tests.full_workflow", "tests.performance_diagnostics"):
        tests.addTests(loader.loadTestsFromName(module))
    return tests


if __name__ == "__main__":
    unittest.main()
