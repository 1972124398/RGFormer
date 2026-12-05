"""Single core acceptance entry point for DESIGN §11.1.

Run ``python -m unittest -v test_core`` or ``python test_core.py`` from
the project root. Optional CUDA and dependency tests skip explicitly;
ordinary functional failures remain failures. Individual modules can
also be run during development, but there is no separate legacy suite.
"""

from contextlib import redirect_stderr
import importlib
import io
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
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
            run.return_value.plate_count = 1
            run.return_value.elapsed_seconds = 0.125
            self.assertEqual(infer.main([
                "--checkpoint", "model.pt", "--input", "scan.txt", "--output", "out"
            ]), 0)
            run.assert_called_once_with(
                checkpoint=Path("model.pt"), input_path=Path("scan.txt"),
                output=Path("out"), weights=None, eos_threshold=None,
                timeout_seconds=None, device="cuda:0",
            )

    def test_inference_overrides(self):
        with patch("rgformer.model.run_inference") as run:
            run.return_value.normal_eos = True
            run.return_value.plate_count = 1
            run.return_value.elapsed_seconds = 0.125
            self.assertEqual(infer.main([
                "--checkpoint", "last.pt", "--input", "scan.txt", "--output", "out",
                "--weights", "ema", "--eos-threshold", "0.7", "--timeout-seconds", "12.5",
                "--device", "cpu"
            ]), 0)
            run.assert_called_once_with(
                checkpoint=Path("last.pt"), input_path=Path("scan.txt"),
                output=Path("out"), weights="ema", eos_threshold=0.7,
                timeout_seconds=12.5, device="cpu",
            )

    def test_inference_rejects_invalid_options(self):
        base = ["--checkpoint", "model.pt", "--input", "scan.txt", "--output", "out"]
        for flag, value in [
            ("--eos-threshold", "0"), ("--eos-threshold", "1"),
            ("--eos-threshold", "nan"), ("--eos-threshold", "inf"),
            ("--timeout-seconds", "0"), ("--timeout-seconds", "-1"),
            ("--timeout-seconds", "nan"), ("--timeout-seconds", "inf"),
            ("--weights", "other"), ("--max-plates", "100"),
            ("--device", "mps"), ("--device", "cuda:-1"), ("--device", "cpu:1"),
        ]:
            with self.subTest(flag=flag, value=value):
                self.assert_invalid(infer.main, base + [flag, value])

    def test_inference_input_modes_are_exclusive(self):
        base = ["--checkpoint", "model.pt", "--output", "out"]
        self.assert_invalid(infer.main, base)
        self.assert_invalid(infer.main, base + ["--input", "scan.txt", "--input-dir", "scans"])

    def test_checkpoint_evaluation_dispatch(self):
        with patch("rgformer.training.run_checkpoint_evaluation") as run:
            self.assertEqual(evaluate.main([
                "--config", "a.yaml", "--checkpoint", "last.pt", "--output", "out",
                "--weights", "raw", "--eos-threshold", "0.6",
            ]), 0)
            run.assert_called_once_with(
                config=Path("a.yaml"), checkpoint=Path("last.pt"),
                output=Path("out"), weights="raw", eos_threshold=0.6, device="cuda:0",
            )

    def test_checkpoint_evaluation_explicit_devices(self):
        base = ["--config", "a.yaml", "--checkpoint", "last.pt", "--output", "out"]
        for value, expected in (("cpu", "cpu"), ("cuda:2", "cuda:2"), ("cuda", "cuda:0")):
            with self.subTest(value=value), patch("rgformer.training.run_checkpoint_evaluation") as run:
                self.assertEqual(evaluate.main(base + ["--device", value]), 0)
                run.assert_called_once_with(
                    config=Path("a.yaml"), checkpoint=Path("last.pt"), output=Path("out"),
                    weights=None, eos_threshold=None, device=expected)

    def test_invalid_cuda_index_cannot_alias_another_device(self):
        from rgformer.runtime_errors import execution_device
        # A two-GPU topology must not accept a large index as GPU 0/1,
        # even if the installed Torch narrows DeviceIndex during parsing.
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=2):
            for value in ("cuda:128", "cuda:255", "cuda:256", "cuda:257"):
                with self.subTest(value=value), self.assertRaises((ValueError, RuntimeError)):
                    execution_device(value)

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
            ["--prediction", "pred.json", "--reference", "ref.json", "--device", "cpu"],
            ["--checkpoint", "last.pt", "--device", "mps"],
        ]:
            with self.subTest(args=tail):
                self.assert_invalid(evaluate.main, base + tail)


class TestCLIUsage(unittest.TestCase):
    """Real command-line use from a separate working directory."""

    def test_version_and_help_without_site_packages(self):
        from rgformer import __version__

        project = Path(__file__).resolve().parent
        for script, options in (
            ("train.py", ["--version"]), ("evaluate.py", ["--version"]),
            ("infer.py", ["--version"]), ("diagnose.py", ["--version"]),
            ("diagnose.py", ["train", "--help"]),
        ):
            with self.subTest(script=script, options=options):
                result = subprocess.run(
                    [sys.executable, "-S", str(project / script), *options],
                    capture_output=True, text=True, check=True)
                if "--version" in options:
                    self.assertIn(__version__, result.stdout)
                else:
                    self.assertIn("--ema-device", result.stdout)

    def test_real_relative_yaml_and_cli_paths(self):
        from rgformer.config import load_training_config, load_checkpoint_database

        project = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix="RGFormer ") as temporary:
            work = Path(temporary).resolve()
            cfgdir = work / "配置 目录"
            cfgdir.mkdir()
            config = cfgdir / "训练.yaml"
            # UTF-8 BOM as emitted by some Windows editors; paths are relative
            # to YAML, but --output and JSON inputs are relative to the caller.
            config.write_text(
                "data:\n  database: '../样本 库/index.sqlite3'\n"
                "train:\n  output: '../训练 输出'\n  stages: [{name: smoke, updates: 1}]\n"
                "evaluation: {surface_grid_size: 8}\n",
                encoding="utf-8-sig")
            prior = Path.cwd()
            try:
                os.chdir(work)
                base = load_training_config(Path("配置 目录/训练.yaml"))
                self.assertEqual(Path(base["data"]["database"]), work / "样本 库/index.sqlite3")
                self.assertEqual(Path(base["train"]["output"]), work / "训练 输出")
                self.assertEqual(load_checkpoint_database(config), work / "样本 库/index.sqlite3")
                override = load_training_config(config, output="CLI 输出")
                self.assertEqual(Path(override["train"]["output"]), work / "CLI 输出")
            finally:
                os.chdir(prior)
            shutil.copyfile(project / "examples/geometry/predictions/identical.json",
                            work / "预测 文件.json")
            shutil.copyfile(project / "examples/database/references/sample_001.json",
                            work / "参考 文件.json")
            result = subprocess.run(
                [sys.executable, str(project / "evaluate.py"), "--config", "配置 目录/训练.yaml",
                 "--prediction", "预测 文件.json", "--reference", "参考 文件.json",
                 "--output", "评价 输出", "--export-reference"],
                cwd=work, capture_output=True, encoding="utf-8", errors="replace",
                env={**os.environ, "PYTHONUTF8": "1"})
            self.assertEqual(result.returncode, 0, result.stderr)
            record = json.loads((work / "评价 输出/metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(record["F"], 1.0)
            self.assertEqual(record["mean_distance"], 0.0)
            self.assertTrue((work / "评价 输出/reference.ply").is_file())


# Keep the default entry explicit: these modules are not named test_*.py
# and would otherwise be missed by unittest's filename discovery.
def load_tests(loader, tests, pattern):
    for module in (
        "tests.foundation_config",
        "tests.foundation_data",
        "tests.foundation_geometry",
        "tests.geometry_convolution",
        "tests.feature_components",
        "tests.observation_encoder",
        "tests.dual_memory",
        "tests.incremental_decoder",
        "tests.memory_residuals",
        "tests.set_supervision",
        "tests.training_engine",
        "tests.generation",
        "tests.geometry_metrics",
        "tests.fixed_evaluation",
        "tests.checkpoint_files",
        "tests.inference_exports",
        "tests.training_cli",
        "tests.full_workflow",
        "tests.performance_diagnostics",
    ):
        tests.addTests(loader.loadTestsFromName(module))
    return tests


if __name__ == "__main__":
    unittest.main()
