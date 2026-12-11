"""EC-10: real fixed-set scoring, ranking and raw/EMA evaluation transactions.

Control-flow fault cases substitute generation results only. A separate test
executes actual training updates, real RGFormer generation and CPU geometry;
the EOS logit alone is controlled there to avoid random-model timeout tests.
"""
from copy import deepcopy
from pathlib import Path
import json
import random
import shutil
import sqlite3
from contextlib import closing
import tempfile
import unittest
import weakref
from unittest.mock import patch

import numpy as np
import torch

from rgformer.config import inference_config, evaluation_config
from rgformer.data import EvaluationDataset, SnapshotIndex, fixed_evaluation_source, read_geometry_json
from rgformer.evaluation import (EvaluationAborted, EvaluationCancelled,
                                 evaluate_fixed, evaluate_formal, EvaluationProtocol, evaluate_training_update,
                                 ranking_key, is_better, reduce_fixed_samples)
from rgformer.generation import GenerationResult
from rgformer.geometry import Plate
from rgformer.metrics import (GeometryEvaluationError, failed_geometry_metrics,
                              SURFACE_PROTOCOL, MATERIAL_PROTOCOL, PLATE_MATCH_PROTOCOL,
                              _plate_match_record, _duplicate_record, _reference_coverage_record,
                              surface_tolerance_ratios)
from rgformer.model import RGFormer
from rgformer.optimization import WeightEMA, apply_stage_freeze
from rgformer.training import TrainingEngine
from tests.training_engine import smoke_config

ROOT = Path(__file__).resolve().parents[1]


def _rng_state(device="cpu"):
    return (random.getstate(), np.random.get_state(), torch.get_rng_state().clone(),
            tuple(s.clone() for s in torch.cuda.get_rng_state_all())
            if torch.device(device).type == "cuda" else ())


def _consume_rng(device="cpu"):
    random.random()
    np.random.random()
    torch.rand(3)
    if torch.device(device).type == "cuda":
        torch.rand(3, device=device)


def _assert_rng(test, before, device="cpu"):
    after = _rng_state(device)
    test.assertEqual(before[0], after[0])
    test.assertEqual(before[1][0], after[1][0])
    np.testing.assert_array_equal(before[1][1], after[1][1])
    test.assertEqual(before[1][2:], after[1][2:])
    test.assertTrue(torch.equal(before[2], after[2]))
    test.assertEqual(len(before[3]), len(after[3]))
    for a, b in zip(before[3], after[3]):
        test.assertTrue(torch.equal(a, b))


def _snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _assert_state(test, model, expected):
    state = model.state_dict()
    test.assertEqual(set(state), set(expected))
    for k in expected:
        test.assertTrue(torch.equal(state[k].cpu(), expected[k].cpu()), k)


def _fixture_plates(index, i):
    ref = read_geometry_json(index.lookup(i).model)
    return tuple(Plate.from_mapping({k: v[j:j+1].clone() for k, v in ref.training_tensors().items()})
                 for j in range(len(ref.parameters["center"])))


class TestFixedEvaluation(unittest.TestCase):
    def setUp(self):
        self.cfg = smoke_config()
        self.cfg["evaluation"].update(sample_count=5, volume_iou=True,
                                      surface_grid_size=4, volume_samples_per_plate=32)
        self.inference = inference_config(self.cfg)
        self.config = evaluation_config(self.cfg)
        self.model = RGFormer(self.cfg["model"])

    def _source(self, index):
        rules = self.config["rules"]
        return fixed_evaluation_source(index, rules["sample_count"], rules["seed"])

    def test_direct_fixed_evaluation_requires_finite_generation_guard(self):
        # A caller supplying resolved dictionaries directly cannot bypass
        # the finite fixed protocol validated for YAML/checkpoint callers.
        with SnapshotIndex(self.cfg["data"]["database"]) as index:
            source = self._source(index)
            for invalid in (None, 0, -1, float("inf"), float("nan"), True):
                config = deepcopy(self.config)
                config["rules"]["sample_timeout_seconds"] = invalid
                with (self.subTest(invalid=invalid),
                      patch("rgformer.evaluation.generate") as generate,
                      self.assertRaisesRegex(ValueError, "sample_timeout_seconds")):
                    evaluate_fixed(self.model, index, source, self.inference,
                                   config, device="cpu")
                generate.assert_not_called()

    def test_fixed_failures_exact_denominator_and_real_metrics(self):
        # Missing scan stays in the fixed set, retaining known reference
        # count. A scoring failure retains actual EOS but is not a completion.
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "db"
            shutil.copytree(ROOT / "examples/database", db)
            with SnapshotIndex(db / "index.sqlite3") as index:
                source = self._source(index)
                p0 = _fixture_plates(index, 0)
                p2 = _fixture_plates(index, 2)
                p4 = _fixture_plates(index, 4)
                index.lookup(3).scan.unlink()
                scripted = [
                    GenerationResult(p0, "eos", .1, len(p0)+1),
                    GenerationResult((), "eos", .1, 1),
                    GenerationResult(p2, "timeout", .1, len(p2)),
                    GenerationResult(p4, "eos", .1, len(p4)+1),
                ]
                # Geometry calculation really executes for the first two EOS
                # results. Inject a CPU numerical error on the final EOS.
                from rgformer.metrics import evaluate_geometry
                calls = []
                def score(*args, **kwargs):
                    calls.append(kwargs["termination"])
                    if len(calls) == 3:
                        # Actual reference and surface work finish; a later
                        # material failure must erase quality, not scale.
                        with patch("rgformer.metrics._volume_integral",
                                   side_effect=GeometryEvaluationError("injected material error")):
                            return evaluate_geometry(*args, **kwargs)
                    return evaluate_geometry(*args, **kwargs)
                before = _rng_state()
                with patch("rgformer.evaluation.generate", side_effect=scripted) as gen, \
                     patch("rgformer.evaluation.evaluate_geometry", side_effect=score):
                    report = evaluate_fixed(self.model, index, source, self.inference,
                                            self.config, device="cpu")
                _assert_rng(self, before)
                self.assertEqual(gen.call_count, 4)
                self.assertEqual(calls, ["eos", "eos", "eos"])
                self.assertEqual([r["sample_index"] for r in report.samples], list(range(5)))
                self.assertEqual([r["sample_id"] for r in report.samples], source["sample_ids"])
                # Every fixture has a readable reference, including the
                # missing scan; its actual reference-only work is timed.
                self.assertEqual([r["elapsed_seconds"] for r in report.samples],
                                 [.1, .1, .1, None, .1])
                self.assertTrue(all(r["geometry_seconds"] >= 0.
                                    for r in report.samples))
                m = report.metrics
                self.assertNotIn("geometry_seconds", m)
                for key in ("mean_c", "mean_q", "mean_f", "mean_volume_iou",
                            "mean_reference_equal_coverage"):
                    self.assertAlmostEqual(m[key], .2)
                self.assertEqual(m["eos_rate"], .6)
                self.assertEqual(m["nonempty_completion_rate"], .2)
                self.assertEqual(m["empty_eos_count"], 1)
                self.assertEqual(m["valid_distance_count"], 1)
                self.assertLess(m["mean_normalized_distance"], 1e-6)
                self.assertEqual(m["valid_plate_count"], 2)
                match = m["plate_match"]
                self.assertEqual(match["valid_object_count"], 2)
                self.assertEqual(match["paired_object_count"], 1)
                self.assertEqual(match["total_matched_count"], len(p0))
                self.assertEqual(match["mean_f1"], .5)
                self.assertEqual(report.samples[1]["plate_match"]["matched_count"], 0)
                self.assertEqual(m["valid_duplicate_object_count"], 2)
                self.assertEqual(m["total_duplicate_extra_count"], 0)
                self.assertEqual(m["mean_duplicate_rate"], 0.)
                self.assertEqual(report.samples[1]["duplicate_extra_count"], 0)
                self.assertEqual(m["valid_reference_coverage_object_count"], 2)
                self.assertTrue(all(p["hits"] == 0 for p in report.samples[1]["reference_plate_coverage"]))
                for row in report.samples[2:]:
                    self.assertEqual(row["reference_equal_coverage"], 0.)
                    self.assertIsNone(row["reference_plate_coverage"])
                    self.assertIsNone(row["reference_size_groups"])
                    self.assertIsNone(row["plate_match"])
                    self.assertIsNone(row["duplicate_extra_count"])
                    self.assertIsNone(row["duplicate_rate"])
                    self.assertIsNone(row["duplicate_pairs"])
                self.assertEqual(m["prediction_fewer_count"], 1)
                self.assertEqual(m["prediction_equal_count"], 1)
                self.assertEqual(m["termination_counts"], {"eos": 3, "timeout": 1, "input_error": 1})
                self.assertEqual(report.samples[2]["prediction_count"], len(p2))
                self.assertIsNone(report.samples[2]["mean_distance"])
                self.assertIsNone(report.samples[3]["prediction_count"])
                self.assertGreater(report.samples[3]["reference_count"], 0)
                self.assertEqual(report.samples[4]["termination"], "eos")
                self.assertEqual(report.samples[4]["geometry_status"], "numerical_error")
                self.assertEqual(report.samples[4]["error_phase"], "geometry")
                self.assertEqual(report.samples[4]["F"], 0.)
                self.assertIsNone(report.samples[4]["mean_normalized_distance"])
                for row in report.samples:
                    # Missing scan, timeout and failed material scoring
                    # all have independently readable reference geometry.
                    ref = read_geometry_json(index.lookup(row["sample_index"]).model,
                                             retain_patches=False).parameters
                    expected = evaluate_geometry(ref, ref, self.config["rules"])
                    self.assertEqual(row["reference_diameter"], expected["reference_diameter"])
                    self.assertEqual(row["surface_tolerance"], expected["surface_tolerance"])
                    self.assertEqual([b["tolerance"] for b in row["surface_by_tolerance"]],
                                     [b["tolerance"] for b in expected["surface_by_tolerance"]])
                json.dumps({"samples": report.samples, "metrics": m}, allow_nan=False)
                self.assertIsNotNone(ranking_key(report))
                self.assertEqual(report.purpose, "independent")
                with self.assertRaisesRegex(ValueError, "only formal"):
                    is_better(report, None)

    def test_failed_prefix_reference_only_and_secondary_error(self):
        from rgformer.evaluation import _evaluate_sample
        from rgformer.metrics import evaluate_geometry
        with SnapshotIndex(self.cfg["data"]["database"]) as index:
            source = self._source(index)
            dataset = EvaluationDataset(index, source)
            sample = dataset[0]
            ref = sample["reference_plates"]
            expected = evaluate_geometry(ref, ref, self.config["rules"])
            timeout = GenerationResult((), "timeout", .2, 1,
                                       error_type="TimeoutError", error_message="primary timeout")
            def run(result, **kwargs):
                with patch("rgformer.evaluation.generate", return_value=result):
                    return _evaluate_sample(self.model, dict(sample), device="cpu",
                                            inference=self.inference, config=self.config,
                                            threshold=.5, cancelled=kwargs.get("cancelled"))
            with patch("rgformer.evaluation.parameters_from_plates") as conversion, \
                 patch("rgformer.evaluation.evaluate_geometry") as scoring:
                row = run(timeout)
                conversion.assert_not_called()
                scoring.assert_not_called()
            self.assertEqual(row["reference_diameter"], expected["reference_diameter"])
            self.assertEqual(row["error"], "primary timeout")
            self.assertEqual(row["F"], 0.)
            self.assertIsNone(row["plate_match"])
            with patch("rgformer.metrics._reference_diameter",
                       side_effect=GeometryEvaluationError("secondary reference error")):
                row = run(timeout)
            self.assertEqual(row["termination"], "timeout")
            self.assertEqual(row["error"], "primary timeout")
            self.assertIsNone(row["reference_diameter"])
            self.assertEqual(row["reference_scale_error"]["status"], "numerical_error")
            self.assertTrue(row["recoverable"])
            # Cancellation during reference-only work must abort, not become
            # an ordinary timeout row, yet the actual timeout is retained.
            row = run(timeout, cancelled=lambda: True)
            self.assertTrue(row["evaluation_cancelled"])
            self.assertFalse(row["recoverable"])
            self.assertEqual(row["termination"], "timeout")
            with patch("rgformer.evaluation.parameters_from_plates",
                       side_effect=MemoryError("conversion failed")):
                row = run(GenerationResult((), "eos", .1, 1))
            self.assertEqual(row["termination"], "eos")
            self.assertEqual(row["geometry_status"], "resource_error")
            self.assertEqual(row["reference_diameter"], expected["reference_diameter"])
            self.assertIsNone(row["reference_plate_coverage"])

    def test_cancel_during_actual_cpu_geometry_keeps_eos_and_aborts(self):
        # Only the generation action is controlled. Stop inside real
        # reference/corner/surface evaluation, not at the next sample.
        from rgformer.metrics import evaluate_geometry
        with SnapshotIndex(self.cfg["data"]["database"]) as index:
            source = self._source(index)
            plates = _fixture_plates(index, source["sample_indices"][0])
            scoring = False
            checks = 0

            def cancelled():
                nonlocal checks
                if scoring:
                    checks += 1
                    return checks >= 3
                return False

            def score(*args, **kwargs):
                nonlocal scoring
                scoring = True
                return evaluate_geometry(*args, **kwargs)

            before = _rng_state()
            with patch("rgformer.evaluation.generate",
                       return_value=GenerationResult(plates, "eos", .1, len(plates)+1)) as gen, \
                 patch("rgformer.evaluation.evaluate_geometry", side_effect=score):
                with self.assertRaises(EvaluationCancelled) as cm:
                    evaluate_fixed(self.model, index, source, self.inference, self.config,
                                   device="cpu", cancelled=cancelled)
            self.assertEqual(gen.call_count, 1)
            self.assertEqual(checks, 3)
            self.assertEqual(len(cm.exception.samples), 1)
            row = cm.exception.samples[0]
            self.assertEqual(row["termination"], "eos")
            self.assertEqual(row["prediction_count"], len(plates))
            self.assertEqual(row["error_phase"], "geometry")
            self.assertTrue(row["evaluation_cancelled"])
            self.assertFalse(row["recoverable"])
            self.assertIsNone(row["mean_distance"])
            _assert_rng(self, before)

    def test_missing_reference_and_no_fp32_target_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "db"
            shutil.copytree(ROOT / "examples/database", db)
            with SnapshotIndex(db / "index.sqlite3") as index:
                source = self._source(index)
                index.lookup(0).model.unlink()
                dataset = EvaluationDataset(index, source)
                self.assertIsNone(dataset[0]["reference_count"])
                self.assertEqual(dataset[0]["termination"], "input_error")
                self.assertNotIn("reference_plates", dataset[0])
                with patch("rgformer.data.GeometryRecord.training_tensors",
                           side_effect=AssertionError("FP32 conversion used during evaluation")):
                    row = dataset[1]
                self.assertEqual(row["reference_plates"]["center"].dtype, np.float64)
                self.assertNotIn("target_plates", row)
                with patch.object(dataset, "_read_scan",
                                  side_effect=RuntimeError("DefaultCPUAllocator: can't allocate memory")):
                    row = dataset[1]
                self.assertEqual(row["termination"], "resource_error")
                self.assertIsNotNone(row["reference_count"])
                self.assertEqual(len(row["reference_plates"]["center"]), row["reference_count"])
                with patch.object(dataset, "_read_scan",
                                  side_effect=RuntimeError("unexpected sampling bug")):
                    with self.assertRaisesRegex(RuntimeError, "sampling bug"):
                        dataset[1]

    def test_equal_sample_not_equal_plate_weight_and_count_categories(self):
        # Distinct sample C/Q values ensure mean F is not harmonic(mean C,Q).
        rules = self.config["rules"]
        source = dict(actual_count=4, sample_indices=[0,1,2,3], sample_ids=list("abcd"))
        rows = []
        for i, (pred, ref, c, q, dist) in enumerate([
                (1, 5, .25, 1., .1), (4, 4, 1., .25, .4), (9, 2, 1., 1., .7)]):
            rows.append(dict(sample_index=i, sample_id=source["sample_ids"][i],
                             recoverable=True, termination="eos", prediction_count=pred,
                             reference_count=ref, C=c, Q=q, F=2*c*q/(c+q),
                             geometry_status="scored", mean_distance=2*dist,
                             plate_match_protocol=PLATE_MATCH_PROTOCOL,
                             plate_match=_plate_match_record(pred,ref,[]),
                             **_duplicate_record(pred, [dict(prediction_index=j, representative_index=0)
                                                        for j in range(1, pred)]),
                             **_reference_coverage_record(
                                  np.arange(1, ref+1), [rules["surface_grid_size"]**2] + [0]*(ref-1),
                                  rules["surface_grid_size"]),
                             mean_normalized_distance=dist, volume_iou=.5,
                             material_protocol=MATERIAL_PROTOCOL,
                             surface_protocol=SURFACE_PROTOCOL,
                             surface_by_tolerance=[
                                 dict(ratio=r, tolerance=r, C=bc, Q=bq,
                                      F=2*bc*bq/(bc+bq) if bc+bq else 0.)
                                 for r, bc, bq in zip(surface_tolerance_ratios(rules),
                                                       (0.,c,1.), (0.,q,1.))]))
        rows.append(dict(sample_index=3, sample_id="d", recoverable=True,
                         termination="input_error", prediction_count=None, reference_count=None,
                         **failed_geometry_metrics(rules,status="input_error")))
        m = reduce_fixed_samples(rows, source, rules)
        self.assertAlmostEqual(m["mean_f"], (.4+.4+1)/4)
        self.assertAlmostEqual(m["mean_reference_equal_coverage"], (1/5+1/4+1/2)/4)
        self.assertEqual(m["valid_reference_coverage_object_count"], 3)
        self.assertEqual(m["reference_size_groups"]["small"]["total_plate_count"], 6)
        self.assertEqual(m["reference_size_groups"]["large"]["total_plate_count"], 5)
        self.assertAlmostEqual(m["reference_size_groups"]["small"]["mean_coverage"],
                               (1/3+1/2+1)/3)
        self.assertEqual(m["reference_size_groups"]["large"]["mean_coverage"], 0.)
        self.assertAlmostEqual(m["mean_c"], 2.25/4)
        self.assertAlmostEqual(m["mean_q"], 2.25/4)
        self.assertEqual(m["surface_by_tolerance"][0]["mean_f"], 0.)
        self.assertEqual(m["surface_by_tolerance"][1]["mean_f"], m["mean_f"])
        self.assertEqual(m["surface_by_tolerance"][2]["mean_f"], .75)
        self.assertAlmostEqual(m["mean_normalized_distance"], .4)
        self.assertEqual(m["valid_plate_count"], 3)
        self.assertEqual(m["valid_duplicate_object_count"], 3)
        self.assertEqual(m["total_duplicate_extra_count"], 11)
        self.assertAlmostEqual(m["mean_duplicate_rate"], (0. + 3/4 + 8/9)/3)
        self.assertEqual([m[k] for k in ("prediction_fewer_count","prediction_equal_count",
                                         "prediction_more_count")], [1,1,1])
        self.assertAlmostEqual(m["mean_volume_iou"], .375)
        self.assertEqual(m["material_protocol"], MATERIAL_PROTOCOL)
        with self.assertRaisesRegex(ValueError, "material evaluation protocol"):
            reduce_fixed_samples([dict(rows[0],material_protocol="legacy"), *rows[1:]],
                                 source,rules)
        with self.assertRaises(ValueError):
            reduce_fixed_samples(rows[:-1], source, rules)
        with self.assertRaises(ValueError):
            reduce_fixed_samples(rows[::-1], source, rules)
        rows[-1]["recoverable"] = False
        with self.assertRaises(ValueError):
            reduce_fixed_samples(rows, source, rules)

    def test_fixed_metric_mean_preserves_zero_and_undefined_distance(self):
        # Ordinary FP64, equal object weighting, and one common valid-distance
        # denominator. Undefined is not zero; a scored F=0 is still complete.
        rules = dict(self.config["rules"], volume_iou=False)
        source = dict(actual_count=4, sample_indices=[0, 1, 2, 3], sample_ids=list("abcd"))
        rows = []
        for i, (pred, ref, f, distance, normalized) in enumerate([
                (1, 1, 1., 0., 0.),
                (2, 1, 0., .8, .4),
                (1, 1, .5, None, .2)]):
            rows.append(dict(sample_index=i, sample_id=source["sample_ids"][i],
                             recoverable=True, termination="eos",
                             prediction_count=pred, reference_count=ref,
                             C=f, Q=f, F=f, geometry_status="scored",
                             plate_match_protocol=PLATE_MATCH_PROTOCOL,
                             plate_match=_plate_match_record(pred,ref,[]),
                             **_duplicate_record(pred, []),
                             **_reference_coverage_record(
                                  np.ones(ref), [int(f*rules["surface_grid_size"]**2)]*ref,
                                  rules["surface_grid_size"]),
                             mean_distance=distance, mean_normalized_distance=normalized,
                             surface_protocol=SURFACE_PROTOCOL,
                             surface_by_tolerance=[
                                 dict(ratio=r, tolerance=r, C=f, Q=f, F=f)
                                 for r in surface_tolerance_ratios(rules)]))
        rows.append(dict(sample_index=3, sample_id="d", recoverable=True,
                         termination="input_error", prediction_count=None, reference_count=None,
                         **failed_geometry_metrics(rules, status="input_error")))
        metrics = reduce_fixed_samples(rows, source, rules)
        self.assertEqual(metrics["mean_f"], .375)
        self.assertEqual(metrics["eos_count"], 3)
        self.assertEqual(metrics["nonempty_completion_count"], 3)
        self.assertEqual(metrics["failure_count"], 1)
        self.assertEqual(metrics["valid_distance_count"], 2)
        self.assertEqual(metrics["mean_distance"], .4)
        self.assertEqual(metrics["mean_normalized_distance"], .2)
        self.assertEqual(metrics["valid_plate_count"], 3)
        self.assertEqual(metrics["prediction_equal_count"], 2)
        self.assertEqual(metrics["prediction_more_count"], 1)
        self.assertNotIn("mean_volume_iou", metrics)
        # A missing pair cannot turn into a zero distance, even if other
        # rows have successfully scored and remain eligible for selection.
        for row in rows[:2]:
            row["mean_normalized_distance"] = None
        metrics = reduce_fixed_samples(rows, source, rules)
        self.assertEqual(metrics["valid_distance_count"], 0)
        self.assertIsNone(metrics["mean_distance"])
        self.assertIsNone(metrics["mean_normalized_distance"])
        self.assertEqual(metrics["nonempty_completion_count"], 3)
        json.dumps(metrics, allow_nan=False)

    def test_fixed_mean_finite_extremes_and_failure_bands(self):
        import math
        from rgformer.evaluation import _mean
        from rgformer.metrics import evaluate_geometry
        from tests.geometry_metrics import geometry, board

        # Descriptive distances cannot invalidate a complete set merely
        # because their intermediate total overflows.
        rules = dict(self.config["rules"], volume_iou=True)
        source = dict(actual_count=4, sample_indices=list(range(4)),
                      sample_ids=list("abcd"))
        correct = geometry(board())
        scored = evaluate_geometry(correct, correct, rules, termination="eos")
        tiny = math.ulp(0.)
        rows = []
        for i in range(4):
            row = dict(deepcopy(scored), sample_index=i, sample_id=source["sample_ids"][i],
                       recoverable=True, termination="eos", prediction_count=1,
                       reference_count=1, mean_distance=1e308,
                       mean_normalized_distance=1e308)
            # Exercise the real fixed match reducer, including its actual
            # paired-object denominator, independently of geometry generation.
            row["plate_match"]["mean_thickness_error"] = tiny
            rows.append(row)
        result = reduce_fixed_samples(rows, source, rules)
        self.assertEqual(result["mean_distance"], 1e308)
        self.assertEqual(result["mean_normalized_distance"], 1e308)
        self.assertEqual(result["plate_match"]["mean_thickness_error"], tiny)
        self.assertEqual(result["valid_distance_count"], 4)
        self.assertEqual(result["nonempty_completion_count"], 4)
        self.assertEqual(_mean([float.fromhex("0x1.fffffffffffffp+1023")]*3, 3),
                         float.fromhex("0x1.fffffffffffffp+1023"))
        self.assertIsNone(_mean([], 0))
        for material in (True, False):
            rules = dict(rules, volume_iou=material)
            failed = [dict(sample_index=i, sample_id=ident, recoverable=True,
                           termination="timeout", prediction_count=1, reference_count=1,
                           **failed_geometry_metrics(rules, status="generation_failed"))
                      for i, ident in enumerate(source["sample_ids"])]
            summary = reduce_fixed_samples(failed, source, rules)
            self.assertEqual(summary["sample_count"], 4)
            self.assertEqual(summary["mean_f"], 0.)
            for band_index, name in ((0, "C"), (1, "Q"), (2, "F")):
                bad = deepcopy(failed)
                bad[0]["surface_by_tolerance"][band_index][name] = .5
                if band_index == 1:
                    bad[0][name] = .5
                with self.assertRaisesRegex(ValueError, "invalid surface"):
                    reduce_fixed_samples(bad, source, rules)

    def test_all_fail_no_best_and_ranking_rounded_order(self):
        from dataclasses import replace
        from fractions import Fraction
        from rgformer.evaluation import FixedEvaluation
        from rgformer.metrics import evaluate_geometry
        from tests.geometry_metrics import geometry, board

        rules = dict(self.config["rules"], surface_grid_size=16,
                     volume_samples_per_plate=2048, ranking_decimals=2, volume_iou=True)
        source = dict(actual_count=1, sample_indices=[0], sample_ids=["a"])

        def report(pred, ref, termination="eos"):
            row = dict(sample_index=0, sample_id="a", recoverable=True,
                       termination=termination, prediction_count=len(pred["center"]),
                       reference_count=len(ref["center"]),
                       **evaluate_geometry(pred, ref, rules, termination=termination))
            rows = (row,)
            return FixedEvaluation(source, rules, .5, "raw", rows,
                                   reduce_fixed_samples(rows, source, rules))

        correct = geometry(board())
        perfect = report(correct, correct)
        thick = report(geometry(board(sizes=(2, 2, .5))), correct)
        duplicate = report(geometry(board(), board()), correct)
        split = report(geometry(board(center=(-.5, 0, 0), sizes=(1, 2, .25)),
                                board(center=(.5, 0, 0), sizes=(1, 2, .25))), correct)
        empty = report(geometry(), correct)
        timeout = report(correct, correct, "timeout")
        self.assertEqual(ranking_key(perfect), (100, 100, Fraction(100), 1, 0))
        self.assertEqual(ranking_key(thick)[:1], ranking_key(perfect)[:1])
        self.assertTrue(is_better(perfect, thick))
        self.assertEqual(ranking_key(duplicate), (100, 100, Fraction(100), 1, -1))
        self.assertTrue(is_better(perfect, duplicate))
        # The material term takes precedence over the final duplicate
        # count; strict improvements compose transitively, not pairwise
        # tolerance-dependent comparisons.
        self.assertTrue(is_better(duplicate, thick))
        self.assertFalse(is_better(thick, duplicate))
        self.assertTrue(is_better(perfect, thick))
        self.assertEqual(ranking_key(split), ranking_key(perfect))
        self.assertFalse(is_better(split, perfect))
        self.assertFalse(is_better(perfect, split))
        for failed in (empty, timeout):
            self.assertIsNone(ranking_key(failed))
            self.assertFalse(is_better(failed, None))
            self.assertFalse(is_better(failed, perfect))
            self.assertTrue(is_better(perfect, failed))
        # A separated tiny plate is below both object-level bucket resolutions,
        # yet its own missing grid hits must affect the exact local term.
        small = board(center=(3, 0, 0), sizes=(.1, .1, .25))
        reference = geometry(board(), small)
        full = report(reference, reference)
        missed = report(correct, reference)
        self.assertEqual(ranking_key(full)[:2], ranking_key(missed)[:2])
        self.assertEqual(ranking_key(missed)[2], Fraction(50))
        self.assertTrue(is_better(full, missed))
        small2 = board(center=(-3, 0, 0), sizes=(.1, .1, .25))
        reference3 = geometry(board(), small, small2)
        full3 = report(reference3, reference3)
        missed3 = report(geometry(board(), small), reference3)
        self.assertEqual(ranking_key(full3)[:2], ranking_key(missed3)[:2])
        self.assertEqual(ranking_key(missed3)[2], Fraction(200, 3))
        self.assertEqual(missed3.metrics["ranking_components"]["local_numerator"], 200)
        self.assertEqual(missed3.metrics["ranking_components"]["local_denominator"], 3)
        self.assertTrue(is_better(full3, missed3))
        # Mixed fixed sets: even when other slots are identical, no final
        # macro rounding may erase a local fractional loss or a completion.
        source2 = dict(actual_count=2, sample_indices=[0, 1], sample_ids=["a", "b"])
        def combine(a, b):
            rows = (a.samples[0], dict(b.samples[0], sample_index=1, sample_id="b"))
            return FixedEvaluation(source2, rules, .5, "raw", rows,
                                   reduce_fixed_samples(rows, source2, rules))
        wrong = report(geometry(board(center=(10, 0, 0))), correct)
        self.assertEqual(ranking_key(wrong), (0, 0, Fraction(0), 1, 0))
        self.assertTrue(is_better(combine(perfect, wrong), combine(perfect, timeout)))
        self.assertTrue(is_better(combine(perfect, full), combine(perfect, missed)))
        self.assertEqual(ranking_key(combine(perfect, missed3))[2], Fraction(500, 3))
        self.assertTrue(is_better(combine(perfect, full3), combine(perfect, missed3)))
        self.assertTrue(is_better(combine(perfect, perfect), combine(perfect, duplicate)))
        for protocol in ("ranking_protocol", "reference_coverage_protocol", "duplicate_protocol",
                         "surface_protocol", "material_protocol", "plate_match_protocol"):
            with self.assertRaises(ValueError):
                is_better(replace(perfect, metrics=dict(perfect.metrics, **{protocol: None})), perfect)
        with self.assertRaises(ValueError):
            is_better(replace(perfect, eos_threshold=.9), perfect)
        with self.assertRaises(ValueError):
            ranking_key(replace(perfect, samples=()))
        with self.assertRaises(ValueError):
            ranking_key(replace(perfect, metrics=dict(perfect.metrics, mean_volume_iou=.1)))
        for change in (dict(termination="cancelled"), dict(evaluation_cancelled=True),
                       dict(recoverable=False)):
            rows = (dict(perfect.samples[0], **change),)
            with self.assertRaises(ValueError):
                ranking_key(replace(perfect, samples=rows))

    def test_cancellation_unsafe_failure_and_loader_failure_restore(self):
        cfg = self.cfg
        model = self.model
        apply_stage_freeze(model, ["decoder"])
        ema = WeightEMA(model, cfg["train"]["ema"])
        # Deliberately separate raw from EMA.
        with torch.no_grad():
            next(model.parameters()).add_(.25)
        raw = _snapshot(model)
        runtime = model.runtime_settings()
        modes = tuple(m.training for m in model.modules())
        params = tuple(id(p) for p in model.parameters())
        old_precision = torch.get_float32_matmul_precision()
        with SnapshotIndex(cfg["data"]["database"]) as index:
            source = self._source(index)
            for term, exc_type in (("cancelled", EvaluationCancelled),
                                   ("runtime_error", EvaluationAborted)):
                before = _rng_state()
                def fail(*args, **kwargs):
                    _consume_rng()
                    self.assertTrue(all(not m.training for m in model.modules()))
                    _assert_state(self, model, ema.snapshot())
                    return GenerationResult((), term, .1, 1, "Injected", term, False)
                with patch("rgformer.evaluation.generate", side_effect=fail):
                    with self.assertRaises(exc_type) as cm:
                        evaluate_formal(model, index, EvaluationProtocol.from_run(
                        source, cfg, has_ema=True), device="cpu", ema=ema)
                self.assertEqual(len(cm.exception.samples), 1)
                self.assertFalse(hasattr(cm.exception, "metrics"))
                _assert_rng(self, before)
                _assert_state(self, model, raw)
                self.assertEqual(tuple(id(p) for p in model.parameters()), params)
                self.assertEqual(model.runtime_settings(), runtime)
                self.assertEqual(tuple(m.training for m in model.modules()), modes)
                self.assertEqual(torch.get_float32_matmul_precision(), old_precision)
            with patch("rgformer.evaluation.make_eval_loader", side_effect=RuntimeError("loader dead")):
                with self.assertRaises(EvaluationAborted) as cm:
                    evaluate_formal(model, index, EvaluationProtocol.from_run(
                        source, cfg, has_ema=True), device="cpu", ema=ema)
            self.assertEqual(cm.exception.samples, ())
            _assert_state(self, model, raw)
            # Exhaustion after one real fixed input is incomplete, never a
            # smaller denominator or a replacement draw.
            dataset = EvaluationDataset(index, source)
            with patch("rgformer.evaluation.make_eval_loader", return_value=[[dataset[0]]]), \
                 patch("rgformer.evaluation.generate",
                       return_value=GenerationResult((), "eos", .1, 1)):
                with self.assertRaisesRegex(EvaluationAborted,
                                            "loader ended before sample") as cm:
                    evaluate_formal(model, index, EvaluationProtocol.from_run(
                        source, cfg, has_ema=True), device="cpu", ema=ema)
            self.assertEqual(len(cm.exception.samples), 1)
            self.assertEqual(cm.exception.samples[0]["sample_index"], source["sample_indices"][0])
            self.assertFalse(hasattr(cm.exception, "metrics"))
            _assert_state(self, model, raw)
            before = _rng_state()
            # Cancellation even at a completely finished sample is not a
            # publishable report if the user cancels before completion.
            cancelled = False
            def complete(*args, **kw):
                nonlocal cancelled
                cancelled = True
                return GenerationResult((), "eos", .1, 1)
            with patch("rgformer.evaluation.generate", side_effect=complete):
                with self.assertRaises(EvaluationCancelled) as cm:
                    evaluate_formal(model, index, EvaluationProtocol.from_run(
                        source, cfg, has_ema=True), device="cpu", ema=ema,
                                    cancelled=lambda: cancelled)
            self.assertEqual(cm.exception.samples[0]["termination"], "eos")
            _assert_rng(self,before)
            _assert_state(self,model,raw)

    def test_fixed_identity_change_aborts_instead_of_scoring_old_id(self):
        # Establish the fixed source against a real SQLite snapshot, then
        # simulate a provider violating its immutable-snapshot contract.
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "db"
            shutil.copytree(ROOT / "examples/database", db)
            with SnapshotIndex(db / "index.sqlite3") as index:
                source = self._source(index)
                i = source["sample_indices"][1]
                with closing(sqlite3.connect(index.path)) as conn, conn:
                    conn.execute("UPDATE samples SET sample_id=?, scan=? WHERE sample_index=?",
                                 ("changed-fixed-id", "broken\x00path", i))
                before = _rng_state()
                raw = _snapshot(self.model)
                runtime = self.model.runtime_settings()
                modes = tuple(m.training for m in self.model.modules())
                with patch("rgformer.evaluation.generate", return_value=GenerationResult(
                        (), "eos", .1, 1)) as gen:
                    with self.assertRaisesRegex(EvaluationAborted, "fixed evaluation identity changed") as cm:
                        evaluate_fixed(self.model, index, source, self.inference,
                                       self.config, device="cpu")
                self.assertEqual(gen.call_count, 1)
                self.assertEqual(len(cm.exception.samples), 1)
                self.assertFalse(hasattr(cm.exception, "metrics"))
                _assert_rng(self, before)
                _assert_state(self, self.model, raw)
                self.assertEqual(self.model.runtime_settings(), runtime)
                self.assertEqual(tuple(m.training for m in self.model.modules()), modes)

    def test_runtime_restore_failure_preserves_primary_interruption(self):
        model = self.model
        apply_stage_freeze(model, ["decoder"])
        modes = tuple(m.training for m in model.modules())
        runtime = model.runtime_settings()
        precision = torch.get_float32_matmul_precision()
        set_runtime = model.set_runtime
        calls = 0
        def fail_restore(**kwargs):
            nonlocal calls
            calls += 1
            set_runtime(**kwargs)
            if calls == 2:
                raise RuntimeError("injected runtime restore failure")
        with SnapshotIndex(self.cfg["data"]["database"]) as index:
            source = self._source(index)
            before = _rng_state()
            with patch.object(model, "set_runtime", side_effect=fail_restore), \
                 patch("rgformer.evaluation.generate", side_effect=KeyboardInterrupt("primary interrupt")):
                with self.assertRaisesRegex(EvaluationCancelled, "primary interrupt") as cm:
                    evaluate_fixed(model, index, source, self.inference, self.config, device="cpu")
            self.assertTrue(any("injected runtime restore failure" in note
                                for note in cm.exception.__notes__))
            self.assertEqual(model.runtime_settings(), runtime)
            self.assertEqual(tuple(m.training for m in model.modules()), modes)
            self.assertEqual(torch.get_float32_matmul_precision(), precision)
            _assert_rng(self, before)

    def test_partial_ema_load_failure_restores_raw_before_return(self):
        model = self.model
        apply_stage_freeze(model, ["decoder"])
        ema = WeightEMA(model, self.cfg["train"]["ema"])
        with torch.no_grad():
            next(model.parameters()).add_(.25)
        raw = _snapshot(model)
        runtime = model.runtime_settings()
        modes = tuple(m.training for m in model.modules())
        params = tuple(id(p) for p in model.parameters())
        load = model.load_state_dict
        calls = 0

        def interrupted_load(state, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                # Mimic an interrupted load after a real live parameter copy.
                name, param = next(iter(model.named_parameters()))
                with torch.no_grad():
                    param.copy_(state[name])
                _consume_rng()
                raise KeyboardInterrupt("partial EMA load interrupted")
            return load(state, **kwargs)

        with SnapshotIndex(self.cfg["data"]["database"]) as index:
            source = self._source(index)
            before = _rng_state()
            with patch.object(model, "load_state_dict", side_effect=interrupted_load), \
                 patch("rgformer.evaluation.generate") as generate:
                with self.assertRaisesRegex(EvaluationCancelled,
                                            "partial EMA load interrupted") as cm:
                    evaluate_formal(model, index, EvaluationProtocol.from_run(
                        source, self.cfg, has_ema=True), device="cpu", ema=ema)
            generate.assert_not_called()
            self.assertEqual(cm.exception.samples, ())
            self.assertEqual(calls, 2)
            _assert_state(self, model, raw)
            _assert_rng(self, before)
            self.assertEqual(model.runtime_settings(), runtime)
            self.assertEqual(tuple(m.training for m in model.modules()), modes)
            self.assertEqual(tuple(id(p) for p in model.parameters()), params)
            self.assertEqual(index.lookup_id(source["sample_indices"][0]),
                             source["sample_ids"][0])

    def test_raw_selection_and_independent_snapshots(self):
        cfg = self.cfg
        cfg["evaluation"]["use_ema"] = False
        model = self.model
        model.register_buffer("evaluation_test_counter", torch.tensor(5))
        ema = WeightEMA(model, cfg["train"]["ema"])
        with torch.no_grad():
            next(model.parameters()).add_(.25)
        raw = _snapshot(model)
        with SnapshotIndex(cfg["data"]["database"]) as index:
            source = self._source(index)
            param_name = next(iter(dict(model.named_parameters())))
            def raw_generation(*args, **kw):
                self.assertTrue(torch.equal(next(model.parameters()).cpu(), raw[param_name]))
                # Persistent buffer mutation is a fault injection; formal
                # raw must be restored just as when EMA is selected.
                model.evaluation_test_counter.add_(1)
                return GenerationResult((), "eos", .1, 1)
            with patch("rgformer.evaluation.generate", side_effect=raw_generation):
                result = evaluate_formal(model, index, EvaluationProtocol.from_run(
                        source, cfg, has_ema=True), device="cpu", ema=ema)
            self.assertEqual(result.evaluation.weights_kind, "raw")
            self.assertIs(result.weights, result.raw)
            self.assertIsNotNone(result.ema)
            _assert_state(self, model, raw)
            first = param_name
            result.raw[first].zero_()
            _assert_state(self, model, raw)
            result.ema[first].zero_()
            self.assertFalse(torch.equal(ema.state_dict()[first].cpu(), result.ema[first]))
            cfg["evaluation"]["use_ema"] = True
            cfg["train"]["ema"]["enabled"] = False
            with patch("rgformer.evaluation.generate", return_value=GenerationResult((), "eos", .1, 1)):
                result = evaluate_formal(model, index, EvaluationProtocol.from_run(
                        source, cfg, has_ema=False), device="cpu")
            self.assertEqual(result.evaluation.weights_kind,"raw")
            self.assertIsNone(result.ema)
            _assert_state(self,model,raw)


class TestFormalTrainingIntegration(unittest.TestCase):
    def _run(self, device, *, workers=0):
        cfg = smoke_config(device, "bf16")
        cfg["loader"].update(num_workers=workers, persistent_workers=True,
                             prefetch_factor=2)
        cfg["evaluation"].update(sample_count=2, surface_grid_size=4, sample_timeout_seconds=30)
        cfg["train"]["ema"].update(decay=.6, warmup_steps=0)
        cfg["train"]["stages"] = [{
            "name": "formal", "updates": 2,
            "train": {"amp": "fp32", "eval_every_updates": 1, "freeze_modules": ["decoder"]},
            "compute": {"matmul_precision": "high", "stem_point_chunk": 32},
        }]
        engine = TrainingEngine(cfg)
        reports = []
        def evaluate_boundary(e, record):
            model = e.model
            raw = _snapshot(model)
            shadow = e.ema.snapshot()
            modes = tuple(m.training for m in model.modules())
            req = tuple(p.requires_grad for p in model.parameters())
            params = tuple(id(p) for p in model.parameters())
            runtime = model.runtime_settings()
            precision = torch.get_float32_matmul_precision()
            before = _rng_state(device)
            opt = e.optimizer
            opt_states = [(p, state, {k: v.detach().clone() for k,v in state.items()
                                     if torch.is_tensor(v)})
                          for p,state in opt.state.items()]
            # Actual encode/decode/plate geometry executes. Only force one
            # ADD then EOS per sample so the test does not depend on learned EOS.
            calls = []
            def control_eos(module, args, output):
                self.assertTrue(torch.is_inference_mode_enabled())
                self.assertTrue(torch.is_autocast_enabled(torch.device(device).type))
                if not calls:
                    _assert_state(self,model,shadow)
                    self.assertTrue(any(not torch.equal(raw[k],shadow[k]) for k in raw))
                    self.assertEqual(model.runtime_settings()["compute"], cfg["compute"])
                    self.assertFalse(any(model.runtime_settings()["checkpoint"].values()))
                    self.assertEqual(torch.get_float32_matmul_precision(),
                                     cfg["compute"]["matmul_precision"])
                    self.assertTrue(all(not m.training for m in model.modules()))
                _consume_rng(device)
                calls.append(1)
                return output._replace(eos_logits=torch.full_like(
                    output.eos_logits, -2. if len(calls)%2 else 2.))
            handle = model.prediction_heads.register_forward_hook(control_eos)
            try:
                with patch.object(model, "encode", wraps=model.encode) as encode:
                    # Source and protocol accessors expose copies, never the live slots.
                    slots = e.evaluation_source
                    slots["sample_ids"][0] = "not-a-real-slot"
                    self.assertNotEqual(slots, e.evaluation_source)
                    protocol = e.formal_evaluation_protocol()
                    protocol.config["rules"]["sample_timeout_seconds"] += 1
                    self.assertNotEqual(protocol, e.formal_evaluation_protocol())
                    # Reject drift before any generation (even before first best).
                    original = e.base_config["evaluation"]["sample_timeout_seconds"]
                    e.base_config["evaluation"]["sample_timeout_seconds"] = original + 1
                    try:
                        with self.assertRaisesRegex(ValueError, "protocol changed"):
                            evaluate_training_update(e, record)
                    finally:
                        e.base_config["evaluation"]["sample_timeout_seconds"] = original
                    result = evaluate_training_update(e, record)
                    self.assertEqual(result.evaluation.purpose, "formal")
                    self.assertEqual(encode.call_count,2)
                    self.assertTrue(all(call.args[0].ndim == 2 and call.args[0].shape[1] == 3
                                        and call.args[0].device.type == "cpu"
                                        for call in encode.call_args_list))
            finally:
                handle.remove()
            self.assertEqual(len(calls),4)
            self.assertEqual(result.evaluation.weights_kind,"ema")
            self.assertIs(result.weights,result.ema)
            self.assertEqual(result.evaluation.metrics["sample_count"],2)
            self.assertEqual(result.evaluation.metrics["nonempty_completion_count"],2)
            self.assertEqual(result.evaluation.metrics["valid_distance_count"],2)
            self.assertEqual(result.evaluation.metrics["eos_rate"],1.)
            self.assertEqual(result.evaluation.source,e.evaluation_source)
            self.assertEqual(result.evaluation.rules,cfg["evaluation"])
            for k in raw:
                self.assertTrue(torch.equal(raw[k],result.raw[k]),k)
                self.assertTrue(torch.equal(shadow[k],result.ema[k]),k)
            _assert_state(self,model,raw)
            _assert_rng(self,before,device)
            self.assertEqual(tuple(m.training for m in model.modules()),modes)
            self.assertEqual(tuple(p.requires_grad for p in model.parameters()),req)
            self.assertEqual(tuple(id(p) for p in model.parameters()),params)
            self.assertEqual(model.runtime_settings(),runtime)
            self.assertEqual(torch.get_float32_matmul_precision(),precision)
            self.assertIs(e.optimizer,opt)
            for p,state,values in opt_states:
                self.assertIs(opt.state[p],state)
                for k,v in values.items():
                    self.assertTrue(torch.equal(state[k],v))
            reports.append(result.evaluation)
        engine.run(on_evaluation=evaluate_boundary, on_event=lambda e: None)
        self.assertEqual(engine.status,"completed")
        self.assertEqual(engine.progress.global_update,2)
        self.assertEqual(engine.progress.global_draws,2)
        self.assertEqual(len(reports),2)
        self.assertEqual(reports[0].source,reports[1].source)
        self.assertIsInstance(is_better(reports[1],reports[0]),bool)

    def test_cpu_real_formal_training(self):
        self._run("cpu")

    def test_cpu_real_formal_loader_handoff(self):
        from torch.utils.data import DataLoader
        from rgformer.data import PlateDataset

        original_iter = DataLoader.__iter__
        pools, segments, refs = [], [], []

        def observe(loader):
            # Both transitions (training -> evaluation -> training) must
            # happen only after the previous native pool really exited.
            self.assertFalse(any(w.is_alive() for pool in pools for w in pool))
            self.assertEqual(loader.multiprocessing_context.get_start_method(), "spawn")
            self.assertFalse(loader.pin_memory)
            self.assertIsNone(loader.dataset.index._connection)
            segments.append(("train" if isinstance(loader.dataset, PlateDataset)
                             else "evaluation", len(loader)))
            iterator = original_iter(loader)
            pools.append(tuple(iterator._workers))
            refs.append(weakref.ref(iterator))
            return iterator

        with patch.object(DataLoader, "__iter__", new=observe):
            self._run("cpu", workers=1)
        self.assertEqual(segments, [("train", 1), ("evaluation", 2)] * 2)
        self.assertFalse(any(w.is_alive() for pool in pools for w in pool))
        self.assertTrue(all(ref() is None for ref in refs))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "target CUDA BF16 device unavailable")
    def test_cuda_real_formal_training(self):
        self._run("cuda:0")


if __name__ == "__main__":
    unittest.main()
