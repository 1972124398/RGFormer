"""EC-11: real CPU model checkpoints and fixed evaluation integration."""
from collections import OrderedDict
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import torch

from rgformer.checkpoint import (CheckpointError, CheckpointWriter, _write_checkpoint,
                                 load_checkpoint_model, validate_checkpoint)
from rgformer.config import ConfigError, inference_config, evaluation_config
from rgformer.data import SnapshotIndex, fixed_evaluation_source
from rgformer.evaluation import (evaluate_formal, EvaluationProtocol,
                                 EvaluationCancelled, EvaluationAborted)
from rgformer.generation import GenerationResult
from rgformer.model import RGFormer
from rgformer.training import TrainingEngine
from rgformer.evaluation import run_checkpoint_evaluation
from tests.training_engine import smoke_config

ROOT = Path(__file__).resolve().parents[1]


def read_file(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def equal_state(test, got, expected):
    test.assertEqual(set(got), set(expected))
    for key, value in got.items():
        test.assertTrue(torch.equal(value.cpu(), expected[key].cpu()), key)


def save_checkpoint_fixture(path, document):
    """Validate fixture data and use the actual low-level publication primitive."""
    validate_checkpoint(document)
    _write_checkpoint(path, document, replace_existing=True, before_publish=None)


def make_last(cfg, *, ema=False):
    # Complete real empty-EOS fixed report. No pretended training state.
    model = RGFormer(cfg["model"])
    cfg["train"]["ema"]["enabled"] = ema
    from rgformer.optimization import WeightEMA
    shadow = WeightEMA(model, cfg["train"]["ema"]) if ema else None
    with SnapshotIndex(cfg["data"]["database"]) as index:
        source = fixed_evaluation_source(index, cfg["evaluation"]["sample_count"],
                                         cfg["evaluation"]["seed"])
        # Set a real constant EOS head; all other network computations remain real.
        with torch.no_grad():
            model.prediction_heads.eos.last.weight.zero_()
            model.prediction_heads.eos.last.bias.fill_(5.)
        if ema:
            shadow = WeightEMA(model, cfg["train"]["ema"])
        protocol = EvaluationProtocol.from_run(source, cfg, has_ema=shadow is not None)
        formal = evaluate_formal(model, index, protocol, device="cpu", ema=shadow)
    return dict(schema_version=5, architecture_version=9, checkpoint_type="last", run_id="diagnostic-only",
                inference_config=inference_config(cfg), evaluation_config=evaluation_config(cfg),
                raw=formal.raw, ema=formal.ema, weights_kind=formal.evaluation.weights_kind,
                stage="fixture", stage_index=0, global_update=1, stage_update=1,
                evaluation_source=source, evaluation_metrics=formal.evaluation.metrics)


class TestCheckpointFiles(unittest.TestCase):
    def setUp(self):
        self.cfg = smoke_config()
        self.cfg["evaluation"].update(sample_count=1, surface_grid_size=4)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)

    def test_complete_resume_snapshot_at_real_update_and_evaluation_boundaries(self):
        from rgformer.resume import capture_resume_state, load_resume_state, validate_resume_state
        from rgformer.evaluation import ranking_summary_key
        from rgformer.data import TrainingDrawCursor
        cfg = self.cfg
        cfg["train"]["ema"].update(enabled=True, update_every=2, warmup_steps=0)
        cfg["train"]["stages"] = [
            {"name": "first", "updates": 2},
            {"name": "second", "updates": 1, "reset_optimizer": True},
        ]
        cfg["evaluation"]["use_ema"] = True
        cfg["train"]["output"] = str(self.tmp / "run")
        engine = TrainingEngine(cfg)
        writer = CheckpointWriter(self.tmp / "run", engine.run_id)
        before, after = {}, {}
        saves = []
        path = writer.output / "resume.pt"

        def event(row):
            if row["event"] == "stage_start":
                with self.assertRaisesRegex(RuntimeError, "completed update"):
                    capture_resume_state(engine, writer)
            elif row["event"] == "update":
                state = capture_resume_state(engine, writer)
                before[row["global_update"]] = state
                self.assertEqual(state["progress"]["global_update"], row["global_update"])
                self.assertEqual(state["ema"]["last_update"], row["global_update"])
                equal_state(self, state["raw"], engine.model.state_dict())
                for name, tensor in engine.model.state_dict().items():
                    self.assertNotEqual(tensor.data_ptr(), state["raw"][name].data_ptr(), name)
                torch.testing.assert_close(state["model_rng"]["torch_cpu"],
                                           torch.get_rng_state(), rtol=0, atol=0)
                cursor = TrainingDrawCursor.from_state(state["train_draw"])
                self.assertEqual(cursor.consumed_batches, row["stage_micro_batches"])

        def save(e, record, *, reason):
            writer.save_resume(e, record, reason=reason)
            loaded = load_resume_state(path)
            saves.append((record.global_update, reason, loaded["selection"]["last_update"]))
            self.assertEqual(loaded["schema_version"], 2)
            self.assertEqual(loaded["progress"]["global_update"], record.global_update)
            self.assertEqual(loaded["selection"], writer.capture_selection_state(
                e.formal_evaluation_protocol()))
            if reason == "after_evaluation":
                state = after[record.global_update]
                self.assertEqual(loaded["progress"], state["progress"])
                self.assertEqual(loaded["selection"], state["selection"])
                self.assertEqual(loaded["optimizer_parameter_names"], state["optimizer_parameter_names"])
                equal_state(self, loaded["raw"], state["raw"])
                equal_state(self, loaded["ema"]["shadow"], state["ema"]["shadow"])

        def evaluate(e, record):
            pre = load_resume_state(path)
            self.assertEqual(pre["progress"]["global_update"], record.global_update)
            self.assertLess(pre["selection"]["last_update"], record.global_update)
            calls = 0
            def eos(module, args, out):
                nonlocal calls
                calls += 1
                return out._replace(eos_logits=torch.full_like(
                    out.eos_logits, -5. if calls == 1 else 5.))
            handle = e.model.prediction_heads.register_forward_hook(eos)
            try:
                writer(e, record)
            finally:
                handle.remove()
            state = capture_resume_state(e, writer)
            after[record.global_update] = state
            self.assertEqual(state["selection"]["last_update"], record.global_update)
            self.assertEqual(state["selection"]["best"]["evaluation_metrics"],
                             read_file(writer.output / "best.pt")["evaluation_metrics"])
            self.assertEqual(ranking_summary_key(state["selection"]["best"]["evaluation_metrics"],
                                                 state["evaluation_protocol"]["config"]["rules"]),
                             ranking_summary_key(writer.best.metrics, writer.best.rules))
            equal_state(self, state["raw"], before[record.global_update]["raw"])
            torch.testing.assert_close(state["model_rng"]["torch_cpu"],
                                       before[record.global_update]["model_rng"]["torch_cpu"],
                                       rtol=0, atol=0)
        engine.run(on_evaluation=evaluate, on_event=event, on_resume=save)
        self.assertEqual(saves, [
            (1, "periodic", 0), (2, "before_evaluation", 0),
            (2, "after_evaluation", 2), (3, "before_evaluation", 2),
            (3, "after_evaluation", 3)])
        self.assertEqual(before[1]["selection"], {"last_update": 0, "best": None})
        self.assertEqual(before[2]["selection"], {"last_update": 0, "best": None})
        self.assertEqual(before[3]["selection"], after[2]["selection"])
        self.assertEqual(after[3]["progress"]["stage_index"], 1)
        self.assertEqual(after[3]["progress"]["stage_update"], 1)
        self.assertEqual(after[3]["progress"]["global_update"], 3)
        self.assertEqual(after[3]["train_draw"]["consumed_batches"], 1)
        self.assertEqual(after[3]["evaluation_protocol"], before[1]["evaluation_protocol"])
        with self.assertRaisesRegex(CheckpointError, "not a deployment"):
            load_checkpoint_model(path, device="cpu")
        with self.assertRaises(CheckpointError):
            load_resume_state(writer.output / "last.pt")
        with self.assertRaisesRegex(CheckpointError, "unsupported resume schema"):
            validate_resume_state(dict(after[3], schema_version=1))
        bad = dict(after[3], progress=dict(after[3]["progress"], global_draws=999))
        with self.assertRaisesRegex(CheckpointError, "global progress"):
            validate_resume_state(bad)

    def test_resume_real_next_update_and_evaluation_commit_prefixes(self):
        from rgformer.resume import load_resume_state
        from rgformer.evaluation import evaluate_training_update

        base = self.cfg
        base["train"].update(save_every_updates=1, eval_every_updates=0)
        base["train"]["ema"].update(enabled=True, update_every=2, warmup_steps=0)
        base["train"]["stages"] = [
            {"name": "first", "updates": 2},
            {"name": "second", "updates": 2, "reset_optimizer": True},
        ]
        base["evaluation"]["use_ema"] = True
        evaluation_calls = []

        def evaluate(engine, record, **kwargs):
            # Exercise actual geometry scoring/publication with bounded real
            # ADD/EOS decoding. No optimizer/EMA/RNG or matching is mocked.
            evaluation_calls.append(record.global_update)
            calls = 0
            def eos(module, args, out):
                nonlocal calls
                calls += 1
                return out._replace(eos_logits=torch.full_like(
                    out.eos_logits, -5. if calls == 1 else 5.))
            handle = engine.model.prediction_heads.register_forward_hook(eos)
            try:
                return evaluate_training_update(engine, record, **kwargs)
            finally:
                handle.remove()

        def new_run(name):
            cfg = deepcopy(base)
            cfg["train"]["output"] = str(self.tmp / name)
            engine = TrainingEngine(cfg)
            return engine, CheckpointWriter(cfg["train"]["output"], engine.run_id)

        def interrupted(event, kind=None):
            def sink(row):
                if row["event"] == event and (kind is None or row.get("checkpoint_type") == kind):
                    raise RuntimeError("simulated interruption after commit")
            return sink

        def reopen(path, sink=None):
            state = load_resume_state(path)
            writer = CheckpointWriter.from_resume(path.parent, state, on_event=sink)
            engine = TrainingEngine.from_resume_state(state)
            return engine, writer

        def run(engine, writer, *, stop=False, events=None):
            if stop:
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    engine.run(on_evaluation=writer, on_resume=writer.save_resume,
                               on_event=events)
            else:
                engine.run(on_evaluation=writer, on_resume=writer.save_resume,
                           on_event=events)

        def compare(left, right):
            if isinstance(left, torch.Tensor):
                self.assertTrue(torch.equal(left, right))
            elif isinstance(left, dict):
                self.assertEqual(left.keys(), right.keys())
                for key in left:
                    compare(left[key], right[key])
            elif isinstance(left, (list, tuple)):
                self.assertEqual(len(left), len(right))
                for x, y in zip(left, right):
                    compare(x, y)
            else:
                self.assertEqual(left, right)

        with patch("rgformer.checkpoint.evaluate_training_update", side_effect=evaluate):
            full, full_writer = new_run("continuous")
            run(full, full_writer)
            expected = load_resume_state(full_writer.output / "resume.pt")
            self.assertEqual(evaluation_calls, [2, 4])
            evaluation_calls.clear()

            engine, writer = new_run("resumed")
            path = writer.output / "resume.pt"
            writer.on_event = interrupted("resume_saved")
            run(engine, writer, stop=True)
            self.assertEqual(load_resume_state(path)["progress"]["global_update"], 1)
            engine, writer = reopen(path, interrupted("checkpoint_saved", "best"))
            first_id = engine.run_id
            updates = []
            run(engine, writer, stop=True, events=updates.append)
            self.assertEqual([e["global_update"] for e in updates if e["event"] == "update"], [2])
            self.assertEqual(evaluation_calls, [2])
            self.assertFalse((path.parent / "last.pt").exists())
            self.assertEqual(load_resume_state(path)["selection"]["last_update"], 0)

            committed_best = (path.parent / "best.pt").read_bytes()
            best_at_two = read_file(path.parent / "best.pt")
            recovery_events = []

            def last_commit(row):
                recovery_events.append(row)
                interrupted("checkpoint_saved", "last")(row)

            engine, writer = reopen(path, last_commit)
            self.assertEqual(writer.best.position["global_update"], 2)
            self.assertEqual(writer.last_update, 0)
            run(engine, writer, stop=True)
            self.assertEqual(evaluation_calls, [2])  # no second scoring at U2
            self.assertEqual((path.parent / "best.pt").read_bytes(), committed_best)
            self.assertEqual([r["event"] for r in recovery_events], ["checkpoint_saved"])
            self.assertTrue(recovery_events[0]["recovered_from_best"])
            recovered_last = read_file(path.parent / "last.pt")
            self.assertEqual(recovered_last["evaluation_metrics"], best_at_two["evaluation_metrics"])
            equal_state(self, recovered_last["ema"], best_at_two["weights"])
            pending = load_resume_state(path)
            equal_state(self, recovered_last["raw"], pending["raw"])
            self.assertEqual(pending["selection"]["last_update"], 0)

            # A valid standalone last at the same U can have the same exact
            # ranking key yet carry different diagnostics. The two commits
            # must come from the identical formal report, not merely tie.
            last_path = path.parent / "last.pt"
            last_bytes = last_path.read_bytes()
            inconsistent = deepcopy(recovered_last)
            inconsistent["evaluation_metrics"]["different_report_diagnostic"] = 1
            save_checkpoint_fixture(last_path, inconsistent)
            try:
                with self.assertRaisesRegex(CheckpointError, "same-update.*summaries differ"):
                    reopen(path)
                self.assertEqual((path.parent / "best.pt").read_bytes(), committed_best)
                self.assertEqual(load_resume_state(path)["selection"]["last_update"], 0)
            finally:
                last_path.write_bytes(last_bytes)

            engine, writer = reopen(path)
            self.assertEqual(engine.run_id, first_id)
            self.assertEqual(writer.last_update, 2)
            self.assertEqual(writer.best.position["global_update"], 2)
            resumed_events = []
            run(engine, writer, events=resumed_events.append)
            self.assertEqual(evaluation_calls, [2, 4])  # committed U2 not repeated
            self.assertEqual([e["global_update"] for e in resumed_events
                              if e["event"] == "update"], [3, 4])
            self.assertEqual([e["optimizer_action"] for e in resumed_events
                              if e["event"] in ("stage_start", "stage_resume")],
                             ["restored", "reset"])
            actual = load_resume_state(path)
            for field in ("raw", "optimizer", "ema", "train_draw", "model_rng",
                          "progress", "selection", "evaluation_protocol"):
                compare(expected[field], actual[field])

    def test_resume_best_only_preserves_previous_last_on_cancel(self):
        from rgformer.resume import load_resume_state
        from rgformer.evaluation import evaluate_training_update

        cfg = self.cfg
        cfg["train"].update(output=str(self.tmp / "run"), save_every_updates=0,
                            eval_every_updates=1)
        cfg["train"]["ema"]["enabled"] = False
        cfg["train"]["stages"] = [{"name": "two", "updates": 2}]
        cfg["evaluation"]["use_ema"] = False
        engine = TrainingEngine(cfg)
        calls, previous = [], []

        def evaluate(e, record, **kwargs):
            calls.append(record.global_update)
            steps = 0
            def eos(module, args, out):
                nonlocal steps
                steps += 1
                add = record.global_update == 2 and steps == 1
                return out._replace(eos_logits=torch.full_like(
                    out.eos_logits, -5. if add else 5.))
            handle = e.model.prediction_heads.register_forward_hook(eos)
            try:
                return evaluate_training_update(e, record, **kwargs)
            finally:
                handle.remove()

        def event(row):
            if row["event"] == "checkpoint_saved":
                if row["checkpoint_type"] == "last":
                    previous.append((writer.output / "last.pt").read_bytes())
                elif row["checkpoint_type"] == "best":
                    raise RuntimeError("stop after raw best commit")

        writer = CheckpointWriter(cfg["train"]["output"], engine.run_id, on_event=event)
        path = writer.output / "resume.pt"
        with patch("rgformer.checkpoint.evaluate_training_update", side_effect=evaluate):
            with self.assertRaisesRegex(RuntimeError, "stop after raw best commit"):
                engine.run(on_evaluation=writer, on_resume=writer.save_resume,
                           on_event=lambda row: None)
        self.assertEqual(calls, [1, 2])
        self.assertEqual(len(previous), 1)
        best_bytes = (path.parent / "best.pt").read_bytes()
        resume_bytes = path.read_bytes()
        state = load_resume_state(path)
        self.assertEqual(state["progress"]["global_update"], 2)
        self.assertEqual(state["selection"], {"last_update": 1, "best": None})

        # A newly committed best cannot justify an earlier eligible last
        # when the resume explicitly records that no incumbent existed.
        last_path = path.parent / "last.pt"
        incompatible = read_file(last_path)
        incompatible["evaluation_metrics"] = read_file(path.parent / "best.pt")["evaluation_metrics"]
        save_checkpoint_fixture(last_path, incompatible)
        try:
            with self.assertRaisesRegex(CheckpointError, "eligible result not represented by best"):
                CheckpointWriter.from_resume(path.parent, state)
            self.assertEqual(path.read_bytes(), resume_bytes)
            self.assertEqual((path.parent / "best.pt").read_bytes(), best_bytes)
        finally:
            last_path.write_bytes(previous[0])

        def reopen(cancelled=None):
            saved = load_resume_state(path)
            return (TrainingEngine.from_resume_state(saved),
                    CheckpointWriter.from_resume(path.parent, saved, cancelled=cancelled))

        # A cancellation while completing the old commit prefix must preserve
        # all three previously committed files, not perform new evaluation.
        with patch("rgformer.checkpoint.evaluate_training_update",
                   side_effect=AssertionError("committed best must not be re-evaluated")):
            e, w = reopen(cancelled=lambda: True)
            with self.assertRaises(KeyboardInterrupt):
                e.run(on_evaluation=w, on_event=lambda row: None)
            self.assertEqual(e.status, "cancelled")
            self.assertEqual(path.read_bytes(), resume_bytes)
            self.assertEqual((path.parent / "last.pt").read_bytes(), previous[0])
            self.assertEqual((path.parent / "best.pt").read_bytes(), best_bytes)

            e, w = reopen()
            e.run(on_evaluation=w, on_event=lambda row: None)
        self.assertEqual(e.status, "completed")
        self.assertEqual(e.progress.global_update, 2)
        last = read_file(path.parent / "last.pt")
        best = read_file(path.parent / "best.pt")
        self.assertEqual(last["evaluation_metrics"], best["evaluation_metrics"])
        self.assertEqual(last["weights_kind"], "raw")
        self.assertIsNone(last["ema"])
        equal_state(self, last["raw"], best["weights"])
        self.assertEqual((path.parent / "best.pt").read_bytes(), best_bytes)
        final = load_resume_state(path)
        self.assertEqual(final["selection"]["last_update"], 2)
        self.assertEqual(final["selection"]["best"]["evaluation_metrics"],
                         best["evaluation_metrics"])

    def test_resume_replace_failure_keeps_prior_periodic_state(self):
        from rgformer.resume import load_resume_state

        cfg = self.cfg
        cfg["train"].update(output=str(self.tmp / "run"), save_every_updates=1,
                            eval_every_updates=0)
        cfg["train"]["stages"] = [{"name": "three", "updates": 3}]
        engine = TrainingEngine(cfg)
        events = []
        writer = CheckpointWriter(cfg["train"]["output"], engine.run_id,
                                  on_event=events.append)
        path = writer.output / "resume.pt"
        first = []

        def save(e, record, *, reason):
            writer.save_resume(e, record, reason=reason)
            first.append(path.read_bytes())

        # First publication uses no-clobber rename/link. The second
        # uses replace, after the new temporary has been synced and closed.
        with patch("rgformer._publication.os.replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                engine.run(on_evaluation=lambda *a: self.fail("evaluation must not run"),
                           on_event=lambda row: None, on_resume=save)
        self.assertEqual(engine.status, "failed")
        self.assertEqual(engine.progress.global_update, 2)
        self.assertEqual(writer.last_resume_update, 1)
        self.assertEqual(path.read_bytes(), first[0])
        self.assertEqual(load_resume_state(path)["progress"]["global_update"], 1)
        self.assertEqual([e["global_update"] for e in events], [1])
        self.assertFalse(list(writer.output.glob(".resume.pt.*.tmp")))
        self.assertFalse((writer.output / "last.pt").exists())

    def test_schema_load_and_strict_rejections(self):
        last = make_last(self.cfg)
        path = self.tmp / "best-looking-name.pt"  # Actual serialized type is last.
        save_checkpoint_fixture(path, last)
        with patch.object(RGFormer, "initialize_for_training",
                          side_effect=AssertionError("h0 initialization during loading")):
            loaded = load_checkpoint_model(path, device="cpu")
        self.assertEqual(loaded.metadata["checkpoint_type"], "last")
        self.assertEqual(loaded.weights_kind, "raw")
        self.assertEqual(loaded.inference_config, last["inference_config"])
        self.assertEqual(loaded.evaluation_config, last["evaluation_config"])
        equal_state(self, loaded.model.state_dict(), last["raw"])
        with self.assertRaises(CheckpointError):
            load_checkpoint_model(path, weights="ema", device="cpu")
        key = next(iter(last["raw"]))
        for case in ("schema", "architecture", "type", "optimizer", "missing_config", "db_path", "old_geometry",
                     "missing_weight", "extra_weight", "shape", "dtype", "kind",
                     "source", "metrics"):
            with self.subTest(case=case):
                bad = deepcopy(last)
                if case == "schema": bad["schema_version"] = 4
                elif case == "architecture": bad["architecture_version"] = 8
                elif case == "type": bad["checkpoint_type"] = "best"
                elif case == "optimizer": bad["optimizer"] = {}
                elif case == "missing_config": del bad["inference_config"]["compute"]["stem_point_chunk"]
                elif case == "db_path": bad["inference_config"]["data"] = {"database": "old.db"}
                elif case == "old_geometry": bad["inference_config"]["geometry"] = {"size_floor_normalized": 1e-6}
                elif case == "missing_weight": del bad["raw"][key]
                elif case == "extra_weight": bad["raw"]["unexpected"] = torch.zeros(1)
                elif case == "shape": bad["raw"][key] = torch.zeros(1)
                elif case == "dtype": bad["raw"][key] = bad["raw"][key].double()
                elif case == "kind": bad["weights_kind"] = "ema"
                elif case == "source": bad["evaluation_source"]["sample_indices"] = [999]
                elif case == "metrics": bad["evaluation_metrics"]["mean_f"] = float("nan")
                # Bypass the writer to exercise actual file-load rejection.
                torch.save(bad, path)
                with self.assertRaises((CheckpointError, ConfigError)):
                    load_checkpoint_model(path, device="cpu")

    def test_last_validates_both_states_before_selecting_weights(self):
        payload = make_last(self.cfg, ema=True)
        key = next(iter(payload["raw"]))
        path = self.tmp / "two-states.pt"
        # Real state snapshots remain independent, and the recorded
        # evaluation kind never overrides the default raw selection.
        payload["ema"][key] = payload["ema"][key] + 0.125
        save_checkpoint_fixture(path, payload)
        raw = load_checkpoint_model(path, device="cpu")
        ema = load_checkpoint_model(path, weights="ema", device="cpu")
        self.assertEqual(raw.weights_kind, "raw")
        self.assertEqual(ema.weights_kind, "ema")
        equal_state(self, raw.model.state_dict(), payload["raw"])
        equal_state(self, ema.model.state_dict(), payload["ema"])

        # Incompatible unselected state is still an invalid schema-5 last.
        for field, selection in (("raw", "ema"), ("ema", "raw")):
            for case in ("missing", "extra", "shape", "dtype", "non_tensor"):
                with self.subTest(field=field, case=case):
                    bad = dict(payload, **{field: dict(payload[field])})
                    state = bad[field]
                    if case == "missing":
                        del state[key]
                    elif case == "extra":
                        state["unexpected"] = torch.zeros(1)
                    elif case == "shape":
                        state[key] = torch.zeros(1)
                    elif case == "dtype":
                        state[key] = state[key].double()
                    else:
                        state[key] = [0.0]
                    torch.save(bad, path)
                    with self.assertRaises(CheckpointError):
                        load_checkpoint_model(path, weights=selection, device="cpu")

    def test_schema_metadata_and_strict_model_dtype(self):
        cfg = deepcopy(self.cfg)
        cfg["evaluation"]["volume_iou"] = True
        payload = make_last(cfg)
        path = self.tmp / "metadata.pt"
        # Schema 2 allows additional plain summary values, not tensors or
        # nonfinite leaves. Existing ordered state mappings also load.
        payload["raw"] = OrderedDict(payload["raw"].items())
        payload["evaluation_metrics"]["extra_summary"] = {"values": [0, None, 1.5]}
        save_checkpoint_fixture(path, payload)
        loaded = load_checkpoint_model(path, device="cpu")
        equal_state(self, loaded.model.state_dict(), payload["raw"])
        self.assertEqual(loaded.metadata["evaluation_metrics"]["extra_summary"],
                         {"values": [0, None, 1.5]})
        for bad_value in (torch.tensor(1), {"values": [float("inf")]}, {1: "bad"}):
            bad = dict(payload, evaluation_metrics=dict(
                payload["evaluation_metrics"], extra_summary=bad_value))
            with self.subTest(value=bad_value), self.assertRaises(CheckpointError):
                validate_checkpoint(bad)

        from rgformer.metrics import (SURFACE_PROTOCOL, MATERIAL_PROTOCOL,
                                      surface_tolerance_ratios)
        summary = payload["evaluation_metrics"]
        self.assertEqual(summary["material_protocol"], MATERIAL_PROTOCOL)
        self.assertEqual(loaded.metadata["evaluation_metrics"]["material_protocol"],
                         MATERIAL_PROTOCOL)
        # A pre-freeze file with the current ranking math is still deployable,
        # but does not acquire the new frozen-run identity.
        before_freeze = dict(payload["evaluation_config"])
        before_freeze.pop("fixed_protocol")
        save_checkpoint_fixture(path, dict(payload, evaluation_config=before_freeze))
        self.assertNotIn("fixed_protocol", load_checkpoint_model(
            path, device="cpu").evaluation_config)
        historical = dict(summary)
        historical.pop("material_protocol")
        historical.pop("ranking_protocol")
        historical.pop("ranking_components")
        historical_config = dict(payload["evaluation_config"])
        historical_config.pop("ranking_protocol")
        historical_config.pop("fixed_protocol")
        save_checkpoint_fixture(path, dict(payload, evaluation_config=historical_config,
                                          evaluation_metrics=historical))
        old = load_checkpoint_model(path, device="cpu")
        self.assertNotIn("material_protocol", old.metadata["evaluation_metrics"])
        with self.assertRaises(CheckpointError):
            validate_checkpoint(dict(payload, evaluation_metrics=dict(
                summary, material_protocol="unknown-material")))
        ratios = surface_tolerance_ratios(payload["evaluation_config"]["rules"])
        bands = [dict(ratio=r, **{k: summary[k] for k in ("mean_c", "mean_q", "mean_f")})
                 for r in ratios]
        for protocol in ("midplane-d4-unique-v1", SURFACE_PROTOCOL):
            tagged = dict(payload, evaluation_config=historical_config, evaluation_metrics=dict(
                historical, surface_protocol=protocol, surface_by_tolerance=bands))
            save_checkpoint_fixture(path, tagged)
            restored = load_checkpoint_model(path, device="cpu")
            self.assertEqual(restored.metadata["evaluation_metrics"]["surface_protocol"],
                             protocol)
            self.assertEqual(restored.metadata["evaluation_metrics"]["surface_by_tolerance"],
                             bands)
        with self.assertRaises(CheckpointError):
            validate_checkpoint(dict(payload, evaluation_metrics=dict(
                summary, surface_protocol="unknown-surface", surface_by_tolerance=bands)))

        for invalid in (
                dict(summary, ranking_protocol="legacy"),
                dict(summary, ranking_components=dict(summary["ranking_components"],
                                                      local_denominator=0)),
                dict(summary, ranking_components=dict(summary["ranking_components"],
                                                      surface_sum=1))):
            with self.assertRaises(CheckpointError):
                validate_checkpoint(dict(payload, evaluation_metrics=invalid))
        with self.assertRaises(CheckpointError):
            validate_checkpoint(dict(payload, evaluation_config=historical_config))

        # An integer tensor passes the generic nonfloating state contract,
        # but must not be silently cast into an expected float32 parameter.
        key = next(iter(payload["raw"]))
        bad = dict(payload, raw=dict(payload["raw"]))
        bad["raw"][key] = bad["raw"][key].to(torch.int32)
        validate_checkpoint(bad)
        torch.save(bad, path)
        with self.assertRaisesRegex(CheckpointError, "incompatible shape or dtype"):
            load_checkpoint_model(path, device="cpu")

    def test_historical_deployment_and_incompatible_current_scoring_rule(self):
        payload = make_last(self.cfg, ema=True)
        # A pre-freeze, pre-ranking file can legitimately have the old
        # comparison precision. Preserve all saved fields, no default merge.
        cfg = payload["evaluation_config"]
        cfg.pop("fixed_protocol")
        cfg.pop("ranking_protocol")
        cfg["rules"]["ranking_decimals"] = 16
        metrics = payload["evaluation_metrics"]
        metrics.pop("ranking_protocol")
        metrics.pop("ranking_components")
        path = self.tmp / "historical.pt"
        save_checkpoint_fixture(path, payload)
        original = path.read_bytes()
        loaded = load_checkpoint_model(path, weights="ema", device="cpu")
        equal_state(self, loaded.model.state_dict(), payload["ema"])
        self.assertEqual(loaded.evaluation_config, cfg)
        self.assertIsNone(loaded.provenance()["checkpoint_ranking_protocol"])
        self.assertIsNone(loaded.provenance()["checkpoint_evaluation_protocol"])
        self.assertEqual(loaded.provenance()["weights_kind"], "ema")
        # The independent entry must stop before any generation or geometry
        # work, and keep the original evidence separate from aborted results.
        out = self.tmp / "historical-score"
        with patch("rgformer.evaluation._fixed_evaluation",
                   side_effect=AssertionError("incompatible rule reached scoring")):
            with self.assertRaisesRegex(EvaluationAborted, "ranking_decimals=16"):
                run_checkpoint_evaluation(config=ROOT / "configs/smoke.yaml",
                                          checkpoint=path, output=out,
                                          weights="ema", device="cpu")
        report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "aborted")
        self.assertEqual(report["recorded_sample_count"], 0)
        self.assertIsNone(report["metrics"])
        self.assertEqual(report["checkpoint_evaluation_metrics"], metrics)
        self.assertEqual(report["checkpoint_evaluation_source"], payload["evaluation_source"])
        self.assertEqual(report["evaluation_rules"]["ranking_decimals"], 16)
        self.assertFalse(report["formal_best_eligible"])
        self.assertEqual(path.read_bytes(), original)

    def test_checkpoint_construction_is_cpu_and_rng_isolated(self):
        path = self.tmp / "rng.pt"
        payload = make_last(self.cfg)
        save_checkpoint_fixture(path, payload)
        before = torch.get_rng_state().clone()
        # A caller's non-CPU default must not affect CPU construction.
        with torch.device("meta"):
            loaded = load_checkpoint_model(path, device="cpu")
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        equal_state(self, loaded.model.state_dict(), payload["raw"])
        self.assertTrue(all(p.device.type == "cpu" for p in loaded.model.parameters()))
        broken = deepcopy(payload)
        key = next(iter(broken["raw"]))
        broken["raw"][key] = torch.zeros(1)
        torch.save(broken, path)
        with self.assertRaises(CheckpointError):
            load_checkpoint_model(path, device="cpu")
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_atomic_write_failure_preserves_previous_file(self):
        payload = make_last(self.cfg)
        path = self.tmp / "last.pt"
        save_checkpoint_fixture(path, payload)
        before = path.read_bytes()
        def interrupted(document, stream):
            stream.write(b"partial")
            raise OSError("disk write failed")
        for target, failure in (("rgformer.checkpoint.torch.save", interrupted),
                                ("rgformer._publication.os.fsync", OSError("fsync failed")),
                                ("rgformer._publication.os.replace", OSError("replace failed"))):
            with self.subTest(target=target):
                with patch(target, side_effect=failure):
                    with self.assertRaises(OSError):
                        save_checkpoint_fixture(path, payload)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(list(self.tmp.iterdir()), [path])
        with self.assertRaises(FileExistsError):
            CheckpointWriter(self.tmp, payload["run_id"])
        self.assertFalse((self.tmp / "best.pt").exists())

    def test_first_checkpoint_publication_preserves_late_competitor(self):
        payload = make_last(self.cfg)
        foreign = dict(payload, run_id="other-run")
        foreign_path = self.tmp / "foreign.pt"
        save_checkpoint_fixture(foreign_path, foreign)
        foreign_bytes = foreign_path.read_bytes()
        events = []
        writer = CheckpointWriter(self.tmp / "race", payload["run_id"],
                                  on_event=events.append)
        path = writer.output / "last.pt"
        original_fsync = os.fsync

        def competing_create(fd):
            original_fsync(fd)
            # This happens after the writer's precheck, during serialization
            # of its own valid checkpoint. The competing file is valid too.
            with path.open("xb") as stream:
                stream.write(foreign_bytes)

        with patch("rgformer._publication.os.fsync", side_effect=competing_create):
            with self.assertRaises(FileExistsError):
                writer._save("last", payload)
        self.assertEqual(path.read_bytes(), foreign_bytes)
        self.assertEqual(read_file(path)["run_id"], "other-run")
        self.assertEqual({p.name for p in writer.output.iterdir()},
                         {path.name, ".rgformer-training-owner.json"})
        self.assertEqual(writer._owned, set())
        self.assertEqual(events, [])
        # A failed first save cannot silently grant replacement rights.
        with self.assertRaises(FileExistsError):
            writer._save("last", payload)
        self.assertEqual(path.read_bytes(), foreign_bytes)
        self.assertEqual(events, [])

        # A different empty run can publish and subsequently replace its
        # own checkpoint using the original atomic-replace behavior.
        own_events = []
        own = CheckpointWriter(self.tmp / "own", payload["run_id"],
                               on_event=own_events.append)
        own_path = own.output / "last.pt"
        own._save("last", payload)
        before = own_path.read_bytes()
        next_payload = dict(payload, global_update=2, stage_update=2)
        with patch("rgformer._publication.os.replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                own._save("last", next_payload)
        self.assertEqual(own_path.read_bytes(), before)
        self.assertEqual({p.name for p in own.output.iterdir()},
                         {own_path.name, ".rgformer-training-owner.json"})
        self.assertEqual(len(own_events), 1)
        own._save("last", next_payload)
        loaded = read_file(own_path)
        self.assertEqual(loaded["global_update"], 2)
        equal_state(self, loaded["raw"], payload["raw"])
        self.assertEqual([event["global_update"] for event in own_events], [1, 2])
        self.assertEqual({p.name for p in own.output.iterdir()},
                         {own_path.name, ".rgformer-training-owner.json"})

    def test_training_owner_claim_is_exclusive_and_permanent(self):
        output = self.tmp / "shared"
        output.mkdir()
        marker = output / ".rgformer-training-owner.json"
        first = None
        real_open = Path.open

        def competing_open(path, *args, **kwargs):
            nonlocal first
            if path == marker and args == ("x",) and first is None:
                with patch.object(Path, "open", real_open):
                    first = CheckpointWriter(output, "first-run")
            return real_open(path, *args, **kwargs)

        with patch.object(Path, "open", competing_open):
            with self.assertRaises(FileExistsError):
                CheckpointWriter(output, "second-run")
        self.assertIsNotNone(first)
        owner_bytes = marker.read_bytes()
        self.assertEqual(json.loads(owner_bytes), {"run_id": "first-run"})
        # Even before any evaluation/weight/log exists, this run is unique.
        for run_id in ("first-run", "second-run"):
            with self.assertRaises(FileExistsError):
                CheckpointWriter(output, run_id)
        self.assertEqual(marker.read_bytes(), owner_bytes)
        self.assertEqual(list(output.iterdir()), [marker])

    def test_surface_only_auxiliary_report_cannot_publish_best(self):
        cfg = self.cfg
        cfg["evaluation"]["volume_iou"] = False
        engine = TrainingEngine(cfg)
        events = []
        writer = CheckpointWriter(self.tmp / "surface-only", engine.run_id,
                                  on_event=events.append)

        def callback(e, record):
            calls = 0

            def eos(module, args, output):
                nonlocal calls
                calls += 1
                return output._replace(eos_logits=torch.full_like(
                    output.eos_logits, -5. if calls == 1 else 5.))

            handle = e.model.prediction_heads.register_forward_hook(eos)
            try:
                writer(e, record)
            finally:
                handle.remove()

        engine.run(on_evaluation=callback)
        last = read_file(writer.output / "last.pt")
        self.assertEqual(last["evaluation_metrics"]["nonempty_completion_rate"], 1.)
        self.assertIs(last["evaluation_config"]["rules"]["volume_iou"], False)
        self.assertNotIn("mean_volume_iou", last["evaluation_metrics"])
        self.assertNotIn("material_protocol", last["evaluation_metrics"])
        self.assertFalse((writer.output / "best.pt").exists())
        self.assertIsNone(writer.best)
        report = next(ev for ev in events if ev["event"] == "evaluation")
        self.assertFalse(report["improved"])
        self.assertEqual([ev["checkpoint_type"] for ev in events
                          if ev["event"] == "checkpoint_saved"], ["last"])

    def test_real_update_publication_and_detached_model_roundtrip(self):
        cfg = self.cfg
        cfg["train"]["stages"] = [{"name": "two", "updates": 2,
                                    "train": {"eval_every_updates": 1},
                                    "compute": {"stem_point_chunk": 32}}]
        cfg["train"]["ema"].update(enabled=True, decay=.7, warmup_steps=0, update_every=1)
        engine = TrainingEngine(cfg)
        events = []
        writer = CheckpointWriter(self.tmp / "run", engine.run_id, on_event=events.append)
        competing_engine = TrainingEngine(deepcopy(cfg))
        with self.assertRaises(FileExistsError):
            CheckpointWriter(writer.output, competing_engine.run_id)
        self.assertEqual(competing_engine.status, "created")
        states = {}
        def callback(e, record):
            states[record.global_update] = (
                {k: v.detach().cpu().clone() for k,v in e.model.state_dict().items()},
                e.ema.snapshot())
            calls = 0
            def eos_only(module, args, output):
                nonlocal calls
                calls += 1
                # First update: actual geometry ADD then EOS. Second: empty
                # EOS -> no improvement, last still must advance.
                value = -5. if record.global_update == 1 and calls == 1 else 5.
                return output._replace(eos_logits=torch.full_like(output.eos_logits, value))
            handle = e.model.prediction_heads.register_forward_hook(eos_only)
            try:
                writer(e, record)
            finally:
                handle.remove()
            equal_state(self, e.model.state_dict(), states[record.global_update][0])
        engine.run(on_evaluation=callback)
        best_path, last_path = writer.output / "best.pt", writer.output / "last.pt"
        best, last = read_file(best_path), read_file(last_path)
        owner = json.loads((writer.output / ".rgformer-training-owner.json").read_bytes())
        self.assertEqual(owner["run_id"], engine.run_id)
        self.assertEqual(best["run_id"], owner["run_id"])
        self.assertEqual(last["run_id"], owner["run_id"])
        self.assertEqual(best["global_update"], 1)
        self.assertEqual(last["global_update"], 2)
        self.assertEqual(best["weights_kind"], "ema")
        self.assertEqual(last["weights_kind"], "ema")
        self.assertNotIn("raw", best)
        self.assertNotIn("ema", best)
        self.assertNotIn("weights", last)
        equal_state(self, best["weights"], states[1][1])
        equal_state(self, last["raw"], states[2][0])
        equal_state(self, last["ema"], states[2][1])
        self.assertEqual(last["inference_config"]["compute"]["stem_point_chunk"], cfg["compute"]["stem_point_chunk"])
        self.assertEqual([ev["checkpoint_type"] for ev in events if ev["event"]=="checkpoint_saved"],
                         ["best", "last", "last"])
        self.assertEqual(last["evaluation_metrics"]["nonempty_completion_rate"], 0.)
        self.assertGreater(best["evaluation_metrics"]["nonempty_completion_rate"], 0.)
        from rgformer.metrics import (MATERIAL_PROTOCOL, PLATE_MATCH_PROTOCOL, DUPLICATE_PROTOCOL,
                                      REFERENCE_COVERAGE_PROTOCOL)
        for snapshot in (best, last):
            match = snapshot["evaluation_metrics"]
            self.assertEqual(match["plate_match_protocol"], PLATE_MATCH_PROTOCOL)
            self.assertEqual(match["plate_match"]["valid_object_count"],
                             match["sample_count"])
            self.assertEqual(match["duplicate_protocol"], DUPLICATE_PROTOCOL)
            self.assertEqual(match["valid_duplicate_object_count"], match["sample_count"])
            self.assertGreaterEqual(match["total_duplicate_extra_count"], 0)
            self.assertEqual(match["reference_coverage_protocol"], REFERENCE_COVERAGE_PROTOCOL)
            self.assertEqual(match["valid_reference_coverage_object_count"], match["sample_count"])
            self.assertTrue(0. <= match["mean_reference_equal_coverage"] <= 1.)
            self.assertEqual(match["reference_size_groups"]["small"]["valid_object_count"],
                             match["sample_count"])
        self.assertEqual(last["evaluation_metrics"]["mean_reference_equal_coverage"], 0.)
        self.assertEqual(last["evaluation_metrics"]["plate_match"]["paired_object_count"], 0)
        self.assertIsNone(last["evaluation_metrics"]["plate_match"]["mean_thickness_error"])
        self.assertIs(best["evaluation_config"]["rules"]["volume_iou"], True)
        self.assertEqual(best["evaluation_metrics"]["material_protocol"], MATERIAL_PROTOCOL)
        self.assertTrue(0. <= best["evaluation_metrics"]["mean_volume_iou"] <= 1.)
        self.assertEqual(last["evaluation_metrics"]["mean_volume_iou"], 0.)
        relocated = self.tmp / "relocated"
        relocated.mkdir()
        renamed_last = relocated / "renamed.pt"
        renamed_best = relocated / "last.pt"  # File name must not control type.
        shutil.move(last_path, renamed_last)
        shutil.move(best_path, renamed_best)
        shutil.rmtree(writer.output)
        raw = load_checkpoint_model(renamed_last, device="cpu")
        ema = load_checkpoint_model(renamed_last, weights="ema", device="cpu")
        deploy = load_checkpoint_model(renamed_best, device="cpu")
        self.assertEqual(raw.weights_kind, "raw")
        self.assertEqual(deploy.weights_kind, "ema")
        equal_state(self, raw.model.state_dict(), states[2][0])
        equal_state(self, ema.model.state_dict(), states[2][1])
        equal_state(self, deploy.model.state_dict(), states[1][1])
        for choice in ("raw", "ema"):
            with self.assertRaises(CheckpointError):
                load_checkpoint_model(renamed_best, weights=choice, device="cpu")
        # Deploy both real, relocated training checkpoints using a separate
        # TXT and the production adapter, not just the lower-level generator.
        # Only the EOS action is controlled: encoding, predicted geometry,
        # ADD history, and all file publication remain real.
        scan = relocated / "新扫描.txt"
        shutil.copyfile(ROOT / "examples/database/scans/sample_001.txt", scan)
        from rgformer.inference import run_inference
        from rgformer.data import read_geometry_json
        original_decode = RGFormer.decode_step
        for path, choice, kind, update in (
                (renamed_last, None, "raw", 2),
                (renamed_last, "ema", "ema", 2),
                (renamed_best, None, "ema", 1)):
            with self.subTest(checkpoint=path.name, weights=choice):
                calls = 0

                def decode(model, *args, **kwargs):
                    nonlocal calls
                    prediction, state = original_decode(model, *args, **kwargs)
                    calls += 1
                    return prediction._replace(eos_logits=torch.full_like(
                        prediction.eos_logits, -5. if calls == 1 else 5.)), state

                output = relocated / f"deploy-{path.stem}-{kind}"
                with (
                    patch("rgformer.data.SnapshotIndex.__init__",
                          side_effect=AssertionError("opened DB")),
                    patch("rgformer.config.read_yaml",
                          side_effect=AssertionError("opened YAML")),
                    patch.object(RGFormer, "initialize_for_training",
                                 side_effect=AssertionError("used h0")),
                    patch.object(RGFormer, "decode_step", decode),
                ):
                    result = run_inference(checkpoint=path, input_path=scan,
                                           output=output, weights=choice,
                                           device="cpu", timeout_seconds=30.)
                self.assertEqual((calls, result.termination, result.plate_count),
                                 (2, "eos", 1))
                record = json.loads((output / "run.json").read_text(encoding="utf-8"))
                prediction = read_geometry_json(output / "patches.json", reference=False)
                self.assertEqual(record["weights_kind"], kind)
                self.assertEqual(record["checkpoint_weights_kind"], "ema")
                self.assertEqual(record["checkpoint_schema_version"], 5)
                self.assertEqual(record["checkpoint_architecture_version"], 9)
                self.assertEqual(record["checkpoint_ranking_protocol"],
                                 best["evaluation_config"]["ranking_protocol"])
                self.assertEqual(record["checkpoint_evaluation_database_id"],
                                 best["evaluation_source"]["database_id"])
                self.assertEqual(record["global_update"], update)
                self.assertEqual(record["termination"], "eos")
                self.assertEqual(prediction.document["termination"], "eos")
                self.assertEqual(len(prediction.document["patches"]), 1)
                for name, tensor in result.plates[0].as_dict().items():
                    torch.testing.assert_close(torch.from_numpy(prediction.parameters[name]),
                                               tensor.double(), rtol=0, atol=0)
                self.assertTrue((output / "model.ply").is_file())

    def test_independent_checkpoint_and_json_share_output_reservation(self):
        from rgformer import evaluation, metrics
        path = self.tmp / "model.pt"
        payload = make_last(self.cfg)
        save_checkpoint_fixture(path, payload)
        cfg = ROOT / "configs/smoke.yaml"
        pred = ROOT / "examples/geometry/predictions/identical.json"
        ref = ROOT / "examples/database/references/sample_001.json"
        out = self.tmp / "json-wins"
        real_write = metrics.write_plate_ply

        def write_with_checkpoint_competitor(path_, params, **kwargs):
            with self.assertRaises(FileExistsError):
                run_checkpoint_evaluation(config=cfg, checkpoint=path, output=out, device="cpu")
            self.assertFalse((out / "metrics.json").exists())
            real_write(path_, params, **kwargs)

        with patch.object(metrics, "write_plate_ply", side_effect=write_with_checkpoint_competitor):
            metrics.run_json_evaluation(config=cfg, prediction=pred, reference=ref,
                                        output=out, export_reference=True)
        self.assertEqual(json.loads((out / "metrics.json").read_text())["reference"],
                         str(ref.resolve()))
        self.assertTrue((out / "reference.ply").is_file())
        self.assertFalse((out / ".rgformer-evaluation.lock").exists())

        out = self.tmp / "checkpoint-wins"
        real_evaluate = evaluation.evaluate_fixed

        def evaluate_with_json_competitor(*args, **kwargs):
            with self.assertRaises(FileExistsError):
                metrics.run_json_evaluation(config=cfg, prediction=pred, reference=ref,
                                            output=out, export_reference=True)
            self.assertFalse((out / "reference.ply").exists())
            return real_evaluate(*args, **kwargs)

        with patch.object(evaluation, "evaluate_fixed", side_effect=evaluate_with_json_competitor):
            run_checkpoint_evaluation(config=cfg, checkpoint=path, output=out, device="cpu")
        result = json.loads((out / "metrics.json").read_text())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["evaluation_source"], payload["evaluation_source"])
        self.assertEqual(result["protocol_relation"], "same_saved_protocol")
        self.assertEqual(result["protocol_differences"], [])
        self.assertEqual(result["checkpoint_evaluation_source"], payload["evaluation_source"])
        self.assertEqual(result["checkpoint_evaluation_metrics"], payload["evaluation_metrics"])
        self.assertEqual(result["checkpoint_weights_kind"], payload["weights_kind"])
        self.assertFalse(result["formal_best_eligible"])
        self.assertEqual({p.name for p in out.iterdir()}, {"metrics.json"})

        # A prior JSON export may have published its reference but failed
        # before its metrics. Never pair that orphan with checkpoint metrics.
        out = self.tmp / "reference-only"
        out.mkdir()
        orphan = out / "reference.ply"
        orphan.write_bytes(b"previous reference")
        with self.assertRaises(FileExistsError):
            run_checkpoint_evaluation(config=self.tmp / "missing.yaml",
                                      checkpoint=path, output=out, device="cpu")
        self.assertEqual(orphan.read_bytes(), b"previous reference")
        self.assertEqual({p.name for p in out.iterdir()}, {"reference.ply"})

    def test_independent_evaluation_uses_saved_rules_and_database_identity(self):
        path = self.tmp / "renamed.pt"
        self.cfg["evaluation"]["use_ema"] = True
        payload = make_last(self.cfg, ema=True)
        payload["evaluation_source"]["source_kind"] = "independent_validation"
        save_checkpoint_fixture(path, payload)
        db = self.tmp / "db"
        shutil.copytree(ROOT / "examples/database", db)
        external = self.tmp / "external.yaml"
        # Even invalid unrelated model/evaluation values do not override the
        # model file's saved configuration in independent checkpoint scoring.
        external.write_text("data:\n  database: db/index.sqlite3\n"
                            "model: not-used\nevaluation: not-used\n", encoding="utf-8")
        out = self.tmp / "evaluation"
        run_checkpoint_evaluation(config=external, checkpoint=path, output=out,
                                  eos_threshold=.6, device="cpu")
        report = json.loads((out/"metrics.json").read_text())
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["evaluation_source"], payload["evaluation_source"])
        self.assertEqual(report["evaluation_rules"], payload["evaluation_config"]["rules"])
        self.assertEqual(report["eos_threshold"], .6)
        self.assertEqual(report["evaluation_purpose"], "independent")
        self.assertFalse(report["formal_best_eligible"])
        self.assertEqual(report["protocol_relation"], "different_protocol")
        self.assertEqual(report["protocol_differences"], ["weights_kind", "eos_threshold"])
        self.assertEqual(report["weights_kind"], "raw")
        self.assertEqual(report["checkpoint_weights_kind"], "ema")
        self.assertEqual(report["checkpoint_evaluation_source"], payload["evaluation_source"])
        self.assertEqual(report["checkpoint_evaluation_metrics"], payload["evaluation_metrics"])
        self.assertEqual(report["metrics"]["sample_count"], 1)
        self.assertEqual(report["recorded_sample_count"], 1)
        self.assertEqual(report["samples"][0]["termination"], "eos")
        self.assertEqual(report["metrics"]["nonempty_completion_rate"], 0.)
        with self.assertRaises(FileExistsError):
            run_checkpoint_evaluation(config=external, checkpoint=path, output=out, device="cpu")
        # Same database ID but changed fixed identity: reject before generation.
        i = payload["evaluation_source"]["sample_indices"][0]
        with closing(sqlite3.connect(db/"index.sqlite3")) as conn, conn:
            conn.execute("UPDATE samples SET sample_id=? WHERE sample_index=?", ("changed-id",i))
        from rgformer.data import DataError
        with self.assertRaises(DataError):
            run_checkpoint_evaluation(config=external, checkpoint=path,
                                      output=self.tmp/"wrong-id", device="cpu")
        # A different database ID gets its own deterministic fixed source.
        with closing(sqlite3.connect(db/"index.sqlite3")) as conn, conn:
            conn.execute("UPDATE metadata SET database_id='new-database'")
        # Explicit SQLite path needs no configuration or original training directory.
        import evaluate
        out2 = self.tmp/"新库 评价"
        relocated = self.tmp / "独立 数据库"
        db.rename(relocated)
        self.assertEqual(evaluate.main([
            "--database", str(relocated / "index.sqlite3"),
            "--checkpoint", str(path), "--output", str(out2), "--device", "cpu"]), 0)
        report2 = json.loads((out2/"metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report2["evaluation_mode"], "checkpoint")
        self.assertEqual(report2["database"], str((relocated / "index.sqlite3").resolve()))
        self.assertEqual(report2["geometry_protocols"]["surface_protocol"],
                         report2["metrics"]["surface_protocol"])
        self.assertEqual(report2["status"], "completed")
        self.assertEqual(report2["evaluation_source"]["database_id"], "new-database")
        self.assertEqual(report2["evaluation_source"]["source_kind"], "external")
        self.assertEqual(report2["evaluation_source"]["sample_ids"], ["changed-id"])
        self.assertEqual(report2["protocol_differences"], ["evaluation_source", "weights_kind"])
        self.assertEqual(report2["checkpoint_evaluation_source"], payload["evaluation_source"])

    def test_direct_database_cli_same_protocol_and_cancelled_prefix(self):
        import evaluate
        from rgformer import evaluation
        from contextlib import redirect_stderr
        import io
        import signal
        import sys

        path = self.tmp / "部署 权重.pt"
        payload = make_last(self.cfg)
        save_checkpoint_fixture(path, payload)
        original = path.read_bytes()
        database = self.cfg["data"]["database"]
        out = self.tmp / "正常 评价"
        argv = ["--checkpoint", str(path), "--database", str(database),
                "--output", str(out), "--device", "cpu"]
        self.assertEqual(evaluate.main(argv), 0)
        got = json.loads((out / "metrics.json").read_text())
        self.assertEqual(got["protocol_relation"], "same_saved_protocol")
        self.assertEqual(got["protocol_differences"], [])
        self.assertEqual(got["evaluation_source"], payload["evaluation_source"])
        self.assertEqual(got["metrics"], payload["evaluation_metrics"])
        self.assertFalse(got["formal_best_eligible"])

        # Interrupt after the actual first fixed slot finishes, without
        # replacing generation or scoring. The prefix is diagnostic, not
        # a completed aggregate even when the single slot was recorded.
        interrupted = self.tmp / "取消 评价"
        argv[argv.index("--output") + 1] = str(interrupted)
        real_sample = evaluation._evaluate_sample

        def interrupted_sample(*args, **kwargs):
            row = real_sample(*args, **kwargs)
            signal.raise_signal(signal.SIGINT)
            return row

        previous = signal.getsignal(signal.SIGINT)
        with (patch.object(sys, "argv", ["evaluate.py", *argv]),
              patch.object(evaluation, "_evaluate_sample", side_effect=interrupted_sample)):
            self.assertEqual(evaluate._command_line(), 130)
        self.assertIs(signal.getsignal(signal.SIGINT), previous)
        got = json.loads((interrupted / "metrics.json").read_text())
        self.assertEqual(got["status"], "cancelled")
        self.assertIsNone(got["metrics"])
        self.assertEqual(got["recorded_sample_count"], 1)
        self.assertEqual(got["samples"][0]["termination"], "eos")
        self.assertFalse(got["formal_best_eligible"])
        self.assertEqual(path.read_bytes(), original)

        for invalid in (
            argv + ["--config", "other.yaml"],
            argv + ["--reference", "reference.json"],
            ["--prediction", "p.json", "--reference", "r.json",
             "--database", str(database), "--output", str(self.tmp / "invalid")],
            ["--check", str(path), "--database", str(database), "--output", str(out)],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                evaluate.parse_args(invalid)
            self.assertEqual(exc.exception.code, 2)

    def test_training_independent_validation_uses_distinct_snapshot(self):
        # Disjoint subsets of the bundled artificial fixture. Only EOS is
        # forced during evaluation; encoding, supervision and scoring are real.
        from dataclasses import replace
        from rgformer.evaluation import is_better
        from rgformer.training import backward_training_sample
        training = self.tmp / "training"
        validation = self.tmp / "validation"
        shutil.copytree(ROOT / "examples/database", training)
        shutil.copytree(ROOT / "examples/single_sample", validation)
        with closing(sqlite3.connect(training / "index.sqlite3")) as conn, conn:
            conn.execute("DELETE FROM samples WHERE sample_id='sample_004'")
            conn.execute("UPDATE samples SET sample_index=3 WHERE sample_index=4")
            conn.execute("UPDATE metadata SET database_id='fixture-training-4', sample_count=4")
        cfg = self.cfg
        cfg["data"].update(database=str(training / "index.sqlite3"),
                           validation_database=str(validation / "index.sqlite3"))
        cfg["evaluation"].update(sample_count=3, use_ema=False)
        cfg["train"]["stages"] = [{"name": "two", "updates": 2,
                                  "train": {"eval_every_updates": 1}}]
        engine = TrainingEngine(cfg)
        events, draws, reports = [], [], []
        writer = CheckpointWriter(self.tmp / "run", engine.run_id, on_event=events.append)
        def train_sample(model, sample, **kwargs):
            draws.append(sample["sample_id"])
            self.assertAlmostEqual(kwargs["h0"], .02)
            return backward_training_sample(model, sample, **kwargs)
        def evaluate(e, record):
            self.assertNotEqual(e.index.path, e.evaluation_index.path)
            self.assertAlmostEqual(e.h0, .02)
            self.assertEqual(e.evaluation_index.metadata.thickness_median_normalized, .025)
            calls = 0
            def eos(module, args, out):
                nonlocal calls
                calls += 1
                return out._replace(eos_logits=torch.full_like(
                    out.eos_logits, -5. if calls == 1 else 5.))
            handle = e.model.prediction_heads.register_forward_hook(eos)
            try:
                writer(e, record)
                self.assertEqual(calls, 2)
                event = next(row for row in reversed(events) if row["event"] == "evaluation")
                self.assertEqual([r["sample_id"] for r in event["samples"]], ["sample_004"])
                self.assertEqual(event["metrics"]["sample_count"], 1)
                self.assertEqual(event["recorded_sample_count"], 1)
                self.assertEqual(event["status"], "completed")
                self.assertTrue(event["formal_best_eligible"])
                self.assertEqual(event["weights_kind"], "raw")
                self.assertEqual(event["evaluation_purpose"], "formal")
                self.assertEqual(event["evaluation_source"]["source_kind"], "independent_validation")
                reports.append(deepcopy(event["evaluation_source"]))
            finally:
                handle.remove()
        with patch("rgformer.training.backward_training_sample", side_effect=train_sample):
            engine.run(on_evaluation=evaluate, on_event=events.append)
        self.assertEqual(engine.status, "completed")
        self.assertEqual(len(draws), 2)
        self.assertNotIn("sample_004", draws)
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[0]["actual_count"], 1)
        self.assertEqual(reports[0]["sample_indices"], [0])
        self.assertEqual(reports[0]["sample_ids"], ["sample_004"])
        start = next(row for row in events if row["event"] == "run_start")
        self.assertEqual(start["database_id"], "fixture-training-4")
        self.assertEqual(start["evaluation_database"], str(validation / "index.sqlite3"))
        self.assertIsNone(engine.index._connection)
        self.assertIsNone(engine.evaluation_index._connection)
        for name in ("last", "best"):
            path = writer.output / (name + ".pt")
            self.assertEqual(read_file(path)["evaluation_source"], reports[0])
            self.assertEqual(load_checkpoint_model(path, device="cpu").metadata["evaluation_source"],
                             reports[0])
        self.assertIsNotNone(writer.best)
        other = replace(writer.best, source={**writer.best.source, "source_kind": "training_internal"})
        with self.assertRaisesRegex(ValueError, "different fixed settings"):
            is_better(other, writer.best)

    def test_validation_database_never_falls_back_or_aliases_training(self):
        from rgformer.data import DataError
        original = Path(self.cfg["data"]["database"])
        copy_dir = self.tmp / "copy"
        shutil.copytree(original.parent, copy_dir)
        for db in (original, copy_dir / original.name, self.tmp / "missing.sqlite3"):
            cfg = deepcopy(self.cfg)
            cfg["data"]["validation_database"] = str(db)
            engine = TrainingEngine(cfg)
            with self.assertRaises(DataError):
                engine.run(on_evaluation=lambda *_: self.fail("unexpected evaluation"),
                           on_event=lambda _: None)
            self.assertEqual(engine.status, "failed")
            self.assertEqual(engine.progress.global_update, 0)
            self.assertIsNone(engine.index._connection)
            if engine.evaluation_index is not None:
                self.assertIsNone(engine.evaluation_index._connection)

    def _cancel_checkpoint_publication(self, scenario):
        cfg = self.cfg
        cfg["train"]["ema"]["enabled"] = True
        cfg["train"]["stages"] = [{
            "name": "publication", "updates": 1 if scenario in ("event", "first_sync") else 2,
            "train": {"eval_every_updates": 1},
        }]
        engine = TrainingEngine(cfg)
        events, prior = [], {}
        stop = False
        real_fsync = os.fsync
        synced = []

        def event(row):
            nonlocal stop
            events.append(row)
            if scenario == "event" and row["event"] == "evaluation":
                stop = True
            if (scenario == "between" and row["event"] == "checkpoint_saved"
                    and row["checkpoint_type"] == "best" and row["global_update"] == 2):
                stop = True

        writer = CheckpointWriter(self.tmp / scenario, engine.run_id, on_event=event,
                                  cancelled=lambda: stop)

        def cancel_after_sync(fd):
            nonlocal stop
            real_fsync(fd)
            # A real, fully serialized but still private file exists here.
            paths = list(writer.output.glob(".*.pt.*.tmp"))
            self.assertEqual(len(paths), 1)
            self.assertGreater(paths[0].stat().st_size, 0)
            synced.append(paths[0].name)
            stop = True

        def evaluate(e, record):
            calls = 0
            # Fix just the EOS decision; keep real model geometry, training
            # gradients, evaluation scoring, weight snapshots and file I/O.
            add = (scenario in ("event", "first_sync")
                   or (scenario == "replace" and record.global_update == 1)
                   or (scenario == "between" and record.global_update == 2))

            def eos(module, args, out):
                nonlocal calls
                calls += 1
                return out._replace(eos_logits=torch.full_like(
                    out.eos_logits, -5. if add and calls == 1 else 5.))

            handle = e.model.prediction_heads.register_forward_hook(eos)
            try:
                cancel_sync = (scenario == "first_sync" or
                               (scenario == "replace" and record.global_update == 2))
                if cancel_sync:
                    with patch("rgformer._publication.os.fsync", side_effect=cancel_after_sync):
                        writer(e, record)
                else:
                    writer(e, record)
                for kind in ("best", "last"):
                    path = writer.output / f"{kind}.pt"
                    if path.exists():
                        prior[kind] = path.read_bytes()
            finally:
                handle.remove()

        with self.assertRaises(EvaluationCancelled) as caught:
            engine.run(on_evaluation=evaluate, on_event=lambda row: None)
        self.assertEqual(engine.status, "cancelled")
        self.assertTrue(stop)
        self.assertTrue(all(param.grad is None for param in engine.model.parameters()))
        self.assertEqual(len(caught.exception.samples), 1)
        self.assertEqual(caught.exception.samples[0]["termination"], "eos")
        cancelled = events[-1]
        self.assertEqual(cancelled["event"], "checkpoint_publication_cancelled")
        self.assertEqual(cancelled["global_update"], engine.progress.global_update)
        self.assertEqual(cancelled["published_checkpoint_types"],
                         ["best"] if scenario == "between" else [])
        self.assertEqual(cancelled["pending_checkpoint_type"],
                         "best" if scenario in ("event", "first_sync") else "last")
        self.assertFalse(any(row["event"] == "evaluation_aborted" for row in events))
        self.assertEqual(len(synced), int(scenario in ("first_sync", "replace")))
        self.assertEqual(writer.last_update, 0 if scenario in ("event", "first_sync") else 1)
        self.assertFalse(list(writer.output.glob("*.tmp")))
        self.assertFalse(list(writer.output.glob(".*.tmp")))
        saved = [(row["global_update"], row["checkpoint_type"]) for row in events
                 if row["event"] == "checkpoint_saved"]
        if scenario in ("event", "first_sync"):
            self.assertEqual(engine.progress.global_update, 1)
            self.assertEqual(saved, [])
            self.assertEqual(writer._owned, set())
            self.assertIsNone(writer.best)
            self.assertFalse((writer.output / "best.pt").exists())
            self.assertFalse((writer.output / "last.pt").exists())
        else:
            self.assertEqual(engine.progress.global_update, 2)
            self.assertEqual((writer.output / "last.pt").read_bytes(), prior["last"])
            self.assertEqual(read_file(writer.output / "last.pt")["global_update"], 1)
            if scenario == "replace":
                self.assertEqual(saved, [(1, "best"), (1, "last")])
                self.assertEqual((writer.output / "best.pt").read_bytes(), prior["best"])
            else:
                self.assertEqual(saved, [(1, "last"), (2, "best")])
                best = read_file(writer.output / "best.pt")
                self.assertEqual(best["global_update"], 2)
                self.assertEqual(best["weights_kind"], "ema")
                self.assertGreater(best["evaluation_metrics"]["nonempty_completion_rate"], 0.)
            self.assertIsNotNone(writer.best)
            self.assertEqual(writer._owned, {"best", "last"})

    def test_publication_cancel_between_best_and_last_keeps_committed_best(self):
        self._cancel_checkpoint_publication("between")

    def test_all_failed_evaluation_and_cancel_preserve_files(self):
        cfg = self.cfg
        cfg["train"]["ema"]["enabled"] = False
        cfg["train"]["stages"] = [{"name":"two","updates":2,"train":{"eval_every_updates":1}}]
        engine = TrainingEngine(cfg)
        events = []
        writer = CheckpointWriter(self.tmp/"run", engine.run_id, on_event=events.append)
        before = None
        def callback(e, record):
            nonlocal before
            if record.global_update == 1:
                with patch("rgformer.evaluation.generate",
                           return_value=GenerationResult((), "eos", .1, 1)):
                    writer(e, record)
                before = (writer.output/"last.pt").read_bytes()
                self.assertFalse((writer.output/"best.pt").exists())
            else:
                with patch("rgformer.evaluation.generate", return_value=GenerationResult(
                        (), "cancelled", .1, 1, recoverable=False)):
                    writer(e, record)
        with self.assertRaises(EvaluationCancelled):
            engine.run(on_evaluation=callback)
        self.assertEqual(engine.status, "cancelled")
        self.assertEqual((writer.output/"last.pt").read_bytes(), before)
        self.assertIsNone(read_file(writer.output/"last.pt")["ema"])
        self.assertFalse((writer.output/"best.pt").exists())
        self.assertEqual(json.loads((writer.output / ".rgformer-training-owner.json").read_bytes()),
                         {"run_id": engine.run_id})
        with self.assertRaises(FileExistsError):
            CheckpointWriter(writer.output, "new-after-cancellation")
        self.assertEqual([ev["event"] for ev in events],
                         ["evaluation_start", "evaluation", "checkpoint_saved",
                          "evaluation_start", "evaluation_aborted"])
        aborted = events[-1]
        self.assertEqual(aborted["status"], "cancelled")
        self.assertIsNone(aborted["metrics"])
        self.assertFalse(aborted["formal_best_eligible"])
        self.assertEqual(aborted["recorded_sample_count"], len(aborted["samples"]))
        self.assertEqual(aborted["evaluation_source"], events[1]["evaluation_source"])
        for name in ("weights_kind", "eos_threshold", "evaluation_protocol",
                     "evaluation_rules", "evaluation_compute", "amp", "device"):
            self.assertEqual(aborted[name], events[1][name])
