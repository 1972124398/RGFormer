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

from rgformer.checkpoint import (CheckpointError, CheckpointWriter, atomic_save_checkpoint,
                                 load_checkpoint_model, prepare_training_directory, validate_checkpoint)
from rgformer.config import ConfigError, inference_config, evaluation_config
from rgformer.data import SnapshotIndex, fixed_evaluation_source
from rgformer.evaluation import evaluate_formal, EvaluationCancelled, EvaluationAborted
from rgformer.generation import GenerationResult
from rgformer.model import RGFormer
from rgformer.training import TrainingEngine, run_checkpoint_evaluation
from tests.training_engine import smoke_config

ROOT = Path(__file__).resolve().parents[1]


def read_file(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def equal_state(test, got, expected):
    test.assertEqual(set(got), set(expected))
    for key, value in got.items():
        test.assertTrue(torch.equal(value.cpu(), expected[key].cpu()), key)


def make_last(cfg, *, ema=False):
    # Complete real empty-EOS fixed report. No pretended training state.
    model = RGFormer(cfg["model"], cfg["geometry"])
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
        formal = evaluate_formal(model, index, source, cfg, device="cpu", ema=shadow)
    return dict(schema_version=2, checkpoint_type="last", run_id="diagnostic-only",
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

    def test_schema_load_and_strict_rejections(self):
        last = make_last(self.cfg)
        path = self.tmp / "best-looking-name.pt"  # Actual serialized type is last.
        atomic_save_checkpoint(path, last)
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
        for case in ("schema", "type", "optimizer", "missing_config", "db_path",
                     "missing_weight", "extra_weight", "shape", "dtype", "kind",
                     "source", "metrics"):
            with self.subTest(case=case):
                bad = deepcopy(last)
                if case == "schema": bad["schema_version"] = 1
                elif case == "type": bad["checkpoint_type"] = "best"
                elif case == "optimizer": bad["optimizer"] = {}
                elif case == "missing_config": del bad["inference_config"]["data"]["num_points"]
                elif case == "db_path": bad["inference_config"]["data"]["database"] = "old.db"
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
        atomic_save_checkpoint(path, payload)
        raw = load_checkpoint_model(path, device="cpu")
        ema = load_checkpoint_model(path, weights="ema", device="cpu")
        self.assertEqual(raw.weights_kind, "raw")
        self.assertEqual(ema.weights_kind, "ema")
        equal_state(self, raw.model.state_dict(), payload["raw"])
        equal_state(self, ema.model.state_dict(), payload["ema"])

        # Incompatible unselected state is still an invalid schema-2 last.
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
        payload = make_last(self.cfg)
        path = self.tmp / "metadata.pt"
        # Schema 2 allows additional plain summary values, not tensors or
        # nonfinite leaves. Existing ordered state mappings also load.
        payload["raw"] = OrderedDict(payload["raw"].items())
        payload["evaluation_metrics"]["extra_summary"] = {"values": [0, None, 1.5]}
        atomic_save_checkpoint(path, payload)
        loaded = load_checkpoint_model(path, device="cpu")
        equal_state(self, loaded.model.state_dict(), payload["raw"])
        self.assertEqual(loaded.metadata["evaluation_metrics"]["extra_summary"],
                         {"values": [0, None, 1.5]})
        for bad_value in (torch.tensor(1), {"values": [float("inf")]}, {1: "bad"}):
            bad = dict(payload, evaluation_metrics=dict(
                payload["evaluation_metrics"], extra_summary=bad_value))
            with self.subTest(value=bad_value), self.assertRaises(CheckpointError):
                validate_checkpoint(bad)

        # An integer tensor passes the generic nonfloating state contract,
        # but must not be silently cast into an expected float32 parameter.
        key = next(iter(payload["raw"]))
        bad = dict(payload, raw=dict(payload["raw"]))
        bad["raw"][key] = bad["raw"][key].to(torch.int32)
        validate_checkpoint(bad)
        torch.save(bad, path)
        with self.assertRaisesRegex(CheckpointError, "incompatible shape or dtype"):
            load_checkpoint_model(path, device="cpu")

    def test_checkpoint_construction_is_cpu_and_rng_isolated(self):
        path = self.tmp / "rng.pt"
        payload = make_last(self.cfg)
        atomic_save_checkpoint(path, payload)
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

    def test_independent_index_close_failure_never_reports_complete(self):
        path = self.tmp / "close.pt"
        atomic_save_checkpoint(path, make_last(self.cfg))
        external = self.tmp / "external.yaml"
        external.write_text("data:\n  database: " +
                            json.dumps(str(self.cfg["data"]["database"])) + "\n",
                            encoding="utf-8")
        real_close = SnapshotIndex.close
        # First index is caller-owned; the fixed evaluation creates its own.
        first = None
        original_init = SnapshotIndex.__init__
        def track_init(index, *args, **kwargs):
            nonlocal first
            original_init(index, *args, **kwargs)
            if first is None:
                first = index
        def fail_outer_close(index):
            had_connection = index._connection is not None
            real_close(index)
            if index is first and had_connection:
                raise RuntimeError("injected outer index close failure")
        out = self.tmp / "aborted"
        with patch.object(SnapshotIndex, "__init__", track_init), \
             patch.object(SnapshotIndex, "close", fail_outer_close):
            with self.assertRaisesRegex(EvaluationAborted, "outer index close failure"):
                run_checkpoint_evaluation(config=external, checkpoint=path, output=out, device="cpu")
        document = json.loads((out / "metrics.json").read_text())
        self.assertEqual(document["status"], "aborted")
        self.assertIsNone(document["metrics"])
        self.assertEqual(len(document["samples"]), 1)
        self.assertEqual(document["samples"][0]["termination"], "eos")

    def test_atomic_write_failure_preserves_previous_file(self):
        payload = make_last(self.cfg)
        path = self.tmp / "last.pt"
        atomic_save_checkpoint(path, payload)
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
                        atomic_save_checkpoint(path, payload)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(list(self.tmp.iterdir()), [path])
        with self.assertRaises(FileExistsError):
            prepare_training_directory(self.tmp)
        self.assertFalse((self.tmp / "best.pt").exists())

    def test_first_checkpoint_publication_preserves_late_competitor(self):
        payload = make_last(self.cfg)
        foreign = dict(payload, run_id="other-run")
        foreign_path = self.tmp / "foreign.pt"
        atomic_save_checkpoint(foreign_path, foreign)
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

    def test_committed_checkpoint_survives_event_sink_failure(self):
        payload = make_last(self.cfg)

        def broken_event(event):
            self.assertEqual(event["event"], "checkpoint_saved")
            raise OSError("event sink unavailable")

        writer = CheckpointWriter(self.tmp / "event-failure", payload["run_id"],
                                  on_event=broken_event)
        with self.assertRaisesRegex(OSError, "event sink unavailable"):
            writer._save("last", payload)
        self.assertEqual(writer.last_update, payload["global_update"])
        self.assertEqual(writer._owned, {"last"})
        path = writer.output / "last.pt"
        self.assertEqual(read_file(path)["global_update"], payload["global_update"])
        writer.on_event = None
        writer._save("last", dict(payload, global_update=2, stage_update=2))
        self.assertEqual(writer.last_update, 2)
        self.assertEqual(read_file(path)["global_update"], 2)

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

    def test_training_owner_failed_claim_does_not_remove_foreign_files(self):
        # A new training claim must reject any preexisting non-owner entry.
        output = self.tmp / "late"
        output.mkdir()
        foreign = output / "last.pt"
        foreign.write_bytes(b"foreign checkpoint bytes")
        with self.assertRaises(FileExistsError):
            CheckpointWriter(output, "late-run")
        self.assertEqual(foreign.read_bytes(), b"foreign checkpoint bytes")
        self.assertEqual(list(output.iterdir()), [foreign])

        # An unsuccessful owner-record write does not claim an empty
        # directory indefinitely on an ordinary I/O failure or cancellation.
        output = self.tmp / "failed"
        for failure in (OSError("owner fsync failed"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__):
                with patch("rgformer._publication.os.fsync", side_effect=failure):
                    with self.assertRaises(type(failure)):
                        CheckpointWriter(output, "failed-run")
                self.assertEqual(list(output.iterdir()), [])
        writer = CheckpointWriter(output, "new-run")
        self.assertEqual(json.loads((writer.output / ".rgformer-training-owner.json").read_bytes()),
                         {"run_id": "new-run"})

    def test_real_update_publication_and_detached_model_roundtrip(self):
        cfg = self.cfg
        cfg["train"]["stages"] = [{"name": "two", "updates": 2,
                                    "train": {"eval_every_updates": 1},
                                    "data": {"num_points": 32}}]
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
        self.assertEqual(last["inference_config"]["data"]["num_points"], 64)
        self.assertEqual([ev["checkpoint_type"] for ev in events if ev["event"]=="checkpoint_saved"],
                         ["best", "last", "last"])
        self.assertEqual(last["evaluation_metrics"]["nonempty_completion_rate"], 0.)
        self.assertGreater(best["evaluation_metrics"]["nonempty_completion_rate"], 0.)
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
        atomic_save_checkpoint(path, payload)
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
        payload = make_last(self.cfg)
        atomic_save_checkpoint(path, payload)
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
        self.assertEqual(report["metrics"]["sample_count"], 1)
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
        out2 = self.tmp/"new-db"
        run_checkpoint_evaluation(config=external, checkpoint=path, output=out2, device="cpu")
        report2 = json.loads((out2/"metrics.json").read_text())
        self.assertEqual(report2["evaluation_source"]["database_id"], "new-database")
        self.assertEqual(report2["evaluation_source"]["sample_ids"], ["changed-id"])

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

    def test_publication_cancel_after_evaluation_event_and_first_sync(self):
        for scenario in ("event", "first_sync"):
            with self.subTest(scenario=scenario):
                self._cancel_checkpoint_publication(scenario)

    def test_publication_cancel_after_sync_preserves_existing_checkpoints(self):
        self._cancel_checkpoint_publication("replace")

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
