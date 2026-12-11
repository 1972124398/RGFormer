from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import yaml

from rgformer.config import (
    ConfigError, DEFAULT_CONFIG, load_training_config, resolve_stages,
    resolve_model_config, effective_encoder_stage, effective_module_gc,
    merge_config, inference_config, evaluation_config,
    load_checkpoint_database, load_json_evaluation_config, read_yaml, validate_checkpoint_configs,
)

ROOT=Path(__file__).resolve().parents[1]


class TestConfiguration(unittest.TestCase):
    def test_defaults_and_budget(self):
        raw=read_yaml(ROOT/"config.yaml")
        self.assertEqual(raw,DEFAULT_CONFIG)
        c=load_training_config(ROOT/"config.yaml")
        stages=resolve_stages(c)
        self.assertEqual([s.updates for s in stages],[3000,7000])
        self.assertEqual([s.draws for s in stages],[12000,28000])
        self.assertEqual([s.effective_loss["smooth_l1_beta"] for s in stages],[.04,.02])
        self.assertEqual(c["loss"]["smooth_l1_beta"],.02)
        self.assertEqual(c["train"]["optimizer"]["lr"],.0002)
        # Base workset capacity is a resource setting, not a point limit.
        c["compute"]["stem_point_chunk"] = 4096
        self.assertEqual([s.config["compute"]["stem_point_chunk"] for s in resolve_stages(c)],
                         [4096, 4096])
        self.assertEqual(inference_config(c)["compute"]["stem_point_chunk"], 4096)
        self.assertNotIn("num_points", c["data"])

    def test_device_names_and_complete_run_settings(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "train.yaml"
            raw = {"data": {"database": "index.sqlite3"},
                   "train": {"device": "cuda", "ema": {"device": "cuda"},
                             "stages": [{"name": "one", "updates": 1}]}}
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            cfg = load_training_config(path)
            self.assertEqual(cfg["train"]["device"], "cuda:0")
            self.assertEqual(cfg["train"]["ema"]["device"], "cuda:0")
            # Historical resolved documents may retain the shorthand.
            cfg["train"]["device"] = "cuda"
            self.assertEqual(resolve_stages(cfg)[0].config["train"]["device"], "cuda")
            for invalid in ("cpu:0", "cuda:-1", "cuda:01", "mps"):
                with self.subTest(device=invalid):
                    raw["train"]["device"] = invalid
                    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
                    with self.assertRaises(ConfigError):
                        load_training_config(path)
            for field in ("data", "model", "unknown"):
                altered = deepcopy(cfg)
                if field in altered:
                    del altered[field]
                else:
                    altered[field] = {}
                with self.assertRaises(ConfigError):
                    resolve_stages(altered)
            cfg["evaluation"]["ranking_decimals"] = 16
            with self.assertRaises(ConfigError):
                resolve_stages(cfg)

    def test_validation_database_path_is_run_fixed(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "train.yaml"
            raw = {"data": {"database": "train/index.sqlite3",
                            "validation_database": "验证 库/index.sqlite3"},
                   "train": {"stages": [{"name": "one", "updates": 1}]}}
            path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
            cfg = load_training_config(path)
            self.assertEqual(cfg["data"]["validation_database"],
                             str(Path(td) / "验证 库/index.sqlite3"))
            self.assertEqual(load_checkpoint_database(path), Path(td) / "train/index.sqlite3")
            self.assertEqual(resolve_stages(cfg)[0].config["data"], cfg["data"])
            self.assertNotIn("data", inference_config(cfg))
            self.assertNotIn("data", evaluation_config(cfg))
            for invalid in ("", "   ", 1, False, []):
                raw["data"]["validation_database"] = invalid
                path.write_text(yaml.safe_dump(raw), encoding="utf-8")
                with self.assertRaises(ConfigError):
                    load_training_config(path)
            raw["data"]["validation_database"] = None
            raw["train"]["stages"][0]["data"] = {"validation_database": "other.sqlite3"}
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_training_config(path)

    def test_independent_stage_merge(self):
        c=load_training_config(ROOT/"config.yaml")
        c["train"]["stages"]=[
            {"name":"a","updates":3,"compute":{"stem_point_chunk":16},"train":{
                "batch_size":2,"accum_steps":3,"freeze_modules":["stem"],
                "optimizer":{"lr":.001},"loss_scale":{"plate":2}}},
            {"name":"b","updates":1,"train":{"freeze_modules":[]}}
        ]
        stages=resolve_stages(c)
        self.assertEqual(stages[0].draws,18)
        self.assertEqual(stages[0].effective_loss["plate"],2)
        self.assertEqual(stages[1].config["compute"]["stem_point_chunk"],16384)
        self.assertEqual(stages[1].config["train"]["optimizer"]["lr"],.0002)
        self.assertEqual(stages[1].config["train"]["freeze_modules"],[])
        self.assertEqual(stages[1].effective_loss["plate"],1)
        stages[0].config["model"]["stem"]["tokens"]=1
        self.assertEqual(stages[1].config["model"]["stem"]["tokens"],1024)
        stages[0].config["train"]["optimizer"]["betas"][0] = 0.1
        stages[0].config["data"]["database"] = "changed"
        self.assertEqual(stages[1].config["train"]["optimizer"]["betas"], [.9, .999])
        self.assertEqual(stages[1].config["data"]["database"], c["data"]["database"])
        self.assertEqual(c["train"]["optimizer"]["betas"], [.9, .999])
        # Fixed run metadata is still available in full stage snapshots,
        # independently of both other stages and the input config.
        stages[0].config["train"]["stages"][0]["updates"] = 99
        stages[0].config["train"]["ema"]["decay"] = .5
        self.assertEqual(stages[1].config["train"]["stages"], c["train"]["stages"])
        self.assertEqual(stages[1].config["train"]["ema"], c["train"]["ema"])
        self.assertEqual(c["train"]["stages"][0]["updates"], 3)
        self.assertEqual(stages[1].config["train"]["seed"], c["train"]["seed"])

    def test_module_override_precedence(self):
        model=deepcopy(DEFAULT_CONFIG["model"])
        model["gc"]["bottleneck_ratio"]=.25
        model["encoder"]["block"]["gc"]={"radius_factor":2.}
        model["encoder"]["stages"][0]["gc"]={"bottleneck_dim":7}
        model["encoder"]["stages"][0]["channel_attention"]={"type":"mlp","hidden_dims":[]}
        model["stem"]["gc"]={"weight_hidden_dims":[]}
        m=resolve_model_config(model)
        e=effective_encoder_stage(m,0)
        self.assertEqual(e["gc"]["radius_factor"],2)
        self.assertEqual(e["gc"]["bottleneck_dim"],7)
        self.assertEqual(e["gc"]["bottleneck_ratio"],.25)
        self.assertEqual(e["channel_attention"]["hidden_dims"],[])
        self.assertEqual(effective_module_gc(m,"stem")["weight_hidden_dims"],[])
        self.assertIsNone(effective_encoder_stage(m,1)["gc"]["bottleneck_dim"])
        self.assertEqual(merge_config({"a":[1,2],"b":{"x":1}},{"a":[],"b":{"y":2}}),
                         {"a":[],"b":{"x":1,"y":2}})

    def test_invalid_structures(self):
        for key,value in [("heads",7),("channels",97),("tokens",2048),("depth",-1),("unknown",1)]:
            m=deepcopy(DEFAULT_CONFIG["model"])
            m["encoder"]["stages"][0][key]=value
            with self.subTest(key=key), self.assertRaises(ConfigError):
                resolve_model_config(m)
        for patch in [
            {"decoder":{"causal_conv":{"groups":3}}},
            {"decoder":{"layers":0}},
            {"decoder":{"self_attention_gate":{"groups":3}}},
            {"structure_encoder":{"layers":-1}},
            {"structure_encoder":{"continuous_kernel_scales":[]}},
            {"encoder":{"block":{"channel_attention":{"kernel_size":4}}}},
            {"memory":{"fine_source_stage":100}},
            {"stem":{"conv_layers":0}},
            {"gc":{"radius_factor":float("nan")}},
        ]:
            with self.subTest(patch=patch),self.assertRaises(ConfigError):
                resolve_model_config(patch)

    def test_explicit_head_dim_and_disabled_stacks(self):
        m=deepcopy(DEFAULT_CONFIG["model"])
        m["encoder"]["stages"][0]["heads"]=7
        m["encoder"]["stages"][0]["global_attention"]={"head_dim":9}
        m["encoder"]["stages"][0]["transition_conv_layers"]=0 # equal capacity
        m["encoder"]["block"]["local_conv_layers"]=0
        m["decoder"]["causal_conv"]["pre_layers"]=0
        resolved = resolve_model_config(m)
        self.assertEqual(effective_encoder_stage(resolved,0)["global_attention"]["head_dim"],9)
        # Exercise the actual small-network constructor, not just a dictionary.
        from rgformer.model import RGFormer
        c = load_training_config(ROOT/"configs/smoke.yaml")
        m = c["model"]
        m["encoder"]["stages"][0]["heads"] = 7
        m["encoder"]["stages"][0]["global_attention"] = {"head_dim": 9, "enabled": False}
        m["encoder"]["stages"][0]["transition_conv_layers"] = 0
        m["encoder"]["block"]["local_conv_layers"] = 0
        m["encoder"]["block"]["geometry_ema"]["enabled"] = False
        m["decoder"]["causal_conv"]["pre_layers"] = 0
        m["decoder"]["channel_gate"]["enabled"] = False
        network = RGFormer(m)
        self.assertGreater(sum(p.numel() for p in network.parameters()), 0)

        # Disabled branches must not impose channel divisibility on other
        # live consumers. A transition-only stage still compresses all
        # members; the initial structure bank is observation-conditioned.
        m["encoder"]["stages"][0]["channels"] = 31
        m["encoder"]["stages"][0]["global_attention"] = {"enabled": False}
        m["encoder"]["stages"][0]["global_gate"] = {"groups": 7}
        m["encoder"]["stages"][1].update({"depth": 0, "heads": 7, "channels": 47})
        m["encoder"]["stages"][2]["channel_attention"] = {"enabled": False, "kernel_size": 4}
        m["structure_encoder"].update({"layers": 0, "dim": 63, "heads": 8})
        m["decoder"]["self_attention_gate"] = {"enabled": False, "groups": 3}
        m["decoder"]["memory_gate"] = {"enabled": False, "groups": 5}
        m["decoder"]["causal_conv"].update({"pre_layers": 0, "post_layers": 0, "groups": 3})
        network = RGFormer(m)
        self.assertEqual(len(network.encoder.stages[1].blocks), 0)
        self.assertTrue(network.encoder.stages[1].cross_set)
        self.assertEqual(len(network.structure_encoder.layers), 0)
        self.assertEqual(len(network.decoder.layers), m["decoder"]["layers"])
        self.assertFalse(network.encoder.stages[0].blocks[0].ema.enabled)
        c["model"] = resolve_model_config(m)
        validate_checkpoint_configs(inference_config(c), evaluation_config(c))

        # Exercise the existing transition, conditional structure initialization
        # and autoregressive supervision instead of merely accepting YAML.
        import torch
        from rgformer.geometry import Plate
        from rgformer.losses import sample_training_loss
        network.initialize_for_training(0.1)
        network.train()
        network.set_runtime(compute=c["compute"], checkpoint=c["train"]["checkpoint"])
        xyz = torch.linspace(-1.0, 1.0, 60).reshape(20, 3)
        target = Plate(
            torch.zeros(1, 3), torch.eye(3).unsqueeze(0),
            torch.tensor([[0.6, 0.3]]), torch.tensor([[0.1]]),
        )
        result = sample_training_loss(network, xyz, target, amp="fp32", h0=0.1,
                                      effective_loss=c["loss"])
        self.assertTrue(torch.isfinite(result.loss).item())
        result.loss.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all().item()
                            and torch.count_nonzero(p.grad).item()
                            for p in network.stem.parameters()))

    def test_checkpoint_requires_complete_fixed_mappings(self):
        c = load_training_config(ROOT/"configs/smoke.yaml")
        c["model"]["stem"]["gc"] = {"radius_factor": 2.0}
        c["model"]["encoder"]["stages"][0]["global_attention"] = {"head_dim": 9}
        i, e = inference_config(c), evaluation_config(c)
        before = deepcopy((i, e))
        validate_checkpoint_configs(i, e)
        self.assertEqual((i, e), before)  # No completion or mutation on load.
        for section, key in (("decoder", "layers"), ("stem", "gc")):
            incomplete = deepcopy(i)
            del incomplete["model"][section][key]
            with self.subTest(section=section, key=key), self.assertRaises(ConfigError):
                validate_checkpoint_configs(incomplete, e)
        incomplete = deepcopy(e)
        del incomplete["rules"]["sample_timeout_seconds"]
        with self.assertRaises(ConfigError):
            validate_checkpoint_configs(i, incomplete)

    def test_forbidden_stage_overrides(self):
        base=load_training_config(ROOT/"config.yaml")
        for patch in [{"model":{}},{"geometry":{}},{"data":{"database":"x"}},
                      {"data":{"sampling":{"grid_resolution":1}}},{"train":{"seed":1}},
                      {"train":{"device":"cpu"}},{"train":{"loss_scale":{"eos":0}}},
                      {"train":{"freeze_modules":["bad"]}},{"train":{"amp":"fp16"}},
                      {"train":{"optimizer":{"lr":float("nan")}}}]:
            with self.subTest(patch=patch), self.assertRaises(ConfigError):
                c=deepcopy(base)
                c["train"]["stages"]=[{"name":"a","updates":1,**patch}]
                resolve_stages(c)

    def test_betas_reset(self):
        c=load_training_config(ROOT/"config.yaml")
        c["train"]["stages"]=[{"name":"a","updates":1,"train":{"optimizer":{"betas":[.8,.99]}}},
                              {"name":"b","updates":1}]
        with self.assertRaises(ConfigError):
            resolve_stages(c)
        c["train"]["stages"][1]["reset_optimizer"]=True
        self.assertTrue(resolve_stages(c)[1].reset_optimizer)

    def test_numeric_configuration_boundaries(self):
        # Only positive finite FP32 conversion, not an industrial minimum.
        for size in (1e-12, 1e-39, 1e-45):
            resolve_model_config({"prediction_heads": {"thickness": {"init_normalized": size}}})
        for size in (0., -1., float("nan"), float("inf"), 1e-100, 1e100):
            with self.subTest(size=size), self.assertRaises(ConfigError):
                resolve_model_config({"prediction_heads": {"thickness": {"init_normalized": size}}})
        with self.assertRaises(ConfigError):
            resolve_model_config({"geometry": {"size_floor_normalized": 1e-6}})
        for heads in (
            {"extent": {"init_normalized": [0., .3]}},
            {"extent": {"init_normalized": [.6]}},
            {"thickness": {"init_normalized": -1.}},
            {"thickness": {"init_normalized": float("nan")}},
            {"eos": {"bias_init": float("inf")}},
        ):
            with self.subTest(heads=heads), self.assertRaises(ConfigError):
                resolve_model_config({"prediction_heads": heads})
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"test.yaml"
            p.write_text("data: {database: foo}\ntrain: {stages: [{name: a, updates: 1}]}\nevaluation: {sample_timeout_seconds: 0.5}\n")
            self.assertEqual(load_training_config(p)["evaluation"]["sample_timeout_seconds"],.5)

    def test_yaml_modes_and_errors(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"配置.yaml"
            p.write_text("data:\n  database: 中文 空格/index.sqlite3\nmodel: {irrelevant: invalid}\n",encoding="utf-8")
            self.assertEqual(load_checkpoint_database(p),Path(td)/"中文 空格/index.sqlite3")
            p.write_text("evaluation: {surface_grid_size: 8}\nmodel: nonsense\n",encoding="utf-8")
            self.assertEqual(load_json_evaluation_config(p)["surface_grid_size"],8)
            with self.assertRaises(ConfigError):load_training_config(p)
            p.write_text("data: {database: foo}\ntrain: {stages: [{name: a, updates: 1}]}\n",encoding="utf-8")
            c=load_training_config(p,output=Path(td)/"output")
            self.assertEqual(c["train"]["output"],str(Path(td)/"output"))
            p.write_text("data: {database: a, database: b}\n",encoding="utf-8")
            with self.assertRaises(ConfigError):read_yaml(p)
            p.write_text("!!python/object/apply:os.system [echo unsafe]\n",encoding="utf-8")
            with self.assertRaises(ConfigError):read_yaml(p)

    def test_fp32_effective_stage_loss_contract(self):
        base = load_training_config(ROOT/"configs/smoke.yaml")
        for key, value in (("plate", 1e-100), ("eos", 1e100),
                           ("smooth_l1_beta", 1e100), ("thickness_weight", 1e-100)):
            c = deepcopy(base)
            c["loss"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ConfigError, key):
                resolve_stages(c)
        for patch in ({"loss_scale":{"plate":1e-100}}, {"loss_scale":{"eos":1e100}},
                      {"smooth_l1_beta_multiplier":1e100}):
            c = deepcopy(base)
            c["train"]["stages"] = [{"name":"bad","updates":1,"train":patch}]
            with self.subTest(patch=patch), self.assertRaisesRegex(ConfigError, "effective"):
                resolve_stages(c)
        c = deepcopy(base)
        c["loss"]["plate"] = 1e-100
        c["loss"]["thickness_weight"] = 0.0
        c["train"]["stages"] = [{"name":"valid","updates":1,"train":{"loss_scale":{"plate":1e100}}}]
        loss = resolve_stages(c)[0].effective_loss
        self.assertEqual(loss["plate"], 1.0)
        self.assertEqual(loss["thickness_weight"], 0.0)

    def test_fp32_model_constants_and_float64_evaluation(self):
        for patch in ({"gc":{"radius_factor":1e100}},
                      {"structure_encoder":{"continuous_kernel_scales":[1e-100]}},
                      {"prediction_heads":{"thickness":{"init_normalized":1e100}}}):
            with self.subTest(patch=patch), self.assertRaisesRegex(ConfigError, "FP32"):
                resolve_model_config(patch)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"eval.yaml"
            p.write_text(yaml.safe_dump({"evaluation":{"surface_tolerance_ratio":1e-100}}))
            self.assertEqual(load_json_evaluation_config(p)["surface_tolerance_ratio"], 1e-100)
