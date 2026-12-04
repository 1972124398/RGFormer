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

    def test_smoke_paths_and_inference_config(self):
        c=load_training_config(ROOT/"configs/smoke.yaml")
        self.assertEqual(Path(c["data"]["database"]),ROOT/"examples/database/index.sqlite3")
        self.assertEqual(Path(c["train"]["output"]),ROOT/"runs/smoke")
        i=inference_config(c)
        self.assertEqual(set(i),{"model","geometry","data","sampling_seed","compute","amp","infer","runtime"})
        self.assertEqual(set(i["data"]),{"num_points","sampling"})
        self.assertEqual(i["amp"],"fp32")
        self.assertEqual(set(evaluation_config(c)),{"rules","loader"})
        i["model"]["stem"]["tokens"]=99
        self.assertEqual(c["model"]["stem"]["tokens"],16)

    def test_independent_stage_merge(self):
        c=load_training_config(ROOT/"config.yaml")
        c["train"]["stages"]=[
            {"name":"a","updates":3,"data":{"num_points":16},"train":{
                "batch_size":2,"accum_steps":3,"freeze_modules":["stem"],
                "optimizer":{"lr":.001},"loss_scale":{"plate":2}}},
            {"name":"b","updates":1,"train":{"freeze_modules":[]}}
        ]
        stages=resolve_stages(c)
        self.assertEqual(stages[0].draws,18)
        self.assertEqual(stages[0].effective_loss["plate"],2)
        self.assertEqual(stages[1].config["data"]["num_points"],8192)
        self.assertEqual(stages[1].config["train"]["optimizer"]["lr"],.0002)
        self.assertEqual(stages[1].config["train"]["freeze_modules"],[])
        self.assertEqual(stages[1].effective_loss["plate"],1)
        stages[0].config["model"]["stem"]["tokens"]=1
        self.assertEqual(stages[1].config["model"]["stem"]["tokens"],1024)
        stages[0].config["train"]["optimizer"]["betas"][0] = 0.1
        stages[0].config["data"]["sampling"]["grid_resolution"] = 1
        self.assertEqual(stages[1].config["train"]["optimizer"]["betas"], [.9, .999])
        self.assertEqual(stages[1].config["data"]["sampling"]["grid_resolution"], 32)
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
        m,g=resolve_model_config(model,{})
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
        for key,value in [("heads",7),("channels",97),("tokens",2048),("depth",0),("unknown",1)]:
            m=deepcopy(DEFAULT_CONFIG["model"])
            m["encoder"]["stages"][0][key]=value
            with self.subTest(key=key), self.assertRaises(ConfigError):
                resolve_model_config(m,{})
        for patch in [
            {"decoder":{"causal_conv":{"groups":3}}},
            {"structure_encoder":{"continuous_kernel_scales":[]}},
            {"encoder":{"block":{"channel_attention":{"kernel_size":4}}}},
            {"memory":{"fine_source_stage":100}},
            {"stem":{"conv_layers":0}},
            {"gc":{"radius_factor":float("nan")}},
        ]:
            with self.subTest(patch=patch),self.assertRaises(ConfigError):
                resolve_model_config(patch,{})

    def test_explicit_head_dim_and_disabled_stacks(self):
        m=deepcopy(DEFAULT_CONFIG["model"])
        m["encoder"]["stages"][0]["heads"]=7
        m["encoder"]["stages"][0]["global_attention"]={"head_dim":9}
        m["encoder"]["stages"][0]["transition_conv_layers"]=0 # equal capacity
        m["encoder"]["block"]["local_conv_layers"]=0
        m["decoder"]["causal_conv"]["pre_layers"]=0
        resolved,_=resolve_model_config(m,{})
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
        network = RGFormer(m, c["geometry"])
        self.assertGreater(sum(p.numel() for p in network.parameters()), 0)

    def test_sparse_override_and_scalar_rules(self):
        for patch in (
            {"stem": {"gc": {"radius_factor": 0}}},
            {"structure_encoder": {"gc": {"dropout": 1}}},
            {"encoder": {"block": {"gc": {"bottleneck_dim": True}}}},
            {"decoder": {"head_dim": False}},
            {"prediction_heads": {"extent": {"init_normalized": [0.5, 0]}}},
        ):
            with self.subTest(patch=patch), self.assertRaises(ConfigError):
                resolve_model_config(patch, {})
        c = load_training_config(ROOT/"configs/smoke.yaml")
        c["model"]["encoder"]["stages"][1]["transition_conv_layers"] = 0
        with self.assertRaisesRegex(ConfigError, "transition_conv_layers"):
            resolve_model_config(c["model"], c["geometry"])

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
        for floor in (0., -1., float("nan"), float("inf"), 1e-100):
            with self.subTest(floor=floor), self.assertRaises(ConfigError):
                resolve_model_config({}, {"size_floor_normalized": floor})
        for heads in (
            {"extent": {"init_normalized": [0., .3]}},
            {"extent": {"init_normalized": [.6]}},
            {"thickness": {"init_normalized": -1.}},
            {"thickness": {"init_normalized": float("nan")}},
            {"eos": {"bias_init": float("inf")}},
        ):
            with self.subTest(heads=heads), self.assertRaises(ConfigError):
                resolve_model_config({"prediction_heads": heads}, {})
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

    def test_formal_seed_and_ema_ranges(self):
        base = load_training_config(ROOT/"configs/smoke.yaml")
        maximum = (1 << 63) - 1
        for seed in (0, maximum):
            c = deepcopy(base)
            c["train"]["seed"] = c["evaluation"]["seed"] = seed
            resolve_stages(c)
            validate_checkpoint_configs(inference_config(c), evaluation_config(c))
        for seed in (-1, maximum + 1):
            for section in ("train", "evaluation"):
                c = deepcopy(base)
                c[section]["seed"] = seed
                with self.subTest(section=section, seed=seed), self.assertRaisesRegex(ConfigError, "seed"):
                    resolve_stages(c)
            i, e = inference_config(base), evaluation_config(base)
            e["rules"]["seed"] = seed
            with self.assertRaisesRegex(ConfigError, "seed"):
                validate_checkpoint_configs(i, e)
            i, e = inference_config(base), evaluation_config(base)
            i["sampling_seed"] = seed
            with self.assertRaisesRegex(ConfigError, "sampling_seed"):
                validate_checkpoint_configs(i, e)
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)/"eval.yaml"
                p.write_text(yaml.safe_dump({"evaluation":{"seed":seed}}))
                with self.assertRaisesRegex(ConfigError, "seed"):
                    load_json_evaluation_config(p)
        base["train"]["ema"]["decay"] = 1.0
        with self.assertRaisesRegex(ConfigError, "decay"):
            resolve_stages(base)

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
                resolve_model_config(patch, {})
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"eval.yaml"
            p.write_text(yaml.safe_dump({"evaluation":{"surface_tolerance_ratio":1e-100}}))
            self.assertEqual(load_json_evaluation_config(p)["surface_tolerance_ratio"], 1e-100)
