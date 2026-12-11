"""EC-07: real AdamW/EMA math, state transitions and bounded training.

Only fault injection and the not-yet-implemented evaluation callback use
test substitutes. The successful update integration uses the real network,
real bundled data and the formal N+1 loss/backward.
"""
from copy import deepcopy
from pathlib import Path
import math
import shutil
import sqlite3
import tempfile
from contextlib import closing
import random
import unittest
import weakref
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from rgformer.config import MODULE_GROUPS, load_training_config
from rgformer.data import derive_seed
from rgformer.optimization import (METRIC_NAMES, WeightEMA, WindowMetrics,
                                   adamw_window_step, apply_stage_freeze,
                                   configure_adamw, restore_adamw, restore_weight_ema, snapshot_adamw,
                                   stage_learning_rate)
from rgformer.training import (TrainingEngine, _stage_batches,
                               backward_training_sample, seed_model_rng)

ROOT = Path(__file__).resolve().parents[1]


def smoke_config(device="cpu", amp="fp32"):
    base = load_training_config(ROOT / "configs/smoke.yaml")
    base["train"].update(device=device, amp=amp, batch_size=1, accum_steps=1,
                         log_every_updates=1, eval_every_updates=0)
    base["train"]["ema"].update(device=device)
    base["loader"].update(num_workers=0, pin_memory=False)
    base["train"]["stages"] = [{"name": "one", "updates": 1}]
    return base


class SixModules(nn.Module):
    """Small independent optimizer-math fixture, not an RGFormer backend."""
    def __init__(self):
        super().__init__()
        for i, name in enumerate(MODULE_GROUPS):
            module = nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                module.weight.fill_(i / 10 + 1)
            self.add_module(name, module)
        self.register_buffer("floating", torch.tensor([2.0]))
        self.register_buffer("integer", torch.tensor(7, dtype=torch.long))

    def parameter_modules(self):
        return tuple((name, getattr(self, name)) for name in MODULE_GROUPS)

    def forward(self, x):
        for _, module in self.parameter_modules():
            x = module(x)
        return x


class TestOptimization(unittest.TestCase):
    def test_lr_boundaries_and_exact_cosine(self):
        train = smoke_config()["train"]
        train["optimizer"]["lr"] = .02
        train["scheduler"].update(warmup_ratio=0., min_lr_ratio=.1)
        self.assertEqual(stage_learning_rate(1, 1, train), .02)
        for k in range(1, 7):
            want = .002 + .009 * (1 + math.cos(math.pi * (k - 1) / 5))
            self.assertAlmostEqual(stage_learning_rate(6, k, train), want)
        train["scheduler"]["warmup_ratio"] = .4
        for k, expected in enumerate([.01, .02, .0155, .0065, .002], 1):
            self.assertAlmostEqual(stage_learning_rate(5, k, train), expected)
        train["scheduler"]["warmup_ratio"] = 1.
        self.assertAlmostEqual(stage_learning_rate(4, 3, train), .02)
        self.assertAlmostEqual(stage_learning_rate(4, 4, train), .002)
        with self.assertRaises(ValueError):
            stage_learning_rate(4, 0, train)

    def test_cosine_tail_reaches_native_adamw_group_update(self):
        train = smoke_config()["train"]
        train["optimizer"].update(lr=.02, grad_clip=1., weight_decay=0.)
        train["scheduler"].update(warmup_ratio=.05, min_lr_ratio=0.)
        train["module_lr_multipliers"] = {"stem": 2., "decoder": .25}
        n = 10000
        w = min(n-1, round(n*.05))
        k = n-1
        expected_lr = .01 * (1 + math.cos(math.pi * (k-w) / (n-w)))
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            with self.subTest(device=device):
                model = SixModules().to(device)
                apply_stage_freeze(model, ["encoder"])
                with torch.no_grad():
                    for p in model.parameters():
                        p.zero_()
                optimizer = configure_adamw(model, train)
                for p in model.parameters():
                    if p.requires_grad:
                        p.grad = torch.ones_like(p)
                base_lr = stage_learning_rate(n, k, train)
                norm, rates, counts = adamw_window_step(
                    optimizer, sample_count=1, base_lr=base_lr, train=train)
                self.assertEqual(counts, {"grad_tensor_count": 5, "trainable_tensor_count": 5})
                self.assertGreater(norm, 0.)
                self.assertTrue(math.isclose(base_lr, expected_lr, rel_tol=1e-8))
                for name, module in model.parameter_modules():
                    p = module.weight
                    if name == "encoder":
                        self.assertEqual(p.item(), 0.)
                        self.assertNotIn(p, optimizer.state)
                    else:
                        expected_group = expected_lr * train["module_lr_multipliers"].get(name, 1.)
                        self.assertTrue(math.isclose(rates[name], expected_group, rel_tol=1e-8))
                        self.assertLess(p.item(), 0.)
                        self.assertTrue(math.isclose(-p.item(), expected_group, rel_tol=2e-6))
                        self.assertEqual(optimizer.state[p]["step"].item(), 1.)
                self.assertEqual(stage_learning_rate(n, n, train), 0.)

    def test_native_clipping_averages_actual_samples_and_skips_unused_parameters(self):
        # Multiple gradient shapes/groups, an unused trainable parameter and
        # a frozen parameter. Compare each complete window against an
        # independent ordinary mean-gradient reference and native AdamW.
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for batch_size, accum_steps, scale, limit in (
                (1, 1, 1., .3), (1, 4, 1., .3), (2, 2, 1., .3),
                (4, 1, 1., 100.), (3, 2, 1., .7), (2, 2, 0., .3),
            ):
                with self.subTest(device=device, batch_size=batch_size,
                                  accum_steps=accum_steps, scale=scale, limit=limit):
                    model = SixModules()
                    model.stem = nn.Linear(3, 1, bias=False)
                    model = model.to(device)
                    apply_stage_freeze(model, ["decoder"])
                    reference = deepcopy(model)
                    train = smoke_config()["train"]
                    train["optimizer"].update(grad_clip=limit, weight_decay=.02)
                    optimizer = configure_adamw(model, train)
                    ref_optimizer = configure_adamw(reference, train)
                    params = list(model.parameters())
                    ref_params = list(reference.parameters())
                    active = [i for i, p in enumerate(params)
                              if p.requires_grad and i != 2]
                    count = batch_size * accum_steps
                    # Distinct sample gradients; no division by micro-batches
                    # or by the number of parameters is permitted.
                    for micro in range(accum_steps):
                        for slot in range(batch_size):
                            sample = micro * batch_size + slot
                            sum((params[i] * (scale * (sample + i + 1) *
                                 torch.arange(1, params[i].numel() + 1,
                                              device=device).reshape_as(params[i]))).sum()
                                for i in active).backward()
                    storage = [p.grad for p in params]
                    for i in active:
                        p = ref_params[i]
                        p.grad = (scale * ((count + 1) / 2 + i) *
                                  torch.arange(1, p.numel() + 1,
                                               device=device).reshape_as(p))
                    ref_grads = [ref_params[i].grad for i in active]
                    expected_norm = math.sqrt(sum(
                        g.double().square().sum().item() for g in ref_grads))
                    expected_coef = min(1., limit / (expected_norm + 1e-6))
                    before_clip = [g.clone() for g in ref_grads]
                    native = torch.nn.utils.clip_grad_norm_(
                        ref_params, limit, error_if_nonfinite=True)
                    self.assertAlmostEqual(native.item(), expected_norm, places=5)
                    ref_optimizer.step()

                    with patch.object(optimizer, "step", wraps=optimizer.step) as step:
                        norm, _, counts = adamw_window_step(
                            optimizer, sample_count=count,
                            base_lr=train["optimizer"]["lr"], train=train)
                    self.assertEqual(counts, {"grad_tensor_count": len(active),
                                              "trainable_tensor_count": sum(p.requires_grad for p in params)})
                    step.assert_called_once()
                    self.assertEqual(norm, native.item())
                    for i, p, q in zip(range(len(params)), params, ref_params, strict=True):
                        torch.testing.assert_close(p, q)
                        if i not in active:
                            self.assertIsNone(p.grad)
                            self.assertNotIn(p, optimizer.state)
                            continue
                        self.assertIs(p.grad, storage[i])
                        torch.testing.assert_close(p.grad, q.grad)
                        for key in ("exp_avg", "exp_avg_sq", "step"):
                            torch.testing.assert_close(optimizer.state[p][key],
                                                       ref_optimizer.state[q][key])
                    for i, raw in zip(active, before_clip, strict=True):
                        torch.testing.assert_close(params[i].grad, raw * expected_coef)

    def test_native_nonfinite_norm_rejects_even_finite_gradients(self):
        # The finite FP32 entries have a true global L2 greater than FP32
        # max, so the native norm must be nonfinite. Do not recover it in
        # FP64, clip to zero, or step even though all entries are finite.
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            model = SixModules().to(device)
            train = smoke_config()["train"]
            optimizer = configure_adamw(model, train)
            params = list(model.parameters())
            maximum = torch.finfo(torch.float32).max
            for p in params:
                p.grad = torch.full_like(p, maximum)
            before = [p.detach().clone() for p in params]
            with patch.object(optimizer, "step", wraps=optimizer.step) as step:
                with self.assertRaisesRegex(RuntimeError, "non-finite"):
                    adamw_window_step(optimizer, sample_count=1,
                                      base_lr=train["optimizer"]["lr"], train=train)
            step.assert_not_called()
            self.assertFalse(optimizer.state)
            for p, old in zip(params, before, strict=True):
                torch.testing.assert_close(p, old, rtol=0, atol=0)
                self.assertTrue(torch.equal(p.grad, torch.full_like(p, maximum)))

    def test_fixed_groups_include_initially_frozen_and_empty_modules(self):
        model = SixModules()
        model.memory = nn.Identity()
        # The model contains one legal parameterless module. Freezing every
        # other group must not allow an empty training stage to start.
        with self.assertRaisesRegex(RuntimeError, "no trainable parameters"):
            apply_stage_freeze(model, [n for n in MODULE_GROUPS if n != "memory"])

        train = smoke_config()["train"]
        train["optimizer"].update(lr=.01, weight_decay=.2)
        train["module_lr_multipliers"] = {"stem": .5, "decoder": 2., "memory": 0.}
        frozen = model.decoder.weight
        frozen.grad = torch.ones_like(frozen)
        apply_stage_freeze(model, ["decoder"])
        optimizer = configure_adamw(model, train)
        self.assertEqual(tuple(g["name"] for g in optimizer.param_groups), MODULE_GROUPS)
        for group, (name, module) in zip(optimizer.param_groups, model.parameter_modules()):
            self.assertEqual([id(p) for p in group["params"]],
                             [id(p) for p in module.parameters()])
            self.assertEqual(group["lr"], .01 * train["module_lr_multipliers"].get(name, 1.))
        self.assertEqual(optimizer.param_groups[2]["params"], [])
        self.assertIsNone(frozen.grad)
        self.assertFalse(frozen.requires_grad or model.decoder.training)
        before = frozen.detach().clone()
        model(torch.ones(1, 1)).sum().backward()
        self.assertIsNotNone(model.stem.weight.grad)
        self.assertIsNone(frozen.grad)
        adamw_window_step(optimizer, sample_count=1, base_lr=.01, train=train)
        self.assertNotIn(frozen, optimizer.state)
        torch.testing.assert_close(frozen, before, rtol=0, atol=0)

        # The next stage drops the earlier LR overrides. The six native
        # groups and parameters stay in place, including the empty group.
        groups = tuple(optimizer.param_groups)
        apply_stage_freeze(model, [])
        train["module_lr_multipliers"] = {}
        train["optimizer"].update(lr=.003, weight_decay=0.)
        self.assertIs(configure_adamw(model, train, optimizer), optimizer)
        for actual, original in zip(optimizer.param_groups, groups):
            self.assertIs(actual, original)
            self.assertEqual(actual["lr"], .003)
            self.assertEqual(actual["weight_decay"], 0.)
        self.assertTrue(frozen.requires_grad and model.decoder.training)
        model(torch.ones(1, 1)).sum().backward()
        adamw_window_step(optimizer, sample_count=1, base_lr=.003, train=train)
        self.assertEqual(optimizer.state[frozen]["step"].item(), 1.)
        self.assertFalse(torch.equal(frozen, before))

        # Reset while frozen discards moments, not parameter ownership.
        apply_stage_freeze(model, ["decoder"])
        train["optimizer"]["betas"] = [.8, .95]
        reset = configure_adamw(model, train, optimizer, reset=True)
        self.assertIsNot(reset, optimizer)
        self.assertFalse(reset.state)
        self.assertIs(reset.param_groups[4]["params"][0], frozen)
        self.assertIsNone(frozen.grad)
        self.assertFalse(frozen.requires_grad)

    def test_frozen_moments_and_reset(self):
        m = SixModules()
        train = smoke_config()["train"]
        opt = configure_adamw(m, train)
        m(torch.ones(1,1)).sum().backward()
        adamw_window_step(opt, sample_count=1, base_lr=.01, train=train)
        p = m.decoder.weight
        saved_param = p.detach().clone()
        state = opt.state[p]
        saved_moment = state["exp_avg"].clone()
        saved_second_moment = state["exp_avg_sq"].clone()
        apply_stage_freeze(m, ["decoder"])
        self.assertFalse(m.decoder.training)
        self.assertFalse(p.requires_grad)
        self.assertIsNone(p.grad)
        train["optimizer"]["weight_decay"] = .4
        self.assertIs(configure_adamw(m, train, opt), opt)
        self.assertEqual(tuple(g["name"] for g in opt.param_groups), MODULE_GROUPS)
        self.assertTrue(any(q is p for g in opt.param_groups for q in g["params"]))
        m(torch.ones(1,1)).sum().backward()
        self.assertIsNotNone(m.stem.weight.grad)  # upstream of frozen decoder
        self.assertIsNone(p.grad)
        adamw_window_step(opt, sample_count=1, base_lr=.01, train=train)
        torch.testing.assert_close(p, saved_param, rtol=0, atol=0)
        self.assertIs(opt.state[p], state)
        torch.testing.assert_close(state["exp_avg"], saved_moment, rtol=0, atol=0)
        torch.testing.assert_close(state["exp_avg_sq"], saved_second_moment, rtol=0, atol=0)
        self.assertEqual(state["step"].item(), 1)
        apply_stage_freeze(m, [])
        self.assertTrue(m.decoder.training and p.requires_grad)
        self.assertIs(configure_adamw(m, train, opt), opt)
        m(torch.ones(1,1)).sum().backward()
        adamw_window_step(opt, sample_count=1, base_lr=.01, train=train)
        self.assertEqual(state["step"].item(), 2)
        train["optimizer"]["betas"] = [.8, .95]
        with self.assertRaisesRegex(ValueError, "reset_optimizer"):
            configure_adamw(m, train, opt)
        raw = p.detach().clone()
        reset = configure_adamw(m, train, opt, reset=True)
        self.assertIsNot(reset, opt)
        self.assertFalse(reset.state)
        torch.testing.assert_close(p, raw, rtol=0, atol=0)
        self.assertEqual(tuple(reset.param_groups[4]["betas"]), (.8,.95))

    def test_native_adamw_restore_preserves_stage_position_and_next_update(self):
        cfg = smoke_config()
        cfg["train"]["stages"] = [
            {"name": "reset", "updates": 5, "reset_optimizer": True,
             "train": {"freeze_modules": ["decoder"],
                       "optimizer": {"lr": .02, "weight_decay": .1},
                       "module_lr_multipliers": {"stem": .5, "memory": 0.},
                       "scheduler": {"warmup_ratio": .4, "min_lr_ratio": .1}}}]
        stage = TrainingEngine(cfg).stages[0]
        train = stage.config["train"]
        model = SixModules()
        apply_stage_freeze(model, train["freeze_modules"])
        optimizer = configure_adamw(model, train,
                                     base_lr=stage_learning_rate(stage.updates, 1, train))

        def step(m, opt, k):
            (m(torch.tensor([[.1 * k]])) - .3).square().sum().backward()
            result = adamw_window_step(
                opt, sample_count=1, base_lr=stage_learning_rate(stage.updates, k, train),
                train=train)
            opt.zero_grad(set_to_none=True)
            return result

        step(model, optimizer, 1)
        step(model, optimizer, 2)
        saved = snapshot_adamw(optimizer)
        # Native loading must not silently change the fixed AdamW policy.
        for key, value in (("eps", 1e-3), ("maximize", True),
                           ("decoupled_weight_decay", False)):
            incompatible = deepcopy(saved)
            incompatible["param_groups"][0][key] = value
            with self.assertRaisesRegex(ValueError, "saved AdamW"):
                restore_adamw(deepcopy(model), stage, 2, incompatible)
        copy_model = deepcopy(model)
        restored = restore_adamw(copy_model, stage, 2, saved)
        self.assertFalse(copy_model.decoder.training or copy_model.decoder.weight.requires_grad)
        self.assertNotIn(copy_model.decoder.weight, restored.state)
        self.assertEqual(restored.state[copy_model.memory.weight]["step"].item(), 2)
        # The reset flag must not wipe the already-entered stage's native state.
        for k in (3, 4, 5):
            self.assertEqual(step(model, optimizer, k), step(copy_model, restored, k))
            for p, q in zip(model.parameters(), copy_model.parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
                if p in optimizer.state:
                    for key in ("step", "exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(optimizer.state[p][key],
                                                   restored.state[q][key], rtol=0, atol=0)
        self.assertEqual(restored.param_groups[0]["lr"], .02 * .1 * .5)
        self.assertEqual(restored.state[copy_model.stem.weight]["step"].item(), 5)

    def test_weight_ema_warmup_global_cadence_and_buffers(self):
        m = SixModules()
        cfg = dict(enabled=True, device="cpu", decay=.75, update_every=3, warmup_steps=2)
        ema = WeightEMA(m, cfg)
        initial = ema.snapshot()
        previous = initial["stem.weight"].item()
        expected_buffer = 2.
        expected_int = 7
        for k in range(1,7):
            with torch.no_grad():
                m.stem.weight.fill_(10+k)
                m.floating.fill_(20+k)
                m.integer.fill_(30+k)
            scheduled = k <= 2 or k % 3 == 0
            if k <= 2:
                previous, expected_buffer, expected_int = 10+k,20+k,30+k
            elif scheduled:
                previous = .75 * previous + .25 * (10+k)
                expected_buffer = .75 * expected_buffer + .25 * (20+k)
                expected_int = 30+k
            self.assertEqual(ema.update(m,k), scheduled)
            shadow = ema.state_dict()
            self.assertAlmostEqual(shadow["stem.weight"].item(),previous)
            self.assertAlmostEqual(shadow["floating"].item(),expected_buffer)
            self.assertEqual(shadow["integer"].item(),expected_int)
            self.assertEqual(shadow["integer"].dtype,torch.long)
        self.assertEqual(initial["stem.weight"].item(),1.)
        snap = ema.snapshot()
        snap["stem.weight"].zero_()
        self.assertAlmostEqual(ema.state_dict()["stem.weight"].item(),previous)
        self.assertFalse(ema.state_dict()["stem.weight"].requires_grad)
        with self.assertRaises(ValueError):
            ema.update(m,6)

    def test_weight_ema_restore_exact_cadence_and_independent_storage(self):
        config = dict(enabled=True, device="cpu", decay=.75, warmup_steps=2,
                      update_every=3)
        for boundary in (1, 3, 4):
            with self.subTest(boundary=boundary):
                model = SixModules()
                ema = WeightEMA(model, config)
                def change_raw(m, k):
                    with torch.no_grad():
                        m.stem.weight.fill_(10+k)
                        m.floating.fill_(20+k)
                        m.integer.fill_(30+k)
                for k in range(1, boundary+1):
                    change_raw(model, k)
                    ema.update(model, k)
                saved = ema.capture_training_state()
                restored_model = deepcopy(model)
                rng = torch.get_rng_state().clone()
                restored = restore_weight_ema(restored_model, config, boundary, saved)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(restored.last_update, boundary)
                for name, value in ema.state_dict().items():
                    target = restored.state_dict()[name]
                    torch.testing.assert_close(target, value, rtol=0, atol=0)
                    self.assertNotEqual(target.data_ptr(), saved["shadow"][name].data_ptr())
                saved["shadow"]["stem.weight"].zero_()
                saved["policy"]["decay"] = .1
                self.assertEqual(restored.decay, .75)
                for k in range(boundary+1, 8):
                    change_raw(model, k)
                    change_raw(restored_model, k)
                    self.assertEqual(ema.update(model, k), restored.update(restored_model, k))
                    self.assertEqual(restored.last_update, k)
                    for name, value in ema.state_dict().items():
                        torch.testing.assert_close(restored.state_dict()[name],
                                                   value, rtol=0, atol=0)

    def test_weight_ema_restore_rejects_missing_or_incompatible_state(self):
        model = SixModules()
        config = dict(enabled=True, device="cpu", decay=.75, warmup_steps=1,
                      update_every=3)
        ema = WeightEMA(model, config)
        ema.update(model, 1)
        saved = ema.capture_training_state()
        disabled = {**config, "enabled": False}
        self.assertIsNone(restore_weight_ema(model, disabled, 1, None))
        for cfg, count, state in (
                (disabled, 1, saved), (config, 1, None), (config, 2, saved),
                ({**config, "decay": .5}, 1, saved),
                ({**config, "warmup_steps": 2}, 1, saved),
                ({**config, "update_every": 2}, 1, saved)):
            with self.subTest(cfg=cfg, count=count), self.assertRaises(ValueError):
                restore_weight_ema(model, cfg, count, state)
        for defect in ("key", "shape", "dtype", "grad"):
            bad = deepcopy(saved)
            shadow = bad["shadow"]
            if defect == "key":
                shadow.pop("integer")
            elif defect == "shape":
                shadow["integer"] = torch.tensor([1, 2])
            elif defect == "dtype":
                shadow["integer"] = shadow["integer"].float()
            else:
                shadow["stem.weight"].requires_grad_()
            with self.subTest(defect=defect), self.assertRaises((ValueError, RuntimeError)):
                restore_weight_ema(model, config, 1, bad)
        for name, value in ema.state_dict().items():
            torch.testing.assert_close(value, saved["shadow"][name], rtol=0, atol=0)

    def test_weight_ema_constant_state_and_convex_blend(self):
        # Ordinary positive, negative, zero and sign-changing parameters.
        # Identical raw/shadow (including a frozen parameter) must not drift.
        for decay in (.999, .99, .75, .5, .125):
            with self.subTest(decay=decay):
                m = nn.Module()
                before = torch.tensor([.1, -.1, 0., 1., -2., 3.])
                after = torch.tensor([.1001, -.1001, 1., 0., 2., -3.])
                m.register_parameter("weight", nn.Parameter(before.clone()))
                m.register_parameter("frozen", nn.Parameter(before.clone(), requires_grad=False))
                m.register_buffer("floating", before.clone())
                m.register_buffer("integer", torch.tensor(7))
                ema = WeightEMA(m, dict(enabled=True, device="cpu", decay=decay,
                                        warmup_steps=0, update_every=1))
                initial = ema.snapshot()
                borrowed = ema.state_dict()["weight"]
                previous = before.double()
                for step in range(1, 5):
                    raw = after if step % 2 else before
                    with torch.no_grad():
                        m.weight.copy_(raw)
                        m.floating.copy_(raw)
                        m.integer.fill_(step)
                    self.assertTrue(ema.update(m, step))
                    expected = decay * previous + (1. - decay) * raw.double()
                    state = ema.state_dict()
                    for name in ("weight", "floating"):
                        torch.testing.assert_close(state[name], expected.float(),
                                                   rtol=2e-6, atol=2e-7)
                        self.assertFalse(state[name].requires_grad)
                        self.assertIsNone(state[name].grad_fn)
                    torch.testing.assert_close(state["frozen"], initial["frozen"],
                                               rtol=0, atol=0)
                    torch.testing.assert_close(m.weight.detach(), raw, rtol=0, atol=0)
                    self.assertIs(state["weight"], borrowed)
                    self.assertEqual(state["integer"].item(), step)
                    previous = state["weight"].double()
                self.assertEqual(ema.last_update, 4)

    def _exercise_ema_devices(self, raw_device, ema_device):
        # Exercise the actual public state path, including differently
        # typed buffers, a strided parameter, an empty buffer, independent
        # storage, warmup and a skipped global update.
        m = nn.Module()
        values = torch.linspace(-1., 1., 24, device=raw_device).reshape(4, 6).t()
        m.register_parameter("weight", nn.Parameter(values))
        m.register_buffer("floating64", torch.tensor([.2, -.3], device=raw_device,
                                                      dtype=torch.float64))
        m.register_buffer("floating16", torch.tensor([.25, -.5], device=raw_device,
                                                      dtype=torch.bfloat16))
        m.register_buffer("integer", torch.tensor([1, 2], device=raw_device))
        m.register_buffer("flag", torch.tensor(True, device=raw_device))
        m.register_buffer("empty", torch.empty(0, device=raw_device))
        self.assertFalse(m.weight.is_contiguous())
        for decay in (.999, .0):
            with self.subTest(raw=raw_device, ema=ema_device, decay=decay):
                ema = WeightEMA(m, dict(enabled=True, device=ema_device, decay=decay,
                                        warmup_steps=1, update_every=3))
                initial = ema.snapshot()
                state = ema.state_dict()
                for name, value in m.state_dict().items():
                    target = state[name]
                    self.assertEqual(target.device, torch.device(ema_device))
                    self.assertEqual(target.dtype,
                                     torch.float32 if value.is_floating_point() else value.dtype)
                    torch.testing.assert_close(target.cpu(), value.detach().cpu().to(target.dtype),
                                               rtol=0, atol=0)
                    if value.numel() and target.device == value.device:
                        self.assertNotEqual(target.untyped_storage().data_ptr(),
                                            value.untyped_storage().data_ptr())
                previous = initial
                for step in range(1, 5):
                    with torch.no_grad():
                        m.weight.add_(.2)
                        m.floating64.mul_(-.5)
                        m.floating16.add_(.125)
                        m.integer.add_(1)
                        m.flag.logical_not_()
                    raw = {name: value.detach().cpu().clone()
                           for name, value in m.state_dict().items()}
                    scheduled = step == 1 or step % 3 == 0
                    # The EMA update must stay detached even with caller
                    # autocast/grad enabled and lower-precision raw buffers.
                    with torch.autocast(device_type=torch.device(ema_device).type,
                                        dtype=torch.bfloat16,
                                        enabled=torch.device(ema_device).type == "cpu"):
                        self.assertEqual(ema.update(m, step), scheduled)
                    self.assertEqual(ema.last_update, step)
                    now = ema.snapshot()
                    for name, target in state.items():
                        value = raw[name].to(target.dtype)
                        if not scheduled:
                            expected = previous[name]
                        elif step == 1 or decay == 0. or not value.is_floating_point():
                            expected = value
                        else:
                            expected = (decay * previous[name].double()
                                        + (1. - decay) * value.double()).float()
                        blended = scheduled and step != 1 and decay != 0. and value.is_floating_point()
                        torch.testing.assert_close(now[name], expected,
                                                   rtol=2e-6 if blended else 0,
                                                   atol=2e-7 if blended else 0)
                        torch.testing.assert_close(m.state_dict()[name].cpu(), raw[name],
                                                   rtol=0, atol=0)
                        self.assertIs(ema.state_dict()[name], target)
                        self.assertFalse(target.requires_grad)
                        self.assertIsNone(target.grad_fn)
                    # Snapshots and dictionary containers are independent.
                    snap = ema.snapshot(ema_device)
                    snap["weight"].zero_()
                    ema.state_dict().pop("weight")
                    torch.testing.assert_close(ema.state_dict()["weight"].cpu(),
                                               now["weight"], rtol=0, atol=0)
                    previous = now

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_weight_ema_independent_device(self):
        self._exercise_ema_devices("cuda:0", "cpu")
        self._exercise_ema_devices("cpu", "cuda:0")
        self._exercise_ema_devices("cuda:0", "cuda:0")

    def test_weight_ema_disabled(self):
        cfg = smoke_config()
        cfg["train"]["ema"]["enabled"] = False
        with self.assertRaisesRegex(ValueError, "disabled"):
            WeightEMA(SixModules(), cfg["train"]["ema"])
        engine = TrainingEngine(cfg)
        # Real training must bypass shadow allocation entirely.
        with patch("rgformer.training.WeightEMA",
                   side_effect=AssertionError("disabled EMA was allocated")):
            engine.run(on_evaluation=lambda *a: None)
        self.assertIsNone(engine.ema)
        self.assertEqual(engine.progress.global_update, 1)
        self.assertEqual(engine.capture_training_ema_state(),
                         {"global_update": 1, "ema": None})

    def test_metrics_equal_per_sample_and_rng_seed(self):
        stats = WindowMetrics()
        rows = [{name: torch.tensor(v + j) for j, name in enumerate(METRIC_NAMES)}
                for v in [1., 4., 4., 10.]]
        for row in rows:
            stats.add(row)
        self.assertEqual(stats.count, 4)
        self.assertEqual(stats.mean(), {name: 4.75 + j for j, name in enumerate(METRIC_NAMES)})
        self.assertTrue(all(not v.requires_grad for row in rows for v in row.values()))
        # Real ratios can exceed finite FP32 even for valid positive FP32
        # dimensions. Keep the mixed row and window reduction in FP64.
        wide = WindowMetrics()
        for value in (1e60, 3e60):
            wide.add(dict(rows[0], thickness_mae_relative=torch.tensor(value, dtype=torch.float64)))
        self.assertTrue(math.isclose(wide.mean()["thickness_mae_relative"], 2e60))
        invalid = WindowMetrics()
        with self.assertRaisesRegex(RuntimeError, "empty accumulation window"):
            invalid.mean()
        invalid.add(dict(rows[0], loss=torch.tensor(float("nan"))))
        with self.assertRaisesRegex(FloatingPointError, "non-finite window"):
            invalid.mean()
        seed = (1<<63)-1
        seed_model_rng(seed)
        first = (random.random(), np.random.rand(), torch.rand(4))
        seed_model_rng(seed)
        self.assertEqual(first[:2],(random.random(),np.random.rand()))
        torch.testing.assert_close(first[2],torch.rand(4),rtol=0,atol=0)


class TestTrainingEngine(unittest.TestCase):
    def test_metadata_h0_rejected_even_with_explicit_head_init(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = smoke_config()
            database = Path(td)/"database"
            shutil.copytree(ROOT/"examples/database", database)
            index = database/"index.sqlite3"
            with closing(sqlite3.connect(index)) as conn:
                with conn:
                    conn.execute("UPDATE metadata SET thickness_median_normalized=?", (1e100,))
            cfg["data"]["database"] = str(index)
            cfg["model"]["prediction_heads"]["thickness"]["init_normalized"] = .03
            engine = TrainingEngine(cfg)
            with self.assertRaisesRegex(ValueError, "database metadata h0.*FP32"):
                engine.run(on_evaluation=lambda *args: self.fail("evaluation must not run"))
            self.assertIsNone(engine.model)
            self.assertEqual(engine.progress.global_update, 0)

    def test_real_stage_cannot_adopt_replacement_snapshot(self):
        from rgformer.data import SnapshotIdentityError
        with tempfile.TemporaryDirectory() as td:
            cfg = smoke_config()
            database = Path(td) / "database"
            shutil.copytree(ROOT / "examples/database", database)
            index = database / "index.sqlite3"
            cfg["data"]["database"] = str(index)
            cfg["train"]["stages"] = [
                {"name": "first", "updates": 1},
                {"name": "second", "updates": 1},
            ]
            engine = TrainingEngine(cfg)
            completed = []

            def on_event(event):
                if event["event"] == "stage_complete" and event["stage_index"] == 0:
                    # Stage one really trained and closed its loader/index.
                    # Publish new metadata at exactly the connection boundary.
                    with closing(sqlite3.connect(index)) as con, con:
                        con.execute("UPDATE metadata SET database_id=?, "
                                    "thickness_median_normalized=?", ("replacement", .125))

            with self.assertRaisesRegex(SnapshotIdentityError, "snapshot metadata changed"):
                engine.run(on_evaluation=lambda e, rec: completed.append(rec.global_update),
                           on_event=on_event)
            self.assertEqual(completed, [1])
            self.assertEqual(engine.status, "failed")
            self.assertEqual(engine.progress.global_update, 1)
            self.assertEqual(engine.progress.global_draws, 1)
            self.assertEqual(engine.progress.global_backward_samples, 1)
            self.assertEqual(engine.progress.stage_index, 1)
            self.assertEqual(engine.progress.stage_update, 0)
            self.assertEqual(engine.ema.last_update, 1)
            self.assertAlmostEqual(engine.h0, .02)
            self.assertTrue(all(p.grad is None for p in engine.model.parameters()))
            self.assertIsNone(engine.index._connection)

    def test_real_multistage_updates(self):
        cfg = smoke_config()
        cfg["train"]["ema"].update(decay=.5, warmup_steps=1, update_every=2)
        cfg["train"]["stages"] = [
            {"name":"first","updates":1,"train":{"batch_size":2,"accum_steps":2}},
            {"name":"frozen","updates":2,
             "compute":{"matmul_precision":"high", "attention_query_chunk":4, "stem_point_chunk":32},
             "train":{"freeze_modules":["decoder"],"eval_every_updates":1,
                      "checkpoint":{"decoder":False},
                      "optimizer":{"lr":.0001,"weight_decay":.02},
                      "module_lr_multipliers":{"stem":.25},
                      "scheduler":{"warmup_ratio":0.,"min_lr_ratio":.2}}},
            {"name":"reset","updates":1,"reset_optimizer":True,
             "train":{"optimizer":{"betas":[.8,.95]},"amp":"bf16"}}
        ]
        original = deepcopy(cfg)
        engine = TrainingEngine(cfg)
        events, evals, draws, model_ids, opts = [], [], [], [], []
        snapshots, ema_ids, parameter_ids = [], [], []
        def on_event(event):
            events.append(event)
            if event["event"] == "stage_start":
                model_ids.append(id(engine.model))
                ema_ids.append(id(engine.ema))
                parameter_ids.append(tuple(id(p) for p in engine.model.parameters()))
                opts.append(engine.optimizer)
                stage_cfg = engine.stage.config
                self.assertEqual(engine.model.runtime_settings(), {
                    "compute": stage_cfg["compute"],
                    "checkpoint": stage_cfg["train"]["checkpoint"],
                })
                self.assertEqual(torch.get_float32_matmul_precision(),
                                 stage_cfg["compute"]["matmul_precision"])
                self.assertEqual(event["config"], stage_cfg)
                self.assertEqual(event["execution"]["device"], str(engine.device))
                self.assertEqual(event["execution"]["amp"], stage_cfg["train"]["amp"])
                self.assertEqual(event["execution"]["matmul_precision"],
                                 torch.get_float32_matmul_precision())
                self.assertEqual(event["optimizer_action"],
                                 ("created", "inherited", "reset")[engine.stage.index])
                self.assertEqual(event["samples_per_update"],
                                 stage_cfg["train"]["batch_size"] * stage_cfg["train"]["accum_steps"])
                # Public stage snapshots must not affect the active or future stage.
                stage_cfg["train"]["seed"] += 1
                self.assertNotEqual(engine.stage.config["train"]["seed"], stage_cfg["train"]["seed"])
                exposed = engine.stages
                exposed[-1].config["model"]["stem"]["tokens"] += 1
                self.assertNotEqual(engine.stages[-1].config["model"]["stem"]["tokens"],
                                    exposed[-1].config["model"]["stem"]["tokens"])
                self.assertEqual(tuple(g["name"] for g in engine.optimizer.param_groups), MODULE_GROUPS)
                train = stage_cfg["train"]
                first_lr = stage_learning_rate(engine.stage.updates, 1, train)
                self.assertEqual(event["module_lrs_at_setup"], {
                    name: first_lr * train["module_lr_multipliers"].get(name, 1.)
                    for name in MODULE_GROUPS})
                with self.assertRaisesRegex(RuntimeError, "completed update"):
                    engine.capture_training_optimizer_state()
                with self.assertRaisesRegex(RuntimeError, "completed update"):
                    engine.capture_training_ema_state()
                with self.assertRaisesRegex(RuntimeError, "once in order"):
                    engine._begin_stage(engine.stage)
                if engine.stage.index == 0:
                    with self.assertRaisesRegex(RuntimeError, "budget"):
                        engine._begin_stage(engine.stages[1])
                if engine.stage.index == 2:
                    self.assertFalse(engine.optimizer.state)
                    self.assertTrue(engine.model.decoder.training)
                    self.assertEqual(engine.model.runtime_settings()["compute"], cfg["compute"])
        def evaluate_boundary(e, record):
            # Test-only integration boundary. No fabricated evaluation/checkpoint.
            self.assertTrue(all(p.grad is None for p in e.model.parameters()))
            self.assertEqual(record.global_update,e.ema.last_update)
            self.assertEqual(record.stage_update,e.progress.stage_update)
            ema_state = e.capture_training_ema_state()
            self.assertEqual(ema_state["global_update"], record.global_update)
            restored_ema = restore_weight_ema(
                e.model, cfg["train"]["ema"], record.global_update, ema_state["ema"])
            for name, value in e.ema.state_dict().items():
                torch.testing.assert_close(restored_ema.state_dict()[name], value,
                                           rtol=0, atol=0)
            from rgformer.data import TrainingDrawCursor, RandomBatchSampler
            saved = e.capture_training_random_state()
            if record.stage_update == e.stage.updates:
                # A direct caller cannot read even one extra batch after
                # exhaustion, and the completed snapshot remains valid.
                def extra_batch():
                    self.fail("exhausted stage consumed training data")
                    yield
                with self.assertRaises(ValueError):
                    e._window(extra_batch())
                opt_state = e.capture_training_optimizer_state()
                self.assertEqual(opt_state["progress"]["global_update"], record.global_update)
                self.assertEqual(opt_state["progress"]["stage_update"], record.stage_update)
                for group in opt_state["optimizer"]["param_groups"]:
                    self.assertEqual(group["lr"], record.module_lrs[group["name"]])
                for values in opt_state["optimizer"]["state"].values():
                    for value in values.values():
                        if isinstance(value, torch.Tensor):
                            self.assertEqual(value.device.type, "cpu")
                            self.assertFalse(value.requires_grad)
            self.assertEqual(saved["global_update"], record.global_update)
            self.assertEqual(saved["stage_update"], record.stage_update)
            self.assertEqual(saved["database_id"], e.index.metadata.database_id)
            restored = TrainingDrawCursor.from_state(saved["train_draw"])
            stage = e.stage
            train = stage.config["train"]
            self.assertEqual(restored.consumed_batches, record.stage_micro_batches)
            native = torch.Generator(device="cpu").manual_seed(restored.draw_seed)
            expected = [torch.randint(0, len(e.index), (train["batch_size"],),
                                       generator=native, device="cpu").tolist()
                        for _ in range(stage.micro_batches)]
            remaining = RandomBatchSampler(
                len(e.index), train["batch_size"], train["accum_steps"],
                stage.updates, train["seed"], stage.index, draw_cursor=restored)
            self.assertEqual(list(remaining), expected[record.stage_micro_batches:])
            p = next(e.model.decoder.parameters())
            state = e.optimizer.state[p]
            # This parameter must have a gradient in ordinary non-frozen updates.
            self.assertIn("exp_avg",state)
            raw = p.detach().cpu().clone()
            shadow_name = next(n for n,q in e.model.named_parameters() if q is p)
            ema = e.ema.state_dict()[shadow_name].cpu().clone()
            snapshots.append((raw,ema,state["exp_avg"].cpu().clone(),state["step"].item()))
            evals.append((record.stage, record.stage_update, record.global_update))
            self.assertTrue(all(math.isfinite(v) for v in record.metrics.values()))
            if record.stage == "frozen":
                self.assertFalse(e.model.decoder.training)
                self.assertFalse(p.requires_grad)
                self.assertEqual(record.module_lrs["stem"],record.base_lr*.25)
            if record.stage == "reset":
                self.assertTrue(p.requires_grad and e.model.decoder.training)
                self.assertEqual(record.module_lrs["stem"],record.base_lr)
        def observed(model,sample,**kwargs):
            draws.append(sample["sample_index"])
            return backward_training_sample(model,sample,**kwargs)
        old_precision = torch.get_float32_matmul_precision()
        with patch("rgformer.training.backward_training_sample", side_effect=observed):
            self.assertIs(engine.run(on_evaluation=evaluate_boundary,on_event=on_event),engine)
        self.assertEqual(engine.status,"completed")
        self.assertEqual(cfg,original)
        self.assertEqual(len(set(model_ids)),1)
        self.assertEqual(len(set(ema_ids)),1)
        self.assertEqual(len(set(parameter_ids)),1)
        self.assertIs(opts[0],opts[1])
        self.assertIsNot(opts[1],opts[2])
        self.assertEqual(evals,[("first",1,1),("frozen",1,2),("frozen",2,3),("reset",1,4)])
        expected=[]
        for stage in engine.stages:
            t=stage.config["train"]
            g=torch.Generator().manual_seed(derive_seed(t["seed"],f"train_draw/stage/{stage.index}"))
            for _ in range(stage.updates*t["accum_steps"]):
                expected.extend(torch.randint(0,5,(t["batch_size"],),generator=g).tolist())
        self.assertEqual(draws,expected)
        self.assertEqual(engine.progress.global_update,4)
        self.assertEqual(engine.progress.global_micro_batches,5)
        self.assertEqual(engine.progress.global_draws,7)
        self.assertEqual(engine.progress.global_backward_samples,7)
        self.assertEqual(engine.evaluation_source["actual_count"],5)
        self.assertEqual(engine.evaluation_source["source_kind"], "training_internal")
        self.assertIs(engine.evaluation_index, engine.index)
        self.assertAlmostEqual(engine.h0,.02)
        torch.testing.assert_close(snapshots[0][0],snapshots[0][1],rtol=0,atol=0)
        for i in (1,2):
            torch.testing.assert_close(snapshots[i][0],snapshots[0][0],rtol=0,atol=0)
            torch.testing.assert_close(snapshots[i][2],snapshots[0][2],rtol=0,atol=0)
            self.assertEqual(snapshots[i][3],snapshots[0][3])
        torch.testing.assert_close(snapshots[2][1],snapshots[1][1],rtol=0,atol=0)
        torch.testing.assert_close(snapshots[3][1],.5*snapshots[2][1]+.5*snapshots[3][0])
        self.assertEqual(snapshots[3][3],1)
        self.assertEqual(torch.get_float32_matmul_precision(),old_precision)
        updates=[x for x in events if x["event"]=="update"]
        self.assertEqual([x["window_samples"] for x in updates],[4,1,1,1])
        self.assertEqual([x["window_micro_batches"] for x in updates], [2,1,1,1])
        self.assertEqual([x["stage_update"] for x in updates], [1,1,2,1])
        self.assertEqual([x["global_draws"] for x in updates], [4,5,6,7])
        self.assertEqual([x["stage_draws"] for x in updates], [4,1,2,1])
        self.assertEqual([x["global_micro_batches"] for x in updates], [2,3,4,5])
        self.assertEqual([x["stage_micro_batches"] for x in updates], [2,1,2,1])
        self.assertEqual([x["base_lr"] for x in updates],
                         [cfg["train"]["optimizer"]["lr"], .0001, .0001 * .2,
                          cfg["train"]["optimizer"]["lr"]])
        self.assertLess(len(set(draws)), len(draws))  # 7 draws from 5 records
        self.assertEqual([x["ema_updated"] for x in updates],[True,True,False,True])
        self.assertEqual(len([x for x in events if x["event"]=="stage_complete"]),3)
        self.assertEqual(events[-1]["event"],"run_complete")
        with self.assertRaisesRegex(RuntimeError,"single-use"):
            engine.run(on_evaluation=evaluate_boundary)

    def test_real_accumulation_is_independent_of_micro_batch_partition(self):
        for amp in ("fp32", "bf16"):
            with self.subTest(amp=amp):
                runs = []
                for batch_size, accum_steps in ((2, 1), (1, 2)):
                    cfg = smoke_config(amp=amp)
                    cfg["train"].update(batch_size=batch_size, accum_steps=accum_steps)
                    cfg["train"]["optimizer"]["grad_clip"] = .05
                    engine = TrainingEngine(cfg)
                    events, draws, shapes = [], [], []

                    def observed(model, sample, **kwargs):
                        draws.append(sample["sample_index"])
                        shapes.append((len(sample["xyz"]),
                                       sample["target_plates"]["center"].shape[0]))
                        return backward_training_sample(model, sample, **kwargs)

                    with patch("rgformer.training.backward_training_sample",
                               side_effect=observed):
                        engine.run(on_evaluation=lambda *a: None, on_event=events.append)
                    record, = [e for e in events if e["event"] == "update"]
                    self.assertEqual(record["window_samples"], 2)
                    self.assertEqual(record["window_micro_batches"], accum_steps)
                    self.assertEqual(record["window_input_points"], sum(x for x, _ in shapes))
                    self.assertEqual(record["window_reference_plates"], sum(n for _, n in shapes))
                    self.assertEqual(record["window_max_input_points"], max(x for x, _ in shapes))
                    self.assertEqual(record["window_max_reference_plates"], max(n for _, n in shapes))
                    self.assertGreaterEqual(record["window_seconds"], record["window_data_wait_seconds"])
                    self.assertGreaterEqual(record["window_data_wait_seconds"], 0.)
                    self.assertEqual(engine.progress.global_update, 1)
                    self.assertEqual(engine.progress.global_backward_samples, 2)
                    self.assertEqual(engine.ema.last_update, 1)
                    self.assertGreater(record["grad_norm"], .05)
                    self.assertTrue(all(p.grad is None for p in engine.model.parameters()))
                    runs.append((engine, record, draws))

                (first, one, draws1), (second, two, draws2) = runs
                self.assertEqual(draws1, draws2)
                self.assertAlmostEqual(one["grad_norm"], two["grad_norm"], places=6)
                for name in METRIC_NAMES:
                    self.assertAlmostEqual(one["metrics"][name], two["metrics"][name], places=6)
                for (name, p), (other, q) in zip(first.model.named_parameters(),
                                                second.model.named_parameters(), strict=True):
                    self.assertEqual(name, other)
                    torch.testing.assert_close(p, q)
                    self.assertEqual(p in first.optimizer.state, q in second.optimizer.state)
                    if p in first.optimizer.state:
                        for key in ("exp_avg", "exp_avg_sq", "step"):
                            torch.testing.assert_close(first.optimizer.state[p][key],
                                                       second.optimizer.state[q][key])
                for name, value in first.ema.state_dict().items():
                    torch.testing.assert_close(value, second.ema.state_dict()[name])

    def test_real_default_decay_frozen_then_unfrozen_ema(self):
        # Real bundled database, N+1 loss, optimizer steps and stage boundary.
        # The initially frozen Stem must not move in the EMA solely because
        # other modules train; after unfreezing it must follow the same EMA.
        cfg = smoke_config()
        cfg["train"]["ema"].update(decay=.999, warmup_steps=0, update_every=1)
        cfg["train"]["stages"] = [
            {"name": "frozen", "updates": 2,
             "train": {"freeze_modules": ["stem"], "eval_every_updates": 1}},
            {"name": "unfrozen", "updates": 1, "train": {"amp": "bf16"}},
        ]
        engine = TrainingEngine(cfg)
        initial = {}
        previous = {}
        frozen_names = []
        seen = []

        def on_event(event):
            if event["event"] == "stage_start" and event["stage_index"] == 0:
                initial.update(engine.ema.snapshot())
                previous.update(initial)
                frozen_names.extend("stem." + n for n, _ in engine.model.stem.named_parameters())
                self.assertTrue(frozen_names)

        def on_evaluation(e, record):
            self.assertEqual(e.ema.last_update, record.global_update)
            shadow = e.ema.snapshot()
            raw = e.model.state_dict()
            self.assertTrue(all(p.grad is None for p in e.model.parameters()))
            # An independently evaluated convex expression in FP64 is used
            # only for comparison, not by the production EMA implementation.
            for name, value in shadow.items():
                if not value.is_floating_point():
                    torch.testing.assert_close(value, raw[name], rtol=0, atol=0)
                    continue
                old, src = previous[name].double(), raw[name].detach().double()
                expected = .999 * old + .001 * src
                bound = 4 * torch.finfo(torch.float32).eps * (.999 * old.abs() + .001 * src.abs())
                self.assertTrue(((value.double() - expected).abs() <= bound + 1e-45).all(), name)
            if record.stage == "frozen":
                for name in frozen_names:
                    torch.testing.assert_close(raw[name], initial[name], rtol=0, atol=0)
                    torch.testing.assert_close(shadow[name], initial[name], rtol=0, atol=0)
            else:
                self.assertTrue(any(not torch.equal(raw[n], initial[n]) for n in frozen_names))
                self.assertTrue(any(not torch.equal(shadow[n], initial[n]) for n in frozen_names))
            self.assertTrue(any(not torch.equal(shadow[n], initial[n]) for n in shadow
                                if n not in frozen_names and shadow[n].is_floating_point()))
            previous.update(shadow)
            seen.append((record.stage, record.global_update))

        engine.run(on_evaluation=on_evaluation, on_event=on_event)
        self.assertEqual(engine.status, "completed")
        self.assertEqual(seen, [("frozen", 1), ("frozen", 2), ("unfrozen", 3)])
        self.assertEqual(engine.progress.global_update, 3)

    def test_invalid_global_position_stops_before_next_draw(self):
        cfg = smoke_config()
        cfg["train"]["ema"]["enabled"] = False
        cfg["train"]["stages"] = [
            {"name": "first", "updates": 1},
            {"name": "second", "updates": 1},
        ]
        engine = TrainingEngine(cfg)
        evaluated, events = [], []

        def observe(event):
            events.append(event)
            if event["event"] == "stage_start" and event["stage_index"] == 1:
                # A local zero position alone does not establish a valid run
                # boundary; this must fail even without a Weight EMA clock.
                engine.progress.global_micro_batches += 1

        with self.assertRaisesRegex(RuntimeError, "global progress"):
            engine.run(on_evaluation=lambda e, r: evaluated.append(r.global_update),
                       on_event=observe)
        self.assertEqual(evaluated, [1])
        self.assertEqual(engine.progress.global_update, 1)
        self.assertEqual(engine.progress.stage_draws, 0)
        self.assertEqual(engine._draw_cursor.consumed_batches, 0)
        self.assertEqual(events[-1]["event"], "run_failed")

    def test_final_evaluation_must_restore_active_stage_modes(self):
        cfg = smoke_config()
        cfg["train"]["freeze_modules"] = ["decoder"]
        engine = TrainingEngine(cfg)
        events = []

        def evaluate(e, record):
            self.assertFalse(e.model.decoder.training)
            # Simulate an evaluator that returns without restoring frozen
            # modes. Stage end must not hide this behind a fresh setup.
            e.model.train()

        with self.assertRaisesRegex(RuntimeError, "module modes"):
            engine.run(on_evaluation=evaluate, on_event=events.append)
        self.assertEqual(engine.progress.global_update, 1)
        self.assertEqual(engine.ema.last_update, 1)
        self.assertEqual(events[-1]["event"], "run_failed")
        self.assertFalse(any(e["event"] in ("stage_complete", "run_complete")
                             for e in events))

    def test_failed_window_never_steps_or_replaces_sample(self):
        cfg=smoke_config()
        cfg["train"]["accum_steps"]=2
        engine=TrainingEngine(cfg)
        calls,events,evals=[],[],[]
        def fail_second(model,sample,**kwargs):
            calls.append(sample["sample_index"])
            if len(calls)==2:
                raise ValueError("injected second-sample failure")
            return backward_training_sample(model,sample,**kwargs)
        with patch("rgformer.training.backward_training_sample",side_effect=fail_second):
            with self.assertRaisesRegex(ValueError,"second-sample"):
                engine.run(on_evaluation=lambda *a:evals.append(a),on_event=events.append)
        self.assertEqual(engine.status,"failed")
        self.assertEqual(len(calls),2)
        self.assertEqual(engine.progress.global_draws,2)
        self.assertEqual(engine.progress.global_backward_samples,1)
        self.assertEqual(engine.progress.global_update,0)
        self.assertFalse(engine.optimizer.state)
        self.assertEqual(engine.ema.last_update,0)
        self.assertFalse(evals)
        self.assertTrue(all(p.grad is None for p in engine.model.parameters()))
        self.assertEqual(events[-1]["event"],"run_failed")

    def test_direct_window_cancel_releases_failed_sample_and_gradients(self):
        # The diagnostic caller uses _window directly, without run()'s
        # fallback cleanup. Cancel after a real second encode; keep the
        # exception alive to exercise failure-frame ownership.
        cfg = smoke_config()
        cfg["train"].update(batch_size=3, accum_steps=2)
        engine = TrainingEngine(cfg)
        self.addCleanup(torch.set_float32_matmul_precision,
                        torch.get_float32_matmul_precision())
        engine._initialize()
        self.addCleanup(engine.index.close)
        stage = engine.stages[0]
        engine._begin_stage(stage)
        original_encode = engine.model.encode
        activations, identities = [], []

        def encode(xyz):
            memory = original_encode(xyz)
            activations.append(weakref.ref(memory.observation.features))
            if len(activations) == 2:
                raise KeyboardInterrupt("cancel after real encode")
            return memory

        def observe(sample):
            identities.append((sample["sample_index"], sample["sample_id"]))

        failure = None
        with patch.object(engine.model, "encode", new=encode), \
             patch("rgformer.training.observe_sample", new=observe):
            try:
                with _stage_batches(engine.index, stage, draw_cursor=engine._draw_cursor) as batches:
                    engine._window(batches)
            except KeyboardInterrupt as exc:
                failure = exc
        self.assertIsNotNone(failure)
        i, ident = identities[1]
        note = f"training sample_index={i!r}, sample_id={ident!r}"
        self.assertEqual(failure.__notes__.count(note), 1)
        self.assertEqual(len(identities), 2)
        self.assertEqual(engine.progress.global_draws, 3)
        self.assertEqual(engine.progress.global_backward_samples, 1)
        self.assertEqual(engine.progress.global_update, 0)
        self.assertEqual(engine.ema.last_update, 0)
        self.assertFalse(engine.optimizer.state)
        self.assertTrue(all(p.grad is None for p in engine.model.parameters()))
        self.assertTrue(all(ref() is None for ref in activations))
        self.assertIsNone(engine.index._connection)
        with self.assertRaises(StopIteration):
            next(batches)

    def test_stage_loader_releases_spawn_workers_on_exit_and_cancel(self):
        from torch.utils.data import DataLoader
        from rgformer import training
        from rgformer.data import SnapshotIndex, TrainingDrawCursor, RandomBatchSampler

        cfg = smoke_config()
        cfg["loader"].update(num_workers=1, persistent_workers=True, prefetch_factor=2)
        cfg["train"]["stages"] = [{"name": "worker", "updates": 3}]
        stage = TrainingEngine(cfg).stages[0]
        factory, original_iter = training.make_train_loader, DataLoader.__iter__
        refs, workers = [], []

        def spawn_loader(*args, **kwargs):
            loader = factory(*args, **kwargs)
            loader.multiprocessing_context = "spawn"
            return loader

        def capture_iter(loader):
            iterator = original_iter(loader)
            refs.append(weakref.ref(iterator))
            workers.extend(iterator._workers)
            return iterator

        with patch.object(training, "make_train_loader", new=spawn_loader), \
             patch.object(DataLoader, "__iter__", new=capture_iter):
            for cancel in (False, True):
                with self.subTest(cancel=cancel):
                    failure = None
                    with SnapshotIndex(cfg["data"]["database"]) as index:
                        train = stage.config["train"]
                        args = (len(index), train["batch_size"], train["seed"], stage.index)
                        cursor = TrainingDrawCursor(*args)
                        expected = list(RandomBatchSampler(
                            args[0], args[1], train["accum_steps"], stage.updates,
                            args[2], args[3]))
                        try:
                            with _stage_batches(index, stage, draw_cursor=cursor) as batches:
                                self.assertGreaterEqual(refs[-1]()._send_idx, 2)
                                self.assertEqual(cursor.consumed_batches, 0)
                                row = [x["sample_index"] for x in next(batches)]
                                self.assertEqual(row, expected[0])
                                cursor.consume(row)
                                self.assertGreater(refs[-1]()._send_idx, cursor.consumed_batches)
                                if cancel:
                                    raise KeyboardInterrupt("cancel with pending prefetch")
                        except KeyboardInterrupt as exc:
                            failure = exc
                        self.assertEqual(failure is not None, cancel)
                        self.assertIsNone(index._connection)
                        self.assertIsNone(refs[-1]())
                        self.assertFalse(any(worker.is_alive() for worker in workers))
                        with self.assertRaises(StopIteration):
                            next(batches)
                        saved = cursor.state_dict()
                        restored = TrainingDrawCursor.from_state(saved)
                        self.assertEqual(restored.consumed_batches, 1)
                        # Rebuild a real loader with no workers; the speculative
                        # tasks discarded on exit cannot skip a delivered row.
                        # Use the unpatched factory because this is a CPU reader.
                        from rgformer.data import PlateDataset
                        local = deepcopy(stage.config)
                        local["loader"]["num_workers"] = 0
                        dataset = PlateDataset(index)
                        try:
                            loader = factory(dataset, local, stage.updates, stage.index,
                                             draw_cursor=restored)
                            actual = []
                            # Bypass the test's spawn-only iterator observer.
                            for batch in original_iter(loader):
                                row = [x["sample_index"] for x in batch]
                                restored.consume(row)
                                actual.append(row)
                            self.assertEqual(actual, expected[1:])
                            self.assertEqual(len(loader), len(expected) - 1)
                            self.assertEqual(restored.consumed_batches, len(expected))
                            self.assertEqual(cursor.consumed_batches, 1)
                        finally:
                            dataset.close()

    def test_real_finite_loss_norm_overflow_aborts_before_adamw_ema_and_evaluation(self):
        # Actual valid smoke network, real database and formal loss.
        # This deliberately extreme diagnostic config is not a proposed
        # change to the default optimizer or loss. No fault injection.
        cfg = smoke_config()
        cfg["train"]["optimizer"]["grad_clip"] = 1e30
        cfg["train"]["loss_scale"] = {"eos":1e23}
        cfg["train"]["freeze_modules"] = [
            name for name in MODULE_GROUPS if name != "prediction_heads"]
        engine = TrainingEngine(cfg)
        events = []
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            engine.run(on_evaluation=lambda *a:self.fail("invalid update evaluated"),
                       on_event=events.append)
        self.assertEqual(engine.status,"failed")
        self.assertEqual(engine.progress.global_draws,1)
        self.assertEqual(engine.progress.global_backward_samples,1)
        self.assertEqual(engine.progress.global_update,0)
        self.assertEqual(engine.progress.stage_update,0)
        self.assertEqual(engine.ema.last_update,0)
        self.assertTrue(all(p.grad is None for p in engine.model.parameters()))
        self.assertTrue(all(torch.isfinite(p).all().item() for p in engine.model.parameters()))
        self.assertFalse(engine.optimizer.state)
        self.assertTrue(all(torch.isfinite(t).all().item()
                            for t in engine.ema.state_dict().values()))
        self.assertFalse(any(e["event"] in ("update","run_complete","stage_complete")
                             for e in events))
        self.assertEqual(sum(e["event"]=="run_failed" for e in events),1)
        with self.assertRaisesRegex(RuntimeError,"single-use"):
            engine.run(on_evaluation=lambda *a:self.fail("failed run retried"))

    def test_native_step_exception_aborts_without_counting_or_advancing_ema(self):
        cfg = smoke_config()
        cfg["train"]["stages"] = [{"name": "one", "updates": 3}]
        cfg["train"]["eval_every_updates"] = 1
        engine = TrainingEngine(cfg)
        events, evaluations, steps = [], [], []
        before = {}
        failure = RuntimeError("native step failed after in-place writes")
        configure = configure_adamw

        def configure_with_failure(*args, **kwargs):
            optimizer = configure(*args, **kwargs)

            def after_step(opt, args, kwargs):
                steps.append(opt)
                if len(steps) == 2:
                    # Real AdamW already wrote parameters/moments. This
                    # hook injects an exception from the step call itself,
                    # not a fabricated post-step finite-state guard.
                    raise failure

            optimizer.register_step_post_hook(after_step)
            return optimizer

        def evaluated(e, record):
            evaluations.append(record.global_update)
            before["raw"] = {k: v.detach().clone()
                             for k, v in e.model.state_dict().items()}
            before["ema"] = e.ema.snapshot()
            before["moments"] = {p: state["step"].clone()
                                 for p, state in e.optimizer.state.items()}

        with patch("rgformer.training.configure_adamw",
                   side_effect=configure_with_failure):
            with self.assertRaises(RuntimeError) as caught:
                engine.run(on_evaluation=evaluated, on_event=events.append)
        self.assertIs(caught.exception, failure)
        self.assertEqual(len(steps), 2)
        self.assertIs(steps[0], steps[1])
        self.assertEqual(engine.status, "failed")
        self.assertEqual(engine.progress.global_update, 1)
        self.assertEqual(engine.progress.stage_update, 1)
        self.assertEqual(engine.progress.global_draws, 2)
        self.assertEqual(engine.progress.global_backward_samples, 2)
        self.assertEqual(engine.ema.last_update, 1)
        self.assertEqual(evaluations, [1])
        with self.assertRaisesRegex(RuntimeError, "complete update boundary"):
            engine.capture_training_ema_state()
        self.assertEqual([e["global_update"] for e in events
                          if e["event"] == "update"], [1])
        self.assertEqual(events[-1]["event"], "run_failed")
        self.assertFalse(any(e["event"] in ("run_complete", "stage_complete")
                             for e in events))
        self.assertTrue(all(p.grad is None for p in engine.model.parameters()))
        # Explicitly not a transaction: the failed step's native writes
        # remain in the abandoned in-memory model/optimizer, not the EMA.
        self.assertTrue(any(not torch.equal(v, before["raw"][k])
                            for k, v in engine.model.state_dict().items()))
        self.assertTrue(any(engine.optimizer.state[p]["step"].item() >
                            step.item() for p, step in before["moments"].items()))
        for k, v in engine.ema.state_dict().items():
            self.assertTrue(torch.equal(v.cpu(), before["ema"][k]))
        with self.assertRaisesRegex(RuntimeError, "single-use"):
            engine.run(on_evaluation=lambda *a: self.fail("failed run retried"))

    def test_run_cleanup_failure_prevents_completion_and_restores_precision(self):
        cfg = smoke_config()
        cfg["compute"]["matmul_precision"] = "high"
        engine = TrainingEngine(cfg)
        events = []
        previous = torch.get_float32_matmul_precision()
        self.addCleanup(torch.set_float32_matmul_precision, previous)
        torch.set_float32_matmul_precision("highest")
        error = RuntimeError("run index cleanup failed")

        def fail_close():
            raise error

        def on_event(event):
            events.append(event)
            if event["event"] == "stage_complete":
                # The actual update, evaluation boundary and loader cleanup
                # have completed. Fail only the outer run resource cleanup.
                self.addCleanup(setattr, engine.index, "close", engine.index.close)
                engine.index.close = fail_close

        with self.assertRaises(RuntimeError) as caught:
            engine.run(on_evaluation=lambda e, record: self.assertEqual(record.global_update, 1),
                       on_event=on_event)
        self.assertIs(caught.exception, error)
        self.assertEqual(engine.status, "failed")
        self.assertEqual(engine.progress.global_update, 1)
        self.assertEqual(engine.ema.last_update, 1)
        self.assertEqual(torch.get_float32_matmul_precision(), "highest")
        self.assertTrue(all(p.grad is None for p in engine.model.parameters()))
        self.assertEqual(events[-1]["event"], "run_failed")
        self.assertFalse(any(x["event"] == "run_complete" for x in events))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "target CUDA BF16 device unavailable")
    def test_cuda_bf16_real_update(self):
        cfg=smoke_config("cuda:0","bf16")
        cfg["train"]["accum_steps"]=2
        engine=TrainingEngine(cfg)
        records=[]
        engine.run(on_evaluation=lambda e,r:records.append(r))
        self.assertEqual(engine.progress.global_update,1)
        self.assertEqual(engine.progress.global_draws,2)
        self.assertEqual(engine.ema.last_update,1)
        self.assertEqual(len(records),1)
        self.assertTrue(all(p.dtype==torch.float32 and p.is_cuda for p in engine.model.parameters()))
        self.assertTrue(all(x.device.type=="cuda" for x in engine.ema.state_dict().values()))


if __name__ == "__main__":
    unittest.main()
