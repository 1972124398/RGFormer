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
from fractions import Fraction
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from rgformer.config import MODULE_GROUPS, load_training_config
from rgformer.data import derive_seed
from rgformer.optimization import (METRIC_NAMES, WeightEMA, WindowMetrics,
                                   adamw_window_step, apply_stage_freeze,
                                   configure_adamw, stage_learning_rate)
from rgformer.training import TrainingEngine, backward_training_sample, seed_model_rng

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
    def test_seed_and_ema_invalid_boundaries(self):
        with self.assertRaisesRegex(ValueError, "seed"):
            seed_model_rng(1 << 63)
        with self.assertRaisesRegex(ValueError, "seed"):
            derive_seed(1 << 63, "test")
        cfg = smoke_config()["train"]["ema"]
        cfg["decay"] = 1.0
        with self.assertRaisesRegex(ValueError, "decay"):
            WeightEMA(SixModules(), cfg)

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

    def test_cosine_schedule_preserves_long_tail_and_tiny_range(self):
        train = smoke_config()["train"]
        train["optimizer"]["lr"] = .02
        train["scheduler"].update(warmup_ratio=0., min_lr_ratio=0.)
        # An independent high-precision Taylor reference of the prescribed
        # cosine, evaluated from integer progress (not the new half-angle
        # implementation). The old 1+cos rounded to zero in this region.
        from decimal import Decimal, localcontext

        def reference(updates, update, warmup, maximum, ratio):
            with localcontext() as ctx:
                ctx.prec = 100
                pi = Decimal("3.14159265358979323846264338327950288419716939937510"
                             "5820974944592307816406286208998628034825342117068")
                if updates == 1:
                    return maximum
                if update <= warmup:
                    return float(Fraction(maximum) * update / warmup)
                if update == updates:
                    return float(Fraction(maximum) * Fraction(ratio))
                duration = updates - warmup if warmup else updates - 1
                elapsed = update - warmup if warmup else update - 1
                # Evaluate exact midpoint separately, including subnormal
                # host rounding ties. Otherwise use a convergent cosine series.
                if 2 * elapsed == duration:
                    return float(Fraction(maximum) * (1 + Fraction(ratio)) / 2)
                angle = pi * elapsed / duration
                term = cosine = Decimal(1)
                for j in range(1, 90):
                    term *= -angle * angle / ((2*j-1)*(2*j))
                    cosine += term
                low = Decimal.from_float(ratio)
                return float(Decimal.from_float(maximum)
                             * (low + (1-low)*(1+cosine)/2))

        for n, warm_ratio, floor in (
            (10_000, 0., 0.), (10**9, 0., 0.), (10**9, .05, 0.),
            (2**54+17, .25, 0.), (10**9, 0., 1e-25),
            (7000, .05, .1), (7000, .05, 1.),
        ):
            train["scheduler"].update(warmup_ratio=warm_ratio, min_lr_ratio=floor)
            w = min(n-1, round(n*warm_ratio))
            indices = sorted({1, max(1,w), w+1, (w+n)//2,
                              n-100, n-3, n-2, n-1, n})
            actual = []
            for k in indices:
                with self.subTest(n=n, warmup=w, k=k, floor=floor):
                    got = stage_learning_rate(n, k, train)
                    expected = reference(n, k, w, .02, floor)
                    self.assertTrue(math.isclose(got, expected, rel_tol=2e-14, abs_tol=0.))
                    actual.append(got)
            annealing = [v for k,v in zip(indices, actual) if k > w]
            self.assertTrue(all(a >= b for a,b in zip(annealing, annealing[1:])))
            if floor == 0.:
                self.assertGreater(stage_learning_rate(n, n-1, train), 0.)
                self.assertEqual(stage_learning_rate(n, n, train), 0.)

        # Host-only range case: the old 0.5*(maximum-minimum) could
        # round away a representable positive scheduled LR.
        unit = math.ulp(0.)
        for maximum in (unit, 3*unit, 17*unit):
            train["optimizer"]["lr"] = maximum
            for floor in (0., unit, .25, .5, 1.):
                train["scheduler"].update(warmup_ratio=0., min_lr_ratio=floor)
                for k in (1, 2, 3, 4, 5):
                    with self.subTest(maximum=maximum, floor=floor, k=k):
                        self.assertEqual(stage_learning_rate(5, k, train),
                                         reference(5, k, 0, maximum, floor))

    def test_cosine_tail_reaches_native_adamw_group_update(self):
        train = smoke_config()["train"]
        train["optimizer"].update(lr=.02, grad_clip=1., weight_decay=0.)
        train["scheduler"].update(warmup_ratio=.05, min_lr_ratio=0.)
        train["module_lr_multipliers"] = {"stem": 2., "decoder": .25}
        n = 10**9
        w = min(n-1, round(n*.05))
        k = n-1
        # First nonzero term of the cosine tail is sufficient at this
        # scale (relative next-term error < 1e-17).
        expected_lr = .02 * math.pi**2 / (4 * (n-w)**2)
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
                norm, rates = adamw_window_step(
                    optimizer, sample_count=1, base_lr=base_lr, train=train)
                self.assertGreater(norm, 0.)
                self.assertTrue(math.isclose(base_lr, expected_lr, rel_tol=1e-14))
                for name, module in model.parameter_modules():
                    p = module.weight
                    if name == "encoder":
                        self.assertEqual(p.item(), 0.)
                        self.assertNotIn(p, optimizer.state)
                    else:
                        expected_group = expected_lr * train["module_lr_multipliers"].get(name, 1.)
                        self.assertTrue(math.isclose(rates[name], expected_group, rel_tol=1e-14))
                        self.assertLess(p.item(), 0.)
                        self.assertTrue(math.isclose(-p.item(), expected_group, rel_tol=2e-6))
                        self.assertEqual(optimizer.state[p]["step"].item(), 1.)
                self.assertEqual(stage_learning_rate(n, n, train), 0.)

    def test_equal_sample_gradients_and_real_adamw(self):
        m = SixModules()
        reference = deepcopy(m)
        train = smoke_config()["train"]
        train["optimizer"].update(lr=.01, weight_decay=.2, grad_clip=.3)
        train["module_lr_multipliers"] = {"stem": .5, "decoder": 2.}
        opt = configure_adamw(m, train)
        ref_opt = torch.optim.AdamW(
            [{"params": list(module.parameters()),
              "lr": .01 * train["module_lr_multipliers"].get(name, 1.)}
             for name, module in reference.parameter_modules()],
            lr=.01, betas=tuple(train["optimizer"]["betas"]), weight_decay=.2)
        xs = [torch.tensor([[v]]) for v in (1., -2., .4)]
        ys = [torch.tensor([[v]]) for v in (.1, -.5, .2)]
        for x, y in zip(xs, ys):
            (m(x)-y).square().mean().backward()
        torch.stack([(reference(x)-y).square().mean() for x,y in zip(xs,ys)]).mean().backward()
        expected_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), .3)
        ref_opt.step()
        norm, rates = adamw_window_step(opt, sample_count=len(xs), base_lr=.01, train=train)
        self.assertAlmostEqual(norm, expected_norm.item(), places=5)
        self.assertEqual(rates["stem"], .005)
        self.assertEqual(rates["decoder"], .02)
        for p, q in zip(m.parameters(), reference.parameters()):
            torch.testing.assert_close(p, q)
            torch.testing.assert_close(opt.state[p]["exp_avg"], ref_opt.state[q]["exp_avg"])
            torch.testing.assert_close(opt.state[p]["exp_avg_sq"], ref_opt.state[q]["exp_avg_sq"])

    def test_wide_finite_global_gradient_clipping(self):
        # First case: true norm fits FP32, but the native squared sum
        # overflows. Second: even the true L2 norm exceeds FP32. Both
        # have a perfectly finite, representable clipped gradient.
        maximum = torch.finfo(torch.float32).max
        for values, count in (
            ([1e20, -2e20, 3e20, -4e20, 5e20, -6e20], 2),
            ([maximum, -maximum, maximum, -maximum, 1., -1.], 1),
        ):
            with self.subTest(count=count, values=values):
                model = SixModules()
                reference = deepcopy(model)
                train = smoke_config()["train"]
                train["optimizer"].update(grad_clip=.3, weight_decay=.02)
                optimizer = configure_adamw(model, train)
                ref_optimizer = configure_adamw(reference, train)
                for p, value in zip(model.parameters(), values, strict=True):
                    p.grad = torch.full_like(p, value)
                averaged = [p.grad.clone().div_(count) for p in model.parameters()]
                # Independent dense float64 L2 and coefficient, not the
                # production per-parameter reduction or native clip.
                flattened = torch.cat([g.reshape(-1).double() for g in averaged])
                expected_norm = flattened.square().sum().sqrt().item()
                self.assertTrue(torch.isinf(torch.linalg.vector_norm(flattened.float())))
                expected_coef = .3 / (expected_norm + 1e-6)
                for p, g in zip(reference.parameters(), averaged, strict=True):
                    p.grad = (g.double() * expected_coef).float()
                ref_optimizer.step()
                actual_norm, _ = adamw_window_step(
                    optimizer, sample_count=count, base_lr=train["optimizer"]["lr"],
                    train=train)
                self.assertAlmostEqual(actual_norm / expected_norm, 1., places=14)
                for p, q in zip(model.parameters(), reference.parameters(), strict=True):
                    torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
                    torch.testing.assert_close(p, q, rtol=0, atol=0)
                    for key in ("exp_avg", "exp_avg_sq", "step"):
                        torch.testing.assert_close(
                            optimizer.state[p][key], ref_optimizer.state[q][key],
                            rtol=0, atol=0)
                    self.assertTrue(torch.isfinite(p.grad).all())
                actual_clipped = torch.cat(
                    [p.grad.flatten().double() for p in model.parameters()]).norm().item()
                self.assertAlmostEqual(actual_clipped, .3, places=6)

    def _assert_range_safe_window(self, device, rows, limit, count):
        model = SixModules()
        # Exercise both the per-parameter vector norm and the outer
        # reduction across parameter groups, not just scalar norm fast paths.
        model.stem = nn.Linear(len(rows[0]), 1, bias=False)
        model = model.to(device)
        reference = deepcopy(model)
        train = smoke_config()["train"]
        train["optimizer"].update(grad_clip=limit, weight_decay=.02)
        optimizer = configure_adamw(model, train)
        ref_optimizer = configure_adamw(reference, train)
        params = list(model.parameters())
        ref_params = list(reference.parameters())
        targets = [torch.tensor(row, dtype=p.dtype, device=device).reshape_as(p)
                   for p, row in zip(params, rows, strict=True)]
        # Actual sample-wise backward and the prescribed FP32 averaging.
        for _ in range(count):
            sum((p * target).sum() for p, target in zip(params, targets)).backward()
        storage = [p.grad for p in params]
        averaged = [g.detach().cpu().clone().div_(count) for g in storage]
        flat = torch.cat([g.reshape(-1).double() for g in averaged])
        want_norm = flat.square().sum().sqrt().item()
        coefficient = min(1., limit / (want_norm + 1e-6))
        for p, g in zip(ref_params, averaged, strict=True):
            p.grad = (g.double() * coefficient).float().to(device)
        ref_optimizer.step()

        norm, _ = adamw_window_step(
            optimizer, sample_count=count,
            base_lr=train["optimizer"]["lr"], train=train)
        if want_norm == 0.:
            self.assertEqual(norm, 0.)
        else:
            self.assertAlmostEqual(norm / want_norm, 1., places=14)
        for p, q, original in zip(params, ref_params, storage, strict=True):
            self.assertIs(p.grad, original)
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
            torch.testing.assert_close(p, q, rtol=0, atol=0)
            for key in ("exp_avg", "exp_avg_sq", "step"):
                torch.testing.assert_close(optimizer.state[p][key],
                                           ref_optimizer.state[q][key],
                                           rtol=0, atol=0)
        return want_norm

    def test_finite_norm_clipping_preserves_tiny_coefficient_products(self):
        # The native L2 can be finite while a positive FP32 coefficient
        # underflows, or has only a handful of significant subnormal bits.
        # A wide coefficient multiplied by the original FP32 gradients
        # must still produce the representable final clipped gradients.
        wide = [[1e18, -3e17, 0., 2e17, -1e18], [1e17], [-2e17],
                [1e-5], [0.], [-1e17]]
        ordinary = [[1e-6, -2e-6, 0., 3e-6, -1e-6], [2e-6], [-1e-6],
                    [1e-7], [0.], [-2e-6]]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for rows, limit, count in (
                (wide, 1e-30, 2), (wide, 1e-22, 1),
                (ordinary, 1.2e-40, 2),
                (ordinary, 1e-46, 1),
                (ordinary, 1e100, 1),
            ):
                with self.subTest(device=device, limit=limit, count=count):
                    norm = self._assert_range_safe_window(device, rows, limit, count)
                    self.assertTrue(0. < norm < torch.finfo(torch.float32).max)

    def test_small_global_gradient_norm_recovers_squared_reduction(self):
        # A zero or inaccurate native squared sum is not a zero gradient.
        # Cover both levels of L2 reduction, legitimate zero windows,
        # and clipping with the original denominator epsilon.
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for scale, limit, count in (
                (1e-23, 1., 1), (1e-20, 1., 2), (1e-19, 1e-8, 1),
                (1e-23, 1e-10, 2), (0., 1., 1),
            ):
                rows = [[scale, -scale, 0., 2*scale, -scale],
                        [-scale], [scale], [0.], [-scale], [scale]]
                with self.subTest(device=device, scale=scale, limit=limit):
                    norm = self._assert_range_safe_window(device, rows, limit, count)
                    self.assertEqual(norm == 0., scale == 0.)

    def test_native_adamw_nonfinite_written_state_rejects_update(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for scenario in ("second_moment", "parameter"):
                with self.subTest(device=device, scenario=scenario):
                    model = SixModules().to(device)
                    train = smoke_config()["train"]
                    optimizer = configure_adamw(model, train)
                    # Establish a successful, finite native moment history.
                    for p in model.parameters():
                        p.grad = torch.full_like(p,.1)
                    adamw_window_step(optimizer,sample_count=1,base_lr=.001,train=train)
                    if scenario == "second_moment":
                        train["optimizer"]["grad_clip"] = 1e30
                        lr, gradient = .001, 1e21
                        expected = "exp_avg_sq"
                    else:
                        # The decay scalar itself fits FP32, as does the
                        # adaptive step size, but the actual parameter
                        # multiplication can overflow. A prior finite
                        # moment history must not make this successful.
                        train["optimizer"]["grad_clip"] = 1.
                        for group in optimizer.param_groups:
                            group["weight_decay"] = 1e19
                        lr, gradient = 1e19, .1
                        expected = "parameter"
                    for p in model.parameters():
                        if scenario == "parameter":
                            with torch.no_grad():
                                p.fill_(10.)
                        p.grad = torch.full_like(p,gradient)
                        self.assertTrue(torch.isfinite(p.grad).all().item())
                    with patch.object(optimizer,"step",wraps=optimizer.step) as step:
                        with self.assertRaisesRegex(FloatingPointError,
                                f"non-finite AdamW {expected} after step"):
                            adamw_window_step(optimizer,sample_count=1,base_lr=lr,train=train)
                    step.assert_called_once()
                    # A detected failure is not a transactional rollback.
                    # The native state really has been written. The engine
                    # must discard this failed run rather than retry it.
                    if scenario == "second_moment":
                        self.assertTrue(any(not torch.isfinite(st["exp_avg_sq"]).all().item()
                                            for st in optimizer.state.values()))
                        self.assertTrue(all(torch.isfinite(p).all().item()
                                            for p in model.parameters()))
                    else:
                        self.assertTrue(any(not torch.isfinite(p).all().item()
                                            for p in model.parameters()))

    def test_adamw_finite_result_guard_preserves_range_and_frozen_state(self):
        from rgformer import optimization
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            model = SixModules().to(device)
            train = smoke_config()["train"]
            optimizer = configure_adamw(model,train)
            for p in model.parameters():
                p.grad = torch.ones_like(p)
            adamw_window_step(optimizer,sample_count=1,base_lr=.001,train=train)
            params = list(model.parameters())
            # A finite maximum FP32 value is not an invalid result merely
            # because a squared-norm implementation would overflow.
            with torch.no_grad():
                params[0].fill_(torch.finfo(torch.float32).max)
                optimizer.state[params[0]]["exp_avg"].fill_(-torch.finfo(torch.float32).max)
                optimizer.state[params[0]]["exp_avg_sq"].fill_(torch.finfo(torch.float32).max)
            before = params[0].detach().clone()
            state = {k:v.clone() for k,v in optimizer.state[params[0]].items()}
            with patch.object(torch.nn.utils,"get_total_norm",
                              wraps=torch.nn.utils.get_total_norm) as norm:
                optimization._require_finite_adamw_update(optimizer,params)
            # Actual AdamW step counters typically live on CPU, while
            # parameters and moments may be CUDA tensors.
            seen = set()
            for call in norm.call_args_list:
                tensors = call.args[0]
                keys = {(v.device,v.dtype) for v in tensors}
                self.assertEqual(len(keys),1)
                self.assertTrue(seen.isdisjoint(keys))
                seen.update(keys)
                self.assertEqual(call.kwargs["norm_type"],math.inf)
            self.assertTrue(torch.equal(params[0],before))
            for k,v in state.items():
                self.assertTrue(torch.equal(v,optimizer.state[params[0]][k]))
            # Check native reduction's NaN/Inf handling in every state.
            for name in ("parameter","exp_avg","exp_avg_sq","step"):
                p = params[-1]
                v = p if name=="parameter" else optimizer.state[p][name]
                saved = v.detach().clone()
                for invalid in (float("nan"),float("inf"),-float("inf")):
                    with torch.no_grad():
                        v.fill_(invalid)
                    with self.assertRaisesRegex(FloatingPointError,
                                                f"non-finite AdamW {name}"):
                        optimization._require_finite_adamw_update(optimizer,params)
                with torch.no_grad():
                    v.copy_(saved)
            # Frozen parameters and their moments are not written by a
            # successful step. No new state should be created for an
            # optimizer-owned parameter that has never had a gradient.
            optimizer.zero_grad(set_to_none=True)
            apply_stage_freeze(model,MODULE_GROUPS[:-1])
            p = params[-1]
            p.grad = torch.full_like(p,.2)
            # A valid update after the guard leaves earlier moment history
            # and the exact parameter objects intact.
            adamw_window_step(optimizer,sample_count=1,base_lr=.001,train=train)
            self.assertTrue(torch.equal(params[0],before))
            for k,v in state.items():
                self.assertTrue(torch.equal(v,optimizer.state[params[0]][k]))
            self.assertIs(params[0],next(model.parameters()))
            fresh = SixModules().to(device)
            opt2 = configure_adamw(fresh,train)
            first = next(fresh.parameters())
            first.grad = torch.ones_like(first)
            adamw_window_step(opt2,sample_count=1,base_lr=.001,train=train)
            self.assertEqual(set(opt2.state),{first})

    def test_wide_gradient_failure_preserves_existing_adamw_state(self):
        model = SixModules()
        train = smoke_config()["train"]
        optimizer = configure_adamw(model, train)
        model(torch.ones(1, 1)).sum().backward()
        adamw_window_step(optimizer, sample_count=1, base_lr=.001, train=train)
        params = list(model.parameters())
        previous = [p.detach().clone() for p in params]
        states = [{k: v.clone() for k, v in optimizer.state[p].items()} for p in params]
        for bad in (float("inf"), -float("inf"), float("nan")):
            with self.subTest(bad=bad):
                for p in params:
                    p.grad = torch.full_like(p, 1e25)
                params[-1].grad.fill_(bad)
                before = [p.grad.clone() for p in params]
                with self.assertRaisesRegex(RuntimeError, "non-finite"):
                    adamw_window_step(optimizer, sample_count=1, base_lr=.001, train=train)
                for p, raw, grad, state in zip(params, previous, before, states, strict=True):
                    torch.testing.assert_close(p, raw, rtol=0, atol=0)
                    torch.testing.assert_close(p.grad, grad, rtol=0, atol=0, equal_nan=True)
                    for key, value in state.items():
                        torch.testing.assert_close(optimizer.state[p][key], value,
                                                   rtol=0, atol=0)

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

    def test_optimizer_construction_rejects_invalid_parameter_ownership(self):
        train = smoke_config()["train"]
        model = SixModules()
        optimizer = configure_adamw(model, train)
        with self.assertRaisesRegex(RuntimeError, "incompatible inherited optimizer"):
            configure_adamw(SixModules(), train, optimizer)
        model.encoder = model.stem
        with self.assertRaisesRegex(RuntimeError, "partition"):
            configure_adamw(model, train, optimizer, reset=True)
        model = SixModules()
        model.unassigned = nn.Parameter(torch.ones(1))
        with self.assertRaisesRegex(RuntimeError, "partition"):
            configure_adamw(model, train)
        model = SixModules().double()
        with self.assertRaisesRegex(TypeError, "FP32"):
            configure_adamw(model, train)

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

    def test_no_grad_and_nonfinite_reject_before_step(self):
        m = SixModules()
        train = smoke_config()["train"]
        opt = configure_adamw(m, train)
        with self.assertRaisesRegex(RuntimeError, "has a gradient"):
            adamw_window_step(opt, sample_count=2, base_lr=.01, train=train)
        p = m.stem.weight
        before = p.detach().clone()
        for bad in (float("inf"), float("nan")):
            p.grad = torch.full_like(p, bad)
            with self.assertRaises(RuntimeError):
                adamw_window_step(opt, sample_count=2, base_lr=.01, train=train)
            self.assertFalse(opt.state)
            torch.testing.assert_close(p, before, rtol=0, atol=0)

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

    def test_weight_ema_constant_state_and_convex_blend(self):
        # Default decay used to alter ordinary weights even when raw and
        # shadow agreed exactly. Include actual parameters, floating buffers,
        # frozen parameters and a scheduled integer buffer in the same EMA.
        for decay in (.999, .99, .5, 2.0**-30, 1.0 - 2.0**-30):
            with self.subTest(decay=decay):
                m = nn.Module()
                values = torch.randn(10000, generator=torch.Generator().manual_seed(1))
                m.register_parameter("weight", nn.Parameter(values.clone(), requires_grad=False))
                m.register_buffer("floating", values[::3].clone())
                m.register_buffer("integer", torch.tensor(7))
                cfg = dict(enabled=True, device="cpu", decay=decay,
                           warmup_steps=0, update_every=2)
                ema = WeightEMA(m, cfg)
                initial = ema.snapshot()
                borrowed = ema.state_dict()["weight"]
                for step in range(1, 9):
                    m.integer.fill_(step)
                    self.assertEqual(ema.update(m, step), step % 2 == 0)
                    state = ema.state_dict()
                    for name in ("weight", "floating"):
                        torch.testing.assert_close(state[name], initial[name], rtol=0, atol=0)
                        torch.testing.assert_close(m.state_dict()[name], initial[name], rtol=0, atol=0)
                        self.assertFalse(state[name].requires_grad)
                    self.assertIs(state["weight"], borrowed)
                    self.assertEqual(state["integer"].item(), 7 if step == 1 else step // 2 * 2)
                self.assertEqual(ema.last_update, 8)

        # Compare an actual one-step EMA to the independent real formula.
        # The sign-changing wide differences would overflow native lerp;
        # near endpoints must use the small coefficient without subtracting
        # a rounded FP32 value from one. Nonfinite inputs remain nonfinite.
        maximum = torch.finfo(torch.float32).max
        minimum = torch.nextafter(torch.tensor(0.), torch.tensor(1.)).item()
        before = torch.tensor([.1, -.1, 0., 1., 0., maximum, -maximum,
                               maximum, -maximum, minimum, -minimum, 3., float("inf"), 2.])
        after = torch.tensor([.1001, -.1001, 1., 0., maximum, maximum, -maximum,
                              -maximum, maximum, minimum, -minimum, -3., 1., float("nan")])
        for decay in (.999, .5, .125, 2.0**-30, 1.0 - 2.0**-30):
            with self.subTest(wide_decay=decay):
                m = nn.Module()
                m.register_parameter("weight", nn.Parameter(before.clone()))
                m.register_buffer("floating", before.clone())
                ema = WeightEMA(m, dict(enabled=True, device="cpu", decay=decay,
                                        warmup_steps=0, update_every=1))
                with torch.no_grad():
                    m.weight.copy_(after)
                    m.floating.copy_(after)
                self.assertTrue(ema.update(m, 1))
                expected = decay * before[:-2].double() + (1. - decay) * after[:-2].double()
                for name in ("weight", "floating"):
                    actual = ema.state_dict()[name]
                    self.assertTrue(torch.isfinite(actual[:-2]).all())
                    torch.testing.assert_close(actual[:-2], expected.float(), rtol=3e-7, atol=minimum)
                    self.assertTrue(torch.isinf(actual[-2]))
                    self.assertTrue(torch.isnan(actual[-1]))
                    self.assertTrue((actual[:-2] >= torch.minimum(before[:-2], after[:-2])).all())
                    self.assertTrue((actual[:-2] <= torch.maximum(before[:-2], after[:-2])).all())
                    for i in (5, 6, 9, 10):
                        self.assertEqual(actual[i].item(), before[i].item())
                if decay == .5:
                    self.assertEqual(ema.state_dict()["weight"][[7, 8, 11]].abs().sum().item(), 0.)
                torch.testing.assert_close(m.weight.detach(), after, rtol=0, atol=0, equal_nan=True)

    @staticmethod
    def _exact_ema_reference(before, after, decay):
        # Fraction retains the stored host coefficient and its mathematical
        # complement even when the FP64 two-product sum itself cancels.
        d = Fraction.from_float(decay)
        values = [float(d * Fraction.from_float(a) + (1 - d) * Fraction.from_float(b))
                  for a, b in zip(before.reshape(-1).tolist(), after.reshape(-1).tolist())]
        return torch.tensor(values, dtype=torch.float32).reshape(before.shape)

    @staticmethod
    def _nearest_fp32_rational(value):
        # Neighbour comparison in exact rational arithmetic, not a
        # binary64 reference followed by an unchecked FP32 midpoint.
        approximate = np.float32(float(value))
        with np.errstate(over="ignore", under="ignore"):
            neighbours = (approximate,
                          np.nextafter(approximate, np.float32(-np.inf)),
                          np.nextafter(approximate, np.float32(np.inf)))
        finite = [x for x in neighbours if np.isfinite(x)]
        return float(min(finite, key=lambda x: (
            abs(Fraction(float(x)) - value),
            int(np.asarray(x, dtype=np.float32).view(np.uint32)) & 1)))

    def test_weight_ema_same_sign_first_update_rounding(self):
        from rgformer import optimization as opt

        # Stored normal endpoints, actual binary64 coefficients. At .99
        # the first update must move, at .9 it must not. Native FP32 lerp
        # rounds the coefficient on the wrong side of the half-spacing.
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for decay in (.99, .9, .999, .01, .1, .5, .75, .25):
            d = Fraction(decay)
            fraction = min(d, 1-d)
            first = int(1 / (2*fraction))
            last = int(1 / fraction)
            distances = sorted({1, max(1, first-1), first, first+1, last})
            near, far = [], []
            # Both signs, directions and even/odd near mantissas. The
            # integer spacing changes with exponent; first-step semantics
            # must not depend on that scale or on the dominant operand.
            for exponent in (0, 1, 2, 24, 127, 200, 254):
                for parity in (0, 1):
                    bits = (exponent << 23) | 0x400000 | parity
                    for distance in distances:
                        for direction in (-1, 1):
                            for sign in (0, -(1 << 31)):
                                near.append(bits + sign)
                                far.append(bits + sign + direction * distance)
            near = torch.tensor(near, dtype=torch.int32).view(torch.float32)
            far = torch.tensor(far, dtype=torch.int32).view(torch.float32)
            a, b = (near, far) if decay >= .5 else (far, near)
            expected = torch.tensor([
                self._nearest_fp32_rational(d*Fraction(float(x))
                                             +(1-d)*Fraction(float(y)))
                for x, y in zip(a, b)], dtype=torch.float32)
            for device in devices:
                with self.subTest(decay=decay, device=device):
                    # The normal common-binade cases use integer
                    # thresholds, not the expensive radix fallback.
                    a2 = a.reshape(-1, 8).T.to(device).clone()
                    b2 = b.reshape(-1, 8).T.to(device).clone()
                    original = a2.data_ptr(), a2.stride()
                    opt._blend_weight_ema_(a2, b2, decay)
                    self.assertTrue(torch.equal(
                        a2.cpu().view(torch.int32),
                        expected.reshape(-1, 8).T.view(torch.int32)))
                    self.assertTrue(torch.equal(
                        b2.cpu().view(torch.int32),
                        b.reshape(-1, 8).T.view(torch.int32)))
                    self.assertEqual((a2.data_ptr(), a2.stride()), original)

        for decay, distance, wanted in ((.99, 50, 0x3f800001),
                                         (.9, 5, 0x3f800000),
                                         (.999, 500, 0x3f800001),
                                         (.5, 1, 0x3f800000)):
            a = torch.tensor([0x3f800000], dtype=torch.int32).view(torch.float32)
            b = torch.tensor([0x3f800000+distance], dtype=torch.int32).view(torch.float32)
            with patch.object(opt, "_exact_weight_ema_blend",
                              side_effect=AssertionError("common binade needs no radix work")):
                opt._blend_weight_ema_(a, b, decay)
            self.assertEqual(a.view(torch.int32).item(), wanted)

        # Ordinary common-binade updates now use the exact lattice;
        # nonfinite lanes retain the native rule; finite opposite-sign lanes
        # now use the same exact convex formula.
        a = torch.tensor([1.25, -1.75, 1.25, float("inf"), 1.])
        b = torch.tensor([1.75, -1.25, -0.25, 2., float("nan")])
        decay = .99
        expected = torch.where(
            (a.signbit() == b.signbit()) & torch.isfinite(a) & torch.isfinite(b),
            torch.lerp(a, b, 1-decay), a.mul(decay).add_(b, alpha=1-decay))
        d = Fraction(decay)
        for i in (0, 1, 2):
            expected[i] = self._nearest_fp32_rational(
                d*Fraction(float(a[i]))+(1-d)*Fraction(float(b[i])))
        with patch.object(opt, "_exact_weight_ema_blend",
                          side_effect=AssertionError("ordinary lanes need no radix work")):
            opt._blend_weight_ema_(a, b, decay)
        torch.testing.assert_close(a, expected, rtol=0, atol=0, equal_nan=True)

    def test_weight_ema_common_binade_all_update_distances(self):
        from rgformer import optimization as opt

        # Real old failures after the first spacing: for .99 and 150
        # spacings the exact result is above the 1.5 midpoint; for .9
        # and 15 it is below. Check known failures, true ties, distant
        # updates, sign/direction, and both coefficient orientations.
        # The independent Fraction oracle rounds the exact convex
        # combination of the stored magnitude indices on their uniform
        # grid, rather than duplicating the product-word implementation.
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        decays = (.99, .9, .999, .01, .1, .5, .75, .25,
                  .5 + 2.**-53, .5 - 2.**-54,
                  (1.+2.**-52)*2.**-24,
                  1.-2.**-24, 2.**-30 + 2.**-20,
                  2.**-29 + .125, 2.**-24 + 2.**-54)
        for decay in decays:
            d = Fraction(decay)
            near, far = [], []
            for exponent in (0, 1, 2, 127, 200, 254):
                lo = exponent << 23
                for base, dest in (
                        (0, 150), (0, 250), (0, 15), (0, 25),
                        (1, 150), (2, 5), (3, 6), (0, 1),
                        (0x7fffff, 0), (0, 0x7fffff),
                        (0x400000, 0x180001), (0x400001, 0x7fffff),
                        (0x7ffffe, 0x200001), (0x123457, 0x123457)):
                    for sign in (0, -(1 << 31)):
                        near.append(lo + base + sign)
                        far.append(lo + dest + sign)
                        near.append(lo + dest + sign)
                        far.append(lo + base + sign)
            near = torch.tensor(near, dtype=torch.int32).view(torch.float32)
            far = torch.tensor(far, dtype=torch.int32).view(torch.float32)
            a, b = (near, far) if decay >= .5 else (far, near)
            # The bit-lattice oracle also preserves negative zero from
            # an exact nonzero negative subnormal blend rounding to 0.
            # Python's round(Fraction) is exact nearest-even.
            want_bits = []
            for n, f in zip(near.view(torch.int32).tolist(),
                            far.view(torch.int32).tolist()):
                magnitude = round((1-min(d, 1-d))*(n & 0x7fffffff)
                                  +min(d, 1-d)*(f & 0x7fffffff))
                want_bits.append(magnitude + (-(1 << 31) if n < 0 else 0))
            want = torch.tensor(want_bits, dtype=torch.int32).reshape(-1, 8).T
            for device in devices:
                with self.subTest(decay=decay, device=device):
                    shadow = a.reshape(-1, 8).T.to(device).clone()
                    raw = b.reshape(-1, 8).T.to(device).clone()
                    original = shadow.data_ptr(), shadow.stride()
                    batches = []
                    kernel = opt._round_ema_lattice

                    def lattice(x, y, p, k):
                        batches.append(x.numel())
                        return kernel(x, y, p, k)

                    with patch.object(opt, "_EMA_LATTICE_CHUNK", 37), \
                            patch.object(opt, "_round_ema_lattice", side_effect=lattice), \
                            patch.object(opt, "_exact_weight_ema_blend",
                                         side_effect=AssertionError("lattice needs no radix")):
                        opt._blend_weight_ema_(shadow, raw, decay)
                    self.assertGreater(len(batches), 1)
                    self.assertLessEqual(max(batches), 37)
                    self.assertTrue(torch.equal(shadow.cpu().view(torch.int32), want))
                    self.assertTrue(torch.equal(raw.cpu().view(torch.int32),
                                                b.reshape(-1, 8).T.view(torch.int32)))
                    self.assertEqual((shadow.data_ptr(), shadow.stride()), original)

        for decay, distance, wanted in ((.99, 150, 0x3f800002),
                                        (.99, 250, 0x3f800003),
                                        (.9, 15, 0x3f800001),
                                        (.9, 25, 0x3f800002),
                                        (.5, 3, 0x3f800002),
                                        (.5, 5, 0x3f800002)):
            shadow = torch.tensor(0x3f800000, dtype=torch.int32).view(torch.float32)
            raw = torch.tensor(0x3f800000+distance,
                               dtype=torch.int32).view(torch.float32)
            opt._blend_weight_ema_(shadow, raw, decay)
            self.assertEqual(shadow.view(torch.int32).item(), wanted)

    def test_weight_ema_common_binade_real_scheduled_state(self):
        from rgformer import optimization as opt

        # Real scheduled WeightEMA: noncontiguous parameter, packed
        # buffers, scalar, integer state, frozen parameter and an
        # unchanged constant. Preserve the borrowed state storage,
        # snapshots and raw model while rounding every update once.
        devices = [("cpu", "cpu")]
        if torch.cuda.is_available():
            devices.extend((("cuda:0", "cuda:0"), ("cuda:0", "cpu"),
                            ("cpu", "cuda:0")))
        for decay in (.99, .9, .01, .5):
            d = Fraction(decay)
            near_bits = torch.tensor([0x3f800000, 0x3fc00001, 0x3f800001,
                                      -0x40800000, -0x40400000, -0x407ffffe,
                                      0x3f900001, 0x3f900001], dtype=torch.int32)
            distance = torch.tensor([150, -250, 15, 150, -25, 35, 0, 345678],
                                    dtype=torch.int32)
            far_bits = near_bits + distance
            near, far = near_bits.view(torch.float32), far_bits.view(torch.float32)
            a, b = (near, far) if decay >= .5 else (far, near)
            for raw_device, ema_device in devices:
                with self.subTest(decay=decay, raw=raw_device, ema=ema_device):
                    model = nn.Module()
                    model.register_parameter("weight", nn.Parameter(
                        a.reshape(2, 4).T.to(raw_device).clone(), requires_grad=False))
                    model.register_buffer("aux", a[:4].to(raw_device).clone())
                    model.register_buffer("scalar", a[1].to(raw_device).clone())
                    model.register_buffer("integer", torch.tensor(7, device=raw_device))
                    ema = WeightEMA(model, dict(enabled=True, device=ema_device,
                                                decay=decay, warmup_steps=1,
                                                update_every=2))
                    self.assertTrue(ema.update(model, 1))
                    initial = ema.snapshot()
                    borrowed = ema.state_dict()
                    pointers = {name: x.data_ptr() for name, x in borrowed.items()}
                    with torch.no_grad():
                        model.weight.copy_(b.reshape(2, 4).T)
                        model.aux.copy_(b[:4])
                        model.scalar.copy_(b[1])
                        model.integer.fill_(9)
                    raw = {name: x.detach().cpu().clone()
                           for name, x in model.state_dict().items()}
                    expected = initial
                    for step in (2, 3, 4):
                        with patch.object(opt, "_EMA_PACK_ELEMENTS", 6), \
                                patch.object(opt, "_EMA_LATTICE_CHUNK", 3):
                            self.assertEqual(ema.update(model, step), step % 2 == 0)
                        if step % 2 == 0:
                            expected = {name: (
                                torch.tensor([
                                    self._nearest_fp32_rational(
                                        d*Fraction(float(x))+(1-d)*Fraction(float(y)))
                                    for x, y in zip(expected[name].flatten(),
                                                    raw[name].flatten())],
                                    dtype=torch.float32).reshape(raw[name].shape)
                                if raw[name].is_floating_point() else raw[name].clone())
                                for name in raw}
                        for name, value in borrowed.items():
                            self.assertTrue(torch.equal(value.cpu(), expected[name]))
                            self.assertEqual(value.data_ptr(), pointers[name])
                            self.assertTrue(torch.equal(model.state_dict()[name].cpu(), raw[name]))
                    self.assertTrue(torch.equal(initial["weight"], a.reshape(2, 4).T))
                    self.assertEqual(initial["integer"].item(), 7)
                    self.assertEqual(ema.last_update, 4)

    def test_weight_ema_cross_binade_all_update_distances(self):
        from rgformer import optimization as opt

        # Actual failures beyond the first-step repair, including the
        # production default decay. The final binade can differ from
        # either input's binade; rounding the fine-grid correction first
        # would also fail at a coarse-grid midpoint with a sticky tail.
        explicit = (
            (.999, 0x3c059ffb, 0x3cdf5d23, 0x3c05f022),
            (.999, 0x3c578635, 0x408bbba4, 0x3c8f6d0e),
            (.999, 0x3c3079fc, 0x4171448d, 0x3cd3adda),
            (.99, 0x3f7f7a80, 0x3f80a04d, 0x3f7f7f0b),
            (.9, 0x3f7fa275, 0x3f804726, 0x3f7fba0a),
            (.5, 0x3f7fffff, 0x3f800002, 0x3f800001),
            (.5, 0x3f7ffffe, 0x3f800002, 0x3f800000),
            (.5, 0x3f7ffffe, 0x3f800004, 0x3f800002),
            (.5, 0x3f7fffff, 0x3f800000, 0x3f800000),
        )
        for decay, n, f, want in explicit:
            for sign in (0, -(1 << 31)):
                a = torch.tensor(n+sign, dtype=torch.int32).view(torch.float32)
                b = torch.tensor(f+sign, dtype=torch.int32).view(torch.float32)
                opt._blend_weight_ema_(a, b, decay)
                self.assertEqual(a.view(torch.int32).item(), want+sign)

        # Adjacent and nonadjacent grids, zero/subnormal/normal boundary,
        # largest legal local distance and first wider fallback span,
        # very wide exponents and maximum finite values.
        pairs = [(n, f) for _, n, f, _ in explicit] + [
            (0, 0x00800000), (1, 0x00800000),
            (0x7fffff, 0x00800001), (0x7fffff, 0x01000000),
            (0, 0x057fffff), (1, 0x057fffff),
            (0, 0x04ffffff), (1, 0x04ffffff),
            (0x00800000, 0x057fffff),
            (0x3f800000, 0x447fffff), (0x3f800000, 0x44ffffff),
            (0x7effffff, 0x7f7fffff), (0x7a800000, 0x7f7fffff),
            (0, 0x7f7fffff), (1, 0x7f7fffff),
            (0x00800000, 0x7f7fffff),
        ]
        g = torch.Generator().manual_seed(154)
        for exponent in (1, 2, 30, 120, 127, 200, 244):
            for gap in (1, 2, 9, 10):
                for mantissas in torch.randint(0, 1 << 23, (3, 2),
                                               generator=g).tolist():
                    pairs.append(((exponent << 23) | mantissas[0],
                                  ((exponent+gap) << 23) | mantissas[1]))
        rows = [(n+sign, f+sign) for a, b in pairs
                for n, f in ((a, b), (b, a))
                for sign in (0, -(1 << 31))]
        near, far = (torch.tensor([row[i] for row in rows], dtype=torch.int32)
                     .view(torch.float32) for i in (0, 1))
        ne = ((near.view(torch.int32) >> 23) & 255).clamp_min(1)
        fe = ((far.view(torch.int32) >> 23) & 255).clamp_min(1)
        local_count = int(((ne-fe).abs() <= opt._EMA_CROSS_LATTICE_SPAN).sum())
        wide_count = near.numel() - local_count
        self.assertGreater(local_count, 37)
        self.assertGreater(wide_count, 19)
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for decay in (.999, .99, .9, .5, .01, .1, .25,
                      math.nextafter(.5, 0.), math.nextafter(.5, 1.),
                      2.**-24, 1.-2.**-24,
                      2.**-24*(1.+2.**-52), 2.**-25*(1.+2.**-26)):
            d = Fraction(decay)
            a, b = (near, far) if decay >= .5 else (far, near)
            want = torch.tensor([
                self._nearest_fp32_rational(d*Fraction(float(x))
                                             +(1-d)*Fraction(float(y)))
                for x, y in zip(a, b)], dtype=torch.float32).reshape(-1, 4).T
            for device in devices:
                with self.subTest(decay=decay, device=device):
                    shadow = a.reshape(-1, 4).T.to(device).clone()
                    raw = b.reshape(-1, 4).T.to(device).clone()
                    original = shadow.data_ptr(), shadow.stride()
                    local_sizes, wide_sizes = [], []
                    local_kernel = opt._round_ema_cross_lattice
                    wide_kernel = opt._exact_weight_ema_blend

                    def local(x, y, p, k):
                        local_sizes.append(x.numel())
                        return local_kernel(x, y, p, k)

                    def wide(x, y, coefficient):
                        wide_sizes.append(x.numel())
                        return wide_kernel(x, y, coefficient)

                    with patch.object(opt, "_EMA_CROSS_LATTICE_CHUNK", 37), \
                            patch.object(opt, "_EMA_EXACT_CHUNK", 19), \
                            patch.object(opt, "_round_ema_cross_lattice", side_effect=local), \
                            patch.object(opt, "_exact_weight_ema_blend", side_effect=wide):
                        opt._blend_weight_ema_(shadow, raw, decay)
                    self.assertEqual(sum(local_sizes), local_count)
                    self.assertEqual(sum(wide_sizes), wide_count)
                    self.assertLessEqual(max(local_sizes), 37)
                    self.assertLessEqual(max(wide_sizes), 19)
                    self.assertTrue(torch.equal(shadow.cpu().view(torch.int32),
                                                want.view(torch.int32)))
                    self.assertTrue(torch.equal(raw.cpu().view(torch.int32),
                                                b.reshape(-1, 4).T.view(torch.int32)))
                    self.assertEqual((shadow.data_ptr(), shadow.stride()), original)

    def test_weight_ema_cross_binade_real_scheduled_state(self):
        from rgformer import optimization as opt

        # Actual WeightEMA update, with local and wide cross-binade rows,
        # an ordinary common-binade row and an unchanged parameter lane.
        # Subsequent scheduled updates can change which kernel owns a row.
        near_bits = torch.tensor([
            0x3c059ffb, 0x3c578635, 0x3c3079fc, 0x3f7fffff,
            0x00800000, 0x7effffff, 0x3f800001, 0x3f900001],
            dtype=torch.int32)
        far_bits = torch.tensor([
            0x3cdf5d23, 0x408bbba4, 0x4171448d, 0x3f800002,
            0x7f7fffff, 0x7f7fffff, 0x3f8000a5, 0x3f900001],
            dtype=torch.int32)
        sign = torch.tensor([0, -2147483648, 0, -2147483648,
                             -2147483648, 0, -2147483648, 0],
                            dtype=torch.int32)
        near, far = ((bits | sign).view(torch.float32)
                     for bits in (near_bits, far_bits))
        devices = [("cpu", "cpu")]
        if torch.cuda.is_available():
            devices.extend((("cuda:0", "cuda:0"), ("cuda:0", "cpu"),
                            ("cpu", "cuda:0")))
        for decay in (.999, .99, .1, .5):
            d = Fraction(decay)
            a, b = (near, far) if decay >= .5 else (far, near)
            for raw_device, ema_device in devices:
                with self.subTest(decay=decay, raw=raw_device, ema=ema_device):
                    model = nn.Module()
                    model.register_parameter("weight", nn.Parameter(
                        a.reshape(2, 4).T.to(raw_device).clone(), requires_grad=False))
                    model.register_buffer("aux", a[:4].to(raw_device).clone())
                    model.register_buffer("scalar", a[4].to(raw_device).clone())
                    model.register_buffer("integer", torch.tensor(7, device=raw_device))
                    ema = WeightEMA(model, dict(enabled=True, device=ema_device,
                                                decay=decay, warmup_steps=1,
                                                update_every=2))
                    self.assertTrue(ema.update(model, 1))
                    initial = ema.snapshot()
                    borrowed = ema.state_dict()
                    identity = {name: (value.data_ptr(), value.stride())
                                for name, value in borrowed.items()}
                    with torch.no_grad():
                        model.weight.copy_(b.reshape(2, 4).T)
                        model.aux.copy_(b[:4])
                        model.scalar.copy_(b[4])
                        model.integer.fill_(9)
                    raw = {name: value.detach().cpu().clone()
                           for name, value in model.state_dict().items()}
                    expected = initial
                    for step in (2, 3, 4):
                        with patch.object(opt, "_EMA_PACK_ELEMENTS", 6), \
                                patch.object(opt, "_EMA_CROSS_LATTICE_CHUNK", 2), \
                                patch.object(opt, "_EMA_EXACT_CHUNK", 1):
                            self.assertEqual(ema.update(model, step), step % 2 == 0)
                        if step % 2 == 0:
                            expected = {name: (
                                torch.tensor([
                                    self._nearest_fp32_rational(
                                        d*Fraction(float(x))+(1-d)*Fraction(float(y)))
                                    for x, y in zip(expected[name].flatten(),
                                                    raw[name].flatten())],
                                    dtype=torch.float32).reshape(raw[name].shape)
                                if raw[name].is_floating_point() else raw[name].clone())
                                for name in raw}
                        for name, value in borrowed.items():
                            actual, want = value.cpu(), expected[name]
                            if value.is_floating_point():
                                actual, want = actual.view(torch.int32), want.view(torch.int32)
                            self.assertTrue(torch.equal(actual, want), name)
                            self.assertEqual((value.data_ptr(), value.stride()), identity[name])
                            self.assertTrue(torch.equal(model.state_dict()[name].cpu(), raw[name]))
                    self.assertTrue(torch.equal(initial["weight"], a.reshape(2, 4).T))
                    self.assertEqual(initial["integer"].item(), 7)
                    self.assertEqual(ema.last_update, 4)

    def test_weight_ema_opposite_sign_all_update_distances(self):
        from rgformer import optimization as opt

        # Baseline v4.1.154 failures outside the old cancellation band.
        # Include both the local and wider exact paths, actual default
        # decay, non-default coefficients and sign reversal.
        explicit = (
            (.999, 0x4ac90689, 0xd2ea9adb, 0xcded18f8),
            (.999, 0x45c66d56, 0xcab13046, 0x44064cf3),
            (.999, 0x173cd541, 0x9498fdfb, 0x173ca3b0),
            (.99, 0x631147b6, 0xdfb71cdf, 0x630fd022),
            (.9, 0x698585a5, 0xeaa17002, 0x68de611c),
            (.1, 0x46550dcf, 0xcb883db0, 0xcb753683),
            (.123456789, 0x7754b946, 0xfcab3b0e, 0xfc961409),
        )

        def signed(bits):
            return bits if bits < (1 << 31) else bits - (1 << 32)

        for decay, a, b, want in explicit:
            for flip in (0, 1 << 31):
                shadow = torch.tensor(signed(a ^ flip), dtype=torch.int32).view(torch.float32)
                raw = torch.tensor(signed(b ^ flip), dtype=torch.int32).view(torch.float32)
                opt._blend_weight_ema_(shadow, raw, decay)
                self.assertEqual(shadow.view(torch.int32).item(), signed(want ^ flip))

        # Stored zero, minimum subnormal, subnormal/normal, cancellation
        # into a finer normal grid, exact zero and a signed zero from a
        # nonzero residual. Span eight is local; span nine is wide.
        pairs = [(a & 0x7fffffff, b & 0x7fffffff)
                 for _, a, b, _ in explicit] + [
            (0, 1), (1, 1), (1, 2), (1, 3), (2, 3),
            (0x7fffff, 0x800000), (0x800000, 0x800001),
            (0x800000, 0x1000000), (0x1000000, 0x1000001),
            (0x3f7fffff, 0x3f800000), (0x3f800000, 0x3f800001),
            (0x3f800000, 0x3f800000), (0x3f800000, 0x40400000),
            (0x3fffffff, 0x43ffffff), (0x3fffffff, 0x447fffff),
            (0x7b7fffff, 0x7f7fffff), (0x7affffff, 0x7f7fffff),
            (0x7f7fffff, 0x7f7fffff), (0, 0x7f7fffff),
            (1, 0x7f7fffff), (0x800000, 0x7f7fffff),
        ]
        g = torch.Generator().manual_seed(155)
        for e in (1, 2, 30, 120, 127, 200, 245):
            for gap in (0, 1, 2, 8, 9):
                for m, f in torch.randint(0, 1 << 23, (3, 2), generator=g).tolist():
                    pairs.append(((e << 23) | m, ((e+gap) << 23) | f))
        rows = [(signed(n ^ flip), signed(f ^ flip ^ (1 << 31)))
                for a, b in pairs for n, f in ((a, b), (b, a))
                for flip in (0, 1 << 31)]
        a, b = (torch.tensor([r[i] for r in rows], dtype=torch.int32)
                .view(torch.float32) for i in (0, 1))
        ae = ((a.view(torch.int32) >> 23) & 255).clamp_min(1)
        be = ((b.view(torch.int32) >> 23) & 255).clamp_min(1)
        local_mask = (ae-be).abs() <= opt._EMA_OPPOSITE_LATTICE_SPAN
        local_count = int(local_mask.sum())
        wide_count = len(rows)-local_count
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for decay in (.999, .99, .9, .1, .01, .5, .25, .75, .123456789,
                      math.nextafter(.5, 0.), math.nextafter(.5, 1.),
                      2.**-24, 1.-2.**-24, 2.**-24*(1.+2.**-52)):
            d = Fraction(decay)
            exact = [d*Fraction(float(x))+(1-d)*Fraction(float(y))
                     for x, y in zip(a, b)]
            want = torch.tensor([self._nearest_fp32_rational(x) for x in exact],
                                dtype=torch.float32).reshape(-1, 4).T
            # Independent classification of those residuals that require
            # a grid finer than the local aligned unit. True zero is not
            # a finer-grid row. Lowest effective exponent needs no fallback.
            finer_count = sum(bool(local and min(e, f) > 1 and value
                                    and abs(value) < Fraction(2)**(min(e, f)-127))
                              for local, e, f, value in zip(
                                  local_mask.tolist(), ae.tolist(), be.tolist(), exact))
            for device in devices:
                with self.subTest(decay=decay, device=device):
                    shadow = a.reshape(-1, 4).T.to(device).clone()
                    raw = b.reshape(-1, 4).T.to(device).clone()
                    identity = shadow.data_ptr(), shadow.stride()
                    local_sizes, radix_sizes = [], []
                    local_kernel = opt._round_ema_opposite_lattice
                    radix_kernel = opt._exact_weight_ema_blend

                    def local(x, y, p, k):
                        local_sizes.append(x.numel())
                        return local_kernel(x, y, p, k)

                    def radix(x, y, coefficient):
                        radix_sizes.append(x.numel())
                        return radix_kernel(x, y, coefficient)

                    with patch.object(opt, "_EMA_CROSS_LATTICE_CHUNK", 37), \
                            patch.object(opt, "_EMA_EXACT_CHUNK", 19), \
                            patch.object(opt, "_round_ema_opposite_lattice", side_effect=local), \
                            patch.object(opt, "_exact_weight_ema_blend", side_effect=radix):
                        opt._blend_weight_ema_(shadow, raw, decay)
                    self.assertEqual(sum(local_sizes), local_count)
                    self.assertEqual(sum(radix_sizes), wide_count + finer_count)
                    self.assertLessEqual(max(local_sizes), 37)
                    self.assertLessEqual(max(radix_sizes), 19)
                    self.assertTrue(torch.equal(shadow.cpu().view(torch.int32),
                                                want.view(torch.int32)))
                    self.assertTrue(torch.equal(raw.cpu().view(torch.int32),
                                                b.reshape(-1, 4).T.view(torch.int32)))
                    self.assertEqual((shadow.data_ptr(), shadow.stride()), identity)

        # Exact signed-zero pairs still follow the pre-existing native
        # convention, while nonfinite propagation is not manufactured.
        a = torch.tensor([0., -0., 0., -0., float("inf"), float("nan"), -1.])
        b = torch.tensor([0., -0., -0., 0., -float("inf"), 1., float("inf")])
        for decay in (.999, .1, .5):
            near, far, t = (b, a, decay) if decay <= .5 else (a, b, 1-decay)
            expected = torch.where((a.signbit() == b.signbit()) &
                                   torch.isfinite(a) & torch.isfinite(b),
                                   torch.lerp(near, far, t),
                                   a.mul(decay).add_(b, alpha=1-decay))
            shadow = a.clone()
            opt._blend_weight_ema_(shadow, b, decay)
            self.assertTrue(torch.equal(shadow[:4].view(torch.int32),
                                        expected[:4].view(torch.int32)))
            torch.testing.assert_close(shadow[4:], expected[4:], rtol=0, atol=0,
                                       equal_nan=True)

    def test_weight_ema_opposite_sign_real_scheduled_state(self):
        from rgformer import optimization as opt

        # Real WeightEMA state, not only a standalone blend. This pack
        # includes local non-cancelling, finer cancellation, wide signs
        # and the exact-zero/underflow boundaries. Subsequent scheduled
        # updates can change a lane from opposite-sign to same-sign.
        a = torch.tensor([0x173cd541, 0x45c66d56, 0x3f800000, 0x3f800001,
                          1, 0x7f7fffff, 0x3f800000, 0x4ac90689],
                         dtype=torch.int32).view(torch.float32)
        b = torch.tensor([0x1498fdfb, 0x4ab13046, 0x3f800001, 0x3f800000,
                          2, 0x7f7fffff, 0x3f800000, 0x52ea9adb],
                         dtype=torch.int32).view(torch.float32).neg()
        devices = [("cpu", "cpu")]
        if torch.cuda.is_available():
            devices.extend((("cuda:0", "cuda:0"), ("cuda:0", "cpu"),
                            ("cpu", "cuda:0")))
        for decay in (.999, .1, .5):
            d = Fraction(decay)
            for raw_device, ema_device in devices:
                with self.subTest(decay=decay, raw=raw_device, ema=ema_device):
                    model = nn.Module()
                    model.register_parameter("weight", nn.Parameter(
                        a.reshape(2, 4).T.to(raw_device).clone()))
                    model.register_buffer("aux", a[:4].to(raw_device).clone())
                    model.register_buffer("scalar", a[4].to(raw_device).clone())
                    model.register_buffer("integer", torch.tensor(7, device=raw_device))
                    ema = WeightEMA(model, dict(enabled=True, device=ema_device,
                                                decay=decay, warmup_steps=1,
                                                update_every=2))
                    self.assertTrue(ema.update(model, 1))
                    initial = ema.snapshot()
                    borrowed = ema.state_dict()
                    identity = {name: (v.data_ptr(), v.stride())
                                for name, v in borrowed.items()}
                    with torch.no_grad():
                        model.weight.copy_(b.reshape(2, 4).T)
                        model.aux.copy_(b[:4])
                        model.scalar.copy_(b[4])
                        model.integer.fill_(9)
                    raw = {name: v.detach().cpu().clone()
                           for name, v in model.state_dict().items()}
                    expected = initial
                    for step in (2, 3, 4):
                        with patch.object(opt, "_EMA_PACK_ELEMENTS", 6), \
                                patch.object(opt, "_EMA_CROSS_LATTICE_CHUNK", 2), \
                                patch.object(opt, "_EMA_EXACT_CHUNK", 1):
                            self.assertEqual(ema.update(model, step), step % 2 == 0)
                        if step % 2 == 0:
                            expected = {name: (
                                torch.tensor([self._nearest_fp32_rational(
                                    d*Fraction(float(x))+(1-d)*Fraction(float(y)))
                                    for x, y in zip(expected[name].flatten(),
                                                    raw[name].flatten())],
                                    dtype=torch.float32).reshape(raw[name].shape)
                                if raw[name].is_floating_point() else raw[name].clone())
                                for name in raw}
                        for name, value in borrowed.items():
                            actual, want = value.cpu(), expected[name]
                            if value.is_floating_point():
                                actual, want = actual.view(torch.int32), want.view(torch.int32)
                            self.assertTrue(torch.equal(actual, want), name)
                            self.assertEqual((value.data_ptr(), value.stride()), identity[name])
                            self.assertTrue(torch.equal(model.state_dict()[name].cpu(), raw[name]))
                    self.assertTrue(torch.equal(initial["weight"], a.reshape(2, 4).T))
                    self.assertEqual(initial["integer"].item(), 7)
                    self.assertEqual(ema.last_update, 4)

    def test_weight_ema_first_update_cross_binade_real_state(self):
        from rgformer import optimization as opt

        # A change of exponent alters the adjacent spacing. Exercise both
        # directions across powers of two, including the exact midpoint
        # on the side with the smaller spacing, plus common-binade rows.
        devices = [("cpu", "cpu")]
        if torch.cuda.is_available():
            devices.extend((("cuda:0", "cuda:0"), ("cuda:0", "cpu"),
                            ("cpu", "cuda:0")))
        for decay, rows in (
                (.99, [(0x3f7ffff4, 0x3f800013),
                       (0x3f800000, 0x3f7fffce),
                       (0x3f800000, 0x3f800032)]),
                (.9, [(0x3f7fffff, 0x3f800002),
                      (0x3f800000, 0x3f7ffffb),
                      (0x3f800000, 0x3f800005)]),
                (.01, [(0x3f7ffff4, 0x3f800013),
                       (0x3f800000, 0x3f7fffce),
                       (0x3f800000, 0x3f800032)]),
                (.5, [(0x3f7fffff, 0x3f800000),
                      (0x3f800000, 0x3f7fffff),
                      (0x3f800001, 0x3f800002)])):
            d = Fraction(decay)
            near, far = (torch.tensor([bits + sign for row in rows
                                       for sign in (0, -(1 << 31))
                                       for bits in [row[i]]],
                                      dtype=torch.int32).view(torch.float32)
                         for i in (0, 1))
            a, b = (near, far) if decay >= .5 else (far, near)
            for raw_device, ema_device in devices:
                with self.subTest(decay=decay, raw=raw_device, ema=ema_device):
                    model = nn.Module()
                    model.register_parameter("weight", nn.Parameter(
                        a.reshape(3, 2).T.to(raw_device).clone()))
                    model.register_buffer("aux", a[:2].to(raw_device).clone())
                    model.register_buffer("scalar", a[4].to(raw_device).clone())
                    model.register_buffer("integer", torch.tensor(7, device=raw_device))
                    ema = WeightEMA(model, dict(enabled=True, device=ema_device,
                                                decay=decay, warmup_steps=1,
                                                update_every=2))
                    self.assertTrue(ema.update(model, 1))
                    initial = ema.snapshot()
                    borrowed = ema.state_dict()
                    pointers = {name: value.data_ptr() for name, value in borrowed.items()}
                    with torch.no_grad():
                        model.weight.copy_(b.reshape(3, 2).T)
                        model.aux.copy_(b[:2])
                        model.scalar.copy_(b[4])
                        model.integer.fill_(9)
                    raw = {name: value.detach().cpu().clone()
                           for name, value in model.state_dict().items()}
                    # Exercise direct noncontiguous weight, a small pack
                    # and multiple cross-binade exact work blocks.
                    with patch.object(opt, "_EMA_PACK_ELEMENTS", 3), \
                            patch.object(opt, "_EMA_EXACT_CHUNK", 2):
                        self.assertTrue(ema.update(model, 2))
                    for name in ("weight", "aux", "scalar"):
                        expected = torch.tensor([
                            self._nearest_fp32_rational(d*Fraction(float(x))
                                                         +(1-d)*Fraction(float(y)))
                            for x, y in zip(initial[name].flatten(), raw[name].flatten())],
                            dtype=torch.float32).reshape(initial[name].shape)
                        self.assertTrue(torch.equal(borrowed[name].cpu().view(torch.int32),
                                                    expected.view(torch.int32)))
                    self.assertEqual(borrowed["integer"].item(), 9)
                    second = ema.snapshot()
                    self.assertFalse(ema.update(model, 3))
                    for name, value in borrowed.items():
                        self.assertTrue(torch.equal(value.cpu(), second[name]))
                        self.assertEqual(value.data_ptr(), pointers[name])
                        self.assertTrue(torch.equal(model.state_dict()[name].cpu(), raw[name]))
                    # Initial snapshot remains independent of subsequent updates.
                    self.assertTrue(torch.equal(initial["weight"], a.reshape(3, 2).T))
                    self.assertEqual(initial["integer"].item(), 7)
                    self.assertEqual(ema.last_update, 3)

    def test_weight_ema_unit_rounded_major_coefficient(self):
        from rgformer import optimization as opt

        # For either dominant endpoint, the larger FP32 coefficient
        # becomes one. A two-term native blend of +/-1 incorrectly
        # retained 1 instead of the next smaller normal FP32 value.
        u = 2. ** -149
        maximum = torch.finfo(torch.float32).max
        near = torch.tensor([1., -1., 1., -1., 1.+2.**-23, -1.-2.**-23,
                             2.**-126, -2.**-126, maximum, -maximum,
                             0., 0., u, -u, 1., -1., 1.25, -1.25,
                             2., -2., 1., -1., 1., -1.])
        far = torch.tensor([-1., 1., -4., 4., 0., 0.,
                            -1., 1., -maximum, maximum,
                            2.**100, -2.**100, -u, u,
                            1.5, -1.5, .25, -.25,
                            1., -1., 1., -1., 0., -0.])
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        decays = (2.**-25, 1.-2.**-25,
                  math.nextafter(2.**-25, 0.),
                  math.nextafter(2.**-25, 1.),  # host complement still rounds to midpoint
                  math.nextafter(1.-2.**-25, 1.),
                  2.**-26, 1.-2.**-26, 2.**-53, 1.-2.**-53,
                  (1.+2.**-24)*2.**-80, 2.**-160, 2.**-1074)
        for decay in decays:
            a, b = (far, near) if decay < .5 else (near, far)
            d = Fraction(decay)
            expected = torch.tensor([
                self._nearest_fp32_rational(d*Fraction(float(x))
                                             +(1-d)*Fraction(float(y)))
                for x, y in zip(a, b)], dtype=torch.float32)
            if min(decay, 1.-decay) == 2.**-25:
                self.assertEqual(expected[0].item(), 1.-2.**-24)
                self.assertEqual(expected[1].item(), -1.+2.**-24)
            for device in devices:
                with self.subTest(decay=decay, device=device):
                    shadow = a.reshape(4, 6).T.to(device).clone()
                    raw = b.reshape(4, 6).T.to(device).clone()
                    ptr, stride = shadow.data_ptr(), shadow.stride()
                    with patch.object(opt, "_EMA_EXACT_CHUNK", 3):
                        opt._blend_weight_ema_(shadow, raw, decay)
                    self.assertTrue(torch.equal(shadow.cpu().view(torch.int32),
                                                expected.reshape(4, 6).T.view(torch.int32)))
                    self.assertTrue(torch.equal(raw.cpu().view(torch.int32),
                                                b.reshape(4, 6).T.view(torch.int32)))
                    self.assertEqual(shadow.data_ptr(), ptr)
                    self.assertEqual(shadow.stride(), stride)

        # These close or smaller same-sign endpoints cannot cross the
        # smaller adjacent half-gap, even at the limiting coefficient.
        # Do not send a whole nearly stationary model through radix work.
        near = torch.tensor([1., -1., 1.25, -1.25, 2., -2., u, -u,
                             2.**-126, -2.**-126, 1., -1.])
        far = torch.tensor([1.5, -1.5, .25, -.25, 0., -0., 2*u, -2*u,
                            u, -u, 1., -1.])
        for decay in (2.**-25, 1.-2.**-25):
            a, b = (far, near) if decay < .5 else (near, far)
            a = a.clone()
            with patch.object(opt, "_exact_weight_ema_blend",
                              side_effect=AssertionError("stable lanes need no radix work")):
                opt._blend_weight_ema_(a, b, decay)
            self.assertTrue(torch.equal(a.view(torch.int32), near.view(torch.int32)))

        # Nonfinite lanes must keep native positive-decay propagation.
        for decay in (2.**-25, 1.-2.**-25):
            a = torch.tensor([float("inf"), float("nan"), 1., -1., float("inf")])
            b = torch.tensor([1., 2., float("inf"), float("nan"), -float("inf")])
            expected = a.mul(decay).add_(b, alpha=1.-decay)
            opt._blend_weight_ema_(a, b, decay)
            torch.testing.assert_close(a, expected, rtol=0, atol=0, equal_nan=True)

        # The ordinary configured decay and values beyond the actual
        # host-complement midpoint retain the original branch.
        for decay in (.999, 2.**-25 + 2.**-53,
                      math.nextafter(1.-2.**-25, 0.)):
            with patch.object(opt, "_blend_near_endpoint_ema_",
                              side_effect=AssertionError("ordinary decay")):
                opt._blend_weight_ema_(torch.tensor([1., -1.]),
                                       torch.tensor([2., -2.]), decay)

    def test_weight_ema_unit_rounded_coefficient_real_state(self):
        from rgformer import optimization as opt

        devices = [("cpu", "cpu")]
        if torch.cuda.is_available():
            devices.extend((("cuda:0", "cuda:0"), ("cuda:0", "cpu"),
                            ("cpu", "cuda:0")))
        for decay in (2.**-25, 1.-2.**-25):
            d = Fraction(decay)
            for raw_device, ema_device in devices:
                with self.subTest(decay=decay, raw=raw_device, ema=ema_device):
                    m = nn.Module()
                    initial = torch.tensor([[1., -1.], [2., -2.]], device=raw_device)
                    incoming = -initial
                    m.register_parameter("weight", nn.Parameter(initial.T.clone()))
                    m.register_buffer("scalar", torch.tensor(1., device=raw_device))
                    m.register_buffer("aux", torch.tensor(-1., device=raw_device))
                    m.register_buffer("integer", torch.tensor(7, device=raw_device))
                    ema = WeightEMA(m, dict(enabled=True, device=ema_device,
                                            decay=decay, warmup_steps=1,
                                            update_every=2))
                    self.assertTrue(ema.update(m, 1))
                    before = ema.snapshot()
                    borrowed = ema.state_dict()
                    pointers = {name: value.data_ptr() for name, value in borrowed.items()}
                    with torch.no_grad():
                        m.weight.copy_(incoming.T)
                        m.scalar.fill_(-1.)
                        m.aux.fill_(1.)
                        m.integer.fill_(9)
                    # Force the single-large-entry and multi-entry pack paths.
                    with patch.object(opt, "_EMA_PACK_ELEMENTS", 3):
                        self.assertTrue(ema.update(m, 2))
                    for name in ("weight", "scalar", "aux"):
                        expected = torch.tensor([
                            self._nearest_fp32_rational(d*Fraction(float(x))
                                                         +(1-d)*Fraction(float(y)))
                            for x, y in zip(before[name].flatten(),
                                            m.state_dict()[name].cpu().flatten())],
                            dtype=torch.float32).reshape(before[name].shape)
                        self.assertTrue(torch.equal(borrowed[name].cpu().view(torch.int32),
                                                    expected.view(torch.int32)))
                    self.assertEqual(abs(borrowed["scalar"].item()), 1.-2.**-24)
                    self.assertEqual(borrowed["integer"].item(), 9)
                    second = ema.snapshot()
                    self.assertFalse(ema.update(m, 3))
                    for name in borrowed:
                        self.assertTrue(torch.equal(borrowed[name].cpu(), second[name]))
                    self.assertTrue(ema.update(m, 4))
                    for name in ("weight", "scalar", "aux"):
                        expected = torch.tensor([
                            self._nearest_fp32_rational(d*Fraction(float(x))
                                                         +(1-d)*Fraction(float(y)))
                            for x, y in zip(second[name].flatten(),
                                            m.state_dict()[name].cpu().flatten())],
                            dtype=torch.float32).reshape(second[name].shape)
                        self.assertTrue(torch.equal(borrowed[name].cpu().view(torch.int32),
                                                    expected.view(torch.int32)))
                    self.assertEqual(ema.last_update, 4)
                    self.assertEqual(before["scalar"].item(), 1.)
                    self.assertEqual(m.scalar.item(), -1.)
                    torch.testing.assert_close(m.weight.detach(), incoming.T, rtol=0, atol=0)
                    for name, value in ema.state_dict().items():
                        self.assertIs(value, borrowed[name])
                        self.assertEqual(value.data_ptr(), pointers[name])
                        self.assertFalse(value.requires_grad)

    def test_weight_ema_subnormal_decay_exact_finite_blend(self):
        from rgformer import optimization as opt

        u = 2. ** -149
        largest = torch.finfo(torch.float32).max
        # Normal nonzero recovered products, cancellation, halfway
        # rounding with a very distant sticky contribution, signed
        # subnormals, ordinary equal endpoints and opposite extremes.
        before = torch.tensor([2.**100, -2.**100, 2.**100, 2.**100,
                               2.**127, -2.**127, largest, -largest,
                               u, -u, 0., 0., 1., -1., 3., -3.])
        after = torch.tensor([0., 0., 2.**-140, -2.**-140,
                              -1., 1., -largest, largest,
                              0., 0., u, -u, 1., -1., 4., -4.])
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for decay in (2.**-160, (1.+2.**-24)*2.**-160, 2.**-127,
                      math.nextafter(2.**-126, 0.), 2.**-149,
                      2.**-278, 2.**-1074):
            d = Fraction(decay)
            expected = torch.tensor([
                self._nearest_fp32_rational(d*Fraction(float(x))
                                             +(1-d)*Fraction(float(y)))
                for x, y in zip(before, after)], dtype=torch.float32)
            for device in devices:
                with self.subTest(decay=decay, device=device):
                    shadow = before.reshape(4, 4).T.to(device).clone()
                    raw = after.reshape(4, 4).T.to(device).clone()
                    ptr = shadow.data_ptr()
                    with patch.object(opt, "_EMA_EXACT_CHUNK", 3):
                        opt._blend_weight_ema_(shadow, raw, decay)
                    self.assertEqual(shadow.data_ptr(), ptr)
                    torch.testing.assert_close(shadow.cpu(), expected.reshape(4, 4).T,
                                               rtol=0, atol=0)
                    torch.testing.assert_close(raw.cpu(), after.reshape(4, 4).T,
                                               rtol=0, atol=0)
        # Explicit reproducer, and opposite sides of an exact midpoint.
        actual = before.clone()
        opt._blend_weight_ema_(actual, after, 2.**-160)
        self.assertEqual(actual[0].item(), 2.**-60)
        actual = before.clone()
        opt._blend_weight_ema_(actual, after, (1.+2.**-24)*2.**-160)
        self.assertEqual(actual[0].item(), 2.**-60)
        self.assertEqual(actual[2].item(), 2.**-60 + 2.**-83)
        self.assertEqual(actual[3].item(), 2.**-60)

        # Finite nonzero sources far from the tiny correction should
        # never enter the bounded radix workspace. Default decay never
        # enters the new path at all.
        for decay in (2.**-160, .999):
            a = torch.tensor([1., -2., 3., -4.])
            b = torch.tensor([2., -1., 4., -3.])
            with patch.object(opt, "_exact_weight_ema_blend",
                              side_effect=AssertionError("unneeded exact work")):
                opt._blend_weight_ema_(a, b, decay)
            if decay == 2.**-160:
                torch.testing.assert_close(a, b, rtol=0, atol=0)

        # Nonfinite inputs retain native propagation; the formal AdamW
        # guard separately rejects corrupted optimizer state.
        a = torch.tensor([float("inf"), float("nan"), 1., -1.])
        b = torch.tensor([1., 2., float("inf"), float("nan")])
        d = 2.**-160
        expected = a.mul(d).add_(b, alpha=1.-d)
        opt._blend_weight_ema_(a, b, d)
        torch.testing.assert_close(a, expected, rtol=0, atol=0, equal_nan=True)

    def test_weight_ema_subnormal_decay_real_state_schedule(self):
        from rgformer import optimization as opt

        devices = [("cpu", "cpu")]
        if torch.cuda.is_available():
            devices.extend((("cuda:0", "cuda:0"), ("cuda:0", "cpu"),
                            ("cpu", "cuda:0")))
        for raw_device, ema_device in devices:
            with self.subTest(raw=raw_device, ema=ema_device):
                m = nn.Module()
                m.register_parameter("weight", nn.Parameter(
                    torch.tensor([[2.**100, -2.**100], [1., 2.]],
                                 device=raw_device).T))
                m.register_buffer("scalar", torch.tensor(2.**100, device=raw_device))
                m.register_buffer("scalar2", torch.tensor(-2.**100, device=raw_device))
                m.register_buffer("integer", torch.tensor(7, device=raw_device))
                m.register_buffer("empty", torch.empty(0, device=raw_device))
                ema = WeightEMA(m, dict(enabled=True, device=ema_device,
                                        decay=2.**-160, warmup_steps=1,
                                        update_every=2))
                self.assertTrue(ema.update(m, 1))
                before = ema.snapshot()
                borrowed = ema.state_dict()
                pointers = {name: value.data_ptr() for name, value in borrowed.items()}
                with torch.no_grad():
                    m.weight.zero_()
                    m.scalar.zero_()
                    m.scalar2.zero_()
                    m.integer.fill_(9)
                # Exercise both bounded multi-entry packing and the individual path.
                with patch.object(opt, "_EMA_PACK_ELEMENTS", 4):
                    self.assertTrue(ema.update(m, 2))
                expected = torch.tensor([[2.**-60, -2.**-60], [0., 0.]]).T
                torch.testing.assert_close(borrowed["weight"].cpu(), expected, rtol=0, atol=0)
                self.assertEqual(borrowed["scalar"].item(), 2.**-60)
                self.assertEqual(borrowed["scalar2"].item(), -2.**-60)
                self.assertEqual(borrowed["integer"].item(), 9)
                self.assertEqual(m.weight.detach().count_nonzero().item(), 0)
                self.assertEqual(before["scalar"].item(), 2.**100)
                with torch.no_grad():
                    m.scalar.fill_(1.)
                self.assertFalse(ema.update(m, 3))
                self.assertEqual(borrowed["scalar"].item(), 2.**-60)
                self.assertEqual(ema.last_update, 3)
                for name, value in ema.state_dict().items():
                    self.assertIs(value, borrowed[name])
                    self.assertEqual(value.data_ptr(), pointers[name])
                    self.assertFalse(value.requires_grad)

    def test_weight_ema_normal_decay_tiny_result_exact_blend(self):
        from rgformer import optimization as opt

        u = 2. ** -149
        # Exercise same/opposite signs, zero endpoints, true cancellation,
        # ties, both signs of underflow, and the lowest normal binade.
        units = torch.arange(-12, 13, dtype=torch.float32)
        a = units.repeat_interleave(units.numel()) * u
        b = units.repeat(units.numel()) * u
        # The default decay itself used to lose a full subnormal unit.
        aa = torch.tensor([-8089677, -4330008, -13949374, 15763536,
                           8388607, 8388608, 16777215, -8388608,
                           1, -1, 0, 0, 8388608, -8388607, 8388609])
        bb = torch.tensor([14443881, 31450, 9448479, -4557171,
                           8388608, 8388607, 16777216, -8388607,
                           0, 0, 1, -1, 8388608, -8388607, 8388607])
        a = torch.cat((a, aa.float() * u))
        b = torch.cat((b, bb.float() * u))
        # 640 entries -> a genuinely strided view. The original EC-147
        # helper still receives bounded 1-D gathered rows.
        a, b = a.reshape(32, 20).T, b.reshape(32, 20).T
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for decay in (.1, .3, .5, .75, .999, 2.**-126, 1.-2.**-53):
            d = Fraction(decay)
            expected = torch.tensor([
                self._nearest_fp32_rational(d*Fraction(float(x))
                                             +(1-d)*Fraction(float(y)))
                for x, y in zip(a.flatten(), b.flatten())
            ], dtype=torch.float32).reshape(a.shape)
            for device in devices:
                with self.subTest(decay=decay, device=device):
                    shadow, raw = a.to(device).clone(), b.to(device).clone()
                    ptr = shadow.data_ptr()
                    with patch.object(opt, "_EMA_EXACT_CHUNK", 113):
                        opt._blend_weight_ema_(shadow, raw, decay)
                    self.assertEqual(shadow.data_ptr(), ptr)
                    self.assertTrue(torch.equal(shadow.cpu().view(torch.int32),
                                                expected.view(torch.int32)))
                    self.assertTrue(torch.equal(raw.cpu().view(torch.int32),
                                                b.view(torch.int32)))

        # An initially normal cancellation residual must be routed to
        # exact rounding after the existing compensation. Also cover a
        # normal decay whose product with a zero source is subnormal.
        for decay, before, after in (
                (.1, [9*2.**-95, -9*2.**-95], [-2.**-95, 2.**-95]),
                (.3, [7*2.**-95, -7*2.**-95], [-3*2.**-95, 3*2.**-95]),
                (2.**-126, [2.**-23, -2.**-24], [0., 0.])):
            a0, b0 = torch.tensor(before), torch.tensor(after)
            d = Fraction(decay)
            expected = torch.tensor([
                self._nearest_fp32_rational(d*Fraction(float(x))
                                             +(1-d)*Fraction(float(y)))
                for x, y in zip(a0, b0)], dtype=torch.float32)
            for device in devices:
                actual = a0.to(device).clone()
                original = opt._exact_weight_ema_blend
                with patch.object(opt, "_exact_weight_ema_blend",
                                  wraps=original) as exact:
                    opt._blend_weight_ema_(actual, b0.to(device), decay)
                self.assertGreater(exact.call_count, 0)
                self.assertTrue(torch.equal(actual.cpu().view(torch.int32),
                                            expected.view(torch.int32)))

        # No radix work for ordinary weights, exact constant states or
        # pairs of zero endpoints. Native nonfinite semantics survive.
        a0 = torch.tensor([1., -2., 0., -0., u, -u, float("inf"), 2.])
        b0 = torch.tensor([2., -3., -0., 0., u, -u, 1., float("nan")])
        with patch.object(opt, "_exact_weight_ema_blend",
                          side_effect=AssertionError("unneeded exact work")):
            opt._blend_weight_ema_(a0, b0, .999)
        self.assertEqual(a0[4].item(), u)
        self.assertEqual(a0[5].item(), -u)
        self.assertTrue(torch.isinf(a0[6]))
        self.assertTrue(torch.isnan(a0[7]))

    def test_weight_ema_normal_decay_tiny_real_state_schedule(self):
        from rgformer import optimization as opt

        u = 2. ** -149
        devices = [("cpu", "cpu")]
        if torch.cuda.is_available():
            devices.extend((("cuda:0", "cuda:0"), ("cpu", "cuda:0"),
                            ("cuda:0", "cpu")))
        before = torch.tensor([[-8089677, -4330008],
                               [-13949374, 15763536]], dtype=torch.float32).T * u
        after = torch.tensor([[14443881, 31450],
                              [9448479, -4557171]], dtype=torch.float32).T * u
        expected = torch.tensor([[-8067143, -4325647],
                                 [-13925976, 15743215]], dtype=torch.float32).T * u
        for raw_device, ema_device in devices:
            with self.subTest(raw=raw_device, ema=ema_device):
                m = nn.Module()
                m.register_parameter("weight", nn.Parameter(before.to(raw_device).clone()))
                m.register_buffer("scalar", before[0, 0].to(raw_device).clone())
                m.register_buffer("scalar2", before[1, 1].to(raw_device).clone())
                m.register_buffer("constant", torch.tensor(u, device=raw_device))
                m.register_buffer("integer", torch.tensor(7, device=raw_device))
                ema = WeightEMA(m, dict(enabled=True, device=ema_device,
                                        decay=.999, warmup_steps=1, update_every=2))
                self.assertTrue(ema.update(m, 1))
                borrowed = ema.state_dict()
                initial = ema.snapshot()
                pointers = {name: value.data_ptr() for name, value in borrowed.items()}
                with torch.no_grad():
                    m.weight.copy_(after.to(raw_device))
                    m.scalar.copy_(after[0, 0].to(raw_device))
                    m.scalar2.copy_(after[1, 1].to(raw_device))
                    m.integer.fill_(9)
                # Individual large state plus packed scalar buffers.
                with patch.object(opt, "_EMA_PACK_ELEMENTS", 3):
                    self.assertTrue(ema.update(m, 2))
                for name, want in (("weight", expected),
                                   ("scalar", expected[0, 0]),
                                   ("scalar2", expected[1, 1])):
                    self.assertTrue(torch.equal(borrowed[name].cpu().view(torch.int32),
                                                want.view(torch.int32)))
                self.assertEqual(borrowed["constant"].item(), u)
                self.assertEqual(borrowed["integer"].item(), 9)
                self.assertTrue(torch.equal(initial["weight"], before))
                self.assertTrue(torch.equal(m.weight.detach().cpu(), after))
                self.assertFalse(ema.update(m, 3))
                for name, value in ema.state_dict().items():
                    self.assertIs(value, borrowed[name])
                    self.assertEqual(value.data_ptr(), pointers[name])
                    self.assertFalse(value.requires_grad)
                self.assertEqual(ema.last_update, 3)
                self.assertTrue(torch.equal(ema.snapshot()["weight"], expected))

    def test_weight_ema_safe_word_cancellation_rounds_sticky_once(self):
        from rgformer import optimization as opt

        # In EC-149 the old common-exponent safety check accepted these
        # normal residuals. Two-word accumulation retained the midpoint,
        # but lost the tiny positive complement, producing the even lower
        # neighbor rather than the correctly rounded upper neighbor.
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for power in (72, 73, 74, 75):
            decay = 2.**-power * (1. + 2.**-25 + 2.**-48)
            a = torch.tensor([2.**power, -2.**power,
                              2.**power, -2.**power, 1., -2., 1., -1.])
            b = torch.tensor([-1.+2.**-24, 1.-2.**-24,
                              -1.-2.**-23, 1.+2.**-23, 2., -3., -2., 2.])
            d = Fraction(decay)
            expected = torch.tensor([
                self._nearest_fp32_rational(d*Fraction(float(x))
                                             +(1-d)*Fraction(float(y)))
                for x, y in zip(a[:4], b[:4])], dtype=torch.float32)
            self.assertEqual(expected[0].item(), 3*2.**-25 + 2.**-47)
            self.assertEqual(expected[1].item(), -expected[0].item())
            self.assertTrue((expected.abs() > 2.**-125).all())
            # More than one actual integer workspace, with interleaved
            # ordinary lanes, both signs and non-contiguous state.
            a, b = a.repeat(1025, 1).T, b.repeat(1025, 1).T
            for device in devices:
                with self.subTest(power=power, device=device):
                    shadow, raw = a.to(device).clone(), b.to(device).clone()
                    native = torch.where(
                        torch.signbit(shadow) == torch.signbit(raw),
                        torch.lerp(raw, shadow, decay),
                        shadow.mul(decay).add_(raw, alpha=1.-decay))
                    want = native.clone()
                    want[:4] = expected.to(device)[:, None]
                    ptr, stride = shadow.data_ptr(), shadow.stride()
                    sizes = []
                    kernel = opt._exact_weight_ema_blend

                    def exact(x, y, coefficient):
                        sizes.append(x.numel())
                        self.assertEqual(coefficient, decay)
                        return kernel(x, y, coefficient)

                    with patch.object(opt, "_exact_weight_ema_blend",
                                      side_effect=exact):
                        opt._blend_weight_ema_(shadow, raw, decay)
                    self.assertEqual(sum(sizes), 4100)
                    self.assertGreater(len(sizes), 1)
                    self.assertLessEqual(max(sizes), opt._EMA_EXACT_CHUNK)
                    self.assertTrue(torch.equal(shadow.view(torch.int32),
                                                want.view(torch.int32)))
                    self.assertEqual(shadow.data_ptr(), ptr)
                    self.assertEqual(shadow.stride(), stride)
                    self.assertTrue(torch.equal(raw.cpu().view(torch.int32),
                                                b.view(torch.int32)))

    def test_weight_ema_safe_word_cancellation_real_scheduled_state(self):
        # Include the previously "safe" normal midpoint, a real zero,
        # ordinary same-sign state and non-floating buffer. Verify warmup,
        # skipped steps, packed state identity and independent snapshots.
        decay = 2.**-73 * (1. + 2.**-25 + 2.**-48)
        before = torch.tensor([2.**73, -2.**73, 0., 1.])
        after = torch.tensor([-1.+2.**-24, 1.-2.**-24, 0., 2.])
        d = Fraction(decay)
        expected = torch.tensor([
            self._nearest_fp32_rational(d*Fraction(float(x))
                                         +(1-d)*Fraction(float(y)))
            for x, y in zip(before, after)], dtype=torch.float32)
        devices = [("cpu", "cpu")]
        if torch.cuda.is_available():
            devices.extend((("cuda:0", "cuda:0"), ("cpu", "cuda:0"),
                            ("cuda:0", "cpu")))
        for raw_device, ema_device in devices:
            with self.subTest(raw=raw_device, ema=ema_device):
                model = nn.Module()
                model.register_parameter("weight", nn.Parameter(before.to(raw_device).clone()))
                model.register_buffer("scalar", before[0].to(raw_device).clone())
                model.register_buffer("floating", before[1:3].to(raw_device).clone())
                model.register_buffer("integer", torch.tensor(3, device=raw_device))
                ema = WeightEMA(model, dict(enabled=True, device=ema_device,
                                            decay=decay, warmup_steps=1, update_every=3))
                self.assertTrue(ema.update(model, 1))
                borrowed = ema.state_dict()
                original = ema.snapshot()
                pointers = {name: value.data_ptr() for name, value in borrowed.items()}
                with torch.no_grad():
                    model.weight.copy_(after.to(raw_device))
                    model.scalar.copy_(after[0].to(raw_device))
                    model.floating.copy_(after[1:3].to(raw_device))
                    model.integer.fill_(9)
                self.assertFalse(ema.update(model, 2))
                self.assertTrue(torch.equal(borrowed["weight"].cpu(), before))
                self.assertTrue(ema.update(model, 3))
                for name, want in (("weight", expected), ("scalar", expected[0]),
                                   ("floating", expected[1:3])):
                    self.assertTrue(torch.equal(borrowed[name].cpu().view(torch.int32),
                                                want.view(torch.int32)))
                self.assertEqual(borrowed["integer"].item(), 9)
                self.assertEqual(ema.last_update, 3)
                self.assertTrue(torch.equal(model.weight.detach().cpu(), after))
                self.assertTrue(torch.equal(original["weight"], before))
                for name, value in ema.state_dict().items():
                    self.assertIs(value, borrowed[name])
                    self.assertEqual(value.data_ptr(), pointers[name])
                    self.assertFalse(value.requires_grad)
                copy = ema.snapshot()
                copy["weight"].zero_()
                self.assertTrue(torch.equal(borrowed["weight"].cpu(), expected))

    def test_weight_ema_wide_normal_cancellation_exact_fallback(self):
        from rgformer import optimization as opt

        # A small *normal* decay can have a coefficient correction near the
        # main products and a complement correction >76 exponents away.
        # The old common-unit bound rejected the whole repair, even when
        # the first correction changed a normal residual by 50%.
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for exponent, tail in (
                (80, 2.**-25), (100, 2.**-25), (100, -2.**-25),
                (100, 2.**-25 + 2.**-48), (126, 2.**-25)):
            decay = 2.**-exponent * (1. + tail)
            a = torch.tensor([2.**exponent, -2.**exponent,
                              2.**exponent, -2.**exponent])
            b = torch.tensor([-1. + 2.**-24, 1. - 2.**-24,
                              -1. - 2.**-23, 1. + 2.**-23])
            d = Fraction(decay)
            expected = torch.tensor([
                self._nearest_fp32_rational(d*Fraction(float(x))
                                             +(1-d)*Fraction(float(y)))
                for x, y in zip(a, b)], dtype=torch.float32)
            self.assertTrue((expected.abs() > 2.**-125).all())
            # For the explicit midpoint, the distant complement is a
            # sticky bit; rounding through a host double would lose it.
            if tail == 2.**-25 + 2.**-48:
                self.assertEqual(expected[0].item(), 3*2.**-25 + 2.**-47)
                self.assertEqual(expected[1].item(), -expected[0].item())
            # Cross the real 4096-row bound and retain strided storage.
            # Include ordinary same-sign and opposite-sign lanes in the
            # same compaction; they must never enter the integer kernel.
            a = torch.cat((a, torch.tensor([1., -2., 1., -1.])))
            b = torch.cat((b, torch.tensor([2., -3., -2., 2.])))
            a, b = a.repeat(1025, 1).T, b.repeat(1025, 1).T
            ordinary = torch.where(
                torch.signbit(a) == torch.signbit(b),
                torch.lerp(b, a, decay), a.mul(decay).add_(b, alpha=1.-decay))
            wanted = ordinary.clone()
            wanted[:4] = expected[:, None]
            for device in devices:
                with self.subTest(exponent=exponent, tail=tail, device=device):
                    shadow, raw = a.to(device).clone(), b.to(device).clone()
                    ptr = shadow.data_ptr()
                    stride = shadow.stride()
                    batches = []
                    kernel = opt._exact_weight_ema_blend

                    def exact(x, y, coefficient):
                        batches.append(x.numel())
                        self.assertEqual(coefficient, decay)
                        return kernel(x, y, coefficient)

                    with patch.object(opt, "_exact_weight_ema_blend",
                                      side_effect=exact):
                        opt._blend_weight_ema_(shadow, raw, decay)
                    self.assertEqual(sum(batches), 4100)
                    self.assertGreater(len(batches), 1)
                    self.assertLessEqual(max(batches), opt._EMA_EXACT_CHUNK)
                    self.assertEqual(shadow.data_ptr(), ptr)
                    self.assertEqual(shadow.stride(), stride)
                    self.assertTrue(torch.equal(shadow.cpu().view(torch.int32),
                                                wanted.view(torch.int32)))
                    self.assertTrue(torch.equal(raw.cpu().view(torch.int32),
                                                b.view(torch.int32)))

    def test_weight_ema_wide_normal_cancellation_real_state(self):
        from rgformer import optimization as opt

        decay = 2.**-100 * (1. + 2.**-25 + 2.**-48)
        before = torch.tensor([[2.**100, -2.**100],
                               [2.**100, -2.**100]]).T
        after = torch.tensor([[-1.+2.**-24, 1.-2.**-24],
                              [-1.-2.**-23, 1.+2.**-23]]).T
        d = Fraction(decay)
        expected = torch.tensor([
            self._nearest_fp32_rational(d*Fraction(float(x))
                                         +(1-d)*Fraction(float(y)))
            for x, y in zip(before.flatten(), after.flatten())
        ], dtype=torch.float32).reshape(before.shape)
        devices = [("cpu", "cpu")]
        if torch.cuda.is_available():
            devices.extend((("cuda:0", "cuda:0"), ("cpu", "cuda:0"),
                            ("cuda:0", "cpu")))
        for raw_device, ema_device in devices:
            with self.subTest(raw=raw_device, ema=ema_device):
                m = nn.Module()
                m.register_parameter("weight", nn.Parameter(before.to(raw_device).clone()))
                m.register_buffer("scalar", before[0, 0].to(raw_device).clone())
                m.register_buffer("other", before[1, 0].to(raw_device).clone())
                m.register_buffer("integer", torch.tensor(1, device=raw_device))
                ema = WeightEMA(m, dict(enabled=True, device=ema_device,
                                        decay=decay, warmup_steps=1, update_every=3))
                self.assertTrue(ema.update(m, 1))
                borrowed = ema.state_dict()
                initial = ema.snapshot()
                pointers = {name: value.data_ptr() for name, value in borrowed.items()}
                with torch.no_grad():
                    m.weight.copy_(after.to(raw_device))
                    m.scalar.copy_(after[0, 0].to(raw_device))
                    m.other.copy_(after[1, 0].to(raw_device))
                    m.integer.fill_(2)
                self.assertFalse(ema.update(m, 2))
                self.assertTrue(torch.equal(borrowed["weight"].cpu(), before))
                # Cover both direct state and packed scalar buffers, with
                # more than one exact chunk without changing production bounds.
                with (patch.object(opt, "_EMA_PACK_ELEMENTS", 3),
                      patch.object(opt, "_EMA_EXACT_CHUNK", 2)):
                    self.assertTrue(ema.update(m, 3))
                for name, want in (("weight", expected),
                                   ("scalar", expected[0, 0]),
                                   ("other", expected[1, 0])):
                    self.assertTrue(torch.equal(borrowed[name].cpu().view(torch.int32),
                                                want.view(torch.int32)))
                self.assertEqual(borrowed["integer"].item(), 2)
                self.assertEqual(ema.last_update, 3)
                self.assertTrue(torch.equal(initial["weight"], before))
                self.assertTrue(torch.equal(m.weight.detach().cpu(), after))
                for name, value in ema.state_dict().items():
                    self.assertIs(value, borrowed[name])
                    self.assertEqual(value.data_ptr(), pointers[name])
                    self.assertFalse(value.requires_grad)
                detached = ema.snapshot()
                detached["weight"].zero_()
                self.assertTrue(torch.equal(borrowed["weight"].cpu(), expected))

    def test_weight_ema_cross_zero_coefficient_and_product_tails(self):
        # Actual WeightEMA state, not just the helper. Exercise both sides of
        # 1/2, default decay, non-dyadic and near-endpoint coefficients.
        # Each case uses nearest and neighboring stored FP32 opposite signs.
        rng = torch.Generator().manual_seed(9001)
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for decay in (.999, .9, .1, .123456789, 2.**-30, 1. - 2.**-30):
            a = (torch.rand(4096, generator=rng) + .5) * torch.where(
                torch.arange(4096) % 2 == 0, 1., -1.)
            b = (-a.double() * decay / (1. - decay)).float()
            b[1::3] = torch.nextafter(b[1::3], torch.full_like(b[1::3], float("inf")))
            b[2::3] = torch.nextafter(b[2::3], torch.full_like(b[2::3], -float("inf")))
            # Deliberately noncontiguous parameter and floating buffer.
            a, b = a.reshape(64, 64).T, b.reshape(64, 64).T
            expected = self._exact_ema_reference(a, b, decay)
            for device in devices:
                with self.subTest(decay=decay, device=device):
                    m = nn.Module()
                    m.register_parameter("weight", nn.Parameter(a.to(device).clone()))
                    m.register_buffer("floating", a[:3, :5].to(device).clone())
                    m.register_buffer("scalar", a[0, 0].to(device).clone())
                    m.register_buffer("integer", torch.tensor(2, device=device))
                    ema = WeightEMA(m, dict(enabled=True, device=device, decay=decay,
                                            warmup_steps=0, update_every=2))
                    borrowed = ema.state_dict()
                    initial = ema.snapshot()
                    with torch.no_grad():
                        m.weight.copy_(b.to(device))
                        m.floating.copy_(b[:3, :5].to(device))
                        m.scalar.copy_(b[0, 0].to(device))
                        m.integer.fill_(9)
                    self.assertFalse(ema.update(m, 1))
                    # Force multiple exceptional blocks while retaining the
                    # real math; compare the main parameter and all buffers.
                    # Use a reasonably sized block on CUDA to avoid hundreds
                    # of tiny kernels in this diagnostic.
                    with patch("rgformer.optimization._EMA_EXACT_CHUNK", 257):
                        self.assertTrue(ema.update(m, 2))
                    state = ema.state_dict()
                    for name, want in (("weight", expected),
                                       ("floating", expected[:3, :5]),
                                       ("scalar", expected[0, 0])):
                        self.assertIs(state[name], borrowed[name])
                        self.assertEqual(state[name].dtype, torch.float32)
                        self.assertFalse(state[name].requires_grad)
                        torch.testing.assert_close(state[name].cpu(), want, rtol=0, atol=0)
                    self.assertEqual(state["integer"].item(), 9)
                    self.assertEqual(ema.last_update, 2)
                    torch.testing.assert_close(m.weight.detach().cpu(), b, rtol=0, atol=0)
                    torch.testing.assert_close(initial["weight"], a, rtol=0, atol=0)
                    snap = ema.snapshot()
                    snap["weight"].zero_()
                    torch.testing.assert_close(state["weight"].cpu(), expected, rtol=0, atol=0)

    def test_weight_ema_cross_zero_boundaries_and_ordinary_path(self):
        from rgformer.optimization import _blend_weight_ema_

        maximum = torch.finfo(torch.float32).max
        minimum = torch.nextafter(torch.tensor(0.), torch.tensor(1.)).item()
        # Fixed ordinary near-root examples include a sign reversal under
        # default decay, a true zero, opposite extrema and subnormal tails.
        cases = (
            (.999, [.001, -.001, 1., -1.], [-.999, .999, -999., 999.]),
            (.9, [1., -1.], [-9., 9.]),
            (.1, [9., -9.], [-1., 1.]),
            (.75, [1., -1.], [-3., 3.]),
            (.5, [maximum, -maximum, minimum, -minimum],
             [-maximum, maximum, -3 * minimum, 3 * minimum]),
        )
        for decay, a, b in cases:
            with self.subTest(decay=decay):
                before, after = torch.tensor(a), torch.tensor(b)
                expected = self._exact_ema_reference(before, after, decay)
                actual = before.clone()
                _blend_weight_ema_(actual, after, decay)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        # All finite nonzero endpoint pairs now use the exact convex
        # reference, including ordinary opposite signs and zero endpoints.
        # Retain the native rule only for actual nonfinite or zero pairs.
        a = torch.tensor([1., -1., 3., -2., 0., -0., maximum, -maximum,
                          float("inf"), float("-inf"), float("nan"), 2.])
        b = torch.tensor([-1., 1., 4., -5., -2., 2., -maximum, maximum,
                          2., float("inf"), 1., float("nan")])
        for decay in (.999, .1, .25):
            with self.subTest(ordinary_decay=decay):
                near, far, f = ((b, a, decay) if decay <= .5 else (a, b, 1.-decay))
                same = (torch.signbit(a) == torch.signbit(b)) & torch.isfinite(a) & torch.isfinite(b)
                ordinary = torch.where(same, torch.lerp(near, far, f),
                                       a.mul(decay).add_(b, alpha=1.-decay))
                d = Fraction(decay)
                for i, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
                    if math.isfinite(x) and math.isfinite(y) and (x != 0 or y != 0):
                        ordinary[i] = self._nearest_fp32_rational(
                            d*Fraction(x)+(1-d)*Fraction(y))
                result = a.clone()
                _blend_weight_ema_(result, b, decay)
                torch.testing.assert_close(result, ordinary, rtol=0, atol=0, equal_nan=True)

        # The two leading products may cancel exactly even when the
        # complement correction is more than 76 exponents smaller.
        # Rebase the zero residual so that correction stays representable.
        decay = 2.**-100
        a, b = torch.tensor([2.**100, -2.**100]), torch.tensor([-1., 1.])
        expected = self._exact_ema_reference(a, b, decay)
        _blend_weight_ema_(a, b, decay)
        torch.testing.assert_close(a, expected, rtol=0, atol=0)

    def test_weight_ema_bounded_packs_preserve_state_and_repair(self):
        from rgformer import optimization as opt

        # The actual state update, including small tensors, scalar and
        # strided entries, floating/integer buffers, large/empty fallback,
        # nonfinite lanes and FP64 source conversion. Force small pack
        # limits to exercise both the element and entry-count boundaries.
        devices = [("cpu", "cpu")]
        if torch.cuda.is_available():
            devices.extend((("cuda:0", "cuda:0"), ("cuda:0", "cpu"),
                            ("cpu", "cuda:0")))
        decay = .999
        before = torch.tensor([.001, -.001, .7, -.25, 0., -0.])
        after = torch.tensor([-.999, .999, .7001, -.24, 1., -1.])
        exact = self._exact_ema_reference(before, after, decay)
        for raw_device, ema_device in devices:
            with self.subTest(raw_device=raw_device, ema_device=ema_device):
                m = nn.Module()
                replacements = {}

                def add(name, a, b, parameter=False, device=raw_device):
                    initial = a.to(device).clone()
                    if parameter:
                        m.register_parameter(name, nn.Parameter(initial,
                                                               requires_grad=False))
                    else:
                        m.register_buffer(name, initial)
                    replacements[name] = b.to(device).clone()

                # Six scalar entries hit the entry-count bound even
                # though the combined element count is very small.
                for i in range(6):
                    add(f"scalar_{i}", before[i % 6], after[i % 6], True)
                for i in range(8):
                    add(f"strided_{i}", before.reshape(2, 3).T,
                        after.reshape(2, 3).T, True)
                add("oversized", before.repeat(5), after.repeat(5), True)
                add("float_buffer", before, after)
                add("integer", torch.tensor([7, 8]), torch.tensor([9, 10]))
                add("nonfinite", torch.tensor([float("inf"), 1., float("nan"), 2.]),
                    torch.tensor([3., float("nan"), 1., -2.]))
                add("double_source", before.double(), after.double())
                add("empty", torch.empty(0), torch.empty(0))
                add("tail", before, after)
                if torch.cuda.is_available() and raw_device != "cpu":
                    add("cpu_buffer", before, after, device="cpu")
                    add("gpu_buffer", before, after)
                elif ema_device != "cpu":
                    add("gpu_buffer", before, after, device="cuda:0")
                    add("cpu_buffer", before, after)

                ema = WeightEMA(m, dict(enabled=True, device=ema_device,
                                        decay=decay, warmup_steps=0,
                                        update_every=2))
                borrowed = ema.state_dict()
                pointers = {name: value.data_ptr() for name, value in borrowed.items()}
                initial = ema.snapshot()
                expected = {}
                with torch.no_grad():
                    for name, value in m.state_dict().items():
                        value.copy_(replacements[name])
                        result = borrowed[name].clone()
                        if result.is_floating_point():
                            # Independent per-entry EC-90 path reference
                            # plus exact rational check for cancelled lanes.
                            opt._blend_weight_ema_(result, value.to(
                                device=result.device, dtype=torch.float32), decay)
                        else:
                            result.copy_(value)
                        expected[name] = result
                self.assertFalse(ema.update(m, 1))
                for name, value in ema.state_dict().items():
                    torch.testing.assert_close(value.cpu(), initial[name],
                                               rtol=0, atol=0, equal_nan=True)
                packed = []
                original_blend = opt._blend_ema_pack_

                def record_pack(pairs, coefficient):
                    packed.append((len(pairs), sum(a.numel() for a, _ in pairs),
                                   {b.device for _, b in pairs},
                                   {b.dtype for _, b in pairs}))
                    return original_blend(pairs, coefficient)

                with (patch.object(opt, "_EMA_PACK_ELEMENTS", 17),
                      patch.object(opt, "_EMA_PACK_TENSORS", 3),
                      patch.object(opt, "_EMA_EXACT_CHUNK", 2),
                      patch.object(opt, "_blend_ema_pack_", side_effect=record_pack)):
                    self.assertTrue(ema.update(m, 2))
                self.assertGreater(len(packed), 1)
                self.assertTrue(any(n == 3 for n, _, _, _ in packed))
                self.assertTrue(any(n == 2 and size == 12 for n, size, _, _ in packed))
                for n, size, source_devices, dtypes in packed:
                    self.assertLessEqual(n, 3)
                    self.assertLessEqual(size, 17)
                    self.assertEqual(len(source_devices), 1)
                    self.assertEqual(dtypes, {torch.float32})

                # Check every shadow object, its original storage and
                # shape/dtype, exact per-entry comparison, independent
                # original snapshot and raw state not mutated by packing.
                for name, value in ema.state_dict().items():
                    self.assertIs(value, borrowed[name])
                    self.assertEqual(value.data_ptr(), pointers[name])
                    self.assertFalse(value.requires_grad)
                    torch.testing.assert_close(value, expected[name], rtol=0, atol=0,
                                               equal_nan=True)
                    torch.testing.assert_close(m.state_dict()[name], replacements[name],
                                               rtol=0, atol=0, equal_nan=True)
                torch.testing.assert_close(ema.state_dict()["float_buffer"][:2].cpu(),
                                           exact[:2], rtol=0, atol=0)
                torch.testing.assert_close(ema.state_dict()["strided_0"].T.flatten()[:2].cpu(),
                                           exact[:2], rtol=0, atol=0)
                torch.testing.assert_close(initial["float_buffer"], before,
                                           rtol=0, atol=0)
                snap = ema.snapshot()
                snap["float_buffer"].zero_()
                torch.testing.assert_close(ema.state_dict()["float_buffer"],
                                           expected["float_buffer"], rtol=0, atol=0)
                self.assertEqual(ema.last_update, 2)


    def test_weight_ema_outer_tiles_preserve_exact_and_native_lanes(self):
        from rgformer import optimization as opt

        # Mix the actual repaired ordinary, wide, cancellation and tiny
        # cases with constants, signed zero pairs and nonfinite inputs.
        pairs = [
            (0x3f800000, 0x3f800096), (0x3c059ffb, 0x3cdf5d23),
            (0x45c66d56, 0xcab13046), (0x3f800000, 0xbf800001),
            (0x173cd541, 0x9498fdfb), (0x00800000, 0x80000001),
            (0x7f7fffff, 0x00000001), (0x80000001, 0x80000001),
            (0x00000000, 0x80000000), (0x80000000, 0x80000000),
            (0x7f800000, 0x3f800000), (0xff800000, 0x7f800000),
            (0x7fc00000, 0x3f800000), (0x3f800000, 0x3f800000),
            (0x00000000, 0x7f7fffff), (0xbf800000, 0x3f800000),
        ]
        def signed(x):
            return x if x < (1 << 31) else x - (1 << 32)

        a, b = [torch.tensor([signed(p[i]) for p in pairs],
                             dtype=torch.int32).view(torch.float32)
                for i in (0, 1)]
        # A 3-D non-contiguous view requires recursive logical slicing
        # with this deliberately tiny limit; contiguous includes a tail.
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for device in devices:
            for decay in (.999, .1, .5, 2.**-160, 1.-2.**-25):
                for strided in (False, True):
                    with self.subTest(device=device, decay=decay, strided=strided):
                        av, bv = [x.repeat(3).reshape(2, 3, 8).to(device)
                                  for x in (a, b)]
                        if strided:
                            av = av.transpose(0, 2)
                            bv = bv.transpose(0, 2).contiguous()
                        # Independent numerical checks use exact rational
                        # stored FP32 endpoints, not the tiling wrapper.
                        old = av.clone()
                        raw = bv.clone()
                        ptr, stride = av.data_ptr(), av.stride()
                        untiled = old.clone()
                        with torch.no_grad():
                            opt._blend_weight_ema_tile_(untiled, raw, decay)
                        seen = []
                        tile = opt._blend_weight_ema_tile_

                        def record(target, source, coefficient):
                            seen.append(target.numel())
                            self.assertEqual(target.device, source.device)
                            self.assertEqual(source.dtype, torch.float32)
                            self.assertEqual(target.shape, source.shape)
                            return tile(target, source, coefficient)

                        with patch.object(opt, "_EMA_STATE_CHUNK", 5), \
                                patch.object(opt, "_blend_weight_ema_tile_", side_effect=record):
                            opt._blend_weight_ema_(av, bv, decay)
                        self.assertEqual(sum(seen), av.numel())
                        self.assertGreater(len(seen), 1)
                        self.assertLessEqual(max(seen), 5)
                        self.assertEqual((av.data_ptr(), av.stride()), (ptr, stride))
                        self.assertTrue(torch.equal(bv.view(torch.int32), raw.view(torch.int32)))
                        valid = ~torch.isnan(untiled)
                        self.assertTrue(torch.equal(av.view(torch.int32)[valid],
                                                    untiled.view(torch.int32)[valid]))
                        self.assertTrue(torch.equal(torch.isnan(av), torch.isnan(untiled)))
                        d = Fraction(decay)
                        for x, y, actual in zip(old.cpu().reshape(-1),
                                                raw.cpu().reshape(-1), av.cpu().reshape(-1)):
                            if math.isfinite(float(x)) and math.isfinite(float(y)) and (x != 0 or y != 0):
                                exact = d*Fraction(float(x))+(1-d)*Fraction(float(y))
                                want = torch.tensor(self._nearest_fp32_rational(exact),
                                                    dtype=torch.float32)
                                self.assertEqual(actual.view(torch.int32).item(),
                                                 want.view(torch.int32).item())

    def test_weight_ema_large_state_tiled_transfer_and_schedule(self):
        from rgformer import optimization as opt

        # Include a state larger than the pack, different physical
        # layouts, FP64-to-FP32 conversion, scalars, empty and integer
        # buffers. Test the actual public WeightEMA update path.
        device_pairs = [("cpu", "cpu")]
        if torch.cuda.is_available():
            device_pairs += [("cuda:0", "cpu"), ("cpu", "cuda:0"),
                             ("cuda:0", "cuda:0")]
        for raw_device, ema_device in device_pairs:
            with self.subTest(raw_device=raw_device, ema_device=ema_device):
                model = nn.Module()
                base = torch.linspace(-2, 2, 105, device=raw_device).reshape(7, 15)
                model.register_parameter("large", nn.Parameter(base.clone().T))
                model.register_buffer("double_source", (base.double().T * .7))
                model.register_buffer("small", torch.tensor(1., device=raw_device))
                model.register_buffer("empty", torch.empty(0, device=raw_device))
                model.register_buffer("integer", torch.tensor(7, device=raw_device))
                ema = WeightEMA(model, dict(enabled=True, device=ema_device,
                                            decay=.999, warmup_steps=1, update_every=2))
                borrowed = ema.state_dict()
                identity = {n: (x.data_ptr(), x.stride()) for n, x in borrowed.items()}
                self.assertTrue(ema.update(model, 1))
                initial = ema.snapshot()
                with torch.no_grad():
                    model.large.mul_(-.75).add_(.001)
                    model.double_source.mul_(1.0000001).add_(.00000003)
                    model.small.fill_(-9.)
                    model.integer.fill_(11)
                raw = {n: x.clone() for n, x in model.state_dict().items()}
                expected = {}
                for n, x in borrowed.items():
                    value = x.clone()
                    if value.is_floating_point():
                        with torch.no_grad():
                            opt._blend_weight_ema_tile_(value, raw[n].to(
                                device=value.device, dtype=torch.float32), .999)
                    else:
                        value.copy_(raw[n])
                    expected[n] = value
                tiles = []
                kernel = opt._blend_weight_ema_tile_

                def record(a, b, decay):
                    tiles.append(a.numel())
                    self.assertEqual(b.dtype, torch.float32)
                    self.assertEqual(a.device, b.device)
                    return kernel(a, b, decay)

                with patch.object(opt, "_EMA_PACK_ELEMENTS", 20), \
                        patch.object(opt, "_EMA_STATE_CHUNK", 13), \
                        patch.object(opt, "_blend_weight_ema_tile_", side_effect=record):
                    self.assertTrue(ema.update(model, 2))
                    count = len(tiles)
                    self.assertFalse(ema.update(model, 3))
                    self.assertEqual(len(tiles), count)
                self.assertEqual(sum(tiles), 211)
                self.assertLessEqual(max(tiles), 13)
                self.assertGreater(len(tiles), 2)
                for name, actual in ema.state_dict().items():
                    self.assertIs(actual, borrowed[name])
                    self.assertEqual((actual.data_ptr(), actual.stride()), identity[name])
                    torch.testing.assert_close(actual, expected[name], rtol=0, atol=0)
                    torch.testing.assert_close(model.state_dict()[name], raw[name],
                                               rtol=0, atol=0)
                self.assertEqual(ema.last_update, 3)
                self.assertEqual(initial["integer"].item(), 7)
                self.assertEqual(ema.state_dict()["integer"].item(), 11)
                self.assertEqual(initial["small"].item(), 1.)
                snapshot = ema.snapshot()
                snapshot["large"].zero_()
                torch.testing.assert_close(ema.state_dict()["large"], expected["large"],
                                           rtol=0, atol=0)

    def test_weight_ema_finite_tile_skips_native_blend_and_inert_write(self):
        from rgformer import optimization as opt

        def from_bits(bits, device):
            signed = [x if x < 1 << 31 else x - (1 << 32) for x in bits]
            return torch.tensor(signed, dtype=torch.int32, device=device).view(torch.float32)

        # Equal nonzero finite endpoints (including stored subnormals and
        # maximum finite values) and +0 need neither native arithmetic,
        # integer repair nor even an in-place write.
        bits = [0, 1, 0x80000001, 0x00800000, 0x3f800001, 0xbf800000,
                0x7f7fffff, 0xff7fffff]
        other = [0x80000001, 0, 0x00800000, 1, 0x3f800096, 0x40000000,
                 1, 0x7f7fffff]
        for device in ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []):
            for decay in (.1, .5, .999):
                with self.subTest(device=device, decay=decay):
                    a = from_bits(bits, device).reshape(2, 4).T
                    b = a.clone()
                    original = a.clone()
                    version, pointer, stride = a._version, a.data_ptr(), a.stride()
                    with (patch.object(torch, "lerp", side_effect=AssertionError("native blend")),
                          patch.object(opt, "_repair_ema_lattice",
                                       side_effect=AssertionError("inert lattice")),
                          patch.object(opt, "_repair_ema_opposite_lattice",
                                       side_effect=AssertionError("inert opposite")),
                          patch.object(opt, "_repair_ema_candidates",
                                       side_effect=AssertionError("inert radix"))):
                        self.assertFalse(opt._blend_weight_ema_(a, b, decay))
                    self.assertEqual((a._version, a.data_ptr(), a.stride()),
                                     (version, pointer, stride))
                    self.assertTrue(torch.equal(a.view(torch.int32), original.view(torch.int32)))

                    # A real mixed finite tile uses every applicable exact
                    # path without computing the discarded native result.
                    b = from_bits(other, device).reshape(2, 4).T
                    reference = self._exact_ema_reference(original.cpu(), b.cpu(), decay)
                    raw = b.clone()
                    with patch.object(torch, "lerp", side_effect=AssertionError("native blend")):
                        self.assertTrue(opt._blend_weight_ema_(a, b, decay))
                    self.assertTrue(torch.equal(a.cpu().view(torch.int32),
                                                reference.view(torch.int32)))
                    self.assertTrue(torch.equal(b.view(torch.int32), raw.view(torch.int32)))
                    self.assertEqual((a.data_ptr(), a.stride()), (pointer, stride))

                    # Preserve the *native vectorized* exceptional behavior
                    # in the same shape, not a gathered scalar substitute.
                    av = from_bits(bits + [0, 0x80000000, 0x80000000, 0,
                                           0x7f800000, 0x7fc00000, 0xff800000, 1],
                                   device).reshape(2, 8).T
                    bv = from_bits(other + [0x80000000, 0, 0x80000000, 0,
                                            0x7f800000, 0x3f800000, 0x7f800000, 1],
                                   device).reshape(2, 8).T
                    before = av.clone()
                    near, far, fraction = ((bv, av, decay) if decay <= .5
                                           else (av, bv, 1.-decay))
                    finite = torch.isfinite(av) & torch.isfinite(bv)
                    same = torch.signbit(av) == torch.signbit(bv)
                    native = torch.where(same & finite, torch.lerp(near, far, fraction),
                                         av.mul(decay).add(bv, alpha=1.-decay))
                    az, bz = av.view(torch.int32), bv.view(torch.int32)
                    special = ~finite | (((az | bz) & 0x7fffffff) == 0)
                    self.assertTrue(opt._blend_weight_ema_(av, bv, decay))
                    self.assertTrue(torch.equal(torch.isnan(av[special]),
                                                torch.isnan(native[special])))
                    compare = special & ~torch.isnan(native)
                    self.assertTrue(torch.equal(av.view(torch.int32)[compare],
                                                native.view(torch.int32)[compare]))
                    exact = self._exact_ema_reference(before.cpu()[~special.cpu()],
                                                      bv.cpu()[~special.cpu()], decay)
                    self.assertTrue(torch.equal(av.cpu()[~special.cpu()].view(torch.int32),
                                                exact.view(torch.int32)))

    def test_weight_ema_inert_packs_and_lagged_frozen_state(self):
        from rgformer import optimization as opt

        # A scheduled state update must still advance cadence if all
        # parameters are unchanged. Conversely, a frozen raw parameter
        # with a lagged shadow must continue to converge on later updates.
        devices = [("cpu", "cpu")]
        if torch.cuda.is_available():
            devices += [("cuda:0", "cuda:0"), ("cuda:0", "cpu"), ("cpu", "cuda:0")]
        for raw_device, ema_device in devices:
            with self.subTest(raw_device=raw_device, ema_device=ema_device):
                model = nn.Module()
                model.register_parameter("first", nn.Parameter(
                    torch.ones(6, device=raw_device), requires_grad=False))
                model.register_parameter("second", nn.Parameter(
                    torch.zeros(4, device=raw_device), requires_grad=False))
                model.register_buffer("floating", torch.full((3,), .25, device=raw_device))
                model.register_buffer("integer", torch.tensor(1, device=raw_device))
                ema = WeightEMA(model, dict(enabled=True, device=ema_device,
                                            decay=.999, warmup_steps=1, update_every=2))
                owned = ema.state_dict()
                self.assertTrue(ema.update(model, 1))
                old_snapshot = ema.snapshot()
                versions = {n: t._version for n,t in owned.items() if t.is_floating_point()}
                # The three small floating states really use the pack.
                pack_sizes = []
                real_pack = opt._blend_ema_pack_

                def record_pack(pairs, decay):
                    pack_sizes.append(len(pairs))
                    return real_pack(pairs, decay)

                with patch.object(opt, "_blend_ema_pack_", side_effect=record_pack):
                    self.assertTrue(ema.update(model, 2))
                self.assertEqual(pack_sizes, [3])
                for name, version in versions.items():
                    self.assertEqual(owned[name]._version, version)
                self.assertEqual(ema.last_update, 2)

                with torch.no_grad():
                    model.first.fill_(3.)
                    model.integer.fill_(9)
                self.assertFalse(ema.update(model, 3))
                self.assertTrue(ema.update(model, 4))
                expected = self._exact_ema_reference(old_snapshot["first"],
                                                     model.first.detach().cpu(), .999)
                self.assertTrue(torch.equal(owned["first"].cpu().view(torch.int32),
                                            expected.view(torch.int32)))
                self.assertFalse(ema.update(model, 5))
                self.assertTrue(ema.update(model, 6))
                expected2 = self._exact_ema_reference(expected, model.first.detach().cpu(), .999)
                self.assertTrue(torch.equal(owned["first"].cpu().view(torch.int32),
                                            expected2.view(torch.int32)))
                self.assertFalse(torch.equal(expected, expected2))
                self.assertTrue(torch.equal(model.first.detach().cpu(), torch.full((6,), 3.)))
                self.assertTrue(torch.equal(old_snapshot["first"], torch.ones(6)))
                self.assertEqual(owned["integer"].item(), 9)
                for name, tensor in ema.state_dict().items():
                    self.assertIs(tensor, owned[name])
                self.assertEqual(ema.last_update, 6)

                # A leading active tile must not short-circuit the trailing
                # active tile when reporting whether a large state wrote.
                a = torch.ones(9, device=ema_device)
                b = a.clone()
                b[0], b[-1] = 2., -2.
                want = self._exact_ema_reference(a.cpu(), b.cpu(), .999)
                with patch.object(opt, "_EMA_STATE_CHUNK", 3):
                    self.assertTrue(opt._blend_weight_ema_(a, b, .999))
                self.assertTrue(torch.equal(a.cpu().view(torch.int32), want.view(torch.int32)))

    def test_weight_ema_shape_mismatch_preflight_keeps_shadow(self):
        m = SixModules()
        ema = WeightEMA(m, dict(enabled=True, device="cpu", decay=.999,
                                warmup_steps=0, update_every=1))
        original = ema.snapshot()
        with torch.no_grad():
            m.stem.weight.fill_(4.)
            m.floating.fill_(5.)
            # Same name, changed shape after the floating buffer.
            m._buffers["integer"] = torch.tensor([1, 2])
        with self.assertRaisesRegex(RuntimeError, "model state shape changed"):
            ema.update(m, 1)
        self.assertEqual(ema.last_update, 0)
        for name, value in ema.state_dict().items():
            torch.testing.assert_close(value, original[name], atol=0, rtol=0)

    def test_metrics_equal_per_sample_and_rng_seed(self):
        stats = WindowMetrics()
        for v in [1., 4., 10.]:
            stats.add({name:torch.tensor(v) for name in METRIC_NAMES})
        self.assertEqual(stats.count,3)
        self.assertEqual(stats.mean(),dict.fromkeys(METRIC_NAMES,5.))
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
            {"name":"frozen","updates":2,"data":{"num_points":32},
             "train":{"freeze_modules":["decoder"],"eval_every_updates":1,
                      "optimizer":{"lr":.0001,"weight_decay":.02},
                      "module_lr_multipliers":{"stem":.25},
                      "scheduler":{"warmup_ratio":0.,"min_lr_ratio":.2}}},
            {"name":"reset","updates":1,"reset_optimizer":True,
             "train":{"optimizer":{"betas":[.8,.95]},"amp":"bf16"}}
        ]
        original = deepcopy(cfg)
        engine = TrainingEngine(cfg)
        events, evals, draws, model_ids, opts = [], [], [], [], []
        snapshots = []
        def on_event(event):
            events.append(event)
            if event["event"] == "stage_start":
                model_ids.append(id(engine.model))
                opts.append(engine.optimizer)
                self.assertEqual(tuple(g["name"] for g in engine.optimizer.param_groups), MODULE_GROUPS)
                if engine.stage.index == 2:
                    self.assertFalse(engine.optimizer.state)
                    self.assertTrue(engine.model.decoder.training)
                    self.assertEqual(engine.model.runtime_settings()["compute"], cfg["compute"])
        def evaluate_boundary(e, record):
            # Test-only integration boundary. No fabricated evaluation/checkpoint.
            self.assertTrue(all(p.grad is None for p in e.model.parameters()))
            self.assertEqual(record.global_update,e.ema.last_update)
            self.assertEqual(record.stage_update,e.progress.stage_update)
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
        self.assertEqual([x["ema_updated"] for x in updates],[True,True,False,True])
        self.assertEqual(len([x for x in events if x["event"]=="stage_complete"]),3)
        self.assertEqual(events[-1]["event"],"run_complete")
        with self.assertRaisesRegex(RuntimeError,"single-use"):
            engine.run(on_evaluation=evaluate_boundary)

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

    def test_nonfinite_gradient_aborts_update(self):
        cfg=smoke_config()
        engine=TrainingEngine(cfg)
        events=[]
        def corrupt(model,sample,**kwargs):
            values=backward_training_sample(model,sample,**kwargs)
            p=next(p for p in model.parameters() if p.grad is not None)
            p.grad.fill_(float("inf"))
            return values
        with patch("rgformer.training.backward_training_sample",side_effect=corrupt):
            with self.assertRaisesRegex(RuntimeError,"non-finite"):
                engine.run(on_evaluation=lambda *a:self.fail("invalid evaluation"),on_event=events.append)
        self.assertEqual(engine.progress.global_update,0)
        self.assertEqual(engine.ema.last_update,0)
        self.assertFalse(engine.optimizer.state)
        self.assertTrue(all(p.grad is None for p in engine.model.parameters()))
        self.assertFalse(any(x["event"]=="update" for x in events))

    def test_real_finite_loss_adamw_overflow_aborts_before_ema_and_evaluation(self):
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
        with self.assertRaisesRegex(FloatingPointError,"non-finite AdamW exp_avg_sq"):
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
        self.assertTrue(any(not torch.isfinite(st["exp_avg_sq"]).all().item()
                            for st in engine.optimizer.state.values()))
        self.assertTrue(all(torch.isfinite(t).all().item()
                            for t in engine.ema.state_dict().values()))
        self.assertFalse(any(e["event"] in ("update","run_complete","stage_complete")
                             for e in events))
        self.assertEqual(sum(e["event"]=="run_failed" for e in events),1)
        with self.assertRaisesRegex(RuntimeError,"single-use"):
            engine.run(on_evaluation=lambda *a:self.fail("failed run retried"))

    def test_evaluation_failure_stops_at_completed_update(self):
        cfg=smoke_config()
        cfg["train"]["ema"]["enabled"]=False
        cfg["train"]["stages"].append({"name":"never","updates":1})
        engine=TrainingEngine(cfg)
        events=[]
        def fail_eval(e,record):
            self.assertEqual(record.global_update,1)
            self.assertIsNone(e.ema)
            raise KeyboardInterrupt("evaluation cancelled")
        with self.assertRaises(KeyboardInterrupt):
            engine.run(on_evaluation=fail_eval,on_event=events.append)
        self.assertEqual(engine.status,"cancelled")
        self.assertEqual(engine.progress.global_update,1)
        self.assertEqual(engine.progress.stage_index,0)
        self.assertFalse(any(x["event"]=="stage_complete" for x in events))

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
