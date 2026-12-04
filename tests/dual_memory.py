"""Actual dual-memory math, source identity and differentiable layer integration."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from rgformer.config import load_training_config, resolve_model_config
from rgformer.data import derive_seed, sample_batched
from rgformer.encoder import Encoder, Stem, TokenSet
from rgformer.memory import (MemoryBank, ObservationMemory, prepare_interpolation,
                             interpolate_features)
from rgformer.model import encode_memories
from rgformer.neighborhood import ContinuousGeometry
from rgformer.structure import StructureEncoder

ROOT = Path(__file__).resolve().parents[1]


def configuration():
    return load_training_config(ROOT / "configs/smoke.yaml")


def tokens(features, xyz, mask):
    ids = torch.arange(xyz.shape[1], device=xyz.device).expand_as(mask).masked_fill(~mask, 0)
    return TokenSet(features, xyz, mask, ids, ids)


def weighted_loss(bank):
    # Not square mean after LayerNorm: that nearly constant objective can
    # conceal missing gradients.
    weight = torch.linspace(-1, 1, bank.features.numel(),
                            device=bank.features.device).reshape_as(bank.features)
    return (bank.features.float() * weight).sum() / bank.features.numel()


class TestObservationMemory(unittest.TestCase):
    @staticmethod
    def _independent_plans(module, levels, fine, compute):
        # EC-162 reference: independently query each non-source stage.
        from rgformer.memory import prepare_interpolation as query
        return tuple(None if i == module.fine_source_stage else query(
            fine.points, fine.mask, stage.xyz, stage.mask,
            neighbors=module.neighbors, query_chunk=compute["knn_query_chunk"],
            distance_mode=compute["knn_distance_mode"])
            for i, stage in enumerate(levels))

    def test_shared_interpolation_plans_real_encoder_and_checkpoint(self):
        """Real same-capacity transition: share geometry, not feature graphs."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [(False, False)]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append((True, True))
            for bf16, replay in modes:
                with self.subTest(device=device, bf16=bf16, replay=replay):
                    torch.manual_seed(16301)
                    cfg = configuration()
                    m = cfg["model"]
                    # Stage 2 preserves Stage 1's ordered anchors, while
                    # keeping its different width and independent weights.
                    m["encoder"]["stages"][2]["tokens"] = m["encoder"]["stages"][1]["tokens"]
                    m["memory"]["dropout"] = .15
                    m, _ = resolve_model_config(m, cfg["geometry"])
                    stem = Stem(m).to(device).train()
                    encoder = Encoder(m).to(device).train()
                    memory = ObservationMemory(m).to(device).train()
                    ref_stem, ref_encoder, ref_memory = (
                        deepcopy(stem), deepcopy(encoder), deepcopy(memory))
                    points = torch.randn(2, 12, 3, device=device)
                    points[0, 1] = points[0, 0]
                    mask = torch.arange(12, device=device)[None] < torch.tensor(
                        [[7], [0]], device=device)
                    points = points.masked_fill(~mask[..., None], float("nan"))
                    kw = dict(sampling_seed=163, grid_resolution=32,
                              compute=cfg["compute"], use_checkpoint=replay)

                    def run(a, b, c):
                        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                            stem_tokens, geometry = a(points, mask,
                                downstream_max_k=b.stem_max_neighbors, **kw)
                            levels = b(stem_tokens, geometry, **kw)
                            self.assertIs(levels[1].xyz, levels[2].xyz)
                            self.assertIs(levels[1].mask, levels[2].mask)
                            self.assertIsNot(levels[1].xyz, levels[0].xyz)
                            self.assertIsNot(levels[1].features, levels[2].features)
                            self.assertNotEqual(levels[1].features.shape[-1],
                                                levels[2].features.shape[-1])
                            for level in levels:
                                level.features.retain_grad()
                            bank = c(levels, **kw)
                            loss = weighted_loss(bank)
                        loss.backward()
                        return bank, levels

                    # Backward must not rerun static KNN inside checkpoint.
                    torch.manual_seed(16302)
                    with patch("rgformer.memory.prepare_interpolation",
                               wraps=prepare_interpolation) as queried:
                        out, levels = run(stem, encoder, memory)
                        self.assertEqual(queried.call_count, 1)
                    rng_cpu = torch.get_rng_state().clone()
                    rng_device = (torch.cuda.get_rng_state(device).clone()
                                  if device == "cuda" else None)
                    torch.manual_seed(16302)
                    with patch.object(ref_memory, "_prepare_interpolation_plans",
                            side_effect=lambda lv, fine, compute:
                                self._independent_plans(ref_memory, lv, fine, compute)), \
                         patch("rgformer.memory.prepare_interpolation",
                               wraps=prepare_interpolation) as queried:
                        expected, ref_levels = run(ref_stem, ref_encoder, ref_memory)
                        self.assertEqual(queried.call_count, 2)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng_cpu))
                    if rng_device is not None:
                        self.assertTrue(torch.equal(torch.cuda.get_rng_state(device), rng_device))
                    for actual, reference in zip(out, expected):
                        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                    self.assertFalse(out.mask[1].any())
                    self.assertEqual(out.features[~out.mask].count_nonzero().item(), 0)
                    for level, ref_level in zip(levels, ref_levels):
                        self.assertIsNotNone(level.features.grad)
                        self.assertTrue(torch.isfinite(level.features.grad).all())
                        self.assertGreater(level.features.grad[level.mask].abs().sum().item(), 0)
                        torch.testing.assert_close(level.features.grad, ref_level.features.grad,
                                                   rtol=0, atol=0)
                    for actual, reference in ((stem, ref_stem), (encoder, ref_encoder),
                                              (memory, ref_memory)):
                        for (name, param), (_, other) in zip(
                                actual.named_parameters(), reference.named_parameters()):
                            with self.subTest(parameter=name):
                                self.assertEqual(param.grad is None, other.grad is None)
                                if param.grad is not None:
                                    self.assertTrue(torch.isfinite(param.grad).all())
                                    torch.testing.assert_close(param.grad, other.grad,
                                        rtol=3e-5 if device == "cuda" else 0,
                                        atol=2e-7 if device == "cuda" else 0)

    def test_shared_interpolation_plans_identity_fine_source_and_lifetime(self):
        """No shape/value/storage-based sharing or persistent sample cache."""
        cfg = configuration()
        m = cfg["model"]
        template = deepcopy(m["encoder"]["stages"][0])
        m["encoder"]["stages"] = [deepcopy(template) for _ in range(6)]
        for stage in m["encoder"]["stages"]:
            stage.update(tokens=4, channels=2)
        m["memory"].update(dim=2, fine_source_stage=2, coarse_source_stage=5,
                           fine_tokens=4, coarse_tokens=3,
                           interpolation_neighbors=2, dropout=0.)
        module = ObservationMemory(m).eval()
        xyz = torch.tensor([[[0.,0.,0.],[0.,0.,0.],[1.,0.,0.],[float("nan")]*3],
                            [[float("nan")]*3]*4])
        mask = torch.tensor([[True,True,True,False],[False,False,False,False]])
        other_mask = mask.clone()
        other_mask[0, 1] = False
        # A view sharing storage, an equal-valued but distinct mask,
        # and a different mask must each get their own plan.
        sources = ((xyz, mask), (xyz, mask), (xyz, mask), (xyz.view_as(xyz), mask),
                   (xyz, mask.clone()), (xyz, other_mask))
        levels = []
        for i, (pos, valid) in enumerate(sources):
            x = (torch.arange(16, dtype=torch.float32).reshape(2,4,2)
                 + float(i)).masked_fill(~valid[...,None], float("nan")).requires_grad_()
            levels.append(tokens(x, pos, valid))
        compute = cfg["compute"]
        fine = sample_batched(xyz, mask, 4, 32, derive_seed(22, "memory/fine"))
        with patch("rgformer.memory.prepare_interpolation",
                   wraps=prepare_interpolation) as queried:
            plans = module._prepare_interpolation_plans(levels, fine, compute)
            self.assertEqual(queried.call_count, 4)
        self.assertIs(plans[0], plans[1])
        self.assertIsNone(plans[2])
        self.assertEqual(len({id(plans[i]) for i in (0,3,4,5)}), 4)
        self.assertFalse(plans[0].weights.requires_grad)
        expected_plans = self._independent_plans(module, levels, fine, compute)
        for plan, expected in zip(plans, expected_plans):
            if plan is not None:
                for value, reference in zip(plan, expected):
                    torch.testing.assert_close(value, reference, rtol=0, atol=0)
        # Both identical coordinates in the other stages interpolate;
        # only the actual fine source preserves the chosen source identity.
        coincident = fine.mask[0] & (fine.points[0] == 0).all(-1)
        self.assertEqual(coincident.count_nonzero().item(), 2)
        self.assertTrue((plans[0].weights[0, coincident] == .5).all())
        self.assertTrue((plans[5].weights[0, coincident, 0] == 1.).all())

        ref = deepcopy(module)
        ref_levels = [level._replace(features=level.features.detach().clone().requires_grad_())
                      for level in levels]
        kw = dict(sampling_seed=22, grid_resolution=32, compute=compute)
        with patch("rgformer.memory.prepare_interpolation",
                   wraps=prepare_interpolation) as queried:
            out = module(levels, use_checkpoint=True, **kw)
            weighted_loss(out).backward()
            self.assertEqual(queried.call_count, 4)
        with patch.object(ref, "_prepare_interpolation_plans",
                side_effect=lambda lv, f, c: self._independent_plans(ref, lv, f, c)):
            expected = ref(ref_levels, use_checkpoint=True, **kw)
            weighted_loss(expected).backward()
        for actual, reference in zip(out, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        for level, ref_level in zip(levels, ref_levels):
            self.assertTrue(torch.isfinite(level.features.grad).all())
            self.assertEqual(level.features.grad[~level.mask].count_nonzero().item(), 0)
            torch.testing.assert_close(level.features.grad, ref_level.features.grad,
                                       rtol=0, atol=0)
        for p, q in zip(module.parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

        # New forward (even on the same objects) uses new sampling/geometry.
        # No learned state, plan or device-specific cache survives a call.
        with torch.inference_mode(), patch("rgformer.memory.prepare_interpolation",
                wraps=prepare_interpolation) as queried:
            first = module(levels, **kw)
            xyz[0, 2, 0] = 2.
            second = module(levels, **kw)
            self.assertEqual(queried.call_count, 8)
            self.assertFalse(torch.equal(first.xyz, second.xyz))
            self.assertTrue(torch.isfinite(second.features).all())
            self.assertEqual(second.features[~second.mask].count_nonzero().item(), 0)

    def test_interpolation_retains_cancelling_weighted_feature_residual(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            source = torch.tensor([[[.125,0.,0.],[.25,0.,0.],[.5,0.,0.],
                                     [float("nan")]*3]], device=device)
            source_mask = torch.tensor([[True,True,True,False]], device=device)
            anchor = torch.tensor([[[0.,0.,0.],[float("nan")]*3]], device=device)
            anchor_mask = torch.tensor([[True,False]], device=device)
            features = torch.tensor([[[1.,-1.],[2.**-25,-2.**-25],[-4.,4.],
                                       [float("nan")]*2]], device=device)
            for mode in ("direct","mm","auto"):
                for chunk in (1,2):
                    for bf16 in (False,True):
                        with self.subTest(device=device, mode=mode, chunk=chunk, bf16=bf16):
                            plan = prepare_interpolation(anchor,anchor_mask,source,source_mask,
                                neighbors=4,query_chunk=chunk,distance_mode=mode)
                            # Use the actual plan's stored weights, not a
                            # differently rounded ideal normalization.
                            torch.testing.assert_close(plan.indices[0,0,:3],
                                                       torch.arange(3,device=device))
                            p = plan.weights[0,0,:3]
                            ref = (p.double()[:,None]*features[0,:3].double()).sum(0).float()
                            self.assertGreater(ref[0].item(), 0.)
                            f = (features.bfloat16() if bf16 else features).clone().requires_grad_()
                            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                y = interpolate_features(f,source_mask,plan,message_chunk=chunk)
                            torch.testing.assert_close(y[0,0],ref,atol=0.,rtol=0.)
                            self.assertEqual(y[0,1].count_nonzero().item(),0)
                            g = torch.zeros_like(y)
                            g[0,0] = g.new_tensor([.5,-.25])
                            y.backward(g)
                            expected = p[:,None]*g[0,0]
                            torch.testing.assert_close(f.grad[0,:3],expected.to(f.dtype),
                                                       atol=0.,rtol=0.)
                            self.assertEqual(f.grad[0,3].count_nonzero().item(),0)

    def test_near_coincident_interpolation_selects_correct_feature_and_gradient(self):
        """Repair selection before weighting; a lost zero key cannot be recovered later."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for mode, tiny in (("direct", True), ("mm", False), ("auto", False)):
                with self.subTest(device=device, mode=mode):
                    n = 30 if mode == "auto" else 5
                    source = torch.full((2, n, 3), float("nan"), device=device)
                    sm = torch.zeros(2, n, dtype=torch.bool, device=device)
                    if tiny:
                        source[0, :4] = torch.tensor(
                            [[0., 0., 0.], [1e-30, 0., 0.],
                             [3e-30, 0., 0.], [7e-30, 0., 0.]], device=device)
                        middle = [1.3e-30, 0., 0.]
                    else:
                        source[0, :4] = torch.tensor(
                            [[.75, .75, .75], [.75001, .75, .75],
                             [.75003, .75, .75], [.75007, .75, .75]], device=device)
                        middle = [.750013, .75, .75]
                    sm[0, :4] = True
                    q = torch.zeros((2, 3, 3), device=device)
                    q[0, 0] = source[0, 0]
                    q[0, 1] = torch.tensor(middle, device=device)
                    qm = torch.tensor([[True, True, False], [True, False, False]],
                                      device=device)
                    q[~qm] = float("nan")
                    ref = (source[0, None, :4].double()
                           - q[0, :2, None].double()).norm(dim=-1)
                    for k in (1, 2):
                        expected_d, expected_i = ref.topk(k, largest=False, sorted=True)
                        zero = expected_d == 0
                        inverse = torch.where(zero, 0., 1. / expected_d)
                        w = torch.where(zero.any(-1, keepdim=True), zero.double(), inverse)
                        w = w / w.sum(-1, keepdim=True)
                        expected_w = w.float()
                        for chunk in (1, 8):
                            plan = prepare_interpolation(q, qm, source, sm, neighbors=k,
                                                         query_chunk=chunk, distance_mode=mode)
                            self.assertTrue(torch.equal(plan.indices[0, :2], expected_i))
                            torch.testing.assert_close(plan.weights[0, :2], expected_w,
                                                       atol=0., rtol=2e-6)
                            self.assertEqual(plan.valid.tolist(),
                                             [[True, True, False], [False, False, False]])
                            self.assertEqual(plan.weights[~plan.valid].count_nonzero().item(), 0)
                            features = torch.full((2, n, 1), float("nan"), device=device)
                            features[0, :4, 0] = torch.tensor([2., 5., 11., 23.], device=device)
                            features.requires_grad_()
                            result = interpolate_features(features, sm, plan, message_chunk=chunk)
                            expected = (features.detach()[0, expected_i, 0].double()
                                        * w).sum(-1).float()
                            torch.testing.assert_close(result[0, :2, 0], expected,
                                                       atol=0., rtol=2e-6)
                            self.assertEqual(result[~plan.valid].count_nonzero().item(), 0)
                            result.sum().backward()
                            grad = torch.zeros_like(features)
                            grad[0, :, 0].scatter_add_(0, expected_i.reshape(-1),
                                                       expected_w.reshape(-1))
                            torch.testing.assert_close(features.grad, grad, atol=0., rtol=2e-6)

    def test_close_unequal_knn_interpolation_routes_actual_feature(self):
        """An unequal rounded reversal must be fixed before interpolation."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            bf16 = device == "cpu" or torch.cuda.is_bf16_supported()
            for mode in ("direct", "mm", "auto"):
                with self.subTest(device=device, mode=mode):
                    capacity = 30 if mode == "auto" else 5
                    src = torch.full((3, capacity, 3), float("nan"), device=device)
                    src[0,:3] = torch.tensor([
                        [-.2497130036354065, .05005645751953125, -.2305353879928589],
                        [-.2497129887342453, .05005646124482155, -.23053540289402008],
                        [2., 1., 1.]], device=device)
                    src[1,:3] = torch.tensor([
                        [-.3574042320251465, -.40758323669433594, .1171807050704956],
                        [-.3574042022228241, -.4075832664966583, .11718069761991501],
                        [2., 1., 1.]], device=device)
                    sm = torch.zeros((3,capacity), dtype=torch.bool, device=device)
                    sm[:2,:3] = True
                    q = torch.full((3,3,3), float("nan"), device=device)
                    q[0,:2] = torch.tensor([.09694600105285645, .24878662824630737,
                                           -.14966148138046265], device=device)
                    q[1,:2] = torch.tensor([-.2180219292640686, -.036029040813446045,
                                           -.144750714302063], device=device)
                    q[2,0] = 0.
                    qm = torch.tensor([[True, True, False], [True, True, False],
                                       [True, False, False]], device=device)
                    truth = (src[:2,None,:3].double() - q[:2,:2,None].double()).norm(dim=-1)
                    for k in (1,2,3):
                        d, ids = truth.topk(k, largest=False, sorted=True)
                        w = d.reciprocal()
                        w /= w.sum(-1, keepdim=True)
                        for chunk in (1,4):
                            with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                                enabled=bf16 and chunk == 1):
                                plan = prepare_interpolation(q, qm, src, sm,
                                    neighbors=k, query_chunk=chunk, distance_mode=mode)
                                self.assertTrue(torch.equal(plan.indices[:2,:2], ids))
                                torch.testing.assert_close(plan.weights[:2,:2], w.float(),
                                                           rtol=3e-6, atol=0)
                                x = torch.full((3,capacity,2), float("nan"), device=device)
                                x[:2,:3] = torch.tensor([[3.,-2.], [17.,11.], [-5.,9.]], device=device)
                                x.requires_grad_()
                                y = interpolate_features(x, sm, plan, message_chunk=chunk)
                            expected = (x.detach()[:2].gather(1, ids.reshape(2,-1,1)
                                        .expand(-1,-1,2)).reshape(2,2,k,2).double()
                                        * w[...,None]).sum(-2).float()
                            torch.testing.assert_close(y[:2,:2], expected, rtol=3e-6, atol=1e-6)
                            self.assertEqual(plan.valid.tolist(), [[True,True,False],
                                            [True,True,False],[False,False,False]])
                            self.assertEqual(y[~plan.valid].count_nonzero().item(), 0)
                            y.sum().backward()
                            grad = torch.zeros_like(x)
                            grad[:2].scatter_add_(1, ids.reshape(2,-1,1).expand(-1,-1,2),
                                                   w.float().reshape(2,-1,1).expand(-1,-1,2))
                            torch.testing.assert_close(x.grad, grad, rtol=3e-6, atol=0)

    def test_rounded_tie_interpolation_reuses_restored_physical_distance(self):
        """Use restored physical norms, not a second rounded-delta norm."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            bf16 = device == "cpu" or torch.cuda.is_bf16_supported()
            for mode in ("direct", "mm", "auto"):
                with self.subTest(device=device, mode=mode):
                    capacity = 30 if mode == "auto" else 4
                    src = torch.full((3, capacity, 3), float("nan"), device=device)
                    # First pair: distinct correctly rounded norms, old
                    # recomputed FP32 deltas yielded identical norms.
                    src[0, :2] = torch.tensor([
                        [.35080432891845703, -.46314412355422974, .2968311905860901],
                        [.35080429911613464, -.46314409375190735, .2968311607837677]],
                        device=device)
                    # Second pair: both physical norms round identically;
                    # the old selected-delta norm introduced a false ULP.
                    src[1, :2] = torch.tensor([
                        [-.2925196886062622, -.14960259199142456, -.42637139558792114],
                        [-.2925196588039398, -.14960257709026337, -.42637136578559875]],
                        device=device)
                    sm = torch.zeros((3, capacity), dtype=torch.bool, device=device)
                    sm[:2, :2] = True
                    q = torch.full((3, 3, 3), float("nan"), device=device)
                    q[0, :2] = torch.tensor([-.07814311981201172, -.42606502771377563,
                                            -.2138882279396057], device=device)
                    q[1, :2] = torch.tensor([-.04140740633010864, .44121575355529785,
                                            .1393594741821289], device=device)
                    q[2, 0] = 0.
                    qm = torch.tensor([[True, True, False], [True, True, False],
                                       [True, False, False]], device=device)
                    truth = (src[:2, None, :2].double() - q[:2, :2, None].double()).norm(dim=-1)
                    expected_d, expected_ids = truth.sort(-1)
                    physical = expected_d.float()
                    self.assertGreater(physical[0, 0, 1].item(), physical[0, 0, 0].item())
                    self.assertEqual(physical[1, 0, 1].item(), physical[1, 0, 0].item())
                    for k in (1, 2):
                        # The specified FP32 weighting of independently
                        # computed physical distances, including final
                        # FP32 rounding in inverse normalization.
                        d = physical[..., :k]
                        w = d[..., :1] / d
                        w = w / w.sum(-1, keepdim=True)
                        ids = expected_ids[..., :k]
                        for chunk in (1, 4):
                            with patch("rgformer.neighborhood._KNN_REPAIR_CHUNK", 1), \
                                 torch.autocast(device_type=device, dtype=torch.bfloat16,
                                                enabled=bf16 and chunk == 1):
                                plan = prepare_interpolation(q, qm, src, sm, neighbors=k,
                                    query_chunk=chunk, distance_mode=mode)
                            self.assertTrue(torch.equal(plan.indices[:2, :2], ids))
                            self.assertTrue(torch.equal(plan.weights[:2, :2], w))
                            self.assertEqual(plan.valid.tolist(), [[True, True, False],
                                            [True, True, False], [False, False, False]])
                            # Unit basis source features expose each weight
                            # directly; the exact same values drive the VJP.
                            x = torch.full((3, capacity, 2), float("nan"), device=device)
                            x[:2, :2] = torch.eye(2, device=device)
                            x.requires_grad_()
                            y = interpolate_features(x, sm, plan, message_chunk=chunk)
                            expected = torch.zeros_like(y)
                            expected[:2, :2].scatter_(-1, ids, w)
                            self.assertTrue(torch.equal(y, expected))
                            y.sum().backward()
                            grad = torch.zeros_like(x)
                            grad[:2].scatter_add_(1, ids.reshape(2, -1, 1).expand(-1, -1, 2),
                                                  w.reshape(2, -1, 1).expand(-1, -1, 2))
                            self.assertTrue(torch.equal(x.grad, grad))

    def test_positive_rounded_tie_interpolation_uses_true_neighbors(self):
        """A false positive-distance tie must not route features to a farther key."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            bf16 = device == "cpu" or torch.cuda.is_bf16_supported()
            for mode in ("direct", "mm", "auto"):
                with self.subTest(device=device, mode=mode):
                    n = 30 if mode == "auto" else 6
                    source = torch.full((2,n,3), float("nan"), device=device)
                    source[0, :4] = torch.tensor([[1., 2**-12, 0.], [1., 2**-13, 0.],
                                                  [1., 0., 0.], [1., 2**-14, 0.]], device=device)
                    sm = torch.zeros((2,n), dtype=torch.bool, device=device)
                    sm[0,:4] = True
                    q = torch.zeros((2,3,3), device=device)
                    qm = torch.tensor([[True, True, False], [True, False, False]], device=device)
                    q = q.masked_fill(~qm[..., None], float("nan"))
                    ref = (source[0, None, :4].double() - q[0, :2, None].double()).norm(dim=-1)
                    for k in (1, 2, 3, 4):
                        d, ids = ref.topk(k, largest=False, sorted=True)
                        w = d.reciprocal()
                        w = w / w.sum(-1, keepdim=True)
                        for chunk in (1, 8):
                            with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                                enabled=bf16 and chunk == 1):
                                plan = prepare_interpolation(q, qm, source, sm, neighbors=k,
                                                             query_chunk=chunk, distance_mode=mode)
                                self.assertTrue(torch.equal(plan.indices[0, :2], ids))
                                torch.testing.assert_close(plan.weights[0,:2], w.float(),
                                                           rtol=2e-6, atol=0.)
                                self.assertEqual(plan.valid.tolist(), [[True, True, False],
                                                                        [False, False, False]])
                                x = torch.full((2,n,2), float("nan"), device=device)
                                x[0,:4] = torch.tensor([[2.,-1.], [5.,3.], [11.,-7.], [23.,9.]], device=device)
                                x.requires_grad_()
                                y = interpolate_features(x, sm, plan, message_chunk=chunk)
                            expected = (x.detach()[0,ids].double() * w[...,None]).sum(-2).float()
                            torch.testing.assert_close(y[0,:2], expected, rtol=2e-6, atol=1e-6)
                            self.assertEqual(y[~plan.valid].count_nonzero().item(), 0)
                            y.sum().backward()
                            grad = torch.zeros_like(x)
                            grad[0].scatter_add_(0, ids.reshape(-1,1).expand(-1,2),
                                                w.float().reshape(-1,1).expand(-1,2))
                            torch.testing.assert_close(x.grad, grad, rtol=2e-6, atol=0.)

    def test_wide_finite_interpolation_weights_and_feature_vjp(self):
        """Both genuine zero and large positive distances retain their source identities."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for mode in ("direct", "mm", "auto"):
                with self.subTest(device=device, mode=mode):
                    n = 30 if mode == "auto" else 5
                    source = torch.full((2, n, 3), float("nan"), device=device)
                    source[0, :4] = torch.tensor(
                        [[1e20, 0., 0.], [1e20, 1e19, 0.],
                         [1e20, 3e19, 1e19], [1e20, 7e19, -1e19]], device=device)
                    sm = torch.zeros((2, n), dtype=torch.bool, device=device)
                    sm[0, :4] = True
                    query = torch.full((2, 3, 3), float("nan"), device=device)
                    query[0, 0] = source[0, 0]
                    query[0, 1] = torch.tensor([1e20, 4.3e19, 0.], device=device)
                    qm = torch.tensor([[True, True, False], [False, False, False]],
                                      device=device)
                    d = (source[0, None, :4].double()
                         - query[0, :2, None].double()).norm(dim=-1)
                    for k in (1, 3):
                        expected_d, expected_i = d.topk(k, largest=False, sorted=True)
                        zero = expected_d == 0
                        inv = torch.where(zero, 0., 1. / expected_d)
                        w = torch.where(zero.any(-1, keepdim=True), zero.double(), inv)
                        w = w / w.sum(-1, keepdim=True)
                        for chunk in (1, 8):
                            with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                                enabled=(device == "cpu" and chunk == 1)):
                                plan = prepare_interpolation(
                                    query, qm, source, sm, neighbors=k, query_chunk=chunk,
                                    distance_mode=mode)
                                self.assertTrue(torch.equal(plan.indices[0, :2], expected_i))
                                torch.testing.assert_close(plan.weights[0, :2], w.float(),
                                                           atol=0., rtol=2e-6)
                                self.assertTrue(torch.equal(plan.valid, qm))
                                self.assertEqual(plan.weights[~qm].count_nonzero().item(), 0)
                                x = torch.full((2, n, 2), float("nan"), device=device)
                                x[0, :4] = torch.tensor([[2.,-1.],[5.,2.],[11.,-3.],[23.,4.]],
                                                        device=device)
                                x.requires_grad_()
                                y = interpolate_features(x, sm, plan, message_chunk=chunk)
                            ref = (x.detach()[0, expected_i].double() * w[...,None]).sum(-2)
                            torch.testing.assert_close(y[0, :2], ref.float(), atol=1e-7, rtol=2e-6)
                            self.assertEqual(y[~qm].count_nonzero().item(), 0)
                            upstream = torch.tensor([[2.,-1.],[-3.,4.]], device=device)
                            (y[0, :2] * upstream).sum().backward()
                            expected_grad = torch.zeros_like(x)
                            expected_grad[0].index_add_(
                                0, expected_i.flatten(),
                                (w[...,None]*upstream[:,None,:].double()).reshape(-1,2).float())
                            torch.testing.assert_close(x.grad, expected_grad, atol=1e-7, rtol=2e-6)
                    # A genuine overflow must not be ignored even if a
                    # coincident point is the only selected source.
                    invalid = torch.zeros((1, n, 3), device=device)
                    mask = torch.zeros((1, n), dtype=torch.bool, device=device)
                    mask[:, :2] = True
                    q0 = invalid[:, :1].clone()
                    for bad in ([3e38,3e38,0.], [float("inf"),0.,0.],
                                [float("nan"),0.,0.]):
                        invalid[0, 1] = torch.tensor(bad, device=device)
                        with self.assertRaisesRegex(FloatingPointError, "interpolation distance"):
                            prepare_interpolation(q0, mask[:, :1], invalid, mask, neighbors=1,
                                                  query_chunk=1, distance_mode=mode)
                    mask[:, 1] = False
                    plan = prepare_interpolation(q0, mask[:, :1], invalid, mask, neighbors=2,
                                                 query_chunk=1, distance_mode=mode)
                    self.assertEqual(plan.weights.sum().item(), 1.)

    def test_interpolation_zero_padding_inverse_and_gradient(self):
        nan = float("nan")
        xyz = torch.tensor([[[0.,0,0],[0,0,0],[2,0,0],[5,0,0],[nan,nan,nan]],
                            [[1,0,0],[3,0,0],[nan,nan,nan],[nan,nan,nan],[nan,nan,nan]],
                            [[nan,nan,nan]]*5])
        sm = torch.tensor([[1,1,1,1,0],[1,1,0,0,0],[0,0,0,0,0]], dtype=torch.bool)
        q = torch.tensor([[[0.,0,0],[1,0,0],[nan,nan,nan]],
                          [[2,0,0],[1,0,0],[nan,nan,nan]],
                          [[1,0,0],[2,0,0],[nan,nan,nan]]])
        qm = torch.tensor([[1,1,0]]*3, dtype=torch.bool)
        f = torch.tensor([[[2.],[6.],[10.],[50.],[nan]],
                          [[1.],[9.],[nan],[nan],[nan]],
                          [[nan]]*5], requires_grad=True)
        args = dict(neighbors=3, query_chunk=1, distance_mode="direct")
        plan = prepare_interpolation(q, qm, xyz, sm, **args)
        out = interpolate_features(f, sm, plan, message_chunk=1)
        expected = torch.tensor([[[4.],[6.],[0.]],[[5.],[1.],[0.]],[[0.],[0.],[0.]]])
        torch.testing.assert_close(out, expected)
        self.assertEqual(plan.valid.tolist(), [[True,True,False],[True,True,False],[False]*3])
        self.assertEqual(plan.weights.dtype, torch.float32)
        torch.testing.assert_close(plan.weights.sum(-1), plan.valid.float())
        out.sum().backward()
        torch.testing.assert_close(f.grad, torch.tensor([
            [[5/6],[5/6],[1/3],[0.],[0.]],
            [[1.5],[.5],[0.],[0.],[0.]],
            [[0.]]*5]))
        args["query_chunk"] = 8
        other = prepare_interpolation(q, qm, xyz, sm, **args)
        torch.testing.assert_close(interpolate_features(f, sm, other, message_chunk=8), out)
        # A distinct-distance case checks inverse weighting, not just averaging.
        single = prepare_interpolation(torch.tensor([[[3.,0,0]]]), qm[:1,:1],
                                       xyz[:1,2:4], sm[:1,2:4], neighbors=7,
                                       query_chunk=1, distance_mode="direct")
        torch.testing.assert_close(interpolate_features(f[:1,2:4], sm[:1,2:4],
                                                        single, message_chunk=2),
                                   torch.tensor([[[70/3]]]))

    def test_interpolation_distinguishes_tiny_positive_distances(self):
        # All source keys are selected, independently of cdist tie order.
        # A nonzero FP32 coordinate must not be treated as a coincident key
        # simply because its squared distance underflows.
        source = torch.tensor([[[1e-30, 0., 0.], [2e-30, 0., 0.]]])
        query = torch.zeros(1, 1, 3)
        sm = torch.ones(1, 2, dtype=torch.bool)
        qm = torch.ones(1, 1, dtype=torch.bool)
        features = torch.tensor([[[3.], [9.]]], requires_grad=True)
        plan = prepare_interpolation(query, qm, source, sm, neighbors=2,
                                     query_chunk=1, distance_mode="direct")
        y = interpolate_features(features, sm, plan, message_chunk=1)
        torch.testing.assert_close(y, torch.tensor([[[5.]]]))
        y.sum().backward()
        torch.testing.assert_close(features.grad, torch.tensor([[[2/3], [1/3]]]))
        source[0, 0, 0] = 0.
        plan = prepare_interpolation(query, qm, source, sm, neighbors=2,
                                     query_chunk=1, distance_mode="direct")
        torch.testing.assert_close(interpolate_features(features, sm, plan, message_chunk=1),
                                   torch.tensor([[[3.]]]))

    def test_identity_fusion_masks_types_and_coarse_projection(self):
        cfg = configuration()
        model = cfg["model"]
        model["memory"].update(dim=1, output_norm=False, fine_tokens=4, coarse_tokens=3,
                               fine_source_stage=-2, coarse_source_stage=-1,
                               interpolation_neighbors=2, fusion_hidden_dims=[])
        # Standalone deterministic tiny widths; full valid model tested below.
        for stage in model["encoder"]["stages"]:
            stage["channels"] = 1
        module = ObservationMemory(model).eval()
        with torch.no_grad():
            for projection in module.stage_projections:
                projection.weight.fill_(1)
                projection.bias.zero_()
            module.coarse_projection.weight.fill_(2)
            module.coarse_projection.bias.fill_(1)
            module.fusion.last.weight.zero_()
            module.fusion.last.bias.zero_()
            module.type_embedding[:, 0] = torch.tensor([10.,20.])
        xyz = torch.tensor([[[0.,0,0],[0,0,0],[2,0,0]]])
        mask = torch.ones(1,3,dtype=torch.bool)
        no = torch.zeros_like(mask)
        f0 = torch.full((1,3,1), float("nan"), requires_grad=True)
        f1 = torch.tensor([[[2.],[8.],[5.]]], requires_grad=True)
        f2 = torch.tensor([[[10.],[30.],[50.]]], requires_grad=True)
        levels = (tokens(f0, xyz, no), tokens(f1, xyz, mask), tokens(f2, xyz, mask))
        kw = dict(sampling_seed=99, grid_resolution=32, compute=cfg["compute"])
        rng = torch.random.get_rng_state().clone()
        with patch("rgformer.memory.prepare_interpolation", wraps=prepare_interpolation) as queries:
            out = module(levels, **kw)
        self.assertEqual(queries.call_count, 2)  # NEVER query the fine source
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        # Both coincident fine tokens keep their distinct source features;
        # the other stage uses the zero-distance average of 10 and 30.
        torch.testing.assert_close(out.features[...,0],
                                   torch.tensor([[21.,24.,37.5,0.,41.,81.,121.]]))
        self.assertEqual(out.mask.tolist(), [[True,True,True,False,True,True,True]])
        self.assertTrue((out.xyz[~out.mask] == 0).all())
        self.assertEqual(out.xyz.dtype, torch.float32)
        out.features.sum().backward()
        torch.testing.assert_close(f0.grad, torch.zeros_like(f0))
        torch.testing.assert_close(f1.grad, torch.full_like(f1,.5))
        torch.testing.assert_close(f2.grad, torch.full_like(f2,2.5))

    def test_peaked_fusion_softmax_preserves_both_level_gradients(self):
        # Use actual sampled fine tokens, a missing encoder level and
        # a second wholly empty sample, not a stand-in fusion module.
        import math
        cfg = configuration()
        model = cfg["model"]
        model["memory"].update(dim=1, output_norm=False, fine_tokens=2, coarse_tokens=1,
                               fine_source_stage=1, coarse_source_stage=1,
                               interpolation_neighbors=1, fusion_hidden_dims=[])
        for stage in model["encoder"]["stages"]:
            stage["channels"] = 1
        module = ObservationMemory(model).eval()
        with torch.no_grad():
            for projection in (*module.stage_projections, module.coarse_projection):
                projection.weight.fill_(1.)
                projection.bias.zero_()
            module.fusion.last.weight.zero_()
            module.fusion.last.bias.copy_(torch.tensor([30., 0., -25.]))
            module.type_embedding.zero_()
        xyz = torch.zeros(2, 2, 3)
        mask = torch.tensor([[True, False], [False, False]])
        q = math.exp(-25.) / (1. + math.exp(-25.))
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                module.zero_grad(set_to_none=True)
                levels = []
                for i in range(3):
                    f = torch.full((2,2,1), float("nan"))
                    if i:
                        f[0,0,0] = 1. if i == 1 else 0.
                    f.requires_grad_()
                    levels.append(tokens(f, xyz, mask if i else torch.zeros_like(mask)))
                kw = dict(sampling_seed=8, grid_resolution=32, compute=cfg["compute"])
                with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16,
                                                     enabled=bf16):
                    native = module(levels, **kw)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    result = module(levels, use_checkpoint=True, **kw)
                torch.testing.assert_close(result.features, native.features, atol=0., rtol=0.)
                self.assertEqual(result.mask.tolist(), [[True,False,True],[False]*3])
                result.features[:,:2].sum().backward()
                expected = torch.tensor([0., q*(1.-q), -q*(1.-q)])
                torch.testing.assert_close(module.fusion.last.bias.grad, expected,
                                           atol=0., rtol=.008 if bf16 else 3e-6)
                torch.testing.assert_close(module.fusion.last.weight.grad,
                                           expected[:,None]*torch.tensor([[0.,1.,0.]]),
                                           atol=0., rtol=.008 if bf16 else 3e-6)
                for level in levels:
                    self.assertTrue(torch.isfinite(level.features.grad).all())
                    self.assertTrue((level.features.grad[~level.mask] == 0).all())

    def test_tiny_interpolation_preserves_selected_feature_sum(self):
        # Real zero-distance selection; farther key and padding must not
        # contaminate the sum or receive gradients, even with NaN storage.
        unit = 2.**-149
        xyz = torch.zeros(2, 6, 3)
        xyz[:, 4, 0] = 1.
        sm = torch.tensor([[True]*5+[False], [False]*6])
        qm = torch.tensor([[True, True, False], [True, False, False]])
        query = torch.zeros(2, 3, 3)
        plan = prepare_interpolation(query, qm, xyz, sm, neighbors=6,
                                     query_chunk=1, distance_mode="direct")
        for chunk in (1, 3):
            values = torch.full((2, 6, 2), float("nan"))
            values[0, :4, 0] = unit
            values[0, :4, 1] = -unit
            values.requires_grad_()
            out = interpolate_features(values, sm, plan, message_chunk=chunk)
            expected = torch.zeros_like(out)
            expected[0, :2] = torch.tensor([unit, -unit])
            torch.testing.assert_close(out, expected, rtol=0., atol=0.)
            with torch.no_grad():
                torch.testing.assert_close(
                    interpolate_features(values, sm, plan, message_chunk=chunk),
                    expected, rtol=0., atol=0.)
            out.sum().backward()
            target = torch.zeros_like(values)
            target[0, :4] = .5
            torch.testing.assert_close(values.grad, target, rtol=0., atol=0.)

    def test_tiny_multilevel_fusion_retains_interpolated_features_checkpoint(self):
        cfg = configuration()
        model = cfg["model"]
        model["memory"].update(dim=2, output_norm=False, fine_tokens=3,
                               coarse_tokens=1, fine_source_stage=0,
                               coarse_source_stage=0, interpolation_neighbors=4,
                               fusion_hidden_dims=[])
        # Three contributing levels plus a missing level.
        stages = model["encoder"]["stages"]
        stages.append(deepcopy(stages[-1]))
        for stage in stages:
            stage["channels"] = 2
        module = ObservationMemory(model).eval()
        with torch.no_grad():
            for p in module.parameters():
                p.zero_()
            for projection in module.stage_projections:
                projection.weight.copy_(torch.eye(2))
        xyz = torch.zeros(2, 4, 3)
        fine_mask = torch.tensor([[True, True, False, False], [False]*4])
        other_mask = torch.tensor([[True]*4, [False]*4])
        for bf16 in (False, True):
            for checked in (False, True):
                with self.subTest(bf16=bf16, checkpoint=checked):
                    module.zero_grad(set_to_none=True)
                    unit = 2.**(-126 if bf16 else -149)
                    levels = []
                    for i in range(4):
                        mask = (fine_mask if i == 0 else other_mask if i < 3
                                else torch.zeros_like(other_mask))
                        f = torch.full((2, 4, 2), float("nan"))
                        f[mask] = torch.tensor([unit, -unit])
                        f.requires_grad_()
                        levels.append(tokens(f, xyz, mask))
                    kw = dict(sampling_seed=8, grid_resolution=32, compute=cfg["compute"])
                    with torch.no_grad(), torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=bf16):
                        native = module(levels, **kw)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        result = module(levels, use_checkpoint=checked, **kw)
                    self.assertEqual(result.mask.tolist(),
                                     [[True, True, False, True], [False]*4])
                    torch.testing.assert_close(result.features, native.features,
                                               rtol=0., atol=0.)
                    # Reference uses the stored uniform FP32 level weights
                    # and the real (possibly BF16-rounded) projected value.
                    value = torch.tensor([unit, -unit])
                    if bf16:
                        value = value.bfloat16().float()
                    weight = torch.softmax(torch.zeros(3), -1).double()
                    expected = torch.zeros_like(result.features)
                    expected[0, :2] = (weight[:, None]*value.double()).sum(0).float()
                    torch.testing.assert_close(result.features, expected, rtol=0., atol=0.)
                    self.assertGreater(result.features[0, 0, 0].item(), 0.)
                    result.features[:, :3].sum().backward()
                    for i, level in enumerate(levels):
                        target = torch.zeros_like(level.features)
                        coefficient = 1./3 if i == 0 else 1./6
                        if i < 3:
                            target[level.mask] = coefficient
                        torch.testing.assert_close(level.features.grad, target,
                                                   rtol=.008 if bf16 else 2e-6, atol=0.)
                    self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                        for p in module.parameters()))

    def test_sampling_real_anchors_and_empty_source(self):
        cfg = configuration()
        m = cfg["model"]
        m["memory"].update(fine_tokens=3, coarse_tokens=2)
        module = ObservationMemory(m).eval()
        levels = []
        for s in m["encoder"]["stages"]:
            xyz = torch.randn(2,s["tokens"],3)
            mask = torch.arange(s["tokens"])[None] < torch.tensor([[s["tokens"]],[0]])
            levels.append(tokens(torch.randn(2,s["tokens"],s["channels"]), xyz, mask))
        out = module(levels, sampling_seed=8, grid_resolution=32, compute=cfg["compute"])
        for start, level, capacity, tag in ((0,levels[0],3,"memory/fine"),
                                             (3,levels[-1],2,"memory/coarse")):
            sample = sample_batched(level.xyz, level.mask, capacity, 32, derive_seed(8,tag))
            torch.testing.assert_close(out.xyz[:,start:start+capacity], sample.points)
            torch.testing.assert_close(out.mask[:,start:start+capacity], sample.mask)
        self.assertTrue((out.features[1] == 0).all())


    def test_affine_parameter_observation_output_norm_checkpoint(self):
        """Shared protected parameter VJP from independent fine/coarse banks."""
        from contextlib import nullcontext
        from rgformer.components import RangeSafeLayerNorm
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    cfg = configuration()
                    model = cfg["model"]
                    model["encoder"]["stages"] = [
                        dict(model["encoder"]["stages"][0], channels=4)]
                    model["memory"].update(dim=4, output_norm=True,
                        fine_tokens=3, coarse_tokens=3, fine_source_stage=0,
                        coarse_source_stage=0, fusion_hidden_dims=[])
                    module = ObservationMemory(model).to(device).train()
                    self.assertIsInstance(module.output_norm, RangeSafeLayerNorm)
                    row = torch.tensor([3e20,-1e20,-2e20,0.], device=device)
                    with torch.no_grad():
                        for projection in (*module.stage_projections, module.coarse_projection):
                            projection.weight.copy_(torch.eye(4, device=device))
                            projection.bias.copy_(row)
                        for p in module.fusion.parameters():
                            p.zero_()
                        module.type_embedding.zero_()
                    source = torch.tensor([[1.,-2.,3.,0.],[2.,1.,-1.,0.],
                                           [float("nan")]*4], device=device)[None]
                    xyz = torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,0.,0.]]], device=device)
                    mask = torch.tensor([[True,True,False]], device=device)
                    params = (module.output_norm.weight, module.output_norm.bias,
                              module.stage_projections[0].weight,
                              module.stage_projections[0].bias,
                              module.coarse_projection.weight,
                              module.coarse_projection.bias)
                    results = []
                    for replay in (False, True):
                        feat = source.clone().requires_grad_()
                        context = (torch.autocast(device, dtype=torch.bfloat16)
                                   if amp else nullcontext())
                        with context:
                            out = module((tokens(feat,xyz,mask),), sampling_seed=71,
                                grid_resolution=32, compute=cfg["compute"],
                                use_checkpoint=replay)
                        self.assertEqual(int(out.mask.sum()),4)
                        self.assertTrue((out.features[~out.mask] == 0).all())
                        valid = out.features[out.mask]
                        # Each real token receives the same large learned
                        # projection bias. Both source banks contribute
                        # opposite overflowing affine products; the small
                        # residual is on a separate real token.
                        torch.testing.assert_close(valid[:,0], valid[0,0].expand(4),
                                                   rtol=0,atol=0)
                        g = torch.zeros_like(out.features)
                        gv = torch.zeros_like(valid)
                        gv[:,0] = torch.tensor([2.5e38,1.,-2.5e38,0.],
                                               device=device,dtype=gv.dtype)
                        g[out.mask] = gv
                        self.assertTrue(torch.isinf(gv[0,0].float()*valid[0,0].float()))
                        rng = torch.random.get_rng_state()
                        cuda_rng = (torch.cuda.get_rng_state(device) if device == "cuda" else None)
                        grads = torch.autograd.grad(out.features,(feat,*params),g)
                        self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
                        if cuda_rng is not None:
                            self.assertTrue(torch.equal(torch.cuda.get_rng_state(device),cuda_rng))
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        self.assertTrue((grads[0][~mask] == 0).all())
                        expected_w = torch.zeros_like(params[0])
                        expected_w[0] = valid[0,0].float()
                        expected_b = torch.zeros_like(params[1])
                        expected_b[0] = 1.
                        torch.testing.assert_close(grads[1],expected_w,rtol=0,atol=0)
                        torch.testing.assert_close(grads[2],expected_b,rtol=0,atol=0)
                        # The nonradial upstream also exercises both
                        # independent projection input/parameter VJPs.
                        for value in grads[3:]:
                            self.assertTrue((value != 0).any())
                        results.append((out.features.detach(), *grads))
                    for direct,replayed in zip(*results):
                        torch.testing.assert_close(direct,replayed,rtol=0,atol=0)

    def test_multilevel_observation_memory_full_forward_ad(self):
        """Real sampled banks, interpolation, masked fusion and output norm.

        Start the duals at actual Encoder feature banks, not a hook after
        the fusion. Geometry and sampling stay fixed (as in this memory's
        normal contract); both weight and feature tangents must contribute.
        """
        from torch.autograd import forward_ad

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                for use_norm in (False,True):
                    with self.subTest(device=device,bf16=amp,output_norm=use_norm):
                        cfg = configuration()
                        model = cfg["model"]
                        for stage in model["encoder"]["stages"]:
                            stage["channels"] = 4
                        model["memory"].update(dim=4,output_norm=use_norm,
                            fine_tokens=2,coarse_tokens=1,fine_source_stage=0,
                            coarse_source_stage=0,interpolation_neighbors=2,
                            fusion_hidden_dims=[],dropout=0.)
                        module = ObservationMemory(model).to(device).eval()
                        with torch.no_grad():
                            for projection in (*module.stage_projections,module.coarse_projection):
                                projection.weight.copy_(torch.eye(4,device=device))
                                projection.bias.zero_()
                            module.fusion.last.weight.zero_()
                            module.fusion.last.weight[0,0] = 1.
                            module.fusion.last.weight[1,4] = 1.
                            module.fusion.last.bias.copy_(
                                torch.tensor([-1.,-25.,0.],device=device))
                            module.type_embedding.zero_()
                        xyz = torch.zeros(2,2,3,device=device)
                        # Sample zero: one exact fine token, two coincident
                        # interpolation sources, a wholly missing level.
                        # Sample one: all levels empty, with NaN storage.
                        masks = [torch.tensor([[True,False],[False,False]],device=device),
                                 torch.tensor([[True,True],[False,False]],device=device),
                                 torch.zeros(2,2,device=device,dtype=torch.bool)]
                        v0 = torch.tensor([1.,2.,3.,-1.],device=device)
                        v1 = torch.tensor([0.,-2.,1.,4.],device=device)
                        d0 = torch.tensor([1.,0.,2.,0.],device=device)
                        d1 = torch.tensor([-1.,0.,-2.,0.],device=device)
                        feats = [torch.full((2,2,4),float("nan"),device=device)
                                 for _ in masks]
                        dirs = [torch.full_like(f,float("nan")) for f in feats]
                        feats[0][0,0],dirs[0][0,0] = v0,d0
                        # Distinct source values and directions force true
                        # interpolation instead of an exact-source shortcut.
                        feats[1][0] = torch.stack((v1-1.,v1+1.))
                        dirs[1][0] = torch.stack((d1-1.,d1+1.))
                        feats = [f.requires_grad_() for f in feats]
                        kw = dict(sampling_seed=214,grid_resolution=32,
                                  compute=cfg["compute"],use_checkpoint=False)
                        levels = [tokens(f,xyz,mask) for f,mask in zip(feats,masks)]
                        with torch.no_grad(),torch.autocast(
                                device,dtype=torch.bfloat16,enabled=amp):
                            native = module(levels,**kw)
                        with forward_ad.dual_level(),torch.autocast(
                                device,dtype=torch.bfloat16,enabled=amp):
                            dual_levels = [tokens(forward_ad.make_dual(f,d),xyz,mask)
                                           for f,d,mask in zip(feats,dirs,masks)]
                            bank = module(dual_levels,**kw)
                            primal,jvp = forward_ad.unpack_dual(bank.features)
                        torch.testing.assert_close(primal,native.features,rtol=0.,atol=0.)
                        self.assertEqual(bank.mask.tolist(),
                                         [[True,False,True],[False]*3])
                        self.assertTrue(torch.isfinite(jvp).all())
                        self.assertTrue((jvp[~bank.mask] == 0).all())

                        # Independent double-precision math with the actual
                        # FP32 softmax values, exact binary projected values,
                        # and two equally weighted interpolation sources.
                        p = torch.tensor([0.,-25.],device=device).softmax(0).double()
                        values = torch.stack((v0,v1)).double()
                        directions = torch.stack((d0,d1)).double()
                        h = torch.tensor([1.,-1.],device=device,dtype=torch.float64)
                        dp = p*(p[None,:]*(h[:,None]-h[None,:])).sum(-1)
                        fine = (p[:,None]*values).sum(0).float().double()
                        dfine = ((dp[:,None]*values)+(p[:,None]*directions)).sum(0)
                        expected = torch.stack((dfine,d0.double()))
                        if use_norm:
                            val = torch.stack((fine,v0.double()))
                            centered = val-val.mean(-1,keepdim=True)
                            scale = (centered.square().mean(-1,keepdim=True)
                                     + module.output_norm.eps).sqrt()
                            normalized = centered/scale
                            expected = ((expected-expected.mean(-1,keepdim=True)
                                         -normalized*(normalized*expected).mean(-1,keepdim=True))
                                        /scale)
                        torch.testing.assert_close(jvp[bank.mask],expected.to(jvp.dtype),
                                                   rtol=.02 if amp else 4e-6,
                                                   atol=2e-7 if use_norm else 0.)
                        if not use_norm:
                            self.assertGreater(float(jvp[0,0,1].detach()),0.)
                            self.assertLess(float(jvp[0,0,3].detach()),0.)
                        # The ordinary training graph remains live through
                        # the same full forward, including all projections.
                        loss = (primal * torch.tensor([1.,-.5,.25,2.],
                                                       device=device)).sum()
                        loss.backward()
                        for f,mask in zip(feats,masks):
                            self.assertIsNotNone(f.grad)
                            self.assertTrue(torch.isfinite(f.grad).all())
                            self.assertTrue((f.grad[~mask] == 0).all())
                        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                            for p in module.parameters()))


    def test_softmax_contraction_real_observation_memory(self):
        """EC-238: actual learned level logits and interpolated feature duals."""
        from torch.autograd import forward_ad as ad
        from torch.func import functional_call
        from rgformer.components import fp32_weighted_sum

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            cfg = configuration()
            model = cfg["model"]
            for stage in model["encoder"]["stages"]:
                stage["channels"] = 2
            model["memory"].update(dim=2, output_norm=False, fine_tokens=2,
                coarse_tokens=1, fine_source_stage=0, coarse_source_stage=0,
                interpolation_neighbors=2, fusion_hidden_dims=[], dropout=0.)
            module = ObservationMemory(model).to(device).eval()
            with torch.no_grad():
                for projection in (*module.stage_projections, module.coarse_projection):
                    projection.weight.copy_(torch.eye(2, device=device))
                    projection.bias.zero_()
                module.fusion.last.weight.zero_()
                module.fusion.last.bias.zero_()
                module.type_embedding.zero_()
            xyz = torch.zeros(3, 2, 3, device=device)
            masks = [torch.tensor([[True, False], [True, False], [False, False]], device=device),
                     torch.tensor([[True, True], [False, False], [False, False]], device=device),
                     torch.zeros(3, 2, dtype=torch.bool, device=device)]
            features = [torch.full((3, 2, 2), float("nan"), device=device) for _ in masks]
            directions = [torch.full_like(f, float("nan")) for f in features]
            features[0][:2, 0] = torch.tensor([1., -1.], device=device)
            directions[0][:2, 0] = torch.tensor([-.5, .5], device=device)
            # Both coincident non-source tokens are actually interpolated.
            features[1][0] = torch.tensor([[-1.5, .5], [-.5, 1.5]], device=device)
            directions[1][0] = torch.tensor([[-.75, .25], [-.25, .75]], device=device)
            features = [f.requires_grad_() for f in features]
            levels = [tokens(f, xyz, m) for f, m in zip(features, masks)]
            params = dict(module.named_parameters())
            key = next(k for k, p in params.items() if p is module.fusion.last.bias)
            db = torch.tensor([1., 2.**-25, 0.], device=device)
            kw = dict(sampling_seed=238, grid_resolution=32, compute=cfg["compute"],
                      use_checkpoint=False)
            modes = [False] + ([True] if device == "cpu" or torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device, bf16=amp), torch.autocast(
                        device, dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
                    plain = module(levels, **kw)
                    with ad.dual_level():
                        dual_levels = [tokens(ad.make_dual(f, d), xyz, m)
                                       for f, d, m in zip(features, directions, masks)]
                        repl = {key: ad.make_dual(params[key], db)}
                        actual_bank = functional_call(module, repl, (dual_levels,), kw)
                        primal, actual = ad.unpack_dual(actual_bank.features)
                        # Same model, probabilities, weights and real duals;
                        # bypass ONLY the new production contraction.
                        with patch("rgformer.memory.softmax_weighted_sum",
                                   side_effect=lambda g, p, m, **kw: fp32_weighted_sum(p, m)):
                            old = ad.unpack_dual(functional_call(
                                module, repl, (dual_levels,), kw).features).tangent
                        with torch.no_grad():
                            nograd = ad.unpack_dual(functional_call(
                                module, repl, (dual_levels,), kw).features).tangent
                        expected = torch.zeros_like(actual)
                        expected[0, 0] = torch.tensor([-2.**-26, 2.**-26], device=device)
                        expected[1, 0] = expected[0, 2] = expected[1, 2] = directions[0][0, 0]
                        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
                        torch.testing.assert_close(nograd, actual, rtol=0., atol=0.)
                        self.assertEqual(old[0, 0].count_nonzero().item(), 0)
                        torch.testing.assert_close(old[1:], expected[1:], rtol=0., atol=0.)
                        torch.testing.assert_close(primal, plain.features, rtol=0., atol=0.)
                        self.assertEqual(actual_bank.mask.tolist(),
                                         [[True, False, True], [True, False, True], [False]*3])
                    # Original training VJP, including masked sources and real interpolation.
                    inputs = (*features, *params.values())
                    weight = torch.tensor([1., -.5], device=device)
                    got = torch.autograd.grad((primal * weight).sum(), inputs, allow_unused=True)
                    want = torch.autograd.grad((plain.features * weight).sum(), inputs, allow_unused=True)
                    for a, b in zip(got, want):
                        if b is None:
                            self.assertIsNone(a)
                        else:
                            self.assertTrue(torch.isfinite(a).all())
                            torch.testing.assert_close(a, b, rtol=0., atol=0.)
                    for grad, mask in zip(got, masks):
                        self.assertTrue((grad[~mask] == 0).all())

    def test_hidden_gelu_observation_memory_forward_ad(self):
        """Default-width GELU fusion between actual interpolation and output norm.

        Start the duals at actual Encoder feature banks, not a hook after
        the fusion. Geometry and sampling stay fixed (as in this memory's
        normal contract); both weight and feature tangents must contribute.
        """
        from torch.autograd import forward_ad

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                for use_norm in (False,True):
                    with self.subTest(device=device,bf16=amp,output_norm=use_norm):
                        cfg = configuration()
                        model = cfg["model"]
                        for stage in model["encoder"]["stages"]:
                            stage["channels"] = 4
                        model["memory"].update(dim=4,output_norm=use_norm,
                            fine_tokens=2,coarse_tokens=1,fine_source_stage=0,
                            coarse_source_stage=0,interpolation_neighbors=2,
                            fusion_hidden_dims=[128],activation="gelu",dropout=0.)
                        module = ObservationMemory(model).to(device).eval()
                        with torch.no_grad():
                            for projection in (*module.stage_projections,module.coarse_projection):
                                projection.weight.copy_(torch.eye(4,device=device))
                                projection.bias.zero_()
                            module.fusion.first.weight.zero_()
                            module.fusion.first.bias.zero_()
                            module.fusion.first.weight[0,0] = 1.
                            module.fusion.first.bias[0] = -9.
                            module.fusion.first.weight[1,4] = 1.
                            module.fusion.first.bias[1] = -2.
                            module.fusion.last.weight.zero_()
                            # A very small but representable GELU slope is
                            # amplified by a real learned final affine.
                            module.fusion.last.weight[0,0] = 2.**40
                            module.fusion.last.weight[1,1] = 8.
                            module.fusion.last.bias.copy_(
                                torch.tensor([0.,-25.,0.],device=device))
                            module.type_embedding.zero_()
                        xyz = torch.zeros(2,2,3,device=device)
                        # Sample zero: one exact fine token, two coincident
                        # interpolation sources, a wholly missing level.
                        # Sample one: all levels empty, with NaN storage.
                        masks = [torch.tensor([[True,False],[False,False]],device=device),
                                 torch.tensor([[True,True],[False,False]],device=device),
                                 torch.zeros(2,2,device=device,dtype=torch.bool)]
                        v0 = torch.tensor([1.,2.,3.,-1.],device=device)
                        v1 = torch.tensor([0.,-2.,1.,4.],device=device)
                        d0 = torch.tensor([1.,0.,2.,0.],device=device)
                        d1 = torch.tensor([-1.,0.,-2.,0.],device=device)
                        feats = [torch.full((2,2,4),float("nan"),device=device)
                                 for _ in masks]
                        dirs = [torch.full_like(f,float("nan")) for f in feats]
                        feats[0][0,0],dirs[0][0,0] = v0,d0
                        # Distinct source values and directions force true
                        # interpolation instead of an exact-source shortcut.
                        feats[1][0] = torch.stack((v1-1.,v1+1.))
                        dirs[1][0] = torch.stack((d1-1.,d1+1.))
                        feats = [f.requires_grad_() for f in feats]
                        kw = dict(sampling_seed=215,grid_resolution=32,
                                  compute=cfg["compute"],use_checkpoint=False)
                        levels = [tokens(f,xyz,mask) for f,mask in zip(feats,masks)]
                        with torch.no_grad(),torch.autocast(
                                device,dtype=torch.bfloat16,enabled=amp):
                            native = module(levels,**kw)
                        with forward_ad.dual_level(),torch.autocast(
                                device,dtype=torch.bfloat16,enabled=amp):
                            dual_levels = [tokens(forward_ad.make_dual(f,d),xyz,mask)
                                           for f,d,mask in zip(feats,dirs,masks)]
                            bank = module(dual_levels,**kw)
                            primal,jvp = forward_ad.unpack_dual(bank.features)
                        torch.testing.assert_close(primal,native.features,rtol=0.,atol=0.)
                        self.assertEqual(bank.mask.tolist(),
                                         [[True,False,True],[False]*3])
                        self.assertTrue(torch.isfinite(jvp).all())
                        self.assertTrue((jvp[~bank.mask] == 0).all())

                        # Independent double-precision math with the actual
                        # FP32 softmax values, exact binary projected values,
                        # and two equally weighted interpolation sources.
                        # The reference uses native forward rounding at the
                        # two learned affine boundaries, but computes the
                        # derivative of exact GELU independently in FP64.
                        from torch.nn import functional as F
                        import math
                        storage = torch.bfloat16 if amp else torch.float32
                        hidden = torch.tensor([-8.,-2.],device=device,dtype=storage)
                        with torch.no_grad(),torch.autocast(
                                device,dtype=torch.bfloat16,enabled=amp):
                            hv = F.gelu(hidden,approximate="none")
                            logits = (hv.float()*torch.tensor([2.**40,8.],device=device)
                                      + torch.tensor([0.,-25.],device=device)).to(storage)
                        p = logits.float().softmax(0).double()
                        values = torch.stack((v0,v1)).double()
                        directions = torch.stack((d0,d1)).double()
                        xx = hidden.double()
                        slope = (.5*torch.erfc(-xx/math.sqrt(2.))
                                 + xx*torch.exp(-.5*xx.square())/math.sqrt(2.*math.pi))
                        dh = (slope * torch.tensor([1.,-1.],device=device)).to(storage)
                        h = (dh.float()*torch.tensor([2.**40,8.],device=device)
                             ).to(storage).double()
                        dp = p*(p[None,:]*(h[:,None]-h[None,:])).sum(-1)
                        fine = (p[:,None]*values).sum(0).float().double()
                        dfine = ((dp[:,None]*values)+(p[:,None]*directions)).sum(0)
                        expected = torch.stack((dfine,d0.double()))
                        if use_norm:
                            val = torch.stack((fine,v0.double()))
                            centered = val-val.mean(-1,keepdim=True)
                            scale = (centered.square().mean(-1,keepdim=True)
                                     + module.output_norm.eps).sqrt()
                            normalized = centered/scale
                            expected = ((expected-expected.mean(-1,keepdim=True)
                                         -normalized*(normalized*expected).mean(-1,keepdim=True))
                                        /scale)
                        torch.testing.assert_close(jvp[bank.mask],expected.to(jvp.dtype),
                                                   rtol=.02 if amp else 4e-6,
                                                   atol=2e-7 if use_norm else 0.)
                        if not use_norm:
                            self.assertTrue((jvp[0,0,[1,3]] != 0).all())
                        # A forward-only caller must use the same stable
                        # activation derivative despite the missing VJP graph.
                        with torch.no_grad(),forward_ad.dual_level(),torch.autocast(
                                device,dtype=torch.bfloat16,enabled=amp):
                            dual_levels = [tokens(forward_ad.make_dual(f.detach(),d),xyz,mask)
                                           for f,d,mask in zip(feats,dirs,masks)]
                            only = module(dual_levels,**kw)
                            no_primal,no_jvp = forward_ad.unpack_dual(only.features)
                        torch.testing.assert_close(no_primal,primal,rtol=0.,atol=0.)
                        torch.testing.assert_close(no_jvp,jvp,rtol=0.,atol=0.)
                        # The ordinary training graph remains live through
                        # the same full forward, including all projections.
                        loss = (primal * torch.tensor([1.,-.5,.25,2.],
                                                       device=device)).sum()
                        loss.backward()
                        for f,mask in zip(feats,masks):
                            self.assertIsNotNone(f.grad)
                            self.assertTrue(torch.isfinite(f.grad).all())
                            self.assertTrue((f.grad[~mask] == 0).all())
                        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                            for p in module.parameters()))

    def test_post_affine_jvp_real_observation_output_norm(self):
        """Both real bank projections enter a locally range-safe affine JVP.

        Start forward AD at the actual output-norm boundary to isolate
        extreme affine range recovery (EC-213). EC-214 separately tests
        forward AD from the real input feature banks. The full training
        VJP/checkpoint path is exercised by the existing tests.
        """
        from torch.autograd import forward_ad
        from decimal import Decimal, localcontext

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device,bf16=amp):
                    cfg = configuration()
                    model = cfg["model"]
                    model["encoder"]["stages"] = [
                        dict(model["encoder"]["stages"][0],channels=4)]
                    model["memory"].update(dim=4,output_norm=True,
                        fine_tokens=2,coarse_tokens=2,fine_source_stage=0,
                        coarse_source_stage=0,fusion_hidden_dims=[])
                    module = ObservationMemory(model).to(device).train()
                    source = torch.tensor([1.,-2.,3.,.5],device=device)
                    with torch.no_grad():
                        for projection in (*module.stage_projections,module.coarse_projection):
                            projection.weight.copy_(torch.eye(4,device=device))
                            projection.bias.copy_(65536.-source)
                        for p in module.fusion.parameters():
                            p.zero_()
                        module.type_embedding.zero_()
                        module.output_norm.weight.copy_(torch.tensor(
                            [2.**-80,-2.**-81,0.,2.**-82],device=device))
                        module.output_norm.bias.zero_()
                    xyz = torch.zeros(1,2,3,device=device)
                    mask = torch.tensor([[True,False]],device=device)
                    feat = torch.stack((source,torch.full_like(source,float("nan"))))[None]
                    direction = torch.tensor([2.**125,-2.**125,2.**125,-2.**125],
                                             device=device)
                    captured = []
                    def inject(_module, args):
                        (value,) = args
                        captured.append(value.detach())
                        # Actual fine and coarse banks receive independent
                        # signed directions; padding deliberately carries NaN.
                        live = (value == 65536.).all(-1,keepdim=True)
                        signs = value.new_tensor([1.,1.,-1.,-1.])[None,:,None]
                        tangent = torch.where(live,signs*direction,
                                              float("nan")).to(value.dtype)
                        return (forward_ad.make_dual(value,tangent),)

                    handle = module.output_norm.register_forward_pre_hook(inject)
                    try:
                        with forward_ad.dual_level(),torch.autocast(
                                device,dtype=torch.bfloat16,enabled=amp):
                            out = module((tokens(feat,xyz,mask),),
                                sampling_seed=41,grid_resolution=32,
                                compute=cfg["compute"],use_checkpoint=False)
                            primal, jvp = forward_ad.unpack_dual(out.features)
                    finally:
                        handle.remove()
                    self.assertEqual(len(captured),1)
                    self.assertEqual(int(out.mask.sum()),2)
                    self.assertTrue((captured[0][out.mask] == 65536.).all())
                    self.assertTrue((primal == 0).all())
                    self.assertTrue((jvp[~out.mask] == 0).all())
                    with localcontext() as ctx:
                        ctx.prec = 200
                        d = Decimal.from_float(module.output_norm.eps).sqrt()
                        expected = torch.tensor([
                            float(Decimal.from_float(float(g))*
                                  Decimal.from_float(float(w))/d)
                            for g,w in zip(direction.cpu(),
                                           module.output_norm.weight.detach().cpu())],
                            device=device,dtype=jvp.dtype)
                    torch.testing.assert_close(jvp[out.mask],
                        torch.stack((expected,-expected)),rtol=.025 if amp else 3e-6,atol=0.)
                    self.assertTrue(torch.isfinite(jvp).all())
                    self.assertNotEqual(float(jvp[out.mask][0,0].detach()),0.)

    def test_constant_near_mean_observation_output_norm_checkpoint(self):
        """Rounded same-sign affine factors retain their VJP through both real banks."""
        from contextlib import nullcontext
        from decimal import Decimal, localcontext

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device,bf16=amp):
                    cfg = configuration()
                    model = cfg["model"]
                    model["encoder"]["stages"] = [
                        dict(model["encoder"]["stages"][0],channels=4)]
                    model["memory"].update(dim=4,output_norm=True,
                        fine_tokens=2,coarse_tokens=2,fine_source_stage=0,
                        coarse_source_stage=0,fusion_hidden_dims=[])
                    module = ObservationMemory(model).to(device).train()
                    source = torch.tensor([1.,-2.,3.,.5],device=device)
                    with torch.no_grad():
                        for projection in (*module.stage_projections,module.coarse_projection):
                            projection.weight.copy_(torch.eye(4,device=device))
                            projection.bias.copy_(65536.-source)
                        for p in module.fusion.parameters():
                            p.zero_()
                        module.type_embedding.zero_()
                        module.output_norm.weight.copy_(
                            torch.tensor([1.,128./129.,1.,1.],device=device))
                        module.output_norm.bias.zero_()
                    xyz = torch.zeros(1,2,3,device=device)
                    mask = torch.tensor([[True,False]],device=device)
                    upstream = torch.tensor([128.,129.,128.,128.],device=device)
                    self.assertTrue((upstream*module.output_norm.weight == 128.).all())
                    with localcontext() as ctx:
                        ctx.prec = 180
                        h = [Decimal.from_float(float(v))*Decimal.from_float(float(w))
                             for v,w in zip(upstream.cpu(),module.output_norm.weight.detach().cpu())]
                        mean = sum(h)/len(h)
                        d = Decimal.from_float(module.output_norm.eps).sqrt()
                        dx = torch.tensor([float((v-mean)/d) for v in h],
                                          device=device)
                    if amp:
                        dx = dx.to(torch.bfloat16).float()
                    ref_proj = dx[:,None]*source[None,:]
                    if amp:
                        ref_proj = ref_proj.to(torch.bfloat16).float()
                    params = (module.output_norm.weight,module.output_norm.bias,
                              module.stage_projections[0].weight,
                              module.stage_projections[0].bias,
                              module.coarse_projection.weight,
                              module.coarse_projection.bias)
                    results = []
                    for checkpoint in (False,True):
                        feat = torch.stack((source,torch.full_like(source,float("nan"))))[None]
                        feat = feat.detach().requires_grad_()
                        context = (torch.autocast(device_type=device,dtype=torch.bfloat16)
                                   if amp else nullcontext())
                        with context:
                            out = module((tokens(feat,xyz,mask),),
                                sampling_seed=41,grid_resolution=32,
                                compute=cfg["compute"],use_checkpoint=checkpoint)
                        self.assertEqual(int(out.mask.sum()),2)
                        self.assertTrue((out.features == 0).all())
                        g = torch.zeros_like(out.features)
                        g[out.mask] = upstream.to(g.dtype)
                        rng = torch.random.get_rng_state()
                        cuda_rng = (torch.cuda.get_rng_state(device) if device == "cuda" else None)
                        grads = torch.autograd.grad(out.features,(feat,*params),g)
                        self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
                        if cuda_rng is not None:
                            self.assertTrue(torch.equal(torch.cuda.get_rng_state(device),cuda_rng))
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        self.assertTrue((grads[0][~mask] == 0).all())
                        def check(got,want):
                            torch.testing.assert_close(got.cpu().double(),want.cpu().double(),
                                rtol=.025 if amp else 3e-6,atol=0.)
                        check(grads[0][0,0],2*dx)
                        for wgrad,bgrad in ((grads[3],grads[4]),(grads[5],grads[6])):
                            check(wgrad,ref_proj)
                            check(bgrad,dx)
                            self.assertLess(float(bgrad[1]),0.)
                            self.assertGreater(float(bgrad[3]),0.)
                        self.assertTrue((grads[1] == 0).all())
                        torch.testing.assert_close(grads[2],2*upstream,rtol=0,atol=0.)
                        results.append((out.features.detach(),*grads))
                    for direct,replay in zip(*results):
                        torch.testing.assert_close(direct.cpu(),replay.cpu(),rtol=0,atol=0.)


    def test_constant_mixed_scale_observation_output_norm_checkpoint(self):
        """A small centered VJP reaches the real fine/coarse projection banks."""
        from contextlib import nullcontext
        from decimal import Decimal, localcontext

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device,bf16=amp):
                    cfg = configuration()
                    model = cfg["model"]
                    model["encoder"]["stages"] = [
                        dict(model["encoder"]["stages"][0],channels=4)]
                    model["memory"].update(dim=4,output_norm=True,
                        fine_tokens=2,coarse_tokens=2,fine_source_stage=0,
                        coarse_source_stage=0,fusion_hidden_dims=[])
                    module = ObservationMemory(model).to(device).train()
                    source = torch.tensor([1.,-2.,3.,.5],device=device)
                    with torch.no_grad():
                        for projection in (*module.stage_projections,module.coarse_projection):
                            projection.weight.copy_(torch.eye(4,device=device))
                            projection.bias.copy_(65536.-source)
                        for p in module.fusion.parameters():
                            p.zero_()
                        module.type_embedding.zero_()
                        module.output_norm.weight.fill_(1.)
                        module.output_norm.bias.zero_()
                    xyz = torch.zeros(1,2,3,device=device)
                    mask = torch.tensor([[True,False]],device=device)
                    upstream = torch.tensor([2.**70,1.,-2.**70,0.],device=device)
                    with localcontext() as ctx:
                        ctx.prec = 180
                        h = [Decimal.from_float(float(v)) for v in upstream.cpu()]
                        mean = sum(h)/len(h)
                        d = Decimal.from_float(module.output_norm.eps).sqrt()
                        dx = torch.tensor([float((v-mean)/d) for v in h],
                                          device=device)
                    if amp:
                        dx = dx.to(torch.bfloat16).float()
                    ref_proj = dx[:,None]*source[None,:]
                    if amp:
                        ref_proj = ref_proj.to(torch.bfloat16).float()
                    params = (module.output_norm.weight,module.output_norm.bias,
                              module.stage_projections[0].weight,
                              module.stage_projections[0].bias,
                              module.coarse_projection.weight,
                              module.coarse_projection.bias)
                    results = []
                    for checkpoint in (False,True):
                        feat = torch.stack((source,torch.full_like(source,float("nan"))))[None]
                        feat = feat.detach().requires_grad_()
                        context = (torch.autocast(device_type=device,dtype=torch.bfloat16)
                                   if amp else nullcontext())
                        with context:
                            out = module((tokens(feat,xyz,mask),),
                                sampling_seed=41,grid_resolution=32,
                                compute=cfg["compute"],use_checkpoint=checkpoint)
                        self.assertEqual(int(out.mask.sum()),2)
                        self.assertTrue((out.features == 0).all())
                        g = torch.zeros_like(out.features)
                        g[out.mask] = upstream.to(g.dtype)
                        rng = torch.random.get_rng_state()
                        cuda_rng = (torch.cuda.get_rng_state(device) if device == "cuda" else None)
                        grads = torch.autograd.grad(out.features,(feat,*params),g)
                        self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
                        if cuda_rng is not None:
                            self.assertTrue(torch.equal(torch.cuda.get_rng_state(device),cuda_rng))
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        self.assertTrue((grads[0][~mask] == 0).all())
                        def check(got,want):
                            torch.testing.assert_close(got.cpu().double(),want.cpu().double(),
                                rtol=.025 if amp else 3e-6,atol=0.)
                        check(grads[0][0,0],2*dx)
                        for wgrad,bgrad in ((grads[3],grads[4]),(grads[5],grads[6])):
                            check(wgrad,ref_proj)
                            check(bgrad,dx)
                            self.assertLess(float(bgrad[3]),0.)
                        self.assertTrue((grads[1] == 0).all())
                        torch.testing.assert_close(grads[2],2*upstream,rtol=0,atol=0.)
                        results.append((out.features.detach(),*grads))
                    for direct,replay in zip(*results):
                        torch.testing.assert_close(direct.cpu(),replay.cpu(),rtol=0,atol=0.)

    def test_tiny_direction_observation_output_norm_checkpoint(self):
        """A tiny protected radial VJP reaches both real memory projections."""
        from contextlib import nullcontext
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device,bf16=amp):
                    cfg = configuration()
                    model = cfg["model"]
                    model["encoder"]["stages"] = [
                        dict(model["encoder"]["stages"][0],channels=4)]
                    model["memory"].update(dim=4,output_norm=True,
                        fine_tokens=2,coarse_tokens=2,fine_source_stage=0,
                        coarse_source_stage=0,fusion_hidden_dims=[])
                    module = ObservationMemory(model).to(device).train()
                    signs = torch.tensor([-1.,1.,-1.,1.],device=device)
                    source = torch.tensor([1.,-2.,3.,.5],device=device)
                    amplitude = 256.
                    target = 65792. + amplitude*signs
                    with torch.no_grad():
                        for projection in (*module.stage_projections,module.coarse_projection):
                            projection.weight.copy_(torch.eye(4,device=device))
                            # The stored FP32 affine output is exactly target;
                            # BF16 autocast rounds these biases to target too.
                            projection.bias.copy_(target-source)
                        for p in module.fusion.parameters():
                            p.zero_()
                        module.type_embedding.zero_()
                        module.output_norm.weight.fill_(1.)
                        module.output_norm.bias.zero_()
                    xyz = torch.zeros(1,2,3,device=device)
                    mask = torch.tensor([[True,False]],device=device)
                    upstream = 2.**-80 * signs
                    params = (module.output_norm.weight,module.output_norm.bias,
                              module.stage_projections[0].weight,
                              module.stage_projections[0].bias,
                              module.coarse_projection.weight,
                              module.coarse_projection.bias)
                    results = []
                    for checkpoint in (False,True):
                        feat = torch.stack((source,torch.full_like(source,float("nan"))))[None]
                        feat = feat.detach().requires_grad_()
                        context = (torch.autocast(device_type=device,dtype=torch.bfloat16)
                                   if amp else nullcontext())
                        with context:
                            out = module((tokens(feat,xyz,mask),),
                                sampling_seed=41,grid_resolution=32,
                                compute=cfg["compute"],use_checkpoint=checkpoint)
                        self.assertEqual(int(out.mask.sum()),2)
                        self.assertTrue((out.features[~out.mask] == 0).all())
                        g = torch.zeros_like(out.features)
                        g[out.mask] = upstream.to(g.dtype)
                        rng = torch.random.get_rng_state()
                        cuda_rng = (torch.cuda.get_rng_state(device) if device == "cuda" else None)
                        grads = torch.autograd.grad(out.features,(feat,*params),g)
                        self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
                        if cuda_rng is not None:
                            self.assertTrue(torch.equal(torch.cuda.get_rng_state(device),cuda_rng))
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        self.assertTrue((grads[0][~mask] == 0).all())
                        dx = (upstream.double()*module.output_norm.eps /
                              (amplitude**2+module.output_norm.eps)**1.5).float()
                        if amp:
                            dx = dx.to(torch.bfloat16).float()
                        ref_proj = dx[:,None]*source[None,:]
                        if amp:
                            ref_proj = ref_proj.to(torch.bfloat16).float()
                        def check(got,want):
                            self.assertTrue((got != 0).all())
                            torch.testing.assert_close(got.cpu().double(),want.cpu().double(),
                                rtol=.025 if amp else 8e-6,atol=0.)
                        check(grads[0][0,0],2*dx)
                        for wgrad,bgrad in ((grads[3],grads[4]),(grads[5],grads[6])):
                            check(wgrad,ref_proj)
                            check(bgrad,dx)
                        expected_weight = (2*upstream*signs*amplitude /
                                           (amplitude**2+module.output_norm.eps)**.5)
                        torch.testing.assert_close(grads[1],expected_weight,
                                                   rtol=.025 if amp else 8e-6,atol=0.)
                        torch.testing.assert_close(grads[2],2*upstream,rtol=0,atol=0)
                        results.append((out.features.detach(),*grads))
                    for direct,replay in zip(*results):
                        torch.testing.assert_close(direct.cpu(),replay.cpu(),rtol=0,atol=0)

    def test_radial_epsilon_observation_output_norm_checkpoint(self):
        """A nonzero radial VJP reaches the actual learned fine/coarse projections."""
        from contextlib import nullcontext
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    cfg = configuration()
                    model = cfg["model"]
                    model["encoder"]["stages"] = [
                        dict(model["encoder"]["stages"][0], channels=4)]
                    model["memory"].update(dim=4, output_norm=True,
                        fine_tokens=2, coarse_tokens=2, fine_source_stage=0,
                        coarse_source_stage=0, fusion_hidden_dims=[])
                    module = ObservationMemory(model).to(device).train()
                    signs = torch.tensor([1.,-1.,1.,-1.], device=device)
                    amplitude = 2.**64
                    with torch.no_grad():
                        for projection in (*module.stage_projections, module.coarse_projection):
                            projection.weight.copy_(torch.eye(4, device=device))
                            projection.bias.copy_(amplitude * signs)
                        for p in module.fusion.parameters():
                            p.zero_()
                        module.type_embedding.zero_()
                        module.output_norm.weight.fill_(2.**4)
                        module.output_norm.bias.zero_()
                    source = torch.tensor([1.,-2.,3.,.5], device=device)
                    xyz = torch.zeros(1,2,3,device=device)
                    mask = torch.tensor([[True,False]],device=device)
                    upstream = 2.**110 * signs
                    params = (module.output_norm.weight, module.output_norm.bias,
                              module.stage_projections[0].weight,
                              module.stage_projections[0].bias,
                              module.coarse_projection.weight,
                              module.coarse_projection.bias)
                    results = []
                    for use_checkpoint in (False, True):
                        feat = torch.stack((source,torch.full_like(source,float("nan"))))[None]
                        feat = feat.detach().requires_grad_()
                        context = (torch.autocast(device_type=device,dtype=torch.bfloat16)
                                   if amp else nullcontext())
                        with context:
                            out = module((tokens(feat,xyz,mask),),
                                sampling_seed=41,grid_resolution=32,
                                compute=cfg["compute"],use_checkpoint=use_checkpoint)
                        self.assertEqual(int(out.mask.sum()),2)
                        self.assertTrue((out.features[~out.mask] == 0).all())
                        g = torch.zeros_like(out.features)
                        g[out.mask] = upstream.to(g.dtype)
                        rng = torch.random.get_rng_state()
                        cuda_rng = (torch.cuda.get_rng_state(device) if device == "cuda" else None)
                        grads = torch.autograd.grad(out.features,(feat,*params),g)
                        self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
                        if cuda_rng is not None:
                            self.assertTrue(torch.equal(torch.cuda.get_rng_state(device),cuda_rng))
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        self.assertTrue((grads[0][~mask] == 0).all())
                        # Symmetric stored row: the exact radial derivative
                        # is g*w*eps/(amplitude**2+eps)**1.5, not zero.
                        dx = (upstream.double()*16*module.output_norm.eps /
                              (amplitude**2+module.output_norm.eps)**1.5).float()
                        if amp:
                            dx = dx.to(torch.bfloat16).float()
                        ref_proj = dx[:,None]*source[None,:]
                        if amp:
                            ref_proj = ref_proj.to(torch.bfloat16).float()
                        def check(got,want):
                            self.assertTrue((got.detach().cpu().float() != 0).all())
                            torch.testing.assert_close(got.cpu().double(),want.cpu().double(),
                                                       rtol=.025 if amp else 8e-6,atol=0.)
                        check(grads[0][0,0],2*dx)
                        for wgrad,bgrad in ((grads[3],grads[4]),(grads[5],grads[6])):
                            check(wgrad,ref_proj)
                            check(bgrad,dx)
                        torch.testing.assert_close(grads[1],2*upstream*signs,rtol=0,atol=0)
                        torch.testing.assert_close(grads[2],2*upstream,rtol=0,atol=0)
                        results.append((out.features.detach(),*grads))
                    for direct,replay in zip(*results):
                        torch.testing.assert_close(direct.cpu(),replay.cpu(),rtol=0,atol=0)

    def test_tiny_affine_product_observation_output_norm_checkpoint(self):
        """The recovered direction reaches both learned memory projections."""
        from contextlib import nullcontext
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    cfg = configuration()
                    model = cfg["model"]
                    model["encoder"]["stages"] = [
                        dict(model["encoder"]["stages"][0], channels=4)]
                    model["memory"].update(dim=4, output_norm=True,
                        fine_tokens=2, coarse_tokens=2, fine_source_stage=0,
                        coarse_source_stage=0, fusion_hidden_dims=[])
                    module = ObservationMemory(model).to(device).train()
                    with torch.no_grad():
                        for projection in (*module.stage_projections, module.coarse_projection):
                            projection.weight.copy_(torch.eye(4, device=device))
                            projection.bias.fill_(1e20)
                        for p in module.fusion.parameters():
                            p.zero_()
                        module.type_embedding.zero_()
                        module.output_norm.weight.fill_(2.**-80)
                        module.output_norm.bias.zero_()
                    source = torch.tensor([1., -2., 3., .5], device=device)
                    xyz = torch.zeros(1, 2, 3, device=device)
                    mask = torch.tensor([[True, False]], device=device)
                    scale = 2.**(-54 if amp else -70)
                    upstream = torch.tensor([scale, -scale, scale, -scale], device=device)
                    params = (module.output_norm.weight, module.output_norm.bias,
                              module.stage_projections[0].weight,
                              module.stage_projections[0].bias,
                              module.coarse_projection.weight,
                              module.coarse_projection.bias)
                    results = []
                    for use_checkpoint in (False, True):
                        feat = torch.stack((source, torch.full_like(source, float("nan"))))[None]
                        feat = feat.detach().requires_grad_()
                        context = (torch.autocast(device_type=device, dtype=torch.bfloat16)
                                   if amp else nullcontext())
                        with context:
                            out = module((tokens(feat, xyz, mask),),
                                sampling_seed=41, grid_resolution=32,
                                compute=cfg["compute"], use_checkpoint=use_checkpoint)
                        self.assertEqual(int(out.mask.sum()), 2)
                        self.assertTrue((out.features == 0).all())
                        g = torch.zeros_like(out.features)
                        g[out.mask] = upstream.to(g.dtype)
                        rng = torch.random.get_rng_state()
                        cuda_rng = (torch.cuda.get_rng_state(device) if device == "cuda" else None)
                        grads = torch.autograd.grad(out.features, (feat, *params), g)
                        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
                        if cuda_rng is not None:
                            self.assertTrue(torch.equal(torch.cuda.get_rng_state(device), cuda_rng))
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        self.assertTrue((grads[0][~mask] == 0).all())
                        self.assertTrue((grads[1] == 0).all())
                        torch.testing.assert_close(grads[2], 2*upstream, rtol=0, atol=0)

                        # Constant stored rows have exact zero centered
                        # features and zero-mean direction; independent
                        # FP64 reference is g*w/sqrt(eps), then the real
                        # projection boundary stores FP32 or BF16.
                        dx = (g[out.mask][0].double() * params[0].detach().double()
                              / module.output_norm.eps**.5).float()
                        if amp:
                            dx = dx.to(torch.bfloat16).float()
                        ref_proj = dx[:, None]*source[None, :]
                        if amp:
                            ref_proj = ref_proj.to(torch.bfloat16).float()
                        def check(got, want):
                            self.assertTrue((got.detach().cpu().float() != 0).all())
                            torch.testing.assert_close(got.cpu().double(), want.cpu().double(),
                                                       rtol=.025 if amp else 6e-6,
                                                       atol=0. if amp else 2.**-149)
                        check(grads[0][0,0], 2*dx)
                        for wgrad, bgrad in ((grads[3], grads[4]), (grads[5], grads[6])):
                            check(wgrad, ref_proj)
                            check(bgrad, dx)
                        results.append((out.features.detach(), *grads))
                    for direct, replay in zip(*results):
                        torch.testing.assert_close(direct.cpu(), replay.cpu(), rtol=0, atol=0)

    def test_affine_product_observation_output_norm_checkpoint(self):
        """Recover protected input VJP through both real learned projections."""
        from contextlib import nullcontext
        from rgformer.components import RangeSafeLayerNorm
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    cfg = configuration()
                    model = cfg["model"]
                    model["encoder"]["stages"] = [
                        dict(model["encoder"]["stages"][0], channels=4)]
                    model["memory"].update(dim=4, output_norm=True,
                        fine_tokens=2, coarse_tokens=2, fine_source_stage=0,
                        coarse_source_stage=0, fusion_hidden_dims=[])
                    module = ObservationMemory(model).to(device).train()
                    self.assertIsInstance(module.output_norm, RangeSafeLayerNorm)
                    row = torch.tensor([1e20, -1e20, 1e20, -1e20], device=device)
                    with torch.no_grad():
                        for projection in (*module.stage_projections, module.coarse_projection):
                            projection.weight.copy_(torch.eye(4, device=device))
                            # Huge but finite output comes from learned bias,
                            # not huge source values: real projection VJPs
                            # then remain representable at the source boundary.
                            projection.bias.copy_(row)
                        for p in module.fusion.parameters():
                            p.zero_()
                        module.type_embedding.zero_()
                        module.output_norm.weight.copy_(torch.tensor(
                            [1e20, -2e20, 1e20, 2e20], device=device))
                    source = torch.tensor([1., -2., 3., .5], device=device)
                    xyz = torch.zeros(1, 2, 3, device=device)
                    mask = torch.tensor([[True, False]], device=device)
                    upstream = torch.tensor([1e20, 1e20, 2e20, 1e20], device=device)
                    params = (module.output_norm.weight, module.output_norm.bias,
                              module.stage_projections[0].weight,
                              module.stage_projections[0].bias,
                              module.coarse_projection.weight,
                              module.coarse_projection.bias)
                    results = []
                    for use_checkpoint in (False, True):
                        feat = torch.stack((source, torch.full_like(source, float("nan"))))[None]
                        feat = feat.detach().requires_grad_()
                        context = (torch.autocast(device_type=device, dtype=torch.bfloat16)
                                   if amp else nullcontext())
                        with context:
                            out = module((tokens(feat, xyz, mask),),
                                sampling_seed=41, grid_resolution=32,
                                compute=cfg["compute"], use_checkpoint=use_checkpoint)
                        self.assertEqual(int(out.mask.sum()), 2)
                        self.assertTrue((out.features[~out.mask] == 0).all())
                        g = torch.zeros_like(out.features)
                        g[out.mask] = upstream.to(g.dtype)
                        rng = torch.random.get_rng_state()
                        cuda_rng = (torch.cuda.get_rng_state(device) if device == "cuda"
                                    else None)
                        grads = torch.autograd.grad(out.features, (feat, *params), g)
                        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
                        if cuda_rng is not None:
                            self.assertTrue(torch.equal(torch.cuda.get_rng_state(device), cuda_rng))
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        self.assertTrue((grads[0][~mask] == 0).all())

                        # Independent FP64 reference at actual stored affine
                        # output, including the BF16 GEMM boundary.
                        stored = row.to(torch.bfloat16).float() if amp else row
                        xr = stored.double().requires_grad_()
                        wr = params[0].detach().double().requires_grad_()
                        br = params[1].detach().double().requires_grad_()
                        centered = xr - xr.mean()
                        ref = centered/(centered.square().mean()
                                        + module.output_norm.eps).sqrt()*wr + br
                        dx, dw, db = torch.autograd.grad(ref, (xr, wr, br),
                                                         g[out.mask][0].double())
                        dx = dx.to(torch.bfloat16).float() if amp else dx.float()
                        tol = .025 if amp else 6e-6
                        torch.testing.assert_close(out.features[out.mask].float(),
                                                   ref.float().expand(2, -1), rtol=tol, atol=0)
                        torch.testing.assert_close(grads[0][0,0], 2*dx, rtol=tol, atol=0)
                        torch.testing.assert_close(grads[1], (2*dw).float(), rtol=tol, atol=0)
                        torch.testing.assert_close(grads[2], (2*db).float(), rtol=tol, atol=0)
                        ref_proj = dx[:, None]*source[None, :]
                        if amp:
                            ref_proj = ref_proj.to(torch.bfloat16).float()
                        for wgrad, bgrad in ((grads[3], grads[4]), (grads[5], grads[6])):
                            torch.testing.assert_close(wgrad, ref_proj, rtol=tol, atol=0)
                            torch.testing.assert_close(bgrad, dx, rtol=tol, atol=0)
                        results.append((out.features.detach(), *grads))
                    for direct, replay in zip(*results):
                        torch.testing.assert_close(direct, replay, rtol=0, atol=0)

    def test_wide_direction_observation_output_norm_checkpoint(self):
        """Both learned banks retain finite physical VJPs for wide upstreams."""
        from contextlib import nullcontext
        from rgformer.components import RangeSafeLayerNorm
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    cfg = configuration()
                    model = cfg["model"]
                    model["encoder"]["stages"] = [
                        dict(model["encoder"]["stages"][0], channels=4)]
                    model["memory"].update(dim=4, output_norm=True,
                        fine_tokens=2, coarse_tokens=2, fine_source_stage=0,
                        coarse_source_stage=0, fusion_hidden_dims=[])
                    module = ObservationMemory(model).to(device).train()
                    self.assertIsInstance(module.output_norm, RangeSafeLayerNorm)
                    with torch.no_grad():
                        for projection in (*module.stage_projections, module.coarse_projection):
                            projection.weight.copy_(torch.eye(4, device=device))
                            projection.bias.zero_()
                        for p in module.fusion.parameters():
                            p.zero_()
                        module.type_embedding.zero_()
                    row = [1e20, -1e20, 1e20, -1e20]
                    xyz = torch.zeros(1, 2, 3, device=device)
                    mask = torch.tensor([[True, False]], device=device)
                    upstream = torch.tensor([1e38, 1.5e38, 1.5e38, 1e38], device=device)
                    params = (module.output_norm.weight, module.output_norm.bias,
                              module.stage_projections[0].weight,
                              module.coarse_projection.weight)
                    results = []
                    for use_checkpoint in (False, True):
                        feat = torch.tensor([[row, [float("nan")]*4]], device=device,
                                            requires_grad=True)
                        context = (torch.autocast(device_type=device, dtype=torch.bfloat16)
                                   if amp else nullcontext())
                        with context:
                            out = module((tokens(feat, xyz, mask),),
                                sampling_seed=41, grid_resolution=32,
                                compute=cfg["compute"], use_checkpoint=use_checkpoint)
                        self.assertEqual(int(out.mask.sum()), 2)
                        self.assertTrue((out.features[~out.mask] == 0).all())
                        g = torch.zeros_like(out.features)
                        g[out.mask] = upstream.to(g.dtype)
                        # Inject the finite upstream directly, not by summing
                        # a huge scalar loss (which need not be representable).
                        rng = torch.random.get_rng_state()
                        cuda_rng = (torch.cuda.get_rng_state(device) if device == "cuda"
                                    else None)
                        grads = torch.autograd.grad(out.features, (feat, *params), g)
                        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
                        if cuda_rng is not None:
                            self.assertTrue(torch.equal(torch.cuda.get_rng_state(device), cuda_rng))
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        self.assertTrue((grads[0][~mask] == 0).all())

                        # Independent FP64 normalization at the real stored
                        # projection input. Model the BF16 GEMM boundaries,
                        # not imaginary higher-precision feature words.
                        stored = feat[0, 0].detach()
                        if amp:
                            stored = stored.to(torch.bfloat16)
                        xr = stored.double().requires_grad_()
                        wr = params[0].detach().double().requires_grad_()
                        br = params[1].detach().double().requires_grad_()
                        centered = xr - xr.mean()
                        ref = centered/(centered.square().mean()
                                        + module.output_norm.eps).sqrt()*wr + br
                        dx, dw, db = torch.autograd.grad(ref, (xr, wr, br),
                                                         g[out.mask][0].double())
                        if amp:
                            dx = dx.to(torch.bfloat16).float()
                        else:
                            dx = dx.float()
                        tol = .025 if amp else 5e-6
                        torch.testing.assert_close(out.features[out.mask].float(),
                                                   ref.float().expand(2, -1),
                                                   rtol=5e-6, atol=5e-6)
                        torch.testing.assert_close(grads[0][0,0], 2*dx, rtol=tol, atol=0)
                        torch.testing.assert_close(grads[1], (2*dw).float(),
                                                   rtol=tol, atol=0)
                        torch.testing.assert_close(grads[2], (2*db).float(),
                                                   rtol=tol, atol=0)
                        ref_proj = dx[:, None]*stored.float()[None, :]
                        if amp:
                            ref_proj = ref_proj.to(torch.bfloat16).float()
                        for grad in grads[3:]:
                            torch.testing.assert_close(grad, ref_proj, rtol=tol, atol=0)
                        results.append((out.features.detach(), *grads))
                    for direct, replay in zip(*results):
                        torch.testing.assert_close(direct, replay, rtol=0, atol=0)

    def test_common_offset_observation_output_norm_checkpoint(self):
        """Exercise the actual dual-bank normalization and learned gradients."""
        from contextlib import nullcontext
        from rgformer.components import RangeSafeLayerNorm
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append(True)
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    cfg = configuration()
                    model = cfg["model"]
                    model["encoder"]["stages"] = [
                        dict(model["encoder"]["stages"][0], channels=4)]
                    model["memory"].update(dim=4, output_norm=True,
                        fine_tokens=2, coarse_tokens=2, fine_source_stage=0,
                        coarse_source_stage=0, fusion_hidden_dims=[])
                    module = ObservationMemory(model).to(device).train()
                    self.assertIsInstance(module.output_norm, RangeSafeLayerNorm)
                    with torch.no_grad():
                        for projection in (*module.stage_projections, module.coarse_projection):
                            projection.weight.copy_(torch.eye(4, device=device))
                            projection.bias.zero_()
                        for p in module.fusion.parameters():
                            p.zero_()
                        module.type_embedding.zero_()
                        module.output_norm.weight.copy_(
                            torch.tensor([.75, 1.25, -1., .5], device=device))
                        module.output_norm.bias.copy_(
                            torch.tensor([.125, -.25, .5, -.125], device=device))
                    # Distinct FP32 words near 1e8; the BF16 case uses
                    # a separate representable narrow row, not lost bits.
                    row = ([32768., 32768., 33024., 33280.] if amp
                           else [1e8, 1e8+8, 1e8+16, 1e8+24])
                    xyz = torch.zeros(1, 2, 3, device=device)
                    mask = torch.tensor([[True, False]], device=device)
                    upstream = torch.tensor([1., 2., 4., 8.], device=device)
                    # Each bank receives an identity projection from the
                    # one real source. Derive expected outputs and VJPs
                    # independently in FP64 from those actual stored words.
                    ref_x = torch.tensor(row, device=device,
                        dtype=torch.bfloat16 if amp else torch.float32).double().requires_grad_()
                    ref_w = module.output_norm.weight.detach().double().requires_grad_()
                    ref_b = module.output_norm.bias.detach().double().requires_grad_()
                    delta = ref_x-ref_x[:1].detach()
                    center = delta-delta.mean()
                    ref_y = center/(center.square().mean()+module.output_norm.eps).sqrt()
                    ref_y = ref_y*ref_w+ref_b
                    dx, dw, db = torch.autograd.grad(ref_y, (ref_x, ref_w, ref_b),
                                                     upstream.double())
                    if amp:
                        dx = dx.to(torch.bfloat16).float()
                    else:
                        dx = dx.float()
                    # Direct and real non-reentrant checkpoint paths must
                    # produce the same results, including RNG and VJPs.
                    results = []
                    params = (module.output_norm.weight, module.output_norm.bias,
                              module.stage_projections[0].weight,
                              module.coarse_projection.weight)
                    for use_checkpoint in (False, True):
                        feat = torch.tensor([[row, [float("nan")]*4]], device=device,
                                            requires_grad=True)
                        ctx = (torch.autocast(device_type=device, dtype=torch.bfloat16)
                               if amp else nullcontext())
                        with ctx:
                            out = module((tokens(feat, xyz, mask),),
                                sampling_seed=41, grid_resolution=32,
                                compute=cfg["compute"], use_checkpoint=use_checkpoint)
                        self.assertEqual(int(out.mask.sum()), 2)
                        self.assertTrue((out.features[~out.mask] == 0).all())
                        self.assertTrue(torch.isfinite(out.features).all())
                        torch.testing.assert_close(out.features[out.mask].float(),
                                                   ref_y.float().expand(2, -1),
                                                   rtol=3e-6, atol=3e-6)
                        rng = torch.random.get_rng_state()
                        cuda_rng = (torch.cuda.get_rng_state(device) if device == "cuda"
                                    else None)
                        grads = torch.autograd.grad(
                            (out.features.float()*upstream).sum(), (feat, *params))
                        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
                        if cuda_rng is not None:
                            self.assertTrue(torch.equal(torch.cuda.get_rng_state(device), cuda_rng))
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        self.assertTrue((grads[0][~mask] == 0).all())
                        scale = dx.abs().amax().clamp_min(1e-30)
                        tol = .02 if amp else 3e-5
                        torch.testing.assert_close(grads[0][0,0]/scale, 2*dx/scale,
                                                   rtol=tol, atol=tol)
                        torch.testing.assert_close(grads[1], (2*dw).float(),
                                                   rtol=3e-5, atol=3e-6)
                        torch.testing.assert_close(grads[2], (2*db).float(),
                                                   rtol=0, atol=0)
                        # Check both trainable projections, not just the
                        # shared norm; BF16 rounds the real GEMM product.
                        ref_proj = dx[:, None]*ref_x.detach().float()[None, :]
                        if amp:
                            ref_proj = ref_proj.to(torch.bfloat16).float()
                        for grad in grads[3:]:
                            torch.testing.assert_close(grad, ref_proj,
                                                       rtol=tol, atol=tol)
                        results.append((out.features.detach(), *grads))
                    for direct, replay in zip(*results):
                        torch.testing.assert_close(direct, replay, rtol=0, atol=0)

    def test_wide_finite_observation_output_norm_checkpoint(self):
        """The real fine/coarse banks retain wide but finite feature signal."""
        from contextlib import nullcontext
        from rgformer.components import RangeSafeLayerNorm
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append(True)
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    cfg = configuration()
                    model = cfg["model"]
                    model["encoder"]["stages"] = [
                        dict(model["encoder"]["stages"][0], channels=4)]
                    model["memory"].update(dim=4, output_norm=True,
                        fine_tokens=2, coarse_tokens=2, fine_source_stage=0,
                        coarse_source_stage=0, fusion_hidden_dims=[])
                    module = ObservationMemory(model).to(device).train()
                    self.assertIsInstance(module.output_norm, RangeSafeLayerNorm)
                    with torch.no_grad():
                        for p in (*module.stage_projections, module.coarse_projection):
                            p.weight.copy_(torch.eye(4, device=device))
                            p.bias.zero_()
                        for p in module.fusion.parameters():
                            p.zero_()
                        module.type_embedding.zero_()
                    # One real source; all other source/anchor rows are padding.
                    feat = torch.tensor([[[1e20, -1e20, 1e20, -1e20],
                                          [float("nan")]*4]],
                                        device=device, requires_grad=True)
                    xyz = torch.zeros(1, 2, 3, device=device)
                    mask = torch.tensor([[True, False]], device=device)
                    ctx = (torch.autocast(device_type=device, dtype=torch.bfloat16)
                           if amp else nullcontext())
                    with ctx:
                        out = module((tokens(feat, xyz, mask),),
                            sampling_seed=41, grid_resolution=32,
                            compute=cfg["compute"], use_checkpoint=True)
                    self.assertEqual(int(out.mask.sum()), 2)
                    self.assertTrue(torch.isfinite(out.features).all())
                    self.assertTrue((out.features[~out.mask] == 0).all())
                    target = torch.tensor([[1., -1., 1., -1.]], device=device)
                    torch.testing.assert_close(out.features[out.mask].float(),
                                               target.expand(2, -1), rtol=1e-5, atol=1e-5)
                    upstream = torch.tensor([1., 2., 3., 4.], device=device)
                    (out.features.float()*upstream).sum().backward()
                    self.assertTrue(torch.isfinite(feat.grad).all())
                    self.assertTrue((feat.grad[~mask] == 0).all())
                    expected = torch.tensor([-2., -2., 2., 2.], device=device)
                    torch.testing.assert_close(feat.grad[0,0]*1e20, expected,
                                               rtol=.02 if amp else 3e-5,
                                               atol=.02 if amp else 3e-5)
                    torch.testing.assert_close(module.output_norm.weight.grad,
                                               2*upstream*target[0])
                    torch.testing.assert_close(module.output_norm.bias.grad, 2*upstream)
                    self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                        for p in module.parameters()))

    def test_fusion_and_normalization_ignore_padding_in_backward(self):
        # Same parameters and real anchors, but physically remove all
        # ignored rows/empty samples in the reference. Include a missing
        # level without disabling the other learned fusion contributions.
        for defect in ("fusion", "norm"):
            with self.subTest(defect=defect):
                torch.manual_seed(127)
                cfg = configuration()
                m = cfg["model"]
                m["memory"].update(dim=2, output_norm=defect=="norm", fine_tokens=3,
                                   coarse_tokens=3, fine_source_stage=0,
                                   coarse_source_stage=0, fusion_hidden_dims=[2,2])
                for stage in m["encoder"]["stages"]:
                    stage["channels"] = 2
                module = ObservationMemory(m).eval()
                with torch.no_grad():
                    for p in (*module.stage_projections, module.coarse_projection):
                        p.weight.copy_(torch.eye(2))
                        p.bias.zero_()
                    if defect == "fusion":
                        module.fusion.first.weight[0].zero_()
                        module.fusion.first.weight[0,0] = -3e38
                        module.fusion.first.bias[0] = 2e38
                        module.fusion.linears[1].weight[:,0] = 2.
                    else:
                        # True tokens cancel the large type embedding.
                        # Padding alone must never enter LayerNorm with it.
                        for p in module.fusion.parameters():
                            p.zero_()
                        module.type_embedding.fill_(1e20)
                levels, small = [], []
                mask = torch.tensor([[True,False],[False,False]])
                xyz = torch.zeros(2,2,3)
                for i in range(len(m["encoder"]["stages"])):
                    live = i == 0 or (i == 1 and defect == "fusion")
                    features = torch.full((2,2,2), float("nan"))
                    features[...,1] = float("inf")
                    features[0,0] = (torch.tensor([-1e20,-1e20]) if defect == "norm"
                                     else torch.tensor([1.+i, -1.+i*.5]))
                    features.requires_grad_()
                    sm = mask if live else torch.zeros_like(mask)
                    levels.append(tokens(features, xyz, sm))
                    small.append(tokens(features[:1,:1].detach().clone().requires_grad_(),
                                        xyz[:1,:1], sm[:1,:1]))
                ref = deepcopy(module)
                ref.fine_tokens = ref.coarse_tokens = 1
                kw = dict(sampling_seed=1, grid_resolution=32, compute=cfg["compute"])
                out = module(levels, **kw)
                expected = ref(small, **kw)
                self.assertTrue(torch.isfinite(out.features).all())
                self.assertTrue((out.features[~out.mask] == 0).all())
                torch.testing.assert_close(out.features[0,out.mask[0]], expected.features[0])
                weight = torch.tensor([1.,-.5])
                (out.features * weight).sum().backward()
                (expected.features * weight).sum().backward()
                for large, compact in zip(levels, small):
                    self.assertTrue(torch.isfinite(large.features.grad).all())
                    self.assertTrue((large.features.grad[~large.mask] == 0).all())
                    torch.testing.assert_close(large.features.grad[:1,:1], compact.features.grad,
                                               rtol=3e-4, atol=3e-6)
                for (name,p), (_,q) in zip(module.named_parameters(), ref.named_parameters()):
                    with self.subTest(parameter=name):
                        self.assertIsNotNone(p.grad)
                        self.assertIsNotNone(q.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())
                        torch.testing.assert_close(p.grad, q.grad, rtol=3e-4, atol=3e-6)


class TestStructureMemory(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(74)
        self.cfg = configuration()
        self.model = self.cfg["model"]
        # Independently configured widths and internal head_dim.
        self.model["memory"]["dim"] = 24
        self.model["structure_encoder"].update(dim=32, layers=2, tokens=3)
        self.model["structure_encoder"]["attention"]["head_dim"] = 5
        self.model, _ = resolve_model_config(self.model, self.cfg["geometry"])
        self.compute = self.cfg["compute"]

    def observation(self, device="cpu"):
        f = torch.randn(2,5,24,device=device,requires_grad=True)
        xyz = torch.randn(2,5,3,device=device)
        mask = torch.tensor([[1,1,1,1,1],[1,1,0,0,0]],dtype=torch.bool,device=device)
        xyz = xyz.masked_fill(~mask[...,None], float("nan"))
        return MemoryBank(f, xyz, mask)

    def test_fixed_observation_inputs_shared_across_structure_layers(self):
        from contextlib import nullcontext
        from rgformer import attention, neighborhood, structure

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [(False, False, False, False), (False, True, False, False),
                     (False, True, True, True)]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append((True, True, False, False))
            for bf16, replay, whole, frozen in modes:
                with self.subTest(device=device, bf16=bf16, replay=replay,
                                  whole=whole, frozen=frozen):
                    cfg = deepcopy(self.model)
                    st = cfg["structure_encoder"]
                    st.update(layers=3, tokens=3, dropout=.12)
                    st["attention"]["dropout"] = .1
                    torch.manual_seed(16101)
                    module = StructureEncoder(cfg).to(device).train()
                    if frozen:
                        module.requires_grad_(False)
                    obs = self.observation(device)
                    om = obs.mask.clone()
                    # A real query with no keys, plus partially padded keys.
                    om[0, -1] = False
                    om[1].zero_()
                    f0 = obs.features.detach().masked_fill(~om[..., None], float("nan"))
                    xyz0 = obs.xyz.masked_fill(~om[..., None], float("nan"))
                    compute = dict(self.compute, geometry_message_chunk=2,
                                   attention_query_chunk=2)
                    outcomes = []
                    for shared in (False, True):
                        module.zero_grad(set_to_none=True)
                        f, xyz = [v.detach().clone().requires_grad_()
                                  for v in (f0, xyz0)]
                        bank = MemoryBank(f, xyz, om)
                        calls, projections = [], []
                        def record_read(_, args, kw):
                            calls.append((args[1], kw.get("key_layout"),
                                          kw.get("prepared_features")))
                        def record_projection(_, args):
                            projections.append(args[0])
                        handles = []
                        for layer in module.layers:
                            handles.append(layer.cross_attention.register_forward_pre_hook(
                                record_read, with_kwargs=True))
                            for projection in (layer.cross_attention.k, layer.cross_attention.v):
                                handles.append(projection.register_forward_pre_hook(record_projection))
                        torch.manual_seed(16102)
                        if device == "cuda":
                            torch.cuda.manual_seed_all(16102)
                        budget = (patch.object(neighborhood, "_CONTINUOUS_GEOMETRY_CACHE_ELEMENTS", 0)
                                  if whole else nullcontext())
                        try:
                            with (budget,
                                  patch.object(structure, "prepare_attention_keys",
                                               wraps=attention.prepare_attention_keys) as key_prep,
                                  patch.object(structure, "prepare_attention_features",
                                               wraps=attention.prepare_attention_features) as feat_prep):
                                with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                    if shared:
                                        out = module(bank, compute=compute, use_checkpoint=replay)
                                    else:
                                        # Original independent preparation in every layer.
                                        z, u, mask = module.initial_tokens(bank)
                                        for layer in module.layers:
                                            z, u = layer(z, u, mask, *bank,
                                                compute["geometry_message_chunk"],
                                                compute["attention_query_chunk"],
                                                use_checkpoint=replay)
                                        out = MemoryBank(module.output_norm(z), u, mask)
                                self.assertEqual(len(calls), 3)
                                self.assertEqual(len(projections), 6)
                                self.assertFalse(torch.equal(calls[0][0], calls[1][0]))
                                self.assertFalse(torch.equal(calls[1][0], calls[2][0]))
                                if shared:
                                    self.assertIsNotNone(calls[0][1])
                                    self.assertIsNotNone(calls[0][2])
                                    self.assertTrue(all(c[1] is calls[0][1] and
                                                        c[2] is calls[0][2] for c in calls))
                                    self.assertTrue(all(p is calls[0][2] for p in projections))
                                else:
                                    self.assertTrue(all(c[1] is None and c[2] is None for c in calls))
                                    self.assertEqual(len({p.data_ptr() for p in projections}), 3)
                                rng = torch.get_rng_state().clone()
                                cuda_rng = (torch.cuda.get_rng_state().clone()
                                            if device == "cuda" else None)
                                loss = weighted_loss(out) + out.xyz.square().mean()
                                loss.backward()
                                self.assertEqual(key_prep.call_count, int(shared))
                                self.assertEqual(feat_prep.call_count, int(shared))
                                if shared:
                                    # Replayed cross reads must still receive the same
                                    # live prepared objects, not recompute from raw keys.
                                    self.assertTrue(all(c[1] is calls[0][1] and
                                                        c[2] is calls[0][2] for c in calls))
                                    self.assertTrue(all(p is calls[0][2] for p in projections))
                                    if replay:
                                        self.assertGreater(len(calls), 3)
                                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                                if cuda_rng is not None:
                                    self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state()))
                        finally:
                            for handle in handles:
                                handle.remove()
                        self.assertTrue(torch.isfinite(out.features).all())
                        self.assertTrue(torch.isfinite(out.xyz).all())
                        for v in (f, xyz):
                            self.assertTrue(torch.isfinite(v.grad).all())
                            self.assertTrue((v.grad[~om] == 0).all())
                            self.assertGreater(v.grad[om].abs().sum().item(), 0.)
                        grads = {n: p.grad.clone() if p.grad is not None else None
                                 for n,p in module.named_parameters()}
                        if not frozen:
                            for i in range(3):
                                for part in ("k", "v"):
                                    g = grads[f"layers.{i}.cross_attention.{part}.weight"]
                                    self.assertGreater(g.abs().sum().item(), 0.)
                            self.assertGreater(module.layers[0].reference_update.last.weight.grad.abs().sum().item(), 0.)
                        outcomes.append((out.features.detach(), out.xyz.detach(), loss.detach(),
                                         f.grad.clone(), xyz.grad.clone(), grads, rng, cuda_rng))
                    a, b = outcomes
                    for x,y in zip(a[:3],b[:3]):
                        torch.testing.assert_close(x,y, rtol=0 if device=="cpu" else 2e-5,
                                                  atol=0 if device=="cpu" else 2e-6)
                    tol = dict(rtol=.02 if bf16 else 5e-5, atol=2e-5 if bf16 else 2e-6)
                    for x,y in zip(a[3:5],b[3:5]):
                        torch.testing.assert_close(x,y,**tol)
                    for n,x in a[5].items():
                        y = b[5][n]
                        self.assertEqual(x is None,y is None,n)
                        if x is not None:
                            self.assertTrue(torch.isfinite(y).all(),n)
                            torch.testing.assert_close(x,y,**tol,msg=n)
                    self.assertTrue(torch.equal(a[6],b[6]))
                    if device == "cuda":
                        self.assertTrue(torch.equal(a[7],b[7]))

    def test_fixed_observation_inputs_disabled_bias_single_and_inference(self):
        from rgformer import attention, structure
        for layers in (0, 1, 3):
            for spatial in (False, True):
                with self.subTest(layers=layers, spatial=spatial):
                    cfg = deepcopy(self.model)
                    st = cfg["structure_encoder"]
                    st["layers"] = layers
                    st["attention"]["spatial_bias"] = spatial
                    module = StructureEncoder(cfg).eval()
                    obs = self.observation()
                    f = obs.features.detach().masked_fill(~obs.mask[..., None], float("nan"))
                    bank = MemoryBank(f, obs.xyz, obs.mask)
                    with (torch.inference_mode(),
                          patch.object(structure, "prepare_attention_keys",
                                       wraps=attention.prepare_attention_keys) as keys,
                          patch.object(structure, "prepare_attention_features",
                                       wraps=attention.prepare_attention_features) as features,
                          patch.object(structure, "checkpoint",
                                       side_effect=AssertionError("inference checkpoint"))):
                        actual = module(bank, compute=self.compute, use_checkpoint=True)
                        self.assertEqual(keys.call_count, int(layers > 1))
                        self.assertEqual(features.call_count, int(layers > 1))
                        z, u, mask = module.initial_tokens(bank)
                        for layer in module.layers:
                            z, u = layer(z, u, mask, *bank,
                                self.compute["geometry_message_chunk"],
                                self.compute["attention_query_chunk"])
                        torch.testing.assert_close(actual.features, module.output_norm(z), rtol=0, atol=0)
                        torch.testing.assert_close(actual.xyz, u, rtol=0, atol=0)
                        self.assertTrue(torch.isfinite(actual.features).all())
                        self.assertTrue(torch.isfinite(actual.xyz).all())

    def test_initialization_layer_order_and_reference_formula(self):
        module = StructureEncoder(self.model).eval()
        obs = self.observation()
        expected_global = torch.stack([obs.features[i, m].mean(0) for i,m in enumerate(obs.mask)])
        expected_z = module.queries[None] + module.global_projection(expected_global)[:,None]
        expected_u = module.learned_references[None] + module.reference_init(expected_z)
        z,u,mask = module.initial_tokens(obs)
        torch.testing.assert_close(z, expected_z)
        torch.testing.assert_close(u, expected_u)
        self.assertTrue((module.learned_references.abs() <= .5).all())
        layer = module.layers[0]
        self.assertEqual(layer.cross_attention.k.in_features, 24)
        self.assertEqual(layer.self_attention.k.in_features, 32)
        self.assertEqual(layer.cross_attention.q.out_features, 20)
        # Independent branch composition against the actual layer, including
        # gate, residual order and the reference update after FFN.
        geom = ContinuousGeometry(u)
        norm = layer.local_norm(z)
        update = norm
        for gc in layer.local_gc:
            update = gc(update, geom, message_chunk=2)
        update = layer.ema(layer.ca(update, mask), mask, geom, message_chunk=2)
        expected = z + layer.local_scale(layer.local_gate(norm, update))
        norm = layer.cross_norm(expected)
        update = layer.cross_attention(norm, u, mask, obs.features, obs.xyz, obs.mask, query_chunk=2)
        expected = expected + layer.cross_scale(layer.cross_gate(norm, update))
        norm = layer.self_norm(expected)
        update = norm
        for gc in layer.pre_gc:
            update = gc(update, geom, message_chunk=2)
        update = layer.self_attention(update, u, mask, update, u, mask, query_chunk=2)
        for gc in layer.post_gc:
            update = gc(update, geom, message_chunk=2)
        expected = expected + layer.self_scale(layer.self_gate(norm, update))
        expected = expected + layer.ffn_scale(layer.ffn(layer.ffn_norm(expected)))
        updated_u = u + layer.reference_step * torch.tanh(layer.reference_update(expected))
        actual, actual_u = layer(z,u,mask,*obs,2,2)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_u, updated_u)
        self.assertEqual(actual_u.dtype, torch.float32)

    def test_reference_update_saturated_tanh_checkpoint_autocast(self):
        from torch.utils.checkpoint import checkpoint
        # Exercise ordinary and saturated FP32 tanh in the real U update.
        # Native saturation may zero the derivative; ordinary lanes stay live.
        for autocast in (False, True):
            for use_checkpoint in (False, True):
                with self.subTest(autocast=autocast, checkpoint=use_checkpoint):
                    module = StructureEncoder(self.model).eval()
                    obs = self.observation()
                    z, u, mask = module.initial_tokens(obs)
                    layer = module.layers[0]
                    bias = layer.reference_update.last.bias
                    with torch.no_grad():
                        layer.reference_update.last.weight.zero_()
                        bias.copy_(torch.tensor([1., -2., 20.]))
                    before = u.detach().clone()
                    args = (z, u, mask, obs.features, obs.xyz, obs.mask, 2, 2)
                    with torch.autocast(device_type="cpu", dtype=torch.bfloat16,
                                        enabled=autocast):
                        if use_checkpoint:
                            _, updated = checkpoint(layer, *args, use_reentrant=False)
                        else:
                            _, updated = layer(*args)
                    native = before + layer.reference_step * bias.detach().tanh()
                    torch.testing.assert_close(updated, native, rtol=0, atol=0)
                    self.assertEqual(updated.dtype, torch.float32)
                    weight = torch.tensor([1., -2., .5]).expand_as(updated)
                    (updated * weight).sum().backward()
                    direct = bias.detach().expand_as(updated).clone().requires_grad_()
                    per_token, = torch.autograd.grad(
                        direct.tanh(), direct, weight * layer.reference_step)
                    if autocast:
                        # The final feature Linear's BF16 output is cast
                        # to FP32 before tanh; its backward casts back.
                        per_token = per_token.bfloat16().float()
                    expected = per_token.sum(dim=(0, 1))
                    self.assertTrue((bias.grad[:2] != 0).all())
                    self.assertEqual(bias.grad[2].item(), 0.)
                    torch.testing.assert_close(bias.grad, expected,
                                               rtol=0.009 if autocast else 4e-6,
                                               atol=1e-22)
                    self.assertTrue(torch.isfinite(layer.reference_update.last.weight.grad).all())
                    self.assertGreater(layer.reference_update.last.weight.grad.abs().sum().item(), 0.)

    def test_current_reference_reused_then_updated_and_gradients(self):
        module = StructureEncoder(self.model).eval()
        obs = self.observation()
        references, geometries = [], []
        handles = []
        for layer in module.layers:
            def record_gc(_, args):
                geometries.append(args[1])
            def record_attn(_, args):
                references.append(args[1])
            for gc in [*layer.local_gc, *layer.pre_gc, *layer.post_gc, *layer.ema.geometry[0]]:
                handles.append(gc.register_forward_pre_hook(record_gc))
            handles.append(layer.cross_attention.register_forward_pre_hook(record_attn))
            handles.append(layer.self_attention.register_forward_pre_hook(record_attn))
        try:
            out = module(obs, compute=self.compute)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(len(geometries),8)
        self.assertTrue(all(g is geometries[0] for g in geometries[:4]))
        self.assertTrue(all(g is geometries[4] for g in geometries[4:]))
        self.assertIsNot(geometries[0],geometries[4])
        self.assertIs(references[0],references[1])
        self.assertIs(references[2],references[3])
        self.assertIs(geometries[0].references,references[0])
        self.assertIs(geometries[4].references,references[2])
        self.assertFalse(torch.equal(references[0], references[2]))
        self.assertTrue(out.mask.all())
        self.assertEqual(tuple(out.features.shape),(2,3,32))
        self.assertEqual(tuple(out.xyz.shape),(2,3,3))
        # ONLY final features, not a direct U loss: must backpropagate
        # through layer 2 geometry into layer 1's coordinate update.
        weighted_loss(out).backward()
        for p in (module.learned_references,module.reference_init.first.weight,
                  module.layers[0].reference_update.first.weight,obs.features):
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(),0)
        self.assertIsNone(module.layers[-1].reference_update.first.weight.grad)
        self.assertTrue((obs.features.grad[~obs.mask]==0).all())
        self.assertFalse(set(map(id,module.layers[0].parameters())) &
                         set(map(id,module.layers[1].parameters())))
        # The final references are separately differentiable for decoder
        # spatial reads (not supervised with an extra loss in production).
        module.zero_grad()
        out = module(obs, compute=self.compute)
        out.xyz.square().mean().backward()
        self.assertGreater(module.layers[-1].reference_update.first.weight.grad.abs().sum().item(),0)

    def test_layer_geometry_reuse_real_gradients_rng_and_checkpoint(self):
        from rgformer import neighborhood

        original_raw = ContinuousGeometry.raw_edges
        original_descriptor = ContinuousGeometry.descriptor
        limit = neighborhood._CONTINUOUS_GEOMETRY_CACHE_ELEMENTS
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = ((False, False), (True, True)) if (
                device == "cpu" or torch.cuda.is_bf16_supported()) else ((False, True),)
            for shared in (True, False):
                for bf16, cp in modes:
                    with self.subTest(device=device, shared=shared, bf16=bf16, cp=cp):
                        cfg = deepcopy(self.model)
                        st = cfg["structure_encoder"]
                        st.update(tokens=5, ema_groups=4, dropout=.15)
                        st["geometry_ema"]["share_group_weights"] = shared
                        st["attention"]["dropout"] = .1
                        st["ffn"]["dropout"] = .1
                        st["gc"]["dropout"] = .1
                        torch.manual_seed(9902)
                        module = StructureEncoder(cfg).to(device).train()
                        obs = self.observation(device)
                        compute = dict(self.compute, geometry_message_chunk=2,
                                       attention_query_chunk=2)
                        # 5 tokens, chunks 2/2/1, 2 layers, 3 scales.
                        chunks = 3
                        cgc_calls = 3 + (1 if shared else 4)
                        scale_count = len(st["continuous_kernel_scales"])
                        results = []
                        keys_before = tuple(module.state_dict())
                        for reuse in (False, True):
                            raw_calls, desc_calls = [], []
                            def raw_edges(geometry, start, end):
                                raw_calls.append((geometry, start, end))
                                return original_raw(geometry, start, end)
                            def descriptor(delta, distance, scale):
                                value = original_descriptor(delta, distance, scale)
                                desc_calls.append((scale, value.requires_grad))
                                return value
                            features = obs.features.detach().clone().requires_grad_()
                            xyz = obs.xyz.detach().clone().requires_grad_()
                            memory = obs._replace(features=features, xyz=xyz)
                            module.zero_grad(set_to_none=True)
                            torch.manual_seed(9903)
                            with (patch.object(neighborhood, "_CONTINUOUS_GEOMETRY_CACHE_ELEMENTS",
                                               limit if reuse else 0),
                                  patch.object(ContinuousGeometry, "raw_edges", raw_edges),
                                  patch.object(ContinuousGeometry, "descriptor",
                                               staticmethod(descriptor))):
                                with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                    out = module(memory, compute=compute, use_checkpoint=cp)
                                forward_raw = list(raw_calls)
                                forward_desc = list(desc_calls)
                                expected = len(module.layers) * chunks * (1 if reuse else cgc_calls)
                                self.assertEqual(len(forward_raw), expected)
                                self.assertEqual(len(forward_desc), expected * scale_count)
                                self.assertTrue(all(live for _, live in forward_desc))
                                # All CGCs in each layer use that layer's
                                # reference, and the cache is released
                                # before the next reference is constructed.
                                geometries = list(dict.fromkeys(g for g, _, _ in forward_raw))
                                self.assertEqual(len(geometries), len(module.layers))
                                self.assertIsNot(geometries[0].references, geometries[1].references)
                                self.assertFalse(torch.equal(geometries[0].references,
                                                             geometries[1].references))
                                for g in geometries:
                                    self.assertEqual(g._scale_geometry, {})
                                    self.assertFalse(g._reuse)
                                rng_forward = torch.get_rng_state().clone()
                                cuda_forward = (torch.cuda.get_rng_state().clone()
                                                if device == "cuda" else None)
                                objective = weighted_loss(out) + out.xyz.square().mean()
                                objective.backward()
                                if cp:
                                    replay = raw_calls[len(forward_raw):]
                                    self.assertTrue(replay)
                                    self.assertTrue(all(g not in geometries for g, _, _ in replay))
                                else:
                                    self.assertEqual(len(raw_calls), len(forward_raw))
                            self.assertEqual(tuple(module.state_dict()), keys_before)
                            self.assertTrue(torch.isfinite(features.grad).all().item())
                            self.assertTrue(torch.isfinite(xyz.grad).all().item())
                            self.assertTrue((features.grad[~memory.mask] == 0).all().item())
                            self.assertTrue((xyz.grad[~memory.mask] == 0).all().item())
                            # Learned references and earlier reference
                            # updates must still receive real gradients.
                            self.assertGreater(module.learned_references.grad.abs().sum().item(), 0.)
                            self.assertGreater(module.layers[0].reference_update.last.weight.grad.abs().sum().item(), 0.)
                            results.append((
                                (out.features.detach(), out.xyz.detach(), objective.detach()),
                                {name: (p.grad.detach().clone() if p.grad is not None else None)
                                 for name, p in module.named_parameters()},
                                (features.grad.detach(), xyz.grad.detach()),
                                (rng_forward, cuda_forward, torch.get_rng_state().clone(),
                                 torch.cuda.get_rng_state().clone() if device == "cuda" else None)))
                        old, new = results
                        for a, b in zip(old[0], new[0]):
                            torch.testing.assert_close(a, b,
                                rtol=0 if device == "cpu" else (2e-2 if bf16 else 1e-5),
                                atol=0 if device == "cpu" else 2e-6)
                        # Sharing the geometry graph changes where the
                        # FP32 U contributions are added. Ordinary
                        # rounding (and BF16 cast-back) may differ.
                        rtol, atol = ((.02, 2e-5) if bf16 else (5e-5, 2e-6))
                        for name, a in old[1].items():
                            b = new[1][name]
                            self.assertEqual(a is None, b is None, name)
                            if a is not None:
                                self.assertTrue(torch.isfinite(b).all().item(), name)
                                torch.testing.assert_close(a, b, rtol=rtol, atol=atol, msg=name)
                        for a, b in zip(old[2], new[2]):
                            torch.testing.assert_close(a, b, rtol=rtol, atol=atol)
                        for a, b in zip(old[3], new[3]):
                            if a is None:
                                self.assertIsNone(b)
                            else:
                                self.assertTrue(torch.equal(a, b))

    def test_structure_residual_checkpoint_matches_whole_layer(self):
        from rgformer import structure, neighborhood
        from torch.utils.checkpoint import checkpoint

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append(True)
            for bf16 in modes:
                for shared, frozen, empty in ((True, False, False),
                                               (False, False, True),
                                               (True, True, False)):
                    with self.subTest(device=device, bf16=bf16, shared=shared,
                                      frozen=frozen, empty=empty):
                        cfg = deepcopy(self.model)
                        st = cfg["structure_encoder"]
                        st.update(tokens=5, ema_groups=4, dropout=.15)
                        st["geometry_ema"]["share_group_weights"] = shared
                        st["attention"]["dropout"] = .1
                        st["ffn"]["dropout"] = .2
                        st["gc"]["dropout"] = .1
                        torch.manual_seed(10203)
                        layer = StructureEncoder(cfg).layers[0].to(device)
                        layer.train(not frozen).requires_grad_(not frozen)
                        z0 = torch.randn(2, 5, st["dim"], device=device)
                        u0 = torch.randn(2, 5, 3, device=device) * .3
                        # Real coincident continuous reference pairs.
                        u0[:, 1] = u0[:, 0]
                        mask = torch.ones(2, 5, dtype=torch.bool, device=device)
                        obs = self.observation(device)
                        om = obs.mask.clone()
                        if empty:
                            om[1].zero_()
                        xyz0 = obs.xyz.masked_fill(~om[..., None], float("nan"))
                        f0 = obs.features.detach().masked_fill(~om[..., None], float("nan"))
                        weights = (torch.randn_like(z0), torch.randn_like(u0))
                        states = []
                        for split in (False, True):
                            layer.zero_grad(set_to_none=True)
                            inputs = [v.detach().clone().requires_grad_()
                                      for v in (z0, u0, f0, xyz0)]
                            z, u, f, xyz = inputs
                            args = (z, u, mask, f, xyz, om, 2, 3)
                            names, prepared, consumers = [], [], []

                            def observe(fn, *a, **kw):
                                names.append(fn.__name__)
                                self.assertFalse(kw["use_reentrant"])
                                self.assertTrue(kw["preserve_rng_state"])
                                if fn.__name__ in ("_local_residual", "_self_residual"):
                                    consumers.append(a[2] if fn.__name__ == "_local_residual"
                                                     else a[3])
                                out = checkpoint(fn, *a, **kw)
                                if fn.__name__ == "_prepare_continuous_checkpoint_geometry":
                                    prepared.append(out)
                                return out

                            torch.manual_seed(10204)
                            with patch.object(structure, "checkpoint", observe):
                                with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                    out = (layer(*args, use_checkpoint=True) if split else
                                           checkpoint(layer, *args, use_reentrant=False,
                                                      preserve_rng_state=True))
                                fwd_rng = torch.get_rng_state().clone()
                                fwd_cuda = (torch.cuda.get_rng_state().clone()
                                            if device == "cuda" else None)
                                loss = sum((v.float()*w).mean() for v,w in zip(out, weights))
                                loss.backward()
                            if split:
                                self.assertEqual(names, [
                                    "_prepare_continuous_checkpoint_geometry",
                                    "_local_residual", "_cross_residual", "_self_residual",
                                    "_ffn_and_reference"])
                                self.assertEqual(len(prepared), 1)
                                bank = prepared[0]
                                self.assertIsInstance(bank, neighborhood._PreparedContinuousGeometry)
                                self.assertIs(consumers[0], bank)
                                self.assertIs(consumers[1], bank)
                                self.assertIs(bank.references, u)
                                self.assertEqual(len(bank.chunks), 3)  # 2/2/1
                                for chunk in bank.chunks:
                                    for eta, radial in chunk:
                                        self.assertEqual(eta.dtype, torch.float32)
                                        self.assertEqual(radial.dtype, torch.float32)
                                        self.assertTrue(eta.requires_grad)
                                        self.assertTrue(radial.requires_grad)
                            else:
                                self.assertEqual(names, [])
                            self.assertTrue(all(v.grad is not None and
                                                torch.isfinite(v.grad).all().item()
                                                for v in inputs))
                            self.assertTrue((f.grad[~om] == 0).all().item())
                            self.assertTrue((xyz.grad[~om] == 0).all().item())
                            self.assertGreater(u.grad.abs().sum().item(), 0.)
                            states.append((tuple(v.detach().clone() for v in out),
                                loss.detach(), tuple(v.grad.clone() for v in inputs),
                                {name: (p.grad.clone() if p.grad is not None else None)
                                 for name,p in layer.named_parameters()},
                                (fwd_rng,fwd_cuda,torch.get_rng_state().clone(),
                                 torch.cuda.get_rng_state().clone() if device == "cuda" else None)))
                        a,b = states
                        # Shared geometry is live in both paths. Splitting
                        # frames can change the FP32 gradient sum order.
                        for v,w in zip(a[0],b[0]):
                            torch.testing.assert_close(v,w,
                                rtol=0 if device=="cpu" else 2e-5,
                                atol=0 if device=="cpu" else 2e-6)
                        torch.testing.assert_close(a[1],b[1],
                            rtol=0 if device=="cpu" else 2e-5,
                            atol=0 if device=="cpu" else 2e-6)
                        tolerance = dict(rtol=.02 if bf16 else 5e-5,
                                         atol=2e-5 if bf16 else 2e-6)
                        for v,w in zip(a[2],b[2]):
                            torch.testing.assert_close(v,w,**tolerance)
                        for name,v in a[3].items():
                            w = b[3][name]
                            self.assertEqual(v is None,w is None,name)
                            if v is not None:
                                self.assertTrue(torch.isfinite(w).all().item(),name)
                                torch.testing.assert_close(v,w,**tolerance,msg=name)
                        for v,w in zip(a[4],b[4]):
                            self.assertEqual(v is None,w is None)
                            if v is not None:
                                self.assertTrue(torch.equal(v,w))
                        if frozen:
                            self.assertTrue(all(v is None for v in b[3].values()))
                            self.assertGreater(b[2][0].abs().sum().item(),0.)
                        else:
                            self.assertGreater(layer.reference_update.last.weight.grad.abs().sum().item(),0.)

    def test_structure_checkpoint_budget_fallback_and_no_grad(self):
        from rgformer import structure, neighborhood
        from torch.utils.checkpoint import checkpoint

        module = StructureEncoder(self.model).eval()
        obs = self.observation()
        z,u,mask = module.initial_tokens(obs)
        layer = module.layers[0]
        args = (z,u,mask,*obs,2,2)
        with (patch.object(neighborhood,"_CONTINUOUS_GEOMETRY_CACHE_ELEMENTS",0),
              patch.object(structure,"checkpoint",wraps=checkpoint) as cp):
            a = layer(*args,use_checkpoint=True)
            self.assertEqual(cp.call_count,1)
            self.assertEqual(cp.call_args.args[0].__name__,"_whole_layer")
            (a[0].square().mean()+a[1].square().mean()).backward()
            self.assertTrue(torch.isfinite(module.learned_references.grad).all().item())
        with (torch.no_grad(),patch.object(structure,"checkpoint",
                side_effect=AssertionError("checkpoint in no_grad"))):
            a = layer(*args,use_checkpoint=True)
            b = layer(*args,use_checkpoint=False)
        for v,w in zip(a,b):
            torch.testing.assert_close(v,w,rtol=0,atol=0)

    def test_layer_geometry_cache_budget_modes_and_standalone(self):
        from rgformer import neighborhood

        cls = neighborhood._LayerContinuousGeometry
        u = torch.tensor([[[0., 0., 0.], [0., 0., 0.],
                           [.2, -.3, .4], [.3, .2, -.1], [.6, 0., .1]]],
                         requires_grad=True)
        scales = (.15, .4, .8)
        elements = u.shape[0] * u.shape[1]**2 * len(scales) * 6
        with patch.object(neighborhood, "_CONTINUOUS_GEOMETRY_CACHE_ELEMENTS", elements):
            g = cls(u, scales, 2, reuse=True)
            first = tuple(g.iter_scale_geometry(0, 2, scales))
            same = tuple(g.iter_scale_geometry(0, 2, scales))
            for a, b in zip(first, same):
                self.assertIs(a[0], b[0])
                self.assertIs(a[1], b[1])
                self.assertTrue(a[0].requires_grad)
                self.assertTrue(a[1].requires_grad)
            # Alternate chunk partitions or scales and grad modes are
            # never inserted into this layer's bounded cache.
            alternate = tuple(g.iter_scale_geometry(0, 1, scales))
            other_scales = tuple(g.iter_scale_geometry(0, 2, (.4,)))
            self.assertEqual(len(alternate), len(scales))
            self.assertEqual(len(other_scales), 1)
            with torch.no_grad():
                ignored = tuple(g.iter_scale_geometry(0, 2, scales))
            self.assertTrue(all(not v.requires_grad for pair in ignored for v in pair))
            self.assertEqual(tuple(g._scale_geometry), ((0, 2),))
            for a, b in zip(first, ignored):
                for x, y in zip(a, b):
                    self.assertIsNot(x, y)
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
            g.release_scale_geometry()
            self.assertEqual(g._scale_geometry, {})
            self.assertFalse(g._reuse)
            after = tuple(g.iter_scale_geometry(0, 2, scales))
            self.assertIsNot(after[0][0], first[0][0])
            # No external reference is needed for the original live
            # tensors to retain gradients after cache release.
            sum(x.sum() for pair in first for x in pair).backward()
            self.assertTrue(torch.isfinite(u.grad).all().item())
            self.assertGreater(u.grad.abs().sum().item(), 0.)
        with patch.object(neighborhood, "_CONTINUOUS_GEOMETRY_CACHE_ELEMENTS", elements - 1):
            big = cls(u, scales, 2, reuse=True)
            self.assertFalse(big._reuse)
            a = tuple(big.iter_scale_geometry(0, 2, scales))
            b = tuple(big.iter_scale_geometry(0, 2, scales))
            self.assertEqual(big._scale_geometry, {})
            self.assertIsNot(a[0][0], b[0][0])
            for av, bv in zip(a, b):
                for x, y in zip(av, bv):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
        # Ordinary public geometry remains stateless across independent
        # backward calls using the same leaf references.
        plain = ContinuousGeometry(u)
        gradients = []
        for _ in range(2):
            u.grad = None
            vals = tuple(plain.iter_scale_geometry(0, 2, scales))
            sum(x.sum() for pair in vals for x in pair).backward()
            gradients.append(u.grad.clone())
        torch.testing.assert_close(*gradients, rtol=0, atol=0)

    def test_zero_local_disabled_gates_and_empty_observation(self):
        st = self.model["structure_encoder"]
        st.update(geometry_conv_layers=0,attention_pre_conv_layers=0,attention_post_conv_layers=0,
                  output_norm=False)
        st["channel_attention"]["enabled"] = False
        st["geometry_ema"]["enabled"] = False
        st["gate"]["enabled"] = False
        module = StructureEncoder(self.model).eval()
        obs = self.observation()
        obs = obs._replace(mask=torch.zeros_like(obs.mask))
        z,u,mask = module.initial_tokens(obs)
        for layer in module.layers:
            self.assertFalse(layer.local_active)
            self.assertFalse(hasattr(layer,"local_norm"))
            self.assertEqual(len(layer.pre_gc)+len(layer.post_gc),0)
            self.assertEqual(list(layer.cross_gate.parameters()),[])
            # Cross branch must give zero when all keys are masked.
            norm = layer.self_norm(z)
            expected = z + layer.self_scale(layer.self_attention(norm,u,mask,norm,u,mask,query_chunk=2))
            expected = expected + layer.ffn_scale(layer.ffn(layer.ffn_norm(expected)))
            z,u = layer(z,u,mask,*obs,2,2)
            torch.testing.assert_close(z, expected)
        actual = module(obs, compute=self.compute)
        torch.testing.assert_close(actual.features,z)
        torch.testing.assert_close(actual.xyz,u)
        # Zero-depth geometry branch still executes active CA/EMA.
        st["channel_attention"]["enabled"] = True
        st["geometry_ema"]["enabled"] = True
        st["geometry_ema"]["geometry_conv_layers"] = 0
        module = StructureEncoder(self.model).eval()
        self.assertTrue(module.layers[0].local_active)
        self.assertEqual(len(module.layers[0].local_gc),0)
        self.assertTrue(torch.isfinite(module(obs,compute=self.compute).features).all())


class TestDualMemoryIntegration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(81)
        self.cfg = configuration()
        self.model = self.cfg["model"]
        self.model["structure_encoder"]["layers"] = 2
        self.model["structure_encoder"]["dropout"] = .1
        self.model["memory"]["dropout"] = .1
        self.compute = self.cfg["compute"]

    def modules(self, device):
        return [m.to(device) for m in (Stem(self.model),Encoder(self.model),
                                       ObservationMemory(self.model),StructureEncoder(self.model))]

    def inputs(self,device):
        xyz = torch.randn(2,20,3,device=device)
        mask = torch.arange(20,device=device)[None] < torch.tensor([[20],[3]],device=device)
        return xyz.masked_fill(~mask[...,None],float("nan")),mask

    def forward(self,modules,points,mask,**kwargs):
        return encode_memories(*modules,points,mask,sampling_seed=55,grid_resolution=32,
                               compute=self.compute,**kwargs)

    def test_checkpoint_rng_gradients_and_chunks(self):
        modules = self.modules("cpu")
        others = deepcopy(modules)
        points,mask = self.inputs("cpu")
        torch.manual_seed(96)
        a = self.forward(modules,points,mask)
        (weighted_loss(a.structure)+a.structure.xyz.square().mean()).backward()
        torch.manual_seed(96)
        b = self.forward(others,points,mask,checkpoint_encoder=True,checkpoint_structure=True)
        (weighted_loss(b.structure)+b.structure.xyz.square().mean()).backward()
        for ba,bb in zip(a,b):
            for xa,xb in zip(ba,bb):
                torch.testing.assert_close(xa,xb)
        seen = set()
        for ma,mb in zip(modules,others):
            self.assertFalse(seen & set(map(id,ma.parameters())))
            seen.update(map(id,ma.parameters()))
            positive = 0
            for p,q in zip(ma.parameters(),mb.parameters()):
                self.assertEqual(p.grad is None,q.grad is None)
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())
                    torch.testing.assert_close(p.grad,q.grad,rtol=5e-4,atol=8e-6)
                    positive += int(p.grad.abs().sum()>0)
            self.assertGreater(positive,0)
        for m in modules:
            m.eval()
        with torch.no_grad():
            a = self.forward(modules,points,mask)
            self.compute = dict(self.compute,geometry_message_chunk=2,
                                attention_query_chunk=2,knn_query_chunk=3)
            b = self.forward(modules,points,mask)
        for ba,bb in zip(a,b):
            torch.testing.assert_close(ba.features,bb.features,rtol=3e-5,atol=8e-6)
            torch.testing.assert_close(ba.xyz,bb.xyz,rtol=3e-5,atol=8e-6)
            self.assertTrue(torch.equal(ba.mask,bb.mask))

    def _bf16(self,device):
        modules = self.modules(device)
        xyz,mask = self.inputs(device)
        with torch.autocast(device_type=device,dtype=torch.bfloat16):
            bank = self.forward(modules,xyz,mask,checkpoint_encoder=True,checkpoint_structure=True)
        self.assertEqual(bank.observation.xyz.dtype,torch.float32)
        self.assertEqual(bank.structure.xyz.dtype,torch.float32)
        self.assertTrue(torch.isfinite(bank.structure.features).all())
        self.assertTrue(torch.isfinite(bank.structure.xyz).all())
        self.assertTrue((bank.observation.features[~bank.observation.mask]==0).all())
        (weighted_loss(bank.structure)+bank.structure.xyz.square().mean()).backward()
        for m in modules:
            grads = [p.grad for p in m.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertTrue(any(g.abs().sum()>0 for g in grads))

    def test_cpu_bf16(self):
        self._bf16("cpu")

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "target CUDA BF16 device unavailable")
    def test_cuda_bf16(self):
        self._bf16("cuda")


if __name__ == "__main__":
    unittest.main()
