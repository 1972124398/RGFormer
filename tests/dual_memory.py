"""Actual dual-memory math, source identity and differentiable layer integration."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from rgformer.compression import prepare_cross_level_members
from rgformer.config import load_training_config, resolve_model_config
from rgformer.compression import select_token_centers
from rgformer.encoder import Encoder, Stem, TokenSet
from rgformer.memory import (MemoryBank, ObservationMemory, _InverseDistanceWeights, prepare_interpolation,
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
        # Prepare each non-fine stage independently (no geometry reuse).
        return tuple(None if i == module.fine_source_stage else
                     module._prepare_cross_level_plan(stage, fine, compute)
                     for i, stage in enumerate(levels))

    def test_shared_cross_level_plans_real_encoder_and_checkpoint(self):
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
                    m = resolve_model_config(m)
                    stem = Stem(m).to(device).train()
                    encoder = Encoder(m).to(device).train()
                    memory = ObservationMemory(m).to(device).train()
                    ref_stem, ref_encoder, ref_memory = (
                        deepcopy(stem), deepcopy(encoder), deepcopy(memory))
                    points = torch.randn(7, 3, device="cpu", dtype=torch.float32)
                    points[1] = points[0]
                    kw = dict(compute=cfg["compute"], use_checkpoint=replay)

                    def run(a, b, c):
                        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                            stem_tokens, geometry = a(points,
                                downstream_max_k=b.stem_max_neighbors,
                                compute=kw["compute"], use_checkpoint=replay)
                            levels = b(stem_tokens, geometry, compute=kw["compute"], use_checkpoint=replay)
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
                    with patch("rgformer.memory.prepare_cross_level_members",
                               wraps=prepare_cross_level_members) as queried:
                        out, levels = run(stem, encoder, memory)
                        self.assertEqual(queried.call_count, 1)
                    rng_cpu = torch.get_rng_state().clone()
                    rng_device = (torch.cuda.get_rng_state(device).clone()
                                  if device == "cuda" else None)
                    torch.manual_seed(16302)
                    with patch.object(ref_memory, "_prepare_cross_level_plans",
                            side_effect=lambda lv, fine, compute:
                                self._independent_plans(ref_memory, lv, fine, compute)), \
                         patch("rgformer.memory.prepare_cross_level_members",
                               wraps=prepare_cross_level_members) as queried:
                        expected, ref_levels = run(ref_stem, ref_encoder, ref_memory)
                        self.assertEqual(queried.call_count, 2)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng_cpu))
                    if rng_device is not None:
                        self.assertTrue(torch.equal(torch.cuda.get_rng_state(device), rng_device))
                    for actual, reference in zip(out, expected):
                        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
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
                                        rtol=3e-5,
                                        atol=2e-7)

    def test_inverse_distance_finite_extreme_adjoint(self):
        # The centered cotangent difference can exceed FP32 even though
        # both inputs and the final distance derivative are representable.
        d = torch.tensor([[1e20, 1e20], [1e-20, 1e-20],
                          [0., 0.], [1., 1.]], requires_grad=True)
        mask = torch.tensor([[1, 1], [1, 1], [1, 1], [0, 0]], dtype=torch.bool)
        w = _InverseDistanceWeights.apply(d, mask)
        g = torch.tensor([[2e38, -2e38], [1e-40, -1e-40],
                          [2e38, -2e38], [float("nan"), float("nan")]])
        actual, = torch.autograd.grad(w, d, g)
        expected = torch.zeros_like(d)
        expected[:2] = (w[:2].double() * (
            (w[:2].double() * g[:2].double()).sum(-1, keepdim=True)
            - g[:2].double()) / d[:2].double()).float()
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=0)
        self.assertTrue(torch.isfinite(actual).all())

    def test_shared_source_plan_independent_centroids_and_vjp(self):
        cfg = configuration()
        m = cfg["model"]
        stage = deepcopy(m["encoder"]["stages"][0])
        stage.update(tokens=5, channels=3)
        m["encoder"]["stages"] = [stage]
        m["memory"].update(dim=3, fine_source_stage=0, coarse_source_stage=0,
                           fine_tokens=2, coarse_tokens=2, output_norm=False,
                           fusion_hidden_dims=[], dropout=0.)
        torch.manual_seed(18501)
        model = ObservationMemory(m).train()
        reference = deepcopy(model)
        f = torch.randn(1, 5, 3)
        xyz = torch.tensor([[[0.,0.,0.],[1.,0.,0.],[2.,1.,0.],
                             [4.,0.,0.],[5.,1.,1.]]])
        mask = torch.ones(1, 5, dtype=torch.bool)
        for replay in (False, True):
            outcomes = []
            for shared, module in ((True, model), (False, reference)):
                module.zero_grad(set_to_none=True)
                features = f.clone().requires_grad_()
                positions = xyz.clone().requires_grad_()
                source = tokens(features, positions, mask)
                reduce = module._reduce_source

                def independent(*args, **kwargs):
                    kwargs.pop("plan", None)
                    return reduce(*args, **kwargs)

                if shared:
                    bank = module((source,), compute=cfg["compute"],
                                  use_checkpoint=replay)
                else:
                    with patch.object(module, "_reduce_source", side_effect=independent):
                        bank = module((source,), compute=cfg["compute"],
                                      use_checkpoint=replay)
                (weighted_loss(bank) + bank.xyz.square().mean()).backward()
                self.assertFalse(torch.equal(bank.xyz[:, :2], bank.xyz[:, 2:]))
                self.assertTrue(torch.isfinite(positions.grad).all())
                self.assertTrue((features.grad.abs().sum(-1) > 0).all())
                outcomes.append((bank, features.grad, positions.grad,
                                 [p.grad for p in module.parameters()]))
            for a, b in zip(outcomes[0][:3], outcomes[1][:3]):
                if isinstance(a, MemoryBank):
                    for av, bv in zip(a, b):
                        torch.testing.assert_close(av, bv)
                else:
                    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
            for a, b in zip(outcomes[0][3], outcomes[1][3]):
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)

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
                            [[0., 0., 0.], [1e-6, 0., 0.],
                             [3e-6, 0., 0.], [7e-6, 0., 0.]], device=device)
                        middle = [1.3e-6, 0., 0.]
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
                            self.assertTrue(torch.equal(plan.indices[:2], expected_i))
                            torch.testing.assert_close(plan.weights[:2], expected_w,
                                                       atol=0., rtol=2e-6)
                            self.assertEqual(plan.valid.tolist(),
                                             [[True, True, False], [False, False, False]])
                            self.assertTrue(torch.equal(plan.rows, plan.valid.nonzero()))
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

    def test_ordered_tied_neighbors_route_selected_feature_gradients(self):
        # Coincident real records retain independent feature gradients.
        # Exact distance ties use the same source-order prefix as GC.
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            source = torch.tensor([[[0.,0.,0.],[0.,0.,0.],[0.,0.,0.],
                                    [1.,0.,0.],[float("nan"),0.,0.]]], device=device)
            sm = torch.tensor([[1,1,1,1,0]], dtype=torch.bool, device=device)
            q = torch.tensor([[[0.,0.,0.],[.25,0.,0.],[float("nan"),0.,0.]]],
                             device=device)
            qm = torch.tensor([[1,1,0]], dtype=torch.bool, device=device)
            for mode in ("direct", "mm", "auto"):
                for chunk in (1, 8):
                    plan = prepare_interpolation(q, qm, source, sm, neighbors=2,
                                                 query_chunk=chunk, distance_mode=mode)
                    self.assertTrue(torch.equal(plan.valid, qm))
                    self.assertEqual(plan.indices[:2].tolist(), [[0,1],[0,1]])
                    torch.testing.assert_close(plan.weights[:2],
                                               torch.full((2,2), .5, device=device))
                    self.assertTrue(torch.equal(plan.rows, qm.nonzero()))
                    self.assertEqual(plan.weights.shape[0], int(qm.sum()))
                    x = torch.tensor([[[2.],[7.],[19.],[100.],[float("nan")]]],
                                     device=device, requires_grad=True)
                    y = interpolate_features(x, sm, plan, message_chunk=chunk)
                    selected = x.detach()[0, plan.indices[:2], 0]
                    torch.testing.assert_close(y[0, :2, 0], selected.mean(-1))
                    self.assertEqual(y[~qm].count_nonzero().item(), 0)
                    y.sum().backward()
                    expected = torch.zeros_like(x)
                    expected[0, :, 0].scatter_add_(
                        0, plan.indices[:2].flatten(),
                        plan.weights[:2].flatten())
                    torch.testing.assert_close(x.grad, expected)

    def test_interpolation_zero_padding_inverse_and_gradient(self):
        nan = float("nan")
        xyz = torch.tensor([[[0.,0,0],[0,0,0],[2,0,0],[5,0,0],[nan,nan,nan]],
                            [[1,0,0],[3,0,0],[nan,nan,nan],[nan,nan,nan],[nan,nan,nan]],
                            [[nan,nan,nan]]*5])
        sm = torch.tensor([[1,1,1,1,0],[1,1,0,0,0],[0,0,0,0,0]], dtype=torch.bool)
        q = torch.tensor([[[0.,0,0],[1,0,0],[nan,nan,nan]],
                          [[2,0,0],[nan,nan,nan],[1,0,0]],
                          [[1,0,0],[2,0,0],[nan,nan,nan]]])
        qm = torch.tensor([[1,1,0],[1,0,1],[1,1,0]], dtype=torch.bool)
        f = torch.tensor([[[2.],[6.],[10.],[50.],[nan]],
                          [[1.],[9.],[nan],[nan],[nan]],
                          [[nan]]*5], requires_grad=True)
        args = dict(neighbors=3, query_chunk=1, distance_mode="direct")
        from rgformer.neighborhood import _query_knn_chunk
        with patch("rgformer.memory._query_knn_chunk", wraps=_query_knn_chunk) as queries:
            plan = prepare_interpolation(q, qm, xyz, sm, **args)
        self.assertEqual(plan.rows.tolist(), [[0,0],[0,1],[1,0],[1,2]])
        self.assertEqual(tuple(plan.indices.shape), (4,3))
        self.assertEqual(tuple(plan.weights.shape), (4,3))
        self.assertEqual(sum(call.args[0].shape[1] for call in queries.call_args_list), 4)
        self.assertTrue(all(call.args[0].shape[0] == 1 for call in queries.call_args_list))
        out = interpolate_features(f, sm, plan, message_chunk=1)
        expected = torch.tensor([[[4.],[6.],[0.]],[[5.],[0.],[1.]],[[0.],[0.],[0.]]])
        torch.testing.assert_close(out, expected)
        self.assertEqual(plan.valid.tolist(), [[True,True,False],[True,False,True],[False]*3])
        self.assertEqual(plan.weights.dtype, torch.float32)
        torch.testing.assert_close(plan.weights.sum(-1), torch.ones_like(plan.weights[:, 0]))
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
        # All source keys are selected. Ordinary near-coincident keys
        # must retain positive distance until a genuine zero key is present.
        source = torch.tensor([[[1e-6, 0., 0.], [2e-6, 0., 0.]]])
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

        # Previously the unscaled reciprocal's VJP overflowed at subnormal
        # positive distances, even for a singleton or a constant feature.
        # Use the actual stored FP32 positions in an independent FP64 formula.
        # Backends with FTZ are covered by target-device verification separately.
        for distances, values in (([1e-39], [1.]),
                                  ([1e-39, 2e-39], [1., 1.]),
                                  ([1.23e-39, 2.46e-39, 3.69e-39], [.375]*3),
                                  ([1e-39, 2e-39], [0., .001])):
            with self.subTest(distances=distances, values=values):
                p = torch.tensor([[[d, 0., 0.] for d in distances]], requires_grad=True)
                a = torch.zeros(1, 1, 3, requires_grad=True)
                v = torch.tensor(values).view(1, -1, 1).requires_grad_()
                pm = torch.ones(p.shape[:2], dtype=torch.bool)
                plan = prepare_interpolation(a, qm, p, pm, neighbors=3,
                                             query_chunk=1, distance_mode="direct")
                got = interpolate_features(v, pm, plan, message_chunk=1)
                distance = (p.double() - a.double()).norm(dim=-1)
                inverse = distance.reciprocal()
                expected = (inverse[..., None] * v.double()).sum(1) / inverse.sum(1, keepdim=True)
                torch.testing.assert_close(got[:, 0], expected.float(), atol=0., rtol=2e-6)
                actual_grad = torch.autograd.grad(got.sum(), (p, a, v))
                ref_grad = torch.autograd.grad(expected.sum(), (p, a, v))
                for j, (g, r) in enumerate(zip(actual_grad, ref_grad)):
                    self.assertTrue(torch.isfinite(g).all())
                    if j < 2 and len(set(values)) == 1:
                        self.assertEqual(g.count_nonzero().item(), 0)
                    else:
                        torch.testing.assert_close(g, r, atol=0., rtol=3e-6)

    def test_multilevel_fusion_full_members_and_empty_context_checkpoint(self):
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
                    unit = .375
                    levels = []
                    for i in range(4):
                        mask = (fine_mask if i == 0 else other_mask if i < 3
                                else torch.zeros_like(other_mask))
                        f = torch.full((2, 4, 2), float("nan"))
                        f[mask] = torch.tensor([unit, -unit])
                        f.requires_grad_()
                        levels.append(tokens(f, xyz, mask))
                    kw = dict(compute=cfg["compute"])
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
                    torch.testing.assert_close(result.features, expected, rtol=2e-6, atol=2e-7)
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

    def test_source_member_centroids_and_empty_source(self):
        cfg = configuration()
        m = cfg["model"]
        m["memory"].update(fine_tokens=3, coarse_tokens=2)
        module = ObservationMemory(m).eval()
        # Zero scores make the full-member weighted centroid an ordinary
        # group mean, independent of the learned feature values.
        with torch.no_grad():
            for aggregation in (module.fine_aggregation, module.coarse_aggregation):
                if aggregation is not None:
                    for p in aggregation.score.parameters():
                        p.zero_()
        levels = []
        for s in m["encoder"]["stages"]:
            xyz = torch.randn(2,s["tokens"],3)
            mask = torch.arange(s["tokens"])[None] < torch.tensor([[s["tokens"]],[0]])
            levels.append(tokens(torch.randn(2,s["tokens"],s["channels"]), xyz, mask))
        out = module(levels, compute=cfg["compute"])
        for start, level, capacity, tag in ((0,levels[0],3,"memory/fine"),
                                             (3,levels[-1],2,"memory/coarse")):
            indices, valid_mask = select_token_centers(level.xyz, level.mask, capacity)
            expected = level.xyz.new_zeros((len(level.mask), capacity, 3))
            for b in range(len(level.mask)):
                valid = level.mask[b].nonzero(as_tuple=True)[0]
                centers = indices[b, valid_mask[b]]
                if not len(centers):
                    continue
                owners = torch.cdist(level.xyz[b, valid].double(),
                                     level.xyz[b, centers].double()).argmin(-1)
                for j, center in enumerate(centers):
                    owners[valid == center] = j
                for j in range(len(centers)):
                    expected[b, j] = level.xyz[b, valid[owners == j]].mean(0)
            torch.testing.assert_close(out.xyz[:,start:start+capacity], expected)
            torch.testing.assert_close(out.mask[:,start:start+capacity], valid_mask)
        self.assertTrue((out.features[1] == 0).all())


    def test_native_observation_output_norm_checkpoint_and_padding(self):
        """Real fine/coarse fusion keeps valid gradients and excludes padding."""
        from contextlib import nullcontext

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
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
                    self.assertIs(type(module.output_norm), torch.nn.LayerNorm)
                    with torch.no_grad():
                        for projection in (*module.stage_projections, module.coarse_projection):
                            projection.weight.copy_(torch.eye(4, device=device))
                            projection.bias.zero_()
                        module.output_norm.weight.copy_(torch.tensor([.8, 1.2, .9, 1.1], device=device))
                        module.output_norm.bias.copy_(torch.tensor([.1, -.2, .3, -.4], device=device))
                        module.type_embedding.zero_()
                    source = torch.tensor([[[1., -2., 3., 0.], [.25, .25, .25, .25],
                                            [float("nan")]*4]], device=device)
                    xyz = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 0., 0.]]], device=device)
                    mask = torch.tensor([[True, True, False]], device=device)
                    params = (module.output_norm.weight, module.output_norm.bias,
                              module.stage_projections[0].weight,
                              module.coarse_projection.weight)
                    results = []
                    for replay in (False, True):
                        feat = source.clone().requires_grad_()
                        context = torch.autocast(device, dtype=torch.bfloat16) if amp else nullcontext()
                        captured = []
                        hook = module.output_norm.register_forward_pre_hook(
                            lambda _, inputs: captured.append(inputs[0].detach()))
                        try:
                            with context:
                                out = module((tokens(feat, xyz, mask),), compute=cfg["compute"],
                                    use_checkpoint=replay)
                                self.assertEqual(int(out.mask.sum()), 4)
                                norm_input = captured[0]
                                self.assertTrue((norm_input[~out.mask] == 0).all())
                                expected = torch.nn.functional.layer_norm(
                                    norm_input[out.mask], (4,), *params[:2],
                                    module.output_norm.eps)
                        finally:
                            hook.remove()
                        self.assertTrue(torch.isfinite(out.features).all())
                        self.assertTrue((out.features[~out.mask] == 0).all())
                        torch.testing.assert_close(out.features[out.mask], expected)
                        # Deliberately nonzero upstream even on padded output:
                        # padding must contribute to neither norm nor source VJP.
                        g = torch.linspace(-.9, 1.1, out.features.numel(), device=device).reshape_as(out.features)
                        grads = torch.autograd.grad(out.features, (feat, *params), g.to(out.features.dtype))
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        self.assertTrue((grads[0][~mask] == 0).all())
                        torch.testing.assert_close(grads[2], g[out.mask].sum(dim=0).to(grads[2].dtype))
                        for grad in grads:
                            self.assertTrue((grad != 0).any())
                        results.append((out.features.detach(), *grads))
                    for direct, replayed in zip(*results):
                        torch.testing.assert_close(direct, replayed)



    def test_cross_level_full_source_nonuniform_scores_and_coordinate_vjp(self):
        """Complete members and empty context have distinct live coordinate VJPs."""
        from torch.nn import functional as F

        cfg = configuration()
        m = cfg["model"]
        m["encoder"]["stages"] = [
            dict(m["encoder"]["stages"][0], channels=2, tokens=5),
            dict(m["encoder"]["stages"][1], channels=2, tokens=6)]
        m["gc"]["weight_hidden_dims"] = []
        m["memory"].update(dim=2, fine_tokens=2, coarse_tokens=2,
                           fine_source_stage=0, coarse_source_stage=0,
                           output_norm=False, interpolation_neighbors=1,
                           fusion_hidden_dims=[], dropout=0.)
        module = ObservationMemory(m).train()
        ag = module.stage_aggregations[1]
        with torch.no_grad():
            for projection in module.stage_projections:
                projection.weight.copy_(torch.eye(2))
                projection.bias.zero_()
            for p in module.fine_aggregation.score.parameters():
                p.zero_()
            for p in module.fusion.parameters():
                p.zero_()
            module.type_embedding.zero_()
            ag.score.last.weight.copy_(torch.tensor([[.35, -.2, .65, .1, 0., -.45]]))
            ag.score.last.bias.fill_(.15)
        nan = float("nan")
        xyz0 = torch.tensor([[[-.9,0,0],[nan]*3,[-.7,0,0],[.7,0,0],[.9,0,0]],
                             [[nan]*3]*5])
        xyz1 = torch.tensor([[[-.99,.02,0],[-.9,.01,0],[nan]*3,
                              [-.8,.03,0],[-.7,.01,0],[-.6,.01,0]],
                             [[0.,0.,0.]]+[[nan]*3]*5])
        masks = (torch.isfinite(xyz0).all(-1), torch.isfinite(xyz1).all(-1))
        values = [((torch.arange(v.shape[0]*v.shape[1]*2).reshape(*v.shape[:2],2)
                    % 7 - 3).float() / 4).masked_fill(~mask[...,None], nan)
                  for v, mask in zip((xyz0, xyz1), masks)]
        seed = 712
        indices, valid_mask = select_token_centers(xyz0, masks[0], 2)
        self.assertEqual(indices[0].tolist(), [2, 4])
        upstream = torch.tensor([[[.7,-.3],[.2,.5]],[[1.,1.],[1.,1.]]])

        for mode, k in ((mode, k) for mode in ("direct", "mm", "auto") for k in (1, 3)):
            module.neighbors = k
            for bf16, replay, chunk in ((False, False, 1), (False, True, 8),
                                        (True, True, 2)):
                with self.subTest(mode=mode, k=k, bf16=bf16, replay=replay):
                    compute = dict(cfg["compute"], knn_distance_mode=mode,
                                   knn_query_chunk=chunk, geometry_message_chunk=chunk)
                    f0, f1 = [x.clone().requires_grad_() for x in values]
                    p0, p1 = [v.clone().requires_grad_() for v in (xyz0, xyz1)]
                    levels = (tokens(f0,p0,masks[0]), tokens(f1,p1,masks[1]))
                    with patch("rgformer.memory.prepare_cross_level_members",
                               wraps=prepare_cross_level_members) as plans, \
                         patch("rgformer.memory.prepare_interpolation",
                               wraps=prepare_interpolation) as context, \
                         torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        out = module(levels, compute=compute, use_checkpoint=replay)
                    # Independent dense FP64 reference: explicit real source
                    # groups, not any production layout or interpolation helper.
                    c0 = p0[0,[0,2]].double().mean(0)
                    c1 = p0[0,[3,4]].double().mean(0)
                    targets = torch.stack((c0,c1))
                    members = f1[0,masks[1][0]].double()
                    points = p1[0,masks[1][0]].double()
                    distances = (points[:,None] - targets[None]).norm(dim=-1)
                    self.assertTrue((distances.argmin(-1) == 0).all())
                    delta = points - c0
                    normalized = F.layer_norm(members, (2,), ag.norm.weight.double(),
                                              ag.norm.bias.double(), ag.norm.eps)
                    score = F.linear(torch.cat((normalized,delta,delta.norm(dim=-1,keepdim=True)), -1),
                                     ag.score.last.weight.double(), ag.score.last.bias.double())
                    raw = score.tanh().exp()
                    self.assertGreater(raw.max().item()-raw.min().item(), .01)
                    pool = (members * (raw / raw.sum())).sum(0)
                    nearest = distances[:,1].argsort(stable=True)[:k]
                    inv = distances[nearest,1].reciprocal()
                    context_value = (members[nearest] * (inv / inv.sum())[:,None]).sum(0)
                    expected = torch.stack(((f0[0,[0,2]].double().mean(0)+pool)*.5,
                                            (f0[0,[3,4]].double().mean(0)+context_value)*.5))
                    torch.testing.assert_close(out.xyz[0,:2], targets.float(),
                                               rtol=1e-6, atol=1e-7)
                    torch.testing.assert_close(out.features[0,:2], expected.float(),
                                               rtol=2e-5, atol=3e-6)
                    self.assertFalse(out.mask[1].any())
                    params = (f0,f1,p0,p1,*ag.parameters())
                    got = torch.autograd.grad((out.features[:,:2]*upstream).sum(), params)
                    want = torch.autograd.grad((expected*upstream[0].double()).sum(), params)
                    self.assertEqual(plans.call_count, 1)
                    self.assertEqual(context.call_count, 1)
                    # The empty slot is a context reader only, not a new owner.
                    layout = prepare_cross_level_members(
                        p1,masks[1],out.xyz[:,:2],out.mask[:,:2],
                        query_chunk=chunk,distance_mode=mode)
                    self.assertEqual(layout.counts.tolist(), [[5,0],[0,0]])
                    self.assertTrue((got[1][0,masks[1][0]].norm(dim=-1)>0).all())
                    self.assertGreater(got[2].abs().sum().item(), 0.)
                    self.assertGreater(got[3].abs().sum().item(), 0.)
                    for g,w in zip(got,want):
                        self.assertTrue(torch.isfinite(g).all())
                        torch.testing.assert_close(g,w,rtol=.025 if bf16 else 2e-4,
                                                   atol=.0015 if bf16 else 3e-6)
                    for g,mask in zip(got[:4],(*masks,*masks)):
                        self.assertEqual(g[~mask].count_nonzero().item(),0)
                    self.assertEqual(got[1][1].count_nonzero().item(),0)
                    self.assertEqual(got[3][1].count_nonzero().item(),0)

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
                kw = dict(compute=cfg["compute"])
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
        self.model = resolve_model_config(self.model)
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

    def test_zero_layer_and_geometry_free_structure_reference_gradients(self):
        # Zero layers still build learned initial references. A layer with
        # no registered CGC must not prepare even a radius/descriptor bank:
        # CA and zero-depth EMA can nonetheless remain active. All valid
        # observation keys (including the last one) must remain readable.
        for depth, local in ((0, False), (1, False), (2, True)):
            for replay in (False, True):
                with self.subTest(depth=depth, local=local, replay=replay):
                    cfg = deepcopy(self.model)
                    st = cfg["structure_encoder"]
                    st.update(layers=depth, tokens=3, geometry_conv_layers=0,
                              attention_pre_conv_layers=0, attention_post_conv_layers=0,
                              output_norm=False)
                    st["channel_attention"]["enabled"] = local
                    st["geometry_ema"]["enabled"] = local
                    st["geometry_ema"]["geometry_conv_layers"] = 0
                    st["attention"]["spatial_bias"] = True
                    module = StructureEncoder(cfg).eval()
                    obs = self.observation()
                    mask = torch.tensor([[1, 0, 1, 0, 1], [0, 0, 0, 0, 0]],
                                        dtype=torch.bool)
                    f = obs.features.detach().masked_fill(
                        ~mask[..., None], float("nan")).requires_grad_()
                    xyz = obs.xyz.detach().clone()
                    xyz[0, 4] = torch.tensor([.2, -.1, .3])
                    xyz = xyz.masked_fill(~mask[..., None], float("nan")).requires_grad_()
                    bank = MemoryBank(f, xyz, mask)
                    # Independent valid-row pool, including a truly empty row.
                    pooled = torch.stack((f[0, mask[0]].mean(0), torch.zeros_like(f[0, 0])))
                    expected_z = module.queries[None] + module.global_projection(pooled)[:, None]
                    expected_u = module.learned_references[None] + module.reference_init(expected_z)
                    current = []
                    handles = [layer.cross_attention.register_forward_pre_hook(
                        lambda _, args: current.append(args[1])) for layer in module.layers]
                    try:
                        with patch.object(ContinuousGeometry, "_scale_terms",
                                          side_effect=AssertionError("unused CGC geometry")):
                            out = module(bank, compute=self.compute, use_checkpoint=replay)
                            self.assertEqual(len(current), depth)
                            if depth == 0:
                                torch.testing.assert_close(out.features, expected_z)
                                torch.testing.assert_close(out.xyz, expected_u)
                            else:
                                torch.testing.assert_close(current[0], expected_u)
                                if depth > 1:
                                    self.assertFalse(torch.equal(current[0], current[1]))
                                # Empty sample contributes no cross norm, gate
                                # or projection gradients, even with nonzero
                                # learned biases and NaN observation padding.
                                cross_params = tuple(
                                    p for layer in module.layers
                                    for name, p in layer.named_parameters()
                                    if name.startswith("cross_"))
                                empty_objective = out.features[1].square().sum()
                                empty_grads = torch.autograd.grad(
                                    empty_objective, cross_params, retain_graph=True,
                                    allow_unused=True)
                                for g in empty_grads:
                                    if g is not None:
                                        self.assertEqual(g.count_nonzero().item(), 0)
                            objective = weighted_loss(out)
                            if depth == 0:
                                objective = objective + out.xyz.square().mean()
                            # For nonzero depth, features alone must send
                            # gradients through live spatial U and real keys.
                            objective.backward()
                    finally:
                        for handle in handles:
                            handle.remove()
                    self.assertTrue(out.mask.all())
                    self.assertEqual(out.xyz.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(out.features).all())
                    self.assertTrue(torch.isfinite(out.xyz).all())
                    self.assertTrue(torch.isfinite(f.grad).all())
                    self.assertEqual(f.grad[~mask].count_nonzero().item(), 0)
                    self.assertGreater(f.grad[0, -1].abs().sum().item(), 0.)
                    self.assertGreater(module.learned_references.grad.abs().sum().item(), 0.)
                    if depth:
                        self.assertTrue(torch.isfinite(xyz.grad).all())
                        self.assertEqual(xyz.grad[~mask].count_nonzero().item(), 0)
                        self.assertGreater(xyz.grad[0, -1].abs().sum().item(), 0.)
                    else:
                        self.assertIsNone(xyz.grad)
                    if depth > 1:
                        self.assertGreater(module.layers[0].reference_update.last.weight.grad
                                           .abs().sum().item(), 0.)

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

    def inputs(self, count=20):
        return torch.randn(count, 3, device="cpu", dtype=torch.float32)

    def forward(self,modules,points,**kwargs):
        return encode_memories(*modules,points,compute=self.compute,**kwargs)

    def test_checkpoint_rng_gradients_and_chunks(self):
        modules = self.modules("cpu")
        others = deepcopy(modules)
        points = self.inputs()
        torch.manual_seed(96)
        a = self.forward(modules,points)
        (weighted_loss(a.structure)+a.structure.xyz.square().mean()).backward()
        torch.manual_seed(96)
        b = self.forward(others,points,checkpoint_encoder=True,checkpoint_structure=True)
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
            a = self.forward(modules,points)
            self.compute = dict(self.compute,geometry_message_chunk=2,
                                attention_query_chunk=2,knn_query_chunk=3)
            b = self.forward(modules,points)
        for ba,bb in zip(a,b):
            torch.testing.assert_close(ba.features,bb.features,rtol=3e-5,atol=8e-6)
            torch.testing.assert_close(ba.xyz,bb.xyz,rtol=3e-5,atol=8e-6)
            self.assertTrue(torch.equal(ba.mask,bb.mask))

    def _bf16(self,device):
        modules = self.modules(device)
        xyz = self.inputs()
        with torch.autocast(device_type=device,dtype=torch.bfloat16):
            bank = self.forward(modules,xyz,checkpoint_encoder=True,checkpoint_structure=True)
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
