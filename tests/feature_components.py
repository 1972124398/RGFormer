"""Ordinary feature projection, FFN and residual semantics (EC-356)."""
from copy import deepcopy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from rgformer.components import DropPath, LayerScale, SwiGLU, feature_stack


class TestFeatureComponents(unittest.TestCase):
    def test_native_sample_precision_entry(self):
        from unittest.mock import patch
        from rgformer._precision import fp32, sample_autocast, set_matmul_precision
        from rgformer.device import execution_device

        cpu = execution_device("cpu")
        for mode in ("fp32", "bf16"):
            with sample_autocast(cpu, mode):
                self.assertEqual(torch.is_autocast_enabled("cpu"), mode == "bf16")
                with fp32(cpu):
                    self.assertFalse(torch.is_autocast_enabled("cpu"))
                self.assertEqual(torch.is_autocast_enabled("cpu"), mode == "bf16")
            self.assertFalse(torch.is_autocast_enabled("cpu"))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for mode in ("fp32", "bf16"):
                with self.assertRaisesRegex(RuntimeError, "outside CPU and CUDA autocast"):
                    sample_autocast(cpu, mode)
            self.assertTrue(torch.is_autocast_enabled("cpu"))
        with self.assertRaisesRegex(ValueError, "amp must"):
            sample_autocast(cpu, "fp16")
        with patch("torch.amp.autocast_mode.is_autocast_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CPU BF16 autocast is unavailable"):
                sample_autocast(cpu, "bf16")
        for value in ("cpu:0", "cpu:255", "cpu:256", 0):
            with self.subTest(device=value), self.assertRaises((ValueError, RuntimeError)):
                execution_device(value)
        with self.assertRaisesRegex(ValueError, "matmul_precision"):
            set_matmul_precision("invalid")

    def test_production_stem_complete_observation(self):
        from rgformer.config import DEFAULT_CONFIG
        from rgformer.encoder import Stem
        from rgformer.stem_geometry import SpatialObservation
        torch.manual_seed(922)
        cfg = deepcopy(DEFAULT_CONFIG)
        cfg["model"]["stem"].update(tokens=4, dim=8, input_projection_dim=5,
                                    conv_layers=1)
        stem = Stem(cfg["model"])
        xyz = torch.randn(27, 3, dtype=torch.float32)
        xyz[2] = xyz[0]
        xyz[9] = xyz[0]
        weight = torch.randn(1, 4, 8)
        outputs = []
        grads = []
        for chunk in (1, 7, 64):
            stem.zero_grad(set_to_none=True)
            compute = dict(cfg["compute"], stem_point_chunk=chunk)
            tokens, neighborhood = stem(xyz, compute=compute)
            self.assertIsNone(neighborhood)
            self.assertEqual(int(tokens.mask.sum()), 4)
            valid = tokens.mask[0]
            self.assertTrue(torch.equal(tokens.xyz[0, valid],
                                        xyz[tokens.input_indices[0, valid]]))
            (tokens.features * weight).sum().backward()
            outputs.append(tokens)
            grads.append([p.grad.detach().clone() for p in stem.parameters()])
        for tokens, gradient in zip(outputs[1:], grads[1:]):
            self.assertTrue(torch.equal(tokens.input_indices, outputs[0].input_indices))
            self.assertTrue(torch.equal(tokens.mask, outputs[0].mask))
            torch.testing.assert_close(tokens.features, outputs[0].features, atol=2e-6, rtol=2e-5)
            for got, expected in zip(gradient, grads[0]):
                torch.testing.assert_close(got, expected, atol=3e-6, rtol=3e-5)
                self.assertTrue(torch.isfinite(got).all())
        # A one-position observation still learns from all repeated records;
        # only the compressed bank may be padded.
        raw = torch.tensor([[0.2, -0.3, 0.4]]).repeat(9, 1)
        with torch.no_grad():
            tokens, _ = stem(raw, compute=dict(cfg["compute"], stem_point_chunk=2))
            obs = SpatialObservation(raw, 4, point_chunk=2)
            expected = stem.aggregation(obs, point_chunk=2)
            self.assertEqual(int(tokens.mask.sum()), 1)
            torch.testing.assert_close(tokens.features[0, :1], expected)
            self.assertTrue(torch.equal(tokens.xyz[0, :1], raw[:1]))
            self.assertEqual(torch.count_nonzero(tokens.features[0, 1:]).item(), 0)
            self.assertEqual(torch.count_nonzero(tokens.xyz[0, 1:]).item(), 0)
            self.assertEqual(torch.count_nonzero(tokens.input_indices[0, 1:]).item(), 0)

    def test_stem_token_alignment_precision_and_isolation(self):
        from rgformer.config import DEFAULT_CONFIG
        from rgformer.encoder import Stem
        from rgformer.stem_geometry import SpatialObservation

        torch.manual_seed(923)
        cfg = deepcopy(DEFAULT_CONFIG)
        cfg["model"]["stem"].update(tokens=4, dim=8, input_projection_dim=5,
                                    conv_layers=1, neighbors=[2, 3])
        stem = Stem(cfg["model"]).eval()
        compute = dict(cfg["compute"], stem_point_chunk=2,
                       geometry_message_chunk=2, knn_query_chunk=2)
        # The origin is a real coordinate, not a padding sentinel. The
        # other two positions remain distinct in FP32 but round together
        # in BF16. Nonuniform repeats exercise actual full-leaf features.
        raw = torch.tensor([[0., 0., 0.], [.5001, -.2501, .1251],
                            [.5002, -.2501, .1251], [.5001, -.2501, .1251],
                            [0., 0., 0.]], dtype=torch.float32)
        other = torch.tensor([[-.76543, .12345, -.45678]], dtype=torch.float32)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            a, geometry = stem(raw, compute=compute, downstream_max_k=3)
            b, _ = stem(other, compute=compute, downstream_max_k=3)
            again, _ = stem(raw, compute=compute, downstream_max_k=3)
            self.assertTrue(torch.is_autocast_enabled("cpu"))
        obs = SpatialObservation(raw, 4, point_chunk=2)
        expected = stem.aggregation(obs, point_chunk=2)
        anchors = obs.partition.anchor_indices
        self.assertEqual(len(anchors), 3)
        self.assertEqual(a.features.dtype, torch.float32)
        self.assertEqual(a.xyz.dtype, torch.float32)
        self.assertEqual(a.mask.dtype, torch.bool)
        self.assertEqual(a.source_indices.dtype, torch.long)
        self.assertEqual(a.input_indices.dtype, torch.long)
        self.assertEqual(a.features.shape, (1, 4, 8))
        self.assertEqual(a.xyz.shape, (1, 4, 3))
        self.assertTrue(torch.equal(a.mask, torch.tensor([[True, True, True, False]])))
        self.assertTrue(torch.equal(a.source_indices, torch.tensor([[0, 1, 2, 0]])))
        self.assertTrue(torch.equal(a.input_indices[0, :3], anchors))
        self.assertTrue(torch.equal(a.xyz[0, :3], raw[anchors]))
        self.assertTrue((a.xyz[0, :3] == 0).all(-1).any())
        torch.testing.assert_close(a.features[0, :3], expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(geometry.anchor_mask, a.mask))
        self.assertTrue(torch.equal(geometry.center_indices, a.source_indices))
        self.assertTrue(torch.equal(geometry.anchor_xyz, a.xyz))
        for field in (a.features, a.xyz, a.source_indices, a.input_indices):
            self.assertEqual(torch.count_nonzero(field[~a.mask]).item(), 0)
        self.assertEqual(int(b.mask.sum()), 1)
        self.assertTrue(torch.equal(b.xyz[0, :1], other))
        for x, y in zip(a, again):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        # The compressed padded adjoint cannot reach any point or fusion
        # parameter. The real origin remains valid even with zero feature.
        a.features[~a.mask].sum().backward()
        for p in stem.parameters():
            self.assertIsNotNone(p.grad)
            self.assertEqual(p.grad.count_nonzero().item(), 0)
        with torch.no_grad():
            stem.aggregation.fusion.weight.zero_()
            stem.aggregation.fusion.bias.zero_()
            zero, _ = stem(torch.zeros(7, 3), compute=compute)
        self.assertEqual(int(zero.mask.sum()), 1)
        self.assertEqual(zero.features.count_nonzero().item(), 0)
        self.assertEqual(zero.xyz.count_nonzero().item(), 0)

        # True same-set refinement shares exactly this geometry and mask.
        # Exercise the actual GC path under BF16 with a live point VJP.
        cfg["model"]["stem"]["conv_layers"] = 2
        refined = Stem(cfg["model"]).eval()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out, same = refined(raw, compute=compute, use_checkpoint=True)
        self.assertEqual(out.xyz.dtype, torch.float32)
        self.assertTrue(torch.equal(out.xyz, a.xyz))
        self.assertTrue(torch.equal(out.mask, a.mask))
        self.assertTrue(torch.equal(out.input_indices, a.input_indices))
        self.assertTrue(torch.equal(out.source_indices, a.source_indices))
        self.assertTrue(torch.equal(same.anchor_mask, out.mask))
        self.assertTrue(torch.isfinite(out.features).all())
        self.assertEqual(out.features[~out.mask].count_nonzero().item(), 0)
        out.features[out.mask].square().sum().backward()
        for p in refined.aggregation.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0.)

        # A wrong mean/peak split can still have the right total affine
        # input width; it must not be accepted as aligned C-wide moments.
        with self.assertRaisesRegex(ValueError, "valid leaves, channels"):
            stem.aggregation.fuse(obs, torch.zeros(3, 7), torch.zeros(3, 9))

    def test_complete_stem_local_aggregation(self):
        from rgformer.stem_geometry import SpatialObservation
        from rgformer.stem_features import LocalPointAggregation, reduce_point_features

        xyz = torch.tensor([[-3., 0., 0.], [-3., 0., 0.], [-2., 0., 0.],
                            [-1., .5, 0.], [0., 0., 0.], [0., 0., 0.],
                            [1., 1., .2], [2., 0., 0.], [3., 0., 0.],
                            [3., 0., 0.], [3., 0., 0.]])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(361)
            model = LocalPointAggregation(3, 4)
        point = model.point_mlp
        params = (point.first.weight, point.first.bias,
                  point.last.weight, point.last.bias)
        with torch.no_grad():
            # Absolute X and normalized Y; the constant negative channel
            # exercises signed maxima and exact ties across every block.
            point.first.weight.zero_()
            point.first.weight[0, 0] = 1
            point.first.weight[1, 4] = 1
            point.first.bias.zero_()
            point.last.weight.copy_(torch.tensor([[1., 0., 0.], [-1., 0., 0.],
                                                 [0., 1., 0.], [0., 0., 0.]]))
            point.last.bias.copy_(torch.tensor([-4., -4., -4., -7.]))
        for raw, capacity in ((xyz, 3), (xyz, 1), (xyz[:1], 16),
                              (xyz[:1].repeat(19, 1), 8)):
            obs = SpatialObservation(raw, capacity, point_chunk=3)
            full = next(obs.iter_geometry_blocks(len(raw)))
            with torch.no_grad():
                h = F.linear(F.gelu(F.linear(full.q, *params[:2])), *params[2:])
                offsets = obs.partition.offsets.tolist()
                means, peaks, winners = [], [], []
                for start, stop in zip(offsets, offsets[1:]):
                    means.append(h[start:stop].mean(0))
                    peak, winner = h[start:stop].max(0)
                    peaks.append(peak)
                    winners.append(winner + start)
                mu, maximum, first = map(torch.stack, (means, peaks, winners))
                tokens = F.linear(torch.cat((mu, maximum, obs.context), -1),
                                  model.fusion.weight, model.fusion.bias)
            for chunk in (1, 3, 5, 32):
                with self.subTest(rows=len(raw), capacity=capacity, chunk=chunk):
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        r = reduce_point_features(obs, *params, point_chunk=chunk)
                        with torch.no_grad():
                            actual = model(obs, point_chunk=chunk)
                        self.assertTrue(torch.is_autocast_enabled("cpu"))
                    self.assertFalse(r.mean.requires_grad)
                    self.assertEqual(actual.dtype, torch.float32)
                    torch.testing.assert_close(r.mean, mu, rtol=2e-6, atol=2e-6)
                    torch.testing.assert_close(r.peak, maximum, rtol=2e-6, atol=2e-6)
                    torch.testing.assert_close(r.winner, first, rtol=0, atol=0)
                    torch.testing.assert_close(actual, tokens, rtol=2e-6, atol=2e-6)

        # Uniform duplication preserves the real-valued token math;
        # nonuniform duplicate rows change the full-record mean.
        obs = SpatialObservation(xyz, 1)
        repeated = SpatialObservation(xyz.repeat_interleave(3, 0), 1)
        denser = SpatialObservation(torch.cat((xyz, xyz[-1:].repeat(9, 1))), 1)
        with torch.no_grad():
            torch.testing.assert_close(model(obs, point_chunk=3),
                                       model(repeated, point_chunk=5), rtol=2e-6, atol=2e-6)
        original = reduce_point_features(obs, *params, point_chunk=3)
        shifted = reduce_point_features(denser, *params, point_chunk=3)
        self.assertGreater(shifted.mean[0, 0].item(), original.mean[0, 0].item())

        # Fusion's ordinary autograd must return true upstream adjoints
        # for the reduction VJP, not detached or split projections.
        mu = original.mean.detach().requires_grad_()
        peak = original.peak.detach().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = model.fuse(obs, mu, peak)
        v = torch.tensor([[.2, -.4, .6, -.8]])
        grads = torch.autograd.grad(y, (mu, peak, model.fusion.weight,
                                        model.fusion.bias), v)
        upstream = v @ model.fusion.weight.detach()
        torch.testing.assert_close(grads[0], upstream[:, :4])
        torch.testing.assert_close(grads[1], upstream[:, 4:8])
        torch.testing.assert_close(grads[2],
                                   v.T @ torch.cat((mu, peak, obs.context), -1))
        torch.testing.assert_close(grads[3], v[0])
        self.assertTrue(model(obs).requires_grad)
        point.requires_grad_(False)
        self.assertTrue(model(obs, point_chunk=3).requires_grad)

        # A finite mean must not overflow solely because of an
        # unnormalized raw sum. Nonfinite results must fail explicitly.
        coincident = SpatialObservation(torch.zeros(4, 3), 1)
        with torch.no_grad():
            point.last.weight.zero_()
            point.last.bias.fill_(3e38)
            r = reduce_point_features(coincident, *params, point_chunk=3)
            torch.testing.assert_close(r.mean, r.peak, rtol=1e-6, atol=0)
            self.assertTrue(torch.equal(r.winner, torch.zeros_like(r.winner)))
            point.last.bias[0] = float("nan")
            with self.assertRaises(FloatingPointError):
                reduce_point_features(coincident, *params, point_chunk=3)
            model.fusion.bias[0] = float("inf")
            with self.assertRaises(FloatingPointError):
                model.fuse(obs, original.mean, original.peak)

    def test_long_leaf_mean_and_replay_accumulation(self):
        from rgformer.stem_geometry import SpatialObservation
        from rgformer.stem_features import PointFeatureMLP, point_feature_moments

        # A constant learned channel is an exact mean regardless of how
        # many complete records occupy the leaf. The old normalized FP32
        # scatter into a running global mean drifted with leaf length.
        model = PointFeatureMLP(1, 2)
        with torch.no_grad():
            model.first.weight.zero_()
            model.first.bias.zero_()
            model.last.weight.zero_()
            model.last.bias.copy_(torch.tensor([1., -3.]))
        model.requires_grad_(False)
        model.last.bias.requires_grad_(True)
        obs = SpatialObservation(torch.zeros(100003, 3), 1)
        for chunk in (127, 16384):
            mean, peak = point_feature_moments(
                obs, *model.parameters(), point_chunk=chunk)
            torch.testing.assert_close(mean, model.last.bias[None], rtol=0, atol=0)
            torch.testing.assert_close(peak, mean, rtol=0, atol=0)
            upstream = torch.tensor([[.75, -.125]])
            gradient, = torch.autograd.grad(mean, (model.last.bias,), upstream)
            torch.testing.assert_close(gradient, upstream[0], rtol=2e-6, atol=0)

        # Division before summation erased this representable mean.
        # CPU subnormal support is required for this specific example.
        tiny = torch.nextafter(torch.tensor(0.), torch.tensor(1.))
        with torch.no_grad():
            model.last.bias.copy_(torch.stack((tiny, -tiny)))
            obs = SpatialObservation(torch.zeros(3, 3), 1)
            for chunk in (1, 2, 4):
                mean, peak = point_feature_moments(
                    obs, *model.parameters(), point_chunk=chunk)
                torch.testing.assert_close(mean, model.last.bias[None], rtol=0, atol=0)
                torch.testing.assert_close(peak, mean, rtol=0, atol=0)

    def test_complete_stem_parameter_vjp(self):
        from rgformer.stem_geometry import SpatialObservation
        from rgformer.stem_features import LocalPointAggregation, point_feature_moments

        # Multiple leaves, a long coincident run crossing blocks and a
        # channel tied at every real member, with nontrivial weight VJP.
        xyz = torch.tensor([[-4., .2, 0.], [-3., 0., .1], [-2., 1., 0.],
                            [0., 0., 0.], [0., 0., 0.], [0., 0., 0.],
                            [0., 0., 0.], [1., .5, .2], [4., 0., 0.],
                            [5., .1, .3], [5., .1, .3]])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(361)
            base = LocalPointAggregation(7, 4)
        with torch.no_grad():
            base.point_mlp.last.weight[0].zero_()
            base.point_mlp.last.bias[0].fill_(-2.)
        precision = torch.get_float32_matmul_precision()
        rng = torch.get_rng_state()

        def moments(model, obs):
            return point_feature_moments(obs, *model.point_mlp.parameters(),
                                         point_chunk=3)

        def dense_moments(model, obs):
            q = next(obs.iter_geometry_blocks(len(obs.xyz))).q
            point = model.point_mlp
            with torch.autocast("cpu", enabled=False):
                h = F.linear(F.gelu(F.linear(q, point.first.weight,
                                             point.first.bias)),
                             point.last.weight, point.last.bias)
                offsets = obs.partition.offsets.tolist()
                parts = [h[a:b] for a, b in zip(offsets, offsets[1:])]
                return (torch.stack([part.mean(0) for part in parts]),
                        torch.stack([part.max(0).values for part in parts]))

        for capacity in (1, 3):
            obs = SpatialObservation(xyz, capacity, point_chunk=3)
            for chunk in (1, 3, 5, 32):
                for frozen in ((), (0, 3)):
                    with self.subTest(capacity=capacity, chunk=chunk, frozen=frozen):
                        model, ref = deepcopy(base), deepcopy(base)
                        for m in (model, ref):
                            for i, p in enumerate(m.point_mlp.parameters()):
                                if i in frozen:
                                    p.requires_grad_(False)
                        with torch.autocast("cpu", dtype=torch.bfloat16):
                            actual = model(obs, point_chunk=chunk)
                            mu, peak = dense_moments(ref, obs)
                            expected = ref.fuse(obs, mu, peak)
                            self.assertTrue(torch.is_autocast_enabled("cpu"))
                        # The real sample autocast scope ends before backward.
                        # Native reference backward follows that same contract.
                        v = torch.linspace(-.8, 1.3, actual.numel()).reshape_as(actual)
                        actual.backward(v)
                        expected.backward(v)
                        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
                        for p, q in zip(model.parameters(), ref.parameters()):
                            if p.requires_grad:
                                torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=2e-6)
                            else:
                                self.assertIsNone(p.grad)
                                self.assertIsNone(q.grad)

        # Directly exercise genuinely unused output adjoints and every
        # parameter's individual freeze gate. Autograd.grad must not write
        # the original .grad slots, even after replay.
        obs = SpatialObservation(xyz, 3)
        for branch in (0, 1):
            for active_index in range(4):
                model, ref = deepcopy(base), deepcopy(base)
                for m in (model, ref):
                    for i, p in enumerate(m.point_mlp.parameters()):
                        p.requires_grad_(i == active_index)
                a = moments(model, obs)[branch]
                b = dense_moments(ref, obs)[branch]
                p = tuple(model.point_mlp.parameters())[active_index]
                q = tuple(ref.point_mlp.parameters())[active_index]
                upstream = torch.linspace(-1., .9, a.numel()).reshape_as(a)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    ga, = torch.autograd.grad(a, (p,), upstream)
                    self.assertTrue(torch.is_autocast_enabled("cpu"))
                gb, = torch.autograd.grad(b, (q,), upstream)
                torch.testing.assert_close(ga, gb, rtol=2e-5, atol=2e-6)
                self.assertIsNone(p.grad)

        # No replay state for inference or all-frozen point parameters;
        # fusion remains trainable. Repeated observations accumulate
        # ordinary gradients on the original parameter leaves.
        model = deepcopy(base)
        ref = deepcopy(base)
        for m in (model, ref):
            m.point_mlp.requires_grad_(False)
        frozen_moments = moments(model, obs)
        self.assertTrue(all(not x.requires_grad for x in frozen_moments))
        model(obs).sum().backward()
        ref.fuse(obs, *dense_moments(ref, obs)).sum().backward()
        for p, q in zip(model.parameters(), ref.parameters()):
            if p.requires_grad:
                torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=2e-6)
            else:
                self.assertIsNone(p.grad)
        with torch.no_grad():
            self.assertFalse(base(obs).requires_grad)

        model, ref = deepcopy(base), deepcopy(base)
        other = SpatialObservation(xyz[:1].repeat(13, 1), 5)
        for observation in (obs, other):
            model(observation, point_chunk=3).square().sum().backward()
            ref.fuse(observation, *dense_moments(ref, observation)).square().sum().backward()
        for p, q in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=2e-6)

        # All saved tensors use ordinary autograd version checking, not
        # a captured mutable observation/module. In-place changes after
        # forward must fail before replay even for non-gradient geometry.
        for index in range(10):
            model = deepcopy(base)
            obj = SpatialObservation(xyz.clone(), 3)
            mu, peak = moments(model, obj)
            saved = (obj.xyz, *obj.partition, obj.radii, obj.context,
                     *model.point_mlp.parameters())
            with torch.no_grad():
                saved[index].add_(0)
            with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
                (mu + peak).sum().backward()

        mu, _ = moments(base, obs)
        try:
            torch.set_float32_matmul_precision("high" if precision == "highest" else "highest")
            with self.assertRaisesRegex(RuntimeError, "matmul policy changed"):
                mu.sum().backward()
        finally:
            torch.set_float32_matmul_precision(precision)
        mu, _ = moments(base, obs)
        with self.assertRaises(FloatingPointError):
            torch.autograd.grad(mu, tuple(base.point_mlp.parameters()),
                                torch.full_like(mu, float("inf")))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(torch.get_float32_matmul_precision(), precision)

    def test_feature_stack_and_split_first_affine(self):
        x = torch.randn(2, 3, 4, requires_grad=True)
        identity = feature_stack(4, [], dropout=.5)
        self.assertIsInstance(identity, nn.Identity)
        self.assertIs(identity(x), x)
        self.assertFalse(identity.state_dict())
        for widths in ([3], [6, 5, 3]):
            with self.subTest(widths=widths):
                m = feature_stack(4, widths, act="relu", dropout=.2)
                other = deepcopy(m)
                valid = torch.tensor([[True, False, True], [False, False, False]])
                a = x.detach().clone().masked_fill(~valid[..., None], float("nan"))
                a.requires_grad_()
                b = a.detach().clone().requires_grad_()
                torch.manual_seed(358)
                y = m(a, valid=valid)
                rng = torch.get_rng_state()
                torch.manual_seed(358)
                first = other.first(b.masked_fill(~valid[..., None], 0))
                z = other.after_first(first, valid=valid)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(y.shape, (2, 3, 3))
                self.assertEqual(y[~valid].count_nonzero(), 0)
                torch.testing.assert_close(y, z, rtol=0, atol=0)
                y.square().sum().backward()
                z.square().sum().backward()
                self.assertTrue(torch.isfinite(a.grad).all())
                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
                for p, q in zip(m.parameters(), other.parameters()):
                    torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_swiglu_dropout_and_residual_scale(self):
        for train, hidden, p in ((True, None, .25), (False, 7, .25), (True, 7, 0.)):
            with self.subTest(train=train, hidden=hidden, dropout=p):
                cfg = dict(activation="swiglu", hidden_dim=hidden,
                           expansion=1.5, dropout=p)
                m = SwiGLU(4, cfg).train(train)
                ref = deepcopy(m)
                self.assertEqual(m.gate.out_features, 6 if hidden is None else hidden)
                self.assertEqual(set(m.state_dict()), {
                    "gate.weight", "gate.bias", "value.weight", "value.bias",
                    "out.weight", "out.bias"})
                x = torch.randn(2, 3, 4)
                valid = torch.tensor([[True, False, True], [False, False, False]])
                x = x.masked_fill(~valid[..., None], float("nan")).detach().requires_grad_()
                b = x.detach().clone().requires_grad_()
                torch.manual_seed(359)
                y = m(x, valid=valid)
                rng = torch.get_rng_state()
                torch.manual_seed(359)
                safe = b.masked_fill(~valid[..., None], 0)
                gate = ref.gate(safe).masked_fill(~valid[..., None], 0)
                value = ref.value(safe).masked_fill(~valid[..., None], 0)
                z = ref.out(F.dropout(F.silu(gate) * value, p, train))
                z = z.masked_fill(~valid[..., None], 0)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                torch.testing.assert_close(y, z, rtol=0, atol=0)
                scale = LayerScale(4, .1)
                other_scale = LayerScale(4, .1)
                self.assertIsNot(scale.weight, other_scale.weight)
                self.assertEqual(list(scale.state_dict()), ["weight"])
                (scale(y).square().sum()).backward()
                (.1 * z).square().sum().backward()
                torch.testing.assert_close(x.grad, b.grad, rtol=0, atol=0)
                self.assertTrue(torch.isfinite(scale.weight.grad).all())
                self.assertIsNone(other_scale.weight.grad)
                for a, c in zip(m.parameters(), ref.parameters()):
                    torch.testing.assert_close(a.grad, c.grad, rtol=0, atol=0)

    def test_drop_path_sample_draw_and_disabled_identity(self):
        x = torch.randn(12, 3, 4, requires_grad=True)
        m = DropPath(.25).train()
        torch.manual_seed(360)
        y, z = m(x), m(x)
        rng = torch.get_rng_state()
        torch.manual_seed(360)
        a = torch.rand(12, 1, 1) < .75
        b = torch.rand(12, 1, 1) < .75
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(a.any() and (~a).any() and (a != b).any())
        torch.testing.assert_close(y, x.masked_fill(~a, 0) / .75, rtol=0, atol=0)
        torch.testing.assert_close(z, x.masked_fill(~b, 0) / .75, rtol=0, atol=0)
        (y.sum() + z.sum()).backward()
        expected = (a.float() / .75 + b.float() / .75).expand_as(x)
        torch.testing.assert_close(x.grad, expected)
        for disabled in (m.eval(), DropPath(0.).train()):
            rng = torch.get_rng_state()
            self.assertIs(disabled(x), x)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        with self.assertRaises(ValueError):
            DropPath(1.)
