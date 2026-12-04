"""EC-05: real incremental Decoder math, fixed caches and cross-step gradients."""
from copy import deepcopy
from contextlib import nullcontext
from pathlib import Path
import math
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from rgformer.config import load_training_config, MODULE_GROUPS
from rgformer.decoder import (CausalConvUnit, Decoder, DecoderBlock, HistoryEncoder, HistoryAttention,
                              PredictionHeads, MemoryRead, ChannelGate, history_relations, sinusoidal_position)
from rgformer.geometry import Plate, history_geometry, parameterize_plate
from rgformer.components import four_corner_mean, fp32
from rgformer.memory import MemoryBank, MemoryBanks
from rgformer.model import RGFormer

ROOT = Path(__file__).resolve().parents[1]


def configuration():
    return load_training_config(ROOT / "configs/smoke.yaml")


def synthetic_plates(batch=2):
    raw = torch.tensor([[0.1, -0.2, 0.3, 1., 2., 3., -2., 1., 1.,
                         0.8, -0.4, -2.3]]).repeat(batch,1)
    raw[:,0] += torch.arange(batch)*0.4
    return parameterize_plate(raw, 1e-6)


def banks(model, device="cpu"):
    torch.manual_seed(67)
    b, m, n = 2, 5, 3
    def bank(count, dim, mask):
        return MemoryBank(torch.randn(b,count,dim,device=device,requires_grad=True),
                          torch.randn(b,count,3,device=device,requires_grad=True),
                          torch.tensor(mask,device=device,dtype=torch.bool))
    return MemoryBanks(bank(m,model["memory"]["dim"],[[1,1,0,1,0],[0]*m]),
                       bank(n,model["structure_encoder"]["dim"],[[1]*n,[1]*n]))


class TestDecoderMath(unittest.TestCase):
    def test_saturated_decoder_channel_gate(self):
        cfg = dict(enabled=True, hidden_dims=[], reduction=1, layers=1)
        module = ChannelGate(2,cfg)
        with torch.no_grad():
            module.mlp.last.weight.zero_()
            module.mlp.last.bias.copy_(torch.tensor([20.,-20.]))
        x = torch.tensor([[[2.,3.]]],requires_grad=True)
        y = module(x)
        bias = module.mlp.last.bias.detach().clone().requires_grad_()
        ref = 2*x.detach()*bias.sigmoid()
        ref.sum().backward()
        torch.testing.assert_close(y,ref.float(),rtol=2e-6,atol=0)
        y.sum().backward()
        torch.testing.assert_close(module.mlp.last.bias.grad,bias.grad.float(),
                                   rtol=3e-6,atol=0)
        self.assertEqual(module.mlp.last.bias.grad[0].item(), 0.)
        self.assertNotEqual(module.mlp.last.bias.grad[1].item(), 0.)

    def setUp(self):
        torch.manual_seed(35)
        self.cfg = configuration()
        self.dec = self.cfg["model"]["decoder"]

    def test_d4_history_and_odd_position(self):
        # All eight rectangle representations including a sign flip of n.
        cfg = self.dec["history_encoder"]
        cfg["dropout"] = 0.4
        enc = HistoryEncoder(15,cfg).train()
        plate = synthetic_plates()
        result = []
        for swap in (False,True):
            for sign0 in (-1,1):
                for sign1 in (-1,1):
                    u,v = plate.rotation[:,:,0],plate.rotation[:,:,1]
                    extent = plate.extent
                    if swap:
                        u,v = v,u
                        extent = extent.flip(-1)
                    u,v = u*sign0,v*sign1
                    p = Plate(plate.center,torch.stack((u,v,torch.cross(u,v,dim=-1)),dim=-1),
                              extent,plate.thickness)
                    torch.manual_seed(7)
                    result.append(enc(p))
        for x in result:
            torch.testing.assert_close(x,result[0],atol=2e-6,rtol=2e-5)
        for t in (0,1,193,123456):
            pe = sinusoidal_position(t,15,plate.center)
            i = torch.arange(15)
            angles = t / 10000**(2*(i//2)/15)
            expected = torch.where(i%2==0,angles.sin(),angles.cos())
            torch.testing.assert_close(pe,expected,rtol=0,atol=0.003 if t>10000 else 1e-5)
        cfg["corner_hidden_dims"] = []
        self.assertEqual(HistoryEncoder(15,cfg).history.first.in_features,18)

    def test_history_corner_stable_forward_ad(self):
        from torch.autograd import forward_ad as ad

        # This real learned corner stack uniquely selects the (+,+)
        # corner of a 45-degree rectangle. Its x direction used to be
        # doubled by the compensated primal path with grad enabled.
        cfg = dict(corner_hidden_dims=[1], hidden_dims=[],
                   activation="identity", dropout=0.)
        module = HistoryEncoder(1, cfg).eval()
        with torch.no_grad():
            module.corners.first.weight.copy_(torch.tensor([[1., 2., 0.]]))
            module.corners.first.bias.zero_()
            module.history.first.weight.zero_()
            module.history.first.bias.zero_()
            module.history.first.weight[0, 13] = 1.
        k = torch.tensor(.70710677).item()
        r = torch.tensor([[[k, -k, 0.], [k, k, 0.], [0., 0., 1.]]])
        # Distinct extents avoid the nondifferentiable sorted-extent tie,
        # while the selected x corner is still near-cancelling.
        e = torch.tensor([[1., 1.125]])
        de = torch.tensor([[2., 0.]])
        c, h = torch.zeros(1, 3), torch.ones(1, 1)
        ref = torch.tensor([[3*k]])
        for bf16 in (False, True):
            results = []
            for grad_enabled in (True, False):
                with torch.set_grad_enabled(grad_enabled), torch.autocast(
                        "cpu", dtype=torch.bfloat16, enabled=bf16), ad.dual_level():
                    extent = e.clone().requires_grad_(grad_enabled)
                    dual = ad.make_dual(extent, de)
                    p, d = ad.unpack_dual(module(Plate(c, r, dual, h)))
                    expected = ref.to(p.dtype)
                    torch.testing.assert_close(d, expected, rtol=0., atol=0.)
                    results.append((p.detach(), d.detach()))
                    if grad_enabled:
                        grad, = torch.autograd.grad(p.sum(), extent)
                        self.assertTrue(torch.isfinite(grad).all())
                        torch.testing.assert_close((grad*de).sum(), ref.squeeze(),
                                                   rtol=2e-6, atol=0.)
            for x, y in zip(*results):
                torch.testing.assert_close(x, y, rtol=0., atol=0.)


    def test_four_corner_mean_vjp_and_no_grad(self):
        x = torch.tensor([
            [[1., 2., -1.], [3., 0., 4.], [-2., 5., 2.], [6., -1., 3.]],
            [[-3., 1., 2.], [2., 4., -2.], [5., -2., 1.], [0., 3., 6.]],
        ], requires_grad=True)
        upstream = torch.tensor([[.5, -1., 2.], [-.25, 1.5, -.75]])
        expected = x.detach().mean(dim=-2)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = four_corner_mean(x)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        with torch.no_grad():
            torch.testing.assert_close(four_corner_mean(x), actual, rtol=0., atol=0.)
        actual.backward(upstream)
        torch.testing.assert_close(
            x.grad, (upstream / 4.).unsqueeze(-2).expand_as(x), rtol=0., atol=0.)

        for permuted in (x.detach().flip(-2), x.detach().roll(1, dims=-2)):
            torch.testing.assert_close(four_corner_mean(permuted), actual.detach(),
                                       rtol=1e-6, atol=1e-7)
        nonfinite = x.detach().clone()
        nonfinite[0, 0, 0] = float("inf")
        self.assertFalse(torch.isfinite(four_corner_mean(nonfinite)[0, 0]))
        torch.testing.assert_close(four_corner_mean(nonfinite)[1], expected[1],
                                   rtol=0., atol=0.)

    def test_history_corner_pool_real_geometry_gradient(self):
        # Real nontrivial corner MLP, max and mean, final history MLP,
        # and actual raw rotation/extent parameterization. Reference
        # replaces only the mean with an independent FP64 reduction.
        cfg = dict(self.dec["history_encoder"], dropout=0.)
        module = HistoryEncoder(15, cfg).train()
        reference = deepcopy(module)
        raw = torch.tensor([[.1, -.2, .3, 1., 2., 3., -2., 1., 1.,
                             .8, -.4, -2.3],
                            [-.3, .1, .4, 2., -1., 1., 1., 3., -2.,
                             .3, .9, -1.4]], requires_grad=True)
        other = raw.detach().clone().requires_grad_()
        q = parameterize_plate(other, 1e-6)
        actual = module(parameterize_plate(raw, 1e-6))
        with fp32(q.center):
            n = q.rotation[..., :, 2]
            nx, ny, nz = n.unbind(-1)
            fixed = torch.cat((q.center, q.extent.sort(dim=-1, descending=True).values,
                               q.thickness, torch.stack(
                                   (nx*nx, ny*ny, nz*nz, nx*ny, nx*nz, ny*nz), -1)), -1)
            signs = q.extent.new_tensor([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
            corners = (q.extent.double()[:, None] * signs.double() * .5
                       @ q.rotation.double()[..., :2].transpose(-1, -2)).float()
            encoded = reference.corners(corners)
            pooled = torch.cat((fixed, encoded.double().mean(dim=-2).float(),
                                encoded.amax(dim=-2)), dim=-1)
        expected = reference.history(pooled)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        upstream = torch.randn_like(actual)
        actual.backward(upstream)
        expected.backward(upstream)
        torch.testing.assert_close(raw.grad, other.grad, rtol=3e-4, atol=3e-6)
        self.assertGreater(raw.grad[:, 3:11].abs().sum().item(), 0.)
        for a, b in zip(module.parameters(), reference.parameters()):
            self.assertTrue(torch.isfinite(a.grad).all())
            torch.testing.assert_close(a.grad, b.grad, rtol=3e-4, atol=3e-6)

    def test_causal_tanh_preserves_gradient_through_cached_input(self):
        from torch.utils.checkpoint import checkpoint

        # Real two-step causal convolution, not a simulated cache.
        # Its second output uses the previous token; both ordinary
        # channels must transmit their native gradients.
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                cfg = dict(self.dec["causal_conv"], kernel_size=2, dilation=1,
                           groups="depthwise", pointwise_hidden_dims=[],
                           activation="tanh", dropout=0.)
                unit = CausalConvUnit(2, cfg)
                with torch.no_grad():
                    unit.conv.weight.copy_(torch.tensor([[[1., 0.]], [[1., 0.]]]))
                    unit.conv.bias.copy_(torch.tensor([-.5, -3.]))
                    unit.pointwise.last.weight.copy_(torch.eye(2))
                    unit.pointwise.last.bias.zero_()
                first = torch.tensor([[[1., 2.]]], requires_grad=True)
                second = torch.tensor([[[3., 4.]]], requires_grad=True)
                with torch.no_grad(), torch.autocast(
                        "cpu", dtype=torch.bfloat16, enabled=bf16):
                    _, old_cache = unit(first, unit.empty(1, first))
                    native, _ = unit(second, old_cache)
                    stored = unit.conv(torch.cat((old_cache, second.transpose(1, 2)),
                                                  -1)).flatten()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    _, cache = checkpoint(unit, first, unit.empty(1, first),
                                          use_reentrant=False)
                    y, new_cache = checkpoint(unit, second, cache, use_reentrant=False)
                torch.testing.assert_close(y, native, rtol=0, atol=0)
                self.assertTrue(cache.requires_grad)
                self.assertEqual(new_cache.shape, (1, 2, 1))
                torch.testing.assert_close(new_cache, second.transpose(1, 2))
                g = y.new_tensor([[[1., -1.5]]])
                direct = stored.detach().requires_grad_()
                expected, = torch.autograd.grad(direct.tanh(), direct, g.flatten())
                y.backward(g)
                tol = .008 if bf16 else 3e-6
                torch.testing.assert_close(first.grad.flatten(), expected.float(),
                                           rtol=tol, atol=0)
                torch.testing.assert_close(unit.conv.bias.grad, expected.float(),
                                           rtol=tol, atol=0)
                inputs = torch.stack((first.detach().flatten(), second.detach().flatten()), -1)
                want = (expected[:, None] * inputs.to(y.dtype)).float()[:, None]
                torch.testing.assert_close(unit.conv.weight.grad, want, rtol=tol, atol=0)
                self.assertTrue((first.grad != 0).all())
                self.assertEqual(second.grad.count_nonzero().item(), 0)

    def test_causal_gelu_preserves_gradient_through_cached_input(self):
        from torch.utils.checkpoint import checkpoint
        # The second output depends on the first token via the actual
        # causal-conv input cache. Use a default exact GELU at ordinary inputs.
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                cfg = dict(self.dec["causal_conv"], kernel_size=2, dilation=1,
                           groups="depthwise", pointwise_hidden_dims=[],
                           activation="gelu", dropout=0.)
                unit = CausalConvUnit(2, cfg)
                with torch.no_grad():
                    unit.conv.weight.copy_(torch.tensor([[[1., 0.]], [[1., 0.]]]))
                    unit.conv.bias.copy_(torch.tensor([-2., -4.]))
                    unit.pointwise.last.weight.copy_(torch.eye(2))
                    unit.pointwise.last.bias.zero_()
                first = torch.tensor([[[1., 2.]]], requires_grad=True)
                second = torch.tensor([[[3., 4.]]], requires_grad=True)
                with torch.no_grad(), torch.autocast(
                        "cpu", dtype=torch.bfloat16, enabled=bf16):
                    _, old_cache = unit(first, unit.empty(1, first))
                    native, _ = unit(second, old_cache)
                    stored = unit.conv(torch.cat((old_cache, second.transpose(1, 2)),
                                                  -1)).flatten()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    _, cache = checkpoint(unit, first, unit.empty(1, first),
                                          use_reentrant=False)
                    y, new_cache = checkpoint(unit, second, cache, use_reentrant=False)
                torch.testing.assert_close(y, native, rtol=0, atol=0)
                self.assertTrue(cache.requires_grad)
                self.assertEqual(new_cache.shape, (1, 2, 1))
                torch.testing.assert_close(new_cache, second.transpose(1, 2))
                g = y.new_tensor([[[1., -1.5]]])
                direct = stored.detach().requires_grad_()
                expected, = torch.autograd.grad(F.gelu(direct, approximate="none"),
                                                direct, g.flatten())
                y.backward(g)
                tol = .008 if bf16 else 2e-5
                torch.testing.assert_close(first.grad.flatten(), expected.float(),
                                           rtol=tol, atol=0)
                torch.testing.assert_close(unit.conv.bias.grad, expected.float(),
                                           rtol=tol, atol=0)
                inputs = torch.stack((first.detach().flatten(), second.detach().flatten()), -1)
                want = (expected[:, None] * inputs.to(y.dtype)).float()[:, None]
                torch.testing.assert_close(unit.conv.weight.grad, want, rtol=tol, atol=0)
                self.assertTrue((first.grad != 0).all())
                self.assertEqual(second.grad.count_nonzero().item(), 0)

    def test_incremental_causal_stack_matches_full_and_gradients(self):
        for k,d,g in ((1,1,1),(3,2,"depthwise"),(4,2,2)):
            with self.subTest(kernel=k,dilation=d,groups=g):
                cfg = dict(self.dec["causal_conv"], kernel_size=k,dilation=d,
                           groups=g,pointwise_hidden_dims=[7])
                a = torch.nn.ModuleList(CausalConvUnit(8,cfg) for _ in range(3)).eval()
                b = deepcopy(a)
                x = torch.randn(2,7,8,requires_grad=True)
                xx = x.detach().clone().requires_grad_()
                full = xx
                for unit in b:
                    y = F.pad(full.transpose(1,2),(unit.context,0))
                    full = unit.pointwise(unit.activation(unit.conv(y).transpose(1,2)))
                caches = [unit.empty(2,x) for unit in a]
                pieces = []
                for t in range(x.shape[1]):
                    y = x[:,t:t+1]
                    old = tuple(caches)
                    for i,unit in enumerate(a):
                        y,caches[i] = unit(y,caches[i])
                        self.assertEqual(caches[i].shape,(2,8,unit.context))
                    self.assertTrue(all(o is not n for o,n in zip(old,caches)))
                    pieces.append(y)
                inc = torch.cat(pieces,dim=1)
                torch.testing.assert_close(inc,full,rtol=2e-5,atol=2e-6)
                inc.square().sum().backward()
                full.square().sum().backward()
                torch.testing.assert_close(x.grad,xx.grad,rtol=3e-4,atol=2e-6)
                for p,q in zip(a.parameters(),b.parameters()):
                    torch.testing.assert_close(p.grad,q.grad,rtol=3e-4,atol=5e-6)

    def test_empty_memory_reference_mlp_isolated_from_valid_read(self):
        # Test the actual Decoder memory read, including its reference
        # MLP, preprojected K/V and differentiable spatial bias.
        cfg = deepcopy(self.dec)
        cfg.update(heads=1, head_dim=1, qkv_bias=True, attention_dropout=0.)
        cfg["cross_attention"].update(spatial_bias=True, bias_hidden_dims=[],
                                      reference_hidden_dims=[1, 1])
        module = MemoryRead(1, 1, cfg).eval()
        with torch.no_grad():
            module.reference.first.weight.fill_(2.)
            module.reference.first.bias.zero_()
            module.reference.linears[1].weight.fill_(1.)
            module.reference.linears[1].bias.zero_()
            module.reference.last.weight.zero_()
            module.reference.last.weight[0, 0] = 1.
            module.reference.last.bias.zero_()
            attn = module.attention
            for projection in (attn.q, attn.k, attn.v, attn.out):
                projection.weight.fill_(1.)
                projection.bias.zero_()
            attn.bias.first.weight.zero_()
            attn.bias.first.weight[0, 3] = .5
            attn.bias.first.bias.zero_()
        ref = deepcopy(module)
        x = torch.tensor([[[.25], [float("nan")]], [[2e38], [2e38]]],
                         requires_grad=True)
        f = torch.tensor([[[1.], [2.]], [[float("nan")], [float("inf")]]],
                         requires_grad=True)
        xyz = torch.tensor([[[-1., 0., 0.], [1., 0., 0.]],
                            [[float("nan"), 0., 0.], [float("inf"), 0., 0.]]],
                           requires_grad=True)
        mask = torch.tensor([[True, True], [False, False]])
        qm = torch.tensor([[True, False], [True, True]])
        bank = MemoryBank(f, xyz, mask)
        xr, fr, xyzr = [t.detach().clone().requires_grad_() for t in
                        (x[:1, :1], f[:1], xyz[:1])]
        bank_ref = MemoryBank(fr, xyzr, mask[:1])
        y = module(x, bank, module.project(bank), qm, 1)
        yr = ref(xr, bank_ref, ref.project(bank_ref), qm[:1, :1], 2)
        torch.testing.assert_close(y[:1, :1], yr)
        y.sum().backward()
        yr.sum().backward()
        active = qm & mask.any(-1)[:, None]
        self.assertTrue((y[~active] == 0).all())
        for a, b in zip(module.parameters(), ref.parameters()):
            self.assertTrue(torch.isfinite(a.grad).all())
            torch.testing.assert_close(a.grad, b.grad, rtol=2e-5, atol=2e-6)
        for a, b, valid in ((x, xr, active), (f, fr, mask), (xyz, xyzr, mask)):
            self.assertTrue(torch.isfinite(a.grad).all())
            torch.testing.assert_close(a.grad[valid], b.grad.flatten(0, 1),
                                       rtol=2e-5, atol=2e-6)
            self.assertTrue((a.grad[~valid] == 0).all())
        self.assertGreater(module.reference.first.weight.grad.abs().sum().item(), 0.)

    def test_width_one_cache_has_no_input_storage_or_autograd_edge(self):
        cfg = dict(self.dec["causal_conv"], kernel_size=1)
        unit = CausalConvUnit(8, cfg)
        x = torch.randn(2, 1, 8, requires_grad=True)
        out, cache = unit(x, unit.empty(2, x))
        self.assertEqual(cache.shape, (2, 8, 0))
        self.assertEqual(cache.untyped_storage().nbytes(), 0)
        self.assertFalse(cache.requires_grad)
        out.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


    def test_history_relations_native_distance_and_projection_gradient(self):
        # Independent double-precision formula on ordinary geometry.
        # Use distinct, nonorthogonal normals and displacements so all
        # three absolute projections have meaningful first derivatives.
        centers = torch.tensor([[[.8, -.4, .9], [-.3, .6, 1.1], [.1, .2, -.2]],
                                [[-.2, .8, .5], [.4, -.5, .7], [.3, .1, -.6]]])
        normals = F.normalize(torch.tensor([[[1., 2., 3.], [2., -3., 1.], [3., 2., -1.]],
                                            [[2., 1., -3.], [1., 2., 4.], [1., -3., 2.]]]), dim=-1)
        # Include a true coincident center (not just the final self key).
        centers[1, 1] = centers[1, 2]
        c, n = centers.requires_grad_(), normals.requires_grad_()
        cr, nr = c.detach().double().requires_grad_(), n.detach().double().requires_grad_()
        rows = []
        for j in range(c.shape[1]):
            delta = cr[:, j] - cr[:, -1]
            rows.append(torch.cat((delta, delta.norm(dim=-1, keepdim=True),
                (nr[:, -1] * nr[:, j]).sum(-1, keepdim=True).abs(),
                (nr[:, -1] * delta).sum(-1, keepdim=True).abs(),
                (nr[:, j] * -delta).sum(-1, keepdim=True).abs()), -1))
        expected = torch.stack(rows, 1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = history_relations(c, n)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(actual[:, -1, :4], torch.zeros(2, 4))
        torch.testing.assert_close(actual[:, -1, 5:], torch.zeros(2, 2))
        for signs in ((-1, 1, 1), (1, -1, -1), (-1, -1, -1)):
            flipped = n * n.new_tensor(signs)[None, :, None]
            torch.testing.assert_close(history_relations(c, flipped), actual, rtol=0, atol=0)
        upstream = torch.linspace(-.7, 1.1, actual.numel()).reshape_as(actual)
        ga = torch.autograd.grad(actual, (c, n), upstream)
        gr = torch.autograd.grad(expected, (cr, nr), upstream.double())
        for actual_grad, ref_grad in zip(ga, gr):
            self.assertTrue(torch.isfinite(actual_grad).all())
            torch.testing.assert_close(actual_grad, ref_grad.float(), rtol=3e-6, atol=4e-7)
            self.assertTrue((actual_grad.abs().sum(-1) > 0).all())
        # Native zero norm/abs derivative, including non-self coincidence.
        z = history_relations(c, n)[1, 1, [3, 5, 6]].sum()
        for grad in torch.autograd.grad(z, (c, n)):
            torch.testing.assert_close(grad, torch.zeros_like(grad))
        self.assertEqual(history_relations(c[:, :0], n[:, :0]).shape, (2, 0, 7))

    def test_live_relation_bias_in_actual_decoder_layers(self):
        # The real accepted geometry, not a teacher-forced/detached
        # surrogate, feeds independent learned biases on the later step.
        cfg = deepcopy(self.cfg["model"])
        cfg["decoder"]["layers"] = 2
        cfg["decoder"]["relation_bias"]["enabled"] = True
        cfg["decoder"]["relation_bias"]["hidden_dims"] = []
        for use_checkpoint in (False, True):
            with self.subTest(checkpoint=use_checkpoint):
                decoder = Decoder(cfg).eval()
                with torch.no_grad():
                    for i, layer in enumerate(decoder.layers):
                        attention = layer.self_attention
                        attention.relation.last.weight.zero_()
                        attention.relation.last.bias.zero_()
                        attention.relation.last.weight[0, 5:7] = torch.tensor([.7, 1.3]) * (i + 1)
                        attention.bos_bias.fill_(.25 * (i + 1))
                first = torch.tensor([[.8, -.4, .9, 1., 2., 3., -2., 1., 1., .8, -.4, -2.3],
                                      [-.2, .8, .5, 2., -1., 1., 1., 3., -2., .3, .9, -1.4]],
                                     requires_grad=True)
                current = torch.tensor([[.1, .2, -.2, 2., -1., 1., 1., 3., -2., .3, .9, -1.4],
                                        [.3, .1, -.6, 1., 2., 3., -2., 1., 1., .8, -.4, -2.3]],
                                       requires_grad=True)
                first_plate, current_plate = [parameterize_plate(x, 1e-6) for x in (first, current)]
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_checkpoint):
                    memory = decoder.prepare_memory(banks(cfg))
                    state = decoder.init_decode_state(memory)
                    _, state = decoder(memory, state, None, query_chunk=1, use_checkpoint=use_checkpoint)
                    _, state = decoder(memory, state, first_plate, query_chunk=1, use_checkpoint=use_checkpoint)
                    observed = []
                    hooks = [layer.self_attention.relation.register_forward_hook(
                        lambda module, args, output: observed.append((args[0], output)))
                             for layer in decoder.layers]
                    try:
                        output, state = decoder(memory, state, current_plate, query_chunk=1,
                                                use_checkpoint=use_checkpoint)
                    finally:
                        for hook in hooks:
                            hook.remove()
                self.assertEqual(state.next_index, 3)
                self.assertEqual(len(observed), 2)
                self.assertIs(observed[0][0], observed[1][0])
                rel = observed[0][0]
                self.assertEqual(rel.shape, (2, 2, 7))
                self.assertEqual(rel.dtype, torch.float32)
                for i, layer in enumerate(decoder.layers):
                    self.assertEqual(state.layers[i].key.shape[-2], 3)
                    bias = layer.self_attention.relation_mask(rel, 2, output.dtype)
                    self.assertEqual(bias.shape, (2, layer.self_attention.heads, 1, 3))
                    torch.testing.assert_close(bias[..., 0], torch.full_like(bias[..., 0], .25*(i+1)))
                    torch.testing.assert_close(observed[i][1][:, :, 0],
                        (rel[..., 5] * .7 + rel[..., 6] * 1.3) * (i + 1),
                        rtol=2e-6, atol=2e-7)
                # Isolate the real relation path through both layers;
                # both earlier center and earlier rotation must receive
                # gradients, not just the most recent token's geometry.
                loss = sum(value[:, 0, 0].sum() for _, value in observed)
                ref_delta = first_plate.center - current_plate.center
                ref = 3 * (.7 * (current_plate.rotation[..., 2] * ref_delta).sum(-1).abs()
                           + 1.3 * (first_plate.rotation[..., 2] * -ref_delta).sum(-1).abs()).sum()
                actual_grad = torch.autograd.grad(loss, (first, current), retain_graph=True)
                ref_grad = torch.autograd.grad(ref, (first, current), retain_graph=True)
                for a, b in zip(actual_grad, ref_grad):
                    torch.testing.assert_close(a, b, rtol=3e-6, atol=4e-7)
                    self.assertGreater(a[:, :3].abs().sum().item(), 0)
                    self.assertGreater(a[:, 3:9].abs().sum().item(), 0)
                    torch.testing.assert_close(a[:, 9:], torch.zeros_like(a[:, 9:]))
                # The actual token loss must also reach the earlier ADD.
                later_grad, = torch.autograd.grad(output.float().square().mean(), first)
                self.assertTrue(torch.isfinite(later_grad).all())
                self.assertGreater(later_grad[:, :3].abs().sum().item(), 0)
                self.assertGreater(later_grad[:, 3:9].abs().sum().item(), 0)

    def test_relation_direction_and_direct_attention(self):
        c = torch.tensor([[[1.,2.,3.],[-2.,4.,5.],[0.,0.,0.]]],requires_grad=True)
        n = torch.tensor([[[1.,0.,0.],[0.,0.,1.],[0.,1.,0.]]],requires_grad=True)
        rel = history_relations(c,n)
        expected = torch.tensor([[[1.,2.,3.,14**.5,0.,2.,1.],
                                  [-2.,4.,5.,45**.5,0.,4.,5.],
                                  [0.,0.,0.,0.,1.,0.,0.]]])
        torch.testing.assert_close(rel,expected)
        cfg = dict(self.dec,heads=2,head_dim=3,qkv_bias=False)
        m = HistoryAttention(8,cfg).eval()
        with torch.no_grad():
            m.bos_bias.copy_(torch.tensor([0.4,-0.8]))
        x = torch.randn(1,4,8,requires_grad=True)
        k = x.new_empty(1,2,0,3)
        v = k.clone()
        out = []
        for i in range(4):
            rr = history_relations(c[:,:i],n[:,:i]) if i else None
            y,k,v = m(x[:,i:i+1],k,v,rr)
            out.append(y)
        qf,kf,vf = [p(x).reshape(1,4,2,3).transpose(1,2)
                    for p in (m.q,m.k,m.v)]
        ref = []
        for i in range(4):
            if not i:
                bias = m.bos_bias[None,:,None,None]
            else:
                rr = history_relations(c[:,:i],n[:,:i])
                bias = torch.cat((m.bos_bias[None,:,None,None],
                                  m.relation(rr).transpose(1,2).unsqueeze(2)),dim=-1)
            weights = (qf[:,:,i:i+1]@kf[:,:,:i+1].transpose(-1,-2)/3**.5+bias).softmax(-1)
            ref.append(m.out((weights@vf[:,:,:i+1]).transpose(1,2).reshape(1,1,6)))
        torch.testing.assert_close(torch.cat(out,dim=1),torch.cat(ref,dim=1),rtol=2e-5,atol=2e-6)
        torch.testing.assert_close(k,kf)
        torch.testing.assert_close(v,vf)
        out[-1].square().sum().backward()
        for t in (c,n,x,m.bos_bias):
            self.assertIsNotNone(t.grad)
            self.assertTrue(torch.isfinite(t.grad).all())
            self.assertGreater(t.grad.abs().sum().item(),0)

    def test_inconsistent_incremental_cache_rejected_before_attention(self):
        decoder = Decoder(self.cfg["model"]).eval()
        mem = decoder.prepare_memory(banks(self.cfg["model"]))
        state = decoder.init_decode_state(mem)
        _, state = decoder(mem, state, None, query_chunk=1)
        layer = state.layers[0]
        broken = [
            layer._replace(key=layer.key[:, :, :0]),
            layer._replace(value=layer.value[:, :, :0]),
        ]
        if layer.pre_conv:
            broken.extend([layer._replace(pre_conv=()),
                           layer._replace(pre_conv=(layer.pre_conv[0][..., :0],
                                                    *layer.pre_conv[1:]))])
        if layer.post_conv:
            broken.append(layer._replace(post_conv=()))
        for invalid in broken:
            with self.subTest(invalid=tuple(x.shape for x in (invalid.key, invalid.value))):
                with self.assertRaisesRegex(ValueError, "cache"):
                    decoder(mem, state._replace(layers=(invalid, *state.layers[1:])),
                            synthetic_plates(), query_chunk=1)
        # A valid state remains immutable and usable after the rejection.
        _, new = decoder(mem, state, synthetic_plates(), query_chunk=1)
        self.assertEqual(state.next_index, 1)
        self.assertEqual(new.next_index, 2)

    def test_branch_order_and_disabled_configuration(self):
        model = self.cfg["model"]
        model["decoder"].update(dim=15,heads=2,head_dim=4,layers=2,dropout=0.)
        for name in ("self_attention_gate","memory_gate"):
            model["decoder"][name].update(groups=1,enabled=False)
        model["decoder"]["causal_conv"].update(pre_layers=0,post_layers=0)
        model["decoder"]["relation_bias"]["enabled"] = False
        model["decoder"]["cross_attention"]["spatial_bias"] = False
        decoder = Decoder(model).eval()
        mem = decoder.prepare_memory(banks(model))
        state = decoder.init_decode_state(mem)
        result,new_state = decoder(mem,state,None,query_chunk=1)
        # Independent residual composition; check observation actually sees
        # the structure-updated token, no additional normalization or gates.
        x = (decoder.bos+sinusoidal_position(0,15,decoder.bos))[None,None].expand(2,1,-1)
        qm = torch.ones(2,1,dtype=torch.bool)
        for l,old,kv in zip(decoder.layers,state.layers,mem.layer_kv):
            self.assertIsNone(l.self_attention.relation)
            self.assertIsNone(l.structure_read.reference)
            self.assertEqual(list(l.self_gate.parameters()),[])
            y,_,_ = l.self_attention(l.self_norm(x),old.key,old.value,None)
            x = x+l.self_scale(y)
            y = l.structure_read(l.structure_norm(x),mem.structure,kv.structure,qm,1)
            x = x+l.structure_scale(y)
            y = l.observation_read(l.observation_norm(x),mem.observation,kv.observation,qm,1)
            self.assertTrue((y[1]==0).all())
            x = x+l.observation_scale(y)
            x = x+l.ffn_scale(l.ffn(l.ffn_norm(x)))
        torch.testing.assert_close(result,x[:,0])
        self.assertEqual(new_state.layers[0].pre_conv,())
        self.assertEqual(new_state.layers[0].post_conv,())
        self.assertEqual(new_state.layers[0].key.shape,(2,2,1,4))

    def test_enabled_block_full_sequence_residuals_and_cache_gradients(self):
        cfg = deepcopy(self.dec)
        cfg["relation_bias"]["enabled"] = False
        cfg["cross_attention"]["spatial_bias"] = True
        cfg["causal_conv"].update(pre_layers=2, post_layers=2, kernel_size=3,
                                  dilation=2, groups="depthwise")
        cfg["channel_gate"]["enabled"] = True
        cfg["self_attention_gate"]["enabled"] = True
        cfg["memory_gate"]["enabled"] = True
        model_cfg = self.cfg["model"]
        a = DecoderBlock(cfg, model_cfg["structure_encoder"]["dim"],
                         model_cfg["memory"]["dim"]).eval()
        b = deepcopy(a)
        memories = banks(model_cfg)
        kv_a, kv_b = a.project_memory(memories), b.project_memory(memories)
        x = torch.randn(2, 7, cfg["dim"], requires_grad=True)
        xx = x.detach().clone().requires_grad_()
        mask = torch.ones(x.shape[:2], dtype=torch.bool)

        # Reference computes each convolution and causal self-attention
        # over the full sequence, with the exact original residual order.
        def conv_full(z, units):
            suffixes = []
            for unit in units:
                inputs = F.pad(z.transpose(1, 2), (unit.context, 0))
                suffixes.append(inputs[..., -unit.context:])
                z = unit.dropout(unit.pointwise(
                    unit.activation(unit.conv(inputs).transpose(1, 2))))
            return z, suffixes

        y, pre = conv_full(b.pre_norm(xx), b.pre_conv)
        full = xx + b.pre_scale(b.channel_gate(y))
        norm = b.self_norm(full)
        attn = b.self_attention
        q, k, v = (attn.heads_view(proj(norm)) for proj in (attn.q, attn.k, attn.v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.)
        y = attn.out(y.transpose(1, 2).reshape(2, 7, -1))
        full = full + b.self_scale(b.self_gate(norm, y))
        y = b.structure_read(b.structure_norm(full), memories.structure,
                             kv_b.structure, mask, 3)
        full = full + b.structure_scale(y)
        norm = b.observation_norm(full)
        y = b.observation_read(norm, memories.observation, kv_b.observation, mask, 3)
        active = mask & memories.observation.mask.any(-1, keepdim=True)
        full = full + b.observation_scale(b.memory_gate(norm, y, valid=active))
        y, post = conv_full(b.post_norm(full), b.post_conv)
        full = full + b.post_scale(y)
        full = full + b.ffn_scale(b.ffn(b.ffn_norm(full)))

        state = a.initial_state(kv_a)
        outputs = []
        for step in range(x.shape[1]):
            old = state
            token, state = a(x[:, step:step+1], state, None, memories.structure,
                             memories.observation, kv_a, mask[:, step:step+1], 1)
            outputs.append(token)
            self.assertEqual(state.key.shape[-2], step+1)
            torch.testing.assert_close(state.key[..., :step, :], old.key)
            torch.testing.assert_close(state.value[..., :step, :], old.value)
        torch.testing.assert_close(torch.cat(outputs, dim=1), full, rtol=3e-5, atol=4e-6)
        torch.testing.assert_close(state.key, k, rtol=3e-5, atol=4e-6)
        torch.testing.assert_close(state.value, v, rtol=3e-5, atol=4e-6)
        for actual, expected in zip((*state.pre_conv, *state.post_conv), (*pre, *post)):
            torch.testing.assert_close(actual, expected, rtol=3e-5, atol=4e-6)

        # Only the last token contributes to the objective; the first
        # token still receives gradients through causal convolution/K/V.
        outputs[-1].square().sum().backward()
        full[:, -1:].square().sum().backward()
        self.assertGreater(x.grad[:, 0].abs().sum().item(), 0.)
        torch.testing.assert_close(x.grad, xx.grad, rtol=5e-4, atol=8e-6)
        for (name, pa), pb in zip(a.named_parameters(), b.parameters()):
            self.assertIsNotNone(pa.grad, name)
            torch.testing.assert_close(pa.grad, pb.grad, rtol=8e-4, atol=1e-5, msg=name)

    def test_prediction_head_initialization_and_fp32(self):
        cfg = self.cfg["model"]["prediction_heads"]
        cfg["shared_hidden_dims"] = []
        for name in ("center","rotation","extent","thickness","eos"):
            cfg[name]["hidden_dims"] = []
        head = PredictionHeads(12,cfg,self.cfg["geometry"])
        head.initialize_for_training(0.071)
        x = torch.zeros(2,12,requires_grad=True)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            out = head(x)
        self.assertEqual(out.geometry_raw.dtype,torch.float32)
        self.assertEqual(out.eos_logits.dtype,torch.float32)
        torch.testing.assert_close(out.plate.center,torch.zeros(2,3))
        torch.testing.assert_close(out.plate.rotation,torch.eye(3).expand(2,3,3))
        torch.testing.assert_close(out.plate.extent,torch.tensor([[.6,.3]]).expand(2,2))
        torch.testing.assert_close(out.plate.thickness,torch.full((2,1),.071))
        torch.testing.assert_close(out.eos_logits,torch.full((2,),-2.))
        # Strict deployment construction needs no database h0 or special init.
        other = PredictionHeads(12,cfg,self.cfg["geometry"])
        other.load_state_dict(head.state_dict(),strict=True)
        torch.testing.assert_close(other(x).geometry_raw,out.geometry_raw)
        # A fresh training scale at/below the floor uses the specified
        # floor-relative inverse, not a cap on future predicted thickness.
        floor = self.cfg["geometry"]["size_floor_normalized"]
        head.initialize_for_training(floor / 2)
        torch.testing.assert_close(head(x).plate.thickness,
                                   torch.full((2, 1), 2 * floor))
        cfg["thickness"]["init_normalized"] = .09
        head = PredictionHeads(12,cfg,self.cfg["geometry"])
        head.initialize_for_training(.04)
        torch.testing.assert_close(head(x).plate.thickness,torch.full((2,1),.09))


    def test_prediction_heads_native_sizes_and_independent_eos(self):
        cfg = deepcopy(self.cfg["model"]["prediction_heads"])
        cfg["shared_hidden_dims"] = [8, 6]
        cfg["dropout"] = 0.
        names = ("center", "rotation", "extent", "thickness", "eos")
        for name in names:
            cfg[name]["hidden_dims"] = [7]
        head = PredictionHeads(12, cfg, self.cfg["geometry"])
        head.initialize_for_training(.071)
        floor = self.cfg["geometry"]["size_floor_normalized"]
        x = torch.linspace(-1., 1., 24).reshape(2, 12).requires_grad_()
        # Inspect actual final affines following autocast hidden features.
        seen = {}
        def capture(name):
            def hook(module, args, output):
                seen[name] = (args[0], output)
            return hook
        handles = [getattr(head, name).last.register_forward_hook(capture(name))
                   for name in names]
        try:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = head(x)
        finally:
            for handle in handles:
                handle.remove()
        for name in names:
            affine = getattr(head, name).last
            hidden, output = seen[name]
            self.assertEqual(hidden.dtype, torch.float32)
            self.assertEqual(output.dtype, torch.float32)
            torch.testing.assert_close(output, F.linear(hidden, affine.weight, affine.bias))
        torch.testing.assert_close(out.geometry_raw,
                                   torch.cat([seen[name][1] for name in names[:-1]], dim=-1))
        torch.testing.assert_close(out.eos_logits, seen["eos"][1].squeeze(-1))
        sizes = torch.cat((out.plate.extent, out.plate.thickness), dim=-1)
        torch.testing.assert_close(sizes, F.softplus(out.geometry_raw[:, 9:]) + floor)
        # Geometry and EOS have separate final weights; both remain live
        # through the shared projection and through checkpoint replay.
        size_loss = (sizes * torch.tensor([.4, -.7, 1.2])).sum()
        size_raw_grad, eos_grad = torch.autograd.grad(
            size_loss, (out.geometry_raw, head.eos.last.weight),
            allow_unused=True, retain_graph=True)
        self.assertIsNone(eos_grad)
        self.assertEqual(size_raw_grad[:, :9].count_nonzero().item(), 0)
        self.assertTrue((size_raw_grad[:, 9:].abs() > 0).all())
        def loss(output):
            return (output.plate.extent.sum() + output.plate.thickness.sum()
                    + output.eos_logits.sum())
        params = (x, head.shared.last.weight, head.extent.last.weight,
                  head.thickness.last.weight, head.eos.last.weight)
        grads = torch.autograd.grad(loss(out), params)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            replay = head(x, use_checkpoint=True)
        torch.testing.assert_close(replay.geometry_raw, out.geometry_raw)
        torch.testing.assert_close(replay.eos_logits, out.eos_logits)
        replay_grads = torch.autograd.grad(loss(replay), params)
        for direct, recomputed in zip(grads, replay_grads):
            self.assertTrue(torch.isfinite(direct).all())
            self.assertGreater(direct.abs().sum().item(), 0.)
            torch.testing.assert_close(direct, recomputed)


class TestIncrementalIntegration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(82)
        self.cfg = configuration()
        self.cfg["model"]["decoder"]["layers"] = 2
        self.cfg["model"]["decoder"]["dropout"] = .1
        self.cfg["model"]["decoder"]["causal_conv"]["dropout"] = .1
        self.cfg["model"]["decoder"]["history_encoder"]["dropout"] = .1

    def model(self,device="cpu",cp=False):
        m = RGFormer(self.cfg["model"],self.cfg["geometry"]).to(device)
        m.initialize_for_training(.05)
        m.set_runtime(sampling_seed=72,grid_resolution=32,compute=self.cfg["compute"],
                      checkpoint=dict.fromkeys(("encoder","structure","decoder"),cp))
        return m

    def inputs(self,device="cpu"):
        x = torch.randn(2,20,3,device=device)
        mask = torch.arange(20,device=device)[None]<torch.tensor([[20],[5]],device=device)
        return x.masked_fill(~mask[...,None],float("nan")),mask

    def sequence(self,model,xyz,mask):
        memory = model.encode(xyz,mask)
        state = model.init_decode_state(memory)
        states=[state]
        outputs=[]
        prev=None
        for i in range(3):
            out,state = model.decode_step(memory,state,prev)
            outputs.append(out)
            states.append(state)
            prev=out.plate
        # A later output alone, no direct loss on earlier ADDs or memories.
        loss = outputs[-1].geometry_raw.square().mean()+outputs[-1].eos_logits.mean()
        return loss, memory, states, outputs

    def test_shared_encode_entry_and_runtime_switches(self):
        """The standalone banks and production sequence share one encoder."""
        from rgformer.model import encode_memories
        from rgformer.memory import Memory, MemoryBanks
        from rgformer.config import MODULE_GROUPS

        model = self.model().train()
        xyz, mask = self.inputs()
        # Runtime ownership includes both incoming and returned mappings.
        initial = model.runtime_settings()
        incoming = model.runtime_settings()
        model.set_runtime(**incoming)
        incoming["compute"]["attention_query_chunk"] += 1
        incoming["checkpoint"]["decoder"] = True
        self.assertEqual(model.runtime_settings(), initial)
        snapshot = model.runtime_settings()
        snapshot["compute"]["knn_query_chunk"] += 1
        snapshot["checkpoint"]["encoder"] = True
        self.assertEqual(model.runtime_settings(), initial)
        invalid = model.runtime_settings()
        invalid["checkpoint"]["structure"] = 1
        with self.assertRaises(ValueError):
            model.set_runtime(**invalid)
        self.assertEqual(model.runtime_settings(), initial)

        # Actual standalone encoding must yield the very same banks as
        # full encoding, without executing a Decoder K/V projection.
        modules = (model.stem, model.encoder, model.memory, model.structure_encoder)
        kwargs = {k: initial[k] for k in ("sampling_seed", "grid_resolution", "compute")}
        model.eval()
        with torch.no_grad(), patch.object(model.decoder, "prepare_memory",
                side_effect=AssertionError("standalone encoder projected Decoder K/V")):
            unprojected = encode_memories(*modules, xyz, mask, **kwargs)
        with torch.no_grad():
            projected = model.encode(xyz, mask)
        self.assertIsInstance(unprojected, MemoryBanks)
        self.assertIsInstance(projected, Memory)
        for a, b in zip(unprojected, projected[:2]):
            for x, y in zip(a, b):
                torch.testing.assert_close(x, y)
        self.assertEqual(tuple(name for name, _ in model.parameter_modules()), MODULE_GROUPS)
        with self.assertRaises(ValueError):
            model.encode(xyz.double(), mask)
        with self.assertRaises(ValueError):
            encode_memories(*modules, xyz.double(), mask, **kwargs)

        # Exercise each switch independently in a complete differentiable
        # sequence, retaining the earliest prediction and every parameter gradient.
        model.train()
        expected = None
        for selected in (None, "encoder", "structure", "decoder"):
            runtime = model.runtime_settings()
            runtime["checkpoint"] = {k: k == selected for k in runtime["checkpoint"]}
            model.set_runtime(**runtime)
            model.zero_grad(set_to_none=True)
            torch.manual_seed(9051)
            loss, _, _, outputs = self.sequence(model, xyz, mask)
            earliest, = torch.autograd.grad(loss, outputs[0].geometry_raw,
                                            retain_graph=True)
            self.assertTrue(torch.isfinite(earliest).all())
            self.assertGreater(earliest.abs().sum().item(), 0.)
            loss.backward()
            current = (loss.detach(), earliest,
                       tuple(p.grad.detach().clone() if p.grad is not None else None
                             for p in model.parameters()))
            if expected is None:
                expected = current
            else:
                torch.testing.assert_close(current[0], expected[0])
                torch.testing.assert_close(current[1], expected[1], rtol=8e-4, atol=8e-6)
                for a, b in zip(current[2], expected[2]):
                    self.assertEqual(a is None, b is None)
                    if a is not None:
                        torch.testing.assert_close(a, b, rtol=8e-4, atol=8e-6)

    def test_fixed_kv_history_and_cross_step_gradients(self):
        model=self.model()
        xyz,mask=self.inputs()
        calls=[]
        handles=[]
        for l in model.decoder.layers:
            for branch in (l.structure_read,l.observation_read):
                for p in (branch.attention.k,branch.attention.v):
                    handles.append(p.register_forward_hook(lambda *a: calls.append(1)))
        try:
            loss,mem,states,outs=self.sequence(model,xyz,mask)
        finally:
            for h in handles:
                h.remove()
        self.assertEqual(len(calls),4*len(model.decoder.layers))
        for t,state in enumerate(states):
            self.assertEqual(state.next_index,t)
            self.assertEqual(state.centers.shape,(2,max(0,t-1),3))
            for layer,ls in zip(model.decoder.layers,state.layers):
                self.assertEqual(ls.key.shape[-2],t)
                self.assertEqual(ls.value.shape[-2],t)
                for unit,cache in zip(layer.pre_conv,ls.pre_conv):
                    self.assertEqual(cache.shape[-1],unit.context if t else 0)
        # Only previously accepted plates, never the last candidate.
        torch.testing.assert_close(states[-1].centers,
            torch.stack([o.plate.center for o in outs[:-1]],dim=1))
        torch.testing.assert_close(states[-1].normals,
            torch.stack([o.plate.rotation[:,:,2] for o in outs[:-1]],dim=1))
        for t in range(1,len(states)-1):
            for a,b in zip(states[t].layers,states[t+1].layers):
                torch.testing.assert_close(a.key,b.key[:,:,:t])
        with self.assertRaises(ValueError):
            model.decode_step(mem,states[-1])
        with self.assertRaises(ValueError):
            model.decode_step(mem,states[0],outs[0].plate)
        # All these are non-leaf tensors. Retain only in test.
        tracked = [outs[0].geometry_raw,states[1].layers[0].key,
                   mem.observation.features,mem.structure.features,mem.structure.xyz,
                   mem.layer_kv[0].structure[0],mem.layer_kv[0].observation[1]]
        for x in tracked:
            x.retain_grad()
        loss.backward()
        for x in tracked:
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(),0)
        seen=set()
        self.assertEqual(tuple(n for n,_ in model.parameter_modules()),MODULE_GROUPS)
        for name,m in model.parameter_modules():
            ids=set(map(id,m.parameters()))
            self.assertFalse(ids&seen)
            seen|=ids
            grads=[p.grad for p in m.parameters() if p.grad is not None]
            self.assertTrue(grads,name)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads),name)
            self.assertTrue(any(g.abs().sum()>0 for g in grads),name)
        self.assertEqual(seen,set(map(id,model.parameters())))
        last_ref=model.structure_encoder.layers[-1].reference_update.last.weight
        self.assertGreater(last_ref.grad.abs().sum().item(),0)

    def test_cross_module_observation_inputs_formal_supervision(self):
        """One live Observation preparation serves real Structure and Decoder reads."""
        from rgformer import model as implementation
        from rgformer.losses import sample_training_loss

        self.cfg["model"]["structure_encoder"]["layers"] = 2
        self.cfg["model"]["structure_encoder"]["dropout"] = .1
        cases = [("cpu", "fp32", False, False),
                 ("cpu", "bf16", True, False),
                 ("cpu", "bf16", True, True)]
        if torch.cuda.is_available():
            cases.append(("cuda", "fp32", False, False))
            if torch.cuda.is_bf16_supported():
                cases.extend([("cuda", "bf16", True, False),
                              ("cuda", "bf16", True, True)])
        for device, amp, cp, frozen in cases:
            with self.subTest(device=device, amp=amp, checkpoint=cp, frozen=frozen):
                torch.manual_seed(16401)
                model = self.model(device, cp=cp).train()
                if frozen:
                    model.structure_encoder.requires_grad_(False).eval()
                    model.decoder.requires_grad_(False).eval()
                xyz, mask = self.inputs(device)
                xyz, mask = xyz[:1], mask[:1]
                center = xyz.new_tensor([[-.5, 0., .1], [.4, -.1, .2]])
                target = Plate(center, torch.eye(3, device=device).repeat(2, 1, 1),
                               center.new_tensor([.7, .3]).repeat(2, 1),
                               center.new_full((2, 1), .05))
                reference_prepare = implementation._shared_observation_inputs
                runs = []
                for shared in (False, True):
                    model.zero_grad(set_to_none=True)
                    torch.manual_seed(16402)
                    preparations, reads, outputs = [], [], []

                    def prepare(observation, structure_encoder, decoder):
                        observation.features.retain_grad()
                        prepared = (reference_prepare(observation, structure_encoder, decoder)
                                    if shared else (None, None, None))
                        preparations.append((observation, *prepared))
                        return prepared

                    def read(module, args):
                        reads.append((module, args[0]))

                    handles = [model.prediction_heads.register_forward_hook(
                        lambda _m, _i, out: outputs.append(out))]
                    for layer in model.structure_encoder.layers:
                        for projection in (layer.cross_attention.k, layer.cross_attention.v):
                            handles.append(projection.register_forward_pre_hook(read))
                    for layer in model.decoder.layers:
                        attn = layer.observation_read.attention
                        for projection in (attn.k, attn.v):
                            handles.append(projection.register_forward_pre_hook(read))
                    try:
                        with patch.object(implementation, "_shared_observation_inputs", prepare):
                            result = sample_training_loss(
                                model, xyz, mask, target, amp=amp, h0=.05,
                                effective_loss=self.cfg["loss"])
                            self.assertEqual(len(preparations), 1)
                            self.assertEqual(len(outputs), 3)
                            obs, sk, dk, prepared = preparations[0]
                            count = 2 * (len(model.structure_encoder.layers) + len(model.decoder.layers))
                            self.assertEqual(len(reads), count)
                            self.assertEqual(len({id(m) for m, _ in reads}), count)
                            if shared:
                                self.assertIs(sk, dk)
                                self.assertEqual(sk.positions.dtype, torch.float32)
                                self.assertTrue(all(x is prepared for _, x in reads))
                            else:
                                self.assertEqual(len({id(x) for _, x in reads}), 2)
                            outputs[0].geometry_raw.retain_grad()
                            before = torch.get_rng_state().clone()
                            cuda_before = (torch.cuda.get_rng_state().clone()
                                           if device == "cuda" else None)
                            result.loss.backward()
                            self.assertEqual(len(preparations), 1)
                            if shared:
                                self.assertTrue(all(x is prepared for _, x in reads))
                            tracked = (obs.features, outputs[0].geometry_raw)
                            for x in tracked:
                                self.assertIsNotNone(x.grad)
                                self.assertTrue(torch.isfinite(x.grad).all())
                                self.assertGreater(x.grad.abs().sum().item(), 0.)
                            if frozen:
                                self.assertTrue(all(p.grad is None for module in
                                    (model.structure_encoder, model.decoder) for p in module.parameters()))
                            runs.append((
                                {k: v.detach().clone() for k, v in result.metrics.items()},
                                [(o.geometry_raw.detach().clone(), o.eos_logits.detach().clone())
                                 for o in outputs],
                                [x.grad.detach().clone() for x in tracked],
                                {k: p.grad.detach().clone() if p.grad is not None else None
                                 for k, p in model.named_parameters()},
                                (before, torch.get_rng_state().clone(), cuda_before,
                                 torch.cuda.get_rng_state().clone() if device == "cuda" else None)))
                    finally:
                        for handle in handles:
                            handle.remove()
                a, b = runs
                forward_tol = (dict(rtol=0., atol=0.) if device == "cpu" else
                               dict(rtol=2e-4, atol=2e-6))
                grad_tol = dict(rtol=.02 if amp == "bf16" else 5e-4,
                                atol=3e-5 if amp == "bf16" else 3e-6)
                for key in a[0]:
                    torch.testing.assert_close(a[0][key], b[0][key], **forward_tol)
                for left, right in zip(a[1], b[1]):
                    for x, y in zip(left, right):
                        torch.testing.assert_close(x, y, **forward_tol)
                for x, y in zip(a[2], b[2]):
                    torch.testing.assert_close(x, y, **grad_tol)
                for key, x in a[3].items():
                    y = b[3][key]
                    self.assertEqual(x is None, y is None, key)
                    if x is not None:
                        self.assertTrue(torch.isfinite(y).all(), key)
                        torch.testing.assert_close(x, y, **grad_tol, msg=key)
                for x, y in zip(a[4], b[4]):
                    self.assertEqual(x is None, y is None)
                    if x is not None:
                        self.assertTrue(torch.equal(x, y))

    def test_cross_module_observation_inputs_bias_padding_and_lifetime(self):
        """Bias asymmetry, zero/single layers, live source VJPs and empty keys."""
        from rgformer import model as implementation
        from rgformer.structure import StructureEncoder

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for layers, structure_bias, decoder_bias in (
                    (1, False, False), (1, True, False), (1, False, True),
                    (1, True, True), (0, True, True)):
                with self.subTest(device=device, layers=layers,
                                  structure_bias=structure_bias, decoder_bias=decoder_bias):
                    cfg = deepcopy(self.cfg["model"])
                    cfg["structure_encoder"]["layers"] = max(1, layers)
                    cfg["structure_encoder"]["attention"]["spatial_bias"] = structure_bias
                    cfg["decoder"]["layers"] = 1
                    cfg["decoder"]["cross_attention"]["spatial_bias"] = decoder_bias
                    torch.manual_seed(16403)
                    model = RGFormer(cfg, self.cfg["geometry"]).to(device).eval()
                    if not layers:
                        # Full-model validation requires positive layer counts.
                        # Exercise the defensive helper with the standalone
                        # zero-layer module, without changing that contract.
                        cfg["structure_encoder"]["layers"] = 0
                        model.structure_encoder = StructureEncoder(cfg).to(device).eval()
                    model.initialize_for_training(.05)
                    base = banks(cfg, device).observation
                    # One padded bank and one fully empty bank, including
                    # NaN coordinates and features in every ignored row.
                    results, previous_layouts = [], []
                    for shared in (False, True):
                        model.zero_grad(set_to_none=True)
                        obs = MemoryBank(
                            base.features.detach().masked_fill(
                                ~base.mask[..., None], float("nan")).requires_grad_(),
                            base.xyz.detach().masked_fill(
                                ~base.mask[..., None], float("nan")).requires_grad_(),
                            base.mask)
                        sk, dk, features = implementation._shared_observation_inputs(
                            obs, model.structure_encoder, model.decoder
                        ) if shared else (None, None, None)
                        if shared and layers:
                            self.assertIs(sk.has_key, dk.has_key)
                            self.assertIs(sk.safe_keys, dk.safe_keys)
                            if structure_bias:
                                self.assertIsNotNone(sk.positions)
                            else:
                                self.assertIsNone(sk.positions)
                            if decoder_bias:
                                self.assertIsNotNone(dk.positions)
                            else:
                                self.assertIsNone(dk.positions)
                            if structure_bias == decoder_bias:
                                self.assertIs(sk, dk)
                            self.assertEqual(features.dtype, obs.features.dtype)
                            self.assertTrue(features.requires_grad)
                        elif shared:
                            self.assertEqual((sk, dk, features), (None, None, None))
                        structure = model.structure_encoder(
                            obs, compute=self.cfg["compute"], use_checkpoint=True,
                            observation_keys=sk, observation_input=features)
                        memory = model.decoder.prepare_memory(
                            MemoryBanks(obs, structure), use_checkpoint=True,
                            observation_keys=dk, observation_features=features)
                        self.assertIs(memory.observation, obs)
                        if decoder_bias:
                            self.assertIsNotNone(memory.observation_keys.positions)
                        else:
                            self.assertIsNone(memory.observation_keys.positions)
                        state = model.init_decode_state(memory)
                        out, state = model.decode_step(memory, state)
                        loss = out.geometry_raw.square().mean() + out.eos_logits.square().mean()
                        loss.backward()
                        for grad in (obs.features.grad, obs.xyz.grad):
                            if grad is not None:
                                self.assertTrue(torch.isfinite(grad).all())
                                self.assertTrue(torch.equal(
                                    grad[~obs.mask], torch.zeros_like(grad[~obs.mask])))
                        self.assertIsNotNone(obs.features.grad)
                        if decoder_bias or (layers and structure_bias):
                            self.assertIsNotNone(obs.xyz.grad)
                            self.assertGreater(obs.xyz.grad.abs().sum().item(), 0.)
                        else:
                            self.assertIsNone(obs.xyz.grad)
                        results.append((
                            [out.geometry_raw.detach().clone(), out.eos_logits.detach().clone(),
                             structure.features.detach().clone(), structure.xyz.detach().clone()],
                            [obs.features.grad.detach().clone(),
                             obs.xyz.grad.detach().clone() if obs.xyz.grad is not None else None]))
                        previous_layouts.append(memory.observation_keys)
                    forward_tol = (dict(rtol=0., atol=0.) if device == "cpu" else
                                   dict(rtol=2e-4, atol=2e-6))
                    for x, y in zip(results[0][0], results[1][0]):
                        torch.testing.assert_close(x, y, **forward_tol)
                    for x, y in zip(results[0][1], results[1][1]):
                        self.assertEqual(x is None, y is None)
                        if x is not None:
                            torch.testing.assert_close(x, y, rtol=5e-4, atol=3e-6)
                    # No module cache survives a second encode; the bank
                    # may have changed even if its allocated shape did not.
                    with torch.inference_mode():
                        fresh = MemoryBank(base.features.detach().clone(),
                                           base.xyz.detach().clone(), base.mask.flip(0))
                        sk, dk, features = implementation._shared_observation_inputs(
                            fresh, model.structure_encoder, model.decoder)
                        structure = model.structure_encoder(
                            fresh, compute=self.cfg["compute"],
                            observation_keys=sk, observation_input=features)
                        memory = model.decoder.prepare_memory(MemoryBanks(fresh, structure),
                            observation_keys=dk, observation_features=features)
                        self.assertIs(memory.observation, fresh)
                        self.assertTrue(torch.equal(memory.observation_keys.has_key,
                                                    fresh.mask.any(-1)))
                        self.assertTrue(all(memory.observation_keys is not x
                                            for x in previous_layouts))
                        self.assertFalse(memory.structure.features.requires_grad)

    def test_fixed_memory_key_layout_reuse_in_formal_multiplate_training(self):
        """One layout per bank, not one per layer/step or checkpoint replay."""
        from rgformer import decoder as implementation
        from rgformer import model as model_implementation
        from rgformer.losses import sample_training_loss

        cases = [("cpu", "fp32", False, False),
                 ("cpu", "bf16", True, False),
                 ("cpu", "bf16", True, True)]
        if torch.cuda.is_available():
            cases.append(("cuda", "fp32", True, False))
            if torch.cuda.is_bf16_supported():
                cases.extend([("cuda", "bf16", True, False),
                              ("cuda", "bf16", True, True)])
        n = 3
        for device, amp, cp, frozen in cases:
            with self.subTest(device=device, amp=amp, cp=cp, frozen=frozen):
                torch.manual_seed(15901)
                model = self.model(device, cp=cp).train()
                if frozen:
                    model.decoder.requires_grad_(False).eval()
                xyz, mask = self.inputs(device)
                xyz, mask = xyz[:1], mask[:1]
                center = xyz.new_zeros((n, 3))
                center[:, 0] = torch.linspace(-.6, .6, n, device=device)
                target = Plate(center, torch.eye(3, device=device).repeat(n, 1, 1),
                               center.new_tensor([.7, .3]).repeat(n, 1),
                               center.new_full((n, 1), .05))
                runs = []
                for shared in (False, True):
                    model.zero_grad(set_to_none=True)
                    torch.manual_seed(15902)
                    prepare = model.decoder.prepare_memory
                    original = implementation.prepare_attention_keys
                    calls, memories, outputs = [], [], []

                    def record_layout(*args, **kwargs):
                        layout = original(*args, **kwargs)
                        calls.append(layout)
                        return layout

                    def capture_memory(*args, **kwargs):
                        mem = prepare(*args, **kwargs)
                        mem.structure.xyz.retain_grad()
                        mem.structure.features.retain_grad()
                        mem.observation.features.retain_grad()
                        if shared:
                            self.assertTrue(mem.structure_keys.positions.requires_grad)
                            self.assertEqual(mem.structure_keys.positions.dtype, torch.float32)
                            self.assertEqual(mem.structure_keys.safe_keys.dtype, torch.bool)
                        else:
                            # Per-step reconstruction is the independent
                            # nonshared reference, with the same projections.
                            mem = mem._replace(observation_keys=None, structure_keys=None)
                        memories.append(mem)
                        return mem

                    handle = model.prediction_heads.register_forward_hook(
                        lambda _m, _i, out: outputs.append(out))
                    try:
                        with (patch.object(implementation, "prepare_attention_keys", record_layout),
                              patch.object(model_implementation, "prepare_attention_keys", record_layout),
                              patch.object(model.decoder, "prepare_memory", capture_memory)):
                            result = sample_training_loss(
                                model, xyz, mask, target, amp=amp, h0=.05,
                                effective_loss=self.cfg["loss"])
                            self.assertEqual(len(memories), 1)
                            self.assertEqual(len(outputs), n + 1)
                            mem = memories[0]
                            outputs[0].geometry_raw.retain_grad()
                            tracked = (mem.structure.xyz, mem.structure.features,
                                       mem.observation.features, outputs[0].geometry_raw)
                            # R55 hoists fallback layout construction out of
                            # the per-layer read and checkpoint frame. The
                            # unprepared reference now builds each bank once
                            # per step, while the real path still builds once
                            # per sequence.
                            self.assertEqual(len(calls), 2 if shared else 2 + 2*(n+1))
                            before = torch.get_rng_state().clone()
                            cuda_before = torch.cuda.get_rng_state().clone() if device == "cuda" else None
                            result.loss.backward()
                            if shared:
                                self.assertEqual(len(calls), 2)
                            for value in tracked:
                                self.assertIsNotNone(value.grad)
                                self.assertTrue(torch.isfinite(value.grad).all())
                                self.assertGreater(value.grad.abs().sum().item(), 0.)
                            if frozen:
                                self.assertTrue(all(p.grad is None for p in model.decoder.parameters()))
                            runs.append((
                                {k: v.detach().clone() for k, v in result.metrics.items()},
                                [(o.geometry_raw.detach().clone(), o.eos_logits.detach().clone())
                                 for o in outputs],
                                [v.grad.detach().clone() for v in tracked],
                                {k: p.grad.detach().clone() if p.grad is not None else None
                                 for k, p in model.named_parameters()},
                                (before, torch.get_rng_state().clone(), cuda_before,
                                 torch.cuda.get_rng_state().clone() if device == "cuda" else None)))
                    finally:
                        handle.remove()
                a, b = runs
                # Forward uses the same FP32 operands. The shared masked
                # position node can change the order of gradient additions
                # at the original bank; do not require identical low bits.
                forward_tol = (dict(rtol=0., atol=0.) if device == "cpu" else
                               dict(rtol=2e-4, atol=2e-6))
                grad_tol = dict(rtol=.02 if amp == "bf16" else 5e-4,
                                atol=2e-5 if amp == "bf16" else 3e-6)
                for k in a[0]:
                    torch.testing.assert_close(a[0][k], b[0][k], **forward_tol, msg=k)
                for pair_a, pair_b in zip(a[1], b[1]):
                    for x, y in zip(pair_a, pair_b):
                        torch.testing.assert_close(x, y, **forward_tol)
                for x, y in zip(a[2], b[2]):
                    torch.testing.assert_close(x, y, **grad_tol)
                for k, x in a[3].items():
                    y = b[3][k]
                    self.assertEqual(x is None, y is None, k)
                    if x is not None:
                        self.assertTrue(torch.isfinite(y).all(), k)
                        torch.testing.assert_close(x, y, **grad_tol, msg=k)
                for x, y in zip(a[4], b[4]):
                    self.assertEqual(x is None, y is None)
                    if x is not None:
                        self.assertTrue(torch.equal(x, y))

    def test_fixed_memory_key_layout_mixed_empty_and_disabled_geometry(self):
        """The dummy SDPA key never becomes a real spatial edge."""
        from rgformer import decoder as implementation

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for spatial in (False, True):
                with self.subTest(device=device, spatial=spatial):
                    cfg = deepcopy(self.cfg["model"])
                    cfg["decoder"]["cross_attention"]["spatial_bias"] = spatial
                    torch.manual_seed(15903)
                    dec = Decoder(cfg).to(device).eval()
                    base = banks(cfg, device)
                    # The second observation bank is wholly empty; the first
                    # is padded. Structure uses an independently padded bank.
                    base.structure.mask[0, -1] = False
                    def poisoned(bank):
                        return MemoryBank(
                            bank.features.detach().masked_fill(
                                ~bank.mask[..., None], float("nan")).requires_grad_(),
                            bank.xyz.detach().masked_fill(
                                ~bank.mask[..., None], float("nan")).requires_grad_(),
                            bank.mask)
                    originals = MemoryBanks(poisoned(base.observation), poisoned(base.structure))
                    results = []
                    for shared in (False, True):
                        dec.zero_grad(set_to_none=True)
                        fresh = MemoryBanks(*(
                            MemoryBank(bank.features.detach().clone().requires_grad_(),
                                       bank.xyz.detach().clone().requires_grad_(),
                                       bank.mask) for bank in originals))
                        mem = dec.prepare_memory(fresh)
                        for bank, layout in ((mem.observation, mem.observation_keys),
                                             (mem.structure, mem.structure_keys)):
                            expected = bank.mask.clone()
                            expected[:, 0] |= ~bank.mask.any(-1)
                            self.assertTrue(torch.equal(layout.has_key, bank.mask.any(-1)))
                            self.assertTrue(torch.equal(layout.safe_keys, expected))
                            if spatial:
                                self.assertTrue(layout.positions.requires_grad)
                                self.assertTrue(torch.isfinite(layout.positions).all())
                                self.assertTrue((layout.positions[~bank.mask] == 0).all())
                            else:
                                self.assertIsNone(layout.positions)
                        if not shared:
                            mem = mem._replace(observation_keys=None, structure_keys=None)
                        state = dec.init_decode_state(mem)
                        prev = None
                        outputs = []
                        guard = (patch.object(implementation, "prepare_attention_keys",
                                              side_effect=AssertionError("unexpected layout rebuild"))
                                 if shared else nullcontext())
                        with guard:
                            for _ in range(4):
                                out, state = dec(mem, state, prev, query_chunk=1,
                                                 use_checkpoint=True)
                                outputs.append(out)
                                prev = synthetic_plates()
                                prev = Plate(prev.center.to(device), prev.rotation.to(device),
                                             prev.extent.to(device), prev.thickness.to(device))
                            objective = sum(out.square().mean() for out in outputs)
                            objective.backward()
                        self.assertTrue(all(torch.isfinite(out).all() for out in outputs))
                        grads = []
                        for bank in fresh:
                            for value in (bank.features, bank.xyz):
                                g = value.grad
                                if value is bank.xyz and not spatial:
                                    self.assertIsNone(g)
                                else:
                                    self.assertIsNotNone(g)
                                    self.assertTrue(torch.isfinite(g).all())
                                    self.assertTrue((g[~bank.mask] == 0).all())
                                    self.assertGreater(g[bank.mask].abs().sum().item(), 0.)
                                grads.append(None if g is None else g.clone())
                        results.append(([out.detach().clone() for out in outputs], grads))
                    for x, y in zip(results[0][0], results[1][0]):
                        torch.testing.assert_close(x, y, rtol=0., atol=0.)
                    for x, y in zip(results[0][1], results[1][1]):
                        self.assertEqual(x is None, y is None)
                        if x is not None:
                            torch.testing.assert_close(x, y, rtol=5e-4, atol=2e-6)
                    # Inference must use the same shared layout, no gradient
                    # or rematerialization even when the flag is supplied.
                    with torch.inference_mode():
                        mem = dec.prepare_memory(originals)
                        state = dec.init_decode_state(mem)
                        with patch.object(implementation, "prepare_attention_keys",
                                          side_effect=AssertionError("inference layout rebuild")):
                            out, _ = dec(mem, state, None, query_chunk=1, use_checkpoint=True)
                        self.assertFalse(out.requires_grad)
                        torch.testing.assert_close(out, results[1][0][0], rtol=2e-5, atol=2e-6)

    def test_shared_fixed_projection_inputs_in_formal_supervision(self):
        """Share only the bank input, retaining learned K/V and the full graph."""
        from rgformer import decoder as implementation
        from rgformer import model as model_implementation
        from rgformer.memory import Memory
        from rgformer.losses import sample_training_loss

        cases = [("cpu", "fp32", False, False),
                 ("cpu", "bf16", False, False),
                 ("cpu", "bf16", True, False),
                 ("cpu", "bf16", True, True)]
        if torch.cuda.is_available():
            cases.append(("cuda", "fp32", True, False))
            if torch.cuda.is_bf16_supported():
                cases.extend([("cuda", "bf16", True, False),
                              ("cuda", "bf16", True, True)])
        for device, amp, cp, frozen in cases:
            with self.subTest(device=device, amp=amp, cp=cp, frozen=frozen):
                torch.manual_seed(16001)
                model = self.model(device, cp=cp).train()
                if frozen:
                    model.decoder.requires_grad_(False).eval()
                xyz, mask = self.inputs(device)
                xyz, mask = xyz[:1], mask[:1]
                n = 3
                center = xyz.new_zeros((n, 3))
                center[:, 0] = torch.linspace(-.6, .6, n, device=device)
                target = Plate(center, torch.eye(3, device=device).repeat(n, 1, 1),
                               center.new_tensor([.7, .3]).repeat(n, 1),
                               center.new_full((n, 1), .05))
                production = model.decoder.prepare_memory
                results = []
                for shared in (False, True):
                    model.zero_grad(set_to_none=True)
                    torch.manual_seed(16002)
                    inputs, masked, memories, outputs = [], [], [], []
                    prepare_features = implementation.prepare_attention_features

                    def record_features(features, mask):
                        out = prepare_features(features, mask)
                        masked.append((features, out))
                        return out

                    def capture(banks, *, use_checkpoint=False,
                                observation_keys=None, observation_features=None):
                        if shared:
                            mem = production(banks, use_checkpoint=use_checkpoint,
                                             observation_keys=observation_keys,
                                             observation_features=observation_features)
                        else:
                            # v4.1.159: each layer independently masks both
                            # original feature banks, with the same key layouts.
                            mem = Memory(
                                banks.observation, banks.structure,
                                tuple(layer.project_memory(banks, use_checkpoint=use_checkpoint)
                                      for layer in model.decoder.layers),
                                observation_keys if observation_keys is not None else
                                implementation.prepare_attention_keys(
                                    banks.observation.xyz, banks.observation.mask,
                                    spatial_bias=model.decoder.spatial_bias),
                                implementation.prepare_attention_keys(
                                    banks.structure.xyz, banks.structure.mask,
                                    spatial_bias=model.decoder.spatial_bias))
                        for bank in (mem.observation, mem.structure):
                            bank.features.retain_grad()
                        mem.structure.xyz.retain_grad()
                        memories.append(mem)
                        return mem

                    def observe(module, args):
                        # Hold the object, not only a pointer that can be
                        # reused by the allocator after a transient dies.
                        inputs.append((module, args[0]))

                    handles = [model.prediction_heads.register_forward_hook(
                        lambda _m, _i, out: outputs.append(out))]
                    for layer in model.decoder.layers:
                        for branch in (layer.structure_read, layer.observation_read):
                            for projection in (branch.attention.k, branch.attention.v):
                                handles.append(projection.register_forward_pre_hook(observe))
                    try:
                        with (patch.object(implementation, "prepare_attention_features",
                                           record_features),
                              patch.object(model_implementation, "prepare_attention_features",
                                           record_features),
                              patch.object(model.decoder, "prepare_memory", capture)):
                            result = sample_training_loss(
                                model, xyz, mask, target, amp=amp, h0=.05,
                                effective_loss=self.cfg["loss"])
                            layers = len(model.decoder.layers)
                            self.assertEqual(len(memories), 1)
                            self.assertEqual(len(outputs), n + 1)
                            self.assertEqual(len(inputs), 4 * layers)
                            self.assertEqual(len({id(module) for module, _ in inputs}),
                                             4 * layers)
                            mem = memories[0]
                            if shared:
                                self.assertEqual(len(masked), 2)
                                self.assertIs(masked[0][0], mem.observation.features)
                                self.assertIs(masked[1][0], mem.structure.features)
                                for i, (_, x) in enumerate(inputs):
                                    self.assertIs(x, masked[1 if i % 4 < 2 else 0][1])
                            else:
                                # EC-164 prepares one Observation input for Structure,
                                # but this independent Decoder reference deliberately
                                # does not consume it.
                                self.assertEqual(len(masked), 1)
                                self.assertIs(masked[0][0], mem.observation.features)
                                self.assertEqual(len({id(x) for _, x in inputs}), 2 * layers)
                                self.assertTrue(all(x is not masked[0][1] for _, x in inputs))
                            outputs[0].geometry_raw.retain_grad()
                            tracked = (mem.observation.features, mem.structure.features,
                                       mem.structure.xyz, outputs[0].geometry_raw)
                            kv_values = tuple(t for kv in mem.layer_kv
                                              for t in (*kv.structure, *kv.observation))
                            for value in kv_values:
                                value.retain_grad()
                            before_rng = torch.get_rng_state().clone()
                            result.loss.backward()
                            if shared:
                                # Replays use exactly the same sanitized objects.
                                self.assertEqual(len(masked), 2)
                                for module, x in inputs:
                                    self.assertIs(x, next(first for m, first in
                                                          inputs[:4 * layers] if m is module))
                            for value in (*tracked, *kv_values):
                                self.assertIsNotNone(value.grad)
                                self.assertTrue(torch.isfinite(value.grad).all())
                                self.assertGreater(value.grad.abs().sum().item(), 0.)
                            if frozen:
                                self.assertTrue(all(p.grad is None
                                                    for p in model.decoder.parameters()))
                            results.append((
                                {k: v.detach().clone() for k, v in result.metrics.items()},
                                [(o.geometry_raw.detach().clone(), o.eos_logits.detach().clone())
                                 for o in outputs],
                                [v.detach().clone() for v in kv_values],
                                [v.grad.detach().clone() for v in (*tracked, *kv_values)],
                                {k: p.grad.detach().clone() if p.grad is not None else None
                                 for k, p in model.named_parameters()},
                                (before_rng, torch.get_rng_state().clone())))
                    finally:
                        for handle in handles:
                            handle.remove()
                a, b = results
                forward_tol = (dict(rtol=0., atol=0.) if device == "cpu" else
                               dict(rtol=2e-4, atol=2e-6))
                grad_tol = dict(rtol=.02 if amp == "bf16" else 5e-4,
                                atol=2e-5 if amp == "bf16" else 3e-6)
                for key in a[0]:
                    torch.testing.assert_close(a[0][key], b[0][key], **forward_tol)
                for left, right in zip(a[1], b[1]):
                    for x, y in zip(left, right):
                        torch.testing.assert_close(x, y, **forward_tol)
                for x, y in zip(a[2], b[2]):
                    torch.testing.assert_close(x, y, **forward_tol)
                for x, y in zip(a[3], b[3]):
                    torch.testing.assert_close(x, y, **grad_tol)
                for key, x in a[4].items():
                    y = b[4][key]
                    self.assertEqual(x is None, y is None, key)
                    if x is not None:
                        self.assertTrue(torch.isfinite(y).all(), key)
                        torch.testing.assert_close(x, y, **grad_tol, msg=key)
                for x, y in zip(a[5], b[5]):
                    self.assertTrue(torch.equal(x, y))

    def test_shared_fixed_projection_inputs_padding_and_frozen_paths(self):
        """Pre-mask and post-mask remain necessary, including empty banks."""
        from rgformer import decoder as implementation

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for bf16 in (False, True):
                if device == "cuda" and bf16 and not torch.cuda.is_bf16_supported():
                    continue
                for features_grad, weights_grad in ((True, True), (False, True),
                                                     (True, False), (False, False)):
                    with self.subTest(device=device, bf16=bf16, features_grad=features_grad,
                                      weights_grad=weights_grad):
                        torch.manual_seed(16003)
                        dec = Decoder(self.cfg["model"]).to(device).eval()
                        base = banks(self.cfg["model"], device)
                        base.structure.mask[0, -1] = False
                        for layer in dec.layers:
                            for read in (layer.structure_read, layer.observation_read):
                                for proj in (read.attention.k, read.attention.v):
                                    proj.requires_grad_(weights_grad)
                        results = []
                        for shared in (False, True):
                            dec.zero_grad(set_to_none=True)
                            fresh = MemoryBanks(*(
                                MemoryBank(bank.features.detach().clone().masked_fill(
                                    ~bank.mask[..., None], float("nan")).requires_grad_(features_grad),
                                    bank.xyz.detach(), bank.mask)
                                for bank in base))
                            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                if shared:
                                    mem = dec.prepare_memory(fresh, use_checkpoint=True)
                                    projections = mem.layer_kv
                                else:
                                    projections = tuple(layer.project_memory(
                                        fresh, use_checkpoint=True) for layer in dec.layers)
                            values = []
                            for kv in projections:
                                for bank, pair in ((fresh.structure, kv.structure),
                                                   (fresh.observation, kv.observation)):
                                    for x in pair:
                                        self.assertTrue(torch.isfinite(x).all())
                                        self.assertTrue((x.masked_select(
                                            ~bank.mask[:, None, :, None]) == 0).all())
                                        self.assertEqual(x.requires_grad, features_grad or weights_grad)
                                        values.append(x)
                            if features_grad or weights_grad:
                                sum(x.float().square().mean() for x in values).backward()
                            grads = []
                            for bank in fresh:
                                g = bank.features.grad
                                self.assertEqual(g is not None, features_grad)
                                if g is not None:
                                    self.assertTrue(torch.isfinite(g).all())
                                    self.assertTrue((g[~bank.mask] == 0).all())
                                    self.assertGreater(g[bank.mask].abs().sum().item(), 0.)
                                grads.append(None if g is None else g.clone())
                            param_grads = {name: p.grad.clone() if p.grad is not None else None
                                           for name, p in dec.named_parameters()}
                            results.append(([x.detach().clone() for x in values], grads, param_grads))
                        for x, y in zip(results[0][0], results[1][0]):
                            torch.testing.assert_close(x, y, rtol=0., atol=0.)
                        tol = dict(rtol=.02 if bf16 else 5e-4, atol=2e-5 if bf16 else 2e-6)
                        for x, y in zip(results[0][1], results[1][1]):
                            self.assertEqual(x is None, y is None)
                            if x is not None:
                                torch.testing.assert_close(x, y, **tol)
                        for key, x in results[0][2].items():
                            y = results[1][2][key]
                            self.assertEqual(x is None, y is None, key)
                            if x is not None:
                                self.assertTrue(torch.isfinite(y).all(), key)
                                torch.testing.assert_close(x, y, **tol, msg=key)
                        # Inference retains no prepared tensors in Memory and
                        # keeps the same projections even with checkpoint flag.
                        with torch.inference_mode(), torch.autocast(
                                device, dtype=torch.bfloat16, enabled=bf16):
                            mem = dec.prepare_memory(fresh, use_checkpoint=True)
                            self.assertIs(mem.observation, fresh.observation)
                            self.assertIs(mem.structure, fresh.structure)
                            for x, y in zip((t for kv in mem.layer_kv for t in
                                             (*kv.structure, *kv.observation)), results[1][0]):
                                self.assertFalse(x.requires_grad)
                                torch.testing.assert_close(x, y, rtol=0., atol=0.)
            # One layer keeps its ordinary per-projection masking; no
            # redundant shared input allocation for an unshared consumer.
            cfg = deepcopy(self.cfg["model"])
            cfg["decoder"]["layers"] = 1
            single = Decoder(cfg).to(device)
            with (torch.inference_mode(),
                  patch.object(implementation, "prepare_attention_features",
                               side_effect=AssertionError("unnecessary shared input"))):
                mem = single.prepare_memory(banks(cfg, device))
                self.assertEqual(len(mem.layer_kv), 1)

    def test_fixed_memory_projection_checkpoint_formal_supervision(self):
        """The new frame changes saved activations, not fixed memory semantics."""
        from rgformer import attention as implementation
        from rgformer.losses import sample_training_loss
        from torch.utils.checkpoint import checkpoint

        cases = [("cpu", "fp32", False), ("cpu", "bf16", False),
                 ("cpu", "bf16", True)]
        if torch.cuda.is_available():
            cases.append(("cuda", "fp32", False))
            if torch.cuda.is_bf16_supported():
                cases.extend([("cuda", "bf16", False), ("cuda", "bf16", True)])
        n = 4
        for device, amp, frozen in cases:
            with self.subTest(device=device, amp=amp, frozen=frozen):
                torch.manual_seed(11501)
                m = self.model(device, cp=True).train()
                if frozen:
                    m.decoder.requires_grad_(False).eval()
                xyz, mask = self.inputs(device)
                xyz, mask = xyz[:1], mask[:1]
                center = torch.zeros(n, 3, device=device)
                center[:, 0] = torch.linspace(-.75, .75, n, device=device)
                target = Plate(center, torch.eye(3, device=device).repeat(n, 1, 1),
                               center.new_tensor([.7, .3]).repeat(n, 1),
                               center.new_full((n, 1), .05))
                runs = []
                for replay in (False, True):
                    m.zero_grad(set_to_none=True)
                    torch.manual_seed(11502)
                    frames, calls, memories, outputs = [], [], [], []
                    prepare = m.decoder.prepare_memory

                    def observe(fn, *args, **kwargs):
                        if getattr(fn, "__name__", "") in ("_project_prepared_kv",):
                            frames.append(fn)
                            self.assertEqual(len(args), 2)
                            self.assertIsInstance(args[0], torch.Tensor)
                            self.assertEqual(args[1].dtype, torch.bool)
                            self.assertFalse(kwargs["use_reentrant"])
                            self.assertTrue(kwargs["preserve_rng_state"])
                            if not replay:
                                return fn(*args)
                        return checkpoint(fn, *args, **kwargs)

                    def capture_memory(*args, **kwargs):
                        mem = prepare(*args, **kwargs)
                        memories.append(mem)
                        for bank in (mem.observation, mem.structure):
                            bank.features.retain_grad()
                        for kv in mem.layer_kv:
                            for t in (*kv.structure, *kv.observation):
                                t.retain_grad()
                        return mem

                    def capture_output(_module, _inputs, output):
                        outputs.append(output)

                    handles = [m.prediction_heads.register_forward_hook(capture_output)]
                    for layer in m.decoder.layers:
                        for read in (layer.structure_read, layer.observation_read):
                            for projection in (read.attention.k, read.attention.v):
                                handles.append(projection.register_forward_pre_hook(
                                    lambda module, _args: calls.append(module)))
                    try:
                        with (patch.object(implementation, "checkpoint", observe),
                              patch.object(m.decoder, "prepare_memory", capture_memory)):
                            result = sample_training_loss(
                                m, xyz, mask, target, amp=amp, h0=.05,
                                effective_loss=self.cfg["loss"])
                            layers = len(m.decoder.layers)
                            self.assertEqual(len(frames), 2 * layers)
                            self.assertEqual(len(calls), 4 * layers)
                            self.assertEqual(len(set(calls)), len(calls))
                            self.assertEqual(len(memories), 1)
                            self.assertEqual(len(outputs), n + 1)
                            mem = memories[0]
                            live = [mem.observation.features, mem.structure.features]
                            for kv in mem.layer_kv:
                                live.extend((*kv.structure, *kv.observation))
                            before = [t.detach().clone() for t in live]
                            rng_before = torch.get_rng_state().clone()
                            cuda_before = (torch.cuda.get_rng_state().clone()
                                           if device == "cuda" else None)
                            result.loss.backward()
                            # Backward only rematerializes projection internals,
                            # never a new Memory or a new candidate plate.
                            self.assertEqual(len(frames), 2 * layers)
                            self.assertEqual(len(memories), 1)
                            self.assertEqual(len(outputs), n + 1)
                            if replay:
                                self.assertGreater(len(calls), 4 * layers)
                                for module in set(calls):
                                    self.assertGreaterEqual(calls.count(module), 2)
                            else:
                                self.assertEqual(len(calls), 4 * layers)
                            for t, original in zip(live, before):
                                torch.testing.assert_close(t, original, rtol=0., atol=0.)
                                self.assertIsNotNone(t.grad)
                                self.assertTrue(torch.isfinite(t.grad).all())
                                self.assertGreater(t.grad.abs().sum().item(), 0.)
                    finally:
                        for handle in handles:
                            handle.remove()
                    if frozen:
                        self.assertTrue(all(p.grad is None for p in m.decoder.parameters()))
                    else:
                        self.assertTrue(all(p.grad is not None
                                            for layer in m.decoder.layers
                                            for read in (layer.structure_read,
                                                         layer.observation_read)
                                            for module in (read.attention.k,
                                                           read.attention.v)
                                            for p in module.parameters()))
                    runs.append((
                        {k: v.detach().clone() for k, v in result.metrics.items()},
                        before, [t.grad.detach().clone() for t in live],
                        [(o.geometry_raw.detach().clone(), o.eos_logits.detach().clone())
                         for o in outputs],
                        {k: p.grad.detach().clone() if p.grad is not None else None
                         for k, p in m.named_parameters()},
                        (rng_before, torch.get_rng_state().clone(), cuda_before,
                         torch.cuda.get_rng_state().clone() if device == "cuda" else None)))
                a, b = runs
                tol = (dict(rtol=0., atol=0.) if device == "cpu" else
                       dict(rtol=.02 if amp == "bf16" else 4e-4,
                            atol=2e-5 if amp == "bf16" else 5e-6))
                for key in a[0]:
                    torch.testing.assert_close(a[0][key], b[0][key], **tol, msg=key)
                for left, right in ((a[1], b[1]), (a[2], b[2])):
                    for x, y in zip(left, right):
                        torch.testing.assert_close(x, y, **tol)
                for old, new in zip(a[3], b[3]):
                    for x, y in zip(old, new):
                        torch.testing.assert_close(x, y, **tol)
                for key, x in a[4].items():
                    y = b[4][key]
                    self.assertEqual(x is None, y is None, key)
                    if x is not None:
                        self.assertTrue(torch.isfinite(y).all(), key)
                        torch.testing.assert_close(x, y, **tol, msg=key)
                for x, y in zip(a[5], b[5]):
                    self.assertEqual(x is None, y is None)
                    if x is not None:
                        self.assertTrue(torch.equal(x, y))

    def test_fixed_memory_projection_checkpoint_parameter_only_and_skip(self):
        from rgformer import attention as implementation
        from torch.utils.checkpoint import checkpoint

        cfg = self.cfg["model"]["decoder"]
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for bf16 in (False, True):
                if device == "cuda" and bf16 and not torch.cuda.is_bf16_supported():
                    continue
                with self.subTest(device=device, bf16=bf16):
                    read = MemoryRead(cfg["dim"], 9, cfg).to(device)
                    # Valid points mixed with NaN padding and an entirely
                    # empty memory sample. No key coordinate is used by K/V.
                    mask = torch.tensor([[True, False, True], [False] * 3],
                                        device=device)
                    x = torch.randn(2, 3, 9, device=device).masked_fill(
                        ~mask[..., None], float("nan"))
                    bank = MemoryBank(x, x.new_zeros((2, 3, 3)), mask)
                    calls = []

                    def observe(fn, *args, **kwargs):
                        calls.append(fn.__name__)
                        self.assertFalse(args[0].requires_grad)
                        return checkpoint(fn, *args, **kwargs)

                    results = []
                    with patch.object(implementation, "checkpoint", observe):
                        for replay in (False, True):
                            read.zero_grad(set_to_none=True)
                            with torch.autocast(device, dtype=torch.bfloat16,
                                                enabled=bf16):
                                k, v = read.project(bank, use_checkpoint=replay)
                            for t in (k, v):
                                self.assertTrue(torch.isfinite(t).all())
                                self.assertEqual(t.masked_select(
                                    (~mask)[:, None, :, None]).count_nonzero().item(), 0)
                            (k.float().square().mean() + v.float().square().mean()).backward()
                            results.append(((k.detach().clone(), v.detach().clone()),
                                            {name: p.grad.clone() if p.grad is not None
                                             else None for name, p in read.named_parameters()}))
                    self.assertEqual(calls, ["_project_prepared_kv"])
                    for a, b in zip(results[0][0], results[1][0]):
                        torch.testing.assert_close(a, b, rtol=0., atol=0.)
                    for name, a in results[0][1].items():
                        b = results[1][1][name]
                        self.assertEqual(a is None, b is None)
                        if a is not None:
                            self.assertTrue(torch.isfinite(b).all())
                            torch.testing.assert_close(a, b, rtol=0., atol=0.)
                    with patch.object(implementation, "checkpoint",
                                      side_effect=AssertionError("unneeded projection checkpoint")):
                        for guard in (torch.no_grad, torch.inference_mode):
                            with guard():
                                a = read.project(bank, use_checkpoint=True)
                                b = read.project(bank, use_checkpoint=False)
                                for left, right in zip(a, b):
                                    torch.testing.assert_close(left, right, rtol=0., atol=0.)
                        read.project(bank, use_checkpoint=False)
                        # Other trainable query/output/reference parameters
                        # cannot create a graph in these frozen projections.
                        read.attention.k.requires_grad_(False)
                        read.attention.v.requires_grad_(False)
                        self.assertTrue(any(p.requires_grad for p in read.parameters()))
                        self.assertTrue(all(not t.requires_grad for t in
                                            read.project(bank, use_checkpoint=True)))

    def test_decoder_endpoint_checkpoint_preserves_formal_multiplate_gradients(self):
        from rgformer import decoder as implementation
        from rgformer.losses import sample_training_loss
        from torch.utils.checkpoint import checkpoint

        # Keep every pre-existing checkpoint unchanged. Bypass only the
        # two new endpoint frames to reproduce the original policy.
        self.cfg["model"]["prediction_heads"]["dropout"] = .1
        cases = [("cpu", "fp32", False), ("cpu", "bf16", False),
                 ("cpu", "bf16", True)]
        if torch.cuda.is_available():
            cases.append(("cuda", "fp32", False))
            if torch.cuda.is_bf16_supported():
                cases.extend([("cuda", "bf16", False), ("cuda", "bf16", True)])
        n = 5
        for device, amp, frozen in cases:
            with self.subTest(device=device, amp=amp, frozen=frozen):
                torch.manual_seed(11411)
                m = self.model(device, cp=True).train()
                if frozen:
                    m.decoder.requires_grad_(False).eval()
                    m.prediction_heads.requires_grad_(False).eval()
                xyz, mask = self.inputs(device)
                xyz, mask = xyz[:1], mask[:1]
                center = torch.zeros(n, 3, device=device)
                center[:, 0] = torch.linspace(-.8, .8, n, device=device)
                target = Plate(center, torch.eye(3, device=device).repeat(n, 1, 1),
                               center.new_tensor([.8, .35]).repeat(n, 1),
                               center.new_full((n, 1), .05))
                runs = []
                for replay in (False, True):
                    m.zero_grad(set_to_none=True)
                    torch.manual_seed(11412)
                    frames, history_calls, head_calls, outputs = [], [], [], []

                    def observe(fn, *args, **kwargs):
                        name = getattr(fn, "__name__", "")
                        if name in ("_encode_fields", "_predict_raw"):
                            frames.append(name)
                            self.assertFalse(kwargs["use_reentrant"])
                            self.assertTrue(kwargs["preserve_rng_state"])
                            self.assertTrue(all(isinstance(x, torch.Tensor) for x in args))
                            if name == "_encode_fields":
                                self.assertEqual(len(args), 4)
                                self.assertTrue(all(x.dtype == torch.float32 for x in args))
                                self.assertTrue(any(x.requires_grad for x in args))
                            else:
                                self.assertEqual(len(args), 1)
                            if not replay:
                                return fn(*args)
                        return checkpoint(fn, *args, **kwargs)

                    def capture(_module, _inputs, output):
                        outputs.append(output)
                        output.geometry_raw.retain_grad()

                    handles = [
                        m.decoder.history_encoder.corners.register_forward_pre_hook(
                            lambda *_: history_calls.append(1)),
                        m.prediction_heads.shared.register_forward_pre_hook(
                            lambda *_: head_calls.append(1)),
                        m.prediction_heads.register_forward_hook(capture),
                    ]
                    try:
                        with patch.object(implementation, "checkpoint", observe):
                            result = sample_training_loss(
                                m, xyz, mask, target, amp=amp, h0=.05,
                                effective_loss=self.cfg["loss"])
                            self.assertEqual(frames.count("_encode_fields"), n)
                            self.assertEqual(frames.count("_predict_raw"), n+1)
                            self.assertEqual((len(history_calls), len(head_calls)), (n, n+1))
                            self.assertEqual(len(outputs), n+1)
                            # Independent later-only VJP verifies a live
                            # path from terminal EOS to the first ADD.
                            first, = torch.autograd.grad(outputs[-1].eos_logits.sum(),
                                                         outputs[0].geometry_raw,
                                                         retain_graph=True)
                            self.assertTrue(torch.isfinite(first).all())
                            self.assertGreater(first.abs().sum().item(), 0.)
                            # autograd.grad may also populate retain_grad
                            # on the intermediate; clear those test-only
                            # values before the actual formal backward.
                            for out in outputs:
                                out.geometry_raw.grad = None
                            rng_before = torch.get_rng_state().clone()
                            cuda_before = (torch.cuda.get_rng_state().clone()
                                           if device == "cuda" else None)
                            result.loss.backward()
                            if replay:
                                self.assertGreater(len(history_calls), n)
                                self.assertGreater(len(head_calls), n+1)
                            else:
                                self.assertEqual((len(history_calls), len(head_calls)), (n, n+1))
                    finally:
                        for handle in handles:
                            handle.remove()
                    self.assertEqual(len(outputs), n+1)  # replay is not a new decode
                    self.assertIsNone(outputs[-1].geometry_raw.grad)
                    for out in outputs[:-1]:
                        self.assertIsNotNone(out.geometry_raw.grad)
                        self.assertTrue(torch.isfinite(out.geometry_raw.grad).all())
                    if frozen:
                        self.assertTrue(all(p.grad is None for p in m.decoder.parameters()))
                        self.assertTrue(all(p.grad is None for p in m.prediction_heads.parameters()))
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                        for p in m.structure_encoder.parameters()))
                    runs.append((
                        {k: v.detach().clone() for k, v in result.metrics.items()},
                        [(o.geometry_raw.detach().clone(), o.eos_logits.detach().clone(),
                          *(v.detach().clone() for v in o.plate.as_dict().values()))
                         for o in outputs],
                        first.detach().clone(),
                        [o.geometry_raw.grad.detach().clone() for o in outputs[:-1]],
                        {k: p.grad.detach().clone() if p.grad is not None else None
                         for k, p in m.named_parameters()},
                        (rng_before, torch.get_rng_state().clone(), cuda_before,
                         torch.cuda.get_rng_state().clone() if device == "cuda" else None)))
                a, b = runs
                tol = (dict(rtol=0., atol=0.) if device == "cpu" else
                       dict(rtol=.02 if amp == "bf16" else 4e-4,
                            atol=2e-5 if amp == "bf16" else 5e-6))
                for key in a[0]:
                    torch.testing.assert_close(a[0][key], b[0][key], **tol, msg=key)
                for old, new in zip(a[1], b[1]):
                    for x, y in zip(old, new):
                        torch.testing.assert_close(x, y, **tol)
                torch.testing.assert_close(a[2], b[2], **tol)
                for x, y in zip(a[3], b[3]):
                    torch.testing.assert_close(x, y, **tol)
                for key, x in a[4].items():
                    y = b[4][key]
                    self.assertEqual(x is None, y is None, key)
                    if x is not None:
                        self.assertTrue(torch.isfinite(y).all(), key)
                        torch.testing.assert_close(x, y, **tol, msg=key)
                for x, y in zip(a[5], b[5]):
                    self.assertEqual(x is None, y is None)
                    if x is not None:
                        self.assertTrue(torch.equal(x, y))

    def test_decoder_endpoint_checkpoint_parameter_only_and_no_grad(self):
        from rgformer import decoder as implementation
        from torch.utils.checkpoint import checkpoint

        # A live parameter gradient does not require a live input.
        m = self.model(cp=True).train()
        encoder, heads = m.decoder.history_encoder, m.prediction_heads
        plate = synthetic_plates()
        self.assertFalse(any(x.requires_grad for x in plate.as_dict().values()))
        calls = []

        def observe(fn, *args, **kwargs):
            calls.append(fn.__name__)
            self.assertTrue(all(not x.requires_grad for x in args))
            return checkpoint(fn, *args, **kwargs)

        with patch.object(implementation, "checkpoint", observe):
            feature = encoder(plate, use_checkpoint=True)
            out = heads(feature.detach(), use_checkpoint=True)
            (feature.square().mean() + out.geometry_raw.square().mean()
             + out.eos_logits.mean()).backward()
        self.assertEqual(calls, ["_encode_fields", "_predict_raw"])
        for module in (encoder, heads):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                for p in module.parameters()))
            self.assertTrue(all(torch.isfinite(p.grad).all()
                                for p in module.parameters() if p.grad is not None))

        # No inference replay, disabled option or useless frame for an
        # entirely frozen endpoint with detached inputs.
        m.eval()
        feature = feature.detach()
        with patch.object(implementation, "checkpoint",
                          side_effect=AssertionError("unexpected endpoint checkpoint")):
            for guard in (torch.no_grad, torch.inference_mode):
                with guard():
                    a = encoder(plate, use_checkpoint=True)
                    b = heads(feature, use_checkpoint=True)
                    torch.testing.assert_close(a, encoder(plate), rtol=0., atol=0.)
                    torch.testing.assert_close(b.geometry_raw,
                                               heads(feature).geometry_raw, rtol=0., atol=0.)
            encoder(plate, use_checkpoint=False)
            heads(feature, use_checkpoint=False)
            encoder.requires_grad_(False)
            heads.requires_grad_(False)
            self.assertFalse(encoder(plate, use_checkpoint=True).requires_grad)
            self.assertFalse(heads(feature, use_checkpoint=True).geometry_raw.requires_grad)

    def test_shared_history_relation_checkpoint_full_sequence(self):
        from rgformer import decoder as implementation
        from torch.utils.checkpoint import checkpoint

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append(True)
            for bf16 in modes:
                for frozen in (False, True):
                    with self.subTest(device=device, bf16=bf16, frozen=frozen):
                        torch.manual_seed(10303)
                        model = self.model(device, cp=True).train()
                        if frozen:
                            model.decoder.requires_grad_(False).eval()
                        xyz, mask = self.inputs(device)
                        states = []
                        for rematerialize in (False, True):
                            model.zero_grad(set_to_none=True)
                            torch.manual_seed(10304)
                            calls, replay = [], []
                            original_relation = implementation.history_relations

                            def relation(c, n):
                                replay.append((c.shape[1], c.requires_grad, n.requires_grad))
                                return original_relation(c, n)

                            def observe(fn, *args, **kwargs):
                                if fn is relation:
                                    calls.append(args)
                                    self.assertFalse(kwargs["use_reentrant"])
                                    self.assertTrue(kwargs["preserve_rng_state"])
                                    if not rematerialize:
                                        return fn(*args)
                                return checkpoint(fn, *args, **kwargs)

                            with (patch.object(implementation,"history_relations",relation),
                                  patch.object(implementation,"checkpoint",observe)):
                                with torch.autocast(device,dtype=torch.bfloat16,enabled=bf16):
                                    memory = model.encode(xyz, mask)
                                    state = model.init_decode_state(memory)
                                    prev = None
                                    outputs = []
                                    for step in range(7):
                                        out,state = model.decode_step(memory,state,prev)
                                        outputs.append(out)
                                        prev = out.plate
                                    # Latest output alone must train earlier
                                    # accepted geometry, full K/V and both banks.
                                    loss = (outputs[-1].geometry_raw.square().mean()
                                            + outputs[-1].eos_logits.mean())
                                self.assertEqual(len(calls),6)
                                self.assertEqual([c.shape[1] for c,n in calls],list(range(1,7)))
                                self.assertTrue(all(c.requires_grad and n.requires_grad
                                                    for c,n in calls))
                                self.assertEqual([t for t,_,_ in replay],list(range(1,7)))
                                self.assertTrue(all(c.dtype == n.dtype == torch.float32
                                                    for c,n in calls))
                                self.assertEqual(state.next_index,7)
                                torch.testing.assert_close(state.centers,
                                    torch.stack([o.plate.center for o in outputs[:-1]],1))
                                torch.testing.assert_close(state.normals,
                                    torch.stack([o.plate.rotation[:,:,2] for o in outputs[:-1]],1))
                                tracked = [outputs[0].geometry_raw, memory.observation.features,
                                           memory.structure.features, memory.structure.xyz,
                                           *calls[0]]
                                for v in tracked:
                                    v.retain_grad()
                                fwd_rng = torch.get_rng_state().clone()
                                fwd_cuda = (torch.cuda.get_rng_state().clone()
                                            if device=="cuda" else None)
                                loss.backward()
                                if rematerialize:
                                    self.assertEqual(sorted(t for t,_,_ in replay[6:]),
                                                     list(range(1,7)))
                                else:
                                    self.assertEqual(len(replay),6)
                            for v in tracked:
                                self.assertIsNotNone(v.grad)
                                self.assertTrue(torch.isfinite(v.grad).all().item())
                            # Relation heads and the history token provide
                            # different paths from later loss to prior geometry.
                            self.assertGreater(tracked[0].grad[:, :3].abs().sum().item(),0.)
                            self.assertGreater(tracked[0].grad[:, 3:9].abs().sum().item(),0.)
                            self.assertGreater(tracked[-2].grad.abs().sum().item(),0.)
                            self.assertGreater(tracked[-1].grad.abs().sum().item(),0.)
                            self.assertGreater(memory.structure.xyz.grad.abs().sum().item(),0.)
                            states.append((
                                tuple((o.geometry_raw.detach().clone(),
                                       o.eos_logits.detach().clone()) for o in outputs),
                                tuple(v.grad.clone() for v in tracked),
                                {name:(p.grad.clone() if p.grad is not None else None)
                                 for name,p in model.named_parameters()},
                                (fwd_rng,fwd_cuda,torch.get_rng_state().clone(),
                                 torch.cuda.get_rng_state().clone() if device=="cuda" else None)))
                        a,b=states
                        tol=(dict(rtol=0,atol=0) if device=="cpu" else
                             dict(rtol=.02 if bf16 else 3e-4,
                                  atol=2e-5 if bf16 else 5e-6))
                        for pair_a,pair_b in zip(a[0],b[0]):
                            for v,w in zip(pair_a,pair_b):
                                torch.testing.assert_close(v,w,**tol)
                        for v,w in zip(a[1],b[1]):
                            torch.testing.assert_close(v,w,**tol)
                        for name,v in a[2].items():
                            w=b[2][name]
                            self.assertEqual(v is None,w is None,name)
                            if v is not None:
                                self.assertTrue(torch.isfinite(w).all().item(),name)
                                torch.testing.assert_close(v,w,**tol,msg=name)
                        for v,w in zip(a[3],b[3]):
                            self.assertEqual(v is None,w is None)
                            if v is not None:
                                self.assertTrue(torch.equal(v,w))
                        if frozen:
                            self.assertTrue(all(p.grad is None for p in model.decoder.parameters()))

    def test_shared_history_relation_checkpoint_skip_paths(self):
        from rgformer import decoder as implementation
        from torch.utils.checkpoint import checkpoint

        for enabled in (False,True):
            cfg=deepcopy(self.cfg["model"])
            cfg["decoder"]["relation_bias"]["enabled"]=enabled
            decoder=Decoder(cfg).eval()
            calls=[]
            original=implementation.history_relations

            def observe(fn,*args,**kwargs):
                if fn is original:
                    calls.append(1)
                return checkpoint(fn,*args,**kwargs)

            with patch.object(implementation,"checkpoint",observe):
                # Fixed non-differentiable geometry still permits parameter
                # gradients in the layer MLPs, but needs no geometry replay.
                memory=decoder.prepare_memory(banks(cfg))
                state=decoder.init_decode_state(memory)
                _,state=decoder(memory,state,None,query_chunk=2,use_checkpoint=True)
                out,state=decoder(memory,state,synthetic_plates(),query_chunk=2,
                                  use_checkpoint=True)
                out.square().mean().backward()
                self.assertEqual(calls,[])
                # No checkpoint, either for layers or shared geometry,
                # in formal inference/no_grad.
                with (torch.no_grad(),patch.object(implementation,"checkpoint",
                            side_effect=AssertionError("checkpoint in no_grad"))):
                    m=decoder.prepare_memory(banks(cfg))
                    st=decoder.init_decode_state(m)
                    _,st=decoder(m,st,None,query_chunk=2,use_checkpoint=True)
                    out,st=decoder(m,st,synthetic_plates(),query_chunk=2,use_checkpoint=True)
                    self.assertTrue(torch.isfinite(out).all().item())
                # With live ADD geometry, a disabled relation branch must
                # not build or checkpoint a relation vector.
                if not enabled:
                    raw=torch.randn(2,12,requires_grad=True)
                    with patch.object(implementation,"history_relations",
                                      side_effect=AssertionError("disabled relation")):
                        out,_=decoder(memory,state,parameterize_plate(raw,1e-6),
                                      query_chunk=2,use_checkpoint=True)
                    torch.autograd.grad(out.square().mean(),raw)

    def test_prediction_head_checkpoint_reverse_policy(self):
        from rgformer import decoder as implementation
        from rgformer._activation_checkpoint import checkpoint_allowed
        from rgformer._precision import sample_autocast
        from torch.utils.checkpoint import checkpoint

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        cfg["model"]["prediction_heads"]["dropout"] = .2
        torch.manual_seed(353)
        heads = RGFormer(cfg["model"], cfg["geometry"]).prediction_heads
        with torch.no_grad():
            heads.eos.last.weight.normal_(std=.03)
        x = torch.randn(2, cfg["model"]["decoder"]["dim"], requires_grad=True)
        for amp in ("fp32", "bf16"):
            for frozen in (False, True):
                # The root training request can reach a frozen eval child.
                heads.train(not frozen).requires_grad_(not frozen)
                cases = []
                for requested in (False, True):
                    torch.manual_seed(354)
                    with patch.object(implementation, "checkpoint", wraps=checkpoint) as replay:
                        with sample_autocast(x, amp):
                            out = heads(x, use_checkpoint=requested)
                        self.assertFalse(torch.is_autocast_enabled(x.device.type))
                        self.assertEqual(out.eos_logits.dtype, torch.float32)
                        rng = torch.get_rng_state().clone()
                        grad, = torch.autograd.grad(out.eos_logits.sum(), x)
                        self.assertEqual(replay.call_count, int(requested))
                        if requested:
                            self.assertFalse(replay.call_args.kwargs["use_reentrant"])
                            self.assertTrue(replay.call_args.kwargs["preserve_rng_state"])
                        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                        self.assertTrue(grad.ne(0).any())
                        cases.append((out.eos_logits.detach(), grad, rng))
                for a, b in zip(*cases):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertTrue(checkpoint_allowed(True))
        self.assertFalse(checkpoint_allowed(False))
        with torch.no_grad(), patch.object(implementation, "checkpoint",
                side_effect=AssertionError("no_grad should not checkpoint")):
            self.assertFalse(checkpoint_allowed(True))
            heads(x, use_checkpoint=True)
        model = self.model(cp=True).eval()
        self.assertFalse(model._checkpoint_enabled("decoder"))
        model.train()
        self.assertTrue(model._checkpoint_enabled("decoder"))

    def test_checkpoint_equivalence(self):
        self._checkpoint_equivalence(freeze_decoder=False)

    def test_checkpoint_equivalence_frozen_decoder(self):
        self._checkpoint_equivalence(freeze_decoder=True)

    def _checkpoint_equivalence(self, freeze_decoder):
        a=self.model()
        b=deepcopy(a)
        r=b.runtime_settings()
        r["checkpoint"]=dict.fromkeys(r["checkpoint"],True)
        b.set_runtime(**r)
        xyz,mask=self.inputs()
        # Frozen Decoder remains differentiable with respect to its inputs.
        if freeze_decoder:
            for m in (a,b):
                m.decoder.requires_grad_(False).eval()
        torch.manual_seed(73)
        loss,_,_,outs_a=self.sequence(a,xyz,mask)
        loss.backward()
        rng_a=torch.random.get_rng_state()
        torch.manual_seed(73)
        loss,_,_,outs_b=self.sequence(b,xyz,mask)
        loss.backward()
        self.assertTrue(torch.equal(rng_a,torch.random.get_rng_state()))
        for u,v in zip(outs_a,outs_b):
            torch.testing.assert_close(u.geometry_raw,v.geometry_raw)
            torch.testing.assert_close(u.eos_logits,v.eos_logits)
        for (name,p),q in zip(a.named_parameters(),b.parameters()):
            self.assertEqual(p.grad is None,q.grad is None,name)
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(),name)
                torch.testing.assert_close(p.grad,q.grad,rtol=8e-4,atol=8e-6,msg=name)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0
                            for p in b.structure_encoder.parameters()))
        if freeze_decoder:
            self.assertTrue(all(p.grad is None for p in b.decoder.parameters()))
        else:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0
                                for p in b.decoder.parameters()))

    def _bf16(self,device):
        model=self.model(device,cp=True)
        xyz,mask=self.inputs(device)
        with torch.autocast(device,dtype=torch.bfloat16):
            loss,mem,states,outs=self.sequence(model,xyz,mask)
        for o in outs:
            self.assertEqual(o.geometry_raw.dtype,torch.float32)
            self.assertEqual(o.eos_logits.dtype,torch.float32)
            self.assertTrue(torch.isfinite(o.geometry_raw).all())
            self.assertTrue(torch.isfinite(o.eos_logits).all())
        self.assertEqual(states[-1].centers.dtype,torch.float32)
        self.assertEqual(states[-1].layers[0].key.dtype,torch.bfloat16)
        self.assertEqual(mem.layer_kv[0].structure[0].dtype,torch.bfloat16)
        loss.backward()
        for name,m in model.parameter_modules():
            grads=[p.grad for p in m.parameters() if p.grad is not None]
            self.assertTrue(grads,name)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads),name)
            self.assertTrue(any(g.abs().sum()>0 for g in grads),name)

    def test_cpu_bf16(self):
        self._bf16("cpu")

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "target CUDA BF16 device unavailable")
    def test_cuda_bf16(self):
        self._bf16("cuda")


if __name__ == "__main__":
    unittest.main()
