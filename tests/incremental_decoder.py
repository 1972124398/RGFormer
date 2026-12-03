"""EC-05: real incremental Decoder math, fixed caches and cross-step gradients."""
from copy import deepcopy
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
import math
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from rgformer.config import load_training_config, MODULE_GROUPS
from rgformer.decoder import (CausalConvUnit, Decoder, HistoryEncoder, HistoryAttention,
                              PredictionHeads, MemoryRead, ChannelGate, history_relations, sinusoidal_position)
from rgformer.geometry import (Plate, history_geometry, parameterize_plate,
                               rotation_6d_to_matrix, spatial_dot3)
from rgformer.components import four_corner_mean, fp32
from rgformer.memory import MemoryBank, MemoryBanks
from rgformer.model import RGFormer

ROOT = Path(__file__).resolve().parents[1]


def _nearest_fp32_fraction(value):
    """Round a finite normal rational reference without binary64 double rounding."""
    # Binary64 locates the nearest FP32 value or its neighbor. Decide
    # distance and midpoint parity using the original exact rational.
    guess = torch.tensor(float(value), dtype=torch.float32)
    candidates = (guess,
                  torch.nextafter(guess, torch.tensor(float("-inf"))),
                  torch.nextafter(guess, torch.tensor(float("inf"))))
    return min(candidates, key=lambda x: (abs(Fraction(x.item()) - value),
                                          x.view(torch.int32).item() & 1))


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
        bias = module.mlp.last.bias.detach().double().requires_grad_()
        ref = 2*x.detach().double()*bias.sigmoid()
        ref.sum().backward()
        torch.testing.assert_close(y,ref.float(),rtol=2e-6,atol=0)
        y.sum().backward()
        torch.testing.assert_close(module.mlp.last.bias.grad,bias.grad.float(),
                                   rtol=3e-6,atol=0)
        self.assertGreater(module.mlp.last.bias.grad[0].item(),0.)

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

    def test_history_corner_mean_finite_and_d4_consistent(self):
        # Actual learned corner affine and history projection. Every encoded
        # value, mathematical mean, max and final token is representable.
        # Ordinary FP32 mean overflows the first lane; in the second lane
        # cyclic orders of [large,1,-large,1] lose different residuals.
        cfg = dict(corner_hidden_dims=[2], hidden_dims=[],
                   activation="identity", dropout=0.0)
        module = HistoryEncoder(2, cfg).eval()
        with torch.no_grad():
            module.corners.first.weight.copy_(
                torch.tensor([[1e29, 0., 0.], [1., 1., 0.]]))
            module.corners.first.bias.copy_(torch.tensor([1e38, 1.]))
            module.history.first.weight.zero_()
            module.history.first.bias.zero_()
            module.history.first.weight[0, 12] = 1e-38
            module.history.first.weight[1, 13] = 1.
        plate = Plate(torch.zeros(1, 3), torch.eye(3)[None],
                      torch.tensor([[2e8, 2e8]]), torch.ones(1, 1))
        results = []
        with torch.no_grad():
            for swap in (False, True):
                for su in (-1, 1):
                    for sv in (-1, 1):
                        u, v = plate.rotation[..., 0], plate.rotation[..., 1]
                        extent = plate.extent
                        if swap:
                            u, v = v, u
                            extent = extent.flip(-1)
                        u, v = u * su, v * sv
                        q = Plate(plate.center, torch.stack(
                            (u, v, torch.cross(u, v, dim=-1)), dim=-1),
                            extent, plate.thickness)
                        fixed, corners = history_geometry(q)
                        encoded = module.corners(corners)
                        self.assertTrue(torch.isfinite(encoded).all())
                        mean_ref = encoded.double().mean(dim=-2).float()
                        self.assertEqual(mean_ref[0, 1].item(), .5)
                        expected = module.history(torch.cat(
                            (fixed, mean_ref, encoded.amax(dim=-2)), dim=-1))
                        actual = module(q)
                        self.assertTrue(torch.isfinite(actual).all())
                        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=0.)
                        results.append(actual)
        for actual in results[1:]:
            torch.testing.assert_close(actual, results[0], rtol=0., atol=0.)

    def test_history_corner_signed_mean_reaches_real_history_projection(self):
        from torch.utils.checkpoint import checkpoint

        # A real two-layer corner MLP with one ReLU detector per physical
        # corner. The actual stored features in cyclic order are
        # [1, -1, 2**-25, 0]: opposite pairs lose the small residual unless
        # their addition tails survive the final pair addition.
        cfg = dict(corner_hidden_dims=[4, 1], hidden_dims=[],
                   activation="relu", dropout=0.)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for bf16 in (False, True):
                if device == "cuda" and bf16 and not torch.cuda.is_bf16_supported():
                    continue
                for swap in (False, True):
                    for su in (-1., 1.):
                        for sv in (-1., 1.):
                            with self.subTest(device=device, bf16=bf16, swap=swap,
                                              su=su, sv=sv):
                                module = HistoryEncoder(1, cfg).to(device)
                                t = 2. ** -25
                                with torch.no_grad():
                                    module.corners.first.weight.copy_(torch.tensor(
                                        [[-1., -1., 0.], [1., -1., 0.],
                                         [1., 1., 0.], [-1., 1., 0.]], device=device))
                                    module.corners.first.bias.fill_(-1.)
                                    module.corners.last.weight.copy_(torch.tensor(
                                        [[1., -1., t, 0.]], device=device))
                                    module.corners.last.bias.zero_()
                                    module.history.first.weight.zero_()
                                    module.history.first.weight[0, 12] = 1.
                                    module.history.first.bias.zero_()
                                eye = torch.eye(3, device=device)[None]
                                u, v = eye[..., 0], eye[..., 1]
                                if swap:
                                    u, v = v, u
                                u, v = u * su, v * sv
                                extent = torch.tensor([[2., 2.]], device=device,
                                                      requires_grad=True)
                                plate = Plate(torch.zeros(1, 3, device=device),
                                              torch.stack((u, v, torch.cross(u, v, dim=-1)),
                                                          dim=-1),
                                              extent, torch.ones(1, 1, device=device))
                                _, corners = history_geometry(plate)
                                stored = module.corners(corners)
                                ref = stored.double().mean(-2).float()
                                self.assertEqual(ref.item(), t / 4)
                                with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                    out = checkpoint(module, plate, use_reentrant=False)
                                torch.testing.assert_close(out.float(), ref,
                                                           rtol=0., atol=0.)
                                out.sum().backward()
                                self.assertEqual(module.history.first.weight.grad[0, 12].item(),
                                                 t / 4)
                                torch.testing.assert_close(
                                    module.corners.last.weight.grad,
                                    torch.full_like(module.corners.last.weight, .25),
                                    rtol=0., atol=0.)
                                self.assertTrue(torch.isfinite(extent.grad).all())
                                with torch.no_grad(), torch.autocast(
                                        device, dtype=torch.bfloat16, enabled=bf16):
                                    torch.testing.assert_close(module(plate), out,
                                                               rtol=0., atol=0.)

    def test_four_corner_mean_vjp_and_no_grad(self):
        # Scale and summation order must not enter the mathematical
        # Jacobian. Include two signs, subnormal features and large g.
        tiny = torch.nextafter(torch.tensor(0.), torch.tensor(1.)).item()
        x = torch.tensor([[[1e38, 2e8, tiny], [1e38, 1., 2*tiny],
                           [1e38, -2e8, 3*tiny], [1e38, 1., 2*tiny]],
                          [[-1e38, -2e8, -tiny], [-1e38, -1., -2*tiny],
                           [-1e38, 2e8, -3*tiny], [-1e38, -1., -2*tiny]]],
                         requires_grad=True)
        g = torch.tensor([[1e38, -4e30, 1e-30], [-1e38, 4e30, -1e-30]])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = four_corner_mean(x)
        self.assertEqual(actual.dtype, torch.float32)
        expected = x.detach().double().mean(dim=-2).float()
        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        with torch.no_grad():
            torch.testing.assert_close(four_corner_mean(x), actual, rtol=0., atol=0.)
        actual.backward(g)
        torch.testing.assert_close(x.grad, (g / 4).unsqueeze(-2).expand_as(x),
                                   rtol=0., atol=0.)
        invalid = x.detach().clone()
        invalid[0, 0, 0] = float("inf")
        self.assertFalse(torch.isfinite(four_corner_mean(invalid)[0, 0]))
        torch.testing.assert_close(four_corner_mean(invalid)[1], expected[1],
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
            fixed, corners = history_geometry(q)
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
        # Its second output uses the previous token and both saturated
        # channels must transmit their mathematically nonzero gradients.
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                cfg = dict(self.dec["causal_conv"], kernel_size=2, dilation=1,
                           groups="depthwise", pointwise_hidden_dims=[],
                           activation="tanh", dropout=0.)
                unit = CausalConvUnit(2, cfg)
                with torch.no_grad():
                    unit.conv.weight.copy_(torch.tensor([[[1., 0.]], [[1., 0.]]]))
                    unit.conv.bias.copy_(torch.tensor([3., -12.]))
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
                e = torch.exp(-2.0 * stored.double().abs())
                expected = (g.flatten().double() * 4.0 * e / (1.0 + e).square()).to(y.dtype)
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
        # causal-conv input cache. Use a default exact GELU in its tail.
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                cfg = dict(self.dec["causal_conv"], kernel_size=2, dilation=1,
                           groups="depthwise", pointwise_hidden_dims=[],
                           activation="gelu", dropout=0.)
                unit = CausalConvUnit(2, cfg)
                with torch.no_grad():
                    unit.conv.weight.copy_(torch.tensor([[[1., 0.]], [[1., 0.]]]))
                    unit.conv.bias.copy_(torch.tensor([-8., -16.]))
                    unit.pointwise.last.weight.copy_(torch.eye(2))
                    unit.pointwise.last.bias.zero_()
                first = torch.tensor([[[1., 2.]]], requires_grad=True)
                second = torch.tensor([[[3., 4.]]], requires_grad=True)
                with torch.no_grad(), torch.autocast(
                        "cpu", dtype=torch.bfloat16, enabled=bf16):
                    with patch("rgformer.components.learned_gelu", F.gelu):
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
                g = y.new_tensor([[[1., -1e30]]])
                x = stored.double()
                slope = (.5 * torch.special.erfc(-x / 2.**.5)
                         + x * torch.exp(-.5*x.square()) / (2*torch.pi)**.5)
                expected = (g.flatten().double() * slope).to(y.dtype)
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

    def test_history_relation_near_plane_and_orthogonal_projections(self):
        # All normals below come from the real 6D parameterization.
        # fsum of float64 products is an independent reference for the
        # exact dot of the stored FP32 components (no FP64 network path).
        def reference(a, b):
            return torch.tensor([
                [math.fsum(x * y for x, y in zip(av, bv))
                 for av, bv in zip(ar, br)]
                for ar, br in zip(a.tolist(), b.tolist())], dtype=torch.float32)

        with torch.no_grad():
            generator = torch.Generator().manual_seed(7301)
            n = rotation_6d_to_matrix(torch.randn(8192, 6, generator=generator))[..., 2]
            factor = torch.rand(8192, 1, generator=generator) * 1.5 + .25
            delta = torch.stack((n[:, 1], -n[:, 0], torch.zeros_like(n[:, 0])), -1) * factor
            centers = torch.stack((delta, torch.zeros_like(delta)), 1)
            normals = torch.stack((n, n), 1)
            signed = reference(n[:, None, :], delta[:, None, :])[:, 0]
            self.assertTrue((signed != 0).all())
            result = history_relations(centers, normals)
            torch.testing.assert_close(result[:, 0, 5], signed.abs(), rtol=2e-6, atol=0)
            torch.testing.assert_close(result[:, 0, 6], signed.abs(), rtol=2e-6, atol=0)

            # Three nonzero terms, including the normal/normal relation.
            # The second frame is made from the first normal as a raw
            # in-plane axis. Use its actual stored geometry, not ideal
            # mathematical orthogonality, as the reference.
            generator = torch.Generator().manual_seed(7302)
            ni = rotation_6d_to_matrix(torch.randn(8192, 6, generator=generator))[..., 2]
            other = rotation_6d_to_matrix(torch.cat(
                (ni, torch.randn(8192, 3, generator=generator)), -1))
            nj = other[..., 2]
            delta = other[..., 1] * (torch.rand(8192, 1, generator=generator) * 1.5 + .25)
            normals = torch.stack((nj, ni), 1)
            for scale in (1., 2.**100, -2.**-90):
                offset = delta * scale
                centers = torch.stack((offset, torch.zeros_like(offset)), 1)
                a = torch.stack((ni, ni, nj), -2)
                b = torch.stack((nj, offset, -offset), -2)
                signed = reference(a, b)
                actual = history_relations(centers, normals)
                torch.testing.assert_close(actual[:, 0, 4:], signed.abs(), rtol=2e-6, atol=0)
                self.assertTrue(torch.equal(actual[:, 1, 5:], torch.zeros_like(actual[:, 1, 5:])))
                # Signed normal flips are equivalent plate representations;
                # the three absolute relations must retain that invariance.
                for flips in ((-1., 1.), (1., -1.), (-1., -1.)):
                    flipped = normals * normals.new_tensor(flips)[None, :, None]
                    torch.testing.assert_close(history_relations(centers, flipped),
                                               actual, rtol=0, atol=0)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    autocast = history_relations(centers, normals)
                self.assertEqual(autocast.dtype, torch.float32)
                torch.testing.assert_close(autocast, actual, rtol=0, atol=0)

        # True cancellation, zero factors with huge unused exponents,
        # disparate terms outside the compensation region, and ordinary
        # nonfinite propagation. Never turn these into a made-up distance.
        left = torch.tensor([[.5, .25, .75], [1., -1., 2.**-100],
                             [0.5, .25, 0.], [1., 2., 3.],
                             [float("inf"), 1., 0.]])
        right = torch.tensor([[1., 1., -1.], [1., 1., 1.],
                              [.5, -1., torch.finfo(torch.float32).max],
                              [1., 2., 3.], [0., 2., 1.]])
        value = spatial_dot3(left, right)
        torch.testing.assert_close(value[:4], torch.tensor([0., 2.**-100, 0., 14.]),
                                   rtol=0, atol=0)
        self.assertTrue(value[4].isnan())
        # Preserve the ordinary bilinear VJP and mixed second derivative
        # in a selected near-cancellation lane.
        a = n[0].clone().requires_grad_()
        b = torch.tensor([.8476597666740417, .4519519805908203, 0.],
                         requires_grad=True)
        dot = spatial_dot3(a, b)
        da, db = torch.autograd.grad(dot, (a, b), create_graph=True)
        torch.testing.assert_close(da, b, rtol=0, atol=0)
        torch.testing.assert_close(db, a, rtol=0, atol=0)
        mixed = torch.autograd.grad(da.sum(), b)[0]
        torch.testing.assert_close(mixed, torch.ones_like(b), rtol=0, atol=0)
        zero_a = left[0].clone().requires_grad_()
        zero_b = right[0].clone().requires_grad_()
        zero_grads = torch.autograd.grad(spatial_dot3(zero_a, zero_b).abs(), (zero_a, zero_b))
        for grad in zero_grads:
            torch.testing.assert_close(grad, torch.zeros_like(grad), rtol=0, atol=0)

    def test_history_relation_stable_forward_ad(self):
        cfg = deepcopy(self.cfg["model"])
        cfg["decoder"]["layers"] = 1
        cfg["decoder"]["relation_bias"]["enabled"] = True
        cfg["decoder"]["relation_bias"]["hidden_dims"] = []
        decoder = Decoder(cfg).eval()
        attention = decoder.layers[0].self_attention
        # A genuine relation-bias MLP, not a synthetic dot replacement.
        with torch.no_grad():
            attention.relation.last.weight.zero_()
            attention.relation.last.bias.zero_()
            attention.relation.last.weight[0, 3] = 1.
            attention.relation.last.weight[1, 5] = 1.
        # The chosen raw axes yield a normal with equal, positive x/z
        # components. A center direction of enormous opposite x/z terms
        # leaves the y component, rather than a rounded false zero.
        raw = torch.tensor([[0., 0., 0., 1., 0., -1., -1., 2., -1., 1., 1., 1.]])
        plate = parameterize_plate(raw, 1e-6)
        normal = plate.rotation[..., 2].detach()
        self.assertEqual(normal[0, 0].item(), normal[0, 2].item())
        self.assertGreater(normal[0, 1].item(), 0.)
        centers = torch.tensor([[[1., 1., 1.], [0., 0., 0.]]])
        normals = normal[:, None, :].expand(1, 2, 3).contiguous()
        direction = torch.tensor([[[2.**100, 1., -2.**100], [0., 0., 0.]]])
        for dtype in (torch.float32, torch.bfloat16):
            for grad in (True, False):
                with torch.set_grad_enabled(grad), torch.autograd.forward_ad.dual_level():
                    dual = torch.autograd.forward_ad.make_dual(
                        centers.detach().requires_grad_(grad), direction)
                    relations = history_relations(dual, normals)
                    primal, tangent = torch.autograd.forward_ad.unpack_dual(relations)
                    torch.testing.assert_close(primal, history_relations(centers, normals),
                                               rtol=0, atol=0)
                    # Latest plate relative to itself and the BOS key are
                    # direction-free; the earlier real plate retains both
                    # radial and signed-normal projection derivatives.
                    expected = torch.tensor([1/math.sqrt(3), normal[0, 1].item()])
                    torch.testing.assert_close(tangent[0, 0, [3, 5]], expected,
                                               rtol=2e-6, atol=0)
                    self.assertEqual(tangent[0, 1].count_nonzero().item(), 0)
                    bias = attention.relation_mask(relations, 1, dtype)
                    bp, bd = torch.autograd.forward_ad.unpack_dual(bias)
                    self.assertEqual(bp.dtype, dtype)
                    self.assertEqual(bd.dtype, dtype)
                    torch.testing.assert_close(bd[0, :2, 0, 1], expected.to(dtype),
                                               rtol=0, atol=0)
                    self.assertEqual(bd[..., 0].count_nonzero().item(), 0)
                    self.assertEqual(bd[..., 2].count_nonzero().item(), 0)
        # Normal training still has the original center and normal VJPs.
        c = centers.clone().requires_grad_()
        n = normals.clone().requires_grad_()
        output = attention.relation_mask(history_relations(c, n), 1, torch.float32)
        grads = torch.autograd.grad(output.sum(), (c, n))
        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
        self.assertGreater(grads[0].abs().sum().item(), 0.)

    def test_history_projection_vjp_in_actual_incremental_relation_bias(self):
        # Fixed normal and displacement that previously rounded to a false
        # zero, so abs erased both center and rotation VJPs.
        raw6 = torch.tensor([-1.6515936851501465, 1.6541931629180908,
                             1.8150622844696045, 1.6759140491485596,
                             1.6454375982284546, .5383928418159485])
        delta = torch.tensor([.8476597666740417, .4519519805908203, 0.])
        for use_checkpoint in (False, True):
            with self.subTest(checkpoint=use_checkpoint):
                cfg = deepcopy(self.cfg["model"])
                cfg["decoder"]["layers"] = 1
                cfg["decoder"]["relation_bias"]["enabled"] = True
                cfg["decoder"]["relation_bias"]["hidden_dims"] = []
                decoder = Decoder(cfg).eval()
                relation = decoder.layers[0].self_attention.relation
                with torch.no_grad():
                    relation.last.weight.zero_()
                    relation.last.bias.zero_()
                    # Use a genuine relation MLP in the decoder. Isolate
                    # its first head's latest-normal projection feature.
                    relation.last.weight[0, 5] = 1.
                prior_raw = torch.cat((torch.stack((delta, -delta)), raw6.repeat(2, 1),
                                       torch.ones(2, 3)), -1).requires_grad_()
                latest_raw = torch.cat((torch.zeros(2, 3), raw6.repeat(2, 1),
                                        torch.ones(2, 3)), -1).requires_grad_()
                prior = parameterize_plate(prior_raw, 1e-6)
                latest = parameterize_plate(latest_raw, 1e-6)
                n = latest.rotation[..., 2]
                reference_delta = prior.center.detach().double() - latest.center.detach().double()
                signed = (n.detach().double() * reference_delta).sum(-1)
                self.assertTrue((signed != 0).all())
                sign = signed.sign().float()[:, None]
                expected_rotation = torch.autograd.grad(
                    n, latest_raw, grad_outputs=sign * reference_delta.float(),
                    retain_graph=True)[0][:, 3:9]

                captured = []
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_checkpoint):
                    memory = decoder.prepare_memory(banks(cfg))
                    initial = decoder.init_decode_state(memory)
                    _, bos_state = decoder(memory, initial, None, query_chunk=1,
                                           use_checkpoint=use_checkpoint)
                    _, prior_state = decoder(memory, bos_state, prior, query_chunk=1,
                                             use_checkpoint=use_checkpoint)
                    hook = relation.register_forward_hook(
                        lambda module, args, value: captured.append(value))
                    try:
                        output, state = decoder(memory, prior_state, latest, query_chunk=1,
                                                use_checkpoint=use_checkpoint)
                    finally:
                        hook.remove()
                self.assertEqual(len(captured), 1)
                self.assertEqual(state.next_index, 3)
                self.assertEqual(state.centers.shape, (2, 2, 3))
                self.assertEqual(state.layers[0].key.shape[-2], 3)
                self.assertTrue(torch.isfinite(output).all())
                bias = captured[0][:, 0, 0]
                self.assertEqual(bias.dtype, torch.float32)
                torch.testing.assert_close(bias, signed.abs().float(), rtol=2e-6, atol=0)
                g_prior, g_latest = torch.autograd.grad(bias.sum(), (prior_raw, latest_raw))
                expected_center = sign * n.detach()
                torch.testing.assert_close(g_prior[:, :3], expected_center, rtol=0, atol=0)
                torch.testing.assert_close(g_latest[:, :3], -expected_center, rtol=0, atol=0)
                torch.testing.assert_close(g_latest[:, 3:9], expected_rotation, rtol=2e-6, atol=0)
                self.assertGreater(g_latest[:, 3:9].abs().sum().item(), 0.)
                torch.testing.assert_close(g_prior[:, 3:], torch.zeros_like(g_prior[:, 3:]),
                                           rtol=0, atol=0)
                torch.testing.assert_close(g_latest[:, 9:], torch.zeros_like(g_latest[:, 9:]),
                                           rtol=0, atol=0)

    def test_history_center_subtraction_tail_and_joint_product_cancellation(self):
        # First group: high displacement products cancel exactly; the center
        # subtraction alone lost the meaningful nonzero low word. Second
        # group: both product rounding and subtraction rounding matter, and
        # the low word can reverse the sign of the already repaired dot.
        raw6 = torch.tensor([[0., 0., 1., 1., -1., 0.],
                             [-1.6515936851501465, 1.6541931629180908,
                              1.8150622844696045, 1.6759140491485596,
                              1.6454375982284546, .5383928418159485]])
        unit = rotation_6d_to_matrix(raw6)[..., 2]
        d = torch.tensor([.8476597666740417, .4519519805908203, 0.])
        previous = torch.tensor([[2.**-26, 0., 0.], [-2.**-26, 0., 0.],
                                 [0., 0., 0.],
                                 [-1.339656918730725e-08, 0., 0.],
                                 [-1.339656829912883e-08, 0., 0.],
                                 [1., 2., 3.]])
        latest = torch.stack((torch.tensor([-.5, .5, 0.]),) * 3
                             + (-d, -d, torch.zeros(3)))
        c = torch.stack((previous, latest), dim=1).requires_grad_()
        directions = unit[torch.tensor([0, 0, 0, 1, 1, 0])]
        n = directions[:, None, :].repeat(1, 2, 1).requires_grad_()
        # Exact rational reference of the actual stored FP32 operands, not
        # a subtraction performed in FP32 or a pre-rounded dot oracle.
        signed = []
        for u, a, b in zip(directions.tolist(), previous.tolist(), latest.tolist()):
            signed.append(float(sum(Fraction(x) * (Fraction(y) - Fraction(z))
                                    for x, y, z in zip(u, a, b))))
        signed = torch.tensor(signed)
        self.assertEqual(signed[2].item(), 0.)
        self.assertTrue((signed[[0, 3]] > 0).all())
        self.assertTrue((signed[[1, 4]] < 0).all())
        delta = previous - latest
        old = spatial_dot3(directions, delta)
        self.assertEqual(old[0].item(), 0.)
        self.assertLess(old[3].item(), 0.)  # repaired old product dot, wrong sign
        rel = history_relations(c, n)
        self.assertEqual(rel.dtype, torch.float32)
        torch.testing.assert_close(rel[:, 0, :3], delta, rtol=0, atol=0)
        torch.testing.assert_close(rel[:, 0, 3], torch.linalg.vector_norm(delta, dim=-1))
        torch.testing.assert_close(rel[:, 0, 4], spatial_dot3(directions, directions),
                                   rtol=0, atol=0)
        torch.testing.assert_close(rel[:, 0, 5:], signed.abs()[:, None].expand(-1, 2),
                                   rtol=2e-6, atol=0)
        torch.testing.assert_close(rel[:, 1, 5:], torch.zeros_like(rel[:, 1, 5:]),
                                   rtol=0, atol=0)
        for feature in (5, 6):
            gc, gn = torch.autograd.grad(rel[:, 0, feature].sum(), (c, n),
                                         retain_graph=True)
            expected = signed.sign()[:, None] * directions
            torch.testing.assert_close(gc, torch.stack((expected, -expected), dim=1),
                                       rtol=0, atol=0)
            normal_grad = signed.sign()[:, None] * delta
            zeros = torch.zeros_like(normal_grad)
            torch.testing.assert_close(gn, torch.stack((zeros, normal_grad) if feature == 5
                                                       else (normal_grad, zeros), dim=1),
                                       rtol=0, atol=0)
        # The two absolute projections remain invariant under independent
        # normal flips. True zeros keep the original zero subgradient.
        flipped = n.detach().clone()
        flipped[:, 0] *= -1
        torch.testing.assert_close(history_relations(c, flipped), rel, rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(history_relations(c, n), rel, rtol=0, atol=0)

    def test_history_center_subtraction_tail_in_actual_incremental_relation_bias(self):
        # Select both real relation heads, rather than testing only the
        # compensated geometry primitive. Both history plates must remain
        # live through BOS, cached ADD steps and checkpoint recomputation.
        raw6 = torch.tensor([0., 0., 1., 1., -1., 0.])
        previous = torch.tensor([[2.**-26, 0., 0.], [-2.**-26, 0., 0.]])
        latest = torch.tensor([[-.5, .5, 0.]]).repeat(2, 1)
        for use_checkpoint in (False, True):
            with self.subTest(checkpoint=use_checkpoint):
                cfg = deepcopy(self.cfg["model"])
                cfg["decoder"]["layers"] = 1
                cfg["decoder"]["relation_bias"]["enabled"] = True
                cfg["decoder"]["relation_bias"]["hidden_dims"] = []
                decoder = Decoder(cfg).eval()
                relation = decoder.layers[0].self_attention.relation
                with torch.no_grad():
                    relation.last.weight.zero_()
                    relation.last.bias.zero_()
                    relation.last.weight[0, 5] = 1.
                    relation.last.weight[1, 6] = 1.
                prior_raw = torch.cat((previous, raw6.repeat(2, 1),
                                       torch.ones(2, 3)), -1).requires_grad_()
                latest_raw = torch.cat((latest, raw6.repeat(2, 1),
                                        torch.ones(2, 3)), -1).requires_grad_()
                prior = parameterize_plate(prior_raw, 1e-6)
                current = parameterize_plate(latest_raw, 1e-6)
                n = current.rotation[..., 2]
                reference_delta = previous.double() - latest.double()
                signed = (n.detach().double() * reference_delta).sum(-1)
                self.assertTrue((signed != 0).all())
                sign = signed.sign().float()[:, None]
                expected_normal_grad = sign * reference_delta.float()
                expected_prior_rotation = torch.autograd.grad(
                    prior.rotation[..., 2], prior_raw, grad_outputs=expected_normal_grad,
                    retain_graph=True)[0][:, 3:9]
                expected_latest_rotation = torch.autograd.grad(
                    n, latest_raw, grad_outputs=expected_normal_grad,
                    retain_graph=True)[0][:, 3:9]
                captured = []
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_checkpoint):
                    memory = decoder.prepare_memory(banks(cfg))
                    initial = decoder.init_decode_state(memory)
                    _, bos = decoder(memory, initial, None, query_chunk=1,
                                     use_checkpoint=use_checkpoint)
                    _, state = decoder(memory, bos, prior, query_chunk=1,
                                       use_checkpoint=use_checkpoint)
                    hook = relation.register_forward_hook(
                        lambda module, args, value: captured.append(value))
                    try:
                        output, state = decoder(memory, state, current, query_chunk=1,
                                                use_checkpoint=use_checkpoint)
                    finally:
                        hook.remove()
                self.assertEqual(len(captured), 1)
                self.assertEqual(state.next_index, 3)
                self.assertEqual(state.centers.shape, (2, 2, 3))
                self.assertEqual(state.layers[0].key.shape[-2], 3)
                self.assertTrue(torch.isfinite(output).all())
                bias = captured[0][:, 0, :2]
                self.assertEqual(bias.dtype, torch.float32)
                torch.testing.assert_close(bias, signed.abs().float()[:, None].expand(-1, 2),
                                           rtol=2e-6, atol=0)
                g_prior, g_latest = torch.autograd.grad(bias.sum(), (prior_raw, latest_raw))
                expected_center = 2 * sign * n.detach()
                torch.testing.assert_close(g_prior[:, :3], expected_center, rtol=0, atol=0)
                torch.testing.assert_close(g_latest[:, :3], -expected_center, rtol=0, atol=0)
                torch.testing.assert_close(g_prior[:, 3:9], expected_prior_rotation,
                                           rtol=2e-6, atol=0)
                torch.testing.assert_close(g_latest[:, 3:9], expected_latest_rotation,
                                           rtol=2e-6, atol=0)
                self.assertGreater(g_prior[:, 3:9].abs().sum().item(), 0.)
                self.assertGreater(g_latest[:, 3:9].abs().sum().item(), 0.)
                for g in (g_prior, g_latest):
                    torch.testing.assert_close(g[:, 9:], torch.zeros_like(g[:, 9:]),
                                               rtol=0, atol=0)

    def test_wide_history_projection_preserves_exact_pair_residual(self):
        from itertools import permutations

        # Derive a real 6D plate normal with two equal large components
        # and one small but *normal* FP32 component. FP64 sequential
        # summation also loses this example, so use rational references.
        r6 = torch.tensor([[1., 0., -1., 2.**-80, 1., 2.**-80]])
        n = rotation_6d_to_matrix(r6)[0, :, 2]
        delta = torch.tensor([.5, .5, -.5])
        self.assertEqual((n * delta).sum().item(), 0.)
        self.assertNotEqual(n[1].item(), 0.)
        pairs = [(n, delta), (n, -delta),
                 # Leading products have different factorizations.
                 (torch.tensor([.5, 2.**-100, 1.]),
                  torch.tensor([1., 1., -.5])),
                 # Representable subnormal third product (CPU).
                 (torch.tensor([1., 2.**-126, 1.]),
                  torch.tensor([.5, .5, -.5])),
                 (torch.tensor([1., 0., 1.]),
                  torch.tensor([.5, .5, -.5]))]
        rows = [(a[list(p)], b[list(p)]) for a, b in pairs
                for p in permutations(range(3))]
        left = torch.stack([a for a, _ in rows]).requires_grad_()
        right = torch.stack([b for _, b in rows]).requires_grad_()
        signed = torch.tensor([
            float(sum(Fraction(a) * Fraction(b) for a, b in zip(x, y)))
            for x, y in zip(left.detach().tolist(), right.detach().tolist())])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            projected = spatial_dot3(left, right)
        torch.testing.assert_close(projected, signed, rtol=0., atol=0.)
        g_left, g_right = torch.autograd.grad(projected.abs().sum(), (left, right))
        torch.testing.assert_close(g_left, signed.sign()[:, None] * right.detach(),
                                   rtol=0., atol=0.)
        torch.testing.assert_close(g_right, signed.sign()[:, None] * left.detach(),
                                   rtol=0., atol=0.)
        with torch.no_grad():
            torch.testing.assert_close(spatial_dot3(left, right), signed,
                                       rtol=0., atol=0.)
            torch.testing.assert_close(
                spatial_dot3(left, right, right_tail=torch.zeros_like(right)),
                signed, rtol=0., atol=0.)
            # Nonzero metadata multiplied by a genuine zero is harmless.
            tail = torch.zeros_like(right)
            tail[left == 0] = 2.**-30
            torch.testing.assert_close(spatial_dot3(left, right, right_tail=tail),
                                       signed, rtol=0., atol=0.)

        # Do not mistake two equal *rounded* products for exact opposite
        # products: the low words differ in this diagnostic.
        a = torch.tensor([1. + 2.**-23, 2.**-100, 1.])
        b = torch.tensor([1. - 2.**-23, 1., -1.])
        self.assertEqual((a * b)[0].item(), 1.)
        self.assertNotEqual(spatial_dot3(a, b).item(), (a * b)[1].item())
        # A genuine EC-127 tail contribution must not be silently discarded.
        self.assertNotEqual(spatial_dot3(n, delta,
                            right_tail=torch.tensor([2.**-26, 0., 0.])).item(),
                            (n * delta)[1].item())
        invalid = torch.tensor([float("inf"), 1., -1.])
        self.assertFalse(torch.isfinite(spatial_dot3(invalid, delta)))

        # Both directions of the actual seven-dimensional relation, normal
        # flips, self relations, and the restored center/normal VJP.
        c = torch.stack((delta, -delta, torch.zeros(3)), dim=0)
        c = torch.stack((c, torch.zeros_like(c)), dim=1).requires_grad_()
        normals = n.reshape(1, 1, 3).repeat(3, 2, 1).requires_grad_()
        exact = torch.tensor([
            float(sum(Fraction(a) * Fraction(b) for a, b in zip(n.tolist(), x)))
            for x in c[:, 0].detach().tolist()])
        relations = history_relations(c, normals)
        torch.testing.assert_close(relations[:, 0, 5:],
                                   exact.abs()[:, None].expand(-1, 2),
                                   rtol=0., atol=0.)
        self.assertEqual(relations[:, 1, 5:].count_nonzero().item(), 0)
        for feature in (5, 6):
            gc, gn = torch.autograd.grad(relations[:, 0, feature].sum(),
                                         (c, normals), retain_graph=True)
            want = exact.sign()[:, None] * n
            torch.testing.assert_close(gc, torch.stack((want, -want), dim=1),
                                       rtol=0., atol=0.)
            want_n = exact.sign()[:, None] * c[:, 0].detach()
            zero = torch.zeros_like(want_n)
            torch.testing.assert_close(
                gn, torch.stack((zero, want_n) if feature == 5
                                else (want_n, zero), dim=1), rtol=0., atol=0.)
        flipped = normals.detach().clone()
        flipped[:, 0] *= -1
        torch.testing.assert_close(history_relations(c, flipped), relations,
                                   rtol=0., atol=0.)

    def test_wide_history_projection_in_actual_incremental_relation_bias(self):
        # The same real Decoder path as training: BOS, two accepted ADDs,
        # fixed dual memories and actual two-head relation MLP. Checkpoint
        # replay and BF16 must preserve the physical FP32 relation/VJP.
        raw6 = torch.tensor([[1., 0., -1., 2.**-80, 1., 2.**-80],
                             [1., 0., -1., -2.**-90, 1., -2.**-90]])
        previous = torch.tensor([[.5, .5, -.5], [.5, .5, -.5]])
        latest = torch.zeros_like(previous)
        for use_checkpoint in (False, True):
            with self.subTest(checkpoint=use_checkpoint):
                cfg = deepcopy(self.cfg["model"])
                cfg["decoder"]["layers"] = 1
                cfg["decoder"]["relation_bias"]["enabled"] = True
                cfg["decoder"]["relation_bias"]["hidden_dims"] = []
                decoder = Decoder(cfg).eval()
                relation = decoder.layers[0].self_attention.relation
                with torch.no_grad():
                    relation.last.weight.zero_()
                    relation.last.bias.zero_()
                    relation.last.weight[0, 5] = 1.
                    relation.last.weight[1, 6] = 1.
                prior_raw = torch.cat((previous, raw6, torch.ones(2, 3)),
                                      -1).requires_grad_()
                latest_raw = torch.cat((latest, raw6, torch.ones(2, 3)),
                                       -1).requires_grad_()
                prior = parameterize_plate(prior_raw, 1e-6)
                current = parameterize_plate(latest_raw, 1e-6)
                n = current.rotation[..., 2]
                signed = torch.tensor([
                    float(sum(Fraction(a) * (Fraction(b) - Fraction(c))
                              for a, b, c in zip(u, v, w)))
                    for u, v, w in zip(n.detach().tolist(), previous.tolist(),
                                       latest.tolist())])
                self.assertTrue((signed != 0).all())
                sign = signed.sign()[:, None]
                reference_normal_grad = sign * (previous - latest)
                want_prior = torch.autograd.grad(
                    prior.rotation[..., 2], prior_raw,
                    grad_outputs=reference_normal_grad, retain_graph=True)[0][:, 3:9]
                want_latest = torch.autograd.grad(
                    n, latest_raw, grad_outputs=reference_normal_grad,
                    retain_graph=True)[0][:, 3:9]
                captured = []
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_checkpoint):
                    memory = decoder.prepare_memory(banks(cfg))
                    state = decoder.init_decode_state(memory)
                    _, state = decoder(memory, state, None, query_chunk=1,
                                       use_checkpoint=use_checkpoint)
                    _, state = decoder(memory, state, prior, query_chunk=1,
                                       use_checkpoint=use_checkpoint)
                    hook = relation.register_forward_hook(
                        lambda module, args, value: captured.append(value))
                    try:
                        output, state = decoder(memory, state, current, query_chunk=1,
                                                use_checkpoint=use_checkpoint)
                    finally:
                        hook.remove()
                self.assertEqual(len(captured), 1)
                self.assertEqual(state.next_index, 3)
                self.assertEqual(state.centers.shape, (2, 2, 3))
                self.assertEqual(state.layers[0].key.shape[-2], 3)
                self.assertTrue(torch.isfinite(output).all())
                bias = captured[0][:, 0, :2]
                self.assertEqual(bias.dtype, torch.float32)
                torch.testing.assert_close(bias, signed.abs()[:, None].expand(-1, 2),
                                           rtol=0., atol=0.)
                g_prior, g_latest = torch.autograd.grad(bias.sum(), (prior_raw, latest_raw))
                want_center = 2 * sign * n.detach()
                torch.testing.assert_close(g_prior[:, :3], want_center, rtol=0., atol=0.)
                torch.testing.assert_close(g_latest[:, :3], -want_center, rtol=0., atol=0.)
                torch.testing.assert_close(g_prior[:, 3:9], want_prior, rtol=2e-6, atol=0.)
                torch.testing.assert_close(g_latest[:, 3:9], want_latest, rtol=2e-6, atol=0.)
                self.assertGreater(g_prior[:, 3:9].abs().sum().item(), 0.)
                self.assertGreater(g_latest[:, 3:9].abs().sum().item(), 0.)
                for g in (g_prior, g_latest):
                    self.assertEqual(g[:, 9:].count_nonzero().item(), 0)

    def test_wide_history_projection_recovers_unequal_product_tails(self):
        from itertools import permutations

        # Real 6D normal, ordinary-scale centers and a wide third product.
        # The two dominant *rounded* products cancel but their exact tails
        # differ; the old exact-pair-only fallback returns a false zero.
        raw6 = torch.tensor([[2., 0., -1., 2.**-95, 1., 2.**-95]])
        normal = rotation_6d_to_matrix(raw6)[0, :, 2]
        lower = torch.nextafter(normal[2], normal.new_tensor(0.))
        delta = torch.stack((lower, normal.new_tensor(.5), -normal[0]))
        rounded = normal * delta
        self.assertEqual(rounded[0].item(), -rounded[2].item())
        self.assertEqual(rounded.sum().item(), 0.)
        pairs = [(normal, delta), (normal, -delta),
                 (torch.tensor([1. + 2.**-23, 2.**-100, 1.]),
                  torch.tensor([1. - 2.**-23, 1., -1.])),
                 # Same rounded product with different mantissa exponents.
                 (torch.tensor([.75, 2.**-100, 1.5]),
                  torch.tensor([.75, 1., -.375])),
                 # Different product tails with adjacent exponent metadata.
                 (torch.tensor([0.5891769528388977, 2.**-100, 0.9741314053535461]),
                  torch.tensor([0.5541378855705261, 1., -0.33515527844429016]))]
        for a, b in pairs:
            products = a * b
            self.assertEqual(products[0].item(), -products[2].item())
        rows = [(a[list(p)], b[list(p)] * scale) for a, b in pairs
                for p in permutations(range(3)) for scale in (2.**-20, 1., 2.**20)]
        left = torch.stack([a for a, _ in rows]).requires_grad_()
        right = torch.stack([b for _, b in rows]).requires_grad_()
        exact = torch.tensor([
            float(sum(Fraction(a) * Fraction(b) for a, b in zip(x, y)))
            for x, y in zip(left.detach().tolist(), right.detach().tolist())])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = spatial_dot3(left, right, right_tail=torch.zeros_like(right))
        torch.testing.assert_close(actual, exact, rtol=0., atol=0.)
        gl, gr = torch.autograd.grad(actual.abs().sum(), (left, right))
        torch.testing.assert_close(gl, exact.sign()[:, None] * right.detach(),
                                   rtol=0., atol=0.)
        torch.testing.assert_close(gr, exact.sign()[:, None] * left.detach(),
                                   rtol=0., atol=0.)
        # Effective tail metadata must not be ignored by the new branch.
        tail = torch.tensor([2.**-26, 0., 0.])
        self.assertNotEqual(spatial_dot3(normal, delta, right_tail=tail).item(),
                            spatial_dot3(normal, delta).item())

    def test_wide_unequal_product_tails_in_actual_incremental_relation_bias(self):
        # Exercise real BOS / two ADDs, independent relation heads, FP32
        # and CPU BF16 with checkpoint replay and the actual raw VJP.
        raw6 = torch.tensor([[2., 0., -1., 2.**-95, 1., 2.**-95],
                             [2., 0., -1., -2.**-95, 1., -2.**-95]])
        n0 = rotation_6d_to_matrix(raw6)[..., 2]
        prior_center = torch.stack((
            torch.nextafter(n0[:, 2], torch.zeros(2)),
            torch.full((2,), .5), -n0[:, 0]), dim=-1)
        prior_center[1] *= -1.
        latest_center = torch.zeros_like(prior_center)
        for use_checkpoint in (False, True):
            with self.subTest(checkpoint=use_checkpoint):
                cfg = deepcopy(self.cfg["model"])
                cfg["decoder"]["layers"] = 1
                cfg["decoder"]["relation_bias"]["enabled"] = True
                cfg["decoder"]["relation_bias"]["hidden_dims"] = []
                decoder = Decoder(cfg).eval()
                relation = decoder.layers[0].self_attention.relation
                with torch.no_grad():
                    relation.last.weight.zero_()
                    relation.last.bias.zero_()
                    relation.last.weight[0, 5] = 1.
                    relation.last.weight[1, 6] = 1.
                prior_raw = torch.cat((prior_center, raw6, torch.ones(2, 3)),
                                      -1).requires_grad_()
                latest_raw = torch.cat((latest_center, raw6, torch.ones(2, 3)),
                                       -1).requires_grad_()
                prior = parameterize_plate(prior_raw, 1e-6)
                current = parameterize_plate(latest_raw, 1e-6)
                n = current.rotation[..., 2]
                signed = torch.tensor([
                    float(sum(Fraction(a) * Fraction(b) for a, b in zip(u, v)))
                    for u, v in zip(n.detach().tolist(), prior_center.tolist())])
                self.assertTrue((signed != 0).all())
                self.assertTrue(((n.detach() * prior_center).sum(-1) == 0).all())
                sign = signed.sign()[:, None]
                want_prior = torch.autograd.grad(
                    prior.rotation[..., 2], prior_raw,
                    grad_outputs=sign * prior_center, retain_graph=True)[0]
                want_latest = torch.autograd.grad(
                    n, latest_raw, grad_outputs=sign * prior_center,
                    retain_graph=True)[0]
                captured = []
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_checkpoint):
                    memory = decoder.prepare_memory(banks(cfg))
                    state = decoder.init_decode_state(memory)
                    _, state = decoder(memory, state, None, query_chunk=1,
                                       use_checkpoint=use_checkpoint)
                    _, state = decoder(memory, state, prior, query_chunk=1,
                                       use_checkpoint=use_checkpoint)
                    hook = relation.register_forward_hook(
                        lambda module, args, value: captured.append(value))
                    try:
                        output, state = decoder(memory, state, current, query_chunk=1,
                                                use_checkpoint=use_checkpoint)
                    finally:
                        hook.remove()
                self.assertEqual(len(captured), 1)
                self.assertEqual(state.next_index, 3)
                self.assertEqual(state.layers[0].key.shape[-2], 3)
                self.assertTrue(torch.isfinite(output).all())
                bias = captured[0][:, 0, :2]
                self.assertEqual(bias.dtype, torch.float32)
                torch.testing.assert_close(bias, signed.abs()[:, None].expand(-1, 2),
                                           rtol=0., atol=0.)
                gp, gc = torch.autograd.grad(bias.sum(), (prior_raw, latest_raw))
                center_grad = 2 * sign * n.detach()
                torch.testing.assert_close(gp[:, :3], center_grad, rtol=0., atol=0.)
                torch.testing.assert_close(gc[:, :3], -center_grad, rtol=0., atol=0.)
                torch.testing.assert_close(gp[:, 3:9], want_prior[:, 3:9],
                                           rtol=2e-6, atol=0.)
                torch.testing.assert_close(gc[:, 3:9], want_latest[:, 3:9],
                                           rtol=2e-6, atol=0.)
                self.assertGreater(gp[:, 3:9].abs().sum().item(), 0.)
                self.assertGreater(gc[:, 3:9].abs().sum().item(), 0.)
                self.assertEqual(gp[:, 9:].count_nonzero().item(), 0)
                self.assertEqual(gc[:, 9:].count_nonzero().item(), 0)

    def test_wide_center_tail_joint_projection(self):
        # Stored finite operands: the original mixed-sign high-word dot
        # is finite, but the main and center-tail products cannot all be
        # represented in the bounded shared mantissa units.
        from itertools import permutations
        from rgformer._fp32_words import _exact_six_product_sum

        tiny = 2.**-100
        unit = 2.**-149
        rows = [
            ([1., 1., 0.], [1., -1., 0.], [0., -tiny, 0.]),
            ([1., 1., tiny], [1., -1., 1.], [0., -tiny, 0.]),
            ([1., 1., tiny], [1., -1., 1.], [0., -tiny/2, 0.]),
            ([1., 1., tiny], [1., -1., 1.], [0., -2*tiny, 0.]),
            # Same rounded leading product, different exact tails;
            # the extra center tail cancels the main residual exactly.
            ([1.+2.**-23, 1., tiny], [1.-2.**-23, -1., 1.],
             [0., 2.**-46, 0.]),
            # Gradual underflow, final tie at half of one subnormal.
            ([1., 1., .5], [1., -1., 0.], [0., unit, unit]),
            ([1., 1., .5], [1., -1., 0.], [0., 0., unit]),
            # Ordinary/bounded joint and no-tail lanes in the same batch.
            ([.75, .5, .25], [1., -1., 1.], [0., 0., 0.]),
            ([1., 1., 0.], [1., -1., 0.], [0., 2.**-25, 0.]),
            ([1., 1., tiny], [1., -1., 1.], [0., 0., 0.]),
        ]
        permuted = [(tuple(a[i] for i in p),
                     tuple(sign*b[i] for i in p),
                     tuple(sign*t[i] for i in p))
                    for a,b,t in rows for p in permutations(range(3))
                    for sign in (-1., 1.)]
        a = torch.tensor([x[0] for x in permuted])
        b = torch.tensor([x[1] for x in permuted])
        tail = torch.tensor([x[2] for x in permuted])
        expected = torch.tensor([float(sum(Fraction(x)*(Fraction(y)+Fraction(z))
                                           for x,y,z in zip(u,v,w)))
                                 for u,v,w in zip(a.tolist(),b.tolist(),tail.tolist())])
        # Direct integer rounding: a low product above a halfway point
        # must change the result even if double rounding through FP64
        # would hide it. Check normal and minimum-normal/subnormal ties.
        ex_a = torch.tensor([[1., 1., 1., 0., 0., 0.],
                             [1., 1., 1., 0., 0., 0.],
                             [2.**-126, unit, unit, 0., 0., 0.],
                             [unit, unit, 0., 0., 0., 0.],
                             [torch.finfo(torch.float32).max, 1., 0., 0., 0., 0.],
                             [torch.finfo(torch.float32).max, 1., 0., 0., 0., 0.]])
        ex_b = torch.tensor([[1., 2.**-24, tiny, 0., 0., 0.],
                             [1., 2.**-24, -tiny, 0., 0., 0.],
                             [1., -.5, -2.**-100, 0., 0., 0.],
                             [.5, 1., 0., 0., 0., 0.],
                             [1., 2.**103, 0., 0., 0., 0.],
                             [1., -(2.**103), 0., 0., 0., 0.]])
        want_bits = torch.tensor([0x3f800001, 0x3f800000, 0x007fffff,
                                  2, 0x7f800000, 0x7f7ffffe], dtype=torch.int32)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                got = _exact_six_product_sum(ex_a.to(device), ex_b.to(device))
                torch.testing.assert_close(got.cpu().view(torch.int32), want_bits,
                                           rtol=0, atol=0)
                # Subnormal inputs on FTZ devices remain a target-specific
                # numeric boundary for the existing floating candidate
                # detector. The integer helper above tests stored bits.
                valid = torch.ones(len(a), dtype=torch.bool)
                if device == "cuda":
                    valid = tail.abs().ne(unit).all(-1)
                av = a[valid].to(device).requires_grad_()
                bv = b[valid].to(device).requires_grad_()
                tv = tail[valid].to(device)
                exp = expected[valid].to(device)
                for bf16 in (False, True):
                    if device == "cuda" and bf16 and not torch.cuda.is_bf16_supported():
                        continue
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                        got = spatial_dot3(av, bv, right_tail=tv)
                    torch.testing.assert_close(got, exp, rtol=0, atol=0)
                    ga, gb = torch.autograd.grad(got.abs().sum(), (av,bv))
                    torch.testing.assert_close(ga, exp.sign()[:,None]*bv.detach(),
                                               rtol=0, atol=0)
                    torch.testing.assert_close(gb, exp.sign()[:,None]*av.detach(),
                                               rtol=0, atol=0)

    def test_wide_center_tail_in_actual_incremental_relation_bias(self):
        # Actual BOS and two ADDs using a 6D rotation with equal nonzero
        # x/y normal components. Both stored centers have ordinary
        # coordinates; the subtraction loses a much smaller displacement.
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for replay in (False, True):
                if device == "cuda" and replay and not torch.cuda.is_bf16_supported():
                    continue
                with self.subTest(device=device, checkpoint=replay):
                    cfg = deepcopy(self.cfg["model"])
                    cfg["decoder"]["layers"] = 1
                    cfg["decoder"]["relation_bias"]["enabled"] = True
                    cfg["decoder"]["relation_bias"]["hidden_dims"] = []
                    decoder = Decoder(cfg).to(device).eval()
                    relation = decoder.layers[0].self_attention.relation
                    with torch.no_grad():
                        relation.last.weight.zero_()
                        relation.last.bias.zero_()
                        relation.last.weight[0, 5] = 1.
                        relation.last.weight[1, 6] = 1.
                    raw6 = torch.tensor([[1.,-1.,0.,0.,0.,-1.],
                                         [1.,-1.,0.,0.,0.,-1.]], device=device)
                    prior_center = torch.tensor([[1.,-1.,0.],[-1.,1.,0.]], device=device)
                    latest_center = torch.tensor([[0.,2.**-100,0.],
                                                  [0.,-2.**-100,0.]], device=device)
                    prior_raw = torch.cat((prior_center,raw6,torch.ones(2,3,device=device)),
                                          -1).requires_grad_()
                    latest_raw = torch.cat((latest_center,raw6,torch.ones(2,3,device=device)),
                                           -1).requires_grad_()
                    prior = parameterize_plate(prior_raw,1e-6)
                    current = parameterize_plate(latest_raw,1e-6)
                    n = current.rotation[...,2]
                    signed = torch.tensor([
                        float(sum(Fraction(a)*(Fraction(b)-Fraction(c))
                                  for a,b,c in zip(u,v,w)))
                        for u,v,w in zip(n.detach().cpu().tolist(),
                                         prior_center.cpu().tolist(),
                                         latest_center.cpu().tolist())], device=device)
                    delta = prior_center - latest_center
                    self.assertTrue((signed != 0).all())
                    self.assertTrue(((n.detach()*delta).sum(-1) == 0).all())
                    sign = signed.sign()[:,None]
                    want_prior = torch.autograd.grad(
                        prior.rotation[...,2], prior_raw, grad_outputs=sign*delta,
                        retain_graph=True)[0]
                    want_latest = torch.autograd.grad(
                        n, latest_raw, grad_outputs=sign*delta,
                        retain_graph=True)[0]
                    captured = []
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=replay):
                        memory = decoder.prepare_memory(banks(cfg,device=device))
                        state = decoder.init_decode_state(memory)
                        _,state = decoder(memory,state,None,query_chunk=1,
                                          use_checkpoint=replay)
                        _,state = decoder(memory,state,prior,query_chunk=1,
                                          use_checkpoint=replay)
                        hook = relation.register_forward_hook(
                            lambda module,args,value: captured.append(value))
                        try:
                            output,state = decoder(memory,state,current,query_chunk=1,
                                                   use_checkpoint=replay)
                        finally:
                            hook.remove()
                    self.assertEqual(state.next_index,3)
                    self.assertEqual(state.layers[0].key.shape[-2],3)
                    self.assertTrue(torch.isfinite(output).all())
                    self.assertEqual(len(captured),1)
                    bias = captured[0][:,0,:2]
                    torch.testing.assert_close(bias,signed.abs()[:,None].expand(-1,2),
                                               rtol=0,atol=0)
                    gp,gc = torch.autograd.grad(bias.sum(),(prior_raw,latest_raw))
                    center_grad = 2*sign*n.detach()
                    torch.testing.assert_close(gp[:,:3],center_grad,rtol=0,atol=0)
                    torch.testing.assert_close(gc[:,:3],-center_grad,rtol=0,atol=0)
                    torch.testing.assert_close(gp[:,3:9],want_prior[:,3:9],
                                               rtol=2e-6,atol=0)
                    torch.testing.assert_close(gc[:,3:9],want_latest[:,3:9],
                                               rtol=2e-6,atol=0)
                    self.assertGreater(gp[:,3:9].abs().sum().item(),0.)
                    self.assertGreater(gc[:,3:9].abs().sum().item(),0.)
                    self.assertEqual(gp[:,9:].count_nonzero().item(),0)
                    self.assertEqual(gc[:,9:].count_nonzero().item(),0)

    def test_tiny_history_projection_rounds_joint_products_once(self):
        # Each row is built from stored FP32 factors. In particular,
        # the first row has two normal-operand products exactly halfway
        # to the first subnormal; both round to zero independently.
        from itertools import permutations

        unit = 2.**-149
        tiny = 2.**-126
        rows = [
            ([2.**-100, 2.**-100, 0.], [2.**-50, 2.**-50, 0.], [0., 0., 0.]),
            ([.375, .375, 0.], [unit, unit, unit], [0., 0., 0.]),
            ([.75, .75, 0.], [unit, unit, unit], [0., 0., 0.]),
            ([.375, .375, -.75], [unit, unit, unit], [0., 0., 0.]),
            ([.75, -.375, -.375], [unit, unit, unit], [0., 0., 0.]),
            ([.625, .625, -.375], [unit, unit, unit], [0., 0., 0.]),
            ([.25, .25, .25], [unit, unit, unit], [0., 0., 0.]),
            ([.25, 0., 0.], [unit, 0., 0.], [0., 0., 0.]),
            # Halfway from the largest subnormal to the smallest normal.
            ([1., .5, 0.], [tiny, -unit, 0.], [0., 0., 0.]),
            # A low word just beyond a halfway point must participate in
            # the SAME sum, not be independently rounded to zero.
            ([1., 1., 2.**-100], [tiny, -tiny, 2.**-50], [0., 0., 2.**-74]),
            ([1., 1., 2.**-100], [1., -1., 2.**-50], [0., 0., 2.**-74]),
            # Near-zero compensated result with all active products
            # normal. The exact difference is in the subnormal range.
            ([1.5, 1., 0.], [2*tiny+2*unit, -3*tiny, 0.], [0., 0., 0.]),
            # Ordinary dot and genuine zero remain ordinary.
            ([.5, .25, 1.], [2., 4., 1.], [0., 0., 0.]),
            ([0., 0., 0.], [1., 1., 1.], [0., 0., 0.]),
        ]
        cases = [(tuple(a[i] for i in p),
                  tuple(sign*b[i] for i in p),
                  tuple(sign*t[i] for i in p))
                 for a,b,t in rows for p in permutations(range(3))
                 for sign in (-1., 1.)]
        a = torch.tensor([r[0] for r in cases])
        b = torch.tensor([r[1] for r in cases])
        tail = torch.tensor([r[2] for r in cases])

        def reference(av, bv, tv):
            return torch.tensor([
                float(sum(Fraction(x)*(Fraction(y)+Fraction(z))
                          for x,y,z in zip(ar,br,tr)))
                for ar,br,tr in zip(av.tolist(),bv.tolist(),tv.tolist())])

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for use_tail in (False, True):
                for bf16 in (False, True):
                    if device == "cuda" and bf16 and not torch.cuda.is_bf16_supported():
                        continue
                    with self.subTest(device=device, tail=use_tail, bf16=bf16):
                        # Independent exact rational reference. These
                        # chosen cases are safely representable in binary64
                        # before the final FP32 rounding (or exact ties).
                        tv = tail if use_tail else torch.zeros_like(tail)
                        expected = reference(a, b, tv).to(device)
                        av = a.to(device).requires_grad_()
                        bv = b.to(device).requires_grad_()
                        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                            got = spatial_dot3(av, bv, right_tail=tv.to(device) if use_tail else None)
                        # Compare stored output bits on nonzero reference
                        # rows (including subnormals). A genuine zero
                        # may use either sign in the ordinary path.
                        want_bits = expected.view(torch.int32)
                        nonzero = (want_bits & 0x7fffffff) != 0
                        got_bits = got.view(torch.int32)
                        torch.testing.assert_close(got_bits[nonzero], want_bits[nonzero],
                                                   atol=0, rtol=0)
                        self.assertTrue(((got_bits[~nonzero] & 0x7fffffff) == 0).all())
                        # The numerical correction never changes the
                        # signed dot's live bilinear first/second VJP.
                        ga, gb = torch.autograd.grad(got.sum(), (av,bv), create_graph=True)
                        torch.testing.assert_close(ga, bv.detach(), rtol=0, atol=0)
                        torch.testing.assert_close(gb, av.detach(), rtol=0, atol=0)
                        torch.testing.assert_close(torch.autograd.grad(ga.sum(), bv)[0],
                                                   torch.ones_like(bv), rtol=0, atol=0)
                        # No-grad path has identical stored results.
                        with torch.no_grad():
                            nograd = spatial_dot3(av, bv, right_tail=tv.to(device) if use_tail else None)
                        torch.testing.assert_close(nograd.view(torch.int32), got_bits,
                                                   rtol=0, atol=0)

            # Cross the exceptional workspace boundary; broadcast a
            # noncontiguous input, include real zero lanes and mixed rows.
            av = torch.tensor([2.**-100,2.**-100,0.],device=device)[None,None,:]
            bv = torch.tensor([[2.**-50,2.**-50,0.],[-2.**-50,-2.**-50,0.],
                               [0.,0.,0.]],device=device)
            bv = bv.repeat(2200,1).T.contiguous().T
            got = spatial_dot3(av, bv)
            bits = torch.tensor([1,-2147483647,0],dtype=torch.int32,device=device).repeat(2200)
            torch.testing.assert_close(got.reshape(-1).view(torch.int32),bits,rtol=0,atol=0)
            invalid = spatial_dot3(torch.tensor([[float("inf"),0.,0.],
                                                  [float("nan"),1.,0.]],device=device),
                                   torch.tensor([[1.,0.,0.],[1.,1.,0.]],device=device))
            self.assertTrue(torch.isposinf(invalid[0]))
            self.assertTrue(torch.isnan(invalid[1]))

    def test_tiny_joint_projection_reaches_actual_history_relation_bias(self):
        # All nonzero center coordinates and normal components are
        # NORMAL FP32 values, even though the two products round to
        # zero separately. Use actual 6D parameterization and actual
        # BOS / ADD / ADD, not an isolated substitute relation module.
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for replay in (False, True):
                if device == "cuda" and replay and not torch.cuda.is_bf16_supported():
                    continue
                with self.subTest(device=device, checkpoint=replay):
                    cfg = deepcopy(self.cfg["model"])
                    cfg["decoder"]["layers"] = 1
                    cfg["decoder"]["relation_bias"]["enabled"] = True
                    cfg["decoder"]["relation_bias"]["hidden_dims"] = []
                    decoder = Decoder(cfg).to(device).eval()
                    relation = decoder.layers[0].self_attention.relation
                    with torch.no_grad():
                        relation.last.weight.zero_()
                        relation.last.bias.zero_()
                        relation.last.weight[0,5] = 1.
                        relation.last.weight[1,6] = 1.
                    raw6 = torch.tensor([[1.,0.,-2.**-100,0.,1.,-2.**-100]],
                                        device=device).expand(2,-1)
                    prior_center = torch.tensor([[2.**-50,2.**-50,0.],
                                                  [-2.**-50,-2.**-50,0.]],device=device)
                    latest_center = torch.zeros_like(prior_center)
                    prior_raw = torch.cat((prior_center,raw6,torch.ones(2,3,device=device)),
                                          -1).requires_grad_()
                    latest_raw = torch.cat((latest_center,raw6,torch.ones(2,3,device=device)),
                                           -1).requires_grad_()
                    prior = parameterize_plate(prior_raw,1e-6)
                    current = parameterize_plate(latest_raw,1e-6)
                    n = current.rotation[...,2]
                    delta = prior.center-current.center
                    signed = torch.tensor([
                        float(sum(Fraction(a)*Fraction(b) for a,b in zip(u,v)))
                        for u,v in zip(n.detach().cpu().tolist(),delta.detach().cpu().tolist())
                    ],device=device)
                    self.assertTrue(((n.detach()*delta.detach()).sum(-1)==0).all())
                    torch.testing.assert_close(signed.cpu().view(torch.int32),
                                               torch.tensor([1,-2147483647],dtype=torch.int32),
                                               rtol=0,atol=0)
                    sign = torch.tensor([[1.],[-1.]],device=device)
                    want_prior = torch.autograd.grad(prior.rotation[...,2],prior_raw,
                                                     grad_outputs=sign*delta.detach(),
                                                     retain_graph=True)[0]
                    want_latest = torch.autograd.grad(n,latest_raw,
                                                      grad_outputs=sign*delta.detach(),
                                                      retain_graph=True)[0]
                    captured = []
                    with torch.autocast(device,dtype=torch.bfloat16,enabled=replay):
                        memory = decoder.prepare_memory(banks(cfg,device=device))
                        state = decoder.init_decode_state(memory)
                        _,state = decoder(memory,state,None,query_chunk=1,use_checkpoint=replay)
                        _,state = decoder(memory,state,prior,query_chunk=1,use_checkpoint=replay)
                        hook = relation.register_forward_hook(
                            lambda module,args,value: captured.append(value))
                        try:
                            output,state = decoder(memory,state,current,query_chunk=1,
                                                   use_checkpoint=replay)
                        finally:
                            hook.remove()
                    self.assertEqual(state.next_index,3)
                    self.assertEqual(state.layers[0].key.shape[-2],3)
                    self.assertTrue(torch.isfinite(output).all())
                    self.assertEqual(len(captured),1)
                    # The hook is the FP32 relation MLP output, before
                    # any BF16 SDPA mask conversion. BF16 cannot retain
                    # a physical bias of this size.
                    bias = captured[0][:,0,:2]
                    torch.testing.assert_close(bias.contiguous().view(torch.int32),
                                               torch.ones_like(bias,dtype=torch.int32),
                                               rtol=0,atol=0)
                    gp,gc = torch.autograd.grad(bias.sum(),(prior_raw,latest_raw))
                    center_grad = 2*sign*n.detach()
                    torch.testing.assert_close(gp[:,:3],center_grad,rtol=0,atol=0)
                    torch.testing.assert_close(gc[:,:3],-center_grad,rtol=0,atol=0)
                    torch.testing.assert_close(gp[:,3:9],want_prior[:,3:9],rtol=2e-6,atol=0)
                    torch.testing.assert_close(gc[:,3:9],want_latest[:,3:9],rtol=2e-6,atol=0)
                    self.assertGreater(gp[:,3:9].abs().sum().item(),0.)
                    self.assertGreater(gc[:,3:9].abs().sum().item(),0.)
                    self.assertEqual(gp[:,9:].count_nonzero().item(),0)
                    self.assertEqual(gc[:,9:].count_nonzero().item(),0)


    def test_wide_history_projection_nonopposite_high_words(self):
        # The two leading products need not have opposite rounded high
        # words. In particular, (1-2^-24)^2 has an exact low word
        # 2^-48. Subtracting it from 1 lands at a FP32 midpoint;
        # the distant third term decides which neighbor wins.
        from itertools import permutations

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            n = rotation_6d_to_matrix(torch.tensor(
                [[2., 0., -1., 2.**-95, 1., 2.**-95]], device=device))[0, :, 2]
            n = n.detach().cpu()
            bits = n[2].view(torch.int32).item()
            neighbors = torch.arange(bits - 8, bits + 9,
                                     dtype=torch.int32).view(torch.float32)
            rows = [(n.tolist(), [x.item(), .5, -n[0].item()], [0., 0., 0.])
                    for x in neighbors]
            rows.extend([
                ([1., 1.-2.**-24, 2.**-100],
                 [1., -(1.-2.**-24), z], [0., 0., 0.])
                for z in (-1., 0., 1.)
            ])
            # Both the distant third product and a genuine coordinate
            # low word can affect the joint rounding.
            rows.append(([1., 1.-2.**-24, 2.**-100],
                         [1., -(1.-2.**-24), 1.],
                         [-2.**-99, 0., 0.]))
            rows.append(([1., .5, 2.**-100], [1., -1., 1.], [0., 0., 0.]))
            cases = [(tuple(a[i] for i in order),
                      tuple(sign*b[i] for i in order),
                      tuple(sign*t[i] for i in order))
                     for a,b,t in rows for order in permutations(range(3))
                     for sign in (-1.,1.)]
            a,b,tail = (torch.tensor([row[i] for row in cases]) for i in range(3))
            for with_tail in (False, True):
                with self.subTest(device=device, tail=with_tail):
                    t = tail if with_tail else torch.zeros_like(tail)
                    expected = torch.stack([
                        _nearest_fp32_fraction(sum(Fraction(x)*(Fraction(y)+Fraction(z))
                                                   for x,y,z in zip(ar,br,tr)))
                        for ar,br,tr in zip(a.tolist(), b.tolist(), t.tolist())]).to(device)
                    av = a.to(device).requires_grad_()
                    bv = b.to(device).requires_grad_()
                    result = spatial_dot3(av,bv,right_tail=t.to(device) if with_tail else None)
                    torch.testing.assert_close(result.view(torch.int32),
                                               expected.view(torch.int32), rtol=0, atol=0)
                    ga,gb = torch.autograd.grad(result.sum(),(av,bv),create_graph=True)
                    torch.testing.assert_close(ga,bv.detach(),rtol=0,atol=0)
                    torch.testing.assert_close(gb,av.detach(),rtol=0,atol=0)
                    torch.testing.assert_close(torch.autograd.grad(ga.sum(),bv)[0],
                                               torch.ones_like(bv),rtol=0,atol=0)
                    with torch.no_grad():
                        direct = spatial_dot3(av,bv,right_tail=t.to(device) if with_tail else None)
                    torch.testing.assert_close(direct.view(torch.int32),result.view(torch.int32),
                                               rtol=0,atol=0)

            # Mixed ordinary and wide rows: the former retain the
            # ordinary dot.
            av = torch.tensor([[1.,1.-2.**-24,2.**-100]],device=device)
            bv = torch.tensor([[1.,-(1.-2.**-24),-1.],
                               [1.,-(1.-2.**-24),1.],
                               [1.,1.,1.]],device=device)
            expected = torch.stack([_nearest_fp32_fraction(sum(Fraction(x)*Fraction(y)
                                    for x,y in zip(av[0].cpu().tolist(),r)))
                                    for r in bv.cpu().tolist()]).to(device)
            # Only the first two lanes are exceptional. Cross the 4096
            # candidate boundary with a noncontiguous repeated operand.
            bv = bv.repeat(2100,1).T.contiguous().T
            result = spatial_dot3(av,bv)
            torch.testing.assert_close(result.view(torch.int32),
                                       expected.repeat(2100).view(torch.int32),rtol=0,atol=0)

    def test_wide_nonopposite_products_in_actual_incremental_relation_bias(self):
        # Actual 6D normals and ordinary-size center coordinates. Unlike
        # EC-129, the leading rounded products no longer cancel to zero.
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for replay in (False, True):
                if device == "cuda" and replay and not torch.cuda.is_bf16_supported():
                    continue
                with self.subTest(device=device, checkpoint=replay):
                    cfg = deepcopy(self.cfg["model"])
                    cfg["decoder"]["layers"] = 1
                    cfg["decoder"]["relation_bias"]["enabled"] = True
                    cfg["decoder"]["relation_bias"]["hidden_dims"] = []
                    decoder = Decoder(cfg).to(device).eval()
                    relation = decoder.layers[0].self_attention.relation
                    with torch.no_grad():
                        relation.last.weight.zero_()
                        relation.last.bias.zero_()
                        relation.last.weight[0,5] = 1.
                        relation.last.weight[1,6] = 1.
                    raw6 = torch.tensor([[2.,0.,-1.,2.**-95,1.,2.**-95]],
                                        device=device).expand(2,-1)
                    n0 = rotation_6d_to_matrix(raw6)[...,2].detach()
                    x = torch.nextafter(n0[:,2],torch.zeros_like(n0[:,2]))
                    x = torch.nextafter(x,torch.zeros_like(x))
                    prior_center = torch.stack((x,torch.full_like(x,.5),-n0[:,0]),dim=-1)
                    prior_center[1] *= -1.
                    latest_center = torch.zeros_like(prior_center)
                    prior_raw = torch.cat((prior_center,raw6,torch.ones(2,3,device=device)),
                                          -1).requires_grad_()
                    latest_raw = torch.cat((latest_center,raw6,torch.ones(2,3,device=device)),
                                           -1).requires_grad_()
                    prior = parameterize_plate(prior_raw,1e-6)
                    current = parameterize_plate(latest_raw,1e-6)
                    n = current.rotation[...,2]
                    signed = torch.stack([
                        _nearest_fp32_fraction(sum(Fraction(a)*Fraction(b) for a,b in zip(u,v)))
                        for u,v in zip(n.detach().cpu().tolist(),prior_center.cpu().tolist())
                    ]).to(device)
                    ordinary = (n.detach()*prior_center).sum(-1)
                    self.assertTrue((signed != 0).all())
                    self.assertTrue((ordinary != 0).all())
                    self.assertTrue((ordinary != signed).all())
                    sign = signed.sign()[:,None]
                    want_prior = torch.autograd.grad(prior.rotation[...,2],prior_raw,
                                                     grad_outputs=sign*prior_center,
                                                     retain_graph=True)[0]
                    want_latest = torch.autograd.grad(n,latest_raw,
                                                      grad_outputs=sign*prior_center,
                                                      retain_graph=True)[0]
                    captured = []
                    with torch.autocast(device,dtype=torch.bfloat16,enabled=replay):
                        memory = decoder.prepare_memory(banks(cfg,device=device))
                        state = decoder.init_decode_state(memory)
                        _,state = decoder(memory,state,None,query_chunk=1,use_checkpoint=replay)
                        _,state = decoder(memory,state,prior,query_chunk=1,use_checkpoint=replay)
                        hook = relation.register_forward_hook(
                            lambda module,args,value: captured.append(value))
                        try:
                            output,state = decoder(memory,state,current,query_chunk=1,
                                                   use_checkpoint=replay)
                        finally:
                            hook.remove()
                    self.assertEqual(len(captured),1)
                    self.assertEqual(state.next_index,3)
                    self.assertEqual(state.layers[0].key.shape[-2],3)
                    self.assertTrue(torch.isfinite(output).all())
                    bias = captured[0][:,0,:2]
                    self.assertEqual(bias.dtype,torch.float32)
                    torch.testing.assert_close(bias,signed.abs()[:,None].expand(-1,2),
                                               rtol=0,atol=0)
                    gp,gc = torch.autograd.grad(bias.sum(),(prior_raw,latest_raw))
                    center_grad = 2*sign*n.detach()
                    torch.testing.assert_close(gp[:,:3],center_grad,rtol=0,atol=0)
                    torch.testing.assert_close(gc[:,:3],-center_grad,rtol=0,atol=0)
                    torch.testing.assert_close(gp[:,3:9],want_prior[:,3:9],rtol=2e-6,atol=0)
                    torch.testing.assert_close(gc[:,3:9],want_latest[:,3:9],rtol=2e-6,atol=0)
                    self.assertGreater(gp[:,3:9].abs().sum().item(),0.)
                    self.assertGreater(gc[:,3:9].abs().sum().item(),0.)
                    self.assertEqual(gp[:,9:].count_nonzero().item(),0)
                    self.assertEqual(gc[:,9:].count_nonzero().item(),0)

    def test_sparse_history_projection_skips_ordinary_and_nonfinite_rows(self):
        # Actual 6D normals: parallel planes and a self relation have no
        # cancellation candidates, even though all three projections are
        # requested for every plate.
        from rgformer import geometry

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            c = torch.zeros((1, 65, 3), device=device)
            c[..., 2] = torch.arange(65, device=device)
            c.requires_grad_()
            raw = torch.tensor([1., 0., 0., 0., 1., 0.], device=device)
            raw = raw.expand(1, 65, 6).clone().requires_grad_()
            n = rotation_6d_to_matrix(raw)[..., 2]
            with patch.object(geometry, "_recover_spatial_dot_candidates",
                              wraps=geometry._recover_spatial_dot_candidates) as recover:
                rel = history_relations(c, n)
                self.assertEqual(recover.call_count, 0)
                signed = c[..., 2] - c[:, -1:, 2]
                expected = torch.cat((c - c[:, -1:, :],
                                      signed.abs()[..., None],
                                      torch.ones_like(signed)[..., None],
                                      signed.abs()[..., None],
                                      signed.abs()[..., None]), dim=-1)
                torch.testing.assert_close(rel, expected, rtol=0, atol=0)
                gc, gr = torch.autograd.grad(rel[..., 5:].sum(), (c, raw))
                want = torch.zeros_like(c)
                want[:, :-1, 2] = -2.
                want[:, -1, 2] = 2. * 64.
                torch.testing.assert_close(gc, want, rtol=0, atol=0)
                self.assertTrue(torch.isfinite(gr).all())
                with torch.no_grad():
                    direct = history_relations(c, n)
                    empty = spatial_dot3(c[:, :0], n[:, :0])
                    invalid = spatial_dot3(
                        torch.tensor([[float("inf"), 1., 0.],
                                      [float("nan"), 0., 0.]], device=device),
                        torch.tensor([[1., 1., 1.]], device=device))
                self.assertEqual(recover.call_count, 0)
                self.assertEqual(tuple(empty.shape), (1, 0))
                self.assertTrue(torch.isposinf(invalid[0]))
                self.assertTrue(torch.isnan(invalid[1]))
                torch.testing.assert_close(direct.view(torch.int32),
                                           rel.view(torch.int32), rtol=0, atol=0)

    def test_sparse_history_projection_bounds_mixed_broadcast_workspace(self):
        # Ordinary, bounded cancellation, wide midpoint, valid center-tail
        # metadata and tiny products in the same noncontiguous broadcast.
        # Both the compensation and exact integer work must remain bounded,
        # independent of the number of history rows.
        from rgformer import geometry

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        factor = torch.tensor([1., 1.-2.**-24, 2.**-100])
        base = torch.tensor([[1., 1., 1.], [2., 1., 0.], [1., 0., 0.],
                             [1., -1., 0.],
                             [1., -(1.-2.**-24), -1.],
                             [1., -(1.-2.**-24), 1.],
                             [1., -1., 1.], [0., 0., 2.**-49]])
        tails = torch.zeros_like(base)
        tails[6, 1] = -2.**-100
        repeats = 1200
        for device in devices:
            with self.subTest(device=device):
                a = torch.stack((factor, -factor))[:, None].to(device).requires_grad_()
                b = base.repeat(repeats, 1).T.contiguous().T[None].to(device).requires_grad_()
                t = tails.repeat(repeats, 1).T.contiguous().T[None].to(device)
                expected = []
                for row_a in (factor, -factor):
                    values = []
                    for j, (row_b, row_t) in enumerate(zip(base, tails)):
                        if j < 3:
                            # Ordinary lanes keep native FP32 rounding.
                            values.append((row_a * row_b).sum())
                        else:
                            rational = sum(Fraction(x)*(Fraction(y)+Fraction(z))
                                           for x, y, z in zip(row_a.tolist(),
                                                              row_b.tolist(),
                                                              row_t.tolist()))
                            values.append(_nearest_fp32_fraction(rational))
                    expected.append(torch.stack(values).repeat(repeats))
                expected = torch.stack(expected).to(device)
                compensation_sizes, exact_sizes = [], []
                recover = geometry._recover_spatial_dot_candidates
                exact = geometry._exact_six_product_sum

                def tracked_recover(*args):
                    compensation_sizes.append(args[0].shape[0])
                    return recover(*args)

                def tracked_exact(left, right):
                    exact_sizes.append(left.shape[0])
                    return exact(left, right)

                with patch.object(geometry, "_recover_spatial_dot_candidates", tracked_recover), \
                        patch.object(geometry, "_exact_six_product_sum", tracked_exact):
                    y = spatial_dot3(a, b, right_tail=t)
                # The three ordinary rows per pattern never enter the
                # compensated workspace. All remaining rows do.
                self.assertEqual(sum(compensation_sizes), 2 * 5 * repeats)
                self.assertGreater(len(compensation_sizes), 1)
                self.assertLessEqual(max(compensation_sizes), 4096)
                self.assertGreater(sum(exact_sizes), 4096)
                self.assertLessEqual(max(exact_sizes), 4096)
                torch.testing.assert_close(y.view(torch.int32),
                                           expected.view(torch.int32), rtol=0, atol=0)
                upstream = torch.arange(y.numel(), device=device).reshape_as(y).remainder(5).float() - 2.
                ordinary = (a*b).sum(-1)
                actual_grad = torch.autograd.grad(y, (a, b), upstream, create_graph=True)
                native_grad = torch.autograd.grad(ordinary, (a, b), upstream, create_graph=True)
                for actual, native in zip(actual_grad, native_grad):
                    torch.testing.assert_close(actual, native, rtol=0, atol=0)
                actual_cross = torch.autograd.grad(actual_grad[0].sum(), b)[0]
                native_cross = torch.autograd.grad(native_grad[0].sum(), b)[0]
                torch.testing.assert_close(actual_cross, native_cross, rtol=0, atol=0)
                with torch.no_grad():
                    direct = spatial_dot3(a, b, right_tail=t)
                torch.testing.assert_close(direct.view(torch.int32),
                                           expected.view(torch.int32), rtol=0, atol=0)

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
        cfg["thickness"]["init_normalized"] = .09
        head = PredictionHeads(12,cfg,self.cfg["geometry"])
        head.initialize_for_training(.04)
        torch.testing.assert_close(head(x).plate.thickness,torch.full((2,1),.09))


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
                            # Per-read reconstruction is the independent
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
                            layers = len(model.decoder.layers)
                            self.assertEqual(len(calls), 2 if shared else 2 + 2*layers*(n+1))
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
        from rgformer import decoder as implementation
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
                        if getattr(fn, "__name__", "") in ("project_kv", "_project_prepared_kv"):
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
        from rgformer import decoder as implementation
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
                    self.assertEqual(calls, ["project_kv"])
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
                            self.assertGreater(tracked[0].grad.abs().sum().item(),0.)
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

    def test_prediction_head_checkpoint_forward_ad_standalone(self):
        """EC-228: dual input or captured parameter, with RNG and post-level VJP."""
        from torch.autograd import forward_ad as ad
        from torch.utils.checkpoint import checkpoint
        from rgformer import decoder as implementation
        from rgformer._activation_checkpoint import checkpoint_allowed

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        cfg["model"]["prediction_heads"]["dropout"] = .2
        torch.manual_seed(22803)
        heads = RGFormer(cfg["model"], cfg["geometry"]).prediction_heads.train()
        with torch.no_grad():
            for head in (heads.center, heads.rotation, heads.extent, heads.thickness, heads.eos):
                head.last.weight.normal_(std=.03)
        x = torch.randn(2, cfg["model"]["decoder"]["dim"], requires_grad=True)
        original = heads.eos.last.bias
        for source in ("input", "parameter", "empty"):
            variable = x if source != "parameter" else original
            direction = torch.randn_like(variable)
            cases = []
            for requested in (False, True):
                torch.manual_seed(22804)
                with patch.object(implementation, "checkpoint",
                                  side_effect=AssertionError("forward AD must use live graph")):
                    with ad.dual_level():
                        self.assertFalse(checkpoint_allowed(requested))
                        try:
                            if source == "parameter":
                                heads.eos.last._parameters["bias"] = ad.make_dual(original, direction)
                            inp = ad.make_dual(x, direction) if source == "input" else x
                            out = heads(inp, use_checkpoint=requested)
                        finally:
                            heads.eos.last._parameters["bias"] = original
                        primal, tangent = ad.unpack_dual(out.eos_logits.sum())
                        self.assertEqual(tangent is None, source == "empty")
                        value = primal.detach().clone()
                        saved = tangent.detach().clone() if tangent is not None else None
                        rng = torch.get_rng_state().clone()
                    grad, = torch.autograd.grad(primal, variable)
                    if saved is not None:
                        torch.testing.assert_close(saved, (grad * direction).sum(),
                                                   rtol=2e-5, atol=1e-7)
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    cases.append((value, saved, grad, rng))
                self.assertEqual(checkpoint_allowed(requested), requested)
            for a, b in zip(*cases):
                if a is None:
                    self.assertIsNone(b)
                else:
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
        # Ordinary reverse-only replay is not globally disabled; a real
        # checkpoint frame is created and backward remains usable.
        with patch.object(implementation, "checkpoint", wraps=checkpoint) as replay:
            out = heads(x, use_checkpoint=True)
            torch.autograd.grad(out.eos_logits.sum(), x)
            self.assertEqual(replay.call_count, 1)
        with torch.no_grad(), patch.object(implementation, "checkpoint",
                side_effect=AssertionError("no_grad should not checkpoint")):
            heads(x, use_checkpoint=True)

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
