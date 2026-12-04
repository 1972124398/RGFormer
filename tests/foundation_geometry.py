import math
from decimal import Decimal, localcontext
import unittest
from unittest.mock import patch

import torch

from rgformer.geometry import (
    Plate, D4_PERMUTATIONS, rotation_6d_to_matrix, positive_size, size_initial_bias,
    parameterize_plate, midplane_corners, solid_corners, stack_plates, take_plates,
    local_to_world, world_to_local, history_geometry, geometry_is_finite,
    require_finite_predictions, spatial_norm, _spatial_squared_norm,
    spatial_norm_half_units, spatial_dot3,
)


class TestPlateGeometry(unittest.TestCase):
    def assert_rotation(self, r):
        self.assertEqual(r.dtype,torch.float32)
        self.assertTrue(torch.isfinite(r).all())
        eye=torch.eye(3).expand_as(r)
        torch.testing.assert_close(r.transpose(-1,-2)@r,eye,rtol=1e-5,atol=1e-5)
        torch.testing.assert_close(torch.linalg.det(r),torch.ones(r.shape[:-2]),rtol=1e-5,atol=1e-5)

    def test_loss_half_unit_norm_stable_forward_ad(self):
        # Transitional loss-only path (R17–R24), not the ordinary norm.
        maximum = torch.finfo(torch.float32).max
        u = 2.0 ** -149
        x = torch.tensor([
            [1., 1., 1.], [1., 1., 1.],
            [maximum, maximum, maximum], [maximum, u, -u],
            [1., 0., 0.], [0., 0., 0.], [u, 0., 0.],
            [1.e-30, -2.e-30, 3.e-30], [1.e30, 1.e-30, 0.],
        ])
        dx = torch.tensor([
            [2.**100, 1., -2.**100], [-2.**100, -1., 2.**100],
            [maximum, maximum, maximum], [0., maximum, 0.],
            [u, 1., 2.], [2., -3., 4.], [-u, 1., 0.],
            [.25, -.75, 1.5], [0., 1.e30, 0.],
        ])
        x, dx = x.T.contiguous().T, dx.T.contiguous().T
        expected_primal, expected_units = spatial_norm_half_units(x)
        for grad in (True, False):
            with torch.set_grad_enabled(grad), torch.autograd.forward_ad.dual_level():
                v = x.detach().requires_grad_(grad)
                dual = torch.autograd.forward_ad.make_dual(v, dx)
                result, units = spatial_norm_half_units(dual)
                primal, tangent = torch.autograd.forward_ad.unpack_dual(result)
                self.assertIsNone(torch.autograd.forward_ad.unpack_dual(units).tangent)
                self.assertTrue(torch.equal(units, expected_units))
                torch.testing.assert_close(primal, expected_primal, rtol=0, atol=0)
                reference = []
                with localcontext() as ctx:
                    ctx.prec = 240
                    for a, b, half in zip(x.tolist(), dx.tolist(), units.tolist()):
                        a = [Decimal.from_float(i) for i in a]
                        b = [Decimal.from_float(i) for i in b]
                        q = sum(i*i for i in a)
                        c = sum(i*j for i, j in zip(a, b))
                        reference.append(float(c / q.sqrt() / (2 if half else 1))
                                         if q else 0.)
                torch.testing.assert_close(tangent, torch.tensor(reference),
                                           rtol=2e-6, atol=0.)
                self.assertTrue(units[2])
                self.assertEqual(tangent[0].item(), torch.tensor(1/math.sqrt(3)).item())
                self.assertEqual(tangent[1].item(), -tangent[0].item())
                self.assertEqual(tangent[3].item(), u / (2 if units[3] else 1))
                self.assertEqual(tangent[4].item(), u)
                self.assertEqual(tangent[6].item(), -u)
                self.assertEqual(tangent[5].item(), 0.)
                self.assertTrue(torch.isfinite(tangent[2]))

    def test_spatial_dot_native_forward_ad_and_gradient(self):
        a = torch.tensor([[.3, .8, -.2], [.5, -.1, .7]], requires_grad=True)
        b = torch.tensor([[.4, .2, .1], [-.8, .3, .5]], requires_grad=True)
        da = torch.full_like(a, .25)
        db = torch.full_like(b, -.15)
        expected = (a.detach() * b.detach()).sum(-1)
        with torch.autograd.forward_ad.dual_level():
            av = torch.autograd.forward_ad.make_dual(a, da)
            bv = torch.autograd.forward_ad.make_dual(b, db)
            primal, tangent = torch.autograd.forward_ad.unpack_dual(spatial_dot3(av, bv))
        torch.testing.assert_close(primal, expected, rtol=0, atol=0)
        torch.testing.assert_close(tangent, (da*b.detach()+a.detach()*db).sum(-1),
                                   rtol=0, atol=0)
        ga, gb = torch.autograd.grad(primal.sum(), (a, b))
        torch.testing.assert_close(ga, b.detach(), rtol=0, atol=0)
        torch.testing.assert_close(gb, a.detach(), rtol=0, atol=0)
        self.assertEqual(spatial_dot3(torch.empty(0,3), torch.empty(0,3)).shape, (0,))
        left = torch.randn(2, 1, 3)
        right = torch.randn(1, 4, 3)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            broadcast = spatial_dot3(left, right)
        self.assertEqual(broadcast.dtype, torch.float32)
        torch.testing.assert_close(broadcast, (left*right).sum(-1), rtol=0, atol=0)
        invalid = spatial_dot3(torch.tensor([[float("inf"), 0., 0.]]),
                               torch.tensor([[1., 0., 0.]]))
        self.assertTrue(torch.isposinf(invalid).all())

    def test_rotation_6d_and_fallback(self):
        # Exact column expectations, including zero/parallel/antiparallel,
        # strict epsilon tests and x/y/z tie order for fallback axes.
        raw = torch.tensor([
            [1., 0, 0, 0, 1, 0],       # identity initialization
            [0, 1, 0, 0, 0, 1],        # cyclic axes
            [0, 0, 0, 0, 0, 0],        # both vectors small
            [0, 5e-7, 0, 0, 0, 1],     # a falls back to x
            [0, 1e-6, 0, 0, 0, 1],     # a exactly epsilon: y
            [1, 0, 0, 0, 0, 5e-7],     # b falls back to y
            [1, 0, 0, 0, 0, 1e-6],     # b exactly epsilon: z
            [1, 0, 0, 1, 0, 0],        # parallel
            [1, 0, 0, -1, 0, 0],       # antiparallel
            [1, 0, 0, 1, 0, 5e-7],     # below cross threshold
            [1, 0, 0, 1, 0, 1e-6],     # at cross threshold
            [1, 0, 0, 1, 0, 2e-6],     # above cross threshold
            [0, 1, 0, 0, 0, 0],        # b chooses x (x/z tie)
            [0, 0, 1, 0, 0, 1],        # b chooses x (x/y tie)
        ])
        eye = torch.eye(3)
        x, y, z = eye.unbind(0)
        xyz = eye
        yzx = torch.stack((y, z, x), -1)
        xzy = torch.stack((x, z, -y), -1)
        yxz = torch.stack((y, x, -z), -1)
        zxy = torch.stack((z, x, y), -1)
        expected = torch.stack((xyz, yzx, xyz, xzy, yzx, xyz, xzy,
                                xyz, xyz, xyz, xzy, xzy, yxz, zxy))
        actual = rotation_6d_to_matrix(raw)
        self.assert_rotation(actual)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        # For a non-axis a, the least-aligned coordinate axis must actually
        # be orthogonalized. Equal absolute components choose x.
        oblique = torch.tensor([[.3, .8, .1, .3, .8, .1],
                                [1., 1., 1., 0., 0., 0.]])
        u = torch.nn.functional.normalize(oblique[:, :3], dim=-1)
        axes = torch.stack((z, x))
        v = torch.nn.functional.normalize(
            axes - (axes * u).sum(-1, keepdim=True) * u, dim=-1)
        expected = torch.stack((u, v, torch.linalg.cross(u, v)), -1)
        actual = rotation_6d_to_matrix(oblique)
        self.assert_rotation(actual)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)

    def test_rotation_scaled_forward_and_shapes(self):
        # Preserve the DESIGN's scaled forward even for large finite
        # directions, without requiring extreme tangent reconstruction.
        raw = torch.tensor([.5, -.3, .9, -.8, .1, .4])
        scaled = raw[None, :] * torch.tensor([1., 1e-4, 1e30])[:, None]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = rotation_6d_to_matrix(scaled)
        self.assert_rotation(actual)
        torch.testing.assert_close(actual, rotation_6d_to_matrix(raw).expand_as(actual),
                                   rtol=2e-6, atol=2e-7)
        batched = torch.stack((scaled, scaled), dim=1).transpose(0, 1)
        self.assertFalse(batched.is_contiguous())
        torch.testing.assert_close(rotation_6d_to_matrix(batched),
                                   actual.unsqueeze(0).expand(2, 3, 3, 3))
        self.assertEqual(rotation_6d_to_matrix(torch.empty(2, 0, 6)).shape,
                         (2, 0, 3, 3))
        for invalid in (torch.tensor(1.), torch.zeros(2, 5)):
            with self.assertRaises(ValueError):
                rotation_6d_to_matrix(invalid)

    def test_rotation_degenerate_and_near_parallel_backward(self):
        base = torch.tensor([
            [.6, -.3, .7, .1, 1.1, -.5],
            [0., 0., 0., 0., 1., 1.],
            [1., 1., 0., 0., 0., 0.],
            [1., 0., 0., -1., 0., 0.],
            [1., 0., 0., 1., 0., 5e-7],
            [1., 0., 0., 1., 0., 2e-6],
            [0., 0., 0., 0., 0., 0.],
        ])
        upstream = torch.tensor([[.2, -.3, .7], [1., .5, -.4], [.6, -.2, .8]])
        for dtype in (torch.float32, torch.bfloat16):
            raw = base.to(dtype).requires_grad_()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                actual = rotation_6d_to_matrix(raw)
            self.assert_rotation(actual)
            grad, = torch.autograd.grad(actual, raw, upstream.expand_as(actual))
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad[0, :3].abs().sum().item(), 0.)
            self.assertGreater(grad[0, 3:].abs().sum().item(), 0.)
            self.assertEqual(grad[1, :3].count_nonzero().item(), 0)
            self.assertEqual(grad[2:5, 3:].count_nonzero().item(), 0)
            self.assertGreater(grad[5, 3:].abs().sum().item(), 0.)
            self.assertEqual(grad[-1].count_nonzero().item(), 0)

    def test_nondegenerate_gradient(self):
        # Gradients are compared to a separate standard Gram-Schmidt reference.
        x=torch.tensor([[.6,-.3,.7,.1,1.1,-.5],[.3,.7,.2,-.5,.2,.9]],requires_grad=True)
        weights=torch.arange(18,dtype=torch.float32).reshape(2,3,3)/13
        r=rotation_6d_to_matrix(x)
        grad,=torch.autograd.grad((r*weights).sum(),x)
        y=x.detach().clone().requires_grad_()
        a,b=y[:,:3],y[:,3:]
        u=a/torch.linalg.vector_norm(a,dim=-1,keepdim=True)
        v=b-(b*u).sum(-1,keepdim=True)*u
        v=v/torch.linalg.vector_norm(v,dim=-1,keepdim=True)
        ref=torch.stack((u,v,torch.cross(u,v,dim=-1)),-1)
        refgrad,=torch.autograd.grad((ref*weights).sum(),y)
        torch.testing.assert_close(r,ref,rtol=1e-5,atol=2e-6)
        torch.testing.assert_close(grad,refgrad,rtol=1e-4,atol=3e-6)

    def test_rotation_cross_uses_native_linalg_cross(self):
        from rgformer.geometry import _rotation_cross
        gen = torch.Generator().manual_seed(7101)
        a = torch.randn(256, 3, generator=gen, requires_grad=True)
        b = torch.randn(256, 3, generator=gen, requires_grad=True)
        expected = torch.linalg.cross(a, b, dim=-1)
        actual = _rotation_cross(a, b)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        ga, gb = torch.autograd.grad(actual.square().sum(), (a, b))
        torch.testing.assert_close(ga, 2*torch.linalg.cross(b.detach(), actual.detach(), dim=-1),
                                   rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(gb, 2*torch.linalg.cross(actual.detach(), a.detach(), dim=-1),
                                   rtol=2e-6, atol=2e-6)
        raw = torch.cat((a.detach(), b.detach()), -1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            matrix = rotation_6d_to_matrix(raw)
        self.assert_rotation(matrix)

    def test_rotation_cross_native_forward_ad(self):
        from rgformer.geometry import _rotation_cross
        from torch.autograd import forward_ad as fad
        a = torch.tensor([[.5, 1., 2.], [.2, -.4, .7]], requires_grad=True)
        b = torch.tensor([[.25, 2., 1.], [-.8, .3, .5]], requires_grad=True)
        da = torch.tensor([[.25, 2., 1.], [.1, .2, -.3]])
        db = torch.tensor([[.5, 1., 2.], [.3, -.2, .4]])
        with fad.dual_level():
            y = _rotation_cross(fad.make_dual(a, da), fad.make_dual(b, db))
            primal, tangent = fad.unpack_dual(y)
        torch.testing.assert_close(primal, torch.linalg.cross(a, b, dim=-1), rtol=0, atol=0)
        expected = torch.linalg.cross(da, b, dim=-1) + torch.linalg.cross(a, db, dim=-1)
        torch.testing.assert_close(tangent, expected, rtol=0, atol=0)
        upstream = torch.tensor([[.2, -.3, .7], [-.1, .4, .6]])
        ga, gb = torch.autograd.grad(primal, (a, b), upstream)
        torch.testing.assert_close(ga, torch.linalg.cross(b.detach(), upstream, dim=-1),
                                   rtol=0, atol=0)
        torch.testing.assert_close(gb, torch.linalg.cross(upstream, a.detach(), dim=-1),
                                   rtol=0, atol=0)

    def test_rotation_prediction_head_native_backward(self):
        from pathlib import Path
        from rgformer.config import load_training_config
        from rgformer.decoder import PredictionHeads

        config = load_training_config(Path(__file__).resolve().parents[1]/"configs/smoke.yaml")
        cfg = config["model"]["prediction_heads"]
        cfg["shared_hidden_dims"] = []
        for name in ("center", "rotation", "extent", "thickness", "eos"):
            cfg[name]["hidden_dims"] = []
        head = PredictionHeads(6, cfg, config["geometry"])
        head.initialize_for_training(.07)
        with torch.no_grad():
            head.rotation.last.weight.copy_(torch.eye(6))
            head.rotation.last.bias.zero_()
        base = torch.tensor([[.75, -.5, .25, .125, 1., .5],
                             [1., 0., 0., 1., 0., 0.],
                             [0., 0., 0., 0., 0., 0.]])
        upstream = torch.tensor([[.2, -.3, .7], [1., .5, -.4], [.6, -.2, .8]])
        for amp in (False, True):
            x = base.to(torch.bfloat16 if amp else torch.float32).requires_grad_()
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                out = head(x, use_checkpoint=False)
            r = out.plate.rotation
            self.assert_rotation(r)
            self.assertEqual(out.geometry_raw.dtype, torch.float32)
            torch.testing.assert_close(out.geometry_raw[:, 3:9], base, rtol=0, atol=0)
            torch.testing.assert_close(r, rotation_6d_to_matrix(base), rtol=0, atol=0)
            gx, gw, gb = torch.autograd.grad(
                (r * upstream).sum(),
                (x, head.rotation.last.weight, head.rotation.last.bias))
            for grad in (gx, gw, gb):
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum().item(), 0.)
            self.assertEqual(gx[2].count_nonzero().item(), 0)
            self.assertEqual(gx[1, 3:].count_nonzero().item(), 0)

    def test_rotation_through_history_corners_checkpoint(self):
        from torch.utils.checkpoint import checkpoint

        # Actual Plate parameterization and the cyclic first history edge
        # L*u, with an independent FP64 reference for the ordinary gradient.
        base = torch.tensor([[0., 0., 0., .6, -.3, .7, .1, 1.1, -.5,
                              1.8, .6, -2.]])
        upstream = torch.tensor([[.25, -.4, .8]])

        def edge(raw):
            _, corners = history_geometry(parameterize_plate(raw, 1e-6))
            return corners[:, 1] - corners[:, 0]

        ref = base.double().requires_grad_()
        u = torch.nn.functional.normalize(ref[:, 3:6], dim=-1)
        length = torch.nn.functional.softplus(ref[:, 9:10]) + 1e-6
        expected = length * u
        want, = torch.autograd.grad(expected, ref, upstream.double())
        for amp in (False, True):
            for recompute in (False, True):
                with self.subTest(bf16=amp, checkpoint=recompute):
                    raw = base.clone().requires_grad_()
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                        actual = (checkpoint(edge, raw, use_reentrant=False)
                                  if recompute else edge(raw))
                    grad, = torch.autograd.grad(actual, raw, upstream)
                    self.assertEqual(actual.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(grad).all())
                    torch.testing.assert_close(actual, expected.float(),
                                               rtol=2e-6, atol=2e-7)
                    torch.testing.assert_close(grad, want.float(),
                                               rtol=2e-5, atol=3e-7)
                    self.assertGreater(grad[:, 3:6].abs().sum().item(), 0.)

    def test_rotation_invalid_rows_remain_visible(self):
        raw = torch.tensor([[1., 0., 0., 0., 1., 0.],
                            [float("nan"), 0., 0., 0., 1., 0.],
                            [float("inf"), 1., 0., 0., 1., 0.],
                            [1., 0., 0., 0., float("nan"), 0.],
                            [1., 0., 0., 0., float("inf"), 0.],
                            [0., 0., 0., 0., 0., 0.]], requires_grad=True)
        matrix = rotation_6d_to_matrix(raw)
        torch.testing.assert_close(matrix[[0, 5]], torch.eye(3).expand(2, 3, 3),
                                   rtol=0, atol=0)
        self.assertTrue((~torch.isfinite(matrix[1:5])).any(dim=(-1, -2)).all())
        # Invalid rows do not mix with valid rows in the batched native path.
        grad, = torch.autograd.grad(matrix[0, 1, 0] + matrix[5, 1, 0], raw)
        torch.testing.assert_close(grad[0], torch.tensor([0., 1., 0., 0., 0., 0.]),
                                   rtol=0, atol=0)
        self.assertEqual(grad[5].count_nonzero().item(), 0)

    def test_size_floor_and_bias(self):
        floor=1e-6
        x=torch.tensor([.6,.3,.02,1e-10,1e4])
        bias=size_initial_bias(x,floor)
        torch.testing.assert_close(positive_size(bias,floor),(x-floor).clamp_min(floor)+floor,rtol=1e-5,atol=1e-7)
        with self.assertRaises(ValueError):
            positive_size(torch.tensor([-1000.]),1e-100)
        raw=torch.tensor([-1000.,0,1000],requires_grad=True)
        s=positive_size(raw,floor)
        self.assertTrue((s>0).all())
        s.sum().backward()
        self.assertTrue(torch.isfinite(raw.grad).all())

    def test_size_softplus_native_fp32_value_and_gradient(self):
        for dtype in (torch.float32, torch.bfloat16):
            raw = torch.tensor([-20., -8., -2., 0., 2., 19., 20., 21.],
                               dtype=dtype, requires_grad=True)
            ref = raw.detach().clone().requires_grad_()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                size = positive_size(raw, 1e-6)
            expected = torch.nn.functional.softplus(ref.float()) + 1e-6
            self.assertEqual(size.dtype, torch.float32)
            torch.testing.assert_close(size, expected, rtol=0., atol=0.)
            self.assertTrue((size >= 1e-6).all())
            g = torch.linspace(-1., 1., size.numel())
            actual, = torch.autograd.grad(size, raw, g)
            want, = torch.autograd.grad(expected, ref, g)
            self.assertTrue(torch.isfinite(actual).all())
            torch.testing.assert_close(actual, want, rtol=0., atol=0.)
            self.assertEqual(actual.dtype, dtype)
        bad = torch.tensor([float("nan"), -float("inf"), float("inf")])
        torch.testing.assert_close(positive_size(bad, 1e-6),
                                   torch.nn.functional.softplus(bad) + 1e-6,
                                   rtol=0., atol=0., equal_nan=True)

    def test_parameterize_all_sizes_preserves_raw_and_native_gradients(self):
        # Noncontiguous input, different L/W/h values, unconstrained center.
        values = torch.tensor([[2., -3., .5, 1., 0., 0., 0., 1., 0., -8., .7, 4.],
                               [-4., .1, 3., 1., 0., 0., 0., 1., 0., 21., -2., -100.]])
        for dtype in (torch.float32, torch.bfloat16):
            raw = values.to(dtype).T.contiguous().T.detach().requires_grad_()
            self.assertFalse(raw.is_contiguous())
            before = raw.detach().clone()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                plate = parameterize_plate(raw, 1e-6)
            plate.validate_shapes()
            expected = torch.nn.functional.softplus(raw[:, 9:].float()) + 1e-6
            sizes = torch.cat((plate.extent, plate.thickness), dim=-1)
            torch.testing.assert_close(sizes, expected, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(plate.center, raw[:, :3].float())
            torch.testing.assert_close(raw, before, rtol=0, atol=0)
            self.assertGreater(plate.extent[1, 0].item(), 20.)
            self.assertTrue((sizes >= 1e-6).all())
            weights = torch.tensor([[.3, -.8, 1.1], [.2, .4, -.6]])
            actual, = torch.autograd.grad((sizes * weights).sum(), raw)
            want, = torch.autograd.grad((expected * weights).sum(), raw)
            torch.testing.assert_close(actual, want)
            self.assertEqual(actual[:, :9].count_nonzero().item(), 0)
        empty = parameterize_plate(torch.empty(0, 12), 1e-6)
        empty.validate_shapes()
        self.assertEqual(empty.thickness.shape, (0, 1))

    @staticmethod
    def plate():
        return Plate(torch.tensor([[1.,2,3]]),torch.tensor([[[0.,0,1],[1,0,0],[0,1,0]]]),
                     torch.tensor([[2.,4]]),torch.tensor([[.2]]))

    def test_corners_column_axes_and_thickness(self):
        p=self.plate(); p.validate_shapes()
        expected=torch.tensor([[[1.,1,1],[1,3,1],[1,3,5],[1,1,5]]])
        torch.testing.assert_close(midplane_corners(p),expected)
        solid=solid_corners(p)
        torch.testing.assert_close(solid[:,:4,0],torch.full((1,4),.9))
        torch.testing.assert_close(solid[:,4:,0],torch.full((1,4),1.1))
        q=torch.tensor([[[.5,-1,.04],[-.2,2,-.1]]])
        torch.testing.assert_close(world_to_local(p,local_to_world(p,q)),q)

    def test_native_corners_values_and_first_gradients(self):
        from torch.utils.checkpoint import checkpoint

        # Two ordinary rotated rectangles, unequal sides, full thickness,
        # and noncontiguous storage for all live plate fields.
        rotation = rotation_6d_to_matrix(torch.tensor(
            [[1., 2., 3., -2., 1., .5], [-1., .4, 2., 2., 1., -.25]]))
        base = (torch.tensor([[.1, -.2, .3], [-.3, .2, -.1]]), rotation,
                torch.tensor([[1.3, .4], [.7, 2.1]]),
                torch.tensor([[.6], [.35]]))

        def strided(x):
            storage = torch.empty((*x.shape, 2), dtype=x.dtype)
            storage[..., 0] = x
            return storage[..., 0].requires_grad_()

        signs4 = torch.tensor([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]],
                              dtype=torch.float64)
        signs8 = torch.cat(tuple(torch.cat((signs4, signs4.new_full((4, 1), z)), -1)
                                 for z in (-1., 1.)), dim=0)
        for relative, solid, fn in (
                (True, False, lambda p: midplane_corners(p, relative=True)),
                (False, False, midplane_corners),
                (False, True, solid_corners)):
            for bf16 in (False, True):
                with self.subTest(relative=relative, solid=solid, bf16=bf16):
                    xs = [strided(x) for x in base]
                    ref = [x.detach().double().requires_grad_() for x in xs]
                    c, r, e, h = ref
                    local = (torch.cat((e, h), -1)[:, None] * signs8 * .5 if solid
                             else e[:, None] * signs4 * .5)
                    axes = r if solid else r[..., :2]
                    expected = local @ axes.transpose(-1, -2)
                    if not relative:
                        expected = expected + c[:, None]

                    def evaluate(*fields):
                        return fn(Plate(*fields))

                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        actual = checkpoint(evaluate, *xs, use_reentrant=False)
                        ordinary = evaluate(*xs)
                    self.assertEqual(actual.dtype, torch.float32)
                    torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=2e-7)
                    torch.testing.assert_close(actual, ordinary, rtol=0., atol=0.)
                    w = torch.linspace(-.8, 1.2, actual.numel()).reshape_as(actual)
                    grads = torch.autograd.grad(actual, xs, w, allow_unused=True)
                    ref_grads = torch.autograd.grad(expected, ref, w.double(), allow_unused=True)
                    for a, b in zip(grads, ref_grads):
                        if b is None:
                            self.assertIsNone(a)
                        else:
                            self.assertIsNotNone(a)
                            self.assertTrue(torch.isfinite(a).all())
                            torch.testing.assert_close(a, b.float(), rtol=2e-6, atol=2e-7)

        # Direct geometric checks: opposite faces separated by the full h
        # along n, and both face midpoints on the corresponding middle corner.
        p = Plate(*base)
        mid = midplane_corners(p)
        solid = solid_corners(p)
        torch.testing.assert_close((solid[:, :4] + solid[:, 4:]) * .5, mid)
        expected_gap = p.thickness * p.rotation[..., :, 2]
        torch.testing.assert_close(solid[:, 4:] - solid[:, :4],
                                   expected_gap[:, None].expand(-1, 4, -1))
        empty = Plate(*(x[:0] for x in base))
        self.assertEqual(midplane_corners(empty).shape, (0, 4, 3))
        self.assertEqual(solid_corners(empty).shape, (0, 8, 3))
        fixed, corners = history_geometry(empty)
        self.assertEqual(fixed.shape, (0, 12))
        self.assertEqual(corners.shape, (0, 4, 3))

        # A nonfinite participating axis is not sanitized into a finite corner.
        bad = p.rotation.clone()
        bad[0, 0, 0] = float("inf")
        self.assertFalse(torch.isfinite(midplane_corners(
            Plate(p.center, bad, p.extent, p.thickness))).all())

    def test_d4_invariant_geometry(self):
        p = Plate(torch.tensor([[.25, -.3, .1]]),
                  rotation_6d_to_matrix(torch.tensor([[1., 2., 3., -2., 1., .5]])),
                  torch.tensor([[.45, 1.25]]), torch.tensor([[.6]]))
        fixed, relative = history_geometry(p)
        n = p.rotation[..., :, 2]
        nx, ny, nz = n.unbind(-1)
        expected = torch.cat((p.center, p.extent.flip(-1), p.thickness,
                              torch.stack((nx*nx, ny*ny, nz*nz, nx*ny, nx*nz, ny*nz), -1)), -1)
        self.assertEqual(fixed.shape, (1, 12))
        torch.testing.assert_close(fixed, expected)
        torch.testing.assert_close(relative, midplane_corners(p, relative=True))
        solid = solid_corners(p)
        self.assertEqual(len(set(D4_PERMUTATIONS)), 8)
        for swap in (False, True):
            for su in (-1., 1.):
                for sv in (-1., 1.):
                    with self.subTest(swap=swap, su=su, sv=sv):
                        u, v, normal = p.rotation.unbind(-1)
                        e = p.extent
                        if swap:
                            u, v, e = v, u, e.flip(-1)
                        # Signed axis exchange is right-handed; a normal
                        # reversal interchanges the two physical faces.
                        sn = su * sv * (-1. if swap else 1.)
                        q = Plate(p.center, torch.stack((su*u, sv*v, sn*normal), -1),
                                  e, p.thickness)
                        other_fixed, other_corners = history_geometry(q)
                        torch.testing.assert_close(other_fixed, fixed)
                        perms = [perm for perm in D4_PERMUTATIONS
                                 if torch.allclose(other_corners, relative[:, list(perm)],
                                                   rtol=2e-6, atol=1e-7)]
                        self.assertEqual(len(perms), 1)
                        order = list(perms[0])
                        expected_solid = (order + [4 + j for j in order] if sn > 0
                                          else [4 + j for j in order] + order)
                        torch.testing.assert_close(solid_corners(q), solid[:, expected_solid],
                                                   rtol=2e-6, atol=1e-7)
                        torch.testing.assert_close(midplane_corners(q),
                                                   midplane_corners(p)[:, order])

    def test_stack_and_take_preserve_grad(self):
        a=torch.tensor([[.1,.2,.3,1,0,0,0,1,0,.5,.2,-2]],requires_grad=True)
        b=torch.tensor([[.2,.3,.4,0,1,0,0,0,1,.4,.1,-3]],requires_grad=True)
        p=stack_plates([parameterize_plate(a,1e-6),parameterize_plate(b,1e-6)])
        p=take_plates(p,torch.tensor([1,0]))
        (midplane_corners(p).square().sum()+p.thickness.sum()).backward()
        for raw in (a,b):
            self.assertIsNotNone(raw.grad)
            self.assertTrue(torch.isfinite(raw.grad).all())
            self.assertGreater(raw.grad.abs().sum().item(),0)

    def test_raw_finite_guard_and_terminal_exclusion(self):
        raw=torch.tensor([[0.,0,0,1,0,0,0,1,0,0,0,0]])
        p=parameterize_plate(raw,1e-6)
        self.assertTrue(geometry_is_finite(raw,p))
        invalid=raw.clone(); invalid[:,9]=-float("inf")
        # Softplus maps -inf to the floor; raw must still reject it.
        mapped=parameterize_plate(invalid,1e-6)
        self.assertTrue(torch.isfinite(mapped.extent).all())
        self.assertFalse(geometry_is_finite(invalid,mapped))
        require_finite_predictions([raw],[p],[torch.tensor([-2.]),torch.tensor([1.])])
        with self.assertRaises(FloatingPointError):
            require_finite_predictions([invalid],[mapped],[torch.tensor([-2.]),torch.tensor([1.])])
        with self.assertRaises(FloatingPointError):
            require_finite_predictions([raw],[p],[torch.tensor([-2.]),torch.tensor([float("nan")])])

    def test_packed_prediction_guard_boundaries_and_all_fields(self):
        from rgformer import geometry

        n = 513
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                raw_bank = torch.tensor([[.1, -.2, .3, 1., 0., 0., 0., 1., 0.,
                                          .4, .2, -3.]], device=device).repeat(n, 1)
                raw_bank.requires_grad_()
                whole = parameterize_plate(raw_bank, 1e-6)
                # Noncontiguous rotation views are legal FP32 geometry.
                # Identity rotations stay identical on transpose.
                rotation = whole.rotation.transpose(1, 2)
                self.assertFalse(rotation.is_contiguous())
                raw = [raw_bank[i:i+1] for i in range(n)]
                plates = [Plate(whole.center[i:i+1], rotation[i:i+1],
                                whole.extent[i:i+1], whole.thickness[i:i+1])
                          for i in range(n)]
                logit_bank = torch.linspace(-3., 3., n+1, device=device,
                                             requires_grad=True)
                logits = list(logit_bank.unbind())
                seen = []
                original_isfinite = torch.isfinite

                def check(value):
                    seen.append((value.numel(), value.dtype, str(value.device),
                                 value.requires_grad))
                    return original_isfinite(value)

                # Execute the genuine guard under the same possible AMP
                # context as a caller. Every checked value is still FP32.
                amp = device == "cpu" or torch.cuda.is_bf16_supported()
                with patch.object(torch, "isfinite", side_effect=check):
                    with torch.autocast(device_type=torch.device(device).type,
                                        dtype=torch.bfloat16, enabled=amp):
                        require_finite_predictions(raw, plates, logits)
                self.assertEqual([x[0] for x in seen], [7168, 7168, 29])
                self.assertTrue(all(dt == torch.float32 and dev == str(raw_bank.device)
                                    and not grad for _, dt, dev, grad in seen))
                self.assertIsNone(raw_bank.grad)
                self.assertIsNone(logit_bank.grad)

                # Cross both the real default pack boundary and the last
                # partial block. Non-finiteness in every field must
                # reject, even when a raw -inf maps to a finite size.
                for step, field, bad in (
                        (0, "raw", -float("inf")),
                        (255, "center", float("nan")),
                        (256, "rotation", float("inf")),
                        (256, "extent", -float("inf")),
                        (512, "thickness", float("nan")),
                        (256, "logit", -float("inf")),
                        (513, "logit", float("nan"))):
                    with self.subTest(step=step, field=field):
                        r, p, e = list(raw), list(plates), list(logits)
                        if field == "raw":
                            r[step] = raw[step].detach().clone()
                            r[step][0, 9] = bad
                            p[step] = parameterize_plate(r[step], 1e-6)
                            self.assertTrue(torch.isfinite(p[step].extent).all().item())
                        elif field == "logit":
                            e[step] = logits[step].detach().new_tensor(bad)
                        else:
                            values = p[step].as_dict()
                            values[field] = values[field].detach().clone()
                            values[field][(..., 0)] = bad
                            p[step] = Plate.from_mapping(values)
                        seen.clear()
                        with patch.object(torch, "isfinite", side_effect=check):
                            with self.assertRaisesRegex(
                                    FloatingPointError, "non-finite ADD geometry or EOS"):
                                require_finite_predictions(r, p, e)
                        # No early per-block host branch or skipped terminal
                        # logit, even for the first block's invalid value.
                        self.assertEqual([x[0] for x in seen], [7168, 7168, 29])

                # The guard does not change the live original predictions.
                self.assertTrue(torch.isfinite(raw_bank).all().item())
                self.assertTrue(torch.isfinite(logit_bank).all().item())
                stacked = stack_plates(plates)
                (stacked.center.sum() + stacked.extent.sum() +
                 stacked.thickness.sum() + logit_bank.sum()).backward()
                self.assertTrue(torch.isfinite(raw_bank.grad).all().item())
                self.assertTrue((raw_bank.grad[:, :3] == 1).all().item())
                self.assertTrue((raw_bank.grad[:, 9:] > 0).all().item())
                self.assertTrue((logit_bank.grad == 1).all().item())

    def test_packed_prediction_guard_rejects_bad_metadata_before_promotion(self):
        raw = torch.tensor([[0., 0., 0., 1., 0., 0., 0., 1., 0., .2, .3, -3.]])
        plate = parameterize_plate(raw, 1e-6)
        logits = [torch.tensor([-2.]), torch.tensor([1.])]
        require_finite_predictions([raw], [plate], logits)
        # A scalar logit is equivalent to the decoder's single-element
        # tensor; retain this helper's zero-ADD boundary as well.
        require_finite_predictions([], [], [torch.tensor(1.)])
        for r, p, e in (
                ([raw.double()], [plate], logits),
                ([raw.reshape(12)], [plate], logits),
                ([raw.repeat(2, 1)], [plate], logits),
                ([raw], [Plate(plate.center.double(), plate.rotation,
                               plate.extent, plate.thickness)], logits),
                ([raw], [Plate(plate.center, plate.rotation,
                               plate.extent[:, :1], plate.thickness)], logits),
                ([raw], [plate], [logits[0].double(), logits[1]]),
                ([raw], [plate], [torch.zeros(2), logits[1]]),
                ([], [plate], logits),
                ([raw], [plate], logits[:1])):
            with self.assertRaises(ValueError):
                require_finite_predictions(r, p, e)

    def test_prediction_boundary_shapes_devices_and_empty_geometry(self):
        # Degenerate rotation input, zero center/logits and empty geometry
        # are ordinary legal cases, not a numerical error.
        raw = torch.zeros(1, 12, requires_grad=True)
        plate = parameterize_plate(raw, 1e-6)
        plate.validate_shapes(count=1, device=raw.device)
        self.assertTrue(geometry_is_finite(raw, plate))
        empty_raw = raw[:0]
        empty = parameterize_plate(empty_raw, 1e-6)
        empty.validate_shapes(count=0, device=raw.device)
        self.assertTrue(geometry_is_finite(empty_raw, empty))
        require_finite_predictions([], [], [torch.tensor(0.)], device=raw.device)

        # Reject before a cast, flatten or cat can hide bad metadata.
        with self.assertRaises(ValueError):
            plate.validate_shapes(count=2)
        with self.assertRaises(ValueError):
            plate.validate_shapes(device=torch.device("meta"))
        with self.assertRaises(ValueError):
            geometry_is_finite(raw.double(), plate)
        with self.assertRaises(ValueError):
            geometry_is_finite(raw, empty)
        with self.assertRaises(ValueError):
            require_finite_predictions([raw], [plate],
                [torch.zeros(1), torch.zeros(1, 1)], device=raw.device)
        with self.assertRaises(ValueError):
            require_finite_predictions([raw], [plate],
                [torch.zeros(1), torch.zeros(1)], device=torch.device("meta"))
        with self.assertRaises(ValueError):
            require_finite_predictions([raw], [plate],
                [torch.zeros(1), torch.empty(1, device="meta")], device=raw.device)

    def test_fp32_inside_cpu_autocast(self):
        x=torch.tensor([[0.,0,0,1,0,0,0,1,0,0,0,0]],requires_grad=True)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            p=parameterize_plate(x,1e-6)
            y=midplane_corners(p)
            z=solid_corners(p)
        self.assertEqual(y.dtype,torch.float32)
        self.assertEqual(z.dtype,torch.float32)
        (y.square().sum()+z.square().sum()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
