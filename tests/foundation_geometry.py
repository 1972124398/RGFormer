import math
from decimal import Decimal, localcontext
import unittest
from unittest.mock import patch

import torch

from rgformer.geometry import (
    Plate, D4_PERMUTATIONS, rotation_6d_to_matrix, positive_size, size_initial_bias,
    parameterize_plate, midplane_corners, solid_corners, stack_plates, take_plates,
    local_to_world, world_to_local, history_geometry, geometry_is_finite,
    require_finite_predictions, spatial_norm, spatial_norm_half_units, spatial_dot3,
)


def _stored_axis_rotation_reference(raw):
    """Independent FP64 cross reference at the DESIGN's represented FP32 axes.

    The raw-to-unit FP32 rounding is deliberately not changed: test the
    cross determinant and its fallback, not a different precision policy.
    Derivatives of the two input normalizations use the analytical FP64
    normalized-vector expression evaluated at the original raw coordinates.
    """
    a, b = raw[..., :3], raw[..., 3:]

    def unit32(x, fallback):
        d = x.abs().amax(-1, keepdim=True).clamp_min(1e-6)
        y = x / d
        small = y.norm(dim=-1, keepdim=True) < 1e-6 / d
        safe = torch.where(small, fallback, y)
        return safe / safe.norm(dim=-1, keepdim=True), small

    def unit64(x):
        return x / x.norm(dim=-1, keepdim=True)

    with torch.no_grad():
        x_axis = torch.zeros_like(a)
        x_axis[..., 0] = 1
        u32, a_small = unit32(a, x_axis)
        axis = torch.nn.functional.one_hot(u32.abs().argmin(-1), 3).float()
        b32, b_small = unit32(b, axis)
        q = torch.cross(u32.double(), b32.double(), dim=-1)
        # Retain the specified FP32 vector_norm and strict threshold.
        parallel = q.float().norm(dim=-1, keepdim=True) < 1e-6

    ua = unit64(torch.where(a_small, x_axis.double(), a.double()))
    ub = unit64(torch.where(b_small, axis.double(), b.double()))
    u = ua + (u32.double() - ua).detach()
    bhat = ub + (b32.double() - ub).detach()
    bhat = torch.where(parallel, axis.double(), bhat)
    n0 = unit64(torch.cross(u, bhat, dim=-1))
    v = unit64(torch.cross(n0, u, dim=-1))
    return (torch.stack((u, v, torch.cross(u, v, dim=-1)), -1),
            parallel.squeeze(-1), u32, b32, q)


def _near_collinear_rotation_cases():
    # Real represented raw 6D vectors near the strict threshold, including
    # the two opposite kinds of incorrect old fallback decisions.
    raw = torch.tensor([
        [-0.9614366292953491, -0.13522200286388397, 0.23948845267295837,
         -0.96143639087677, -0.1352221816778183, 0.23948940634727478],
        [0.8043416142463684, 0.5319147706031799, 0.2647665739059448,
         0.8043420910835266, 0.5319138765335083, 0.2647668421268463],
    ], dtype=torch.float32)
    return torch.cat((raw, -raw, torch.tensor([
        [1., 0., 0., 1., 0., 0.], [0., 0., 0., 0., 0., 0.]])), dim=0)


class TestPlateGeometry(unittest.TestCase):
    def assert_rotation(self, r):
        self.assertEqual(r.dtype,torch.float32)
        self.assertTrue(torch.isfinite(r).all())
        eye=torch.eye(3).expand_as(r)
        torch.testing.assert_close(r.transpose(-1,-2)@r,eye,rtol=1e-5,atol=1e-5)
        torch.testing.assert_close(torch.linalg.det(r),torch.ones(r.shape[:-2]),rtol=1e-5,atol=1e-5)

    def test_corner_stable_forward_ad(self):
        from fractions import Fraction
        from rgformer import geometry as geometry_module
        from torch.autograd import forward_ad as ad

        # A genuine rotated rectangle: the x coordinate of corner (+,+)
        # has a cancelling primal pair. The old grad-enabled dual path
        # differentiated both the numerical recovery and its live anchor.
        k = torch.tensor(0.70710677).item()
        r = torch.tensor([[[k, -k, 0.], [k, k, 0.], [0., 0., 1.]]])
        e = torch.ones(1, 2)
        c = torch.zeros(1, 3)
        h = torch.ones(1, 1)
        de = torch.tensor([[2., 0.]])
        with ad.dual_level():
            dual = ad.make_dual(e.clone().requires_grad_(), de)
            p, tangent = ad.unpack_dual(midplane_corners(
                Plate(c, r, dual, h), relative=True))
            self.assertEqual(p[0, 2, 0].item(), 0.)
            self.assertEqual(tangent[0, 2, 0].item(), k)
            grad, = torch.autograd.grad(p[0, 2, 0], dual)
            torch.testing.assert_close(grad, torch.tensor([[k/2, -k/2]]),
                                       rtol=0., atol=0.)

        # Valid stored rotation axes with independent Plate directions.
        # Rows cover joint wide cancellation, two half-minsubs, half-unit
        # overflow avoidance, real final overflow and center/normal rescue.
        u, maximum = 2.**-149, torch.finfo(torch.float32).max
        n = 7
        rotation = torch.eye(3).expand(n, 3, 3).clone()
        rotation[0] = r[0]
        extent = torch.ones(n, 2)
        thickness = torch.ones(n, 1)
        dc = torch.zeros(n, 3)
        dr = torch.zeros(n, 3, 3)
        de = torch.zeros(n, 2)
        dt = torch.zeros(n, 1)
        de[0, 0] = 2.
        dc[1, 0] = -2.**100
        dr[1, 0, :2] = torch.tensor([2.**101, 2.])
        dr[2, 0, :2] = u
        dr[3, 0, :2] = maximum
        extent[4, 0] = maximum
        dr[4, 0, 0] = 4.
        # Products of full stored inputs separately overflow, but their
        # combined physical tangent is representable (one residual unit).
        extent[5, 0] = 2.**100
        thickness[5, 0] = 2.**100
        dr[5, 0, 0], dr[5, 0, 2] = 2.**40, -2.**40
        dr[5, 0, 1] = 2.
        # Pre-halving the extent/direction would lose this contribution.
        de[6, 0] = u
        dr[6, 0, 1] = u
        # Noncontiguous banks with real stored FP32 values.
        def strided(x):
            storage = torch.empty((*x.shape, 2), dtype=x.dtype)
            storage[..., 0] = x
            return storage[..., 0]

        fields = [strided(x) for x in (torch.zeros(n, 3), rotation, extent, thickness)]
        dirs = [strided(x) for x in (dc, dr, de, dt)]
        signs4 = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        signs8 = tuple((*s, z) for z in (-1, 1) for s in signs4)

        def nearest(value):
            # Independent exact rational to FP32 nearest-even, including
            # subnormal ties and the midpoint to infinity. No FP32 arithmetic.
            if not value:
                return 0.
            negative = value < 0
            v = abs(value)
            if v >= Fraction(2**128 - 2**103):
                return -float("inf") if negative else float("inf")
            exp = v.numerator.bit_length() - v.denominator.bit_length()
            if v < Fraction(2) ** exp:
                exp -= 1
            unit = Fraction(2) ** max(-149, exp - 23)
            q, rem = divmod(v, unit)
            if rem * 2 > unit or (rem * 2 == unit and q % 2):
                q += 1
            return float((-1 if negative else 1) * q * unit)

        def reference(relative, solid):
            values = []
            for i in range(n):
                row = []
                for signs in signs8 if solid else signs4:
                    coord = []
                    for j in range(3):
                        total = Fraction(0 if relative else dc[i, j].item())
                        for a, sign in enumerate(signs):
                            ex = extent[i, a] if a < 2 else thickness[i, 0]
                            dx = de[i, a] if a < 2 else dt[i, 0]
                            total += sign * (
                                Fraction(dx.item()) * Fraction(rotation[i, j, a].item())
                                + Fraction(ex.item()) * Fraction(dr[i, j, a].item())) / 2
                        coord.append(nearest(total))
                    row.append(coord)
                values.append(row)
            return torch.tensor(values, dtype=torch.float32)

        for relative, solid, fn in (
                (True, False, lambda p: midplane_corners(p, relative=True)),
                (False, False, midplane_corners), (False, True, solid_corners)):
            ref = reference(relative, solid)
            expected_primal = fn(Plate(*fields))
            for grad_enabled in (True, False):
                # Exercise actual candidate chunking without a large bank.
                with patch.object(geometry_module, "_CORNER_JVP_REPAIR_ITEMS", 14), \
                        torch.set_grad_enabled(grad_enabled), \
                        torch.autocast("cpu", dtype=torch.bfloat16), ad.dual_level():
                    primals = [x.detach().requires_grad_(grad_enabled) for x in fields]
                    p, d = ad.unpack_dual(fn(Plate(*[
                        ad.make_dual(x, y) for x, y in zip(primals, dirs)])))
                    torch.testing.assert_close(p, expected_primal, rtol=0., atol=0.,
                                               equal_nan=True)
                    torch.testing.assert_close(d, ref, rtol=0., atol=0.)
                    self.assertEqual(d.dtype, torch.float32)
            if relative:
                torch.testing.assert_close(ref[:, :2], -ref[:, 2:], rtol=0., atol=0.)

        # Center-only and thickness-only, empty geometry, and a real
        # nonfinite direction must not be mistaken for a finite factor.
        with ad.dual_level():
            d = ad.make_dual(c, torch.ones_like(c))
            p, tangent = ad.unpack_dual(solid_corners(Plate(d, r, e, h)))
            torch.testing.assert_close(tangent, torch.ones_like(p), rtol=0., atol=0.)
            self.assertIsNone(ad.unpack_dual(midplane_corners(
                Plate(d, r, e, h), relative=True)).tangent)
            th = ad.make_dual(h, torch.full_like(h, 2.))
            _, tangent = ad.unpack_dual(solid_corners(Plate(c, r, e, th)))
            torch.testing.assert_close(tangent[0, :4, 2], -torch.ones(4))
            torch.testing.assert_close(tangent[0, 4:, 2], torch.ones(4))
            bad = ad.make_dual(e, torch.tensor([[float("inf"), 0.]]))
            self.assertFalse(torch.isfinite(ad.unpack_dual(midplane_corners(
                Plate(c, r, bad, h), relative=True)).tangent).all())
            empty = ad.make_dual(e[:0], de[:0])
            self.assertEqual(ad.unpack_dual(solid_corners(
                Plate(c[:0], r[:0], empty, h[:0]))).tangent.shape, (0, 8, 3))

        # D4 signed axis exchange of primal and tangent at ordinary scales.
        with ad.dual_level():
            rr = ad.make_dual(r, torch.tensor(
                [[[.125, .25, 0.], [.5, -.125, 0.], [0., 0., 0.]]]))
            ee = ad.make_dual(e, de[:1])
            baseline = ad.unpack_dual(midplane_corners(
                Plate(c, rr, ee, h), relative=True)).tangent
            for swap in (False, True):
                for su in (-1., 1.):
                    for sv in (-1., 1.):
                        a, b, normal = rr.unbind(-1)
                        er = ee
                        if swap:
                            a, b, er = b, a, ee.flip(-1)
                        rot = torch.stack((su*a, sv*b,
                                           su*sv*(-1. if swap else 1.)*normal), -1)
                        d = ad.unpack_dual(midplane_corners(
                            Plate(c, rot, er, h), relative=True)).tangent
                        self.assertTrue(any(torch.equal(d, baseline[:, list(perm)])
                                            for perm in D4_PERMUTATIONS))

    def test_corner_forward_ad_preserves_reverse_and_mixed_graph(self):
        from torch.autograd import forward_ad as ad

        # Ordinary primal reverse graph and reverse-on-forward graph,
        # compared against independent FP64 matrix formulas.
        base = self.plate()
        xs = [v.clone().requires_grad_() for v in base.as_dict().values()]
        dirs = [torch.linspace(-.375, .625, v.numel()).reshape_as(v)
                .requires_grad_() for v in xs]
        w = torch.linspace(-.75, .875, 24).reshape(1, 8, 3)
        signs = torch.tensor([[-1., -1., -1.], [1., -1., -1.],
                              [1., 1., -1.], [-1., 1., -1.],
                              [-1., -1., 1.], [1., -1., 1.],
                              [1., 1., 1.], [-1., 1., 1.]], dtype=torch.float64)
        with ad.dual_level():
            p, tangent = ad.unpack_dual(solid_corners(Plate(*[
                ad.make_dual(x, d) for x, d in zip(xs, dirs)])))
            ordinary = solid_corners(Plate(*xs))
            torch.testing.assert_close(p, ordinary, rtol=0., atol=0.)
            actual_grad = torch.autograd.grad(p, xs, w, retain_graph=True)
            expected_grad = torch.autograd.grad(ordinary, xs, w, retain_graph=True)
            for actual, expected in zip(actual_grad, expected_grad):
                torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
            actual_mixed = torch.autograd.grad((tangent*w).sum(), xs[1:]+dirs,
                                               allow_unused=False)
        cx, rx, ex, hx = [x.detach().double().requires_grad_() for x in xs]
        dc, dr, de, dh = [d.detach().double().requires_grad_() for d in dirs]
        size, dsize = torch.cat((ex, hx), -1), torch.cat((de, dh), -1)
        ref = dc[:, None] + ((dsize[:, None]*signs*.5) @ rx.transpose(-1, -2)
                            + (size[:, None]*signs*.5) @ dr.transpose(-1, -2))
        torch.testing.assert_close(tangent, ref.float(), rtol=2e-6, atol=1e-7)
        mixed = torch.autograd.grad((ref*w.double()).sum(), (rx, ex, hx, dc, dr, de, dh))
        for actual, expected in zip(actual_mixed, mixed):
            torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=1e-7)

    def test_spatial_norm_stable_forward_ad(self):
        # Exact stored-word dot and high-precision sqrt reference. A
        # float64 dot alone loses the central residual in the first row.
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
        # Noncontiguous storage, including all-zero and wide rows.
        x, dx = x.T.contiguous().T, dx.T.contiguous().T
        for packed in (False, True):
            for grad in (True, False):
                with torch.set_grad_enabled(grad), torch.autograd.forward_ad.dual_level():
                    v = x.detach().requires_grad_(grad)
                    dual = torch.autograd.forward_ad.make_dual(v, dx)
                    if packed:
                        result, units = spatial_norm_half_units(dual)
                        self.assertIsNone(torch.autograd.forward_ad.unpack_dual(units).tangent)
                    else:
                        result, units = spatial_norm(dual), torch.zeros(x.shape[0], dtype=torch.bool)
                    primal, tangent = torch.autograd.forward_ad.unpack_dual(result)
                    expected_primal = (spatial_norm_half_units(x)[0] if packed
                                       else spatial_norm(x))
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
                    # Selected lanes must preserve the exact small storage
                    # word, including signed subnormal and overflow units.
                    self.assertEqual(tangent[0].item(), torch.tensor(1/math.sqrt(3)).item())
                    self.assertEqual(tangent[1].item(), -tangent[0].item())
                    self.assertEqual(tangent[3].item(), u / (2 if units[3] else 1))
                    self.assertEqual(tangent[4].item(), u)
                    self.assertEqual(tangent[6].item(), -u)
                    self.assertEqual(tangent[5].item(), 0.)
                    self.assertEqual(bool(torch.isfinite(tangent[2])), packed)
        # Compare both inputs of the mixed derivative on a normal row.
        x = torch.tensor([[.7, -.4, 1.2]], requires_grad=True)
        dx = torch.tensor([[.2, .3, -.5]], requires_grad=True)
        with torch.autograd.forward_ad.dual_level():
            v = torch.autograd.forward_ad.make_dual(x, dx)
            _, tangent = torch.autograd.forward_ad.unpack_dual(spatial_norm(v))
            actual = torch.autograd.grad(tangent.sum(), (x, dx))
        a, b = x.detach().double().requires_grad_(), dx.detach().double().requires_grad_()
        ref = (a*b).sum(-1)/a.norm(dim=-1)
        for got, want in zip(actual, torch.autograd.grad(ref.sum(), (a, b))):
            torch.testing.assert_close(got, want.float(), rtol=3e-6, atol=1e-8)
        with torch.no_grad(), torch.autograd.forward_ad.dual_level():
            bad = torch.tensor([[float("nan"), 1., 0.], [1., 0., 0.]])
            dv = torch.tensor([[1., 1., 1.], [float("inf"), 0., 0.]])
            _, result = torch.autograd.forward_ad.unpack_dual(
                spatial_norm(torch.autograd.forward_ad.make_dual(bad, dv)))
            self.assertTrue(torch.isnan(result[0]))
            self.assertTrue(torch.isinf(result[1]))

    def test_spatial_dot_stable_forward_ad(self):
        # Two tangent banks must be reduced jointly, even when either
        # directional dot separately overflows. Test scalar and broadcast
        # prefixes, detached subtraction metadata, signed subnormal ties.
        u = 2.0**-149
        a = torch.tensor([[2.**100, 1., 2.**100],
                          [0.5, 0., 0.], [1., 1., 1.]])
        b = torch.tensor([[2.**100, 1., 2.**100],
                          [0.5, 0., 0.], [1., 1., 1.]])
        da = torch.tensor([[2.**100, 1., 0.], [u, 0., 0.], [2.**100, 1., -2.**100]])
        db = torch.tensor([[-2.**100, 2., 0.], [u, 0., 0.], [0., 0., 0.]])
        for grad in (True, False):
            with torch.set_grad_enabled(grad), torch.autograd.forward_ad.dual_level():
                dual_a = torch.autograd.forward_ad.make_dual(a.requires_grad_(grad), da)
                dual_b = torch.autograd.forward_ad.make_dual(b.requires_grad_(grad), db)
                tail = torch.autograd.forward_ad.make_dual(torch.zeros_like(b), torch.ones_like(b))
                primal, tangent = torch.autograd.forward_ad.unpack_dual(
                    spatial_dot3(dual_a, dual_b, right_tail=tail))
                torch.testing.assert_close(primal, spatial_dot3(a, b), rtol=0, atol=0)
                torch.testing.assert_close(tangent, torch.tensor([3., u, 1.]), rtol=0, atol=0)
                _, scalar = torch.autograd.forward_ad.unpack_dual(
                    spatial_dot3(dual_a[2], b[2]))
                self.assertEqual(scalar.item(), 1.)
                _, neg = torch.autograd.forward_ad.unpack_dual(
                    spatial_dot3(-dual_a[1], dual_b[1]))
                self.assertEqual(neg.item(), -u)
        # Broadcast both original operands; the analytic mixed derivative
        # and the primal VJP of the dual path agree with independent math.
        a = torch.tensor([[[.3, .8, -.2]], [[.5, -.1, .7]]], requires_grad=True)
        b = torch.tensor([[.4, .2, .1], [-.8, .3, .5]], requires_grad=True)
        da = torch.full_like(a, .25, requires_grad=True)
        db = torch.full_like(b, -.15, requires_grad=True)
        with torch.autograd.forward_ad.dual_level():
            av = torch.autograd.forward_ad.make_dual(a, da)
            bv = torch.autograd.forward_ad.make_dual(b, db)
            primal, tangent = torch.autograd.forward_ad.unpack_dual(spatial_dot3(av, bv))
            gp = torch.autograd.grad(primal.sum(), (a, b), retain_graph=True)
            gt = torch.autograd.grad(tangent.sum(), (a, b, da, db))
        aa, bb, ad, bd = [v.detach().double().requires_grad_() for v in (a, b, da, db)]
        expected = (ad*bb+aa*bd).sum(-1)
        torch.testing.assert_close(tangent, expected.float(), rtol=3e-6, atol=1e-8)
        for got, want in zip(gp, torch.autograd.grad((aa*bb).sum(), (aa, bb), retain_graph=True)):
            torch.testing.assert_close(got, want.float(), rtol=2e-6, atol=1e-8)
        for got, want in zip(gt, torch.autograd.grad(expected.sum(), (aa, bb, ad, bd))):
            torch.testing.assert_close(got, want.float(), rtol=2e-6, atol=1e-8)
        with torch.no_grad(), torch.autograd.forward_ad.dual_level():
            bad = torch.autograd.forward_ad.make_dual(
                torch.ones(2, 3), torch.tensor([[float("inf"), 0., 0.],
                                               [torch.finfo(torch.float32).max, 0., 0.]]))
            _, tangent = torch.autograd.forward_ad.unpack_dual(
                spatial_dot3(bad, torch.tensor([[0., 1., 1.], [2., 1., 1.]])))
            self.assertTrue(torch.isnan(tangent[0]))
            self.assertTrue(torch.isposinf(tangent[1]))

    def test_spatial_norm_scaled_fp32_and_gradients(self):
        # Independent float64 reference; the final norms are FP32-representable
        # even when the unscaled FP32 sum of squares is not.
        x = torch.tensor([[0., 0., 0.], [1e-30, -2e-30, 2e-30],
                          [1e20, -2e20, 2e20], [3., 4., 0.]],
                         dtype=torch.float32, requires_grad=True)
        ref = x.detach().double().requires_grad_()
        expected = torch.linalg.vector_norm(ref, dim=-1)
        expected.sum().backward()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = spatial_norm(x)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=0.)
        actual.sum().backward()
        torch.testing.assert_close(x.grad, ref.grad.float(), rtol=2e-6, atol=2e-7)
        self.assertEqual(spatial_norm(x, keepdim=True).shape, (4, 1))
        bad = torch.tensor([[float("nan"), 0., 0.],
                            [float("inf"), 0., 0.], [3e38, 3e38, 0.]])
        self.assertTrue((~torch.isfinite(spatial_norm(bad))).all())

    def test_spatial_norm_vjp_keeps_representable_gradients(self):
        x = torch.tensor([[[3e-25, 4e-25, 0.], [3e25, -4e25, 0.],
                           [0., 0., 0.], [1., -1., 1.]],
                          [[1e-20, -2e-20, 3e-20], [-3e20, 4e20, 0.],
                           [4e-40, -3e-40, 0.], [-2., 3., 4.]]],
                         dtype=torch.float32, requires_grad=True)
        upstream = torch.tensor([[[1e-25], [1e25], [1.], [-.75]],
                                 [[-1e-20], [1e20], [1e-10], [2.]]],
                                dtype=torch.float32)
        # Compute a separate double-precision mathematical reference,
        # including the chosen zero subgradient, on the represented input.
        ref = x.detach().double().requires_grad_()
        expected = torch.linalg.vector_norm(ref, dim=-1, keepdim=True)
        expected.backward(upstream.double())
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = spatial_norm(x, keepdim=True)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=0.)
        actual.backward(upstream)
        self.assertTrue(torch.isfinite(x.grad).all())
        torch.testing.assert_close(x.grad, ref.grad.float(), rtol=3e-6, atol=0.)
        self.assertEqual(x.grad[0, 2].count_nonzero().item(), 0)
        with torch.no_grad():
            torch.testing.assert_close(spatial_norm(x), actual.squeeze(-1),
                                       rtol=0., atol=0.)

    def test_spatial_norm_vjp_recovers_tiny_direction_components(self):
        # The direction x_i / ||x|| may be smaller than the least FP32
        # subnormal although the *final* upstream-weighted gradient is not.
        # Compare the actual shared kernel against a separate FP64 norm.
        info = torch.finfo(torch.float32)
        unit = torch.nextafter(torch.tensor(0.), torch.tensor(1.)).item()
        x = torch.tensor([
            [[1e30, 1e-30, -2e-30], [1e20, 1e-20, 2e-24],
             [info.max, unit, -unit], [1e-5, unit, -unit]],
            [[-1e-30, 1e-10, unit], [1e-20, 0., 0.],
             [0., 0., 0.], [.3, -.4, .8]],
        ], requires_grad=True)
        g = torch.tensor([[[1e30], [-1e20], [info.max], [1e30]],
                          [[0.], [-1.], [1.], [.7]]])
        ref = x.detach().double().requires_grad_()
        expected = torch.linalg.vector_norm(ref, dim=-1, keepdim=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = spatial_norm(x, keepdim=True)
        with torch.no_grad():
            torch.testing.assert_close(actual, spatial_norm(x, keepdim=True),
                                       rtol=0., atol=0.)
        torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=0.)
        expected_grad, = torch.autograd.grad(expected, ref, g.double())
        actual_grad, = torch.autograd.grad(actual, x, g)
        torch.testing.assert_close(actual_grad, expected_grad.float(),
                                   rtol=3e-6, atol=0.)
        self.assertEqual(actual_grad[0, 2, 1].item(), unit)
        self.assertEqual(actual_grad[0, 2, 2].item(), -unit)
        self.assertEqual(actual_grad[1, 0].count_nonzero().item(), 0)
        self.assertEqual(actual_grad[1, 2].count_nonzero().item(), 0)

    def test_spatial_norm_tiny_direction_mixed_nonfinite_rows(self):
        # A genuinely invalid input must remain visible; inactive fallback
        # arithmetic must not affect other rows or the zero convention.
        x = torch.tensor([[1e30, -1e-30, 0.],
                          [float("nan"), 0., 0.],
                          [float("inf"), 1., 0.],
                          [0., 0., 0.]], requires_grad=True)
        g = torch.tensor([-1e30, 1., 1., 1.])
        distance = spatial_norm(x)
        self.assertTrue((~torch.isfinite(distance[1:3])).all())
        grad, = torch.autograd.grad(distance, x, g)
        torch.testing.assert_close(grad[0], torch.tensor([-1e30, 1e-30, 0.]),
                                   rtol=2e-6, atol=0.)
        self.assertTrue((~torch.isfinite(grad[1:3])).any(dim=-1).all())
        torch.testing.assert_close(grad[3], torch.zeros(3), rtol=0., atol=0.)

    def test_continuous_geometry_tiny_direction_reference_gradient(self):
        from rgformer.neighborhood import ContinuousGeometry

        # Actual CGC continuous references and descriptor, not a replacement
        # neighborhood. Only one directed distance receives a gradient.
        refs = torch.tensor([[[0., 0., 0.], [1e30, 1e-30, -2e-30]]],
                            requires_grad=True)
        geometry = ContinuousGeometry(refs)
        delta, distance = geometry.raw_edges(0, 1)
        eta = geometry.descriptor(delta, distance, 1.)
        g = torch.zeros_like(eta)
        g[0, 0, 1, 3] = 1e30
        actual, = torch.autograd.grad(eta, refs, g)
        ref = refs.detach().double().requires_grad_()
        d = torch.linalg.vector_norm(ref[:, 1] - ref[:, 0], dim=-1)
        expected, = torch.autograd.grad(d, ref, torch.tensor([1e30]).double())
        torch.testing.assert_close(actual, expected.float(), rtol=3e-6, atol=0.)
        self.assertTrue((actual[0, 1, 1:] != 0).all())

    def test_spatial_norm_higher_order_ordinary_nonzero_reference(self):
        x = torch.tensor([[.3, -.4, .8], [1., 1., -1.]], requires_grad=True)
        ref = x.detach().double().requires_grad_()
        g = torch.tensor([.7, -1.2])
        direction = torch.tensor([[.4, .2, -.1], [-.2, .9, .6]])
        actual, = torch.autograd.grad(spatial_norm(x), x, g, create_graph=True)
        expected, = torch.autograd.grad(torch.linalg.vector_norm(ref, dim=-1),
                                        ref, g.double(), create_graph=True)
        hess_vec, = torch.autograd.grad((actual * direction).sum(), x)
        expected_hess_vec, = torch.autograd.grad((expected * direction.double()).sum(), ref)
        torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(hess_vec, expected_hess_vec.float(), rtol=3e-6, atol=2e-7)

    def test_rotation_6d_and_fallback(self):
        x=torch.tensor([[1.,0,0,0,1,0],[0,1,0,0,0,1],
                        [0,0,0,0,0,0],[1e-20,0,0,1,0,0],
                        [1,0,0,1,1e-8,0],[1e30,1e30,0,0,1e30,1e30]])
        r=rotation_6d_to_matrix(x)
        self.assert_rotation(r)
        torch.testing.assert_close(r[0],torch.eye(3))
        torch.testing.assert_close(r[1],torch.tensor([[0.,0,1],[1,0,0],[0,1,0]]))
        torch.testing.assert_close(r[2],torch.eye(3))
        torch.testing.assert_close(r[4],torch.eye(3))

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

    def test_rotation_cross_retains_near_collinear_fallback(self):
        from rgformer.geometry import _rotation_cross

        # Exercise actual parameterization for a substantial set of
        # ordinary-scale near-parallel inputs, not just the private operator.
        gen = torch.Generator().manual_seed(7101)
        a = torch.randn(16384, 3, generator=gen)
        a = a / a.norm(dim=-1, keepdim=True)
        d = torch.randn(a.shape, generator=gen)
        d = d - (d * a).sum(-1, keepdim=True) * a
        d = d / d.norm(dim=-1, keepdim=True)
        b = a + d * (0.90 + 0.2 * torch.rand((len(a), 1), generator=gen)) * 1e-6
        raw = torch.cat((torch.cat((a, b), -1), _near_collinear_rotation_cases()))
        expected, parallel, u32, b32, q = _stored_axis_rotation_reference(raw)
        actual_q = _rotation_cross(u32, b32)
        torch.testing.assert_close(actual_q, q.float(), rtol=2e-7, atol=1e-13)
        torch.testing.assert_close(actual_q.norm(dim=-1) < 1e-6, parallel)
        self.assertTrue(parallel[:len(a)].any())
        self.assertTrue((~parallel[:len(a)]).any())
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = rotation_6d_to_matrix(raw)
        self.assert_rotation(actual)
        torch.testing.assert_close(actual, expected.float(), rtol=4e-6, atol=6e-7)
        torch.testing.assert_close(actual, rotation_6d_to_matrix(raw), rtol=0., atol=0.)

    def test_rotation_cross_vjp_and_near_collinear_corners_checkpoint(self):
        from rgformer.geometry import _rotation_cross
        from torch.utils.checkpoint import checkpoint

        cases = _near_collinear_rotation_cases()
        # Directly exercise the production bilinear VJP, including a near
        # radial upstream, its exact-zero self cross, and wide finite
        # upstream scaling. FP64 products fit exactly for FP32 operands.
        _, _, u32, b32, _ = _stored_axis_rotation_reference(cases[:4])
        left = u32.clone().requires_grad_()
        right = b32.clone().requires_grad_()
        scales = torch.tensor([1., -1., 2.**100, -2.**-100])[:, None]
        upstream = u32 * scales
        actual = _rotation_cross(left, right)
        da, db = torch.autograd.grad(actual, (left, right), upstream)
        expected_da = torch.cross(right.detach().double(), upstream.double(), dim=-1)
        expected_db = torch.cross(upstream.double(), left.detach().double(), dim=-1)
        torch.testing.assert_close(da, expected_da.float(), rtol=2e-7, atol=0.)
        torch.testing.assert_close(db, expected_db.float(), rtol=0., atol=0.)
        self.assertEqual(db.count_nonzero().item(), 0)

        bad_a = torch.tensor([[float("nan"), 1., 0.],
                              [float("inf"), 1., 0.], [0., 0., 1.]])
        bad_b = torch.tensor([[0., 0., 1.], [0., 0., 1.], [0., 0., 1.]])
        torch.testing.assert_close(_rotation_cross(bad_a, bad_b),
                                   torch.cross(bad_a, bad_b, dim=-1),
                                   equal_nan=True, rtol=0., atol=0.)

        # Real 12D predicted plates, positive sizes and relative corners.
        base = torch.cat((torch.zeros(len(cases), 3), cases,
                          torch.tensor([.4, .1, -2.]).expand(len(cases), 3)), -1)
        weights = torch.randn(len(cases), 4, 3,
                              generator=torch.Generator().manual_seed(7102))
        signs = torch.tensor([[-1., -1.], [1., -1.],
                              [1., 1.], [-1., 1.]], dtype=torch.float64)
        ref_raw = base.clone().requires_grad_()
        ref_rotation, parallel, _, _, _ = _stored_axis_rotation_reference(ref_raw[:, 3:9])
        ref_sizes = torch.nn.functional.softplus(ref_raw[:, 9:11].double()) + 1e-6
        ref_corners = ((signs[None] * ref_sizes[:, None] * .5)
                       @ ref_rotation[..., :2].transpose(-1, -2))
        ref_grad, = torch.autograd.grad(ref_corners, ref_raw, weights.double())

        def corners_fn(raw):
            return midplane_corners(parameterize_plate(raw, 1e-6), relative=True)

        for amp in (False, True):
            for recompute in (False, True):
                with self.subTest(bf16=amp, checkpoint=recompute):
                    raw = base.clone().requires_grad_()
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                        corners = (checkpoint(corners_fn, raw, use_reentrant=False)
                                   if recompute else corners_fn(raw))
                    grad, = torch.autograd.grad(corners, raw, weights)
                    self.assertEqual(corners.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(grad).all())
                    torch.testing.assert_close(corners, ref_corners.float(),
                                               rtol=4e-6, atol=5e-7)
                    torch.testing.assert_close(grad, ref_grad,
                                               rtol=4e-5, atol=4e-6)
                    # The true fallback disconnects the raw b branch;
                    # the nearby valid rotation retains its actual gradient.
                    self.assertEqual(grad[parallel, 6:9].count_nonzero().item(), 0)
                    self.assertTrue((grad[:4, 6:9][~parallel[:4]].norm(dim=-1) > 0).all())
                    with torch.no_grad():
                        torch.testing.assert_close(corners, corners_fn(raw), rtol=0., atol=0.)

    def test_rotation_local_stable_forward_ad(self):
        from fractions import Fraction
        from rgformer.geometry import _safe_unitize, _rotation_cross
        from torch.autograd import forward_ad as fad

        # All factors are actual stored FP32 words. The cross directions
        # include wide cancelling terms that individually overflow, a
        # surviving term below FP64's precision in the leading pair, two
        # half-subnormal terms, and a genuine final overflow.
        a = torch.tensor([[0., 1., 1.], [0., 2.**100, 1.],
                          [0., 2.**-75, 0.], [0., -2.**-75, 0.],
                          [0., 2.**100, 0.], [0., 1., 0.]]).T.contiguous().T
        b = torch.tensor([[0., 1., 1.], [0., 2.**100, 1.],
                          [0., 0., 2.**-75], [0., 0., 2.**-75],
                          [0., 0., 1.], [0., 1., 0.]])
        da = torch.tensor([[0., 2.**100, 0.], [0., 1., 2.**100],
                           [0., 2.**-75, 0.], [0., -2.**-75, 0.],
                           [0., 0., 0.], [0., 1., 0.]])
        db = torch.tensor([[0., 1., -2.**100], [0., 0., 2.**100],
                           [0., 0., 2.**-75], [0., 0., 2.**-75],
                           [0., 0., 2.**100], [0., 1., 0.]])

        def cross_ref(left, right, dl, dr):
            # Rational arithmetic before conversion: the specified cases
            # have exact FP32 finite answers or real overflow.
            rows = []
            for x, y, dx, dy in zip(left.tolist(), right.tolist(),
                                    dl.tolist(), dr.tolist()):
                x, y, dx, dy = (list(map(Fraction, v)) for v in (x,y,dx,dy))
                row = []
                for k in range(3):
                    j, l = (k+1)%3, (k+2)%3
                    row.append(float(dx[j]*y[l]-dx[l]*y[j]+x[j]*dy[l]-x[l]*dy[j]))
                rows.append(row)
            return torch.tensor(rows, dtype=torch.float32)

        expected = cross_ref(a,b,da,db)
        self.assertEqual(expected[0,0].item(), -1.)
        self.assertEqual(expected[1,0].item(), 1.)
        self.assertEqual(expected[2,0].view(torch.int32).item(), 1)
        self.assertEqual(expected[3,0].view(torch.int32).item(), -2147483647)
        self.assertTrue(torch.isposinf(expected[4,0]))
        x = torch.tensor([[1., 2.**-80, 0.], [1., -2.**-80, 0.],
                          [1., 0., 0.], [0., 0., 0.]])
        dx = torch.tensor([[2.**100, 0., 0.], [2.**100, 0., 0.],
                           [1., 0., 0.], [1., 2., 3.]])
        fallback = torch.tensor([1., 0., 0.]).expand_as(x)
        target = torch.tensor([[2.**-60, -2.**20, 0.],
                               [2.**-60, 2.**20, 0.],
                               [0.,0.,0.], [0.,0.,0.]])
        for grad_enabled, requires_grad in ((True,True), (True,False), (False,True)):
            with self.subTest(grad_enabled=grad_enabled, requires_grad=requires_grad):
                aa, bb, xx = (v.clone().requires_grad_(requires_grad) for v in (a,b,x))
                with torch.set_grad_enabled(grad_enabled), fad.dual_level():
                    out = _rotation_cross(fad.make_dual(aa,da),fad.make_dual(bb,db))
                    cross, direction = fad.unpack_dual(out)
                    torch.testing.assert_close(cross, _rotation_cross(aa,bb),
                                               rtol=0, atol=0, equal_nan=True)
                    torch.testing.assert_close(direction, expected, rtol=0, atol=0)
                    single = fad.unpack_dual(_rotation_cross(fad.make_dual(aa,da),bb)).tangent
                    torch.testing.assert_close(single, cross_ref(a,b,da,torch.zeros_like(db)),
                                               rtol=0, atol=0)
                    unit, tangent = fad.unpack_dual(_safe_unitize(fad.make_dual(xx,dx),fallback))
                    torch.testing.assert_close(unit, _safe_unitize(xx,fallback), rtol=0, atol=0)
                    torch.testing.assert_close(tangent,target,rtol=0,atol=0)
                    # A genuinely differentiable fallback is selected
                    # only for the small vector; discarded x directions
                    # cannot leak through the boolean branch.
                    df = torch.tensor([0.,2.,3.]).expand_as(fallback)
                    f = fad.make_dual(fallback.clone(),df.clone())
                    tangent = fad.unpack_dual(_safe_unitize(fad.make_dual(xx,dx),f)).tangent
                    torch.testing.assert_close(tangent[-1],df[-1],rtol=0,atol=0)
                    torch.testing.assert_close(tangent[:-1],target[:-1],rtol=0,atol=0)
        # Real nonfinite data cannot enter the finite integer recovery.
        with fad.dual_level():
            bad = fad.make_dual(torch.tensor([[0.,1.,0.]]),torch.tensor([[0.,float("inf"),0.]]))
            direction = fad.unpack_dual(_rotation_cross(bad,torch.tensor([[0.,0.,1.]]))).tangent
            self.assertTrue(torch.isposinf(direction[0,0]))
            self.assertTrue(torch.isnan(direction[0,2]))

        # The normal mixed derivative of both bilinear factors is live,
        # including when numerical cancellation selects the repair.
        a = torch.tensor([[.5,1.,2.]],requires_grad=True)
        b = torch.tensor([[.25,2.,1.]],requires_grad=True)
        da = torch.tensor([[.25,2.,1.]],requires_grad=True)
        db = torch.tensor([[.5,1.,2.]],requires_grad=True)
        g = torch.tensor([[.2,-.3,.7]])
        with fad.dual_level():
            y = _rotation_cross(fad.make_dual(a,da),fad.make_dual(b,db))
            dy = fad.unpack_dual(y).tangent
        actual = torch.autograd.grad(dy,(a,b,da,db),g)
        ref = tuple(v.detach().double().requires_grad_() for v in (a,b,da,db))
        aa,bb,dd,ee = ref
        want = torch.autograd.grad(torch.cross(dd,bb,dim=-1)+torch.cross(aa,ee,dim=-1),ref,g.double())
        for got, exp in zip(actual,want):
            torch.testing.assert_close(got,exp.float(),rtol=2e-6,atol=1e-7)

    def test_rotation_prediction_head_forward_ad(self):
        from pathlib import Path
        from rgformer.config import load_training_config
        from rgformer.decoder import PredictionHeads
        from torch.autograd import forward_ad as fad

        config = load_training_config(Path(__file__).resolve().parents[1]/"configs/smoke.yaml")
        cfg = config["model"]["prediction_heads"]
        cfg["shared_hidden_dims"] = []
        for name in ("center","rotation","extent","thickness","eos"):
            cfg[name]["hidden_dims"] = []
        head = PredictionHeads(6,cfg,config["geometry"])
        head.initialize_for_training(.07)
        with torch.no_grad():
            head.rotation.last.weight.copy_(torch.eye(6))
            head.rotation.last.bias.zero_()
        # Ordinary and exactly degenerate raw vectors exercise the actual
        # learned prediction head, including the DESIGN's fallback rule.
        base = torch.tensor([[.75,-.5,.25,.125,1.,.5],
                             [1.,0.,0.,1.,0.,0.],
                             [0.,0.,0.,0.,0.,0.],
                             [.5,.5,.25,-.5,.25,1.]])
        delta = torch.tensor([[.25,-.125,.5,.5,-.25,.125],
                              [.5,.25,-.125,.25,.5,1.],
                              [1.,2.,3.,.5,.25,-.125],
                              [-.5,.25,.25,.5,-.25,.125]])
        for amp in (False, True):
            dtype = torch.bfloat16 if amp else torch.float32
            x = base.to(dtype).requires_grad_()
            dx = delta.to(dtype)
            tangents = []
            for enabled in (True,False):
                with torch.set_grad_enabled(enabled), torch.autocast("cpu",dtype=torch.bfloat16,enabled=amp), fad.dual_level():
                    out = head(fad.make_dual(x,dx),use_checkpoint=False)
                    raw, draw = fad.unpack_dual(out.geometry_raw)
                    r, dr = fad.unpack_dual(out.plate.rotation)
                    self.assertEqual(r.dtype,torch.float32)
                    self.assertTrue(torch.isfinite(dr).all())
                    tangents.append(dr.detach())
                    plain = head(x)
                    torch.testing.assert_close(r,plain.plate.rotation,rtol=0,atol=0)
                    torch.testing.assert_close(raw[:,3:9],base,rtol=0,atol=0)
                    torch.testing.assert_close(draw[:,3:9],delta,rtol=0,atol=0)
                    self.assertEqual(dr[2].count_nonzero().item(),0)
                # Independent geometry reference, including the stored FP32
                # axis and the fixed primal-selected fallback decision.
                with torch.enable_grad():
                    _, expected = torch.autograd.functional.jvp(
                        lambda raw: _stored_axis_rotation_reference(raw)[0],
                        base,delta)
                torch.testing.assert_close(tangents[-1],expected.float(),rtol=2e-5,atol=2e-7)
            torch.testing.assert_close(tangents[0],tangents[1],rtol=0,atol=0)
            with torch.autocast("cpu",dtype=torch.bfloat16,enabled=amp):
                ordinary = head(x)
            grad, = torch.autograd.grad(ordinary.plate.rotation[:,0,1].sum(),x)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad[0].abs().sum().item(),0.)

    def test_rotation_unitize_near_radial_determinants(self):
        # Ordinary represented raw vectors and an upstream just one ULP
        # away from radial. The old mantissa products could round to the
        # same value, erasing the tangent even before exponent restoration.
        gen = torch.Generator().manual_seed(7201)
        a = torch.rand(8192, 3, generator=gen) * 1.5 + .25
        g = torch.nextafter(a, torch.full_like(a, float("inf")))
        b = torch.tensor([0., 0., 1.]).expand_as(a)
        raw = torch.cat((a, b), -1).requires_grad_()
        matrix = rotation_6d_to_matrix(raw)
        actual, = torch.autograd.grad(matrix[..., 0], raw, g)

        def reference(a, g):
            # Products of represented FP32 inputs are exact in FP64.
            # Use pair determinants, not a radial dot subtraction.
            aa, gg = a.double(), g.double()
            return ((aa[:, None, :] * (gg[:, :, None] * aa[:, None, :]
                     - aa[:, :, None] * gg[:, None, :])).sum(-1)
                    / aa.norm(dim=-1, keepdim=True)**3).float()

        expected = reference(a, g)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue(((expected == 0) | (actual[:, :3] != 0)).all())
        torch.testing.assert_close(actual[:, :3], expected, rtol=3e-5, atol=1e-14)
        self.assertEqual(actual[:, 3:].count_nonzero().item(), 0)

        # Exponent alignment must happen before physical products:
        # the wide row's products overflow FP32 and the small row's
        # products are subnormal, yet their final tangents are representable.
        aa = a[:1].expand(6, 3).clone()
        gg = g[:1].expand_as(aa).clone()
        aa *= torch.tensor([1., -1., 2.**100, 2.**-18, 1., 1.])[:, None]
        gg *= torch.tensor([1., 1., -2.**100, 2.**-120, 1., 1.])[:, None]
        aa[4, 1] *= -1
        gg[4, 1] *= -1
        gg[5] = aa[5]  # exact radial: zero, not a fabricated residual
        raw = torch.cat((aa, torch.tensor([0., 0., 1.]).expand_as(aa)), -1)
        raw.requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            matrix = rotation_6d_to_matrix(raw)
        actual, = torch.autograd.grad(matrix[..., 0], raw, gg)
        expected = reference(aa, gg)
        self.assert_rotation(matrix)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual[:, :3], expected, rtol=5e-6,
                                   atol=0.)
        self.assertEqual(actual[-1].count_nonzero().item(), 0)
        self.assertEqual(actual[:, 3:].count_nonzero().item(), 0)
        self.assertTrue((expected[:5].abs().sum(-1) > 0).all())
        with torch.no_grad():
            torch.testing.assert_close(matrix, rotation_6d_to_matrix(raw),
                                       rtol=0., atol=0.)

    def test_rotation_unitize_near_radial_history_corner_checkpoint(self):
        from torch.utils.checkpoint import checkpoint

        # The first cyclic history edge is L*u. Use the actual size
        # parameterization with an exactly representable unit length,
        # and the same near-radial upstream that previously gave zero
        # on all three raw a coordinates.
        a = torch.tensor([1.4369550943374634, .4667697846889496,
                          .6345815658569336])
        g = torch.nextafter(a, torch.full_like(a, float("inf")))
        length_raw = size_initial_bias(torch.tensor(1.), 1e-6)
        self.assertEqual(positive_size(length_raw, 1e-6).item(), 1.)
        base = torch.cat((torch.zeros(3), a, torch.tensor([0., 0., 1.]),
                          length_raw.reshape(1), torch.tensor([.1, -2.])))[None]
        aa, gg = a.double(), g.double()
        expected = ((aa[None, :] * (gg[:, None] * aa[None, :]
                     - aa[:, None] * gg[None, :])).sum(-1) / aa.norm()**3).float()
        self.assertTrue((expected != 0).all())

        def history_edge(raw):
            _, corners = history_geometry(parameterize_plate(raw, 1e-6))
            return corners[:, 1] - corners[:, 0]

        for amp in (False, True):
            for recompute in (False, True):
                with self.subTest(bf16=amp, checkpoint=recompute):
                    raw = base.clone().requires_grad_()
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                        edge = (checkpoint(history_edge, raw, use_reentrant=False)
                                if recompute else history_edge(raw))
                    grad, = torch.autograd.grad(edge, raw, g[None])
                    self.assertEqual(edge.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(grad).all())
                    torch.testing.assert_close(grad[0, 3:6], expected,
                                               rtol=5e-6, atol=0.)
                    self.assertEqual(grad[0, :3].count_nonzero().item(), 0)
                    self.assertEqual(grad[0, 6:9].count_nonzero().item(), 0)
                    self.assertEqual(grad[0, 10:].count_nonzero().item(), 0)
                    self.assertGreater(grad[0, 9].item(), 0.)
                    with torch.no_grad():
                        torch.testing.assert_close(edge, history_edge(raw),
                                                   rtol=0., atol=0.)

        # Compensated near lanes also participate in ordinary mixed
        # second derivatives. Differentiate the actual u VJP with
        # respect to the upstream, where the analytical Jacobian is
        # independent of the numerical determinant selection.
        raw = base.clone().requires_grad_()
        upstream = g[None].clone().requires_grad_()
        u = rotation_6d_to_matrix(raw[:, 3:9])[..., 0]
        vjp, = torch.autograd.grad(u, raw, upstream, create_graph=True)
        direction = torch.tensor([[.2, -.3, .4]])
        mixed, = torch.autograd.grad(vjp[:, 3:6], upstream, direction)
        unit = aa / aa.norm()
        expected_mixed = ((direction.double() -
                           (direction.double()*unit).sum(-1, keepdim=True)*unit)
                          / aa.norm())
        torch.testing.assert_close(mixed, expected_mixed.float(),
                                   rtol=5e-6, atol=2e-7)

    def test_rotation_unitize_retains_extreme_tangent_components(self):
        # Actual 6D parameterization, not a substitute normalization.
        # Some transverse forward components round to zero; their
        # contribution to the upstream-weighted tangent can remain finite.
        unit = torch.nextafter(torch.tensor(0.), torch.tensor(1.)).item()
        a = torch.tensor([[1e20, 1e-27, 0.],
                          [1e30, 1e-20, 0.],
                          [-1e20, -1e-27, unit],
                          [1e-5, 1e-15, 0.],
                          [1., 1., 0.],
                          [1e30, 1e30, 0.],
                          [1e30, 1e30, 1e30],
                          [0., 0., 0.]])
        g = torch.tensor([[0., 1e38, 0.],
                          [0., 1e38, 0.],
                          [0., -1e38, 0.],
                          [1e38, 0., 0.],
                          [3e38, -3e38, 0.],
                          [3e38, -3e38, 0.],
                          [1e-10, 2e-10, 3e-10],
                          [1., 2., 3.]])
        b = torch.tensor([0., 0., 1.]).expand_as(a)
        raw = torch.cat((a, b), -1).requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            matrix = rotation_6d_to_matrix(raw)
        self.assert_rotation(matrix)
        with torch.no_grad():
            torch.testing.assert_close(matrix, rotation_6d_to_matrix(raw),
                                       rtol=0., atol=0.)
            d = a.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
            y = a / d
            safe = torch.where(y.norm(dim=-1, keepdim=True) < 1e-6 / d,
                               torch.tensor([1., 0., 0.]), y)
            torch.testing.assert_close(matrix[..., 0],
                                       safe / safe.norm(dim=-1, keepdim=True),
                                       rtol=0., atol=0.)
            # Independent FP64 pairwise expression, rather than a dot
            # subtraction that could itself lose a tiny tangent term.
            aa, gg = a[:-1].double(), g[:-1].double()
            terms = aa[:, None, :] * (gg[:, :, None] * aa[:, None, :]
                                      - aa[:, :, None] * gg[:, None, :])
            expected = terms.sum(-1) / aa.norm(dim=-1, keepdim=True)**3
        actual, = torch.autograd.grad(matrix[..., 0], raw, g)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual[:-1, :3], expected.float(),
                                   rtol=3e-6, atol=0.)
        self.assertNotEqual(actual[0, 0].item(), 0.)
        self.assertNotEqual(actual[1, 0].item(), 0.)
        self.assertEqual(actual[-1].count_nonzero().item(), 0)
        self.assertEqual(actual[:, 3:].count_nonzero().item(), 0)

    def test_rotation_unitize_hessian_and_invalid_rows(self):
        # All four unitizations participate, including a tied maximum and
        # zero components. Compare against independent Gram-Schmidt.
        raw = torch.tensor([[[.6, -.3, .7, .1, 1.1, -.5],
                             [1., 0., 0., 0., 1., 0.]],
                            [[.7, .7, .2, -.5, .2, .9],
                             [0., 1., 0., 0., 0., 1.]]],
                           requires_grad=True)
        ref = raw.detach().double().requires_grad_()
        a, b = ref[..., :3], ref[..., 3:]
        u = a / a.norm(dim=-1, keepdim=True)
        v = b - (b*u).sum(-1, keepdim=True)*u
        v = v / v.norm(dim=-1, keepdim=True)
        expected = torch.stack((u, v, torch.cross(u, v, dim=-1)), -1)
        g = torch.arange(36, dtype=torch.float32).reshape(2,2,3,3)/29
        direction = torch.arange(24, dtype=torch.float32).reshape(2,2,6)/23
        actual = rotation_6d_to_matrix(raw)
        vjp, = torch.autograd.grad(actual, raw, g, create_graph=True)
        ref_vjp, = torch.autograd.grad(expected, ref, g.double(), create_graph=True)
        second, = torch.autograd.grad(vjp, raw, direction)
        ref_second, = torch.autograd.grad(ref_vjp, ref, direction.double())
        torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(vjp, ref_vjp.float(), rtol=5e-6, atol=5e-7)
        torch.testing.assert_close(second, ref_second.float(), rtol=1e-5, atol=2e-6)

        bad = torch.tensor([[1., 0., 0., 0., 1., 0.],
                            [float("nan"), 0., 0., 0., 1., 0.],
                            [float("inf"), 1., 0., 0., 1., 0.],
                            [0., 0., 0., 1., 0., 0.],
                            [1., 0., 0., 1., 1e-9, 0.],
                            [1., 0., 0., 0., 1., 0.]],
                           requires_grad=True)
        matrix = rotation_6d_to_matrix(bad)
        upstream = torch.zeros_like(matrix)
        upstream[:, 1, 0] = 2.
        upstream[-1, 1, 0] = float("inf")
        grad, = torch.autograd.grad(matrix, bad, upstream)
        torch.testing.assert_close(grad[0], torch.tensor([0., 2., 0., 0., 0., 0.]),
                                   rtol=0., atol=0.)
        self.assertTrue((~torch.isfinite(matrix[1:3])).any(dim=(-1, -2)).all())
        self.assertTrue((~torch.isfinite(grad[1:3])).any(dim=-1).all())
        self.assertTrue((~torch.isfinite(grad[-1])).any())
        self.assertEqual(grad[3, :3].count_nonzero().item(), 0)
        self.assertEqual(grad[4, 3:].count_nonzero().item(), 0)
        torch.testing.assert_close(matrix[3:5], torch.eye(3).expand(2,3,3),
                                   rtol=0., atol=0.)

    def test_rotation_tiny_tangent_through_plate_corners_checkpoint(self):
        from torch.utils.checkpoint import checkpoint

        def edge(raw):
            plate = parameterize_plate(raw, 1e-6)
            corners = midplane_corners(plate, relative=True)
            return corners[:, 1] - corners[:, 0]

        for amp in (False, True):
            for recompute in (False, True):
                with self.subTest(bf16=amp, checkpoint=recompute):
                    raw = torch.tensor([[0., 0., 0., 1e20, 1e-27, 0.,
                                         0., 1., 0., 1.8, .6, -2.]],
                                       requires_grad=True)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                        value = (checkpoint(edge, raw, use_reentrant=False)
                                 if recompute else edge(raw))
                    g = torch.tensor([[0., 5e37, 0.]])
                    grad, = torch.autograd.grad(value, raw, g)
                    # The actual cyclic corner difference equals L*u.
                    aa = raw.detach()[0, 3:6].double()
                    length = positive_size(raw.detach()[0, 9], 1e-6).double()
                    gg = g[0].double() * length
                    expected = (aa[None, :] * (gg[:, None]*aa[None, :]
                                                - aa[:, None]*gg[None, :])).sum(-1)
                    expected = expected / aa.norm()**3
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertNotEqual(grad[0, 3].item(), 0.)
                    torch.testing.assert_close(grad[0, 3:6], expected.float(),
                                               rtol=3e-6, atol=0.)
                    self.assertEqual(grad[0, :3].count_nonzero().item(), 0)
                    self.assertEqual(grad[0, 6:].count_nonzero().item(), 0)
                    with torch.no_grad():
                        torch.testing.assert_close(value, edge(raw), rtol=0., atol=0.)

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

    def test_size_softplus_vjp_full_range(self):
        # Finite positive sizes can have an overflowing or prematurely
        # rounded native SoftplusBackward derivative. Test the actual
        # geometry API against a double-precision analytic reference.
        raw = torch.tensor([[-80., -81., -90., -100., -110., -150.],
                            [-170., -190., -192., -200., 20., 21.],
                            [-3e38, 3e38, -2., 0., 2., 19.]],
                           requires_grad=True)
        g = torch.tensor([[1e30, -1e30, 1e30, -1e30, 1e30, -1e30],
                          [3e38, -3e38, 3e38, 3e38, -1e30, 1e30],
                          [3e38, -3e38, 1e-30, -3e38, 3e38, 1e30]])
        floor = 1e-6
        with torch.autocast("cpu", dtype=torch.bfloat16):
            size = positive_size(raw, floor)
        self.assertEqual(size.dtype, torch.float32)
        with torch.no_grad():
            expected_size = torch.nn.functional.softplus(raw) + floor
            torch.testing.assert_close(size, expected_size, rtol=0., atol=0.)
            torch.testing.assert_close(positive_size(raw, floor), expected_size,
                                       rtol=0., atol=0.)
            x64 = raw.double()
            slope = torch.where(x64 > 20., 1., torch.sigmoid(x64))
            expected = (g.double() * slope).float()
        actual, = torch.autograd.grad(size, raw, g)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected, rtol=3e-6, atol=0.)
        self.assertTrue((actual[0, 1:] != 0).all())
        self.assertTrue((actual[1, :3] != 0).all())
        self.assertEqual(actual[1, 3].item(), 0.)

    def test_size_softplus_positive_tail_vjp_and_curvature(self):
        # The still nonlinear upper branch is different from the x>20
        # native linear branch. Its slope is near one, but its small
        # complement and curvature are both real and representable.
        below8 = torch.nextafter(torch.tensor(8.), torch.tensor(-math.inf))
        above20 = torch.nextafter(torch.tensor(20.), torch.tensor(math.inf))
        x = torch.tensor([[below8, 8., 12., 16.5, 16.7, 17.],
                          [17.25, 17.5, 18., 19., 20., above20]]
                         ).T.detach().requires_grad_()
        g = torch.tensor([[1., -1., 3e38, 1., -1., 1.],
                          [1., -3e38, 2e30, -1., 1., -1.]]).T
        with torch.autocast("cpu", dtype=torch.bfloat16):
            size = positive_size(x, 1e-6)
        self.assertEqual(size.dtype, torch.float32)
        torch.testing.assert_close(size, torch.nn.functional.softplus(x) + 1e-6,
                                   rtol=0., atol=0.)
        actual, = torch.autograd.grad(size, x, g, create_graph=True)
        curvature, = torch.autograd.grad(actual.sum(), x)
        with torch.no_grad():
            x64, g64 = x.double(), g.double()
            t = torch.exp(-x64)
            reference = torch.where(x64 > 20., g64,
                                    g64 - g64 * t / (1. + t))
            reference_curvature = torch.where(
                x64 > 20., 0., g64 * t / (1. + t).square())
            upper = x >= 8.
        # Chosen stored inputs expose a one-word premature saturation
        # in the old path. Require the independent rounded VJP exactly.
        torch.testing.assert_close(actual[upper], reference.float()[upper],
                                   rtol=0., atol=0.)
        torch.testing.assert_close(curvature[upper],
                                   reference_curvature.float()[upper],
                                   rtol=2e-6, atol=0.)
        torch.testing.assert_close(actual[~upper], reference.float()[~upper],
                                   rtol=2e-7, atol=0.)
        torch.testing.assert_close(curvature[~upper],
                                   reference_curvature.float()[~upper],
                                   rtol=5e-4, atol=0.)
        self.assertTrue((curvature[(x >= 16.5) & (x <= 20.)] != 0).all())
        self.assertEqual(curvature[-1, 1].item(), 0.)

        # Both actual size heads and thickness consume the shared path.
        raw = torch.tensor([[0., 0., 0., 1., 0., 0., 0., 1., 0.,
                             16.5, 17., 17.25]], requires_grad=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            plate = parameterize_plate(raw, 1e-6)
            total = plate.extent.sum() + plate.thickness.sum()
        gradient, = torch.autograd.grad(total, raw, create_graph=True)
        hessian, = torch.autograd.grad(gradient[:, 9:].sum(), raw)
        z = torch.exp(-raw.detach()[:, 9:].double())
        torch.testing.assert_close(gradient[:, 9:], (1. - z/(1. + z)).float(),
                                   rtol=0., atol=0.)
        torch.testing.assert_close(hessian[:, 9:], (z/(1. + z).square()).float(),
                                   rtol=2e-6, atol=0.)
        self.assertTrue((hessian[:, 9:] > 0).all())

        # Signed zero, true nonfinite inputs/upstreams, and the original
        # nonlinear/linear boundary must not be sanitized by the repair.
        z = torch.tensor([17., 17., 17., 20., 20., math.inf, math.nan],
                         requires_grad=True)
        h = torch.tensor([-0., 0., math.inf, -math.inf, math.nan, 1., 1.])
        grad, = torch.autograd.grad(positive_size(z, 1e-6), z, h)
        self.assertTrue(torch.signbit(grad[0]))
        self.assertFalse(torch.signbit(grad[1]))
        self.assertEqual(grad[2].item(), math.inf)
        self.assertEqual(grad[3].item(), -math.inf)
        self.assertTrue(torch.isnan(grad[[4, 6]]).all())
        self.assertEqual(grad[5].item(), 1.)

    def test_size_softplus_ordinary_second_derivative_and_nonfinite(self):
        raw = torch.tensor([-3., -.4, 0., .7, 4., 21.], requires_grad=True)
        ref = raw.detach().double().requires_grad_()
        g = torch.tensor([.3, -.7, 1.2, -1., .9, .5])
        direction = torch.tensor([.5, .9, -.3, .2, -.1, .6])
        actual, = torch.autograd.grad(positive_size(raw, 1e-6), raw, g,
                                       create_graph=True)
        expected, = torch.autograd.grad(torch.nn.functional.softplus(ref), ref,
                                         g.double(), create_graph=True)
        second, = torch.autograd.grad((actual * direction).sum(), raw)
        expected_second, = torch.autograd.grad(
            (expected * direction.double()).sum(), ref)
        torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=0.)
        torch.testing.assert_close(second, expected_second.float(),
                                   rtol=3e-6, atol=1e-8)

        # Keep non-finite forward semantics and do not sanitize a
        # non-finite upstream gradient. The caller still guards raw sizes.
        bad = torch.tensor([float("nan"), -float("inf"), float("inf"),
                            -110., 20., -3.], requires_grad=True)
        g = torch.tensor([1., 1., 1., float("inf"), float("nan"), 2.])
        size = positive_size(bad, 1e-6)
        with torch.no_grad():
            native = torch.nn.functional.softplus(bad) + 1e-6
        torch.testing.assert_close(size, native, rtol=0., atol=0., equal_nan=True)
        grad, = torch.autograd.grad(size, bad, g)
        self.assertFalse(torch.isfinite(grad[[0, 3, 4]]).any())
        self.assertEqual(grad[1].item(), 0.)
        self.assertEqual(grad[2].item(), 1.)
        torch.testing.assert_close(grad[5], 2 * torch.sigmoid(bad[5]))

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

    def test_rotated_corner_cancellation_and_bilinear_vjp(self):
        """Real rotated corner coordinates, D4 symmetry and the live geometry VJP."""
        from torch.utils.checkpoint import checkpoint

        # Ordinary represented rotation/size with a rounded product tie.
        r0 = torch.tensor([
            [-.4058901071548462, .8370125889778137, .366964727640152],
            [-.6247488260269165, -.5471744537353516, .5570359230041504],
            [.6670398116111755, -.003165437839925289, .7450153231620789],
        ])
        e0 = torch.tensor([1., .48492711782455444])
        scales = torch.tensor([2.**-120, 2.**-100, 1., 2.**60, 2.**120, 2.**126])
        extent = scales[:, None] * e0
        rotation = r0.expand(len(scales), 3, 3).clone()
        center = torch.zeros(len(scales), 3)
        thickness = torch.full((len(scales), 1), .04)
        plate = Plate(center, rotation, extent, thickness)
        signs = torch.tensor([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]],
                             dtype=torch.float64)

        def reference(e, r):
            return (e.double()[:, None, :] * signs * .5) @ r.double()[:, :, :2].transpose(-1, -2)

        ref = reference(extent, rotation)
        with torch.autocast("cpu", dtype=torch.bfloat16), torch.no_grad():
            corners = midplane_corners(plate, relative=True)
        self.assertEqual(corners.dtype, torch.float32)
        # Both rounded products agree at ordinary scale; the real x
        # coordinate is -2.39948e-9, not zero. The same cancellation is
        # tested across the exponent range, including a subnormal result.
        torch.testing.assert_close(corners[:, 2, 0], ref[:, 2, 0].float(), rtol=0, atol=0)
        self.assertTrue((corners[:, 2, 0] != 0).all())
        self.assertTrue(torch.equal(corners[:, 0], -corners[:, 2]))
        self.assertTrue(torch.equal(corners[:, 1], -corners[:, 3]))
        torch.testing.assert_close(corners, ref.float(), rtol=2e-6, atol=0.)
        for swap in (False, True):
            for su in (-1., 1.):
                for sv in (-1., 1.):
                    u, v, n = rotation.unbind(-1)
                    er = extent
                    if swap:
                        u, v, er = v, u, er.flip(-1)
                    rr = torch.stack((su*u, sv*v, su*sv*(-1. if swap else 1.)*n), -1)
                    cr = midplane_corners(Plate(center, rr, er, thickness), relative=True)
                    self.assertTrue(any(torch.equal(corners, cr[:, list(perm)])
                                        for perm in D4_PERMUTATIONS))
        # Exact cancellation is still zero; true nonfinite input is not
        # mapped to a finite geometry by the recovery branch.
        rr = torch.tensor([[[.70710677, -.70710677, 0.],
                            [.70710677, .70710677, 0.], [0., 0., 1.]]])
        unit = Plate(center[:1], rr, torch.ones(1, 2), thickness[:1])
        self.assertEqual(midplane_corners(unit, relative=True)[0, 2, 0].item(), 0.)
        bad_r = rotation[2:3].clone()
        bad_r[0, 0, 0] = float("inf")
        self.assertFalse(torch.isfinite(midplane_corners(
            Plate(center[:1], bad_r, e0[None], thickness[:1]), relative=True)).all())

        # First and mixed second derivatives are those of the original
        # bilinear corner map, including the recovered coordinate.
        e = e0[None].clone().requires_grad_()
        r = r0[None].clone().requires_grad_()
        er, rr = (t.detach().double().requires_grad_() for t in (e, r))
        g = torch.tensor([[[.5, -.25, 1.], [-2., .75, .125],
                           [1.5, -.5, -.25], [.125, 1., -.75]]])

        def evaluate(e, r):
            return midplane_corners(Plate(center[:1], r, e, thickness[:1]), relative=True)

        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = checkpoint(evaluate, e, r, use_reentrant=False)
        expected = reference(er, rr)
        ge, gr = torch.autograd.grad(result, (e, r), g, create_graph=True)
        re, rr_grad = torch.autograd.grad(expected, (er, rr), g.double(), create_graph=True)
        torch.testing.assert_close(ge, re.float(), rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(gr, rr_grad.float(), rtol=2e-6, atol=2e-7)
        mixed, = torch.autograd.grad(ge.sum(), r)
        expected_mixed, = torch.autograd.grad(re.sum(), rr)
        torch.testing.assert_close(mixed, expected_mixed.float(), rtol=2e-6, atol=2e-7)
        with torch.no_grad():
            self.assertTrue(torch.equal(result, evaluate(e, r)))

    def test_d4_invariant_geometry(self):
        p=self.plate()
        r=p.rotation
        q=Plate(p.center,torch.stack((r[:,:,1],r[:,:,0],-r[:,:,2]),-1),
                p.extent.flip(-1),p.thickness)
        a,ca=history_geometry(p); b,cb=history_geometry(q)
        self.assertEqual(a.shape,(1,12))
        torch.testing.assert_close(a,b)
        self.assertEqual(len(set(D4_PERMUTATIONS)),8)
        self.assertTrue(any(torch.allclose(ca,cb[:,list(perm)]) for perm in D4_PERMUTATIONS))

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
