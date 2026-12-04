"""EC-06: independent D4/Hungarian math and real N+1 sample supervision."""
from itertools import permutations
from pathlib import Path
import unittest
import math
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

from rgformer.config import load_training_config, resolve_stages
from rgformer.data import PlateDataset, SnapshotIndex, derive_seed
from rgformer.decoder import DecodeOutput
from rgformer.geometry import Plate, parameterize_plate, take_plates
from rgformer.losses import (balanced_eos_bce, match_plate_set, matched_plate_cost,
                             matched_plate_terms, plate_cost_matrix,
                             sample_training_loss, _rho, _mean_nonnegative,
                             _weighted_thickness_rho, _balanced_eos_values,
                             _weighted_plate_values)
from rgformer.model import RGFormer
from rgformer.training import backward_training_sample

ROOT = Path(__file__).resolve().parents[1]
LOSS = dict(plate=1.7, eos=.23, smooth_l1_beta=.07, thickness_weight=.031)
H0 = .05


def direct_corners(p, i):
    c, r, e = p.center[i], p.rotation[i], p.extent[i]
    return torch.stack([c + s * e[0] / 2 * r[:, 0] + t * e[1] / 2 * r[:, 1]
                        for s, t in [(-1,-1),(1,-1),(1,1),(-1,1)]])


def direct_pair(p, q, i, j, beta, h0, weight):
    """Independent explicit eight-permutation implementation for tiny cases."""
    a, b = direct_corners(p, i), direct_corners(q, j)
    def rho(z):
        return torch.where(z < beta, z.square() / (2 * beta), z - beta / 2)
    vals = []
    for direction in (1,-1):
        for start in range(4):
            reordered = torch.stack([b[(start + direction*k) % 4] for k in range(4)])
            vals.append(rho(torch.linalg.vector_norm(a - reordered, dim=-1)).mean())
    dh = (p.thickness[i,0] - q.thickness[j,0]).abs()
    return torch.stack(vals).min(dim=0).values + weight * rho(dh / h0)


def brute_matrix(p, q, beta, h0, weight):
    return torch.stack([torch.stack([direct_pair(p,q,i,j,beta,h0,weight)
                                    for j in range(q.center.shape[0])])
                        for i in range(p.center.shape[0])])


def axis_plates(xs, thickness=.04):
    n = len(xs)
    c = torch.zeros(n,3)
    c[:,0] = torch.tensor(xs)
    return Plate(c, torch.eye(3).repeat(n,1,1),
                 torch.tensor([.8,.35]).repeat(n,1),
                 torch.full((n,1),thickness))


def d4_representations(p):
    """Eight right-handed representations of the same rectangular plate."""
    for swap in (False, True):
        for su in (-1., 1.):
            for sv in (-1., 1.):
                u, v, n = p.rotation.unbind(-1)
                e = p.extent
                if swap:
                    u, v, e = v, u, e.flip(-1)
                rotation = torch.stack(
                    (su * u, sv * v, su * sv * (-1. if swap else 1.) * n),
                    dim=-1)
                yield Plate(p.center, rotation, e, p.thickness)


def full_graph_d4_reference(delta, beta, corner_indices, permutations):
    """Independent native full graph for ordinary radial costs."""
    distance = torch.linalg.vector_norm(delta, dim=-1)
    radial = F.smooth_l1_loss(distance, torch.zeros_like(distance),
                              reduction="none", beta=beta)
    return radial[..., corner_indices, permutations].mean(-1).min(dim=-1).values


class TestPlateSetMath(unittest.TestCase):

    def test_joint_tiny_sample_loss_before_final_rounding(self):
        """EC-146: Plate + EOS round once, without changing either VJP."""
        from rgformer import losses
        from torch.utils.checkpoint import checkpoint

        u = 2.**-149
        # Cases exercise a false extra quantum, two separately zero terms,
        # the existing all-negative EOS tail, and a normal Plate mean with
        # a tiny stage coefficient. The last two preserve exact zero and
        # the ordinary path (including the host prefilter).
        cases = [
            ([.5, 1.], 2.**-74, 1., [0., 0., 0.], u),
            ([.5], 2.**-74, 1., [-1., 1.], u),
            ([.5], 2.**-74, 1., [-104.5, 104.5], 1.),
            ([.5], 1., u, [-1., 1.], u),
            ([0.], 1., 1., [-200., 200.], 1.),
            ([.5, 1.], .1, 1., [0., 0., 0.], 1.),
        ]
        for factors, scale, pw, raw_logits, ew in cases:
            n = len(factors)
            target = axis_plates([2. * i for i in range(n)], thickness=1.)
            center = target.center.clone()
            center[:, 2] = torch.tensor(factors) * scale
            center.requires_grad_()
            logits = torch.tensor(raw_logits, dtype=torch.float32, requires_grad=True)
            physical_plate = (center.detach().double()[:, 2].square().mean() / 2
                              * float(torch.tensor(pw)))
            signed = torch.cat((logits.detach().double()[:-1],
                                -logits.detach().double()[-1:]))
            soft = torch.nn.functional.softplus(signed)
            physical_eos = (.5 * soft[:-1].mean() + .5 * soft[-1]
                            ) * float(torch.tensor(ew))
            expected = (physical_plate + physical_eos).float()

            def calculate(c, z, recover):
                pred = Plate(c, target.rotation, target.extent, target.thickness)
                match, units = losses._match_plate_set(
                    pred, target, 1., 1., 0., pair_chunk=1,
                    collect_stage_units=(n > 1 or pw != 1.),
                    corner_stage_weight=pw, collect_total_units=recover)
                self.assertEqual(match.col_indices.tolist(), list(range(n)))
                enabled = recover and units is not None and units.total_candidate
                if recover:
                    self.assertEqual(enabled, bool(physical_plate < 2.**-124))
                plate = losses._reduce_matched_plate(
                    match.terms, pw, units, thickness_parameters=(1., 1., 0.),
                    collect_total_units=enabled)
                eos = losses._reduce_balanced_eos(z, ew, collect_total_units=enabled)
                total = losses._combine_sample_loss(plate, eos)
                return total, plate.metric, eos.metric, plate.value, eos.value

            with self.subTest(factors=factors, scale=scale, pw=pw, logits=raw_logits, ew=ew):
                old = calculate(center, logits, False)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    new = checkpoint(lambda c, z: calculate(c, z, True),
                                     center, logits, use_reentrant=False)
                torch.testing.assert_close(new[0], expected, rtol=2e-6, atol=0.)
                for before, after in zip(old[1:], new[1:]):
                    torch.testing.assert_close(before, after, rtol=0., atol=0.)
                before = torch.autograd.grad(old[0], (center, logits))
                after = torch.autograd.grad(new[0], (center, logits))
                for a, b in zip(before, after):
                    torch.testing.assert_close(a, b, rtol=0., atol=0.)
                with torch.no_grad():
                    no_grad = calculate(center, logits, True)
                torch.testing.assert_close(no_grad[0], new[0], rtol=0., atol=0.)
                if scale == 2.**-74 and n == 2:
                    self.assertEqual(old[0].item(), 2*u)
                    self.assertEqual(new[0].item(), u)
                elif n == 1 and factors == [.5] and pw == 1. and raw_logits[0] < 0:
                    self.assertEqual(old[0].item(), 0.)
                    self.assertEqual(new[0].item(), u)

        # Nonfinite physical operands are not repaired into a finite loss.
        bad = torch.tensor(float("inf"), requires_grad=True)
        zero = torch.tensor(0.)
        a = losses._LossReduction(zero, bad, zero)
        b = losses._LossReduction(zero, zero, zero)
        self.assertTrue(torch.isinf(losses._combine_sample_loss(a, b)))

    def test_selected_plate_mean_before_physical_rounding(self):
        """EC-145: one sample mean and stage product before physical rounding."""
        from rgformer import losses
        from torch.utils.checkpoint import checkpoint

        u = 2.**-149
        # Exact dyadic offsets give independently known quadratic costs.
        # First row loses a quarter-quantum; the second stores one.
        # The second case exposes a false extra quantum in the mean.
        # The third combines a real thickness term with each corner term.
        # The last is a single plate with a shrinking stage coefficient.
        cases = [
            ([.5, 1.], 0., [0., 0.]),
            ([.75, 1.25], 0., [0., 0.]),
            ([.5, 1.], u, [.5, .5]),
            ([.75], 0., [0.]),
            ([0., 0.], u, [0., 0.]),
        ]
        for factors, tw, dh in cases:
            n = len(factors)
            base = axis_plates([2. * i for i in range(n)], thickness=1.)
            c = base.center.clone()
            c[:, 2] = torch.tensor(factors) * 2.**-74
            c.requires_grad_()
            h = (base.thickness + torch.tensor(dh)[:, None]).requires_grad_()
            pred = Plate(c, base.rotation, base.extent, h)
            delta = c.detach().double()[:, 2]
            difference = (h.detach().double() - base.thickness.double()).flatten()
            ratio = difference.abs()
            physical = delta.square() / 2 + tw * torch.where(
                ratio < 1., ratio.square() / 2, ratio - .5)
            expected_metric = physical.mean().float()
            expected_pairs = physical.float()
            for target, chunk in ((base, 1), (list(d4_representations(base))[5], 8192)):
                # Reverse targets to test the actual global assignment.
                target = take_plates(target, torch.arange(n - 1, -1, -1))
                matrix = plate_cost_matrix(pred, target, 1., 1., tw, pair_chunk=chunk)
                torch.testing.assert_close(matrix[torch.arange(n),
                                                  torch.arange(n - 1, -1, -1)],
                                           expected_pairs, rtol=0., atol=0.)
                for weight in (1., .9, .75, 2., 2.**100):
                    with self.subTest(factors=factors, tw=tw, weight=weight, chunk=chunk):
                        def calculate(center, thickness):
                            p = Plate(center, pred.rotation, pred.extent, thickness)
                            match, units = losses._match_plate_set(
                                p, target, 1., 1., tw, pair_chunk=chunk,
                                collect_stage_units=(n > 1 or weight != 1.),
                                corner_stage_weight=weight)
                            self.assertEqual(match.col_indices.tolist(),
                                             list(range(n - 1, -1, -1)))
                            torch.testing.assert_close(match.terms.total, expected_pairs,
                                                       rtol=0., atol=0.)
                            return losses._weighted_matched_plate_values(
                                match.terms, weight, units,
                                thickness_parameters=(1., 1., tw))
                        with torch.autocast("cpu", dtype=torch.bfloat16):
                            metric, value = checkpoint(calculate, c, h, use_reentrant=False)
                        stored_weight = float(torch.tensor(weight))
                        self.assertFalse(metric.requires_grad)
                        torch.testing.assert_close(metric, expected_metric,
                                                   rtol=0., atol=0.)
                        torch.testing.assert_close(value,
                            (physical.mean() * stored_weight).float(),
                            rtol=2e-6, atol=0.)
                        gc, gh = torch.autograd.grad(value, (c, h))
                        # R17 retires the subnormal radial VJP; this case
                        # now covers the remaining detached stage forward.
                        self.assertTrue(torch.isfinite(gc).all())
                        self.assertTrue(gc[:, :2].eq(0.).all())
                        # The old thickness VJP rounds at its own edge; this
                        # EC changes only the forward sample reduction.
                        with torch.no_grad():
                            no_metric, no_value = calculate(c, h)
                        torch.testing.assert_close(no_metric, metric, rtol=0., atol=0.)
                        torch.testing.assert_close(no_value, value, rtol=0., atol=0.)
                        self.assertTrue(torch.isfinite(gh).all())
                        if tw == 0.:
                            self.assertTrue(gh.eq(0.).all())

        # Ordinary samples bypass selected tiny arithmetic at unit weight.
        base = axis_plates([0., 2.])
        pred = axis_plates([.1, 2.2])
        match, units = losses._match_plate_set(
            pred, base, 1., 1., 0., pair_chunk=1,
            collect_stage_units=True, corner_stage_weight=1.)
        self.assertIsNone(units)
        metric, value = losses._weighted_matched_plate_values(match.terms, 1., units)
        self.assertEqual(metric.item(), value.item())
        torch.testing.assert_close(value, _mean_nonnegative(match.terms.total, 0),
                                   rtol=0., atol=0.)

    def test_joint_tiny_corner_thickness_cost_preserves_matching(self):
        """EC-144: match the full cost, not two separately rounded terms."""
        from rgformer import losses
        from torch.utils.checkpoint import checkpoint

        u = 2.**-149
        beta = float(torch.tensor(.02))
        # False zero, false extra quantum, quadratic thickness, and a
        # unit thickness weight with a wide but representable h0.
        for cc, hc, h0, tw in ((.35, .35, .01, u),
                                (.55, .55, .01, u),
                                (.35, .35, .01, 140*u),
                                (.35, .35, 2.**70, 1.)):
            h0, tw = float(torch.tensor(h0)), float(torch.tensor(tw))
            rho_h = hc*u/tw
            ratio = ((2*beta*rho_h)**.5 if rho_h < beta/2 else rho_h+beta/2)
            base = axis_plates([0., 0.])
            center = base.center.clone()
            center[1, 2] = (2*beta*cc*u)**.5
            center.requires_grad_()
            thickness = base.thickness.clone()
            thickness[1, 0] += h0*ratio
            thickness.requires_grad_()
            pred = Plate(center, base.rotation, base.extent, thickness)
            # The two exact correspondences are deliberately swapped.
            raw_target = take_plates(Plate(center.detach(), base.rotation,
                                           base.extent, thickness.detach()),
                                     torch.tensor([1, 0]))
            dz = center.detach().double()[:, None, 2] - raw_target.center.double()[None, :, 2]
            dh = thickness.detach().double()[:, None, 0] - raw_target.thickness.double()[None, :, 0]
            rh = dh.abs()/h0
            corner64 = dz.square()/(2*beta)
            thick64 = tw*torch.where(rh<beta, rh.square()/(2*beta), rh-beta/2)
            expected = (corner64+thick64).float()
            self.assertEqual(expected[0, 0].item(), u)
            self.assertTrue((expected.diag() !=
                             (corner64.float()+thick64.float()).diag()).all())
            for target in d4_representations(raw_target):
                for chunk in (1, 3, 8192):
                    matrix = plate_cost_matrix(pred, target, beta, h0, tw,
                                                pair_chunk=chunk)
                    torch.testing.assert_close(matrix, expected, rtol=0., atol=0.)
                    match = match_plate_set(pred, target, beta, h0, tw,
                                             pair_chunk=chunk)
                    self.assertEqual(match.col_indices.tolist(), [1, 0])
                    self.assertTrue(match.terms.total.eq(0.).all())

                # Also check the deliberately mismatched pairs, where the
                # separately stored terms cannot reconstruct the total.
                terms = matched_plate_terms(pred, target, beta, h0, tw)
                self.assertEqual(len(terms), 3)
                torch.testing.assert_close(terms.corner, corner64.diag().float(),
                                           rtol=0., atol=0.)
                torch.testing.assert_close(terms.weighted_thickness,
                                           thick64.diag().float(), rtol=0., atol=0.)
                torch.testing.assert_close(terms.total, expected.diag(), rtol=0., atol=0.)
                # The remaining thickness VJP is independent of the
                # retired subnormal radial derivative.
                g = 2.**70
                gc, gh = torch.autograd.grad(terms.total.sum()*g, (center, thickness),
                                              retain_graph=True)
                self.assertTrue(torch.isfinite(gc).all())
                torch.testing.assert_close(gh[:, 0],
                    (g*tw/h0*dh.diag().sign()*(rh.diag()/beta).clamp_max(1.)).float(),
                    rtol=4e-6, atol=0.)
                frozen_h = terms._detach_weighted_thickness()
                torch.testing.assert_close(frozen_h.total, terms.total, rtol=0., atol=0.)
                self.assertIsNone(torch.autograd.grad(frozen_h.total.sum(), thickness,
                    allow_unused=True, retain_graph=True)[0])
                with torch.no_grad():
                    detached = matched_plate_cost(pred, target, beta, h0, tw)
                torch.testing.assert_close(detached, expected.diag(), rtol=0., atol=0.)
                self.assertFalse(detached.requires_grad)

            # Non-reentrant checkpoint must replay the very same selected
            # cost, including when the wide center path is necessary.
            wide_center = center.detach().clone()
            wide_center[:, 0] = 2.**126
            wide_center.requires_grad_()
            ref_center = raw_target.center.clone()
            ref_center[:, 0] = 2.**126
            wide_target = Plate(ref_center, raw_target.rotation, raw_target.extent,
                                raw_target.thickness)
            def calculate(c, h):
                return matched_plate_cost(Plate(c, base.rotation, base.extent, h),
                                          wide_target, beta, h0, tw)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                result = checkpoint(calculate, wide_center, thickness,
                                    use_reentrant=False)
            torch.testing.assert_close(result, expected.diag(), rtol=0., atol=0.)
            gc, gh = torch.autograd.grad(result.sum()*g, (wide_center, thickness))
            self.assertTrue(torch.isfinite(gc).all())
            torch.testing.assert_close(gh[:, 0],
                (g*tw/h0*dh.diag().sign()*(rh.diag()/beta).clamp_max(1.)).float(),
                rtol=4e-6, atol=0.)

        # A real tiny square has D4 corner permutations whose rounded
        # costs all tie at zero. The joint cost distinguishes the exact
        # geometric correspondence from the other permutations.
        base = axis_plates([0.])
        extent = torch.full_like(base.extent, (.45*u*beta)**.5).requires_grad_()
        pred = Plate(base.center, base.rotation, extent, base.thickness)
        same = Plate(base.center, base.rotation, extent.detach(),
                     base.thickness + .0046)
        for target in d4_representations(same):
            terms = matched_plate_terms(pred, target, beta, .01, u)
            self.assertEqual(terms.total.item(), 0.)
            grad, = torch.autograd.grad(terms.total.sum(), extent)
            self.assertTrue(grad.eq(0.).all())

        # Nonfinite and disabled thickness retain their original behavior.
        invalid = Plate(base.center, base.rotation, base.extent,
                        torch.full_like(base.thickness, float("inf")))
        self.assertTrue(torch.isinf(matched_plate_cost(base, invalid, beta, .01, u)).all())
        self.assertEqual(matched_plate_cost(base, base, beta, .01, 0.).item(), 0.)



    def test_stage_mean_thickness_vjp_preserves_tiny_coefficient(self):
        from rgformer import losses
        from torch.utils.checkpoint import checkpoint

        u = 2. ** -149
        # A normal h0 with a large thickness multiplier, and an ordinary
        # multiplier with a small h0: either can restore the lost VJP.
        for h0, tw, stage, offsets in (
                (.02, 2.**100, u, [.0002, -.005, 0.]),
                (.02, 2.**100, 3*u, [.0002, -.005]),
                (2.**-70, 1., u, [.01, -.01]),
                (.02, 2.**100, 2.**-126, [.0002, -.005]),
                (.02, .7, 1., [.0002, -.005, 0.])):
            n = len(offsets)
            h0, tw, beta = (float(torch.tensor(v)) for v in (h0, tw, .02))
            base = axis_plates(list(range(n)))
            h = (base.thickness + torch.tensor(offsets)[:, None]).requires_grad_()
            target_h = base.thickness.clone().requires_grad_()
            diff = (h.detach() - target_h.detach()).double()
            ratio = diff.abs() / h0
            expected = (stage * tw / (n*h0) * diff.sign()
                        * (ratio/beta).clamp_max(1.))
            expected_loss = (stage * tw * torch.where(
                ratio < beta, ratio.square() / (2*beta),
                ratio - beta/2).mean()).float()
            for target in list(d4_representations(base))[::3]:
                for chunk in (1, 8192):
                    def evaluate(h, ref_h, *, repair):
                        p = Plate(base.center, base.rotation, base.extent, h)
                        q = Plate(target.center, target.rotation, target.extent, ref_h)
                        match = match_plate_set(p, q, beta, h0, tw, pair_chunk=chunk)
                        self.assertEqual(match.col_indices.tolist(), list(range(n)))
                        return losses._weighted_matched_plate_values(
                            match.terms, stage, None,
                            thickness_parameters=(beta, h0, tw) if repair else None)

                    old_metric, old_value = evaluate(h, target_h, repair=False)
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        metric, value = checkpoint(
                            lambda a, b: evaluate(a, b, repair=True),
                            h, target_h, use_reentrant=False)
                    self.assertFalse(metric.requires_grad)
                    torch.testing.assert_close(metric, old_metric, rtol=0., atol=0.)
                    torch.testing.assert_close(value, old_value, rtol=0., atol=0.)
                    torch.testing.assert_close(value, expected_loss, rtol=4e-6, atol=0.)
                    for upstream in (1., -.75, 0.):
                        g, ref_g = torch.autograd.grad(
                            value, (h, target_h), torch.tensor(upstream), retain_graph=True)
                        want = (expected * upstream).float()
                        torch.testing.assert_close(g, want, rtol=4e-6, atol=0.)
                        torch.testing.assert_close(ref_g, -want, rtol=4e-6, atol=0.)
                    old_g = torch.autograd.grad(old_value, h)[0]
                    if stage == u:
                        self.assertTrue(old_g.eq(0.).all())
                        self.assertTrue(expected.ne(0.).any())
                    if stage == 1.:
                        torch.testing.assert_close(
                            torch.autograd.grad(value, h)[0], old_g, rtol=0., atol=0.)
                    with torch.no_grad():
                        _, detached = evaluate(h, target_h, repair=True)
                    self.assertFalse(detached.requires_grad)
                    torch.testing.assert_close(detached, value, rtol=0., atol=0.)

        # When both geometry terms are live, the extra thickness edge
        # must not alter the original corner VJP or count thickness twice.
        base = axis_plates([0., 2.])
        center = base.center.clone()
        center[0, 2] = .03
        center.requires_grad_()
        h = (base.thickness + .005).requires_grad_()
        stage = 2.**-126
        tw = 2.**100
        pred = Plate(center, base.rotation, base.extent, h)
        match = match_plate_set(pred, base, .02, .02, tw)
        _, old = losses._weighted_matched_plate_values(match.terms, stage, None)
        _, new = losses._weighted_matched_plate_values(
            match.terms, stage, None, thickness_parameters=(.02, .02, tw))
        old_c, old_h = torch.autograd.grad(old, (center, h), retain_graph=True)
        new_c, new_h = torch.autograd.grad(new, (center, h), retain_graph=True)
        torch.testing.assert_close(new_c, old_c, rtol=0., atol=0.)
        torch.testing.assert_close(new_h, old_h, rtol=4e-6, atol=0.)
        for upstream in (float("inf"), float("nan")):
            old_h = torch.autograd.grad(old, h, torch.tensor(upstream),
                                        retain_graph=True)[0]
            new_h = torch.autograd.grad(new, h, torch.tensor(upstream),
                                        retain_graph=True)[0]
            torch.testing.assert_close(new_h, old_h, rtol=0., atol=0., equal_nan=True)
        frozen = Plate(center, base.rotation, base.extent, h.detach())
        frozen_match = match_plate_set(frozen, base, .02, .02, tw)
        _, frozen_value = losses._weighted_matched_plate_values(
            frozen_match.terms, stage, None, thickness_parameters=(.02, .02, tw))
        torch.testing.assert_close(torch.autograd.grad(frozen_value, center)[0],
                                   old_c, rtol=0., atol=0.)

        # Disabled term: retain the original zero-gradient edge. A true
        # zero difference must not acquire a gradient from the joint path.
        base = axis_plates([0., 1.])
        h = base.thickness.clone().requires_grad_()
        pred = Plate(base.center, base.rotation, base.extent, h)
        for tw in (0., 2.**100):
            match = match_plate_set(pred, base, .02, .02, tw)
            _, value = losses._weighted_matched_plate_values(
                match.terms, u, None, thickness_parameters=(.02, .02, tw))
            self.assertEqual(value.item(), 0.)
            self.assertTrue(torch.autograd.grad(value, h)[0].eq(0.).all())

    def test_stage_weight_recovers_unrounded_selected_thickness(self):
        from rgformer import losses
        from torch.utils.checkpoint import checkpoint

        u = 2. ** -149
        beta = float(torch.tensor(.02))
        weight = 2. ** 100
        # Ordinary stored dimensions. Include both signs, true zero, the
        # linear and quadratic regions, a stored nonzero subnormal and
        # a tiny corner contribution. An independent binary64 reference
        # evaluates the stored geometry, not the rounded matching costs.
        cases = [
            ([.0025], .01, u, False),
            ([.0025, -.0001, 0., .006], .01, u, True),
            ([.01, -.005, 0.], 2.**100, 1., False),
        ]
        for offsets, h0, tw, mixed_corner in cases:
            n = len(offsets)
            h0 = float(torch.tensor(h0))
            tw = float(torch.tensor(tw))
            base = axis_plates(list(range(n)))
            thickness = (base.thickness + torch.tensor(offsets)[:, None]).requires_grad_()
            center = base.center.clone()
            if mixed_corner:
                center[0, 2] = (2 * beta * .25 * u) ** .5
            center.requires_grad_()
            diff = (thickness.detach().double() - base.thickness.double()).squeeze(-1)
            ratio = diff.abs() / h0
            hcost = tw * torch.where(ratio < beta, ratio.square() / (2*beta),
                                     ratio - beta/2)
            z = center.detach().double()[:, 2]
            ccost = z.square() / (2*beta)
            expected = ((hcost + ccost).mean() * weight).float()
            expected_hgrad = ((weight / n) * tw / h0 * diff.sign()
                              * (ratio / beta).clamp_max(1.)).float()
            expected_zgrad = (z * weight / (n*beta)).float()
            self.assertGreater(expected.item(), 0.)
            pred = Plate(center, base.rotation, base.extent, thickness)
            for target in d4_representations(base):
                for chunk in (1, 3, 8192):
                    def evaluate(c, h):
                        a = Plate(c, pred.rotation, pred.extent, h)
                        match, workspace = losses._match_plate_set(
                            a, target, beta, h0, tw, pair_chunk=chunk,
                            collect_stage_units=True)
                        return losses._weighted_matched_plate_values(
                            match.terms, weight, workspace)
                    public = match_plate_set(pred, target, beta, h0, tw,
                                             pair_chunk=chunk)
                    self.assertEqual(public.col_indices.tolist(), list(range(n)))
                    matrix = plate_cost_matrix(pred, target, beta, h0, tw,
                                               pair_chunk=chunk)
                    torch.testing.assert_close(matrix.diagonal(), public.terms.total,
                                               rtol=0., atol=0.)
                    torch.testing.assert_close(public.terms.weighted_thickness,
                                               hcost.float(), rtol=0., atol=0.)
                    self.assertEqual(len(public.terms), 3)
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        metric, value = checkpoint(evaluate, center, thickness,
                                                   use_reentrant=False)
                    self.assertFalse(metric.requires_grad)
                    expected_metric = (hcost + ccost).mean().float()
                    torch.testing.assert_close(metric, expected_metric if n > 1
                                               else public.terms.total.mean(),
                                               rtol=0., atol=0.)
                    torch.testing.assert_close(value, expected, rtol=4e-6, atol=0.)
                    gc, gh = torch.autograd.grad(value, (center, thickness))
                    torch.testing.assert_close(gh[:, 0], expected_hgrad,
                                               rtol=4e-6, atol=0.)
                    torch.testing.assert_close(gc[:, 2], expected_zgrad,
                                               rtol=4e-6, atol=0.)
                    self.assertTrue((gc[:, :2] == 0.).all())
                    with torch.no_grad():
                        _, no_grad_value = evaluate(center, thickness)
                    torch.testing.assert_close(no_grad_value, value, rtol=0., atol=0.)
            if n == 1:
                self.assertEqual(public.terms.total.item(), 0.)
                self.assertEqual(metric.item(), 0.)
                self.assertEqual(losses._weighted_plate_values(
                    public.terms.total, weight)[1].item(), 0.)

        # The public path and disabled thickness edge remain unchanged,
        # including when computing only a detached selected workspace.
        base = axis_plates([0.])
        h = torch.tensor([[.05]], requires_grad=True)
        pred = Plate(base.center, base.rotation, base.extent, h)
        match, workspace = losses._match_plate_set(
            pred, base, beta, .01, 0., pair_chunk=1, collect_stage_units=True)
        self.assertIsNone(workspace.thickness)
        metric, value = losses._weighted_matched_plate_values(match.terms, weight, workspace)
        self.assertEqual(metric.item(), 0.)
        self.assertEqual(value.item(), 0.)
        self.assertEqual(torch.autograd.grad(value, h)[0].item(), 0.)
        match, workspace = losses._match_plate_set(
            pred, base, beta, .01, 1., pair_chunk=1, collect_stage_units=True)
        self.assertIsNone(workspace)  # ordinary sample bypasses stage recovery
        _, value = losses._weighted_matched_plate_values(match.terms, weight, workspace)
        torch.testing.assert_close(value, match.terms.total[0] * weight,
                                   rtol=0., atol=0.)

    def test_stage_weight_recovers_unrounded_selected_corner_mean(self):
        from rgformer import losses
        from torch.utils.checkpoint import checkpoint

        u = 2. ** -149
        beta = float(torch.tensor(.02))
        weight = 2. ** 100
        # Every stored cost is zero for the first geometry, but the
        # stage-weighted exact quadratic objective is not. Also mix a
        # nonzero stored subnormal and exact-zero plate in a larger set.
        for multiples in ([.25], [.25, .75, 0.], [.25, .75, 1.25, 0.]):
            n = len(multiples)
            base = axis_plates([float(i) for i in range(n)])
            offsets = torch.tensor([(2 * beta * u * x) ** .5 for x in multiples])
            center = base.center.clone()
            center[:, 2] = offsets
            center.requires_grad_()
            pred = Plate(center, base.rotation, base.extent, base.thickness)
            reference = offsets.double().square() / (2 * beta)
            expected = (reference.mean() * weight).float()
            stored = reference.float()
            for target in d4_representations(base):
                for chunk in (1, 8192):
                    def calculate(c):
                        a = Plate(c, pred.rotation, pred.extent, pred.thickness)
                        match, workspace = losses._match_plate_set(
                            a, target, beta, H0, 0., pair_chunk=chunk,
                            collect_stage_units=True)
                        metric, value = losses._weighted_matched_plate_values(
                            match.terms, weight, workspace)
                        return metric, value
                    matrix = plate_cost_matrix(pred, target, beta, H0, 0.,
                                               pair_chunk=chunk)
                    torch.testing.assert_close(matrix.diagonal(), stored,
                                               rtol=0., atol=0.)
                    public = match_plate_set(pred, target, beta, H0, 0.,
                                             pair_chunk=chunk)
                    self.assertEqual(public.col_indices.tolist(), list(range(n)))
                    self.assertEqual(len(public.terms), 3)
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        metric, value = checkpoint(calculate, center,
                                                   use_reentrant=False)
                    self.assertFalse(metric.requires_grad)
                    torch.testing.assert_close(metric, reference.mean().float(),
                                               rtol=0., atol=0.)
                    torch.testing.assert_close(value, expected, rtol=4e-6, atol=0.)
                    g, = torch.autograd.grad(value, center)
                    # The remaining stage workspace only repairs values.
                    self.assertTrue(torch.isfinite(g).all())
                    self.assertTrue((g[:, :2] == 0.).all())
                    with torch.no_grad():
                        _, no_grad_value = calculate(center)
                    torch.testing.assert_close(no_grad_value, value, rtol=0., atol=0.)

        # Remaining detached stage-value repair at tiny radii.
        for tiny_beta, expected_multiple in ((2*u, .25), (u, .5)):
            base = axis_plates([0.])
            c = base.center.clone()
            c[:, 2] = u
            a = Plate(c, base.rotation, base.extent, base.thickness)
            match, workspace = losses._match_plate_set(
                a, base, tiny_beta, H0, 0., pair_chunk=1,
                collect_stage_units=True)
            _, value = losses._weighted_matched_plate_values(match.terms, weight, workspace)
            self.assertEqual(value.item(), expected_multiple * u * weight)

        # A common translation cancels before the corner norm.
        # The detached stage workspace remains valid without a graph.
        base = axis_plates([2. ** 126])
        c = base.center.clone()
        c[:, 2] = (2 * beta * .25 * u) ** .5
        wide = Plate(c, base.rotation, base.extent, base.thickness)
        match, workspace = losses._match_plate_set(
            wide, base, beta, H0, 0., pair_chunk=1, collect_stage_units=True)
        metric, value = losses._weighted_matched_plate_values(match.terms, weight, workspace)
        self.assertEqual(metric.item(), 0.)
        torch.testing.assert_close(value,
            (c[0, 2].double().square() * weight / (2 * beta)).float(),
            rtol=4e-6, atol=0.)

        # EC-140: combine the independently recovered tiny thickness
        # contribution with the recovered corner, while the public metric
        # still includes the original stored physical thickness cost.
        base = axis_plates([0.], thickness=.04)
        c = base.center.clone()
        c[:, 2] = (2 * beta * .25 * u) ** .5
        thick = Plate(c, base.rotation, base.extent, torch.tensor([[.05]]))
        match, workspace = losses._match_plate_set(
            thick, base, beta, .01, 2*u, pair_chunk=1, collect_stage_units=True)
        self.assertGreater(match.terms.weighted_thickness.item(), 0.)
        metric, value = losses._weighted_matched_plate_values(match.terms, weight, workspace)
        ratio = (thick.thickness[0, 0].double() - base.thickness[0, 0].double()).abs()
        ratio = ratio / float(torch.tensor(.01))
        expected = ((c[0, 2].double().square() / (2 * beta)
                     + (ratio - beta / 2) * (2*u)) * weight).float()
        torch.testing.assert_close(value, expected, rtol=4e-6, atol=0.)
        self.assertEqual(metric.item(), match.terms.total.item())

        # The matrix prefilter is only a fast path. Unit weights and
        # ordinary samples retain their original public FP32 objective.
        base = axis_plates([0.])
        ordinary = axis_plates([.1])
        match, workspace = losses._match_plate_set(
            ordinary, base, beta, H0, 0., pair_chunk=1,
            collect_stage_units=True)
        self.assertIsNone(workspace)
        _, value = losses._weighted_matched_plate_values(match.terms, weight, workspace)
        torch.testing.assert_close(value, match.terms.total[0] * weight,
                                   rtol=0., atol=0.)

    def test_tiny_d4_mean_recovers_before_physical_rounding(self):
        """Ordinary beta/dimensions: tiny corner penalties can change Hungarian."""
        from rgformer import losses
        from rgformer.geometry import stack_plates
        from torch.utils.checkpoint import checkpoint

        u = 2. ** -149
        beta = float(torch.tensor(.02))
        low = (2 * beta * .49 * u) ** .5
        high = (2 * beta * 1.49 * u) ** .5
        c = torch.tensor([[0., 0., (low + high) / 2]])
        angle = (high - low) / .2
        r = torch.tensor([[[1., 0., 0.], [0., 1., -angle],
                           [0., angle, 1.]]])
        e = torch.tensor([[.3, .2]])
        h = torch.tensor([[.01]])
        a = Plate(c, r, e, h)
        b = Plate(torch.zeros_like(c), torch.eye(3)[None], e, h)

        # Independent binary64 reference from stored plate parameters.
        # All nonzero residuals here lie on z, so no common-translation
        # loss or binary64 underflow is involved in this reference.
        delta = c.double()[0, 2] + torch.tensor([-1., -1., 1., 1.],
            dtype=torch.float64) * e.double()[0, 1] * r.double()[0, 2, 1] / 2
        terms = delta.square() / (2 * beta)
        expected = terms.mean().float()
        self.assertEqual(expected.item(), u)
        self.assertEqual(terms.float().mean().item(), 0.)
        pred = stack_plates([a, b])
        target = stack_plates([b, a])
        desired = torch.tensor([[u, 0.], [0., u]])
        for representation in d4_representations(pred):
            for chunk in (1, 3, 8192):
                matrix = plate_cost_matrix(representation, target, beta, H0, 0.,
                                           pair_chunk=chunk)
                torch.testing.assert_close(matrix, desired, rtol=0., atol=0.)
                self.assertEqual(match_plate_set(representation, target, beta, H0,
                                                0., pair_chunk=chunk).col_indices.tolist(),
                                 [1, 0])

        # Transitional detached D4 forward repair still agrees with
        # recompute; subnormal radial derivative recovery is retired.
        for amp in (False, True):
            center = c.clone().requires_grad_()
            rotation = r.clone().requires_grad_()
            def cost(center, rotation):
                return matched_plate_cost(Plate(center, rotation, e, h),
                                          b, beta, H0, 0.)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                result = checkpoint(cost, center, rotation, use_reentrant=False)
            self.assertEqual(result.item(), expected.item())
            cg, rg = torch.autograd.grad(result.sum(), (center, rotation))
            self.assertTrue(torch.isfinite(cg).all())
            self.assertTrue(torch.isfinite(rg).all())

        # Directly exercise a D4 candidate containing both quadratic and
        # linear radii at the smallest FP32 units. Two corners of each
        # kind: true mean (2/3 + 3/2)/2 u rounds to u, not 2u.
        vectors = torch.full((1, 4, 4, 3), .1)
        diag = torch.arange(4)
        vectors[:, diag, diag] = torch.tensor([[2*u, 0., 0.],
            [3*u, 0., 0.], [2*u, 0., 0.], [3*u, 0., 0.]])
        idx, perms = losses._d4_indices(vectors.device)
        self.assertEqual(losses._d4_corner_cost(vectors, 3*u, idx, perms).item(), u)


    def test_narrow_rotated_corner_products_preserve_hungarian_and_vjp(self):
        """Distinct thin sides can have identical stored relative corners."""
        from fractions import Fraction
        from torch.utils.checkpoint import checkpoint
        from rgformer import losses
        from rgformer.geometry import midplane_corners

        u = torch.tensor(2. ** -.5)
        rotation = torch.tensor([[[u, -u, 0.], [u, u, 0.], [0., 0., 1.]]]).repeat(2, 1, 1)
        w0 = torch.tensor(1e-5)
        w1 = torch.nextafter(w0, torch.tensor(torch.inf))
        w2 = torch.nextafter(w1, torch.tensor(torch.inf))
        extent = torch.tensor([[1., w0], [1., w2]])
        reference_extent = torch.tensor([[1., w2], [1., w1]])
        c = torch.zeros(2, 3)
        h = torch.full((2, 1), H0)
        pred = Plate(c, rotation, extent, h)
        target = Plate(c, rotation, reference_extent, h)
        beta = float(torch.tensor(.01))
        # The previous subtraction of rounded offsets cannot distinguish
        # any of the widths, even though all are ordinary positive FP32.
        a = midplane_corners(pred, relative=True)
        b = midplane_corners(target, relative=True)
        self.assertTrue(torch.equal(a[0], a[1]))
        self.assertTrue(torch.equal(a, b))
        v2 = rotation[0, :, 1].double().square().sum()
        dw = extent[:, None, 1].double() - reference_extent[None, :, 1].double()
        expected = (dw.square() * v2 / (8 * beta)).float()
        self.assertGreater(expected[0, 1].item(), 0.)
        self.assertEqual(linear_sum_assignment(expected.numpy())[1].tolist(), [1, 0])

        # All D4 reindexings and pair tiles must read the same original
        # geometric factors. Force tiny repair blocks as a boundary check.
        with patch.object(losses, "_CORNER_PRODUCT_REPAIR_CHUNK", 3):
            for equivalent in d4_representations(pred):
                for chunk in (1, 8192):
                    got = plate_cost_matrix(equivalent, target, beta, H0, 0.,
                                            pair_chunk=chunk)
                    torch.testing.assert_close(got, expected, rtol=2e-6, atol=0.)
        for bf16 in (False, True):
            e = extent.clone().requires_grad_()
            r = rotation.clone().requires_grad_()
            center = c.clone().requires_grad_()
            live = Plate(center, r, e, h)
            paired = take_plates(target, torch.tensor([1, 0]))

            def recompute(center, r, e):
                return matched_plate_cost(Plate(center, r, e, h), paired, beta, H0, 0.)

            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                match = match_plate_set(live, target, beta, H0, 0., pair_chunk=1)
                actual = checkpoint(recompute, center, r, e, use_reentrant=False)
            self.assertEqual(match.col_indices.tolist(), [1, 0])
            torch.testing.assert_close(actual, match.terms.total, rtol=0., atol=0.)
            torch.testing.assert_close(actual, expected[range(2), [1, 0]],
                                       rtol=2e-6, atol=0.)
            ge, gr, gc = torch.autograd.grad(actual.sum(), (e, r, center),
                                             create_graph=True)
            width_grad = (dw[0, 1] * v2 / (4 * beta)).float()
            torch.testing.assert_close(ge[0, 1], width_grad, rtol=2e-6, atol=0.)
            self.assertTrue(torch.equal(ge[1], torch.zeros_like(ge[1])))
            self.assertTrue(torch.equal(gc, torch.zeros_like(gc)))
            self.assertTrue(torch.isfinite(gr).all())
            # No specialized higher-order norm contract at zero (R17).

        # Independent exact stored-operand reference including world
        # centers: a tiny translation partly cancels the thin side change.
        # Compare the complete component values, not only the final norm.
        one = take_plates(pred, torch.tensor([0]))
        other = take_plates(target, torch.tensor([1]))
        shift = torch.tensor([[float(w1-w0) * float(u) / 2, 0., 0.]])
        other = Plate(shift, other.rotation, other.extent, other.thickness)
        aa, bb = (midplane_corners(x, relative=True) for x in (one, other))
        delta = losses._corner_delta(one.center, other.center, aa, bb)
        repaired = losses._recover_corner_products(
            delta, one.center, other.center,
            losses._prepare_corner_products(one), losses._prepare_corner_products(other))
        signs = ((-1, -1), (1, -1), (1, 1), (-1, 1))

        def exact_coordinate(plate, corner, axis):
            F = lambda x: Fraction(float(x))
            return F(plate.center[0, axis]) + sum(
                signs[corner][k] * F(plate.extent[0, k]) *
                F(plate.rotation[0, axis, k]) / 2 for k in range(2))

        for i in range(4):
            for j in range(4):
                for k in range(3):
                    ref = torch.tensor(float(exact_coordinate(one, i, k) -
                                             exact_coordinate(other, j, k)))
                    # Non-cancelling coordinates retain the ordinary path.
                    if i == j:
                        self.assertEqual(repaired[0, i, j, k].item(), ref.item())



    def test_selected_d4_native_radial_graph_all_permutations_and_ties(self):
        from rgformer import losses
        from torch.utils.checkpoint import checkpoint

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        beta = .7
        for device in devices:
            row, perm = losses._d4_indices(torch.device(device))
            base = torch.full((10, 4, 4, 3), 2., device=device)
            for i in range(8):
                # Include radii on both sides of beta in the selected vectors.
                base[i, row, perm[i]] = torch.tensor(
                    [[.1,.2,.3], [.4,.3,.2], [.7,.1,.2], [.8,.3,.4]], device=device)
            base[8].fill_(.125)  # exact tie, first minimum is permissible
            base[9, row, perm[3]] = 0.  # coincident selected corners
            x = base.clone().requires_grad_()
            y = base.clone().requires_grad_()
            calls = []
            original = losses.spatial_norm

            def observe(delta):
                calls.append((tuple(delta.shape), torch.is_grad_enabled()))
                return original(delta)

            amp = device == "cpu" or torch.cuda.is_bf16_supported()
            with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                with patch.object(losses, "spatial_norm", side_effect=observe):
                    actual = losses._d4_corner_cost(x, beta, row, perm)
                expected = full_graph_d4_reference(y, beta, row, perm)
                replay = checkpoint(lambda v: losses._d4_corner_cost(v, beta, row, perm),
                                    x, use_reentrant=False)
            self.assertEqual(calls, [((10,4,4,3),False), ((10,4,3),True)])
            self.assertEqual(actual.dtype, torch.float32)
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-7)
            torch.testing.assert_close(replay, actual)
            upstream = torch.linspace(-1., 2., len(base), device=device)
            g, = torch.autograd.grad(actual, x, upstream)
            want, = torch.autograd.grad(expected, y, upstream)
            replay_g, = torch.autograd.grad(replay, x, upstream)
            torch.testing.assert_close(g, want, rtol=3e-6, atol=1e-7)
            torch.testing.assert_close(replay_g, g)
            self.assertTrue(torch.isfinite(g).all())
            for i in range(9):
                support = torch.zeros(4,4,dtype=torch.bool,device=device)
                support[row, perm[i if i < 8 else 0]] = True
                self.assertTrue(torch.equal(g[i].ne(0).any(-1), support))
            self.assertTrue(torch.equal(g[9], torch.zeros_like(g[9])))

    def test_selected_d4_real_hungarian_and_matched_gradients(self):
        from rgformer import losses
        rng = torch.Generator().manual_seed(9802)
        raw_p = torch.randn(12, 12, generator=rng)
        raw_q = torch.randn(12, 12, generator=rng)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            p0 = parameterize_plate(raw_p.to(device), 1e-6)
            q0 = parameterize_plate(raw_q.to(device), 1e-6)
            q = take_plates(q0, torch.tensor([0,0]+list(range(2,12)), device=device))
            for amp in (False, True):
                if amp and device == "cuda" and not torch.cuda.is_bf16_supported():
                    continue
                with self.subTest(device=device, bf16=amp):
                    values = tuple(v.detach().requires_grad_() for v in p0.tensors())
                    p = Plate(*values)
                    pd = Plate(*(v.detach().double().requires_grad_() for v in values))
                    qd = Plate(*(v.double() for v in q.tensors()))
                    beta, h0, weight = .034, .05, .02
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                        matrix = plate_cost_matrix(p,q,beta,h0,weight,pair_chunk=17)
                        with patch.object(losses,"linear_sum_assignment",
                                          wraps=linear_sum_assignment) as solve:
                            actual = match_plate_set(p,q,beta,h0,weight,pair_chunk=17)
                        solve.assert_called_once()
                    with torch.no_grad():
                        reference = brute_matrix(pd,qd,beta,h0,weight)
                    torch.testing.assert_close(matrix,reference.float(),rtol=4e-6,atol=2e-7)
                    row, col = actual.row_indices, actual.col_indices
                    self.assertEqual(actual.terms.total.dtype,torch.float32)
                    torch.testing.assert_close(actual.terms.total,matrix[row,col])
                    rr,cc = linear_sum_assignment(reference.cpu().numpy())
                    torch.testing.assert_close(actual.terms.total.sum(),
                                               reference[rr,cc].sum().float())
                    # Compare the actual selected geometry gradient rather than
                    # comparing two invocations of the same production helper.
                    expected = torch.stack([direct_pair(pd,qd,i,j,beta,h0,weight)
                                            for i,j in zip(row.tolist(),col.tolist())])
                    upstream = torch.linspace(-.7,1.4,len(raw_p),device=device)
                    gradients = torch.autograd.grad(actual.terms.total,values,upstream)
                    ref = torch.autograd.grad(expected,pd.tensors(),upstream.double())
                    for got,want in zip(gradients,ref):
                        self.assertTrue(torch.isfinite(got).all())
                        torch.testing.assert_close(got,want.float(),rtol=2e-5,atol=8e-7)


    def test_rotated_corner_residual_in_real_d4_matching_and_gradient(self):
        """Two distinct ordinary squares must not become a zero-cost match."""
        from torch.utils.checkpoint import checkpoint

        # Two reflected orientations near 45 degrees. Both are right-handed
        # rotations represented in FP32. The two rounded axis products of
        # each square coincide, while the actual product difference is
        # about 2.55e-8. Non-cancelling diagonal coordinates are identical.
        c, s = torch.tensor(.7071067690849304), torch.tensor(.7071068286895752)
        z, one = torch.tensor(0.), torch.tensor(1.)

        def rotation(c, s):
            return torch.stack((c, -s, z, s, c, z, z, z, one)).reshape(3, 3)

        pr = torch.stack((rotation(c, s), torch.eye(3)))
        qr = torch.stack((rotation(s, c), torch.eye(3)))
        e = torch.tensor([[.8543619513511658, .8543619513511658], [.61, .33]])
        pc = torch.tensor([[0., 0., 0.], [.9, -.8, .9]])
        h = torch.full((2, 1), .04)
        flip = torch.tensor([1, 0])
        target = take_plates(Plate(pc, qr, e, h), flip)
        base = Plate(pc, pr, e, h)
        self.assertEqual((e[0, 0]*.5*c).item(), (e[0, 0]*.5*s).item())

        def double_plate(p):
            return Plate(*(v.double() for v in p.as_dict().values()))

        for beta in (2.**-28, .02):
            # Independent FP64 full corner/permutation reference, not the
            # production corner constructor, radius kernel or D4 reducer.
            want = brute_matrix(double_plate(base), double_plate(target),
                                beta, H0, 0.)
            self.assertGreater(want[0, 1].item(), 0.)
            for representation in d4_representations(base):
                for chunk in (1, 8192):
                    actual = plate_cost_matrix(representation, target, beta, H0, 0.,
                                               pair_chunk=chunk)
                    torch.testing.assert_close(actual, want.float(), rtol=3e-6, atol=0.)
            for bf16 in (False, True):
                center = pc.clone().requires_grad_()
                axes = pr.clone().requires_grad_()
                extent = e.clone().requires_grad_()
                er, rr, cr = (t.detach().double().requires_grad_()
                              for t in (extent, axes, center))
                direct = Plate(cr, rr, er, h.double())
                expected = direct_pair(direct, double_plate(target), 0, 1, beta, H0, 0.)
                re, ra, rc = torch.autograd.grad(expected, (er, rr, cr))

                def costs(center, axes, extent):
                    plate = Plate(center, axes, extent, h)
                    return matched_plate_cost(plate, take_plates(target, flip), beta, H0, 0.)

                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    match = match_plate_set(Plate(center, axes, extent, h),
                                            target, beta, H0, 0., pair_chunk=1)
                    self.assertEqual(match.row_indices.tolist(), [0, 1])
                    self.assertEqual(match.col_indices.tolist(), [1, 0])
                    actual = checkpoint(costs, center, axes, extent, use_reentrant=False)
                torch.testing.assert_close(actual, match.terms.total, rtol=0, atol=0)
                torch.testing.assert_close(actual[0], expected.float(), rtol=3e-6, atol=0.)
                self.assertEqual(actual[1].item(), 0.)
                ge, ga, gc = torch.autograd.grad(actual[0], (extent, axes, center))
                # Rotation and center gradients are ordinary direct
                # mathematical references. The tiny extent gradient is a
                # difference of large contributions; check exact linear
                # region and the nonzero sign in the default quadratic one.
                torch.testing.assert_close(ga, ra.float(), rtol=3e-6, atol=0.)
                torch.testing.assert_close(gc, rc.float(), rtol=0, atol=0.)
                if beta < 1e-8:
                    torch.testing.assert_close(ge, re.float(), rtol=0, atol=0.)
                else:
                    self.assertTrue((ge[0] > 0).all())
                    self.assertTrue(torch.isfinite(ge).all())

    def test_d4_nonzero_cost_is_invariant_under_cyclic_reindexing(self):
        """Equivalent predicted corner order must not perturb matching cost."""
        # A deterministic corpus in ordinary normalized coordinates; both
        # the prediction and the reference can use any of the eight
        # right-handed rectangular parameterizations. These axis-aligned
        # geometries have exactly reindexed stored FP32 corner offsets.
        rng = torch.Generator().manual_seed(6701)
        count = 4096
        pc = torch.rand(count, 3, generator=rng) * 2. - 1.
        qc = torch.rand(count, 3, generator=rng) * 2. - 1.
        pe = torch.rand(count, 2, generator=rng) * 1.4 + .05
        qe = torch.rand(count, 2, generator=rng) * 1.4 + .05
        r = torch.eye(3).expand(count, 3, 3)
        h = torch.full((count, 1), .04)
        p, q = Plate(pc, r, pe, h), Plate(qc, r, qe, h)
        beta = float(torch.tensor(.02))

        # Independent FP64 radial SmoothL1 and explicit eight permutations
        # on the actual stored coordinates, not on production distances.
        def corners64(c, e):
            xy = e.double()[:, None, :] * torch.tensor(
                [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]],
                dtype=torch.float64) * .5
            return c.double()[:, None, :] + F.pad(xy, (0, 1))

        a, b = corners64(pc, pe), corners64(qc, qe)
        costs = []
        for direction in (1, -1):
            for start in range(4):
                order = [(start + direction * k) % 4 for k in range(4)]
                distance = torch.linalg.vector_norm(a - b[:, order], dim=-1)
                radial = torch.where(distance < beta,
                                     distance.square() / (2. * beta),
                                     distance - beta / 2.)
                costs.append(radial.mean(-1))
        expected = torch.stack(costs, -1).min(-1).values.float()

        with torch.no_grad():
            baseline = matched_plate_terms(p, q, beta, 1., 0.).corner
            torch.testing.assert_close(baseline, expected, rtol=4e-6, atol=0.)
            for pv, qv in zip(d4_representations(p), d4_representations(q)):
                # Reindexing only one side matters: simultaneous reindexing
                # alone could conceal a prediction-order-dependent mean.
                for a, b in ((pv, q), (p, qv), (pv, qv)):
                    actual = matched_plate_terms(a, b, beta, 1., 0.).corner
                    torch.testing.assert_close(actual, baseline, rtol=0., atol=0.)

        # The exact EC-67 counterexample as two geometrically identical
        # predictions with different representations, not just equal costs
        # on an isolated tensor. The detached Hungarian rows must agree.
        pi = take_plates(p, torch.tensor([2, 2]))
        qi = take_plates(q, torch.tensor([2, 3]))
        transformed = list(d4_representations(pi))[0]
        repeated = Plate(pi.center,
                         torch.stack((pi.rotation[0], transformed.rotation[1])),
                         pi.extent, pi.thickness)
        matrix = plate_cost_matrix(repeated, qi, beta, 1., 0., pair_chunk=1)
        torch.testing.assert_close(matrix[0], matrix[1], rtol=0., atol=0.)
        match = match_plate_set(repeated, qi, beta, 1., 0., pair_chunk=1)
        self.assertEqual(sorted(match.col_indices.tolist()), [0, 1])
        torch.testing.assert_close(
            match.terms.corner, matrix[match.row_indices, match.col_indices],
            rtol=0., atol=0.)

    def test_d4_invariant_matching_and_native_gradients(self):
        """Exercise ordinary FP32 D4 invariance and the actual first gradient."""
        from torch.utils.checkpoint import checkpoint

        cases = (
            # Ordinary nonzero, non-symmetric corner costs.
            ([[.9707760810852051, .513116717338562, -.23251044750213623],
              [.2, -.3, 4.]],
             [[.14470326900482178, .6086180806159973], [.8, .35]],
             [[.22, -.32, 4.1],
              [.637981653213501, .4606062173843384, -.7180643081665039]],
             [[.7, .4], [.4905431270599365, .3995074927806854]],
             (.02, .8)),
        )
        r = torch.eye(3).repeat(2, 1, 1)
        h = torch.full((2, 1), .04)
        order = torch.tensor([1, 0])
        for pc, pe, qc, qe, betas in cases:
            c = torch.tensor(pc, requires_grad=True)
            e = torch.tensor(pe, requires_grad=True)
            p = Plate(c, r, e, h)
            q = Plate(torch.tensor(qc), r, torch.tensor(qe), h)
            c64 = c.detach().double().requires_grad_()
            e64 = e.detach().double().requires_grad_()
            p64 = Plate(c64, r.double(), e64, h.double())
            q64 = Plate(*(v.double() for v in q.as_dict().values()))

            for beta in betas:
                beta = float(torch.tensor(beta))
                expected = brute_matrix(p64, q64, beta, 1., 0.)
                rows, cols = linear_sum_assignment(expected.detach().numpy())
                self.assertEqual(cols.tolist(), [1, 0])
                baseline = plate_cost_matrix(p, q, beta, 1., 0.)
                torch.testing.assert_close(baseline, expected.float(),
                                           rtol=4e-6, atol=0.)
                for variant, qv in enumerate(reversed(list(d4_representations(q)))):
                    for amp in (False, True):
                        with self.subTest(beta=beta, variant=variant, amp=amp):
                            # Transform prediction only here and reference
                            # in a different D4 order, preserving all
                            # original geometry leaves through the view.
                            def transform(center, extent):
                                return list(d4_representations(
                                    Plate(center, r, extent, h)))[variant]

                            pv = transform(c, e)
                            target = qv
                            def recompute(center, extent):
                                return matched_plate_terms(
                                    transform(center, extent),
                                    take_plates(target, order), beta, 1., 0.).corner

                            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                                for chunk in (1, 8192):
                                    matrix = plate_cost_matrix(
                                        pv, q, beta, 1., 0., pair_chunk=chunk)
                                    torch.testing.assert_close(matrix, baseline,
                                                               rtol=0., atol=0.)
                                match = match_plate_set(
                                    pv, target, beta, 1., 0., pair_chunk=1)
                                replay = checkpoint(recompute, c, e, use_reentrant=False)
                                actual = match.terms.corner
                            self.assertEqual(match.col_indices.tolist(), [1, 0])
                            torch.testing.assert_close(actual, baseline[rows, cols],
                                                       rtol=0., atol=0.)
                            torch.testing.assert_close(replay, actual, rtol=0., atol=0.)
                            for sign in (1., -1.):
                                g = torch.tensor([sign, -sign])
                                ref = torch.autograd.grad(
                                    expected[rows, cols], (c64, e64), g.double(),
                                    retain_graph=True)
                                grad = torch.autograd.grad(actual, (c, e), g,
                                                           retain_graph=True)
                                replay_grad = torch.autograd.grad(
                                    replay, (c, e), g, retain_graph=True)
                                for got, want, ckpt in zip(grad, ref, replay_grad):
                                    torch.testing.assert_close(got, want.float(),
                                                               rtol=5e-6, atol=1e-7)
                                    torch.testing.assert_close(ckpt, got, rtol=0., atol=0.)




    def test_corner_cancellation_preserves_real_hungarian_and_vjp(self):
        """Near-contact corners must retain the actual signed residual."""
        from torch.utils.checkpoint import checkpoint

        tenth = torch.tensor(.1)
        cases = (
            # Center subtraction loses a half-ULP of the large coordinate.
            (1., 2.**-25, 3., 1., False),
            # Local corner subtraction loses a small difference.
            (float(torch.tensor(.9)), 0., 2., .2, False),
            # Both subtractions round to the same magnitude, but their
            # low parts differ by one actual FP32 ULP of the reference.
            (1., float(torch.nextafter(tenth, torch.tensor(float("inf")))),
             2., .2, False),
            # The low parts really cancel: do not invent a nonzero edge.
            (1., float(tenth), 2., .2, True),
        )
        r = torch.eye(3).repeat(2,1,1)
        h = torch.full((2,1),.04)
        order = torch.tensor([1,0])
        for px,qx,pe,qe,exact in cases:
            for sign in (1.,-1.):
                for beta in (2.**-31,.02):
                    with self.subTest(px=px,qx=qx,sign=sign,beta=beta):
                        c = torch.tensor([[sign*px,0.,0.],[.2,-.3,4.]],
                                         requires_grad=True)
                        e = torch.tensor([[pe,.5],[.8,.35]],requires_grad=True)
                        p = Plate(c,r,e,h)
                        q = Plate(torch.tensor([[.2,-.3,4.],[sign*qx,0.,0.]]),r,
                                  torch.tensor([[.8,.35],[qe,.5]]),h)
                        c64 = c.detach().double().requires_grad_()
                        e64 = e.detach().double().requires_grad_()
                        p64 = Plate(c64,r.double(),e64,h.double())
                        q64 = Plate(*(v.double() for v in q.as_dict().values()))
                        b = float(torch.tensor(beta))
                        expected = brute_matrix(p64,q64,b,1.,0.)
                        _, cols = linear_sum_assignment(expected.detach().numpy())
                        self.assertEqual(cols.tolist(),[1,0])
                        # All actual stored FP32 inputs are promoted, not
                        # the already rounded production corner differences.
                        def recompute(center, extent):
                            return matched_plate_terms(
                                Plate(center,r,extent,h),take_plates(q,order),
                                beta,1.,0.).corner
                        for amp in (False,True):
                            with torch.autocast("cpu",dtype=torch.bfloat16,enabled=amp):
                                for chunk in (1,8192):
                                    matrix = plate_cost_matrix(
                                        p,q,beta,1.,0.,pair_chunk=chunk)
                                    self.assertFalse(matrix.requires_grad)
                                    torch.testing.assert_close(
                                        matrix,expected.float(),rtol=3e-6,atol=0.)
                                match = match_plate_set(p,q,beta,1.,0.,pair_chunk=1)
                                replay = checkpoint(recompute,c,e,use_reentrant=False)
                            self.assertEqual(match.col_indices.tolist(),[1,0])
                            actual = match.terms.corner
                            torch.testing.assert_close(
                                actual,matrix[range(2),order],rtol=0.,atol=0.)
                            torch.testing.assert_close(replay,actual,rtol=0.,atol=0.)
                            for upstream in (1.,-1.):
                                g = torch.tensor([upstream,-upstream])
                                ref_grad = torch.autograd.grad(
                                    expected[range(2),order],(c64,e64),
                                    g.double(),retain_graph=True)
                                grad = torch.autograd.grad(
                                    actual,(c,e),g,retain_graph=True)
                                ckpt_grad = torch.autograd.grad(
                                    replay,(c,e),g,retain_graph=True)
                                for got,ref,replayed in zip(grad,ref_grad,ckpt_grad):
                                    torch.testing.assert_close(
                                        got,ref.float(),rtol=2e-7,atol=4e-8)
                                    torch.testing.assert_close(
                                        got,replayed,rtol=0.,atol=0.)
                                if beta < 1e-8 and not exact:
                                    self.assertEqual(grad[0][0,0].item(),0.)
                                    self.assertEqual(grad[1][0,0].item(),upstream*.5)

    def test_corner_delta_private_scratch_preserves_value_and_vjp(self):
        from rgformer import losses
        from torch.utils.checkpoint import checkpoint

        def previous(pc, rc, po, ro):
            def two_diff(left, right, difference):
                vr = left - difference
                vl = difference + vr
                return (left - vl) - (right - vr)
            dc = pc - rc
            pl, rl = po.unsqueeze(-2), ro.unsqueeze(-3)
            do = pl - rl
            c = dc[..., None, None, :]
            delta = c + do
            with torch.no_grad():
                a, b = c.abs(), do.abs()
                cancels = ((c < 0) != (do < 0)) & (a > 0) & (b > 0)
                cancels = cancels & torch.isfinite(delta) & (
                    delta.abs() <= torch.minimum(a, b))
                cl = two_diff(pc, rc, dc)[..., None, None, :]
                ol = two_diff(pl, rl, do)
                low = cl + ol
                tail = two_diff(cl, -ol, low)
                recover = cancels & torch.isfinite(low) & torch.isfinite(tail)
                low = low.masked_fill(~recover, 0.)
                tail = tail.masked_fill(~recover, 0.)
            return (delta + low) + tail

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            g = torch.Generator(device=device).manual_seed(11203)
            # Strided, broadcast pair banks, not expanded contiguous
            # inputs. Actual residuals include signed zeros and close
            # cancellation at normal and wide exponents.
            pc = torch.randn((3,6),generator=g,device=device)[:,::2]
            rc = torch.randn((5,6),generator=g,device=device)[:,::2]
            po = torch.randn((3,4,6),generator=g,device=device)[...,::2]
            ro = torch.randn((5,4,6),generator=g,device=device)[...,::2]
            pc[0] = torch.tensor([2.**24, -0., 2.**-100],device=device)
            rc[0] = torch.tensor([1., 0., 0.],device=device)
            po[0,0] = torch.tensor([-2.**24, -0., -2.**-100],device=device)
            ro[0,0] = torch.tensor([0., 0., 0.],device=device)
            pc[1,0] = 2.**120
            rc[1,0] = 2.**96
            po[1,1,0] = -2.**120
            args = (pc[:,None],rc[None],po[:,None],ro[None])
            saved = [x.clone() for x in args]
            expected = previous(*args)
            # Both detached modes must give the exact same rounded
            # result, including the sign of zero, without editing inputs.
            for context in (torch.no_grad, torch.inference_mode):
                with context():
                    actual = losses._corner_delta(*args)
                self.assertTrue(torch.equal(actual.view(torch.int32),
                                            expected.view(torch.int32)))
            for x,y in zip(args,saved):
                self.assertTrue(torch.equal(x.view(torch.int32),y.view(torch.int32)))
            # Invalid lanes preserve the previous failure behavior.
            bad = args[0].clone()
            bad[0,0,0] = float("inf")
            bad[1,0,1] = float("nan")
            bad_args = (bad,*args[1:])
            torch.testing.assert_close(losses._corner_delta(*bad_args),
                                       previous(*bad_args),rtol=0.,atol=0.,
                                       equal_nan=True)
            # Live matched path: preserve the original affine VJP and
            # the second derivative of a nonlinear consumer. Exercise
            # ordinary and non-reentrant replay with BF16 outer scope.
            live = tuple(x.detach().requires_grad_() for x in args)
            upstream = torch.randn(expected.shape,generator=g,device=device)
            for use_checkpoint in (False,True):
                with torch.autocast(device,dtype=torch.bfloat16,
                                    enabled=device=="cpu" or torch.cuda.is_bf16_supported()):
                    v = (checkpoint(losses._corner_delta,*live,
                                    use_reentrant=False,preserve_rng_state=True)
                         if use_checkpoint else losses._corner_delta(*live))
                    ref = previous(*live)
                self.assertTrue(torch.equal(v.view(torch.int32),ref.view(torch.int32)))
                # Bounded nonlinear consumer, avoiding unrelated wide
                # squared intermediates for the extreme lanes.
                def derivatives(value):
                    out = (value * 2.**-60).square().sum() + (value * upstream).sum()
                    first = torch.autograd.grad(out,live,create_graph=True)
                    second = torch.autograd.grad(sum(x.sum() for x in first),live)
                    return first,second
                for got,want in zip(derivatives(v),derivatives(ref)):
                    for a,b in zip(got,want):
                        torch.testing.assert_close(a,b,rtol=0.,atol=0.)
                        self.assertTrue(torch.isfinite(a).all())

    def test_corner_cancellation_low_tail_and_higher_derivatives(self):
        from rgformer.geometry import midplane_corners
        from rgformer.losses import _corner_delta

        r = torch.eye(3)[None]
        h = torch.ones(1,1)*.04
        # In one real pair of corners the rounded center/offset sum is
        # 2^-24. The rounded sum of the two low parts is -2^-24,
        # but its own low part is 2^-49. Do not discard this last bit.
        prev_one = torch.nextafter(torch.tensor(1.),torch.tensor(0.))
        prev_half = torch.nextafter(torch.tensor(2.**-25),torch.tensor(0.))
        c = torch.tensor([[1.,0.,0.]],requires_grad=True)
        q_c = torch.tensor([[2.**-25,0.,0.]],requires_grad=True)
        e = torch.stack((2*prev_one,torch.tensor(.5)))[None].requires_grad_()
        q_e = torch.stack((2*prev_half,torch.tensor(.5)))[None].requires_grad_()
        p = Plate(c,r,e,h)
        q = Plate(q_c,r,q_e,h)
        a,b = midplane_corners(p,relative=True),midplane_corners(q,relative=True)
        delta = _corner_delta(c,q_c,a,b)
        # Calculate the independent reference from absolute FP64 corners
        # (all the values in this case fit exactly in FP64).
        expected = (c.double()[:,None,None,:]+a.double().unsqueeze(-2)
                    - (q_c.double()[:,None,None,:]+b.double().unsqueeze(-3)))
        self.assertEqual(expected[0,0,1,0].item(),2.**-49)
        self.assertEqual(delta[0,0,1,0].item(),2.**-49)
        grad = torch.autograd.grad(delta[0,0,1,0],(c,q_c,e,q_e),retain_graph=True)
        ref_grad = torch.autograd.grad(expected[0,0,1,0],(c,q_c,e,q_e))
        for got,ref in zip(grad,ref_grad):
            torch.testing.assert_close(got,ref,rtol=0.,atol=0.)

        # In the actual quadratic near-contact branch, compensation is
        # a numerical choice, not a new differentiation path or detach.
        # Check center, extent and rotation VJPs, plus center curvature.
        c = torch.tensor([[1.,0.,0.]],requires_grad=True)
        e = torch.tensor([[3.,.5]],requires_grad=True)
        rot = torch.eye(3)[None].requires_grad_()
        q = Plate(torch.tensor([[2.**-25,0.,0.]]),r,torch.tensor([[1.,.5]]),h)
        p = Plate(c,rot,e,h)
        leaves64 = tuple(v.detach().double().requires_grad_() for v in (c,e,rot))
        p64 = Plate(leaves64[0],leaves64[2],leaves64[1],h.double())
        q64 = Plate(*(v.double() for v in q.as_dict().values()))
        beta = float(torch.tensor(.02))
        actual = matched_plate_terms(p,q,beta,1.,0.).corner.sum()
        expected = direct_pair(p64,q64,0,0,beta,1.,0.)
        grad = torch.autograd.grad(actual,(c,e,rot),create_graph=True)
        ref_grad = torch.autograd.grad(expected,leaves64,create_graph=True)
        for got,ref in zip(grad,ref_grad):
            torch.testing.assert_close(got,ref.float(),rtol=3e-7,atol=4e-8)
        second, = torch.autograd.grad(grad[0][0,0],c)
        ref_second, = torch.autograd.grad(ref_grad[0][0,0],leaves64[0])
        torch.testing.assert_close(second,ref_second.float(),rtol=3e-6,atol=1e-7)




    def test_selected_corner_direction_signed_reduction(self):
        """EC-223: actual selected storage, wide cancellation and final stage units."""
        from fractions import Fraction
        from rgformer import losses

        def action(x, d, beta, stage=None, wide=None):
            return losses._corner_direction_action(
                losses._SelectedCornerDirection(x, d, beta, wide), stage_weight=stage)

        # Exact rational quadratic rows. Products across coordinates,
        # corners and the stage chunk boundary cancel before rounding.
        n = 343
        x = torch.zeros(n, 4, 3)
        x[..., 0], x[..., 1] = .25, .5
        d = torch.zeros_like(x)
        d[0, :, 0], d[-1, :, 0] = 2.**120, -2.**120
        d[1, :, 0], d[1, :, 1] = 3., -.25
        beta, stage = .7, 1.7
        exact = (Fraction(5, 8) * Fraction(float(torch.tensor(stage)))
                 / (n * Fraction(float(torch.tensor(beta)))))
        want = torch.tensor(float(exact))
        torch.testing.assert_close(action(x, d, beta, stage), want, rtol=0., atol=0.)

        # Linear axis slope is exactly +/-1, even when the radii differ
        # and beta is not a power of two. No reciprocal rounding residue.
        x.zero_()
        x[..., 0] = 1.
        x[-1, :, 0] = 3.
        d.zero_()
        d[0, :, 0], d[-1, :, 0] = 2.**100, -2.**100
        d[1, :, 0] = 1.
        torch.testing.assert_close(action(x, d, .3, 1.),
                                   torch.tensor(1/n), rtol=0., atol=0.)

        # Exact perpendicular direction on a non-axis linear radius:
        # the same normalization factor multiplies the three products.
        x = torch.tensor([1., 3., 0.]).expand(1, 4, 3)
        d = torch.tensor([3., -1., 0.]).expand_as(x)
        self.assertEqual(action(x, d, .7).item(), 0.)
        # Real non-axis derivative vs independent FP64 radial formula,
        # including eighth-unit vectors and a non-contiguous input.
        x = torch.tensor([[[.3, .4, .2], [1., 3., 0.],
                           [2.**125, 2.**124, 2.**-40], [0.,0.,0.]]])
        d = torch.tensor([[[1., -2., .5], [.25, .5, 2.],
                           [0., 0., 2.**100], [3.,1.,-2.]]])
        w = torch.tensor([[False, False, True, False]])
        physical = x.double() * torch.where(w[..., None], 8., 1.)
        want = ((physical * d.double()).sum(-1) /
                physical.norm(dim=-1).clamp_min(.7)).mean(-1).float()
        torch.testing.assert_close(action(x.transpose(-1,-2).contiguous().transpose(-1,-2),
                                          d, .7, wide=w), want, rtol=4e-6, atol=0.)

        # Per-pair overflow and subnormal slope can both have a finite
        # weighted stage action; do not use the rounded per-pair result.
        x = torch.full((1,4,3), .5)
        d = torch.full_like(x, torch.finfo(torch.float32).max)
        self.assertTrue(torch.isposinf(action(x,d,.125)).all())
        expected = ((x.double()*d.double()).sum(-1)/x.double().norm(dim=-1)).mean()*.5
        torch.testing.assert_close(action(x,d,.125,.5), expected.float(),
                                   rtol=4e-6, atol=0.)
        x.zero_(); d.zero_()
        x[..., 0], d[..., 0] = 2.**-100, 2.**-30
        self.assertEqual(action(x,d,2.**100).item(),0.)
        self.assertEqual(action(x,d,2.**100,2.**127).item(),2.**-103)
        u = 2.**-149
        x.zero_(); d.zero_()
        x[...,0] = 1.
        d[0,0,0] = u
        self.assertEqual(action(x,d,2.,4.).view(torch.int32).item(),0)
        self.assertEqual(action(x,d,2.,8.).view(torch.int32).item(),1)
        d[0,0,0] = -u
        self.assertEqual(action(x,d,2.,8.).view(torch.int32).item(),-2147483647)
        d[0,0,0] = float("inf")
        self.assertTrue(torch.isposinf(action(x,d,2.)).all())


    def test_sample_joint_direction_exact_signed_reduction(self):
        """EC-225: independent rational reference and a single FP32 bit rounding."""
        from fractions import Fraction
        from rgformer import losses

        def f32(v):
            return Fraction.from_float(float(np.float32(v)))

        def bits(value):
            sign = 0x80000000 if value < 0 else 0
            value = abs(value)
            if not value:
                return 0
            n, d = value.numerator, value.denominator
            e = n.bit_length() - d.bit_length()
            if value < Fraction(2)**e:
                e -= 1
            cut = max(e-23, -149)
            scaled = value / Fraction(2)**cut
            q,r = divmod(scaled.numerator, scaled.denominator)
            q += int(2*r > scaled.denominator or (2*r == scaled.denominator and q & 1))
            if cut == -149 and q < 1 << 23:
                return sign | q
            if q == 1 << 24:
                q >>= 1
                e += 1
            e = max(e, -126)
            if e > 127:
                return sign | 0x7f800000
            return sign | ((e+127) << 23) | (q & ((1 << 23)-1))

        u = 2.**-149
        largest = torch.finfo(torch.float32).max
        # (corner x, dc, thickness distance, dh, signed ADD logit, dlogit, wide)
        # Signed terminal logit and direction are separate.
        cases = [
            ([(1.,largest,1.,0.,0.,-largest,False),
              (1.,1.,1.,0.,0.,0.,False)], (0.,0.), .5,1.,0.,4.,16.,True,False),
            ([(1.,-largest,1.,0.,0.,largest,False),
              (1.,-1.,1.,0.,0.,0.,False)], (0.,0.), .5,1.,0.,4.,16.,True,False),
            ([(1.,0.,1.,largest,0.,-largest,False),
              (1.,0.,1.,1.,0.,0.,False)], (0.,0.), .5,1.,1.,4.,16.,False,True),
            ([(.25,u,.25,u,0.,u,False)], (0.,0.), .5,1.,1.,1.,2.,True,True),
            ([(.25,-u,.25,-u,0.,-u,False)], (0.,0.), .5,1.,1.,1.,2.,True,True),
            ([(.25,u,.25,0.,0.,u,False)], (0.,0.), .5,1.,1.,1.,2.,True,False),
            ([(.25,0.,.25,u,0.,u,False)], (0.,0.), .5,1.,1.,1.,2.,False,True),
            ([(1.,largest,1.,largest,21.,largest,False)], (0.,0.),
             .5,1.,1.,1.,1.,True,True),
            ([(1.,largest,1.,0.,21.,-largest,False)], (21.,-largest),
             .5,1.,0.,1.,1.,True,False),
            ([(.125,3.,.25,-7.,0.,-.6,False),(-1.,.5,2.,.3,21.,1.1,False)],
             (0.,-.45), .7,.3,.7,1.7,.23,True,True),
            ([(2.**126,2.**100,1.,0.,0.,-2.**100,True),(1.,1.,1.,0.,0.,0.,False)],
             (0.,0.), .3,1.,0.,1.,4.,True,False),
            ([(u,2.**127,u,2.**100,0.,2.**120,False)], (0.,-2.**120),
             2.**127,u,u,2.**-100,2.**100,True,True),
            ([(1.,u,1.,-u,0.,u,False)], (21.,-u),
             u,2.**127,2.**127,2.**127,u,True,True),
            ([(1.,2.**100,1.,0.,0.,0.,False),(1.,1.,1.,0.,0.,0.,False)]
             + [(1.,0.,1.,0.,0.,0.,False)]*4094 + [(1.,0.,1.,0.,0.,-2.**100,False)],
             (0.,0.), .5,1.,1.,1.,4.,True,True),
        ]
        def slope(x):
            return Fraction(1) if x > 20. else Fraction(1,2)

        for rows, terminal, beta,h0,tw,lp,le,corner_on,h_on in cases:
            with self.subTest(n=len(rows),beta=beta,h0=h0,tw=tw,lp=lp,le=le,
                              corner=corner_on,thickness=h_on):
                x = torch.zeros(len(rows),4,3)
                d = torch.zeros_like(x)
                x[...,0] = torch.tensor([r[0] for r in rows])[:,None]
                d[...,0] = torch.tensor([r[1] for r in rows])[:,None]
                h = torch.tensor([r[2] for r in rows])
                dh = torch.tensor([r[3] for r in rows]) if h_on else None
                wide = torch.tensor([r[6] for r in rows])[:,None].expand(-1,4)
                selected = losses._SelectedCornerDirection(x,d,beta,wide) if corner_on else None
                logits = torch.tensor([r[4] for r in rows]+[-terminal[0]])
                dl = torch.tensor([r[5] for r in rows]+[-terminal[1]])
                b,hh,w,p,e = map(f32,(beta,h0,tw,lp,le))
                csum = hsum = esum = Fraction(0)
                for r in rows:
                    radius,dx,dist,dt,logit,ds = map(f32,r[:6])
                    radius *= 8 if r[6] else 1
                    if corner_on:
                        csum += dx*radius/max(abs(radius),b)
                    if h_on:
                        hsum += dt*min(dist/(hh*b),1)*w/hh
                    esum += slope(logit)*ds
                eos = e*(esum/len(rows)+slope(terminal[0])*f32(terminal[1]))/2
                want = bits(p*(csum+hsum)/len(rows)+eos)
                got = losses._sample_joint_direction(selected,h,dh,logits,dl,lp,le,beta,h0,tw)
                self.assertIsNotNone(got)
                self.assertEqual(int(got.view(torch.int32)) & 0xffffffff,want)

        # Normal mixed AD uses the original live analytic action, not the
        # integer recovery. Include nonconstant EOS slopes and both geometry terms.
        x = torch.full((2,4,3),.1,requires_grad=True)
        d = torch.full_like(x,.3,requires_grad=True)
        h = torch.tensor([.2,.3],requires_grad=True)
        dh = torch.tensor([.4,-.5],requires_grad=True)
        logits = torch.tensor([.2,-.7,1.4],requires_grad=True)
        dl = torch.tensor([.9,.1,-.2],requires_grad=True)
        beta,h0,tw,lp,le = 1.,.75,.375,1.25,.625
        selected = losses._SelectedCornerDirection(x,d,beta)
        action = losses._sample_joint_direction(selected,h,dh,logits,dl,lp,le,beta,h0,tw)
        ref = lp*((x*d).sum((-2,-1)).mean()/(4*beta)
                  +(h*dh).mean()*tw/(h0*h0*beta)) + le*.5*(
                  (logits[:-1].sigmoid()*dl[:-1]).mean() - (-logits[-1]).sigmoid()*dl[-1])
        values = (x,d,h,dh,logits,dl)
        torch.testing.assert_close(action,ref,rtol=2e-6,atol=1e-8)
        for got,want in zip(torch.autograd.grad(action,values),
                            torch.autograd.grad(ref,values)):
            torch.testing.assert_close(got,want,rtol=2e-6,atol=1e-8)

    def test_matched_sample_joint_direction_preserves_primal_and_reverse(self):
        """EC-225: real reversed Hungarian/D4, dual and no_grad paths."""
        from torch.autograd import forward_ad as ad
        from rgformer import losses
        u = 2.**-149
        largest = torch.finfo(torch.float32).max
        for n,beta,lp,le,tw,dc,dh,dl,want in (
                (2,.125,4.,16.,0.,[largest,1.],None,[-largest,0.,0.],2.),
                (2,.125,4.,16.,1.,None,[largest,1.],[-largest,0.,0.],2.),
                (2,.125,4.,16.,1.,[largest,1.],[0.,1.],[-largest,0.,0.],4.),
                (1,.5,1.,2.,0.,[u],None,[u,0.],u),
                (1,.5,1.,2.,1.,None,[-u],[-u,0.],-u),
                (1,.5,1.,2.,1.,[u],[u],[u,0.],2*u),
                (1,.5,1.,2.,1.,[1.],[1.],[float("inf"),0.],float("inf"))):
            p0 = axis_plates([10.*i+.25 for i in range(n)],thickness=1.25)
            q = list(d4_representations(axis_plates(
                [10.*i for i in reversed(range(n))],thickness=1.)))[5]
            p = Plate(p0.center.clone().requires_grad_(),p0.rotation,p0.extent,
                      p0.thickness.clone().requires_grad_())
            z = torch.zeros(n+1,requires_grad=True)
            params = (beta,1.,tw)
            def match(plate):
                return losses._match_plate_set(plate,q,*params,pair_chunk=1,
                    collect_stage_units=True,corner_stage_weight=lp,collect_total_units=True)
            base,units = match(p)
            ordinary,pm,em = losses._reduce_sample_objective(
                base.terms,units,z,lp,le,params,collect_total_units=True)
            for grad in (True,False):
                for total_units in (True,False):
                    with self.subTest(n=n,beta=beta,tw=tw,grad=grad,units=total_units), \
                            torch.set_grad_enabled(grad), torch.autocast("cpu",dtype=torch.bfloat16), ad.dual_level():
                        c = p.center
                        h = p.thickness
                        if dc is not None:
                            dirs = torch.zeros_like(c)
                            dirs[:,0] = torch.tensor(dc)
                            c = ad.make_dual(c,dirs)
                        if dh is not None:
                            h = ad.make_dual(h,torch.tensor(dh)[:,None])
                        m,units = match(Plate(c,p.rotation,p.extent,h))
                        self.assertEqual(m.col_indices.tolist(),list(reversed(range(n))))
                        zdual = ad.make_dual(z,torch.tensor(dl))
                        actual,pmetric,emetric = losses._reduce_sample_objective(
                            m.terms,units,zdual,lp,le,params,collect_total_units=total_units)
                        primal,tangent = ad.unpack_dual(actual)
                        torch.testing.assert_close(primal,ordinary,rtol=0.,atol=0.)
                        self.assertEqual(tangent.view(torch.int32).item(),
                                         torch.tensor(want).view(torch.int32).item())
                        for metric,ref in ((pmetric,pm),(emetric,em)):
                            self.assertIsNone(ad.unpack_dual(metric).tangent)
                            torch.testing.assert_close(metric,ref,rtol=0.,atol=0.)
                        if grad:
                            vals = (p.center,p.thickness,z)
                            for g,w in zip(torch.autograd.grad(primal,vals,retain_graph=True,allow_unused=True),
                                           torch.autograd.grad(ordinary,vals,retain_graph=True,allow_unused=True)):
                                if w is None:
                                    self.assertIsNone(g)
                                else:
                                    torch.testing.assert_close(g,w,rtol=0.,atol=0.)

    def test_joint_plate_pair_direction_exact_signed_reduction(self):
        """EC-226: independent per-pair banks, never cancellation across rows."""
        from fractions import Fraction
        from rgformer import losses

        def f32(v):
            return Fraction(float(torch.tensor(v, dtype=torch.float32)))

        def bits(value):
            sign = 0x80000000 if value < 0 else 0
            value = abs(value)
            if not value:
                return 0
            n, d = value.numerator, value.denominator
            e = n.bit_length() - d.bit_length()
            if value < Fraction(2)**e:
                e -= 1
            cut = max(e-23, -149)
            qf = value / Fraction(2)**cut
            q, r = divmod(qf.numerator, qf.denominator)
            q += int(2*r > qf.denominator or (2*r == qf.denominator and q & 1))
            if cut == -149 and q < 1 << 23:
                return sign | q
            if q == 1 << 24:
                q >>= 1
                e += 1
            e = max(e, -126)
            if e > 127:
                return sign | 0x7f800000
            return sign | ((e+127) << 23) | (q & ((1 << 23)-1))

        u = 2.**-149
        largest = torch.finfo(torch.float32).max
        cases = [
            ([(1.,u,1.,u,False),(1.,-u,1.,-u,False),
              (1.,u,1.,0.,False),(1.,-u,1.,0.,False),
              (1.,u,1.,2*u,False),(1.,-u,1.,-2*u,False),
              (1.,u,1.,-u,False)], 2.,1.,1.),
            ([(1.,largest,1.,-largest,False),(1.,-largest,1.,largest,False),
              (1.,largest,1.,largest,False),(1.,-largest,1.,-largest,False),
              (1.,1.,1.,-.5,False),(1.,-1.,1.,.5,False)], .5,1.,2.),
            ([(.125,3.,.25,-7.,False),(-1.,.5,2.,.3,False),
              (2.**126,2.**100,1.,-2.**100,True)], .7,.3,.7),
            ([(u,2.**127,u,2.**100,False)], 2.**127,u,u),
            ([(1.,u,1.,-u,False)], u,2.**127,2.**127),
            ([(1.,2.**100,1.,-2.**100,False),(1.,1.,1.,0.,False)]
             + [(1.,0.,1.,0.,False)]*340 + [(1.,0.,1.,-2.**100,False)], .5,1.,1.),
        ]
        for rows,beta,h0,tw in cases:
            with self.subTest(n=len(rows), beta=beta, h0=h0, tw=tw):
                # Strided [N,4,3] view; independent pairs, including a
                # final partial block after the 4092-coordinate budget.
                x = torch.zeros(len(rows),3,4).transpose(-1,-2)
                d = torch.zeros_like(x)
                x[...,0] = torch.tensor([r[0] for r in rows])[:,None]
                d[...,0] = torch.tensor([r[1] for r in rows])[:,None]
                h = torch.tensor([r[2] for r in rows])
                dh = torch.tensor([r[3] for r in rows])
                wide = torch.tensor([r[4] for r in rows])[:,None].expand(-1,4)
                selected = losses._SelectedCornerDirection(x,d,beta,wide)
                b,hh,w = map(f32,(beta,h0,tw))
                expected = []
                for r in rows:
                    radius,dx,dist,dt = map(f32,r[:4])
                    radius *= 8 if r[4] else 1
                    expected.append(bits(dx*radius/max(abs(radius),b)
                                         +dt*min(dist/(hh*b),1)*w/hh))
                actual = losses._recover_joint_plate_pair_direction(
                    selected,h,dh,torch.zeros_like(h),beta,h0,tw)
                self.assertEqual([int(v)&0xffffffff for v in actual.view(torch.int32)],
                                 expected)

        # Nonfinite row cannot poison a finite neighbor or become finite
        # because its integer factors were sanitized.
        x = torch.zeros(3,4,3)
        d = torch.zeros_like(x)
        x[...,0] = 1.
        d[...,0] = torch.tensor([u,float("inf"),-u])[:,None]
        h = torch.ones(3)
        dh = torch.tensor([u,1.,-u])
        selected = losses._SelectedCornerDirection(x,d,2.)
        fallback = torch.tensor([0.,float("nan"),0.])
        actual = losses._recover_joint_plate_pair_direction(
            selected,h,dh,fallback,2.,1.,1.)
        self.assertEqual(actual[0].view(torch.int32).item(),1)
        self.assertTrue(torch.isnan(actual[1]))
        self.assertEqual(actual[2].view(torch.int32).item(),-2147483647)

    def test_public_matched_plate_total_joint_forward_ad(self):
        """EC-226: public paired cost, true D4/Hungarian, original VJP."""
        from torch.autograd import forward_ad as ad
        from rgformer import losses
        u = 2.**-149
        largest = torch.finfo(torch.float32).max
        cases = [
            (.5,1.,[u,-u],[u,-u],[u,-u]),
            (.125,2.,[largest,-largest],[-largest,largest],[-largest,largest]),
            (.125,2.,[largest,-largest],[largest,-largest],[float("inf"),-float("inf")]),
            (.125,1.,[largest,-largest],[-largest,largest],[0.,0.]),
            (.5,0.,[u,-u],[u,-u],[0.,0.]),
        ]
        for beta,tw,dc,dh,want in cases:
            p0 = axis_plates([.25,10.25],thickness=1.25)
            q0 = axis_plates([10.,0.],thickness=1.)
            q = list(d4_representations(q0))[5]
            p = Plate(p0.center.clone().requires_grad_(),p0.rotation,p0.extent,
                      p0.thickness.clone().requires_grad_())
            directions = torch.zeros_like(p.center)
            directions[:,0] = torch.tensor(dc)
            dh = torch.tensor(dh)[:,None]
            base = losses.match_plate_set(p,q,beta,1.,tw,pair_chunk=1)
            original = base.terms.total
            qp = losses.take_plates(q,base.col_indices)
            for grad in (True,False):
                with self.subTest(beta=beta,tw=tw,dc=dc,grad=grad), \
                        torch.set_grad_enabled(grad), torch.autocast("cpu",dtype=torch.bfloat16), ad.dual_level():
                    a = Plate(ad.make_dual(p.center,directions),p.rotation,p.extent,
                              ad.make_dual(p.thickness,dh))
                    match = losses.match_plate_set(a,q,beta,1.,tw,pair_chunk=1)
                    self.assertEqual(match.col_indices.tolist(),[1,0])
                    direct = losses.matched_plate_cost(a,qp,beta,1.,tw)
                    terms = match.terms
                    self.assertEqual(len(terms),3)
                    primal,tangent = ad.unpack_dual(terms.total)
                    torch.testing.assert_close(primal,original,rtol=0.,atol=0.)
                    # A disabled thickness term may preserve its signed
                    # zero; only its numerical zero is significant here.
                    expected = torch.tensor(want)
                    if tw == 0.:
                        torch.testing.assert_close(tangent,expected,rtol=0.,atol=0.)
                    else:
                        self.assertTrue(torch.equal(tangent.view(torch.int32),
                                                    expected.view(torch.int32)))
                    torch.testing.assert_close(ad.unpack_dual(direct).tangent,tangent,
                                               rtol=0.,atol=0.,equal_nan=True)
                    self.assertIsNone(ad.unpack_dual(
                        losses.plate_cost_matrix(a,q,beta,1.,tw,pair_chunk=1)).tangent)
                    # Tuple replacement must not preserve stale private
                    # joint metadata, even if some fields are still dual.
                    replaced = terms._replace(weighted_thickness=terms.weighted_thickness.detach())
                    self.assertFalse(hasattr(replaced,"_joint_pair_parameters"))
                    frozen = terms._detach_weighted_thickness()
                    for changed in (replaced,frozen):
                        torch.testing.assert_close(ad.unpack_dual(changed.total).tangent,
                            ad.unpack_dual(terms.corner).tangent,rtol=0.,atol=0.,equal_nan=True)
                    if grad:
                        inputs = (p.center,p.thickness)
                        for got,ref in zip(torch.autograd.grad(primal.sum(),inputs,retain_graph=True),
                                           torch.autograd.grad(original.sum(),inputs,retain_graph=True)):
                            torch.testing.assert_close(got,ref,rtol=0.,atol=0.)
                self.assertIsNone(ad.unpack_dual(terms.total).tangent)

        # Both the original tiny primal recovery and the new joint JVP
        # must survive on the same result; neither is the other's graph.
        beta, h0, tw = .02, .01, u
        p0 = axis_plates([0.])
        q = axis_plates([0.])
        center = p0.center.clone()
        center[0,2] = (2*beta*.35*u)**.5
        thickness = p0.thickness.clone()
        ratio = .35+beta/2
        thickness[0,0] += h0*ratio
        p = Plate(center.requires_grad_(),p0.rotation,p0.extent,
                  thickness.requires_grad_())
        dc = torch.tensor([[0.,0.,2.**70]])
        dh = torch.tensor([[2.**70]])
        base = losses.matched_plate_terms(p,q,beta,h0,tw)
        with ad.dual_level():
            a = Plate(ad.make_dual(p.center,dc),p.rotation,p.extent,
                      ad.make_dual(p.thickness,dh))
            terms = losses.matched_plate_terms(a,q,beta,h0,tw)
            self.assertTrue(hasattr(terms,"_recovered_total"))
            self.assertEqual(terms.corner.detach().item(),0.)
            self.assertEqual(terms.weighted_thickness.detach().item(),0.)
            primal, direction = ad.unpack_dual(terms.total)
            self.assertEqual(primal.view(torch.int32).item(),1)
            torch.testing.assert_close(primal,base.total,rtol=0.,atol=0.)
            # Independent physical formula using actual stored FP32 data.
            ref = ((center.double()[:,2] * dc.double()[:,2] / float(torch.tensor(beta)))
                   + float(torch.tensor(tw))/float(torch.tensor(h0))*dh.double()[:,0]).float()
            torch.testing.assert_close(direction,ref,rtol=2e-6,atol=0.)
            for got,want in zip(torch.autograd.grad(primal.sum(),(center,thickness)),
                                torch.autograd.grad(base.total.sum(),(center,thickness))):
                torch.testing.assert_close(got,want,rtol=0.,atol=0.)

        # Normal mixed derivative of the public total follows the original
        # live component graph, including the physical thickness input.
        p0 = axis_plates([.25],thickness=1.25)
        q = axis_plates([0.],thickness=1.)
        p = Plate(p0.center.clone().requires_grad_(),p0.rotation,p0.extent,
                  p0.thickness.clone().requires_grad_())
        dc = torch.tensor([[.2,0.,0.]],requires_grad=True)
        dh = torch.tensor([[.3]],requires_grad=True)
        with ad.dual_level():
            a = Plate(ad.make_dual(p.center,dc),p.rotation,p.extent,
                      ad.make_dual(p.thickness,dh))
            terms = losses.matched_plate_terms(a,q,1.,1.,.5)
            actual = ad.unpack_dual(terms.total).tangent
            ref = (p.center[:,0]*dc[:,0]+.5*(p.thickness[:,0]-1.)*dh[:,0])
            torch.testing.assert_close(actual,ref,rtol=2e-6,atol=0.)
            inputs = (p.center,p.thickness,dc,dh)
            for got,want in zip(torch.autograd.grad(actual.sum(),inputs),
                                torch.autograd.grad(ref.sum(),inputs)):
                torch.testing.assert_close(got,want,rtol=2e-6,atol=0.)

    def test_joint_plate_stage_direction_exact_signed_reduction(self):
        """EC-224: one rounding across both signed rational numerators."""
        from fractions import Fraction
        from rgformer import losses

        def f32(v):
            return Fraction(float(torch.tensor(v, dtype=torch.float32)))

        def bits(value):
            # Independent integer nearest-even encoder (no double rounding).
            sign = 0x80000000 if value < 0 else 0
            value = abs(value)
            if not value:
                return 0
            n, d = value.numerator, value.denominator
            e = n.bit_length() - d.bit_length()
            if value < Fraction(2) ** e:
                e -= 1
            cut = max(e - 23, -149)
            scaled = value / Fraction(2) ** cut
            q, r = divmod(scaled.numerator, scaled.denominator)
            q += int(2*r > scaled.denominator or (2*r == scaled.denominator and q & 1))
            if cut == -149 and q < 1 << 23:
                return sign | q
            if q == 1 << 24:
                q >>= 1
                e += 1
            e = max(e, -126)
            if e > 127:
                return sign | 0x7f800000
            return sign | ((e + 127) << 23) | (q & ((1 << 23)-1))

        u = 2.**-149
        largest = torch.finfo(torch.float32).max
        # Each row is a one-axis physical radius, repeated at four
        # corners. Optional eighth units exercise the selected wide path.
        # (radius, direction, distance, thickness direction, wide)
        cases = [
            ([(1.,largest,1.,-largest,False),(1.,1.,1.,0.,False)], .5,1.,1.,4.),
            ([(1.,-largest,1.,largest,False),(1.,-1.,1.,0.,False)], .5,1.,1.,4.),
            ([(1.,2.**100,1.,-2.**100,False),(1.,1.,1.,0.,False)], .5,1.,1.,1.),
            ([(1.,u,1.,u,False)], 2.,1.,1.,1.),
            ([(1.,-u,1.,-u,False)], 2.,1.,1.,1.),
            ([(1.,u,1.,0.,False)], 2.,1.,1.,1.),
            ([(1.,u,1.,2*u,False)], 2.,1.,1.,1.),
            ([(1.,-u,1.,-2*u,False)], 2.,1.,1.,1.),
            ([(1.,largest,1.,largest,False)], .5,1.,1.,1.),
            ([(1.,largest,1.,-largest,False)], .5,1.,1.,4.),
            ([(.125,3.,.25,-7.,False),(-1.,.5,2.,.3,False)], .7,.3,.7,1.7),
            ([(2.**126,2.**100,1.,-2.**100,True),(1.,1.,1.,0.,False)], .3,1.,1.,1.),
            ([(u,2.**127,u,2.**100,False)], 2.**127,u,u,2.**-100),
            ([(1.,u,1.,-u,False)], u,2.**127,2.**127,2.**127),
            ([(1.,2.**100,1.,0.,False),(1.,1.,1.,0.,False)]
             + [(1.,0.,1.,0.,False)]*4094 + [(1.,0.,1.,-2.**100,False)], .5,1.,1.,1.),
        ]
        for rows, beta, h0, tw, stage in cases:
            with self.subTest(n=len(rows), beta=beta, h0=h0, tw=tw, stage=stage):
                x = torch.zeros(len(rows),4,3)
                d = torch.zeros_like(x)
                x[...,0] = torch.tensor([r[0] for r in rows])[:,None]
                d[...,0] = torch.tensor([r[1] for r in rows])[:,None]
                h = torch.tensor([r[2] for r in rows])
                dh = torch.tensor([r[3] for r in rows])
                wide = torch.tensor([r[4] for r in rows])[:,None].expand(-1,4)
                selected = losses._SelectedCornerDirection(x,d,beta,wide)
                b, hh, w, lam = map(f32, (beta,h0,tw,stage))
                corner = Fraction(0)
                thickness = Fraction(0)
                for r in rows:
                    radius, dx, dist, dt = map(f32,r[:4])
                    radius *= 8 if r[4] else 1
                    corner += dx * radius / max(abs(radius), b)
                    thickness += dt * min(dist/(hh*b), 1) * w/hh
                want = bits(lam*(corner+thickness)/len(rows))
                got = losses._joint_plate_stage_direction(selected,h,dh,stage,beta,h0,tw)
                self.assertEqual(int(got.view(torch.int32)) & 0xffffffff,want)

        # Mixed AD at normal scale: differentiating the recovered action
        # follows the original live analytic graph, not integer storage.
        x = torch.tensor([.1,.2]).reshape(2,1,1).expand(2,4,3).clone().requires_grad_()
        d = torch.full_like(x,.3,requires_grad=True)
        h = torch.tensor([.2,.3],requires_grad=True)
        dh = torch.tensor([.4,-.5],requires_grad=True)
        beta,h0,tw,stage = 1.,.75,.375,1.25
        selected = losses._SelectedCornerDirection(x,d,beta)
        action = losses._joint_plate_stage_direction(selected,h,dh,stage,beta,h0,tw)
        values = (x,d,h,dh)
        ref = stage*((x*d).sum((-2,-1)).mean()/(4*beta)
                     +(h*dh).mean()*tw/(h0*h0*beta))
        torch.testing.assert_close(action,ref,rtol=2e-6,atol=0.)
        for got,want in zip(torch.autograd.grad(action,values),
                            torch.autograd.grad(ref,values)):
            torch.testing.assert_close(got,want,rtol=2e-6,atol=0.)

        # Genuine nonfinite directions preserve the previous branch
        # propagation, not a finite answer from masked integer operands.
        h = torch.ones(2)
        nonfinite = torch.tensor([float("inf"),0.])
        with torch.no_grad():
            actual = losses._joint_plate_stage_direction(
                selected,h,nonfinite,stage,beta,h0,tw)
            previous = (losses._corner_direction_action(selected,stage_weight=stage)
                        + losses._thickness_stage_direction(h,nonfinite,stage,beta,h0,tw))
            torch.testing.assert_close(actual,previous,rtol=0.,atol=0.,equal_nan=True)

    def test_matched_joint_plate_direction_recovers_cross_term_range(self):
        """EC-224: actual selected D4 and Hungarian stage, not synthetic terms."""
        from torch.autograd import forward_ad as ad
        from rgformer import losses
        u = 2.**-149
        largest = torch.finfo(torch.float32).max
        for n,beta,stage,dc,dh,want in (
                (2,.125,4.,[largest,1.],[-largest,0.],2.),
                (2,.125,4.,[-largest,-1.],[largest,0.],-2.),
                (1,.5,1.,[u],[u],u),
                (1,.5,1.,[-u],[-u],-u),
                (2,.125,4.,[largest,0.],[-largest,0.],0.)):
            p0 = axis_plates([10.*i+.25 for i in range(n)],thickness=1.25)
            q0 = axis_plates([10.*i for i in reversed(range(n))],thickness=1.)
            q = list(d4_representations(q0))[5]
            p = Plate(p0.center.clone().requires_grad_(),p0.rotation,
                      p0.extent,p0.thickness.clone().requires_grad_())
            directions = torch.zeros_like(p.center)
            directions[:,0] = torch.tensor(dc)
            dh = torch.tensor(dh)[:,None]
            base,units = losses._match_plate_set(p,q,beta,1.,1.,pair_chunk=1,
                collect_stage_units=True,corner_stage_weight=stage,collect_total_units=True)
            original = losses._reduce_matched_plate(base.terms,stage,units,
                thickness_parameters=(beta,1.,1.),collect_total_units=True)
            for grad in (True,False):
                with self.subTest(n=n, beta=beta, stage=stage, grad=grad), \
                        torch.set_grad_enabled(grad), torch.autocast("cpu",dtype=torch.bfloat16), ad.dual_level():
                    a = Plate(ad.make_dual(p.center,directions),p.rotation,p.extent,
                              ad.make_dual(p.thickness,dh))
                    match,units = losses._match_plate_set(a,q,beta,1.,1.,pair_chunk=1,
                        collect_stage_units=True,corner_stage_weight=stage,collect_total_units=True)
                    self.assertEqual(match.col_indices.tolist(),list(reversed(range(n))))
                    result = losses._reduce_matched_plate(match.terms,stage,units,
                        thickness_parameters=(beta,1.,1.),collect_total_units=True)
                    primal,tangent = ad.unpack_dual(result.value)
                    torch.testing.assert_close(primal,original.value,rtol=0.,atol=0.)
                    self.assertEqual(tangent.view(torch.int32).item(),
                                     torch.tensor(want).view(torch.int32).item())
                    self.assertIsNone(ad.unpack_dual(result.metric).tangent)
                    if result.tiny_units is not None:
                        self.assertIsNone(ad.unpack_dual(result.tiny_units).tangent)
                    if grad:
                        vals = (p.center,p.thickness)
                        for g,w in zip(torch.autograd.grad(primal,vals,retain_graph=True),
                                       torch.autograd.grad(original.value,vals,retain_graph=True)):
                            torch.testing.assert_close(g,w,rtol=0.,atol=0.)

    def test_matched_corner_forward_ad_preserves_assignment_and_reverse(self):
        """EC-223: real D4/Hungarian, ordinary and tiny stage, both AD modes."""
        from torch.autograd import forward_ad as ad
        from rgformer import losses

        p0 = axis_plates([0., 2., 4.], thickness=1.)
        q0 = take_plates(p0,torch.tensor([2,0,1]))
        # A different right-handed D4 representation forces a nontrivial
        # permutation. Make the relative geometry genuinely different.
        q0 = list(d4_representations(q0))[5]
        p = Plate((p0.center + torch.tensor([[.1,.03,.02],
                   [-.05,.02,.1],[.08,-.04,.2]])).requires_grad_(),
                  p0.rotation.clone().requires_grad_(),
                  (p0.extent * 1.1).requires_grad_(),
                  (p0.thickness + .125).requires_grad_())
        q = Plate(q0.center.clone().requires_grad_(),q0.rotation.clone().requires_grad_(),
                  q0.extent.clone().requires_grad_(),q0.thickness.clone().requires_grad_())
        pd = (torch.tensor([[.5,-.25,.125],[.1,.4,-.2],[.3,.1,.4]]),
              torch.full_like(p.rotation,.025),torch.full_like(p.extent,.15),
              torch.tensor([[.2],[-.1],[.3]]))
        qd = (torch.full_like(q.center,-.1),torch.full_like(q.rotation,-.015),
              torch.full_like(q.extent,-.04),torch.full_like(q.thickness,.05))
        pv, qv = tuple(p.as_dict().values()), tuple(q.as_dict().values())
        all_values = pv + qv
        p64 = Plate(*(v.detach().double().requires_grad_() for v in pv))
        q64 = Plate(*(v.detach().double().requires_grad_() for v in qv))
        v64 = tuple(p64.as_dict().values()) + tuple(q64.as_dict().values())
        beta,h0,tw = .5,1.,.031
        matrix64 = brute_matrix(p64,q64,beta,h0,float(torch.tensor(tw)))
        row,col = linear_sum_assignment(matrix64.detach().numpy())
        self.assertEqual(col.tolist(),[1,2,0])
        ref = matrix64[row,col].mean()
        ref_grads = torch.autograd.grad(ref,v64)
        direction64 = sum((g*t.double()).sum() for g,t in zip(ref_grads,pd+qd))
        for stage in (1.7,5*2.**-149):
            baseline, units = losses._match_plate_set(p,q,beta,h0,tw,
                pair_chunk=1,collect_stage_units=True,corner_stage_weight=stage,
                collect_total_units=True)
            original = losses._reduce_matched_plate(baseline.terms,stage,units,
                thickness_parameters=(beta,h0,tw),collect_total_units=True)
            expected = (direction64*float(torch.tensor(stage))).float()
            for grad in (True,False):
                with self.subTest(stage=stage,grad=grad), torch.set_grad_enabled(grad), \
                        torch.autocast("cpu",dtype=torch.bfloat16), ad.dual_level():
                    a = Plate(*(ad.make_dual(v,d) for v,d in zip(pv,pd)))
                    b = Plate(*(ad.make_dual(v,d) for v,d in zip(qv,qd)))
                    matrix = plate_cost_matrix(a,b,beta,h0,tw,pair_chunk=1)
                    self.assertIsNone(ad.unpack_dual(matrix).tangent)
                    torch.testing.assert_close(matrix,plate_cost_matrix(p,q,beta,h0,tw),
                                               rtol=0.,atol=0.)
                    public = match_plate_set(a,b,beta,h0,tw,pair_chunk=1)
                    self.assertEqual(public.col_indices.tolist(),[1,2,0])
                    torch.testing.assert_close(ad.unpack_dual(public.terms.total).primal,
                                               baseline.terms.total,rtol=0.,atol=0.)
                    torch.testing.assert_close(ad.unpack_dual(public.terms.total).tangent.mean(),
                                               direction64.float(),rtol=5e-6,atol=0.)
                    match, units = losses._match_plate_set(a,b,beta,h0,tw,
                        pair_chunk=1,collect_stage_units=True,corner_stage_weight=stage,
                        collect_total_units=True)
                    result = losses._reduce_matched_plate(match.terms,stage,units,
                        thickness_parameters=(beta,h0,tw),collect_total_units=True)
                    value,tangent = ad.unpack_dual(result.value)
                    torch.testing.assert_close(value,original.value,rtol=0.,atol=0.)
                    # Non-axis normalized radial factors are FP32
                    # approximations; allow one quantum at tiny stage.
                    torch.testing.assert_close(tangent,expected,rtol=5e-6,
                                               atol=2.**-149 if stage<1. else 0.)
                    self.assertIsNone(ad.unpack_dual(result.metric).tangent)
                    if result.tiny_units is not None:
                        self.assertIsNone(ad.unpack_dual(result.tiny_units).tangent)
                    if grad:
                        got = torch.autograd.grad(value,all_values,retain_graph=True)
                        want = torch.autograd.grad(original.value,all_values,retain_graph=True)
                        for g,w in zip(got,want):
                            torch.testing.assert_close(g,w,rtol=0.,atol=0.)
        r = torch.eye(3)[None]
        h = torch.ones(1,1)
        # Mixed derivative of a unique quadratic selected corner objective.
        c = torch.tensor([[.1,.03,.2]],requires_grad=True)
        d = torch.tensor([[.5,-.25,.125]],requires_grad=True)
        e = torch.tensor([[.8,.35]])
        q = Plate(torch.zeros_like(c),r,e,h)
        with ad.dual_level():
            value = matched_plate_terms(Plate(ad.make_dual(c,d),r,e,h),q,.7,1.,0.).corner
            tangent = ad.unpack_dual(value).tangent
            gc,gd = torch.autograd.grad(tangent.sum(),(c,d))
            torch.testing.assert_close(gc,d/.7,rtol=3e-6,atol=0.)
            torch.testing.assert_close(gd,c/.7,rtol=3e-6,atol=0.)

    def test_weighted_thickness_stable_forward_ad(self):
        """EC-222: the whole weighted radial slope, not a recovery derivative."""
        from torch.autograd import forward_ad as ad

        u = 2.**-149
        cases = (
            ([0., .125, .25, .5, 1.], [2., -1., 3., -.5, 0.], .5, .5, .25),
            ([2.**-100, 2.**-100], [2.**100, -2.**100], u, 2.**100, 2.**127),
            ([2.**-100, 0.], [2.**-100, 2.**100], .125, 2.**-100, 2.**-100),
            ([2.**100, 2.**100], [2.**100, -2.**100], .125, 2.**100, 2.**100),
            ([1., 1., 0.], [u, -u, 2.**100], .5, 1., 1.),
            ([1., 0.], [2.**100, 2.**100], .125, 1., 2.**100),
        )
        for values, directions, beta, h0, weight in cases:
            # A noncontiguous vector with actual binary32 storage.
            x = torch.stack((torch.tensor(values), torch.zeros(len(values))), 1)[:, 0]
            x.requires_grad_()
            d = torch.stack((torch.tensor(directions), torch.zeros(len(values))), 1)[:, 0]
            self.assertFalse(x.is_contiguous())
            b, h, w = (float(x.new_tensor(v)) for v in (beta, h0, weight))
            expected = (d.double() * w / h * (x.detach().double() / h / b).clamp_max(1.)).float()
            primal = _weighted_thickness_rho(x, beta, h0, weight)
            for grad in (True, False):
                for amp in (False, True):
                    with self.subTest(beta=beta, h0=h0, weight=weight, grad=grad, amp=amp):
                        with torch.set_grad_enabled(grad), torch.autocast(
                                "cpu", dtype=torch.bfloat16, enabled=amp), ad.dual_level():
                            y = _weighted_thickness_rho(ad.make_dual(x, d), beta, h0, weight)
                            out, tangent = ad.unpack_dual(y)
                            torch.testing.assert_close(out, primal, rtol=0., atol=0.)
                            torch.testing.assert_close(tangent, expected, rtol=5e-6, atol=0.)
                            if grad:
                                g, = torch.autograd.grad(out, x, d, retain_graph=True)
                                torch.testing.assert_close(g.detach(), tangent.detach(),
                                                           rtol=0., atol=0., equal_nan=True)
        # Ordinary mixed derivative uses the original live analytic graph.
        x = torch.tensor([.1, .6], requires_grad=True)
        d = torch.tensor([2., -3.], requires_grad=True)
        with ad.dual_level():
            y = _weighted_thickness_rho(ad.make_dual(x, d), .5, 1., .25)
            direction = ad.unpack_dual(y).tangent
            dx, dd = torch.autograd.grad(direction.sum(), (x, d))
            torch.testing.assert_close(dx, torch.tensor([1., 0.]))
            torch.testing.assert_close(dd, torch.tensor([.05, .25]))
        with ad.dual_level():
            direction = ad.unpack_dual(_weighted_thickness_rho(
                ad.make_dual(torch.tensor([1.]), torch.tensor([float("inf")])),
                .5, 1., 1.)).tangent
            self.assertTrue(torch.isposinf(direction).all())

    def test_thickness_stage_exact_signed_forward_ad(self):
        """EC-222: actual stored rational factors, one final FP32 round."""
        from fractions import Fraction
        from rgformer import losses

        def f32(v):
            return Fraction(float(torch.tensor(v, dtype=torch.float32)))

        def rounded(value):
            # Independent integer nearest-even reference, including the
            # normal/subnormal boundary and real overflow. No FP64
            # intermediate can accidentally round the test midpoint.
            sign = 0x80000000 if value < 0 else 0
            value = abs(value)
            if not value:
                return 0
            n, d = value.numerator, value.denominator
            e = n.bit_length() - d.bit_length()
            if value < Fraction(2) ** e:
                e -= 1
            qexp = max(e - 23, -149)
            scaled = value / Fraction(2) ** qexp
            q, remainder = divmod(scaled.numerator, scaled.denominator)
            q += int(2 * remainder > scaled.denominator or
                     (2 * remainder == scaled.denominator and q & 1))
            if qexp == -149 and q < (1 << 23):
                return sign | q
            if q == 1 << 24:
                q >>= 1
                e += 1
            e = max(e, -126)
            if e > 127:
                return sign | 0x7f800000
            return sign | ((e + 127) << 23) | (q & ((1 << 23) - 1))

        u = 2.**-149
        # Intermediates can be Inf, zero or mutually cancelling even
        # though the joint action is representable. Include an exact
        # midpoint, a negative subnormal, and a real overflow.
        cases = [
            ([1., 1., 1.], [2.**100, 1., -2.**100], 1., .5, 1., 1.),
            ([1., 1., .5], [2.**100, -2.**100, 1.], 1., 1., 1., 1.),
            ([.5, 1.], [2.**100, -2.**99], 1., 1., 1., 1.),
            ([1., 1.], [2.**100, -2.**100], 1., 1., u, 2.**100),
            ([1., 1., 1.], [2.**100, -2.**100, 1.], u, 1., 1., 2.**100),
            ([2.**-100, 2.**-100], [1., 1.], 2.**100, 1., 1., 2.**-100),
            ([1., 1.], [u, 0.], 1., 1., 1., 1.),
            ([1., 1.], [-u, -2*u], 1., 1., 1., 1.),
            ([u], [u], u, 2.**127, 2.**127, u),
            ([1.], [1.], 2.**127, u, u, 2.**127),
            ([2.**-100], [2.**127], 2.**100, u, 2.**100, 2.**-100),
            ([1.], [1.], 1., .3, .7, .2),
            ([u, 2*u], [u, -2*u], 1., u, u, 1.),
            ([u, 2*u, 4*u], [1., -1., .5], 1., 2*u, 1.25, u),
        ]
        # The branch threshold is an exact product of two stored FP32
        # coefficients, not the rounded FP32 quotient x/h0.
        threshold = torch.tensor(.3) * torch.tensor(.7)
        below = torch.nextafter(threshold, torch.tensor(0.)).item()
        above = torch.nextafter(threshold, torch.tensor(torch.inf)).item()
        cases.append(([below, threshold.item(), above],
                      [2.**100, 1., -2.**100], 1., .3, .7, .2))
        n = 4097
        cases.append(([1.] * n, [2.**100, 1.] + [0.] * (n-3) + [-2.**100],
                      1., .5, 1., 1.))
        for values, directions, stage, beta, h0, weight in cases:
            with self.subTest(n=len(values), stage=stage, beta=beta, h0=h0, weight=weight):
                x = torch.tensor(values, dtype=torch.float32)
                t = torch.tensor(directions, dtype=torch.float32)
                b, h, w, lam = map(f32, (beta, h0, weight, stage))
                expected = sum(Fraction(float(a)) * min(Fraction(float(z))/(h*b), 1)
                               for z, a in zip(x.tolist(), t.tolist())) * lam*w/(len(values)*h)
                want = rounded(expected)
                actual = losses._thickness_stage_direction(x, t, stage, beta, h0, weight)
                actual_bits = int(actual.view(torch.int32)) & 0xffffffff
                self.assertEqual(actual_bits, want)
        # Genuine nonfinite directions use the ordinary analytic
        # propagation and disabled thickness does not evaluate a ratio.
        self.assertTrue(torch.isposinf(losses._thickness_stage_direction(
            torch.tensor([1.]), torch.tensor([float("inf")]), 1., 1., 1., 1.)))
        self.assertEqual(losses._thickness_stage_direction(
            torch.tensor([1.]), torch.tensor([2.**127]), 1., u, u, 0.).item(), 0.)
        # A normal mixed derivative survives the integer forward recovery.
        x = torch.tensor([.125, .75], requires_grad=True)
        t = torch.tensor([2., -3.], requires_grad=True)
        result = losses._thickness_stage_direction(x, t, 2., .5, 1., .25)
        dx, dt = torch.autograd.grad(result, (x, t))
        torch.testing.assert_close(dx, torch.tensor([1., 0.]))
        torch.testing.assert_close(dt, torch.tensor([.0625, .25]))

    def test_matched_thickness_forward_ad_preserves_assignment_and_reverse(self):
        """EC-222: real Hungarian + selected D4 + formal stage reduction."""
        from rgformer import losses
        from torch.autograd import forward_ad as ad

        u = 2.**-149
        base = axis_plates([0., 2., 4.], thickness=1.)
        base = Plate(base.center, base.rotation, base.extent,
                     torch.tensor([[1.], [2.], [3.]]))
        target = take_plates(base, torch.tensor([2, 0, 1]))
        target_h = target.thickness.clone().requires_grad_()
        ph = torch.tensor([[1.125], [1.75], [3.5]], requires_grad=True)
        pd = torch.tensor([[2.], [-3.], [.5]])
        td = torch.tensor([[.25], [-.5], [.125]])
        center = base.center.clone().requires_grad_()
        for stage, tw in ((1.7, .031), (5*u, 2.**100), (1., 0.)):
            beta, h0 = .5, .5
            p = Plate(center, base.rotation, base.extent, ph)
            q = Plate(target.center, target.rotation, target.extent, target_h)
            baseline, units = losses._match_plate_set(p, q, beta, h0, tw,
                pair_chunk=1, collect_stage_units=True, corner_stage_weight=stage,
                collect_total_units=True)
            original = losses._reduce_matched_plate(baseline.terms, stage, units,
                thickness_parameters=(beta,h0,tw), collect_total_units=True)
            self.assertEqual(baseline.col_indices.tolist(), [1,2,0])
            diff = (ph.detach() - target_h.detach()[baseline.col_indices])[:,0].double()
            direction = (pd - td[baseline.col_indices])[:,0].double()
            pair_expected = (direction * diff.sign() * float(torch.tensor(tw))/h0
                             * (diff.abs()/h0/beta).clamp_max(1.))
            expected = (pair_expected.mean() * float(torch.tensor(stage))).float()
            for grad in (True, False):
                with self.subTest(stage=stage, tw=tw, grad=grad), torch.set_grad_enabled(grad), \
                        torch.autocast("cpu", dtype=torch.bfloat16), ad.dual_level():
                    a = Plate(center, base.rotation, base.extent, ad.make_dual(ph,pd))
                    b = Plate(target.center, target.rotation, target.extent,
                              ad.make_dual(target_h,td))
                    matrix = plate_cost_matrix(a,b,beta,h0,tw,pair_chunk=1)
                    self.assertIsNone(ad.unpack_dual(matrix).tangent)
                    torch.testing.assert_close(matrix, plate_cost_matrix(p,q,beta,h0,tw),
                                               rtol=0., atol=0.)
                    match, units = losses._match_plate_set(a,b,beta,h0,tw,
                        pair_chunk=1, collect_stage_units=True, corner_stage_weight=stage,
                        collect_total_units=True)
                    self.assertEqual(match.col_indices.tolist(), [1,2,0])
                    # Public matched terms still have their own per-pair
                    # directional semantics, independent of stage weights.
                    public = match_plate_set(a,b,beta,h0,tw,pair_chunk=1)
                    torch.testing.assert_close(ad.unpack_dual(public.terms.total).tangent,
                                               pair_expected.float(), rtol=5e-6, atol=0.)
                    result = losses._reduce_matched_plate(match.terms, stage, units,
                        thickness_parameters=(beta,h0,tw), collect_total_units=True)
                    value, tangent = ad.unpack_dual(result.value)
                    torch.testing.assert_close(value, original.value, rtol=0., atol=0.)
                    torch.testing.assert_close(tangent, expected, rtol=0., atol=0.)
                    self.assertIsNone(ad.unpack_dual(result.metric).tangent)
                    self.assertIsNone(ad.unpack_dual(result.tiny_units).tangent)
                    if grad:
                        got = torch.autograd.grad(value, (center,ph,target_h), retain_graph=True)
                        want = torch.autograd.grad(original.value, (center,ph,target_h),
                                                   retain_graph=True)
                        for g,w in zip(got,want):
                            torch.testing.assert_close(g.detach(), w.detach(), rtol=0., atol=0.)

        # Joint tiny per-pair forward recovery must not erase the live
        # thickness direction in no_grad. Both original costs round away.
        base = axis_plates([0.], thickness=1.)
        center = base.center.clone()
        center[:,2] = (2*.5*.35*u)**.5
        ph = torch.tensor([[1.5]], requires_grad=True)
        p = Plate(center, base.rotation, base.extent, ph)
        q = base
        # corner ~0.35u, thickness 0.25u at beta=.5, h0=1, tw=u.
        for grad in (True,False):
            with torch.set_grad_enabled(grad), ad.dual_level():
                a = Plate(center, base.rotation, base.extent,
                          ad.make_dual(ph,torch.tensor([[4.]])))
                terms = matched_plate_terms(a,q,.5,1.,u)
                self.assertTrue(hasattr(terms,"_recovered_total"))
                self.assertEqual(ad.unpack_dual(terms.total).primal.item(),u)
                self.assertEqual(ad.unpack_dual(terms.total).tangent.item(),4*u)


    def test_weighted_thickness_range_protection_real_hungarian(self):
        # Identical rectangular midplanes; thickness alone must distinguish
        # the two reversed references. The actual stored FP32 inputs and
        # coefficients are used by an independent FP64 reference.
        from torch.utils.checkpoint import checkpoint

        cases = [
            (1., .125, 2.**-130, 2.**-120, 1.),  # normalized ratio overflow
            (2.**100, 2.**127, 2.**-28, 2.**-100, 1.),  # linear beta correction
            (2.**-100, 2.**-149, 2.**100, 2.**127, 1.),  # ratio underflow
            (2.**-90, 1., 1., 2.**100, 1.),  # unweighted quadratic underflow
            (2.**-100, .125, 2.**-100, 2.**-100, 2.**-100),  # VJP product underflow
            (2.**100, .125, 2.**100, 2.**100, 2.**100),  # VJP product overflow
            (.025, .25, .1, .031, .5),  # ordinary / near branch boundary
        ]
        for d, beta, h0, weight, upstream in cases:
            for amp in (False, True):
                with self.subTest(d=d, beta=beta, h0=h0, weight=weight, amp=amp):
                    base = axis_plates([0., 0.])
                    p_h = torch.tensor([[2*d], [8*d]], requires_grad=True)
                    q_h = torch.tensor([[9*d], [d]])
                    p = Plate(base.center, base.rotation, base.extent, p_h)
                    q = Plate(base.center, base.rotation, base.extent, q_h)
                    b, h, w = (torch.tensor(x).double() for x in (beta,h0,weight))
                    ref = p_h.detach().double().requires_grad_()
                    dh = (ref - q_h.double().T).abs()
                    ratio = dh / h
                    expected = w * torch.where(ratio < b, ratio.square() / (2*b),
                                               ratio - b/2)
                    g = torch.full((2,), upstream)
                    expected_grad, = torch.autograd.grad(
                        expected[range(2), [1,0]], ref, g.double())

                    def recompute(thickness):
                        pred = Plate(base.center, base.rotation, base.extent, thickness)
                        return matched_plate_terms(pred, take_plates(q, torch.tensor([1,0])),
                                                   beta,h0,weight).weighted_thickness

                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                        for chunk in (1, 8192):
                            matrix = plate_cost_matrix(p,q,beta,h0,weight,pair_chunk=chunk)
                            torch.testing.assert_close(matrix, expected.float(),
                                                       rtol=4e-6, atol=0.)
                            self.assertFalse(matrix.requires_grad)
                        match = match_plate_set(p,q,beta,h0,weight,pair_chunk=1)
                        replay = checkpoint(recompute, p_h, use_reentrant=False)
                    self.assertEqual(match.col_indices.tolist(), [1,0])
                    actual = match.terms.weighted_thickness
                    torch.testing.assert_close(actual, matrix[range(2), [1,0]],
                                               rtol=0., atol=0.)
                    torch.testing.assert_close(replay, actual, rtol=0., atol=0.)
                    torch.testing.assert_close(match.terms.thickness_mae_normalized,
                                               (p_h.detach() - q_h.flip(0)).abs()[:,0],
                                               rtol=0., atol=0.)
                    self.assertTrue((actual > 0).all())
                    grad, = torch.autograd.grad(actual, p_h, g)
                    replay_grad, = torch.autograd.grad(replay, p_h, g)
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertTrue((grad != 0).all())
                    torch.testing.assert_close(grad, expected_grad.float(), rtol=4e-6, atol=0.)
                    torch.testing.assert_close(replay_grad, grad, rtol=0., atol=0.)

    def test_weighted_thickness_zero_nonfinite_and_higher_derivatives(self):
        # Normal analytic first/second derivatives remain independent of
        # the numerical fallback. Check the quadratic, boundary, linear
        # and zero inputs with actual FP32 coefficients.
        x = torch.tensor([0., .125, .25, .5, 1.], requires_grad=True)
        cost = _weighted_thickness_rho(x, .5, .5, .25)
        grad, = torch.autograd.grad(cost.sum(), x, create_graph=True)
        second, = torch.autograd.grad(grad.sum(), x)
        torch.testing.assert_close(cost, torch.tensor([0., .015625, .0625, .1875, .4375]))
        torch.testing.assert_close(grad, torch.tensor([0., .25, .5, .5, .5]))
        torch.testing.assert_close(second, torch.tensor([2.,2.,0.,0.,0.]))
        with torch.no_grad():
            torch.testing.assert_close(cost, _weighted_thickness_rho(x, .5,.5,.25),
                                       rtol=0., atol=0.)
        # Finite upstream times weight may overflow; zero distance still
        # has a real zero first derivative, and a genuinely unrepresentable
        # derivative must remain nonfinite rather than being clipped.
        x = torch.tensor([0., 1.], requires_grad=True)
        cost = _weighted_thickness_rho(x, .125, 1., 2.**100)
        grad, = torch.autograd.grad(cost, x, torch.full_like(x,2.**100))
        self.assertEqual(grad[0].item(), 0.)
        self.assertTrue(torch.isposinf(grad[1]))
        x = torch.tensor([float("nan"), float("inf"), 1.], requires_grad=True)
        result = _weighted_thickness_rho(x, .125, 2.**-130, 1.)
        self.assertTrue(torch.isnan(result[0]))
        self.assertTrue(torch.isposinf(result[1:]).all())

    def test_size_softplus_vjp_after_real_hungarian_match(self):
        # Both size heads and thickness participate in the actual matched
        # plate loss with ordinary native Softplus gradients.
        raw = torch.tensor([[0., 0., 0., 1., 0., 0., 0., 1., 0.,
                             -3., 2., -4.]], requires_grad=True)
        target = Plate(torch.tensor([[.01, .02, .03]]), torch.eye(3)[None],
                       torch.tensor([[2., 19.]]), torch.tensor([[.4]]))
        pred = parameterize_plate(raw, 1e-6)
        match = match_plate_set(pred, target, .07, .05, .031)
        actual, = torch.autograd.grad(match.terms.total, raw, torch.tensor([1.25]))

        # Separate float64 size parameterization and brute D4 geometry;
        # pose is held at its actual value to isolate the size derivatives.
        size_raw = raw.detach()[:, 9:].double().requires_grad_()
        size = F.softplus(size_raw) + 1e-6
        ref = Plate(pred.center.detach().double(), pred.rotation.detach().double(),
                    size[:, :2], size[:, 2:])
        target64 = Plate(*(x.double() for x in target.as_dict().values()))
        cost = direct_pair(ref, target64, 0, 0, .07, .05, .031)
        expected, = torch.autograd.grad(cost, size_raw,
                                        torch.tensor(1.25, dtype=torch.float64))
        torch.testing.assert_close(match.terms.total, cost.float().reshape(1),
                                   rtol=3e-6, atol=1e-7)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue((actual[:, 9:] != 0).all())
        torch.testing.assert_close(actual[:, 9:], expected.float(), rtol=4e-6, atol=0.)

    def test_balanced_eos_softplus_vjp_checkpoint_autocast(self):
        from torch.utils.checkpoint import checkpoint

        def eos(x):
            return balanced_eos_bce(tuple(x.unbind()))

        cases = [
            ([-8., 20., -2., 8.], 1.25),
            ([-4., -1., 0., -2.], -.75),
        ]
        for values, upstream in cases:
            with self.subTest(values=values):
                logits = torch.tensor(values, requires_grad=True)
                g = torch.tensor(upstream)
                ref = logits.detach().clone().requires_grad_()
                reference = .5 * (F.softplus(ref[:-1]).mean() + F.softplus(-ref[-1]))
                expected, = torch.autograd.grad(reference, ref, g)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    ordinary = eos(logits)
                    recomputed = checkpoint(eos, logits, use_reentrant=False)
                self.assertEqual(ordinary.dtype, torch.float32)
                torch.testing.assert_close(ordinary, recomputed, rtol=0., atol=0.)
                torch.testing.assert_close(ordinary, reference.float(), rtol=3e-6, atol=0.)
                actual, = torch.autograd.grad(ordinary, logits, g)
                ckpt_grad, = torch.autograd.grad(recomputed, logits, g)
                self.assertTrue(torch.isfinite(actual).all())
                self.assertTrue((actual != 0).all())
                torch.testing.assert_close(actual, expected.float(), rtol=4e-6, atol=0.)
                torch.testing.assert_close(ckpt_grad, actual, rtol=0., atol=0.)

    def test_native_radial_values_and_first_gradients(self):
        # The stage's actual beta defines both value and slope, including
        # the continuous transition and zero. Use independent FP64 math.
        for beta in (.02, .034, .7, 1e30):
            with self.subTest(beta=beta):
                if beta < 1.:
                    values = [0., .25*beta, .999*beta, beta, 1.001*beta, 2*beta]
                else:
                    # Direct radial arithmetic must not square 1e20 first.
                    values = [0., 1e20, 1e30, 2e30]
                base = torch.tensor([values, values], dtype=torch.float32).T
                x = base.detach().requires_grad_()
                self.assertFalse(x.is_contiguous())
                b = torch.tensor(beta).double()
                d = x.detach().double()
                upstream = torch.linspace(-.7, 1.3, x.numel()).reshape(x.shape)
                expected = torch.where(d < b, d * (d / b) * .5, d - b * .5)
                slope = torch.where(d < b, d / b, 1.)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    actual = _rho(x, beta)
                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(actual, expected.float(), rtol=3e-6, atol=0.)
                with torch.no_grad():
                    torch.testing.assert_close(actual, _rho(x, beta), rtol=0., atol=0.)
                g, = torch.autograd.grad(actual, x, upstream)
                torch.testing.assert_close(g, (slope*upstream.double()).float(),
                                           rtol=3e-6, atol=0.)
        empty = torch.empty(0, requires_grad=True)
        self.assertEqual(_rho(empty, .02).shape, (0,))
        _rho(empty, .02).sum().backward()
        self.assertEqual(empty.grad.shape, (0,))
        nonfinite = _rho(torch.tensor([float("nan"), float("inf")]), .02)
        self.assertTrue(torch.isnan(nonfinite[0]))
        self.assertTrue(torch.isposinf(nonfinite[1]))

    def test_nonnegative_mean_vjp_independent_of_forward_scale(self):
        x = torch.tensor([[1e38, 1e38, 1e38, 1e38],
                          [.1, .3, .6, .8]], requires_grad=True)
        g = torch.tensor([1e38, -1e-30])
        # Exercise negative and positive axis indices and the true
        # singleton reduction, including the no-grad assignment path.
        for dim in (-1, 1):
            with self.subTest(dim=dim):
                actual = _mean_nonnegative(x, dim)
                expected = x.detach().double().mean(dim=dim).float()
                torch.testing.assert_close(actual, expected, rtol=2e-6, atol=0.)
                with torch.no_grad():
                    frozen = _mean_nonnegative(x, dim)
                    self.assertFalse(frozen.requires_grad)
                    torch.testing.assert_close(actual, frozen, rtol=0., atol=0.)
                grad, = torch.autograd.grad(actual, x, g)
                reference = (g.double()/4).float()[:, None].expand_as(x)
                torch.testing.assert_close(grad, reference, rtol=0., atol=0.)
        singleton = x[:, :1]
        torch.testing.assert_close(_mean_nonnegative(singleton, 1), x[:, 0])
        with torch.no_grad():
            self.assertFalse(_mean_nonnegative(singleton, 1).requires_grad)

    def test_real_matched_corner_and_thickness_gradients_at_stage_beta(self):
        beta = .034
        base = axis_plates([0., 3.])
        center = base.center.clone()
        center[0,2] = .75*beta
        center.requires_grad_()
        h = torch.tensor([[.04+.25*beta], [.08]], requires_grad=True)
        pred = Plate(center,base.rotation,base.extent,h)
        ref = Plate(base.center.flip(0),base.rotation.flip(0),base.extent.flip(0),
                    torch.tensor([[.08],[.04]]))
        with torch.autocast("cpu",dtype=torch.bfloat16):
            matrix = plate_cost_matrix(pred,ref,beta,1.,1.,pair_chunk=1)
            match = match_plate_set(pred,ref,beta,1.,1.,pair_chunk=1)
        self.assertEqual(match.col_indices.tolist(),[1,0])
        torch.testing.assert_close(match.terms.total,matrix[match.row_indices,match.col_indices])
        match.terms.total.sum().backward()
        torch.testing.assert_close(center.grad,torch.tensor([[0.,0.,.75],[0.,0.,0.]]))
        torch.testing.assert_close(h.grad,torch.tensor([[.25],[0.]]))





    def test_small_plate_translation_invariance_and_gradients(self):
        # Use representable centers and small, distinct extents/rotations.
        # In a large common world frame the absolute FP32 corners collapse,
        # even though relative geometry and its gradients are representable.
        for origin, scale in ((1.0, 1e-6), (2.0**20, .01)):
            with self.subTest(origin=origin, scale=scale):
                def plates(center, extent, angle):
                    c = torch.full((1, 3), center, dtype=torch.float32)
                    a = torch.tensor(angle)
                    r = torch.stack((a.cos(), -a.sin(), a.new_zeros(()),
                                     a.sin(), a.cos(), a.new_zeros(()),
                                     a.new_zeros(()), a.new_zeros(()), a.new_ones(())))
                    return Plate(c.requires_grad_(), r.reshape(1, 3, 3).requires_grad_(),
                                 torch.tensor([extent]).requires_grad_(),
                                 torch.tensor([[scale]]).requires_grad_())

                beta = scale * .5
                p = plates(origin, [1.7*scale, .8*scale], .21)
                q = plates(origin, [2.2*scale, 1.2*scale], -.12)
                # Independent direct absolute-corner formula in float64,
                # for the same actual FP32 input parameters.
                p64 = Plate(*(v.detach().double().requires_grad_()
                              for v in p.as_dict().values()))
                q64 = Plate(*(v.detach().double() for v in q.as_dict().values()))
                expected = direct_pair(p64, q64, 0, 0, beta, H0, .02)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    cost = plate_cost_matrix(p, q, beta, H0, .02, pair_chunk=1)
                    match = match_plate_set(p, q, beta, H0, .02, pair_chunk=1)
                self.assertEqual(cost.dtype, torch.float32)
                self.assertGreater(cost.item(), 0.)
                torch.testing.assert_close(cost[0, 0], expected.float(),
                                           rtol=2e-5, atol=scale*1e-6)
                torch.testing.assert_close(match.terms.total, cost.flatten(),
                                           rtol=1e-6, atol=0.)
                gradients = torch.autograd.grad(match.terms.total.sum(),
                                                tuple(p.as_dict().values()))
                reference = torch.autograd.grad(expected, tuple(p64.as_dict().values()))
                for actual, want in zip(gradients, reference):
                    self.assertTrue(torch.isfinite(actual).all())
                    torch.testing.assert_close(actual, want.float(), rtol=3e-5, atol=2e-6)
                self.assertGreater(gradients[2].abs().sum().item(), .01)
                self.assertGreater(gradients[1].abs().sum().item(), scale*.01)

                # Both algorithms must give the same value at the origin.
                p0 = Plate(torch.zeros_like(p.center), p.rotation, p.extent, p.thickness)
                q0 = Plate(torch.zeros_like(q.center), q.rotation, q.extent, q.thickness)
                torch.testing.assert_close(plate_cost_matrix(p0, q0, beta, H0, .02),
                                           cost, rtol=1e-6, atol=0.)

    def test_small_plates_hungarian_distinguishes_extents_at_shared_center(self):
        # The two plates have the same representable center and different
        # extents; reference order is reversed. An absolute-corner FP32
        # calculation used to create an all-zero (false tie) cost matrix.
        origin = 2.0**20
        base = axis_plates([origin, origin])
        base.center.fill_(origin)
        p = Plate(base.center, base.rotation,
                  torch.tensor([[.010, .008], [.036, .018]], requires_grad=True),
                  base.thickness)
        q = Plate(base.center.clone(), base.rotation.clone(),
                  torch.tensor([[.034, .017], [.012, .009]]), base.thickness.clone())
        args = (.004, H0, .02)
        a64 = Plate(*(v.detach().double() for v in p.as_dict().values()))
        b64 = Plate(*(v.detach().double() for v in q.as_dict().values()))
        expected = brute_matrix(a64, b64, *args).float()
        for chunk in (1, 2, 8192):
            actual = plate_cost_matrix(p, q, *args, pair_chunk=chunk)
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-9)
        match = match_plate_set(p, q, *args, pair_chunk=1)
        self.assertEqual(match.col_indices.tolist(), [1, 0])
        torch.testing.assert_close(match.terms.total, expected[range(2), [1, 0]],
                                   rtol=2e-6, atol=1e-9)
        match.terms.total.mean().backward()
        self.assertTrue(torch.isfinite(p.extent.grad).all())
        self.assertTrue((p.extent.grad[0] < 0).all())
        self.assertTrue((p.extent.grad[1] > 0).all())

    def test_unrepresentable_scalars_rejected_before_matching(self):
        p, q = axis_plates([0.0]), axis_plates([0.1])
        for idx, name in enumerate(("smooth_l1_beta", "h0", "thickness_weight")):
            for invalid in (1e-100, 1e100):
                args = [.02, H0, .02]
                args[idx] = invalid
                with self.subTest(name=name, invalid=invalid):
                    for fn in (plate_cost_matrix, matched_plate_terms, match_plate_set):
                        with self.assertRaisesRegex(ValueError, name + ".*FP32"):
                            fn(p, q, *args)
        # A truly disabled thickness penalty remains permitted.
        self.assertTrue(torch.isfinite(plate_cost_matrix(p, q, .02, H0, 0.)).all())

    def test_disabled_thickness_and_stable_fp32_supervision(self):
        # A disabled thickness loss must not compute an overflowing ratio.
        p, q = axis_plates([0.], thickness=10.), axis_plates([0.], thickness=1.)
        p.thickness.requires_grad_()
        matrix = plate_cost_matrix(p, q, .1, 1e-38, 0.)
        match = match_plate_set(p, q, .1, 1e-38, 0.)
        self.assertEqual(matrix.item(), 0.)
        self.assertEqual(match.terms.total.item(), 0.)
        self.assertEqual(match.terms.thickness_mae_normalized.item(), 9.)
        match.terms.total.sum().backward()
        self.assertEqual(p.thickness.grad.item(), 0.)
        with self.assertRaisesRegex(FloatingPointError, "matching cost"):
            match_plate_set(p, q, .1, 1e-38, 1.)

        # When a positive thickness weight is tiny, the true gradient can
        # be finite despite an unrepresentable reciprocal of h0.
        p, q = axis_plates([0.], thickness=2e-40), axis_plates([0.], thickness=1e-40)
        p.thickness.requires_grad_()
        match = match_plate_set(p, q, .1, 1e-40, 1e-40)
        match.terms.total.sum().backward()
        torch.testing.assert_close(p.thickness.grad, torch.ones_like(p.thickness), rtol=2e-5, atol=0.)

        # Compare ordinary quadratic and linear matching/gradients to FP64 math.
        for distance, beta in ((.05, .1), (2., .1)):
            with self.subTest(distance=distance, beta=beta):
                p, q = axis_plates([distance]), axis_plates([0.])
                p.center.requires_grad_()
                x = float(p.center[0, 0].detach())
                b = float(torch.tensor(beta))
                expected = x*x/(2*b) if x < b else x-b/2
                expected_grad = min(x/b, 1.)
                matrix = plate_cost_matrix(p, q, beta, H0, 0.)
                result = match_plate_set(p, q, beta, H0, 0.)
                torch.testing.assert_close(matrix, torch.tensor([[expected]]), rtol=2e-6, atol=0.)
                torch.testing.assert_close(result.terms.total, matrix.flatten())
                result.terms.total.sum().backward()
                torch.testing.assert_close(p.center.grad, torch.tensor([[expected_grad, 0., 0.]]),
                                           rtol=2e-6, atol=0.)
        # Finite balanced mean must not overflow in either group reduction
        # or the final addition. The ADD/EOS weights and gradients stay exact.
        logits = torch.tensor([2e38, 2e38, -2e38], requires_grad=True)
        eos = balanced_eos_bce(list(logits.unbind()))
        torch.testing.assert_close(eos, torch.tensor(2e38))
        eos.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([.25, .25, -.5]))

    def test_chunked_matrix_hungarian_and_direct_gradient(self):
        torch.manual_seed(330)
        raw = torch.randn(3,12,requires_grad=True)
        q = parameterize_plate(torch.randn(3,12),1e-6)
        p = parameterize_plate(raw,1e-6)
        beta, h0, w = .07, .13, .037
        reference = brute_matrix(p,q,beta,h0,w)
        for chunk in (1,2,4,7,8192):
            with torch.autocast("cpu",dtype=torch.bfloat16):
                matrix = plate_cost_matrix(p,q,beta,h0,w,pair_chunk=chunk)
            self.assertEqual(matrix.dtype,torch.float32)
            self.assertFalse(matrix.requires_grad)
            torch.testing.assert_close(matrix,reference.detach(),rtol=3e-6,atol=3e-7)
        # The square optimum is compared to all 3! assignments, not another
        # matching implementation. Explicitly count exactly one CPU solve.
        optimum = min(float(reference.detach()[range(3),list(perm)].sum())
                      for perm in permutations(range(3)))
        with patch("rgformer.losses.linear_sum_assignment",wraps=linear_sum_assignment) as solve:
            match = match_plate_set(p,q,beta,h0,w,pair_chunk=2)
        solve.assert_called_once()
        arg = solve.call_args.args[0]
        self.assertIsInstance(arg,np.ndarray)
        self.assertEqual(arg.dtype,np.float32)
        self.assertEqual(arg.shape,(3,3))
        self.assertAlmostEqual(match.terms.total.sum().item(),optimum,places=5)
        r,c = match.row_indices,match.col_indices
        self.assertEqual(set(r.tolist()),set(range(3)))
        self.assertEqual(set(c.tolist()),set(range(3)))
        paired = matched_plate_cost(take_plates(p,r),take_plates(q,c),beta,h0,w)
        torch.testing.assert_close(paired,matrix[r,c])
        expected = reference[r,c].mean()
        g1, = torch.autograd.grad(match.terms.total.mean(),raw,retain_graph=True)
        g2, = torch.autograd.grad(expected,raw)
        torch.testing.assert_close(g1,g2,rtol=2e-5,atol=2e-6)
        self.assertTrue(torch.isfinite(g1).all())
        self.assertGreater(g1.abs().sum().item(),0)

    def test_d4_invariance_and_exact_zero_distance_gradient(self):
        raw = torch.tensor([[.1,.2,.3,1.,2.,3.,-2.,1.,1.,.6,-.2,-2.]],requires_grad=True)
        p = parameterize_plate(raw,1e-6)
        for swap in (False,True):
            for su in (-1,1):
                for sv in (-1,1):
                    u,v = p.rotation[:,:,0].detach(),p.rotation[:,:,1].detach()
                    e = p.extent.detach()
                    if swap:
                        u,v,e = v,u,e.flip(-1)
                    u,v = su*u,sv*v
                    q = Plate(p.center.detach(),torch.stack((u,v,torch.cross(u,v,dim=-1)),dim=-1),
                              e,p.thickness.detach())
                    cost = matched_plate_cost(p,q,.02,H0,.02)
                    self.assertLess(cost.item(),1e-11)
        q = Plate(*(x.detach().clone() for x in p.as_dict().values()))
        loss = matched_plate_cost(p,q,.02,H0,.02).mean()
        self.assertEqual(loss.item(),0)
        loss.backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        torch.testing.assert_close(raw.grad,torch.zeros_like(raw.grad),rtol=0,atol=0)

    def test_unrepresentable_radial_distance_rejected_by_matching(self):
        # Ordinary FP32 norm does not promise extreme-range recovery.
        # Never turn an overflowed matching cost into a finite candidate.
        p = axis_plates([3e20])
        q = axis_plates([0.])
        self.assertFalse(torch.isfinite(plate_cost_matrix(p,q,.02,H0,.02)).all())
        with self.assertRaisesRegex(FloatingPointError,"matching cost"):
            match_plate_set(p,q,.02,H0,.02)

    def test_radial_smooth_l1_and_thickness_scale(self):
        p = axis_plates([0.0],thickness=.06)
        q = axis_plates([0.0],thickness=.04)
        shift = torch.tensor([[.03,.04,0.]],requires_grad=True)
        p = Plate(p.center+shift,p.rotation,p.extent,p.thickness.requires_grad_())
        for beta,h0,w in ((.1,.2,.02),(.025,.1,.4),(.04,.13,0.)):
            terms = matched_plate_terms(p,q,beta,h0,w)
            def rho(x):
                return x*x/(2*beta) if x < beta else x-beta/2
            self.assertAlmostEqual(terms.corner.item(),rho(.05),places=6)
            self.assertAlmostEqual(terms.weighted_thickness.item(),w*rho(.02/h0),places=6)
            self.assertAlmostEqual(terms.thickness_mae_normalized.item(),.02,places=6)
            g,gh = torch.autograd.grad(terms.total.sum(),(shift,p.thickness),retain_graph=True)
            slope = min(.05/beta,1.)
            torch.testing.assert_close(g,torch.tensor([[.6*slope,.8*slope,0.]]))
            self.assertAlmostEqual(gh.item(),w*min(.02/h0/beta,1.)/h0,places=5)

    def test_global_not_greedy_and_reference_order(self):
        p = axis_plates([.1,0.])
        p.center.requires_grad_()
        q = axis_plates([0.,1.])
        a = match_plate_set(p,q,.02,H0,.02)
        self.assertEqual(a.col_indices.tolist(),[1,0])
        # Greedy first-row selection would use [0,1] and cost more.
        matrix = plate_cost_matrix(p,q,.02,H0,.02)
        self.assertLess(a.terms.total.sum().item(),matrix.diag().sum().item())
        b = match_plate_set(p,take_plates(q,torch.tensor([1,0])),.02,H0,.02)
        torch.testing.assert_close(a.terms.total,b.terms.total)
        ga, = torch.autograd.grad(a.terms.total.mean(),p.center)
        gb, = torch.autograd.grad(b.terms.total.mean(),p.center)
        torch.testing.assert_close(ga,gb)

    def test_weighted_plate_mean_preserves_subnormal_matched_cost(self):
        # Real D4/Hungarian: one translated plate costs exactly one
        # subnormal FP32 unit; the other is an exact match. The old
        # mean rounds to zero before the stage coefficient is applied.
        unit = 2.0 ** -149
        beta = .01
        weight = 2.0 ** 100
        shift = (2.0 * beta * unit) ** .5
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                p = axis_plates([0., 1.], H0).to(device)
                centers = p.center.detach().clone().requires_grad_()
                p = Plate(centers, p.rotation, p.extent, p.thickness)
                ref_center = centers.detach().clone()
                ref_center[0, 2] = shift
                target = Plate(ref_center, p.rotation, p.extent, p.thickness)
                match = match_plate_set(p, target, beta, H0, 0.)
                self.assertEqual(match.col_indices.tolist(), [0, 1])
                costs = match.terms.total
                self.assertEqual(costs.detach().view(torch.int32).tolist(), [1, 0])
                old = _mean_nonnegative(costs, 0) * weight
                metric, value = _weighted_plate_values(costs, weight)
                expected = (costs.detach().double().mean() * weight).float()
                self.assertEqual(metric.item(), 0.)
                self.assertFalse(metric.requires_grad)
                self.assertEqual(old.item(), 0.)
                self.assertGreater(expected.item(), 0.)
                torch.testing.assert_close(value, expected, rtol=0., atol=0.)
                old_grad, = torch.autograd.grad(old, centers, retain_graph=True)
                actual_grad, = torch.autograd.grad(value, centers)
                torch.testing.assert_close(actual_grad, old_grad, rtol=0., atol=0.)
                # The stage reducer must not change the incoming native
                # radial derivative, even if the tiny radius rounds to zero.
                self.assertTrue(torch.isfinite(actual_grad).all())

        # A mixed row can contain normal FP32 costs even though its
        # sample mean is subnormal. Test independently from geometry,
        # using the exact stored inputs and coefficients in binary64.
        tiny = torch.finfo(torch.float32).tiny
        cases = [
            ([unit, 0., 0.], 2. ** 80, True),
            ([3 * unit, unit, 0., 0.], 2. ** 90, True),
            ([tiny, 0., 0., 0.], 2. ** 80, True),
            ([3 * unit, 0.], 2. ** 100, True),
            ([3 * unit, 0.], .4, True),
            ([tiny, tiny, 0.], 3., True),
            ([unit, 0.], 1., False),
            ([unit], 2. ** 100, False),
            ([0., 0.], 2. ** 100, False),
            ([.03125, .0625, .125], 1.7, False),
            ([torch.finfo(torch.float32).max, 0.], .5, False),
        ]
        for items, w, active in cases:
            with self.subTest(items=items, weight=w):
                costs = torch.tensor(items, requires_grad=True)
                base = _mean_nonnegative(costs, 0)
                old = base * w
                metric, value = _weighted_plate_values(costs, w)
                torch.testing.assert_close(metric, base.detach(), rtol=0., atol=0.)
                ref = (costs.detach().double().mean()
                       * torch.tensor(w).double()).float() if active else old.detach()
                torch.testing.assert_close(value, ref, rtol=3e-7, atol=0.)
                with torch.no_grad():
                    other_metric, other_value = _weighted_plate_values(costs, w)
                torch.testing.assert_close(other_value, value.detach(), rtol=0., atol=0.)
                self.assertFalse(other_metric.requires_grad)
                self.assertFalse(other_value.requires_grad)
                g = torch.tensor(-.75)
                a, = torch.autograd.grad(value, costs, g)
                b, = torch.autograd.grad(old, costs, g)
                torch.testing.assert_close(a, b, rtol=0., atol=0.)
        for invalid in (float("inf"), float("nan")):
            costs = torch.tensor([invalid, 0.])
            metric, value = _weighted_plate_values(costs, 2.)
            self.assertFalse(torch.isfinite(metric))
            self.assertFalse(torch.isfinite(value))

    def test_balanced_eos_stable_forward_ad(self):
        """EC-221: signed ADD/EOS directions before the stage/count rounding."""
        from decimal import Decimal, localcontext
        from torch.autograd import forward_ad as ad
        from rgformer.losses import _reduce_balanced_eos, _combine_sample_loss, _LossReduction

        u = 2.**-149
        top = torch.finfo(torch.float32).max

        def reference(x, d, weight):
            # Independent high-precision formula using actual stored inputs.
            with localcontext() as ctx:
                ctx.prec = 240
                xs = [Decimal.from_float(v) for v in x.tolist()]
                ds = [Decimal.from_float(v) for v in d.tolist()]
                xs[-1], ds[-1] = -xs[-1], -ds[-1]
                slopes = [Decimal(1) if a > 20 else
                          (Decimal(0) if a < -1000 else
                           Decimal(1) / (Decimal(1) + (-a).exp()))
                          for a in xs]
                products = [a*b for a, b in zip(slopes, ds)]
                w = Decimal.from_float(x.new_tensor(weight).item())
                result = w / 2 * (sum(products[:-1]) / (len(xs)-1) + products[-1])
                return x.new_tensor(float(result))

        cases = [
            ([-2., .2, 9., 1.4], [3., -.7, .1, 2.], .23),
            ([30., -30.], [u, -u], 1.),
            ([0., 0., 0.], [2., 2., -2.], 5*u),
            ([0., 0., 0.], [1., 1., -1.], 3*u),
            ([30., 30., 30., -30.], [2.**100, 1., -2.**100, 0.], 1.),
            ([30., 30., 30., -30.], [top, top, top, top], 2.**100),
            ([30., 30., -30.], [top, top, -top], 1.),
            ([30., -30.], [top, -top], 2.),
            ([20., -21.], [2.**100, 2.**100], 1.),
            ([-180., 180.], [2.**120, -2.**120], 2.**120),
            ([-250., 250.], [2.**120, -2.**120], 2.**120),
            ([-250., 250.], [-2.**120, 2.**120], 2.**120),
            ([-400., 400.], [top, -top], top),
        ]
        for xs, ds, weight in cases:
            # Noncontiguous stored FP32 primal and direction.
            x = torch.tensor([xs, xs]).T[:, 0].clone().requires_grad_()
            d = torch.stack((torch.tensor(ds), torch.zeros(len(ds))), -1)[:, 0]
            # Ensure the tested primal itself has a genuine strided layout.
            x = torch.stack((x, x), -1)[:, 0]
            self.assertFalse(x.is_contiguous())
            self.assertFalse(d.is_contiguous())
            expected = reference(x.detach(), d, weight)
            metric0, value0 = _balanced_eos_values(x, weight)
            for enabled in (True, False):
                with self.subTest(xs=xs, weight=weight, reverse=enabled):
                    with torch.set_grad_enabled(enabled), ad.dual_level():
                        dual = ad.make_dual(x, d)
                        with torch.autocast("cpu", dtype=torch.bfloat16):
                            result = _reduce_balanced_eos(
                                dual, weight, collect_total_units=True)
                        primal, direction = ad.unpack_dual(result.value)
                        torch.testing.assert_close(primal, value0, atol=0., rtol=0.)
                        torch.testing.assert_close(result.metric, metric0, atol=0., rtol=0.)
                        self.assertIsNone(ad.unpack_dual(result.metric).tangent)
                        self.assertIsNone(ad.unpack_dual(result.tiny_units).tangent)
                        torch.testing.assert_close(direction, expected, atol=0., rtol=9e-6)
                        # The compensated final sample sum must keep the
                        # EOS direction while its tiny-unit metadata stays primal.
                        z = x.new_zeros(())
                        plate = _LossReduction(z, z, z)
                        total = _combine_sample_loss(plate, result)
                        torch.testing.assert_close(ad.unpack_dual(total).tangent,
                                                   direction, atol=0., rtol=0.)
                        if weight == 1.:
                            public = balanced_eos_bce(list(dual.unbind()))
                            torch.testing.assert_close(ad.unpack_dual(public).tangent,
                                                       direction, atol=0., rtol=0.)

        # Across the actual block boundary and between the ADD and EOS
        # groups: never round a large ADD sum before the terminal action.
        x = torch.full((4098,), 30.)
        x[-1] = -30.
        d = torch.zeros_like(x)
        d[0], d[1], d[4096] = 2.**100, 1., -2.**100
        with ad.dual_level():
            actual = balanced_eos_bce(list(ad.make_dual(x, d).unbind()))
            torch.testing.assert_close(ad.unpack_dual(actual).tangent,
                x.new_tensor(.5/4097), atol=0., rtol=0.)
        with ad.dual_level():
            x = torch.tensor([30., 30., -30.])
            d = torch.tensor([2.**100, 2.**100, 2.**100])
            actual = _balanced_eos_values(ad.make_dual(x, d), 1.)[1]
            self.assertEqual(ad.unpack_dual(actual).tangent.item(), 0.)

        # Genuine nonfinite directions are not made finite by recovery.
        with ad.dual_level():
            x = torch.tensor([0., 0.])
            d = torch.tensor([float("inf"), float("inf")])
            actual = _balanced_eos_values(ad.make_dual(x, d), 1.)[1]
            self.assertTrue(torch.isnan(ad.unpack_dual(actual).tangent))

    def test_balanced_eos_forward_ad_preserves_reverse_and_mixed_graph(self):
        """The new numerical JVP leaves the original training VJP live."""
        from torch.autograd import forward_ad as ad

        for weight in (.23, 5*2.**-149):
            x = torch.tensor([-2., .2, 9., 1.4], requires_grad=True)
            d = torch.tensor([3., -.7, .1, 2.], requires_grad=True)
            old = _balanced_eos_values(x, weight)[1]
            old_grad, = torch.autograd.grad(old, x)
            with ad.dual_level():
                value = _balanced_eos_values(ad.make_dual(x, d), weight)[1]
                primal, direction = ad.unpack_dual(value)
                primal_grad, = torch.autograd.grad(primal, x, retain_graph=True)
                torch.testing.assert_close(primal_grad, old_grad, rtol=0., atol=0.)
                if weight == .23:
                    actual_x, actual_d = torch.autograd.grad(direction, (x, d))
                    xx = x.detach().double().requires_grad_()
                    dd = d.detach().double().requires_grad_()
                    expected = float(x.new_tensor(weight)) * .5 * (
                        (xx[:-1].sigmoid() * dd[:-1]).mean()
                        - (-xx[-1]).sigmoid() * dd[-1])
                    want_x, want_d = torch.autograd.grad(expected, (xx, dd))
                    torch.testing.assert_close(actual_x, want_x.float(), rtol=3e-5, atol=1e-10)
                    torch.testing.assert_close(actual_d, want_d.float(), rtol=3e-6, atol=1e-9)


    def test_balanced_eos_stage_vjp_preserves_subnormal_group_coefficients(self):
        from rgformer.components import fp32_softplus
        from torch.utils.checkpoint import checkpoint

        u = 2.**-149

        def legacy(x, w):
            return w * (.5 * _mean_nonnegative(fp32_softplus(x[:-1]), 0)
                        + .5 * fp32_softplus(-x[-1]))

        # Binary64 reference on actual stored FP32 logits, weight and
        # upstream. Both false-zero and false-nonzero cases are included.
        cases = [
            ([-1.0986123, 1.0986123], 5*u),
            ([.4054651, .4054651, -.4054651], 3*u),
            ([2., 2., -2.], 7*u),
            ([0., 0., 0.], 5*u),
            ([-.4, -.4, 1.1], 5*u),
            ([-110., -145., 130.], 2.**-126),
            ([-89., -1., 2.], 2.**-125),
            ([-1000., 25., -1000.], 3*u),
            ([0., -2., 1.], .23),  # ordinary stage: exact old VJP
        ]
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for values, weight in cases:
                with self.subTest(device=device, values=values, weight=weight):
                    x = torch.tensor(values, device=device, requires_grad=True)
                    n = x.numel() - 1
                    signed = torch.cat((x[:-1], -x[-1:])).detach().double()
                    slope = torch.where(signed > 20., 1., signed.sigmoid())
                    coeff = x.new_tensor(weight).double()
                    expected = torch.cat((slope[:-1] * coeff / (2*n),
                                         -slope[-1:] * coeff / 2))
                    def calculate(z):
                        return _balanced_eos_values(z, weight)[1]
                    with torch.autocast(device, dtype=torch.bfloat16):
                        with torch.autocast(device, enabled=False):
                            metric, value = _balanced_eos_values(x, weight)
                            replay = checkpoint(calculate, x, use_reentrant=False)
                    self.assertFalse(metric.requires_grad)
                    self.assertEqual(value.dtype, torch.float32)
                    with torch.no_grad():
                        ref_metric, ref_value = _balanced_eos_values(x, weight)
                        self.assertFalse(ref_value.requires_grad)
                    torch.testing.assert_close(metric, ref_metric, rtol=0., atol=0.)
                    torch.testing.assert_close(value, ref_value, rtol=0., atol=0.)
                    torch.testing.assert_close(replay, value, rtol=0., atol=0.)
                    for upstream in (1., -.75, 0., 2.**120, 2.**-100):
                        g = x.new_tensor(upstream)
                        actual, = torch.autograd.grad(value, x, g, retain_graph=True)
                        cg, = torch.autograd.grad(replay, x, g, retain_graph=True)
                        want = (expected * g.double()).float()
                        torch.testing.assert_close(actual, want, rtol=6e-6, atol=0.)
                        torch.testing.assert_close(cg, actual, rtol=0., atol=0.)
                        if weight == .23:
                            prev, = torch.autograd.grad(legacy(x, weight), x, g)
                            torch.testing.assert_close(actual, prev, rtol=0., atol=0.)
                    # Forward metric/value remain unchanged in the ordinary
                    # mixed-logit examples, and the original chain fails.
                    if values == [0., 0., 0.]:
                        prev, = torch.autograd.grad(legacy(x, weight), x)
                        torch.testing.assert_close(prev, x.new_tensor([0., 0., -u]),
                                                   rtol=0., atol=0.)
                        actual, = torch.autograd.grad(value, x)
                        torch.testing.assert_close(actual, x.new_tensor([u, u, -u]),
                                                   rtol=0., atol=0.)
                    if values == [.4054651, .4054651, -.4054651]:
                        prev, = torch.autograd.grad(legacy(x, weight), x)
                        self.assertTrue(prev[:-1].ne(0.).all())
                        self.assertTrue(expected[:-1].float().eq(0.).all())

        # Preserve the old nonfinite propagation, including tail 0*Inf,
        # and keep genuinely zero upstreams and frozen inputs detached.
        for values in ([float("inf"), -1000., float("nan")],
                       [-1000., 0., 1000.], [0., 0., 0.]):
            x = torch.tensor(values, requires_grad=True)
            value = _balanced_eos_values(x, 5*u)[1]
            for upstream in (float("inf"), float("nan")):
                g = x.new_tensor(upstream)
                actual, = torch.autograd.grad(value, x, g, retain_graph=True)
                prev, = torch.autograd.grad(legacy(x, 5*u), x, g)
                torch.testing.assert_close(actual, prev, rtol=0., atol=0.,
                                           equal_nan=True)
        self.assertFalse(_balanced_eos_values(torch.zeros(3), 5*u)[1].requires_grad)


    def test_balanced_eos_joint_tail_and_stage_weight(self):
        from torch.utils.checkpoint import checkpoint

        # Independently evaluate the formal BCE and stage coefficient in
        # binary64, not a reference formed from already rounded FP32 BCE.
        cases = [
            ([-103.5, 103.5], 1.0),
            ([-103.5, -104., 103.5], 1.0),
            ([-102.6, -103.1, -110., 102.8], 1.0),
            ([-110., 110.], 1e30),
            ([-150., -145., 150.], 1e30),
            ([-190., -190., 190.], 3e38),
            ([-80.5, -81., 81.], 1e-10),
            ([-1000., 1000.], 3e38),
            ([0., -2., 1.], .23),
            ([3e38, -3e38], 1.0),
        ]
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for values, weight in cases:
                with self.subTest(device=device, values=values, weight=weight):
                    x = torch.tensor(values, device=device, requires_grad=True)
                    ref = x.detach().double().requires_grad_()
                    base = .5 * (F.softplus(ref[:-1]).mean() + F.softplus(-ref[-1]))
                    coefficient = x.new_tensor(weight).double()
                    expected = base * coefficient
                    grad, = torch.autograd.grad(expected, ref)
                    def calculate(z):
                        return _balanced_eos_values(z, weight)[1]
                    with torch.autocast(device, dtype=torch.bfloat16):
                        # The production caller explicitly exits autocast.
                        with torch.autocast(device, enabled=False):
                            metric, value = _balanced_eos_values(x, weight)
                            replay = checkpoint(calculate, x, use_reentrant=False)
                    self.assertFalse(metric.requires_grad)
                    self.assertEqual(value.dtype, torch.float32)
                    torch.testing.assert_close(metric, base.float(), rtol=4e-6, atol=0.)
                    torch.testing.assert_close(value, expected.float(), rtol=4e-6, atol=0.)
                    torch.testing.assert_close(replay, value, rtol=0., atol=0.)
                    with torch.no_grad():
                        torch.testing.assert_close(calculate(x), value, rtol=0., atol=0.)
                    g, = torch.autograd.grad(value, x)
                    cg, = torch.autograd.grad(replay, x)
                    # Keep the existing analytic derivative (not a
                    # derivative of the numerical recovery/selection).
                    torch.testing.assert_close(g, grad.float(), rtol=5e-6, atol=0.)
                    torch.testing.assert_close(cg, g, rtol=0., atol=0.)
        x = torch.tensor([-103.5, 103.5])
        self.assertEqual(balanced_eos_bce(tuple(x.unbind())).item(), 2.0**-149)
        for values in ([0., -1., 2.], [-110., 1., 110.], [3e38, -3e38]):
            x = torch.tensor(values)
            native = .5 * _mean_nonnegative(F.softplus(x[:-1]), 0) + .5 * F.softplus(-x[-1])
            torch.testing.assert_close(balanced_eos_bce(tuple(x.unbind())), native,
                                       rtol=0., atol=0.)
        self.assertTrue(torch.isnan(balanced_eos_bce(
            tuple(torch.tensor([float("nan"), 0.]).unbind()))))
        self.assertTrue(torch.isinf(balanced_eos_bce(
            tuple(torch.tensor([float("inf"), 0.]).unbind()))))

    def test_balanced_eos_and_extreme_logits(self):
        for values in ([0.,0.],[-1000.,0.,1000.,-1000.],[1000.,1000.]):
            logits = torch.tensor(values,requires_grad=True)
            n = len(values)-1
            with torch.autocast("cpu",dtype=torch.bfloat16):
                loss = balanced_eos_bce(list(logits.unbind()))
            expected = .5 * (
                F.binary_cross_entropy_with_logits(logits[:-1],torch.zeros(n)) +
                F.binary_cross_entropy_with_logits(logits[-1],torch.ones(())))
            self.assertEqual(loss.dtype,torch.float32)
            torch.testing.assert_close(loss,expected)
            g, = torch.autograd.grad(loss,logits)
            target = torch.cat((logits[:-1].sigmoid()/(2*n),
                                (logits[-1:].sigmoid()-1)/2))
            torch.testing.assert_close(g,target)

    def test_host_assignment_tiles_preserve_costs_and_live_derivatives(self):
        from rgformer import losses

        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        for device in devices:
            for chunk in (2, 7, 32):
                with self.subTest(device=device, chunk=chunk):
                    raw = torch.tensor([
                        [.01,.02,.03,1.,0.,0.,0.,1.,0.,.1,-.2,-3.],
                        [1.02,.1,0.,0.,1.,0.,-1.,0.,0.,-.1,.2,-2.],
                        [2.03,0.,.1,1.,1.,0.,-1.,1.,0.,.2,.3,-4.],
                        [3.04,0.,0.,1.,0.,0.,0.,1.,0.,.3,-.3,-3.],
                        [4.05,0.,0.,1.,0.,0.,0.,1.,0.,.4,-.4,-2.],
                    ], device=device, requires_grad=True)
                    p = parameterize_plate(raw, 1e-6)
                    q0 = axis_plates([3., 0., 4., 1., 2.])
                    q = Plate(*(v.to(device) for v in q0.as_dict().values()))
                    expected = plate_cost_matrix(p,q,.07,H0,.031,pair_chunk=chunk)
                    with patch.object(losses, "_HOST_ASSIGNMENT_MIN_PAIRS", 10**9):
                        ordinary = match_plate_set(p,q,.07,H0,.031,pair_chunk=chunk)
                    with (patch.object(losses, "_HOST_ASSIGNMENT_MIN_PAIRS", 1),
                          patch.object(losses, "linear_sum_assignment",
                                       wraps=linear_sum_assignment) as solve,
                          patch.object(losses, "_HOST_ASSIGNMENT_CHECK_PAIRS", 3)):
                        streamed = match_plate_set(p,q,.07,H0,.031,pair_chunk=chunk)
                    solve.assert_called_once()
                    matrix = solve.call_args.args[0]
                    self.assertEqual(matrix.dtype, np.float64)
                    self.assertTrue(matrix.flags.c_contiguous)
                    np.testing.assert_array_equal(matrix, expected.cpu().numpy().astype(np.float64))
                    for a, b in zip(ordinary[:2], streamed[:2]):
                        torch.testing.assert_close(a,b,rtol=0,atol=0)
                    torch.testing.assert_close(ordinary.terms.total,streamed.terms.total,rtol=0,atol=0)
                    g1, = torch.autograd.grad(ordinary.terms.total.mean(),raw,retain_graph=True)
                    g2, = torch.autograd.grad(streamed.terms.total.mean(),raw)
                    torch.testing.assert_close(g1,g2,rtol=0,atol=0)
                    self.assertTrue(torch.isfinite(g2).all())
                    self.assertGreater(g2.abs().sum().item(),0.)

    def test_host_assignment_default_threshold_and_nonfinite_guard(self):
        from rgformer import losses

        # A real 512-plate set reaches the default production threshold.
        n = 512
        p = axis_plates((torch.arange(n,dtype=torch.float32)*.015).tolist())
        order = torch.arange(n-1,-1,-1)
        q = Plate(p.center[order]+torch.tensor([.001,0.,0.]),
                  p.rotation[order],p.extent[order],p.thickness[order])
        expected = plate_cost_matrix(p,q,.07,H0,.031)
        with patch.object(losses,"linear_sum_assignment",wraps=linear_sum_assignment) as solve:
            match = match_plate_set(p,q,.07,H0,.031)
        solve.assert_called_once()
        matrix = solve.call_args.args[0]
        self.assertEqual(matrix.dtype,np.float64)
        self.assertTrue(matrix.flags.c_contiguous)
        np.testing.assert_array_equal(matrix,expected.numpy().astype(np.float64))
        torch.testing.assert_close(match.col_indices,order,rtol=0,atol=0)

        # An invalid value at the final row/column cannot be hidden by
        # streaming, a small scan block, or SciPy's treatment of infinity.
        p = axis_plates([0.,-3e38])
        q = axis_plates([0.,3e38])
        with (patch.object(losses,"_HOST_ASSIGNMENT_MIN_PAIRS",1),
              patch.object(losses,"_HOST_ASSIGNMENT_CHECK_PAIRS",1),
              patch.object(losses,"linear_sum_assignment",wraps=linear_sum_assignment) as solve):
            with self.assertRaisesRegex(FloatingPointError,"non-finite matching cost"):
                match_plate_set(p,q,.02,H0,.02,pair_chunk=1)
        solve.assert_not_called()

    def test_matching_rejects_nonfinite_cost(self):
        # The stable norm now accepts representable lengths such as 1e30.
        # Opposite finite endpoints here have an actually unrepresentable
        # FP32 separation; the nonfinite cost guard must still reject it.
        p = axis_plates([-3e38])
        q = axis_plates([3e38])
        with patch("rgformer.losses.linear_sum_assignment",wraps=linear_sum_assignment) as solve:
            with self.assertRaisesRegex(FloatingPointError,"matching cost"):
                match_plate_set(p,q,.02,H0,.02)
        solve.assert_not_called()
        with self.assertRaises(ValueError):
            match_plate_set(p,axis_plates([0.,1.]),.02,H0,.02)


class ScriptedModel(nn.Module):
    """Control-flow test double. All matching/loss math is real."""
    def __init__(self, fault=None):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor([
            [.13,0.,0.,1.,0.,0.,0.,1.,0.,.2,-.2,-3.],
            [.9,.1,0.,1.,0.,0.,0.,1.,0.,.4,-.4,-3.3],
            [0.,0.,0.,1.,0.,0.,0.,1.,0.,.2,-.2,-3.],
        ]))
        self.logits = nn.Parameter(torch.tensor([3.,-.4,-2.]))
        self.fault = fault
        self.calls, self.previous, self.outputs = [],[],[]
        self.memory = object()

    def encode(self, points, mask):
        self.calls.append("encode")
        return self.memory

    def init_decode_state(self, memory):
        if memory is not self.memory:
            raise AssertionError("wrong memory")
        self.calls.append("init")
        return 0

    def decode_step(self, memory, state, prev_plate=None):
        if memory is not self.memory:
            raise AssertionError("wrong memory")
        self.calls.append(state)
        self.previous.append(prev_plate)
        raw = self.raw[state:state+1]
        logit = self.logits[state:state+1]
        if prev_plate is not None:
            raw = torch.cat((raw[:,:3]+.2*prev_plate.center,raw[:,3:]),dim=-1)
            logit = logit + .1*prev_plate.center[:,0]
        plate = parameterize_plate(raw,1e-6)
        if state == 2:  # intentionally bad unused terminal candidate
            raw = torch.full_like(raw,float("nan"))
            plate = parameterize_plate(raw,1e-6)
        if self.fault == (state,"raw"):
            raw = torch.full_like(raw,float("inf"))
        if self.fault == (state,"plate"):
            plate = Plate(torch.full_like(plate.center,float("inf")),
                          plate.rotation,plate.extent,plate.thickness)
        if self.fault == (state,"eos"):
            logit = torch.full_like(logit,float("nan"))
        out = DecodeOutput(raw,plate,logit)
        self.outputs.append(out)
        return out,state+1


class TestTrainingSequence(unittest.TestCase):
    def inputs(self):
        return torch.zeros(1,3,3),torch.ones(1,3,dtype=torch.bool),axis_plates([0.,1.])

    def test_own_predictions_terminal_exclusion_and_only_objective(self):
        m = ScriptedModel()
        x,mask,target = self.inputs()
        result = sample_training_loss(m,x,mask,target,amp="fp32",h0=H0,effective_loss=LOSS)
        self.assertEqual(m.calls,["encode","init",0,1,2])
        self.assertIsNone(m.previous[0])
        for t in (1,2):
            self.assertIs(m.previous[t],m.outputs[t-1].plate)
        self.assertGreater(m.outputs[0].eos_logits.item(),0)  # early EOS ignored
        self.assertTrue(torch.isnan(m.outputs[-1].geometry_raw).all())
        p = Plate(*(torch.cat([getattr(o.plate,k) for o in m.outputs[:2]])
                    for k in target.as_dict()))
        matrix = brute_matrix(p,target,LOSS["smooth_l1_beta"],H0,LOSS["thickness_weight"])
        plate = min(matrix[0,0]+matrix[1,1],matrix[0,1]+matrix[1,0])/2
        logits = torch.cat([o.eos_logits for o in m.outputs])
        eos = .5*(F.softplus(logits[:2]).mean()+F.softplus(-logits[-1]))
        torch.testing.assert_close(result.loss,LOSS["plate"]*plate+LOSS["eos"]*eos)
        metrics = result.metrics
        torch.testing.assert_close(metrics["loss_plate"],plate)
        torch.testing.assert_close(metrics["loss_eos"],eos)
        torch.testing.assert_close(metrics["corner_loss"]+metrics["weighted_thickness_loss"],plate)
        self.assertEqual(metrics["add_accuracy"].item(),.5)
        self.assertEqual(metrics["eos_accuracy"].item(),0.)
        self.assertTrue(all(x.dtype==torch.float32 and x.ndim==0 and not x.requires_grad
                            for x in metrics.values()))
        # Last EOS alone must still depend on the very first generated plate.
        g, = torch.autograd.grad(F.softplus(-logits[-1]),m.raw,retain_graph=True)
        self.assertGreater(g[0,:3].abs().sum().item(),0)
        result.loss.backward()
        self.assertTrue(torch.isfinite(m.raw.grad).all())
        self.assertTrue(torch.isfinite(m.logits.grad).all())
        self.assertEqual(m.raw.grad[2].abs().sum().item(),0.)

    def test_nonfinite_and_no_gradient_are_not_silent(self):
        x,mask,target = self.inputs()
        for fault in ((0,"raw"),(1,"plate"),(0,"eos"),(2,"eos")):
            with self.subTest(fault=fault):
                with self.assertRaisesRegex(FloatingPointError,"non-finite ADD geometry or EOS"):
                    sample_training_loss(ScriptedModel(fault),x,mask,target,
                                         amp="fp32",h0=H0,effective_loss=LOSS)
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError,"no gradient path"):
            sample_training_loss(ScriptedModel(),x,mask,target,amp="fp32",h0=H0,effective_loss=LOSS)
        huge = dict(LOSS,plate=1e40)
        with self.assertRaisesRegex(ValueError,"effective loss.plate.*FP32"):
            sample_training_loss(ScriptedModel(),x,mask,target,amp="fp32",h0=H0,effective_loss=huge)

    def test_prediction_metadata_and_unused_terminal_geometry(self):
        x, mask, target = self.inputs()
        for field in ("geometry_raw", "plate", "eos_logits"):
            with self.subTest(field=field):
                model = ScriptedModel()
                step = model.decode_step
                def bad_metadata(*args, **kwargs):
                    out, state = step(*args, **kwargs)
                    if state == 1:
                        if field == "geometry_raw":
                            out = out._replace(geometry_raw=out.geometry_raw.double())
                        elif field == "plate":
                            p = out.plate
                            out = out._replace(plate=Plate(p.center, p.rotation,
                                                          p.extent[:, :1], p.thickness))
                        else:
                            out = out._replace(eos_logits=out.eos_logits.double())
                    return out, state
                with patch.object(model, "decode_step", side_effect=bad_metadata):
                    with self.assertRaises(ValueError):
                        sample_training_loss(model, x, mask, target, amp="fp32",
                                             h0=H0, effective_loss=LOSS)

        model = ScriptedModel()
        step = model.decode_step
        def unused_terminal(*args, **kwargs):
            out, state = step(*args, **kwargs)
            if state == 3:
                out = out._replace(geometry_raw=None, plate=None)
            return out, state
        with patch.object(model, "decode_step", side_effect=unused_terminal):
            result = sample_training_loss(model, x, mask, target, amp="fp32",
                                          h0=H0, effective_loss=LOSS)
        result.loss.backward()
        self.assertTrue(torch.isfinite(model.raw.grad).all())
        self.assertEqual(model.raw.grad[-1].abs().sum().item(), 0.)

    def test_backward_adapter_unscaled_sample_and_identity(self):
        x,mask,target = self.inputs()
        sample = dict(points=x[0],point_mask=mask[0],target_plates=target.as_dict(),
                      sample_index=7,sample_id="test_pair")
        a,b = ScriptedModel(),ScriptedModel()
        expected = sample_training_loss(a,x,mask,target,amp="fp32",h0=H0,effective_loss=LOSS)
        expected.loss.backward()
        for _ in range(2):
            metrics = backward_training_sample(b,sample,device="cpu",amp="fp32",
                                               h0=H0,effective_loss=LOSS)
            # The test double uses explicit state, not calls, to select outputs.
            torch.testing.assert_close(metrics["loss"],expected.loss.detach())
        torch.testing.assert_close(b.raw.grad,2*a.raw.grad)
        torch.testing.assert_close(b.logits.grad,2*a.logits.grad)
        with self.assertRaises(FloatingPointError) as caught:
            backward_training_sample(ScriptedModel((0,"raw")),sample,device="cpu",
                                     amp="fp32",h0=H0,effective_loss=LOSS)
        self.assertIn("sample_id='test_pair'",caught.exception.__notes__[0])


class TestRealSampleSupervision(unittest.TestCase):



    def _sample(self, device, amp, cp):
        torch.manual_seed(419)
        cfg = load_training_config(ROOT/"configs/smoke.yaml")
        # Stage-resolved loss must reach both matching and differentiable
        # recompute. Exercise a non-default multiplier without editing YAML.
        cfg["train"]["stages"][0]["train"] = {
            "loss_scale":{"plate":1.4,"eos":2.1},
            "smooth_l1_beta_multiplier":1.7}
        stage = resolve_stages(cfg)[0]
        eff = stage.effective_loss
        self.assertAlmostEqual(eff["smooth_l1_beta"],cfg["loss"]["smooth_l1_beta"]*1.7)
        self.assertAlmostEqual(eff["plate"],cfg["loss"]["plate"]*1.4)
        self.assertAlmostEqual(eff["eos"],cfg["loss"]["eos"]*2.1)
        seed = derive_seed(cfg["train"]["seed"],"space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            dataset = PlateDataset(index,cfg["data"]["num_points"],
                                   cfg["data"]["sampling"]["grid_resolution"],seed)
            sample = dataset[1]  # two real reference plates from bundled fixture
        self.assertEqual(sample["target_plates"]["center"].shape[0],2)
        m = RGFormer(cfg["model"],cfg["geometry"]).to(device).train()
        m.initialize_for_training(h0)
        m.set_runtime(sampling_seed=seed,grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                      compute=cfg["compute"],
                      checkpoint=dict.fromkeys(("encoder","structure","decoder"),cp))
        seen = []
        # Capture the actual predicted raw geometry solely to check that
        # formal losses (not diagnostic auxiliary losses) backpropagate.
        def capture(_module,_input,out):
            out.geometry_raw.retain_grad()
            seen.append(out.geometry_raw)
        handle = m.prediction_heads.register_forward_hook(capture)
        try:
            metrics = backward_training_sample(m,sample,device=device,amp=amp,h0=h0,
                                               effective_loss=eff,non_blocking=True)
        finally:
            handle.remove()
        self.assertEqual(len(seen),3)
        self.assertTrue(all(torch.isfinite(v) and v.dtype==torch.float32 and not v.requires_grad
                            for v in metrics.values()))
        torch.testing.assert_close(metrics["loss"],
            eff["plate"]*metrics["loss_plate"]+eff["eos"]*metrics["loss_eos"])
        for p in seen[:2]:
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(),0.)
        self.assertIsNone(seen[-1].grad)
        for name,module in m.parameter_modules():
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(grads,name)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads),name)
            self.assertTrue(any(g.abs().sum()>0 for g in grads),name)
        u = m.structure_encoder.layers[-1].reference_update.last.weight
        self.assertIsNotNone(u.grad)
        self.assertGreater(u.grad.abs().sum().item(),0.)




    def test_real_tiny_stage_mean_thickness_vjp_reaches_head(self):
        """Actual two ADDs + terminal EOS, not a replacement loss/model."""
        from rgformer.geometry import stack_plates

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index, cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"], seed)[1]
        h0, beta = (float(torch.tensor(v)) for v in (h0, .02))
        stage, tw = 2.**-149, 2.**100
        effective = dict(plate=stage, eos=1e-30, smooth_l1_beta=beta,
                         thickness_weight=tw)
        points, mask = sample["points"][None], sample["point_mask"][None]
        for amp, cp in (("fp32", False), ("bf16", True)):
            with self.subTest(amp=amp, checkpoint=cp):
                torch.manual_seed(141)
                model = RGFormer(cfg["model"], cfg["geometry"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(sampling_seed=seed,
                    grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                    compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), cp))
                heads = model.prediction_heads
                # Isolate the actual thickness-head VJP from other head
                # feedback, while executing the full own-history network.
                with torch.no_grad():
                    for name in ("center", "rotation", "extent", "thickness", "eos"):
                        getattr(heads, name).last.weight.zero_()
                rng = torch.random.get_rng_state()
                with torch.no_grad(), torch.autocast(
                        "cpu", dtype=torch.bfloat16, enabled=amp == "bf16"):
                    memory = model.encode(points, mask)
                    state = model.init_decode_state(memory)
                    prev, plates = None, []
                    for _ in range(2):
                        out, state = model.decode_step(memory, state, prev_plate=prev)
                        prev = out.plate
                        plates.append(prev)
                    baseline = stack_plates(plates)
                del memory, state, out, prev, plates
                target_h = baseline.thickness + h0 * torch.tensor([[.01], [.25]])
                target = Plate(baseline.center, baseline.rotation, baseline.extent, target_h)
                ratio = (target_h.double() - baseline.thickness.double()).abs() / h0
                radial = torch.where(ratio < beta, ratio.square() / (2*beta),
                                     ratio - beta/2)
                expected_loss = (radial.mean() * tw * stage).float()
                expected_g = (-stage * tw / (2*h0)
                              * (ratio / beta).clamp_max(1.)).float()
                self.assertTrue(expected_g.ne(0.).all())
                self.assertEqual(torch.tensor(stage).div(2).item(), 0.)
                torch.random.set_rng_state(rng)
                seen = []
                def capture(_module, _args, output):
                    output.plate.thickness.retain_grad()
                    seen.append(output)
                handle = heads.register_forward_hook(capture)
                try:
                    result = sample_training_loss(model, points, mask, target,
                        amp=amp, h0=h0, effective_loss=effective)
                    self.assertEqual(len(seen), 3)
                    torch.testing.assert_close(result.loss,
                        expected_loss + result.metrics["loss_eos"] * effective["eos"],
                        rtol=4e-6, atol=0.)
                    result.loss.backward()
                    actual_g = torch.cat([out.plate.thickness.grad for out in seen[:2]])
                    torch.testing.assert_close(actual_g.sort(dim=0).values,
                        expected_g.sort(dim=0).values, rtol=4e-6, atol=0.)
                    self.assertIsNone(seen[2].plate.thickness.grad)
                    raw = seen[0].geometry_raw.detach()[0, -1].double()
                    slope = 1. if raw > 20 else torch.sigmoid(raw)
                    expected_bias = (expected_g.double().sum() * slope).float()
                    torch.testing.assert_close(heads.thickness.last.bias.grad[0],
                                               expected_bias, rtol=4e-6, atol=0.)
                    self.assertTrue(torch.isfinite(heads.thickness.last.weight.grad).all())
                    self.assertTrue(heads.thickness.last.weight.grad.ne(0.).any())
                finally:
                    handle.remove()

    def test_real_stage_weight_recovers_zero_stored_thickness(self):
        """Actual FP32/BF16 N+1: tiny thickness penalty reaches the head."""
        from rgformer.geometry import stack_plates

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        u = 2. ** -149
        beta = float(torch.tensor(.02))
        weight = 2. ** 100
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index, cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"], seed)[1]
        points, mask = sample["points"][None], sample["point_mask"][None]
        h0 = float(torch.tensor(h0))
        effective = dict(plate=weight, eos=1e-30, smooth_l1_beta=beta,
                         thickness_weight=u)
        for amp, cp in (("fp32", False), ("bf16", True)):
            with self.subTest(amp=amp, checkpoint=cp):
                torch.manual_seed(140)
                model = RGFormer(cfg["model"], cfg["geometry"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(sampling_seed=seed,
                    grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                    compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), cp))
                heads = model.prediction_heads
                # Deterministic geometry for actual own-history steps, not
                # a mock loss or replacement model. Keep EOS live.
                with torch.no_grad():
                    for name in ("center", "rotation", "extent", "thickness"):
                        getattr(heads, name).last.weight.zero_()
                rng = torch.random.get_rng_state()
                with torch.no_grad(), torch.autocast(
                        "cpu", dtype=torch.bfloat16, enabled=amp == "bf16"):
                    memory = model.encode(points, mask)
                    state = model.init_decode_state(memory)
                    prev, plates = None, []
                    for _ in range(2):
                        out, state = model.decode_step(memory, state, prev_plate=prev)
                        prev = out.plate
                        plates.append(prev)
                    baseline = stack_plates(plates)
                del memory, state, out, prev, plates
                # One quadratic and one linear cost; both round to zero
                # at the stored FP32 thickness weight, before stage scaling.
                target_h = baseline.thickness + h0 * torch.tensor([[.01], [.25]])
                target = Plate(baseline.center, baseline.rotation, baseline.extent, target_h)
                ratio = ((target_h.double() - baseline.thickness.double()).abs() / h0)
                radial = torch.where(ratio < beta, ratio.square() / (2*beta),
                                     ratio - beta/2)
                expected = (radial.mean() * u * weight).float()
                self.assertGreater(expected.item(), 0.)
                self.assertTrue((radial * u).float().eq(0.).all())
                matrix = plate_cost_matrix(baseline, target, beta, h0, u)
                self.assertTrue(matrix.eq(0.).all())
                expected_g = (-u * weight / (2*h0) * (ratio / beta).clamp_max(1.)).float()
                torch.random.set_rng_state(rng)
                seen = []
                def capture(_module, _args, output):
                    output.plate.thickness.retain_grad()
                    seen.append(output)
                handle = heads.register_forward_hook(capture)
                try:
                    result = sample_training_loss(model, points, mask, target,
                        amp=amp, h0=h0, effective_loss=effective)
                    self.assertEqual(len(seen), 3)
                    self.assertEqual(result.metrics["loss_plate"].item(), 0.)
                    self.assertEqual(result.metrics["weighted_thickness_loss"].item(), 0.)
                    torch.testing.assert_close(result.loss,
                        expected + result.metrics["loss_eos"] * effective["eos"],
                        rtol=4e-6, atol=0.)
                    result.loss.backward()
                    actual_g = torch.cat([out.plate.thickness.grad for out in seen[:2]])
                    # Hungarian retains its original zero-cost tie rule.
                    # Compare the multiset plus the full shared-head VJP.
                    torch.testing.assert_close(actual_g.sort(dim=0).values,
                        expected_g.sort(dim=0).values, rtol=4e-6, atol=0.)
                    raw = seen[0].geometry_raw.detach()[0, -1].double()
                    slope = 1. if raw > 20. else torch.sigmoid(raw)
                    expected_bias = (expected_g.double().sum() * slope).float()
                    torch.testing.assert_close(heads.thickness.last.bias.grad[0],
                                               expected_bias, rtol=4e-6, atol=0.)
                    self.assertTrue(torch.isfinite(heads.thickness.last.weight.grad).all())
                    self.assertTrue((heads.thickness.last.weight.grad != 0.).any())
                finally:
                    handle.remove()




    def test_real_narrow_rotated_width_residual_reaches_prediction_head(self):
        """Actual N+1 supervision, including BF16 decoder checkpoint."""
        from rgformer.geometry import midplane_corners, size_initial_bias, stack_plates

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        effective = dict(plate=1., eos=1e-30, smooth_l1_beta=.01,
                         thickness_weight=0.)
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index, cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"], seed)[1]
        points, mask = sample["points"][None], sample["point_mask"][None]
        beta = float(torch.tensor(effective["smooth_l1_beta"]))
        for amp, cp in (("fp32", False), ("bf16", True)):
            with self.subTest(amp=amp, checkpoint=cp):
                torch.manual_seed(136)
                model = RGFormer(cfg["model"], cfg["geometry"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(sampling_seed=seed,
                    grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                    compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), cp))
                heads = model.prediction_heads
                with torch.no_grad():
                    for name in ("center", "rotation", "extent", "thickness"):
                        getattr(heads, name).last.weight.zero_()
                    heads.center.last.bias.zero_()
                    heads.rotation.last.bias.copy_(torch.tensor([1., 1., 0., -1., 1., 0.]))
                    heads.extent.last.bias.copy_(size_initial_bias(
                        torch.tensor([1., 1e-5]), heads.size_floor))
                rng = torch.random.get_rng_state()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp == "bf16"):
                    memory = model.encode(points, mask)
                    state = model.init_decode_state(memory)
                    prev = None
                    plates = []
                    for _ in range(2):
                        out, state = model.decode_step(memory, state, prev_plate=prev)
                        prev = out.plate
                        plates.append(Plate(*(v.detach() for v in prev.as_dict().values())))
                del memory, state, out, prev
                baseline = stack_plates(plates)
                target_extent = baseline.extent.clone()
                target_extent[0, 1] = torch.nextafter(target_extent[0, 1],
                                                       torch.tensor(torch.inf))
                target = Plate(baseline.center, baseline.rotation, target_extent,
                               baseline.thickness)
                self.assertTrue(torch.equal(midplane_corners(baseline, relative=True),
                                            midplane_corners(target, relative=True)))
                dw = (baseline.extent[0, 1].double() - target_extent[0, 1].double())
                v2 = baseline.rotation[0, :, 1].double().square().sum()
                expected = (dw.square() * v2 / (16 * beta)).float()
                expected_width_vjp = (dw * v2 / (8 * beta)).float()
                torch.random.set_rng_state(rng)
                seen = []

                def capture(_module, _args, output):
                    output.plate.extent.retain_grad()
                    seen.append(output.plate.extent)

                handle = heads.register_forward_hook(capture)
                try:
                    result = sample_training_loss(model, points, mask, target,
                        amp=amp, h0=h0, effective_loss=effective)
                    self.assertEqual(len(seen), 3)
                    self.assertGreater(result.metrics["loss_plate"].item(), 0.)
                    torch.testing.assert_close(result.metrics["loss_plate"], expected,
                                               rtol=3e-6, atol=0.)
                    torch.testing.assert_close(result.loss,
                        expected + result.metrics["loss_eos"] * effective["eos"],
                        rtol=3e-6, atol=0.)
                    result.loss.backward()
                    # Equal predictions can match either target, but the
                    # two ADD width VJPs must sum to the same exact mean.
                    grad = seen[0].grad[0, 1] + seen[1].grad[0, 1]
                    torch.testing.assert_close(grad, expected_width_vjp,
                                               rtol=3e-6, atol=0.)
                    self.assertTrue(torch.isfinite(heads.extent.last.weight.grad).all())
                    self.assertLess(heads.extent.last.bias.grad[1].item(), 0.)
                finally:
                    handle.remove()




    def test_checkpoint_reverse_real_sample(self):
        """One genuine multi-plate objective with and without rematerialization."""
        from copy import deepcopy
        from rgformer.optimization import apply_stage_freeze

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index, cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"], seed)[1]
        points, mask = sample["points"][None], sample["point_mask"][None]
        target = Plate.from_mapping(sample["target_plates"])
        self.assertEqual(target.center.shape[0], 2)
        cfg["model"]["decoder"]["dropout"] = .12
        cfg["model"]["prediction_heads"]["dropout"] = .1
        for amp, freeze_decoder in (("fp32", True), ("bf16", False)):
            with self.subTest(amp=amp, freeze_decoder=freeze_decoder):
                torch.manual_seed(35301)
                base = RGFormer(cfg["model"], cfg["geometry"]).train()
                base.initialize_for_training(h0)
                with torch.no_grad():
                    for head in (base.prediction_heads.center, base.prediction_heads.rotation,
                                 base.prediction_heads.extent, base.prediction_heads.thickness,
                                 base.prediction_heads.eos):
                        head.last.weight.normal_(std=.01)
                apply_stage_freeze(base, ["decoder"] if freeze_decoder else [])
                results = []
                for requested in (False, True):
                    model = deepcopy(base)
                    model.set_runtime(sampling_seed=seed,
                        grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                        compute=dict(cfg["compute"], attention_query_chunk=4),
                        checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), requested))
                    torch.manual_seed(35302)
                    result = sample_training_loss(model, points, mask, target,
                        amp=amp, h0=h0, effective_loss=cfg["loss"])
                    self.assertEqual(result.loss.dtype, torch.float32)
                    self.assertFalse(torch.is_autocast_enabled(points.device.type))
                    rng = torch.get_rng_state().clone()
                    result.loss.backward()
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    grads = {name: p.grad for name, p in model.named_parameters()}
                    self.assertTrue(all(g is None or torch.isfinite(g).all() for g in grads.values()))
                    for prefix in ("encoder.", "structure_encoder."):
                        self.assertTrue(any(g is not None and g.ne(0).any()
                            for name, g in grads.items() if name.startswith(prefix)))
                    if freeze_decoder:
                        self.assertTrue(all(p.grad is None for p in model.decoder.parameters()))
                    results.append((result.loss.detach(), grads, rng))
                torch.testing.assert_close(results[0][0], results[1][0])
                self.assertTrue(torch.equal(results[0][2], results[1][2]))
                for name, g in results[0][1].items():
                    other = results[1][1][name]
                    self.assertEqual(g is None, other is None, name)
                    if g is not None:
                        torch.testing.assert_close(g, other, rtol=2e-2 if amp == "bf16" else 8e-4,
                                                   atol=2e-5 if amp == "bf16" else 8e-6, msg=name)

    def test_real_attention_parameter_forward_ad_reaches_sample_objective(self):
        """EC-227: true Encoder and history attention parameter directions.

        The same sample uses one encode, two accepted own predictions, and
        the terminal EOS step. A live V direction must pass the fixed
        memory/caches, downstream geometry heads, matching, and sample loss.
        """
        from torch.autograd import forward_ad as ad

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index, cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"], seed)[1]
        points, mask = sample["points"][None], sample["point_mask"][None]
        target = Plate.from_mapping(sample["target_plates"])
        for amp in ("fp32", "bf16"):
            for source in ("encoder", "history"):
                with self.subTest(amp=amp, source=source):
                    torch.manual_seed(227)
                    model = RGFormer(cfg["model"], cfg["geometry"]).train()
                    model.initialize_for_training(h0)
                    model.set_runtime(sampling_seed=seed,
                        grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                        compute=cfg["compute"],
                        checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), False))
                    # A trained-like nonzero output projection exposes the
                    # attention direction beyond the fresh-head initializer.
                    with torch.no_grad():
                        for head in (model.prediction_heads.center, model.prediction_heads.rotation,
                                     model.prediction_heads.extent, model.prediction_heads.thickness,
                                     model.prediction_heads.eos):
                            head.last.weight.normal_(std=.01)
                    layer = (model.encoder.stages[0].blocks[0].attention.v if source == "encoder"
                             else model.decoder.layers[0].self_attention.v)
                    original = layer.weight
                    direction = torch.randn_like(original) * .1
                    seen = []
                    handle = model.prediction_heads.register_forward_hook(
                        lambda _module, _args, out: seen.append(out))
                    try:
                        with ad.dual_level():
                            layer._parameters["weight"] = ad.make_dual(original, direction)
                            try:
                                result = sample_training_loss(model, points, mask, target,
                                    amp=amp, h0=h0, effective_loss=cfg["loss"])
                            finally:
                                layer._parameters["weight"] = original
                            self.assertEqual(len(seen), 3)
                            for out in seen:
                                for field in (out.geometry_raw, out.eos_logits):
                                    d = ad.unpack_dual(field).tangent
                                    self.assertIsNotNone(d)
                                    self.assertTrue(torch.isfinite(d).all())
                                    self.assertTrue(d.ne(0.).any())
                            primal, tangent = ad.unpack_dual(result.loss)
                            self.assertIsNotNone(tangent)
                            self.assertTrue(torch.isfinite(tangent))
                            self.assertNotEqual(tangent.item(), 0.)
                            for metric in result.metrics.values():
                                self.assertIsNone(ad.unpack_dual(metric).tangent)
                                self.assertFalse(metric.requires_grad)
                            grad, = torch.autograd.grad(primal, original)
                            self.assertTrue(torch.isfinite(grad).all())
                            reference = (grad * direction).sum()
                            torch.testing.assert_close(tangent, reference,
                                rtol=.06 if amp == "bf16" else 2e-4, atol=1e-10)
                    finally:
                        handle.remove()

    def test_real_joint_plate_eos_forward_ad_reaches_sample_objective(self):
        """EC-225: actual two-ADD/one-EOS model with both physical directions."""
        from torch.autograd import forward_ad as ad
        from rgformer.geometry import stack_plates

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index,cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"],seed)[1]
        points,mask = sample["points"][None],sample["point_mask"][None]
        target = Plate.from_mapping(sample["target_plates"])
        dc = torch.tensor([[.25,-.5,1.],[-.1,.2,-.3]])*32.
        de = torch.tensor([[.1,-.2],[.4,.1]])*32.
        dh = torch.tensor([[.05],[-.025]])*32.
        for amp,lp,le in (("fp32",1.7,.23),("bf16",5*2.**-149,7*2.**-149)):
            with self.subTest(amp=amp,lp=lp,le=le):
                torch.manual_seed(142)
                model = RGFormer(cfg["model"],cfg["geometry"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(sampling_seed=seed,
                    grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                    compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder","structure","decoder"),False))
                last = model.prediction_heads.eos.last
                with torch.no_grad():
                    last.weight.zero_()
                    last.bias.fill_(1.25)
                original = last.bias
                dl = torch.full_like(original,8.)
                effective = dict(LOSS,plate=lp,eos=le)
                seen = []
                handle = model.prediction_heads.register_forward_hook(
                    lambda _module,_args,out: seen.append(out))
                try:
                    with ad.dual_level():
                        q = Plate(ad.make_dual(target.center,dc),target.rotation,
                                  ad.make_dual(target.extent,de),
                                  ad.make_dual(target.thickness,dh))
                        last._parameters["bias"] = ad.make_dual(original,dl)
                        try:
                            result = sample_training_loss(model,points,mask,q,
                                amp=amp,h0=h0,effective_loss=effective)
                        finally:
                            last._parameters["bias"] = original
                        self.assertEqual(len(seen),3)
                        pred = stack_plates([out.plate for out in seen[:2]])
                        beta,tw = effective["smooth_l1_beta"],effective["thickness_weight"]
                        match = match_plate_set(pred,target,beta,h0,tw)
                        p64 = Plate(*(v.detach().double() for v in pred.as_dict().values()))
                        c64 = target.center.double().requires_grad_()
                        e64 = target.extent.double().requires_grad_()
                        h64 = target.thickness.double().requires_grad_()
                        q64 = Plate(c64,target.rotation.double(),e64,h64)
                        b,hh,w = (float(torch.tensor(v)) for v in (beta,h0,tw))
                        reference = torch.stack([direct_pair(p64,q64,i,j,b,hh,w)
                            for i,j in zip(match.row_indices.tolist(),match.col_indices.tolist())]).mean()
                        gc,ge,gh = torch.autograd.grad(reference,(c64,e64,h64))
                        geom = ((gc*dc.double()).sum()+(ge*de.double()).sum()
                                +(gh*dh.double()).sum())*float(torch.tensor(lp))
                        xs,ds = zip(*(ad.unpack_dual(out.eos_logits) for out in seen))
                        xs = torch.cat(xs).detach().double()
                        ds = torch.cat(ds).detach().double()
                        eos = float(torch.tensor(le))*.5*((xs[:-1].sigmoid()*ds[:-1]).mean()
                               -(-xs[-1]).sigmoid()*ds[-1])
                        expected = (geom+eos).float()
                        primal,tangent = ad.unpack_dual(result.loss)
                        torch.testing.assert_close(tangent,expected,rtol=5e-6,atol=0.)
                        self.assertNotEqual(tangent.item(),0.)
                        for metric in result.metrics.values():
                            self.assertIsNone(ad.unpack_dual(metric).tangent)
                            self.assertFalse(metric.requires_grad)
                        primal.backward()
                        for head in (model.prediction_heads.center,model.prediction_heads.thickness,
                                     model.prediction_heads.eos):
                            self.assertIsNotNone(head.last.bias.grad)
                            self.assertTrue(torch.isfinite(head.last.bias.grad).all())
                            if lp>1.:
                                self.assertTrue(head.last.bias.grad.ne(0.).any())
                finally:
                    handle.remove()

    def test_real_target_joint_plate_forward_ad_reaches_sample_objective(self):
        """EC-224: combined reference geometry JVP through actual N+1 loss."""
        from torch.autograd import forward_ad as ad
        from rgformer.geometry import stack_plates

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index,cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"],seed)[1]
        points,mask = sample["points"][None],sample["point_mask"][None]
        target = Plate.from_mapping(sample["target_plates"])
        dc = torch.tensor([[.25,-.5,1.],[-.1,.2,-.3]]) * 32.
        de = torch.tensor([[.1,-.2],[.4,.1]]) * 32.
        dh = torch.tensor([[.05],[-.025]]) * 32.
        for amp,stage in (("fp32",1.7),("bf16",5*2.**-149)):
            with self.subTest(amp=amp,stage=stage):
                torch.manual_seed(142)
                model = RGFormer(cfg["model"],cfg["geometry"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(sampling_seed=seed,
                    grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                    compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder","structure","decoder"),False))
                effective = dict(LOSS,plate=stage)
                seen = []
                handle = model.prediction_heads.register_forward_hook(
                    lambda _module,_args,out: seen.append(out))
                try:
                    with ad.dual_level():
                        q = Plate(ad.make_dual(target.center,dc),target.rotation,
                                  ad.make_dual(target.extent,de),
                                  ad.make_dual(target.thickness,dh))
                        result = sample_training_loss(model,points,mask,q,
                            amp=amp,h0=h0,effective_loss=effective)
                        self.assertEqual(len(seen),3)
                        pred = stack_plates([out.plate for out in seen[:2]])
                        beta,tw = effective["smooth_l1_beta"],effective["thickness_weight"]
                        match = match_plate_set(pred,target,beta,h0,tw)
                        p64 = Plate(*(v.detach().double() for v in pred.as_dict().values()))
                        c64 = target.center.double().requires_grad_()
                        e64 = target.extent.double().requires_grad_()
                        h64 = target.thickness.double().requires_grad_()
                        q64 = Plate(c64,target.rotation.double(),e64,h64)
                        b,hh,w = (float(torch.tensor(v)) for v in (beta,h0,tw))
                        reference = torch.stack([direct_pair(p64,q64,i,j,b,hh,w)
                            for i,j in zip(match.row_indices.tolist(),match.col_indices.tolist())]).mean()
                        gc,ge,gh = torch.autograd.grad(reference,(c64,e64,h64))
                        expected = (((gc*dc.double()).sum()+(ge*de.double()).sum()
                                     +(gh*dh.double()).sum())*float(torch.tensor(stage))).float()
                        primal,tangent = ad.unpack_dual(result.loss)
                        torch.testing.assert_close(tangent,expected,rtol=5e-6,atol=0.)
                        self.assertNotEqual(tangent.item(),0.)
                        for metric in result.metrics.values():
                            self.assertIsNone(ad.unpack_dual(metric).tangent)
                            self.assertFalse(metric.requires_grad)
                        primal.backward()
                        for head in (model.prediction_heads.center,model.prediction_heads.thickness,
                                     model.prediction_heads.eos):
                            self.assertIsNotNone(head.last.bias.grad)
                            self.assertTrue(torch.isfinite(head.last.bias.grad).all())
                            if stage>1.:
                                self.assertTrue(head.last.bias.grad.ne(0.).any())
                finally:
                    handle.remove()

    def test_real_target_corner_forward_ad_reaches_sample_objective(self):
        """EC-223: actual two-plate N+1 loss, reference center/extent direction."""
        from torch.autograd import forward_ad as ad
        from rgformer.geometry import stack_plates

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index,cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"],seed)[1]
        points,mask = sample["points"][None],sample["point_mask"][None]
        target = Plate.from_mapping(sample["target_plates"])
        dc = torch.tensor([[.25,-.5,1.],[-.1,.2,-.3]]) * 32.
        de = torch.tensor([[.1,-.2],[.4,.1]]) * 32.
        for amp,stage in (("fp32",1.7),("bf16",5*2.**-149)):
            with self.subTest(amp=amp,stage=stage):
                torch.manual_seed(142)
                model = RGFormer(cfg["model"],cfg["geometry"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(sampling_seed=seed,
                    grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                    compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder","structure","decoder"),False))
                effective = dict(LOSS,plate=stage)
                seen = []
                handle = model.prediction_heads.register_forward_hook(
                    lambda _module,_args,out: seen.append(out))
                try:
                    with ad.dual_level():
                        q = Plate(ad.make_dual(target.center,dc),target.rotation,
                                  ad.make_dual(target.extent,de),target.thickness)
                        result = sample_training_loss(model,points,mask,q,
                            amp=amp,h0=h0,effective_loss=effective)
                        self.assertEqual(len(seen),3)
                        pred = stack_plates([out.plate for out in seen[:2]])
                        beta = effective["smooth_l1_beta"]
                        match = match_plate_set(pred,target,beta,h0,effective["thickness_weight"])
                        p64 = Plate(*(v.detach().double() for v in pred.as_dict().values()))
                        c64 = target.center.double().requires_grad_()
                        e64 = target.extent.double().requires_grad_()
                        q64 = Plate(c64,target.rotation.double(),e64,target.thickness.double())
                        b64 = float(torch.tensor(beta))
                        reference = torch.stack([direct_pair(p64,q64,i,j,b64,1.,0.)
                            for i,j in zip(match.row_indices.tolist(),match.col_indices.tolist())]).mean()
                        gc,ge = torch.autograd.grad(reference,(c64,e64))
                        expected = (((gc*dc.double()).sum()+(ge*de.double()).sum())
                                    *float(torch.tensor(stage))).float()
                        primal,tangent = ad.unpack_dual(result.loss)
                        torch.testing.assert_close(tangent,expected,rtol=5e-6,atol=0.)
                        self.assertNotEqual(tangent.item(),0.)
                        for metric in result.metrics.values():
                            self.assertIsNone(ad.unpack_dual(metric).tangent)
                            self.assertFalse(metric.requires_grad)
                        primal.backward()
                        for head in (model.prediction_heads.center,model.prediction_heads.eos):
                            self.assertIsNotNone(head.last.bias.grad)
                            self.assertTrue(torch.isfinite(head.last.bias.grad).all())
                        if stage>1.:
                            self.assertTrue(model.prediction_heads.center.last.bias.grad.ne(0.).any())
                finally:
                    handle.remove()

    def test_real_target_thickness_forward_ad_reaches_sample_objective(self):
        """EC-222: actual N+1 model, reference thickness-only direction."""
        from torch.autograd import forward_ad as ad
        from rgformer.geometry import stack_plates

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index, cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"], seed)[1]
        points, mask = sample["points"][None], sample["point_mask"][None]
        target = Plate.from_mapping(sample["target_plates"])
        self.assertEqual(target.center.shape[0],2)
        d = torch.tensor([[2.], [-.125]])
        for amp, stage, tw in (("fp32",1.7,.031),("bf16",5*2.**-149,2.**100)):
            with self.subTest(amp=amp,stage=stage):
                torch.manual_seed(142)
                model = RGFormer(cfg["model"],cfg["geometry"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(sampling_seed=seed,
                    grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                    compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder","structure","decoder"),False))
                effective = dict(LOSS,plate=stage,thickness_weight=tw)
                seen = []
                handle = model.prediction_heads.register_forward_hook(
                    lambda _module,_args,out: seen.append(out))
                try:
                    with ad.dual_level():
                        q = Plate(target.center,target.rotation,target.extent,
                                  ad.make_dual(target.thickness,d))
                        result = sample_training_loss(model,points,mask,q,
                            amp=amp,h0=h0,effective_loss=effective)
                        self.assertEqual(len(seen),3)
                        self.assertTrue(all(ad.unpack_dual(out.plate.thickness).tangent is None
                                            for out in seen))
                        pred = stack_plates([out.plate for out in seen[:2]])
                        beta = effective["smooth_l1_beta"]
                        match = match_plate_set(pred,target,beta,h0,tw)
                        delta = (pred.thickness.detach()[match.row_indices]
                                 - target.thickness[match.col_indices])[:,0].double()
                        beta32,h032,tw32,stage32 = (float(torch.tensor(v)) for v in
                                                   (beta,h0,tw,stage))
                        expected = (-d[match.col_indices,0].double()*delta.sign()
                                    *(delta.abs()/h032/beta32).clamp_max(1.)
                                    *tw32/h032).mean()*stage32
                        primal,tangent = ad.unpack_dual(result.loss)
                        torch.testing.assert_close(tangent,expected.float(),rtol=3e-6,atol=0.)
                        self.assertTrue(tangent.ne(0.))
                        for metric in result.metrics.values():
                            self.assertIsNone(ad.unpack_dual(metric).tangent)
                            self.assertFalse(metric.requires_grad)
                        primal.backward()
                        for head in (model.prediction_heads.thickness,model.prediction_heads.eos):
                            self.assertIsNotNone(head.last.bias.grad)
                            self.assertTrue(torch.isfinite(head.last.bias.grad).all())
                            self.assertTrue(head.last.bias.grad.ne(0.).any())
                finally:
                    handle.remove()


    def test_real_eos_forward_ad_reaches_sample_objective(self):
        """EC-221: an actual EOS-only parameter direction through N+1 steps."""
        from torch.autograd import forward_ad as ad

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index, cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"], seed)[1]
        points, mask = sample["points"][None], sample["point_mask"][None]
        target = Plate.from_mapping(sample["target_plates"])
        self.assertEqual(target.center.shape[0], 2)
        for amp, weight in (("fp32", .23), ("bf16", 5*2.**-149)):
            with self.subTest(amp=amp, weight=weight):
                torch.manual_seed(142)
                model = RGFormer(cfg["model"], cfg["geometry"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(sampling_seed=seed,
                    grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                    compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), False))
                last = model.prediction_heads.eos.last
                with torch.no_grad():
                    last.weight.zero_()
                    last.bias.fill_(1.25)
                original = last.bias
                direction = torch.full_like(original, 8.)
                effective = dict(LOSS, eos=weight)
                seen = []

                def capture(_module, _args, output):
                    primal, tangent = ad.unpack_dual(output.eos_logits)
                    self.assertEqual(primal.dtype, torch.float32)
                    self.assertIsNotNone(tangent)
                    torch.testing.assert_close(tangent, torch.full_like(tangent, 8.))
                    # EOS is not fed back into the geometry history.
                    self.assertIsNone(ad.unpack_dual(output.plate.center).tangent)
                    seen.append((primal, tangent))

                handle = model.prediction_heads.register_forward_hook(capture)
                try:
                    with ad.dual_level():
                        # Temporarily substitute only the actual EOS bias
                        # tensor, without altering its original parameter.
                        last._parameters["bias"] = ad.make_dual(original, direction)
                        try:
                            result = sample_training_loss(model, points, mask, target,
                                amp=amp, h0=h0, effective_loss=effective)
                        finally:
                            last._parameters["bias"] = original
                        self.assertEqual(len(seen), 3)
                        xs = torch.cat([a for a, _ in seen]).detach().double()
                        ds = torch.cat([b for _, b in seen]).detach().double()
                        expected = (float(original.new_tensor(weight)) * .5 *
                            ((xs[:-1].sigmoid()*ds[:-1]).mean()
                             - (-xs[-1]).sigmoid()*ds[-1])).float()
                        primal, actual = ad.unpack_dual(result.loss)
                        torch.testing.assert_close(actual, expected, rtol=4e-6, atol=0.)
                        self.assertTrue(actual.ne(0.))
                        self.assertIsNone(ad.unpack_dual(result.metrics["loss_eos"]).tangent)
                        # Reverse path still reaches both production heads.
                        primal.backward()
                        self.assertIsNotNone(original.grad)
                        self.assertTrue(torch.isfinite(original.grad).all())
                        self.assertTrue(model.prediction_heads.center.last.weight.grad.ne(0.).any())
                finally:
                    handle.remove()


    def test_real_subnormal_eos_group_vjp_reaches_fp32_head(self):
        """Actual two ADDs and one EOS, including BF16 head checkpointing."""
        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index, cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"], seed)[1]
        points, mask = sample["points"][None], sample["point_mask"][None]
        target = Plate.from_mapping(sample["target_plates"])
        self.assertEqual(target.center.shape[0], 2)
        u = 2.**-149
        effective = dict(LOSS, eos=5*u)
        for amp, cp in (("fp32", False), ("bf16", True)):
            with self.subTest(amp=amp, checkpoint=cp):
                torch.manual_seed(142)
                model = RGFormer(cfg["model"], cfg["geometry"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(sampling_seed=seed,
                    grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                    compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), cp))
                heads = model.prediction_heads
                last = heads.eos.last
                # Calibrate only the real final FP32 EOS affine map; zero
                # logits give exact binary slopes and no EOS-to-history
                # gradient that could obscure the direct head derivative.
                with torch.no_grad():
                    last.weight.zero_()
                    last.bias.zero_()
                seen = []
                def capture(_module, _args, output):
                    output.eos_logits.retain_grad()
                    seen.append(output.eos_logits)
                handle = heads.register_forward_hook(capture)
                try:
                    result = sample_training_loss(model, points, mask, target,
                        amp=amp, h0=h0, effective_loss=effective)
                    self.assertEqual(len(seen), 3)
                    actual = torch.cat(seen)
                    self.assertEqual(actual.dtype, torch.float32)
                    self.assertTrue(actual.eq(0.).all())
                    self.assertEqual(result.metrics["loss_eos"].item(),
                                     F.softplus(torch.tensor(0.)).item())
                    expected_loss = (effective["plate"] * result.metrics["loss_plate"]
                                     + effective["eos"] * result.metrics["loss_eos"])
                    torch.testing.assert_close(result.loss, expected_loss, rtol=0., atol=0.)
                    # Independent actual-storage reference: lambda/(2N)
                    # times 1/2, then lambda/2 times -1/2. These per-step
                    # values are stored in FP32 before reaching the head.
                    expected = (actual.detach().double().new_tensor(
                        [1/8, 1/8, -1/4]) * actual.new_tensor(5*u).double()).float()
                    result.loss.backward()
                    g = torch.cat([v.grad for v in seen])
                    torch.testing.assert_close(g, expected, rtol=0., atol=0.)
                    torch.testing.assert_close(g, actual.new_tensor([u,u,-u]),
                                               rtol=0., atol=0.)
                    torch.testing.assert_close(last.bias.grad, expected.sum().reshape(1),
                                               rtol=0., atol=0.)
                    self.assertEqual(last.bias.grad.item(), u)
                    self.assertTrue(torch.isfinite(last.weight.grad).all())
                    # The ordinary Plate branch remains connected and live.
                    self.assertTrue(model.prediction_heads.center.last.weight.grad.ne(0.).any())
                finally:
                    handle.remove()


    def test_real_weighted_eos_tail_reaches_training_loss(self):
        # Use the actual model and actual two-plate fixture. Calibrate only
        # the EOS final affine layer on its own three live token features,
        # to obtain a reproducible saturated but correctly signed sequence.
        # The geometry, ADD history, matching and training loss are real.
        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index, cfg["data"]["num_points"],
                                  cfg["data"]["sampling"]["grid_resolution"], seed)[1]
        points, mask = sample["points"][None], sample["point_mask"][None]
        target = Plate.from_mapping(sample["target_plates"])
        self.assertEqual(target.center.shape[0], 2)
        for amp, cp in (("fp32", False), ("bf16", True)):
            with self.subTest(amp=amp, checkpoint=cp):
                torch.manual_seed(134)
                model = RGFormer(cfg["model"], cfg["geometry"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(sampling_seed=seed,
                    grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                    compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), cp))
                last = model.prediction_heads.eos.last
                inputs = []
                handle = last.register_forward_pre_hook(
                    lambda _module, args: inputs.append(args[0].detach().double()))
                try:
                    with torch.no_grad(), torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=amp == "bf16"):
                        memory = model.encode(points, mask)
                        state = model.init_decode_state(memory)
                        prev = None
                        for _ in range(3):
                            out, state = model.decode_step(memory, state, prev_plate=prev)
                            prev = out.plate
                finally:
                    handle.remove()
                a = torch.cat(inputs)
                design = torch.cat((a, torch.ones((3, 1), dtype=a.dtype)), dim=-1)
                goal = torch.tensor([-110., -112., 110.], dtype=a.dtype)
                solution = torch.linalg.pinv(design) @ goal
                with torch.no_grad():
                    last.weight.copy_(solution[:-1][None].float())
                    last.bias.copy_(solution[-1:].float())
                seen = []
                def capture(_module, _args, output):
                    output.eos_logits.retain_grad()
                    seen.append(output.eos_logits)
                handle = model.prediction_heads.register_forward_hook(capture)
                effective = dict(LOSS, plate=1e-30, eos=1e30)
                try:
                    result = sample_training_loss(model, points, mask, target,
                        amp=amp, h0=h0, effective_loss=effective)
                    self.assertEqual(len(seen), 3)
                    actual = torch.cat(seen)
                    self.assertTrue((actual[:2] < -105.).all() and actual[-1] > 105.)
                    self.assertTrue((actual.abs() < 120.).all())
                    ref = actual.detach().double().requires_grad_()
                    base = .5 * (F.softplus(ref[:-1]).mean() + F.softplus(-ref[-1]))
                    weighted = base * torch.tensor(effective["eos"]).double()
                    expected_grad, = torch.autograd.grad(weighted, ref)
                    self.assertEqual(result.metrics["loss_eos"].item(), 0.)
                    self.assertGreater(weighted.item(), 0.)
                    plate_part = effective["plate"] * result.metrics["loss_plate"]
                    expected = (plate_part.double() + weighted).float()
                    torch.testing.assert_close(result.loss, expected, rtol=5e-6, atol=0.)
                    result.loss.backward()
                    g = torch.cat([v.grad for v in seen])
                    torch.testing.assert_close(g, expected_grad.float(), rtol=5e-6, atol=0.)
                    self.assertTrue(torch.isfinite(last.weight.grad).all())
                    self.assertTrue((last.weight.grad != 0.).any())
                    self.assertTrue(torch.isfinite(last.bias.grad).all())
                finally:
                    handle.remove()

    def test_host_assignment_preserves_real_sample_objective_and_gradients(self):
        from rgformer import losses

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"],"space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index,cfg["data"]["num_points"],
                                  cfg["data"]["sampling"]["grid_resolution"],seed)[1]
        effective = resolve_stages(cfg)[0].effective_loss
        for amp, cp in (("fp32",False),("bf16",True)):
            with self.subTest(amp=amp,checkpoint=cp):
                torch.manual_seed(35001)
                model = RGFormer(cfg["model"],cfg["geometry"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(sampling_seed=seed,
                    grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                    compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder","structure","decoder"),cp))
                results = []
                for threshold in (10**9,1):
                    torch.manual_seed(35002)
                    model.zero_grad(set_to_none=True)
                    with patch.object(losses,"_HOST_ASSIGNMENT_MIN_PAIRS",threshold):
                        metrics = backward_training_sample(model,sample,device="cpu",
                            amp=amp,h0=h0,effective_loss=effective)
                    results.append((metrics,{name: None if p.grad is None else p.grad.clone()
                                            for name,p in model.named_parameters()}))
                for name, value in results[0][0].items():
                    torch.testing.assert_close(results[1][0][name],value,rtol=0,atol=0)
                for name, value in results[0][1].items():
                    if value is None:
                        self.assertIsNone(results[1][1][name],name)
                    else:
                        torch.testing.assert_close(results[1][1][name],value,rtol=0,atol=0,msg=name)
                self.assertTrue(any(v is not None and v.abs().sum().item() > 0
                                    for v in results[1][1].values()))

    def test_real_loss_and_gradients_unchanged_by_packed_guard(self):
        # Actual N+1 model, same immutable raw parameters, input and RNG.
        # The reference uses the preceding per-tensor finite predicate,
        # not a substitute loss or model. Force multiple new guard packs.
        from rgformer import geometry

        def reference_guard(raw, plates, eos_logits, *, device=None):
            with torch.no_grad():
                checks = [torch.isfinite(v).all() for v in eos_logits]
                for r, p in zip(raw, plates):
                    checks.append(torch.isfinite(r).all())
                    checks.extend(torch.isfinite(v).all() for v in p.as_dict().values())
                if not torch.stack(checks).all().item():
                    raise FloatingPointError("non-finite ADD geometry or EOS logit")

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index, cfg["data"]["num_points"],
                                  cfg["data"]["sampling"]["grid_resolution"], seed)[1]
        eff = resolve_stages(cfg)[0].effective_loss
        for amp, cp in (("fp32", False), ("bf16", True)):
            with self.subTest(amp=amp, checkpoint=cp):
                torch.manual_seed(9701)
                m = RGFormer(cfg["model"], cfg["geometry"]).train()
                m.initialize_for_training(h0)
                m.set_runtime(sampling_seed=seed,
                              grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                              compute=cfg["compute"],
                              checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), cp))
                results = []
                for guard in (reference_guard, geometry.require_finite_predictions):
                    torch.manual_seed(9702)
                    m.zero_grad(set_to_none=True)
                    with (patch("rgformer.losses.require_finite_predictions", guard),
                          patch.object(geometry, "_PREDICTION_CHECK_STEPS", 1)):
                        metrics = backward_training_sample(
                            m, sample, device="cpu", amp=amp, h0=h0, effective_loss=eff)
                    results.append((metrics, {name: (p.grad.detach().clone()
                        if p.grad is not None else None) for name, p in m.named_parameters()}))
                for name, value in results[0][0].items():
                    torch.testing.assert_close(value, results[1][0][name],
                                               rtol=0, atol=0)
                for name, value in results[0][1].items():
                    actual = results[1][1][name]
                    if value is None:
                        self.assertIsNone(actual, name)
                    else:
                        self.assertIsNotNone(actual, name)
                        torch.testing.assert_close(actual, value, rtol=0, atol=0,
                                                   msg=name)
                self.assertTrue(any(p is not None and p.abs().sum() > 0
                                    for p in results[1][1].values()))

    def test_cpu_fp32(self):
        self._sample("cpu","fp32",False)

    def test_cpu_bf16_checkpoint(self):
        self._sample("cpu","bf16",True)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "target CUDA BF16 device unavailable")
    def test_cuda_bf16_checkpoint(self):
        self._sample("cuda","bf16",True)


if __name__ == "__main__":
    unittest.main()
