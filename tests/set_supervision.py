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
from rgformer.geometry import D4_PERMUTATIONS, Plate, parameterize_plate, take_plates
from rgformer.losses import (
    balanced_eos_bce,
    match_plate_set,
    matched_plate_cost,
    matched_plate_terms,
    sample_training_loss,
    _weighted_thickness_rho,
    _balanced_eos_values,
    _weighted_plate_values,
)
from rgformer.model import RGFormer
from rgformer.optimization import ERROR_METRIC_NAMES
from rgformer.training import backward_training_sample

ROOT = Path(__file__).resolve().parents[1]
LOSS = dict(plate=1.7, eos=.23, smooth_l1_beta=.07, thickness_weight=.031)
H0 = .05


def direct_corners(p, i):
    c, r, e = p.center[i], p.rotation[i], p.extent[i]
    return torch.stack([c + s * e[0] / 2 * r[:, 0] + t * e[1] / 2 * r[:, 1]
                        for s, t in [(-1,-1),(1,-1),(1,1),(-1,1)]])


def plate_cost_matrix(pred, target, beta, h0, thickness_weight, *, pair_chunk=8192):
    """Small test oracle materialization of the production tile stream."""
    from rgformer import losses

    losses._validate_pair(pred, target)
    beta, h0, thickness_weight = losses._cost_parameters(beta, h0, thickness_weight)
    costs = pred.center.new_empty((len(pred.center), len(target.center)), dtype=torch.float32)
    for si, sj, tile in losses._plate_cost_tiles(
            pred, target, beta, h0, thickness_weight, pair_chunk=pair_chunk):
        costs[si, sj] = tile
        del tile
    return costs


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


    def test_d4_pair_total_is_corner_plus_weighted_thickness(self):
        """Ordinary paired costs use one geometric minimum plus thickness."""
        from rgformer import losses

        p = axis_plates([-.2, .7, 1.8])
        pc = (p.center + torch.tensor([.025, -.035, .014])).requires_grad_()
        pe = (p.extent * torch.tensor([.86, 1.19])).requires_grad_()
        ph = torch.tensor([[.032], [.049], [.055]], requires_grad=True)
        pred = Plate(pc, p.rotation, pe, ph)
        target = take_plates(p, torch.tensor([2, 0, 1]))
        beta, h0, tw = .07, .045, .031
        for variant in d4_representations(target):
            for chunk in (1, 4, 8192):
                matrix = plate_cost_matrix(pred, variant, beta, h0, tw, pair_chunk=chunk)
                expected = brute_matrix(
                    Plate(*(v.double() for v in pred.tensors())),
                    Plate(*(v.double() for v in variant.tensors())), beta, h0, tw)
                torch.testing.assert_close(matrix, expected.float(), rtol=3e-6, atol=2e-7)
                match = match_plate_set(pred, variant, beta, h0, tw, pair_chunk=chunk)
                self.assertEqual(match.col_indices.tolist(), [1, 2, 0])
                terms = match.terms
                self.assertEqual(len(terms), 3)
                torch.testing.assert_close(terms.total,
                    terms.corner + terms.weighted_thickness, rtol=0., atol=0.)
                torch.testing.assert_close(terms.total,
                    matrix[match.row_indices, match.col_indices])
                self.assertFalse(matrix.requires_grad)
                frozen = terms._replace(weighted_thickness=terms.weighted_thickness.detach())
                torch.testing.assert_close(frozen.total, terms.total, rtol=0., atol=0.)
                self.assertIsNone(torch.autograd.grad(frozen.total.sum(), ph,
                    allow_unused=True, retain_graph=True)[0])
                grads = torch.autograd.grad(terms.total.sum(), (pc, pe, ph))
                for grad in grads:
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().sum().item(), 0.)

    def test_native_thickness_stage_loss_signed_gradients_and_mae(self):
        """Real assignment and stage reduction, with signed and zero errors."""
        from rgformer import losses

        for beta, h0, tw, stage in ((.25, .08, .031, 1.7),
                                     (.125, .16, .4, .6),
                                     (.25, .08, 0., 1.7)):
            with self.subTest(beta=beta, h0=h0, tw=tw, stage=stage):
                base = axis_plates([0., 2., 4., 6., 8.])
                target_h = torch.full((5, 1), .2)
                errors = torch.tensor([-.09, -.01, 0., .01, .09])[:, None]
                pred_h = (target_h + errors).requires_grad_()
                p = Plate(base.center, base.rotation, base.extent, pred_h)
                q = Plate(base.center, base.rotation, base.extent,
                          target_h.requires_grad_())
                q = take_plates(q, torch.tensor([4, 2, 0, 3, 1]))
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    match = losses._match_plate_set(
                        p, q, beta, h0, tw, pair_chunk=2)
                    metric, value = losses._weighted_plate_values(match.terms.total, stage)
                self.assertEqual(match.col_indices.tolist(), [2, 4, 1, 3, 0])
                ref = q.thickness[match.col_indices]
                diff = (pred_h - ref).flatten()
                expected = tw * F.smooth_l1_loss(
                    diff / h0, torch.zeros_like(diff), beta=beta, reduction="none")
                torch.testing.assert_close(match.terms.corner, torch.zeros_like(expected))
                torch.testing.assert_close(match.terms.weighted_thickness, expected)
                torch.testing.assert_close(match.terms.thickness_mae_normalized,
                                           diff.abs())
                torch.testing.assert_close(metric, expected.detach().mean())
                torch.testing.assert_close(value, stage * expected.mean())
                self.assertFalse(metric.requires_grad)
                self.assertEqual(value.dtype, torch.float32)
                gp, gq = torch.autograd.grad(value, (pred_h, target_h))
                signed = (stage * tw / (len(diff) * h0)
                          * diff.detach().sign()
                          * (diff.detach().abs() / h0 / beta).clamp_max(1.))
                torch.testing.assert_close(gp[:, 0], signed, rtol=2e-6, atol=1e-8)
                torch.testing.assert_close(gq[:, 0], -signed, rtol=2e-6, atol=1e-8)
                self.assertEqual(gp[2, 0].item(), 0.)
                if tw == 0.:
                    self.assertTrue(gp.eq(0.).all())
                    self.assertGreater(match.terms.thickness_mae_normalized.mean().item(), 0.)
                else:
                    self.assertLess(gp[0, 0].item(), 0.)
                    self.assertGreater(gp[-1, 0].item(), 0.)


    def test_matched_raw_error_metrics_reuse_assignment_and_keep_wide_ratios(self):
        from rgformer import losses

        base = axis_plates([.125, 4.25], thickness=.2)
        pred = Plate(*(value.requires_grad_() for value in base.tensors()))
        refs = axis_plates([0., 4.])
        # First plate has a very small but strictly positive reference size.
        # Second uses a right-handed D4 axis exchange and different thickness.
        # Thickness supervision is disabled here, but raw errors must remain
        # informative; relative ratios need a wider dtype than FP32.
        rotation = refs.rotation.clone()
        rotation[1] = torch.tensor([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
        refs = Plate(refs.center, rotation, torch.tensor([[1e-40, 2e-40], [.35, .8]]),
                     torch.tensor([[1e-40], [.4]]))
        refs = take_plates(refs, torch.tensor([1, 0]))
        metrics = {}
        match = losses._match_plate_set(pred, refs, .07, .05, 0., pair_chunk=1,
                                        diagnostics=metrics)
        plain = match_plate_set(pred, refs, .07, .05, 0., pair_chunk=4)
        self.assertEqual(match.col_indices.tolist(), [1, 0])
        self.assertEqual(plain.col_indices.tolist(), [1, 0])
        for actual, expected in zip(match.terms, plain.terms, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        for actual, expected in zip(
                torch.autograd.grad(match.terms.total.mean(), pred.tensors()),
                torch.autograd.grad(plain.terms.total.mean(), pred.tensors()), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        p = Plate(*(v.detach().double() for v in pred.tensors()))
        q = Plate(*(v.detach().double() for v in refs.tensors()))
        corner, relative, abs_h, rel_h = [], [], [], []
        for i, j in enumerate(match.col_indices.tolist()):
            a, b = direct_corners(p, i), direct_corners(q, j)
            distances = torch.stack([torch.linalg.vector_norm(a-b[list(order)], dim=-1)
                                     for order in D4_PERMUTATIONS])
            costs = torch.where(distances < .07, distances.square() / .14, distances - .035)
            mae = distances[costs.mean(dim=-1).argmin()].mean()
            error = (p.thickness[i, 0] - q.thickness[j, 0]).abs()
            corner.append(mae)
            relative.append(mae / torch.linalg.vector_norm(q.extent[j]))
            abs_h.append(error)
            rel_h.append(error / q.thickness[j, 0])
        expected = {
            "corner_mae_normalized": torch.stack(corner).mean(),
            "corner_mae_relative": torch.stack(relative).mean(),
            "thickness_mae_normalized": torch.stack(abs_h).mean(),
            "thickness_mae_relative": torch.stack(rel_h).mean(),
            "thickness_mae_over_h0": torch.stack(abs_h).mean() / .05,
        }
        self.assertEqual(set(metrics), set(ERROR_METRIC_NAMES))
        for name, value in metrics.items():
            self.assertFalse(value.requires_grad)
            self.assertEqual(value.dtype, torch.float64)
            self.assertTrue(torch.isfinite(value))
            torch.testing.assert_close(value, expected[name], rtol=2e-6, atol=0.)
        self.assertGreater(metrics["corner_mae_relative"].item(), torch.finfo(torch.float32).max)
        self.assertGreater(metrics["thickness_mae_relative"].item(), torch.finfo(torch.float32).max)

    def test_selected_d4_native_radial_graph_all_permutations_and_ties(self):
        from rgformer import losses

        row = torch.arange(4)
        perm = torch.tensor(D4_PERMUTATIONS)
        base = torch.full((10, 4, 4, 3), 2.)
        for i in range(8):
            base[i, row, perm[i]] = torch.tensor(
                [[.1,.2,.3], [.4,.3,.2], [.7,.1,.2], [.8,.3,.4]])
        base[8].fill_(.125)
        base[9, row, perm[3]] = 0.
        base.requires_grad_()
        candidates = losses._d4_costs(base, .7)
        # Compare all eight values, including exact tie ordering, to the
        # former explicit gathered table with identical opposite-pair sums.
        radial = losses._radial_corner_terms(base.detach(), .7)
        a, b, c, d = radial[..., row, perm].unbind(-1)
        torch.testing.assert_close(candidates, ((a+c)+(b+d))*.25, rtol=0., atol=0.)
        result = candidates.min(dim=-1)
        torch.testing.assert_close(result.values, full_graph_d4_reference(base, .7, row, perm))
        self.assertEqual(result.indices[:8].tolist(), list(range(8)))
        self.assertEqual(result.indices[8].item(), 0)
        self.assertEqual(result.indices[9].item(), 3)
        self.assertEqual(result.values[9].item(), 0.)
        self.assertFalse(result.values.requires_grad)
        self.assertFalse(result.indices.requires_grad)

    def test_selected_d4_real_hungarian_and_matched_gradients(self):
        from rgformer import losses
        rng = torch.Generator().manual_seed(9802)
        raw_p = torch.randn(12, 12, generator=rng)
        raw_q = torch.randn(12, 12, generator=rng)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            p0 = parameterize_plate(raw_p.to(device))
            q0 = parameterize_plate(raw_q.to(device))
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



    def test_native_thickness_distinguishes_real_hungarian(self):
        # Identical rectangular midplanes; thickness alone must distinguish
        # the two reversed references. The actual stored FP32 inputs and
        # coefficients are used by an independent FP64 reference.
        from torch.utils.checkpoint import checkpoint

        cases = [
            (.025, .25, .1, .031, .5),
            (.01, .5, .07, .4, -1.2),
            (.03, .125, .2, .02, 1.),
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

    def test_native_thickness_zero_and_nonfinite_cost(self):
        x = torch.tensor([0., .125, .25, .5, 1.], requires_grad=True)
        cost = _weighted_thickness_rho(x, .5, .5, .25)
        grad, = torch.autograd.grad(cost.sum(), x)
        torch.testing.assert_close(cost, torch.tensor([0., .015625, .0625, .1875, .4375]))
        torch.testing.assert_close(grad, torch.tensor([0., .25, .5, .5, .5]))
        with torch.no_grad():
            torch.testing.assert_close(cost, _weighted_thickness_rho(x, .5, .5, .25))
            invalid = torch.tensor([float("nan"), float("inf"), 1.])
            result = _weighted_thickness_rho(invalid, .125, 2.**-130, 1.)
            self.assertTrue(torch.isnan(result[0]))
            self.assertTrue(torch.isposinf(result[1:]).all())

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
        # Large ordinary wrong-class logits remain finite and linear.
        # The two ADDs share their half; the terminal keeps its own half.
        logits = torch.tensor([1000., 2000., -3000.], requires_grad=True)
        eos = balanced_eos_bce(list(logits.unbind()))
        torch.testing.assert_close(eos, torch.tensor(2250.))
        eos.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([.25, .25, -.5]))

    def test_finite_supervision_means_do_not_overflow_before_division(self):
        from rgformer import losses

        # Four individually representable radial costs have an overflowing
        # unscaled sum. Real matrix selection and live recomputation must
        # agree, without changing the solver's canonical row and column mapping.
        m = torch.finfo(torch.float32).max
        p = axis_plates([2e38, 2.5e38])
        q = axis_plates([0., 1e38])
        p.center.requires_grad_()
        matrix = plate_cost_matrix(p, q, .1, H0, 0., pair_chunk=4)
        self.assertTrue(torch.isfinite(matrix).all())
        expected = (p.center.detach()[:, None, 0] - q.center[None, :, 0]).abs()
        torch.testing.assert_close(matrix, expected, rtol=2e-6, atol=0.)
        matched = match_plate_set(p, q, .1, H0, 0., pair_chunk=1)
        torch.testing.assert_close(matched.terms.total,
                                   matrix[matched.row_indices, matched.col_indices],
                                   rtol=0., atol=0.)
        # Direct live reduction at the largest finite FP32 number retains
        # its mathematical quarter-weight gradients and propagates invalid data.
        values = torch.full((4,), m, requires_grad=True)
        average = losses._d4_mean(values)
        self.assertEqual(average.item(), m)
        average.backward()
        torch.testing.assert_close(values.grad, torch.full((4,), .25))
        self.assertTrue(torch.isinf(losses._d4_mean(
            torch.tensor([float("inf"), 1., 1., 1.]))))
        self.assertTrue(torch.isnan(losses._d4_mean(
            torch.tensor([float("nan"), 1., 1., 1.]))))
        losses._mean_nonnegative(matched.terms.total, 0).backward()
        torch.testing.assert_close(p.center.grad,
                                   torch.tensor([[.5, 0., 0.], [.5, 0., 0.]]))
        logits = torch.tensor([m, m, -m], requires_grad=True)
        eos = balanced_eos_bce(tuple(logits.unbind()))
        self.assertEqual(eos.item(), m)
        eos.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([.25, .25, -.5]))

    def test_chunked_matrix_hungarian_and_direct_gradient(self):
        torch.manual_seed(330)
        raw = torch.randn(3,12,requires_grad=True)
        q = parameterize_plate(torch.randn(3,12))
        p = parameterize_plate(raw)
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
        self.assertEqual(arg.dtype,np.float64)
        self.assertTrue(arg.flags.c_contiguous)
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
        p = parameterize_plate(raw)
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

    def test_range_safe_radial_distance_through_real_matching(self):
        # Nonzero relative distances can have an underflowing/overflowing
        # squared length even when the distance, cost and gradient fit FP32.
        # Compare the actual detached matrix and selected live derivatives.
        for distance, beta in ((2.**-90, 2.**-91), (2.**-90, 2.**-89),
                               (3e20, .02)):
            with self.subTest(distance=distance, beta=beta):
                p = axis_plates([distance])
                q = axis_plates([0.])
                p.center.requires_grad_()
                x, b = float(p.center[0, 0].detach()), float(torch.tensor(beta))
                expected = x * (x / b) * .5 if x < b else x - b * .5
                slope = min(x / b, 1.)
                for chunk in (1, 8192):
                    matrix = plate_cost_matrix(p, q, beta, H0, 0., pair_chunk=chunk)
                    match = match_plate_set(p, q, beta, H0, 0., pair_chunk=chunk)
                    self.assertGreater(matrix.item(), 0.)
                    torch.testing.assert_close(match.terms.total, matrix.flatten(),
                                               rtol=0., atol=0.)
                    torch.testing.assert_close(matrix, torch.tensor([[expected]]),
                                               rtol=3e-6, atol=0.)
                    grad, = torch.autograd.grad(match.terms.total.sum(), p.center)
                    torch.testing.assert_close(grad, torch.tensor([[slope, 0., 0.]]),
                                               rtol=3e-6, atol=0.)

    def test_unrepresentable_radial_distance_rejected_by_matching(self):
        # Truly unrepresentable FP32 coordinate differences are still errors;
        # no clipping or replacement by a finite candidate is permitted.
        p = axis_plates([3e38])
        q = axis_plates([-3e38])
        self.assertFalse(torch.isfinite(plate_cost_matrix(p,q,.02,H0,.02)).all())
        with self.assertRaisesRegex(FloatingPointError,"matching cost"):
            match_plate_set(p,q,.02,H0,.02)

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

    def test_equal_optima_reference_permutations_preserve_live_supervision(self):
        """Identical predictions give exact global ties, not just near ties."""
        from rgformer import losses

        p0 = axis_plates([0., 0., 0.])
        p = Plate(*(v.requires_grad_() for v in p0.tensors()))
        # First two targets share a center but have different shape and
        # thickness. A center-only sort would still depend on input order.
        q0 = axis_plates([-1., -1., 1.])
        q = Plate(q0.center.requires_grad_(), q0.rotation.requires_grad_(),
                  torch.tensor([[.6, .35], [.9, .35], [.8, .35]], requires_grad=True),
                  torch.tensor([[.03], [.05], [.06]], requires_grad=True))
        args = (.07, H0, .031)
        costs = plate_cost_matrix(p, q, *args, pair_chunk=2)
        torch.testing.assert_close(costs, costs[0].expand_as(costs), rtol=0., atol=0.)
        # Every bijection is optimal, but gradients of distinct ADDs differ.
        expected = None
        for order in permutations(range(3)):
            ref_order = torch.tensor(order)
            for chunk in (1, 7):
                with self.subTest(order=order, chunk=chunk):
                    match = match_plate_set(p, take_plates(q, ref_order),
                                            *args, pair_chunk=chunk)
                    self.assertEqual(match.row_indices.tolist(), [0, 1, 2])
                    original_cols = ref_order[match.col_indices]
                    self.assertEqual(sorted(original_cols.tolist()), [0, 1, 2])
                    torch.testing.assert_close(match.terms.total, costs[:, original_cols].diag(),
                                               rtol=0., atol=0.)
                    # Verify all retained component values and the live
                    # gradient of each field, including the original targets.
                    gradients = torch.autograd.grad(match.terms.total.mean(),
                                                    p.tensors() + q.tensors())
                    values = (original_cols, *[v.detach() for v in match.terms], *gradients)
                    if expected is None:
                        expected = values
                        self.assertTrue((gradients[0][:, 0] > 0.).any())
                        self.assertTrue((gradients[0][:, 0] < 0.).any())
                        self.assertTrue(gradients[3].ne(0.).any())
                    for actual, baseline in zip(values, expected):
                        torch.testing.assert_close(actual, baseline, rtol=0., atol=0.)

    def test_native_stage_plate_reduction_of_actual_matched_geometry(self):
        # Real Hungarian assignments and independently calculated D4 costs.
        # Cover one/multiple plates, nonunit stage and thickness weights,
        # ordinary gradients to all original predicted geometry fields.
        for n in (1, 3):
            for beta, stage, tw in ((.07, 1.7, .031), (.15, .23, 0.), (.035, 1., .4)):
                with self.subTest(n=n, beta=beta, stage=stage, tw=tw):
                    ref = axis_plates([0., 3., 6.][:n])
                    pred = Plate(
                        (ref.center + torch.tensor([[.015, -.02, .01],
                                                    [-.09, .04, .03],
                                                    [.02, .06, -.05]])[:n]).requires_grad_(),
                        ref.rotation.clone().requires_grad_(),
                        (ref.extent + torch.tensor([[.015, -.025],
                                                    [.07, .025],
                                                    [-.02, .04]])[:n]).requires_grad_(),
                        (ref.thickness + torch.tensor([[.003], [-.006], [.01]])[:n]).requires_grad_())
                    target = take_plates(ref, torch.arange(n - 1, -1, -1))
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        match = match_plate_set(pred, target, beta, H0, tw, pair_chunk=2)
                        metric, value = _weighted_plate_values(match.terms.total, stage)
                    self.assertEqual(match.col_indices.tolist(), list(range(n-1, -1, -1)))
                    expected = torch.stack([
                        direct_pair(pred, target, i, n-1-i, beta, H0, tw)
                        for i in range(n)]).mean()
                    torch.testing.assert_close(metric, expected.detach(), rtol=1e-5, atol=1e-7)
                    torch.testing.assert_close(value, stage * expected, rtol=1e-5, atol=1e-7)
                    self.assertFalse(metric.requires_grad)
                    fields = (pred.center, pred.rotation, pred.extent, pred.thickness)
                    actual_grad = torch.autograd.grad(value, fields)
                    expected_grad = torch.autograd.grad(stage * expected, fields)
                    for actual, wanted in zip(actual_grad, expected_grad):
                        torch.testing.assert_close(actual, wanted, rtol=3e-5, atol=3e-7)

    def test_native_balanced_eos_stage_weight_and_group_balance(self):
        # Independent binary64 BCE and analytic first derivatives. Repeating
        # an ADD logit must not dilute the terminal group or change its loss.
        from torch.utils.checkpoint import checkpoint

        for n in (1, 2, 7, 33):
            for weight in (.23, 1., 2.7):
                for add_logit, terminal in ((0., 0.), (3., -4.), (-12., 9.)):
                    with self.subTest(n=n, weight=weight, add=add_logit, eos=terminal):
                        x = torch.tensor([add_logit]*n + [terminal], requires_grad=True)
                        ref = x.detach().double().requires_grad_()
                        base = .5 * (
                            F.binary_cross_entropy_with_logits(ref[:-1], torch.zeros_like(ref[:-1]))
                            + F.binary_cross_entropy_with_logits(ref[-1], torch.ones_like(ref[-1])))
                        expected = base * float(x.new_tensor(weight))
                        wanted, = torch.autograd.grad(expected, ref)
                        with torch.autocast("cpu", dtype=torch.bfloat16):
                            metric, value = _balanced_eos_values(x, weight)
                            replay = checkpoint(lambda z: _balanced_eos_values(z, weight)[1],
                                                x, use_reentrant=False)
                        self.assertFalse(metric.requires_grad)
                        self.assertIsNone(metric.grad_fn)
                        self.assertEqual(metric.dtype, torch.float32)
                        self.assertEqual(value.dtype, torch.float32)
                        self.assertEqual(value.ndim, 0)
                        torch.testing.assert_close(metric, base.float(), rtol=3e-5, atol=1e-8)
                        torch.testing.assert_close(value, expected.float(), rtol=3e-5, atol=1e-8)
                        torch.testing.assert_close(replay, value, rtol=0., atol=0.)
                        actual, = torch.autograd.grad(value, x)
                        recomputed, = torch.autograd.grad(replay, x)
                        torch.testing.assert_close(actual, wanted.float(), rtol=3e-5, atol=1e-8)
                        torch.testing.assert_close(recomputed, actual, rtol=0., atol=0.)
                        self.assertTrue(actual[:-1].gt(0.).all())
                        self.assertLess(actual[-1].item(), 0.)
                        torch.testing.assert_close(actual[:-1].sum(),
                            .5 * weight * x.detach()[0].sigmoid())
                        torch.testing.assert_close(actual[-1],
                            -.5 * weight * (-x.detach()[-1]).sigmoid())

    def test_rectangular_cost_matrix_and_conflicting_global_assignment(self):
        from rgformer import losses

        torch.manual_seed(370)
        raw = torch.randn(3, 12, requires_grad=True)
        p = parameterize_plate(raw)
        q = parameterize_plate(torch.randn(5, 12))
        beta, h0, tw = .07, .13, .031
        expected = brute_matrix(p, q, beta, h0, tw).detach()
        for chunk in (1, 2, 7, 12, losses.DEFAULT_PAIR_CHUNK):
            with self.subTest(chunk=chunk), torch.autocast("cpu", dtype=torch.bfloat16):
                matrix = plate_cost_matrix(p, q, beta, h0, tw, pair_chunk=chunk)
                self.assertEqual(matrix.shape, (3, 5))
                self.assertEqual(matrix.dtype, torch.float32)
                self.assertFalse(matrix.requires_grad)
                torch.testing.assert_close(matrix, expected, rtol=4e-6, atol=4e-7)
                # The production host matrix uses exactly the same FP32 tiles.
                host_cost = losses._host_assignment_costs(
                    p, q, beta, h0, tw, pair_chunk=chunk)
                self.assertEqual(host_cost.dtype, np.float64)
                self.assertTrue(host_cost.flags.c_contiguous)
                np.testing.assert_allclose(host_cost, matrix.detach().cpu().numpy(),
                                           rtol=4e-6, atol=4e-7)
        for invalid in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "pair_chunk"):
                plate_cost_matrix(p, q, beta, h0, tw, pair_chunk=invalid)

        # Both predictions prefer reference 0; assigning the first to its
        # nearest reference is worse than the complete two-pair optimum.
        p = axis_plates([.10, 0.])
        q = axis_plates([.09, .30])
        matrix = plate_cost_matrix(p, q, .02, H0, 0., pair_chunk=1)
        self.assertEqual(matrix.argmin(dim=1).tolist(), [0, 0])
        self.assertLess(matrix[0, 1] + matrix[1, 0],
                        matrix[0, 0] + matrix[1, 1])
        for chunk in (1, 8192):
            with patch.object(losses, "linear_sum_assignment",
                              wraps=linear_sum_assignment) as solve:
                match = match_plate_set(p, q, .02, H0, 0., pair_chunk=chunk)
            solve.assert_called_once()
            self.assertEqual(match.row_indices.tolist(), [0, 1])
            self.assertEqual(match.col_indices.tolist(), [1, 0])
            torch.testing.assert_close(match.terms.total,
                                       matrix[match.row_indices, match.col_indices])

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
                    p = parameterize_plate(raw)
                    q0 = axis_plates([3., 0., 4., 1., 2.])
                    q = Plate(*(v.to(device) for v in q0.as_dict().values()))
                    expected = plate_cost_matrix(p,q,.07,H0,.031,pair_chunk=chunk)
                    ordinary = match_plate_set(p,q,.07,H0,.031,
                                               pair_chunk=losses.DEFAULT_PAIR_CHUNK)
                    with patch.object(losses, "linear_sum_assignment",
                                      wraps=linear_sum_assignment) as solve:
                        streamed = match_plate_set(p,q,.07,H0,.031,pair_chunk=chunk)
                    solve.assert_called_once()
                    matrix = solve.call_args.args[0]
                    self.assertEqual(matrix.dtype, np.float64)
                    self.assertTrue(matrix.flags.c_contiguous)
                    # Solver columns are now in canonical reference geometry order;
                    # the public matrix remains in the caller's original order.
                    np.testing.assert_array_equal(
                        matrix, expected[:, [1, 3, 4, 0, 2]].cpu().numpy().astype(np.float64))
                    for a, b in zip(ordinary[:2], streamed[:2]):
                        torch.testing.assert_close(a,b,rtol=0,atol=0)
                    torch.testing.assert_close(ordinary.terms.total,streamed.terms.total,rtol=0,atol=0)
                    g1, = torch.autograd.grad(ordinary.terms.total.mean(),raw,retain_graph=True)
                    g2, = torch.autograd.grad(streamed.terms.total.mean(),raw)
                    torch.testing.assert_close(g1,g2,rtol=0,atol=0)
                    self.assertTrue(torch.isfinite(g2).all())
                    self.assertGreater(g2.abs().sum().item(),0.)

    def test_large_host_assignment_and_nonfinite_guard(self):
        from rgformer import losses

        # A real 512-plate set requires many default production tiles.
        n = 512
        p = axis_plates((torch.arange(n,dtype=torch.float32)*.015).tolist())
        order = torch.arange(n-1,-1,-1)
        q = Plate(p.center[order]+torch.tensor([.001,0.,0.]),
                  p.rotation[order],p.extent[order],p.thickness[order])
        expected = plate_cost_matrix(p,q,.07,H0,.031,pair_chunk=8191)
        with patch.object(losses,"linear_sum_assignment",wraps=linear_sum_assignment) as solve:
            match = match_plate_set(p,q,.07,H0,.031)
        solve.assert_called_once()
        matrix = solve.call_args.args[0]
        self.assertEqual(matrix.dtype,np.float64)
        self.assertTrue(matrix.flags.c_contiguous)
        np.testing.assert_array_equal(matrix,expected[:, order].numpy().astype(np.float64))
        torch.testing.assert_close(match.col_indices,order,rtol=0,atol=0)

        # An invalid value at the final row/column cannot be hidden by
        # a short tail tile or SciPy's treatment of infinity.
        p = axis_plates([0.,-3e38])
        q = axis_plates([0.,3e38])
        for chunk in (1, 3, 8192):
            with patch.object(losses,"linear_sum_assignment",wraps=linear_sum_assignment) as solve:
                with self.assertRaisesRegex(FloatingPointError,"non-finite matching cost"):
                    match_plate_set(p,q,.02,H0,.02,pair_chunk=chunk)
            solve.assert_not_called()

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

    def encode(self, xyz):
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
        plate = parameterize_plate(raw)
        if state == 2:  # intentionally bad unused terminal candidate
            raw = torch.full_like(raw,float("nan"))
            plate = parameterize_plate(raw)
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
        result = sample_training_loss(m,(x)[0, (mask)[0]].detach().cpu().contiguous(),target,amp="fp32",h0=H0,effective_loss=LOSS)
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
        torch.testing.assert_close(metrics["loss_eos_add"], F.softplus(logits[:2]).mean())
        torch.testing.assert_close(metrics["loss_eos_terminal"], F.softplus(-logits[-1]))
        self.assertTrue(all(x.dtype == (torch.float64 if name in ERROR_METRIC_NAMES else torch.float32)
                            and x.ndim == 0 and not x.requires_grad
                            for name, x in metrics.items()))
        # Last EOS alone must still depend on the very first generated plate.
        g, = torch.autograd.grad(F.softplus(-logits[-1]),m.raw,retain_graph=True)
        self.assertGreater(g[0,:3].abs().sum().item(),0)
        result.loss.backward()
        self.assertTrue(torch.isfinite(m.raw.grad).all())
        self.assertTrue(torch.isfinite(m.logits.grad).all())
        self.assertEqual(m.raw.grad[2].abs().sum().item(),0.)

    def test_one_plate_threshold_diagnostics_do_not_change_supervision(self):
        from rgformer.losses import SampleObjective
        from rgformer.generation import eos_logit_threshold
        x, mask, targets = self.inputs()
        xyz = x[0, mask[0]].detach().cpu().contiguous()
        target = take_plates(targets, torch.tensor([0]))
        # Pick a cutoff just above a representable FP32 logit. Native
        # tensor/scalar FP32 promotion would round to equality (EOS);
        # generation compares the exact read with the unrounded cutoff.
        threshold = 1. / (1. + math.exp(-(1. + 2. ** -26)))
        cutoff = eos_logit_threshold(threshold)
        self.assertGreater(cutoff, 1.)
        self.assertEqual(torch.tensor(cutoff, dtype=torch.float32).item(), 1.)
        a, b = ScriptedModel(), ScriptedModel()
        with torch.no_grad():
            a.logits[0] = 1.
            b.load_state_dict(a.state_dict())
        r0 = sample_training_loss(a, xyz, target, amp="fp32", h0=H0,
                                  effective_loss=LOSS)
        r1 = sample_training_loss(b, xyz, target, amp="fp32", h0=H0,
                                  effective_loss=SampleObjective(
                                      LOSS, H0, eos_threshold=threshold))
        self.assertEqual(a.calls, ["encode", "init", 0, 1])
        self.assertEqual(b.calls, a.calls)
        self.assertIs(b.previous[1], b.outputs[0].plate)
        logits = torch.cat([o.eos_logits for o in b.outputs])
        torch.testing.assert_close(r1.metrics["loss_eos"],
                                   .5 * (F.softplus(logits[0]) + F.softplus(-logits[1])))
        self.assertEqual(r0.metrics["add_accuracy"].item(), 0.)
        self.assertEqual(r1.metrics["add_accuracy"].item(), 1.)
        self.assertEqual(r1.metrics["eos_accuracy"].item(), 0.)
        torch.testing.assert_close(r0.loss, r1.loss, rtol=0., atol=0.)
        r0.loss.backward()
        r1.loss.backward()
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=0., atol=0.)
        with self.assertRaisesRegex(ValueError, "at least one ADD"):
            balanced_eos_bce([torch.tensor(0.)])
        with self.assertRaisesRegex(ValueError, "at least one reference"):
            sample_training_loss(ScriptedModel(), xyz,
                                 take_plates(targets, torch.empty(0, dtype=torch.long)),
                                 amp="fp32", h0=H0, effective_loss=LOSS)

    def test_sample_native_plate_stage_weight_and_metrics_for_one_and_multiple(self):
        x, mask, targets = self.inputs()
        for n in (1, 2):
            for stage, tw in ((.23, 0.), (1.7, .031), (2.5, .12)):
                with self.subTest(n=n, stage=stage, tw=tw):
                    model = ScriptedModel()
                    target = take_plates(targets, torch.arange(n))
                    effective = dict(LOSS, plate=stage, thickness_weight=tw)
                    result = sample_training_loss(
                        model, (x)[0, (mask)[0]].detach().cpu().contiguous(), target, amp="fp32", h0=H0,
                        effective_loss=effective, pair_chunk=1)
                    pred = Plate(*(torch.cat([getattr(o.plate, k) for o in model.outputs[:n]])
                                   for k in target.as_dict()))
                    matrix = brute_matrix(pred, target, effective["smooth_l1_beta"], H0, tw)
                    row, col = linear_sum_assignment(matrix.detach().numpy())
                    plate = matrix[row, col].mean()
                    corner = torch.stack([
                        direct_pair(pred, target, i, j, effective["smooth_l1_beta"], H0, 0.)
                        for i, j in zip(row, col)]).mean()
                    mae = (pred.thickness[row].double() - target.thickness[col].double()).abs().mean()
                    logits = torch.cat([o.eos_logits for o in model.outputs])
                    eos = .5 * (F.softplus(logits[:n]).mean() + F.softplus(-logits[n]))
                    expected = stage * plate + effective["eos"] * eos
                    expected_metrics = {
                        "loss": expected, "loss_plate": plate, "loss_eos": eos,
                        "corner_loss": corner, "weighted_thickness_loss": plate - corner,
                        "thickness_mae_normalized": mae,
                    }
                    for name, wanted in expected_metrics.items():
                        actual = result.metrics[name]
                        self.assertEqual(actual.dtype, torch.float64 if name in ERROR_METRIC_NAMES else torch.float32)
                        self.assertEqual(actual.ndim, 0)
                        self.assertFalse(actual.requires_grad)
                        torch.testing.assert_close(actual, wanted.detach(), rtol=2e-5, atol=1e-7)
                    torch.testing.assert_close(result.loss, expected)
                    params = (model.raw, model.logits)
                    actual = torch.autograd.grad(result.loss, params, retain_graph=True)
                    wanted = torch.autograd.grad(expected, params)
                    for a, b in zip(actual, wanted):
                        torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-7)
                    self.assertTrue(actual[0][n:].eq(0.).all())

    def test_nonfinite_and_no_gradient_are_not_silent(self):
        x,mask,target = self.inputs()
        for fault in ((0,"raw"),(1,"plate"),(0,"eos"),(2,"eos")):
            with self.subTest(fault=fault):
                with self.assertRaisesRegex(FloatingPointError,"non-finite ADD geometry or EOS"):
                    sample_training_loss(ScriptedModel(fault),(x)[0, (mask)[0]].detach().cpu().contiguous(),target,
                                         amp="fp32",h0=H0,effective_loss=LOSS)
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError,"no gradient path"):
            sample_training_loss(ScriptedModel(),(x)[0, (mask)[0]].detach().cpu().contiguous(),target,amp="fp32",h0=H0,effective_loss=LOSS)
        huge = dict(LOSS,plate=1e40)
        with self.assertRaisesRegex(ValueError,"effective loss.plate.*FP32"):
            sample_training_loss(ScriptedModel(),(x)[0, (mask)[0]].detach().cpu().contiguous(),target,amp="fp32",h0=H0,effective_loss=huge)

    def test_formal_reference_graph_cannot_supply_model_gradient(self):
        x, mask, target = self.inputs()
        xyz = x[0, mask[0]].contiguous()
        a, b = ScriptedModel(), ScriptedModel()
        # Same numeric reference, but a spurious graph back to b.raw.
        linked_center = target.center + (b.raw[:2, :3] - b.raw[:2, :3].detach())
        linked_center.retain_grad()
        linked = Plate(linked_center, target.rotation, target.extent, target.thickness)
        expected = sample_training_loss(a, xyz, target, amp="fp32",
                                        h0=H0, effective_loss=LOSS)
        actual = sample_training_loss(b, xyz, linked, amp="fp32",
                                      h0=H0, effective_loss=LOSS)
        torch.testing.assert_close(actual.loss, expected.loss, rtol=0., atol=0.)
        expected.loss.backward()
        actual.loss.backward()
        self.assertIsNone(linked_center.grad)
        torch.testing.assert_close(b.raw.grad, a.raw.grad, rtol=0., atol=0.)
        torch.testing.assert_close(b.logits.grad, a.logits.grad, rtol=0., atol=0.)
        # A differentiable reference alone must not disguise a fully frozen model.
        frozen = ScriptedModel().requires_grad_(False)
        label = Plate(*(v.detach().clone().requires_grad_() for v in target.tensors()))
        with self.assertRaisesRegex(RuntimeError, "no gradient path"):
            sample_training_loss(frozen, xyz, label, amp="fp32",
                                 h0=H0, effective_loss=LOSS)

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
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale()
            dataset = PlateDataset(index)
            sample = dataset[1]  # two reference plates
        self.assertEqual(sample["target_plates"]["center"].shape[0],2)
        m = RGFormer(cfg["model"]).to(device).train()
        m.initialize_for_training(h0)
        m.set_runtime(compute=cfg["compute"],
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
        self.assertTrue(all(torch.isfinite(v) and
                            v.dtype == (torch.float64 if name in ERROR_METRIC_NAMES else torch.float32)
                            and not v.requires_grad for name, v in metrics.items()))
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


    def test_real_native_stage_thickness_gradient_reaches_head(self):
        """Actual two ADDs + terminal EOS, not a replacement loss/model."""
        from rgformer.geometry import stack_plates

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale()
            sample = PlateDataset(index)[1]
        cfg["train"]["stages"][0]["train"] = {
            "loss_scale": {"plate": 1.7, "eos": 1.2},
            "smooth_l1_beta_multiplier": 1.5}
        effective = resolve_stages(cfg)[0].effective_loss
        beta = effective["smooth_l1_beta"]
        stage, tw = effective["plate"], effective["thickness_weight"]
        h0 = float(torch.tensor(h0))
        points = sample["xyz"]
        for amp, cp in (("fp32", False), ("bf16", True)):
            with self.subTest(amp=amp, checkpoint=cp):
                torch.manual_seed(141)
                model = RGFormer(cfg["model"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(compute=cfg["compute"],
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
                    memory = model.encode(points)
                    state = model.init_decode_state(memory)
                    prev, plates = None, []
                    for _ in range(2):
                        out, state = model.decode_step(memory, state, prev_plate=prev)
                        prev = out.plate
                        plates.append(prev)
                    baseline = stack_plates(plates)
                del memory, state, out, prev, plates
                target_h = baseline.thickness + h0 * torch.tensor([[.01], [-.25]])
                target = Plate(baseline.center, baseline.rotation, baseline.extent, target_h)
                ratio = (target_h.double() - baseline.thickness.double()).abs() / h0
                radial = torch.where(ratio < beta, ratio.square() / (2*beta),
                                     ratio - beta/2)
                expected_loss = (radial.mean() * tw * stage).float()
                expected_g = (stage * tw / (2*h0) * (baseline.thickness.double() - target_h.double()).sign()
                              * (ratio / beta).clamp_max(1.)).float()
                self.assertTrue(expected_g.ne(0.).all())
                torch.random.set_rng_state(rng)
                seen = []
                def capture(_module, _args, output):
                    output.plate.thickness.retain_grad()
                    seen.append(output)
                handle = heads.register_forward_hook(capture)
                try:
                    result = sample_training_loss(model, points, target,
                        amp=amp, h0=h0, effective_loss=effective)
                    self.assertEqual(len(seen), 3)
                    torch.testing.assert_close(result.metrics["weighted_thickness_loss"],
                                               (radial.mean() * tw).float())
                    torch.testing.assert_close(result.metrics["thickness_mae_normalized"],
                                               (target_h.double() - baseline.thickness.double()).abs().mean())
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


    def test_checkpoint_reverse_real_sample(self):
        """One genuine multi-plate objective with and without rematerialization."""
        from copy import deepcopy
        from rgformer.optimization import apply_stage_freeze

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale()
            sample = PlateDataset(index)[1]
        points = sample["xyz"]
        target = Plate.from_mapping(sample["target_plates"])
        self.assertEqual(target.center.shape[0], 2)
        cfg["model"]["decoder"]["dropout"] = .12
        cfg["model"]["prediction_heads"]["dropout"] = .1
        for amp, freeze_decoder in (("fp32", True), ("bf16", False)):
            with self.subTest(amp=amp, freeze_decoder=freeze_decoder):
                torch.manual_seed(35301)
                base = RGFormer(cfg["model"]).train()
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
                    model.set_runtime(compute=dict(cfg["compute"], attention_query_chunk=4),
                        checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), requested))
                    torch.manual_seed(35302)
                    result = sample_training_loss(model, points, target,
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


    def test_real_native_eos_stage_gradients_reach_fp32_head(self):
        """Actual N+1 geometry/history and native EOS, including BF16 replay."""
        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale()
            dataset = PlateDataset(index)
            samples = [dataset[i] for i in (0, 1)]
        for amp, cp in (("fp32", False), ("bf16", True)):
            for sample, bias, weight in ((samples[0], 0., .23),
                                         (samples[1], 30., 2.7),
                                         (samples[1], -30., .41)):
                target = Plate.from_mapping(sample["target_plates"])
                n = target.center.shape[0]
                with self.subTest(amp=amp, checkpoint=cp, n=n, bias=bias, weight=weight):
                    torch.manual_seed(142)
                    model = RGFormer(cfg["model"]).train()
                    model.initialize_for_training(h0)
                    model.set_runtime(compute=cfg["compute"],
                        checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), cp))
                    heads = model.prediction_heads
                    last = heads.eos.last
                    # Controlled wrong ADD (+30) or wrong terminal (-30)
                    # without replacing the actual prediction or loss paths.
                    with torch.no_grad():
                        last.weight.zero_()
                        last.bias.fill_(bias)
                    seen = []
                    def capture(_module, _args, output):
                        output.eos_logits.retain_grad()
                        seen.append(output.eos_logits)
                    handle = heads.register_forward_hook(capture)
                    effective = dict(LOSS, plate=1.4, eos=weight)
                    try:
                        result = sample_training_loss(
                            model, sample["xyz"],
                            target, amp=amp, h0=h0, effective_loss=effective)
                        self.assertEqual(len(seen), n+1)
                        actual = torch.cat(seen)
                        self.assertEqual(actual.dtype, torch.float32)
                        self.assertTrue(actual.eq(bias).all())
                        ref = actual.detach().double().requires_grad_()
                        base = .5 * (F.softplus(ref[:-1]).mean() + F.softplus(-ref[-1]))
                        wanted, = torch.autograd.grad(base * float(actual.new_tensor(weight)), ref)
                        torch.testing.assert_close(result.metrics["loss_eos"], base.float())
                        expected_loss = (effective["plate"] * result.metrics["loss_plate"]
                                         + weight * result.metrics["loss_eos"])
                        torch.testing.assert_close(result.loss, expected_loss)
                        self.assertTrue(all(not x.requires_grad for x in result.metrics.values()))
                        result.loss.backward()
                        g = torch.cat([v.grad for v in seen])
                        torch.testing.assert_close(g, wanted.float(), rtol=5e-6, atol=0.)
                        torch.testing.assert_close(last.bias.grad, g.sum().reshape(1),
                                                   rtol=1e-5, atol=1e-7)
                        self.assertTrue(torch.isfinite(last.weight.grad).all())
                        self.assertTrue(last.weight.grad.ne(0.).any())
                        self.assertTrue(heads.center.last.weight.grad.ne(0.).any())
                    finally:
                        handle.remove()


    def test_host_assignment_preserves_real_sample_objective_and_gradients(self):
        from rgformer import losses

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale()
            sample = PlateDataset(index)[1]
        targets = sample["target_plates"]
        self.assertGreater(len(targets["center"]), 1)
        reordered = dict(sample, target_plates={k: v.flip(0) for k, v in targets.items()})
        effective = resolve_stages(cfg)[0].effective_loss
        for amp, cp in (("fp32",False),("bf16",True)):
            with self.subTest(amp=amp,checkpoint=cp):
                torch.manual_seed(35001)
                model = RGFormer(cfg["model"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder","structure","decoder"),cp))
                results = []
                for chunk, current in ((losses.DEFAULT_PAIR_CHUNK, sample),
                                       (1, sample), (1, reordered)):
                    torch.manual_seed(35002)
                    model.zero_grad(set_to_none=True)
                    result = sample_training_loss(
                        model, current["xyz"], Plate.from_mapping(current["target_plates"]),
                        amp=amp, h0=h0, effective_loss=effective, pair_chunk=chunk)
                    result.loss.backward()
                    metrics = result.metrics
                    results.append((metrics,{name: None if p.grad is None else p.grad.clone()
                                            for name,p in model.named_parameters()}))
                for metrics, grads in results[1:]:
                    for name, value in results[0][0].items():
                        torch.testing.assert_close(metrics[name],value,rtol=0,atol=0)
                    for name, value in results[0][1].items():
                        if value is None:
                            self.assertIsNone(grads[name],name)
                        else:
                            torch.testing.assert_close(grads[name],value,rtol=0,atol=0,msg=name)
                self.assertTrue(any(v is not None and v.abs().sum().item() > 0
                                    for v in results[1][1].values()))

    def test_real_rollout_depends_on_observation_and_count_not_reference_geometry(self):
        """Same observation/RNG: changed references cannot change predicted history."""
        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale()
            sample = PlateDataset(index)[1]
        target = Plate.from_mapping(sample["target_plates"])
        self.assertEqual(target.center.shape[0], 2)
        reordered = take_plates(target, torch.tensor([1, 0]))
        changed = Plate(reordered.center + .125, reordered.rotation,
                        reordered.extent * .75, reordered.thickness * 1.2)
        short = take_plates(target, torch.tensor([0]))
        torch.manual_seed(46201)
        model = RGFormer(cfg["model"]).train()
        model.initialize_for_training(h0)
        model.set_runtime(compute=cfg["compute"],
                          checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), True))
        with torch.no_grad():
            for name in ("center", "rotation", "extent", "thickness", "eos"):
                getattr(model.prediction_heads, name).last.weight.normal_(std=.01)
            # Deliberately prefer early EOS; training must still consume all ADDs.
            model.prediction_heads.eos.last.bias.fill_(20.)

        traces = []
        for reference in (target, changed, short):
            torch.manual_seed(46202)
            model.zero_grad(set_to_none=True)
            calls = []
            step = model.decode_step
            def capture(memory, state, prev_plate=None):
                out, next_state = step(memory, state, prev_plate=prev_plate)
                calls.append((prev_plate, out, next_state.next_index))
                return out, next_state

            with patch.object(model, "decode_step", side_effect=capture):
                result = sample_training_loss(model, sample["xyz"], reference,
                                              amp="fp32", h0=h0, effective_loss=LOSS)
            n = reference.center.shape[0]
            self.assertEqual(len(calls), n + 1)
            self.assertIsNone(calls[0][0])
            self.assertEqual([c[2] for c in calls], list(range(1, n + 2)))
            for t in range(1, n + 1):
                self.assertIs(calls[t][0], calls[t - 1][1].plate)
            self.assertGreater(calls[0][1].eos_logits.item(), 0.)
            # Terminal EOS must depend on the earlier geometry even without
            # the matching loss. Its own unused geometry receives no gradient.
            last = calls[-1][1]
            g, = torch.autograd.grad(F.softplus(-last.eos_logits).sum(),
                                    calls[0][1].geometry_raw, retain_graph=True)
            self.assertTrue(torch.isfinite(g).all() and g.ne(0.).any())
            last.geometry_raw.retain_grad()
            result.loss.backward()
            self.assertIsNone(last.geometry_raw.grad)
            self.assertTrue(torch.isfinite(result.loss))
            self.assertTrue(model.prediction_heads.center.last.weight.grad.ne(0.).any())
            traces.append([(out.geometry_raw.detach().clone(),
                            out.eos_logits.detach().clone()) for _, out, _ in calls])
            del calls, result, last, g

        # The changed N=2 targets affect supervision only; N=1 consumes
        # exactly the same first two predictions, then stops its training loop.
        for other in traces[1:]:
            for (raw, eos), (want_raw, want_eos) in zip(other, traces[0]):
                torch.testing.assert_close(raw, want_raw, rtol=0., atol=0.)
                torch.testing.assert_close(eos, want_eos, rtol=0., atol=0.)

    def test_real_self_history_loss_and_optimizer_update(self):
        """Later EOS supervises earlier live geometry; terminal raw stays unused."""
        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale()
            sample = PlateDataset(index)[1]
        target = Plate.from_mapping(sample["target_plates"])
        self.assertEqual(target.center.shape[0], 2)
        points = sample["xyz"]
        for amp in ("fp32", "bf16"):
            with self.subTest(amp=amp):
                torch.manual_seed(37401)
                model = RGFormer(cfg["model"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), True))
                heads = model.prediction_heads
                # Use ordinary nonzero EOS weights to expose the history path.
                with torch.no_grad():
                    heads.eos.last.weight.normal_(std=.01)
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
                seen = []
                handle = heads.register_forward_hook(
                    lambda _module, _args, output: seen.append(output))
                try:
                    result = sample_training_loss(
                        model, points, target, amp=amp, h0=h0,
                        effective_loss=LOSS)
                finally:
                    handle.remove()
                self.assertEqual(len(seen), 3)
                self.assertTrue(result.loss.requires_grad)
                self.assertTrue(torch.isfinite(result.loss))
                self.assertEqual(result.loss.dtype, torch.float32)
                # Only terminal EOS, without any direct ADD Plate term:
                # a nonzero derivative proves that self-history is live.
                terminal = F.softplus(-seen[-1].eos_logits).sum()
                history_grads = torch.autograd.grad(
                    terminal, (seen[0].geometry_raw, seen[1].geometry_raw),
                    retain_graph=True)
                for grad in history_grads:
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertTrue(grad.ne(0).any())
                for output in seen:
                    output.geometry_raw.retain_grad()
                    output.eos_logits.retain_grad()
                weights = [head.last.weight for head in
                           (heads.center, heads.rotation, heads.extent,
                            heads.thickness, heads.eos)]
                before = [weight.detach().clone() for weight in weights]
                result.loss.backward()
                self.assertIsNone(seen[-1].geometry_raw.grad)
                for output in seen[:-1]:
                    self.assertTrue(torch.isfinite(output.geometry_raw.grad).all())
                    self.assertTrue(output.geometry_raw.grad.ne(0).any())
                for output in seen:
                    self.assertTrue(torch.isfinite(output.eos_logits.grad).all())
                    self.assertTrue(output.eos_logits.grad.ne(0).any())
                for value in result.metrics.values():
                    self.assertFalse(value.requires_grad)
                    self.assertIsNone(value.grad_fn)
                    self.assertTrue(torch.isfinite(value))
                optimizer.step()
                for weight, old in zip(weights, before):
                    self.assertTrue(torch.isfinite(weight).all())
                    self.assertFalse(torch.equal(weight, old))

    def test_cpu_bf16_checkpoint(self):
        self._sample("cpu","bf16",True)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "target CUDA BF16 device unavailable")
    def test_cuda_bf16_checkpoint(self):
        self._sample("cuda","bf16",True)


if __name__ == "__main__":
    unittest.main()
