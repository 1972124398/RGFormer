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
                    metric, value = losses._reduce_matched_plate(match.terms, stage)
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


    def test_d4_native_mean_gather_broadcast_and_empty_prefix(self):
        from rgformer import losses

        row, perm = losses._d4_indices(torch.device("cpu"))
        rng = torch.Generator().manual_seed(371)
        # Noncontiguous prefixes and broadcasted plate axes are both used
        # without a per-permutation copy of live geometry.
        p = torch.randn(3, 2, 4, 3, generator=rng).transpose(0, 1).requires_grad_()
        q = torch.randn(1, 3, 4, 3, generator=rng).requires_grad_()
        c = torch.randn(2, 1, 3, generator=rng).requires_grad_()
        r = torch.randn(1, 3, 3, generator=rng).requires_grad_()
        h = torch.ones(2, 3)
        for beta in (.02, .7, 2.):
            def cost(recompute):
                return losses._pair_terms(
                    c, r, p, q, h, h, corner_indices=row, permutations=perm,
                    beta=beta, h0=1., thickness_weight=0., recompute=recompute).corner
            result = cost(True)
            delta = (c-r)[..., None, None, :] + (p.unsqueeze(-2)-q.unsqueeze(-3))
            # The independent full graph uses the same mathematical
            # center and relative-coordinate difference.
            ref = full_graph_d4_reference(delta, beta, row, perm)
            self.assertEqual(result.shape, (2, 3))
            torch.testing.assert_close(result, ref, rtol=3e-6, atol=2e-7)
            got = torch.autograd.grad(result.sum(), (p, q, c, r))
            want = torch.autograd.grad(ref.sum(), (p, q, c, r))
            for actual, expected in zip(got, want):
                torch.testing.assert_close(actual, expected, rtol=4e-6, atol=3e-7)
            with torch.no_grad():
                detached = cost(False)
            torch.testing.assert_close(detached, result, rtol=0., atol=0.)
            self.assertFalse(detached.requires_grad)

        empty = torch.empty((2, 0, 4, 4, 3), requires_grad=True)
        minimum = losses._d4_minimum(empty, .02, row, perm)
        self.assertEqual(minimum.values.shape, (2, 0))
        self.assertFalse(minimum.values.requires_grad)
        scalar = torch.randn(4, 4, 3, generator=rng)
        value = losses._d4_minimum(scalar, .02, row, perm).values
        self.assertEqual(value.shape, torch.Size([]))
        torch.testing.assert_close(value, full_graph_d4_reference(scalar, .02, row, perm))


    def test_selected_d4_native_radial_graph_all_permutations_and_ties(self):
        from rgformer import losses

        row, perm = losses._d4_indices(torch.device("cpu"))
        base = torch.full((10, 4, 4, 3), 2.)
        for i in range(8):
            base[i, row, perm[i]] = torch.tensor(
                [[.1,.2,.3], [.4,.3,.2], [.7,.1,.2], [.8,.3,.4]])
        base[8].fill_(.125)
        base[9, row, perm[3]] = 0.
        base.requires_grad_()
        result = losses._d4_minimum(base, .7, row, perm)
        torch.testing.assert_close(result.values, full_graph_d4_reference(base, .7, row, perm))
        self.assertEqual(result.indices[:8].tolist(), list(range(8)))
        self.assertIn(result.indices[8].item(), range(8))
        self.assertEqual(result.indices[9].item(), 3)
        self.assertEqual(result.values[9].item(), 0.)
        self.assertFalse(result.values.requires_grad)
        self.assertFalse(result.indices.requires_grad)

    def test_matched_recompute_only_selected_live_vectors_and_raw_gradients(self):
        from rgformer import losses
        from torch.utils.checkpoint import checkpoint

        rng = torch.Generator().manual_seed(371)
        p_raw = torch.randn(3, 12, generator=rng).requires_grad_()
        q_raw = (p_raw.detach()[[2,0,1]] + .15 *
                 torch.randn(3, 12, generator=rng)).requires_grad_()
        beta, h0, tw = .17, .08, .13
        for amp in (False, True):
            p = parameterize_plate(p_raw, 1e-6)
            q = parameterize_plate(q_raw, 1e-6)
            calls = []
            original_norm = losses.spatial_norm

            def observe(delta):
                calls.append((tuple(delta.shape), torch.is_grad_enabled(),
                              delta.requires_grad))
                return original_norm(delta)

            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                with patch.object(losses, "spatial_norm", side_effect=observe), \
                        patch.object(losses, "linear_sum_assignment",
                                     wraps=linear_sum_assignment) as solve:
                    match = match_plate_set(p, q, beta, h0, tw, pair_chunk=4)
                solve.assert_called_once()
                self.assertEqual(calls[-2:], [((3,4,4,3), False, False),
                                               ((3,4,3), True, True)])
                self.assertTrue(all(not grad and not req for _, grad, req in calls[:-1]))
                self.assertFalse(match.row_indices.requires_grad)
                self.assertFalse(match.col_indices.requires_grad)
                matrix = plate_cost_matrix(p, q, beta, h0, tw, pair_chunk=4)
                torch.testing.assert_close(match.terms.total,
                    matrix[match.row_indices, match.col_indices], rtol=0., atol=0.)
                self.assertEqual(match.terms._fields,
                    ("corner", "weighted_thickness", "thickness_mae_normalized"))
                self.assertFalse(hasattr(match.terms, "__dict__"))

                def replay(a, b):
                    return matched_plate_cost(
                        take_plates(parameterize_plate(a, 1e-6), match.row_indices),
                        take_plates(parameterize_plate(b, 1e-6), match.col_indices),
                        beta, h0, tw)

                recomputed = checkpoint(replay, p_raw, q_raw, use_reentrant=False)
            # An independent FP64 explicit eight-permutation formula
            # differentiates through the original raw parameters on both sides.
            pd = Plate(*(v.double() for v in p.tensors()))
            qd = Plate(*(v.double() for v in q.tensors()))
            expected = torch.stack([direct_pair(pd, qd, i, j, beta, h0, tw)
                for i, j in zip(match.row_indices.tolist(), match.col_indices.tolist())])
            torch.testing.assert_close(match.terms.total, expected.float(), rtol=5e-6, atol=2e-7)
            torch.testing.assert_close(recomputed, match.terms.total, rtol=0., atol=0.)
            upstream = torch.tensor([-.5, 1., .7])
            g = torch.autograd.grad(match.terms.total, (p_raw, q_raw), upstream, retain_graph=True)
            ref = torch.autograd.grad(expected, (p_raw, q_raw), upstream.double())
            check = torch.autograd.grad(recomputed, (p_raw, q_raw), upstream)
            for actual, want, again in zip(g, ref, check):
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(actual, want, rtol=3e-5, atol=8e-7)
                torch.testing.assert_close(actual, again, rtol=0., atol=0.)
                for group in (actual[:, :3], actual[:, 3:9], actual[:, 9:11], actual[:, 11:]):
                    self.assertTrue(group.ne(0.).any())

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


    def test_public_matched_plate_total_native_thickness_tangent(self):
        """Native thickness combines directly with the selected corner."""
        from torch.autograd import forward_ad as ad

        for tw in (0., .5):
            p0 = axis_plates([.25, 10.25], thickness=1.25)
            q = list(d4_representations(axis_plates([10., 0.], thickness=1.)))[5]
            p = Plate(p0.center.clone().requires_grad_(), p0.rotation, p0.extent,
                      p0.thickness.clone().requires_grad_())
            dc = torch.tensor([[.2, 0., 0.], [-.3, 0., 0.]])
            dh = torch.tensor([[.3], [-.4]])
            base = match_plate_set(p, q, 1., 1., tw, pair_chunk=1)
            with ad.dual_level():
                a = Plate(ad.make_dual(p.center, dc), p.rotation, p.extent,
                          ad.make_dual(p.thickness, dh))
                match = match_plate_set(a, q, 1., 1., tw, pair_chunk=1)
                self.assertEqual(match.col_indices.tolist(), [1, 0])
                primal, tangent = ad.unpack_dual(match.terms.total)
                torch.testing.assert_close(primal, base.terms.total)
                torch.testing.assert_close(tangent, .25 * (dc[:, 0] + tw * dh[:, 0]))
                self.assertIsNone(ad.unpack_dual(plate_cost_matrix(a, q, 1., 1., tw)).tangent)
                self.assertFalse(hasattr(match.terms, "_joint_pair_parameters"))
                for actual, expected in zip(torch.autograd.grad(primal.sum(),
                                                 (p.center, p.thickness)),
                                            torch.autograd.grad(base.terms.total.sum(),
                                                 (p.center, p.thickness))):
                    torch.testing.assert_close(actual, expected)


    def test_native_thickness_fp32_values_first_gradients_and_tangent(self):
        """Independent SmoothL1 reference for zero, quadratic, beta and linear."""
        from torch.autograd import forward_ad as ad

        for beta, h0, weight in ((.5, .5, .25), (.125, .08, .031), (.5, .5, 0.)):
            x = torch.tensor([0., beta*h0/2, beta*h0, 2*beta*h0],
                             requires_grad=True)
            d = torch.tensor([2., -1., 3., -.5])
            ref = weight * F.smooth_l1_loss(x / h0, torch.zeros_like(x),
                                           beta=beta, reduction="none")
            for enabled in (False, True):
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
                    actual = _weighted_thickness_rho(x, beta, h0, weight)
                    self.assertEqual(actual.dtype, torch.float32)
                    torch.testing.assert_close(actual, ref)
                    grad, = torch.autograd.grad(actual, x, d)
                    expected, = torch.autograd.grad(ref, x, d, retain_graph=True)
                    torch.testing.assert_close(grad, expected, rtol=2e-6, atol=1e-8)
                    with ad.dual_level():
                        dual = _weighted_thickness_rho(ad.make_dual(x, d), beta, h0, weight)
                        primal, tangent = ad.unpack_dual(dual)
                        torch.testing.assert_close(primal, ref)
                        torch.testing.assert_close(tangent, expected, rtol=2e-6, atol=1e-8)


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

    def test_native_nonnegative_mean_values_and_gradients(self):
        # Ordinary sample values, strided inputs and singleton reductions.
        x = torch.tensor([[.1, .3, .6, .8],
                          [0., .2, .4, 1.2]]).T.contiguous().T.requires_grad_()
        self.assertFalse(x.is_contiguous())
        upstream = torch.tensor([1.7, -.23])
        for dim in (-1, 1):
            with self.subTest(dim=dim):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    actual = _mean_nonnegative(x, dim)
                expected = x.detach().double().mean(dim=dim).float()
                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(actual, expected)
                with torch.no_grad():
                    frozen = _mean_nonnegative(x, dim)
                    self.assertFalse(frozen.requires_grad)
                    torch.testing.assert_close(actual, frozen)
                grad, = torch.autograd.grad(actual, x, upstream)
                reference = (upstream / 4)[:, None].expand_as(x)
                torch.testing.assert_close(grad, reference)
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

    def test_native_weighted_plate_mean_and_detached_metric(self):
        for items in ([.125], [0.], [.03125, .0625, .125], [0., .2, 0., .7]):
            for weight in (.23, 1., 1.7):
                with self.subTest(items=items, weight=weight):
                    costs = torch.tensor(items, requires_grad=True)
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        metric, value = _weighted_plate_values(costs, weight)
                    expected = costs.detach().double().mean().float()
                    torch.testing.assert_close(metric, expected)
                    torch.testing.assert_close(value, weight * expected)
                    self.assertEqual(metric.dtype, torch.float32)
                    self.assertEqual(value.dtype, torch.float32)
                    self.assertFalse(metric.requires_grad)
                    self.assertTrue(value.requires_grad)
                    with torch.no_grad():
                        other_metric, other_value = _weighted_plate_values(costs, weight)
                        self.assertFalse(other_metric.requires_grad)
                        self.assertFalse(other_value.requires_grad)
                        torch.testing.assert_close(other_metric, metric)
                        torch.testing.assert_close(other_value, value)
                    upstream = torch.tensor(-.75)
                    grad, = torch.autograd.grad(value, costs, upstream)
                    torch.testing.assert_close(
                        grad, torch.full_like(costs, -.75 * weight / len(items)))
        # An invalid cost is never converted into a usable finite loss.
        for invalid in (float("inf"), float("nan")):
            metric, value = _weighted_plate_values(torch.tensor([invalid, 0.]), 2.)
            self.assertFalse(torch.isfinite(metric))
            self.assertFalse(torch.isfinite(value))

    def test_native_stage_plate_reduction_of_actual_matched_geometry(self):
        from rgformer.losses import _reduce_matched_plate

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
                        metric, value = _reduce_matched_plate(match.terms, stage)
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

    def test_balanced_eos_stable_forward_ad(self):
        """EC-221: signed ADD/EOS directions before the stage/count rounding."""
        from decimal import Decimal, localcontext
        from torch.autograd import forward_ad as ad
        from rgformer.losses import _reduce_balanced_eos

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
                                dual, weight)
                        primal, direction = ad.unpack_dual(result.value)
                        torch.testing.assert_close(primal, value0, atol=0., rtol=0.)
                        torch.testing.assert_close(result.metric, metric0, atol=0., rtol=0.)
                        self.assertIsNone(ad.unpack_dual(result.metric).tangent)
                        torch.testing.assert_close(direction, expected, atol=0., rtol=9e-6)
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

    def test_rectangular_cost_matrix_and_conflicting_global_assignment(self):
        from rgformer import losses
        from torch.autograd import forward_ad as ad

        torch.manual_seed(370)
        raw = torch.randn(3, 12, requires_grad=True)
        p = parameterize_plate(raw, 1e-6)
        q = parameterize_plate(torch.randn(5, 12), 1e-6)
        beta, h0, tw = .07, .13, .031
        expected = brute_matrix(p, q, beta, h0, tw).detach()
        for chunk in (1, 2, 7, 12, losses.DEFAULT_PAIR_CHUNK):
            with self.subTest(chunk=chunk), torch.autocast("cpu", dtype=torch.bfloat16):
                matrix = plate_cost_matrix(p, q, beta, h0, tw, pair_chunk=chunk)
                self.assertEqual(matrix.shape, (3, 5))
                self.assertEqual(matrix.dtype, torch.float32)
                self.assertFalse(matrix.requires_grad)
                torch.testing.assert_close(matrix, expected, rtol=4e-6, atol=4e-7)
                # Even the private builder has the detached-matrix contract.
                with ad.dual_level():
                    dual = Plate(ad.make_dual(p.center, torch.ones_like(p.center)),
                                 p.rotation, p.extent, p.thickness)
                    device_cost = losses._plate_cost_matrix(
                        dual, q, beta, h0, tw, pair_chunk=chunk, host_assignment=False)
                    self.assertFalse(device_cost.requires_grad)
                    self.assertIsNone(ad.unpack_dual(device_cost).tangent)
                    torch.testing.assert_close(device_cost, matrix, rtol=0, atol=0)
                    host_cost = losses._plate_cost_matrix(
                        dual, q, beta, h0, tw, pair_chunk=chunk, host_assignment=True)
                    self.assertEqual(host_cost.dtype, np.float64)
                    self.assertTrue(host_cost.flags.c_contiguous)
                    np.testing.assert_array_equal(host_cost, matrix.numpy())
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
        for threshold in (1, 10**9):
            with patch.object(losses, "_HOST_ASSIGNMENT_MIN_PAIRS", threshold), \
                    patch.object(losses, "linear_sum_assignment",
                                 wraps=linear_sum_assignment) as solve:
                match = match_plate_set(p, q, .02, H0, 0., pair_chunk=1)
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
        expected = plate_cost_matrix(p,q,.07,H0,.031,pair_chunk=8191)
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
        for threshold in (1, 10**9):
            with (patch.object(losses,"_HOST_ASSIGNMENT_MIN_PAIRS",threshold),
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

    def test_sample_native_plate_stage_weight_and_metrics_for_one_and_multiple(self):
        x, mask, targets = self.inputs()
        for n in (1, 2):
            for stage, tw in ((.23, 0.), (1.7, .031), (2.5, .12)):
                with self.subTest(n=n, stage=stage, tw=tw):
                    model = ScriptedModel()
                    target = take_plates(targets, torch.arange(n))
                    effective = dict(LOSS, plate=stage, thickness_weight=tw)
                    result = sample_training_loss(
                        model, x, mask, target, amp="fp32", h0=H0,
                        effective_loss=effective, pair_chunk=1)
                    pred = Plate(*(torch.cat([getattr(o.plate, k) for o in model.outputs[:n]])
                                   for k in target.as_dict()))
                    matrix = brute_matrix(pred, target, effective["smooth_l1_beta"], H0, tw)
                    row, col = linear_sum_assignment(matrix.detach().numpy())
                    plate = matrix[row, col].mean()
                    corner = torch.stack([
                        direct_pair(pred, target, i, j, effective["smooth_l1_beta"], H0, 0.)
                        for i, j in zip(row, col)]).mean()
                    mae = (pred.thickness[row] - target.thickness[col]).abs().mean()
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
                        self.assertEqual(actual.dtype, torch.float32)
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


    def test_real_native_stage_thickness_gradient_reaches_head(self):
        """Actual two ADDs + terminal EOS, not a replacement loss/model."""
        from rgformer.geometry import stack_plates

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index, cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"], seed)[1]
        cfg["train"]["stages"][0]["train"] = {
            "loss_scale": {"plate": 1.7, "eos": 1.2},
            "smooth_l1_beta_multiplier": 1.5}
        effective = resolve_stages(cfg)[0].effective_loss
        beta = effective["smooth_l1_beta"]
        stage, tw = effective["plate"], effective["thickness_weight"]
        h0 = float(torch.tensor(h0))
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
                    result = sample_training_loss(model, points, mask, target,
                        amp=amp, h0=h0, effective_loss=effective)
                    self.assertEqual(len(seen), 3)
                    torch.testing.assert_close(result.metrics["weighted_thickness_loss"],
                                               (radial.mean() * tw).float())
                    torch.testing.assert_close(result.metrics["thickness_mae_normalized"],
                                               (target_h - baseline.thickness).abs().mean())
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


    def test_real_reference_geometry_and_prediction_head_gradients(self):
        """Actual N+1 FP32/BF16 supervision, with ordinary first derivatives."""
        from rgformer.geometry import stack_plates

        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        seed = derive_seed(cfg["train"]["seed"], "space_sampling")
        with SnapshotIndex(cfg["data"]["database"]) as index:
            h0 = index.metadata.thickness_scale(cfg["geometry"]["size_floor_normalized"])
            sample = PlateDataset(index, cfg["data"]["num_points"],
                cfg["data"]["sampling"]["grid_resolution"], seed)[1]
        points, mask = sample["points"][None], sample["point_mask"][None]
        target = Plate.from_mapping(sample["target_plates"])
        for amp, cp, stage in (("fp32", False, 1.7), ("bf16", True, .6)):
            with self.subTest(amp=amp, checkpoint=cp):
                torch.manual_seed(371)
                model = RGFormer(cfg["model"], cfg["geometry"]).train()
                model.initialize_for_training(h0)
                model.set_runtime(sampling_seed=seed,
                    grid_resolution=cfg["data"]["sampling"]["grid_resolution"],
                    compute=cfg["compute"],
                    checkpoint=dict.fromkeys(("encoder", "structure", "decoder"), cp))
                with torch.no_grad():
                    for name in ("center", "rotation", "extent", "thickness", "eos"):
                        getattr(model.prediction_heads, name).last.weight.normal_(std=.01)
                q = Plate(*(v.detach().clone().requires_grad_() for v in target.tensors()))
                effective = dict(LOSS, plate=stage)
                seen = []
                def capture(_module, _args, out):
                    # Only actual forward steps, not checkpoint replay.
                    if len(seen) < 3:
                        seen.append(out)
                handle = model.prediction_heads.register_forward_hook(capture)
                try:
                    result = sample_training_loss(model, points, mask, q, amp=amp,
                                                  h0=h0, effective_loss=effective)
                    self.assertEqual(len(seen), 3)
                    pred = stack_plates([out.plate for out in seen[:2]])
                    beta, tw = effective["smooth_l1_beta"], effective["thickness_weight"]
                    with torch.no_grad():
                        match = match_plate_set(pred, target, beta, h0, tw)
                    pd = Plate(*(v.detach().double() for v in pred.tensors()))
                    qd = Plate(*(v.detach().double().requires_grad_() for v in q.tensors()))
                    b, hh, w = (float(torch.tensor(v)) for v in (beta, h0, tw))
                    expected = stage * torch.stack([direct_pair(pd, qd, i, j, b, hh, w)
                        for i, j in zip(match.row_indices.tolist(), match.col_indices.tolist())]).mean()
                    ref = torch.autograd.grad(expected, qd.tensors())
                    result.loss.backward()
                    for field, want in zip(q.tensors(), ref):
                        self.assertIsNotNone(field.grad)
                        torch.testing.assert_close(field.grad, want.float(), rtol=3e-5, atol=2e-7)
                    for metric in result.metrics.values():
                        self.assertFalse(metric.requires_grad)
                    for name in ("center", "rotation", "extent", "thickness", "eos"):
                        grad = getattr(model.prediction_heads, name).last.weight.grad
                        self.assertIsNotNone(grad)
                        self.assertTrue(torch.isfinite(grad).all())
                        self.assertTrue(grad.ne(0.).any(), name)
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
