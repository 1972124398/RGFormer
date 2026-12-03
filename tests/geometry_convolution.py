"""Small direct-formula tests for the actual GC/CGC modules.

The reference paths materialize full concatenated edges deliberately;
they are independent of production dynamic first-layer decomposition
and chunked geometry statistics, not alternative production backends.
"""
from copy import deepcopy
from contextlib import ExitStack
import math
import random
import itertools
from fractions import Fraction
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from rgformer._defaults import DEFAULT_CONFIG
from rgformer.components import (ChannelAttention, masked_softmax, masked_mean,
                                 masked_mean_std, zero_masked_mean, four_corner_mean, fp32_geometry_tanh,
                                 learned_gate_sigmoid, GroupResidualGate, learned_silu,
                                 learned_gelu, learned_tanh, fp32_softmax, SwiGLU, MLP, RangeSafeLayerNorm)
from rgformer.convolution import (GeometryConvolution, ContinuousGeometryConvolution,
                                  DynamicEdgeMLP, _sum_edge_affine, _mask_owned_edges,
                                  _cgc_log_weights, _cgc_softmax_weights,
                                  _edge_message, _may_have_wide_message_difference,
                                  _normalize_gc_weights, _weighted_message_sum)
from rgformer.neighborhood import Neighborhood, ContinuousGeometry, _scale_statistics
from rgformer.geometry import spatial_norm
from rgformer._fp32_words import _exact_four_term_sum

EPS = 1e-6


def _affine_sum_reference_bits(row):
    value = sum(Fraction.from_float(x) for x in row)
    n = int(abs(value) * (1 << 149))
    cut = max(n.bit_length() - 24, 0)
    q, tail = divmod(n, 1 << cut)
    half = 1 << cut
    if 2*tail > half or (2*tail == half and q & 1):
        q += 1
    if q == 1 << 24:
        q >>= 1
        cut += 1
    if q >= 1 << 23:
        exponent = cut + 1
        bits = ((exponent << 23) | (q & ((1 << 23)-1))
                if exponent < 255 else 255 << 23)
    else:
        bits = q
    return bits - (1 << 31) if value < 0 else bits


def _product_reference_bits(value, unit_exponent=-298):
    """Round an independent Fraction of stored FP32 products to FP32."""
    magnitude = abs(value) * (1 << -unit_exponent)
    assert magnitude.denominator == 1
    n = magnitude.numerator
    cut = max(n.bit_length() - 24, -149 - unit_exponent)
    q, tail = divmod(n, 1 << cut)
    if 2*tail > (1 << cut) or (2*tail == (1 << cut) and q & 1):
        q += 1
    if q == 1 << 24:
        q >>= 1
        cut += 1
    if q >= 1 << 23:
        exponent = cut + unit_exponent + 150
        bits = ((exponent << 23) | (q & ((1 << 23)-1))
                if exponent < 255 else 255 << 23)
    else:
        bits = q
    return bits - (1 << 31) if value < 0 else bits


def _rational_reference_bits(value):
    """Independent nearest-even FP32 rounding of an arbitrary Fraction."""
    n, d = abs(value).as_integer_ratio()
    e = n.bit_length() - d.bit_length()
    if (n < (d << e) if e >= 0 else (n << -e) < d):
        e -= 1
    cut = max(e - 23, -149)
    if cut >= 0:
        d <<= cut
    else:
        n <<= -cut
    q, r = divmod(n, d)
    q += int(2*r > d or (2*r == d and q & 1))
    if q == 1 << 24:
        q >>= 1
        cut += 1
    if q >= 1 << 23:
        exponent = cut + 150
        bits = ((exponent << 23) | (q & ((1 << 23)-1))
                if exponent < 255 else 255 << 23)
    else:
        bits = q
    return bits - (1 << 31) if value < 0 else bits


def gc_config(**overrides):
    cfg = deepcopy(DEFAULT_CONFIG["model"]["gc"])
    cfg.update(bottleneck_dim=3, kernel_hidden_dims=[5], position_hidden_dims=[4],
               weight_hidden_dims=[7], stats_hidden_dims=[5],
               scale_gate_hidden_dims=[6], radius_factor=1.2, use_eigenvalues=True,
               include_unweighted_mean=True)
    cfg.update(overrides)
    return cfg


def example(device="cpu"):
    src = torch.tensor([[[0.,0.,0.],[.6,.1,0.],[1.3,-.2,.1],
                         [3.,.8,-.3],[7.,0.,0.],[99.,99.,99.]],
                        [[0.,0.,0.],[1.,0.,0.],[2.8,.6,0.],
                         [5.,-.1,0.],[99.,99.,99.],[99.,99.,99.]]], device=device)
    src_mask = torch.tensor([[1,1,1,1,1,0],[1,1,1,1,0,0]], device=device, dtype=torch.bool)
    centers = torch.tensor([[0,3,4,0],[0,2,3,0]], device=device)
    anchor_mask = torch.tensor([[1,1,1,0],[1,1,1,0]], device=device, dtype=torch.bool)
    dst = src[torch.arange(2,device=device)[:,None],centers]
    return src,src_mask,dst,anchor_mask,centers


def geometry(args, max_k, chunk):
    return Neighborhood(*args, max_neighbors=max_k, query_chunk=chunk)


def direct_gc(model, x, args):
    """Simple scalar-anchor reference. Select valid neighbors explicitly,
    compute global midpoint medians and population covariances independently.
    """
    src, sm, dst, dm, ci = args
    v = model.source(x.masked_fill(~sm[...,None],0)).masked_fill(~sm[...,None],0)
    batches = []
    for b in range(x.shape[0]):
        ix = torch.nonzero(sm[b],as_tuple=False).flatten()
        scale_edges = []
        for k in model.neighbors:
            edges = []
            kth = []
            for q in range(dst.shape[1]):
                if dm[b,q] and ix.numel():
                    delta = src[b,ix] - dst[b,q]
                    d = torch.linalg.vector_norm(delta,dim=-1)
                    order = d.argsort()[:k]
                    edges.append((ix[order],delta[order],d[order]))
                    kth.append(d[order[-1]])
                else:
                    edges.append(None)
            if kth:
                sorted_d = torch.stack(kth).sort().values
                n=len(kth)
                radius=(sorted_d[(n-1)//2]+sorted_d[n//2])*0.5*model.radius_factor
            else:
                radius=src.new_tensor(0.)
            scale_edges.append((k,edges,radius))
        tokens=[]
        for q in range(dst.shape[1]):
            if not dm[b,q]:
                tokens.append(v.new_zeros(model.out_dim))
                continue
            center=v[b,ci[b,q]]
            us, means, stats, valid=[],[],[],[]
            for scale,(k,edges,radius) in zip(model.scales,scale_edges):
                entry=edges[q]
                if entry is not None:
                    ids,delta,d=entry
                    keep=d<=radius
                    ids,delta,d=ids[keep],delta[keep],d[keep]
                if entry is None or not ids.numel():
                    us.append(v.new_zeros(model.bottleneck_dim))
                    means.append(v.new_zeros(model.bottleneck_dim))
                    stats.append(v.new_zeros(15 if model.use_eigenvalues else 12))
                    valid.append(False)
                    continue
                r=torch.linalg.vector_norm(d)/math.sqrt(len(d))
                r=r.clamp_min(EPS)
                rel=delta/r
                eta=torch.cat((rel,(d/r)[:,None],(r+EPS).log().expand(len(d),1)),dim=-1)
                diff=v[b,ids]-center
                msg=scale.kernel(eta).tanh()*diff+scale.position(eta)
                weight=scale.weight.mlp(torch.cat((center.expand_as(diff),diff,eta),-1)).squeeze(-1)
                weight=weight.sigmoid()*torch.exp(-d.square()/(2*r.square()))
                us.append((msg*weight[:,None]).sum(0)/(EPS+weight.sum()))
                means.append(msg.mean(0))
                mean=rel.mean(0)
                centered=rel-mean
                cov=sum(torch.outer(t,t) for t in centered)/len(d)
                xx,yy,zz=cov[0,0],cov[1,1],cov[2,2]
                stat=torch.cat((rel.new_tensor([len(d)/k]),r.reshape(1),mean,
                    torch.stack((xx,yy,zz,cov[0,1],cov[0,2],cov[1,2],xx+yy+zz))))
                if model.use_eigenvalues:
                    stat=torch.cat((stat,torch.linalg.eigvalsh(cov)))
                stats.append(stat)
                valid.append(True)
            if any(valid):
                weights=model.scale_gate(torch.cat((center,*us))).masked_fill(
                    ~torch.tensor(valid,device=x.device),-torch.inf).softmax(-1)
                fused=(torch.stack(us)*weights[:,None]).sum(0)
                stat=model.statistics(torch.cat(stats))
                unweighted=(torch.stack(means)*weights[:,None]).sum(0)
            else:
                fused=torch.zeros_like(center)
                stat=torch.zeros_like(center)
                unweighted=torch.zeros_like(center)
            parts=[center,fused,stat]
            if model.include_unweighted_mean:
                parts.append(unweighted)
            tokens.append(model.out(torch.cat(parts)))
        batches.append(torch.stack(tokens))
    return torch.stack(batches)


def direct_cgc(model,x,u):
    """Full-pair direct original concatenated dynamic affine."""
    v=model.source(x)
    delta=u[:,None]-u[:,:,None]
    d=torch.linalg.vector_norm(delta,dim=-1)
    diff=v[:,None]-v[:,:,None]
    c=v[:,:,None].expand_as(diff)
    messages=[]
    for r,scale in zip(model.kernel_scales,model.scales):
        eta=torch.cat((delta/r,(d/r)[...,None],
                       torch.full_like(d[...,None],math.log(r+EPS))),dim=-1)
        message=scale.kernel(eta).tanh()*diff+scale.position(eta)
        bias=scale.weight.mlp(torch.cat((c,diff,eta),-1)).squeeze(-1)
        w=(-delta.square().sum(-1)/r**2+bias).softmax(-1)
        messages.append((w[...,None]*message).sum(-2))
    alpha=model.scale_gate(torch.cat((v,*messages),-1)).softmax(-1)
    return model.out(torch.cat((v,(torch.stack(messages,-2)*alpha[...,None]).sum(-2)),-1))


class TestNeighborhood(unittest.TestCase):
    def test_gc_mean_cancellation_keeps_stored_signed_residual(self):
        """A FP32 sum must not erase the small signed local *mean*."""
        gen = torch.Generator().manual_seed(8301)
        size, k = 512, 8
        positive = torch.rand(size, 4, generator=gen) * .9 + .1
        x = torch.cat((positive, -torch.roll(positive, 1, -1)), dim=-1)
        # Only one stored coordinate changes by one FP32 representable step.
        # Alternate directions; no source coordinate is invented by the test.
        x[::2, 5] = torch.nextafter(x[::2, 5], torch.zeros_like(x[::2, 5]))
        x[1::2, 3] = torch.nextafter(x[1::2, 3], torch.zeros_like(x[1::2, 3]))
        raw = torch.zeros(size + 4, k + 1, 3)
        mask = torch.zeros(size + 4, k + 1, dtype=torch.bool)
        raw[:size, :k, 0] = x
        raw[:size, :k, 1] = torch.roll(x, 3, -1) * .25
        raw[:size, :k, 2] = .125
        mask[:size, :k] = True
        # Cover all three mean axes, an ordinary unbalanced row, exact
        # cancellation, single neighbor and entirely empty neighborhoods.
        raw[::3, :k] = raw[::3, :k, [2, 0, 1]]
        raw[1::3, :k] = raw[1::3, :k, [1, 2, 0]]
        raw[-4, :2] = torch.tensor([[.125, .25, .5], [.5, -.125, .375]])
        mask[-4, :2] = True
        raw[-3, :k, 0] = torch.tensor([.125, -.125, .25, -.25] * 2)
        raw[-3, :k, 1] = torch.tensor([.25, .25, -.25, -.25] * 2)
        raw[-3, :k, 2] = .125
        mask[-3, :k] = True
        raw[-2, 0] = torch.tensor([.375, -.25, .125])
        mask[-2, 0] = True
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for order in (torch.arange(k+1), torch.tensor([8, 3, 6, 0, 4, 1, 7, 2, 5])):
                for mixed in (False, True) if (device == "cpu" or
                        torch.cuda.is_bf16_supported()) else (False,):
                    with self.subTest(device=device, order=order.tolist(), bf16=mixed):
                        m = mask[:, order].to(device)
                        raw_device = raw[:, order].to(device)
                        coords = raw_device.masked_fill(~m[..., None], float("nan"))
                        clean = coords.masked_fill(~m[..., None], 0)
                        distance = spatial_norm(clean)
                        with patch("rgformer.neighborhood._COVARIANCE_REPAIR_EDGES", 48):
                            with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed):
                                rms, stat = _scale_statistics(coords, distance, m,
                                                              k+1, True)
                        self.assertTrue(stat.isfinite().all())
                        self.assertEqual(stat[-1].count_nonzero().item(), 0)
                        self.assertEqual(stat[-3, 2:4].count_nonzero().item(), 0)
                        # Independent FP64 reference from the stored FP32 input,
                        # without the production binary-unit or summation path.
                        counts = m.sum(-1).clamp_min(1).double()
                        expected = ((clean.double().sum(-2) / counts[:, None]) /
                                    rms.double()).float()
                        torch.testing.assert_close(stat[:, 2:5], expected,
                                                   rtol=4e-6, atol=0.)
                        # Reproduce the *old* plain FP32 mean using the actual
                        # current RMS, to ensure this test really exercises a
                        # defect and not simply already-exact ordinary rows.
                        exponent = (torch.frexp(rms).exponent - 1).clamp_max(126)
                        unit = torch.ldexp(torch.ones_like(rms), exponent)
                        work = clean / unit[:, None]
                        old = (work.sum(-2) / counts.float()[:, None]) / (rms / unit)
                        lost = (old[:size] == 0) & (expected[:size] != 0)
                        self.assertGreater(lost.sum().item(), 70)
                        # A normal, non-cancelling coordinate keeps the
                        # previous simple FP32 value exactly.
                        torch.testing.assert_close(stat[-4, 2:5], old[-4],
                                                   rtol=0., atol=0.)
                        near = (expected[:size].abs() > 1e-9) & (expected[:size].abs() < 1e-6)
                        self.assertGreater(near.sum().item(), 200)
                        self.assertTrue((stat[:size, 2:5][near] * expected[:size][near] > 0).all())

    def test_gc_mean_cancellation_reaches_real_statistics_mlp_and_vjp(self):
        """Actual GC, after sorted KNN and self-neighbor, consumes signed mean."""
        values = [.5981238484382629, .18637560307979584,
                  .8254117965698242, .2087506204843521,
                  -.2087506353855133, -.5981238484382629,
                  -.18637560307979584, -.8254117965698242]
        base = [[0., 0., 0.]] + [[v, 0., 0.] for v in values]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            src = torch.tensor([base + [[float("nan")]*3], [[0.,0.,0.]]*10],
                               device=device)
            sm = torch.tensor([[True]*9+[False], [False]*10], device=device)
            ci = torch.tensor([[0, 1, 0], [0, 0, 0]], device=device)
            am = torch.tensor([[True, True, False], [False]*3], device=device)
            dst = src.gather(1, ci[..., None].expand(-1, -1, 3))
            dst = dst.masked_fill(~am[..., None], float("nan"))
            cfg = gc_config(radius_factor=4., stats_hidden_dims=[],
                            use_eigenvalues=False, include_unweighted_mean=False)
            gc = GeometryConvolution(4, 4, [9], cfg).to(device)
            amplifier = 2.**23
            with torch.no_grad():
                gc.statistics.first.weight.zero_()
                gc.statistics.first.bias.zero_()
                gc.statistics.first.weight[0, 2] = amplifier
                gc.source.weight.zero_()
                gc.source.bias.zero_()
                gc.source.weight[0, 0] = 1.
                gc.out.weight.zero_()
                gc.out.bias.zero_()
                gc.out.weight[0, 2*gc.bottleneck_dim] = 1.
                gc.out.weight[1, 0] = 1.
            for chunk in (1, 3):
                for mixed in (False, True) if (device == "cpu" or
                        torch.cuda.is_bf16_supported()) else (False,):
                    with self.subTest(device=device, chunk=chunk, bf16=mixed):
                        geom = Neighborhood(src, sm, dst, am, ci, max_neighbors=9,
                                            query_chunk=chunk, distance_mode="direct")
                        scale = gc.prepare(geom, chunk).scales[0]
                        self.assertEqual(scale.mask[0, 0].sum().item(), 9)
                        r = scale.rms[0, 0, 0].double()
                        expected = src[0, :9, 0].double().sum() / (9 * r)
                        self.assertLess(expected.item(), 0.)
                        self.assertGreater(expected.abs().item(), 1e-9)
                        torch.testing.assert_close(scale.stats[0, 0, 2].double(),
                                                   expected, rtol=2e-6, atol=0.)
                        self.assertEqual(scale.stats[~am].count_nonzero().item(), 0)
                        features = torch.linspace(-1., 1., 80, device=device).reshape(2,10,4)
                        features = features.masked_fill(~sm[..., None], float("nan")).requires_grad_()
                        gc.zero_grad(set_to_none=True)
                        with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed):
                            result = gc(features, geom, message_chunk=chunk)
                        self.assertTrue(result.isfinite().all())
                        self.assertEqual(result[~am].count_nonzero().item(), 0)
                        torch.testing.assert_close(result[0, 0, 0].double(),
                            expected*amplifier, rtol=.015 if mixed else 2e-6, atol=0.)
                        (result[0, 0, 0].float() + result[0, 0, 1].float()).backward()
                        torch.testing.assert_close(
                            gc.statistics.first.weight.grad[0, 2].double(), expected,
                            rtol=.015 if mixed else 2e-6, atol=0.)
                        self.assertEqual(features.grad[0, 0, 0].item(), 1.)
                        self.assertEqual(features.grad[~sm].count_nonzero().item(), 0)
                        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                            for p in gc.parameters()))

    def test_cross_covariance_compensates_cancelling_products_and_residual_mean(self):
        """Ordinary FP32 point coordinates, near-zero signed population moments."""
        # The symmetric corpus exposes separately rounded opposing products.
        # The asymmetric corpus also exposes the rounded centering residual.
        gen = torch.Generator().manual_seed(8201)
        size = 512
        a, b, c = torch.rand(3, size, generator=gen) * .25 + .125
        d = (a.double() * c.double() / b.double()).float()
        x = torch.stack((a, -a, b, -b, torch.zeros_like(a)), -1)
        y = torch.stack((c, -c, -d, d, torch.zeros_like(a)), -1)
        symmetric = torch.stack((x, y, torch.zeros_like(x)), -1)
        # This explicit point set gives a true positive xy covariance,
        # although each opposing FP32 product rounds to the same value.
        symmetric[0] = torch.tensor([[.15697215497493744, .369472861289978, 0.],
                                    [-.15697215497493744, -.369472861289978, 0.],
                                    [.31640511751174927, -.18329966068267822, 0.],
                                    [-.31640511751174927, .18329966068267822, 0.],
                                    [0., 0., 0.]])
        # Exactly symmetric products and a constant axis must stay zero.
        symmetric[1] = torch.tensor([[.25, .125, .125], [-.25, -.125, .125],
                                     [.25, -.125, .125], [-.25, .125, .125],
                                     [0., 0., .125]])
        gen = torch.Generator().manual_seed(8202)
        k = 7
        x = torch.rand(size, k, generator=gen) * .6 - .2
        y = torch.rand(size, k, generator=gen) * .5 - .15
        xd = x.double()
        coef = xd - xd.mean(-1, keepdim=True)
        j = coef.abs().argmax(-1, keepdim=True)
        partial = (coef * y.double().scatter(-1, j, 0.)).sum(-1, keepdim=True)
        y = y.scatter(-1, j, (-partial / coef.gather(-1, j)).float())
        asymmetric = torch.stack((x, y, torch.rand(size, k, generator=gen) * .2), -1)

        raw = torch.zeros(2 * size + 2, k + 2, 3)
        mask = torch.zeros(raw.shape[:-1], dtype=torch.bool)
        raw[:size, :5], mask[:size, :5] = symmetric, True
        raw[size:2*size, :k], mask[size:2*size, :k] = asymmetric, True
        raw[-2, 0], mask[-2, 0] = torch.tensor([.2, -.1, .15]), True
        # Rotate the coordinate names to exercise every off-diagonal entry.
        raw[2:size:3] = raw[2:size:3, :, [2, 0, 1]]
        raw[3:size:3] = raw[3:size:3, :, [1, 2, 0]]
        raw[size+1:2*size:3] = raw[size+1:2*size:3, :, [2, 0, 1]]
        raw[size+2:2*size:3] = raw[size+2:2*size:3, :, [1, 2, 0]]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            raw_device, valid = raw.to(device), mask.to(device)
            for order in (torch.arange(k + 2), torch.tensor([8, 3, 6, 0, 4, 1, 7, 2, 5])):
                with self.subTest(device=device, order=order.tolist()):
                    coords = raw_device[:, order].masked_fill(
                        ~valid[:, order, None], float("nan"))
                    m = valid[:, order]
                    distances = spatial_norm(coords.masked_fill(~m[..., None], 0))
                    # Force multiple bounded repair blocks without changing the math.
                    with patch("rgformer.neighborhood._COVARIANCE_REPAIR_EDGES", 512):
                        with torch.autocast(device_type=device, enabled=False):
                            rms, stats = _scale_statistics(coords, distances, m, k+2, True)
                    self.assertTrue(stats.isfinite().all())
                    self.assertEqual(stats[-1].count_nonzero().item(), 0)
                    self.assertEqual(stats[-2, 5:12].count_nonzero().item(), 0)
                    self.assertEqual(stats[1, 8:11].count_nonzero().item(), 0)
                    # Independent FP64 population moments from the stored input
                    # coordinates; no preliminary FP32 quotient or centering.
                    r = raw_device.double()
                    n = valid.sum(-1).clamp_min(1).double()
                    summed = r.sum(-2)
                    gram = (r[..., :, None] * r[..., None, :]).sum(-3)
                    cov = (n[:, None, None] * gram -
                           summed[..., :, None] * summed[..., None, :])
                    cov = cov / n[:, None, None].square() / rms.double()[..., None].square()
                    expected = torch.stack((cov[:, 0, 0], cov[:, 1, 1], cov[:, 2, 2],
                                            cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 2],
                                            cov.diagonal(dim1=-2, dim2=-1).sum(-1)), -1)
                    torch.testing.assert_close(stats[:, 5:12], expected.float(),
                                               rtol=6e-6, atol=3e-7)
                    torch.testing.assert_close(stats[:, 12:],
                        torch.linalg.eigvalsh(cov).float(), rtol=6e-6, atol=3e-7)
                    # Compare signed near-cancellation entries at their own
                    # scale, not an absolute tolerance that hides a false zero.
                    ref = expected[:, 3:6]
                    small = (ref.abs() > 1e-11) & (ref.abs() < 1e-6)
                    self.assertGreater(small.sum().item(), 950)
                    actual = stats[:, 8:11].double()
                    self.assertTrue((actual[small] * ref[small] > 0).all())
                    torch.testing.assert_close(actual[small], ref[small],
                                               rtol=5e-4, atol=0.)
                    self.assertGreater(stats[0, 8].item(), 0.)

    def test_cross_covariance_signal_reaches_real_gc_statistics_branch(self):
        """The recovered signed moment must reach actual learned output and VJP."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            src = torch.tensor([[[0., 0., 0.],
                                 [.15697215497493744, .369472861289978, 0.],
                                 [-.15697215497493744, -.369472861289978, 0.],
                                 [.31640511751174927, -.18329966068267822, 0.],
                                 [-.31640511751174927, .18329966068267822, 0.],
                                 [float("nan"), 0., 0.]],
                                [[0., 0., 0.]] * 6], device=device)
            sm = torch.tensor([[1,1,1,1,1,0], [0,0,0,0,0,0]],
                              dtype=torch.bool, device=device)
            ci = torch.tensor([[0,1,0], [0,0,0]], device=device)
            am = torch.tensor([[1,1,0], [0,0,0]], dtype=torch.bool, device=device)
            dst = src.gather(1, ci[..., None].expand(-1, -1, 3))
            dst = dst.masked_fill(~am[..., None], float("nan"))
            cfg = gc_config(radius_factor=4., stats_hidden_dims=[],
                            include_unweighted_mean=False)
            gc = GeometryConvolution(4, 4, [5], cfg).to(device)
            # A legitimate linear statistics branch exposes a small geometry
            # signal without a larger affine bias drowning it. The second
            # output also reads a real learned center feature.
            amp = 2.**20
            with torch.no_grad():
                gc.statistics.first.weight.zero_()
                gc.statistics.first.bias.zero_()
                gc.statistics.first.weight[0, 8] = amp
                gc.source.weight.zero_()
                gc.source.bias.zero_()
                gc.source.weight[0, 0] = 1.
                gc.out.weight.zero_()
                gc.out.bias.zero_()
                gc.out.weight[0, 2*gc.bottleneck_dim] = 1.
                gc.out.weight[1, 0] = 1.
            bf16 = device == "cpu" or torch.cuda.is_bf16_supported()
            for chunk in (1, 3):
                for mixed in (False, True) if bf16 else (False,):
                    with self.subTest(device=device, chunk=chunk, bf16=mixed):
                        g = Neighborhood(src, sm, dst, am, ci, max_neighbors=5,
                                         query_chunk=chunk, distance_mode="direct")
                        scale = gc.prepare(g, chunk).scales[0]
                        self.assertEqual(scale.mask[0, 0].sum().item(), 5)
                        r = scale.rms[0, 0, 0].double()
                        point = src[0, :5].double()
                        expected = (point[:, 0]*point[:, 1]).sum() / (5*r.square())
                        self.assertGreater(expected.item(), 0.)
                        torch.testing.assert_close(scale.stats[0, 0, 8].double(),
                                                   expected, rtol=2e-5, atol=0.)
                        self.assertEqual(scale.stats[~am].count_nonzero().item(), 0)
                        features = torch.linspace(-1., 1., 48, device=device).reshape(2,6,4)
                        features = features.masked_fill(~sm[..., None], float("nan")).requires_grad_()
                        gc.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                            enabled=mixed):
                            result = gc(features, g, message_chunk=chunk)
                        self.assertTrue(result.isfinite().all())
                        self.assertEqual(result[~am].count_nonzero().item(), 0)
                        torch.testing.assert_close(result[0, 0, 0].double(), expected*amp,
                            rtol=.01 if mixed else 2e-5, atol=0.)
                        (result[0, 0, 0].float() + result[0, 0, 1].float()).backward()
                        torch.testing.assert_close(gc.statistics.first.weight.grad[0, 8].double(),
                            expected, rtol=.01 if mixed else 2e-5, atol=0.)
                        self.assertEqual(features.grad[0, 0, 0].item(), 1.)
                        self.assertEqual(features.grad[~sm].count_nonzero().item(), 0)
                        self.assertTrue(all(p.grad is None or p.grad.isfinite().all()
                                            for p in gc.parameters()))

    def test_binary_unit_covariance_preserves_predivision_thin_variation(self):
        """Do not discard a stored coordinate difference before covariance."""
        fixed = [[.10003592073917389, -.03978271037340164, -.014032859355211258],
                 [.10003591328859329, .24444954097270966, -.017062949016690254],
                 [.10003591328859329, -.2081313133239746, .17217691242694855],
                 [.10003591328859329, .03980560600757599, -.23356175422668457],
                 [.10003591328859329, .01896028406918049, .08285318315029144],
                 [.10003591328859329, .06289706379175186, -.004206754267215729],
                 [.10003591328859329, .045417897403240204, .023597275838255882]]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                gen = torch.Generator().manual_seed(8101)
                n = 7
                delta = torch.randn(256, n, 3, generator=gen) * .12
                base = torch.rand(256, generator=gen) * .25 + .1
                delta[..., 0] = base[:, None]
                delta[:, 0, 0] = torch.nextafter(base, torch.full_like(base, float("inf")))
                delta[0] = torch.tensor(fixed)
                delta[1, :, 0] = .125  # Exactly constant axis.
                # Exercise the EPS floor and the largest finite binary working
                # units, including mixed-sign coordinates and invalid rows.
                delta[2] *= 2. ** -30
                delta[3] = 0.
                delta[3, :4, 0] = torch.tensor([1., -1., .5, -.5]) * (2. ** 127)
                delta[3, :4, 1] = torch.tensor([.25, -.25, .125, -.125]) * (2. ** 127)
                padded = torch.zeros(257, n + 2, 3, device=device)
                padded[:256, :n] = delta.to(device)
                mask = torch.zeros(257, n + 2, dtype=torch.bool, device=device)
                mask[:256, :n] = True
                padded = padded.masked_fill(~mask[..., None], float("nan"))
                distance = spatial_norm(padded.masked_fill(~mask[..., None], 0))
                with torch.autocast(device_type=device, enabled=False):
                    rms, stat = _scale_statistics(padded, distance, mask, n + 2, True)
                self.assertTrue(torch.isfinite(stat).all())
                self.assertEqual(stat[-1].count_nonzero().item(), 0)
                self.assertEqual(stat[1, 5].item(), 0.)
                raw = delta.to(device).double()
                c = (raw - raw.mean(dim=-2, keepdim=True)) / rms[:256].double()[..., None]
                cov = c.transpose(-1, -2) @ c / n
                expected = torch.stack((cov[:, 0, 0], cov[:, 1, 1], cov[:, 2, 2],
                                        cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 2],
                                        cov.diagonal(dim1=-2, dim2=-1).sum(-1)), -1).float()
                # No absolute tolerance may hide a lost thin axis. The EPS-floor
                # row may have extremely small moments; use representable values.
                self.assertGreater(stat[0, 5].item(), 0.)
                torch.testing.assert_close(stat[:256, 5], expected[:, 0], rtol=3e-5, atol=0.)
                torch.testing.assert_close(stat[:256, 5:12], expected, rtol=6e-6, atol=3e-7)
                torch.testing.assert_close(stat[:256, 2:5],
                    (raw.mean(dim=-2) / rms[:256].double()).float(), rtol=6e-6, atol=3e-7)
                torch.testing.assert_close(stat[:256, 12:],
                    torch.linalg.eigvalsh(cov).float(), rtol=6e-6, atol=3e-7)

    def test_binary_unit_covariance_real_gc_cross_axis_signal(self):
        """Self-neighbor plus a one-ULP asymmetry gives nonzero xy covariance."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                src = torch.tensor([[[0., 0., 0.],
                                     [.22584395110607147, .0625, 0.],
                                     [.22584396600723267, -.0625, 0.],
                                     [float("nan"), float("nan"), float("nan")]],
                                    [[0., 0., 0.], [0., 0., 0.],
                                     [0., 0., 0.], [0., 0., 0.]]], device=device)
                sm = torch.tensor([[True, True, True, False],
                                   [False, False, False, False]], device=device)
                ci = torch.zeros(2, 2, dtype=torch.long, device=device)
                am = torch.tensor([[True, False], [False, False]], device=device)
                dst = src[:, :1].expand(-1, 2, -1)
                cfg = gc_config(radius_factor=2.)
                gc = GeometryConvolution(4, 4, [3], cfg).to(device)
                bf16 = device == "cpu" or torch.cuda.is_bf16_supported()
                for chunk in (1, 2):
                    g = Neighborhood(src, sm, dst, am, ci, max_neighbors=3,
                                     query_chunk=chunk, distance_mode="direct")
                    s = g.prepare([3], radius_factor=2., use_eigenvalues=True,
                                  message_chunk=chunk).scales[0]
                    self.assertEqual(s.mask[0, 0].sum().item(), 3)
                    r = s.rms[0, 0].double()
                    reference = ((src[0, 1, 0].double() - src[0, 2, 0].double())
                                 * .0625 / (3 * r.square())).float()
                    self.assertLess(s.stats[0, 0, 8].item(), 0.)
                    torch.testing.assert_close(s.stats[0, 0, 8], reference.squeeze(),
                                               rtol=3e-5, atol=0.)
                    self.assertEqual(s.stats[~am].count_nonzero().item(), 0)
                    features = torch.linspace(-1., 1., 32, device=device).reshape(2,4,4)
                    features = features.masked_fill(~sm[..., None], float("nan")).requires_grad_()
                    gc.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                        enabled=bf16 and chunk == 2):
                        result = gc(features, g, message_chunk=chunk)
                    self.assertTrue(result.isfinite().all())
                    self.assertEqual(result[~am].count_nonzero().item(), 0)
                    result.float().square().sum().backward()
                    self.assertTrue(features.grad.isfinite().all())
                    self.assertEqual(features.grad[~sm].count_nonzero().item(), 0)
                    self.assertGreater(features.grad[sm].abs().sum().item(), 0.)
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                        for p in gc.statistics.parameters()))
                    self.assertTrue(all(p.grad is None or p.grad.isfinite().all()
                                        for p in gc.parameters()))

    def test_local_covariance_retains_thin_axis_variance(self):
        """The rounded mean must not become a fictitious coordinate variance."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for n in (3, 5, 7, 17, 31):
                with self.subTest(device=device, neighbors=n):
                    # Real finite relative coordinates in a thin cluster.
                    # The extra rows exercise partial and entirely empty masks.
                    delta = torch.full((2, 2, n + 2, 3), float("nan"), device=device)
                    mask = torch.zeros((2, 2, n + 2), dtype=torch.bool, device=device)
                    delta[0, 0, :n, 0] = .6
                    delta[0, 0, :n, 1] = torch.linspace(-.5, .5, n, device=device)
                    delta[0, 0, :n, 2] = .125
                    delta[0, 0, 0, 0] = torch.nextafter(
                        delta[0, 0, 0, 0], delta.new_tensor(float("inf")))
                    delta[0, 1, :n] = delta[0, 0, :n]
                    delta[0, 1, :n, 0] = .6
                    mask[0, :, :n] = True
                    # The production caller supplies finite zero padding.
                    delta = delta.masked_fill(~mask[..., None], 0.)
                    distance = spatial_norm(delta)
                    for eigenvalues in (False, True):
                        # Match prepare's explicit FP32 critical section.
                        with torch.autocast(device_type=device, enabled=False):
                            rms, stat = _scale_statistics(
                                delta, distance, mask, n + 2, eigenvalues)
                        self.assertEqual(stat.shape[-1], 15 if eigenvalues else 12)
                        self.assertEqual(stat[1].count_nonzero().item(), 0)
                        self.assertTrue(stat.isfinite().all())
                        # Independent double reference from stored FP32
                        # physical coordinates and the actual production RMS.
                        # Do not round each quotient before taking covariance.
                        for i in (0, 1):
                            raw = delta[0, i, :n].double()
                            shifted = raw - raw[:1]
                            c = (shifted - shifted.mean(dim=0)) / rms[0, i].double()
                            cov = c.T @ c / n
                            ref = torch.stack((cov[0,0], cov[1,1], cov[2,2],
                                               cov[0,1], cov[0,2], cov[1,2],
                                               cov.trace())).float()
                            torch.testing.assert_close(stat[0, i, 5:12], ref,
                                                       rtol=4e-6, atol=1e-7)
                            # A normal absolute tolerance would hide the thin-axis bug.
                            torch.testing.assert_close(stat[0, i, 5], ref[0],
                                                       rtol=4e-6, atol=0.)
                            self.assertEqual(stat[0, i, 7].item(), 0.)
                            if i == 0:
                                self.assertGreater(stat[0, i, 5].item(), 0.)
                            else:
                                self.assertEqual(stat[0, i, 5].item(), 0.)
                            if eigenvalues:
                                torch.testing.assert_close(stat[0, i, 12:],
                                    torch.linalg.eigvalsh(cov).float(),
                                    rtol=5e-6, atol=2e-7)

    def test_local_covariance_independent_of_feature_matmul_precision(self):
        """Actual Neighborhood/GC: six FP32 moments, shared eigen input and padding."""
        previous = torch.get_float32_matmul_precision()
        # The optional BF16 feature path must not change static geometry.
        try:
            for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
                gen = torch.Generator().manual_seed(7701)
                k = 512
                src = torch.randn(2, k + 2, 3, generator=gen) * .25
                src[..., 2] = (src[..., 0] * .9 + src[..., 1] * .2
                               + torch.randn(2, k + 2, generator=gen) * 1e-4)
                src = src.to(device)
                sm = torch.ones(2, k + 2, dtype=torch.bool, device=device)
                sm[0, -2:] = False
                sm[1] = False
                src = src.masked_fill(~sm[..., None], float("nan"))
                ids = torch.arange(4, device=device).expand(2, -1)
                qm = torch.tensor([[True, True, True, False],
                                   [True, False, False, False]], device=device)
                q = src.gather(1, ids[..., None].expand(-1, -1, 3))
                q[1] = 0.
                q = q.masked_fill(~qm[..., None], float("nan"))
                options = dict(radius_factor=2., use_eigenvalues=True)
                baseline = {}
                bf16 = device == "cpu" or torch.cuda.is_bf16_supported()
                for precision in ("highest", "high", "medium"):
                    torch.set_float32_matmul_precision(precision)
                    # Some device backends map medium to high. Check that
                    # geometry preserves the effective setting, not the spelling.
                    effective = torch.get_float32_matmul_precision()
                    for chunk in (1, 4):
                        with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                            enabled=bf16 and chunk == 1):
                            g = Neighborhood(src, sm, q, qm, ids,
                                max_neighbors=k, query_chunk=chunk, distance_mode="direct")
                            prepared = g.prepare([16, k], message_chunk=chunk, **options)
                        self.assertEqual(torch.get_float32_matmul_precision(), effective)
                        self.assertFalse(g.valid[1].any())
                        if chunk not in baseline:
                            baseline[chunk] = prepared
                        for scale, expected in zip(prepared.scales, baseline[chunk].scales):
                            self.assertEqual(scale.stats.dtype, torch.float32)
                            self.assertTrue(torch.equal(scale.mask, expected.mask))
                            torch.testing.assert_close(scale.stats[..., :12],
                                expected.stats[..., :12], rtol=0., atol=0.)
                            # The independent eigensolver may round in a
                            # device/batch dependent way even for the same matrix.
                            torch.testing.assert_close(scale.stats[..., 12:],
                                expected.stats[..., 12:], rtol=5e-6, atol=3e-7)
                            self.assertEqual(scale.stats[1].count_nonzero().item(), 0)
                            self.assertEqual(scale.stats[~qm].count_nonzero().item(), 0)
                            # Different launch shapes may change reduction
                            # order, but the complete sample statistics must agree.
                            if chunk != 1:
                                other = next(s for s in baseline[1].scales if s.k == scale.k)
                                self.assertTrue(torch.equal(scale.mask, other.mask))
                                torch.testing.assert_close(scale.stats, other.stats,
                                                           rtol=5e-6, atol=3e-7)
                            _, delta, _, _ = g.raw_edges(0, 3, scale.k)
                            for i in range(3):
                                rel = (delta[0, i][scale.mask[0, i]].double()
                                       / scale.rms[0, i].double())
                                c = rel - rel.mean(0)
                                cov = c.T @ c / len(rel)
                                ref = torch.stack((cov[0,0], cov[1,1], cov[2,2],
                                    cov[0,1], cov[0,2], cov[1,2], cov.trace())).float()
                                torch.testing.assert_close(scale.stats[0, i, 5:12],
                                    ref, rtol=5e-6, atol=3e-7)
                                torch.testing.assert_close(scale.stats[0, i, 12:],
                                    torch.linalg.eigvalsh(cov).float(),
                                    rtol=5e-6, atol=3e-7)
                    # Real learned consumer, including the statistics MLP and
                    # parameter/feature gradients. Its matmul precision is allowed
                    # to vary; compare geometry, not learned outputs bitwise.
                    gc = GeometryConvolution(4, 4, [16, k], gc_config(**options)).to(device)
                    x = torch.linspace(-1., 1., 2*(k+2)*4, device=device).reshape(2,k+2,4)
                    x = x.masked_fill(~sm[..., None], float("nan")).requires_grad_()
                    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16):
                        out = gc(x, g, message_chunk=2)
                    self.assertTrue(out.isfinite().all())
                    self.assertEqual(out[~qm].count_nonzero().item(), 0)
                    out.float().square().mean().backward()
                    self.assertTrue(x.grad.isfinite().all())
                    self.assertEqual(x.grad[~sm].count_nonzero().item(), 0)
                    for p in gc.parameters():
                        if p.grad is not None:
                            self.assertTrue(p.grad.isfinite().all())
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                        for p in gc.statistics.parameters()))
        finally:
            torch.set_float32_matmul_precision(previous)

    def test_near_coincident_knn_before_topk_and_radius(self):
        """Real nearest identities, not rounded cdist zeros, determine the prefix."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for mode, tiny in (("direct", True), ("mm", False), ("auto", False)):
                with self.subTest(device=device, mode=mode):
                    # Auto takes the matrix-product path even with short query chunks.
                    n = 30 if mode == "auto" else 5
                    source = torch.full((2, n, 3), float("nan"), device=device)
                    source_mask = torch.zeros(2, n, dtype=torch.bool, device=device)
                    if tiny:
                        source[0, :4] = torch.tensor(
                            [[0., 0., 0.], [1e-30, 0., 0.],
                             [3e-30, 0., 0.], [7e-30, 0., 0.]], device=device)
                    else:
                        source[0, :4] = torch.tensor(
                            [[.75, .75, .75], [.75001, .75, .75],
                             [.75003, .75, .75], [.75007, .75, .75]], device=device)
                    source_mask[0, :4] = True
                    ids = torch.tensor([[0, 2, 0], [0, 0, 0]], device=device)
                    query = source.gather(1, ids[..., None].expand(-1, -1, 3))
                    query[1] = 0
                    query_mask = torch.tensor([[True, True, False], [True, False, False]],
                                              device=device)
                    query[~query_mask] = float("nan")
                    # FP64 reference from the actual stored FP32 coordinates.
                    ref = (source[0, None, :4].double()
                           - query[0, :2, None].double()).norm(dim=-1)
                    expected_d, expected_i = ref.topk(2, largest=False, sorted=True)
                    expected_d = expected_d.float()
                    self.assertEqual(expected_i.tolist(), [[0, 1], [2, 1]])
                    for chunk in (1, 8):
                        g = Neighborhood(source, source_mask, query, query_mask, ids,
                                         max_neighbors=2, query_chunk=chunk,
                                         distance_mode=mode)
                        self.assertTrue(torch.equal(g.indices[0, :2], expected_i))
                        torch.testing.assert_close(g.distances[0, :2], expected_d,
                                                   atol=0., rtol=2e-6)
                        self.assertFalse(g.valid[0, 2].any())
                        self.assertFalse(g.valid[1].any())
                        self.assertEqual(g.indices[~g.valid].count_nonzero().item(), 0)
                        self.assertEqual(g.distances[~g.valid].count_nonzero().item(), 0)
                        scale = g.prepare([2], radius_factor=1., use_eigenvalues=False,
                                          message_chunk=chunk).scales[0]
                        expected_radius = expected_d[:, 1].double().mean().float()
                        torch.testing.assert_close(scale.radius[0], expected_radius,
                                                   atol=0., rtol=2e-6)
                        self.assertEqual(scale.mask[0, :2].sum(-1).tolist(), [2, 1])
                        self.assertFalse(scale.mask[1].any())
                        self.assertTrue(torch.isfinite(scale.stats).all())
                        _, _, raw_distances, _ = g.raw_edges(0, 2)
                        torch.testing.assert_close(raw_distances[0], expected_d,
                                                   atol=0., rtol=2e-6)

    def test_close_unequal_knn_order_and_physical_radius(self):
        """Adjacent but unequal FP32 cdist values can reverse real distances."""
        generator = torch.Generator().manual_seed(7901)
        n = 1024
        q = (torch.rand(n, 1, 3, generator=generator) - .5) * .5
        s = torch.rand(n, 1, 3, generator=generator) - .5
        t = s.clone()
        for axis in range(3):
            direction = torch.where(torch.rand(n, 1, generator=generator) > .5,
                                    torch.inf, -torch.inf)
            t[:, :, axis] = torch.nextafter(s[:, :, axis], direction)
        # Fixed counterexamples cover ordinary direct and a wider MM
        # cancellation error; do not require another backend to reproduce
        # exactly the same erroneous cdist rounding.
        fixed_q = torch.tensor([[[.09694600105285645, .24878662824630737, -.14966148138046265]],
                                [[-.2180219292640686, -.036029040813446045, -.144750714302063]],
                                [[.0, .0, .0]],
                                [[-.1262935996055603, .21044760942459106, .2229718267917633]]])
        fixed_s = torch.tensor([[[-.2497130036354065, .05005645751953125, -.2305353879928589]],
                                [[-.3574042320251465, -.40758323669433594, .1171807050704956]],
                                [[.5, 0., 0.]],
                                [[-.10500270128250122, .23595452308654785, .2605302929878235]]])
        fixed_t = torch.tensor([[[-.2497129887342453, .05005646124482155, -.23053540289402008]],
                                [[-.3574042022228241, -.4075832664966583, .11718069761991501]],
                                [[torch.nextafter(torch.tensor(.5), torch.tensor(0.)).item(), 0., 0.]],
                                [[-.10500269383192062, .23595450818538666, .2605303227901459]]])
        q, s, t = (torch.cat((fixed, random)) for fixed, random in
                   ((fixed_q, q), (fixed_s, s), (fixed_t, t)))
        ref = (torch.cat((s, t), dim=1).double() - q.double()).norm(dim=-1)
        unequal = ref[:, 0] != ref[:, 1]
        q, s, t, ref = q[unequal], s[unequal], t[unequal], ref[unequal]
        # Include self, two close candidates, a distinct farther point,
        # a reversed source order in alternating rows and NaN padding.
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            bf16 = device == "cpu" or torch.cuda.is_bf16_supported()
            for mode in ("direct", "mm", "auto"):
                with self.subTest(device=device, mode=mode):
                    capacity = 30 if mode == "auto" else 5
                    xyz = torch.full((q.shape[0], capacity, 3), float("nan"),
                                     device=device)
                    xyz[:, :1] = q.to(device)
                    xyz[:, 1:2] = s.to(device)
                    xyz[:, 2:3] = t.to(device)
                    xyz[1::2, 1:3] = xyz[1::2, 1:3].flip(1)
                    xyz[:, 3] = (q[:, 0] + torch.tensor([2., 1., 1.])).to(device)
                    sm = torch.arange(capacity, device=device)[None, :] < 4
                    sm = sm.expand(xyz.shape[0], -1).clone()
                    qm = torch.ones((xyz.shape[0], 1), dtype=torch.bool, device=device)
                    ids = torch.zeros_like(qm, dtype=torch.long)
                    anchor = xyz[:, :1]
                    truth = (xyz[:, None, :4].double() - anchor[:, :, None].double()).norm(dim=-1)
                    expected = truth.argsort(dim=-1)
                    # Check cutoff AND the complete maximum-K prefix; the
                    # last group must bring in omitted close candidates.
                    for k in (2, 3, 4):
                        with patch("rgformer.neighborhood._KNN_REPAIR_CHUNK", 257), \
                             torch.autocast(device_type=device, dtype=torch.bfloat16,
                                            enabled=bf16 and k == 2):
                            g = Neighborhood(xyz, sm, anchor, qm, ids,
                                max_neighbors=k, query_chunk=1, distance_mode=mode)
                        self.assertTrue(torch.equal(g.indices, expected[..., :k]))
                        selected = truth.gather(-1, g.indices).float()
                        torch.testing.assert_close(g.distances, selected, rtol=3e-6, atol=0)
                        self.assertTrue((g.distances[..., 1:] >= g.distances[..., :-1]).all())
                        if k == 2:
                            # In a real neighborhood with one anchor the
                            # radius is exactly its corrected Kth distance.
                            scale = g.prepare([2], radius_factor=1.,
                                              use_eigenvalues=False,
                                              message_chunk=1).scales[0]
                            self.assertTrue(torch.equal(scale.radius, g.distances[:, 0, 1]))
                            self.assertTrue(scale.mask.all())
                    # Real GC path: two query chunks, two scales and an
                    # invalid anchor. Keep a small actual feature graph.
                    a = xyz[:3]
                    m = sm[:3]
                    am = torch.tensor([[True, False], [True, False], [False, False]],
                                      device=device)
                    anchors = a[:, :1].expand(-1, 2, -1).masked_fill(~am[..., None], float("nan"))
                    center = torch.zeros_like(am, dtype=torch.long)
                    g = Neighborhood(a, m, anchors, am, center,
                        max_neighbors=3, query_chunk=1, distance_mode=mode)
                    self.assertTrue(torch.equal(g.indices[:2, 0], expected[:2, 0, :3]))
                    gc = GeometryConvolution(4, 4, [2, 3], gc_config(radius_factor=1.)).to(device)
                    x = torch.linspace(-1, 1, a.shape[0] * capacity * 4, device=device)
                    x = x.reshape(a.shape[0], capacity, 4).masked_fill(~m[..., None], float("nan"))
                    x.requires_grad_()
                    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16):
                        y = gc(x, g, message_chunk=1)
                    self.assertTrue(y.isfinite().all())
                    self.assertEqual(y[~am].count_nonzero().item(), 0)
                    y.float().square().mean().backward()
                    self.assertTrue(x.grad.isfinite().all())
                    self.assertEqual(x.grad[~m].count_nonzero().item(), 0)
                    self.assertTrue(all(p.grad is None or p.grad.isfinite().all()
                                        for p in gc.parameters()))

    def test_rounded_tie_restores_physical_radius_and_raw_edges(self):
        """A correct index order alone does not repair the GC radius mask."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            bf16 = device == "cpu" or torch.cuda.is_bf16_supported()
            for mode in ("direct", "mm", "auto"):
                with self.subTest(device=device, mode=mode):
                    # Binary rescaling keeps the counterexample inside
                    # normal normalized coordinates without changing its
                    # rounded-distance behavior.
                    q = torch.tensor([.24466651678085327, .22365278005599976,
                                      .17037928104400635], device=device) / 8
                    far = torch.tensor([.33123308420181274, -.45796942710876465,
                                        .472848117351532], device=device) / 8
                    near = torch.tensor([.33123311400413513, -.45796939730644226,
                                         .47284814715385437], device=device) / 8
                    close = (near.double() - q.double()).norm().float()
                    distant = (far.double() - q.double()).norm().float()
                    self.assertGreater(distant.item(), close.item())
                    a = torch.tensor([.375, 0., 0.], device=device)
                    b = -a
                    offset = torch.zeros_like(a)
                    offset[1] = close
                    capacity = 30 if mode == "auto" else 10
                    xyz = torch.full((2, capacity, 3), float("nan"), device=device)
                    xyz[0, :9] = torch.stack((q, far, near, a, a+offset, a-offset,
                                              b, b+offset, b-offset))
                    sm = torch.zeros((2, capacity), dtype=torch.bool, device=device)
                    sm[0, :9] = True
                    ci = torch.tensor([[0, 3, 6, 0], [0, 0, 0, 0]], device=device)
                    am = torch.tensor([[True, True, True, False],
                                       [True, False, False, False]], device=device)
                    anchors = xyz.gather(1, ci[..., None].expand(-1, -1, 3))
                    anchors = anchors.masked_fill(~am[..., None], float("nan"))
                    truth = (xyz[0, None, :9].double()
                             - anchors[0, :3, None].double()).norm(dim=-1)
                    for chunk in (1, 4):
                        for k in (2, 3):
                            with patch("rgformer.neighborhood._KNN_REPAIR_CHUNK", 2), \
                                 torch.autocast(device_type=device, dtype=torch.bfloat16,
                                                enabled=bf16 and chunk == 1):
                                g = Neighborhood(xyz, sm, anchors, am, ci,
                                    max_neighbors=k, query_chunk=chunk, distance_mode=mode)
                            self.assertEqual(g.indices[0, 0].tolist(), [0, 2, 1][:k])
                            physical = truth.gather(-1, g.indices[0, :3]).float()
                            # Exact stored FP32 distance for these fixed
                            # examples, not a loose ordering-only tolerance.
                            self.assertTrue(torch.equal(g.distances[0, :3], physical))
                            self.assertTrue(torch.equal(g.raw_edges(0, 4)[2][0, :3], physical))
                            self.assertTrue(g.refined_distance_mask[0, :3, 1:].all())
                            self.assertFalse(g.refined_distance_mask[~g.valid].any())
                            scale = g.prepare([k], radius_factor=1.,
                                              use_eigenvalues=True, message_chunk=chunk).scales[0]
                            self.assertEqual(scale.radius[0].item(), close.item())
                            self.assertTrue(torch.equal(scale.mask[0, :3],
                                                        physical <= close))
                            self.assertEqual(scale.mask[0, 0].sum().item(), 2)
                            self.assertEqual(scale.stats[0, 0, 0].item(),
                                             torch.tensor(2. / k).item())
                            self.assertFalse(scale.mask[1].any())
                            if k != 3:
                                continue
                            # The excluded farther feature must receive
                            # no gradient through the actual GC, while
                            # the admitted near feature participates.
                            gc = GeometryConvolution(4, 4, [3], gc_config(
                                radius_factor=1.)).to(device)
                            x = torch.linspace(-1, 1, 2*capacity*4, device=device)
                            x = x.reshape(2, capacity, 4).masked_fill(
                                ~sm[..., None], float("nan")).requires_grad_()
                            with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                                enabled=bf16 and chunk == 1):
                                y = gc(x, g, message_chunk=chunk)
                            self.assertTrue(y.isfinite().all())
                            self.assertEqual(y[~am].count_nonzero().item(), 0)
                            y.float().square().sum().backward()
                            self.assertTrue(x.grad.isfinite().all())
                            self.assertEqual(x.grad[0, 1].count_nonzero().item(), 0)
                            self.assertGreater(x.grad[0, 2].abs().sum().item(), 0.)
                            self.assertEqual(x.grad[~sm].count_nonzero().item(), 0)
                            self.assertTrue(all(p.grad is None or p.grad.isfinite().all()
                                                for p in gc.parameters()))

    def test_positive_rounded_knn_ties_at_cutoff_and_inside_prefix(self):
        """Distinct nonzero distances can share a rounded FP32 cdist value."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            bf16 = device == "cpu" or torch.cuda.is_bf16_supported()
            for mode in ("direct", "mm", "auto"):
                with self.subTest(device=device, mode=mode):
                    n = 30 if mode == "auto" else 12
                    points = torch.tensor([
                        [0., 0., 0.], [1., 2**-12, 0.], [1., 2**-13, 0.],
                        [1., 0., 0.], [1., 2**-14, 0.],
                        [2., 2**-11, 0.], [2., 2**-12, 0.],
                        [2., 0., 0.], [2., 2**-13, 0.]], device=device)
                    perm = torch.tensor([8, 4, 2, 5, 0, 6, 1, 7, 3], device=device)
                    src = torch.full((3, n, 3), float("nan"), device=device)
                    src[0, :9], src[1, :9] = points, points[perm]
                    sm = torch.zeros((3, n), dtype=torch.bool, device=device)
                    sm[:2, :9] = True
                    ids = torch.tensor([[0, 0, 0], [4, 4, 0], [0, 0, 0]], device=device)
                    qm = torch.tensor([[True, True, False], [True, False, False],
                                       [True, False, False]], device=device)
                    q = src.gather(1, ids[..., None].expand(-1, -1, 3))
                    q = q.masked_fill(~qm[..., None], float("nan"))
                    ref = (src[:2, None, :9].double() - q[:2, :1, None].double()).norm(dim=-1)
                    expected = ref.argsort(dim=-1).squeeze(1)
                    self.assertEqual(expected[0].tolist(), [0, 3, 4, 2, 1, 7, 8, 6, 5])
                    # This input is an actual positive cdist tie, not a
                    # near-zero repair. Check the ordinary direct kernel.
                    raw = torch.cdist(q[:1, :1], src[:1, :9],
                        compute_mode="donot_use_mm_for_euclid_dist")
                    self.assertEqual(raw[0, 0].tolist(), [0., 1., 1., 1., 1., 2., 2., 2., 2.])
                    # Exercise multiple tie groups, two real samples, query
                    # chunks, cutoff with omitted candidates, and complete K.
                    # The small temporary chunk forces a tie group to span
                    # compensation blocks without changing the result.
                    for chunk in (1, 8):
                        for k in (2, 7, n):
                            with patch("rgformer.neighborhood._KNN_REPAIR_CHUNK", 3), \
                                 torch.autocast(device_type=device, dtype=torch.bfloat16,
                                                enabled=bf16 and chunk == 1):
                                g = Neighborhood(src, sm, q, qm, ids, max_neighbors=k,
                                                 query_chunk=chunk, distance_mode=mode)
                            length = min(k, 9)
                            for b, i in ((0, 0), (0, 1), (1, 0)):
                                self.assertTrue(torch.equal(g.indices[b, i, :length],
                                                            expected[b, :length]))
                                self.assertEqual(g.valid[b, i].sum().item(), length)
                            self.assertFalse(g.valid[~qm].any())
                            self.assertFalse(g.valid[2].any())
                            self.assertEqual(g.indices[~g.valid].count_nonzero().item(), 0)
                            if k != 7:
                                continue
                            gc = GeometryConvolution(4, 4, [2, 7], gc_config(radius_factor=1.)).to(device)
                            prepared = gc.prepare(g, chunk)
                            for scale in prepared.scales:
                                self.assertEqual(scale.mask[0, 0].sum().item(), scale.k)
                                self.assertEqual(scale.stats[2].count_nonzero().item(), 0)
                                self.assertTrue(scale.stats.isfinite().all())
                                self.assertEqual(scale.radius[0].item(), 1. if scale.k == 2 else 2.)
                                # The geometry of the selected true neighbor
                                # identities feeds RMS and all six moments.
                                rel = (src[0, expected[0, :scale.k]].double()
                                       - q[0, 0].double()) / scale.rms[0, 0, 0].double()
                                centered = rel - rel.mean(0)
                                cov = centered.T @ centered / scale.k
                                moments = torch.stack((cov[0,0], cov[1,1], cov[2,2],
                                    cov[0,1], cov[0,2], cov[1,2], cov.trace())).float()
                                torch.testing.assert_close(scale.stats[0, 0, 5:12],
                                                           moments, rtol=3e-5, atol=1e-8)
                            x = torch.linspace(-1., 1., 3*n*4, device=device).reshape(3,n,4)
                            x = x.masked_fill(~sm[..., None], float("nan")).requires_grad_()
                            with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                                enabled=bf16 and chunk == 1):
                                y = gc(x, g, message_chunk=chunk)
                            self.assertTrue(y.isfinite().all())
                            self.assertEqual(y[~qm].count_nonzero().item(), 0)
                            y.float().square().mean().backward()
                            self.assertTrue(x.grad.isfinite().all())
                            self.assertEqual(x.grad[~sm].count_nonzero().item(), 0)
                            self.assertTrue(all(p.grad is None or p.grad.isfinite().all()
                                                for p in gc.parameters()))
                    # True geometric ties and independent duplicate records
                    # retain this same backend's original topk choice/order.
                    tied = torch.tensor([[[0.,0.,0.], [1.,0.,0.], [-1.,0.,0.],
                                          [0.,1.,0.], [1.,0.,0.]]], device=device)
                    mask = torch.ones((1, 5), dtype=torch.bool, device=device)
                    for k in (1, 2, 3, 5):
                        direct = Neighborhood(tied, mask, tied[:, :1], mask[:, :1],
                            torch.zeros((1,1), dtype=torch.long, device=device),
                            max_neighbors=k, query_chunk=1, distance_mode=mode)
                        d = torch.cdist(tied[:, :1], tied, compute_mode={
                            "direct": "donot_use_mm_for_euclid_dist",
                            "mm": "use_mm_for_euclid_dist",
                            "auto": "use_mm_for_euclid_dist_if_necessary"}[mode])
                        self.assertTrue(torch.equal(direct.indices, d.topk(k, largest=False).indices))
            # Subtraction rounding alone can also hide a nonzero distance
            # difference: the stored query is slightly closer to +1 than -1.
            xyz = torch.tensor([[[2**-26, 0., 0.], [-1., 0., 0.],
                                 [1., 0., 0.]]], device=device)
            mask = torch.ones((1,3), dtype=torch.bool, device=device)
            g = Neighborhood(xyz, mask, xyz[:, :1], mask[:, :1],
                torch.zeros((1,1), dtype=torch.long, device=device),
                max_neighbors=2, query_chunk=1, distance_mode="direct")
            self.assertEqual(g.indices.tolist(), [[[0, 2]]])

    def test_wide_finite_knn_recovers_before_topk_and_gc(self):
        """A finite physical norm must survive square/norm overflow in cdist."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for mode in ("direct", "mm", "auto"):
                with self.subTest(device=device, mode=mode):
                    n = 30 if mode == "auto" else 5
                    src = torch.full((2, n, 3), float("nan"), device=device)
                    src[0, :4] = torch.tensor(
                        [[1e20, 0., 0.], [1e20, 1e19, 0.],
                         [1e20, 3e19, 1e19], [1e20, 7e19, -1e19]], device=device)
                    sm = torch.zeros((2, n), dtype=torch.bool, device=device)
                    sm[0, :4] = True
                    ids = torch.tensor([[0, 2, 0], [0, 0, 0]], device=device)
                    q = src.gather(1, ids[..., None].expand(-1, -1, 3))
                    qm = torch.tensor([[True, True, False], [False, False, False]],
                                      device=device)
                    q = q.masked_fill(~qm[..., None], float("nan"))
                    ref_delta = src[0, None, :4].double() - q[0, :2, None].double()
                    ref = ref_delta.norm(dim=-1)
                    expected_d, expected_i = ref.topk(3, largest=False, sorted=True)
                    self.assertEqual(expected_i.tolist(), [[0, 1, 2], [2, 1, 0]])
                    gc = GeometryConvolution(
                        4, 4, [2, 3], gc_config(radius_factor=1.2)).to(device)
                    # Fixed finite features and real learned GC, not a substitute.
                    x = torch.linspace(-1., 1., 2*n*4, device=device).reshape(2,n,4)
                    x = x.masked_fill(~sm[..., None], float("nan"))
                    x.requires_grad_()
                    for chunk in (1, 8):
                        g = Neighborhood(src, sm, q, qm, ids, max_neighbors=3,
                                         query_chunk=chunk, distance_mode=mode)
                        self.assertTrue(torch.equal(g.indices[0, :2], expected_i))
                        torch.testing.assert_close(g.distances[0, :2], expected_d.float(),
                                                   rtol=2e-6, atol=0.)
                        self.assertFalse(g.valid[~qm].any())
                        self.assertEqual(g.distances[~g.valid].count_nonzero().item(), 0)
                        p = gc.prepare(g, chunk)
                        for k, scale in zip((2, 3), p.scales):
                            radius = expected_d[:, k-1].mean() * 1.2
                            torch.testing.assert_close(scale.radius[0], radius.float(),
                                                       rtol=2e-6, atol=0.)
                            expected_mask = expected_d[:, :k] <= radius
                            self.assertTrue(torch.equal(scale.mask[0, :2], expected_mask))
                            self.assertFalse(scale.mask[~qm].any())
                            self.assertTrue(scale.stats.isfinite().all())
                            self.assertEqual(scale.stats[~qm].count_nonzero().item(), 0)
                            # RMS and normalized mean from the actual retained
                            # source identities, using independent FP64 arithmetic.
                            for i in range(2):
                                d = expected_d[i, :k][expected_mask[i]]
                                delta = ref_delta[i, expected_i[i, :k][expected_mask[i]]]
                                r = d.square().mean().sqrt().clamp_min(EPS)
                                torch.testing.assert_close(scale.rms[0, i, 0],
                                                           r.float(), atol=0., rtol=2e-6)
                                torch.testing.assert_close(scale.stats[0, i, 2:5],
                                                           (delta/r).mean(0).float(),
                                                           atol=1e-7, rtol=2e-6)
                        # The actual learned GC consumes the recovered geometry.
                        # Scale the upstream gradient because the raw RMS stat
                        # itself is O(1e19) and participates in learned affines.
                        gc.zero_grad(set_to_none=True)
                        x.grad = None
                        with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                            enabled=(device == "cpu" and chunk == 1)):
                            y = gc(x, g, message_chunk=chunk)
                        self.assertTrue(y.isfinite().all())
                        self.assertEqual(y[~qm].count_nonzero().item(), 0)
                        (y.float().sum() * 1e-20).backward()
                        self.assertTrue(x.grad.isfinite().all())
                        self.assertEqual(x.grad[~sm].count_nonzero().item(), 0)
                        for parameter in gc.parameters():
                            if parameter.grad is not None:
                                self.assertTrue(parameter.grad.isfinite().all())

                    # Keep even near-limit representable norms; never turn
                    # truly unrepresentable distances or bad inputs into padding.
                    small = torch.zeros((1, n, 3), device=device)
                    mask = torch.zeros((1, n), dtype=torch.bool, device=device)
                    mask[:, :2] = True
                    small[0, 1] = torch.tensor([3e38, 1e38, 0.], device=device)
                    q0 = small[:, :1].clone()
                    args = (mask, q0, mask[:, :1], ids[:1, :1])
                    wide = Neighborhood(small, *args, max_neighbors=2, query_chunk=1,
                                        distance_mode=mode)
                    expected = small[0, 1].double().norm().float()
                    torch.testing.assert_close(wide.distances[0, 0, 1], expected,
                                               atol=0., rtol=2e-6)
                    for bad in ([3e38, 3e38, 0.], [float("nan"), 0., 0.],
                                [float("inf"), 0., 0.]):
                        small[0, 1] = torch.tensor(bad, device=device)
                        # Even though the bad edge is outside the requested K.
                        with self.assertRaisesRegex(FloatingPointError, "KNN distance"):
                            Neighborhood(small, *args, max_neighbors=1, query_chunk=1,
                                         distance_mode=mode)
                    mask[0, 1] = False
                    safe = Neighborhood(small, *args, max_neighbors=2, query_chunk=1,
                                        distance_mode=mode)
                    self.assertEqual(safe.valid.sum().item(), 1)

    def test_global_radius_and_statistics(self):
        xyz=torch.tensor([[[0.,0,0],[1.,0,0],[4.,0,0],[10.,0,0],[0.,0,0]],
                          [[0.,0,0],[0.,0,0],[0.,0,0],[0.,0,0],[0.,0,0]]])
        sm=torch.tensor([[1,1,1,1,0],[0,0,0,0,0]],dtype=torch.bool)
        ids=torch.tensor([[0,3],[0,0]])
        anchor=xyz[torch.arange(2)[:,None],ids]
        am=torch.ones((2,2),dtype=torch.bool)
        args=xyz,sm,anchor,am,ids
        g=geometry(args,8,1)
        p=g.prepare([2,8],radius_factor=1,use_eigenvalues=True,message_chunk=1)
        q=geometry(args,8,9).prepare([2,8],radius_factor=1,use_eigenvalues=True,message_chunk=8)
        for a,b in zip(p.scales,q.scales):
            torch.testing.assert_close(a.radius,b.radius)
            torch.testing.assert_close(a.mask,b.mask)
            torch.testing.assert_close(a.stats,b.stats)
        first=p.scales[0]
        torch.testing.assert_close(first.radius,torch.tensor([3.5,0.]))
        self.assertEqual(first.mask[0].sum(-1).tolist(),[2,1])
        r=2**-0.5
        expected=torch.tensor([1.,r,r,0,0,.5,0,0,0,0,0,.5,0,0,.5])
        torch.testing.assert_close(first.stats[0,0],expected)
        self.assertEqual(first.stats[1].count_nonzero().item(),0)
        torch.testing.assert_close(first.rms[1],torch.full((2,1),EPS))
        torch.testing.assert_close(p.scales[1].radius,torch.tensor([10.,0.]))
        self.assertEqual(p.scales[1].stats[0,:,0].tolist(),[.5,.5])
        self.assertIs(p,g.prepare([2,8],radius_factor=1,use_eigenvalues=True,message_chunk=2))

    def test_overlapping_scale_cache_and_independent_gc_parameters(self):
        args = example()
        g = geometry(args, 9, 2)
        options = dict(radius_factor=1.2, use_eigenvalues=True, message_chunk=2)
        a = g.prepare([2, 6], **options)
        b = g.prepare([6, 9, 2, 6], **options)
        self.assertIs(a.scales[0], b.scales[2])
        self.assertIs(a.scales[1], b.scales[0])
        self.assertIs(b.scales[0], b.scales[3])
        # Equal truncated lengths still have distinct density denominators.
        self.assertIsNot(b.scales[0], b.scales[1])
        torch.testing.assert_close(b.scales[1].stats[..., 0],
                                   b.scales[0].stats[..., 0] * (6/9))
        different_radius = g.prepare([6], **{**options, "radius_factor": 0.6})
        different_stats = g.prepare([6], **{**options, "use_eigenvalues": False})
        self.assertIsNot(different_radius.scales[0], a.scales[1])
        self.assertIsNot(different_stats.scales[0], a.scales[1])
        self.assertEqual(different_stats.scales[0].stats.shape[-1], 12)
        fresh = geometry(args, 9, 2).prepare([6, 9, 2, 6], **options)
        for cached, expected in zip(b.scales, fresh.scales):
            for key in ("radius", "mask", "rms", "stats"):
                torch.testing.assert_close(getattr(cached, key), getattr(expected, key))
        # Reusing static geometry must not share learned MLPs or detach
        # feature gradients in the real GC forward.
        first = GeometryConvolution(4, 4, [2, 6], gc_config())
        second = GeometryConvolution(4, 4, [6, 9], gc_config())
        self.assertIsNot(first.scales[1].kernel.first.weight,
                         second.scales[0].kernel.first.weight)
        x = torch.randn(2, 6, 4, requires_grad=True)
        y = first(x, g, message_chunk=2)
        z = second(x, g, message_chunk=2)
        (y.square().mean() + z.square().mean()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)
        for layer in (first, second):
            grad = layer.scales[0].kernel.first.weight.grad
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())

    def test_large_finite_neighborhood_rms_and_radius(self):
        # Every individual FP32 distance is representable and cdist is
        # finite, but the original sum of four squared distances overflowed
        # before dividing by the neighbor count.
        xyz = torch.tensor([[[0., 0., 0.], [1e19, 0., 0.], [1e19, 0., 0.],
                             [1e19, 0., 0.], [1e19, 0., 0.]]])
        mask = torch.ones(1, 5, dtype=torch.bool)
        g = Neighborhood(xyz, mask, xyz[:, :1], mask[:, :1],
                         torch.zeros(1, 1, dtype=torch.long), max_neighbors=5,
                         query_chunk=1)
        scale = g.prepare([5], radius_factor=1., use_eigenvalues=True,
                          message_chunk=1).scales[0]
        torch.testing.assert_close(scale.rms, torch.tensor([[[math.sqrt(4/5)*1e19]]]))
        self.assertTrue(torch.isfinite(scale.stats).all())
        self.assertEqual(scale.mask.sum().item(), 5)
        with self.assertRaisesRegex(FloatingPointError, "neighborhood radius"):
            g.prepare([5], radius_factor=1e30, use_eigenvalues=False, message_chunk=1)
        self.assertIs(scale, g.prepare([5], radius_factor=1., use_eigenvalues=True,
                                       message_chunk=1).scales[0])

    def test_knn_numeric_failure_not_padding(self):
        xyz = torch.tensor([[[0.,0.,0.],[1e30,0.,0.]]])
        mask = torch.ones(1,2,dtype=torch.bool)
        # The former failure fixture overflows only the intermediate
        # square, not the physical FP32 distance. It is valid after EC-76.
        g = Neighborhood.same_set(xyz, mask, max_neighbors=2, query_chunk=1)
        torch.testing.assert_close(g.distances[..., 1], xyz[..., 0].amax(-1, keepdim=True)
                                   .expand(1, 2), atol=0., rtol=1e-6)
        # Keep the original error contract for a true norm overflow and
        # for a center difference that itself cannot be represented.
        xyz[0, 1] = torch.tensor([3e38, 3e38, 0.])
        with self.assertRaises(FloatingPointError):
            Neighborhood.same_set(xyz, mask, max_neighbors=2, query_chunk=1)
        xyz[0, 0] = torch.tensor([-3e38, 0., 0.])
        xyz[0, 1] = torch.tensor([3e38, 0., 0.])
        with self.assertRaises(FloatingPointError):
            Neighborhood.same_set(xyz, mask, max_neighbors=1, query_chunk=1)

    def test_duplicates_and_source_identity(self):
        xyz=torch.zeros(1,3,3)
        mask=torch.tensor([[True,True,False]])
        ids=torch.tensor([[1,0]])
        g=Neighborhood(xyz,mask,xyz[:,:2],mask[:,:2],ids,
                       max_neighbors=5,query_chunk=1)
        p=g.prepare([5],radius_factor=1,use_eigenvalues=True,message_chunk=1)
        torch.testing.assert_close(p.scales[0].rms,torch.full((1,2,1),EPS))
        torch.testing.assert_close(p.scales[0].stats[...,0],torch.full((1,2),.4))
        self.assertEqual(p.scales[0].stats[...,2:].count_nonzero().item(),0)
        model=GeometryConvolution(1,1,[5],gc_config(bottleneck_dim=1,
                 include_unweighted_mean=False,use_eigenvalues=False))
        with torch.no_grad():
            model.source.weight.fill_(1); model.source.bias.zero_()
            model.out.weight.zero_(); model.out.weight[0,0]=1; model.out.bias.zero_()
        out=model(torch.tensor([[[3.],[7.],[99.]]]),g,message_chunk=1)
        torch.testing.assert_close(out,torch.tensor([[[7.],[3.]]]))


class TestConvolutions(unittest.TestCase):
    def test_observation_descriptor_owned_storage_and_live_derivatives(self):
        from rgformer.neighborhood import observation_descriptor, _plain_geometry

        def reference(delta, distance, mask, rms):
            d = delta.float().masked_fill(~mask[..., None], 0)
            n = distance.float().masked_fill(~mask, 0)
            r = rms.float()[..., None]
            return torch.cat((d / r, n[..., None] / r,
                              (r + EPS).log().expand(*n.shape, 1)), -1).masked_fill(
                                  ~mask[..., None], 0)

        generator = torch.Generator().manual_seed(178)
        for strided in (False, True):
            d = torch.randn(2, 5, 7, 3, generator=generator)
            n = torch.rand(2, 5, 7, generator=generator)
            m = torch.rand(2, 5, 7, generator=generator) > .35
            m[1, 0] = False
            m[0, 0, 0] = True
            d[0, 0, 0] = torch.tensor([-0., 0., -1.e-30])
            n[0, 0, 0] = 1.e-30
            d[~m] = float("nan")
            n[~m] = float("inf")
            r = torch.rand(2, 5, 1, generator=generator) + .1
            if strided:
                d = d.transpose(1, 2).contiguous().transpose(1, 2)
                n = n.transpose(1, 2).contiguous().transpose(1, 2)
                r = r.transpose(0, 1).contiguous().transpose(0, 1)
            originals = tuple(x.clone() for x in (d, n, r))
            for dtype in (torch.float32, torch.bfloat16, torch.float64):
                with self.subTest(strided=strided, dtype=dtype):
                    args = tuple(x.to(dtype) for x in (d, n, r))
                    out = observation_descriptor(args[0], args[1], m, args[2])
                    expected = reference(args[0], args[1], m, args[2])
                    self.assertEqual(out.dtype, torch.float32)
                    self.assertTrue(out.is_contiguous())
                    self.assertEqual(out.untyped_storage().nbytes(), out.numel()*4)
                    self.assertTrue(torch.equal(out.view(torch.int32),
                                                expected.view(torch.int32)))
                    for x in args:
                        self.assertNotEqual(out.untyped_storage().data_ptr(),
                                            x.untyped_storage().data_ptr())
            for x, saved in zip((d, n, r), originals):
                torch.testing.assert_close(x, saved, rtol=0, atol=0, equal_nan=True)

            def derivatives(fn, live):
                args = tuple(x.clone().requires_grad_(i in live)
                             for i, x in enumerate((d, n, r)))
                result = fn(args[0], args[1], m, args[2])
                inputs = tuple(args[i] for i in live)
                # Deliberately nonzero upstream on rejected edges.
                grads = torch.autograd.grad(result.square().sum() + result.sum(),
                                            inputs, create_graph=True)
                second = torch.autograd.grad(sum(g.square().sum() for g in grads),
                                             inputs)
                return result, grads, second

            for live in ((0, 1, 2), (0,), (1,), (2,)):
                with self.subTest(strided=strided, live=live):
                    actual = derivatives(observation_descriptor, live)
                    expected = derivatives(reference, live)
                    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
                    for a, b in zip(actual[1]+actual[2], expected[1]+expected[2]):
                        self.assertTrue(torch.isfinite(a).all())
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
            with torch.autograd.forward_ad.dual_level():
                args = tuple(torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
                             for x in (d, n, r))
                self.assertFalse(_plain_geometry(*args))
                actual = observation_descriptor(args[0], args[1], m, args[2])
                expected = reference(args[0], args[1], m, args[2])
                a = torch.autograd.forward_ad.unpack_dual(actual)
                b = torch.autograd.forward_ad.unpack_dual(expected)
                torch.testing.assert_close(a.primal, b.primal, rtol=0, atol=0)
                torch.testing.assert_close(a.tangent, b.tangent, rtol=0, atol=0)
                self.assertEqual(a.tangent[~m].count_nonzero().item(), 0)

    def test_gc_descriptor_direct_construction_real_replay(self):
        import rgformer.neighborhood as nb

        def legacy_descriptor(delta, distance, mask, rms):
            with nb.fp32(delta):
                delta = delta.float().masked_fill(~mask[..., None], 0)
                distance = distance.float().masked_fill(~mask, 0)
                r = rms.float()[..., None]
                return torch.cat((delta / r, distance[..., None] / r,
                                  (r + EPS).log().expand(*distance.shape, 1)), -1).masked_fill(
                                      ~mask[..., None], 0)

        def legacy_edges(g, start, end, k=None):
            k = g.indices.shape[-1] if k is None else min(k, g.indices.shape[-1])
            idx = g.indices[:, start:end, :k]
            valid = g.valid[:, start:end, :k]
            with nb.fp32(g.source_xyz):
                delta = (nb.gather_tokens(g.source_xyz, idx) -
                         g.anchor_xyz[:, start:end, None, :]).masked_fill(~valid[..., None], 0)
                distance = torch.where(g.refined_distance_mask[:, start:end, :k],
                                       g.distances[:, start:end, :k], spatial_norm(delta))
            return idx, delta, distance, valid

        for live, bf16, reuse, replay in (
                (False, False, True, False), (False, True, True, True),
                (False, False, False, True), (True, False, False, True),
                (True, True, False, True)):
            with self.subTest(live=live, bf16=bf16, reuse=reuse, replay=replay):
                torch.manual_seed(178)
                cfg = gc_config(dropout=.2, use_eigenvalues=False, radius_factor=.7)
                model = GeometryConvolution(4, 6, [2, 4, 6], cfg).train()
                legacy_model = deepcopy(model)
                src, sm, dst, dm, ids = example()
                # Keep the second sample empty; the first includes valid but
                # radius-rejected neighbors as well as safe-index padding.
                sm[1] = False
                dm[1] = False
                src[~sm] = float("nan")
                dst[~dm] = float("nan")
                x = torch.randn(2, 2, 6, 4)
                x.masked_fill_(~sm[:, None, :, None], float("nan"))
                upstream = torch.randn(2, 2, 4, 6)

                def evaluate(module, legacy):
                    a = src.clone().requires_grad_(live)
                    b = dst.clone().requires_grad_(live)
                    f = x.clone().requires_grad_()
                    g = Neighborhood(a, sm, b, dm, ids, max_neighbors=6,
                                     query_chunk=3, cache_static_messages=reuse)
                    with ExitStack() as stack:
                        if legacy:
                            stack.enter_context(patch.object(nb, "observation_descriptor",
                                                             legacy_descriptor))
                            stack.enter_context(patch.object(Neighborhood, "raw_edges",
                                                             legacy_edges))
                        prepared = module.prepare(g, 3)
                        _, raw, _, valid = g.raw_edges(0, 3, 6)
                        self.assertTrue((valid[..., :2] & ~prepared.scales[0].mask[:, :3]).any()
                                        or (valid & ~prepared.scales[-1].mask[:, :3]).any())
                        self.assertTrue(torch.isfinite(raw).all())
                        # Verify real per-scale geometry and cache values,
                        # not just output agreement after learned layers.
                        edges = tuple(g.iter_message_geometry(prepared, 0, 3, 6))
                        if reuse:
                            for first, second in zip(edges, g.iter_message_geometry(prepared, 0, 3, 6)):
                                self.assertIs(first[0], second[0])
                        else:
                            self.assertFalse(g._message_geometry)
                        torch.manual_seed(179)
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                            out = module(f, g, message_chunk=3, checkpoint_chunks=replay)
                        rng_fwd = torch.get_rng_state().clone()
                        inputs = (f,) + ((a,b) if live else ()) + tuple(module.parameters())
                        grads = torch.autograd.grad(out, inputs, upstream.to(out.dtype))
                        rng_bwd = torch.get_rng_state().clone()
                    return out, grads, edges, rng_fwd, rng_bwd

                actual = evaluate(model, False)
                expected = evaluate(legacy_model, True)
                torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
                for a, b in zip(actual[1], expected[1]):
                    self.assertTrue(torch.isfinite(a).all())
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                for a, b in zip(actual[2], expected[2]):
                    for x1, x2 in zip(a, b):
                        self.assertTrue(torch.equal(x1.view(torch.int32), x2.view(torch.int32)))
                for a, b in zip(actual[3:], expected[3:]):
                    self.assertTrue(torch.equal(a, b))

    def test_gc_owned_edge_mask_arithmetic_and_derivatives(self):
        # Test the exact three freshly allocated arithmetic results used
        # by GC. Preserve the original contiguous fallback on strided
        # results and never mutate an input or an operand saved by backward.
        torch.manual_seed(177)
        invalid = torch.tensor([[False, True, False], [True, False, True]])
        for op in (lambda a, b: a-b,
                   lambda a, b: torch.addcmul(a, a, b),
                   lambda a, b: a*b):
            for strided in (False, True):
                with self.subTest(op=op, strided=strided):
                    a = torch.randn(2, 3, 4)
                    b = torch.randn_like(a)
                    if strided:
                        a = a.transpose(0, 1).contiguous().transpose(0, 1)
                        b = b.transpose(0, 1).contiguous().transpose(0, 1)
                    a.requires_grad_()
                    b.requires_grad_()
                    raw = op(a, b)
                    self.assertEqual(raw.is_contiguous(), not strided)
                    before_a, before_b = a.detach().clone(), b.detach().clone()
                    expected = op(a, b).masked_fill(invalid[..., None], 0)
                    ptr = raw.untyped_storage().data_ptr()
                    actual = _mask_owned_edges(raw, invalid[..., None])
                    self.assertEqual(actual.untyped_storage().data_ptr() == ptr,
                                     not strided)
                    self.assertEqual(actual.stride(), expected.stride())
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    upstream = torch.randn_like(actual)
                    actual_g = torch.autograd.grad(actual, (a, b), upstream,
                                                  create_graph=True)
                    expected_g = torch.autograd.grad(expected, (a, b), upstream,
                                                    create_graph=True)
                    for x, y in zip(actual_g, expected_g):
                        torch.testing.assert_close(x, y, rtol=0, atol=0)
                    if actual_g[0].requires_grad:
                        ga = torch.autograd.grad(actual_g[0].sum(), (a, b),
                                                 allow_unused=True)
                        ge = torch.autograd.grad(expected_g[0].sum(), (a, b),
                                                 allow_unused=True)
                        for x, y in zip(ga, ge):
                            torch.testing.assert_close(x, y, rtol=0, atol=0)
                    torch.testing.assert_close(a, before_a, rtol=0, atol=0)
                    torch.testing.assert_close(b, before_b, rtol=0, atol=0)
                    with torch.autograd.forward_ad.dual_level():
                        da = torch.autograd.forward_ad.make_dual(a.detach(),
                                                                 torch.ones_like(a))
                        db = torch.autograd.forward_ad.make_dual(b.detach(),
                                                                 -torch.ones_like(b))
                        dual = _mask_owned_edges(op(da, db), invalid[..., None])
                        ref = op(da, db).masked_fill(invalid[..., None], 0)
                        for x, y in zip(torch.autograd.forward_ad.unpack_dual(dual),
                                        torch.autograd.forward_ad.unpack_dual(ref)):
                            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_gc_shared_masked_descriptor_real_forward_backward(self):
        # Run the actual multiscale grouped GC against EC-176's mask/copy
        # path. The reference keeps every old allocation but uses the same
        # learned tensors, geometry, chunk partition, and random stream.
        legacy_forward = MLP.forward
        def old_forward(module, x, *, valid=None, _input_masked=False,
                        _defer_final_mask=False):
            return legacy_forward(module, x, valid=valid,
                                  _defer_final_mask=_defer_final_mask)

        for bf16, live, replay, frozen in (
                (False, False, False, False), (True, False, True, False),
                (False, True, True, False), (True, True, False, True)):
            with self.subTest(bf16=bf16, live=live, replay=replay, frozen=frozen):
                torch.manual_seed(178)
                config = gc_config(dropout=.15, use_eigenvalues=False,
                                   kernel_hidden_dims=[5, 4],
                                   position_hidden_dims=[], include_unweighted_mean=True)
                model = GeometryConvolution(4, 6, [2, 6], config).train()
                if frozen:
                    model.requires_grad_(False)
                baseline = deepcopy(model)
                src, sm, dst, dm, ids = example()
                # Include a completely empty bank and a padded query.
                sm[1] = False
                dm[1] = False
                src[~sm] = float("nan")
                dst[~dm] = float("nan")
                x = torch.randn(2, 3, 4, 6).transpose(-1, -2)
                x.masked_fill_(~sm[:, None, :, None], float("nan"))
                upstream = torch.randn(2, 3, 4, 6)

                def evaluate(module, legacy):
                    a = src.clone().requires_grad_(live)
                    b = dst.clone().requires_grad_(live)
                    features = x.clone().requires_grad_()
                    g = Neighborhood(a, sm, b, dm, ids, max_neighbors=6,
                                     query_chunk=2, cache_static_messages=not live)
                    yielded, kernel, position = [], [], []
                    orig_iter = g.iter_message_geometry

                    def traced(*args):
                        for eta, radial in orig_iter(*args):
                            yielded.append(eta)
                            yield eta, radial

                    def capture(target):
                        def hook(_module, args):
                            target.append(args[0])
                        return hook

                    handles = []
                    with ExitStack() as stack:
                        if legacy:
                            stack.enter_context(patch.object(MLP, "forward", old_forward))
                            stack.enter_context(patch(
                                "rgformer.convolution._mask_owned_edges",
                                lambda value, invalid: value.masked_fill(invalid, 0)))
                        else:
                            stack.enter_context(patch.object(g, "iter_message_geometry", traced))
                            for scale in module.scales:
                                handles.append(scale.kernel.first.register_forward_pre_hook(
                                    capture(kernel)))
                                handles.append(scale.position.first.register_forward_pre_hook(
                                    capture(position)))
                        torch.manual_seed(179)
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                            out = module(features, g, message_chunk=3,
                                         checkpoint_chunks=replay)
                        state_fwd = torch.get_rng_state().clone()
                        for handle in handles:
                            handle.remove()
                        if not legacy:
                            self.assertEqual(len(yielded), 4)
                            self.assertEqual(len(kernel), len(yielded))
                            self.assertEqual(len(position), len(yielded))
                            for eta, k_input, p_input in zip(yielded, kernel, position):
                                self.assertIs(k_input, eta)
                                self.assertIs(p_input, eta)
                            if not live:
                                self.assertEqual(len(g._message_geometry), 4)
                                # A second traversal must return the same
                                # immutable descriptor, not a modified copy.
                                prepared = module.prepare(g, 3)
                                for eta, expected in zip(
                                        (eta for start in (0, 3)
                                         for eta, _ in orig_iter(prepared, start,
                                                               min(start+3, 4), 6)),
                                        yielded):
                                    self.assertIs(eta, expected)
                            else:
                                self.assertEqual(len(g._message_geometry), 0)
                        inputs = (features,) + ((a, b) if live else ())
                        inputs += tuple(t for t in module.parameters() if t.requires_grad)
                        grads = torch.autograd.grad(out, inputs, upstream.to(out.dtype))
                        state_bwd = torch.get_rng_state().clone()
                    return out, grads, state_fwd, state_bwd

                actual = evaluate(model, False)
                expected = evaluate(baseline, True)
                torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
                self.assertEqual(actual[0][:, :, 3].count_nonzero().item(), 0)
                self.assertEqual(actual[0][1].count_nonzero().item(), 0)
                for i, (grad, ref) in enumerate(zip(actual[1], expected[1])):
                    self.assertTrue(torch.isfinite(grad).all())
                    # Sharing live masked descriptor inputs may change
                    # accumulation association at its upstream geometry.
                    tol = dict(rtol=2e-5, atol=2e-7) if live and i in (1, 2) else dict(rtol=0, atol=0)
                    torch.testing.assert_close(grad, ref, **tol)
                torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)
                torch.testing.assert_close(actual[3], expected[3], rtol=0, atol=0)


    def test_message_range_boundary_exact_rounding_and_vjp(self):
        """Finite delta rounding can flip both FP32 range boundaries."""
        top = torch.finfo(torch.float32).max
        u = 2.**-149
        rows = [
            # Normal operands: true half-subnormal midpoint plus/minus a
            # discarded endpoint bit. Include both signs and even/odd ties.
            (-2.**-50, 2.**-25, 2.**-125, 0.),
            (2.**-50, -2.**-25, 2.**-125, 0.),
            (2.**-50, 2.**-25, 3*2.**-125, 0.),
            (-2.**-50, -2.**-25, 3*2.**-125, 0.),
            (0., 2.**-25, 2.**-125, 0.),
            (0., -2.**-25, 2.**-125, 0.),
            (-2.**-26, .5, u, 0.),
            (2.**-26, -.5, u, 0.),
            # Lowest normal binade, including a nonzero position term.
            (-2.**-50, 2.**-25, 2.**-102, 0.),
            (2.**-50, 2.**-25, 2.**-102, u),
            # The rounded difference makes the native sum overflow,
            # although the original finite endpoints give +/-max.
            (2.**102, top, 1., 2.**103),
            (-2.**102, -top, 1., -2.**103),
            (0., top, 1., 2.**103),  # true overflow, not clamped
            (0., -top, 1., -2.**103),
            # Native max, but the two discarded/additive quarter-ULPs
            # reach the true overflow midpoint.
            (-2.**102, top, 1., 2.**102),
            # Ordinary lane and rejected lane, plus a genuine nonfinite.
            (1., 4., .5, 2.),
            (2.**102, top, 1., 2.**103),
            (0., 1., .5, float("inf")),
        ]
        frac = Fraction.from_float
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                inputs = torch.tensor(rows, dtype=torch.float32, device=device)
                c,n,k,p = (col.clone().requires_grad_() for col in inputs.unbind(-1))
                valid = torch.ones_like(c, dtype=torch.bool)
                valid[-2] = False
                delta = (n-c).masked_fill(~valid, 0.)
                native = torch.addcmul(p,k,delta)
                # On CPU the baseline demonstrably loses the endpoint bit
                # at both boundaries (GPU denormal behavior is separately
                # included in this target-device regression).
                if device == "cpu":
                    self.assertEqual(native[0].item(),0.)
                    self.assertTrue(torch.isinf(native[10:12]).all())
                    self.assertEqual(native[14].item(),top)
                expected = [_product_reference_bits(frac(kk)*(frac(nn)-frac(cc))+frac(pp))
                            for cc,nn,kk,pp in inputs[:-1].cpu().tolist()]
                expected[-1] = 0
                # Tiny block size forces multiple exceptional gathers.
                with patch("rgformer.convolution._WIDE_MESSAGE_REPAIR_ITEMS",3):
                    y = _edge_message(p,k,delta,c,n,repair_wide=True,
                                      valid=valid).masked_fill(~valid,0.)
                self.assertEqual(y[:-1].detach().cpu().view(torch.int32).tolist(),expected)
                self.assertEqual(y[15].item(),native[15].item())
                self.assertTrue(torch.isposinf(y[-1]))
                g = torch.full_like(y,.75)
                g[10:15] = 2.**-100
                g[-2:] = 0.
                gc,gn,gk,gp = torch.autograd.grad(y,(c,n,k,p),g,create_graph=True)
                expected_gk = [_product_reference_bits(frac(gg)*(frac(nn)-frac(cc)))
                               for (cc,nn,kk,pp),gg in
                               zip(inputs[:-1].cpu().tolist(),g[:-1].cpu().tolist())]
                self.assertEqual(gk[:-1].detach().cpu().view(torch.int32).tolist(),expected_gk)
                torch.testing.assert_close(gc,-g*k,rtol=0,atol=0)
                torch.testing.assert_close(gn,g*k,rtol=0,atol=0)
                torch.testing.assert_close(gp,g,rtol=0,atol=0)
                mixed = torch.autograd.grad(gk[:-1].sum(),(c,n))
                torch.testing.assert_close(mixed[0],-g,rtol=0,atol=0)
                torch.testing.assert_close(mixed[1],g,rtol=0,atol=0)
                # Nonfinite and masked lanes are not sent to the integer
                # path. The genuine infinity is from the position term.

    def test_message_range_boundary_real_gc_cgc(self):
        """Both failure classes reach grouped learned convolution outputs."""
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False,
                        radius_factor=3.)
        top = torch.finfo(torch.float32).max
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for continuous in (False, True):
                for high in (False, True):
                    for chunk, checked in ((1, True), (3, False)):
                        with self.subTest(device=device, continuous=continuous,
                                          high=high, checkpoint=checked):
                            model = (ContinuousGeometryConvolution(1,1,[EPS],cfg,[])
                                     if continuous else GeometryConvolution(1,1,[3],cfg))
                            model = model.to(device).eval()
                            with torch.no_grad():
                                for parameter in model.parameters():
                                    parameter.zero_()
                                    parameter.requires_grad_(False)
                                model.source.weight.fill_(1.)
                                model.out.weight[0,1] = 1. if high else 2.**100
                                scale = model.scales[0]
                                scale.kernel.last.bias.fill_(20. if high else 2.**-125)
                                scale.kernel.last.bias.requires_grad_(True)
                                if high:
                                    scale.position.last.weight[0,0] = 2.**103
                                else:
                                    # Force the real nonself edge weight
                                    # close to one, so its subnormal message
                                    # survives the FP32 aggregate and can
                                    # be observed after the final projection.
                                    scale.weight.mlp.first.weight[0,2+3] = 40.
                                    scale.weight.mlp.first.bias.fill_(-20.)
                            n = 2 if continuous else 3
                            xyz = torch.zeros(1,n,3,device=device)
                            xyz[0,1,0] = EPS
                            mask = torch.ones(1,n,dtype=torch.bool,device=device)
                            x = torch.zeros(1,2,n,1,device=device)
                            if high:
                                x[0,0,0,0] = 2.**102
                                x[0,0,1,0] = top
                                x[0,1,1,0] = 2.**102
                            else:
                                x[0,:,0,0] = torch.tensor([-2.**-50,2.**-50],device=device)
                                x[0,:,1,0] = 2.**-25
                            if not continuous:
                                mask[:,-1] = False
                                xyz[:,-1] = float("nan")
                                x[:,:,-1,0] = float("nan")
                            x.requires_grad_()
                            if continuous:
                                def run(f):
                                    return model(f,ContinuousGeometry(xyz),message_chunk=chunk)
                            else:
                                geo = Neighborhood.same_set(xyz,mask,max_neighbors=3,query_chunk=1)
                                def run(f):
                                    return model(f,geo,message_chunk=chunk,
                                                 checkpoint_chunks=checked)
                            y = (checkpoint(run,x,use_reentrant=False)
                                 if continuous and checked else run(x))
                            self.assertTrue(torch.isfinite(y).all())
                            if high:
                                radial = math.exp(-1. if continuous else -.5)
                                alpha = radial/(1.+radial+(0. if continuous else 2*EPS))
                                expected = torch.tensor([top,3*2.**102],device=device)*alpha
                                torch.testing.assert_close(y[0,:,0,0],expected,rtol=5e-6,atol=0)
                                torch.testing.assert_close(y[0,:,1,0],-expected,rtol=5e-6,atol=0)
                            else:
                                self.assertEqual(y[0,0,0,0].item(),2.**-49)
                                self.assertEqual(y[0,0,1,0].item(),-2.**-49)
                                self.assertEqual(y[0,1].count_nonzero().item(),0)
                            if not continuous:
                                self.assertEqual(y[:,:,2].count_nonzero().item(),0)
                            upstream = torch.zeros_like(y)
                            upstream[0,0,0,0] = 2.**-100
                            gx,gk = torch.autograd.grad(y,(x,scale.kernel.last.bias),upstream)
                            self.assertTrue(torch.isfinite(gx).all())
                            self.assertTrue(torch.isfinite(gk).all())
                            if high:
                                expected_x = alpha*2.**-100
                                tail = 4*math.exp(-40)/(1+math.exp(-40))**2
                                expected_k = alpha*2.**-100*(top-2.**102)*tail
                            else:
                                radial = math.exp(-1. if continuous else -.5)
                                if continuous:
                                    alpha = 1./(1.+math.exp(-39.))
                                else:
                                    w = radial/(1.+math.exp(-20.))
                                    alpha = w/(EPS+w+1./(1.+math.exp(20.)))
                                expected_x = alpha*2.**-125
                                expected_k = alpha*(2.**-25+2.**-50)
                            torch.testing.assert_close(gx[0,0,:2,0],
                                torch.tensor([-expected_x,expected_x],device=device),rtol=5e-6,atol=0)
                            self.assertAlmostEqual(gk.item(),expected_k,delta=abs(expected_k)*5e-6)
                            if not continuous:
                                self.assertEqual(gx[:,:,2].count_nonzero().item(),0)

    def test_message_range_boundary_bf16_midpoint_real_cgc(self):
        """One recovered FP32 bit can change the actual BF16 output."""
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        scale_gate_hidden_dims=[], include_unweighted_mean=False)
        kernel = (129/128)*2.**-126
        center, neighbor = 2.**-24, 1.5
        # The unrepaired product is at a BF16 midpoint (193.5 units).
        # The true FP32 message rounds one FP32 ULP below it.
        expected = 193*2.**-133
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available()
                                  and torch.cuda.is_bf16_supported() else []):
            with self.subTest(device=device):
                model = ContinuousGeometryConvolution(1,1,[EPS],cfg,[]).to(device).eval()
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.zero_()
                        parameter.requires_grad_(False)
                    model.source.weight.fill_(1.)
                    model.out.weight[0,1] = 1.
                    scale = model.scales[0]
                    scale.kernel.last.bias.fill_(kernel)
                    scale.kernel.last.bias.requires_grad_(True)
                    scale.weight.mlp.first.weight[0,5] = 40.
                    scale.weight.mlp.first.bias.fill_(-20.)
                xyz = torch.tensor([[[0.,0.,0.],[EPS,0.,0.]]],device=device)
                x = torch.tensor([[[center],[neighbor]]],device=device,requires_grad=True)
                for chunk, checked in ((1,True),(2,False)):
                    def run(f):
                        return model(f,ContinuousGeometry(xyz),message_chunk=chunk)
                    with torch.autocast(device,dtype=torch.bfloat16):
                        y = checkpoint(run,x,use_reentrant=False) if checked else run(x)
                    self.assertEqual(y.dtype,torch.bfloat16)
                    self.assertEqual(y[0,0,0].item(),expected)
                    self.assertEqual(y[0,1,0].item(),-expected)
                    upstream = torch.zeros_like(y)
                    upstream[0,0,0] = 1.
                    gx,gk = torch.autograd.grad(y,(x,scale.kernel.last.bias),upstream)
                    torch.testing.assert_close(gx,torch.tensor([[[-kernel],[kernel]]],device=device),
                                               rtol=0,atol=0)
                    self.assertEqual(gk.item(),neighbor)

    def test_message_endpoint_residual_exact_rounding_and_vjp(self):
        """A fused product cannot restore a previously lost endpoint bit."""
        top = torch.finfo(torch.float32).max
        tiny = 2.**-149
        rows = [
            # c, n, k, p: ordinary finite subtraction loses a real tail.
            (1., 2.**25, .5, -2.**24),
            (-1., -2.**25, .5, 2.**24),
            (3., 2.**25, .5, -2.**24),
            # EC-181 half delta rounds away the entire wide residual.
            (-2.**127, 2.**127+2.**104, .25, -2.**126),
            (2.**127, -2.**127-2.**104, .25, 2.**126),
            (-top, top, 1., -top),
            (-top, top, 0., 3.),
            (-top, top, 1., 0.),  # genuinely unrepresentable
            # Sticky bits, subnormal ties and signed zero. All selected.
            (tiny, 2.**25, .5, -2.**24),
            (3*tiny, 2.**25, .5, -2.**24),
            (-tiny, -2.**25, .5, 2.**24),
            (-3*tiny, -2.**25, .5, 2.**24),
            (0., 2.**25, .5, -2.**24),
            # A normal, unselected lane and a rejected finite wide lane.
            (1., 4., .5, 2.),
            (-top, top, .25, -top/4),
        ]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                inputs = torch.tensor(rows, dtype=torch.float32).to(device)
                c,n,k,p = (col.clone().requires_grad_() for col in inputs.unbind(-1))
                valid = torch.ones_like(c,dtype=torch.bool)
                valid[-1] = False
                g = torch.full_like(c,.75)
                g[3:8] = .125
                g[-1] = 0.
                delta = (n-c).masked_fill(~valid, 0.)
                # Actual old native path and actual old wide half-scale
                # expression both lost the residual in these stored rows.
                old = torch.addcmul(p,k,delta)
                self.assertEqual(old[0].item(),0.)
                self.assertEqual(torch.addcmul(p[3],k[3]*2,
                    n[3]*.5-c[3]*.5).item(),0.)
                with patch("rgformer.convolution._WIDE_MESSAGE_REPAIR_ITEMS",3):
                    y = _edge_message(p,k,delta,c,n,repair_wide=True,
                                      valid=valid).masked_fill(~valid,0.)
                frac = Fraction.from_float
                vals = [[frac(x) for x in row] for row in inputs.cpu().tolist()]
                expected = [_product_reference_bits(kk*(nn-cc)+pp)
                            for cc,nn,kk,pp in vals]
                expected[-1] = 0
                self.assertEqual(y.detach().cpu().view(torch.int32).tolist(),expected)
                self.assertEqual(y[13].item(),old[13].item())
                gc,gn,gk,gp = torch.autograd.grad(y,(c,n,k,p),g,create_graph=True)
                ref = [_product_reference_bits(frac(gg)*(nn-cc))
                       for (cc,nn,kk,pp),gg in zip(vals,g.cpu().tolist())]
                self.assertEqual(gk.detach().cpu().view(torch.int32).tolist(),ref)
                self.assertEqual(gk[2].item(),25165822.)
                torch.testing.assert_close(gc,-g*k,rtol=0,atol=0)
                torch.testing.assert_close(gn,g*k,rtol=0,atol=0)
                torch.testing.assert_close(gp,g,rtol=0,atol=0)
                mixed = torch.autograd.grad(gk.sum(),(c,n))
                torch.testing.assert_close(mixed[0],-g,rtol=0,atol=0)
                torch.testing.assert_close(mixed[1],g,rtol=0,atol=0)

                # Direct local forward AD must retain the original
                # differential even on a selected wide lane. In particular
                # zero dk must not multiply the overflowing native delta.
                with torch.autograd.forward_ad.dual_level():
                    aa = torch.autograd.forward_ad.make_dual(c.detach(),
                        torch.ones_like(c))
                    bb = torch.autograd.forward_ad.make_dual(n.detach(),
                        torch.full_like(n,2.))
                    kk = torch.autograd.forward_ad.make_dual(k.detach(),
                        torch.zeros_like(k))
                    pp = torch.autograd.forward_ad.make_dual(p.detach(),
                        torch.zeros_like(p))
                    dd = (bb-aa).masked_fill(~valid,0.)
                    dual = _edge_message(pp,kk,dd,aa,bb,repair_wide=True,
                                         valid=valid).masked_fill(~valid,0.)
                    primal,tangent = torch.autograd.forward_ad.unpack_dual(dual)
                    torch.testing.assert_close(primal,y.detach(),rtol=0,atol=0)
                    torch.testing.assert_close(tangent,k.detach().masked_fill(~valid,0.),
                                               rtol=0,atol=0)

    def test_message_endpoint_residual_real_gc_cgc(self):
        """Lost endpoint bits reach actual grouped GC/CGC output and VJP."""
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False,
                        radius_factor=3.)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = (False, True) if device == "cpu" or torch.cuda.is_bf16_supported() else (False,)
            for continuous in (False, True):
                for bf16 in modes:
                    for chunk, checked in ((1, True), (3, False)):
                        with self.subTest(device=device, continuous=continuous,
                                          bf16=bf16, checkpoint=checked):
                            model = (ContinuousGeometryConvolution(1, 1, [EPS], cfg, [])
                                     if continuous else GeometryConvolution(1, 1, [3], cfg))
                            model = model.to(device).eval()
                            with torch.no_grad():
                                for parameter in model.parameters():
                                    parameter.zero_()
                                    parameter.requires_grad_(False)
                                model.source.weight.fill_(1.)
                                model.out.weight[0,1] = 1.
                                scale = model.scales[0]
                                scale.kernel.last.bias.fill_(20.)
                                scale.kernel.last.bias.requires_grad_(True)
                                scale.position.last.weight[0,0] = -(2.**25)
                            n = 2 if continuous else 3
                            xyz = torch.zeros(1,n,3,device=device)
                            xyz[0,1,0] = EPS
                            mask = torch.ones(1,n,dtype=torch.bool,device=device)
                            x = torch.zeros(1,2,n,1,device=device)
                            x[0,:,0,0] = torch.tensor([1.,3.],device=device)
                            x[:,:,1,0] = 2.**25
                            if not continuous:
                                mask[:,-1] = False
                                xyz[:,-1] = float("nan")
                                x[:,:,-1,0] = float("nan")
                            x.requires_grad_()
                            if continuous:
                                def run(f):
                                    return model(f,ContinuousGeometry(xyz),message_chunk=chunk)
                            else:
                                geo = Neighborhood.same_set(xyz,mask,max_neighbors=3,query_chunk=1)
                                def run(f):
                                    return model(f,geo,message_chunk=chunk,
                                                 checkpoint_chunks=checked)
                            with torch.autocast(device,dtype=torch.bfloat16,enabled=bf16):
                                y = (checkpoint(run,x,use_reentrant=False)
                                     if checked and continuous else run(x))
                            radial = math.exp(-1. if continuous else -.5)
                            alpha = radial/(1.+radial+(0. if continuous else 2*EPS))
                            # The two feature differences are -1 and -3
                            # after exact cancellation with the position term.
                            tol = .025 if bf16 else 5e-6
                            expected = torch.tensor([1.,3.],device=device)*alpha
                            torch.testing.assert_close(y[0,:,0,0].float(),-expected,rtol=tol,atol=0)
                            torch.testing.assert_close(y[0,:,1,0].float(),expected,rtol=tol,atol=0)
                            if not continuous:
                                self.assertEqual(y[:,:,2].count_nonzero().item(),0)
                            upstream = torch.zeros_like(y)
                            upstream[0,0,0,0] = 1.
                            upstream[0,1,0,0] = .5
                            gx,gk = torch.autograd.grad(y,(x,scale.kernel.last.bias),upstream)
                            expected_x = alpha*torch.tensor([1.,.5],device=device)
                            torch.testing.assert_close(gx[0,:,0,0],-expected_x,rtol=tol,atol=0)
                            torch.testing.assert_close(gx[0,:,1,0],expected_x,rtol=tol,atol=0)
                            tail = 4*math.exp(-40)/(1+math.exp(-40))**2
                            expected_k = alpha*((2.**25-1)+.5*(2.**25-3))*tail
                            self.assertAlmostEqual(gk.item(),expected_k,
                                                   delta=abs(expected_k)*tol)
                            if not continuous:
                                self.assertEqual(gx[:,:,2].count_nonzero().item(),0)

    def test_wide_message_finite_forward_and_native_derivatives(self):
        """A false Inf in v_j-v_i must not poison the finite message or VJP."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                top = torch.finfo(torch.float32).max
                # G=2, Q=1, K=4, C=1: shared kernel and position, wide
                # signs, a zero kernel, an ordinary lane, and rejected padding.
                center = torch.tensor([[[[[-top]]], [[[top]]]]],
                                      device=device, requires_grad=True)
                neighbor = torch.tensor(
                    [[[[[top], [top], [-top], [float("nan")]]],
                      [[[-top], [-top], [top], [float("inf")]]]]],
                    device=device, requires_grad=True)
                kernel = torch.tensor([[[[[.25], [0.], [.5], [0.]]]]],
                                      device=device, requires_grad=True)
                position = torch.tensor([[[[[-top/4], [3.], [2.], [0.]]]]],
                                        device=device, requires_grad=True)
                invalid = torch.tensor([[[[[False], [False], [False], [True]]]]],
                                       device=device)
                upstream = torch.tensor(
                    [[[[[.125], [.0625], [.5], [0.]]],
                      [[[.03125], [-.0625], [-.25], [0.]]]]], device=device)

                def run(repair):
                    delta = (neighbor-center).masked_fill(invalid, 0.)
                    return _edge_message(position, kernel, delta, center, neighbor,
                                         repair_wide=repair).masked_fill(invalid, 0.)

                old = run(False)
                self.assertTrue(torch.isinf(old[0, 0, 0, 0, 0]))
                self.assertTrue(torch.isnan(old[0, 0, 0, 1, 0]))
                with patch("rgformer.convolution._WIDE_MESSAGE_REPAIR_ITEMS", 2):
                    actual = run(True)
                # Reference in binary64 only in the test, with a direct
                # independent original formula and independently broadcast VJP.
                c = center.detach().double().requires_grad_()
                n = neighbor.detach().double().requires_grad_()
                k = kernel.detach().double().requires_grad_()
                p = position.detach().double().requires_grad_()
                delta = (n-c).masked_fill(invalid, 0.)
                reference = (p+k*delta).masked_fill(invalid, 0.)
                expected = torch.autograd.grad(reference, (c,n,k,p), upstream.double())
                torch.testing.assert_close(actual, reference.float(), rtol=0, atol=0)
                grads = torch.autograd.grad(actual, (center,neighbor,kernel,position),
                                            upstream, create_graph=True)
                for grad, ref in zip(grads, expected):
                    self.assertTrue(torch.isfinite(grad).all())
                    torch.testing.assert_close(grad, ref.float(), rtol=2e-6, atol=0)
                # Mixed higher derivative: d/dv of the kernel VJP follows
                # the live endpoints, not the detached candidate selection.
                mixed = torch.autograd.grad(grads[2].sum(), (center,neighbor))
                masked_g = upstream.masked_fill(invalid, 0.)
                torch.testing.assert_close(mixed[0], -masked_g.sum(-2, keepdim=True),
                                           rtol=0, atol=0)
                torch.testing.assert_close(mixed[1], masked_g, rtol=0, atol=0)

                # With a frozen unit kernel, a maximum upstream has a
                # representable feature VJP. Native differentiation of
                # (2*k)*half_delta would overflow before the half factor.
                a = torch.tensor([-top], device=device, requires_grad=True)
                b = torch.tensor([top], device=device, requires_grad=True)
                one = torch.ones_like(a)
                y = _edge_message(-one*top, one, b-a, a, b, repair_wide=True)
                self.assertEqual(y.item(), top)
                ga, gb = torch.autograd.grad(y, (a,b), torch.full_like(y,top))
                self.assertEqual(ga.item(), -top)
                self.assertEqual(gb.item(), top)

                # A transposed arithmetic workspace exercises the strided
                # fallback. A real wide pair rejected by the radius mask
                # must not be resurrected, even with finite endpoints.
                a = torch.tensor([[-top, 1.], [-top, 2.]], device=device).T.requires_grad_()
                b = torch.tensor([[top, 4.], [top, 5.]], device=device).T.requires_grad_()
                k = torch.full_like(a, .25, requires_grad=True)
                p = torch.full_like(a, 1., requires_grad=True)
                rejected = torch.tensor([[False, True], [False, False]], device=device)
                d = (b-a).masked_fill(rejected, 0.).T.contiguous().T
                self.assertFalse(d.is_contiguous())
                y = _edge_message(p,k,d,a,b,repair_wide=True).masked_fill(rejected,0.)
                reference = (p.detach().double()+k.detach().double()*
                             (b.detach().double()-a.detach().double())).float()
                reference = reference.masked_fill(rejected,0.)
                torch.testing.assert_close(y,reference,rtol=0,atol=0)
                ga,gb,gk,gp = torch.autograd.grad(y,(a,b,k,p),torch.full_like(y,.125))
                self.assertEqual(ga[0,1].item(),0.)
                self.assertEqual(gb[0,1].item(),0.)
                self.assertEqual(gk[0,1].item(),0.)
                self.assertEqual(gp[0,1].item(),0.)
                self.assertTrue(torch.isfinite(gk).all())

                # Real Inf/NaN are not turned into finite messages.
                bad = torch.tensor([float("inf"), float("nan")], device=device)
                zeros = torch.zeros_like(bad)
                y = _edge_message(zeros, torch.ones_like(bad), bad-zeros,
                                  zeros, bad, repair_wide=True)
                self.assertTrue(torch.isposinf(y[0]))
                self.assertTrue(torch.isnan(y[1]))
                # Both formal feature dtypes detect the exact overflow
                # threshold; an ordinary finite bank avoids the edge scan.
                for dtype in (torch.float32, torch.bfloat16):
                    v = torch.tensor([0., -1., 2.**126], dtype=dtype, device=device)
                    self.assertFalse(_may_have_wide_message_difference(v))
                    v[-1] = -(2.**127)
                    self.assertTrue(_may_have_wide_message_difference(v))
                    v[0] = float("nan")
                    self.assertTrue(_may_have_wide_message_difference(v))

    def test_wide_message_real_gc_cgc_and_checkpoint(self):
        """Actual projected features, learned tanh kernels and shared groups."""
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False,
                        radius_factor=3.)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = (False, True) if device == "cpu" or torch.cuda.is_bf16_supported() else (False,)
            for continuous in (False, True):
                for bf16 in modes:
                    for chunk, checked in ((1, True), (3, False)):
                        with self.subTest(device=device, continuous=continuous,
                                          bf16=bf16, checkpoint=checked):
                            model = (ContinuousGeometryConvolution(1, 1, [EPS], cfg, [])
                                     if continuous else GeometryConvolution(1, 1, [3], cfg))
                            model = model.to(device).eval()
                            with torch.no_grad():
                                for parameter in model.parameters():
                                    parameter.zero_()
                                    parameter.requires_grad_(False)
                                model.source.weight.fill_(1.)
                                model.out.weight[0,1] = 1.
                                scale = model.scales[0]
                                scale.kernel.last.bias.fill_(math.atanh(.25))
                                scale.kernel.last.bias.requires_grad_(True)
                            # Both source features are representable even
                            # in BF16; their opposite-signed difference is not.
                            n = 2 if continuous else 3
                            xyz = torch.zeros(1,n,3,device=device)
                            xyz[0,1,0] = EPS
                            mask = torch.ones(1,n,dtype=torch.bool,device=device)
                            x = torch.zeros(1,2,n,1,device=device)
                            x[:,:,0,0] = -(2.**127)
                            x[:,:,1,0] = 2.**127
                            if not continuous:
                                mask[:,-1] = False
                                xyz[:,-1] = float("nan")
                                x[:,:,-1,0] = float("nan")
                            x.requires_grad_()
                            if continuous:
                                def run(f):
                                    return model(f, ContinuousGeometry(xyz), message_chunk=chunk)
                            else:
                                geo = Neighborhood.same_set(xyz,mask,max_neighbors=3,query_chunk=1)
                                def run(f):
                                    return model(f, geo, message_chunk=chunk,
                                                 checkpoint_chunks=checked)
                            with torch.autocast(device,dtype=torch.bfloat16,enabled=bf16):
                                # The old production path with the same model
                                # produces non-finite outputs on real edges.
                                with patch("rgformer.convolution._may_have_wide_message_difference",
                                           return_value=False):
                                    old = run(x)
                                self.assertFalse(torch.isfinite(old[:,:,:2]).all())
                                # Do not reuse that no-repair run's autocast
                                # or checkpoint graph for the repaired VJP.
                            with torch.autocast(device,dtype=torch.bfloat16,enabled=bf16):
                                y = (checkpoint(run,x,use_reentrant=False)
                                     if checked and continuous else run(x))
                            raw = scale.kernel.last.bias.detach()
                            if bf16:
                                raw = raw.bfloat16().float()
                            kval = fp32_geometry_tanh(raw).item()
                            radial = math.exp(-1. if continuous else -.5)
                            alpha = radial/(1.+radial+(0. if continuous else 2*EPS))
                            expected = alpha*kval*(2.**128)
                            tol = .035 if bf16 else 6e-6
                            torch.testing.assert_close(y[0,:,0,0].float(),
                                torch.full((2,),expected,device=device),rtol=tol,atol=0)
                            torch.testing.assert_close(y[0,:,1,0].float(),
                                torch.full((2,),-expected,device=device),rtol=tol,atol=0)
                            if not continuous:
                                self.assertEqual(y[:,:,2].count_nonzero().item(),0)
                            # A small but normal upstream keeps the kernel
                            # derivative finite. Other learned weights are
                            # frozen so this isolates the message VJP, not
                            # unrelated extreme affine parameter products.
                            upstream = torch.zeros_like(y)
                            upstream[0,0,0,0] = 2.**-118
                            upstream[0,1,0,0] = 2.**-119
                            gx,gk = torch.autograd.grad(y,(x,scale.kernel.last.bias),upstream)
                            self.assertTrue(torch.isfinite(gx).all())
                            self.assertTrue(torch.isfinite(gk).all())
                            expected_k = 1.5*(2.**-118)*alpha*(2.**128)*(1.-math.tanh(raw.item())**2)
                            self.assertAlmostEqual(gk.item(),expected_k,
                                                   delta=abs(expected_k)*tol)
                            for group,g in enumerate((2.**-118,2.**-119)):
                                expected_x = g*alpha*kval
                                self.assertAlmostEqual(gx[0,group,0,0].item(),-expected_x,
                                                       delta=expected_x*tol)
                                self.assertAlmostEqual(gx[0,group,1,0].item(),expected_x,
                                                       delta=expected_x*tol)
                            if not continuous:
                                self.assertEqual(gx[:,:,2].count_nonzero().item(),0)

    def test_fused_message_residual_reaches_real_gc_cgc_and_gradients(self):
        """Native FP32 multiply-add preserves a real learned message tail.

        The feature difference is representable, and all learned operands
        are ordinary-sized. The reference computes with the stored FP32
        kernel and the actual FP32/BF16 feature and position projections.
        No injection into either convolution's message or weight path.
        """
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False,
                        radius_factor=3.)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = (False, True) if device == "cpu" or torch.cuda.is_bf16_supported() else (False,)
            for continuous in (False, True):
                for bf16 in modes:
                    for chunk, checked in ((1, True), (3, False)):
                        with self.subTest(device=device, continuous=continuous,
                                          bf16=bf16, checkpoint=checked):
                            # In BF16 the two projected operands below are
                            # exactly representable, but the FP32 tanh kernel
                            # has a nonzero product tail.
                            raw, feature = ((2.546875, 1.28125) if bf16 else
                                            (.55, 1.0000001192092896))
                            mod = (ContinuousGeometryConvolution(1, 1, [EPS], cfg, [])
                                   if continuous else GeometryConvolution(1, 1, [3], cfg))
                            mod = mod.to(device).eval()
                            with torch.no_grad():
                                for parameter in mod.parameters():
                                    parameter.zero_()
                                mod.source.weight.fill_(1.)
                                mod.out.weight[0, 1] = 1.
                                scale = mod.scales[0]
                                scale.kernel.last.bias.fill_(raw)
                                stored_raw = scale.kernel.last.bias.detach()
                                if bf16:
                                    stored_raw = stored_raw.bfloat16().float()
                                k = fp32_geometry_tanh(stored_raw)[0]
                                pos = -(k * feature)
                                if bf16:
                                    pos = pos.bfloat16().float()
                                scale.position.last.weight[0, 0] = pos
                            # The real neighbor has normalized delta x = 1.
                            # The self-edge has exactly zero message. Both
                            # groups share the geometry, kernel and position
                            # parameters; GC additionally includes padding.
                            n = 2 if continuous else 3
                            xyz = torch.zeros(1, n, 3, device=device)
                            xyz[0, 1, 0] = EPS
                            mask = torch.ones(1, n, dtype=torch.bool, device=device)
                            if not continuous:
                                mask[:, -1] = False
                                xyz[:, -1] = float("nan")
                            x = torch.zeros(1, 2, n, 1, device=device)
                            x[:, :, 1, 0] = feature
                            if not continuous:
                                x[:, :, -1, 0] = float("nan")
                            x.requires_grad_()
                            if continuous:
                                xyz.requires_grad_()
                                def forward(f, u):
                                    return mod(f, ContinuousGeometry(u),
                                               message_chunk=chunk)
                                args = (x, xyz)
                            else:
                                geo = Neighborhood.same_set(xyz, mask,
                                                            max_neighbors=3, query_chunk=1)
                                def forward(f):
                                    return mod(f, geo, message_chunk=chunk)
                                args = (x,)
                            # Python binary64 evaluates the product of the
                            # stored FP32 operands exactly in these cases.
                            kval, pval = k.item(), pos.item()
                            residual = kval * feature + pval
                            self.assertNotEqual(residual, 0.)
                            radial = math.exp(-1. if continuous else -.5)
                            weight = radial / (1.+radial+(0. if continuous else 2*EPS))
                            expected = weight * residual
                            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                y = (checkpoint(forward, *args, use_reentrant=False)
                                     if checked else forward(*args))
                            tol = .025 if bf16 else 5e-6
                            def close(actual, reference, label, rtol=tol):
                                self.assertAlmostEqual(float(actual), float(reference),
                                                       delta=abs(reference)*rtol+1e-20,
                                                       msg=label)
                            for group in range(2):
                                close(y[0, group, 0, 0].item(), expected, "message output")
                            # The small message must reach a real output
                            # parameter and the learned edge-weight gradient.
                            upstream = torch.zeros_like(y)
                            upstream[0, 0, 0, 0] = 1.
                            upstream[0, 1, 0, 0] = .5
                            y.backward(upstream)
                            total = 1.5
                            close(mod.out.weight.grad[0, 1].item(), total*expected,
                                  "output projection")
                            close(scale.position.last.weight.grad[0, 0].item(),
                                  total*weight, "learned position")
                            raw_value = stored_raw.item()
                            tanh_derivative = 1.-math.tanh(raw_value)**2
                            close(scale.kernel.last.bias.grad[0].item(),
                                  total*weight*feature*tanh_derivative, "learned kernel")
                            # GC has sigmoid edge logits, CGC softmax logits.
                            logit_factor = 1. if continuous else .5
                            close(scale.weight.mlp.first.weight.grad[0, 1].item(),
                                  total*weight*(1.-weight)*logit_factor*feature*residual,
                                  "learned edge weight")
                            for group, g in enumerate((1., .5)):
                                close(x.grad[0, group, 0, 0].item(),
                                      -g*weight*kval, "center feature")
                                close(x.grad[0, group, 1, 0].item(),
                                      g*weight*kval, "neighbor feature")
                            if continuous:
                                # Continuous reference coordinates must
                                # retain their actual gradient path.
                                ref_grad = total*(weight*pval -
                                                  2.*weight*(1.-weight)*residual)/EPS
                                close(xyz.grad[0, 1, 0].item(), ref_grad,
                                      "continuous reference", .04 if bf16 else 2e-5)
                                close(xyz.grad[0, 0, 0].item(), -ref_grad,
                                      "continuous center", .04 if bf16 else 2e-5)
                                self.assertTrue(torch.isfinite(xyz.grad).all().item())
                            else:
                                self.assertEqual(y[:, :, -1].count_nonzero().item(), 0)
                                self.assertEqual(x.grad[:, :, -1].count_nonzero().item(), 0)
                            self.assertTrue(torch.isfinite(x.grad).all().item())
                            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                                for p in mod.parameters()))

    def test_dynamic_affine_finite_cancellation_and_native_vjp(self):
        # Independent exact summation of the four *stored* FP32 terms.
        # This does not require undoing the permitted projection rounding.
        rng = random.Random(92)
        rows = [
            [2.**24, 1., -2.**24, 0.],
            [1., 2.**-25, -1., 0.],
            [2.**127, 2.**127, -2.**127, 0.],
            [-2.**127, -2.**127, 2.**127, 0.],
            [2.**50, 1., -2.**50, -.5],
        ]
        for _ in range(2048):
            e = rng.randint(-45, 110)
            big = math.ldexp(rng.randint(2**23, 2**24-1) / 2**24, e)
            small = math.ldexp(rng.choice((-1, 1)) *
                               rng.randint(2**23, 2**24-1) / 2**24,
                               e-rng.randint(11, 65))
            row = [big, -big, small, small*rng.choice((-.5, 0., .5, 1.))]
            rng.shuffle(row)
            rows.append(row)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                terms = torch.tensor(rows, dtype=torch.float32)
                expected = torch.tensor([math.fsum(r) for r in terms.tolist()])
                # Deliberately exercise multiple repair blocks.
                with patch("rgformer.convolution._EDGE_AFFINE_REPAIR_ITEMS", 127):
                    got = _sum_edge_affine(*terms.to(device).unbind(-1))
                torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)

                # Ordinary, rejected and truly nonfinite paths retain
                # their native meaning; wide finite selected rows recover.
                # Rejected GC rows
                # are zeroed by the caller, not treated as real edges.
                cases = torch.tensor([
                    [1., 2., 3., 4.],
                    [2.**24, 1., -2.**24, 0.],
                    [2.**120, 2.**-20, -2.**120, 0.],
                    [2.**127, 2.**127, 0., 0.],
                    [float("inf"), -float("inf"), 1., 0.],
                ], device=device)
                a, b, c, d = cases.unbind(-1)
                valid = torch.tensor([True, False, True, True, True],
                                     device=device)[:, None]
                result = _sum_edge_affine(a[:, None, None], b[:, None, None],
                                          c[:, None, None], d[:, None, None],
                                          valid=valid).flatten()
                expected_cases = a+b+c+d
                expected_cases[2] = 2.**-20
                torch.testing.assert_close(result, expected_cases, rtol=0, atol=0,
                                           equal_nan=True)
                if device == "cpu":
                    # Include an actually representable subnormal residual.
                    tiny = torch.tensor([2.**-110, 2.**-134, -2.**-110, 0.])
                    self.assertEqual(_sum_edge_affine(*tiny.reshape(1,4).unbind(-1)).item(),
                                     2.**-134)

                # Broadcasting: native additive VJP, including bias,
                # projection groups and geometry shared over groups.
                a = torch.full((1,2,3,1,1), 2.**24, device=device,
                               requires_grad=True)
                b = torch.ones((1,1,1,4,1), device=device, requires_grad=True)
                c = torch.full((1,1,3,4,1), -2.**24, device=device,
                               requires_grad=True)
                d = torch.zeros((1,), device=device, requires_grad=True)
                y = _sum_edge_affine(a,b,c,d)
                torch.testing.assert_close(y, torch.ones_like(y), rtol=0, atol=0)
                g = torch.arange(1, y.numel()+1, device=device,
                                 dtype=y.dtype).reshape(y.shape).requires_grad_()
                native = torch.autograd.grad(a+b+c+d, (a,b,c,d), g,
                                             create_graph=True)
                repaired = torch.autograd.grad(y, (a,b,c,d), g,
                                               create_graph=True)
                for actual, reference in zip(repaired, native):
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                # Retain the upstream derivative (e.g. checkpoint/higher-order).
                second = torch.autograd.grad(sum(t.sum() for t in repaired), g)[0]
                torch.testing.assert_close(second, torch.full_like(g, 4.),
                                           rtol=0, atol=0)

                # Real DynamicEdgeMLP geometry term, including finite
                # intermediate overflow. No changed parameter layout.
                edge = DynamicEdgeMLP(1, [], act="gelu", dropout=0.).to(device)
                with torch.no_grad():
                    edge.mlp.first.weight.zero_()
                    edge.mlp.first.weight[0,2] = 1.
                    edge.mlp.first.bias.zero_()
                left = torch.full((1,1,1,1,1), 2.**127, device=device,
                                  requires_grad=True)
                right = left.detach().clone().requires_grad_()
                eta = torch.tensor([[[[-2.**127,0.,0.,0.,0.]]]], device=device,
                                   requires_grad=True)
                logit = edge.from_projections(left,right,eta)
                self.assertEqual(logit.item(), 2.**127)
                logit.sum().backward()
                self.assertEqual(left.grad.item(), 1.)
                self.assertEqual(right.grad.item(), 1.)
                self.assertEqual(eta.grad[...,0].item(), 1.)

    def test_dynamic_affine_wide_exponent_exact_rounding_and_mask(self):
        # Independent scalar integer oracle: all stored FP32 summands are
        # integer multiples of 2**-149. Round the signed exact sum directly
        # to FP32 bits (including ties-to-even and overflow). Do not round
        # through binary64, which can lose the low term at a midpoint.

        rows = []
        # All associations, signed minimum subnormal, a nonzero fourth
        # term, exact cancellation, and intermediate overflow.
        for row in ((2.**120, 2.**-20, -2.**120, 0.),
                    (2.**127, 2.**-149, -2.**127, 0.),
                    (-2.**127, -2.**-149, 2.**127, 0.),
                    (2.**120, 2.**-25, -2.**120, 2.**-26),
                    (2.**127, 2.**127, -2.**127, 2.**-100),
                    (2.**127, -2.**127, 2.**-149, -2.**-149),
                    (2.**127, 2.**103, 2.**-149, 0.),
                    (2.**127, 2.**103, -2.**-149, 0.)):
            rows.extend(itertools.permutations(row))
        rng = random.Random(179)
        for _ in range(512):
            large = math.ldexp(rng.randint(2**23, 2**24-1)/2**23,
                               rng.randint(80, 127))
            small = math.ldexp(float(rng.randint(-63, 63)),
                               rng.randint(-149, -50))
            row = [large, -large, small, rng.choice((-small, 0., small))]
            rng.shuffle(row)
            rows.append(row)
        terms = torch.tensor(rows, dtype=torch.float32)
        expected = torch.tensor([_affine_sum_reference_bits(row) for row in terms.tolist()],
                                dtype=torch.int32)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                data = terms.to(device)
                exact = _exact_four_term_sum(data)
                torch.testing.assert_close(exact.cpu().view(torch.int32),
                                           expected, rtol=0, atol=0)
                # Every selected finite lane uses the exact bounded
                # sum, including the upper FP32 range guard (EC-184).
                ordinary = sum(data.unbind(-1)[1:], data[:,0])
                largest = data.abs().amax(-1)
                selected = ((ordinary.abs() <= largest * 2.**-8)
                            | ~torch.isfinite(ordinary)
                            | (ordinary.abs() >=
                               torch.finfo(torch.float32).max - 2.**105))
                ref = expected.to(device).view(torch.float32)
                expected_production = torch.where(selected, ref, ordinary)
                with patch("rgformer.convolution._EDGE_AFFINE_REPAIR_ITEMS", 29):
                    got = _sum_edge_affine(*data.unbind(-1))
                # Exact zero sign is not part of the original repair contract.
                torch.testing.assert_close(got, expected_production, rtol=0, atol=0)
                # The original constant-Jacobian graph survives exact repair,
                # including shared-group and geometry broadcast reductions.
                a = torch.full((1,2,3,1,1), 2.**120, device=device,
                               requires_grad=True)
                b = torch.ones((1,1,1,4,1), device=device, requires_grad=True)
                c = torch.full((1,1,3,4,1), -2.**120, device=device,
                               requires_grad=True)
                d = torch.zeros(1, device=device, requires_grad=True)
                valid = torch.ones((1,1,3,4), dtype=torch.bool, device=device)
                valid[..., -1] = False
                output = _sum_edge_affine(a,b,c,d,valid=valid)
                want = valid[...,None].expand_as(output).float()
                torch.testing.assert_close(output, want, rtol=0, atol=0)
                upstream = torch.randn_like(output, requires_grad=True)
                # Exactly as in DynamicEdgeMLP, mask before nonlinear use.
                y = output.masked_fill(~valid[...,None], 0)
                native = (a+b+c+d).masked_fill(~valid[...,None], 0)
                g = torch.autograd.grad(y, (a,b,c,d), upstream, create_graph=True)
                ref_g = torch.autograd.grad(native, (a,b,c,d), upstream,
                                            create_graph=True)
                for actual, reference in zip(g, ref_g):
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                second = torch.autograd.grad(sum(v.sum() for v in g), upstream)[0]
                torch.testing.assert_close(second, want*4, rtol=0, atol=0)


    def test_dynamic_affine_narrow_midpoint_sticky_rounding(self):
        # For A=1 and B=-1+2**-24, the third term is the midpoint
        # between two adjacent FP32 residuals. The fourth decides the
        # direction, despite fitting the old <=100 exponent-span limit.
        rows = []
        for exponent in (-70, -30, 0, 20, 60, 100):
            for offset in (1, 2, 3, 7):
                a = math.ldexp(1., exponent)
                b = -a + math.ldexp(float(offset), exponent-24)
                half_ulp = math.ldexp(1., exponent-48+offset.bit_length()-1)
                for tail in (0., math.ldexp(1., exponent-80),
                             -math.ldexp(1., exponent-80)):
                    for sign in (1., -1.):
                        rows.extend(itertools.permutations(
                            (sign*a, sign*b, sign*half_ulp, sign*tail)))
        terms = torch.tensor(rows, dtype=torch.float32)
        expected_bits = torch.tensor(
            [_affine_sum_reference_bits(row) for row in terms.tolist()],
            dtype=torch.int32)
        # Use actual production selection, small candidate blocks, and
        # a real invalid-edge mask. In the selected valid lanes compare
        # the stored bits, not a relative tolerance that hides the bug.
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                data = terms.to(device)
                a, b, c, d = data.unbind(-1)
                ordinary = a+b+c+d
                largest = data.abs().amax(-1)
                selected = ((largest > 0) & torch.isfinite(largest)
                            & ((ordinary.abs() <= largest * 2.**-8)
                               | ~torch.isfinite(ordinary)))
                self.assertTrue(selected.all().item())
                valid = (torch.arange(a.numel(), device=device) % 7 != 0)
                with patch("rgformer.convolution._EDGE_AFFINE_REPAIR_ITEMS", 71):
                    result = _sum_edge_affine(a[:, None], b[:, None],
                                              c[:, None], d[:, None],
                                              valid=valid).flatten()
                expected = torch.where(valid, expected_bits.to(device),
                                       ordinary.view(torch.int32))
                # Nonzero selected residuals: all bit differences matter.
                torch.testing.assert_close(result.view(torch.int32), expected,
                                           rtol=0, atol=0)
                # The actual learned first affine, not just a scalar helper:
                # feature projections, geometry Linear, bias, checkpoint,
                # and original parameter VJP. BF16's adjacent value below
                # 1 is 1-2**-8 rather than 1-2**-24.
                for bf16 in ([False, True] if device == "cpu"
                             or torch.cuda.is_bf16_supported() else [False]):
                    residual = 2.**(-8 if bf16 else -24)
                    half = residual*2.**-24
                    sticky = residual*2.**-52
                    edge = DynamicEdgeMLP(2, [], act="gelu", dropout=0.).to(device)
                    with torch.no_grad():
                        w = edge.mlp.first.weight
                        w.zero_()
                        w[0,0] = 1.
                        w[0,1] = w[0,3] = -1.+residual
                        w[0,4] = half
                        edge.mlp.first.bias.fill_(sticky)
                    v = torch.tensor([[[[1.,0.],[0.,1.]]]], device=device,
                                     requires_grad=True)
                    eta = torch.tensor([[[[1.,0.,0.,0.,0.]]]], device=device,
                                       requires_grad=True)
                    def run(v, eta):
                        left, right = edge.project_points(v)
                        return edge.from_projections(
                            left[..., :1, None, :], right[..., None, 1:2, :], eta)
                    from torch.utils.checkpoint import checkpoint
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                        logit = checkpoint(run, v, eta, use_reentrant=False)
                    want = _affine_sum_reference_bits(
                        (1., -1.+residual, half, sticky))
                    self.assertEqual(logit.float().view(torch.int32).item(), want)
                    logit.sum().backward()
                    self.assertEqual(edge.mlp.first.bias.grad.item(), 1.)
                    self.assertEqual(edge.mlp.first.weight.grad[0,4].item(), 1.)
                    self.assertEqual(eta.grad[...,0].item(), half)
                    self.assertTrue(torch.isfinite(v.grad).all().item())

    def test_dynamic_affine_upper_range_rounding_and_forward_ad(self):
        # Three additions can each lose a fraction of the final ULP.
        # In particular, (max-ULP)+half+half+half stays below max
        # natively (even significand), but the exact sum is the overflow
        # midpoint. Compare actual stored bits against the independent
        # Fraction/integer oracle, never binary64 double rounding.
        f = torch.finfo(torch.float32).max
        ulp = 2.**104
        rows = []
        for sign in (1., -1.):
            for row in ((f, ulp/4, ulp/4, ulp/4),
                        (f-ulp, ulp/2, ulp/2, ulp/2),
                        (f-ulp, ulp/2, ulp/2, ulp/4),
                        (f, ulp/2, -ulp/4, 0.),
                        (f, ulp/4, ulp/4, 0.),
                        (f, ulp/4, ulp/4, -2.**-149),
                        (f, ulp/4, ulp/4, 2.**-149),
                        (f-2*ulp, ulp/4, ulp/4, ulp/4),
                        (2.**127, 2.**127, -ulp, 0.),
                        (2.**127, 2.**127, 0., 0.)):
                rows.extend(itertools.permutations(tuple(sign*x for x in row)))
        terms = torch.tensor(rows, dtype=torch.float32)
        bits = torch.tensor([_affine_sum_reference_bits(row)
                             for row in terms.tolist()], dtype=torch.int32)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                # Include invalid lanes, actual nonfinite projections and
                # ordinary lanes in the same production call. CUDA FTZ
                # may affect arithmetic but not the integer oracle itself.
                data = terms.to(device)
                a, b, c, d = data.unbind(-1)
                ordinary = a+b+c+d
                expected = bits.to(device).view(torch.float32)
                self.assertTrue((torch.isfinite(ordinary) &
                                 torch.isinf(expected)).any().item())
                self.assertTrue((torch.isinf(ordinary) &
                                 torch.isfinite(expected)).any().item())
                mask = torch.arange(a.numel(), device=device) % 9 != 0
                with patch("rgformer.convolution._EDGE_AFFINE_REPAIR_ITEMS", 17):
                    got = _sum_edge_affine(a[:,None], b[:,None],
                                          c[:,None], d[:,None], mask).flatten()
                torch.testing.assert_close(got.view(torch.int32),
                    torch.where(mask, bits.to(device), ordinary.view(torch.int32)),
                    rtol=0, atol=0)
                with torch.inference_mode():
                    inferred = _sum_edge_affine(a,b,c,d)
                torch.testing.assert_close(inferred.view(torch.int32),
                                           bits.to(device), rtol=0, atol=0)
                mixed = torch.tensor([[1.,2.,3.,4.], [f,ulp/4,ulp/4,ulp/4],
                                      [float("inf"),-float("inf"),0.,1.],
                                      [float("inf"),1.,0.,0.],
                                      [float("nan"),1.,0.,0.]], device=device)
                value = _sum_edge_affine(*mixed.unbind(-1))
                native = sum(mixed.unbind(-1)[1:], mixed[:,0])
                self.assertTrue(torch.isposinf(value[1]).item())
                torch.testing.assert_close(value[[0,2,3,4]], native[[0,2,3,4]],
                                           rtol=0, atol=0, equal_nan=True)

                # Real shared-group and geometric broadcasting, with a
                # non-contiguous source, masked lanes and mixed selected/
                # ordinary rows. Derivatives are the native four additions,
                # not derivatives through the integer bits or selection.
                a = torch.tensor([f, 1., -f], device=device).reshape(
                    1,1,3,1,1).expand(1,2,3,1,1).clone().requires_grad_()
                b = torch.full((1,1,1,4,1), ulp/4, device=device,
                               requires_grad=True)
                c = torch.zeros((1,1,4,3,1), device=device).transpose(2,3)
                c[...,0,:] = ulp/4
                c[...,2,:] = -ulp/4
                c.requires_grad_()
                d = torch.full((1,), ulp/4, device=device, requires_grad=True)
                values = (a,b,c,d)
                valid = torch.ones((1,1,3,4), device=device, dtype=torch.bool)
                valid[..., -1] = False
                tangents = tuple(torch.arange(x.numel(), device=device,
                    dtype=x.dtype).reshape(x.shape) + 1. for x in values)
                with torch.autograd.forward_ad.dual_level():
                    dual = tuple(torch.autograd.forward_ad.make_dual(x, dx)
                                 for x,dx in zip(values,tangents))
                    actual, tangent = torch.autograd.forward_ad.unpack_dual(
                        _sum_edge_affine(*dual, valid=valid).masked_fill(
                            ~valid[...,None], 0.))
                    ref_primal = _sum_edge_affine(*values, valid=valid).masked_fill(
                        ~valid[...,None], 0.)
                    ref_tangent = sum(tangents[1:],tangents[0]).masked_fill(
                        ~valid[...,None], 0.)
                    torch.testing.assert_close(actual, ref_primal, rtol=0, atol=0)
                    torch.testing.assert_close(tangent, ref_tangent, rtol=0, atol=0)
                y = _sum_edge_affine(*values, valid=valid).masked_fill(~valid[...,None],0.)
                native_y = (a+b+c+d).masked_fill(~valid[...,None],0.)
                g = torch.ones_like(y, requires_grad=True)
                grads = torch.autograd.grad(y, values, g, create_graph=True)
                native_grads = torch.autograd.grad(native_y, values, g,
                                                    create_graph=True)
                for x, ref in zip(grads,native_grads):
                    torch.testing.assert_close(x, ref, rtol=0, atol=0)
                grad_g = torch.autograd.grad(sum(x.sum() for x in grads),g)[0]
                torch.testing.assert_close(grad_g, valid[...,None].expand_as(g)*4.,
                                           rtol=0, atol=0)


    def test_dynamic_affine_upper_range_real_projection_and_checkpoint(self):
        # Real point Linear, geometric Linear, bias and original parameter
        # gradients, with no artificial injection into the learned logits.
        # BF16 projections round independently, while the bias and sum
        # retain FP32 as prescribed by DESIGN §3.2.
        from torch.utils.checkpoint import checkpoint
        f = torch.finfo(torch.float32).max
        u = 2.**104
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False, True] if device == "cpu" or torch.cuda.is_bf16_supported() else [False]
            for bf16 in modes:
                cases = ([(float(torch.finfo(torch.bfloat16).max),2.**120,-u,u/4),
                          (float(torch.finfo(torch.bfloat16).max),2.**120,-u,u/2)]
                         if bf16 else [(f,u/4,u/4,u/4),(f,u/2,-u/4,0.)])
                for sign in (1.,-1.):
                    for case in cases:
                        with self.subTest(device=device,bf16=bf16,sign=sign,case=case):
                            terms = tuple(sign*x for x in case)
                            a,b,c,d = terms
                            edge = DynamicEdgeMLP(2, [], act="gelu", dropout=0.).to(device)
                            with torch.no_grad():
                                w = edge.mlp.first.weight
                                w.zero_()
                                w[0,0] = a
                                w[0,1] = w[0,3] = b
                                w[0,4] = c
                                edge.mlp.first.bias.fill_(d)
                            v = torch.tensor([[[[1.,0.],[0.,1.]]]], device=device,
                                             requires_grad=True)
                            eta = torch.tensor([[[[1.,0.,0.,0.,0.]]]], device=device,
                                               requires_grad=True)
                            def compute(v, eta):
                                left,right = edge.project_points(v)
                                return edge.from_projections(left[...,:1,None,:],
                                    right[...,None,1:2,:], eta)
                            def native(v,eta):
                                left,right = edge.project_points(v)
                                w3 = edge.mlp.first.weight[:,4:]
                                geometry = F.linear(eta,w3)
                                return (left[...,:1,None,:].float()
                                    + right[...,None,1:2,:].float()
                                    + geometry[:,None].float()
                                    + edge.mlp.first.bias.float()).squeeze(-1)
                            with torch.autocast(device,dtype=torch.bfloat16,enabled=bf16):
                                actual = checkpoint(compute,v,eta,use_reentrant=False)
                                baseline = native(v,eta)
                            want = _affine_sum_reference_bits(terms)
                            self.assertEqual(actual.view(torch.int32).item(),want)
                            args = (v,eta,edge.mlp.first.weight,edge.mlp.first.bias)
                            upstream = torch.full_like(actual,.25)
                            ref_grad = torch.autograd.grad(baseline,args,upstream)
                            got_grad = torch.autograd.grad(actual,args,upstream)
                            for got,ref in zip(got_grad,ref_grad):
                                self.assertTrue(torch.isfinite(got).all().item())
                                torch.testing.assert_close(got,ref,rtol=0,atol=0)
                            if not bf16:
                                with torch.autograd.forward_ad.dual_level():
                                    dv = torch.autograd.forward_ad.make_dual(
                                        v,torch.full_like(v,.125))
                                    de = torch.autograd.forward_ad.make_dual(
                                        eta,torch.full_like(eta,.25))
                                    value,tangent = torch.autograd.forward_ad.unpack_dual(
                                        compute(dv,de))
                                    _,native_tangent = torch.autograd.forward_ad.unpack_dual(
                                        native(dv,de))
                                    self.assertEqual(value.view(torch.int32).item(),want)
                                    torch.testing.assert_close(tangent,native_tangent,
                                                               rtol=0,atol=0)


    def test_dynamic_affine_residual_reaches_real_gc_and_cgc(self):
        # Distinct feature projections create the cancellation on a real
        # edge of two coincident valid points. The first query's logits
        # are [0,1], not [0,0], even under BF16 feature projection.
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False,
                        radius_factor=3.)
        for exponent in (24, 120):
            for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
                modes = [False, True] if device == "cpu" or torch.cuda.is_bf16_supported() else [False]
                for continuous in (False, True):
                    for bf16 in modes:
                        for chunk in (1, 2):
                            with self.subTest(device=device, continuous=continuous,
                                              bf16=bf16, chunk=chunk, exponent=exponent):
                                mod = (ContinuousGeometryConvolution(2,1,[1.],cfg,[])
                                       if continuous else GeometryConvolution(2,1,[2],cfg))
                                mod = mod.to(device).eval()
                                with torch.no_grad():
                                    for p in mod.parameters():
                                        p.zero_()
                                    mod.source.weight.copy_(torch.eye(2,device=device))
                                    sc = mod.scales[0]
                                    sc.weight.mlp.first.weight[0,0] = 2.**exponent
                                    sc.weight.mlp.first.weight[0,3] = 1.
                                    sc.weight.mlp.first.bias.fill_(-2.**exponent)
                                    sc.kernel.last.bias[1] = 20.
                                    mod.out.weight[0,3] = 1.
                                x = torch.tensor([[[1.,0.],[1.,1.]]], device=device,
                                                 requires_grad=True)
                                xyz = torch.zeros(1,2,3,device=device)
                                mask = torch.ones(1,2,dtype=torch.bool,device=device)
                                geo = (ContinuousGeometry(xyz) if continuous else
                                       Neighborhood.same_set(xyz,mask,max_neighbors=2,
                                                             query_chunk=1))
                                # The second neighbor has message 1; self message 0.
                                # Compare actual final value and the learned edge
                                # weight's VJP against independent scalar formulas.
                                w = torch.sigmoid(torch.tensor(1.,dtype=torch.float64))
                                if continuous:
                                    expected = w
                                    derivative = w*(1-w)
                                else:
                                    denom = .5+w+EPS
                                    expected = w/denom
                                    derivative = w*(1-w)*(.5+EPS)/denom.square()
                                from torch.utils.checkpoint import checkpoint
                                with torch.autocast(device,dtype=torch.bfloat16,enabled=bf16):
                                    if chunk == 1:
                                        y = checkpoint(lambda z: mod(z,geo,message_chunk=chunk),
                                                       x,use_reentrant=False)
                                    else:
                                        y = mod(x,geo,message_chunk=chunk)
                                y[0,0,0].backward()
                                tol = .012 if bf16 else 3e-6
                                self.assertAlmostEqual(y[0,0,0].item(), expected.item(),
                                                       delta=tol)
                                grad = sc.weight.mlp.first.weight.grad[0,3].item()
                                self.assertAlmostEqual(grad, derivative.item(), delta=tol)
                                self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_gc_cancelling_neighbor_vjp_reaches_learned_weight(self):
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            module = GeometryConvolution(2, 1, [6], cfg).to(device).eval()
            with torch.no_grad():
                for parameter in module.parameters():
                    parameter.zero_()
                module.source.weight.copy_(torch.eye(2, device=device))
                module.scales[0].kernel.last.bias[0] = 20.
                module.out.weight[0, 2] = 1.
            xyz = torch.zeros(2, 6, 3, device=device)
            mask = torch.tensor([[True]*5+[False],[False]*6], device=device)
            xyz[~mask] = float("nan")
            ids = torch.zeros(2, 2, dtype=torch.long, device=device)
            anchor_mask = torch.tensor([[True,False],[False,False]], device=device)
            anchors = torch.zeros(2, 2, 3, device=device)
            anchors[~anchor_mask] = float("nan")
            geom = geometry((xyz, mask, anchors, anchor_mask, ids), 6, 1)
            # Assign the three nonzero messages in actual KNN order;
            # another real noncenter point has zero message and an
            # independent weight-indicator feature. All w=.5.
            neighbors = [int(i) for i in geom.indices[0,0].tolist() if i not in (0,5)]
            self.assertEqual(len(set(neighbors)), 4)
            target, a, b, c = neighbors
            x0 = torch.zeros(2, 2, 6, 2, device=device)
            x0[:, :, target, 1] = 1.
            x0[:, :, a, 0] = 1.
            x0[:, :, b, 0] = 2.**-25
            x0[:, :, c, 0] = -1.
            x0 = x0.masked_fill(~mask[:,None,:,None], float("nan"))
            d = 2.5 + EPS
            for sign in (1.,-1.):
                for bf16 in (False,True):
                    for chunk, checked in ((1,False),(2,True)):
                        with self.subTest(device=device, sign=sign, bf16=bf16,
                                          checkpoint=checked):
                            module.zero_grad(set_to_none=True)
                            x = x0.clone().requires_grad_()
                            def forward(features):
                                return module(features, geom, message_chunk=chunk)
                            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                y = (checkpoint(forward, x, use_reentrant=False)
                                     if checked else forward(x))
                            grad = torch.zeros_like(y)
                            grad[0,:,0,0] = sign
                            y.backward(grad)
                            # Two groups, one target edge per group, sigmoid
                            # derivative .25 and target weight feature=1.
                            expected = -sign * 2. * .25 * .5 * 2.**-25 / d**2
                            actual = module.scales[0].weight.mlp.first.weight.grad[0,3]
                            self.assertNotEqual(actual.item(), 0.)
                            torch.testing.assert_close(actual, actual.new_tensor(expected),
                                                       rtol=.008 if bf16 else 3e-6, atol=0.)
                            self.assertTrue(torch.isfinite(x.grad).all())
                            self.assertEqual(x.grad.masked_select(
                                ~mask[:,None,:,None].expand_as(x)).count_nonzero().item(), 0)
                            self.assertEqual(y[1].count_nonzero().item(), 0)
                            self.assertEqual(y[0,:,1].count_nonzero().item(), 0)
                            expected_feature = sign*.5/d
                            noncenter = x.grad[0,:,neighbors,0]
                            torch.testing.assert_close(
                                noncenter, torch.full_like(noncenter, expected_feature),
                                rtol=.008 if bf16 else 3e-6, atol=0.)

    def test_gc_weak_outlier_retains_strong_edge_gradient(self):
        # Message channel 0 and learned weight channel 1 are independent.
        # All keys are real and coincident. 64 edges carry message=1 and
        # w=.5; one edge carries message=0 and w=sigmoid(-24). The actual
        # neighbor's channel-1 gradient isolates the normalization VJP.
        from torch.utils.checkpoint import checkpoint
        k = 64
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False)
        module = GeometryConvolution(2, 1, [k+2], cfg).eval()
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.zero_()
            module.source.weight.copy_(torch.eye(2))
            module.scales[0].kernel.last.bias[0] = 20.
            module.scales[0].position.last.bias[0] = 1.
            module.scales[0].weight.mlp.first.weight[0, 3] = 24.
            module.out.weight[0, 2] = 1.
        xyz = torch.zeros(2, k+2, 3)
        mask = torch.zeros(2, k+2, dtype=torch.bool)
        mask[0, :k+1] = True
        xyz[~mask] = float("nan")
        ids = torch.zeros(2, 2, dtype=torch.long)
        anchor_mask = torch.tensor([[True, False], [False, False]])
        anchors = torch.zeros(2, 2, 3)
        anchors[~anchor_mask] = float("nan")
        geom = geometry((xyz, mask, anchors, anchor_mask, ids), k+2, 1)
        weak = torch.sigmoid(torch.tensor(-24., dtype=torch.float64)).item()
        d = k*.5 + weak + EPS
        strong_grad = 24*.25*(weak+EPS)/d**2
        weak_grad = -24*weak*(1-weak)*k*.5/d**2
        for bf16 in (False, True):
            for chunk, checked in ((1, False), (2, True)):
                with self.subTest(bf16=bf16, chunk=chunk, checkpoint=checked):
                    module.zero_grad(set_to_none=True)
                    x = torch.ones(2, 2, k+2, 2)
                    x[:, :, k] = 0.
                    x = x.masked_fill(~mask[:, None, :, None], float("nan")).requires_grad_()
                    def forward(f):
                        return module(f, geom, message_chunk=chunk)
                    with torch.no_grad(), torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=bf16):
                        native = forward(x)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        y = checkpoint(forward, x, use_reentrant=False) if checked else forward(x)
                    torch.testing.assert_close(y, native, atol=0., rtol=0.)
                    self.assertTrue(torch.isfinite(y).all())
                    self.assertEqual(y[1].count_nonzero().item(), 0)
                    self.assertEqual(y[0, :, 1].count_nonzero().item(), 0)
                    y.float().sum().backward()
                    self.assertTrue(torch.isfinite(x.grad).all())
                    # The center also participates in the left projection;
                    # only noncenter sources have the isolated right VJP.
                    strong = x.grad[0, :, 1:k, 1]
                    low = x.grad[0, :, k, 1]
                    self.assertTrue((strong > 0).all())
                    torch.testing.assert_close(strong, torch.full_like(strong, strong_grad),
                                               rtol=.012 if bf16 else 4e-6, atol=0.)
                    torch.testing.assert_close(low, torch.full_like(low, weak_grad),
                                               rtol=.012 if bf16 else 4e-6, atol=0.)
                    self.assertEqual(x.grad.masked_select(
                        ~mask[:, None, :, None].expand_as(x)).count_nonzero().item(), 0)
                    self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                        for p in module.parameters()))

    def test_gc_tiny_weighted_products_retain_accumulated_feature_gradient(self):
        # Real coincident keys with independent feature identities.
        # Each weak message contributes less than half a FP32 subnormal
        # in numerator units, but the accumulated strong-edge VJP is
        # nonzero. Isolate the dynamic-weight feature from message values.
        from torch.utils.checkpoint import checkpoint
        k = 128
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False)
        module = GeometryConvolution(2, 1, [k+3], cfg).eval()
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.zero_()
            module.source.weight.copy_(torch.eye(2))
            module.scales[0].kernel.last.bias[0] = 20.
            module.scales[0].weight.mlp.first.weight[0, 3] = 65.
            module.scales[0].weight.mlp.first.bias[0] = -79.
            module.out.weight[0, 2] = 1.
        xyz = torch.zeros(2, k+3, 3)
        mask = torch.zeros(2, k+3, dtype=torch.bool)
        mask[0, :k+2] = True
        xyz[~mask] = float("nan")
        ids = torch.zeros(2, 2, dtype=torch.long)
        anchor_mask = torch.tensor([[True, False], [False, False]])
        anchors = torch.zeros(2, 2, 3)
        anchors[~anchor_mask] = float("nan")
        geom = geometry((xyz, mask, anchors, anchor_mask, ids), k+3, 1)
        weak = torch.sigmoid(torch.tensor(-79.)).item()
        strong = torch.sigmoid(torch.tensor(-14.)).item()
        wd = torch.tensor([weak]*(k+1) + [strong], dtype=torch.float64)
        d = EPS + wd.sum()
        smallest = torch.finfo(torch.float32).tiny * 2.**-23
        for bf16 in (False, True):
            for chunk, checked in ((1, False), (2, True)):
                with self.subTest(bf16=bf16, chunk=chunk, checkpoint=checked):
                    module.zero_grad(set_to_none=True)
                    x = torch.zeros(2, 2, k+3, 2)
                    x[0, :, 1:k+1, 0] = 2.4e-17
                    x[0, :, k+1, 1] = 1.
                    x = x.masked_fill(~mask[:, None, :, None], float("nan")).requires_grad_()
                    stored = x.detach()[0, 0, :k+2, 0]
                    if bf16:
                        stored = stored.bfloat16().float()
                    messages = stored.double()
                    self.assertLess((wd*messages/d).abs().max().item(), .5*smallest)
                    expected = (((messages[:, None]-messages[None, :])*wd).sum(-1)
                                + EPS*messages) / d.square()
                    expected = (expected*65*wd*(1-wd)).float()

                    def forward(features):
                        return module(features, geom, message_chunk=chunk)
                    with torch.no_grad(), torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=bf16):
                        native = forward(x)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        y = checkpoint(forward, x, use_reentrant=False) if checked else forward(x)
                    torch.testing.assert_close(y, native, atol=0., rtol=0.)
                    # EC-57: the original forward lost every product;
                    # the aggregate is representable before BF16 output.
                    expected_y = (wd*messages/d).sum().float()
                    if bf16:
                        expected_y = expected_y.bfloat16().float()
                    else:
                        self.assertGreater(expected_y.item(), 0.)
                    torch.testing.assert_close(
                        y[0, :, 0, 0].float(), expected_y.expand(2),
                        atol=smallest, rtol=0.)
                    self.assertEqual(y[0, :, 1:].count_nonzero().item(), 0)
                    self.assertEqual(y[1].count_nonzero().item(), 0)
                    y.float().sum().backward()
                    self.assertTrue(torch.isfinite(x.grad).all())
                    actual = x.grad[0, :, k+1, 1]
                    target = expected[-1].expand_as(actual)
                    if bf16:
                        # The real affine backward casts its logit gradient
                        # to BF16: this subnormal result cannot survive that
                        # separate quantization boundary.
                        self.assertEqual(target.bfloat16().count_nonzero().item(), 0)
                        self.assertEqual(actual.count_nonzero().item(), 0)
                    else:
                        self.assertTrue((actual < 0).all())
                        # Account for the intermediate FP32 subnormal
                        # sigmoid VJP and subsequent coefficient 65.
                        torch.testing.assert_close(actual, target,
                                                   rtol=.05, atol=0.)
                    self.assertEqual(x.grad.masked_select(
                        ~mask[:, None, :, None].expand_as(x)).count_nonzero().item(), 0)
                    self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                        for p in module.parameters()))


    def test_gc_small_denominator_retains_near_root_feature_gradient(self):
        # Production GC, all real coincident keys with distinct feature
        # identities. Keep the message and learned-weight channels
        # independent to inspect the actual dynamic affine derivative.
        from torch.utils.checkpoint import checkpoint
        k = 64
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False)
        module = GeometryConvolution(2, 1, [k+3], cfg).eval()
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.zero_()
            module.source.weight.copy_(torch.eye(2))
            module.scales[0].kernel.last.bias[0] = 20.
            module.scales[0].position.last.bias[0] = 1.
            module.scales[0].weight.mlp.first.weight[0, 3] = 24.
            module.scales[0].weight.mlp.first.bias[0] = -4.5
            module.out.weight[0, 2] = 1.
        xyz = torch.zeros(2, k+3, 3)
        mask = torch.zeros(2, k+3, dtype=torch.bool)
        mask[0, :k+2] = True
        xyz[~mask] = float("nan")
        ids = torch.zeros(2, 2, dtype=torch.long)
        anchor_mask = torch.tensor([[True, False], [False, False]])
        anchors = torch.zeros(2, 2, 3)
        anchors[~anchor_mask] = float("nan")
        geom = geometry((xyz, mask, anchors, anchor_mask, ids), k+3, 1)
        strong = torch.sigmoid(torch.tensor(-4.5)).item()
        weak = torch.sigmoid(torch.tensor(-28.5)).item()
        wd = torch.tensor([strong]*(k+1) + [weak], dtype=torch.float64)
        d = EPS + wd.sum()
        self.assertLess(d.item(), 1.)
        near = k*strong/(k*strong+weak+EPS)
        for bf16 in (False, True):
            for chunk, checked in ((1, False), (2, True)):
                with self.subTest(bf16=bf16, chunk=chunk, checkpoint=checked):
                    module.zero_grad(set_to_none=True)
                    x = torch.ones(2, 2, k+3, 2)
                    x[:, :, k, 0] = near
                    x[:, :, k+1] = 0.
                    x = x.masked_fill(~mask[:, None, :, None], float("nan")).requires_grad_()
                    # Use the actual storage dtype of the source
                    # projection in the independent message reference.
                    stored = x.detach()[0, 0, :k+2, 0]
                    if bf16:
                        stored = stored.bfloat16().float()
                    messages = stored.double()
                    expected = (((messages[:, None]-messages[None, :])*wd).sum(-1)
                                + EPS*messages) / d.square()
                    expected = (expected*24*wd*(1-wd)).float()
                    def forward(f):
                        return module(f, geom, message_chunk=chunk)
                    with torch.no_grad(), torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=bf16):
                        native = forward(x)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        y = checkpoint(forward, x, use_reentrant=False) if checked else forward(x)
                    torch.testing.assert_close(y, native, atol=0., rtol=0.)
                    self.assertTrue(torch.isfinite(y).all())
                    self.assertEqual(y[1].count_nonzero().item(), 0)
                    self.assertEqual(y[0, :, 1].count_nonzero().item(), 0)
                    y.float().sum().backward()
                    self.assertTrue(torch.isfinite(x.grad).all())
                    actual = x.grad[0, :, 1:k+2, 1]
                    target = expected[1:].expand_as(actual)
                    self.assertTrue((actual.sign() == target.sign()).all())
                    torch.testing.assert_close(actual, target,
                                               rtol=.015 if bf16 else 1e-3, atol=0.)
                    if not bf16:
                        self.assertLess(target[0, k-1].item(), 0.)
                    self.assertEqual(x.grad.masked_select(
                        ~mask[:, None, :, None].expand_as(x)).count_nonzero().item(), 0)
                    self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                        for p in module.parameters()))


    def test_gc_wide_residual_retains_finite_feature_gradients(self):
        # Actual GC with distinct message and dynamic-weight channels.
        # A large but finite scalar upstream makes the raw quotient
        # residual of the positive noncenter key exceed FP32 range.
        # Its final weight/logit/feature gradient is finite.
        from torch.utils.checkpoint import checkpoint
        k = 8
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False)
        module = GeometryConvolution(2, 1, [k+1], cfg).eval()
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.zero_()
            module.source.weight.copy_(torch.eye(2))
            module.scales[0].kernel.last.bias[0] = 20.
            module.scales[0].weight.mlp.first.weight[0, 3] = 1.
            module.out.weight[0, 2] = 1.
        # RMS = 1 in real arithmetic: avoid a huge log(EPS) feature
        # and unrelated parameter-gradient overflow in this test.
        xyz = torch.zeros(2, k+1, 3)
        xyz[0, 1:k, 0] = math.sqrt(k/(k-1))
        mask = torch.zeros(2, k+1, dtype=torch.bool)
        mask[0, :k] = True
        xyz[~mask] = float("nan")
        anchors = torch.zeros(2, 2, 3)
        anchor_mask = torch.tensor([[True, False], [False, False]])
        anchors[~anchor_mask] = float("nan")
        ids = torch.zeros(2, 2, dtype=torch.long)
        geom = geometry((xyz, mask, anchors, anchor_mask, ids), k+1, 1)
        radial = math.exp(-.5*k/(k-1))
        d = EPS + .5 + (k-1)*.5*radial
        messages = torch.tensor([0., 1.] + [-1.]*(k-2), dtype=torch.float64)
        weights = torch.tensor([.5] + [.5*radial]*(k-1), dtype=torch.float64)
        largest = torch.finfo(torch.float32).max
        for bf16 in (False, True):
            for chunk, checked in ((1, False), (2, True)):
                with self.subTest(bf16=bf16, chunk=chunk, checkpoint=checked):
                    module.zero_grad(set_to_none=True)
                    x = torch.zeros(2, 2, k+1, 2)
                    x[0, :, 1, 0] = 1.
                    x[0, :, 2:k, 0] = -1.
                    x = x.masked_fill(~mask[:, None, :, None], float("nan")).requires_grad_()
                    def forward(f):
                        return module(f, geom, message_chunk=chunk)
                    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        native = forward(x)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        y = checkpoint(forward, x, use_reentrant=False) if checked else forward(x)
                    torch.testing.assert_close(y, native, atol=0., rtol=0.)
                    self.assertTrue(torch.isfinite(y).all())
                    self.assertEqual(y[1].count_nonzero().item(), 0)
                    self.assertEqual(y[0, :, 1].count_nonzero().item(), 0)
                    # Only one group contributes to avoid unrelated true
                    # overflow in shared parameter-gradient accumulation.
                    g = torch.zeros_like(y)
                    g[0, 0, 0, 0] = .75*largest
                    y.backward(g)
                    upstream = g[0, 0, 0, 0].item()
                    mean = (weights*messages).sum()/d
                    self.assertGreater(upstream*(1.-mean.item()), largest)
                    ref = upstream*(messages[1:]-mean)*(.25*radial/d)
                    expected = torch.cat((-ref.sum().reshape(1), ref)).float()
                    self.assertTrue(torch.isfinite(x.grad).all())
                    torch.testing.assert_close(x.grad[0, 0, :k, 1], expected,
                                               rtol=.015 if bf16 else 5e-6, atol=0.)
                    self.assertEqual(x.grad[0, 1].count_nonzero().item(), 0)
                    self.assertEqual(x.grad.masked_select(
                        ~mask[:, None, :, None].expand_as(x)).count_nonzero().item(), 0)
                    self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                        for p in module.parameters()))

    def test_gc_equal_messages_retain_epsilon_weight_gradient(self):
        # A constant message is not invariant to GC's total edge mass.
        # At default-scale K the native quotient VJP can lose this entire
        # gradient even for message=1 and learned logits=0.
        from torch.utils.checkpoint import checkpoint
        k = 64
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False)
        module = GeometryConvolution(1, 1, [k+1], cfg).eval()
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.zero_()
            module.source.weight.fill_(1.)
            module.scales[0].position.last.bias.fill_(1.)
            module.out.weight[0, 1] = 1.
        xyz = torch.zeros(2, k+1, 3)
        mask = torch.zeros(2, k+1, dtype=torch.bool)
        mask[0, :k] = True
        xyz[~mask] = float("nan")
        ids = torch.zeros(2, 2, dtype=torch.long)
        anchor_mask = torch.tensor([[True, False], [False, False]])
        anchors = torch.zeros(2, 2, 3)
        anchors[~anchor_mask] = float("nan")
        geom = geometry((xyz, mask, anchors, anchor_mask, ids), k+1, 1)
        scale = module.scales[0]
        for bf16 in (False, True):
            for chunk, checked in ((1, False), (2, True)):
                with self.subTest(bf16=bf16, chunk=chunk, checkpoint=checked):
                    module.zero_grad(set_to_none=True)
                    x = torch.arange(2*2*(k+1), dtype=torch.float32).reshape(2, 2, k+1, 1)
                    x = x.masked_fill(~mask[:, None, :, None], float("nan")).requires_grad_()
                    def forward(f):
                        return module(f, geom, message_chunk=chunk)
                    with torch.no_grad(), torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=bf16):
                        native = forward(x)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        y = checkpoint(forward, x, use_reentrant=False) if checked else forward(x)
                    torch.testing.assert_close(y, native, atol=0., rtol=0.)
                    self.assertTrue(torch.isfinite(y).all())
                    self.assertEqual(y[1].count_nonzero().item(), 0)
                    self.assertEqual(y[0, :, 1].count_nonzero().item(), 0)
                    # Only one real query in each of two shared groups.
                    y.float().sum().backward()
                    expected = 2*k*.25*EPS/(EPS + k*.5)**2
                    grad = scale.weight.mlp.last.bias.grad
                    self.assertGreater(grad.item(), 0.)
                    torch.testing.assert_close(grad, torch.tensor([expected]),
                                               rtol=0.012 if bf16 else 3e-6, atol=0.)
                    self.assertEqual(x.grad.count_nonzero().item(), 0)
                    torch.testing.assert_close(
                        scale.position.last.bias.grad,
                        torch.tensor([2*k*.5/(EPS + k*.5)]),
                        rtol=.01 if bf16 else 3e-6, atol=0.)

    def test_gc_saturated_learned_edge_weights(self):
        # Two distinct real neighbors contribute different messages.
        # Positive learned edge logits near 20 have native rounded weight 1.
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        radius_factor=2., use_eigenvalues=False,
                        include_unweighted_mean=False)
        module = GeometryConvolution(1,1,[2],cfg).eval()
        with torch.no_grad():
            for p in module.parameters():
                p.zero_()
            module.source.weight.fill_(1.)
            scale = module.scales[0]
            scale.position.last.weight[0,0] = 1.
            scale.weight.mlp.last.bias.fill_(20.)
            scale.weight.mlp.last.weight[0,2] = 1.
            module.out.weight[0,1] = 1.
        xyz = torch.tensor([[[0.,0.,0.],[1.,0.,0.],[9.,0.,0.]]])
        mask = torch.tensor([[True,True,False]])
        ids = torch.tensor([[0,1,0]])
        args = (xyz,mask,xyz,mask,ids)
        x = torch.tensor([[[.2],[.7],[99.]]],requires_grad=True)
        ref = deepcopy(module).double()
        xr = x.detach().double().requires_grad_()
        ar = (xyz.double(),mask,xyz.double(),mask,ids)
        y = module(x,geometry(args,2,1),message_chunk=1)
        yr = direct_gc(ref,xr,ar)
        torch.testing.assert_close(y,yr.float(),rtol=2e-6,atol=2e-7)
        upstream = torch.tensor([[[1.],[-.4],[0.]]])
        (y*upstream).sum().backward()
        (yr*upstream.double()).sum().backward()
        p,q = module.scales[0].weight.mlp.last,ref.scales[0].weight.mlp.last
        torch.testing.assert_close(p.weight.grad,q.weight.grad.float(),rtol=2e-5,atol=3e-15)
        torch.testing.assert_close(p.bias.grad,q.bias.grad.float(),rtol=2e-5,atol=3e-15)
        self.assertGreater(p.weight.grad.abs().max().item(),0.)
        self.assertEqual(x.grad[0,2].item(),0.)

    def test_saturated_geometry_kernel_gc_and_cgc_gradients(self):
        # Exercise the shared production message path from both full
        # convolution operators, against independent direct FP64 formulas.
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        radius_factor=2., use_eigenvalues=False,
                        include_unweighted_mean=False)
        xyz = torch.tensor([[[0., 0., 0.], [1., 0., 0.]]])
        mask = torch.ones(1, 2, dtype=torch.bool)
        centers = torch.arange(2)[None]
        args = (xyz, mask, xyz, mask, centers)
        for kind in ("gc", "cgc"):
            for bias in (10., -10.):
                with self.subTest(kind=kind, bias=bias):
                    if kind == "gc":
                        model = GeometryConvolution(1, 1, [2], cfg)
                    else:
                        model = ContinuousGeometryConvolution(1, 1, [1.], cfg, [])
                    model.eval()
                    with torch.no_grad():
                        for p in model.parameters():
                            p.zero_()
                        model.source.weight.fill_(1.)
                        model.out.weight[0, 1] = 1.
                        model.scales[0].kernel.first.weight[0, 0] = .25
                        model.scales[0].kernel.first.bias.fill_(bias)
                    ref = deepcopy(model).double()
                    x = torch.tensor([[[1.], [3.]]], requires_grad=True)
                    xd = x.detach().double().requires_grad_()
                    if kind == "gc":
                        actual = model(x, geometry(args, 2, 1), message_chunk=1)
                        argsd = (xyz.double(), mask, xyz.double(), mask, centers)
                        expected = direct_gc(ref, xd, argsd)
                    else:
                        u = xyz.clone().requires_grad_()
                        ud = u.detach().double().requires_grad_()
                        actual = model(x, ContinuousGeometry(u), message_chunk=1)
                        expected = direct_cgc(ref, xd, ud)
                    torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=1e-7)
                    # Select an actual anchor; a symmetric sum would cancel
                    # the two opposite edge contributions to the bias.
                    actual[0, 0, 0].backward()
                    expected[0, 0, 0].backward()
                    for name, param in model.named_parameters():
                        other = dict(ref.named_parameters())[name]
                        if param.grad is None or other.grad is None:
                            self.assertIs(param.grad, other.grad, name)
                            continue
                        self.assertTrue(torch.isfinite(param.grad).all(), name)
                        if name.startswith("scales.0.kernel."):
                            self.assertGreater(param.grad.abs().sum().item(), 0., name)
                            torch.testing.assert_close(param.grad, other.grad.float(),
                                                       rtol=5e-5, atol=1e-14, msg=name)
                        else:
                            torch.testing.assert_close(param.grad, other.grad.float(),
                                                       rtol=3e-5, atol=2e-6, msg=name)
                    torch.testing.assert_close(x.grad, xd.grad.float(), rtol=3e-5, atol=2e-6)
                    if kind == "cgc":
                        torch.testing.assert_close(u.grad, ud.grad.float(),
                                                   rtol=3e-5, atol=2e-6)

    def compare_grad(self, actual, expected, actual_inputs, expected_inputs):
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
        w=torch.linspace(-.5,1,actual.numel(),device=actual.device).reshape_as(actual)
        ga=torch.autograd.grad((actual*w).sum(),actual_inputs)
        gb=torch.autograd.grad((expected*w).sum(),expected_inputs)
        for a,b in zip(ga,gb):
            self.assertTrue(torch.isfinite(a).all())
            torch.testing.assert_close(a,b,rtol=2e-4,atol=4e-6)

    def test_gc_forward_backward_direct(self):
        torch.manual_seed(27)
        args=example()
        for weight_hidden in ([7],[]):
            with self.subTest(weight_hidden=weight_hidden):
                m=GeometryConvolution(4,6,[2,4,9],gc_config(weight_hidden_dims=weight_hidden))
                ref=deepcopy(m)
                x=torch.randn(2,6,4,requires_grad=True)
                y=x.detach().clone().requires_grad_()
                out=m(x,geometry(args,9,2),message_chunk=2)
                target=direct_gc(ref,y,args)
                self.compare_grad(out,target,(x,*m.parameters()),(y,*ref.parameters()))
                self.assertEqual(out[:,3].count_nonzero().item(),0)

    def test_gc_unweighted_mean_retains_signed_message_tail(self):
        from torch.utils.checkpoint import checkpoint

        cfg = gc_config(bottleneck_dim=1, radius_factor=10.,
                        kernel_hidden_dims=[], position_hidden_dims=[],
                        weight_hidden_dims=[], stats_hidden_dims=[],
                        scale_gate_hidden_dims=[], use_eigenvalues=False,
                        include_unweighted_mean=True)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            xyz = torch.tensor([[[0., 0., 0.], [.25, 0., 0.], [.5, 0., 0.],
                                 [.75, 0., 0.], [float("nan")] * 3]], device=device)
            mask = torch.tensor([[True] * 4 + [False]], device=device)
            geo = Neighborhood.same_set(xyz, mask, max_neighbors=5, query_chunk=2)
            model = GeometryConvolution(1, 1, [5], cfg).to(device).eval()
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
                model.source.weight.fill_(1.)
                model.scales[0].kernel.last.bias.fill_(20.)
                model.out.weight[0, 3] = 1.
            t = 2. ** -25
            base = torch.tensor([[[[0.], [1.], [t], [-1.], [float("nan")]],
                                  [[0.], [-1.], [-t], [1.], [float("nan")]]]],
                                device=device)
            for bf16 in (False, True):
                if device == "cuda" and bf16 and not torch.cuda.is_bf16_supported():
                    continue
                for chunk, checked in ((1, False), (3, True)):
                    with self.subTest(device=device, bf16=bf16, chunk=chunk):
                        model.zero_grad(set_to_none=True)
                        x = base.clone().requires_grad_()

                        def forward(features):
                            return model(features, geo, message_chunk=chunk)

                        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                            actual = (checkpoint(forward, x, use_reentrant=False)
                                      if checked else forward(x))
                        ref = base[0, :, :4, 0].double().mean(-1).float()
                        torch.testing.assert_close(actual[0, :, 0, 0].float(), ref,
                                                   rtol=0., atol=0.)
                        upstream = torch.zeros_like(actual)
                        upstream[0, :, 0, 0] = actual.new_tensor([1., -1.])
                        actual.backward(upstream)
                        grad = x.new_tensor([-.75, .25, .25, .25])
                        torch.testing.assert_close(x.grad[0, 0, :4, 0], grad,
                                                   rtol=0., atol=0.)
                        torch.testing.assert_close(x.grad[0, 1, :4, 0], -grad,
                                                   rtol=0., atol=0.)
                        self.assertEqual(model.out.weight.grad[0, 3].item(), t / 2)
                        self.assertEqual(actual[:, :, -1].count_nonzero().item(), 0)
                        self.assertEqual(x.grad[:, :, -1].count_nonzero().item(), 0)

    def test_finite_large_gc_normalized_and_optional_mean(self):
        # Four coincident valid edges all contribute a finite message. The
        # old raw numerator and optional unweighted sum overflowed before
        # division. Exercise the real GC, not a replacement reduction.
        xyz = torch.zeros(1, 5, 3)
        mask = torch.tensor([[True, True, True, True, False]])
        g = Neighborhood(xyz, mask, xyz[:, :1], mask[:, :1],
                         torch.zeros(1, 1, dtype=torch.long),
                         max_neighbors=5, query_chunk=1)
        m = GeometryConvolution(1, 2, [5], gc_config(
            bottleneck_dim=1, kernel_hidden_dims=[], position_hidden_dims=[],
            weight_hidden_dims=[], stats_hidden_dims=[], scale_gate_hidden_dims=[],
            use_eigenvalues=False, include_unweighted_mean=True))
        with torch.no_grad():
            for p in m.parameters():
                p.zero_()
            m.scales[0].position.last.bias.fill_(3e38)
            m.out.weight[0, 1] = 1.
            m.out.weight[1, 3] = 1.
        x = torch.zeros(1, 5, 1, requires_grad=True)
        result = m(x, g, message_chunk=1)
        value = m.scales[0].position.last.bias.detach().double().item()
        expected = torch.tensor([[[value * 2 / (2 + EPS), value]]])
        torch.testing.assert_close(result, expected, rtol=1e-6, atol=0.)
        (result * 1e-38).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for param in m.parameters():
            self.assertTrue(param.grad is not None and torch.isfinite(param.grad).all())
        torch.testing.assert_close(m.scales[0].position.last.bias.grad,
                                   torch.tensor([2e-38]), rtol=2e-6, atol=0.)

    def test_gc_rejected_edge_hidden_and_message_gradients(self):
        # Only each real point's self-edge survives the radius. Other real
        # points and safe index zero are not valid neighbors. In the original
        # dense path, +/-2e38 yielded infinite rejected differences and
        # split affine sums even though every real message was finite.
        xyz = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 0., 0.]]])
        mask = torch.tensor([[True, True, False]])
        args = (xyz, mask, xyz, mask, torch.arange(3)[None])
        for hidden in ([], [1, 1]):
            with self.subTest(hidden=hidden):
                model = GeometryConvolution(1, 1, [3], gc_config(
                    bottleneck_dim=1, radius_factor=.5,
                    kernel_hidden_dims=[], position_hidden_dims=[],
                    weight_hidden_dims=hidden, stats_hidden_dims=[],
                    scale_gate_hidden_dims=[], use_eigenvalues=False,
                    include_unweighted_mean=False))
                with torch.no_grad():
                    for p in model.parameters():
                        p.zero_()
                    model.source.weight.fill_(1.)
                    scale = model.scales[0]
                    scale.kernel.last.bias.fill_(1.)
                    scale.position.last.bias.fill_(.75)
                    scale.weight.mlp.first.weight[0, 1] = 1.
                    for layer in scale.weight.mlp.linears[1:]:
                        layer.weight.fill_(1.)
                    model.out.weight[0, 1] = 1.
                ref = deepcopy(model)
                g = geometry(args, 3, 2)
                static = model.prepare(g, 2).scales[0]
                self.assertEqual(static.mask.sum(-1).tolist(), [[1, 1, 0]])
                # Shared group parameters. A physically isolated reference
                # has the same configured K and statistics, but allocates
                # only the actual self-edge. Include nonfinite padding.
                x = torch.tensor([[[[2e38], [-2e38], [float("nan")]],
                                   [[-2e38], [2e38], [float("inf")]]]],
                                 requires_grad=True)
                x_ref = x.detach().clone().requires_grad_()
                actual = model(x, g, message_chunk=2)
                isolated = []
                for token in range(2):
                    one_xyz = xyz[:, token:token+1]
                    one_mask = torch.ones(1, 1, dtype=torch.bool)
                    one = Neighborhood.same_set(one_xyz, one_mask,
                                                max_neighbors=3, query_chunk=1)
                    isolated.append(ref(x_ref[:, :, token:token+1], one,
                                        message_chunk=1))
                expected = torch.cat((*isolated, torch.zeros_like(actual[:, :, 2:])), dim=2)
                torch.testing.assert_close(actual, expected, rtol=2e-6, atol=0.)
                torch.testing.assert_close(actual[:, :, :2],
                                           torch.full((1, 2, 2, 1), .75 * .5 / (.5 + EPS)))
                self.assertEqual(actual[:, :, 2].count_nonzero().item(), 0)
                # Keep genuinely large parameter derivatives representable.
                weights = torch.tensor([[[[.03125], [0.], [1.]],
                                         [[0.], [0.], [1.]]]])
                (actual * weights).sum().backward()
                (expected * weights).sum().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-5, atol=1e-7)
                for (name, param), (_, target) in zip(model.named_parameters(),
                                                     ref.named_parameters()):
                    with self.subTest(parameter=name):
                        self.assertIsNotNone(param.grad)
                        self.assertTrue(torch.isfinite(param.grad).all())
                        # Comparing the same normalized arithmetic isolates
                        # masking from cancellation in the tiny EPS derivative.
                        torch.testing.assert_close(param.grad, target.grad,
                                                   rtol=2e-5, atol=1e-7)

    def test_gc_padding_anchor_does_not_read_safe_index_feature(self):
        # The actual anchor is source 1. Padding's safe index is source 0
        # with a huge but finite feature; its irrelevant gate would overflow.
        # The valid anchor sees only itself, so it has a finite gate.
        xyz = torch.tensor([[[0., 0., 0.], [1., 0., 0.]]])
        mask = torch.ones(1, 2, dtype=torch.bool)
        ids = torch.tensor([[1, 0]])
        anchor_mask = torch.tensor([[True, False]])
        args = (xyz, mask, xyz[:, [1, 0]], anchor_mask, ids)
        model = GeometryConvolution(1, 1, [1, 2], gc_config(
            bottleneck_dim=1, radius_factor=.5,
            kernel_hidden_dims=[], position_hidden_dims=[],
            weight_hidden_dims=[], stats_hidden_dims=[],
            scale_gate_hidden_dims=[1], use_eigenvalues=False,
            include_unweighted_mean=False))
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.source.weight.fill_(1.)
            model.scales[0].position.last.bias.fill_(.25)
            model.scales[1].position.last.bias.fill_(.75)
            model.scale_gate.first.weight[0, 0] = 2.
            model.scale_gate.last.weight[0, 0] = 1.
            model.scale_gate.last.weight[1, 0] = -1.
            model.out.weight[0, 1] = 1.
        ref = deepcopy(model)
        x = torch.tensor([[[2e38], [.5]]], requires_grad=True)
        x_ref = x.detach().clone().requires_grad_()
        actual = model(x, geometry(args, 2, 1), message_chunk=1)
        expected = direct_gc(ref, x_ref, args)
        self.compare_grad(actual, expected, (x, *model.parameters()),
                          (x_ref, *ref.parameters()))
        self.assertEqual(actual[0, 1, 0].item(), 0.)

    def test_large_continuous_coordinates_with_matching_kernel_scale(self):
        # A large absolute separation with a proportionate configured kernel
        # scale is a valid O(1) continuous descriptor. Keep the actual U
        # path differentiable; the raw squared distance is not representable.
        u = torch.tensor([[[0., 0., 0.], [3e20, 4e20, 0.]]],
                         requires_grad=True)
        geometry = ContinuousGeometry(u)
        delta, distance = geometry.raw_edges(0, 2)
        eta = geometry.descriptor(delta, distance, 1e20)
        torch.testing.assert_close(eta[0, 0, 1, :4],
                                   torch.tensor([3., 4., 0., 5.]))
        # Multiply by a moderate scale in the objective only to make the
        # otherwise very small physical-coordinate gradient easy to check.
        (eta[0, 0, 1, 3] * 1e20).backward()
        torch.testing.assert_close(u.grad, torch.tensor([[[-.6, -.8, 0.],
                                                          [.6, .8, 0.]]]))

    def test_cgc_diffuse_equal_messages_have_no_weight_gradient(self):
        # Seven coincident, distinct tokens have equal distance logits.
        # With a constant position message and zero geometry kernel,
        # their aggregate is independent of every dynamic weight logit.
        # Exercise the actual decomposed learned affine, reference graph,
        # both feature precisions, query chunks and checkpoint replay.
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], scale_gate_hidden_dims=[],
                        activation="identity", dropout=0.)
        module = ContinuousGeometryConvolution(1, 1, [1.], cfg, []).eval()
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.zero_()
            module.source.weight.fill_(1.)
            module.scales[0].position.last.bias.fill_(1e30)
            module.out.weight[0,1] = 1.
        for bf16 in (False, True):
            for chunk in (1, 3, 7):
                with self.subTest(bf16=bf16, chunk=chunk):
                    module.zero_grad(set_to_none=True)
                    x = torch.arange(7.).reshape(1,7,1).requires_grad_()
                    u = torch.zeros(1,7,3,requires_grad=True)
                    def forward(f, refs):
                        return module(f, ContinuousGeometry(refs), message_chunk=chunk)
                    with torch.no_grad(), torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=bf16):
                        native = forward(x, u)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        y = checkpoint(forward, x, u, use_reentrant=False)
                    torch.testing.assert_close(y, native, atol=0., rtol=0.)
                    self.assertTrue(torch.isfinite(y).all())
                    y[0,0,0].float().backward()
                    scale = module.scales[0]
                    self.assertEqual(scale.weight.mlp.last.weight.grad.count_nonzero().item(), 0)
                    self.assertEqual(scale.weight.mlp.last.bias.grad.item(), 0.)
                    self.assertEqual(u.grad.count_nonzero().item(), 0)
                    self.assertEqual(x.grad.count_nonzero().item(), 0)
                    torch.testing.assert_close(scale.position.last.bias.grad,
                                               torch.ones(1), atol=.01 if bf16 else 2e-7, rtol=0.)


    def test_cgc_tiny_competition_retains_reference_gradient(self):
        # Two strong keys (one at distance .5) and 128 very weak keys.
        # Independent message/weight features; the genuine continuous
        # reference VJP remains FP32 even under BF16 affine autocast.
        from torch.utils.checkpoint import checkpoint
        n = 128
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        scale_gate_hidden_dims=[], activation="identity", dropout=0.)
        module = ContinuousGeometryConvolution(2, 1, [1.], cfg, []).eval()
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.zero_()
            module.source.weight.copy_(torch.eye(2))
            module.scales[0].kernel.last.bias[0] = 20.
            module.scales[0].weight.mlp.first.weight[0, 3] = -84.
            module.out.weight[0, 2] = 1.
        # Independent FP64 pairwise Jacobian from actual first-query
        # logits [0,-.25,-84,...]. Round each per-group logit gradient
        # before the shared-reference accumulation, just as the FP32
        # graph must do; do not assume a BF16 affine preserves it.
        p = torch.tensor([0., -.25]+[-84.]*n, dtype=torch.float64).softmax(-1)
        for sign in (1., -1.):
            upstream = torch.tensor([0., 0.]+[sign*2.**-32]*n, dtype=torch.float64)
            dlogit = ((p[1]*p)*(upstream[1]-upstream)).sum().float()
            expected_u = -2.*dlogit
            expected_x = -84.*dlogit
            self.assertNotEqual(expected_u.item(), 0.)
            for bf16 in (False, True):
                for chunk, checked in ((8, False), (17, True)):
                    with self.subTest(sign=sign, bf16=bf16, chunk=chunk,
                                      checkpoint=checked):
                        module.zero_grad(set_to_none=True)
                        x = torch.zeros(1, 2, n+2, 2)
                        x[:, :, 2:, 0] = sign*2.**-32
                        x[:, :, 2:, 1] = 1.
                        x.requires_grad_()
                        u = torch.zeros(1, n+2, 3)
                        u[0, 1, 0] = .5
                        u.requires_grad_()

                        def forward(f, refs):
                            return module(f, ContinuousGeometry(refs),
                                          message_chunk=chunk)

                        with torch.no_grad(), torch.autocast(
                                "cpu", dtype=torch.bfloat16, enabled=bf16):
                            native = forward(x, u)
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                            y = (checkpoint(forward, x, u, use_reentrant=False)
                                 if checked else forward(x, u))
                        torch.testing.assert_close(y, native, atol=0., rtol=0.)
                        y[0, :, 0, 0].float().sum().backward()
                        torch.testing.assert_close(u.grad[0, 1, 0], expected_u,
                                                   atol=0., rtol=0.)
                        # The bias's own BF16 gradient is below BF16's
                        # minimum subnormal; the geometric path is not.
                        expected_affine = 0. if bf16 else expected_x.item()
                        torch.testing.assert_close(
                            x.grad[0, :, 1, 1],
                            torch.full_like(x.grad[0, :, 1, 1], expected_affine),
                            atol=0., rtol=0.)
                        self.assertTrue(torch.isfinite(x.grad).all())
                        self.assertTrue(torch.isfinite(u.grad).all())
                        self.assertTrue(all(q.grad is None or torch.isfinite(q.grad).all()
                                            for q in module.parameters()))

    def test_cgc_diffuse_weak_opposing_message_retains_strong_gradient(self):
        # Distinct real keys, independent message and dynamic-weight
        # channels. 64 strong keys have logit 0/message +1 and one key
        # has logit -24/message -1. The first query's noncenter channel
        # 1 gradients isolate the actual softmax/affine VJP.
        from torch.utils.checkpoint import checkpoint
        k = 64
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], scale_gate_hidden_dims=[],
                        activation="identity", dropout=0.)
        module = ContinuousGeometryConvolution(2, 1, [1.], cfg, []).eval()
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.zero_()
            module.source.weight.copy_(torch.eye(2))
            module.scales[0].kernel.last.bias[0] = 20.
            module.scales[0].position.last.bias[0] = 1.
            module.scales[0].weight.mlp.first.weight[0, 3] = 24.
            module.out.weight[0, 2] = 1.
        strong_p = 1. / (k + math.exp(-24.))
        weak_p = math.exp(-24.) * strong_p
        strong_grad = 48. * strong_p * weak_p
        weak_grad = -k * strong_grad
        for bf16 in (False, True):
            for chunk, checked in ((8, False), (17, True)):
                with self.subTest(bf16=bf16, chunk=chunk, checkpoint=checked):
                    module.zero_grad(set_to_none=True)
                    x = torch.ones(1, 2, k+1, 2)
                    x[:, :, k, 0] = -1.
                    x[:, :, k, 1] = 0.
                    x.requires_grad_()
                    u = torch.zeros(1, k+1, 3, requires_grad=True)

                    def forward(f, refs):
                        return module(f, ContinuousGeometry(refs), message_chunk=chunk)

                    with torch.no_grad(), torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=bf16):
                        native = forward(x, u)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        y = checkpoint(forward, x, u, use_reentrant=False) if checked else forward(x, u)
                    torch.testing.assert_close(y, native, atol=0., rtol=0.)
                    self.assertTrue(torch.isfinite(y).all())
                    y[0, :, 0, 0].float().sum().backward()
                    strong = x.grad[0, :, 1:k, 1]
                    low = x.grad[0, :, k, 1]
                    self.assertTrue((strong > 0).all())
                    torch.testing.assert_close(strong, torch.full_like(strong, strong_grad),
                                               rtol=.012 if bf16 else 5e-6, atol=0.)
                    torch.testing.assert_close(low, torch.full_like(low, weak_grad),
                                               rtol=.012 if bf16 else 5e-6, atol=0.)
                    self.assertTrue(torch.isfinite(x.grad).all())
                    self.assertEqual(u.grad.count_nonzero().item(), 0)
                    self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                        for p in module.parameters()))

    def test_cgc_signed_competition_reaches_dynamic_edge_weight(self):
        # Real CGC with eight independent coincident reference tokens.
        # Channel 0 supplies signed messages; channel 1 marks a different,
        # zero-message source. Only its edge contributes to the tested
        # dynamic first-layer parameter. There is no mock softmax or MLP.
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        scale_gate_hidden_dims=[], activation="identity", dropout=0.)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            d = torch.device(device)
            module = ContinuousGeometryConvolution(2, 1, [1.], cfg, []).to(d).eval()
            with torch.no_grad():
                for parameter in module.parameters():
                    parameter.zero_()
                module.source.weight.copy_(torch.eye(2, device=d))
                module.scales[0].kernel.last.bias[0] = 20.
                module.out.weight[0, 2] = 1.
            for sign in (1., -1.):
                for bf16 in (False, True):
                    if bf16 and device == "cuda" and not torch.cuda.is_bf16_supported():
                        continue
                    for chunk, checked in ((1, False), (3, True)):
                        with self.subTest(device=device, sign=sign, bf16=bf16,
                                          chunk=chunk, checkpoint=checked):
                            module.zero_grad(set_to_none=True)
                            x = torch.zeros(1, 2, 8, 2, device=d)
                            x[0, :, :4, 0] = sign * torch.tensor(
                                [0., 1., 2.**-25, -1.], device=d)
                            x[0, :, 4, 1] = 1.
                            x.requires_grad_()
                            u = torch.zeros(1, 8, 3, device=d, requires_grad=True)

                            def forward(f, refs):
                                return module(f, ContinuousGeometry(refs),
                                              message_chunk=chunk)

                            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                y = (checkpoint(forward, x, u, use_reentrant=False)
                                     if checked else forward(x, u))
                            # Each group contributes the same nonzero edge
                            # gradient, -sign * (1/8)^2 * 2^-25.
                            y[0, :, 0, 0].float().sum().backward()
                            target = module.scales[0].weight.mlp.first.weight.grad[0, 3]
                            self.assertEqual(target.item(), -sign * 2.**-30)
                            self.assertEqual(y[0, 0, 0, 0].item(), sign * 2.**-28)
                            self.assertTrue(torch.isfinite(x.grad).all())
                            self.assertTrue(torch.isfinite(u.grad).all())
                            self.assertTrue(all(q.grad is None or torch.isfinite(q.grad).all()
                                                for q in module.parameters()))

    def test_cgc_near_mean_competition_reaches_dynamic_edge_weight(self):
        # Real CGC, eight coincident references, two independent groups.
        # A nonzero-message source lies near the aggregate mean and is
        # the only source with a marker in channel 1. Its parameter VJP
        # must retain the tiny difference instead of becoming exactly 0.
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        scale_gate_hidden_dims=[], activation="identity", dropout=0.)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            d = torch.device(device)
            module = ContinuousGeometryConvolution(2, 1, [1.], cfg, []).to(d).eval()
            with torch.no_grad():
                for parameter in module.parameters():
                    parameter.zero_()
                module.source.weight.copy_(torch.eye(2, device=d))
                module.scales[0].kernel.last.bias[0] = 20.
                module.out.weight[0, 2] = 1.
            for sign in (1., -1.):
                for bf16 in (False, True):
                    if bf16 and device == "cuda" and not torch.cuda.is_bf16_supported():
                        continue
                    for offset in (0, 1):
                        for chunk, checked in ((1, False), (3, True)):
                            with self.subTest(device=device, sign=sign, bf16=bf16,
                                              origin=offset, chunk=chunk, checkpoint=checked):
                                module.zero_grad(set_to_none=True)
                                x = torch.zeros(1, 2, 8, 2, device=d)
                                bank = ([0., 1., 2., 1., 2., 2., 2.**-23, 0.]
                                        if offset == 0 else
                                        [1., 2., 3., 2., 3., 3., 2.**-23, 2.])
                                x[0, :, :, 0] = sign * torch.tensor(bank, device=d)
                                x[0, :, 1, 1] = 1.
                                x.requires_grad_()
                                u = torch.zeros(1, 8, 3, device=d, requires_grad=True)

                                def forward(f, refs):
                                    return module(f, ContinuousGeometry(refs),
                                                  message_chunk=chunk)

                                with torch.autocast(device, dtype=torch.bfloat16,
                                                    enabled=bf16):
                                    y = (checkpoint(forward, x, u, use_reentrant=False)
                                         if checked else forward(x, u))
                                y[0, :, 0, 0].float().sum().backward()
                                target = module.scales[0].weight.mlp.first.weight.grad[0, 3]
                                self.assertEqual(target.item(), -sign * 2.**-28)
                                # CGC messages use neighbor minus the center feature.
                                self.assertEqual(y[0, 0, 0, 0].item(), sign)
                                self.assertTrue(torch.isfinite(x.grad).all())
                                self.assertTrue(torch.isfinite(u.grad).all())
                                self.assertTrue(all(q.grad is None or torch.isfinite(q.grad).all()
                                                    for q in module.parameters()))

    def test_cgc_peaked_softmax_weight_gradient_checkpoint(self):
        # At a real self edge and a second key five units away, the
        # squared-distance kernel has logits [0,-25]. A constant
        # position term and a unit kernel give self/other messages
        # 1 and 4. The common bias must have zero gradient,
        # and the geometric affine must receive the nonzero competing-key
        # gradient. The messages depend on features, not reference
        # positions, so the reference VJP isolates the distance weights.
        # Exercise the decomposed affine, autocast and checkpoint.
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], scale_gate_hidden_dims=[],
                        activation="identity", dropout=0.)
        module = ContinuousGeometryConvolution(1, 1, [1.], cfg, []).eval()
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.zero_()
            module.source.weight.fill_(1.)
            scale = module.scales[0]
            scale.position.last.bias.fill_(1.)
            scale.kernel.last.bias.fill_(20.)
            module.out.weight[0,1] = 1.
        probability = math.exp(-25.) / (1. + math.exp(-25.))
        slope = 3. * probability * (1. - probability)
        # Both reference positions receive opposite distance-logit
        # gradients. No cancellation against large message derivatives.
        expected_dx = -10. * slope
        for use_bf16 in (False, True):
            for chunk in (1, 2):
                with self.subTest(bf16=use_bf16, chunk=chunk):
                    module.zero_grad(set_to_none=True)
                    x = torch.tensor([[[2.], [5.]]], requires_grad=True)
                    u = torch.tensor([[[0.,0.,0.], [5.,0.,0.]]],
                                     requires_grad=True)
                    def forward(f, refs):
                        return module(f, ContinuousGeometry(refs), message_chunk=chunk)
                    # Independent autocast scopes avoid stale cached
                    # no-grad affine outputs during checkpoint replay.
                    with torch.no_grad(), torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=use_bf16):
                        native = forward(x, u)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                        result = checkpoint(forward, x, u, use_reentrant=False)
                    torch.testing.assert_close(result, native, atol=0., rtol=0.)
                    result[0,0,0].float().backward()
                    weight = module.scales[0].weight.mlp.last
                    self.assertEqual(weight.bias.grad.item(), 0.)
                    expected = torch.tensor([[0., 3*slope, 5*slope, 0., 0.,
                                              5*slope, 0.]])
                    # The shared log(radius+eps) descriptor's mathematically
                    # zero gradient may retain a tiny affine reduction error.
                    torch.testing.assert_close(weight.weight.grad, expected,
                                               atol=1e-20, rtol=.015 if use_bf16 else 3e-5)
                    torch.testing.assert_close(u.grad,
                        torch.tensor([[[-expected_dx,0.,0.],[expected_dx,0.,0.]]]),
                        atol=0., rtol=.015 if use_bf16 else 3e-5)
                    self.assertNotEqual(weight.weight.grad[0,2].item(), 0.)

    def test_cgc_common_logit_offset_exact_max_and_derivatives(self):
        # The first rounded maximum is not necessarily the real maximum.
        # A large penalty can round away in a tied score, and choosing
        # that key as the origin can erase the other keys' competition
        # even after a second centering. Include adjacent rounded bins,
        # mixed-sign/overflowing ordinary scores and saturated distances.
        f = torch.finfo(torch.float32).max
        base = 2.**28
        distances = [
            [2.**70, 4., 1., 0., float("inf")],
            [7.75, 8.25, 9., 12., float("inf")],
            [1., 33., 64.25, 120., 2.],
            [0., 1., f, 2., float("inf")],
            [0., .25, 1., 2., 4.],
            [0., 1., 2., float("nan"), 4.],
        ]
        groups = [
            [[2.**100]*5, [base]*5,
             [base, base+32, base+64, base+96, base],
             [-f]*5, [1., 2., -1., 0., 3.], [base]*5],
            [[-2.**100]*5, [-base]*5,
             [base, base+32, base+64, base+96, float("-inf")],
             [f]*5, [0., 1., 2., 3., 4.], [base]*5],
        ]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                # Non-contiguous stored operands and genuinely shared
                # distance across groups, with a row wider than a tiny
                # test repair tile to exercise both chunk dimensions.
                b = torch.tensor([groups], dtype=torch.float32, device=device)
                b = b.transpose(-1,-2).contiguous().transpose(-1,-2)
                d = torch.tensor([distances], dtype=torch.float32, device=device)
                d = d.transpose(-1,-2).contiguous().transpose(-1,-2)
                b.requires_grad_()
                d.requires_grad_()
                native = -d[:,None] + b
                expected = native.detach().clone()
                for g in range(b.shape[1]):
                    for q in range(b.shape[2]):
                        br = b[0,g,q].tolist()
                        dr = d[0,q].tolist()
                        top = native[0,g,q].max().item()
                        if not (math.isfinite(top) and abs(top) >= 256.
                                and all(math.isfinite(t) for t in br)):
                            continue
                        exact = [Fraction.from_float(bb)-Fraction.from_float(dd)
                                 if math.isfinite(dd) else None
                                 for bb,dd in zip(br,dr)]
                        best = max(t for t in exact if t is not None)
                        for k, val in enumerate(exact):
                            if val is None:
                                expected[0,g,q,k] = -float("inf")
                            else:
                                # Use the four original terms, not a
                                # double-rounded Python float difference.
                                j = exact.index(best)
                                bits = _affine_sum_reference_bits(
                                    (br[k], -dr[k], -br[j], dr[j]))
                                expected[0,g,q,k] = torch.tensor(
                                    bits, dtype=torch.int32, device=device).view(torch.float32)
                with patch("rgformer.convolution._CGC_LOGIT_REPAIR_ITEMS", 4):
                    got = _cgc_log_weights(b,d)
                finite = torch.isfinite(expected)
                self.assertTrue(torch.equal(got[finite].view(torch.int32),
                                            expected[finite].view(torch.int32)))
                torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)
                # Nonfinite bias/NaN rows are not silently sanitized.
                torch.testing.assert_close(got[0,1,2], native[0,1,2],
                                           rtol=0, atol=0, equal_nan=True)
                torch.testing.assert_close(got[...,5,:], native[...,5,:],
                                           rtol=0, atol=0, equal_nan=True)
                # The old path makes the entire finite tied row uniform.
                torch.testing.assert_close(native[0,0,0,:4].softmax(-1),
                                           torch.full_like(native[0,0,0,:4], .25))
                torch.testing.assert_close(got[0,0,0,:4].softmax(-1),
                                           torch.tensor([-2.**70,-4.,-1.,0.],
                                                        device=device).softmax(-1),
                                           rtol=0, atol=0)
                torch.testing.assert_close(got[0,0,1,:4],
                                           torch.tensor([0.,-.5,-1.25,-4.25],
                                                        device=device),rtol=0,atol=0)
                upstream = torch.arange(got.numel(), device=device, dtype=torch.float32
                                        ).reshape_as(got).div(16).requires_grad_()
                gb,gd = torch.autograd.grad(got,(b,d),upstream,create_graph=True)
                torch.testing.assert_close(gb,upstream,rtol=0,atol=0)
                torch.testing.assert_close(gd,-upstream.sum(1),rtol=0,atol=0)
                mixed = torch.autograd.grad(gb.sum()+gd.sum(),upstream)[0]
                torch.testing.assert_close(mixed,torch.zeros_like(mixed),rtol=0,atol=0)
                db,dd = torch.full_like(b,.75),torch.full_like(d,.125)
                with torch.autograd.forward_ad.dual_level():
                    dual_b = torch.autograd.forward_ad.make_dual(b,db)
                    dual_d = torch.autograd.forward_ad.make_dual(d,dd)
                    primal,tangent = torch.autograd.forward_ad.unpack_dual(
                        _cgc_log_weights(dual_b,dual_d))
                    torch.testing.assert_close(primal,expected,rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(tangent,db-dd[:,None],rtol=0,atol=0)
                with torch.inference_mode():
                    torch.testing.assert_close(_cgc_log_weights(b,d),expected,
                                               rtol=0,atol=0,equal_nan=True)

    def test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint(self):
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], scale_gate_hidden_dims=[],
                        activation="identity", dropout=0.)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False, True] if device == "cpu" or torch.cuda.is_bf16_supported() else [False]
            for bf16 in modes:
                for sign in (1.,-1.):
                    with self.subTest(device=device,bf16=bf16,sign=sign):
                        model = ContinuousGeometryConvolution(
                            1,1,[1.,2.],cfg,[]).to(device)
                        with torch.no_grad():
                            for p in model.parameters():
                                p.zero_()
                            model.source.weight.fill_(1.)
                            model.out.weight[0,1] = 1.
                            for n, scale in enumerate(model.scales):
                                # Distinct real learned messages per scale;
                                # nontrivial gradients to dynamic bias, U,
                                # point projection and independent weights.
                                scale.kernel.first.bias.fill_(.25*(n+1))
                                scale.position.first.weight[0,0] = .5*(n+1)
                                scale.position.first.bias.fill_(.125*n)
                                scale.weight.mlp.first.bias.fill_(sign*2.**(28+n))
                        reference = deepcopy(model)
                        with torch.no_grad():
                            for scale in reference.scales:
                                scale.weight.mlp.first.bias.zero_()
                        x0 = torch.tensor([[[[.25],[1.],[-.5]],[[.75],[-.25],[1.5]]]],
                                          device=device)
                        u0 = torch.tensor([[[0.,0.,0.],[1.,0.,0.],[2.,.5,0.]]],
                                          device=device)
                        upstream = torch.tensor([[[[.5],[-.25],[.75]],
                                                   [[-.5],[.125],[.25]]]],device=device)
                        def execute(net, chunk, replay):
                            x = x0.clone().requires_grad_()
                            u = u0.clone().requires_grad_()
                            def compute(xx,uu):
                                return net(xx,ContinuousGeometry(uu),message_chunk=chunk)
                            with torch.autocast(device,dtype=torch.bfloat16,enabled=bf16):
                                y = checkpoint(compute,x,u,use_reentrant=False,
                                               preserve_rng_state=True) if replay else compute(x,u)
                            grads = torch.autograd.grad(y,(x,u,*net.parameters()),
                                                        upstream.to(y.dtype))
                            return y,grads
                        want, want_grads = execute(reference,3,False)
                        self.assertGreater(want_grads[1].abs().sum().item(), 0.)
                        self.assertGreater(want_grads[6].abs().sum().item(), 0.)
                        for chunk,replay in ((1,False),(2,True),(3,True)):
                            got, grads = execute(model,chunk,replay)
                            torch.testing.assert_close(got,want,rtol=0,atol=0)
                            # Accumulation order across query chunks can
                            # change the last FP32/BF16 gradient bits.
                            for g,ref in zip(grads,want_grads):
                                self.assertTrue(torch.isfinite(g).all().item())
                                torch.testing.assert_close(
                                    g,ref,rtol=.025 if bf16 else 2e-5,
                                    atol=.004 if bf16 else 2e-7)
                        # Demonstrate that the real former production
                        # formula, not merely an isolated helper, fails
                        # the shift-invariance comparison.
                        with patch("rgformer.convolution._cgc_log_weights",
                                   side_effect=lambda b,d: -d[:,None]+b):
                            old,_ = execute(model,3,False)
                        self.assertGreater((old.float()-want.float()).abs().max().item(), .05)

    def test_continuous_squared_distance_joint_forward_ad(self):
        """EC-229: restore a signed six-product direction, not the primal."""
        from torch.autograd import forward_ad as ad
        from rgformer.geometry import _spatial_squared_norm

        # Each row contains actual FP32 coordinate and tangent factors.
        # Exercise overflow/cancellation, wide residuals, tiny midpoint
        # products, a true overflow, and ordinary/constant directions.
        values = [[1.,1.,1.], [1.,1.,1.], [2.**-75,0.,0.],
                  [2.**-75,0.,0.], [1.,0.,0.], [1.,1.,0.],
                  [.5,-.25,.125], [0.,0.,0.]]
        directions = [[2.**127,-2.**127,1.], [2.**100,1.,-2.**100],
                      [2.**-75,0.,0.], [-2.**-75,0.,0.],
                      [2.**127,0.,0.], [2.**127,-2.**127,0.],
                      [.25,.5,1.], [1.,2.,3.]]
        expected_bits = [_product_reference_bits(
            sum(2*Fraction.from_float(x)*Fraction.from_float(dx)
                for x,dx in zip(row,drow)))
            for row,drow in zip(values,directions)]
        expected = torch.tensor(expected_bits, dtype=torch.int32).view(torch.float32)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for grad_mode in (True, False):
                with self.subTest(device=device, grad_mode=grad_mode):
                    # Non-contiguous feature layout and independent storage.
                    x = torch.tensor(values, device=device).T.contiguous().T.requires_grad_(grad_mode)
                    dx = torch.tensor(directions, device=device).T.contiguous().T
                    with torch.set_grad_enabled(grad_mode):
                        with ad.dual_level():
                            y = _spatial_squared_norm(ad.make_dual(x, dx))
                            primal, tangent = ad.unpack_dual(y)
                            reference = (x*x).sum(-1)
                            torch.testing.assert_close(primal, reference, rtol=0, atol=0)
                            self.assertTrue(torch.equal(tangent.detach().cpu().view(torch.int32),
                                                        expected.view(torch.int32)))
                            if grad_mode:
                                # A repaired JVP remains connected to the
                                # analytic mixed derivative (ordinary row).
                                mixed, = torch.autograd.grad(tangent[6], x,
                                                             retain_graph=True)
                                torch.testing.assert_close(mixed[6], 2*dx[6], rtol=0, atol=0)
                        if grad_mode:
                            upstream = torch.arange(len(values),device=device,dtype=x.dtype)/8
                            actual, = torch.autograd.grad(primal, x, upstream)
                            expected_vjp, = torch.autograd.grad(reference, x, upstream)
                            torch.testing.assert_close(actual, expected_vjp, rtol=0, atol=0)

        # Genuine non-finite source directions are not recovered as finite.
        with ad.dual_level(), torch.no_grad():
            x = torch.tensor([[1.,1.,1.]])
            dx = torch.tensor([[float("inf"),-float("inf"),1.]])
            self.assertTrue(torch.isnan(ad.unpack_dual(
                _spatial_squared_norm(ad.make_dual(x, dx))).tangent).all())

    def test_cgc_squared_distance_joint_direction_reaches_output(self):
        """EC-229: actual grouped CGC, cached geometry and BF16 direction."""
        from torch.autograd import forward_ad as ad
        from rgformer.neighborhood import _LayerContinuousGeometry
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], scale_gate_hidden_dims=[],
                        activation="identity", dropout=0.)
        # Independent direct formula: a constant .5 message kernel and
        # no bias/position terms isolate the *real* squared-distance path.
        model = ContinuousGeometryConvolution(2,2,[1.,2.],cfg,[]).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.source.weight.copy_(torch.eye(2))
            for scale in model.scales:
                scale.kernel.last.bias.fill_(math.atanh(.5))
            model.out.weight[:,2:].copy_(torch.eye(2))
        features = torch.tensor([[[[0.,0.],[1.,-1.]],
                                  [[0.,0.],[-.5,.25]]]])
        positions = torch.tensor([[[0.,0.,0.],[1.,1.,1.]]])
        directions = (torch.tensor([[[0.,0.,0.],[2.**100,1.,-2.**100]]]),
                      torch.tensor([[[0.,0.,0.],[2.**127,-2.**127,1.]]]))
        # Both input tangents give the same exact 2/r**2 distance JVP.
        message = .5*(features[:,:,1]-features[:,:,0])
        expected = torch.zeros_like(features)
        derivative = 0.
        for radius in model.kernel_scales:
            p = 1/(1+math.exp(3/radius**2))
            derivative += -p*(1-p)*2/radius**2 / len(model.kernel_scales)
        expected[:,:,0] = message*derivative
        expected[:,:,1] = -message*derivative
        for amp in (False, True):
            for chunk in (1,2):
                for dx in directions:
                    with self.subTest(bf16=amp, chunk=chunk, direction=dx.tolist()):
                        u = positions.clone().requires_grad_()
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                            plain = model(features, ContinuousGeometry(u), message_chunk=chunk)
                            with ad.dual_level():
                                dual = ad.make_dual(u,dx)
                                geom = _LayerContinuousGeometry(
                                    dual, model.kernel_scales, chunk, reuse=True)
                                out = model(features, geom, message_chunk=chunk)
                                # Reuse the same layer's live descriptors.
                                repeated = model(features, geom, message_chunk=chunk)
                                p,t = ad.unpack_dual(out)
                                torch.testing.assert_close(p, plain, rtol=0, atol=0)
                                torch.testing.assert_close(t.float(), expected,
                                    rtol=.02 if amp else 2e-6, atol=1e-7)
                                torch.testing.assert_close(ad.unpack_dual(repeated).tangent,
                                                           t, rtol=0, atol=0)
                                geom.release_scale_geometry()
                            grad, = torch.autograd.grad(p.float()[0,0,0,0], u)
                            plain_grad, = torch.autograd.grad(plain.float()[0,0,0,0],u)
                            torch.testing.assert_close(grad, plain_grad, rtol=0, atol=0)
                            self.assertTrue(torch.isfinite(grad).all())
        # No reverse graph still uses the same joint direction path.
        with torch.no_grad(), ad.dual_level():
            out = model(features, ContinuousGeometry(ad.make_dual(positions,directions[0])),
                        message_chunk=1)
            torch.testing.assert_close(ad.unpack_dual(out).tangent, expected,
                                       rtol=2e-6, atol=1e-7)


    def test_cgc_joint_logit_direction_exact_softmax(self):
        """EC-230: exact two-bank direction before any score subtraction."""
        from torch.autograd import forward_ad as ad
        maximum = torch.finfo(torch.float32).max
        tiny = 2.**-149
        # Query rows: common wide bias, opposite finite overflow, near
        # cancellation across banks, subnormal final product, zero-prob key.
        base = torch.tensor([[0.,-1.], [0.,-1.], [0.,0.], [0.,0.], [0.,-110.]])
        db0 = torch.tensor([[2.**100,2.**100], [maximum,maximum],
                            [2.**100,1.], [4*tiny,0.], [maximum,-maximum]])
        dd0 = torch.tensor([[0.,1.], [-maximum,0.],
                            [2.**100,0.], [0.,4*tiny], [-maximum,maximum]])
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for grad_mode in (False, True):
                with self.subTest(device=device, grad=grad_mode), torch.set_grad_enabled(grad_mode):
                    # Independent groups and noncontiguous key rows.
                    b = torch.stack((base,base.flip(-1)),dim=0)[None].to(device)
                    b = b.transpose(-1,-2).contiguous().transpose(-1,-2).requires_grad_(grad_mode)
                    d = torch.zeros((1,5,2),device=device,requires_grad=grad_mode)
                    db = torch.stack((db0,-db0),dim=0)[None].to(device)
                    db = db.transpose(-1,-2).contiguous().transpose(-1,-2)
                    dd = dd0[None].to(device)
                    plain = fp32_softmax(_cgc_log_weights(b,d),dim=-1)
                    with ad.dual_level():
                        p,t = ad.unpack_dual(_cgc_softmax_weights(
                            ad.make_dual(b,db),ad.make_dual(d,dd)))
                        torch.testing.assert_close(p,plain,rtol=0,atol=0)
                        reference = []
                        for group in range(2):
                            for q in range(5):
                                pp = [Fraction.from_float(v) for v in p[0,group,q].tolist()]
                                gg = [Fraction.from_float(x)-Fraction.from_float(y)
                                      for x,y in zip(db[0,group,q].tolist(),dd[0,q].tolist())]
                                reference.extend(_product_reference_bits(
                                    pi*sum(pj*(gi-gj) for pj,gj in zip(pp,gg)), -447)
                                    for pi,gi in zip(pp,gg))
                        expected = torch.tensor(reference,dtype=torch.int32).reshape(p.shape)
                        self.assertTrue(torch.equal(t.detach().cpu().view(torch.int32),expected))
                    if grad_mode:
                        upstream = torch.linspace(-.5,.5,p.numel(),device=device).reshape_as(p)
                        got = torch.autograd.grad(p,(b,d),upstream)
                        want = torch.autograd.grad(plain,(b,d),upstream)
                        for x,y in zip(got,want):
                            torch.testing.assert_close(x,y,rtol=0,atol=0)

            # True nonfinite inputs and one-direction execution keep
            # the existing propagation/rounding, not an artificial zero.
            b = torch.zeros((1,1,1,2),device=device)
            d = torch.tensor([[[0.,1.]]],device=device)
            db = torch.tensor([[[[float("inf"),1.]]]],device=device)
            dd = torch.ones_like(d)
            with ad.dual_level(), torch.no_grad():
                B,D = ad.make_dual(b,db),ad.make_dual(d,dd)
                expected = ad.unpack_dual(fp32_softmax(_cgc_log_weights(B,D))).tangent
                actual = ad.unpack_dual(_cgc_softmax_weights(B,D)).tangent
                torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)
                D = ad.make_dual(d,dd)
                expected = ad.unpack_dual(fp32_softmax(_cgc_log_weights(b,D))).tangent
                actual = ad.unpack_dual(_cgc_softmax_weights(b,D)).tangent
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)

        # Normal-scale mixed derivative uses the original live analytic graph.
        b = torch.tensor([[[[.125,-.25]]]],requires_grad=True)
        d = torch.tensor([[[.25,.75]]],requires_grad=True)
        db = torch.tensor([[[[.5,-.125]]]],requires_grad=True)
        dd = torch.tensor([[[.125,.25]]],requires_grad=True)
        with ad.dual_level():
            B,D = ad.make_dual(b,db),ad.make_dual(d,dd)
            t = ad.unpack_dual(_cgc_softmax_weights(B,D)).tangent
            expected = ad.unpack_dual(fp32_softmax(_cgc_log_weights(B,D))).tangent
            got = torch.autograd.grad(t[...,0].sum(),(b,d,db,dd),retain_graph=True)
            want = torch.autograd.grad(expected[...,0].sum(),(b,d,db,dd))
            for x,y in zip(got,want):
                torch.testing.assert_close(x,y,rtol=2e-6,atol=2e-7)

        # More than one output lane scratch block; common directions
        # cancel while the single weak distance competitor remains live.
        width = 2051
        b = torch.zeros(1,1,1,width)
        d = torch.zeros(1,1,width)
        db = torch.full_like(b,2.**100)
        dd = torch.zeros_like(d)
        dd[..., -1] = 1.
        with torch.no_grad(), ad.dual_level():
            p,t = ad.unpack_dual(_cgc_softmax_weights(ad.make_dual(b,db),ad.make_dual(d,dd)))
            f = Fraction.from_float(p.flatten()[0].item())
            expected = torch.full((width,),_product_reference_bits(f*f,-447),dtype=torch.int32)
            expected[-1] = _product_reference_bits(-(width-1)*f*f,-447)
            self.assertTrue(torch.equal(t.flatten().view(torch.int32),expected))

    def test_cgc_joint_logit_direction_real_grouped_output(self):
        """EC-230: simultaneous learned bias and reference directions."""
        from torch.autograd import forward_ad as ad
        from torch.func import functional_call
        from rgformer.neighborhood import _LayerContinuousGeometry
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                         position_hidden_dims=[], scale_gate_hidden_dims=[],
                         activation="identity", dropout=0.)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            model = ContinuousGeometryConvolution(2,2,[1.,2.],cfg,[]).to(device).eval()
            with torch.no_grad():
                for p in model.parameters():
                    p.zero_()
                model.source.weight.copy_(torch.eye(2,device=device))
                for scale in model.scales:
                    scale.kernel.last.bias.fill_(math.atanh(.5))
                model.out.weight[:,2:].copy_(torch.eye(2,device=device))
            x = torch.tensor([[[[0.,0.],[1.,-1.]],[[0.,0.],[-.5,.25]]]],device=device)
            u0 = torch.tensor([[[0.,0.,0.],[1.,0.,0.]]],device=device)
            du = torch.tensor([[[0.,0.,0.],[.5,0.,0.]]],device=device)
            names = [f"scales.{k}.weight.mlp.linears.0.bias" for k in range(2)]
            params = dict(model.named_parameters())
            expected = torch.zeros_like(x)
            derivative = sum(-1/(r*r)*math.exp(1/(r*r))/
                              (1+math.exp(1/(r*r)))**2
                              for r in model.kernel_scales)/len(model.scales)
            expected[:,:,0] = .5*(x[:,:,1]-x[:,:,0])*derivative
            expected[:,:,1] = -expected[:,:,0]
            modes = [False, True] if device == "cpu" or torch.cuda.is_bf16_supported() else [False]
            for amp in modes:
                for chunk in (1,2):
                    with self.subTest(device=device,bf16=amp,chunk=chunk):
                        u = u0.clone().requires_grad_()
                        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
                            plain = model(x,ContinuousGeometry(u),message_chunk=chunk)
                            with ad.dual_level():
                                replacements = {name: ad.make_dual(
                                    params[name],torch.full_like(params[name],2.**100))
                                    for name in names}
                                geom = _LayerContinuousGeometry(
                                    ad.make_dual(u,du),model.kernel_scales,chunk,reuse=True)
                                out = functional_call(model,replacements,(x,geom),
                                                      {"message_chunk":chunk})
                                p,t = ad.unpack_dual(out)
                                torch.testing.assert_close(p,plain,rtol=0,atol=0)
                                torch.testing.assert_close(t.float(),expected,
                                    rtol=.02 if amp else 3e-6,atol=1e-7)
                                again = functional_call(model,replacements,(x,geom),
                                                        {"message_chunk":chunk})
                                torch.testing.assert_close(ad.unpack_dual(again).tangent,t,rtol=0,atol=0)
                                # Recreate the full pre-EC-230 production boundary:
                                # later geometry and message repairs must both be bypassed.
                                with patch("rgformer.convolution._cgc_weighted_messages",
                                    side_effect=lambda b,d,r,m: _weighted_message_sum(
                                        fp32_softmax(_cgc_log_weights(b,d)),m)):
                                    old = functional_call(model,replacements,(x,geom),
                                                          {"message_chunk":chunk})
                                self.assertEqual(ad.unpack_dual(old).tangent.abs().max().item(),0.)
                                geom.release_scale_geometry()
                            inputs = (u,*(params[name] for name in names))
                            grads = torch.autograd.grad(p.float()[0,0,0,0],inputs)
                            ref = torch.autograd.grad(plain.float()[0,0,0,0],inputs)
                            for g,r in zip(grads,ref):
                                torch.testing.assert_close(g,r,rtol=0,atol=0)

    def test_cgc_wide_distance_direction_exact_softmax(self):
        """EC-231: keep original coordinate products until probability weighting."""
        from torch.autograd import forward_ad as ad
        from rgformer.geometry import _spatial_squared_norm
        from rgformer.convolution import _cgc_geometry_softmax_weights
        maximum = torch.finfo(torch.float32).max
        tiny = 2.**-149
        # All five finite rows have a real local FP32 distance-direction
        # overflow. The first two recover ordinary or saturated edges;
        # the next two recover a signed subnormal under a huge common
        # direction; the last retains a true final overflow.
        r0 = torch.tensor([
            [[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]],
            [[0.,0.,0.],[1.,0.,0.],[2.**120,0.,0.]],
            [[1.,0.,0.],[1.,0.,0.],[1.,0.,0.]],
            [[1.,0.,0.],[1.,0.,0.],[1.,0.,0.]],
            [[4.,0.,0.],[4.,0.,0.],[4.,0.,0.]],
        ])
        dr0 = torch.tensor([
            [[0.,0.,0.],[2.**127,0.,0.],[-2.**127,0.,0.]],
            [[0.,0.,0.],[.5,0.,0.],[2.**120,0.,0.]],
            [[2.**127,0.,0.],[2.**127,0.,0.],[2.**127,0.,0.]],
            [[2.**127,0.,0.],[2.**127,0.,0.],[2.**127,0.,0.]],
            [[maximum,0.,0.],[-maximum,0.,0.],[0.,0.,0.]],
        ])
        b0 = torch.tensor([[0.,0.,0.],[0.,0.,0.],[0.,0.,-110.],
                           [0.,0.,-110.],[0.,0.,-110.]])
        db0 = torch.tensor([[maximum,maximum,maximum],[0.,0.,0.],
                            [4*tiny,0.,0.],[-4*tiny,0.,0.],[0.,0.,0.]])
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for grad_mode in (True,False):
                with self.subTest(device=device,grad=grad_mode), torch.set_grad_enabled(grad_mode):
                    r = r0[None].to(device).transpose(-1,-2).contiguous().transpose(-1,-2).requires_grad_(grad_mode)
                    dr = dr0[None].to(device).transpose(-1,-2).contiguous().transpose(-1,-2)
                    b = torch.stack((b0,b0),0)[None].to(device).requires_grad_(grad_mode)
                    db = torch.stack((db0,-db0),0)[None].to(device)
                    plain = _cgc_softmax_weights(b,_spatial_squared_norm(r))
                    with ad.dual_level():
                        R = ad.make_dual(r,dr)
                        D = _spatial_squared_norm(R)
                        self.assertTrue((~torch.isfinite(ad.unpack_dual(D).tangent)).any(-1).all())
                        for B, direction in ((b,torch.zeros_like(b)),(ad.make_dual(b,db),db)):
                            p,t = ad.unpack_dual(_cgc_geometry_softmax_weights(B,D,R))
                            torch.testing.assert_close(p,plain,rtol=0,atol=0)
                            expected = []
                            for g in range(2):
                                for j in range(5):
                                    pp = list(map(Fraction.from_float,p[0,g,j].tolist()))
                                    gg = [Fraction.from_float(v)-2*sum(
                                        Fraction.from_float(a)*Fraction.from_float(z)
                                        for a,z in zip(rr,dd))
                                        for v,rr,dd in zip(direction[0,g,j].tolist(),
                                                           r[0,j].tolist(),dr[0,j].tolist())]
                                    mass, dot = sum(pp),sum(a*z for a,z in zip(pp,gg))
                                    expected.extend(_product_reference_bits(a*(mass*z-dot),-596)
                                                    for a,z in zip(pp,gg))
                            bits = torch.tensor(expected,dtype=torch.int32).reshape_as(p.cpu())
                            self.assertTrue(torch.equal(t.detach().cpu().view(torch.int32),bits))
                    if grad_mode:
                        upstream = torch.linspace(-.5,.5,p.numel(),device=device).reshape_as(p)
                        actual = torch.autograd.grad(p,(r,b),upstream)
                        wanted = torch.autograd.grad(plain,(r,b),upstream)
                        for a,z in zip(actual,wanted):
                            torch.testing.assert_close(a,z,rtol=0,atol=0)

            # Mixed ordinary and truly nonfinite rows: no repair outside
            # the exact finite-source domain, even if the distance JVP
            # or an isolated learned bias is nonfinite.
            r = torch.tensor([[[[0.,0.,0.],[1.,0.,0.]],
                               [[0.,0.,0.],[1.,0.,0.]],
                               [[0.,0.,0.],[1.,0.,0.]]]],device=device)
            dr = torch.tensor([[[[0.,0.,0.],[.5,0.,0.]],
                                [[0.,0.,0.],[float("inf"),0.,0.]],
                                [[0.,0.,0.],[2.**127,0.,0.]]]],device=device)
            b = torch.zeros(1,2,3,2,device=device)
            db = torch.ones_like(b)
            db[:,0,2,1] = float("inf")
            b[:,1,2,1] = -float("inf")
            with torch.no_grad(), ad.dual_level():
                R = ad.make_dual(r,dr)
                D = _spatial_squared_norm(R)
                B = ad.make_dual(b,db)
                old = ad.unpack_dual(_cgc_softmax_weights(B,D)).tangent
                new = ad.unpack_dual(_cgc_geometry_softmax_weights(B,D,R)).tangent
                torch.testing.assert_close(new,old,rtol=0,atol=0,equal_nan=True)

        # Exercise the second key block, with a common score direction
        # far outside FP32 and one distinguishable competitor.
        width = 2051
        r = torch.zeros(1,1,width,3)
        r[...,0] = 1.
        dr = r * 2.**127
        b = torch.zeros(1,1,1,width)
        db = torch.zeros_like(b)
        db[..., -1] = 1.
        with torch.no_grad(), ad.dual_level():
            R = ad.make_dual(r,dr)
            p,t = ad.unpack_dual(_cgc_geometry_softmax_weights(
                ad.make_dual(b,db),_spatial_squared_norm(R),R))
            f = Fraction.from_float(p.flatten()[0].item())
            expected = torch.full((width,),_product_reference_bits(-f*f,-596),dtype=torch.int32)
            expected[-1] = _product_reference_bits((width-1)*f*f,-596)
            self.assertTrue(torch.equal(t.flatten().view(torch.int32),expected))

    def test_cgc_wide_distance_direction_real_grouped_output(self):
        """EC-231: wide reference JVP through the live multi-scale CGC."""
        from torch.autograd import forward_ad as ad
        from torch.func import functional_call
        from rgformer.neighborhood import _LayerContinuousGeometry
        cfg = gc_config(bottleneck_dim=2,kernel_hidden_dims=[],
                        position_hidden_dims=[],scale_gate_hidden_dims=[],
                        activation="identity",dropout=0.)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            model = ContinuousGeometryConvolution(2,2,[1.,2.],cfg,[]).to(device).eval()
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
                model.source.weight.copy_(torch.eye(2,device=device))
                for scale in model.scales:
                    scale.kernel.last.bias.fill_(math.atanh(.5))
                model.out.weight[:,2:].copy_(torch.eye(2,device=device))
            x = torch.tensor([[[[0.,0.],[1.,-1.]],[[0.,0.],[-.5,.25]]]],device=device)
            u0 = torch.tensor([[[0.,0.,0.],[1.,0.,0.]]],device=device)
            du = torch.tensor([[[0.,0.,0.],[2.**127,0.,0.]]],device=device)
            names = [f"scales.{k}.weight.mlp.linears.0.bias" for k in range(2)]
            params = dict(model.named_parameters())
            expected = torch.zeros_like(x)
            # Accumulate the independent analytic reference in host
            # double scalars; never first cast the out-of-range local JVP.
            derivative = sum(-2.**128/(r*r)*math.exp(1/(r*r))/
                             (1+math.exp(1/(r*r)))**2
                             for r in model.kernel_scales)/len(model.scales)
            expected[:,:,0] = .5*(x[:,:,1]-x[:,:,0])*derivative
            expected[:,:,1] = -expected[:,:,0]
            modes = [False,True] if device=="cpu" or torch.cuda.is_bf16_supported() else [False]
            for amp in modes:
                for chunk in (1,2):
                    with self.subTest(device=device,bf16=amp,chunk=chunk):
                        u = u0.clone().requires_grad_()
                        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
                            plain = model(x,ContinuousGeometry(u),message_chunk=chunk)
                            with ad.dual_level():
                                geom = _LayerContinuousGeometry(ad.make_dual(u,du),
                                    model.kernel_scales,chunk,reuse=True)
                                # Geometry-only and simultaneous shared
                                # bias directions must agree for a constant
                                # learned logit shift.
                                for replacements in ({},{name:ad.make_dual(
                                        params[name],torch.full_like(params[name],2.**100))
                                        for name in names}):
                                    out = functional_call(model,replacements,(x,geom),
                                                          {"message_chunk":chunk})
                                    p,t = ad.unpack_dual(out)
                                    torch.testing.assert_close(p,plain,rtol=0,atol=0)
                                    self.assertTrue(torch.isfinite(t).all())
                                    torch.testing.assert_close(t.float(),expected,
                                        rtol=.02 if amp else 3e-6,atol=0)
                                    again = functional_call(model,replacements,(x,geom),
                                                            {"message_chunk":chunk})
                                    torch.testing.assert_close(ad.unpack_dual(again).tangent,t,
                                                               rtol=0,atol=0)
                                with patch("rgformer.convolution._cgc_weighted_messages",
                                           side_effect=lambda b,d,r,m:_weighted_message_sum(
                                               _cgc_softmax_weights(b,d),m)):
                                    old = model(x,geom,message_chunk=chunk)
                                self.assertFalse(torch.isfinite(ad.unpack_dual(old).tangent).all())
                                geom.release_scale_geometry()
                            inputs = (u,*(params[name] for name in names))
                            got = torch.autograd.grad(p.float()[0,0,0,0],inputs)
                            want = torch.autograd.grad(plain.float()[0,0,0,0],inputs)
                            for a,z in zip(got,want):
                                torch.testing.assert_close(a,z,rtol=0,atol=0)

    def test_cgc_finite_distance_rounding_direction_exact_softmax(self):
        """EC-232: finite local rounding must not erase weak competition."""
        from torch.autograd import forward_ad as ad
        from rgformer.geometry import _spatial_squared_norm
        from rgformer.convolution import _cgc_geometry_softmax_weights
        tiny = 2.**-149
        huge = 2.**100
        # The third row has only one active coordinate per edge; its
        # product rounds away a nonzero low word, not a second axis.
        r0 = torch.tensor([[[1.,0.,0.],[1.,1.,0.]],
                           [[1.,0.,0.],[1.,1.,0.]],
                           [[1.,0.,0.],[1.+2.**-23,0.,0.]],
                           [[1.,0.,0.],[1.,1.,0.]],
                           [[1.,0.,0.],[1.,1.,0.]],
                           [[2.**-74,0.,0.],[0.,0.,0.]]])
        dr0 = torch.tensor([[[huge,0.,0.],[huge,.5,0.]],
                            [[huge,0.,0.],[huge,-.5,0.]],
                            [[huge,0.,0.],[(1.-2.**-23)*huge,0.,0.]],
                            [[huge,0.,0.],[huge,2*tiny,0.]],
                            [[huge,0.,0.],[huge,-2*tiny,0.]],
                            [[2.**-74,0.,0.],[0.,0.,0.]]])
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for grad_mode in (True,False):
                with self.subTest(device=device,grad=grad_mode), torch.set_grad_enabled(grad_mode):
                    r = r0[None].to(device).transpose(-1,-2).contiguous().transpose(-1,-2).requires_grad_(grad_mode)
                    dr = dr0[None].to(device).transpose(-1,-2).contiguous().transpose(-1,-2)
                    d = _spatial_squared_norm(r)
                    b = d.detach()[:,None].expand(-1,2,-1,-1).clone()
                    b[:,1,:,1] += .25
                    b.requires_grad_(grad_mode)
                    db = torch.full_like(b,huge)
                    plain = _cgc_softmax_weights(b,d)
                    with ad.dual_level():
                        R = ad.make_dual(r,dr)
                        D = _spatial_squared_norm(R)
                        dd = ad.unpack_dual(D).tangent
                        self.assertTrue(torch.isfinite(dd).all())
                        self.assertTrue(torch.equal(dd[:,:5,0],dd[:,:5,1]))
                        for B, direction in ((b,torch.zeros_like(b)),(ad.make_dual(b,db),db)):
                            old = ad.unpack_dual(_cgc_softmax_weights(B,D)).tangent
                            p,t = ad.unpack_dual(_cgc_geometry_softmax_weights(B,D,R))
                            torch.testing.assert_close(p,plain,rtol=0,atol=0)
                            self.assertTrue(torch.equal(old[0,0,:5],torch.zeros_like(old[0,0,:5])))
                            expected = []
                            for g in range(2):
                                for j in range(r.shape[1]):
                                    pp = list(map(Fraction.from_float,p[0,g,j].tolist()))
                                    gg = [Fraction.from_float(v)-2*sum(
                                        Fraction.from_float(a)*Fraction.from_float(z)
                                        for a,z in zip(rr,ddr))
                                        for v,rr,ddr in zip(direction[0,g,j].tolist(),
                                                           r[0,j].tolist(),dr[0,j].tolist())]
                                    mass, dot = sum(pp),sum(a*z for a,z in zip(pp,gg))
                                    expected.extend(_product_reference_bits(a*(mass*z-dot),-596)
                                                    for a,z in zip(pp,gg))
                            bits = torch.tensor(expected,dtype=torch.int32).reshape_as(p.cpu())
                            self.assertTrue(torch.equal(t.detach().cpu().view(torch.int32),bits))
                            self.assertEqual(t[0,0,0,0].item(),.25)
                            self.assertEqual(t[0,0,1,0].item(),-.25)
                    if grad_mode:
                        upstream = torch.linspace(-.5,.5,p.numel(),device=device).reshape_as(p)
                        for actual,wanted in zip(torch.autograd.grad(p,(r,b),upstream),
                                                torch.autograd.grad(plain,(r,b),upstream)):
                            torch.testing.assert_close(actual,wanted,rtol=0,atol=0)

            # Preserve ordinary, zero-geometry and genuinely nonfinite
            # source behavior, including mixed rows in one grouped call.
            r = torch.tensor([[[[0.,0.,0.],[1.,0.,0.]],
                               [[1.,0.,0.],[1.,0.,0.]],
                               [[1.,0.,0.],[1.,1.,0.]],
                               [[1.,0.,0.],[1.,1.,0.]]]],device=device)
            dr = torch.tensor([[[[0.,0.,0.],[.5,0.,0.]],
                                [[0.,1.,0.],[0.,2.,0.]],
                                [[huge,0.,0.],[huge,.5,0.]],
                                [[huge,0.,0.],[float("inf"),.5,0.]]]],device=device)
            b = torch.zeros(1,2,4,2,device=device)
            db = torch.zeros_like(b)
            db[:,0,2,1] = float("inf")
            b[:,1,2,1] = -float("inf")
            with torch.no_grad(), ad.dual_level():
                R = ad.make_dual(r,dr)
                D = _spatial_squared_norm(R)
                B = ad.make_dual(b,db)
                old = ad.unpack_dual(_cgc_softmax_weights(B,D)).tangent
                new = ad.unpack_dual(_cgc_geometry_softmax_weights(B,D,R)).tangent
                torch.testing.assert_close(new,old,rtol=0,atol=0,equal_nan=True)

            # Cross the 2048-lane scratch boundary with a finite common
            # local JVP and a weak geometric term only in the last key.
            width = 2051
            r = torch.ones(1,1,width,3,device=device)
            dr = torch.zeros_like(r)
            dr[...,0] = huge
            dr[..., -1,1] = .5
            b = torch.zeros(1,1,1,width,device=device)
            with torch.no_grad(), ad.dual_level():
                R = ad.make_dual(r,dr)
                D = _spatial_squared_norm(R)
                p,t = ad.unpack_dual(_cgc_geometry_softmax_weights(b,D,R))
                f = Fraction.from_float(p.flatten()[0].item())
                expected = torch.full((width,),_product_reference_bits(f*f,-596),dtype=torch.int32)
                expected[-1] = _product_reference_bits(-(width-1)*f*f,-596)
                self.assertTrue(torch.equal(t.cpu().flatten().view(torch.int32),expected))

    def test_cgc_finite_distance_rounding_direction_real_grouped_output(self):
        """EC-232: weak finite distance competition in actual cached CGC."""
        from torch.autograd import forward_ad as ad
        from rgformer.neighborhood import _LayerContinuousGeometry
        cfg = gc_config(bottleneck_dim=2,kernel_hidden_dims=[],
                        position_hidden_dims=[],scale_gate_hidden_dims=[],
                        activation="identity",dropout=0.)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            model = ContinuousGeometryConvolution(2,2,[1.,2.],cfg,[]).to(device).eval()
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
                model.source.weight.copy_(torch.eye(2,device=device))
                for scale in model.scales:
                    scale.kernel.last.bias.fill_(math.atanh(.5))
                    # The first feature identifies the two competitors;
                    # the query's own edge has exactly zero probability.
                    scale.weight.mlp.first.weight[0,0] = 128.
                    scale.weight.mlp.first.weight[0,2] = 128.
                model.out.weight[:,2:].copy_(torch.eye(2,device=device))
            x = torch.tensor([[[[0.,0.],[1.,1.],[1.,-1.]],
                               [[0.,0.],[1.,-.5],[1.,.25]]]],device=device)
            u0 = torch.tensor([[[0.,0.,0.],[1.,0.,0.],[1.,1.,0.]]],device=device)
            du = torch.tensor([[[0.,0.,0.],[2.**100,0.,0.],
                                [2.**100,.5,0.]]],device=device)
            # For the first query both surviving distance JVPs have a
            # common 2**101/r**2 part; their difference is 1/r**2.
            expected = torch.zeros_like(x[:,:,0])
            for radius in model.kernel_scales:
                p1 = 1/(1+math.exp(-1/radius**2))
                expected += .5*(x[:,:,1]-x[:,:,2])*(
                    p1*(1-p1)/radius**2/len(model.scales))
            modes = [False,True] if device=="cpu" or torch.cuda.is_bf16_supported() else [False]
            for amp in modes:
                for chunk in (1,3):
                    with self.subTest(device=device,bf16=amp,chunk=chunk):
                        u = u0.clone().requires_grad_()
                        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
                            plain = model(x,ContinuousGeometry(u),message_chunk=chunk)
                            with ad.dual_level():
                                geom = _LayerContinuousGeometry(ad.make_dual(u,du),
                                    model.kernel_scales,chunk,reuse=True)
                                p,t = ad.unpack_dual(model(x,geom,message_chunk=chunk))
                                torch.testing.assert_close(p,plain,rtol=0,atol=0)
                                self.assertTrue(torch.isfinite(t).all())
                                torch.testing.assert_close(t[:,:,0].float(),expected,
                                    rtol=.025 if amp else 3e-6,atol=1e-7)
                                repeated = model(x,geom,message_chunk=chunk)
                                torch.testing.assert_close(ad.unpack_dual(repeated).tangent,t,
                                                           rtol=0,atol=0)
                                # Bypass both later geometry and message repairs
                                # to reproduce the full pre-EC-232 boundary.
                                with patch("rgformer.convolution._cgc_weighted_messages",
                                           side_effect=lambda b,d,r,m:_weighted_message_sum(
                                               _cgc_softmax_weights(b,d),m)):
                                    old = ad.unpack_dual(model(x,geom,message_chunk=chunk)).tangent
                                self.assertTrue(torch.equal(old[:,:,0],torch.zeros_like(old[:,:,0])))
                                geom.release_scale_geometry()
                            inputs = (u,*(scale.weight.mlp.first.weight for scale in model.scales))
                            got = torch.autograd.grad(p.float()[0,0,0,1],inputs)
                            want = torch.autograd.grad(plain.float()[0,0,0,1],inputs)
                            for a,z in zip(got,want):
                                torch.testing.assert_close(a,z,rtol=0,atol=0)

    def test_cgc_wide_weight_direction_exact_message_sum(self):
        """EC-233: exact contraction before the exposed probability JVP rounds."""
        from torch.autograd import forward_ad as ad
        from rgformer.geometry import _spatial_squared_norm
        from rgformer.convolution import (_cgc_geometry_softmax_weights,
                                          _cgc_weighted_messages)
        tiny = 2.**-149
        # Wide competing score directions; one probability group remains
        # ordinary and one row has genuinely nonfinite source geometry.
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for width, channels in ((2, 10), (2051, 17)):
                with self.subTest(device=device, width=width, channels=channels):
                    r = torch.zeros(1,3,width,3,device=device)
                    r[...,0,0], r[..., -1,0] = 4., -4.
                    dr = torch.zeros_like(r)
                    dr[...,0,0] = dr[...,-1,0] = 2.**127
                    dr[:,1] = 0.
                    dr[:,2,0,0] = float("inf")
                    b = torch.full((1,2,3,width),-200.,device=device)
                    b[...,0] = b[...,-1] = 0.
                    # This group is not a wide-weight repair candidate.
                    b[:,1,:,-1] = -4.
                    db = torch.zeros_like(b)
                    db[...,0] = 2.**127
                    m = torch.zeros(1,2,3,width,channels,device=device)
                    dm = torch.zeros_like(m)
                    pairs = [[.125,-.125],[.125,.125],[1.,-1.],[tiny,0.],
                             [0.,0.],[.0625,-.0625],[0.,0.],[0.,0.],
                             [float("nan"),0.],[0.,0.]]
                    for c,(a,z) in enumerate(pairs):
                        m[...,0,c], m[...,-1,c] = a,z
                    dm[...,0,5] = dm[...,-1,5] = 2.**126
                    dm[...,0,6] = tiny
                    dm[...,0,7] = -tiny
                    dm[...,0,9] = float("inf")
                    if channels > 10:
                        m[...,0,-1], m[...,-1,-1] = -.25,.125
                        dm[...,0,-1] = tiny
                    # Restore a noncontiguous layout without changing values.
                    r = r.transpose(-1,-2).contiguous().transpose(-1,-2)
                    dr = dr.transpose(-1,-2).contiguous().transpose(-1,-2)
                    m = m.transpose(-1,-2).contiguous().transpose(-1,-2)
                    dm = dm.transpose(-1,-2).contiguous().transpose(-1,-2)
                    # For the large scratch case just exercise no_grad;
                    # small cases also check original live reverse graph.
                    modes = (True,False) if width==2 else (False,)
                    for grad_mode in modes:
                        with torch.set_grad_enabled(grad_mode):
                            R0 = r.detach().requires_grad_(grad_mode)
                            B0 = b.detach().requires_grad_(grad_mode)
                            # Independent message gradients are checked on
                            # finite channels; nonfinite channels stay isolated.
                            M0 = m.detach().requires_grad_(grad_mode)
                            plain = _weighted_message_sum(
                                _cgc_geometry_softmax_weights(B0,_spatial_squared_norm(R0),R0),M0)
                            for both in (False,True):
                                with ad.dual_level():
                                    R = ad.make_dual(R0,dr)
                                    B = ad.make_dual(B0,db) if both else B0
                                    M = ad.make_dual(M0,dm) if both else M0
                                    D = _spatial_squared_norm(R)
                                    p, dp = ad.unpack_dual(_cgc_geometry_softmax_weights(B,D,R))
                                    old = ad.unpack_dual(_weighted_message_sum(
                                        _cgc_geometry_softmax_weights(B,D,R),M)).tangent
                                    out,t = ad.unpack_dual(_cgc_weighted_messages(B,D,R,M))
                                    torch.testing.assert_close(out,plain,rtol=0,atol=0,equal_nan=True)
                                    self.assertTrue(torch.isinf(dp[0,0,0,0]))
                                    self.assertFalse(torch.isfinite(old[0,0,0,0]))
                                    # Reference uses actual stored probability,
                                    # not a separately recomputed softmax.
                                    pp = list(map(Fraction.from_float,p[0,0,0].tolist()))
                                    gg = [Fraction.from_float(d)-2*sum(
                                        Fraction.from_float(a)*Fraction.from_float(z)
                                        for a,z in zip(rr,dd))
                                        for d,rr,dd in zip(
                                            (db if both else torch.zeros_like(db))[0,0,0].tolist(),
                                            r[0,0].tolist(),dr[0,0].tolist())]
                                    mass, dot = sum(pp),sum(a*z for a,z in zip(pp,gg))
                                    dw = [a*(mass*z-dot) for a,z in zip(pp,gg)]
                                    for c in range(channels):
                                        if c==8 or (both and c==9):
                                            torch.testing.assert_close(t[0,0,0,c],old[0,0,0,c],
                                                rtol=0,atol=0,equal_nan=True)
                                            continue
                                        mm = list(map(Fraction.from_float,m[0,0,0,:,c].tolist()))
                                        ddm = list(map(Fraction.from_float,dm[0,0,0,:,c].tolist())) if both else [0]*width
                                        expected = sum(a*z for a,z in zip(dw,mm))+sum(a*z for a,z in zip(pp,ddm))
                                        bits = _product_reference_bits(expected,-745)
                                        self.assertEqual(t[0,0,0,c].detach().cpu().view(torch.int32).item(),bits)
                                    torch.testing.assert_close(t[:,1],old[:,1],rtol=0,atol=0,equal_nan=True)
                                    torch.testing.assert_close(t[:,:,1:],old[:,:,1:],rtol=0,atol=0,equal_nan=True)
                            if grad_mode:
                                # NaN message sources can contaminate a
                                # reverse reduction even under zero upstream.
                                # Compare the complete native graph including
                                # its nonfinite pattern, not finiteize it.
                                g = torch.zeros_like(out)
                                g[0,0,0,0] = .5
                                actual = torch.autograd.grad(out,(R0,B0,M0),g)
                                wanted = torch.autograd.grad(plain,(R0,B0,M0),g)
                                for a,z in zip(actual,wanted):
                                    torch.testing.assert_close(a,z,rtol=0,atol=0,equal_nan=True)

    def test_cgc_wide_weight_direction_real_grouped_output(self):
        """EC-233: a real two-scale CGC retains finite message directions."""
        from torch.autograd import forward_ad as ad
        from rgformer.neighborhood import _LayerContinuousGeometry
        from rgformer.convolution import _cgc_geometry_softmax_weights
        cfg = gc_config(bottleneck_dim=2,kernel_hidden_dims=[],
                        position_hidden_dims=[],scale_gate_hidden_dims=[],
                        activation="identity",dropout=0.)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            model = ContinuousGeometryConvolution(2,2,[1.,2.],cfg,[]).to(device).eval()
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
                model.source.weight.copy_(torch.eye(2,device=device))
                for scale in model.scales:
                    scale.kernel.last.bias.fill_(math.atanh(.5))
                    scale.weight.mlp.first.weight[0,0] = 128.
                    scale.weight.mlp.first.weight[0,2] = 128.
                model.out.weight[:,2:].copy_(torch.eye(2,device=device))
            x = torch.tensor([[[[0.,0.],[1.,.25],[1.,-.25]],
                               [[0.,0.],[1.,-.125],[1.,.25]]]],device=device)
            u0 = torch.tensor([[[0.,0.,0.],[4.,0.,0.],[-4.,0.,0.]]],device=device)
            du = torch.tensor([[[0.,0.,0.],[2.**127,0.,0.],
                                [2.**127,0.,0.]]],device=device)
            # For query 0, the two surviving edges have p=1/2 and
            # opposite g=+/-2**130/radius**2. Channel 0 is constant;
            # channel 1 has a smaller, finite weighted contraction.
            expected = torch.zeros_like(x)
            coefficient = sum(-2.**127/(radius**2) for radius in model.kernel_scales)/len(model.scales)
            expected[:,:,0] = (2*(x[:,:,1]-x[:,:,2]))*coefficient
            modes = [False,True] if device=="cpu" or torch.cuda.is_bf16_supported() else [False]
            for amp in modes:
                for chunk in (1,3):
                    with self.subTest(device=device,bf16=amp,chunk=chunk):
                        u = u0.clone().requires_grad_()
                        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
                            plain = model(x,ContinuousGeometry(u),message_chunk=chunk)
                            with ad.dual_level():
                                geom = _LayerContinuousGeometry(ad.make_dual(u,du),
                                    model.kernel_scales,chunk,reuse=True)
                                p,t = ad.unpack_dual(model(x,geom,message_chunk=chunk))
                                torch.testing.assert_close(p,plain,rtol=0,atol=0)
                                self.assertTrue(torch.isfinite(t).all())
                                torch.testing.assert_close(t.float(),expected,
                                    rtol=.02 if amp else 3e-6,atol=0)
                                repeated = model(x,geom,message_chunk=chunk)
                                torch.testing.assert_close(ad.unpack_dual(repeated).tangent,t,rtol=0,atol=0)
                                # Exact EC-232 production boundary as counterfactual.
                                with patch("rgformer.convolution._cgc_weighted_messages",
                                           side_effect=lambda b,d,r,m:_weighted_message_sum(
                                               _cgc_geometry_softmax_weights(b,d,r),m)):
                                    old = ad.unpack_dual(model(x,geom,message_chunk=chunk)).tangent
                                self.assertFalse(torch.isfinite(old[:,:,0]).all())
                                geom.release_scale_geometry()
                            inputs = (u,*(scale.weight.mlp.first.weight for scale in model.scales))
                            got = torch.autograd.grad(p.float()[0,0,0,1],inputs)
                            want = torch.autograd.grad(plain.float()[0,0,0,1],inputs)
                            for a,z in zip(got,want):
                                torch.testing.assert_close(a,z,rtol=0,atol=0)
                                self.assertTrue(torch.isfinite(a).all())

    def test_cgc_tiny_weight_direction_exact_message_sum(self):
        """EC-234: retain subnormal/zero weight JVP low words in the contraction."""
        from torch.autograd import forward_ad as ad
        from rgformer.geometry import _spatial_squared_norm
        from rgformer.convolution import (_cgc_geometry_softmax_weights,
                                          _cgc_weighted_messages)
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for width, channels in ((2, 8), (2051, 17)):
                with self.subTest(device=device, width=width, channels=channels):
                    r = torch.zeros(1,5,width,3,device=device)
                    r[...,0,0], r[...,-1,0] = .125,-.125
                    dr = torch.zeros_like(r)
                    dr[:,0,0,0] = dr[:,0,-1,0] = 4*tiny
                    dr[:,2,0,0] = float("inf")
                    dr[:,4,0,0] = 4*tiny
                    b = torch.full((1,2,5,width),-200.,device=device)
                    b[...,0] = b[...,-1] = 0.
                    b[:,:,4,-1] = -200.  # A single supported key.
                    db = torch.zeros_like(b)
                    db[:,0,0,0], db[:,0,0,-1] = tiny,-tiny
                    db[:,1,0,0], db[:,1,0,-1] = 3*tiny,-3*tiny
                    db[:,:,1,0], db[:,:,1,-1] = 1.,-1.
                    m = torch.zeros(1,2,5,width,channels,device=device)
                    dm = torch.zeros_like(m)
                    pairs = [(2.**100,-2.**100),(2.**100,2.**100),
                             (1.,-1.),(1.,0.),(-1.,0.),
                             (2.**100,-2.**100),(0.,0.),(1.,0.)]
                    for c,(a,z) in enumerate(pairs):
                        m[...,0,c],m[...,-1,c] = a,z
                    # The two analytic branches cancel exactly in one mode,
                    # and leave a signed residual in another.
                    dm[...,0,5] = dm[...,-1,5] = -2.**-49
                    dm[...,0,6] = tiny
                    dm[...,0,7] = float("inf")
                    if channels > 8:
                        m[...,0,-1],m[...,-1,-1] = 2.**100,0.
                    r,dr,m,dm = [a.transpose(-1,-2).contiguous().transpose(-1,-2)
                                 for a in (r,dr,m,dm)]
                    modes = (True,False) if width==2 else (False,)
                    for grad_mode in modes:
                        with torch.set_grad_enabled(grad_mode):
                            R0 = r.detach().requires_grad_(grad_mode)
                            B0 = b.detach().requires_grad_(grad_mode)
                            M0 = m.detach().requires_grad_(grad_mode)
                            plain = _weighted_message_sum(
                                _cgc_geometry_softmax_weights(B0,_spatial_squared_norm(R0),R0),M0)
                            for geometry_dual,bias_dual,message_dual in (
                                    (False,True,False),(True,False,False),
                                    (True,True,True),(False,True,True)):
                                with ad.dual_level():
                                    R = ad.make_dual(R0,dr) if geometry_dual else R0
                                    B = ad.make_dual(B0,db) if bias_dual else B0
                                    M = ad.make_dual(M0,dm) if message_dual else M0
                                    D = _spatial_squared_norm(R)
                                    w = _cgc_geometry_softmax_weights(B,D,R)
                                    pp,dp = ad.unpack_dual(w)
                                    _,old = ad.unpack_dual(_weighted_message_sum(w,M))
                                    out,t = ad.unpack_dual(_cgc_weighted_messages(B,D,R,M))
                                    torch.testing.assert_close(out,plain,rtol=0,atol=0)
                                    for group in range(2):
                                        probs = list(map(Fraction.from_float,pp[0,group,0].tolist()))
                                        gg = [Fraction.from_float(d)-2*sum(
                                            Fraction.from_float(a)*Fraction.from_float(z)
                                            for a,z in zip(rr,dd))
                                            for d,rr,dd in zip(
                                                (db if bias_dual else torch.zeros_like(db))[0,group,0].tolist(),
                                                r[0,0].tolist(),
                                                (dr if geometry_dual else torch.zeros_like(dr))[0,0].tolist())]
                                        mass,dot = sum(probs),sum(a*z for a,z in zip(probs,gg))
                                        dw = [a*(mass*z-dot) for a,z in zip(probs,gg)]
                                        for c in range(channels):
                                            if message_dual and c==7:
                                                torch.testing.assert_close(t[0,group,0,c],old[0,group,0,c],
                                                                           rtol=0,atol=0,equal_nan=True)
                                                continue
                                            mm = list(map(Fraction.from_float,m[0,group,0,:,c].tolist()))
                                            ddm = list(map(Fraction.from_float,dm[0,group,0,:,c].tolist())) if message_dual else [0]*width
                                            expected = sum(a*z for a,z in zip(dw,mm))+sum(a*z for a,z in zip(probs,ddm))
                                            bits = _product_reference_bits(expected,-745)
                                            self.assertEqual(t[0,group,0,c].detach().cpu().view(torch.int32).item(),bits)
                                    if not geometry_dual and bias_dual and not message_dual:
                                        self.assertEqual(dp[0,0,0,0].item(),0.)
                                        self.assertEqual(old[0,0,0,0].item(),0.)
                                        self.assertEqual(t[0,0,0,0].item(),2.**-49)
                                        # A nonzero subnormal exposed direction
                                        # already rounded away its half-ULP.
                                        self.assertEqual(dp[0,1,0,0].item(),2*tiny)
                                        self.assertNotEqual(t[0,1,0,0].item(),old[0,1,0,0].item())
                                    torch.testing.assert_close(t[:,:,1:],old[:,:,1:],rtol=0,atol=0,equal_nan=True)
                            if grad_mode:
                                upstream = torch.zeros_like(out)
                                upstream[0,0,0,0] = .5
                                got = torch.autograd.grad(out,(R0,B0,M0),upstream)
                                want = torch.autograd.grad(plain,(R0,B0,M0),upstream)
                                for a,z in zip(got,want):
                                    torch.testing.assert_close(a,z,rtol=0,atol=0,equal_nan=True)

    def test_cgc_tiny_weight_direction_real_grouped_output(self):
        """EC-234: actual multi-scale CGC amplifies a hidden weight direction."""
        from torch.autograd import forward_ad as ad
        from rgformer.neighborhood import _LayerContinuousGeometry
        from rgformer.convolution import _cgc_geometry_softmax_weights
        cfg = gc_config(bottleneck_dim=2,kernel_hidden_dims=[],
                        position_hidden_dims=[],scale_gate_hidden_dims=[],
                        activation="identity",dropout=0.)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            model = ContinuousGeometryConvolution(2,2,[1.,2.],cfg,[]).to(device).eval()
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
                model.source.weight.copy_(torch.eye(2,device=device))
                for scale in model.scales:
                    scale.kernel.last.bias.fill_(math.atanh(.5))
                    scale.weight.mlp.first.weight[0,0] = 128.
                    scale.weight.mlp.first.weight[0,2] = 128.
                model.out.weight[:,2:].copy_(torch.eye(2,device=device))
            x = torch.tensor([[[[0.,0.],[1.,2.**60],[1.,-2.**60]],
                               [[0.,0.],[1.,-2.**59],[1.,2.**60]]]],device=device)
            u0 = torch.tensor([[[0.,0.,0.],[.125,0.,0.],[-.125,0.,0.]]],device=device)
            tiny = 2.**-149
            du = torch.tensor([[[0.,0.,0.],[4*tiny,0.,0.],
                                [4*tiny,0.,0.]]],device=device)
            # On query 0 the self edge has stored zero probability.
            # The two other edges have p=.5, g=+/-tiny/radius**2,
            # kernel=.5 and uniform scale weights. Both exposed
            # weight derivatives round to zero, but their products do not.
            expected = (-5*tiny/32*(x[:,:,1]-x[:,:,2]).double()).float()
            modes = [False,True] if device=="cpu" or torch.cuda.is_bf16_supported() else [False]
            for amp in modes:
                for chunk in (1,3):
                    with self.subTest(device=device,bf16=amp,chunk=chunk):
                        u = u0.clone().requires_grad_()
                        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
                            plain = model(x,ContinuousGeometry(u),message_chunk=chunk)
                            with ad.dual_level():
                                geom = _LayerContinuousGeometry(ad.make_dual(u,du),
                                    model.kernel_scales,chunk,reuse=True)
                                primal,tangent = ad.unpack_dual(model(x,geom,message_chunk=chunk))
                                torch.testing.assert_close(primal,plain,rtol=0,atol=0)
                                self.assertTrue(torch.isfinite(tangent).all())
                                torch.testing.assert_close(tangent[:,:,0].float(),expected,
                                    rtol=.02 if amp else 3e-6,atol=0)
                                repeated = model(x,geom,message_chunk=chunk)
                                torch.testing.assert_close(ad.unpack_dual(repeated).tangent,tangent,rtol=0,atol=0)
                                with patch("rgformer.convolution._cgc_weighted_messages",
                                    side_effect=lambda b,d,r,m:_weighted_message_sum(
                                        _cgc_geometry_softmax_weights(b,d,r),m)):
                                    old = ad.unpack_dual(model(x,geom,message_chunk=chunk)).tangent
                                self.assertTrue((old[:,:,0]==0).all())
                                geom.release_scale_geometry()
                            inputs = (u,*(scale.weight.mlp.first.weight for scale in model.scales))
                            got = torch.autograd.grad(primal.float()[0,0,0,1],inputs)
                            want = torch.autograd.grad(plain.float()[0,0,0,1],inputs)
                            for a,z in zip(got,want):
                                torch.testing.assert_close(a,z,rtol=0,atol=0)
                                self.assertTrue(torch.isfinite(a).all())

    def test_scale_gate_direction_exact_message_fusion(self):
        """EC-237: contract the gate direction before FP32 weight rounding."""
        from torch.autograd import forward_ad as ad
        from rgformer.convolution import _scale_gate_weighted_messages

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for masked in (False, True):
                # Two supported scales on the first four rows. A third
                # scale is explicitly masked or saturated to probability 0.
                g = torch.zeros(2, 8, 3, device=device)
                g[..., 2] = -200.
                dg = torch.zeros_like(g)
                m = torch.zeros(2, 8, 3, 17, device=device)
                dm = torch.zeros_like(m)
                valid = torch.ones(1, 8, 3, dtype=torch.bool, device=device)
                valid[..., 2] = False
                valid[:, 4, 1] = False
                valid[:, 5] = False
                g[:, 4, 1] = -200.
                if masked:
                    g[..., 2] = float("nan")
                    dg[..., 2] = float("inf")
                    g[:, 5] = float("nan")
                    dg[:, 5] = float("nan")
                else:
                    # Without a mask, make the same row a single-support row.
                    g[:, 5, 1:] = -200.
                maxval = torch.finfo(torch.float32).max
                for group, sign in enumerate((1., -1.)):
                    dg[group, 0, :2] = torch.tensor([sign, sign*2.**-25], device=device)
                    dg[group, 1, 0] = sign*2.**-149
                    dg[group, 2, :2] = torch.tensor([2*sign, -sign*2.**-23], device=device)
                    dg[group, 3, :2] = dg[group, 0, :2]
                    dg[group, 4, 0] = 1.
                    dg[group, 6, 0] = float("inf")
                    dg[group, 7, 0] = 1.
                    for channel in (0, 16):
                        m[group, 0, :2, channel] = torch.tensor([1., -1.], device=device)
                        dm[group, 0, :2, channel] = -.5*sign
                        m[group, 1, :2, channel] = torch.tensor([2.**100, -2.**100], device=device)
                        m[group, 2, :2, channel] = torch.tensor([maxval, -maxval], device=device)
                        m[group, 3, 0, channel] = 6*2.**-149
                        m[group, 4:8, 0, channel] = 1.
                    # Constant messages, and a genuinely invalid channel.
                    m[group, :4, :2, 1] = 1.
                    m[group, 0, 0, 2] = 1.
                    dm[group, 0, 0, 2] = float("inf")
                # Noncontiguous feature banks; the channel 16 case crosses
                # the existing 16-channel integer scratch block.
                m, dm = [a.transpose(-1, -2).contiguous().transpose(-1, -2)
                         for a in (m, dm)]
                for grad_mode in (True, False):
                    with self.subTest(device=device, masked=masked, grad=grad_mode):
                        with torch.set_grad_enabled(grad_mode):
                            G0 = g.clone().requires_grad_(grad_mode)
                            M0 = m.clone().requires_grad_(grad_mode)
                            def probabilities(a):
                                return masked_softmax(a, valid) if masked else fp32_softmax(a)
                            plain = _weighted_message_sum(probabilities(G0), M0)
                            with ad.dual_level():
                                G, M = ad.make_dual(G0, dg), ad.make_dual(M0, dm)
                                w = probabilities(G)
                                p, dp = ad.unpack_dual(w)
                                _, old = ad.unpack_dual(_weighted_message_sum(w, M))
                                primal, actual = ad.unpack_dual(_scale_gate_weighted_messages(
                                    G, w, M, valid=valid if masked else None))
                                torch.testing.assert_close(primal, plain, rtol=0, atol=0,
                                                           equal_nan=True)
                                for group in range(2):
                                    for row in range(4):
                                        prob = list(map(Fraction.from_float, p[group,row].tolist()))
                                        raw = dg[group,row].tolist()
                                        direction = [Fraction.from_float(z) if a else Fraction(0)
                                                     for a,z in zip(prob,raw)]
                                        mass = sum(prob)
                                        dot = sum(a*z for a,z in zip(prob,direction))
                                        dp_exact = [a*(mass*z-dot) for a,z in zip(prob,direction)]
                                        for channel in (0, 1, 16):
                                            msg = list(map(Fraction.from_float, m[group,row,:,channel].tolist()))
                                            dmsg = list(map(Fraction.from_float, dm[group,row,:,channel].tolist()))
                                            expected = (sum(a*z for a,z in zip(dp_exact,msg))
                                                        +sum(a*z for a,z in zip(prob,dmsg)))
                                            bits = _product_reference_bits(expected,-596)
                                            self.assertEqual(actual[group,row,channel].detach().cpu()
                                                             .view(torch.int32).item(), bits,
                                                             (group,row,channel))
                                if device == "cpu":
                                    self.assertEqual(old[0,0,0].item(), 0.)
                                    self.assertEqual(old[0,1,0].item(), 0.)
                                    self.assertEqual(old[0,2,0].item(), maxval)
                                    self.assertEqual(old[0,3,0].view(torch.int32).item(), 2)
                                torch.testing.assert_close(actual[:,0,2], old[:,0,2],
                                                           rtol=0,atol=0,equal_nan=True)
                                torch.testing.assert_close(actual[:,4:],old[:,4:],
                                                           rtol=0,atol=0,equal_nan=True)
                            if grad_mode:
                                upstream = torch.zeros_like(primal)
                                upstream[:,7,0] = .5
                                got = torch.autograd.grad(primal,(G0,M0),upstream)
                                want = torch.autograd.grad(plain,(G0,M0),upstream)
                                for a,z in zip(got,want):
                                    torch.testing.assert_close(a,z,rtol=0,atol=0,equal_nan=True)

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            g = torch.zeros(1, 3, device=device)
            # Construct the least subnormal by its storage word.
            dg = torch.tensor([[1,0,0]], dtype=torch.int32, device=device).view(torch.float32)
            m = torch.tensor([[[2.**100],[-2.**100],[0.]]],device=device)
            with torch.no_grad(), ad.dual_level():
                G = ad.make_dual(g,dg)
                w = fp32_softmax(G)
                p = ad.unpack_dual(w).primal
                actual = ad.unpack_dual(_scale_gate_weighted_messages(G,w,m)).tangent
                prob = list(map(Fraction.from_float,p[0].tolist()))
                mass = sum(prob)
                self.assertNotEqual(mass,1)
                direction = list(map(Fraction.from_float,dg[0].tolist()))
                dot = sum(a*z for a,z in zip(prob,direction))
                msg = list(map(Fraction.from_float,m[0,:,0].tolist()))
                expected = sum(a*(mass*z-dot)*v for a,z,v in zip(prob,direction,msg))
                self.assertEqual(actual[0,0].cpu().view(torch.int32).item(),
                                 _product_reference_bits(expected,-596))

    def test_joint_softmax_contraction_sum_exact_direction(self):
        """EC-239: two independently rounded contractions lose the joint tail."""
        from torch.autograd import forward_ad as ad
        from rgformer._softmax_contraction import (
            joint_softmax_contraction_sum, softmax_weighted_sum)

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            g = torch.zeros(2, 8, 3, device=device)
            g[:, :6, 2] = -200.
            g[:, 7, 1:] = -200.
            h = g.clone()
            h[:, 6, 2] = -200.
            h[:, 7, 1] = 0.
            da, db = torch.zeros_like(g), torch.zeros_like(h)
            a = torch.zeros(2, 8, 3, 17, device=device)
            b = torch.zeros_like(a)
            dma, dmb = torch.zeros_like(a), torch.zeros_like(b)
            for group, sign in enumerate((1., -1.)):
                da[group, 0, :2] = torch.tensor([sign, sign*2.**-25], device=device)
                db[group, 0, 0] = sign
                for row in (1, 3):
                    da[group, row, :2] = torch.tensor([sign*2.**127, -sign*2.**127], device=device)
                    db[group, row] = da[group, row]
                da[group, 4, 0] = sign
                db[group, 4, 0] = float("inf")
                da[group, 5, 0] = sign
                db[group, 5, 0] = sign
                da[group, 6] = torch.tensor([sign, sign*2.**-25, 0.], device=device)
                db[group, 6, 0] = sign
                for channel in (0, 16):
                    a[group, 0, :2, channel] = torch.tensor([1., -1.], device=device)
                    b[group, 0, :, channel] = -a[group, 0, :, channel]
                    a[group, 1, :2, channel] = torch.tensor([8., -8.], device=device)
                    b[group, 1, :, channel] = -a[group, 1, :, channel]
                    dmb[group, 1, :2, channel] = sign
                    # Each direct half of a minimum subnormal rounds to zero.
                    dma[group, 2, 0, channel] = sign*2.**-149
                    dmb[group, 2, 0, channel] = sign*2.**-149
                    a[group, 3, :, channel] = a[group, 1, :, channel]
                    b[group, 3, :, channel] = a[group, 3, :, channel]
                    a[group, 4:6, 0, channel] = 2.
                    b[group, 4:6, 0, channel] = 2.
                    a[group, 6, :2, channel] = torch.tensor([1., -1.], device=device)
                    b[group, 6, :2, channel] = torch.tensor([-2./3., 2./3.], device=device)
                    dmb[group, 6, 0, channel] = sign*2.**-28
                    dma[group, 7, 0, channel] = sign
                    dmb[group, 7, :2, channel] = -sign
                # Nonfinite message isolated from other output channels.
                a[group, 0, 0, 1] = float("nan")
                b[group, 0, 0, 1] = 1.
            a, b, dma, dmb = [x.transpose(-1, -2).contiguous().transpose(-1, -2)
                              for x in (a, b, dma, dmb)]
            valid = torch.ones(2, 8, 17, dtype=torch.bool, device=device)
            valid[:, 0, 15] = False
            for grad_mode in (True, False):
                with self.subTest(device=device, grad=grad_mode), torch.set_grad_enabled(grad_mode):
                    ga, gb, ma, mb = [x.clone().requires_grad_(grad_mode) for x in (g, h, a, b)]
                    plain = (softmax_weighted_sum(ga, fp32_softmax(ga), ma)
                             + softmax_weighted_sum(gb, fp32_softmax(gb), mb))
                    with ad.dual_level():
                        G = ad.make_dual(ga, da)
                        H = ad.make_dual(gb, db)
                        A = ad.make_dual(ma, dma)
                        B = ad.make_dual(mb, dmb)
                        p, q = fp32_softmax(G), fp32_softmax(H)
                        self.assertNotEqual(
                            sum(map(Fraction.from_float, ad.unpack_dual(p).primal[0,6].tolist())),
                            sum(map(Fraction.from_float, ad.unpack_dual(q).primal[0,6].tolist())))
                        old = ad.unpack_dual(softmax_weighted_sum(G, p, A)
                                             + softmax_weighted_sum(H, q, B)).tangent
                        primal, actual = ad.unpack_dual(joint_softmax_contraction_sum(
                            G, p, A, H, q, B, valid=valid))
                        torch.testing.assert_close(primal, plain, rtol=0, atol=0, equal_nan=True)
                        for group in range(2):
                            for row in (0, 1, 2, 3, 5, 6, 7):
                                for channel in (0, 16):
                                    expected = Fraction(0)
                                    for prob, dlog, msg, dmsg in (
                                            (p, da, a, dma), (q, db, b, dmb)):
                                        pp = list(map(Fraction.from_float,
                                                      ad.unpack_dual(prob).primal[group,row].tolist()))
                                        gg = list(map(Fraction.from_float, dlog[group,row].tolist()))
                                        mm = list(map(Fraction.from_float, msg[group,row,:,channel].tolist()))
                                        dd = list(map(Fraction.from_float, dmsg[group,row,:,channel].tolist()))
                                        mass = sum(pp)
                                        dot = sum(x*y for x,y in zip(pp, gg))
                                        expected += sum(x*((mass*y-dot)*m+d)
                                                        for x,y,m,d in zip(pp, gg, mm, dd))
                                    bits = _product_reference_bits(expected, -596)
                                    self.assertEqual(actual[group,row,channel].detach().cpu()
                                                     .view(torch.int32).item(), bits,
                                                     (group, row, channel))
                        if device == "cpu":
                            self.assertEqual(old[0,0,0].item(), 0.)
                            self.assertTrue(torch.isnan(old[0,1,0]))
                            self.assertEqual(old[0,2,0].item(), 0.)
                        torch.testing.assert_close(actual[:,4], old[:,4], rtol=0, atol=0, equal_nan=True)
                        torch.testing.assert_close(actual[:,0,1], old[:,0,1],
                                                   rtol=0, atol=0, equal_nan=True)
                    if grad_mode:
                        upstream = torch.zeros_like(primal)
                        upstream[:,5,0] = .5
                        got = torch.autograd.grad(primal, (ga, gb, ma, mb), upstream)
                        want = torch.autograd.grad(plain, (ga, gb, ma, mb), upstream)
                        for x, y in zip(got, want):
                            torch.testing.assert_close(x, y, rtol=0, atol=0, equal_nan=True)

    def test_scale_gate_direction_real_gc_cgc(self):
        """EC-237: the actual learned gate reaches both convolution outputs."""
        from torch.autograd import forward_ad as ad
        from torch.func import functional_call

        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        activation="identity", dropout=0., radius_factor=3.,
                        use_eigenvalues=False, include_unweighted_mean=True)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False, True] if device=="cpu" or torch.cuda.is_bf16_supported() else [False]
            for is_gc in (False, True):
                model = (GeometryConvolution(2,2,[1,2],cfg) if is_gc else
                         ContinuousGeometryConvolution(2,2,[1.,2.],cfg,[])).to(device).eval()
                with torch.no_grad():
                    for param in model.parameters():
                        param.zero_()
                    for i,scale in enumerate(model.scales):
                        scale.position.last.bias[0] = 1. if i==0 else -1.
                    # Use one real neighbor on both GC scales, so their
                    # normalized magnitudes agree but retain the GC EPS.
                    # Route the mean and normalized fusion separately.
                    model.out.weight[0,6 if is_gc else 2] = 1.
                    if is_gc:
                        model.out.weight[1,2] = 1.
                xyz = torch.zeros(2,3,3,device=device)
                valid = torch.tensor([[True,False,False],[False,False,False]],device=device)
                x = torch.zeros(2,2,3,2,device=device)
                if is_gc:
                    geo = Neighborhood.same_set(xyz,valid,max_neighbors=2,query_chunk=1)
                else:
                    geo = ContinuousGeometry(xyz)
                params = dict(model.named_parameters())
                # Resolve module aliases through the actual named parameters:
                # MLP.last is a property, not necessarily the registered name.
                gate = model.scale_gate.last.bias
                pos0, pos1 = (sc.position.last.bias for sc in model.scales)
                keys = [next(n for n,p in params.items() if p is param)
                        for param in (gate,pos0,pos1)]
                dirs = [torch.tensor([1.,2.**-25],device=device),
                        torch.tensor([-.5,0.],device=device),
                        torch.tensor([-.5,0.],device=device)]
                for amp in modes:
                    for chunk in (1,3):
                        with self.subTest(device=device,gc=is_gc,bf16=amp,chunk=chunk):
                            with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
                                plain = model(x,geo,message_chunk=chunk)
                                with ad.dual_level():
                                    replacements = {k:ad.make_dual(params[k],d)
                                                    for k,d in zip(keys,dirs)}
                                    primal, actual = ad.unpack_dual(functional_call(
                                        model,replacements,(x,geo),{"message_chunk":chunk}))
                                    with patch("rgformer.convolution._scale_gate_weighted_messages",
                                               side_effect=lambda logits,w,m,**kw:_weighted_message_sum(w,m)):
                                        _, old = ad.unpack_dual(functional_call(
                                            model,replacements,(x,geo),{"message_chunk":chunk}))
                                    torch.testing.assert_close(primal,plain,rtol=0,atol=0)
                                    expected = torch.zeros_like(actual)
                                    if is_gc:
                                        expected[0,:,0,0] = -2.**-26
                                        norm = .5 / (torch.tensor(.5,device=device) + EPS)
                                        expected[0,:,0,1] = norm * (-2.**-26)
                                    else:
                                        expected[...,0] = -2.**-26
                                    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                                    self.assertEqual(old.count_nonzero().item(),0)
                                inputs = tuple(params[k] for k in keys)
                                got = torch.autograd.grad(primal[0,0,0].float().sum(),inputs)
                                want = torch.autograd.grad(plain[0,0,0].float().sum(),inputs)
                                for a,z in zip(got,want):
                                    self.assertTrue(torch.isfinite(a).all())
                                    torch.testing.assert_close(a,z,rtol=0,atol=0)

    def test_cgc_normal_weight_direction_message_range_boundaries(self):
        """EC-236: a normal dp's tail can cross either FP32 range boundary."""
        from torch.autograd import forward_ad as ad
        from rgformer.geometry import _spatial_squared_norm
        from rgformer.convolution import (_cgc_geometry_softmax_weights,
                                          _cgc_weighted_messages)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                unit, tiny = 2.**-149, 2.**-126
                limit = torch.finfo(torch.float32).max
                r = torch.zeros(1,7,3,3,device=device)
                b = torch.zeros(1,2,7,3,device=device)
                b[...,1] = -200.
                db = torch.zeros_like(b)
                m = torch.zeros(1,2,7,3,17,device=device)
                dm = torch.zeros_like(m)
                # The first two cases use entirely NORMAL nonzero factors;
                # the third reads a stored subnormal message, not a
                # subnormal dp. The fourth straddles the first normal word.
                cases = ((2.**-22,2.**-47,3*tiny,0.),
                         (2.**-22,-2.**-46,5*tiny,0.),
                         (1.,2.**-25,6*unit,0.),
                         (2.,2.**-24,(2**24-1)*unit,0.),
                         (2.,-2.**-23,limit,-limit))
                for g,sign in enumerate((1.,-1.)):
                    for q,(d0,d1,m0,m1) in enumerate(cases):
                        db[0,g,q,0],db[0,g,q,2] = sign*d0,sign*d1
                        for c in (0,1,2,16):
                            flip = -1. if c == 1 else 1.
                            m[0,g,q,0,c],m[0,g,q,2,c] = flip*m0,flip*m1
                    # The exact upper contraction is beyond the overflow
                    # midpoint, but including this direct term returns it
                    # to max finite. Round the full expression only once.
                    dm[0,g,4,0,2] = dm[0,g,4,2,2] = -sign*2.**104
                    # An independent channel with a genuine nonfinite
                    # source is never reinterpreted by the integer repair.
                    m[0,g,4,0,3] = limit
                    dm[0,g,4,0,3] = float("inf")
                    # Strong ordinary direction, then nonfinite score source.
                    db[0,g,5,0] = sign
                    db[0,g,6,0] = float("inf")
                    m[0,g,5:7,0,0] = 1.
                m,dm = [a.transpose(-1,-2).contiguous().transpose(-1,-2)
                        for a in (m,dm)]
                for grad_mode in (True,False):
                    with torch.set_grad_enabled(grad_mode):
                        B0 = b.detach().requires_grad_(grad_mode)
                        M0 = m.detach().requires_grad_(grad_mode)
                        d = _spatial_squared_norm(r)
                        plain = _weighted_message_sum(
                            _cgc_geometry_softmax_weights(B0,d,r),M0)
                        with ad.dual_level():
                            B,M = ad.make_dual(B0,db),ad.make_dual(M0,dm)
                            w = _cgc_geometry_softmax_weights(B,d,r)
                            p,dp = ad.unpack_dual(w)
                            _,old = ad.unpack_dual(_weighted_message_sum(w,M))
                            primal,actual = ad.unpack_dual(
                                _cgc_weighted_messages(B,d,r,M))
                            torch.testing.assert_close(primal,plain,rtol=0,atol=0)
                            for g in range(2):
                                for q in range(5):
                                    prob = list(map(Fraction.from_float,p[0,g,q].tolist()))
                                    direction = list(map(Fraction.from_float,db[0,g,q].tolist()))
                                    mass = sum(prob)
                                    dot = sum(a*z for a,z in zip(prob,direction))
                                    dw = [a*(mass*z-dot) for a,z in zip(prob,direction)]
                                    active = dp[0,g,q,p[0,g,q]!=0].abs()
                                    self.assertTrue(torch.isfinite(active).all())
                                    self.assertTrue((active>=tiny).all())
                                    for c in (0,1,2,16):
                                        msg = list(map(Fraction.from_float,m[0,g,q,:,c].tolist()))
                                        dmsg = list(map(Fraction.from_float,dm[0,g,q,:,c].tolist()))
                                        expected = (sum(a*z for a,z in zip(dw,msg))
                                                    +sum(a*z for a,z in zip(prob,dmsg)))
                                        bits = _product_reference_bits(expected,-745)
                                        self.assertEqual(actual[0,g,q,c].detach().cpu().view(torch.int32).item(),
                                                         bits,(g,q,c))
                            # Explicit CPU counterexamples from the old
                            # probability-to-message boundary.
                            if device=="cpu":
                                self.assertEqual(old[0,0,0,0].view(torch.int32).item(),2)
                                self.assertEqual(old[0,0,1,0].view(torch.int32).item(),2)
                                self.assertEqual(old[0,0,2,0].view(torch.int32).item(),2)
                                self.assertEqual(old[0,0,3,0].view(torch.int32).item(),0x00800000)
                                self.assertEqual(old[0,0,4,0].view(torch.int32).item(),0x7f7fffff)
                                self.assertEqual(old[0,0,4,2].view(torch.int32).item(),0x7f7ffffe)
                            torch.testing.assert_close(actual[:,:,4,3],old[:,:,4,3],
                                                       rtol=0,atol=0,equal_nan=True)
                            torch.testing.assert_close(actual[:,:,5:],old[:,:,5:],
                                                       rtol=0,atol=0,equal_nan=True)
                        if grad_mode:
                            upstream = torch.zeros_like(primal)
                            upstream[0,0,5,0] = .5
                            got = torch.autograd.grad(primal,(B0,M0),upstream)
                            want = torch.autograd.grad(plain,(B0,M0),upstream)
                            for a,z in zip(got,want):
                                torch.testing.assert_close(a,z,rtol=0,atol=0,equal_nan=True)

    def test_cgc_normal_weight_direction_real_grouped_range_boundary(self):
        """EC-236: the tiny contracted direction reaches a live CGC scale."""
        from torch.autograd import forward_ad as ad
        from rgformer.neighborhood import _LayerContinuousGeometry
        from rgformer.convolution import (_cgc_geometry_softmax_weights,
                                          _cgc_weighted_messages)
        cfg = gc_config(bottleneck_dim=2,kernel_hidden_dims=[],
                        position_hidden_dims=[],scale_gate_hidden_dims=[],
                        activation="identity",dropout=0.)
        tiny = 2.**-126
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            model = ContinuousGeometryConvolution(2,2,[1.],cfg,[]).to(device).eval()
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
                model.source.weight.copy_(torch.eye(2,device=device))
                scale = model.scales[0]
                scale.kernel.last.bias[1] = 64.  # tanh is exactly 1 in both modes
                # Select the two nonself neighbors with equal probability.
                # The score direction is carried by the independent first
                # feature channel; the second carries only the message.
                scale.weight.mlp.first.weight[0,0] = 128.
                scale.weight.mlp.first.weight[0,2] = 128.
                model.out.weight[1,3] = 2.**100
            x0 = torch.tensor([[[[0.,0.],[1.,3*tiny],[1.,0.]],
                                [[0.,0.],[1.,3*tiny],[1.,0.]]]],device=device)
            dx = torch.zeros_like(x0)
            dx[0,0,1,0],dx[0,0,2,0] = 2.**-29,2.**-54
            dx[0,1] = -dx[0,0]
            u0 = torch.tensor([[[0.,0.,0.],[.125,0.,0.],[-.125,0.,0.]]],device=device)
            modes = [False,True] if device=="cpu" or torch.cuda.is_bf16_supported() else [False]
            for amp in modes:
                for chunk in (1,3):
                    with self.subTest(device=device,bf16=amp,chunk=chunk):
                        x,u = x0.clone().requires_grad_(),u0.clone().requires_grad_()
                        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
                            plain = model(x,ContinuousGeometry(u),message_chunk=chunk)
                            with ad.dual_level():
                                X = ad.make_dual(x,dx)
                                geom = _LayerContinuousGeometry(u,model.kernel_scales,
                                                               chunk,reuse=True)
                                seen = []
                                def observe(b,d,r,m):
                                    result = _cgc_weighted_messages(b,d,r,m)
                                    seen.append(ad.unpack_dual(result).tangent.detach().clone())
                                    return result
                                with patch("rgformer.convolution._cgc_weighted_messages",
                                           side_effect=observe):
                                    primal,tangent = ad.unpack_dual(
                                        model(X,geom,message_chunk=chunk))
                                    repeated = ad.unpack_dual(model(X,geom,message_chunk=chunk)).tangent
                                torch.testing.assert_close(primal,plain,rtol=0,atol=0)
                                torch.testing.assert_close(repeated,tangent,rtol=0,atol=0)
                                # Read the actual production FP32 scale
                                # result before the next BF16/FTZ boundary.
                                bits = seen[0][0,:,0,1].cpu().view(torch.int32)
                                self.assertEqual(bits.tolist(),[1,-2147483647])
                                self.assertEqual(seen[len(seen)//2][0,:,0,1].cpu()
                                                 .view(torch.int32).tolist(),bits.tolist())
                                if device=="cpu" and not amp:
                                    expected = torch.tensor([2.**-49,-2.**-49],device=device)
                                    torch.testing.assert_close(tangent[0,:,0,1],expected,
                                                               rtol=0,atol=0)
                                    with patch("rgformer.convolution._cgc_weighted_messages",
                                         side_effect=lambda b,d,r,m:_weighted_message_sum(
                                             _cgc_geometry_softmax_weights(b,d,r),m)):
                                        old = ad.unpack_dual(model(X,geom,message_chunk=chunk)).tangent
                                    torch.testing.assert_close(old[0,:,0,1],2*expected,rtol=0,atol=0)
                                geom.release_scale_geometry()
                            inputs = (x,u,scale.weight.mlp.first.weight)
                            # Scale the upstream so the large output weight
                            # does not make the ordinary VJP a range test.
                            g = torch.zeros_like(primal)
                            g[0,0,0,1] = 2.**-100
                            got = torch.autograd.grad(primal,inputs,g)
                            want = torch.autograd.grad(plain,inputs,g)
                            for a,z in zip(got,want):
                                torch.testing.assert_close(a,z,rtol=0,atol=0)
                                self.assertTrue(torch.isfinite(a).all())

    def test_cgc_normal_weight_direction_exact_message_cancellation(self):
        """EC-235: normal exposed dp still loses a weak contracted direction."""
        from torch.autograd import forward_ad as ad
        from rgformer.geometry import _spatial_squared_norm
        from rgformer.convolution import (_cgc_geometry_softmax_weights,
                                          _cgc_weighted_messages)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for width, channels in ((3, 8), (2051, 17)):
                with self.subTest(device=device, width=width, channels=channels):
                    r = torch.zeros(1,7,width,3,device=device)
                    dr = torch.zeros_like(r)
                    b = torch.full((1,2,7,width),-200.,device=device)
                    b[...,0] = b[...,-1] = 0.
                    b[:,:,1,0] = math.log(2.)
                    b[:,:,1,1] = 0.
                    b[:,:,4,-1] = -200.  # One supported key.
                    db = torch.zeros_like(b)
                    r[:,2,0,:2] = torch.tensor([.125,.125],device=device)
                    r[:,2,-1,:2] = torch.tensor([-.125,.125],device=device)
                    dr[:,2,0,0] = dr[:,2,-1,0] = 4.
                    dr[:,2,-1,1] = 2.**-23
                    db[:,:,4,0] = 1.
                    db[:,:,5,0] = float("inf")
                    m = torch.zeros(1,2,7,width,channels,device=device)
                    dm = torch.zeros_like(m)
                    for group, sign in enumerate((1.,-1.)):
                        db[0,group,0,0],db[0,group,0,-1] = sign,sign*2.**-25
                        db[0,group,1,0],db[0,group,1,1] = sign,sign*2.**-26
                        db[0,group,6,0],db[0,group,6,-1] = sign*2.**127,-sign*2.**127
                        # q0: joint message/weight cancellation, two normal dp.
                        # q1: cancellation of two normal dp without any dm.
                        # q2: weak pre-square geometry tail plus direct dm.
                        for c in (0,3,channels-1):
                            flip = -1. if c == 3 else 1.
                            m[0,group,0,0,c],m[0,group,0,-1,c] = flip,-flip
                            dm[0,group,0,0,c] = dm[0,group,0,-1,c] = -sign*flip*.5
                            m[0,group,1,1,c],m[0,group,1,-1,c] = flip,-flip
                            m[0,group,2,0,c],m[0,group,2,-1,c] = -sign*flip,sign*flip
                            dm[0,group,2,0,c] = dm[0,group,2,-1,c] = -sign*flip
                        # Constant messages: pairwise competition is exactly zero.
                        m[0,group,:3,0,1] = m[0,group,:3,-1,1] = 1.
                        m[0,group,1,1,1] = 1.
                        # A strong direction, not a recovery candidate.
                        m[0,group,:3,0,2] = 1.
                        # A truly nonfinite message direction must not be repaired.
                        m[0,group,:3,0,4] = 1.
                        dm[0,group,:3,0,4] = float("inf")
                        # No score direction / one supported key / bad score source.
                        m[0,group,3:6,0,0] = 1.
                        dm[0,group,3:6,0,0] = .125
                        # Normal finite dp with a genuinely overflowing contraction.
                        m[0,group,6,0,0],m[0,group,6,-1,0] = 4.,-4.
                        m[0,group,6,0,1] = m[0,group,6,-1,1] = 4.
                    r,dr,m,dm = [a.transpose(-1,-2).contiguous().transpose(-1,-2)
                                 for a in (r,dr,m,dm)]
                    for grad_mode in ((True,False) if width==3 else (False,)):
                        with torch.set_grad_enabled(grad_mode):
                            R0 = r.detach().requires_grad_(grad_mode)
                            B0 = b.detach().requires_grad_(grad_mode)
                            M0 = m.detach().requires_grad_(grad_mode)
                            plain = _weighted_message_sum(
                                _cgc_geometry_softmax_weights(B0,_spatial_squared_norm(R0),R0),M0)
                            with ad.dual_level():
                                R,B,M = (ad.make_dual(R0,dr),ad.make_dual(B0,db),
                                         ad.make_dual(M0,dm))
                                D = _spatial_squared_norm(R)
                                w = _cgc_geometry_softmax_weights(B,D,R)
                                pp,dp = ad.unpack_dual(w)
                                _,old = ad.unpack_dual(_weighted_message_sum(w,M))
                                out,t = ad.unpack_dual(_cgc_weighted_messages(B,D,R,M))
                                torch.testing.assert_close(out,plain,rtol=0,atol=0)
                                for group in range(2):
                                    for q in (0,1,2,6):
                                        probs = list(map(Fraction.from_float,pp[0,group,q].tolist()))
                                        gg = [Fraction.from_float(d)-2*sum(
                                            Fraction.from_float(a)*Fraction.from_float(z)
                                            for a,z in zip(rr,dd))
                                            for d,rr,dd in zip(db[0,group,q].tolist(),
                                                               r[0,q].tolist(),dr[0,q].tolist())]
                                        mass,dot = sum(probs),sum(a*z for a,z in zip(probs,gg))
                                        dw = [a*(mass*z-dot) for a,z in zip(probs,gg)]
                                        support = pp[0,group,q] != 0
                                        normal = dp[0,group,q,support].abs()
                                        self.assertTrue(torch.isfinite(normal).all())
                                        self.assertTrue((normal>=torch.finfo(torch.float32).tiny).all())
                                        for c in ((0,1) if q==6 else (0,1,3,channels-1)):
                                            mm = list(map(Fraction.from_float,m[0,group,q,:,c].tolist()))
                                            ddm = list(map(Fraction.from_float,dm[0,group,q,:,c].tolist()))
                                            expected = sum(a*z for a,z in zip(dw,mm))+sum(a*z for a,z in zip(probs,ddm))
                                            bits = _product_reference_bits(expected,-745)
                                            self.assertEqual(t[0,group,q,c].detach().cpu().view(torch.int32).item(),bits)
                                self.assertTrue((old[:,:,:3,0]==0).all())
                                expected = torch.tensor([-2.**-26,2.**-28,-2.**-26],device=device)
                                torch.testing.assert_close(t[0,0,:3,0],expected,rtol=0,atol=0)
                                torch.testing.assert_close(t[0,1,:3,0],-expected,rtol=0,atol=0)
                                torch.testing.assert_close(t[:,:,:3,2],old[:,:,:3,2],rtol=0,atol=0)
                                torch.testing.assert_close(t[:,:,:3,4],old[:,:,:3,4],rtol=0,atol=0,equal_nan=True)
                                torch.testing.assert_close(t[:,:,3:6],old[:,:,3:6],rtol=0,atol=0,equal_nan=True)
                            if grad_mode:
                                upstream = torch.zeros_like(out)
                                upstream[0,0,0,0] = .5
                                got = torch.autograd.grad(out,(R0,B0,M0),upstream)
                                want = torch.autograd.grad(plain,(R0,B0,M0),upstream)
                                for a,z in zip(got,want):
                                    torch.testing.assert_close(a,z,rtol=0,atol=0,equal_nan=True)

    def test_cgc_normal_weight_direction_real_grouped_cancellation(self):
        """EC-235: live geometry and feature duals cancel in real grouped CGC."""
        from torch.autograd import forward_ad as ad
        from rgformer.neighborhood import _LayerContinuousGeometry
        from rgformer.convolution import _cgc_geometry_softmax_weights
        cfg = gc_config(bottleneck_dim=2,kernel_hidden_dims=[],
                        position_hidden_dims=[],scale_gate_hidden_dims=[],
                        activation="identity",dropout=0.)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            model = ContinuousGeometryConvolution(2,2,[1.,2.],cfg,[]).to(device).eval()
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
                model.source.weight.copy_(torch.eye(2,device=device))
                for i,scale in enumerate(model.scales):
                    scale.kernel.last.bias[0] = math.atanh(.5)
                    # Only scale 1 contributes to channel 1; the uniform
                    # scale gate halves its weak recovered direction.
                    scale.kernel.last.bias[1] = math.atanh(.5) if i==0 else 0.
                    scale.weight.mlp.first.weight[0,0] = 128.
                    scale.weight.mlp.first.weight[0,2] = 128.
                model.out.weight[:,2:].copy_(torch.eye(2,device=device))
            x0 = torch.tensor([[[[0.,0.],[1.,-2.],[1.,2.]],
                                [[0.,0.],[1.,2.],[1.,-2.]]]],device=device)
            dx = torch.zeros_like(x0)
            dx[0,0,1:,1],dx[0,1,1:,1] = -2.,2.
            u0 = torch.tensor([[[0.,0.,0.],[.125,.125,0.],[-.125,.125,0.]]],device=device)
            du = torch.tensor([[[0.,0.,0.],[4.,0.,0.],[4.,2.**-23,0.]]],device=device)
            expected = torch.tensor([[[0.,-2.**-27],[0.,2.**-27]]],device=device)
            modes = [False,True] if device=="cpu" or torch.cuda.is_bf16_supported() else [False]
            for amp in modes:
                for chunk in (1,3):
                    with self.subTest(device=device,bf16=amp,chunk=chunk):
                        x,u = x0.clone().requires_grad_(),u0.clone().requires_grad_()
                        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
                            plain = model(x,ContinuousGeometry(u),message_chunk=chunk)
                            with ad.dual_level():
                                X = ad.make_dual(x,dx)
                                geom = _LayerContinuousGeometry(ad.make_dual(u,du),
                                    model.kernel_scales,chunk,reuse=True)
                                primal,tangent = ad.unpack_dual(model(X,geom,message_chunk=chunk))
                                torch.testing.assert_close(primal,plain,rtol=0,atol=0)
                                self.assertTrue(torch.isfinite(tangent).all())
                                torch.testing.assert_close(tangent[:,:,0].float(),expected,rtol=0,atol=0)
                                repeated = model(X,geom,message_chunk=chunk)
                                torch.testing.assert_close(ad.unpack_dual(repeated).tangent,tangent,rtol=0,atol=0)
                                with patch("rgformer.convolution._cgc_weighted_messages",
                                    side_effect=lambda b,d,r,m:_weighted_message_sum(
                                        _cgc_geometry_softmax_weights(b,d,r),m)):
                                    old = ad.unpack_dual(model(X,geom,message_chunk=chunk)).tangent
                                self.assertTrue((old[:,:,0]==0).all())
                                geom.release_scale_geometry()
                            inputs = (x,u,*(scale.weight.mlp.first.weight for scale in model.scales))
                            got = torch.autograd.grad(primal.float()[0,0,0,1],inputs)
                            want = torch.autograd.grad(plain.float()[0,0,0,1],inputs)
                            for a,z in zip(got,want):
                                torch.testing.assert_close(a,z,rtol=0,atol=0)
                                self.assertTrue(torch.isfinite(a).all())

    def test_cgc_saturated_distance_kernel_reference_gradient(self):
        # Real finite continuous descriptors can exceed max_float/2:
        # exp(-||eta||^2) then gives an exact zero softmax contribution.
        # PowBackward used to form 2*eta first, turning that zero gradient
        # into NaN. Retain an ordinary nearby pair to check that the live
        # reference signal is not lost by "fixing" the distant pair.
        torch.manual_seed(41)
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], scale_gate_hidden_dims=[],
                        activation="identity", dropout=0.)
        for radius, far in ((1., 2e38), (2e-38, 4.)):
            with self.subTest(radius=radius):
                radius = float(torch.tensor(radius))
                model = ContinuousGeometryConvolution(
                    2, 2, [radius, radius*2], cfg, []).eval()
                with torch.no_grad():
                    for p in model.parameters():
                        p.mul_(0.1)
                reference = deepcopy(model).double()
                values = torch.tensor([[[.2,-.1],[.8,.5],[-.3,.7]]])
                features = torch.stack((values, values.flip(-1)), dim=1)
                u = torch.tensor([[[0.,0.,0.],[.6*radius,.2*radius,0.],
                                    [far,0.,0.]]])
                x_ref = features.double().requires_grad_()
                u_ref = u.double().requires_grad_()
                expected = torch.stack([
                    direct_cgc(reference, x_ref[:, i], u_ref)
                    for i in range(features.shape[1])], dim=1)
                upstream = torch.tensor([[[[.7,-.2],[-.3,.4],[.1,.6]],
                                           [[.2,.5],[.6,-.2],[-.4,.3]]]])
                (expected * upstream.double()).sum().backward()
                for chunk in (1, 3):
                    model.zero_grad(set_to_none=True)
                    x = features.clone().requires_grad_()
                    positions = u.clone().requires_grad_()
                    out = model(x, ContinuousGeometry(positions), message_chunk=chunk)
                    torch.testing.assert_close(out, expected.float(), rtol=2e-5, atol=2e-7)
                    (out * upstream).sum().backward()
                    self.assertTrue(torch.isfinite(positions.grad).all())
                    # Compare reference gradients in kernel-scale units,
                    # including the very small configured radius case.
                    torch.testing.assert_close(
                        positions.grad.double()*radius, u_ref.grad*radius,
                        rtol=3e-5, atol=2e-8)
                    self.assertGreater(positions.grad[0, :2].abs().sum().item(), 0.)
                    self.assertTrue((positions.grad[0, 2] == 0).all())
                    torch.testing.assert_close(x.grad, x_ref.grad.float(),
                                               rtol=3e-5, atol=2e-7)
                    for p, q in zip(model.parameters(), reference.parameters()):
                        torch.testing.assert_close(p.grad, q.grad.float(),
                                                   rtol=3e-5, atol=2e-7)

    def test_cgc_saturated_distance_kernel_checkpoint_autocast(self):
        # Check the production BF16 autocast path and activation checkpoint
        # replay with an extreme but finite descriptor and a live nearby pair.
        from torch.utils.checkpoint import checkpoint
        torch.manual_seed(52)
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[3],
                        position_hidden_dims=[3], scale_gate_hidden_dims=[3],
                        activation="tanh", dropout=0.)
        model = ContinuousGeometryConvolution(2, 2, [1.], cfg, [3]).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(0.1)
        reference = deepcopy(model)
        features = torch.tensor([[[.2,-.1],[.8,.5],[-.3,.7]]])
        positions = torch.tensor([[[0.,0.,0.],[.6,.2,0.],[2e38,0.,0.]]])
        x = features.clone().requires_grad_()
        u = positions.clone().requires_grad_()
        xr = features.clone().requires_grad_()
        ur = positions.clone().requires_grad_()
        def run(f, refs):
            return model(f, ContinuousGeometry(refs), message_chunk=1)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = checkpoint(run, x, u, use_reentrant=False, preserve_rng_state=True)
            expected = reference(xr, ContinuousGeometry(ur), message_chunk=1)
        self.assertEqual(out.dtype, torch.bfloat16)
        torch.testing.assert_close(out, expected, rtol=0., atol=0.)
        upstream = torch.tensor([[[.7,-.2],[-.3,.4],[.1,.6]]])
        (out.float()*upstream).sum().backward()
        (expected.float()*upstream).sum().backward()
        self.assertTrue(torch.isfinite(u.grad).all())
        self.assertTrue((u.grad[0, 2] == 0).all())
        self.assertGreater(u.grad[0, :2].abs().sum().item(), 0.)
        for actual, target in zip((x,u,*model.parameters()),
                                  (xr,ur,*reference.parameters())):
            self.assertTrue(torch.isfinite(actual.grad).all())
            torch.testing.assert_close(actual.grad, target.grad, rtol=0., atol=0.)

    def test_gc_cgc_cancelling_channel_vjp_reaches_learned_edge_weights(self):
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=3, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for continuous in (False, True):
                module = (ContinuousGeometryConvolution(3, 3, [1.], cfg, [])
                          if continuous else GeometryConvolution(3, 3, [3], cfg))
                module = module.to(device).eval()
                with torch.no_grad():
                    for parameter in module.parameters():
                        parameter.zero_()
                    eye = torch.eye(3, device=device)
                    module.source.weight.copy_(eye)
                    module.scales[0].kernel.last.bias.fill_(20.)
                    module.out.weight[:, 3:6].copy_(eye)
                n = 2 if continuous else 3
                xyz = torch.zeros(1, n, 3, device=device)
                mask = torch.ones(1, n, dtype=torch.bool, device=device)
                if not continuous:
                    mask[:, -1] = False
                    xyz[:, -1] = float("nan")
                geom = (None if continuous else
                        Neighborhood.same_set(xyz, mask, max_neighbors=3, query_chunk=1))
                x0 = torch.zeros(1, 1, n, 3, device=device)
                x0[0, 0, 1] = x0.new_tensor([1., 2.**-25, -1.])
                if not continuous:
                    x0[:, :, -1] = float("nan")
                for bf16 in (False, True):
                    for chunk, checked in ((1, False), (3, True)):
                        for sign in (1., -1.):
                            with self.subTest(device=device, continuous=continuous,
                                              bf16=bf16, checkpoint=checked, sign=sign):
                                module.zero_grad(set_to_none=True)
                                x = x0.clone().requires_grad_()
                                def forward(features):
                                    geo = ContinuousGeometry(xyz) if continuous else geom
                                    return module(features, geo, message_chunk=chunk)
                                with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                    y = (checkpoint(forward, x, use_reentrant=False)
                                         if checked else forward(x))
                                upstream = torch.zeros_like(y)
                                upstream[0, 0, 0] = sign
                                y.backward(upstream)
                                # Only the second real source has nonzero
                                # message at anchor 0. Its exact channel dot
                                # with [1,1,1] is 2**-25, despite the ordinary
                                # FP32 reduction being zero. Weight logits
                                # are zero, so GC has w=.5,D=1+EPS; CGC has
                                # p=.5. Derive the neighbor-logit VJP and
                                # then the real dynamic first Linear weight
                                # multiplying source-minus-anchor channel 0.
                                residual = sign * 2.**-25
                                expected = (residual * .25 if continuous else
                                            residual * .25 * (1. - .5/(1.+EPS))/(1.+EPS))
                                edge_grad = module.scales[0].weight.mlp.first.weight.grad[0, 3]
                                self.assertNotEqual(edge_grad.item(), 0.)
                                torch.testing.assert_close(edge_grad, edge_grad.new_tensor(expected),
                                                           atol=0., rtol=.008 if bf16 else 3e-6)
                                self.assertTrue(torch.isfinite(x.grad).all())
                                p = .5 if continuous else .5/(1.+EPS)
                                torch.testing.assert_close(x.grad[0, 0, :2],
                                    x.grad.new_tensor([[-sign*p]*3, [sign*p]*3]),
                                    atol=0., rtol=.008 if bf16 else 3e-6)
                                if not continuous:
                                    self.assertEqual(x.grad[:, :, -1].count_nonzero().item(), 0)
                                    self.assertEqual(y[:, :, -1].count_nonzero().item(), 0)

    def test_gc_cgc_signed_message_residual_reaches_output_and_vjp(self):
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for continuous in (False, True):
                module = (ContinuousGeometryConvolution(1, 1, [1.], cfg, [])
                          if continuous else GeometryConvolution(1, 1, [5], cfg))
                module = module.to(device).eval()
                with torch.no_grad():
                    for parameter in module.parameters():
                        parameter.zero_()
                    module.source.weight.fill_(1.)
                    module.scales[0].kernel.last.bias.fill_(20.)
                    module.out.weight[0, 1] = 1.
                # Real distinct feature identities at the same XYZ; self
                # edge, two opposing messages, and one small signed term.
                n = 4 if continuous else 5
                xyz = torch.zeros(1, n, 3, device=device)
                mask = torch.ones(1, n, dtype=torch.bool, device=device)
                if not continuous:
                    mask[:, -1] = False
                    xyz[:, -1] = float("nan")
                geom = (None if continuous else
                        Neighborhood.same_set(xyz, mask, max_neighbors=5, query_chunk=2))
                x0 = torch.zeros(1, 2, n, 1, device=device)
                x0[0, 0, :4, 0] = x0.new_tensor([0., 1., 2.**-25, -1.])
                x0[0, 1, :4, 0] = -x0[0, 0, :4, 0]
                if not continuous:
                    x0[:, :, -1] = float("nan")
                p = (x0.new_tensor(.25) if continuous else
                     x0.new_tensor(.5) / (x0.new_tensor(2.) + EPS))
                expected = (p.double() * 2.**-25).float()
                for bf16 in (False, True):
                    for chunk, checked in ((1, False), (3, True)):
                        with self.subTest(device=device, continuous=continuous,
                                          bf16=bf16, checkpoint=checked):
                            module.zero_grad(set_to_none=True)
                            x = x0.clone().requires_grad_()
                            def forward(features):
                                geo = ContinuousGeometry(xyz) if continuous else geom
                                return module(features, geo, message_chunk=chunk)
                            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                y = (checkpoint(forward, x, use_reentrant=False)
                                     if checked else forward(x))
                            wanted = expected.bfloat16().float() if bf16 else expected
                            torch.testing.assert_close(y[0, :, 0, 0].float(),
                                torch.stack((wanted,-wanted)), atol=0., rtol=0.)
                            upstream = torch.zeros_like(y)
                            upstream[0, :, 0, 0] = upstream.new_tensor([1., -1.])
                            y.backward(upstream)
                            expected_grad = p * x0.new_tensor([-3., 1., 1., 1.])
                            torch.testing.assert_close(x.grad[0, 0, :4, 0], expected_grad,
                                                       atol=0., rtol=.005 if bf16 else 2e-6)
                            torch.testing.assert_close(x.grad[0, 1, :4, 0], -expected_grad,
                                                       atol=0., rtol=.005 if bf16 else 2e-6)
                            self.assertTrue(torch.isfinite(x.grad).all())
                            self.assertTrue(all(v.grad is None or torch.isfinite(v.grad).all()
                                                for v in module.parameters()))
                            # The actual output-affine gradient depends on
                            # the small aggregate; the two groups reinforce.
                            torch.testing.assert_close(module.out.weight.grad[0,1],
                                                       2*wanted, atol=0., rtol=0.)
                            if not continuous:
                                self.assertEqual(y[:, :, -1].count_nonzero().item(), 0)
                                self.assertEqual(x.grad[:, :, -1].count_nonzero().item(), 0)

    def test_gc_cgc_wide_channel_weight_gradient_checkpoint(self):
        from torch.utils.checkpoint import checkpoint
        width = 4
        dim = width + 1
        cfg = gc_config(bottleneck_dim=dim, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False)
        for continuous in (False, True):
            module = (ContinuousGeometryConvolution(dim, width, [1.], cfg, [])
                      if continuous else GeometryConvolution(dim, width, [2], cfg))
            module.eval()
            with torch.no_grad():
                for p in module.parameters():
                    p.zero_()
                    p.requires_grad_(False)
                module.source.weight.copy_(torch.eye(dim))
                module.scales[0].kernel.last.bias[:width] = 10.
                module.out.weight[:, dim:dim+width] = torch.eye(width)
            # Train only the actual dynamic-weight affine in this isolated
            # range test: e.g. the output projection's own dW has genuine
            # unrepresentable terms, which are not the VJP under test.
            affine = module.scales[0].weight.mlp.first
            affine.requires_grad_(True)
            if continuous:
                xyz = torch.zeros(1, 2, 3)
                static = None
                x0 = torch.zeros(1, 2, 2, dim)
            else:
                xyz = torch.zeros(2, 3, 3)
                xyz[0, 2] = float("nan")
                xyz[1] = float("nan")
                mask = torch.tensor([[True, True, False], [False]*3])
                ids = torch.tensor([[0, 1, 0], [0, 0, 0]])
                static = geometry((xyz, mask, xyz, mask, ids), 2, 1)
                x0 = torch.zeros(2, 2, 3, dim)
                x0[0, :, 2] = float("nan")
                x0[1] = float("nan")
            # Only key 1 has a nonzero independent dynamic-weight
            # feature. Its actual logit is initially zero, like key 0.
            x0[0, :, 1] = torch.tensor([2.**10, -2.**10, 2.**-4, 0., 1.])
            def forward(features):
                geo = ContinuousGeometry(xyz) if continuous else static
                return module(features, geo, message_chunk=chunk)
            for bf16 in (False, True):
                for chunk, checked in ((1, False), (3, True)):
                    with self.subTest(continuous=continuous, bf16=bf16,
                                      checkpoint=checked):
                        module.zero_grad(set_to_none=True)
                        x = x0.clone().requires_grad_()
                        with torch.no_grad(), torch.autocast(
                                "cpu", dtype=torch.bfloat16, enabled=bf16):
                            native = forward(x)
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                            y = (checkpoint(forward, x, use_reentrant=False)
                                 if checked else forward(x))
                        torch.testing.assert_close(y, native, atol=0., rtol=0.)
                        g = torch.zeros_like(y)
                        g[0, :, 0] = 2.**120
                        y.backward(g)
                        # Both shared groups contribute to the selected
                        # actual dW2. The two products of magnitude
                        # 2^130 cancel; the residual is 2^116 per group.
                        p = .5 if continuous else .5/(1.+EPS)
                        jac = p*(1.-p) if continuous else .25*(1.-p)/(1.+EPS)
                        expected = 2 * jac * 2.**116
                        actual = affine.weight.grad[0, dim+width]
                        torch.testing.assert_close(actual, actual.new_tensor(expected),
                                                   atol=0., rtol=5e-3 if bf16 else 2e-5)
                        self.assertTrue(torch.isfinite(affine.weight.grad).all())
                        self.assertTrue(torch.isfinite(affine.bias.grad).all())
                        self.assertTrue(torch.isfinite(x.grad).all())
                        if not continuous:
                            self.assertEqual(y[0, :, 2].count_nonzero().item(), 0)
                            self.assertEqual(y[1].count_nonzero().item(), 0)
                            self.assertEqual(x.grad[0, :, 2].count_nonzero().item(), 0)
                            self.assertEqual(x.grad[1].count_nonzero().item(), 0)

    def test_gc_cgc_tiny_channel_weight_gradient_checkpoint(self):
        from torch.utils.checkpoint import checkpoint
        width = 128
        dim = width + 1
        gain = 2.**80
        cfg = gc_config(bottleneck_dim=dim, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False)
        # Actual learned weights depend on a separate source feature
        # channel. Each other channel contributes 2^-150 to dw for key 1,
        # individually below the FP32 product's representable precision.
        # The 128-channel sum is representable, then the normalizer and
        # the learned affine propagate it to the real source features.
        for continuous in (False, True):
            module = (ContinuousGeometryConvolution(2, width, [1.], cfg, [])
                      if continuous else GeometryConvolution(2, width, [2], cfg))
            module.eval()
            with torch.no_grad():
                for p in module.parameters():
                    p.zero_()
                module.source.weight[:width, 0] = 1.
                module.source.weight[width, 1] = 1.
                module.scales[0].kernel.last.bias[:width] = 10.
                module.scales[0].weight.mlp.first.weight[0, dim+width] = gain
                module.out.weight[:, dim:dim+width] = torch.eye(width)
            if continuous:
                xyz = torch.zeros(1, 2, 3)
                static = None
                x0 = torch.zeros(1, 2, 2, 2)
            else:
                xyz = torch.zeros(2, 3, 3)
                xyz[0, 2] = float("nan")
                xyz[1] = float("nan")
                mask = torch.tensor([[True, True, False], [False]*3])
                ids = torch.tensor([[0, 1, 0], [0, 0, 0]])
                static = geometry((xyz, mask, xyz, mask, ids), 2, 1)
                x0 = torch.zeros(2, 2, 3, 2)
                x0[0, :, 2] = float("nan")
                x0[1] = float("nan")
            x0[0, :, 1, 0] = 2.**-70
            def forward(features, refs):
                geo = ContinuousGeometry(refs) if continuous else static
                return module(features, geo, message_chunk=chunk)
            for bf16, upstream in ((False, 2.**-80), (True, 2.**-80),
                                   (True, 2.**-40)):
                # For BF16 the extreme logit derivative is still below
                # the dtype boundary of the learned affine. A normal
                # BF16 case checks that the regular gradient stays intact.
                for chunk, checked in ((1, False), (3, True)):
                    with self.subTest(continuous=continuous, bf16=bf16,
                                      upstream=upstream, checkpoint=checked):
                        module.zero_grad(set_to_none=True)
                        x = x0.clone().requires_grad_()
                        u = xyz.clone().requires_grad_()
                        with torch.no_grad(), torch.autocast(
                                "cpu", dtype=torch.bfloat16, enabled=bf16):
                            native = forward(x, u)
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                            y = (checkpoint(forward, x, u, use_reentrant=False)
                                 if checked else forward(x, u))
                        torch.testing.assert_close(y, native, atol=0., rtol=0.)
                        g = torch.zeros_like(y)
                        g[0, :, 0] = upstream
                        y.backward(g)
                        # Independent FP64 analytic reference for two
                        # coincident keys and equal GC/CGC raw weights.
                        p = .5 if continuous else .5/(1.+EPS)
                        out_ref = torch.tensor(p * 2.**-70, dtype=y.dtype)
                        torch.testing.assert_close(y[0, :, 0], out_ref.expand(2, width),
                                                   atol=0., rtol=2e-6)
                        jac = p*(1.-p) if continuous else .25*(1.-p)/(1.+EPS)
                        expected = jac * width * upstream * 2.**-70 * gain
                        if bf16 and upstream == 2.**-80:
                            expected = 0.  # actual BF16 affine VJP cast
                        actual = x.grad[0, :, 1, 1]
                        torch.testing.assert_close(actual, torch.full_like(actual, expected),
                                                   atol=0., rtol=5e-3 if bf16 else 2e-5)
                        self.assertTrue(torch.isfinite(x.grad).all())
                        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                            for p in module.parameters()))
                        if continuous:
                            self.assertIsNotNone(u.grad)
                            self.assertTrue(torch.isfinite(u.grad).all())
                        else:
                            self.assertEqual(y[0, :, 2].count_nonzero().item(), 0)
                            self.assertEqual(y[1].count_nonzero().item(), 0)
                            self.assertEqual(x.grad[0, :, 2].count_nonzero().item(), 0)
                            self.assertEqual(x.grad[1].count_nonzero().item(), 0)

    def test_multiscale_tiny_fusion_shared_groups_checkpoint(self):
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=True, use_eigenvalues=False)
        unit = 2.**-149
        # Four uniform scale weights make each individual FP32 product
        # round to zero, even though their sum is representable.
        for continuous in (False, True):
            module = (ContinuousGeometryConvolution(1, 2, [1., 2., 3., 4.], cfg, [])
                      if continuous else GeometryConvolution(1, 2, [1, 2, 3, 4], cfg))
            module.eval()
            with torch.no_grad():
                for p in module.parameters():
                    p.zero_()
                module.out.weight[0, 1] = 1.
                if not continuous:
                    module.out.weight[1, 3] = 1.  # optional unweighted mean
            xyz = torch.zeros(2, 4, 3)
            mask = torch.tensor([[True]*4, [False]*4])
            anchor_mask = torch.tensor([[True, True, False], [False]*3])
            ids = torch.tensor([[0, 1, 0], [0, 0, 0]])
            anchors = torch.zeros(2, 3, 3)
            geom = geometry((xyz, mask, anchors, anchor_mask, ids), 4, 1)
            for bf16 in (False, True):
                # A BF16-stored feature has its own quantization boundary.
                value = 2.**-126 if bf16 else unit
                with torch.no_grad():
                    for scale in module.scales:
                        scale.position.last.bias.fill_(value)
                for chunk, checked in ((1, False), (3, True)):
                    with self.subTest(continuous=continuous, bf16=bf16,
                                      chunk=chunk, checkpoint=checked):
                        module.zero_grad(set_to_none=True)
                        x = torch.zeros(2, 2, 4, 1, requires_grad=True)
                        u = xyz.clone().requires_grad_()
                        def forward(features, refs):
                            g = ContinuousGeometry(refs) if continuous else geom
                            return module(features, g, message_chunk=chunk)
                        with torch.no_grad(), torch.autocast(
                                "cpu", dtype=torch.bfloat16, enabled=bf16):
                            native = forward(x, u)
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                            y = (checkpoint(forward, x, u, use_reentrant=False)
                                 if checked else forward(x, u))
                        torch.testing.assert_close(y, native, atol=0., rtol=0.)
                        # The same position value enters each scale. GC's
                        # actual epsilon mass is retained in the reference.
                        if continuous:
                            expected = torch.full_like(y, 0.)
                            expected[..., 0] = value
                        else:
                            probs = torch.tensor([k*.5/(EPS+k*.5) for k in range(1, 5)],
                                                 dtype=torch.float64)
                            stored_aggregates = (probs*value).float()
                            expected = torch.zeros_like(y)
                            expected[..., 0] = (stored_aggregates.double().mean().float())
                            expected[..., 1] = value
                            expected = expected.masked_fill(~anchor_mask[:, None, :, None], 0.)
                        torch.testing.assert_close(y, expected, atol=0., rtol=0.)
                        self.assertGreater(y[0, 0, 0, 0].item(), 0.)
                        if not bf16:
                            self.assertEqual((torch.full((4,), .25) *
                                              torch.full((4,), value)).sum().item(), 0.)
                        # Differentiate just one real output per group.
                        y[0, :, 0].float().sum().backward()
                        for k, scale in enumerate(module.scales, 1):
                            target = .5 if continuous else .5*(1. + k*.5/(EPS+k*.5))
                            torch.testing.assert_close(
                                scale.position.last.bias.grad, torch.tensor([target]),
                                atol=2e-6 if not bf16 else 5e-3, rtol=0.)
                        self.assertTrue(torch.isfinite(x.grad).all())
                        if continuous:
                            self.assertIsNotNone(u.grad)
                            self.assertTrue(torch.isfinite(u.grad).all())
                        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                            for p in module.parameters()))

    def test_cgc_tiny_neighbor_aggregate_shared_groups_checkpoint(self):
        from torch.utils.checkpoint import checkpoint
        k = 128
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], scale_gate_hidden_dims=[])
        module = ContinuousGeometryConvolution(1, 1, [1.], cfg, []).eval()
        with torch.no_grad():
            for p in module.parameters():
                p.zero_()
            module.source.weight.fill_(1.)
            module.scales[0].kernel.last.bias.fill_(20.)
            module.out.weight[0, 1] = 1.
        for bf16 in (False, True):
            for chunk, checked in ((16, False), (37, True)):
                with self.subTest(bf16=bf16, chunk=chunk, checkpoint=checked):
                    module.zero_grad(set_to_none=True)
                    value = 2.**(-126 if bf16 else -145)
                    x = torch.zeros(1, 2, k, 1)
                    x[:, 0, k//2:] = value
                    x[:, 1, k//2:] = -value
                    x.requires_grad_()
                    u = torch.zeros(1, k, 3, requires_grad=True)
                    def forward(features, refs):
                        return module(features, ContinuousGeometry(refs),
                                      message_chunk=chunk)
                    with torch.no_grad(), torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=bf16):
                        native = forward(x, u)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        y = (checkpoint(forward, x, u, use_reentrant=False)
                             if checked else forward(x, u))
                    expected = (x.detach().double().mean(-2, keepdim=True)
                                - x.detach().double()).float()
                    if bf16:
                        expected = expected.bfloat16()
                    torch.testing.assert_close(y, expected, rtol=0., atol=0.)
                    torch.testing.assert_close(y, native, rtol=0., atol=0.)
                    self.assertTrue((y.abs() > 0).all())
                    # Select only one real anchor per group. Its own
                    # feature derivative is -127/128 and every other key
                    # contributes +1/128. All keys and U remain connected.
                    y[:, :, 0].float().sum().backward()
                    target = torch.full_like(x, 1./k)
                    target[:, :, 0] -= 1.
                    torch.testing.assert_close(x.grad, target, rtol=0., atol=0.)
                    self.assertIsNotNone(u.grad)
                    self.assertTrue(torch.isfinite(u.grad).all())
                    self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                        for p in module.parameters()))

    def test_cgc_forward_backward_and_references(self):
        torch.manual_seed(11)
        for hidden in ([7],[]):
            with self.subTest(hidden=hidden):
                m=ContinuousGeometryConvolution(4,6,[.3,1.3],gc_config(),hidden)
                ref=deepcopy(m)
                x=torch.randn(2,4,4,requires_grad=True)
                u=torch.randn(2,4,3,requires_grad=True)
                # One coincident pair tests zero distance gradients in learned U.
                with torch.no_grad():
                    u[0,1].copy_(u[0,0])
                x2=x.detach().clone().requires_grad_()
                u2=u.detach().clone().requires_grad_()
                out=m(x,ContinuousGeometry(u),message_chunk=2)
                target=direct_cgc(ref,x2,u2)
                self.compare_grad(out,target,(x,u,*m.parameters()),(x2,u2,*ref.parameters()))
                self.assertGreater(torch.autograd.grad(
                    m(x,ContinuousGeometry(u),message_chunk=4).square().sum(),u)[0].abs().sum().item(),0)

    def test_shared_groups_and_chunks(self):
        torch.manual_seed(42)
        args=example()
        g=geometry(args,9,3)
        m=GeometryConvolution(4,5,[3,9],gc_config())
        x=torch.randn(2,3,6,4)
        one=m(x,g,message_chunk=1)
        independent=torch.stack([m(x[:,i],g,message_chunk=4) for i in range(3)],dim=1)
        torch.testing.assert_close(one,independent)
        self.assertIsNot(m.scales[0].kernel.first.weight,m.scales[1].kernel.first.weight)
        u=ContinuousGeometry(args[0])
        c=ContinuousGeometryConvolution(4,5,[.3,.7],gc_config(),[4])
        torch.testing.assert_close(c(x,u,message_chunk=2),torch.stack(
            [c(x[:,i],u,message_chunk=6) for i in range(3)],dim=1),rtol=1e-5,atol=1e-6)

    def test_empty_neighborhood_and_invalid_padding(self):
        torch.manual_seed(1)
        xyz=torch.zeros(2,3,3)
        sm=torch.zeros(2,3,dtype=torch.bool)
        am=torch.tensor([[True,False],[False,False]])
        g=Neighborhood(xyz,sm,xyz[:,:2],am,torch.zeros(2,2,dtype=torch.long),
                       max_neighbors=6,query_chunk=1)
        x=torch.full((2,3,4),float("nan"),requires_grad=True)
        m=GeometryConvolution(4,6,[2,6],gc_config())
        y=m(x,g,message_chunk=1)
        torch.testing.assert_close(y[0,0],m.out.bias)
        self.assertEqual(y[~am].count_nonzero().item(),0)
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for p in m.parameters():
            self.assertTrue(p.grad is None or torch.isfinite(p.grad).all())

    def bf16(self,device):
        torch.manual_seed(32)
        args=example(device)
        g=geometry(args,9,2)
        model=GeometryConvolution(4,6,[2,9],gc_config(weight_hidden_dims=[])).to(device)
        cgc=ContinuousGeometryConvolution(4,6,[.4,1.],gc_config(),[]).to(device)
        x=torch.randn(2,6,4,device=device,requires_grad=True)
        u=(args[0]/7).detach().requires_grad_()
        normal=model(x,g,message_chunk=2)
        normal_cgc=cgc(x,ContinuousGeometry(u),message_chunk=2)
        g2=geometry(args,9,1)
        with torch.autocast(device_type=device,dtype=torch.bfloat16):
            prepared=g2.prepare([2,9],radius_factor=1.2,use_eigenvalues=True,message_chunk=1)
            out=model(x,g2,message_chunk=1)
            outc=cgc(x,ContinuousGeometry(u),message_chunk=1)
            self.assertEqual(prepared.scales[0].stats.dtype,torch.float32)
            self.assertEqual(prepared.scales[0].rms.dtype,torch.float32)
            self.assertEqual(g2.distances.dtype,torch.float32)
            self.assertEqual(out.dtype,torch.bfloat16)
            self.assertEqual(outc.dtype,torch.bfloat16)
        torch.testing.assert_close(out.float(),normal,rtol=.05,atol=.015)
        torch.testing.assert_close(outc.float(),normal_cgc,rtol=.05,atol=.015)
        (out.float().square().sum()+outc.float().square().sum()).backward()
        for t in (x,u,*model.parameters(),*cgc.parameters()):
            self.assertTrue(t.grad is not None and torch.isfinite(t.grad).all())

    def test_cpu_bf16(self):
        self.bf16("cpu")

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "target CUDA BF16 device unavailable")
    def test_cuda_bf16(self):
        self.bf16("cuda")


class TestComponents(unittest.TestCase):

    def test_layer_norm_protected_affine_parameter_reductions(self):
        """Selected stored-product sums recover learnable affine gradients."""
        from contextlib import nullcontext
        from fractions import Fraction
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    dtype = torch.bfloat16 if amp else torch.float32
                    context = lambda: (torch.autocast(device, dtype=torch.bfloat16)
                                       if amp else nullcontext())
                    norm = RangeSafeLayerNorm(4).to(device)
                    # All rows are protected; input and upstream both have
                    # a noncontiguous layout and two token reduction axes.
                    row = torch.tensor([3e20, -1e20, -2e20, 0.],
                                       device=device, dtype=dtype)
                    raw = row.expand(2, 3, 4).clone()
                    x = raw.transpose(0, 2).contiguous().transpose(0, 2).requires_grad_()
                    with context():
                        y = norm(x)
                    maximum = torch.finfo(y.dtype).max
                    # Two channels trigger different defects: an individual
                    # product overflows; a finite sum has a lost residual.
                    direction = torch.tensor([
                        [maximum, maximum, 0., 1.],
                        [1., maximum, 0., 2.],
                        [-maximum, -maximum, 0., 3.],
                        [0., -maximum, 0., 4.],
                        [0., 3., 0., 5.],
                        [0., 0., 0., 6.],
                    ], dtype=y.dtype, device=device).reshape_as(raw)
                    if device == "cpu" and not amp:
                        # The exact sum of three tiny products is not
                        # necessarily the sum of three rounded products.
                        direction.reshape(-1, 4)[:3, 2] = 2.**-149
                    g = direction.transpose(0, 2).contiguous().transpose(0, 2)
                    g.requires_grad_()
                    dx, dw, db = torch.autograd.grad(
                        y, (x, norm.weight, norm.bias), g, create_graph=True)
                    # Reference: independent exact integer/rational sums
                    # of the *actual FP32 normalized factors*, before
                    # any BF16 output conversion or rounded g*factor.
                    with torch.no_grad():
                        stored_norm = norm(x.detach().float()).detach().cpu()
                    z_rows = stored_norm.reshape(-1, 4).tolist()
                    g_rows = g.detach().float().cpu().reshape(-1, 4).tolist()
                    weight_reference = torch.tensor([
                        float(sum(Fraction(a[j])*Fraction(b[j])
                                  for a, b in zip(z_rows, g_rows)))
                        for j in range(4)], device=device)
                    bias_reference = torch.tensor([
                        float(sum(Fraction(b[j]) for b in g_rows))
                        for j in range(4)], device=device)
                    torch.testing.assert_close(dw[:3], weight_reference[:3], rtol=0, atol=0)
                    torch.testing.assert_close(db, bias_reference, rtol=0, atol=0)
                    # Ordinary noncandidate channel retains the original
                    # reduction order, not a different flattened sum.
                    from unittest.mock import patch
                    def original_affine(upstream, normalized, shape, need_bias):
                        return ((upstream*normalized).sum_to_size(shape),
                                upstream.sum_to_size(shape) if need_bias else None)
                    with patch("rgformer.components._layer_norm_affine_parameter_vjps",
                               side_effect=original_affine):
                        with context():
                            original = norm(x.detach())
                        original_dw = torch.autograd.grad(
                            original, norm.weight, g.detach())[0]
                    torch.testing.assert_close(dw[3], original_dw[3], rtol=0, atol=0)
                    self.assertTrue(torch.isfinite(dx).all())
                    # Finite, physically representable result despite an
                    # infinite rounded product in the original graph.
                    self.assertTrue(torch.isinf(g.float()[0,0,0]*stored_norm.to(device)[0,0,0]))
                    self.assertEqual(set(norm.state_dict()), {"weight", "bias"})

                    if not amp:
                        # The value-only repair must not detach the mixed
                        # derivatives of weight with respect to upstream
                        # and input. Scale the test cotangent to keep the
                        # analytic mixed VJP representable.
                        gg = torch.autograd.grad(dw[0]+db[0], g, retain_graph=True)[0]
                        expected_g = torch.zeros_like(g)
                        expected_g[..., 0] = stored_norm.to(device)[..., 0]+1
                        torch.testing.assert_close(gg, expected_g, rtol=0, atol=0)
                        mixed = torch.autograd.grad(dw[0]/2.**120, x)[0]
                        xr = x.detach().double().requires_grad_()
                        centered = xr-xr.mean(-1, keepdim=True)
                        zr = centered/(centered.square().mean(-1, keepdim=True)+norm.eps).sqrt()
                        dref = torch.autograd.grad(zr, xr, g.detach().double().masked_fill(
                            torch.arange(4, device=device) != 0, 0)/2.**120)[0]
                        torch.testing.assert_close(mixed, dref.float(), rtol=1e-5, atol=1e-30)

                    # Frozen weight and bias-free paths must not need an
                    # unused normalized bank or an unused bias reduction.
                    bias_only = RangeSafeLayerNorm(4).to(device)
                    bias_only.weight.requires_grad_(False)
                    no_bias = RangeSafeLayerNorm(4, bias=False).to(device)
                    with context():
                        yb = bias_only(x.detach())
                        yw = no_bias(x.detach())
                    got_b = torch.autograd.grad(yb, bias_only.bias, g.detach())[0]
                    got_w = torch.autograd.grad(yw, no_bias.weight, g.detach())[0]
                    torch.testing.assert_close(got_b, db.detach(), rtol=0, atol=0)
                    torch.testing.assert_close(got_w, dw.detach(), rtol=0, atol=0)

                    # Preserve genuinely nonfinite upstream and a genuine
                    # unrepresentable final sum. Never clip an overflow.
                    bad = g.detach().clone()
                    bad[0, 0, 0] = float("inf")
                    with context():
                        ybad = norm(x.detach())
                    bad_w, bad_b = torch.autograd.grad(ybad, (norm.weight,norm.bias), bad)
                    self.assertFalse(torch.isfinite(bad_w[0]))
                    self.assertFalse(torch.isfinite(bad_b[0]))
                    overflow = torch.zeros_like(g)
                    overflow[..., 0] = maximum
                    with context():
                        yover = norm(x.detach())
                    ow, ob = torch.autograd.grad(yover, (norm.weight,norm.bias), overflow)
                    self.assertTrue(torch.isposinf(ow[0]))
                    self.assertTrue(torch.isposinf(ob[0]))

                    # Completely ordinary rows keep the native path,
                    # including learning both affine parameters.
                    ordinary = torch.tensor([[1., -2., 3., 4.]], device=device,
                                            dtype=dtype)
                    native = torch.nn.LayerNorm(4).to(device)
                    with context():
                        ya, yn = norm(ordinary), native(ordinary)
                    small_g = torch.arange(1,5,device=device,dtype=ya.dtype)[None]
                    ga = torch.autograd.grad(ya, (norm.weight,norm.bias), small_g)
                    gn = torch.autograd.grad(yn, (native.weight,native.bias), small_g)
                    for a, n in zip(ga, gn):
                        torch.testing.assert_close(a, n, rtol=0, atol=0)

    def test_layer_norm_protected_post_affine_jvp_range(self):
        """The output weight belongs after J, but before physical rounding."""
        from decimal import Decimal, localcontext
        from torch.autograd import forward_ad

        def reference(x, g, w, eps):
            with localcontext() as ctx:
                ctx.prec = 220
                weights = [Decimal.from_float(float(a)) for a in w.detach().cpu()]
                result = []
                for xv, gv in zip(x.detach().cpu(), g.detach().cpu()):
                    a, b = ([Decimal.from_float(float(v)) for v in row]
                            for row in (xv, gv))
                    c = [v - sum(a)/len(a) for v in a]
                    h = [v - sum(b)/len(b) for v in b]
                    var = sum(v*v for v in c)/len(c) + Decimal.from_float(eps)
                    cov = sum(v*u for v,u in zip(c,h))/len(c)
                    result.append([float((u-v*cov/var)*weight/var.sqrt())
                                   for v,u,weight in zip(c,h,weights)])
            return torch.tensor(result, dtype=x.dtype)

        def jvp(m, x, g):
            with forward_ad.dual_level():
                result = m(forward_ad.make_dual(x, g))
                return forward_ad.unpack_dual(result).tangent

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                dtype = torch.bfloat16 if amp else torch.float32
                # Wide centered directions; zero and negative output
                # factors, and a genuinely out-of-range final lane.
                cases = [
                    ([65536.]*4, [2.**125,-2.**125,2.**125,-2.**125],
                     [2.**-80,-2.**-80,0.,1.]),
                    # Mixed-direction exact centering then independent
                    # output scales (not an input affine contraction).
                    ([65536.]*4, [2.**120,2.**-120,-2.**120,2.**-120],
                     [2.**-80,2.**100,2.**-80,-2.**100]),
                    # Nonconstant transverse JVP, too small when stored
                    # before multiplying by a finite large weight.
                    ([2.**66,-2.**66,2.**66,-2.**66],
                     [2.**-125,2.**-125,-2.**-125,-2.**-125],
                     [2.**120,-2.**120,2.**119,0.]),
                    # Nonconstant pure radial: epsilon term itself is
                    # below FP32 range before the learned output factor.
                    ([2.**66,-2.**66,2.**66,-2.**66],
                     [1.,-1.,1.,-1.], [2.**120,-2.**119,0.,2.**120]),
                ]
                if not amp:
                    # CPU stored subnormal input (GPU FTZ is separately
                    # tracked; use a normal direction on target devices).
                    if device == "cpu":
                        cases.append(([65536.]*4,
                                      [2.**120,2.**-149,-2.**120,2.**-149],
                                      [2.**-80,2.**100,2.**-80,-2.**100]))
                for xv, gv, wv in cases:
                    with self.subTest(device=device,bf16=amp,direction=gv):
                        m = RangeSafeLayerNorm(4,bias=False).to(device)
                        with torch.no_grad():
                            m.weight.copy_(torch.tensor(wv,device=device))
                        x = torch.tensor([xv,xv,xv,[1.,2.,4.,8.]],
                                         dtype=dtype,device=device).T.contiguous().T
                        g = torch.tensor([gv,[-v for v in gv],[0.]*4,[.5,-1.,2.,3.]],
                                         dtype=dtype,device=device)
                        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
                            with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS",3):
                                got = jvp(m,x,g)
                            with forward_ad.dual_level():
                                native = F.layer_norm(
                                    forward_ad.make_dual(x[-1:],g[-1:]),
                                    (4,),m.weight,None,m.eps)
                                native_jvp = forward_ad.unpack_dual(native).tangent
                        want = reference(x[:-1],g[:-1],m.weight,m.eps)
                        torch.testing.assert_close(got[:-1].cpu().double(),want.double(),
                                                   rtol=.025 if amp else 3e-6,atol=0.)
                        self.assertTrue((got[2] == 0).all())
                        torch.testing.assert_close(got[-1:],native_jvp,rtol=0,atol=0.)
                        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
                            bad = g.clone()
                            bad[0,0] = float("inf")
                            bad_jvp = jvp(m,x,bad)
                        self.assertFalse(torch.isfinite(bad_jvp[0]).all())
                        torch.testing.assert_close(bad_jvp[1:],got[1:],rtol=0,atol=0.)

        # Ordinary live parameter directions are still added after the
        # input Jacobian. Exercise both weight and bias with actual duals.
        m = RangeSafeLayerNorm(4)
        x = torch.tensor([[65536.,65537.,65538.,65539.]])
        g = torch.tensor([[.5,-1.,2.,3.]],requires_grad=True)
        w = torch.tensor([.5,-2.,1.,3.],requires_grad=True)
        b = torch.tensor([1.,2.,3.,4.],requires_grad=True)
        dw = torch.tensor([.25,1.,-.5,2.])
        db = torch.tensor([.1,-.1,.3,-.3])
        from torch.func import functional_call
        with forward_ad.dual_level():
            y = functional_call(m,{"weight":forward_ad.make_dual(w,dw),
                                   "bias":forward_ad.make_dual(b,db)},
                                (forward_ad.make_dual(x,g),))
            primal, got = forward_ad.unpack_dual(y)
        base = F.layer_norm(x.double()-65536.,(4,),eps=m.eps).float()
        want = reference(x,g,w,m.eps) + base*dw + db
        torch.testing.assert_close(got,want,rtol=3e-6,atol=2e-6)
        torch.testing.assert_close(primal,base*w+b,rtol=3e-6,atol=2e-6)
        probe = torch.tensor([[1.,-2.,3.,-4.]])
        mixed = torch.autograd.grad((got*probe).sum(),g)[0]
        expected = reference(x,probe*w.detach(),torch.ones(4),m.eps)
        torch.testing.assert_close(mixed,expected,rtol=3e-6,atol=2e-6)

    def test_layer_norm_constant_near_mean_recovery(self):
        """Same-sign centering and rounded affine products must not erase VJPs."""
        from contextlib import nullcontext
        from decimal import Decimal, localcontext

        def reference(g, w, eps):
            with localcontext() as ctx:
                ctx.prec = 200
                d = Decimal.from_float(eps).sqrt()
                weights = [Decimal.from_float(float(v)) for v in w.detach().cpu()]
                values = []
                for row in g.detach().cpu():
                    h = [Decimal.from_float(float(v))*a for v,a in zip(row,weights)]
                    mean = sum(h)/len(h)
                    values.append([float((v-mean)/d) for v in h])
            return torch.tensor(values,dtype=g.dtype)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                dtype = torch.bfloat16 if amp else torch.float32
                context = lambda: (torch.autocast(device_type=device,dtype=dtype)
                                   if amp else nullcontext())
                for width in (4,5):
                    for affine in (False,True):
                        with self.subTest(device=device,bf16=amp,width=width,affine=affine):
                            # Affine parameters remain FP32 in mixed-precision
                            # training. The actual BF16 upstream is not simulated.
                            m = RangeSafeLayerNorm(width,elementwise_affine=affine,
                                                   bias=False).to(device)
                            w = m.weight if affine else torch.ones(width,device=device)
                            if affine:
                                if amp:
                                    common, next_value, ratio = 128.,129.,128./129.
                                else:
                                    common, next_value, ratio = 2.**20,2.**20+.125,1.-2.**-23
                                with torch.no_grad():
                                    w.copy_(torch.tensor([1.,ratio]+[1.]*(width-2),device=device))
                                positive = [common,next_value]+[common]*(width-2)
                                # The ordinary FP32 product has erased its
                                # residual even though the original factors differ.
                                self.assertTrue(((torch.tensor(positive,device=device,dtype=dtype)
                                                  .float()*w) == common).all())
                            else:
                                positive = [2.**90,1.]+[2.**89]*(width-2)
                            negative = [-v for v in positive]
                            rows = [positive,negative,[0.]*width,
                                    [float(i+1) for i in range(width)]]
                            g = torch.tensor(rows,device=device,dtype=dtype).requires_grad_()
                            x = torch.full_like(g,65536.)
                            x[-1] = torch.arange(1,width+1,device=device,dtype=dtype)
                            x = x.T.contiguous().T.detach().requires_grad_()
                            with context():
                                y = m(x)
                                native = F.layer_norm(x[-1:],(width,),m.weight,None,m.eps)
                            with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS",3):
                                dx = torch.autograd.grad(y,x,g,create_graph=not amp)[0]
                            want = reference(g[:-1],w,m.eps)
                            torch.testing.assert_close(dx[:-1].cpu().double(),want.double(),
                                rtol=.025 if amp else 3e-6,atol=0.)
                            self.assertNotEqual(float(dx[0,-1].detach()),0.)
                            self.assertTrue((dx[2] == 0).all())
                            native_dx = torch.autograd.grad(native,x,g[-1:])[0][-1]
                            torch.testing.assert_close(dx[-1],native_dx,rtol=0,atol=0)
                            if not amp:
                                probe = torch.tensor([1.,-2.,4.,-8.,16.][:width],device=device)
                                mixed = torch.autograd.grad((dx[0]*probe).sum(),g)[0][0]
                                expected = (reference(probe[None],torch.ones_like(w),m.eps)[0]
                                            *w.detach().cpu())
                                torch.testing.assert_close(mixed.cpu(),expected,rtol=3e-6,atol=2e-5)
                            if not affine:
                                with torch.autograd.forward_ad.dual_level(),context():
                                    dual = torch.autograd.forward_ad.make_dual(x.detach(),g.detach())
                                    _,jvp = torch.autograd.forward_ad.unpack_dual(m(dual))
                                torch.testing.assert_close(jvp[:-1].cpu().double(),want.double(),
                                    rtol=.025 if amp else 3e-6,atol=0.)
                            with torch.no_grad(),context():
                                torch.testing.assert_close(m(x),y.detach(),rtol=0,atol=0)
                            bad = g.detach().clone()
                            bad[0,0] = float("inf")
                            with context():
                                bad_y = m(x)
                            bad_dx = torch.autograd.grad(bad_y,x,bad)[0]
                            self.assertFalse(torch.isfinite(bad_dx[0]).all())
                            torch.testing.assert_close(bad_dx[1:-1],dx[1:-1].detach(),
                                                       rtol=0,atol=0.)

                # A varied pair of factors can be exactly constant too.
                # Recovery must preserve the true zero, not invent a residual.
                m = RangeSafeLayerNorm(4,bias=False).to(device)
                with torch.no_grad():
                    m.weight.copy_(torch.tensor([1.,.5,.25,.125],device=device))
                x = torch.full((1,4),65536.,device=device,dtype=dtype,requires_grad=True)
                g = torch.tensor([[1.,2.,4.,8.]],device=device,dtype=dtype)
                with context():
                    y = m(x)
                dx = torch.autograd.grad(y,x,g)[0]
                self.assertTrue((dx == 0).all())

        # Wide original affine products need not fit in FP32; their
        # small near-mean residuals must still be recovered.
        m = RangeSafeLayerNorm(4,bias=False)
        with torch.no_grad():
            m.weight.copy_(torch.tensor([2.**50,1.,2.**50,2.**50]))
        x = torch.full((2,4),65536.,requires_grad=True)
        g = torch.tensor([[2.**110,1.,2.**109,2.**109],
                          [-2.**110,-1.,-2.**109,-2.**109]])
        with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS",3):
            dx = torch.autograd.grad(m(x),x,g)[0]
        want = reference(g,m.weight,m.eps)
        torch.testing.assert_close(dx,want,rtol=3e-6,atol=0.)
        self.assertTrue(torch.isinf(dx[:,:2]).all())
        self.assertTrue(torch.isfinite(dx[:,2:]).all())
        self.assertTrue((dx[:,2:] != 0).all())

    def test_layer_norm_constant_mixed_scale_vjp_and_jvp(self):
        """A true constant feature row must retain a mixed-scale centered VJP."""
        from contextlib import nullcontext
        from decimal import Decimal, localcontext

        def reference(g, weight, eps):
            result = []
            with localcontext() as ctx:
                ctx.prec = 200
                d = Decimal.from_float(eps).sqrt()
                w = [Decimal.from_float(float(v)) for v in weight.detach().cpu()]
                for row in g.detach().cpu():
                    h = [Decimal.from_float(float(v))*a for v,a in zip(row,w)]
                    mean = sum(h)/len(h)
                    result.append([float((v-mean)/d) for v in h])
            return torch.tensor(result,dtype=g.dtype)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                dtype = torch.bfloat16 if amp else torch.float32
                context = lambda: (torch.autocast(device_type=device,dtype=dtype)
                                   if amp else nullcontext())
                for width in (4,5):
                    for affine in (False,True):
                        with self.subTest(device=device,bf16=amp,width=width,affine=affine):
                            m = RangeSafeLayerNorm(width,elementwise_affine=affine,
                                                   bias=False).to(device,dtype=dtype)
                            w = (m.weight if affine else
                                 torch.ones(width,device=device,dtype=dtype))
                            if affine:
                                with torch.no_grad():
                                    w.copy_(torch.tensor([2.,1.,2.,.5]+[1.]*(width-4),
                                                         device=device,dtype=dtype))
                            rows = [[2.**90,1.,-2.**90,0.],
                                    [2.**90,-2.**90,1.,1.],
                                    [-2.**90,-1.,2.**90,0.],
                                    [2.**90,2.**-90,-2.**90,2.**-90],
                                    [0.,0.,0.,0.]]
                            rows = [r+[0.]*(width-4) for r in rows]
                            rows.append([float(i+1) for i in range(width)])
                            x = torch.full((len(rows),width),65536.,device=device,dtype=dtype)
                            x[-1] = torch.arange(1,width+1,device=device,dtype=dtype)
                            x = x.T.contiguous().T.detach().requires_grad_()
                            g = torch.tensor(rows,device=device,dtype=dtype,requires_grad=True)
                            with context():
                                y = m(x)
                                native = F.layer_norm(x[-1:],(width,),m.weight,None,m.eps)
                            dx = torch.autograd.grad(y,x,g,create_graph=not amp)[0]
                            want = reference(g[:-1],w,m.eps)
                            torch.testing.assert_close(dx[:-1].cpu().double(),want.double(),
                                rtol=.025 if amp else 3e-6,atol=0.)
                            self.assertNotEqual(float(dx[0,3].detach()),0.)
                            self.assertTrue((dx[4] == 0).all())
                            native_dx = torch.autograd.grad(native,x,g[-1:])[0][-1]
                            torch.testing.assert_close(dx[-1],native_dx,rtol=0,atol=0)
                            if not amp:
                                probe = torch.tensor([1.,-2.,4.,-8.,16.][:width],
                                                     device=device,dtype=dtype)
                                mixed = torch.autograd.grad((dx[0]*probe).sum(),g)[0][0]
                                # dx=J*diag(w)*g; the mixed derivative
                                # with respect to g is diag(w)*J*probe.
                                expected = (reference(probe[None],torch.ones_like(w),m.eps)[0]
                                            * w.detach().cpu())
                                torch.testing.assert_close(mixed.cpu(),expected,rtol=3e-6,atol=2e-5)
                            if not affine:
                                with torch.autograd.forward_ad.dual_level(),context():
                                    dual = torch.autograd.forward_ad.make_dual(x.detach(),g.detach())
                                    _,jvp = torch.autograd.forward_ad.unpack_dual(m(dual))
                                torch.testing.assert_close(jvp[:-1].cpu().double(),want.double(),
                                    rtol=.025 if amp else 3e-6,atol=0.)
                            bad = g.detach().clone()
                            bad[0,0] = float("inf")
                            with context():
                                bad_y = m(x)
                            bad_dx = torch.autograd.grad(bad_y,x,bad)[0]
                            self.assertFalse(torch.isfinite(bad_dx[0]).all())
                            torch.testing.assert_close(bad_dx[1:-1],dx[1:-1].detach(),
                                                       rtol=0,atol=0.)

        # Original stored factor pairs are needed even when the common
        # affine/direction unit has erased a lane before centering.
        m = RangeSafeLayerNorm(4,bias=False)
        with torch.no_grad():
            m.weight.copy_(torch.tensor([2.**20,1.,2.**20,1.]))
        x = torch.full((3,4),1e8,requires_grad=True)
        u = 2.**-149
        g = torch.tensor([[2.**115,1.,-2.**115,0.],
                          [2.**100,u,-2.**100,u],
                          [2.**100,2.**-130,-2.**100,0.]])
        want = reference(g,m.weight,m.eps)
        # Force row/lane block boundaries without changing the formula.
        with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS",3):
            dx = torch.autograd.grad(m(x),x,g)[0]
        torch.testing.assert_close(dx,want,rtol=3e-6,atol=0.)
        self.assertTrue(torch.equal(dx[1,[1,3]].view(torch.int32),
                                    want[1,[1,3]].view(torch.int32)))
        self.assertTrue(torch.isinf(dx[0,[0,2]]).all())
        self.assertLess(float(dx[0,3]),0.)
        self.assertNotEqual(float(dx[2,3]),0.)

    def test_layer_norm_protected_tiny_direction_vjp_and_jvp(self):
        """Tiny stored directions retain both centering and radial epsilon."""
        from contextlib import nullcontext
        from decimal import Decimal, localcontext

        def reference(x, g, weight, eps):
            result = []
            with localcontext() as ctx:
                ctx.prec = 180
                e = Decimal.from_float(eps)
                w = [Decimal.from_float(float(v)) for v in weight.detach().cpu()]
                for row, direction in zip(x.detach().cpu(), g.detach().cpu()):
                    a = [Decimal.from_float(float(v)) for v in row]
                    b = [Decimal.from_float(float(v))*k for v,k in zip(direction,w)]
                    k = Decimal(len(a))
                    ma, mb = sum(a)/k, sum(b)/k
                    a, b = [v-ma for v in a], [v-mb for v in b]
                    variance = sum(v*v for v in a)/k + e
                    dot = sum(u*v for u,v in zip(a,b))/k
                    result.append([float((v*variance-u*dot)/(variance*variance.sqrt()))
                                   for u,v in zip(a,b)])
            return torch.tensor(result,dtype=x.dtype)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device,bf16=amp):
                    dtype = torch.bfloat16 if amp else torch.float32
                    context = lambda: (torch.autocast(device_type=device,dtype=dtype)
                                       if amp else nullcontext())
                    # 512 is exactly representable at this BF16 common offset.
                    features = [[65536,66048,65536,66048],
                                [65536,66048,65536,66048],
                                [65536]*4, [65536]*4, [65536]*4,
                                [1.,-2.,3.,-4.]]
                    g0 = 2.**-80
                    directions = [[-g0,g0,-g0,g0],[g0,-g0,g0,-g0],
                                  [g0,0.,0.,0.],[g0]*4,[0.]*4,
                                  [g0,-g0,2*g0,-2*g0]]
                    x = torch.tensor(features,device=device,dtype=dtype)
                    x = x.T.contiguous().T.detach().requires_grad_()
                    g = torch.tensor(directions,device=device,dtype=dtype,
                                     requires_grad=True)
                    for affine in (False, True):
                        m = RangeSafeLayerNorm(4,elementwise_affine=affine,
                                               bias=False).to(device,dtype=dtype)
                        weight = m.weight if affine else torch.ones(4,device=device,dtype=dtype)
                        if affine:
                            with torch.no_grad():
                                weight.fill_(2.**-4)
                        with context():
                            y = m(x)
                            native = F.layer_norm(x[-1:], (4,), m.weight, None, m.eps)
                        dx = torch.autograd.grad(y,x,g,create_graph=not amp)[0]
                        want = reference(x[:5],g[:5],weight,m.eps)
                        self.assertTrue((dx[:3] != 0).all())
                        self.assertTrue((dx[3:5] == 0).all())
                        torch.testing.assert_close(dx[:5].cpu().double(),want.double(),
                            rtol=.025 if amp else 8e-6,atol=0.)
                        native_dx = torch.autograd.grad(native,x,g[-1:])[0][-1]
                        torch.testing.assert_close(dx[-1],native_dx,rtol=0,atol=0)
                        with torch.no_grad(),context():
                            torch.testing.assert_close(m(x),y.detach(),rtol=0,atol=0)
                        if not amp:
                            probe = torch.tensor([1.,-2.,3.,-4.],device=device)
                            mixed = torch.autograd.grad((dx[:3]*probe).sum(),g)[0][:3]
                            expected = reference(x[:3],probe.expand(3,-1),weight,m.eps)
                            torch.testing.assert_close(mixed.cpu(),expected,rtol=1e-5,atol=1e-10)
                            if not affine:
                                with torch.autograd.forward_ad.dual_level(), context():
                                    dual = torch.autograd.forward_ad.make_dual(x.detach(),g.detach())
                                    _, jvp = torch.autograd.forward_ad.unpack_dual(m(dual))
                                torch.testing.assert_close(jvp[:5].cpu(),want,rtol=8e-6,atol=0.)
                        bad = g.detach().clone()
                        bad[0,0] = float("inf")
                        with context():
                            bad_y = m(x)
                        bad_dx = torch.autograd.grad(bad_y,x,bad)[0]
                        self.assertFalse(torch.isfinite(bad_dx[0]).all())
                        self.assertTrue(torch.isfinite(bad_dx[1:]).all())

        # Actual CPU subnormal words: centering before amplification
        # must not round a mean to zero. Device FTZ is a separate check.
        x = torch.full((3,4),1e8,requires_grad=True)
        u = 2.**-149
        g = torch.tensor([[u,0.,0.,0.],[u,u,0.,0.],[-u,0.,0.,0.]])
        for affine in (False,True):
            m = RangeSafeLayerNorm(4,elementwise_affine=affine,bias=False)
            weight = m.weight if affine else torch.ones(4)
            got = torch.autograd.grad(m(x),x,g)[0]
            want = reference(x,g,weight,m.eps)
            self.assertTrue(torch.equal(got.view(torch.int32),want.view(torch.int32)))
        # The paired affine and direction shifts can together exceed
        # two normal binary powers, but a genuine final zero stays zero.
        m = RangeSafeLayerNorm(4,bias=False)
        with torch.no_grad():
            m.weight.fill_(2.**-120)
        x = torch.tensor([[1e20,-1e20,1e20,-1e20]],requires_grad=True)
        got = torch.autograd.grad(m(x),x,
                 torch.tensor([[2.**-140,-2.**-140,2.**-140,-2.**-140]]))[0]
        self.assertTrue(torch.isfinite(got).all())
        self.assertTrue((got == 0).all())

    def test_layer_norm_protected_radial_epsilon_vjp(self):
        """Near-radial cancellation must retain the physical epsilon derivative."""
        from contextlib import nullcontext
        from decimal import Decimal, localcontext

        def reference(x, g, w, eps):
            # Direct analytic Jacobian in high-precision physical coordinates.
            # FP64 subtraction would also lose epsilon on the widest rows.
            result = []
            with localcontext() as ctx:
                ctx.prec = 180
                e = Decimal.from_float(eps)
                for row, grad in zip(x.detach().cpu().double().tolist(),
                                     g.detach().cpu().double().tolist()):
                    a = [Decimal.from_float(v) for v in row]
                    b = [Decimal.from_float(u) * Decimal.from_float(v)
                         for u, v in zip(grad, w.detach().cpu().double().tolist())]
                    k = Decimal(len(a))
                    ma, mb = sum(a)/k, sum(b)/k
                    a, b = [v-ma for v in a], [v-mb for v in b]
                    variance = sum(v*v for v in a)/k + e
                    dot = sum(u*v for u, v in zip(a, b))/k
                    result.append([float((v*variance-u*dot)/(variance*variance.sqrt()))
                                   for u, v in zip(a, b)])
            return torch.tensor(result, dtype=x.dtype)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    dtype = torch.bfloat16 if amp else torch.float32
                    context = lambda: (torch.autocast(device_type=device, dtype=torch.bfloat16)
                                       if amp else nullcontext())
                    norm = RangeSafeLayerNorm(4, bias=False).to(device, dtype=dtype)
                    with torch.no_grad():
                        norm.weight.fill_(2.**4)
                    x = torch.tensor([[2.**64,-2.**64,2.**64,-2.**64],
                                      [2.**64,-2.**64,2.**65,-2.**65],
                                      [2.**30,2.**30+2.**23,2.**30+2.**23,2.**30],
                                      [2.**64,-2.**64,2.**65,-2.**65],
                                      [2.**64,-2.**64,2.**64,-2.**64]],
                                     device=device, dtype=dtype)
                    direction = torch.tensor([[2.**110,-2.**110,2.**110,-2.**110],
                                              [-2.**100,2.**100,-2.**101,2.**101],
                                              [-2.**100,2.**100,2.**100,-2.**100],
                                              [2.**100,-2.**100,2.**101,-2.**101],
                                              [2.**100]*4], device=device,dtype=dtype)
                    if not amp:
                        # A small non-proportional direction must survive
                        # along with the epsilon radial component.
                        direction[3, 0] += 2.**80
                    x = x.T.contiguous().T.detach().requires_grad_()
                    g = direction.detach().requires_grad_()
                    with context():
                        y = norm(x)
                    dx = torch.autograd.grad(y, x, g, create_graph=True)[0]
                    want = reference(x, g, norm.weight, norm.eps)
                    self.assertTrue(torch.isfinite(dx).all())
                    self.assertTrue((dx[:4].detach().cpu().float() != 0).all())
                    self.assertTrue((dx[4] == 0).all())
                    torch.testing.assert_close(dx.cpu().double(), want.double(),
                                               rtol=.025 if amp else 8e-6, atol=0.)
                    with torch.no_grad(), context():
                        torch.testing.assert_close(norm(x), y.detach(), rtol=0, atol=0)
                    if not amp:
                        # Live derivative with respect to incoming direction
                        # on a translated row, using a transverse probe.
                        probe = torch.tensor([1., -1., 2., -2.], device=device)
                        mixed = torch.autograd.grad((dx[2]*probe).sum(), g)[0][2]
                        expected = reference(x[2:3], probe[None],
                                             norm.weight, norm.eps)[0]
                        torch.testing.assert_close(mixed.cpu(), expected, rtol=1e-5, atol=1e-12)
                        bare = RangeSafeLayerNorm(4, elementwise_affine=False).to(device)
                        with torch.autograd.forward_ad.dual_level(), context():
                            dual = torch.autograd.forward_ad.make_dual(x.detach(), g.detach())
                            _, jvp = torch.autograd.forward_ad.unpack_dual(bare(dual))
                        expected = reference(x, g, torch.ones_like(norm.weight), bare.eps)
                        torch.testing.assert_close(jvp.cpu(), expected, rtol=8e-6, atol=0.)

                    bad = g.detach().clone()
                    bad[0, 0] = float("inf")
                    with context():
                        out = norm(x)
                    bad_dx = torch.autograd.grad(out, x, bad)[0]
                    self.assertFalse(torch.isfinite(bad_dx[0]).all())
                    self.assertTrue(torch.isfinite(bad_dx[1:]).all())

    def test_layer_norm_affine_tiny_product_vjp(self):
        """Do not round a tiny affine direction before inverse-std amplification."""
        from contextlib import nullcontext
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    dtype = torch.bfloat16 if amp else torch.float32
                    context = lambda: (torch.autocast(device_type=device, dtype=torch.bfloat16)
                                       if amp else nullcontext())
                    norm = RangeSafeLayerNorm(4, bias=False).to(device, dtype=dtype)
                    with torch.no_grad():
                        norm.weight.fill_(2.**-80)
                    # The FP32 case has products below half a subnormal.
                    # BF16 uses larger factors to keep dx at its feature
                    # storage boundary representable (normal even in FP32).
                    scale = 2.**(-54 if amp else -70)
                    near = [1., 1., 1.+2.**-7, 1.]
                    raw = torch.tensor([[1e20]*4, near, [1e20]*4, [1., -2., 3., 4.]],
                                       device=device, dtype=dtype)
                    x = raw.T.contiguous().T.detach().requires_grad_()
                    g = torch.tensor([[scale, -scale, scale, -scale],
                                      [scale, -scale, 0., scale], [0.]*4,
                                      [1., -2., 3., 4.]],
                                     device=device, dtype=dtype).requires_grad_()
                    with context():
                        y = norm(x)
                        native = F.layer_norm(x[-1:], (4,), norm.weight, None, norm.eps)
                    xr = x.detach().double().requires_grad_()
                    wr = norm.weight.detach().double().requires_grad_()
                    gr = g.detach().double().requires_grad_()
                    d = xr - xr[..., :1].detach()
                    c = d - d.mean(-1, keepdim=True)
                    ref = c / (c.square().mean(-1, keepdim=True) + norm.eps).sqrt() * wr
                    dx = torch.autograd.grad(y, x, g, create_graph=True)[0]
                    truth = torch.autograd.grad(ref, xr, gr, create_graph=True)[0]
                    expected = truth.detach().to(dtype)
                    # Read final stored words on CPU, so a device float
                    # comparison cannot silently treat a lost subnormal as 0.
                    got_cpu = dx[:3].detach().cpu().float().double()
                    want_cpu = expected[:3].cpu().float().double()
                    self.assertTrue((got_cpu[0] != 0).all())
                    torch.testing.assert_close(got_cpu, want_cpu, rtol=.025 if amp else 4e-6,
                                               atol=0. if amp else 2.**-149)
                    torch.testing.assert_close(y[-1:], native, rtol=0, atol=0)
                    native_dx = torch.autograd.grad(native, x, g[-1:])[0]
                    torch.testing.assert_close(dx[-1], native_dx[-1], rtol=0, atol=0)
                    self.assertTrue((dx[2] == 0).all())
                    with torch.no_grad(), context():
                        torch.testing.assert_close(norm(x), y.detach(), rtol=0, atol=0)
                    if not amp:
                        v = torch.tensor([1., -.5, .25, -1.], device=device)
                        mixed = torch.autograd.grad((dx[0]*v).sum(), (g, norm.weight))
                        reference = torch.autograd.grad((truth[0]*v.double()).sum(), (gr, wr))
                        for got, want in zip(mixed, reference):
                            torch.testing.assert_close(got, want.float(), rtol=6e-6, atol=0)

                    # A zero pair can have an arbitrarily large *other*
                    # finite operand. Scaling it up would produce 0*Inf.
                    with torch.no_grad():
                        norm.weight.copy_(torch.tensor([2.**-80, 2.**-80, 2.**120, 0.],
                                                       device=device))
                    z = raw[:1].detach().requires_grad_()
                    h = torch.tensor([[scale, -scale, 0., 2.**120]],
                                     device=device, dtype=dtype)
                    with context():
                        out = norm(z)
                    actual = torch.autograd.grad(out, z, h)[0]
                    expected = (h.double() * norm.weight.detach().double()
                                / math.sqrt(norm.eps)).to(dtype)
                    self.assertTrue(torch.isfinite(actual).all())
                    self.assertTrue((actual[0, :2].detach().cpu().float() != 0).all())
                    torch.testing.assert_close(actual.cpu().double(), expected.cpu().double(),
                                               rtol=.025 if amp else 4e-6,
                                               atol=0. if amp else 2.**-149)

                    # Genuine non-finite upstream is not reclassified as
                    # a recoverable zero pair.
                    h[0, 2] = float("inf")
                    with context():
                        bad = norm(z)
                    self.assertFalse(torch.isfinite(torch.autograd.grad(bad, z, h)[0]).all())

    def test_layer_norm_affine_product_range_vjp(self):
        """A protected row can have finite physical dx even when g*w cannot fit."""
        from contextlib import nullcontext
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    dtype = torch.bfloat16 if amp else torch.float32
                    context = lambda: (torch.autocast(device_type=device, dtype=torch.bfloat16)
                                       if amp else nullcontext())
                    norm = RangeSafeLayerNorm(4).to(device)
                    native = torch.nn.LayerNorm(4).to(device)
                    with torch.no_grad():
                        norm.weight.copy_(torch.tensor([2.**68, -2.**69,
                                                       2.**68, 2.**69], device=device))
                        norm.bias.copy_(torch.tensor([.5, -1., 2., -3.], device=device))
                        native.load_state_dict(norm.state_dict())
                    near = ([32768., 32768., 33024., 33280.] if amp else
                            [1e8, 1e8+8, 1e8+16, 1e8+24])
                    raw = torch.tensor([
                        [1., -2., 3., 4.],
                        [1e20, -1e20, 1e20, -1e20],
                        near,
                        [1e20]*4,
                        [1e38, -1e38, 1e38, -1e38],
                    ], device=device, dtype=dtype)
                    x = raw.T.contiguous().T.detach().requires_grad_()
                    with context():
                        y = norm(x)
                        ordinary = native(x[:1])
                    g = torch.tensor([
                        [1., 2., -3., 4.],
                        [1e20, 1e20, 2e20, 1e20],
                        [2e18, -2e18, 1e18, 1e18],
                        [2.**65, -2.**64, 2.**65, 2.**64],
                        [2e37, 1e37, -1e37, 1e37],
                    ], device=device, dtype=y.dtype).requires_grad_()
                    xr = x.detach().double().requires_grad_()
                    wr = norm.weight.detach().double().requires_grad_()
                    br = norm.bias.detach().double().requires_grad_()
                    gr = g.detach().double().requires_grad_()
                    delta = xr - xr[..., :1].detach()
                    center = delta - delta.mean(-1, keepdim=True)
                    ref = center / (center.square().mean(-1, keepdim=True)
                                    + norm.eps).sqrt() * wr + br
                    actual = torch.autograd.grad(y, (x, norm.weight, norm.bias), g,
                                                 create_graph=True)
                    truth = torch.autograd.grad(ref, (xr, wr, br), gr, create_graph=True)
                    tol = .025 if amp else 6e-6
                    expected = truth[0].to(dtype).float()
                    scale = expected.abs().amax(-1, keepdim=True).clamp_min(1e-30)
                    self.assertTrue(all(torch.isfinite(v).all() for v in actual))
                    torch.testing.assert_close(y[:1], ordinary, rtol=0, atol=0)
                    native_dx = torch.autograd.grad(ordinary, x, g[:1])[0]
                    torch.testing.assert_close(actual[0][:1], native_dx[:1], rtol=0, atol=0)
                    torch.testing.assert_close(actual[0][1:].float()/scale[1:],
                                               expected[1:]/scale[1:], rtol=tol, atol=tol)
                    self.assertTrue((actual[0][3] == 0).all())
                    torch.testing.assert_close(y[1:].float(), ref[1:].to(y.dtype).float(),
                                               rtol=tol, atol=1e-5)
                    for got, want in zip(actual[1:], truth[1:]):
                        torch.testing.assert_close(got, want.float(), rtol=tol, atol=0)
                    with torch.no_grad(), context():
                        torch.testing.assert_close(norm(x.detach()), y.detach(), rtol=0, atol=0)
                    self.assertEqual(set(norm.state_dict()), {"weight", "bias"})

                    if not amp:
                        # Mixed derivative in the near-constant candidate,
                        # with live x, incoming direction, and learned weight.
                        vector = torch.tensor([.25, -1., .5, 2.], device=device)
                        hv = torch.autograd.grad((actual[0][2]/1e30*vector).sum(),
                                                 (x, g, norm.weight))
                        hv_ref = torch.autograd.grad((truth[0][2]/1e30*vector.double()).sum(),
                                                     (xr, gr, wr))
                        for got, want in zip(hv, hv_ref):
                            magnitude = want.abs().amax().clamp_min(1e-38)
                            torch.testing.assert_close(got.double()/magnitude, want/magnitude,
                                                       rtol=2e-4, atol=2e-5)
                        # Local JVP still applies the learned affine AFTER
                        # the normalization Jacobian, unlike the input VJP.
                        tangent = torch.ones_like(x)
                        tangent[1:] = vector
                        with torch.autograd.forward_ad.dual_level(), context():
                            dual = torch.autograd.forward_ad.make_dual(x.detach(), tangent)
                            primal, jvp = torch.autograd.forward_ad.unpack_dual(norm(dual))
                        _, jvp_ref = torch.autograd.functional.jvp(
                            lambda a: ((a-a.mean(-1, keepdim=True)) /
                                       ((a-a.mean(-1, keepdim=True)).square().mean(-1, keepdim=True)
                                        + norm.eps).sqrt()*wr.detach()+br.detach()),
                            xr.detach(), tangent.double())
                        torch.testing.assert_close(primal, y.detach(), rtol=0, atol=0)
                        torch.testing.assert_close(jvp[1:], jvp_ref[1:].float(),
                                                   rtol=2e-5, atol=1e-16)

                    # A genuinely non-finite upstream remains non-finite,
                    # without contaminating an independent finite input row.
                    xb = raw[1:3].detach().requires_grad_()
                    with context():
                        yb = norm(xb)
                    bad = g[1:3].detach().clone()
                    bad[0, 0] = float("inf")
                    gb = torch.autograd.grad(yb, xb, bad)[0]
                    self.assertFalse(torch.isfinite(gb[0]).all())
                    self.assertTrue(torch.isfinite(gb[1]).all())

                    # Split physical multiplier >2**127: exact common
                    # affine direction must remain zero, not 0*Inf.
                    # Bias-free variant and explicit BF16 affine storage.
                    upper = RangeSafeLayerNorm(4, bias=False).to(device, dtype=dtype)
                    with torch.no_grad():
                        upper.weight.fill_(2.**120)
                    xu = torch.tensor([[1e20]*4], device=device,
                                      dtype=dtype, requires_grad=True)
                    with context():
                        yu = upper(xu)
                    gu = torch.full_like(yu, 2.**120)
                    du, dw = torch.autograd.grad(yu, (xu, upper.weight), gu)
                    self.assertTrue((du == 0).all())
                    self.assertTrue((dw == 0).all())

                    # Separate operand maxima are enormous, but each
                    # actual paired product fits: do not scale by their
                    # hypothetical product and erase the physical VJP.
                    paired = RangeSafeLayerNorm(4).to(device)
                    with torch.no_grad():
                        paired.weight.copy_(torch.tensor(
                            [2.**120, 2.**-100, -2.**120, 2.**-100], device=device))
                    xp = raw[1:2].detach().requires_grad_()
                    with context():
                        yp = paired(xp)
                    gp = torch.tensor([[2.**-100, 2.**120, 2.**-100, -2.**120]],
                                      device=device, dtype=yp.dtype)
                    dp = torch.autograd.grad(yp, xp, gp)[0]
                    cp = xp.detach().double().requires_grad_()
                    cc = cp - cp.mean(-1, keepdim=True)
                    rp = cc/(cc.square().mean(-1, keepdim=True)+paired.eps).sqrt()
                    rp = rp*paired.weight.detach().double()
                    dp_ref = torch.autograd.grad(rp, cp, gp.double())[0].to(dtype)
                    self.assertTrue((dp != 0).all())
                    torch.testing.assert_close(dp.float(), dp_ref.float(), rtol=tol, atol=0)

    def test_layer_norm_protected_wide_direction_vjp_and_jvp(self):
        """The finite physical VJP must not inherit work-unit overflow."""
        from contextlib import nullcontext
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    dtype = torch.bfloat16 if amp else torch.float32
                    near = ([32768., 32768., 33024., 33280.] if amp else
                            [1e8, 1e8+8, 1e8+16, 1e8+24])
                    raw = torch.tensor([
                        [1., -2., 3., 4.],
                        [1e20, -1e20, 1e20, -1e20],
                        near,
                        [3e38, -3e38, 3e38, -3e38],
                        [1e20]*4,
                        [1e20, -1e20, 1e20, -1e20],
                        near,
                    ], device=device, dtype=dtype)
                    x = raw.T.contiguous().T.detach().requires_grad_()
                    norm = RangeSafeLayerNorm(4, elementwise_affine=False).to(device)
                    native = torch.nn.LayerNorm(4, elementwise_affine=False).to(device)
                    context = lambda: (torch.autocast(device_type=device, dtype=torch.bfloat16)
                                       if amp else nullcontext())
                    with context():
                        y = norm(x)
                        ordinary = native(x[:1])
                    g = torch.tensor([
                        [1., 2., -3., 4.],
                        [1e38, 2e38, 3e38, 1e38],
                        [-1e38, -2e38, -3e38, -1e38],
                        [1e38, 2e38, 3e38, 1e38],
                        [1e38]*4,
                        [-1e38]*4,
                        [2.**63, 2.**64, -2.**64, -2.**63],
                    ], device=device, dtype=y.dtype).requires_grad_()
                    xr = x.detach().double().requires_grad_()
                    gr = g.detach().double().requires_grad_()
                    delta = xr - xr[..., :1].detach()
                    center = delta - delta.mean(-1, keepdim=True)
                    ref = center / (center.square().mean(-1, keepdim=True)
                                    + norm.eps).sqrt()
                    actual = torch.autograd.grad(y, x, g, create_graph=True)[0]
                    truth = torch.autograd.grad(ref, xr, gr, create_graph=True)[0]
                    expected = truth.to(dtype).float()
                    self.assertTrue(torch.isfinite(actual).all())
                    scale = expected.abs().amax(-1, keepdim=True).clamp_min(1e-30)
                    tol = .018 if amp else 4e-6
                    torch.testing.assert_close(actual[1:].float()/scale[1:], expected[1:]/scale[1:],
                                               rtol=tol, atol=tol)
                    torch.testing.assert_close(y[:1], ordinary, rtol=0, atol=0)
                    native_dx = torch.autograd.grad(ordinary, x, g[:1])[0]
                    torch.testing.assert_close(actual[:1], native_dx[:1], rtol=0, atol=0)
                    self.assertTrue((actual[4:6] == 0).all())
                    with torch.no_grad(), context():
                        torch.testing.assert_close(norm(x.detach()), y.detach(),
                                                   rtol=0, atol=0)

                    if not amp:
                        # A live mixed derivative on the high-upstream,
                        # translated row. Rescale the scalar objective so
                        # the independent second derivative is representable.
                        direction = torch.tensor([.25, -1., .5, 2.], device=device)
                        hv = torch.autograd.grad((actual[2]/1e30*direction).sum(),
                                                 (x, g))
                        hv_ref = torch.autograd.grad((truth[2]/1e30*direction.double()).sum(),
                                                     (xr, gr))
                        for got, want in zip(hv, hv_ref):
                            unit = want.abs().amax().clamp_min(1e-38)
                            torch.testing.assert_close(got.double()/unit, want/unit,
                                                       rtol=2e-4, atol=2e-5)
                        # The symmetric Jacobian gives the same local JVP
                        # at the actual stored direction, including wide g.
                        with torch.autograd.forward_ad.dual_level(), context():
                            dual = torch.autograd.forward_ad.make_dual(x.detach(), g.detach())
                            primal, jvp = torch.autograd.forward_ad.unpack_dual(norm(dual))
                        torch.testing.assert_close(primal, y.detach(), rtol=0, atol=0)
                        torch.testing.assert_close(jvp[1:].float()/scale[1:],
                                                   expected[1:]/scale[1:],
                                                   rtol=tol, atol=tol)

                    # A genuine nonfinite direction must not be sanitized
                    # to a finite result or leak to another protected row.
                    xb = raw[1:3].detach().requires_grad_()
                    with context():
                        yb = norm(xb)
                    bad = g[1:3].detach().clone()
                    bad[0, 0] = float("inf")
                    gb = torch.autograd.grad(yb, xb, bad)[0]
                    self.assertFalse(torch.isfinite(gb[0]).all())
                    self.assertTrue(torch.isfinite(gb[1]).all())

    def test_layer_norm_common_offset_centering_and_live_vjp(self):
        """Recover centered features and VJPs before the wide-range limit."""
        from contextlib import nullcontext
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append(True)
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    dtype = torch.bfloat16 if amp else torch.float32
                    # First and last rows are outside the common-offset
                    # guard (ordinary sign-changing / ordinary spread).
                    if amp:
                        offset = [32768., 32768., 33024., 33280.]
                        small = [100., 100.5, 101., 101.5]
                        constant = [32768.]*4
                    else:
                        offset = [1e8, 1e8+8, 1e8+16, 1e8+24]
                        small = [100., 100.001, 100.002, 100.003]
                        constant = [1e8]*4
                    raw = torch.tensor([
                        [1., 2., -3., 4.],
                        offset, [-v for v in offset], small, constant,
                        [63., 63.25, 63.5, 64.],  # exact 1/64 span boundary
                        [100., 102., 104., 106.],
                    ], device=device, dtype=dtype)
                    # Preserve the stored BF16 words, not the unrounded
                    # source literals; test a genuinely noncontiguous view.
                    x = raw.T.contiguous().T.detach().requires_grad_()
                    norm = RangeSafeLayerNorm(4).to(device)
                    native = torch.nn.LayerNorm(4).to(device)
                    with torch.no_grad():
                        norm.weight.copy_(torch.tensor([.75, 1.25, -1., .5], device=device))
                        norm.bias.copy_(torch.tensor([.125, -.25, .5, -.125], device=device))
                    native.load_state_dict(norm.state_dict())
                    context = lambda: (torch.autocast(device_type=device, dtype=torch.bfloat16)
                                       if amp else nullcontext())
                    with context():
                        out = norm(x)
                        ordinary = native(x[[0, -1]])
                    torch.testing.assert_close(out[[0, -1]], ordinary, rtol=0, atol=0)
                    self.assertEqual(out.dtype, ordinary.dtype)

                    xr = x.detach().double().requires_grad_()
                    wr = norm.weight.detach().double().requires_grad_()
                    br = norm.bias.detach().double().requires_grad_()
                    # Independent reference centered in FP64, from
                    # actual input storage, with unmodified epsilon.
                    delta = xr - xr[..., :1].detach()
                    center = delta - delta.mean(-1, keepdim=True)
                    normalized = center / (center.square().mean(-1, keepdim=True)
                                           + norm.eps).sqrt()
                    ref = normalized*wr + br
                    tol = 8e-3 if amp else 3e-6
                    torch.testing.assert_close(out[1:6], ref.to(out.dtype)[1:6],
                                               rtol=tol, atol=tol)
                    # A nonuniform upstream isolates the learning signal;
                    # no squared-norm objective that hides a wrong center.
                    g = torch.tensor([1., 2., 4., 8.], device=device,
                                     dtype=out.dtype).expand_as(out).clone()
                    g[[0, -1]] = 0
                    actual = torch.autograd.grad(out, (x, norm.weight, norm.bias), g,
                                                 create_graph=True)
                    truth = torch.autograd.grad(ref, (xr, wr, br), g.double(),
                                                create_graph=True)
                    expected = truth[0].to(dtype).float()
                    scale = expected.abs().amax(-1, keepdim=True).clamp_min(1e-30)
                    torch.testing.assert_close(actual[0].float()/scale, expected/scale,
                                               rtol=1.6e-2 if amp else 3e-5,
                                               atol=1.6e-2 if amp else 3e-6)
                    for got, want in zip(actual[1:], truth[1:]):
                        torch.testing.assert_close(got, want.float(),
                                                   rtol=tol, atol=tol)

                    # Detached pivot/scale are a representation choice,
                    # not a detached feature path. Check a live mixed
                    # direction at a small but nonzero translated variance.
                    if not amp:
                        direction = torch.tensor([.25, -1., .5, 2.], device=device)
                        hv = torch.autograd.grad((actual[0][3]*direction).sum(),
                                                 (x, norm.weight))
                        hv_ref = torch.autograd.grad((truth[0][3]*direction.double()).sum(),
                                                     (xr, wr))
                        for got, want in zip(hv, hv_ref):
                            unit = want.abs().amax().clamp_min(1e-30)
                            torch.testing.assert_close(got.double()/unit, want/unit,
                                                       rtol=5e-5, atol=5e-6)
                    with torch.no_grad(), context():
                        torch.testing.assert_close(norm(x.detach()), out.detach(),
                                                   rtol=0, atol=0)
                        bad = raw[1:2].clone()
                        bad[0, 0] = float("inf")
                        mixed = norm(torch.cat((raw[1:2], bad)))
                        self.assertTrue(torch.isfinite(mixed[0]).all())
                        self.assertFalse(torch.isfinite(mixed[1]).all())
                        no_affine = RangeSafeLayerNorm(4, elementwise_affine=False).to(device)
                        plain = no_affine(raw[1:6])
                        torch.testing.assert_close(plain, normalized[1:6].to(plain.dtype),
                                                   rtol=tol, atol=tol)

    def test_range_safe_layer_norm_wide_rows_and_affine_vjp(self):
        """A finite wide row is not an empty/constant row; preserve epsilon."""
        from contextlib import nullcontext
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append(True)
            for amp in modes:
                with self.subTest(device=device, bf16=amp):
                    dtype = torch.bfloat16 if amp else torch.float32
                    raw = torch.tensor([
                        [1., 2., -3., 4.],
                        [1e20, -1e20, 1e20, -1e20],
                        [3e38, -3e38, -3e38, 3e38],
                        [1e20, 1e20, 1e20, 1e20],
                        [1e20, 1e20, 1.01e20, 1.02e20],
                        [-1e20, -1e20, -1.01e20, -1.02e20],
                    ], device=device).to(dtype)
                    # Noncontiguous layout, with independent learned affine.
                    x = raw.T.contiguous().T.detach().requires_grad_()
                    norm = RangeSafeLayerNorm(4).to(device)
                    native = torch.nn.LayerNorm(4).to(device)
                    with torch.no_grad():
                        norm.weight.copy_(torch.tensor([.75, 1.25, -1., .5], device=device))
                        norm.bias.copy_(torch.tensor([.125, -.25, .5, -.125], device=device))
                    native.load_state_dict(norm.state_dict(), strict=True)
                    self.assertEqual(tuple(norm.state_dict()), ("weight", "bias"))
                    ctx = (torch.autocast(device_type=device, dtype=torch.bfloat16)
                           if amp else nullcontext())
                    with ctx:
                        out = norm(x)
                        regular = native(x[:1])
                        self.assertEqual(out.dtype, regular.dtype)
                        torch.testing.assert_close(out[:1], regular, rtol=0, atol=0)
                    self.assertTrue(torch.isfinite(out).all())

                    # FP64 reference from the actual stored feature words.
                    # Translate only for independent numerical evaluation,
                    # keep the population denominator and original epsilon.
                    xr = x.detach().double().requires_grad_()
                    wr = norm.weight.detach().double().requires_grad_()
                    br = norm.bias.detach().double().requires_grad_()
                    delta = xr - xr[..., :1].detach()
                    center = delta - delta.mean(-1, keepdim=True)
                    ref = center / (center.square().mean(-1, keepdim=True)
                                    + norm.eps).sqrt() * wr + br
                    expected = ref.to(out.dtype)
                    tol = 8e-3 if out.dtype == torch.bfloat16 else 2e-5
                    torch.testing.assert_close(out, expected, rtol=tol, atol=tol)
                    g = torch.tensor([1., -.5, 2., 3.], device=device).expand_as(out)
                    got = torch.autograd.grad(out, (x, norm.weight, norm.bias), g)
                    truth = torch.autograd.grad(ref, (xr, wr, br), g.double())
                    self.assertTrue(all(torch.isfinite(v).all() for v in got))
                    # Compare small VJPs in a normal per-row unit, not with
                    # an absolute 1e-6 tolerance that hides underflow to zero.
                    expected_dx = truth[0].to(dtype).float()
                    unit = expected_dx.abs().amax(-1, keepdim=True).clamp_min(
                        torch.finfo(torch.float32).tiny)
                    torch.testing.assert_close(got[0].float()/unit, expected_dx/unit,
                                               rtol=1.6e-2 if amp else 3e-5,
                                               atol=1.6e-2 if amp else 3e-6)
                    for actual, reference in zip(got[1:], truth[1:]):
                        torch.testing.assert_close(actual, reference.float(),
                                                   rtol=1e-2 if amp else 3e-5,
                                                   atol=1e-2 if amp else 3e-6)

                    # Genuine non-finite inputs are not converted to finite
                    # normalized rows. No-grad uses the same guard.
                    bad = raw[:1].clone()
                    bad[0, 0] = float("inf")
                    with torch.no_grad():
                        self.assertFalse(torch.isfinite(norm(bad)).all())
                        self.assertTrue(torch.isfinite(norm(raw[1:])).all())

    def test_weighted_all_tiny_contractions_single_rounding(self):
        """Tiny stored products are rounded only after their exact sum."""
        from torch.utils.checkpoint import checkpoint
        from rgformer.components import _weighted_product_reduction

        def bits(a, b):
            return _product_reference_bits(sum(
                Fraction.from_float(float(x.detach())) * Fraction.from_float(float(y.detach()))
                for x, y in zip(a, b)))

        m = 2.**-149
        A = 2.**-124
        # A singleton product strictly above half a minimum subnormal:
        # the old 2**24 working product rounded to the exact midpoint.
        a = torch.tensor(2.**-75 * (1 + 2.**-23))
        b = torch.tensor(2.**-75 * (1 - 2.**-24))
        self.assertEqual(bits([a], [b]), 1)
        for sign in (1., -1.):
            w = a.reshape(1).clone().requires_grad_()
            bank = (sign*b).reshape(1, 1).clone().requires_grad_()
            y = _weighted_message_sum(w, bank)
            self.assertEqual(y.view(torch.int32).item(), bits(w, bank[:, 0]))
            g = a.reshape(1).clone().requires_grad_()
            zero = torch.zeros_like(w, requires_grad=True)
            dw, dm = torch.autograd.grad(_weighted_message_sum(zero, bank),
                                        (zero, bank), g, create_graph=True)
            self.assertEqual(dw.view(torch.int32).item(), bits(g, bank[:, 0]))
            self.assertEqual(dm.item(), 0.)
            dg, db = torch.autograd.grad(dw.sum(), (g, bank))
            torch.testing.assert_close(dg, bank[:, 0], atol=0., rtol=0.)
            torch.testing.assert_close(db, g.reshape_as(bank), atol=0., rtol=0.)

        # Ordinary, structural-zero, exact cancellation, subnormal midpoint
        # on both sides, and a sum that returns to the normal range.
        rows = torch.tensor([
            [0., A, 5*m, -A, 0., 0., 0., 0.],
            [0., -A, -5*m, A, 0., 0., 0., 0.],
            [0., A, 4*m, -A, 0., 0., 0., 0.],
            [0., -A, -4*m, A, 0., 0., 0., 0.],
            [0., A, 3*m, -A, 0., 0., 0., 0.],
            [0., A, 0., -A, 0., 0., 0., 0.],
            [A]*8,
            [0.]*8,
            [1., 2., 3., 4., 5., 6., 7., 8.],
        ])
        w = torch.full((8,), .125)
        ref = torch.tensor([bits(w, row) for row in rows], dtype=torch.int32)
        self.assertEqual(ref[:6].tolist(), [1, -2147483647, 0, -2147483648, 0, 0])
        for budget in (3, 65536):
            with self.subTest(budget=budget), patch(
                    "rgformer.components._WEIGHTED_REPAIR_ITEMS", budget):
                # Shared weights, transposed feature layout and non-reentrant
                # recomputation; the integer work must stream an oversized axis.
                wb = w[None, None].expand(2, 1, -1)
                bank = rows[None, None].expand(2, 2, -1, -1).transpose(-1, -2)
                bank = bank.clone().requires_grad_()
                y = checkpoint(_weighted_message_sum, wb, bank, use_reentrant=False)
                self.assertTrue(torch.equal(y.view(torch.int32), ref.expand_as(y)))
                with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                    inferred = _weighted_message_sum(wb, bank)
                self.assertTrue(torch.equal(inferred.view(torch.int32), ref.expand_as(y)))
                dm, = torch.autograd.grad(y, bank, torch.ones_like(y))
                torch.testing.assert_close(dm, wb.unsqueeze(-1).expand_as(bank),
                                           atol=0., rtol=0.)

                # The same stored products are the real weight VJP across
                # channels, including valid zero-weight edges.
                bank2 = rows[None].expand(2, -1, -1).clone().requires_grad_()
                w2 = torch.zeros(bank2.shape[:-1], requires_grad=True)
                g = w.expand(2, -1).clone().requires_grad_()
                dw, = torch.autograd.grad(_weighted_message_sum(w2, bank2),
                                          w2, g, create_graph=True)
                self.assertTrue(torch.equal(dw.view(torch.int32), ref.expand_as(dw)))
                dg, db = torch.autograd.grad(dw[0, 0], (g, bank2))
                torch.testing.assert_close(dg[0], rows[0], rtol=0., atol=0.)
                torch.testing.assert_close(db[0, 0], w, rtol=0., atol=0.)
                self.assertEqual(db[1].count_nonzero().item(), 0)

        # A true nonfinite factor is not an inactive edge; only the caller
        # may mask it. Empty axes retain native empty sum semantics.
        bad = torch.tensor([[float("inf"), 0.], [1., m]])
        out = _weighted_message_sum(torch.tensor([0., .75]), bad)
        self.assertTrue(torch.isnan(out[0]))
        self.assertEqual(out[1].view(torch.int32).item(), 1)
        self.assertTrue(torch.equal(_weighted_message_sum(
            torch.empty(0), torch.empty(0, 2)), torch.zeros(2)))
        # Local analytic forward AD passes through the value correction.
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(
                a.reshape(1, 1), torch.ones(1, 1))
            y = _weighted_product_reduction(dual, b.reshape(1, 1), -1)
            primal, tangent = torch.autograd.forward_ad.unpack_dual(y)
        self.assertEqual(primal.view(torch.int32).item(), 1)
        self.assertEqual(tangent.item(), b.item())

    def test_cgc_all_tiny_contraction_reaches_real_output(self):
        """A real shared-group CGC must not erase a signed aggregate tail."""
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        scale_gate_hidden_dims=[], activation="identity", dropout=0.)
        m = 2.**-149
        for chunk, replay in ((1, False), (3, True)):
            with self.subTest(chunk=chunk, replay=replay):
                net = ContinuousGeometryConvolution(2, 1, [1.], cfg, []).eval()
                with torch.no_grad():
                    for p in net.parameters():
                        p.zero_()
                    net.source.weight.copy_(torch.eye(2))
                    net.scales[0].kernel.last.bias[0] = 20.
                    net.out.weight[0, 2] = 1.
                x = torch.zeros(1, 2, 8, 2)
                row = torch.tensor([0., 2.**-124, 5*m, -2.**-124, 0., 0., 0., 0.])
                x[0, 0, :, 0] = row
                x[0, 1, :, 0] = -row
                x.requires_grad_()
                u = torch.zeros(1, 8, 3, requires_grad=True)
                def compute(features, references):
                    return net(features, ContinuousGeometry(references),
                               message_chunk=chunk)
                out = (checkpoint(compute, x, u, use_reentrant=False)
                       if replay else compute(x, u))
                self.assertEqual(out[0, :, 0, 0].view(torch.int32).tolist(),
                                 [1, -2147483647])
                out[0, :, 0, 0].sum().backward()
                expected = torch.full((2, 8), .125)
                expected[:, 0] = -.875
                torch.testing.assert_close(x.grad[0, :, :, 0], expected,
                                           atol=0., rtol=0.)
                self.assertTrue(torch.isfinite(u.grad).all())
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                    for p in net.parameters()))

    def test_weighted_message_sum_wide_channel_weight_vjp(self):
        maximum = torch.finfo(torch.float32).max
        # Actual stored FP32 values. In row 0 two individual products
        # overflow, in row 1 all products are finite but a partial sum
        # can overflow. The final signed dots are representable.
        g = torch.tensor([[[2.**120]*4], [[-2.**120]*4],
                          [[maximum, maximum, 0., 0.]]])
        m = torch.tensor([
            [[[2.**10, -2.**10, 2.**-4, 0.],
              [128., 128., -128., -64.],
              [2.**10, 2.**10, 0., 0.],
              [1., 2., 3., 4.],
              [2.**10, -2.**10, 0., 0.]]],
            [[[2.**10, -2.**10, 2.**-4, 0.],
              [128., 128., -128., -64.],
              [2.**10, 2.**10, 0., 0.],
              [1., 2., 3., 4.],
              [2.**10, -2.**10, 0., 0.]]],
            [[[maximum, -maximum, 0., 0.],
              [1., -1., maximum, 0.],
              [0., 0., 0., 0.],
              [.25, -.125, 0., 0.],
              [float("inf"), 0., 0., 0.]]],
        ])
        w = torch.zeros(m.shape[:-1])
        # fsum of exact FP64 products of the stored FP32 operands:
        # independent of either FP32 reduction and its work exponents.
        expected = torch.tensor([
            [math.fsum(float(a)*float(b) for a, b in zip(g[i, 0], row))
             for row in m[i, 0]] for i in range(3)], dtype=torch.float32)[:, None]
        raw = (g.unsqueeze(-2)*m).sum(dim=-1)
        self.assertTrue(torch.isnan(raw[0, 0, 0]))
        self.assertTrue(torch.isfinite(expected[0, 0, 0]))
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                weights = w.clone().requires_grad_()
                messages = m.clone().requires_grad_()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    y = _weighted_message_sum(weights, messages)
                dw, dm = torch.autograd.grad(y, (weights, messages), g)
                torch.testing.assert_close(dw, expected, atol=0., rtol=2e-6)
                # No change to ordinary rows, effective zero weights,
                # or the independent message derivative.
                torch.testing.assert_close(dw[:2, :, 3], raw[:2, :, 3],
                                           atol=0., rtol=0.)
                torch.testing.assert_close(dm, torch.zeros_like(dm), atol=0., rtol=0.)
                self.assertTrue(torch.isinf(dw[0, 0, 2]))
                self.assertTrue(torch.isinf(dw[2, 0, 4]))
                self.assertEqual(dw[2, 0, 0].item(), 0.)

    def test_weighted_message_sum_tiny_channel_weight_vjp(self):
        unit = 2.**-149
        width = 128
        # Multiple item rows share the same upstream: ordinary, tiny,
        # mixed sign, zero weight, and a finite maximum upstream paired
        # with zero message. Scale the *products*, not all upstreams
        # indiscriminately (which would overflow the maximum).
        g = torch.full((2, 2, 1, width), 2.**-80)
        g[1] = -g[1]
        g[..., -3] = unit
        g[..., -2] = torch.finfo(torch.float32).max
        g[..., -1] = 0.
        m = torch.zeros(2, 2, 1, 5, width)
        m[..., 0, :125] = 2.**-70
        m[..., 1, :125] = -2.**-70
        m[..., 1, :32] = 2.**-70
        m[..., 2, :125] = 2.**70  # ordinary product, original order
        m[..., 3, -3] = .75
        m[..., 3, :125] = 2.**-71
        m[..., 4, -1] = torch.finfo(torch.float32).max
        # Keep effective zero weights differentiable. All operands
        # used here are actually stored FP32 values, even in autocast.
        w = torch.full(m.shape[:-1], .25)
        w[..., 0] = 0.
        w[..., 4] = 0.
        old = (g.unsqueeze(-2)*m).sum(-1)
        ref = (g.double().unsqueeze(-2)*m.double()).sum(-1).float()
        self.assertEqual(old[..., :2].count_nonzero().item(), 0)
        self.assertGreater(ref[..., :2].abs().min().item(), 0.)
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                weights = w.clone().requires_grad_()
                messages = m.clone().requires_grad_()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    y = _weighted_message_sum(weights, messages)
                dw, dm = torch.autograd.grad(y, (weights, messages), g)
                torch.testing.assert_close(dw, ref, atol=unit, rtol=0.)
                torch.testing.assert_close(dw[..., 2], old[..., 2], atol=0., rtol=0.)
                torch.testing.assert_close(dm, g.unsqueeze(-2)*w.unsqueeze(-1),
                                           atol=0., rtol=0.)
                self.assertEqual(dw.dtype, torch.float32)
                self.assertTrue(torch.isfinite(dw).all())
        # Real nonfinite operands are not treated as padding or repaired
        # by the alternate arithmetic. Ordinary higher derivatives stay
        # bilinear even when both g and messages require gradients.
        bad_m = torch.tensor([[[float("inf"), 1.], [1., 2.]]])
        bad_w = torch.tensor([[0., .5]], requires_grad=True)
        bad_g = torch.tensor([[0., 1.]])
        bad_dw, = torch.autograd.grad(_weighted_message_sum(bad_w, bad_m),
                                      bad_w, bad_g)
        self.assertTrue(torch.isnan(bad_dw[0, 0]))
        self.assertEqual(bad_dw[0, 1].item(), 2.)
        m2 = torch.tensor([[[1., -2.], [3., 4.]]], requires_grad=True)
        w2 = torch.tensor([[.25, .75]], requires_grad=True)
        g2 = torch.tensor([[.5, -1.]], requires_grad=True)
        dw2, = torch.autograd.grad(_weighted_message_sum(w2, m2), w2, g2,
                                   create_graph=True)
        dg2, dm2 = torch.autograd.grad(dw2.sum(), (g2, m2))
        torch.testing.assert_close(dg2, m2.sum(-2), atol=0., rtol=0.)
        torch.testing.assert_close(dm2, g2.unsqueeze(-2).expand_as(m2),
                                   atol=0., rtol=0.)

    def test_weighted_message_sum_cancelling_channel_weight_vjp(self):
        """Weight gradients need the stored products' tails, not rounded products."""
        from torch.utils.checkpoint import checkpoint
        generator = torch.Generator().manual_seed(8501)
        g = torch.rand(4096, 2, generator=generator) + .25
        a = torch.rand(4096, generator=generator) + .25
        b = g[:, 0] * a / g[:, 1]
        m = torch.stack((a, -b), -1)[:, None, :]
        # Two stored FP32 factors have exact FP64 products; two terms
        # with opposite signs can be added exactly in the reference.
        ref = (g.double()[:, None, :] * m.double()).sum(-1).float()
        raw = (g[:, None, :] * m).sum(-1)
        self.assertGreater(((raw == 0) & (ref != 0)).sum().item(), 1000)

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for bf16 in (False, True):
                with self.subTest(device=device, bf16=bf16):
                    gg = g.to(device)
                    mm = m.to(device)
                    p = torch.zeros(mm.shape[:-1], device=device, requires_grad=True)
                    with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS", 91):
                        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                            y = _weighted_message_sum(p, mm)
                        dw, = torch.autograd.grad(y, p, gg)
                    torch.testing.assert_close(dw, ref.to(device), atol=0., rtol=0.)

                    # Odd-width dot, signed residuals, zero weight, exact
                    # cancellation, ordinary row and a wide-spread fallback.
                    # Transposed storage and a singleton shared upstream
                    # match grouped production aggregation.
                    stored = torch.tensor([[1., 2.**-25, -1., 0., 0.],
                                           [-1., -2.**-25, 1., 0., 0.],
                                           [1., 0., -1., 0., 0.],
                                           [1., 2., 3., 4., 5.],
                                           [1., 2.**-100, -1., 0., 0.]],
                                          device=device)
                    bank = stored.t().contiguous().t()[None, None].requires_grad_()
                    weights = torch.tensor([[[0., .25, .25, .25, .25]]],
                                           device=device, requires_grad=True)
                    upstream = torch.ones(1, 1, 5, device=device, requires_grad=True)
                    with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS", 7):
                        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                            y = checkpoint(_weighted_message_sum, weights, bank,
                                           use_reentrant=False)
                        dw, dm = torch.autograd.grad(y, (weights, bank), upstream,
                                                     create_graph=True)
                    expected = torch.tensor([[[2.**-25, -2.**-25, 0., 15., 0.]]],
                                            device=device)
                    # The last row exceeds the old two-word exponent span.
                    # Its selected stored-product dot is now rounded once.
                    expected[..., -1] = 2.**-100
                    torch.testing.assert_close(dw, expected, atol=0., rtol=0.)
                    torch.testing.assert_close(dm, weights[..., None] * upstream[..., None, :],
                                               atol=0., rtol=0.)
                    # Differentiate a selected repaired dot, not the
                    # frexp/TwoProduct implementation or a detached value.
                    h = torch.tensor([[[2., -3., 0., 1., 0.]]], device=device)
                    dg, db = torch.autograd.grad(dw, (upstream, bank), h)
                    torch.testing.assert_close(dg, (h[..., None] * bank).sum(-2),
                                               atol=0., rtol=0.)
                    torch.testing.assert_close(db, h[..., None] * upstream[..., None, :],
                                               atol=0., rtol=0.)

                    bad = torch.tensor([[[float("inf"), 1., 0.],
                                         [1., 2., 3.]]], device=device)
                    p_bad = torch.zeros(1, 2, device=device, requires_grad=True)
                    bad_g = torch.tensor([[0., 1., 1.]], device=device)
                    bad_dw, = torch.autograd.grad(_weighted_message_sum(p_bad, bad),
                                                   p_bad, bad_g)
                    self.assertTrue(torch.isnan(bad_dw[0, 0]))
                    self.assertEqual(bad_dw[0, 1].item(), 5.)

    def test_selected_weighted_reduction_wide_span_streamed_exact(self):
        """Stored-product sums survive wide cancellation, ties and true overflow."""
        from torch.utils.checkpoint import checkpoint
        from rgformer.components import _repair_selected_product_sum

        def bits(a, b):
            return _product_reference_bits(sum(
                Fraction.from_float(float(x)) * Fraction.from_float(float(y))
                for x, y in zip(a, b)))

        # The largest finite products cancel with a tiny residue well
        # outside the old common-unit span; sticky bits decide a midpoint.
        f = torch.finfo(torch.float32).max
        rows = torch.tensor([
            [2.**120, 2.**-100, -2.**120, 0., 0., 0., 0., 0., 0.],
            [-2.**120, -2.**-100, 2.**120, 0., 0., 0., 0., 0., 0.],
            [2.**100, 1., 2.**-24, 2.**-100, -2.**100, 0., 0., 0., 0.],
            [-2.**100, -1., -2.**-24, -2.**-100, 2.**100, 0., 0., 0., 0.],
            [f, -f, 2.**-146, 0., 0., 0., 0., 0., 0.],
            [1., 2., 3., 4., 5., 6., 7., 8., 0.],
        ])
        weights = torch.tensor([.125]*8+[0.])
        expected = torch.tensor([bits(weights, row) for row in rows],
                                dtype=torch.int32)
        # Transposed/grouped broadcast, odd width, both carry signs,
        # and a work budget smaller than a single legal reduction axis.
        for bf16 in (False, True):
            for budget in (3, 17, 65536):
                with self.subTest(bf16=bf16,budget=budget):
                    bank = rows[None,None].expand(2,2,-1,-1).transpose(-2,-1)
                    bank = bank.clone().requires_grad_()
                    w = weights[None,None].expand(2,1,-1).clone().requires_grad_()
                    with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS",budget):
                        with torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
                            out = checkpoint(_weighted_message_sum,w,bank,
                                             use_reentrant=False)
                        self.assertTrue(torch.equal(out.view(torch.int32),
                                                    expected.expand_as(out)))
                        with torch.no_grad():
                            self.assertTrue(torch.equal(_weighted_message_sum(w,bank),
                                                        out))
                        # Bilinear feature VJP and its broadcast reduction.
                        g = torch.full_like(out,.25)
                        dm, = torch.autograd.grad(out,bank,g)
                        torch.testing.assert_close(dm,g.unsqueeze(-2)*w.unsqueeze(-1),
                                                   atol=0.,rtol=0.)

        upstream = torch.tensor([2.**120,2.**120,1.,1.,1.,1.,1.],
                                requires_grad=True)
        m = torch.tensor([[2.**120,-2.**120,2.**-100,0.,0.,0.,0.],
                          [-2.**120,2.**120,-2.**-100,0.,0.,0.,0.],
                          [2.**120,2.**120,0.,0.,0.,0.,0.],
                          [-2.**120,-2.**120,0.,0.,0.,0.,0.],
                          [0.,0.,1.,2.,3.,4.,5.],
                          [0.,0.,float("inf"),0.,0.,0.,0.]],
                         requires_grad=True)
        w = torch.zeros(len(m),requires_grad=True)
        with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS",3):
            dw, = torch.autograd.grad(_weighted_message_sum(w,m),w,upstream,
                                      create_graph=True)
        expected = torch.tensor([bits(upstream.detach(),row.detach()) for row in m[:5]],
                                dtype=torch.int32)
        self.assertTrue(torch.equal(dw[:5].view(torch.int32),expected))
        self.assertTrue(torch.isposinf(dw[5]))
        # Use a finite bank for the bilinear higher-order derivative.
        # Genuine nonfinite rows retain native nonfinite propagation.
        finite_bank = m[:5].detach().clone().requires_grad_()
        wf = torch.zeros(len(finite_bank),requires_grad=True)
        with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS",3):
            dwf, = torch.autograd.grad(_weighted_message_sum(wf,finite_bank),wf,
                                       upstream,create_graph=True)
        dg, db = torch.autograd.grad(dwf[0],(upstream,finite_bank))
        torch.testing.assert_close(dg,finite_bank[0],rtol=0.,atol=0.)
        torch.testing.assert_close(db[0],upstream,rtol=0.,atol=0.)
        self.assertEqual(db[1:].count_nonzero().item(),0)

        # Local correction's JVP follows its native differentiable dot.
        a = torch.tensor([[1.,2.**-100,-1.]])
        b = torch.ones_like(a)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(a,torch.ones_like(a))
            out = _repair_selected_product_sum((dual*b).sum(-1),
                                               torch.tensor([True]),dual,b)
            primal, tangent = torch.autograd.forward_ad.unpack_dual(out)
        self.assertEqual(primal.item(),2.**-100)
        self.assertEqual(tangent.item(),3.)

    def test_cgc_wide_span_residual_reaches_real_output_and_dynamic_weight(self):
        """The same exact signed contraction is needed in the softmax VJP."""
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=2,kernel_hidden_dims=[],
                        position_hidden_dims=[],weight_hidden_dims=[],
                        scale_gate_hidden_dims=[],activation="identity",dropout=0.)
        for bf16 in (False,True):
            for sign in (1.,-1.):
                for chunk,replay in ((1,False),(3,True)):
                    with self.subTest(bf16=bf16,sign=sign,chunk=chunk,replay=replay):
                        net = ContinuousGeometryConvolution(2,1,[1.],cfg,[]).eval()
                        with torch.no_grad():
                            for p in net.parameters():
                                p.zero_()
                            net.source.weight.copy_(torch.eye(2))
                            net.scales[0].kernel.last.bias[0] = 20.
                            net.out.weight[0,2] = 1.
                        x = torch.zeros(1,2,8,2)
                        x[0,:,:4,0] = sign*torch.tensor([0.,1.,2.**-100,-1.])
                        x[0,:,4,1] = 1.
                        x.requires_grad_()
                        u = torch.zeros(1,8,3,requires_grad=True)
                        def compute(f,r):
                            return net(f,ContinuousGeometry(r),message_chunk=chunk)
                        with torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
                            out = (checkpoint(compute,x,u,use_reentrant=False)
                                   if replay else compute(x,u))
                        out[0,:,0,0].float().sum().backward()
                        self.assertEqual(out[0,0,0,0].item(),sign*2.**-103)
                        self.assertEqual(
                            net.scales[0].weight.mlp.first.weight.grad[0,3].item(),
                            -sign*2.**-105)
                        self.assertTrue(torch.isfinite(x.grad).all())
                        self.assertTrue(torch.isfinite(u.grad).all())
                        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                            for p in net.parameters()))

    def test_weighted_message_sum_cancelling_product_and_reduction_tails(self):
        # Exact independent double products of the stored FP32 operands.
        # The two-term case loses product tails, the odd three-term case
        # loses a genuine small addend even though each product is exact.
        generator = torch.Generator().manual_seed(8401)
        p = torch.rand(4096, 2, generator=generator)
        p = p / p.sum(-1, keepdim=True)
        a = torch.rand(4096, generator=generator) + .25
        b = p[:, 0] * a / p[:, 1]
        m = torch.stack((a, -b), dim=-1)[..., None]
        expected = (p.double()[..., None] * m.double()).sum(-2).float()
        old = (p[..., None] * m).sum(-2)
        self.assertGreater(((old == 0) & (expected != 0)).sum().item(), 1000)

        from torch.utils.checkpoint import checkpoint
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for bf16 in (False, True):
                with self.subTest(device=device, bf16=bf16):
                    pw, mw = p.to(device), m.to(device)
                    with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS", 97):
                        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                            actual = _weighted_message_sum(pw, mw)
                    torch.testing.assert_close(actual, expected.to(device), atol=0., rtol=0.)

                    # Noncontiguous channel bank (EMA's transposed layout),
                    # odd item count, exact cancellation, ordinary noncandidate,
                    # zero-weight lane and nonfinite input (not padding).
                    weights = torch.tensor([[.5, .25, .25, 0., 0.]],
                                           device=device).requires_grad_()
                    bank = torch.tensor([[1., 2.**-25, -2., 7., 0.],
                                         [-1., -2.**-25, 2., 0., 0.],
                                         [1., 0., -2., 0., 0.],
                                         [1., 2., 3., 5., 0.]],
                                        device=device)[None].transpose(-1,-2).requires_grad_()
                    ref = (weights.detach().double()[..., None] *
                           bank.detach().double()).sum(-2).float()
                    self.assertEqual(ref[0,0].item(), 2.**-27)
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                        out = checkpoint(_weighted_message_sum, weights, bank,
                                         use_reentrant=False)
                    torch.testing.assert_close(out, ref, atol=0., rtol=0.)
                    with torch.no_grad():
                        torch.testing.assert_close(_weighted_message_sum(weights, bank),
                                                   out, atol=0., rtol=0.)
                    g = torch.tensor([[.5, -.25, .125, 2.]], device=device)
                    dw, dm = torch.autograd.grad(out, (weights, bank), g, create_graph=True)
                    torch.testing.assert_close(dw, (g[:, None] * bank).sum(-1),
                                               atol=0., rtol=0.)
                    torch.testing.assert_close(dm, weights[..., None] * g[:, None],
                                               atol=0., rtol=0.)
                    d2, = torch.autograd.grad(dm.sum(), weights)
                    torch.testing.assert_close(d2, g.sum(-1, keepdim=True).expand_as(weights),
                                               atol=0., rtol=0.)
                    # Real nonfinite products keep their native result.
                    # Finite wide-spread cancellation now retains the tail.
                    bad = torch.tensor([[float("inf")], [1.]], device=device)
                    self.assertTrue(torch.isnan(_weighted_message_sum(
                        torch.tensor([0., 1.], device=device), bad)).all())
                    wide_p = torch.full((3,), .25, device=device)
                    wide_m = torch.tensor([[1.], [2.**-100], [-1.]], device=device)
                    torch.testing.assert_close(_weighted_message_sum(wide_p, wide_m),
                                               torch.tensor([2.**-102], device=device),
                                               atol=0., rtol=0.)

    def test_weighted_message_sum_tiny_products_and_bilinear_vjp(self):
        unit = 2.**-149
        k = 128
        # Separate ordinary, tiny positive/negative, mixed-sign and zero
        # channels in the same grouped/chunked layout. Every tiny product
        # is below half a subnormal, but several sums are representable.
        w = torch.full((2, 2, 1, k), 1./k)
        w[1, :, :, 0] = 0.
        m = torch.empty(2, 2, 1, k, 5)
        m[..., 0] = 1.25
        m[..., 1] = 16*unit
        m[..., 2] = -24*unit
        m[..., 3] = 12*unit
        m[..., :32, 3] = -8*unit
        m[..., 4] = 0.
        m[1, :, :, 0, 1] = 1.e30  # effective zero weight, finite message
        w.requires_grad_()
        m.requires_grad_()
        old = (w[..., None]*m).sum(-2)
        self.assertEqual(old[..., 1:4].count_nonzero().item(), 0)
        ref = (w.double()[..., None]*m.double()).sum(-2).float()
        y = _weighted_message_sum(w, m)
        torch.testing.assert_close(y, ref, rtol=0., atol=0.)
        with torch.no_grad():
            torch.testing.assert_close(_weighted_message_sum(w, m), y, rtol=0., atol=0.)
        torch.testing.assert_close(y[..., 0], old[..., 0], rtol=0., atol=0.)
        # A large upstream on a tiny message and a small upstream on a
        # zero-weight edge use the true bilinear VJP, not scaled inputs.
        g = torch.tensor([.5, 2.**100, -2.**100, 2.**90, 2.**-100])
        g = g.expand_as(y).clone().requires_grad_()
        # Avoid a genuinely overflowing channel in the derivative while
        # keeping the effective-zero-edge forward case above.
        small_m = m.detach().clone()
        small_m[1, :, :, 0, 1] = 2.**-40
        small_m.requires_grad_()
        out = _weighted_message_sum(w, small_m)
        dw, dm = torch.autograd.grad(out, (w, small_m), g, create_graph=True)
        torch.testing.assert_close(dw, (g[..., None, :]*small_m).sum(-1),
                                   rtol=0., atol=0.)
        torch.testing.assert_close(dm, g[..., None, :]*w[..., None], rtol=0., atol=0.)
        h, = torch.autograd.grad(dm.sum(), w)
        torch.testing.assert_close(h, g.sum(-1)[..., None].expand_as(w), rtol=0., atol=0.)
        # Real nonfinite products propagate, rather than being mistaken
        # for padding. GC masks rejected edges before invoking the helper.
        bad = torch.tensor([[[float("inf"), 16*unit], [1., 16*unit]]])
        bad_w = torch.tensor([[0., .5]])
        z = _weighted_message_sum(bad_w, bad)
        self.assertTrue(torch.isnan(z[0, 0]))
        self.assertEqual(z[0, 1].item(), 8*unit)

    @staticmethod
    def _softmax_pairwise_reference(logits, upstream, dim=-1):
        # Independent FP64 Jacobian pair contributions, not p*(g-dot).
        # The dominant entry's own j=i term is exactly zero, even if
        # the reference probability is rounded to one.
        p = logits.detach().double().movedim(dim, -1).softmax(-1)
        g = upstream.detach().double().movedim(dim, -1)
        terms = ((p.unsqueeze(-1) * p.unsqueeze(-2)) *
                 (g.unsqueeze(-1) - g.unsqueeze(-2)))
        return terms.sum(-1).movedim(-1, dim)

    def test_gc_selected_quotient_exact_wide_span_and_rounding(self):
        """Wide-span near-root repair, exact quotient and stored D semantics."""
        from torch.utils.checkpoint import checkpoint
        from rgformer._fp32_words import _round_fp32_radix_divide_square

        # Build independent integer numerators at exact rational midpoints
        # and one 2**-298 unit on either side. In particular the nonzero
        # division remainder must participate in rounding as sticky.
        cases, denominators, expected = [], [], []
        for d in (EPS, 1., 1.5, 2.000001, 2.**60):
            d = float(torch.tensor(d))
            divisor = Fraction.from_float(d)**2
            for midpoint in (Fraction(1, 1 << 150),
                             Fraction(3, 1 << 150),
                             Fraction((1 << 24)-1, 1 << 150),
                             Fraction((1 << 24)+1, 1 << 24),
                             Fraction((1 << 24)+3, 1 << 24),
                             Fraction((1 << 128)-(1 << 103))):
                center = midpoint * divisor * (1 << 298)
                self.assertEqual(center.denominator, 1)
                for offset in (-1, 0, 1):
                    for sign in (1, -1):
                        n = sign * (center.numerator + offset)
                        self.assertLess(abs(n).bit_length(), 21*30)
                        # Deliberately signed digits, not pre-canonical.
                        a = abs(n)
                        cases.append([sign*((a >> (30*i)) & ((1 << 30)-1))
                                      for i in range(21)])
                        denominators.append(d)
                        expected.append(_rational_reference_bits(
                            Fraction(n, 1 << 298) / divisor))
        result = _round_fp32_radix_divide_square(
            torch.tensor(cases, dtype=torch.int64), torch.tensor(denominators))
        self.assertEqual(result.view(torch.int32).tolist(), expected)

        # Real normalization: duplicate zero upstreams, a distinct tiny
        # upstream, valid zero weight, and invalid NaN. Wide exponent
        # spans defeated the old shared-exponent fallback, even when
        # the true tail was normal. Exercise streaming and noncontiguity.
        m = 2.**-149
        w0 = torch.tensor([[.5,.0,.5,.5,.5,0.],
                           [.5,.5,.5,.5,.5,0.],
                           [.5,.5,.5,.5,.5,0.],
                           [.5,.5,.5,.5,.5,0.]])
        g0 = torch.tensor([[0.,0.,1.,2.**-100,-1.,float("nan")],
                           [0.,0.,1.,16*m,-1.,float("nan")],
                           [0.,0.,1.,m,-1.,float("nan")],
                           [0.,0.,1.,0.,-1.,float("nan")]])
        mask = torch.tensor([True]*5+[False]).reshape(1,1,-1)
        for sign in (1.,-1.):
            for budget, replay in ((3,True),(65536,False)):
                with self.subTest(sign=sign,budget=budget,replay=replay):
                    w = w0.repeat(2,1,1).transpose(0,1).requires_grad_()
                    g = (sign*g0).repeat(2,1,1).transpose(0,1).requires_grad_()
                    d = EPS + w.detach().sum(-1,keepdim=True)
                    with patch("rgformer.convolution._WEIGHTED_REPAIR_ITEMS",budget), patch(
                            "rgformer.components._WEIGHTED_REPAIR_ITEMS",budget):
                        with torch.autocast("cpu",dtype=torch.bfloat16):
                            fn = lambda x: _normalize_gc_weights(x,mask)
                            p = checkpoint(fn,w,use_reentrant=False) if replay else fn(w)
                        a, = torch.autograd.grad(p,w,g,create_graph=True)
                    self.assertTrue(torch.equal(p,w.detach()/d))
                    for i in range(4):
                        mass = [Fraction.from_float(float(x)) for x in w0[i,:5]]
                        vals = [Fraction.from_float(float(x)) for x in g[i,0,:5].detach()]
                        divisor = Fraction.from_float(float(d[i,0,0]))**2
                        for j in (0,1,3):
                            n = sum(x*(vals[j]-v) for x,v in zip(mass,vals))
                            n += Fraction.from_float(EPS)*vals[j]
                            bits = _rational_reference_bits(n/divisor)
                            self.assertEqual(a[i,0,j].view(torch.int32).item(),bits)
                            self.assertEqual(a[i,1,j].view(torch.int32).item(),bits)
                    self.assertEqual(a[...,5].count_nonzero().item(),0)
                    # Live quotient graph still supplies mixed upstream
                    # and weight derivatives, rather than bit arithmetic.
                    mixed, hessian = torch.autograd.grad(a[0,0,0],(g,w))
                    rw = w[0,0,:5].detach().double().requires_grad_()
                    rg = g[0,0,:5].detach().double().requires_grad_()
                    rp = rw/(EPS+rw.sum())
                    ra, = torch.autograd.grad(rp,rw,rg,create_graph=True)
                    rm,rh = torch.autograd.grad(ra[0],(rg,rw))
                    torch.testing.assert_close(mixed[0,0,:5],rm.float(),rtol=4e-6,atol=1e-8)
                    torch.testing.assert_close(hessian[0,0,:5],rh.float(),rtol=4e-6,atol=1e-8)
                    self.assertEqual(mixed[...,5].count_nonzero().item(),0)
        # True nonfinite upstreams must not be reconstructed as finite.
        w = torch.full((4,),.5,requires_grad=True)
        a, = torch.autograd.grad(_normalize_gc_weights(w,torch.ones_like(w,dtype=torch.bool)),
                                 w,torch.tensor([0.,1.,float("inf"),-1.]))
        self.assertFalse(torch.isfinite(a).all())

    def test_gc_wide_span_quotient_reaches_dynamic_weight(self):
        """Two real GC groups retain a tiny competitive parameter gradient."""
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=2,kernel_hidden_dims=[],
                        position_hidden_dims=[],weight_hidden_dims=[],
                        stats_hidden_dims=[],scale_gate_hidden_dims=[],
                        include_unweighted_mean=False,use_eigenvalues=False)
        for bf16 in (False,True):
            for sign in (1.,-1.):
                for chunk,replay in ((1,False),(2,True)):
                    with self.subTest(bf16=bf16,sign=sign,replay=replay):
                        net = GeometryConvolution(2,1,[6],cfg).eval()
                        with torch.no_grad():
                            for p in net.parameters():
                                p.zero_()
                            net.source.weight.copy_(torch.eye(2))
                            net.scales[0].kernel.last.bias[0] = 20.
                            net.out.weight[0,2] = 1.
                        xyz = torch.zeros(2,6,3)
                        mask = torch.tensor([[True]*5+[False],[False]*6])
                        xyz[~mask] = float("nan")
                        ids = torch.zeros(2,2,dtype=torch.long)
                        am = torch.tensor([[True,False],[False,False]])
                        anchors = torch.zeros(2,2,3)
                        anchors[~am] = float("nan")
                        geom = geometry((xyz,mask,anchors,am,ids),6,1)
                        target,a,b,c = [int(i) for i in geom.indices[0,0].tolist()
                                        if i not in (0,5)]
                        x = torch.zeros(2,2,6,2)
                        x[:,:,target,1] = 1.
                        x[:,:,a,0] = 1.
                        x[:,:,b,0] = 2.**-100
                        x[:,:,c,0] = -1.
                        x = x.masked_fill(~mask[:,None,:,None],float("nan")).requires_grad_()
                        fn = lambda f: net(f,geom,message_chunk=chunk)
                        with torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
                            y = checkpoint(fn,x,use_reentrant=False) if replay else fn(x)
                        grad = torch.zeros_like(y)
                        grad[0,:,0,0] = sign
                        y.backward(grad)
                        actual = net.scales[0].weight.mlp.first.weight.grad[0,3]
                        d = float(torch.tensor(2.5+EPS))
                        expected = -sign*2*.25*.5*2.**-100/d**2
                        self.assertNotEqual(actual.item(),0.)
                        torch.testing.assert_close(actual,actual.new_tensor(expected),
                                                   rtol=.008 if bf16 else 3e-6,atol=0.)
                        self.assertTrue(torch.isfinite(x.grad).all())
                        self.assertEqual(x.grad.masked_select(
                            ~mask[:,None,:,None].expand_as(x)).count_nonzero().item(),0)
                        self.assertEqual(y[1].count_nonzero().item(),0)
                        self.assertEqual(y[0,:,1].count_nonzero().item(),0)

    def test_gc_all_tiny_quotient_exact_rounding(self):
        """Stored-factor GC all-tiny VJP, not a scaled floating sum."""
        from torch.utils.checkpoint import checkpoint

        m = 2.**-149
        # Amplified and unamplified rows, cancellation across a wide
        # exponent span, signed zeros, a distinct stored subnormal at
        # zero weight, and a tiny common EPS gradient.
        weights = torch.tensor([
            [.125, 2.**-129, 2.**-129, 2.**-129, 0., 0., 0.],
            [.125, 2.**-130, 2.**-130, 2.**-130, 0., 0., 0.],
            [2., 2.**-125, 2.**-125, 2.**-125, 0., 0., 0.],
            [.125, .125, .125, .125, .125, 0., 0.],
            [.125, .125, .125, .125, .125, 0., 0.],
            [0., 0., 0., 0., 0., 0., 0.],
        ])
        upstream = torch.tensor([
            [0., 1., 2.**-25, -1., -0., m, float("nan")],
            [0., 1., 2.**-26, -1., -0., m, float("nan")],
            [0., 1., 2.**-22, -1., -0., m, float("nan")],
            [0., 46*m, -9*m, 28*m, -0., m, float("nan")],
            [64*m, 64*m, 64*m, 64*m, 64*m, 64*m, float("nan")],
            [0., 0., 0., 0., 0., 0., float("nan")],
        ])
        mask = torch.tensor([True]*6+[False]).reshape(1,1,-1)
        for sign in (1., -1.):
            for budget, replay in ((3,True),(65536,False)):
                with self.subTest(sign=sign,budget=budget,replay=replay):
                    w = weights.repeat(2,1,1).transpose(0,1).requires_grad_()
                    g = (sign*upstream).repeat(2,1,1).transpose(0,1).requires_grad_()
                    d = EPS + w.detach().sum(-1,keepdim=True)
                    with patch("rgformer.convolution._WEIGHTED_REPAIR_ITEMS",budget), patch(
                            "rgformer.components._WEIGHTED_REPAIR_ITEMS",budget):
                        with torch.autocast("cpu",dtype=torch.bfloat16):
                            fn = lambda x: _normalize_gc_weights(x,mask)
                            p = checkpoint(fn,w,use_reentrant=False) if replay else fn(w)
                        a, = torch.autograd.grad(p,w,g,create_graph=True)
                    self.assertTrue(torch.equal(p,w.detach()/d))
                    for i in range(weights.shape[0]-1):
                        for group in range(2):
                            mass = [Fraction.from_float(float(x)) for x in w[i,group,:6].detach()]
                            vals = [Fraction.from_float(float(x)) for x in g[i,group,:6].detach()]
                            divisor = Fraction.from_float(float(d[i,group,0]))**2
                            expected = [_rational_reference_bits((
                                sum(x*(v-y) for x,y in zip(mass,vals))
                                + Fraction.from_float(EPS)*v)/divisor) for v in vals]
                            self.assertEqual(a[i,group,:6].view(torch.int32).tolist(),expected)
                    self.assertEqual(a[-1].count_nonzero().item(),0)
                    self.assertEqual(a[...,6].count_nonzero().item(),0)
                    self.assertEqual(a[0,0,0].item(),-sign*2*m)
                    # The selected first-order values are repaired, not
                    # detached from the original differentiable quotient.
                    # Compare the whole live graph against the unrepaired
                    # arithmetic, then use a well-conditioned tiny row for
                    # an independent mixed derivative check. The extreme
                    # dominant lane's higher derivative itself subtracts
                    # nearly equal values in the original FP32 graph.
                    mixed, hessian = torch.autograd.grad(a[0,0,0],(g,w),
                                                        retain_graph=True)
                    with patch("rgformer.convolution._repair_gc_weight_vjp",
                               side_effect=lambda w,g,d,ordinary,c: ordinary):
                        legacy_p = _normalize_gc_weights(w,mask)
                        legacy, = torch.autograd.grad(legacy_p,w,g,create_graph=True)
                    lm,lh = torch.autograd.grad(legacy[0,0,0],(g,w))
                    torch.testing.assert_close(mixed,lm,rtol=0.,atol=0.)
                    torch.testing.assert_close(hessian,lh,rtol=0.,atol=0.)
                    self.assertTrue(torch.isfinite(mixed).all())
                    self.assertTrue(torch.isfinite(hessian).all())
                    stable_mixed, = torch.autograd.grad(a[3,0,0],g)
                    rw = w[3,0,:6].detach().double().requires_grad_()
                    rg = g[3,0,:6].detach().double().requires_grad_()
                    rp = rw/(EPS+rw.sum())
                    ra, = torch.autograd.grad(rp,rw,rg,create_graph=True)
                    rm, = torch.autograd.grad(ra[0],rg)
                    torch.testing.assert_close(stable_mixed[3,0,:6],rm.float(),
                                               rtol=5e-6,atol=1e-8)
                    self.assertEqual(mixed[...,6].count_nonzero().item(),0)
        # A single valid key still has an EPS derivative. Test a case
        # without a competitor and retain the genuine nonfinite policy.
        for mass in (0., .125, 2.):
            w = torch.tensor([mass],requires_grad=True)
            g = torch.tensor([64*m])
            p = _normalize_gc_weights(w,torch.ones_like(w,dtype=torch.bool))
            a, = torch.autograd.grad(p,w,g)
            d = EPS + w.detach().sum()
            expected = _rational_reference_bits(Fraction.from_float(EPS)
                * Fraction.from_float(float(g[0])) / Fraction.from_float(float(d))**2)
            self.assertEqual(a.view(torch.int32).item(),expected)
        w = torch.tensor([.125,.125],requires_grad=True)
        a, = torch.autograd.grad(_normalize_gc_weights(w,torch.ones_like(w,dtype=torch.bool)),
                                 w,torch.tensor([float("inf"),0.]))
        self.assertFalse(torch.isfinite(a).all())

    def test_gc_all_tiny_quotient_real_grouped_edge_vjp(self):
        """Actual GC weights receive the once-rounded tiny quotient."""
        from torch.utils.checkpoint import checkpoint
        import rgformer.convolution as conv

        cfg = gc_config(bottleneck_dim=2,kernel_hidden_dims=[],
                        position_hidden_dims=[],weight_hidden_dims=[],
                        stats_hidden_dims=[],scale_gate_hidden_dims=[],
                        include_unweighted_mean=False,use_eigenvalues=False)
        m = 2.**-149
        for bf16 in (False,True):
            for replay in (False,True):
                with self.subTest(bf16=bf16,replay=replay):
                    net = GeometryConvolution(2,1,[6],cfg).eval()
                    with torch.no_grad():
                        for parameter in net.parameters():
                            parameter.zero_()
                        net.source.weight.copy_(torch.eye(2))
                        net.scales[0].kernel.last.bias[0] = 20.
                        net.scales[0].weight.mlp.first.weight[0,3] = 1.
                        net.scales[0].weight.mlp.first.bias[0] = -3.
                        net.out.weight[0,2] = 1.
                    xyz = torch.zeros(2,6,3)
                    mask = torch.tensor([[True]*5+[False],[False]*6])
                    xyz[~mask] = float("nan")
                    ids = torch.zeros(2,2,dtype=torch.long)
                    am = torch.tensor([[True,False],[False,False]])
                    anchors = torch.zeros(2,2,3)
                    anchors[~am] = float("nan")
                    geom = geometry((xyz,mask,anchors,am,ids),6,1)
                    target,a,b,c = [int(i) for i in geom.indices[0,0].tolist()
                                    if i not in (0,5)]
                    # BF16 cannot store FP32 minsub. In that mode use
                    # ordinary stored features and a separate normal
                    # output cotangent, so their FP32 product is tiny.
                    unit = 2.**-100 if bf16 else m
                    cotangent = 2.**-49 if bf16 else 1.
                    x = torch.zeros(2,2,6,2)
                    x[0,:,target,1] = 1.
                    for group,sign in enumerate((1.,-1.)):
                        x[0,group,a,0] = sign*46*unit
                        x[0,group,b,0] = -sign*9*unit
                        x[0,group,c,0] = sign*28*unit
                    x = x.masked_fill(~mask[:,None,:,None],float("nan")).requires_grad_()
                    # Observe real normalization tensors, never replace
                    # their weights, upstream, forward or backward.
                    records = []
                    original = conv._normalize_gc_weights
                    def observe(w,valid):
                        p = original(w,valid)
                        if w.requires_grad and p.requires_grad:
                            w.retain_grad()
                            p.retain_grad()
                            records.append((w,p,valid))
                        return p
                    fn = lambda f: net(f,geom,message_chunk=2)
                    with patch("rgformer.convolution._normalize_gc_weights",observe):
                        with torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
                            y = checkpoint(fn,x,use_reentrant=False) if replay else fn(x)
                        grad = torch.zeros_like(y)
                        grad[0,:,0,0] = cotangent
                        y.backward(grad)
                    checked = 0
                    for w,p,valid in records:
                        if w.grad is None or p.grad is None:
                            continue
                        d = EPS + w.detach().sum(-1,keepdim=True)
                        for group in range(2):
                            live = valid[0,0,0]
                            mass = [Fraction.from_float(float(v)) for v in w[0,group,0,live].detach()]
                            vals = [Fraction.from_float(float(v)) for v in p.grad[0,group,0,live]]
                            divisor = Fraction.from_float(float(d[0,group,0,0]))**2
                            self.assertTrue(any(vals))
                            self.assertLess(float(d[0,group,0,0]),1.)
                            expected = [_rational_reference_bits((
                                sum(a*(v-b) for a,b in zip(mass,vals))
                                + Fraction.from_float(EPS)*v)/divisor) for v in vals]
                            self.assertEqual(w.grad[0,group,0,live].view(torch.int32).tolist(),expected)
                            checked += 1
                        self.assertEqual(w.grad.masked_select(~valid.expand_as(w)).count_nonzero().item(),0)
                    self.assertGreaterEqual(checked,2)
                    self.assertTrue(torch.isfinite(x.grad).all())
                    self.assertEqual(x.grad.masked_select(
                        ~mask[:,None,:,None].expand_as(x)).count_nonzero().item(),0)
                    self.assertEqual(y[1].count_nonzero().item(),0)
                    self.assertEqual(y[0,:,1].count_nonzero().item(),0)

    def test_gc_finite_range_quotient_exact_rounding(self):
        """Finite range failures must not erase another lane's quotient."""
        from torch.utils.checkpoint import checkpoint
        import rgformer.convolution as conv

        maximum = torch.finfo(torch.float32).max
        # D<1 combined numerator, wide centered difference, overflowing
        # residual, nonfinite weighted estimate, valid zero weights and
        # very large D. Each row has one invalid NaN upstream.
        rows = [
            ([.125]*4, [0.,2.**126,2.**60,-2.**126]),
            ([.125]*4, [0.,maximum,2.**60,-maximum]),
            ([.5,.5,.5,0.], [maximum,maximum,maximum,-maximum]),
            ([.5]*4, [maximum,maximum,maximum,-maximum]),
            ([.7]*10, [maximum]*10),
            ([2.**126,2.**126,0.,0.], [maximum,-maximum,1.,-maximum]),
            ([.125,.125,0.,.125,.125], [0.,2.**126,0.,2.**60,-2.**126]),
        ]
        width = 11
        w0 = torch.tensor([w+[0.]*(width-len(w)) for w,g in rows])
        g0 = torch.tensor([g+[float("nan")]*(width-len(g)) for w,g in rows])
        mask = torch.tensor([[True]*len(w)+[False]*(width-len(w))
                             for w,g in rows]).unsqueeze(1)
        for sign in (1.,-1.):
            for budget,replay in ((3,True),(65536,False)):
                with self.subTest(sign=sign,budget=budget,replay=replay):
                    w = w0.repeat(2,1,1).transpose(0,1).requires_grad_()
                    g = (sign*g0).repeat(2,1,1).transpose(0,1).requires_grad_()
                    d = EPS + w.detach().sum(-1,keepdim=True)
                    fn = lambda x: conv._normalize_gc_weights(x,mask)
                    with patch("rgformer.convolution._WEIGHTED_REPAIR_ITEMS",budget), patch(
                            "rgformer.components._WEIGHTED_REPAIR_ITEMS",budget):
                        with torch.autocast("cpu",dtype=torch.bfloat16):
                            p = checkpoint(fn,w,use_reentrant=False) if replay else fn(w)
                            a, = torch.autograd.grad(p,w,g,create_graph=True)
                    self.assertTrue(torch.equal(p,w.detach()/d))
                    for i,(ww,gg) in enumerate(rows):
                        mass = [Fraction.from_float(float(v)) for v in w0[i,:len(ww)]]
                        vals = [Fraction.from_float(float(v)) for v in g[i,0,:len(gg)].detach()]
                        divisor = Fraction.from_float(float(d[i,0,0]))**2
                        bits = [_rational_reference_bits((
                            sum(x*(v-b) for x,b in zip(mass,vals))
                            + Fraction.from_float(EPS)*v)/divisor) for v in vals]
                        for group in (0,1):
                            self.assertEqual(a[i,group,:len(ww)].view(torch.int32).tolist(),bits)
                    self.assertEqual(a.masked_select(~mask.expand_as(a)).count_nonzero().item(),0)
                    # The selected small-D lane still differentiates through
                    # the original live quotient with respect to upstream.
                    mixed, = torch.autograd.grad(a[0,0,0],g)
                    rw = w[0,0,:4].detach().double().requires_grad_()
                    rg = g[0,0,:4].detach().double().requires_grad_()
                    rp = rw/(EPS+rw.sum())
                    ra, = torch.autograd.grad(rp,rw,rg,create_graph=True)
                    rm, = torch.autograd.grad(ra[0],rg)
                    torch.testing.assert_close(mixed[0,0,:4],rm.float(),rtol=4e-6,atol=0.)
                    self.assertEqual(mixed.masked_select(~mask.expand_as(mixed)).count_nonzero().item(),0)

        # Actual Inf upstream and denominator overflow are outside the
        # finite stored-factor contract. Neither is sent to integer repair.
        w = torch.tensor([[.125,.125],[maximum,maximum]],requires_grad=True)
        g = torch.tensor([[float("inf"),0.],[1.,-1.]])
        live = torch.ones_like(w,dtype=torch.bool)
        original = conv._repair_gc_weight_vjp
        def observe(weights,g,denominator,ordinary,candidates):
            self.assertFalse(candidates.any())
            return original(weights,g,denominator,ordinary,candidates)
        with patch("rgformer.convolution._repair_gc_weight_vjp",observe):
            a, = torch.autograd.grad(conv._normalize_gc_weights(w,live),w,g)
        self.assertFalse(torch.isfinite(a[0]).all())

    def test_gc_finite_range_quotient_real_grouped_edge_vjp(self):
        """Real GC edge weights receive the rescued small competitive lane."""
        from torch.utils.checkpoint import checkpoint
        import rgformer.convolution as conv

        cfg = gc_config(bottleneck_dim=2,kernel_hidden_dims=[],
                        position_hidden_dims=[],weight_hidden_dims=[],
                        stats_hidden_dims=[],scale_gate_hidden_dims=[],
                        include_unweighted_mean=False,use_eigenvalues=False)
        for bf16 in (False,True):
            for replay in (False,True):
                with self.subTest(bf16=bf16,replay=replay):
                    net = GeometryConvolution(2,1,[6],cfg).eval()
                    with torch.no_grad():
                        for parameter in net.parameters():
                            parameter.zero_()
                        net.source.weight.copy_(torch.eye(2))
                        net.scales[0].kernel.last.bias[0] = 20.
                        net.scales[0].weight.mlp.first.bias[0] = -3.
                        net.out.weight[0,2] = 1.
                    xyz = torch.zeros(2,6,3)
                    mask = torch.tensor([[True]*5+[False],[False]*6])
                    xyz[~mask] = float("nan")
                    ids = torch.zeros(2,2,dtype=torch.long)
                    am = torch.tensor([[True,False],[False,False]])
                    anchors = torch.zeros(2,2,3)
                    anchors[~am] = float("nan")
                    geom = geometry((xyz,mask,anchors,am,ids),6,1)
                    target,a,b,c = [int(i) for i in geom.indices[0,0].tolist()
                                    if i not in (0,5)]
                    x = torch.zeros(2,2,6,2)
                    x[0,:,target,1] = 1.
                    x[0,:,a,0] = 1.
                    x[0,:,b,0] = 2.**-65
                    x[0,:,c,0] = -1.
                    x = x.masked_fill(~mask[:,None,:,None],float("nan")).requires_grad_()
                    records = []
                    original = conv._normalize_gc_weights
                    def observe(w,valid):
                        p = original(w,valid)
                        if w.requires_grad and p.requires_grad:
                            w.retain_grad()
                            p.retain_grad()
                            records.append((w,p,valid))
                        return p
                    fn = lambda f: net(f,geom,message_chunk=2)
                    with patch("rgformer.convolution._normalize_gc_weights",observe):
                        with torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
                            y = checkpoint(fn,x,use_reentrant=False) if replay else fn(x)
                        grad = torch.zeros_like(y)
                        grad[0,:,0,0] = 2.**125
                        y.backward(grad)
                    checked = 0
                    expected_parameter = None
                    for w,p,valid in records:
                        if w.grad is None or p.grad is None:
                            continue
                        d = EPS + w.detach().sum(-1,keepdim=True)
                        target_terms = []
                        for group in (0,1):
                            live = valid[0,0,0]
                            mass = [Fraction.from_float(float(v)) for v in w[0,group,0,live].detach()]
                            vals = [Fraction.from_float(float(v)) for v in p.grad[0,group,0,live]]
                            divisor = Fraction.from_float(float(d[0,group,0,0]))**2
                            self.assertLess(float(d[0,group,0,0]),1.)
                            self.assertGreater(max(abs(float(v)) for v in vals),
                                               torch.finfo(torch.float32).max*.25*float(d[0,group,0,0]))
                            expected = [_rational_reference_bits((
                                sum(a*(v-b) for a,b in zip(mass,vals))
                                + Fraction.from_float(EPS)*v)/divisor) for v in vals]
                            self.assertEqual(w.grad[0,group,0,live].view(torch.int32).tolist(),expected)
                            key = (geom.indices[0,0,live] == target).nonzero(as_tuple=True)[0].item()
                            target_terms.append(float(torch.tensor(expected[key],dtype=torch.int32).view(torch.float32)))
                            checked += 1
                        # The one nonzero target-only input equals 1. The
                        # radial weight is 1 at these coincident coordinates.
                        sigmoid = 1./(1.+math.exp(3.))
                        expected_parameter = sum(target_terms)*sigmoid*(1.-sigmoid)
                        self.assertEqual(w.grad.masked_select(~valid.expand_as(w)).count_nonzero().item(),0)
                    self.assertGreaterEqual(checked,2)
                    # The target-only feature drives this learned weight
                    # coefficient, so its gradient cannot be an erased zero.
                    parameter_grad = net.scales[0].weight.mlp.first.weight.grad[0,3]
                    self.assertTrue(torch.isfinite(parameter_grad))
                    self.assertLess(parameter_grad.item(),0.)
                    self.assertIsNotNone(expected_parameter)
                    torch.testing.assert_close(parameter_grad,parameter_grad.new_tensor(expected_parameter),
                                               rtol=.01 if bf16 else 4e-6,atol=0.)
                    self.assertTrue(torch.isfinite(x.grad).all())
                    self.assertEqual(x.grad.masked_select(
                        ~mask[:,None,:,None].expand_as(x)).count_nonzero().item(),0)
                    self.assertEqual(y[1].count_nonzero().item(),0)
                    self.assertEqual(y[0,:,1].count_nonzero().item(),0)

    def test_gc_weight_vjp_preserves_pairwise_cancellation_and_epsilon(self):
        from torch.utils.checkpoint import checkpoint

        def reference(weights, upstream, mask):
            w = weights.detach().double().masked_fill(~mask, 0.)
            g = upstream.double().masked_fill(~mask, 0.)
            return ((((g[..., :, None] - g[..., None, :]) * w[..., None, :]).sum(-1)
                     + EPS * g) / (EPS + w.sum(-1, keepdim=True)).square()
                    ).masked_fill(~mask, 0.).float()

        # Three near-root lanes: two exactly equal and one adjacent stored
        # float. This also exercises a candidate count larger than a block.
        generator = torch.Generator().manual_seed(8901)
        w = .125 + .75 * torch.rand(4096, 8, generator=generator)
        g = 2. * torch.rand(4096, 8, generator=generator) - 1.
        w[:, -1] = 0.
        base_w, base_g = w[:, 3:-1].double(), g[:, 3:-1].double()
        near = ((base_w * base_g).sum(-1) / (EPS + base_w.sum(-1))).float()
        g[:, 0] = near
        g[:, 1] = near
        g[:, 2] = torch.nextafter(near, torch.full_like(near, torch.inf))
        g[:, -1] = float("nan")
        mask = torch.tensor([True] * 7 + [False])
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for bf16 in (False, True):
                with self.subTest(device=device, bf16=bf16):
                    # Non-contiguous grouping, broadcast valid mask,
                    # independent signs, actual stored weights and upstream.
                    ww = w.to(device).reshape(64, 64, 8).transpose(0, 1).requires_grad_()
                    gg = g.to(device).reshape(64, 64, 8).transpose(0, 1)
                    mm = mask.to(device).reshape(1, 1, 8)
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                        p = _normalize_gc_weights(ww, mm)
                        native = ww.detach() / (EPS + ww.detach().sum(-1, keepdim=True))
                        torch.testing.assert_close(p, native, rtol=0., atol=0.)
                        actual, = torch.autograd.grad(p, ww, gg)
                    expected = reference(ww, gg, mm)
                    # For the very closest roots a float64 pairwise reference
                    # has its own subtraction/reduction error. Check significant
                    # tails relatively, not a loose ordinary absolute tolerance.
                    live = expected[..., :3].abs() > 1e-12
                    self.assertTrue(live.any())
                    self.assertTrue((actual[..., :3][live].sign()
                                     == expected[..., :3][live].sign()).all())
                    torch.testing.assert_close(actual[..., :3][live],
                                               expected[..., :3][live], rtol=3e-6, atol=3e-16)
                    torch.testing.assert_close(actual[..., 3:], expected[..., 3:],
                                               rtol=5e-6, atol=5e-8)
                    self.assertEqual(actual[..., -1].count_nonzero().item(), 0)

            # Rank one, odd length, shared zero upstream, opposite signs,
            # legitimate zero-weight edge, and exact zero numerator.
            for sign in (1., -1.):
                for residual in (0., 2.**-25):
                    x = torch.tensor([.5,.0,.5,.5,.5], device=device,
                                     requires_grad=True)
                    h = torch.tensor([0.,0.,sign,sign*residual,-sign], device=device)
                    live = torch.ones_like(x, dtype=torch.bool)
                    p = checkpoint(lambda a: _normalize_gc_weights(a, live), x,
                                   use_reentrant=False)
                    actual, = torch.autograd.grad(p, x, h)
                    expected = reference(x, h, live)
                    torch.testing.assert_close(actual, expected, rtol=3e-6, atol=0.)
                    self.assertEqual(actual[0].item(), actual[1].item())
                    if residual:
                        self.assertNotEqual(actual[0].item(), 0.)
                    else:
                        self.assertEqual(actual[0].item(), 0.)

            # The explicit decimal EPS term can cancel a binary product
            # down to the scalar's FP32 low word. Reference the actual
            # stored edge weight, not a decimal-rounded surrogate.
            for sign in (1., -1.):
                x = torch.tensor([.5, EPS * 2.**19], device=device,
                                 requires_grad=True)
                h = torch.tensor([sign, sign*(1.+2.**-19)], device=device)
                live = torch.ones_like(x, dtype=torch.bool)
                a, = torch.autograd.grad(_normalize_gc_weights(x, live), x, h)
                expected = reference(x, h, live)
                self.assertNotEqual(expected[0].item(), 0.)
                self.assertNotEqual(a[0].item(), 0.)
                torch.testing.assert_close(a, expected, rtol=3e-6, atol=0.)

            # Repair on a genuine differentiable VJP path: compare mixed
            # upstream derivatives and weight Hessian to the formal formula.
            x = torch.tensor([[.5,.5,.5,.5]], device=device, requires_grad=True)
            h = torch.tensor([[0.,1.,2.**-25,-1.]], device=device, requires_grad=True)
            live = torch.ones_like(x, dtype=torch.bool)
            v = x.new_tensor([[.2,-.3,.4,.1]])
            a, = torch.autograd.grad(_normalize_gc_weights(x, live), x, h,
                                     create_graph=True)
            actual = torch.autograd.grad(a, (x,h), v)
            rw = x.detach().double().requires_grad_()
            rg = h.detach().double().requires_grad_()
            rp = rw / (EPS + rw.sum(-1, keepdim=True))
            ra, = torch.autograd.grad(rp, rw, rg, create_graph=True)
            expected = torch.autograd.grad(ra, (rw,rg), v.double())
            torch.testing.assert_close(a, reference(x, h.detach(), live), rtol=3e-6, atol=0.)
            for aa, ee in zip(actual, expected):
                torch.testing.assert_close(aa, ee.float(), rtol=5e-6, atol=5e-8)

            # Invalid upstream NaNs are masked, but real nonfinite
            # upstreams are never repaired into a finite derivative.
            x = torch.tensor([[.5,.5,0.],[0.,0.,0.]], device=device,
                             requires_grad=True)
            h = torch.tensor([[1.,float("inf"),float("nan")],
                              [float("nan")]*3], device=device)
            live = torch.tensor([[True,True,False],[False]*3], device=device)
            a, = torch.autograd.grad(_normalize_gc_weights(x, live), x, h)
            self.assertFalse(torch.isfinite(a[0,:2]).any())
            self.assertEqual(a.masked_select(~live).count_nonzero().item(), 0)

    def test_gc_weight_normalization_epsilon_vjp(self):
        # Independent pairwise FP64 derivative. Unlike subtracting
        # rounded normalized weights, this keeps the EPS pseudo-mass
        # explicit even with very large identical incoming gradients.
        def reference(w, g, valid):
            wd = w.double().masked_fill(~valid, 0)
            gd = g.double().masked_fill(~valid, 0)
            pair = (gd[..., :, None] - gd[..., None, :]) * wd[..., None, :]
            numerator = pair.sum(-1) + EPS * gd
            return (numerator / (EPS + wd.sum(-1, keepdim=True)).square()
                    ).masked_fill(~valid, 0).float()

        rows = [
            (torch.full((64,), .5), torch.ones(64), torch.ones(64,dtype=torch.bool)),
            (torch.linspace(.1,.9,64), torch.full((64,), -1e30),
             torch.ones(64,dtype=torch.bool)),
            (torch.full((64,), .5), torch.full((64,), torch.finfo(torch.float32).max),
             torch.ones(64,dtype=torch.bool)),
            (torch.tensor([.2,.5,0.,.1,0.]), torch.tensor([1.,1.000002,.999998,1.,float("nan")]),
             torch.tensor([1,1,1,1,0],dtype=torch.bool)),
            (torch.tensor([.2,.5,0.,.1,0.]), torch.tensor([1.,-2.,3.,-.1,float("inf")]),
             torch.tensor([1,1,1,1,0],dtype=torch.bool)),
            (torch.zeros(3), torch.tensor([.25,-.5,1.]), torch.ones(3,dtype=torch.bool)),
            (torch.zeros(3), torch.full((3,),float("nan")), torch.zeros(3,dtype=torch.bool)),
            # D<1, common upstream, derivative still representable.
            (torch.tensor([.03,.05,.02]), torch.full((3,), 1e37), torch.ones(3,dtype=torch.bool)),
            # Tiny upstream, but division by D restores a normal-scale factor.
            (torch.tensor([1e-5,1e-5]), torch.full((2,), 1e-40), torch.ones(2,dtype=torch.bool)),
        ]
        for w, g, valid in rows:
            with self.subTest(w=w.tolist()[:5], g=g.tolist()[:5]):
                # Broadcast mask over actual group dimension.
                weights = torch.stack((w,w)).reshape(1,2,1,-1).requires_grad_()
                upstream = torch.stack((g,g)).reshape_as(weights)
                mask = valid.reshape(1,1,1,-1)
                p = _normalize_gc_weights(weights, mask)
                native = weights.detach() / (EPS + weights.detach().sum(-1,keepdim=True))
                torch.testing.assert_close(p, native, rtol=0., atol=0.)
                with torch.no_grad():
                    torch.testing.assert_close(_normalize_gc_weights(weights,mask), native,
                                               rtol=0., atol=0.)
                actual, = torch.autograd.grad(p, weights, upstream)
                expected = reference(weights.detach(), upstream, mask)
                torch.testing.assert_close(actual, expected, rtol=4e-6,
                                           atol=2*torch.finfo(torch.float32).smallest_normal*2**-23)
                self.assertTrue(torch.isfinite(actual).all())
                self.assertEqual(actual.masked_select(~mask.expand_as(actual)).count_nonzero().item(), 0)
                self.assertTrue(((expected == 0) | (actual != 0)).all())

    def test_gc_weight_normalization_weak_outlier_vjp(self):
        # Large common message mass with one or more weak but VALID edges.
        # The EPS term and weak competitors must both survive for strong
        # edges; zero stored weights still have their own quotient derivative.
        for k in (16, 64, 128):
            for weak in (0., 1e-10, 1e-7, 1e-5):
                for sign, outlier in ((1., 0.), (-1., 0.), (1., -1.), (-1., 1.)):
                    with self.subTest(k=k, weak=weak, sign=sign, outlier=outlier):
                        w = torch.tensor([.5]*k + [weak, 0.])
                        g = torch.tensor([sign]*k + [outlier, float("nan")])
                        valid = torch.tensor([True]*(k+1)+[False])
                        weights = torch.stack((w, w)).reshape(1, 2, 1, -1).requires_grad_()
                        upstream = torch.stack((g, g)).reshape_as(weights)
                        mask = valid.reshape(1, 1, 1, -1)
                        prob = _normalize_gc_weights(weights, mask)
                        native = weights.detach() / (EPS + weights.detach().sum(-1, keepdim=True))
                        torch.testing.assert_close(prob, native, rtol=0., atol=0.)
                        actual, = torch.autograd.grad(prob, weights, upstream)
                        # Independent pairwise formula; don't subtract two
                        # near-equal large terms in the reference either.
                        wd = weights.detach().double().masked_fill(~mask, 0)
                        gd = upstream.double().masked_fill(~mask, 0)
                        expected = (((gd[..., :, None]-gd[..., None, :])*wd[..., None, :]).sum(-1)
                                    + EPS*gd) / (EPS+wd.sum(-1, keepdim=True)).square()
                        expected = expected.masked_fill(~mask, 0).float()
                        torch.testing.assert_close(actual, expected, rtol=4e-6, atol=0.)
                        self.assertTrue((actual[..., :k] != 0).all())
                        self.assertEqual(actual[..., -1].count_nonzero().item(), 0)

        # The numerical origin must not alter ordinary higher derivatives,
        # even with a weak outlier and a mixed-sign upstream.
        w = torch.tensor([[.5, .6, .7, 1e-8]], requires_grad=True)
        mask = torch.ones_like(w, dtype=torch.bool)
        g = torch.tensor([[1., 1., 1.000001, -.2]])
        v = torch.tensor([[.1, -.3, .2, .4]])
        p = _normalize_gc_weights(w, mask)
        first, = torch.autograd.grad(p, w, g, create_graph=True)
        second, = torch.autograd.grad(first, w, v)
        rw = w.detach().double().requires_grad_()
        rp = rw/(EPS+rw.sum(-1, keepdim=True))
        rf, = torch.autograd.grad(rp, rw, g.double(), create_graph=True)
        rs, = torch.autograd.grad(rf, rw, v.double())
        torch.testing.assert_close(first, rf.float(), rtol=5e-6, atol=0.)
        torch.testing.assert_close(second, rs.float(), rtol=5e-6, atol=1e-8)

    def test_gc_small_denominator_amplifies_tiny_weighted_products(self):
        # A nonzero derivative can be representable after division by D
        # even when every weighted numerator product rounds to zero.
        # Also exercise subnormal products that lose most of their bits,
        # an EPS-dominated row, ordinary D<1, mixed signs and padding.
        smallest = torch.finfo(torch.float32).tiny * 2.**-23
        cases = [
            ([1e-35, 1e-6, 0.], [1e-17, 0., 0.]),
            ([1e-34, 1e-6, 0.], [1e-17, 0., 0.]),
            ([1e-15, 1e-6, 0.], [1e-34, 0., 0.]),
            ([1e-7, 1e-7, 0.], [1e-44, 0., 0.]),
            ([1e-6, 1e-6, 0.], [1e-44, 0., 0.]),
            ([.25, .125, 0.], [1e-40, -1e-40, 0.]),
            ([1e-35]*128 + [1e-6, 0.],
             [1e-17]*96 + [-1e-17]*32 + [0., 0.]),
        ]
        for ws, gs in cases:
            for sign in (1., -1.):
                with self.subTest(count=len(ws), weight=ws[0], sign=sign):
                    w = torch.tensor(ws + [0.]).repeat(1, 2, 1, 1).requires_grad_()
                    g = torch.tensor([sign*v for v in gs] + [float("nan")])
                    g = g.repeat(1, 2, 1, 1)
                    valid = torch.tensor([True]*len(ws) + [False]).reshape(1, 1, 1, -1)
                    p = _normalize_gc_weights(w, valid)
                    d = EPS + w.detach().sum(-1, keepdim=True)
                    torch.testing.assert_close(p, w.detach()/d, rtol=0., atol=0.)
                    actual, = torch.autograd.grad(p, w, g)
                    wd = w.detach().double()
                    gd = g.double().masked_fill(~valid, 0.)
                    ref = (((gd[..., :, None] - gd[..., None, :])
                            * wd[..., None, :]).sum(-1) + EPS*gd)
                    ref = (ref / (EPS + wd.sum(-1, keepdim=True)).square())
                    expected = ref.masked_fill(~valid, 0.).float()
                    self.assertTrue(torch.isfinite(actual).all())
                    self.assertTrue((expected[..., -2] != 0).all())
                    self.assertTrue((actual[..., -2].sign() ==
                                     expected[..., -2].sign()).all())
                    # One or two FP32 subnormal ULPs are meaningful here;
                    # an absolute tolerance suitable for ordinary values
                    # would hide the entire lost derivative.
                    torch.testing.assert_close(actual, expected, rtol=6e-6,
                                               atol=2*smallest)
                    self.assertEqual(actual[..., -1].count_nonzero().item(), 0)


    def test_gc_small_denominator_centered_vjp(self):
        # The weak edge sets the least-magnitude reference to zero even
        # though the live weights carry an almost common positive message.
        # D<1 is legal and the previous reference lost both EPS accuracy
        # and the SIGN of the nearly cancelling nonzero lane.
        for total in (.1, .5, .9):
            for sign, outlier in ((1., 0.), (-1., 0.), (1., -1.), (-1., 1.)):
                for weak in (0., 1e-12):
                    with self.subTest(total=total, sign=sign, outlier=outlier, weak=weak):
                        w = torch.tensor([total/64]*64 + [.01, weak, 0.])
                        g = torch.full_like(w, sign)
                        strong_mass = w[:64].double().sum().item()
                        weak_mass = w[-2].item()
                        g[-3] = ((sign*strong_mass + outlier*weak_mass)
                                 / (strong_mass + weak_mass + EPS))
                        g[-2:] = torch.tensor([outlier, float("nan")])
                        weights = w.repeat(1, 2, 1, 1).requires_grad_()
                        upstream = g.repeat(1, 2, 1, 1)
                        mask = torch.tensor([True]*66 + [False]).reshape(1, 1, 1, -1)
                        p = _normalize_gc_weights(weights, mask)
                        denominator = EPS + weights.detach().sum(-1, keepdim=True)
                        self.assertTrue((denominator < 1.).all())
                        torch.testing.assert_close(p, weights.detach()/denominator,
                                                   rtol=0., atol=0.)
                        actual, = torch.autograd.grad(p, weights, upstream)
                        wd = weights.detach().double().masked_fill(~mask, 0.)
                        gd = upstream.double().masked_fill(~mask, 0.)
                        expected = ((((gd[..., :, None] - gd[..., None, :])
                                      * wd[..., None, :]).sum(-1) + EPS*gd)
                                    / (EPS + wd.sum(-1, keepdim=True)).square())
                        expected = expected.masked_fill(~mask, 0.).float()
                        self.assertTrue((expected[..., -3] != 0).all())
                        self.assertTrue((actual[..., -3].sign() ==
                                         expected[..., -3].sign()).all())
                        # The near-root lane is the difference of two
                        # ~EPS terms; permit its final FP32 rounding, not
                        # the old order-one relative error or wrong sign.
                        torch.testing.assert_close(actual[..., -3], expected[..., -3],
                                                   rtol=1e-3, atol=0.)
                        torch.testing.assert_close(actual[..., :-3], expected[..., :-3],
                                                   rtol=5e-6, atol=0.)
                        torch.testing.assert_close(actual[..., -2:], expected[..., -2:],
                                                   rtol=5e-6, atol=0.)

        # Ordinary higher derivatives must still see D and p on the
        # newly selected small-D path. Include a valid zero-weight edge.
        w = torch.tensor([[.08, .17, .23, 0.]], requires_grad=True)
        mask = torch.ones_like(w, dtype=torch.bool)
        g = torch.tensor([[1., 1.000002, 1., -.1]])
        v = torch.tensor([[.3, -.4, .2, .1]])
        first, = torch.autograd.grad(_normalize_gc_weights(w, mask), w, g,
                                     create_graph=True)
        second, = torch.autograd.grad(first, w, v)
        rw = w.detach().double().requires_grad_()
        rp = rw / (EPS + rw.sum(-1, keepdim=True))
        rf, = torch.autograd.grad(rp, rw, g.double(), create_graph=True)
        rs, = torch.autograd.grad(rf, rw, v.double())
        torch.testing.assert_close(first, rf.float(), rtol=5e-6, atol=0.)
        torch.testing.assert_close(second, rs.float(), rtol=5e-6, atol=1e-8)


    def test_gc_weight_normalization_wide_residual_vjp(self):
        # Finite inputs whose exact pre-division residual can be wider
        # than FP32, but whose final quotient is representable. Use a
        # broadcast mask, an effective zero-weight lane, and invalid NaN
        # upstreams; neither the forward nor the EPS mass may change.
        largest = torch.finfo(torch.float32).max
        for k, weight in ((4, .5), (8, .5), (64, .5),
                          (4, .25), (4, .1), (8, .75)):
            for sign in (-1., 1.):
                for first_weight in (weight, 0.):
                    with self.subTest(k=k, weight=weight, sign=sign,
                                      first_weight=first_weight):
                        w = torch.tensor([first_weight] + [weight]*(k-1) + [0.])
                        weights = w.repeat(1, 2, 1, 1).requires_grad_()
                        g = torch.tensor([sign*largest] + [-sign*largest]*(k-1)
                                         + [float("nan")])
                        upstream = g.repeat(1, 2, 1, 1)
                        mask = torch.tensor([True]*k + [False]).reshape(1, 1, 1, -1)
                        p = _normalize_gc_weights(weights, mask)
                        native = weights.detach() / (EPS + weights.detach().sum(-1, keepdim=True))
                        torch.testing.assert_close(p, native, rtol=0., atol=0.)
                        actual, = torch.autograd.grad(p, weights, upstream)
                        wd = weights.detach().double().masked_fill(~mask, 0.)
                        gd = upstream.double().masked_fill(~mask, 0.)
                        # Independent pairwise quotient derivative including
                        # EPS, avoiding a large common term in the reference.
                        expected = ((((gd[..., :, None] - gd[..., None, :])
                                      * wd[..., None, :]).sum(-1) + EPS*gd)
                                    / (EPS + wd.sum(-1, keepdim=True)).square())
                        expected = expected.masked_fill(~mask, 0.).float()
                        self.assertFalse(torch.isnan(actual).any())
                        # Also compare true FP32 overflows (small D): do
                        # not clamp them or pretend they are finite.
                        torch.testing.assert_close(actual, expected, rtol=6e-6, atol=0.)
                        self.assertEqual(actual[..., -1].count_nonzero().item(), 0)
                        if k >= 4 and weight >= .5 and first_weight == weight:
                            self.assertTrue(torch.isfinite(actual).all())

    def test_gc_weight_normalization_stable_forward_ad(self):
        from torch.autograd import forward_ad as fad

        tiny = 2.**-149
        hi = torch.finfo(torch.float32).max
        # The JVP is not the transposed Jacobian: exact numerator
        # dw_i*(sum(w)+EPS) - w_i*sum(dw), with the native stored D.
        w0 = torch.tensor([[1.,0.,0.,0.,0.,0.],
                           [.5,.5,.5,.5,.5,0.],
                           [.5,.5,.5,.5,.5,0.],
                           [.5,.5,.5,.5,.5,0.],
                           [0.,0.,0.,0.,0.,0.],
                           [.5,.5,.5,.5,.5,0.],
                           [0.,0.,0.,0.,0.,0.]])
        d0 = torch.tensor([[1.,0.,0.,0.,0.,float("nan")],
                           [2.**100,1.,-2.**100,0.,0.,float("nan")],
                           [-2.**100,-1.,2.**100,0.,0.,float("nan")],
                           [hi,hi,-hi,0.,0.,float("nan")],
                           [tiny,-tiny,0.,0.,0.,float("nan")],
                           [0.,0.,tiny,-2*tiny,0.,float("nan")],
                           [float("nan")]*6])
        mask = torch.tensor([[True]*5+[False]]*6+[[False]*6])[:,None,:]
        for budget in (3,65536):
            for sign in (1.,-1.):
                w = w0.repeat(2,1,1).transpose(0,1).requires_grad_()
                d = (sign*d0).repeat(2,1,1).transpose(0,1)
                denom = EPS + w.detach().sum(-1,keepdim=True)
                expected = torch.zeros_like(w,dtype=torch.int32)
                for i in range(6):
                    ww = [Fraction.from_float(float(a)) for a in w0[i,:5]]
                    dd = [Fraction.from_float(float(a)) for a in sign*d0[i,:5]]
                    den = Fraction.from_float(float(denom[i,0,0]))
                    for j in range(5):
                        n = dd[j]*(sum(ww)+Fraction.from_float(EPS))-ww[j]*sum(dd)
                        expected[i,:,j] = _rational_reference_bits(n/den**2)
                with patch("rgformer.convolution._WEIGHTED_REPAIR_ITEMS",budget), patch(
                        "rgformer.components._WEIGHTED_REPAIR_ITEMS",budget):
                    for grad_mode, primal in ((True,w),(False,w),(True,w.detach())):
                        with torch.set_grad_enabled(grad_mode), fad.dual_level():
                            p, dp = fad.unpack_dual(_normalize_gc_weights(
                                fad.make_dual(primal,d),mask))
                        self.assertTrue(torch.equal(p,w.detach()/denom))
                        self.assertEqual(dp.contiguous().view(torch.int32).tolist(),
                                         expected.tolist())

        # Ordinary reverse-on-forward must retain both operand graphs.
        w = torch.tensor([[.2,.3,.6],[.5,.2,0.]],requires_grad=True)
        d = torch.tensor([[.1,-.3,.7],[.2,-.2,9.]],requires_grad=True)
        mask = torch.tensor([[True,True,True],[True,True,False]])
        with fad.dual_level():
            _, dp = fad.unpack_dual(_normalize_gc_weights(fad.make_dual(w,d),mask))
        probe = torch.tensor([[.4,-.2,.3],[.1,.9,0.]])
        actual = torch.autograd.grad((dp*probe).sum(),(w,d))
        rw = w.detach().double().requires_grad_()
        rd = d.detach().double().requires_grad_().masked_fill(~mask,0.)
        den = EPS+rw.sum(-1,keepdim=True)
        ref = ((rd-rw/den*rd.sum(-1,keepdim=True))/den).masked_fill(~mask,0.)
        refs = torch.autograd.grad((ref*probe.double()).sum(),(rw,rd))
        torch.testing.assert_close(actual[0],refs[0].float(),rtol=5e-6,atol=1e-7)
        torch.testing.assert_close(actual[1],refs[1].float().masked_fill(~mask,0.),
                                   rtol=5e-6,atol=1e-7)

        # Empty axis and real nonfinite directions retain their semantics.
        with fad.dual_level():
            for w in (torch.empty(2,0),torch.tensor([[.2,.5]])):
                d = torch.full_like(w,float("inf"))
                _, dp = fad.unpack_dual(_normalize_gc_weights(fad.make_dual(w,d),
                                                              torch.ones_like(w,dtype=torch.bool)))
                if w.numel():
                    self.assertFalse(torch.isfinite(dp).any())
                else:
                    self.assertEqual(dp.shape,w.shape)

    def test_gc_normalization_forward_ad_real_grouped_messages(self):
        from torch.autograd import forward_ad as fad

        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        include_unweighted_mean=False, use_eigenvalues=False,
                        radius_factor=3.)
        net = GeometryConvolution(2,1,[1],cfg).eval()
        with torch.no_grad():
            for param in net.parameters():
                param.zero_()
            net.source.weight.copy_(torch.eye(2))
            sc = net.scales[0]
            sc.weight.mlp.first.weight[0,0] = 1.
            sc.position.last.bias[0] = 1.
            net.out.weight[0,2] = 1.
        xyz = torch.zeros(2,3,3)
        mask = torch.tensor([[True,True,False],[False,False,False]])
        geo = Neighborhood.same_set(xyz,mask,max_neighbors=1,query_chunk=1)
        x = torch.zeros(2,2,3,2)
        d = torch.zeros_like(x)
        d[0,0,:,0],d[0,1,:,0] = 4.,-4.
        x = x.masked_fill(~mask[:,None,:,None],float("nan")).requires_grad_()
        d = d.masked_fill(~mask[:,None,:,None],float("nan"))
        # Single valid edge w=.5, dw=+/-1, fixed message=1.
        den = float(torch.tensor(.5)+EPS)
        expected = EPS/den**2
        for bf16 in (False,True):
            for chunk in (1,3):
                tangents = []
                for grad_mode in (True,False):
                    with torch.set_grad_enabled(grad_mode), torch.autocast(
                            "cpu",dtype=torch.bfloat16,enabled=bf16), fad.dual_level():
                        y, dy = fad.unpack_dual(net(fad.make_dual(x,d),geo,
                                                     message_chunk=chunk))
                    expected_tensor = torch.zeros_like(dy)
                    expected_tensor[0,0,:2,0] = expected
                    expected_tensor[0,1,:2,0] = -expected
                    torch.testing.assert_close(dy,expected_tensor,rtol=0.,atol=0.)
                    self.assertTrue(torch.isfinite(y).all())
                    tangents.append(dy)
                self.assertTrue(torch.equal(*tangents))
        # Ordinary training VJP remains live through the same learned edge.
        net.zero_grad(set_to_none=True)
        net(x,geo,message_chunk=1)[0,0,:2].sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad[0,0,0,0].item(),0.)
        self.assertEqual(x.grad.masked_select(~mask[:,None,:,None]).count_nonzero().item(),0)

    def test_gc_weight_normalization_hessian_and_invalid_rows(self):
        # Ordinary second derivatives must still differentiate D and p.
        mask = torch.tensor([[True, True, False], [True, True, True]])
        w = torch.tensor([[.2,.5,0.],[.3,.6,.8]],requires_grad=True)
        g = torch.tensor([[1.,1.,99.],[-.4,.7,.3]])
        v = torch.tensor([[.2,-.3,0.],[.5,-.1,.4]])
        # Model the caller's pre-normalization mask in both paths.
        p = _normalize_gc_weights(w.masked_fill(~mask,0), mask)
        first, = torch.autograd.grad(p,w,g,create_graph=True)
        second, = torch.autograd.grad(first,w,v)
        ref = w.detach().double().requires_grad_()
        rw = ref.masked_fill(~mask,0)
        rp = rw / (EPS + rw.sum(-1,keepdim=True))
        rg = g.double().masked_fill(~mask,0)
        rf, = torch.autograd.grad(rp,ref,rg,create_graph=True)
        rs, = torch.autograd.grad(rf,ref,v.double())
        torch.testing.assert_close(first,rf.float(),rtol=3e-6,atol=1e-8)
        torch.testing.assert_close(second,rs.float(),rtol=3e-6,atol=1e-7)
        # Non-finite values on real edges are still exposed, not sanitized.
        w = torch.tensor([[float("nan"),.1,0.],[.4,.2,0.]],requires_grad=True)
        mask = torch.tensor([[True,True,False],[True,True,False]])
        g = torch.tensor([[1.,2.,0.],[1.,float("inf"),0.]])
        p = _normalize_gc_weights(w,mask)
        grad, = torch.autograd.grad(p,w,g)
        self.assertFalse(torch.isfinite(grad[:,:2]).any())
        self.assertEqual(grad[:,2].count_nonzero().item(),0)

    def test_shared_activation_stable_forward_ad(self):
        """Native primals, stored-input tail/root slopes, and live mixed AD."""
        from torch.autograd import forward_ad
        from rgformer.components import fp32_softplus

        # Independent double-precision derivatives, including tails in which
        # native FP32 slopes are already zero before a large direction arrives.
        def reference(name, x):
            t = torch.exp(-x.abs())
            if name == "gelu":
                return (.5 * torch.erfc(-x / math.sqrt(2.))
                        + x * torch.exp(-.5*x*x) / math.sqrt(2.*math.pi))
            if name == "silu":
                p = torch.where(x >= 0, 1./(1.+t), t/(1.+t))
                return p * (1.+x*torch.where(x >= 0,t/(1.+t),1./(1.+t)))
            if name == "tanh":
                return (2.*t/(1.+t*t)).square()
            if name == "sigmoid":
                return t/(1.+t).square()
            return torch.where(x > 20., 1., torch.sigmoid(x))

        cases = (
            ("gelu", learned_gelu, F.gelu,
             [-16., -12., -0.7517915368080139, -1., 0., 1., 4., 16.]),
            ("silu", learned_silu, F.silu,
             [-130., -90., -1.2784645557403564, -2., 0., 1., 80., 130.]),
            ("tanh", learned_tanh, torch.tanh,
             [-60., -20., -1., -.5, 0., 1., 20., 60.]),
            ("sigmoid", learned_gate_sigmoid, torch.sigmoid,
             [-120., -90., -1., -.5, 0., 1., 90., 120.]),
            ("softplus", fp32_softplus, lambda x: F.softplus(x.float()),
             [-130., -100., -1., 0., 8., 16., 20., 21.]),
        )
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            dtypes = [torch.float32] + ([torch.bfloat16] if device == "cpu" or
                                       torch.cuda.is_bf16_supported() else [])
            for dtype in dtypes:
                for name, activation_fn, native_fn, values in cases:
                    with self.subTest(device=device,dtype=dtype,activation=name):
                        # Strided feature lanes, large signed tail directions,
                        # ordinary directions and a real zero.
                        x = torch.tensor(values,device=device,dtype=dtype).repeat(2,1).T
                        ds = [2.**110,-2.**100,1.,-2.,0.,.5,-1.,2.]
                        if name in ("tanh","sigmoid"):
                            ds[-1] = -2.**110
                            ds[-2] = 2.**100
                        d = torch.tensor(ds,device=device,dtype=dtype).repeat(2,1).T
                        self.assertFalse(x.is_contiguous())
                        native = native_fn(x)
                        expected = reference(name,x.double()) * d.double()
                        expected = expected.to(native.dtype)
                        for reverse, no_grad in ((True,False),(False,False),(True,True)):
                            xlive = x.detach().requires_grad_(reverse)
                            with torch.set_grad_enabled(not no_grad),forward_ad.dual_level():
                                y = activation_fn(forward_ad.make_dual(xlive,d))
                                primal,jvp = forward_ad.unpack_dual(y)
                            torch.testing.assert_close(primal,native,rtol=0.,atol=0.)
                            torch.testing.assert_close(jvp,expected,
                                rtol=.012 if dtype == torch.bfloat16 else 4e-4,atol=0.)
                            self.assertEqual(jvp.dtype,native.dtype)
                            self.assertTrue((jvp[4] == expected[4]).all())
                            if reverse and not no_grad:
                                vjp, = torch.autograd.grad(primal,xlive,d.to(primal.dtype),
                                                           create_graph=True)
                                torch.testing.assert_close(jvp.to(dtype),vjp,rtol=0.,atol=0.)
                        self.assertTrue((expected[:2] != 0).all())
                        # Verify reverse-over-forward derivatives independently,
                        # not just equality of the two shared implementations.
                        a = torch.tensor([-1.25,-.3,.4,1.5],device=device,
                                         requires_grad=True)
                        b = torch.tensor([1.25,-.5,2.,-1.],device=device,
                                         requires_grad=True)
                        with forward_ad.dual_level():
                            _, direction = forward_ad.unpack_dual(
                                activation_fn(forward_ad.make_dual(a,b)))
                        actual = torch.autograd.grad(direction.sum(),(a,b))
                        aa = a.detach().double().requires_grad_()
                        bb = b.detach().double().requires_grad_()
                        exact = torch.autograd.grad((reference(name,aa)*bb).sum(),(aa,bb))
                        for got,want in zip(actual,exact):
                            torch.testing.assert_close(got,want.float(),rtol=4e-5,atol=2e-7)

                        # Preserve the original non-finite derivative policy;
                        # forward AD must not turn genuine NaN/Inf into a
                        # finite number or couple independent element lanes.
                        bad = torch.tensor([float("nan"),float("inf"),-float("inf"),
                                            1.,-1.,0.],device=device,requires_grad=True)
                        dbad = torch.tensor([1.,1.,1.,float("inf"),float("nan"),2.],
                                            device=device)
                        with forward_ad.dual_level():
                            primal,jvp = forward_ad.unpack_dual(
                                activation_fn(forward_ad.make_dual(bad,dbad)))
                        vjp, = torch.autograd.grad(primal,bad,dbad)
                        torch.testing.assert_close(jvp,vjp,rtol=0.,atol=0.,equal_nan=True)
                        self.assertTrue(torch.isfinite(jvp[-1]))

    def test_fp32_softmax_stable_forward_ad(self):
        """One Jacobian action for real forward AD and the trained VJP."""
        from torch.autograd import forward_ad

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            largest = torch.finfo(torch.float32).max
            for bf16 in ([False, True] if device == "cpu" or
                         torch.cuda.is_bf16_supported() else [False]):
                dtype = torch.bfloat16 if bf16 else torch.float32
                # Rows include a saturated winner, a finite wide direction,
                # and a genuine constant direction. Transpose the softmax axis.
                x = torch.tensor([[0., -40., -80.], [0., 0., -2.],
                                  [1., -1., 2.]], device=device, dtype=dtype).T
                wide = 2.**126 if bf16 else largest
                h = torch.tensor([[1., -1., 0.], [wide, -wide, 0.],
                                  [3., 3., 3.]], device=device, dtype=dtype).T
                xref = x.float().detach().requires_grad_()
                pref = fp32_softmax(xref, 0)
                reverse, = torch.autograd.grad(pref, xref, h.float())
                # Pairwise form in an independent FP64 reference. Unlike
                # a rounded dot, it retains the peaked winner's gradient.
                pr, dr = pref.detach().double().T, h.double().T
                expected = (pr * (pr[:, None, :] *
                            (dr[:, :, None] - dr[:, None, :])).sum(-1)).T.float()
                torch.testing.assert_close(reverse, expected, rtol=4e-6, atol=0.)
                self.assertNotEqual(float(reverse[0, 0]), 0.)
                for requires_grad in (False, True):
                    for grad_enabled in (False, True):
                        with self.subTest(device=device,bf16=bf16,
                                          requires_grad=requires_grad,
                                          grad_enabled=grad_enabled):
                            primal = x.detach().requires_grad_(requires_grad)
                            with torch.set_grad_enabled(grad_enabled), \
                                    forward_ad.dual_level(), torch.autocast(
                                        device, dtype=torch.bfloat16, enabled=bf16):
                                p, j = forward_ad.unpack_dual(fp32_softmax(
                                    forward_ad.make_dual(primal, h), 0))
                            torch.testing.assert_close(p, pref.detach(), rtol=0., atol=0.)
                            torch.testing.assert_close(j, reverse, rtol=0., atol=0.)
                            self.assertTrue((j[:, 2] == 0).all())

            # Masked invalid tangents, including an entirely empty row,
            # must not enter the softmax Jacobian or leak NaNs.
            x = torch.tensor([[0., -40., float("nan")],
                              [float("nan")]*3], device=device, requires_grad=True)
            h = torch.tensor([[1., -1., float("nan")],
                              [float("nan")]*3], device=device)
            valid = torch.tensor([[True, True, False], [False]*3], device=device)
            with forward_ad.dual_level():
                p, j = forward_ad.unpack_dual(masked_softmax(
                    forward_ad.make_dual(x, h), valid))
            self.assertTrue(torch.isfinite(j).all())
            self.assertTrue((j[~valid] == 0).all())
            self.assertTrue((p[~valid] == 0).all())
            q = torch.tensor(math.exp(-40.), device=device)
            torch.testing.assert_close(j[0,:2], torch.stack((2*q,-2*q)),
                                       rtol=3e-6, atol=0.)

            # A nonfinite actual direction is not repaired into a finite one.
            with forward_ad.dual_level():
                x = torch.zeros(2,device=device,requires_grad=True)
                _, j = forward_ad.unpack_dual(fp32_softmax(forward_ad.make_dual(
                    x, torch.tensor([float("inf"),1.],device=device))))
                self.assertFalse(torch.isfinite(j).all())
            for shape, dim in [((),0), ((2,0),1), ((0,3),1)]:
                x = torch.ones(shape,device=device,requires_grad=True)
                h = torch.ones_like(x)
                with forward_ad.dual_level():
                    p,j = forward_ad.unpack_dual(fp32_softmax(
                        forward_ad.make_dual(x,h),dim))
                self.assertEqual(p.shape,x.shape)
                self.assertEqual(j.shape,x.shape)
                self.assertTrue((j == 0).all())
                reverse, = torch.autograd.grad(fp32_softmax(x,dim),x,h)
                self.assertTrue((reverse == 0).all())

        # Preserve actual stored subnormal competition and the reverse graph
        # of a normal mixed derivative; use FP64 only in the reference.
        x = torch.zeros(2,requires_grad=True)
        h = torch.tensor([2.**-148,-2.**-148])
        with forward_ad.dual_level():
            _,j = forward_ad.unpack_dual(fp32_softmax(forward_ad.make_dual(x,h)))
        self.assertEqual(j.view(torch.int32).tolist(),[1,-2147483647])
        x = torch.tensor([.2,-.6,1.3],requires_grad=True)
        h = torch.tensor([-.5,.25,.8],requires_grad=True)
        v = torch.tensor([.75,-1.,.5])
        with forward_ad.dual_level():
            _,j = forward_ad.unpack_dual(fp32_softmax(forward_ad.make_dual(x,h)))
        actual = torch.autograd.grad((j*v).sum(),(x,h))
        xd,hd = x.detach().double().requires_grad_(),h.detach().double().requires_grad_()
        p = xd.softmax(-1)
        expected = torch.autograd.grad((p*(hd-(p*hd).sum())*v.double()).sum(),(xd,hd))
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a,b.float(),rtol=5e-6,atol=1e-7)

    def test_fp32_weighted_sum_bilinear_forward_ad(self):
        """Joint range recovery must precede rounding either direction."""
        from torch.autograd import forward_ad
        from rgformer.components import fp32_weighted_sum

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            # In each case the primal weights are genuine normalized weights.
            # The first two signed products overflow; the feature tangent
            # nevertheless contributes a finite unit. The second channel
            # exposes a normal-scale cancellation with a small signed tail.
            w = torch.tensor([.5,.5],device=device)
            m = torch.tensor([[2.**100,2.**60],[2.**100,2.**60]],device=device)
            dw = torch.tensor([2.**40,-2.**40],device=device)
            dm = torch.tensor([[1.,-2.],[1.,-4.]],device=device)
            for req in (False,True):
                for grad_enabled in (False,True):
                    with self.subTest(device=device,req=req,grad_enabled=grad_enabled):
                        weight = w.detach().requires_grad_(req)
                        message = m.detach().requires_grad_(req)
                        with torch.set_grad_enabled(grad_enabled),forward_ad.dual_level():
                            p,j = forward_ad.unpack_dual(fp32_weighted_sum(
                                forward_ad.make_dual(weight,dw),
                                forward_ad.make_dual(message,dm)))
                        torch.testing.assert_close(p,m[0],rtol=0.,atol=0.)
                        torch.testing.assert_close(j,torch.tensor([1.,-3.],device=device),
                                                   rtol=0.,atol=0.)
            # Both direction banks can be noncontiguous; zero effective
            # weight still differentiates with respect to that weight.
            w = torch.tensor([[1.,0.],[.5,.5]],device=device).T
            m = torch.arange(12.,device=device).reshape(2,3,2).transpose(1,2)
            dw = torch.tensor([[0.,1.],[-.5,.5]],device=device).T
            dm = -torch.ones_like(m)
            for use_dw,use_dm in [(True,False),(False,True),(True,True)]:
                with forward_ad.dual_level():
                    wd = forward_ad.make_dual(w,dw) if use_dw else w
                    md = forward_ad.make_dual(m,dm) if use_dm else m
                    _,j = forward_ad.unpack_dual(fp32_weighted_sum(wd,md))
                ref = torch.zeros_like(j)
                if use_dw:
                    ref += (dw[...,None].double()*m.double()).sum(-2).float()
                if use_dm:
                    ref += (w[...,None].double()*dm.double()).sum(-2).float()
                torch.testing.assert_close(j,ref,rtol=0.,atol=0.)
            # True nonfinite input factors must retain native propagation.
            with forward_ad.dual_level():
                _,j = forward_ad.unpack_dual(fp32_weighted_sum(
                    forward_ad.make_dual(torch.ones(1,device=device),
                                         torch.tensor([float("inf")],device=device)),
                    forward_ad.make_dual(torch.ones(1,1,device=device),
                                         torch.tensor([[-float("inf")]],device=device))))
                self.assertTrue(torch.isnan(j).all())
            w = torch.empty(2,0,device=device)
            m = torch.empty(2,0,3,device=device)
            with forward_ad.dual_level():
                p,j = forward_ad.unpack_dual(fp32_weighted_sum(
                    forward_ad.make_dual(w,w),forward_ad.make_dual(m,m)))
            self.assertEqual(j.shape,(2,3))
            self.assertTrue((j == 0).all())
            self.assertTrue((p == 0).all())

        # Each half-minsub product rounds to zero on its own; the combined
        # signed stored-product contraction must round exactly once.
        w = torch.tensor([.5])
        m = torch.tensor([[.5,-.5]])
        dw = torch.tensor([2.**-149])
        dm = torch.tensor([[2.**-149,-2.**-149]])
        with forward_ad.dual_level():
            _,j = forward_ad.unpack_dual(fp32_weighted_sum(
                forward_ad.make_dual(w,dw),forward_ad.make_dual(m,dm)))
        self.assertEqual(j.view(torch.int32).tolist(),[1,-2147483647])

        # Check a live mixed derivative of both directional terms, not
        # just their numerical replacement.
        w = torch.tensor([.25,.75],requires_grad=True)
        m = torch.tensor([[1.,-2.],[3.,.5]],requires_grad=True)
        dw = torch.tensor([.5,-.25],requires_grad=True)
        dm = torch.tensor([[-.5,1.],[.25,-1.]],requires_grad=True)
        v = torch.tensor([1.,-2.])
        with forward_ad.dual_level():
            _,j = forward_ad.unpack_dual(fp32_weighted_sum(
                forward_ad.make_dual(w,dw),forward_ad.make_dual(m,dm)))
        actual = torch.autograd.grad((j*v).sum(),(w,m,dw,dm))
        wr,mr,dwr,dmr = [x.detach().double().requires_grad_() for x in (w,m,dw,dm)]
        ref = ((dwr[:,None]*mr+wr[:,None]*dmr).sum(-2)*v.double()).sum()
        expected = torch.autograd.grad(ref,(wr,mr,dwr,dmr))
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a,b.float(),rtol=0.,atol=0.)

    def test_fp32_softmax_centered_vjp_and_native_forward(self):
        largest = torch.finfo(torch.float32).max
        rows = [[0., -20., -40.], [-16., 0., -80.],
                [-80., -40., 0.], [0., -3., -4.],
                [0., 0., -30.], [0., 0., 0.],
                [-2., 0., -.5], [0., -25., -26.]]
        upstream = torch.tensor([[1., 0., -.5], [0., -2., 1.],
                                 [1e30, -1e30, 0.], [largest, -largest, .5],
                                 [largest, -largest, 0.],
                                 [largest, -largest, largest],
                                 [.7, -.3, 1.2], [2., 2., 2.]])
        for dtype in (torch.float32, torch.bfloat16):
            for dim in (-1, 0):
                with self.subTest(dtype=dtype, dim=dim):
                    x = torch.tensor(rows, dtype=dtype)
                    g = upstream.clone()
                    if dim == 0:
                        x, g = x.T, g.T  # non-contiguous, non-last axis
                    x.requires_grad_()
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        y = fp32_softmax(x, dim=dim)
                        native = x.detach().float().softmax(dim)
                        self.assertEqual(y.dtype, torch.float32)
                        torch.testing.assert_close(y, native, rtol=0., atol=0.)
                        with torch.no_grad():
                            torch.testing.assert_close(fp32_softmax(x, dim), native,
                                                       rtol=0., atol=0.)
                    y.backward(g)
                    expected = self._softmax_pairwise_reference(x, g, dim).to(dtype)
                    self.assertTrue(torch.isfinite(x.grad).all())
                    torch.testing.assert_close(x.grad, expected,
                                               rtol=3e-5 if dtype == torch.float32 else .009,
                                               atol=0.)
                    actual = x.grad if dim == -1 else x.grad.T
                    self.assertNotEqual(actual[0,0].item(), 0.)
                    self.assertNotEqual(actual[1,1].item(), 0.)
                    self.assertEqual(actual[-1].count_nonzero().item(), 0)
        # Native empty tensors have no contributions or reduction failure.
        empty = torch.empty(2, 0, requires_grad=True)
        fp32_softmax(empty).sum().backward()
        self.assertEqual(empty.grad.numel(), 0)

    def test_fp32_softmax_diffuse_null_direction_and_wide_range(self):
        # A common upstream is the exact null direction for EVERY row,
        # including uniform weights, not only a saturated maximum.
        # The old diffuse VJP gave a false 1e22 gradient for seven
        # equal 1e30 upstreams and -Inf for ten equal FP32 maxima.
        largest = torch.finfo(torch.float32).max
        for dtype in (torch.float32, torch.bfloat16):
            for n in (7, 10, 11, 64, 257):
                for dim in (-1, 0):
                    with self.subTest(dtype=dtype, n=n, dim=dim):
                        x = torch.zeros(3, n, dtype=dtype)
                        x[1] = torch.linspace(-.2, .2, n).to(dtype)
                        x[2] = -x[1]
                        g = torch.stack((torch.full((n,), 1e30),
                                         torch.full((n,), largest),
                                         torch.full((n,), -largest)))
                        if dim == 0:
                            x, g = x.T, g.T
                        x.requires_grad_()
                        with torch.autocast("cpu", dtype=torch.bfloat16):
                            p = fp32_softmax(x, dim)
                            torch.testing.assert_close(p, x.detach().float().softmax(dim),
                                                       atol=0., rtol=0.)
                        p.backward(g)
                        self.assertEqual(x.grad.count_nonzero().item(), 0)
        # A diffuse row with opposite finite signs retains the zero
        # origin rather than manufacturing an overflowing centered dot.
        # Include masked zero-probability lanes and a large common
        # offset with genuinely distinct representable differences.
        rows = torch.tensor([[0.,0.,0.,0.,0.,0.,0.],
                             [0.,-.1,-.2,-.3,-.4,-.5,-.6],
                             [0.,0.,0.,-torch.inf,-torch.inf,-torch.inf,-torch.inf],
                             [0.,0.,0.,0.,0.,0.,0.],
                             [0.,0.,0.,0.,0.,0.,0.]])
        g = torch.tensor([[-largest]+[largest]*6,
                          [largest]+[-largest]*6,
                          [largest, largest, largest, -largest, 0., 0., 0.],
                          [largest, -largest, 0., largest, -largest, 0., largest * .25],
                          [1e30, 1e30+1e24, 1e30-1e24, 1e30,
                           1e30+3e24, 1e30-2e24, 1e30]])
        for dtype in (torch.float32, torch.bfloat16):
            x = rows.detach().to(dtype).clone().requires_grad_()
            p = fp32_softmax(x)
            p.backward(g)
            expected = self._softmax_pairwise_reference(x, g, -1).to(dtype)
            self.assertTrue(torch.isfinite(x.grad).all())
            torch.testing.assert_close(x.grad, expected, atol=0.,
                                       rtol=4e-5 if dtype == torch.float32 else .009)
            self.assertEqual(x.grad[2].count_nonzero().item(), 0)
        # Actual public masked path must exclude padding and empty rows,
        # including nonfinite upstreams at invalid slots.
        x = torch.zeros(2, 8, requires_grad=True)
        valid = torch.tensor([[True, False, True, True, True, True, True, True],
                              [False]*8])
        g = torch.full_like(x, largest).masked_fill(~valid, float("nan"))
        masked_softmax(x, valid).backward(g)
        self.assertEqual(x.grad.count_nonzero().item(), 0)


    def test_fp32_softmax_tiny_competition_vjp(self):
        # One dominant key and many individually unrepresentable products.
        # Also exercise a two-strong-key row where restoring the subnormal
        # dot before multiplying by p_i=1/2 would double-round to zero.
        for n, strong in ((128, 1), (40, 2)):
            logits = torch.tensor([[0.]*strong + [-84.]*n + [-torch.inf]]*2)
            upstream = torch.tensor([[0.]*strong + [2.**-32]*n + [0.],
                                     [0.]*strong + [-2.**-32]*n + [0.]])
            for dim in (-1, 0):
                for bf16 in (False, True):
                    with self.subTest(n=n, strong=strong, dim=dim, bf16=bf16):
                        x = (logits if dim == -1 else logits.T).clone().requires_grad_()
                        g = upstream if dim == -1 else upstream.T
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                            p = fp32_softmax(x, dim)
                            with torch.no_grad():
                                torch.testing.assert_close(fp32_softmax(x, dim), p,
                                                           atol=0., rtol=0.)
                            torch.testing.assert_close(p, x.detach().softmax(dim),
                                                       atol=0., rtol=0.)
                        p.backward(g)
                        expected = self._softmax_pairwise_reference(x, g, dim).float()
                        torch.testing.assert_close(x.grad, expected, rtol=0., atol=0.)
                        actual = x.grad if dim == -1 else x.grad.T
                        self.assertTrue((actual[0, :strong] < 0).all())
                        self.assertTrue((actual[1, :strong] > 0).all())
                        self.assertEqual(actual[:, strong:].count_nonzero().item(), 0)

        # The public mask must still isolate invalid NaN upstreams and
        # all-empty rows, including when all valid contributions are tiny.
        x = torch.tensor([[0.]+[-84.]*128+[float("nan")],
                          [float("nan")]*130], requires_grad=True)
        valid = torch.tensor([[True]*129+[False], [False]*130])
        g = torch.tensor([[0.]+[2.**-32]*128+[float("nan")],
                          [float("nan")]*130])
        masked_softmax(x, valid).backward(g)
        self.assertLess(x.grad[0, 0].item(), 0.)
        self.assertEqual(x.grad.masked_select(~valid).count_nonzero().item(), 0)
        self.assertTrue(torch.isfinite(x.grad).all())

        # A finite overflowing difference in a zero-probability lane is
        # exactly zero after weighting, even in an otherwise tiny row.
        # True nonfinite upstreams on real lanes must not be sanitized.
        largest = torch.finfo(torch.float32).max
        x = torch.tensor([[0., -torch.inf], [0., 0.]], requires_grad=True)
        fp32_softmax(x).backward(torch.tensor([[largest, -largest],
                                               [float("inf"), 0.]]))
        self.assertEqual(x.grad[0].count_nonzero().item(), 0)
        self.assertFalse(torch.isfinite(x.grad[1]).all())

    def test_softmax_all_tiny_vjp_single_rounding(self):
        """All-tiny rows must round the full stored-probability VJP once."""
        from torch.utils.checkpoint import checkpoint

        m, a = 2.**-149, 2.**-125
        rows = torch.tensor([[0.,a,9*m,-a],
                             [0.,a,8*m,-a],
                             [0.,a,7*m,-a],
                             [0.,a,5*m,-a],
                             [m,2*m,3*m,4*m],
                             [0.,-0.,0.,-0.],
                             [a,a,a,a]])
        # Mixed-sign cancellation crosses the minsub midpoint in the
        # first row. The next two straddle the tie; constant rows need
        # no repair, and same-sign rows use a nonzero anchor.
        for sign in (1.,-1.):
            for dim in (-1,0):
                for replay in (False,True):
                    g = sign*rows.clone()
                    x = torch.zeros_like(g)
                    if dim == 0:
                        x,g = x.T,g.T
                    x.requires_grad_()
                    g.requires_grad_()
                    fn = lambda z: fp32_softmax(z,dim)
                    with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS",3):
                        with torch.autocast("cpu",dtype=torch.bfloat16):
                            p = (checkpoint(fn,x,use_reentrant=False)
                                 if replay else fn(x))
                        dx, = torch.autograd.grad(p,x,g,create_graph=True)
                    self.assertTrue(torch.equal(p,x.detach().softmax(dim)))
                    dr = dx if dim == -1 else dx.T
                    gr = g if dim == -1 else g.T
                    for row in range(len(rows)):
                        f = [Fraction.from_float(float(v))
                             for v in gr[row].detach()]
                        dot = sum(f)/4
                        for lane in range(4):
                            value = (f[lane]-dot)/4
                            expected = _product_reference_bits(value,-447)
                            if value:
                                self.assertEqual(dr[row,lane].view(torch.int32).item(),
                                                 expected)
                            else:
                                self.assertEqual(dr[row,lane].item(),0.)
                    self.assertEqual(dr[0,0].item(),-sign*m)
                    mixed, = torch.autograd.grad(dr[0,0],g,retain_graph=True)
                    mr = mixed if dim == -1 else mixed.T
                    self.assertTrue(torch.equal(mr[0],torch.tensor(
                        [.1875,-.0625,-.0625,-.0625])))
                    h, = torch.autograd.grad(dr[0,0],x)
                    self.assertTrue(torch.isfinite(h).all())

        # Native nonuniform probabilities, including the smallest
        # stored FP32 probability on this CPU. Construct upstreams on
        # either side of the exact half-minsub product, not from a
        # rounded FP32 product used as its own reference.
        for logit in (-64.9749984741211,-103.):
            x = torch.tensor([0.,logit],requires_grad=True)
            p = fp32_softmax(x)
            self.assertGreater(p[1].item(),0.)
            q = [Fraction.from_float(float(v)) for v in p.detach()]
            middle = torch.tensor(float(Fraction(1,1<<150)/q[1]))
            values = [torch.nextafter(middle,torch.zeros_like(middle)),
                      middle,torch.nextafter(middle,torch.full_like(middle,float("inf")))]
            for b in values:
                for sign in (1.,-1.):
                    g = torch.stack((torch.zeros_like(b),sign*b))
                    dx, = torch.autograd.grad(p,x,g,retain_graph=True)
                    f = [Fraction.from_float(float(v)) for v in g]
                    dot = sum(w*v for w,v in zip(q,f))
                    for lane in range(2):
                        expected = _product_reference_bits(q[lane]*(f[lane]-dot),-447)
                        self.assertEqual(dx[lane].view(torch.int32).item(),expected)

        # The stored-bit comparison must handle a lazy negative upstream
        # view as well as ordinary strided inputs.
        x = torch.zeros(4,requires_grad=True)
        g = torch._neg_view(rows[0])
        dx, = torch.autograd.grad(fp32_softmax(x),x,g)
        self.assertEqual(dx[0].item(),m)

        # No repair for structurally constant active rows. An invalid
        # NaN is isolated by the public mask, a true Inf is not repaired.
        x = torch.zeros(3,4,requires_grad=True)
        valid = torch.tensor([[True,True,True,False],
                              [False]*4,[True]*4])
        g = torch.tensor([[a,a,a,float("nan")],
                          [float("nan")]*4,[0.,a,float("inf"),-a]])
        masked_softmax(x,valid).backward(g)
        self.assertEqual(x.grad[:2].count_nonzero().item(),0)
        self.assertFalse(torch.isfinite(x.grad[2]).all())

    def test_cgc_softmax_all_tiny_retains_geometry_gradient(self):
        """A true all-tiny competition reaches grouped CGC geometry."""
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1,kernel_hidden_dims=[],
                        position_hidden_dims=[],weight_hidden_dims=[],
                        scale_gate_hidden_dims=[],activation="identity",dropout=0.)
        m, a = 2.**-149, 2.**-124
        # All probabilities are 1/8, and the centered products are tiny.
        # Key 1 has zero message but nonzero distance/learned bias
        # derivative. The dot's exact tail gives -33/64*m for that key,
        # whereas the old enlarged FP32 path returned signed zero.
        for sign in (1.,-1.):
            for chunk,replay in ((1,False),(3,True)):
                net = ContinuousGeometryConvolution(1,1,[1.],cfg,[]).eval()
                with torch.no_grad():
                    for param in net.parameters():
                        param.zero_()
                    net.source.weight.fill_(1.)
                    scale = net.scales[0]
                    scale.kernel.last.bias.fill_(20.)
                    scale.weight.mlp.first.weight[0,2] = 1.
                    net.out.weight[0,1] = 1.
                row = sign*torch.tensor([0.,0.,a,33*m,-a,0.,0.,0.])
                x = row.view(1,1,8,1).expand(1,2,8,1).clone().requires_grad_()
                u = torch.zeros(1,8,3)
                u[0,1,0] = 1.
                u.requires_grad_()
                def compute(f,r):
                    return net(f,ContinuousGeometry(r),message_chunk=chunk)
                out = (checkpoint(compute,x,u,use_reentrant=False)
                       if replay else compute(x,u))
                out[0,:,0,0].sum().backward()
                self.assertEqual(scale.weight.mlp.first.weight.grad[0,2].item(),
                                 -sign*2*m)
                self.assertEqual(u.grad[0,1,0].item(),sign*2*m)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(torch.isfinite(u.grad).all())
                self.assertTrue(all(v.grad is None or torch.isfinite(v.grad).all()
                                    for v in net.parameters()))

    def test_softmax_finite_range_vjp_single_rounding(self):
        """Finite wide centered differences must not erase another key's VJP."""
        from torch.utils.checkpoint import checkpoint
        a = 2.**127
        maximum = torch.finfo(torch.float32).max
        # Exact native binary probabilities in the first three rows.
        # Row 1 has only a zero-probability wide key; row 2 is a true
        # near-mean null; row 3 has a wide final residual but no wide
        # original delta (its mixed upstreams use the zero origin).
        logits = torch.tensor([[math.log(2.),0.,0.,-torch.inf],
                               [math.log(2.),0.,0.,-torch.inf],
                               [math.log(2.),0.,0.,-torch.inf],
                               [0.,0.,0.,0.]])
        g = torch.tensor([[a,-a,a/3,0.],
                          [a,0.,2*a/3,-a],
                          [maximum,-maximum,maximum/3,0.],
                          [maximum,maximum,maximum,-maximum]])
        for sign in (1.,-1.):
            for dim in (-1,0):
                for replay in (False,True):
                    with self.subTest(sign=sign,dim=dim,replay=replay):
                        x = logits.clone()
                        upstream = sign*g.clone()
                        if dim == 0:
                            x,upstream = x.T,upstream.T
                        x.requires_grad_()
                        upstream.requires_grad_()
                        fn = lambda z: fp32_softmax(z,dim)
                        # A budget smaller than one row also exercises
                        # streamed term and selected lane accumulation.
                        with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS",3):
                            with torch.autocast("cpu",dtype=torch.bfloat16):
                                p = (checkpoint(fn,x,use_reentrant=False)
                                     if replay else fn(x))
                            dx, = torch.autograd.grad(p,x,upstream,create_graph=True)
                        self.assertTrue(torch.equal(p,x.detach().softmax(dim)))
                        pr = p.detach() if dim == -1 else p.detach().T
                        gr = upstream.detach() if dim == -1 else upstream.detach().T
                        dr = dx if dim == -1 else dx.T
                        for row in range(len(g)):
                            q = [Fraction.from_float(float(v)) for v in pr[row]]
                            f = [Fraction.from_float(float(v)) for v in gr[row]]
                            # The stored probabilities here sum to exactly 1,
                            # so the pairwise and centered formulas coincide.
                            self.assertEqual(sum(q),1)
                            dot = sum(w*v for w,v in zip(q,f))
                            for lane in range(4):
                                value = q[lane]*(f[lane]-dot)
                                if value:
                                    self.assertEqual(dr[row,lane].view(torch.int32).item(),
                                                     _product_reference_bits(value,-447))
                                else:
                                    self.assertEqual(dr[row,lane].item(),0.)
                        self.assertEqual(dr[0,2].item(),sign*2.**98)
                        self.assertEqual(dr[1,2].item(),sign*2.**99)
                        mixed, = torch.autograd.grad(dr[0,2],upstream,retain_graph=True)
                        mr = mixed if dim == -1 else mixed.T
                        torch.testing.assert_close(mr[0],torch.tensor(
                            [-.125,-.0625,.1875,0.]),atol=0.,rtol=0.)
                        self.assertEqual(mr[1:].count_nonzero().item(),0)
                        h, = torch.autograd.grad(dr[0,2],x)
                        self.assertTrue(torch.isfinite(h).all())

        # Nonuniform probabilities can sum slightly above one in stored
        # FP32. Even the distributed centered dot may then overflow.
        # Use the stored-p pairwise formula, which does not falsely
        # assume that the stored probability mass is exactly one.
        for padding in (False,True):
            for sign in (1.,-1.):
                values = [1.3586349487304688,-.8920370936393738,
                          -.9734323024749756,.4842311143875122,.3922768235206604]
                if padding:
                    values.append(-torch.inf)
                x = torch.tensor(values,requires_grad=True)
                p = fp32_softmax(x)
                self.assertGreaterEqual(p[0].item(),.5)
                upstream = torch.full_like(p,-sign*maximum)
                upstream[0] = sign*maximum
                dx, = torch.autograd.grad(p,x,upstream)
                q = [Fraction.from_float(float(v)) for v in p.detach()]
                f = [Fraction.from_float(float(v)) for v in upstream]
                dot = sum(w*v for w,v in zip(q,f))
                for lane in range(len(values)):
                    expected = q[lane]*(f[lane]*sum(q)-dot)
                    if expected:
                        self.assertEqual(dx[lane].view(torch.int32).item(),
                                         _product_reference_bits(expected,-447))
                    else:
                        self.assertEqual(dx[lane].item(),0.)
                self.assertTrue(torch.isfinite(dx).all())

        # The two equal stored strong probabilities have opposite
        # upstreams. A tiny third probability must not acquire a false
        # gradient merely because p.sum() is not exactly 1 in real units.
        x = torch.tensor([0.,0.,-30.],requires_grad=True)
        p = fp32_softmax(x)
        self.assertGreater(p[2].item(),0.)
        self.assertEqual(p[0].item(),p[1].item())
        dx, = torch.autograd.grad(p,x,torch.tensor([maximum,-maximum,0.]))
        self.assertEqual(dx[2].item(),0.)
        self.assertEqual(dx[0].item(),-dx[1].item())

        # A masked nonfinite upstream is isolated by masked_softmax;
        # a genuine nonfinite factor still propagates on a valid key.
        x = torch.tensor([[math.log(2.),0.,0.,0.],
                          [0.,0.,0.,0.],[0.,0.,0.,0.]],requires_grad=True)
        valid = torch.tensor([[True,True,True,False],
                              [False]*4,[True]*4])
        upstream = torch.tensor([[a,-a,a/3,float("nan")],
                                 [float("inf")]*4,[a,-a,float("inf"),0.]])
        dx, = torch.autograd.grad(masked_softmax(x,valid),x,upstream)
        self.assertEqual(dx[0,2].item(),2.**98)
        self.assertEqual(dx[~valid].count_nonzero().item(),0)
        self.assertFalse(torch.isfinite(dx[2]).all())

    def test_cgc_softmax_finite_range_reaches_bias_and_reference(self):
        """Exercise the real continuous weight graph with finite features."""
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1,kernel_hidden_dims=[],
                        position_hidden_dims=[],weight_hidden_dims=[],
                        scale_gate_hidden_dims=[],activation="identity",dropout=0.)
        for sign in (1.,-1.):
            for chunk,replay in ((1,False),(3,True)):
                net = ContinuousGeometryConvolution(1,1,[1.],cfg,[]).eval()
                with torch.no_grad():
                    for param in net.parameters():
                        param.zero_()
                    net.source.weight.fill_(1.)
                    scale = net.scales[0]
                    scale.kernel.last.bias.fill_(20.)
                    # At query 0: logits [0,ln4,ln2,0], p=[1/8,1/2,1/4,1/8].
                    # The z-only edge isolates the near-mean gradient.
                    scale.weight.mlp.first.weight[0,2:5] = torch.tensor(
                        [1.+math.log(4.),1.+math.log(2.),1.])
                    net.out.weight[0,1] = 1.
                x = torch.tensor([[[0.],[1.],[-1.],[2./7.]]],requires_grad=True)
                u = torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]],
                                 requires_grad=True)
                def compute(f,r):
                    return net(f,ContinuousGeometry(r),message_chunk=chunk)
                out = (checkpoint(compute,x,u,use_reentrant=False)
                       if replay else compute(x,u))
                self.assertTrue(torch.isfinite(out).all())
                out[0,0,0].backward(torch.tensor(sign*2.**127))
                # The forward features are ordinary. Only dL/dweight has
                # an overflowing finite center difference. For stored x3,
                # the exact residual product at z is sign*3*2**96.
                self.assertEqual(scale.weight.mlp.first.weight.grad[0,4].item(),
                                 sign*3*2.**96)
                self.assertEqual(u.grad[0,3,2].item(),-sign*3*2.**96)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(torch.isfinite(u.grad).all())
                self.assertTrue(all(v.grad is None or torch.isfinite(v.grad).all()
                                    for v in net.parameters()))

    def test_fp32_softmax_diffuse_weak_opposing_messages(self):
        # In diffuse rows with coherent weighted signs, a weak opposite
        # message is genuine competition, not a cancelling mixed row.
        # The old zero-origin VJP rounded all strong lanes to zero.
        largest = torch.finfo(torch.float32).max
        for n in (7, 64, 128):
            rows = torch.tensor([[0.] * n + [-24., -torch.inf],
                                 [-24.] + [0.] * n + [-torch.inf],
                                 [0.] * n + [-60., -torch.inf],
                                 [0.] * n + [-24., -torch.inf]])
            g = torch.tensor([[1.] * n + [-1., -largest],
                              [1.] + [-1.] * n + [largest],
                              [1e15] * n + [-1e15, -largest],
                              [largest * .5] * n + [-largest, -largest]])
            for dtype in (torch.float32, torch.bfloat16):
                for dim in (-1, 0):
                    with self.subTest(n=n, dtype=dtype, dim=dim):
                        x = rows.to(dtype).clone()
                        upstream = g
                        if dim == 0:
                            x, upstream = x.T, g.T
                        x.requires_grad_()
                        with torch.autocast("cpu", dtype=torch.bfloat16):
                            p = fp32_softmax(x, dim)
                            torch.testing.assert_close(
                                p, x.detach().float().softmax(dim), rtol=0., atol=0.)
                            with torch.no_grad():
                                torch.testing.assert_close(fp32_softmax(x, dim), p,
                                                           rtol=0., atol=0.)
                        p.backward(upstream)
                        expected = self._softmax_pairwise_reference(
                            x, upstream, dim).to(dtype)
                        self.assertTrue(torch.isfinite(x.grad).all())
                        torch.testing.assert_close(
                            x.grad, expected, rtol=.012 if dtype == torch.bfloat16 else 5e-6,
                            atol=0.)
                        actual = x.grad if dim == -1 else x.grad.T
                        self.assertTrue((actual[0, :n] > 0).all())
                        self.assertTrue((actual[1, 1:n+1] < 0).all())
                        self.assertEqual(actual[:, -1].count_nonzero().item(), 0)

        # Opposing weighted mass really can cancel. In particular, a
        # small independent g must not disappear after moving the origin
        # to an unrelated large value. Keep the original zero-reference
        # path in this case and compare ordinary mixed-sign Hessians.
        x = torch.zeros(1, 4, requires_grad=True)
        g = torch.tensor([[1e20, -1e20, 0., 0.]])
        fp32_softmax(x).backward(g)
        torch.testing.assert_close(x.grad, g / 4., rtol=0., atol=0.)
        for logits, upstream in (
                ([0., -.1, -.2, -3.], [1., .95, 1.1, -.7]),
                ([0., -.1, -.2, -.3], [1., -1., .25, -.5])):
            x = torch.tensor(logits, requires_grad=True)
            ref = x.detach().double().requires_grad_()
            g = torch.tensor(upstream)
            v = torch.tensor([.2, -.5, .7, -.9])
            grad = torch.autograd.grad((fp32_softmax(x)*g).sum(), x,
                                       create_graph=True)[0]
            ref_grad = torch.autograd.grad((ref.softmax(-1)*g.double()).sum(), ref,
                                           create_graph=True)[0]
            h = torch.autograd.grad((grad*v).sum(), x)[0]
            ref_h = torch.autograd.grad((ref_grad*v.double()).sum(), ref)[0]
            torch.testing.assert_close(grad, ref_grad.float(), rtol=2e-5, atol=2e-8)
            torch.testing.assert_close(h, ref_h.float(), rtol=3e-5, atol=3e-8)

        # Actual public mask: invalid upstream NaNs and fully empty rows
        # must not enter either reference choice or gradient calculation.
        x = torch.zeros(2, 9, requires_grad=True)
        with torch.no_grad():
            x[0, 7] = -24.
        valid = torch.tensor([[True]*8+[False], [False]*9])
        g = torch.tensor([[1.]*7+[-1., float("nan")], [float("nan")]*9])
        masked_softmax(x, valid).backward(g)
        self.assertTrue((x.grad[0, :7] > 0).all())
        self.assertEqual(x.grad.masked_select(~valid).count_nonzero().item(), 0)

    def test_fp32_softmax_masks_higher_derivatives_and_nonfinite(self):
        logits = torch.tensor([[[0., float("nan"), -20.], [-20., 0., float("inf")]],
                               [[float("nan")]*3, [float("inf")]*3]],
                              requires_grad=True)
        mask = torch.tensor([[[True, False, True], [True, True, False]],
                             [[False]*3, [False]*3]])
        g = torch.tensor([[[1., float("nan"), 0.], [0., -2., float("inf")]],
                          [[float("nan")]*3, [float("inf")]*3]])
        y = masked_softmax(logits, mask)
        with torch.no_grad():
            native = torch.where(mask.any(-1, keepdim=True),
                                 logits.masked_fill(~mask, -torch.inf), 0.).softmax(-1)
            native = native.masked_fill(~mask, 0.)
        torch.testing.assert_close(y, native, atol=0., rtol=0.)
        y.backward(g)
        expected = self._softmax_pairwise_reference(
            logits.detach().masked_fill(~mask, -torch.inf).masked_fill(
                ~mask.any(-1, keepdim=True), 0.),
            g.masked_fill(~mask, 0.)).float().masked_fill(~mask, 0.)
        torch.testing.assert_close(logits.grad, expected, atol=0., rtol=3e-6)
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[~mask].count_nonzero().item(), 0)
        self.assertTrue((logits.grad[0][mask[0]] != 0).all())

        # Ordinary higher derivatives of a nonconstant scalar objective,
        # across both the centered and ordinary VJP paths.
        x = torch.tensor([[1.4, -.5, .2], [.1, -.2, .3]], requires_grad=True)
        xr = x.detach().double().requires_grad_()
        a, b = fp32_softmax(x), xr.softmax(-1)
        for weights in ([[.4, -.8, 1.2], [1.1, -.3, .5]],
                        [[.7, .2, -.1], [-.3, .4, .9]],
                        [[-.6, .8, .3], [.1, -.2, .7]]):
            w = torch.tensor(weights)
            a, = torch.autograd.grad((a*w).sum(), x, create_graph=True)
            b, = torch.autograd.grad((b*w.double()).sum(), xr, create_graph=True)
            torch.testing.assert_close(a, b.float(), atol=6e-7, rtol=2e-5)
        bad = torch.tensor([[float("inf"), 1.], [-float("inf")]*2,
                            [float("nan"), 0.], [0., -20.]], requires_grad=True)
        out = fp32_softmax(bad)
        torch.testing.assert_close(out, bad.detach().softmax(-1),
                                   atol=0., rtol=0., equal_nan=True)
        out.backward(torch.tensor([[1., 1.], [1., 1.], [1., 1.],
                                   [float("inf"), 1.]]))
        self.assertTrue((~torch.isfinite(bad.grad)).all())

    @staticmethod
    def _gelu_reference(x, g):
        # Independent exact derivative evaluated in FP64 at the stored
        # feature and incoming gradient, not a second production VJP.
        x, g = x.detach().double(), g.detach().double()
        cdf = .5 * torch.special.erfc(-x / math.sqrt(2.))
        pdf = torch.exp(-.5 * x.square()) / math.sqrt(2. * math.pi)
        return g * (cdf + x * pdf)

    def test_learned_gelu_stationary_slope_and_mixed_derivatives(self):
        # The closest FP32 input to the exact stationary point still has
        # a nonzero derivative. Include both sides and the Taylor switch.
        root_word = torch.tensor(-0.7517915368080139).view(torch.int32).item()
        close = torch.arange(root_word - 32, root_word + 33,
                             dtype=torch.int32).view(torch.float32)
        local = torch.linspace(-0.03125, 0.03125, 65) + close[32]
        edges = torch.stack([
            torch.nextafter(local[0], torch.tensor(-float("inf"))),
            torch.nextafter(local[-1], torch.tensor(float("inf"))),
            torch.tensor(-0.8), torch.tensor(-0.7)])
        values = torch.cat((close, local, edges))
        # Use a strided tensor and signed upstreams, including large
        # finite upstreams for which the relative error becomes material.
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                if dtype == torch.bfloat16:
                    values_d = torch.linspace(-0.79, -0.71, 41).to(dtype)
                else:
                    values_d = values
                x = torch.stack((values_d, values_d), dim=1).t().requires_grad_()
                self.assertFalse(x.is_contiguous())
                g = torch.empty_like(x)
                g[0] = 2.**100
                g[1] = -2.**90
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    y = learned_gelu(x)
                torch.testing.assert_close(y, F.gelu(x.detach()), rtol=0, atol=0)
                got, = torch.autograd.grad(y, x, g)
                expected = self._gelu_reference(x, g).to(dtype)
                self.assertTrue((got != 0).all())
                self.assertTrue((got.sign() == expected.sign()).all())
                tol = 5e-7 if dtype == torch.float32 else .008
                # Outside the local interval retain the original erfcx
                # path and its normal FP32 error, rather than globally
                # changing the analytic backward.
                if dtype == torch.float32:
                    torch.testing.assert_close(got[:, :-4], expected[:, :-4],
                                               rtol=tol, atol=0)
                    torch.testing.assert_close(got[:, -4:], expected[:, -4:],
                                               rtol=2e-5, atol=0)
                else:
                    torch.testing.assert_close(got, expected, rtol=tol, atol=0)

        # A differentiable upstream must retain its VJP; derivatives
        # through the local expansion are not detached numerical patches.
        x = close[::8].clone().requires_grad_()
        g = torch.linspace(-2., 3., x.numel(), requires_grad=True)
        ref = x.detach().double().requires_grad_()
        ref_g = g.detach().double().requires_grad_()
        y = learned_gelu(x)
        z = .5 * ref * torch.special.erfc(-ref / math.sqrt(2.))
        dx, = torch.autograd.grad(y, x, g, create_graph=True)
        dz, = torch.autograd.grad(z, ref, ref_g, create_graph=True)
        torch.testing.assert_close(dx, dz.float(), rtol=5e-7, atol=0)
        dg, = torch.autograd.grad(dx.sum(), g, retain_graph=True)
        ref_dg, = torch.autograd.grad(dz.sum(), ref_g, retain_graph=True)
        torch.testing.assert_close(dg, ref_dg.float(), rtol=5e-7, atol=0)
        for _ in range(2):
            dx, = torch.autograd.grad(dx.sum(), x, create_graph=True)
            dz, = torch.autograd.grad(dz.sum(), ref, create_graph=True)
            torch.testing.assert_close(dx, dz.float(), rtol=2e-6, atol=2e-7)

    def test_default_mlp_gelu_stationary_gradient_checkpoint_and_padding(self):
        from torch.utils.checkpoint import checkpoint
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                # Real default MLP, not a mocked derivative. Identity
                # affines expose the slope at actual stored preactivations
                # to both learning parameters and input features.
                mlp = MLP(2, [2], 2, dropout=0.0)
                with torch.no_grad():
                    mlp.first.weight.copy_(torch.eye(2))
                    mlp.first.bias.zero_()
                    mlp.last.weight.copy_(torch.eye(2))
                    mlp.last.bias.zero_()
                x = torch.tensor([[[-0.7517915368080139, -0.7517914772033691],
                                   [float("nan"), float("inf")]],
                                  [[float("inf"), float("nan")],
                                   [float("nan"), float("inf")]]],
                                 requires_grad=True)
                valid = torch.tensor([[True, False], [False, False]])
                with torch.no_grad(), torch.autocast(
                        "cpu", dtype=torch.bfloat16, enabled=bf16):
                    with patch("rgformer.components.learned_gelu", F.gelu):
                        native = mlp(x, valid=valid)
                    stored = mlp.first(x.detach()[0, :1])[0]
                rng = torch.random.get_rng_state().clone()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    y = checkpoint(lambda a: mlp(a, valid=valid), x,
                                   use_reentrant=False)
                torch.testing.assert_close(y, native, rtol=0, atol=0)
                g = torch.zeros_like(y)
                g[0, 0] = g.new_tensor([2.**100, -2.**90])
                expected = self._gelu_reference(stored, g[0, 0]).to(y.dtype)
                y.backward(g)
                tol = .008 if bf16 else 5e-7
                torch.testing.assert_close(mlp.first.bias.grad, expected.float(),
                                           rtol=tol, atol=0)
                want_weight = (expected[:, None] *
                               x.detach()[0, 0].to(y.dtype)).float()
                torch.testing.assert_close(mlp.first.weight.grad, want_weight,
                                           rtol=tol, atol=0)
                torch.testing.assert_close(x.grad[0, 0], expected.float(),
                                           rtol=tol, atol=0)
                self.assertTrue((expected != 0).all())
                self.assertEqual(x.grad[~valid].count_nonzero().item(), 0)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(all(torch.isfinite(p.grad).all()
                                    for p in mlp.parameters()))
                self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))

    def test_learned_gelu_range_and_dtype(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                maximum = torch.finfo(dtype).max
                x = torch.tensor([-1e30, -20., -19., -18., -16., -15., -14.,
                                  -13., -10.125, -10., -9.875, -7., -6., -5.,
                                  -3., -1., -.5, 0., .5, 1., 3., 7., 1e30],
                                 dtype=dtype, requires_grad=True)
                g = torch.tensor([maximum, maximum, -maximum, 1e30,
                                  -1e30, 1e30, -1e30, 1e30, -1e30, 1e30,
                                  -1e30, 1., -1., 2., 0., -2., 3., -4.,
                                  2., -1., 2., -1., 1.], dtype=dtype)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    y = learned_gelu(x)
                    native = F.gelu(x.detach(), approximate="none")
                    self.assertEqual(y.dtype, dtype)
                    torch.testing.assert_close(y, native, rtol=0, atol=0)
                    with torch.no_grad():
                        torch.testing.assert_close(learned_gelu(x), native,
                                                   rtol=0, atol=0)
                y.backward(g)
                expected = self._gelu_reference(x, g).to(dtype)
                tiny = 2.0**(-149 if dtype == torch.float32 else -133)
                torch.testing.assert_close(x.grad, expected, atol=2*tiny,
                                           rtol=2e-5 if dtype == torch.float32 else .008)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue((x.grad[2:13] != 0).all())
                self.assertEqual(x.grad[:2].count_nonzero().item(), 0)
                self.assertEqual(x.grad[14].item(), 0.)

    def test_learned_gelu_higher_derivatives_and_nonfinite(self):
        x = torch.tensor([-3., -1., 0., 1., 3.], requires_grad=True)
        ref = x.detach().double().requires_grad_()
        y = learned_gelu(x)
        z = .5 * ref * torch.special.erfc(-ref / math.sqrt(2.))
        for _ in range(3):
            y, = torch.autograd.grad(y.sum(), x, create_graph=True)
            z, = torch.autograd.grad(z.sum(), ref, create_graph=True)
            torch.testing.assert_close(y, z.float(), rtol=4e-6, atol=4e-7)
        x = torch.tensor([float("inf"), -float("inf"), float("nan"),
                          -15., -7., 1., 3.], requires_grad=True)
        g = torch.tensor([1., 1., 1., 0., float("inf"), float("inf"),
                          float("nan")])
        y = learned_gelu(x)
        torch.testing.assert_close(y, F.gelu(x.detach()), rtol=0, atol=0,
                                   equal_nan=True)
        y.backward(g)
        self.assertTrue(x.grad[:3].isnan().all())
        self.assertEqual(x.grad[3].item(), 0.)
        self.assertTrue(x.grad[4].isneginf())
        self.assertTrue(x.grad[5].isposinf())
        self.assertTrue(x.grad[6].isnan())
        d = torch.tensor([-7., 1.], dtype=torch.float64, requires_grad=True)
        y, z = learned_gelu(d), F.gelu(d)
        torch.testing.assert_close(y, z, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(y.sum(), d)[0],
                                   torch.autograd.grad(z.sum(), d)[0], rtol=0, atol=0)

    def test_default_mlp_gelu_tail_checkpoint_and_padding(self):
        from torch.utils.checkpoint import checkpoint
        from unittest.mock import patch
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                # Default MLP activation is used by the actual geometry
                # kernels, dynamic weights, memories and prediction heads.
                mlp = MLP(2, [2], 2, dropout=0.0)
                with torch.no_grad():
                    mlp.first.weight.copy_(torch.eye(2))
                    mlp.first.bias.copy_(torch.tensor([-8., -16.]))
                    mlp.last.weight.copy_(torch.eye(2))
                    mlp.last.bias.zero_()
                x = torch.tensor([[[1., 2.], [float("nan"), float("inf")]],
                                  [[float("nan"), float("inf")],
                                   [float("inf"), float("nan")]]],
                                 requires_grad=True)
                valid = torch.tensor([[True, False], [False, False]])
                with torch.no_grad(), torch.autocast(
                        "cpu", dtype=torch.bfloat16, enabled=bf16):
                    with patch("rgformer.components.learned_gelu", F.gelu):
                        native = mlp(x, valid=valid)
                    stored = mlp.first(x.detach()[0, :1])[0]
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    y = checkpoint(lambda a: mlp(a, valid=valid), x,
                                   use_reentrant=False)
                torch.testing.assert_close(y, native, rtol=0, atol=0)
                g = torch.zeros_like(y)
                g[0, 0] = g.new_tensor([1., -1e30])
                expected = self._gelu_reference(stored, g[0, 0]).to(y.dtype)
                y.backward(g)
                tol = .008 if bf16 else 2e-5
                torch.testing.assert_close(mlp.first.bias.grad, expected.float(),
                                           rtol=tol, atol=0)
                want_weight = (expected[:, None] * x.detach()[0, 0].to(y.dtype)).float()
                torch.testing.assert_close(mlp.first.weight.grad, want_weight,
                                           rtol=tol, atol=0)
                torch.testing.assert_close(x.grad[0, 0], expected.float(),
                                           rtol=tol, atol=0)
                self.assertTrue((expected != 0).all())
                self.assertEqual(x.grad[~valid].count_nonzero().item(), 0)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in mlp.parameters()))

    @staticmethod
    def _silu_reference(x, g):
        # Independent FP64 derivative, evaluated at stored input/upstream.
        x, g = x.detach().double(), g.detach().double()
        e = torch.exp(-x.abs())
        s = torch.where(x >= 0, 1 / (1 + e), e / (1 + e))
        return g * (s + x * e / (1 + e).square())

    def test_learned_silu_stationary_slope_and_mixed_derivatives(self):
        # Compare against the independent FP64 analytic reference at
        # stored inputs, not the rounded SiLU output or a rounded root.
        center = torch.tensor(-1.2784645557403564)
        word = center.view(torch.int32).item()
        adjacent = torch.arange(word - 32, word + 33,
                                dtype=torch.int32).view(torch.float32)
        local = center + torch.linspace(-0.03125, 0.03125, 65)
        outside = torch.stack((
            torch.nextafter(local[0], torch.tensor(-float("inf"))),
            torch.nextafter(local[-1], torch.tensor(float("inf"))),
            torch.tensor(-1.4), torch.tensor(-1.2)))
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                values = (torch.cat((adjacent, local, outside))
                          if dtype == torch.float32 else
                          torch.linspace(-1.35, -1.20, 81).to(dtype))
                x = torch.stack((values, values), dim=1).t().requires_grad_()
                self.assertFalse(x.is_contiguous())
                g = torch.empty_like(x)
                g[0] = 2.**100
                g[1] = -2.**90
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    y = learned_silu(x)
                torch.testing.assert_close(y, F.silu(x.detach()), rtol=0, atol=0)
                got, = torch.autograd.grad(y, x, g)
                expected = self._silu_reference(x, g).to(dtype)
                self.assertTrue((got != 0).all())
                self.assertTrue((got.sign() == expected.sign()).all())
                if dtype == torch.float32:
                    torch.testing.assert_close(got[:, :-4], expected[:, :-4],
                                               rtol=5e-7, atol=0)
                    torch.testing.assert_close(got[:, -4:], expected[:, -4:],
                                               rtol=2e-5, atol=0)
                else:
                    torch.testing.assert_close(got, expected, rtol=.008, atol=0)

        # The expm1 identity must remain differentiable with respect to
        # both the preactivation and an independent, live upstream.
        x = torch.cat((adjacent[::8], local[::8], outside)).requires_grad_()
        g = torch.linspace(-2., 3., x.numel(), requires_grad=True)
        ref = x.detach().double().requires_grad_()
        ref_g = g.detach().double().requires_grad_()
        y, z = learned_silu(x), ref * ref.sigmoid()
        dx, = torch.autograd.grad(y, x, g, create_graph=True)
        dz, = torch.autograd.grad(z, ref, ref_g, create_graph=True)
        torch.testing.assert_close(dx, dz.float(), rtol=2e-5, atol=0)
        dg, = torch.autograd.grad(dx.sum(), g, retain_graph=True)
        ref_dg, = torch.autograd.grad(dz.sum(), ref_g, retain_graph=True)
        torch.testing.assert_close(dg, ref_dg.float(), rtol=2e-5, atol=0)
        for _ in range(2):
            dx, = torch.autograd.grad(dx.sum(), x, create_graph=True)
            dz, = torch.autograd.grad(dz.sum(), ref, create_graph=True)
            torch.testing.assert_close(dx, dz.float(), rtol=3e-6, atol=2e-7)

    def test_silu_stationary_gradient_real_swiglu_and_mlp(self):
        from torch.utils.checkpoint import checkpoint
        for swiglu in (True, False):
            for bf16 in (False, True):
                with self.subTest(swiglu=swiglu, bf16=bf16):
                    if swiglu:
                        model = SwiGLU(2, dict(activation="swiglu", hidden_dim=2,
                                               dropout=0.0))
                        first, last = model.gate, model.out
                    else:
                        model = MLP(2, [2], 2, act="silu", dropout=0.0)
                        first, last = model.first, model.last
                    with torch.no_grad():
                        first.weight.copy_(torch.eye(2))
                        first.bias.zero_()
                        last.weight.copy_(torch.eye(2))
                        last.bias.zero_()
                        if swiglu:
                            model.value.weight.zero_()
                            model.value.bias.copy_(torch.tensor([2., -.5]))
                    x = torch.tensor([[[-1.2784645557403564, -1.2784644365310669],
                                       [float("nan"), float("inf")]],
                                      [[float("inf"), float("nan")],
                                       [float("nan"), float("inf")]]],
                                     requires_grad=True)
                    valid = torch.tensor([[True, False], [False, False]])
                    with torch.no_grad(), torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=bf16):
                        with patch("rgformer.components.learned_silu", F.silu):
                            native = model(x, valid=valid)
                        stored = first(x.detach()[0, :1])[0]
                    rng = torch.random.get_rng_state().clone()
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        y = checkpoint(lambda a: model(a, valid=valid), x,
                                       use_reentrant=False, preserve_rng_state=True)
                    torch.testing.assert_close(y, native, rtol=0, atol=0)
                    g = torch.zeros_like(y)
                    g[0, 0] = g.new_tensor([2.**100, -2.**90])
                    upstream = g[0, 0]
                    if swiglu:
                        # The actual gate-product gradient is rounded at
                        # the original feature boundary before SiLU VJP.
                        upstream = upstream * model.value.bias.detach().to(y.dtype)
                    expected = self._silu_reference(stored, upstream).to(y.dtype)
                    y.backward(g)
                    tol = .008 if bf16 else 5e-7
                    self.assertTrue((expected != 0).all())
                    torch.testing.assert_close(first.bias.grad, expected.float(),
                                               rtol=tol, atol=0)
                    want_weight = (expected[:, None] *
                                   x.detach()[0, 0].to(y.dtype)).float()
                    torch.testing.assert_close(first.weight.grad, want_weight,
                                               rtol=tol, atol=0)
                    torch.testing.assert_close(x.grad[0, 0], expected.float(),
                                               rtol=tol, atol=0)
                    self.assertEqual(x.grad[~valid].count_nonzero().item(), 0)
                    self.assertTrue(torch.isfinite(x.grad).all())
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in model.parameters()))
                    self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))

    def test_learned_silu_range_and_dtype(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.tensor([-196., -190., -160., -120., -100., -90.,
                                  -81., -80., -79., -20., -3., -1.3, -1.,
                                  0., 1., 3., 20., 100., -1e30, 1e30],
                                 dtype=dtype, requires_grad=True)
                g = torch.tensor([torch.finfo(dtype).max, -torch.finfo(dtype).max,
                                  1e30, -1e30, 1e30, -1e30, 1e30, -1e30,
                                  1e30, -2., 1., 3., -2., 4., -1., 2., 1e30,
                                  -1e30, 1., -1.], dtype=dtype)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    y = learned_silu(x)
                    native = F.silu(x.detach())
                    self.assertEqual(y.dtype, dtype)
                    torch.testing.assert_close(y, native, atol=0, rtol=0)
                    with torch.no_grad():
                        torch.testing.assert_close(learned_silu(x), native,
                                                   atol=0, rtol=0)
                y.backward(g)
                expected = self._silu_reference(x, g).to(dtype)
                tiny = 2.0**(-149 if dtype == torch.float32 else -133)
                torch.testing.assert_close(x.grad, expected, atol=2*tiny,
                                           rtol=2e-5 if dtype == torch.float32 else .008)
                self.assertTrue(torch.isfinite(x.grad).all())
                for i in (2, 3, 4, 5):
                    self.assertNotEqual(x.grad[i].item(), 0.)

    def test_learned_silu_higher_derivatives_and_nonfinite(self):
        x = torch.tensor([-3., -1., 0., 1., 3.], requires_grad=True)
        ref = x.detach().double().requires_grad_()
        y, z = learned_silu(x), ref * ref.sigmoid()
        for _ in range(3):
            y, = torch.autograd.grad(y.sum(), x, create_graph=True)
            z, = torch.autograd.grad(z.sum(), ref, create_graph=True)
            torch.testing.assert_close(y, z.float(), rtol=3e-6, atol=3e-7)
        x = torch.tensor([float("inf"), -float("inf"), float("nan"),
                          -100., 1., 3.], requires_grad=True)
        g = torch.tensor([1., 1., 1., 0., float("inf"), float("nan")])
        y = learned_silu(x)
        torch.testing.assert_close(y, F.silu(x.detach()), rtol=0, atol=0,
                                   equal_nan=True)
        y.backward(g)
        self.assertTrue(x.grad[:3].isnan().all())
        self.assertEqual(x.grad[3].item(), 0.)
        self.assertTrue(x.grad[4].isposinf())
        self.assertTrue(x.grad[5].isnan())
        # No FP64 reference-path substitution.
        d = torch.tensor([-100., 1.], dtype=torch.float64, requires_grad=True)
        torch.testing.assert_close(learned_silu(d), F.silu(d), rtol=0, atol=0)

    def test_swiglu_saturated_tail_checkpoint_and_padding(self):
        from torch.utils.checkpoint import checkpoint
        from unittest.mock import patch
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                ffn = SwiGLU(2, dict(activation="swiglu", hidden_dim=2,
                                     dropout=0.0))
                with torch.no_grad():
                    ffn.gate.weight.zero_()
                    ffn.gate.bias.copy_(torch.tensor([-90., -100.]))
                    ffn.value.weight.zero_()
                    ffn.value.bias.copy_(torch.tensor([2., 3.]))
                    ffn.out.weight.copy_(torch.eye(2))
                    ffn.out.bias.zero_()
                if bf16:
                    x = torch.tensor([[[1., 2.], [float("nan"), float("nan")]],
                                      [[float("nan"), float("nan")],
                                       [float("nan"), float("nan")]]],
                                     requires_grad=True)
                    valid = torch.tensor([[True, False], [False, False]])
                else:
                    x = torch.tensor([[[1., 2.]]], requires_grad=True)
                    valid = None
                # Separate autocast scopes: a no-grad reference must not
                # populate the training forward's cached affine casts.
                with torch.no_grad(), torch.autocast(
                        "cpu", dtype=torch.bfloat16, enabled=bf16):
                    with patch("rgformer.components.learned_silu", F.silu):
                        native = ffn(x, valid=valid)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    if bf16:
                        y = checkpoint(lambda a: ffn(a, valid=valid), x,
                                       use_reentrant=False)
                    else:
                        y = ffn(x)
                torch.testing.assert_close(y, native, rtol=0, atol=0)
                g = torch.zeros_like(y)
                g[0, 0] = g.new_tensor([1e30, -1e30])
                # The actual product/affine backward first rounds g*value
                # in the feature dtype. The SiLU VJP must respect it.
                dtype = y.dtype
                upstream = g[0, 0] * ffn.value.bias.detach().to(dtype)
                expected = self._silu_reference(ffn.gate.bias.to(dtype), upstream).to(dtype)
                y.backward(g)
                torch.testing.assert_close(ffn.gate.bias.grad, expected.float(),
                                           rtol=.008 if bf16 else 2e-6, atol=0)
                self.assertTrue((ffn.gate.bias.grad != 0).all())
                want_weight = (expected[:, None] *
                               x.detach()[0, 0].to(dtype)[None, :]).float()
                torch.testing.assert_close(ffn.gate.weight.grad, want_weight,
                                           rtol=.008 if bf16 else 2e-6, atol=0)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertEqual(x.grad.count_nonzero().item(), 0)
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in ffn.parameters()))

    def test_configurable_mlp_silu_tail(self):
        mlp = MLP(2, [2], 2, act="silu", dropout=0.0)
        with torch.no_grad():
            mlp.first.weight.zero_()
            mlp.first.bias.copy_(torch.tensor([-90., -120.]))
            mlp.last.weight.copy_(torch.eye(2))
            mlp.last.bias.zero_()
        x = torch.tensor([[1., 2.]], requires_grad=True)
        y = mlp(x)
        native = mlp.last(F.silu(mlp.first(x)))
        torch.testing.assert_close(y, native, rtol=0, atol=0)
        g = torch.tensor([[1e30, -1e30]])
        y.backward(g)
        expected = self._silu_reference(mlp.first.bias, g[0]).float()
        torch.testing.assert_close(mlp.first.bias.grad, expected,
                                   rtol=2e-6, atol=0)
        torch.testing.assert_close(mlp.first.weight.grad,
                                   expected[:, None] * x.detach(),
                                   rtol=2e-6, atol=0)
        self.assertTrue((mlp.first.bias.grad != 0).all())

    def test_learned_sigmoid_range_dtype_and_higher_derivatives(self):
        # Independent FP64 formula, using the actual stored inputs/upstream.
        # Native BF16 saturates even at x=8; FP32 at x=17 on this backend.
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                max_g = torch.finfo(dtype).max
                x = torch.tensor([0., .25, -2., 8., -8., 17., 20., -90.,
                                  110., -150., 180., -200., 1e30, -1e30],
                                 dtype=dtype, requires_grad=True)
                g = torch.tensor([1., -3., 2., 1., -1., 1., -1., 1.,
                                  1e30, -1e30, max_g, max_g, 1., -1.],
                                 dtype=dtype)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    y = learned_gate_sigmoid(x)
                    native = torch.sigmoid(x.detach())
                    torch.testing.assert_close(y, native, rtol=0, atol=0)
                    with torch.no_grad():
                        torch.testing.assert_close(learned_gate_sigmoid(x), native,
                                                   rtol=0, atol=0)
                self.assertEqual(y.dtype, dtype)
                y.backward(g)
                e = torch.exp(-x.detach().double().abs())
                expected = (g.double() * e / (1 + e)**2).to(dtype)
                tiny = (2.0**-149 if dtype == torch.float32 else 2.0**-133)
                torch.testing.assert_close(x.grad, expected, rtol=8e-6 if dtype ==
                                           torch.float32 else .008, atol=2*tiny)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertNotEqual(x.grad[3].item(), 0.)
                self.assertNotEqual(x.grad[6].item(), 0.)
                self.assertNotEqual(x.grad[8].item(), 0.)
        x = torch.tensor([-1., 0., 1.], requires_grad=True)
        ref = x.detach().double().requires_grad_()
        y, z = learned_gate_sigmoid(x), ref.sigmoid()
        for _ in range(3):
            y, = torch.autograd.grad(y.sum(), x, create_graph=True)
            z, = torch.autograd.grad(z.sum(), ref, create_graph=True)
            torch.testing.assert_close(y, z.float(), rtol=2e-6, atol=2e-7)
        x = torch.tensor([float("nan"), float("inf"), -float("inf"), 2.],
                         requires_grad=True)
        y = learned_gate_sigmoid(x)
        y.backward(torch.tensor([1., 1., float("inf"), 1.]))
        self.assertTrue(torch.isnan(y[0]))
        self.assertTrue(torch.isnan(x.grad[0]))
        self.assertEqual(x.grad[1].item(), 0.)
        self.assertTrue(torch.isnan(x.grad[2]))
        self.assertTrue(torch.isfinite(x.grad[3]))

    def test_saturated_group_gate_bf16_checkpoint_and_mask(self):
        from torch.utils.checkpoint import checkpoint
        cfg = dict(enabled=True, groups=2, hidden_dims=[], hidden_ratio=.5, bias_init=0.)
        module = GroupResidualGate(2, cfg)
        with torch.no_grad():
            module.mlp.last.weight.zero_()
            module.mlp.last.bias.copy_(torch.tensor([8., -8.]))
        mask = torch.tensor([[True, False, True], [False, False, False]])
        n = torch.zeros(2,3,2, dtype=torch.bfloat16)
        u = torch.tensor([[[2.,3.],[100.,100.],[4.,-1.]],
                          [[50.,60.],[70.,80.],[90.,100.]]],
                         dtype=torch.bfloat16, requires_grad=True)
        ref = deepcopy(module)
        other = u.detach().clone().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            a = module(n,u,valid=mask)
            b = checkpoint(lambda update: ref(n,update,valid=mask),other,
                           use_reentrant=False)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        logits = module.mlp.last.bias.detach().to(torch.bfloat16)
        expected_forward = u.detach().masked_fill(~mask[...,None],0) * logits.sigmoid()
        torch.testing.assert_close(a,expected_forward,rtol=0,atol=0)
        a.float().sum().backward()
        b.float().sum().backward()
        e = torch.exp(-logits.double().abs())
        # The per-token gradient returns through the original BF16 affine.
        expected = (u.detach().double()[mask] * e / (1+e)**2).to(torch.bfloat16)
        expected = expected.float().sum(dim=0).to(torch.bfloat16).float()
        torch.testing.assert_close(module.mlp.last.bias.grad, expected,
                                   rtol=.008, atol=0)
        self.assertGreater(module.mlp.last.bias.grad[0].item(),0.)
        torch.testing.assert_close(u.grad,other.grad,rtol=0,atol=0)
        self.assertTrue((u.grad[~mask]==0).all())
        for p,q in zip(module.parameters(),ref.parameters()):
            torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)

    def test_saturated_mlp_ca_gate(self):
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        cfg.update(enabled=True, type="mlp", hidden_dims=[])
        module = ChannelAttention(2,cfg)
        with torch.no_grad():
            module.mlp.last.weight.zero_()
            module.mlp.last.bias.copy_(torch.tensor([20.,-20.]))
        mask = torch.tensor([[True,False,True]])
        x = torch.tensor([[[2.,3.],[99.,99.],[4.,-1.]]],requires_grad=True)
        y = module(x,mask)
        bias = module.mlp.last.bias.detach().double().requires_grad_()
        expected = 2*x.detach().double().masked_fill(~mask[...,None],0)*bias.sigmoid()
        expected.sum().backward()
        torch.testing.assert_close(y,expected.float(),rtol=2e-6,atol=0)
        y.sum().backward()
        torch.testing.assert_close(module.mlp.last.bias.grad,bias.grad.float(),
                                   rtol=3e-6,atol=0)
        self.assertGreater(module.mlp.last.bias.grad[0].item(),0.)
        self.assertTrue((x.grad[~mask]==0).all())

    @staticmethod
    def _tanh_reference(x, g):
        # Evaluate the exact derivative at the actual stored input and
        # upstream, independently of the production factorization.
        e = torch.exp(-2.0 * x.detach().double().abs())
        return g.detach().double() * (4.0 * e / (1.0 + e).square())

    def test_learned_tanh_range_native_dtype_and_fallback(self):
        # In BF16, x=4 already rounds to tanh(x)=1; in FP32, x=10
        # does the same. Test both signs and the upstream-weighted tail.
        values = [-100., -95., -90., -81., -80., -50., -20., -10.,
                  -4., -1., 0., 1., 4., 10., 20., 50., 80., 81., 90., 95., 100.]
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.tensor(values, dtype=dtype).reshape(3, 7).T
                x.requires_grad_()
                magnitudes = torch.tensor(
                    [1e38 if abs(v) >= 80 else 1e30 if abs(v) >= 50 else 1.
                     for v in values], dtype=dtype).reshape(3, 7).T
                for g in (magnitudes, -magnitudes, torch.zeros_like(magnitudes)):
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        y = learned_tanh(x)
                    self.assertEqual(y.dtype, dtype)
                    torch.testing.assert_close(y, x.detach().tanh(), rtol=0, atol=0)
                    actual, = torch.autograd.grad(y, x, g)
                    want = self._tanh_reference(x, g).to(dtype)
                    self.assertEqual(actual.dtype, dtype)
                    self.assertTrue(torch.isfinite(actual).all())
                    unit = float(torch.nextafter(torch.tensor(0., dtype=dtype),
                                                 torch.tensor(1., dtype=dtype)))
                    torch.testing.assert_close(actual, want,
                                               rtol=3e-6 if dtype == torch.float32 else .008,
                                               atol=unit)
                    self.assertTrue((actual[want != 0] != 0).all())
                with torch.no_grad():
                    torch.testing.assert_close(learned_tanh(x), x.tanh(), rtol=0, atol=0)
                # Frozen/no-grad input follows the native path too.
                torch.testing.assert_close(learned_tanh(x.detach()), x.detach().tanh(),
                                           rtol=0, atol=0)

                old = x.detach().clone().requires_grad_()
                old_grad, = torch.autograd.grad(old.tanh(), old, torch.ones_like(old))
                new_grad, = torch.autograd.grad(learned_tanh(x), x, torch.ones_like(x))
                saturated = x.detach().abs() == (4 if dtype == torch.bfloat16 else 10)
                self.assertTrue((old_grad[saturated] == 0).all())
                self.assertTrue((new_grad[saturated] > 0).all())

        # Do not silently route other dtypes through the FP32 feature VJP.
        for dtype in (torch.float64, torch.float16):
            x = torch.tensor([-4., -.5, 0., .5, 4.], dtype=dtype, requires_grad=True)
            native = x.tanh()
            actual = learned_tanh(x)
            torch.testing.assert_close(actual, native, rtol=0, atol=0)
            grad, = torch.autograd.grad(actual.sum(), x)
            ref, = torch.autograd.grad(native.sum(), x)
            torch.testing.assert_close(grad, ref, rtol=0, atol=0)

    def test_learned_tanh_higher_derivatives_and_nonfinite(self):
        x = torch.tensor([-10., -2., -.5, 0., .5, 2., 10.], requires_grad=True)
        first, = torch.autograd.grad(learned_tanh(x).sum(), x, create_graph=True)
        second, = torch.autograd.grad(first.sum(), x, create_graph=True)
        third, = torch.autograd.grad(second.sum(), x)
        slope = self._tanh_reference(x, torch.ones_like(x))
        y = x.detach().double().tanh()
        torch.testing.assert_close(first, slope.float(), rtol=4e-6, atol=1e-13)
        torch.testing.assert_close(second, (-2*y*slope).float(), rtol=5e-6, atol=1e-13)
        torch.testing.assert_close(third, (4*y*y*slope-2*slope*slope).float(),
                                   rtol=8e-6, atol=1e-12)
        for dtype in (torch.float32, torch.bfloat16):
            bad = torch.tensor([float("nan"), float("inf"), -float("inf"),
                                4., -4., 0.], dtype=dtype, requires_grad=True)
            y = learned_tanh(bad)
            self.assertTrue(torch.isnan(y[0]))
            torch.testing.assert_close(y[1:3], bad.new_tensor([1., -1.]))
            g = bad.new_tensor([0., float("inf"), 1., float("inf"), -1., 1.])
            grad, = torch.autograd.grad(y, bad, g)
            self.assertTrue(torch.isnan(grad[:2]).all())
            self.assertEqual(grad[2].item(), 0.)
            self.assertTrue(torch.isinf(grad[3]))
            self.assertLess(grad[4].item(), 0.)
            self.assertEqual(grad[5].item(), 1.)

    def test_configurable_mlp_tanh_checkpoint_padding(self):
        from torch.utils.checkpoint import checkpoint

        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                mlp = MLP(2, [2], 2, act="tanh", dropout=0.0)
                with torch.no_grad():
                    mlp.first.weight.copy_(torch.eye(2))
                    mlp.first.bias.copy_(torch.tensor([3., -12.]))
                    mlp.last.weight.copy_(torch.eye(2))
                    mlp.last.bias.zero_()
                # A non-prefix valid token and an all-empty batch row.
                x = torch.tensor([[[float("nan"), float("inf")], [1., 2.]],
                                  [[float("nan"), float("inf")],
                                   [float("inf"), float("nan")]]],
                                 requires_grad=True)
                valid = torch.tensor([[False, True], [False, False]])
                with torch.no_grad(), torch.autocast(
                        "cpu", dtype=torch.bfloat16, enabled=bf16):
                    native = mlp(x, valid=valid)
                    stored = mlp.first(x.detach()[0, 1:])[0]
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    y = checkpoint(lambda a: mlp(a, valid=valid), x,
                                   use_reentrant=False)
                torch.testing.assert_close(y, native, rtol=0, atol=0)
                # Use a nonzero upstream in every padded row: the actual
                # masking path must eliminate its parameter/input contribution.
                g = torch.ones_like(y)
                g[0, 1] = g.new_tensor([1., -1.5])
                expected = self._tanh_reference(stored, g[0, 1]).to(y.dtype)
                y.backward(g)
                tol = .008 if bf16 else 3e-6
                torch.testing.assert_close(mlp.first.bias.grad, expected.float(),
                                           rtol=tol, atol=0)
                want_weight = (expected[:, None] * x.detach()[0, 1].to(y.dtype)).float()
                torch.testing.assert_close(mlp.first.weight.grad, want_weight,
                                           rtol=tol, atol=0)
                torch.testing.assert_close(x.grad[0, 1], expected.float(), rtol=tol, atol=0)
                self.assertTrue((expected != 0).all())
                self.assertEqual(x.grad[~valid].count_nonzero().item(), 0)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in mlp.parameters()))

    def test_geometric_tanh_saturation_vjp(self):
        # Native FP32 tanh rounds to +/-1 at ordinary finite logits (10).
        # The input-based derivative remains nonzero, even far into the
        # tail if the finite incoming gradient compensates its magnitude.
        values = [-100., -95., -90., -81., -80., -50., -20., -10.,
                  -3., -1., -0.001, 0., 0.001, 1., 3., 10., 20.,
                  50., 80., 81., 90., 95., 100.]
        x = torch.tensor(values, requires_grad=True)
        magnitudes = torch.tensor([1e38 if abs(v) >= 80 else
                                   1e30 if abs(v) >= 50 else 1.
                                   for v in values])
        # Both signs of the incoming gradient, including an exact zero.
        for g in (magnitudes, -magnitudes, torch.zeros_like(magnitudes)):
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                y = fp32_geometry_tanh(x)
            self.assertEqual(y.dtype, torch.float32)
            torch.testing.assert_close(y, x.detach().tanh(), rtol=0, atol=0)
            actual, = torch.autograd.grad(y, x, g)
            r = torch.exp(-2. * x.detach().double().abs())
            expected = (g.double() * 4. * r / (1. + r)**2).float()
            self.assertTrue(torch.isfinite(actual).all())
            # Include subnormal results, with one least-positive FP32
            # unit for final rounding only (not an absolute 1e-8 tolerance).
            smallest = float(torch.nextafter(torch.tensor(0.), torch.tensor(1.)))
            torch.testing.assert_close(actual, expected, rtol=3e-6, atol=smallest)
            self.assertTrue((actual[expected != 0] != 0).all())
        with torch.no_grad():
            torch.testing.assert_close(fp32_geometry_tanh(x), x.tanh(), rtol=0, atol=0)
        # At maximum finite g, neither the ordinary nor tail factorization
        # may introduce a large intermediate such as 4*g.
        extreme = torch.full_like(x, torch.finfo(torch.float32).max)
        grad, = torch.autograd.grad(fp32_geometry_tanh(x), x, extreme)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertEqual(grad[11].item(), extreme[11].item())

    def test_geometric_tanh_ordinary_higher_order_and_nonfinite(self):
        x = torch.tensor([-10., -2., -.5, 0., .5, 2., 10.], requires_grad=True)
        first, = torch.autograd.grad(fp32_geometry_tanh(x).sum(), x, create_graph=True)
        second, = torch.autograd.grad(first.sum(), x, create_graph=True)
        third, = torch.autograd.grad(second.sum(), x)
        # Independent FP64 derivative formulas using a stable sech^2,
        # not a rounded native tanh backward at the saturated inputs.
        xd = x.detach().double()
        r = torch.exp(-2 * xd.abs())
        slope = 4 * r / (1 + r)**2
        y = xd.tanh()
        torch.testing.assert_close(first, slope.float(), rtol=4e-6, atol=1e-13)
        torch.testing.assert_close(second, (-2*y*slope).float(), rtol=5e-6, atol=1e-13)
        torch.testing.assert_close(third, (4*y*y*slope-2*slope*slope).float(),
                                   rtol=8e-6, atol=1e-12)
        mixed = torch.tensor([float("nan"), float("inf"), -float("inf"),
                              10., -10., 0.], requires_grad=True)
        y = fp32_geometry_tanh(mixed)
        self.assertTrue(torch.isnan(y[0]))
        torch.testing.assert_close(y[1:3], torch.tensor([1., -1.]))
        grad, = torch.autograd.grad(y, mixed, torch.tensor([1., 1., 1., 1., -1., 1.]))
        self.assertTrue(torch.isnan(grad[0]))
        torch.testing.assert_close(grad[1:3], torch.zeros(2))
        self.assertGreater(grad[3].item(), 0.)
        self.assertLess(grad[4].item(), 0.)
        self.assertEqual(grad[5].item(), 1.)
        g, = torch.autograd.grad(fp32_geometry_tanh(mixed), mixed,
                                 torch.tensor([0., float("inf"), 0., float("inf"), 1., 1.]))
        self.assertTrue(torch.isnan(g[0]))
        self.assertTrue(torch.isnan(g[1]))
        self.assertFalse(torch.isfinite(g[3]))
        self.assertTrue(torch.isfinite(g[4:]).all())

    def test_fp32_softmax_centered_dot_preserves_signed_tails(self):
        # The anchor lane has a genuine gradient even when its upstream
        # equals the selected origin. Exercise both a zero origin and a
        # nonzero origin whose FP32 subtraction itself loses a low word.
        from torch.utils.checkpoint import checkpoint
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            d = torch.device(device)
            for bf16 in (False, True):
                if bf16 and device == "cuda" and not torch.cuda.is_bf16_supported():
                    continue
                dtype = torch.bfloat16 if bf16 else torch.float32
                for dim in (-1, 0):
                    for sign in (1., -1.):
                        for checked in (False, True):
                            with self.subTest(device=device, bf16=bf16, dim=dim,
                                              sign=sign, checkpoint=checked):
                                x = torch.tensor([[0., 0., 0., 0.],
                                                  [0., 0., 0., 0.],
                                                  [2., 0., 0., 0.],
                                                  [0., 0., 0., 0.]],
                                                 dtype=dtype, device=d)
                                g = sign * torch.tensor(
                                    [[0., 1., 2.**-25, -1.],
                                     [1., 2., 2.**-25, 1.],
                                     [1., 2., 2.**-25, 1.],
                                     [2., 2., 2., 2.]], device=d)
                                if dim == 0:
                                    x, g = x.T, g.T
                                x.requires_grad_()
                                with torch.autocast(device, dtype=torch.bfloat16,
                                                    enabled=bf16):
                                    fn = lambda t: fp32_softmax(t, dim=dim)
                                    y = (checkpoint(fn, x, use_reentrant=False)
                                         if checked else fn(x))
                                torch.testing.assert_close(
                                    y, x.detach().float().softmax(dim), atol=0., rtol=0.)
                                # Independent double pairwise Jacobian. Compare
                                # the exact binary uniform rows and the peaked
                                # row with its normal FP32 probability rounding.
                                expected = self._softmax_pairwise_reference(
                                    x, g, dim).to(dtype)
                                actual, = torch.autograd.grad(y, x, g)
                                torch.testing.assert_close(
                                    actual, expected, atol=0.,
                                    rtol=.009 if bf16 else 3e-6)
                                rows = actual if dim == -1 else actual.T
                                self.assertTrue((rows[:3, 0] != 0).all())
                                self.assertEqual(rows[3].count_nonzero().item(), 0)

            # Stored probability product cancellation, not just an addition
            # tail. The peak is at lane 0 and the mixed row selects zero
            # origin. Lane 0 is an independent probe of the recovered dot.
            gen = torch.Generator().manual_seed(8701)
            logits = torch.rand(4096, 4, generator=gen) * .5 - .3
            logits[:, 0] = .25
            logits = logits.to(d).requires_grad_()
            p = fp32_softmax(logits)
            g = torch.zeros_like(p)
            g[:, 1] = (torch.rand(4096, generator=gen) + .5).to(d)
            g[:, 2] = -(p[:, 1].detach() * g[:, 1] / p[:, 2].detach())
            # Explicit stored-operand reference; native probabilities are
            # unchanged, rather than recomputed/renormalized in production.
            dot64 = (p.detach().double() * g.double()).sum(-1)
            expected = (-p[:, 0].detach().double() * dot64).float()
            with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS", 512):
                dx, = torch.autograd.grad(p, logits, g)
            self.assertGreater(expected.count_nonzero().item(), 4000)
            torch.testing.assert_close(dx[:, 0], expected, atol=0., rtol=2e-7)
            self.assertEqual(dx[:, 0].count_nonzero().item(),
                             expected.count_nonzero().item())

            # Non-last axes and a 1-D row, including differentiable VJP
            # on a repaired nonzero-origin row (no differentiation of
            # frexp, candidate selection or the compensation arithmetic).
            x = torch.zeros(4, device=d, requires_grad=True)
            g = torch.tensor([1., 2., 2.**-25, 1.], device=d, requires_grad=True)
            dx, = torch.autograd.grad(fp32_softmax(x, dim=0), x, g,
                                      create_graph=True)
            self.assertEqual(dx[0].item(), -2.**-29)
            mixed, = torch.autograd.grad(dx[0], g, retain_graph=True)
            torch.testing.assert_close(mixed, torch.tensor(
                [.1875, -.0625, -.0625, -.0625], device=d), atol=0., rtol=0.)
            xr = x.detach().double().requires_grad_()
            ref, = torch.autograd.grad(xr.softmax(0), xr, g.detach().double(),
                                       create_graph=True)
            h, = torch.autograd.grad(dx[0], x)
            hr, = torch.autograd.grad(ref[0], xr)
            torch.testing.assert_close(h, hr.float(), atol=2e-8, rtol=2e-6)

            # Padding lanes are not real contributions, including a
            # NaN input/upstream; a genuinely all-masked row stays empty.
            x = torch.tensor([[0., 0., 0., 0., float("nan")],
                              [float("nan")]*5], device=d, requires_grad=True)
            valid = torch.tensor([[True]*4+[False], [False]*5], device=d)
            g = torch.tensor([[0., 1., 2.**-25, -1., float("nan")],
                              [float("inf")]*5], device=d)
            dx, = torch.autograd.grad(masked_softmax(x, valid), x, g)
            self.assertEqual(dx[0, 0].item(), -2.**-29)
            self.assertEqual(dx[~valid].count_nonzero().item(), 0)
            self.assertTrue(torch.isfinite(dx).all())

            # A selected centered dot outside the old two-word exponent
            # span now preserves the actual stored-product residual.
            import rgformer.components as components
            p = torch.full((1, 4), .25, device=d)
            g = torch.tensor([[0., 1., 2.**-110, -1.]], device=d)
            ordinary = (p * g).sum(-1, keepdim=True)
            restored = components._repair_softmax_dot_cancellation(
                p, g, torch.zeros_like(ordinary), ordinary,
                torch.ones_like(ordinary, dtype=torch.bool), -1)
            torch.testing.assert_close(restored, torch.full_like(ordinary,2.**-112),
                                       atol=0.,rtol=0.)

    def test_fp32_softmax_final_residual_retains_near_mean_gradient(self):
        # EC-87 repairs a near-zero dot; here the dot itself is ordinary
        # and nonzero. Its final rounding must not erase a lane's VJP.
        from torch.utils.checkpoint import checkpoint
        import rgformer.components as components
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            d = torch.device(device)
            for bf16 in (False, True):
                if bf16 and device == "cuda" and not torch.cuda.is_bf16_supported():
                    continue
                dtype = torch.bfloat16 if bf16 else torch.float32
                for dim in (-1, 0):
                    for sign in (1., -1.):
                        for checked in (False, True):
                            with self.subTest(device=device, bf16=bf16, dim=dim,
                                              sign=sign, checkpoint=checked):
                                x = torch.zeros(4, 8, device=d, dtype=dtype)
                                g = sign * torch.tensor(
                                    [[0., 1., 2., 1., 2., 2., 2.**-23, 0.],
                                     [1., 2., 3., 2., 3., 3., 2.**-23, 2.],
                                     [0., 1., 2., 1., 2., 2., 0., 0.],
                                     [2.]*8], device=d)
                                if dim == 0:
                                    x, g = x.T, g.T
                                x.requires_grad_()
                                with torch.autocast(device, dtype=torch.bfloat16,
                                                    enabled=bf16):
                                    fn = lambda t: fp32_softmax(t, dim=dim)
                                    prob = (checkpoint(fn, x, use_reentrant=False)
                                            if checked else fn(x))
                                expected = self._softmax_pairwise_reference(
                                    x, g, dim).to(dtype)
                                actual, = torch.autograd.grad(prob, x, g)
                                torch.testing.assert_close(prob, x.detach().float().softmax(dim),
                                                           rtol=0., atol=0.)
                                torch.testing.assert_close(actual, expected, atol=0.,
                                                           rtol=.009 if bf16 else 3e-6)
                                rows = actual if dim == -1 else actual.T
                                self.assertEqual(rows[0, 1].item(), -sign * 2.**-29)
                                self.assertEqual(rows[1, 1].item(), -sign * 2.**-29)
                                self.assertEqual(rows[2, 1].item(), 0.)
                                self.assertEqual(rows[3].count_nonzero().item(), 0)

            # Nonuniform native probabilities: choose a lane near the
            # weighted mean using actual stored operands, including their
            # product roundoff. The representative (lane 0) is zero.
            rng = torch.Generator().manual_seed(8801)
            logits = torch.rand(4096, 4, generator=rng) * .5 - .3
            logits[:, 0] = .25
            logits = logits.to(d).requires_grad_()
            prob = fp32_softmax(logits)
            g = torch.zeros_like(prob)
            g[:, 2:] = (torch.rand(4096, 2, generator=rng) + .5).to(d)
            p64 = prob.detach().double()
            g[:, 1] = ((p64[:, 2:] * g[:, 2:].double()).sum(-1) /
                       (1. - p64[:, 1])).float()
            reference = (p64[:, 1] *
                         (g[:, 1].double() - (p64 * g.double()).sum(-1))).float()
            with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS", 257):
                actual, = torch.autograd.grad(prob, logits, g)
            self.assertGreater(reference.count_nonzero().item(), 4000)
            self.assertEqual(actual[:, 1].count_nonzero().item(),
                             reference.count_nonzero().item())
            torch.testing.assert_close(actual[:, 1], reference, atol=2e-15, rtol=3e-6)

            # Differentiable backward on a genuinely repaired lane.
            # Exact binary probabilities isolate the analytic Jacobian.
            x = torch.zeros(4, device=d, requires_grad=True)
            g = torch.tensor([0., 1., 2., 1.+2.**-23], device=d,
                             requires_grad=True)
            dx, = torch.autograd.grad(fp32_softmax(x, dim=0), x, g,
                                      create_graph=True)
            self.assertEqual(dx[1].item(), -2.**-27)
            mixed, = torch.autograd.grad(dx[1], g, retain_graph=True)
            torch.testing.assert_close(mixed, torch.tensor(
                [-.0625, .1875, -.0625, -.0625], device=d), atol=0., rtol=0.)
            xr = x.detach().double().requires_grad_()
            ref, = torch.autograd.grad(xr.softmax(0), xr, g.detach().double(),
                                       create_graph=True)
            h, = torch.autograd.grad(dx[1], x)
            hr, = torch.autograd.grad(ref[1], xr)
            torch.testing.assert_close(h, hr.float(), atol=2e-8, rtol=2e-6)

            # Invalid/empty lanes, real nonfinite data and wide spans.
            x = torch.tensor([[0., 0., 0., 0., float("nan")],
                              [float("nan")]*5], device=d, requires_grad=True)
            valid = torch.tensor([[True]*4+[False], [False]*5], device=d)
            g = torch.tensor([[0., 1., 2., 1.+2.**-23, float("nan")],
                              [float("inf")]*5], device=d)
            dx, = torch.autograd.grad(masked_softmax(x, valid), x, g)
            self.assertEqual(dx[0, 1].item(), -2.**-27)
            self.assertEqual(dx[~valid].count_nonzero().item(), 0)
            self.assertTrue(torch.isfinite(dx).all())
            x = torch.zeros(4, device=d, requires_grad=True)
            dx, = torch.autograd.grad(fp32_softmax(x), x, torch.tensor(
                [0., 1., 2., float("inf")], device=d))
            self.assertFalse(torch.isfinite(dx).all())

            p = torch.full((1, 8), .125, device=d)
            g = torch.tensor([[0., 1., 2., 1., 2., 2., 2.**-110, 0.]], device=d)
            ordinary = g - (p*g).sum(-1, keepdim=True)
            lanes = torch.zeros_like(g, dtype=torch.bool)
            lanes[:, 1] = True
            restored = components._repair_softmax_residual(
                p, g, torch.zeros_like(g[:, :1]), ordinary, lanes, -1)
            expected = ordinary.clone()
            expected[:, 1] = -2.**-113
            torch.testing.assert_close(restored, expected, atol=0., rtol=0.)

    def test_softmax_final_residual_exact_wide_span_streamed(self):
        """Keep the shared dot unrounded until each selected residual."""
        from torch.utils.checkpoint import checkpoint
        from rgformer.components import _repair_softmax_residual

        a = 2.**80
        base = torch.tensor([0.,a,2*a,a,2*a,2*a,0.,0.,
                             2*a,2*a,2*a,2*a,0.,0.,0.,0.])
        # Sum of the dominant terms is exactly 16*a. Two lanes equal
        # that mean before the small addends are introduced. Include
        # both midpoint directions, a sticky bit outside the former
        # common exponent, a min-subnormal residual, and exact zero.
        tails = [(1.,2.**-24,0.), (1.,2.**-24,2.**-100),
                 (2.**-40,0.,0.), (2.**-145,0.,0.), (0.,0.,0.)]
        bank = []
        for sign in (1.,-1.):
            for tail in tails:
                row = base.clone()
                row[12:15] = torch.tensor(tail)
                bank.append(sign*row)
        g = torch.stack(bank)
        p = torch.full_like(g,1./16)
        # Alternate zero/nonzero anchors; the exact probability sum
        # is one, so this must not alter any recovered residual.
        anchor = torch.zeros_like(g[:,:1])
        anchor[1::2] = g[1::2,1:2]
        bad = g[:1].clone()
        bad[0,-1] = float("inf")
        g = torch.cat((g,bad))
        p = torch.full_like(g,1./16)
        anchor = torch.cat((anchor,anchor[:1]))
        ordinary = (g-anchor)-(p*(g-anchor)).sum(-1,keepdim=True)
        candidates = torch.zeros_like(g,dtype=torch.bool)
        candidates[:,[1,3]] = True
        expected = ordinary.view(torch.int32).clone()
        for row in range(len(bank)):
            f = [Fraction.from_float(float(v)) for v in g[row]]
            ar = Fraction.from_float(float(anchor[row,0]))
            dot = sum((v-ar)/16 for v in f)
            for lane in (1,3):
                expected[row,lane] = _product_reference_bits(f[lane]-ar-dot)
        self.assertNotEqual(expected[0,1].item(),expected[1,1].item())
        self.assertEqual(expected[3,1].item(),-(1<<31)+1)

        # Nonfinal-axis/noncontiguous layouts, bounded row and term
        # chunks (including budget < width), and real nonfinite fallback.
        for budget in (3,19,65536):
            with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS",budget):
                for dim in (-1,0):
                    args = (p,g,anchor,ordinary,candidates)
                    if dim == 0:
                        args = tuple(t.T for t in args)
                    result = _repair_softmax_residual(*args,dim)
                    actual = result if dim == -1 else result.T
                    self.assertTrue(torch.equal(actual.view(torch.int32),expected))

        # Real native probabilities, FP32/CPU BF16 and checkpoint.
        # EC-188 additionally rounds the complete selected VJP once.
        for dtype in (torch.float32,torch.bfloat16):
            for replay in (False,True):
                for sign in (1.,-1.):
                    x = torch.zeros(16,dtype=dtype,requires_grad=True)
                    row = sign*bank[1]
                    row.requires_grad_()
                    with torch.autocast("cpu",dtype=torch.bfloat16,
                                        enabled=dtype==torch.bfloat16):
                        prob = (checkpoint(fp32_softmax,x,use_reentrant=False)
                                if replay else fp32_softmax(x))
                    self.assertTrue(torch.equal(prob,torch.full_like(prob,1./16)))
                    dx, = torch.autograd.grad(prob,x,row,create_graph=True)
                    f = [Fraction.from_float(float(v)) for v in row.detach()]
                    dot = sum(f)/16
                    bits = _product_reference_bits((f[1]-dot)/16, -447)
                    expected_dx = torch.tensor(bits,dtype=torch.int32).view(torch.float32).to(dtype)
                    self.assertEqual(dx[1].item(),expected_dx.item())
                    self.assertNotEqual(dx[1].item(),0.)
                    mixed, = torch.autograd.grad(dx[1],row)
                    expected_mixed = torch.full_like(row,-1./256)
                    expected_mixed[1] += 1./16
                    torch.testing.assert_close(mixed,expected_mixed,rtol=0.,atol=0.)

        # The local numerical selection is identity on the live
        # residual's differential, also under forward-mode AD.
        row = bank[2].clone()
        weights = torch.full_like(row,1./16)
        tangent = torch.zeros_like(row)
        tangent[1] = 1.
        lanes = torch.zeros_like(row,dtype=torch.bool)
        lanes[1] = True
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(row,tangent)
            ar = dual[:1]
            native = (dual-ar)-(weights*(dual-ar)).sum()
            result = _repair_softmax_residual(weights,dual,ar,native,lanes,-1)
            primal,jvp = torch.autograd.forward_ad.unpack_dual(result)
        self.assertEqual(primal[1].item(),-2.**-44)
        torch.testing.assert_close(jvp,tangent-tangent.mean(),rtol=0.,atol=0.)

    def test_softmax_final_product_single_rounding(self):
        """Selected VJP has one rounding after its actual stored probability."""
        from torch.utils.checkpoint import checkpoint
        from rgformer.components import (_repair_softmax_residual,
                                         _SelectedGradientValues)

        m = 2.**-149
        a = 2.**-125
        # Uniform stored probabilities: residual -2.5*m rounds to -2*m;
        # a second multiplication by .25 then rounds to -0. The exact
        # product is -0.625*m and must instead retain -m.
        logits = torch.tensor([[0.,0.,0.,0.],
                               [.25,-.11988723278045654,
                                -.07888907194137573,.14713585376739502]])
        upstream = torch.tensor([[0.,a,a+2*m,2*a+8*m],
                                 [0.,.6457300782203674,1.092221736907959,
                                  1.005253553390503]])
        for sign in (1.,-1.):
            for dim in (-1,0):
                for replay in (False,True):
                    x = logits.clone()
                    g = sign*upstream.clone()
                    if dim == 0:
                        x,g = x.T,g.T
                    x.requires_grad_()
                    g.requires_grad_()
                    fn = lambda t: fp32_softmax(t,dim=dim)
                    with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS",3):
                        p = (checkpoint(fn,x,use_reentrant=False)
                             if replay else fn(x))
                        dx, = torch.autograd.grad(p,x,g,create_graph=True)
                    self.assertTrue(torch.equal(p,x.detach().softmax(dim)))
                    pr = p.detach() if dim == -1 else p.detach().T
                    gr = g.detach() if dim == -1 else g.detach().T
                    dr = dx if dim == -1 else dx.T
                    for row in range(2):
                        f = [Fraction.from_float(float(v)) for v in gr[row]]
                        q = [Fraction.from_float(float(v)) for v in pr[row]]
                        expected = _product_reference_bits(
                            q[1]*(f[1]-sum(v*w for v,w in zip(f,q))),-447)
                        self.assertEqual(dr[row,1].view(torch.int32).item(),expected)
                    self.assertEqual(dr[0,1].item(),-sign*m)
                    mixed, = torch.autograd.grad(dr[0,1],g,retain_graph=True)
                    mr = mixed if dim == -1 else mixed.T
                    torch.testing.assert_close(mr[0],torch.tensor(
                        [-.0625,.1875,-.0625,-.0625]),rtol=0.,atol=0.)
                    # The value-only correction retains the live residual
                    # graph for differentiating with respect to logits.
                    h, = torch.autograd.grad(dr[1,1],x)
                    self.assertTrue(torch.isfinite(h).all())

        # Selected rows with extreme exponent spreads, subnormal stored
        # probabilities, midpoint signs, multiple lanes, nonzero anchors
        # and genuine nonfinite factors. Compare the actual triple-factor
        # sum with an independent Fraction oracle, not FP64 intermediates.
        p = torch.tensor([[.25,.25,.25,.25],
                          [.25,.25,.25,.25],
                          [.5,m,.25,.25],
                          [.5,.125,.125,.25],
                          [.25,.25,.25,.25],
                          [.25,.25,.25,.25]])
        g = torch.tensor([[0.,a,a+2*m,2*a+8*m],
                          [0.,-a,-a-2*m,-2*a-8*m],
                          [2.**100,2.**100,2.**100,2.**-100],
                          [2.**100,2.**100,2.**-100,-2.**100],
                          [0.,1.,2.,float("inf")],
                          [0.,a,a,2*a+8*m]])
        ar = torch.tensor([[0.],[0.],[2.**100],[2.**100],[0.],[0.]])
        selected = torch.zeros_like(g,dtype=torch.bool)
        selected[:,1:3] = True
        ordinary = (g-ar)-(p*(g-ar)).sum(-1,keepdim=True)
        for budget in (3,7,65536):
            for dim in (-1,0):
                args = (p,g,ar,ordinary,selected)
                if dim == 0:
                    args = tuple(t.T for t in args)
                with patch("rgformer.components._WEIGHTED_REPAIR_ITEMS",budget):
                    residual,ix,values = _repair_softmax_residual(
                        *args,dim,weighted=True)
                    native = args[0]*residual
                    result = _SelectedGradientValues.apply(
                        native.movedim(dim,-1),ix,values).movedim(-1,dim)
                rr = result if dim == -1 else result.T
                ref = (p*ordinary).view(torch.int32).clone()
                for row in (0,1,2,3,5):
                    q = [Fraction.from_float(float(v)) for v in p[row]]
                    f = [Fraction.from_float(float(v)) for v in g[row]]
                    origin = Fraction.from_float(float(ar[row,0]))
                    dot = sum(w*(v-origin) for v,w in zip(f,q))
                    for lane in (1,2):
                        ref[row,lane] = _product_reference_bits(
                            q[lane]*(f[lane]-origin-dot),-447)
                self.assertTrue(torch.equal(rr.view(torch.int32),ref))
                self.assertEqual(ix.numel(),10)
        # Row 5 is an exact signed half-minsub tie (even zero).
        self.assertEqual(ref[5,1].item(),-(1<<31))

        # Local forward-mode AD: both value-only steps must retain the
        # analytic tangent through the actual multiplication.
        q = p[0]
        row = g[0]
        tangent = torch.tensor([0.,1.,0.,0.])
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(row,tangent)
            origin = dual[:1]
            native = (dual-origin)-(q*(dual-origin)).sum()
            res,ix,values = _repair_softmax_residual(
                q,dual,origin,native,selected[0],-1,weighted=True)
            fixed = _SelectedGradientValues.apply(q*res,ix,values)
            primal,jvp = torch.autograd.forward_ad.unpack_dual(fixed)
        self.assertEqual(primal[1].item(),-m)
        torch.testing.assert_close(jvp,q*(tangent-tangent.mean()),rtol=0.,atol=0.)

    def test_cgc_softmax_final_product_retains_subnormal_geometry_gradient(self):
        """The repaired VJP reaches real grouped CGC parameters/references."""
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1,kernel_hidden_dims=[],
                        position_hidden_dims=[],weight_hidden_dims=[],
                        scale_gate_hidden_dims=[],activation="identity",dropout=0.)
        m = 2.**-149
        a = 2.**-125
        for sign in (1.,-1.):
            for chunk,replay in ((1,False),(3,True)):
                net = ContinuousGeometryConvolution(1,1,[1.],cfg,[]).eval()
                with torch.no_grad():
                    for param in net.parameters():
                        param.zero_()
                    net.source.weight.fill_(1.)
                    scale = net.scales[0]
                    scale.kernel.last.bias.fill_(20.)
                    # The learned bias cancels -d**2 exactly at key 1.
                    scale.weight.mlp.first.weight[0,2] = 1.
                    net.out.weight[0,1] = 1.
                row = sign*torch.tensor([0.,a,a+2*m,2*a+8*m])
                x = row.view(1,1,4,1).expand(1,2,4,1).clone().requires_grad_()
                u = torch.zeros(1,4,3)
                u[0,1,0] = 1.
                u.requires_grad_()
                def compute(f,r):
                    return net(f,ContinuousGeometry(r),message_chunk=chunk)
                out = (checkpoint(compute,x,u,use_reentrant=False)
                       if replay else compute(x,u))
                out[0,:,0,0].sum().backward()
                self.assertEqual(scale.weight.mlp.first.weight.grad[0,2].item(),
                                 -sign*2*m)
                self.assertEqual(u.grad[0,1,0].item(),sign*2*m)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(torch.isfinite(u.grad).all())
                self.assertTrue(all(v.grad is None or torch.isfinite(v.grad).all()
                                    for v in net.parameters()))

    def test_cgc_softmax_final_residual_reaches_geometry_bias_and_reference(self):
        """A near-mean key competes through the real CGC weight and geometry."""
        from torch.utils.checkpoint import checkpoint
        cfg = gc_config(bottleneck_dim=1,kernel_hidden_dims=[],
                        position_hidden_dims=[],weight_hidden_dims=[],
                        scale_gate_hidden_dims=[],activation="identity",dropout=0.)
        for bf16 in (False,True):
            for sign in (1.,-1.):
                for chunk,replay in ((1,False),(3,True)):
                    with self.subTest(bf16=bf16,sign=sign,chunk=chunk,replay=replay):
                        net = ContinuousGeometryConvolution(1,1,[1.],cfg,[]).eval()
                        with torch.no_grad():
                            for p in net.parameters():
                                p.zero_()
                            net.source.weight.fill_(1.)
                            scale = net.scales[0]
                            scale.kernel.last.bias.fill_(20.)
                            # For query 0, key 1 has displacement x=1.
                            # Its learned +x bias exactly cancels -d**2.
                            # Only that key contributes to dL/d(w_x).
                            scale.weight.mlp.first.weight[0,2] = 1.
                            net.out.weight[0,1] = 1.
                        a = 2.**60
                        row = sign*torch.tensor([0.,a,2*a,a,2*a,2*a,2.**-40,0.])
                        x = row.view(1,1,8,1).expand(1,2,8,1).clone().requires_grad_()
                        u = torch.zeros(1,8,3)
                        u[0,1,0] = 1.
                        u.requires_grad_()
                        def compute(f,r):
                            return net(f,ContinuousGeometry(r),message_chunk=chunk)
                        with torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
                            out = (checkpoint(compute,x,u,use_reentrant=False)
                                   if replay else compute(x,u))
                        out[0,:,0,0].float().sum().backward()
                        self.assertTrue(torch.equal(out[0,:,0,0],
                                                    out.new_full((2,),sign*a)))
                        # p=1/8, dot=a+2**-43; key 1 gradient=-2**-46.
                        # The two groups share the geometry-bias parameter
                        # and live references, with opposite slope signs.
                        self.assertEqual(scale.weight.mlp.first.weight.grad[0,2].item(),
                                         -sign*2.**-45)
                        self.assertEqual(u.grad[0,1,0].item(),sign*2.**-45)
                        self.assertTrue(torch.isfinite(x.grad).all())
                        self.assertTrue(torch.isfinite(u.grad).all())
                        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                            for p in net.parameters()))

    def test_masked_softmax_all_empty(self):
        x=torch.randn(2,3,requires_grad=True)
        mask=torch.tensor([[True,False,True],[False,False,False]])
        y=masked_softmax(x,mask)
        self.assertEqual(y[1].count_nonzero().item(),0)
        self.assertEqual(y[0,1].item(),0)
        torch.testing.assert_close(y[0].sum(),torch.tensor(1.))
        y.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())



    def test_pooling_stable_forward_ad(self):
        """Stable linear mean and exact selected covariance JVP, with live AD."""
        import struct
        from torch.autograd import forward_ad

        def std_reference_bits(row, direction):
            # Independent Python-integer midpoint comparison, no production
            # radix limbs or floating variance/dot product.
            def integer(v):
                return int(Fraction.from_float(float(v)) * (1 << 149))

            x, d = list(map(integer, row)), list(map(integer, direction))
            n = len(x)
            sx, sd = sum(x), sum(d)
            variance = n * sum(v*v for v in x) - sx*sx
            covariance = n * sum(a*b for a, b in zip(x, d)) - sx*sd
            if not variance or not covariance:
                return 0
            numerator = (2*covariance)**2
            lo, hi = 0, 0x7f800000
            while lo < hi:
                mid = (lo+hi)//2
                a = struct.unpack("<f", struct.pack("<I", mid))[0]
                b = (2.**128 if mid == 0x7f7fffff else
                     struct.unpack("<f", struct.pack("<I", mid+1))[0])
                threshold = (n*(integer(a)+integer(b)))**2 * variance
                if numerator > threshold or (numerator == threshold and mid & 1):
                    lo = mid+1
                else:
                    hi = mid
            return lo-(1 << 31) if covariance < 0 else lo

        a, t, u = 2.**100, 2.**-100, 2.**-149
        high = torch.finfo(torch.float32).max
        cases = [
            ([a,-a,1.,-1.], [a,a,1.,-1.]),    # covariance lost in wide products
            ([1.,-1.,1.,-1.], [a,a,t,0.]),   # tiny residual after cancellation
            ([1.,-1.,1.,-1.], [a,a,0.,t]),   # negative residual
            ([-1.,1.], [0.,u]),             # exact half-minsub (even zero)
            ([-1.,1.], [0.,3*u]),           # exact odd/even midpoint
            ([-1.,1.], [0.,-5*u]),          # negative midpoint
            ([u,0.], [2.,0.]),             # primal variance below FP32 range
            ([high,-high], [high,-high]),   # finite upper endpoint
            ([a,a,a], [a,-a,t]),            # true constant, nonzero mean tail
            ([0.,-0.,0.], [1.,2.,3.]),
            ([2.], [t]),                    # singleton
            ([], []),                       # all padding
        ]
        # Distinct channels, both signs, non-contiguous group layout, and
        # a hole in the valid mask. FP32 bits are compared after exact
        # midpoint search; BF16 is tested from its actual stored operands.
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in ([torch.float32,torch.bfloat16] if device=="cpu" or
                          torch.cuda.is_bf16_supported() else [torch.float32]):
                width = 6
                bank = torch.full((len(cases),2,1,width),float("nan"),dtype=dtype)
                direction = torch.full_like(bank,float("nan"))
                mask = torch.zeros(len(cases),width,dtype=torch.bool)
                em = torch.zeros(len(cases),2,1,dtype=torch.int32)
                es = torch.zeros_like(em)
                for i,(row,delta) in enumerate(cases):
                    # The FP32 maximum is not finite when stored in BF16.
                    if dtype == torch.bfloat16 and i == 7:
                        row,delta = [2.**127,-2.**127],[2.**127,-2.**127]
                    cols = [0]+list(range(2,len(row)+1)) if row else []
                    mask[i,cols] = True
                    for g,sign in enumerate((1.,-1.)):
                        bank[i,g,0,cols] = torch.tensor(row,dtype=dtype)
                        direction[i,g,0,cols] = torch.tensor(
                            [sign*v for v in delta],dtype=dtype)
                        xs = bank[i,g,0,cols].tolist()
                        ds = direction[i,g,0,cols].tolist()
                        em[i,g,0] = _rational_reference_bits(
                            sum(Fraction.from_float(v) for v in ds)/max(1,len(ds)))
                        es[i,g,0] = std_reference_bits(xs,ds)
                x = bank.to(device).transpose(-2,-1)
                d = direction.to(device).transpose(-2,-1)
                valid = mask.to(device)
                expected = masked_mean_std(x,valid)
                # Force multiple row AND token blocks (four accumulators).
                with patch("rgformer.components._MEAN_REPAIR_ITEMS", 5):
                    for reverse, grad_mode in ((True,True),(False,True),(False,False)):
                        with torch.set_grad_enabled(grad_mode), forward_ad.dual_level():
                            dual = forward_ad.make_dual(x.detach().requires_grad_(reverse),d)
                            m,s = masked_mean_std(dual,valid)
                            p_m, dm = forward_ad.unpack_dual(m)
                            p_s, ds = forward_ad.unpack_dual(s)
                            mean_only = forward_ad.unpack_dual(masked_mean(dual,valid)).tangent
                        torch.testing.assert_close(p_m,expected[0],rtol=0.,atol=0.)
                        torch.testing.assert_close(p_s,expected[1],rtol=0.,atol=0.)
                        self.assertTrue(torch.equal(dm.cpu().contiguous().view(torch.int32),em))
                        self.assertTrue(torch.equal(mean_only,dm))
                        # True zero subgradients may have either zero sign.
                        bits = ds.cpu().contiguous().view(torch.int32)
                        self.assertTrue(torch.equal(bits[es!=0],es[es!=0]))
                        self.assertEqual(ds.cpu()[es==0].count_nonzero().item(),0)

        # GC supplies an already-masked rank-five bank and a broadcast count
        # rather than a token mask. Its direction still uses the actual
        # count, not the padded neighbor width.
        x = torch.zeros(1,2,3,4,2)
        d = torch.tensor([a,t,-a,0.]).reshape(1,1,1,4,1).expand_as(x)
        count = torch.full((1,1,3,1),3.)
        with torch.no_grad(),forward_ad.dual_level():
            mean = zero_masked_mean(forward_ad.make_dual(x,d),count)
            dm = forward_ad.unpack_dual(mean).tangent
        torch.testing.assert_close(dm,torch.full_like(dm,t/3),rtol=0.,atol=0.)

        # Well-conditioned std contraction (not an exceptional row)
        # agrees with the direct population formula.
        x = torch.tensor([[[1.,-2.],[3.,1.],[6.,4.]]],requires_grad=True)
        d = torch.tensor([[[.5,2.],[1.,-.5],[3.,-1.]]])
        valid = torch.ones(1,3,dtype=torch.bool)
        with forward_ad.dual_level():
            m,s = masked_mean_std(forward_ad.make_dual(x,d),valid)
            dm,ds = (forward_ad.unpack_dual(v).tangent for v in (m,s))
        xc = x.detach().double()-x.detach().double().mean(-2,keepdim=True)
        ref = (xc*d.double()).mean(-2)/xc.square().mean(-2).sqrt()
        torch.testing.assert_close(dm,d.double().mean(-2).float())
        torch.testing.assert_close(ds,ref.float())

        # D4 mean follows the same opposite-pair ordering on the direction.
        x = torch.zeros(1,4,1)
        d = torch.tensor([a,t,-a,0.]).reshape_as(x)
        for flip,shift in itertools.product((False,True),range(4)):
            delta = (d.flip(-2) if flip else d).roll(shift,-2)
            with torch.no_grad(), forward_ad.dual_level():
                y = four_corner_mean(forward_ad.make_dual(x,delta))
                self.assertEqual(forward_ad.unpack_dual(y).tangent.item(),2.**-102)

        # Exact correction is value-only: reverse-over-forward derivatives
        # of a zero covariance still see both original live input banks.
        x = torch.tensor([[[-1.],[0.],[1.]]],requires_grad=True)
        d = torch.tensor([[[1.],[0.],[1.]]],requires_grad=True)
        valid = torch.ones(1,3,dtype=torch.bool)
        with forward_ad.dual_level():
            m,s = masked_mean_std(forward_ad.make_dual(x,d),valid)
            dm = forward_ad.unpack_dual(m).tangent
            ds = forward_ad.unpack_dual(s).tangent
        self.assertEqual(ds.item(),0.)
        dx,dd = torch.autograd.grad((dm+ds).sum(),(x,d))
        rx = x.detach().double().requires_grad_()
        rd = d.detach().double().requires_grad_()
        center = rx-rx.mean(-2,keepdim=True)
        ref = rd.mean(-2)+(center*rd).mean(-2)/center.square().mean(-2).sqrt()
        gx,gd = torch.autograd.grad(ref.sum(),(rx,rd))
        torch.testing.assert_close(dx,gx.float())
        torch.testing.assert_close(dd,gd.float())

        # Real nonfinite values must not be reinterpreted by integer words.
        x = torch.tensor([[[float("inf")],[1.]],[[1.],[-1.]],
                          [[float("nan")],[float("nan")]]])
        d = torch.tensor([[[1.],[1.]],[[float("inf")],[1.]],
                          [[float("nan")],[float("nan")]]])
        valid = torch.tensor([[True,True],[True,True],[False,False]])
        with torch.no_grad(),forward_ad.dual_level():
            m,s = masked_mean_std(forward_ad.make_dual(x,d),valid)
            dm,ds = (forward_ad.unpack_dual(y).tangent for y in (m,s))
        self.assertFalse(torch.isfinite(ds[:2]).any())
        self.assertTrue(torch.isinf(dm[1]))
        self.assertEqual(dm[2].item(),0.)
        self.assertEqual(ds[2].item(),0.)

    def test_channel_attention_pooling_forward_ad(self):
        """Actual ECA and hidden GELU MLP-CA consume the recovered direction."""
        from torch.autograd import forward_ad

        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in ([torch.float32,torch.bfloat16] if device=="cpu" or
                          torch.cuda.is_bf16_supported() else [torch.float32]):
                for kind in ("eca","mlp"):
                    ca = ChannelAttention(2,{**cfg,"enabled":True,"type":kind,
                                            "kernel_size":3,"hidden_dims":[4],
                                            "activation":"gelu"}).to(device)
                    with torch.no_grad():
                        for param in ca.parameters():
                            param.zero_()
                        if kind=="eca":
                            ca.conv.weight[0,0,0] = 1.
                        else:
                            ca.mlp.first.weight[0,2] = .5
                            ca.mlp.first.bias[0] = -.5
                            ca.mlp.last.weight[1,0] = 2.
                    # The shared mean and std of channel zero both have a
                    # 1/3 derivative, only visible after cancelling four
                    # very large stored directions. Channel one has no
                    # direct input direction, so its JVP isolates the gate.
                    a = 2.**100
                    bank = [[1.,2.],[-1.,2.],[1.,2.],[-1.,2.],[1.,2.],[-1.,2.],
                            [float("nan")]*2]
                    delta = [[a,0.],[a,0.],[-a,0.],[-a,0.],[2.,0.],[0.,0.],
                             [float("nan")]*2]
                    x = torch.tensor([bank,[[float("nan")]*2]*7],
                                     device=device,dtype=dtype).requires_grad_()
                    d = torch.tensor([delta,[[float("nan")]*2]*7],
                                     device=device,dtype=dtype)
                    valid = torch.tensor([[True]*6+[False],[False]*7],device=device)
                    with torch.autocast(device,dtype=torch.bfloat16,enabled=dtype==torch.bfloat16):
                        expected = ca(x,valid)
                        for grad_mode in (True,False):
                            with torch.set_grad_enabled(grad_mode),forward_ad.dual_level():
                                out = ca(forward_ad.make_dual(x,d),valid)
                                primal,jvp = forward_ad.unpack_dual(out)
                            torch.testing.assert_close(primal,expected,rtol=0.,atol=0.)
                            # ECA slope: 2 * x1 * sigmoid'(0) = 1.
                            # MLP slope: .5 * GELU'(0) * 2 = .5.
                            ref = 1./(3 if kind=="eca" else 6)
                            torch.testing.assert_close(
                                jvp[0,:6,1],torch.full_like(jvp[0,:6,1],ref),
                                rtol=.015 if dtype==torch.bfloat16 else 2e-6,atol=0.)
                            self.assertEqual(jvp[~valid].count_nonzero().item(),0)
                            self.assertTrue(torch.isfinite(jvp).all())
                    expected[0,:6,1].sum().backward()
                    self.assertTrue(torch.isfinite(x.grad).all())
                    self.assertEqual(x.grad[~valid].count_nonzero().item(),0)
                    self.assertTrue(all(torch.isfinite(param.grad).all()
                                        for param in ca.parameters()))

    def test_pooling_independent_std_vjp_single_rounding(self):
        import struct
        from torch.utils.checkpoint import checkpoint

        # Independent host integer reference: square the midpoint only
        # after taking the sign of H*C. No native norm or production
        # radix arithmetic is used in this reference.
        def reference(row, upstream, lane):
            def integer(value):
                return int(Fraction.from_float(float(value)) * (1 << 149))

            x = list(map(integer, row))
            n = len(x)
            total = sum(x)
            v = n*sum(a*a for a in x)-total*total
            b = integer(upstream)*(n*x[lane]-total)
            if not v or not b:
                return 0
            numerator = (2*b)**2
            lo, hi = 0, 0x7f800000
            while lo < hi:
                mid = (lo+hi)//2
                a = struct.unpack("<f", struct.pack("<I", mid))[0]
                z = (2.**128 if mid == 0x7f7fffff else
                     struct.unpack("<f", struct.pack("<I", mid+1))[0])
                threshold = (n*(integer(a)+integer(z)))**2*v
                if numerator > threshold or (numerator == threshold and mid & 1):
                    lo = mid+1
                else:
                    hi = mid
            return lo-(1 << 31) if b < 0 else lo

        u = 2.**-149
        high = torch.finfo(torch.float32).max
        cases = [
            ([0., 0., 3.], 7417047*u),
            ([0., 1., 2.], -5505827*u),
            ([-1., 1.], u),                # exact half-minsub, signed zeros
            ([-1., 1.], 3*u),              # odd/even midpoint
            ([-1., 1.], -5*u),
            ([72*u, 59*u, 0.], 5*u),
            ([high, -high, u, 0.], 7*u),
            ([0., -0., 0.], -3*u),
            ([1., 1., 1.], 3*u),
            ([1.], u),
            ([], u),
        ]
        width = max(len(row) for row, _ in cases)+2
        bank = torch.full((len(cases), 2, 1, width), float("nan"))
        mask = torch.zeros(len(cases), width, dtype=torch.bool)
        gs = torch.empty(len(cases), 2, 1)
        expected = torch.zeros_like(bank, dtype=torch.int32)
        # Exercise holes in the mask, not just suffix padding.
        for i, (row, g) in enumerate(cases):
            cols = [0]+list(range(2, len(row)+1)) if row else []
            mask[i, cols] = True
            for j, sign in enumerate((1, -1)):
                values = [sign*v for v in row]
                bank[i, j, 0, cols] = torch.tensor(values)
                gs[i, j, 0] = g
                expected[i, j, 0, cols] = torch.tensor(
                    [reference(values, g, k) for k in range(len(row))],
                    dtype=torch.int32)
        x = bank.transpose(-2, -1).requires_grad_()
        # Both absent and present-but-zero mean upstreams exercise the
        # exact independent branch. Force row, token and lane streaming.
        with patch("rgformer.components._MEAN_REPAIR_ITEMS", 96):
            for autocast in (False, True):
                for zero_mean in (False, True):
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                        mean, std = checkpoint(masked_mean_std, x, mask, use_reentrant=False)
                    if zero_mean:
                        gm = torch.zeros_like(mean)
                        gm[:, 1] = -0.
                        actual, = torch.autograd.grad((mean, std), x, (gm, gs))
                    else:
                        actual, = torch.autograd.grad(std, x, gs)
                    bits = actual.transpose(-2, -1).contiguous().view(torch.int32)
                    # True constant rows preserve the original zero
                    # subgradient; its signed-zero encoding is immaterial.
                    self.assertTrue(torch.equal(bits[:7], expected[:7]))
                    self.assertEqual(bits[0, 0, 0, 3].item(), 3496429)
                    self.assertEqual(actual[7:].count_nonzero().item(), 0)
                    self.assertEqual(actual[~mask[:, None, :, None].expand_as(x)].count_nonzero().item(), 0)

        # Selected near-mean normal and tiny derivatives with a wide
        # exponent span must also use the exact norm, not rounded
        # frexp/sqrt factors. Non-selected large lanes stay native.
        rows = [[2.**100, 2.**-100, -2.**100, 0.],
                [2.**100, u, -2.**100, 0.],
                [2.**20, 2.**-100, -2.**20, 0.]]
        weights = [2.**100, -2.**100, 2.**-10]
        y = torch.tensor(rows).unsqueeze(-1).requires_grad_()
        _, std = masked_mean_std(y, torch.ones(3, 4, dtype=torch.bool))
        actual, = torch.autograd.grad(std, y, torch.tensor(weights)[:, None])
        for i, (row, g) in enumerate(zip(rows, weights)):
            for k in (1, 3):
                self.assertEqual(actual[i, k, 0].view(torch.int32).item(),
                                 reference(row, g, k))

        # An explicit mixed bank distinguishes independent, genuinely
        # joint and nonfinite-mean rows in the same production call.
        y = torch.tensor([[[0.], [0.], [3.]]]*3).requires_grad_()
        mean, std = masked_mean_std(y, torch.ones(3, 3, dtype=torch.bool))
        gm = torch.tensor([[0.], [u], [float("inf")]])
        gs = torch.full_like(gm, 7417047*u)
        actual, = torch.autograd.grad((mean, std), y, (gm, gs))
        self.assertEqual(actual[0, 2, 0].view(torch.int32).item(), 3496429)
        self.assertFalse(torch.isfinite(actual[2]).all())
        for bad in (float("nan"), float("inf"), -float("inf")):
            y = torch.tensor([[[1.], [bad], [0.]]], requires_grad=True)
            _, std = masked_mean_std(y, torch.ones(1, 3, dtype=torch.bool))
            actual, = torch.autograd.grad(std, y, torch.ones_like(std))
            self.assertFalse(torch.isfinite(actual).all())

    def test_mlp_ca_independent_std_vjp_reaches_real_gate(self):
        from torch.utils.checkpoint import checkpoint

        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        mask = torch.tensor([[True, True, False, True], [False]*4])
        u = 2.**-149
        scale = 7417047*u
        ca = ChannelAttention(2, {**cfg, "type": "mlp", "hidden_dims": []})
        with torch.no_grad():
            ca.mlp.first.weight.zero_()
            ca.mlp.first.bias.zero_()
            ca.mlp.first.weight[1, 2] = scale
        bank = torch.tensor([[0., 2.], [0., 2.], [float("nan")]*2, [3., 2.]])
        x = torch.stack((bank, torch.full_like(bank, float("nan")))).requires_grad_()
        rng = torch.random.get_rng_state().clone()
        out = checkpoint(ca, x, mask, use_reentrant=False, preserve_rng_state=True)
        out[0, 0, 1].backward()
        self.assertEqual(x.grad[0, mask[0], 0].view(torch.int32).tolist(),
                         [-(1 << 31)+1748215, -(1 << 31)+1748215, 3496429])
        self.assertEqual(out[0, 0, 1].item(), 2.)
        self.assertEqual(ca.mlp.first.weight.grad[1, 0].item(), 1.)
        torch.testing.assert_close(ca.mlp.first.weight.grad[1, 2],
                                   torch.tensor(math.sqrt(2.)))
        self.assertTrue(torch.isfinite(ca.mlp.first.weight.grad).all())
        self.assertEqual(out[~mask].count_nonzero().item(), 0)
        self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))

        # The detached integer value correction must not replace the
        # live analytic std derivative graph. Select an exact mean lane
        # on which the upstream VJP is zero but its token derivative
        # is nonzero. Check the Hessian row and upstream derivative.
        y = torch.tensor([[[-1.], [0.], [1.]]], requires_grad=True)
        gs = torch.ones(1, 1, requires_grad=True)
        _, std = masked_mean_std(y, torch.ones(1, 3, dtype=torch.bool))
        grad, = torch.autograd.grad(std, y, gs, create_graph=True)
        dy, dg = torch.autograd.grad(grad[0, 1, 0], (y, gs))
        expected = torch.tensor([[[-1.], [2.], [-1.]]])/(3*math.sqrt(6.))
        torch.testing.assert_close(dy, expected)
        torch.testing.assert_close(dg, torch.zeros_like(gs))

    def test_pooling_joint_moment_vjp_single_rounding(self):
        import struct
        from torch.utils.checkpoint import checkpoint
        from rgformer._fp32_words import (
            _accumulate_fp32_mean_terms, _accumulate_fp32_products,
            _population_integer_moments, _round_fp32_joint_moment_vjp)

        # Independent arbitrary-size HOST integer reference. No production
        # radix, float norm, candidate threshold or seed is used here.
        # Compare the sign of a*sqrt(v)+b with signs before squaring.
        def reference(row, gm, gs, lane):
            def integer(x):
                return int(Fraction.from_float(float(x)) * (1 << 149))

            x = list(map(integer, row))
            n = len(x)
            if not n:
                return 0
            g, h = integer(gm), integer(gs)
            total = sum(x)
            v = n*sum(a*a for a in x)-total*total
            b = h*(n*x[lane]-total)
            if v == 0:
                v = 1

            def sign(a, b):
                if not a:
                    return (b > 0)-(b < 0)
                if not b or (a > 0) == (b > 0):
                    return 1 if a > 0 else -1
                diff = a*a*v-b*b
                return ((diff > 0)-(diff < 0))*(1 if a > 0 else -1)

            polarity = sign(g, b)
            if not polarity:
                return 0
            g, b = g*polarity, b*polarity
            lo, hi = 0, 0x7f800000
            while lo < hi:
                mid = (lo+hi)//2
                # At the last finite word the next endpoint is 2**128
                # (not Inf), the correct nearest-even overflow midpoint.
                a = struct.unpack("<f", struct.pack("<I", mid))[0]
                z = (2.**128 if mid == 0x7f7fffff else
                     struct.unpack("<f", struct.pack("<I", mid+1))[0])
                cmp = sign(2*g-n*(integer(a)+integer(z)), 2*b)
                if cmp > 0 or (cmp == 0 and mid & 1):
                    lo = mid+1
                else:
                    hi = mid
            return lo-(1 << 31) if polarity < 0 else lo

        u = 2.**-149
        high = torch.finfo(torch.float32).max
        # All tiny-result lanes are selected. Include even/odd midpoint,
        # negative zero, irrational directions, tiny stored tokens,
        # wide exponent tokens and true constants.
        cases = [
            ([-1., 1.], u, u),
            ([-1., 1.], -u, -u),
            ([-1., 1.], -2*u, -u),
            ([-1., 1.], 3*u, 2*u),
            ([-1., 1.], 2*u, 3*u),
            ([0., 0., 3.], u, 5*u),
            ([72*u, 59*u, 0.], -3*u, 5*u),
            ([high, -high, u, 0.], 3*u, -7*u),
            ([1., 1., 1.], -u, 3*u),
            ([0., -0.], u, -u),
            ([1.], u, u),
            ([], u, u),
            ([-1., 1.], high, high),
        ]
        # Grouped noncontiguous layout, variable valid count, invalid
        # NaN padding and all-padding batch. Reversed feature signs give
        # independent row data with the same actual count.
        width = max(len(row) for row, _, _ in cases)+1
        bank = torch.full((len(cases), 2, 1, width), float("nan"))
        mask = torch.zeros(len(cases), width, dtype=torch.bool)
        gm = torch.empty(len(cases), 2, 1)
        gs = torch.empty_like(gm)
        expected = torch.zeros_like(bank, dtype=torch.int32)
        for i, (row, a, b) in enumerate(cases):
            mask[i, :len(row)] = True
            for j, direction in enumerate((1, -1)):
                values = [direction*v for v in row]
                bank[i, j, 0, :len(row)] = torch.tensor(values)
                gm[i, j, 0], gs[i, j, 0] = a, b
                expected[i, j, 0, :len(row)] = torch.tensor(
                    [reference(values, a, b, k) for k in range(len(row))],
                    dtype=torch.int32)
        x = bank.transpose(-2, -1).requires_grad_()
        # Force both row and token streaming. Keep scratch blocks larger
        # than one 48-limb lane so this is not a timing test.
        with patch("rgformer.components._MEAN_REPAIR_ITEMS", 96):
            for autocast in (False, True):
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                    mean, std = checkpoint(masked_mean_std, x, mask, use_reentrant=False)
                actual, = torch.autograd.grad((mean, std), x, (gm, gs))
                self.assertTrue(torch.equal(actual.transpose(-2, -1).contiguous().view(torch.int32),
                                            expected))
        self.assertEqual(expected[0, 0, 0, :2].tolist(), [0, 1])

        # A separate, normal upstream cancellation on irrational
        # directions: the residual can be hundreds of bits below
        # the two weighted contributions. Exercise the proven
        # full-word search rather than relying on a native close seed.
        a, t, g = 2.**50, 2.**-50, 2.**100
        rows = [[a, a, t, 0.], [0., 0., 3., 0.]]
        means = [-g, -float(torch.tensor(math.sqrt(3.)))]
        stds = [g, 1.]
        y = torch.tensor(rows).unsqueeze(-1).requires_grad_()
        mask2 = torch.ones(2, 4, dtype=torch.bool)
        mean, std = masked_mean_std(y, mask2)
        actual, = torch.autograd.grad((mean, std), y,
                                     (torch.tensor(means)[:, None], torch.tensor(stds)[:, None]))
        for i, k in ((0, 0), (0, 1), (1, 2)):
            self.assertEqual(actual[i, k, 0].view(torch.int32).item(),
                             reference(rows[i], means[i], stds[i], k))
            self.assertNotEqual(actual[i, k, 0].item(), 0.)

        # Deliberately bad seeds, including Inf, verify signed rounding
        # and complete-range bracketing independently of production selection.
        tokens = torch.tensor([[-1., 1.], [-1., 1.], [0., 0.], [u, 0.]])
        sums = torch.zeros(4, 13, dtype=torch.int64)
        squares = torch.zeros(4, 21, dtype=torch.int64)
        _accumulate_fp32_mean_terms(sums, tokens)
        _accumulate_fp32_products(squares, tokens, tokens)
        moments = _population_integer_moments(sums, squares, torch.full((4,), 2, dtype=torch.int64))
        upstream_m = torch.tensor([u, high, -u, -2*u])
        upstream_s = torch.tensor([u, high, u, u])
        recovered = _round_fp32_joint_moment_vjp(
            *moments, tokens[:, 1], upstream_m, upstream_s,
            torch.tensor([high, 0., float("inf"), 1.]))
        self.assertEqual(recovered.view(torch.int32).tolist(),
                         [reference(row, gm, gs, 1) for row, gm, gs in
                          zip(tokens.tolist(), upstream_m.tolist(), upstream_s.tolist())])

        # Do not turn true nonfinite inputs into finite integer operands.
        for bad in (float("nan"), float("inf"), -float("inf")):
            y = torch.tensor([[[1.], [bad]]], requires_grad=True)
            mean, std = masked_mean_std(y, torch.ones(1, 2, dtype=torch.bool))
            actual, = torch.autograd.grad((mean, std), y,
                                         (torch.ones_like(mean), torch.ones_like(std)))
            self.assertFalse(torch.isfinite(actual).all())

    def test_mlp_ca_joint_moment_vjp_reaches_real_gate(self):
        from torch.utils.checkpoint import checkpoint
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        mask = torch.tensor([[True, True, False], [False]*3])
        u = 2.**-149
        for autocast, dtype, scale in ((False, torch.float32, u),
                                       (False, torch.float32, 1.),
                                       (True, torch.float32, 1.),
                                       (True, torch.bfloat16, 1.)):
            with self.subTest(autocast=autocast, dtype=dtype, scale=scale):
                ca = ChannelAttention(2, {**cfg, "type": "mlp", "hidden_dims": []})
                with torch.no_grad():
                    ca.mlp.first.weight.zero_()
                    ca.mlp.first.bias.zero_()
                    ca.mlp.first.weight[1, 0] = scale
                    ca.mlp.first.weight[1, 2] = scale
                    # Cancel the std logit exactly at the actual row;
                    # gate=1 and the two upstreams both equal scale.
                    ca.mlp.first.bias[1] = -scale
                bank = torch.tensor([[-1., 2.], [1., 2.], [float("nan")]*2], dtype=dtype)
                x = torch.stack((bank, torch.full_like(bank, float("nan")))).requires_grad_()
                rng = torch.random.get_rng_state().clone()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                    out = checkpoint(ca, x, mask, use_reentrant=False, preserve_rng_state=True)
                out[0, 0, 1].float().backward()
                self.assertEqual(x.grad[0, :2, 0].float().view(torch.int32).tolist(),
                                 torch.tensor([0., scale]).view(torch.int32).tolist())
                self.assertEqual(ca.mlp.first.weight.grad[1, 0].item(), 0.)
                self.assertEqual(ca.mlp.first.weight.grad[1, 2].item(), 1.)
                self.assertTrue(torch.isfinite(ca.mlp.first.weight.grad).all())
                self.assertEqual(out[~mask].count_nonzero().item(), 0)
                self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))

        # Mixed higher derivative still uses the live analytic graph,
        # not the detached integer selection or its search decisions.
        x = torch.tensor([[[-1.], [1.]]], requires_grad=True)
        gm = torch.ones(1, 1, requires_grad=True)
        gs = torch.ones_like(gm, requires_grad=True)
        mean, std = masked_mean_std(x, torch.ones(1, 2, dtype=torch.bool))
        actual, = torch.autograd.grad((mean, std), x, (gm, gs), create_graph=True)
        dm, ds = torch.autograd.grad(actual[0, 0, 0], (gm, gs))
        torch.testing.assert_close(dm, torch.full_like(gm, .5))
        torch.testing.assert_close(ds, torch.full_like(gs, -.5))

    def test_pooling_std_exact_upper_and_tiny_rounding(self):
        import struct
        from torch.utils.checkpoint import checkpoint
        from rgformer._fp32_words import (
            _accumulate_fp32_mean_terms, _accumulate_fp32_products,
            _round_fp32_population_std)

        # Independent host integer/rational reference: compare squared
        # positive FP32 rounding midpoints with exact population variance.
        def f32(word):
            return struct.unpack("<f", struct.pack("<I", word))[0]

        def reference(row):
            exact = [Fraction.from_float(float(x)) for x in row]
            n = len(exact)
            variance = (n*sum(x*x for x in exact)-sum(exact)**2)/(n*n)
            lo, hi = 0, 0x7f7fffff
            while lo < hi:
                mid = (lo+hi)//2
                midpoint = (Fraction.from_float(f32(mid)) +
                            Fraction.from_float(f32(mid+1)))/2
                square = midpoint*midpoint
                if variance > square or (variance == square and mid % 2):
                    lo = mid+1
                else:
                    hi = mid
            return lo

        high = torch.finfo(torch.float32).max
        below = f32(0x7f7ffffe)
        u = 2.**-149
        cases = [
            [high, -high]*4,               # native Inf despite finite std
            [below, -below]*4,             # adjacent upper endpoint
            [high, -high, high, -below, high, -high, high, -high],
            [high, -high, high, -high, 0., 0., 0., 0.],
            [high]*8,                     # constant, no range repair needed
            [72*u, 59*u]*4,                # even tie at 6.5 minsub
            [0., 3*u]*4,                  # odd lower endpoint, round up
            [0., u]*4,                    # even tie at zero
            [0., 5*u]*4,                  # even tie at 2.5 minsub
            [0., 5*u, 0., 5*u, 0., 5*u, 0., 6*u],  # nonzero sticky
            [2.**-126, -2.**-126]*4,       # minimum-normal boundary
            [0., -0.]*4,
        ]
        expected = torch.tensor([reference(row) for row in cases],
                                dtype=torch.int32)
        bank = torch.tensor(cases, dtype=torch.float32)
        bank = torch.stack((bank, -bank), dim=0).unsqueeze(0)
        bank = torch.cat((bank, torch.full_like(bank[..., :1], float("nan"))), -1)
        bank = torch.cat((bank, torch.full_like(bank, float("nan"))), 0)
        x = bank.transpose(-2, -1).requires_grad_()
        mask = torch.tensor([[True]*8+[False], [False]*9])
        # Force row and term splitting, including term blocks narrower
        # than a full token row. The real grouped view is noncontiguous.
        with patch("rgformer.components._MEAN_REPAIR_ITEMS", 3):
            for autocast in (False, True):
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                    mean, std = checkpoint(masked_mean_std, x, mask,
                                           use_reentrant=False)
                self.assertTrue(torch.equal(std[0].view(torch.int32),
                                            expected.expand(2, -1)))
                self.assertTrue(torch.isfinite(mean).all())
                self.assertEqual(std[1].count_nonzero().item(), 0)
                grad, = torch.autograd.grad(std.sum(), x)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertEqual(grad[~mask[:, None, :, None].expand_as(x)].count_nonzero().item(), 0)
                self.assertEqual(grad[0, :, :, 4].count_nonzero().item(), 0)
                self.assertEqual(grad[0, :, :, 11].count_nonzero().item(), 0)
                torch.testing.assert_close(grad[0, 0, :8, 0],
                                           torch.tensor([.125, -.125]*4))
            with torch.no_grad():
                _, no_grad = masked_mean_std(x, mask)
            self.assertTrue(torch.equal(no_grad[0].view(torch.int32),
                                        expected.expand(2, -1)))

        # Unequal valid counts in a padded batch must use each true count,
        # rather than the tensor width (including all-padding and singleton).
        varied = [[high, -high], [high, -high, high], [72*u, 59*u], [high], []]
        padded = torch.full((len(varied), 3, 1), float("nan"))
        valid = torch.zeros((len(varied), 3), dtype=torch.bool)
        for i, row in enumerate(varied):
            if row:
                padded[i, :len(row), 0] = torch.tensor(row)
                valid[i, :len(row)] = True
        _, std = masked_mean_std(padded, valid)
        self.assertEqual(std.view(torch.int32).flatten().tolist(),
                         [reference(row) if row else 0 for row in varied])
        for nonfinite in (float("nan"), float("inf"), -float("inf")):
            _, bad = masked_mean_std(torch.tensor([[[1.], [nonfinite]]]),
                                     torch.ones(1, 2, dtype=torch.bool))
            self.assertFalse(torch.isfinite(bad).all())

        # A deliberately unrelated seed verifies the proven full-range
        # fallback. No reliance on the usual native error being <=4 ulps.
        tokens = torch.tensor([[1., -1.], [high, -high], [u, 0.],
                               [3*u, 0.], [1., 1.]])
        sums = torch.zeros(len(tokens), 13, dtype=torch.int64)
        squares = torch.zeros(len(tokens), 21, dtype=torch.int64)
        _accumulate_fp32_mean_terms(sums, tokens)
        _accumulate_fp32_products(squares, tokens, tokens)
        actual = _round_fp32_population_std(
            sums, squares, torch.full((len(tokens),), 2, dtype=torch.int64),
            torch.tensor([0., 0., high, high, high]))
        self.assertEqual(actual.view(torch.int32).tolist(),
                         [reference(row) for row in tokens.tolist()])

    def test_mlp_ca_finite_upper_std_reaches_real_gate(self):
        from torch.utils.checkpoint import checkpoint

        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        mask = torch.tensor([[True]*8+[False], [False]*9])
        # Max FP32 itself is not representable as finite BF16. Test the
        # actual overflow regression in FP32, and the upper-binade path
        # with representable BF16 inputs and autocast separately.
        for autocast, dtype, a in ((False, torch.float32, torch.finfo(torch.float32).max),
                                   (True, torch.float32, 2.**127),
                                   (True, torch.bfloat16, 2.**127)):
            with self.subTest(autocast=autocast, dtype=dtype):
                ca = ChannelAttention(2, {**cfg, "type": "mlp", "hidden_dims": []})
                with torch.no_grad():
                    ca.mlp.first.weight.zero_()
                    ca.mlp.first.bias.zero_()
                    ca.mlp.first.weight[1, 2] = -2.**-128
                bank = torch.tensor([[a, 1.], [-a, 1.]]*4 +
                                    [[float("nan"), float("nan")]], dtype=dtype)
                x = torch.stack((bank, torch.full_like(bank, float("nan")))).requires_grad_()
                rng = torch.random.get_rng_state().clone()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                    out = checkpoint(ca, x, mask, use_reentrant=False,
                                     preserve_rng_state=True)
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(torch.equal(out[0, :8, 0], bank[:8, 0]))
                sig = 1/(1+math.exp(a*2.**-128))
                tol = .016 if autocast else 4e-6
                torch.testing.assert_close(out[0, :8, 1].float(),
                                           torch.full((8,), 2*sig), rtol=tol, atol=0.)
                out[0, 0, 1].float().backward()
                self.assertTrue(torch.isfinite(ca.mlp.first.weight.grad).all())
                self.assertTrue(torch.isfinite(x.grad).all())
                gate_vjp = 2*sig*(1-sig)
                torch.testing.assert_close(ca.mlp.first.weight.grad[1, 2],
                                           torch.tensor(a*gate_vjp),
                                           rtol=tol, atol=0.)
                # FP32 inputs keep the subnormal but finite std VJP; BF16
                # may round this particular gradient to its coarser grid.
                if dtype == torch.float32 and not autocast:
                    expected = torch.tensor([-gate_vjp*2.**-128/8,
                                              gate_vjp*2.**-128/8]*4)
                    torch.testing.assert_close(x.grad[0, :8, 0], expected,
                                               rtol=tol, atol=2.**-149)
                    self.assertNotEqual(x.grad[0, 0, 0].item(), 0.)
                self.assertEqual(out[~mask].count_nonzero().item(), 0)
                self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))

    def test_pooling_std_wide_centered_gradient_recovery(self):
        from decimal import Decimal, localcontext
        from torch.utils.checkpoint import checkpoint

        a, t, u = 2.**100, 2.**-100, 2.**-149
        rows = [
            [a, t, -a, 0.],                 # lost during unit conversion
            [a, 2.**-49, -a, 0.],          # direction itself can underflow
            [a, -a, 0., 0.],                # exact centered zeros
            [2.**20, 2.**-100, -2.**20, 0.],  # subnormal final derivative
            [a, u, -a, 0.],                 # stored FP32 subnormal token
            [3., 4., 5., 4.],              # ordinary exact mean lane
            [7., 7., 7., 7.],              # constant row
        ]
        weights = [a, -a, a, 2.**-10, a, 2., -3.]
        bank = torch.tensor(rows, dtype=torch.float32)
        bank = torch.stack((bank, -bank), dim=0).unsqueeze(0)
        bank = torch.cat((bank, torch.full_like(bank[..., :1], float("nan"))), -1)
        bank = torch.cat((bank, torch.full_like(bank, float("nan"))), 0)
        x = bank.transpose(-2, -1).requires_grad_()
        mask = torch.tensor([[True]*4 + [False], [False]*5])
        upstream = torch.tensor(weights).expand(2, 2, len(rows))
        expected = torch.zeros_like(x)
        with localcontext() as ctx:
            ctx.prec = 220
            for group in range(2):
                for feature, row in enumerate(bank[0, group, :, :4].tolist()):
                    tokens = [Decimal.from_float(v) for v in row]
                    n = Decimal(len(tokens))
                    mu = sum(tokens)/n
                    sd = (sum((v-mu)**2 for v in tokens)/n).sqrt()
                    g = Decimal.from_float(weights[feature])
                    if sd:
                        expected[0, group, :4, feature] = torch.tensor(
                            [float(g*(v-mu)/(n*sd)) for v in tokens])
        # Exercise multiple selected row blocks and token chunks, as
        # well as the actual noncontiguous grouped and padding layouts.
        with patch("rgformer.components._MEAN_REPAIR_ITEMS", 3):
            for autocast in (False, True):
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                    mean, std = checkpoint(masked_mean_std, x, mask, use_reentrant=False)
                grad, = torch.autograd.grad(std, x, upstream)
                torch.testing.assert_close(grad, expected, rtol=4e-6, atol=2.**-149)
                self.assertTrue(torch.equal(grad[expected == 0], expected[expected == 0]))
                self.assertNotEqual(grad[0, 0, 1, 0].item(), 0.)
                self.assertNotEqual(grad[0, 0, 3, 0].item(), 0.)
                self.assertNotEqual(grad[0, 0, 1, 1].item(), 0.)
                self.assertNotEqual(grad[0, 0, 1, 3].item(), 0.)
                self.assertEqual(grad[~mask[:, None, :, None].expand_as(x)].count_nonzero().item(), 0)
                self.assertEqual(mean[1].count_nonzero().item(), 0)
                self.assertEqual(std[1].count_nonzero().item(), 0)
        # Actual NaN in a valid token is not interpreted as a finite bit word.
        bad = torch.tensor([[[float("inf")], [1.], [0.]]], requires_grad=True)
        _, bad_std = masked_mean_std(bad, torch.ones((1, 3), dtype=torch.bool))
        self.assertFalse(torch.isfinite(bad_std).all())
        bad_grad, = torch.autograd.grad(bad_std.sum(), bad)
        self.assertFalse(torch.isfinite(bad_grad).all())


    def test_mlp_ca_wide_centered_gradient_reaches_real_gate(self):
        from decimal import Decimal, localcontext
        from torch.utils.checkpoint import checkpoint

        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        a, t = 2.**70, 2.**-82
        # Two identical channels with opposite std weights keep the
        # actual gate at its nonsaturated origin despite very wide input.
        # A finite upstream keeps the learned weight gradients in range.
        mask = torch.tensor([[True]*4 + [False], [False]*5])
        loss_scale = 2.**-16
        with localcontext() as ctx:
            ctx.prec = 180
            row = [Decimal.from_float(v) for v in (a, t, -a, 0.)]
            n = Decimal(len(row))
            mu = sum(row)/n
            sd = (sum((v-mu)**2 for v in row)/n).sqrt()
            gg = Decimal.from_float(a * loss_scale * .5)
            direction = torch.tensor([float(gg*(v-mu)/(n*sd)) for v in row])
            ref_weight = torch.tensor([float(mu*gg), float(mu*gg),
                                       float(sd*gg), float(sd*gg)])
        for autocast, dtype in ((False, torch.float32), (True, torch.float32),
                                (True, torch.bfloat16)):
            with self.subTest(autocast=autocast, dtype=dtype):
                ca = ChannelAttention(2, {**cfg, "type": "mlp", "hidden_dims": []})
                with torch.no_grad():
                    ca.mlp.first.weight.copy_(torch.tensor([[0., 0., 1., -1.],
                                                            [0., 0., 0., 0.]]))
                    ca.mlp.first.bias.zero_()
                bank = torch.tensor([[a, a], [t, t], [-a, -a], [0., 0.],
                                     [float("nan"), float("nan")]], dtype=dtype)
                x = torch.stack((bank, torch.full_like(bank, float("nan")))).requires_grad_()
                rng = torch.random.get_rng_state().clone()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                    out = checkpoint(ca, x, mask, use_reentrant=False,
                                     preserve_rng_state=True)
                (out[0, 0, 0].float()*loss_scale).backward()
                expected = torch.stack((direction, -direction), dim=-1)
                expected[0, 0] += loss_scale
                tol = .016 if autocast else 4e-6
                torch.testing.assert_close(x.grad[0, :4], expected.to(dtype),
                                           rtol=tol, atol=0.)
                torch.testing.assert_close(ca.mlp.first.weight.grad[0], ref_weight,
                                           rtol=tol, atol=0.)
                self.assertTrue(torch.isfinite(ca.mlp.first.weight.grad).all())
                self.assertEqual(out[0, 0, 0].item(), a)
                self.assertNotEqual(x.grad[0, 1, 1].item(), 0.)
                self.assertNotEqual(x.grad[0, 3, 1].item(), 0.)
                self.assertEqual(out[~mask].count_nonzero().item(), 0)
                self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))


    def test_pooling_exact_stored_mean_wide_span_and_rounding(self):
        from torch.utils.checkpoint import checkpoint

        a, t, u = 2.**100, 2.**-100, 2.**-149
        hi = torch.finfo(torch.float32).max
        cases = [
            [a, t, -a, 0., 0., 0., 0., 0.],
            [hi, -hi, 1., 2.**-24, u, 0., 0., 0.],
            [hi, -hi, 1., 2.**-24, 0., 0., 0., 0.],
            [a, -a, 4*u, 0., 0., 0., 0., 0.],
            [a, -a, 5*u, 0., 0., 0., 0., 0.],
            [a, -a, 3*u, 0., 0., 0., 0., 0.],
            [a, -a, 12*u, 0., 0., 0., 0., 0.],
            [a, -a, 20*u, 0., 0., 0., 0., 0.],
            [u, u, u, u, u, 0., 0., 0.],
            [hi]*8,
            [1., 2., 3., 4., 5., 6., 7., 8.],
            [a, -a, 0., 0., 0., 0., 0., 0.],
            [float("inf"), 1., 0., 0., 0., 0., 0., 0.],
        ]
        bank = torch.tensor(cases, dtype=torch.float32)
        bank = torch.stack((bank, -bank)).unsqueeze(0)
        bank = torch.cat((bank, torch.full_like(bank[..., :1], float("nan"))), -1)
        x = bank.transpose(-1, -2).requires_grad_()
        valid = torch.tensor([[True]*8 + [False]])
        expected = torch.tensor([
            [_rational_reference_bits(sum(Fraction.from_float(v) for v in row)/8)
             for row in group[:-1].tolist()]
            for group in bank[0, :, :, :8]], dtype=torch.int32).unsqueeze(0)
        # Force both multiple selected-channel blocks and wide token
        # streaming; independent references round rationals directly.
        with patch("rgformer.components._MEAN_REPAIR_ITEMS", 3):
            for bf16 in (False, True):
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    mean = checkpoint(masked_mean, x, valid, use_reentrant=False)
                    moment_mean, _ = masked_mean_std(x, valid)
                    gc = zero_masked_mean(x.unsqueeze(2).masked_fill(
                        ~valid[:, None, None, :, None], 0.),
                        x.new_full((1, 1, 1, 1), 8.))
                for value in (mean, moment_mean, gc.squeeze(2)):
                    self.assertTrue(torch.equal(
                        value[..., :-1].contiguous().view(torch.int32), expected))
                    self.assertTrue(torch.isposinf(value[0, 0, -1]))
                    self.assertTrue(torch.isneginf(value[0, 1, -1]))
                g = torch.ones_like(mean, requires_grad=True)
                dx, = torch.autograd.grad(mean, x, g, create_graph=True)
                self.assertTrue(torch.equal(dx[..., :8, :],
                                            torch.full_like(dx[..., :8, :], .125)))
                self.assertEqual(dx[..., 8:, :].count_nonzero().item(), 0)
                dg, = torch.autograd.grad(dx.sum(), g)
                self.assertTrue(torch.equal(dg, torch.ones_like(g)))
            # The mean divisor is the actual valid count, not axis width.
            odd = x.detach()[..., :5, :-1].clone()
            mask5 = torch.ones((1, 5), dtype=torch.bool)
            reference = torch.tensor([
                [_rational_reference_bits(sum(Fraction.from_float(v) for v in row)/5)
                 for row in group.transpose(-1, -2).tolist()]
                for group in odd[0]], dtype=torch.int32).unsqueeze(0)
            # Restrict exact-bit comparison to the exceptional cases.
            got = masked_mean(odd, mask5)
            self.assertTrue(torch.equal(got[..., :10].contiguous().view(torch.int32),
                                        reference[..., :10]))
            self.assertTrue(torch.equal(masked_mean_std(odd, mask5)[0], got))
        # Four-corner opposite-pair pooling must remain D4 invariant.
        corners = torch.tensor([a, t, -a, 0.]).reshape(1, 4, 1)
        for order in itertools.product((False, True), range(4)):
            row = corners.flip(-2) if order[0] else corners
            result = four_corner_mean(row.roll(order[1], dims=-2))
            self.assertEqual(result.item(), 2.**-102)
        # Genuinely nonfinite input and a fully masked row are distinct.
        bad = torch.tensor([[[float("inf")], [-float("inf")]],
                            [[float("nan")], [float("nan")]]])
        y = masked_mean(bad, torch.tensor([[True, True], [False, False]]))
        self.assertTrue(torch.isnan(y[0, 0]))
        self.assertEqual(y[1, 0].item(), 0.)

    def test_wide_span_mean_reaches_real_ca_and_gc(self):
        from torch.utils.checkpoint import checkpoint

        a, t = 2.**100, 2.**-100
        mask = torch.tensor([[True]*4 + [False]])
        base = torch.tensor([[[0.], [a], [t], [-a], [float("nan")]]])
        ca_cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        cfg = gc_config(bottleneck_dim=1, radius_factor=10.,
                        kernel_hidden_dims=[], position_hidden_dims=[],
                        weight_hidden_dims=[], stats_hidden_dims=[],
                        scale_gate_hidden_dims=[], use_eigenvalues=False,
                        include_unweighted_mean=True)
        xyz = torch.tensor([[[0., 0., 0.], [.25, 0., 0.], [.5, 0., 0.],
                             [.75, 0., 0.], [float("nan")]*3]])
        geo = Neighborhood.same_set(xyz, mask, max_neighbors=5, query_chunk=2)
        for bf16 in (False, True):
            for kind in ("eca", "mlp"):
                ca = ChannelAttention(1, {**ca_cfg, "enabled": True,
                    "type": kind, "kernel_size": 1, "hidden_dims": []}).eval()
                with torch.no_grad():
                    weight = ca.conv.weight if kind == "eca" else ca.mlp.first.weight
                    weight.zero_()
                    weight.flatten()[0] = a
                    if kind == "mlp":
                        ca.mlp.first.bias.zero_()
                x = base.clone().requires_grad_()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    y = checkpoint(ca, x, mask, use_reentrant=False)
                p = torch.sigmoid(torch.tensor(.25, dtype=torch.float64)).item()
                self.assertAlmostEqual(y[0, 1, 0].item()/a, 2*p, places=6)
                (y[0, 1, 0]*t).backward()
                expected_dw = 2*p*(1-p)*t/4
                # BF16 convolution/linear may round their actual gradient.
                self.assertAlmostEqual(weight.grad.flatten()[0].item()/expected_dw,
                                       1., delta=.015 if bf16 else 2e-6)
                self.assertEqual(x.grad[0, 4, 0].item(), 0.)
                self.assertTrue(torch.isfinite(x.grad).all())

            model = GeometryConvolution(1, 1, [5], cfg).eval()
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
                model.source.weight.fill_(1.)
                model.scales[0].kernel.last.bias.fill_(20.)
                model.out.weight[0, 3] = 1.
            grouped = torch.stack((base, -base), dim=1)
            for chunk, checked in ((1, False), (3, True)):
                model.zero_grad(set_to_none=True)
                x = grouped.clone().requires_grad_()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    y = model(x, geo, message_chunk=chunk,
                              checkpoint_chunks=checked)
                self.assertEqual(y[0, 0, 0, 0].item(), t/4)
                self.assertEqual(y[0, 1, 0, 0].item(), -t/4)
                (y[0, 0, 0, 0] - y[0, 1, 0, 0]).backward()
                expected = x.new_tensor([-.75, .25, .25, .25, 0.])
                self.assertTrue(torch.equal(x.grad[0, 0, :, 0], expected))
                self.assertTrue(torch.equal(x.grad[0, 1, :, 0], -expected))
                self.assertEqual(model.out.weight.grad[0, 3].item(), t/2)
                self.assertEqual(y[..., 4, :].count_nonzero().item(), 0)

    def test_pooling_preserves_signed_mean_and_std_center(self):
        from torch.utils.checkpoint import checkpoint

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        rng = torch.Generator().manual_seed(8601)
        a = 1. + torch.rand(4096, generator=rng)
        tail = (torch.rand(4096, generator=rng) - .5) * (2. ** -24)
        bank = torch.stack((a, tail, -a, torch.zeros_like(a)), dim=-1)
        # [B,G,M,C], transposed storage, distinct grouped signed channels.
        base = torch.cat((bank, torch.full_like(bank[..., :1], float("nan"))), -1)
        base = base.reshape(1, 2, 2048, 5).transpose(-1, -2)
        for device in devices:
            valid = torch.tensor([[True] * 4 + [False]], device=device)
            x = base.to(device).requires_grad_()
            ref = x.detach()[..., :4, :].double().requires_grad_()
            rm = ref.mean(-2)
            rs = ref.std(-2, correction=0)
            expected_grad, = torch.autograd.grad(rs.sum(), ref)
            for bf16 in (False, True):
                if device == "cuda" and bf16 and not torch.cuda.is_bf16_supported():
                    continue
                with self.subTest(device=device, bf16=bf16), patch(
                        "rgformer.components._MEAN_REPAIR_ITEMS", 257, create=True):
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                        mu = masked_mean(x, valid)
                        mm, sd = masked_mean_std(x, valid)
                        gc = zero_masked_mean(x.unsqueeze(2).masked_fill(
                            ~valid[:, None, None, :, None], 0.),
                            torch.tensor([[[[4.]]]], device=device))
                    torch.testing.assert_close(mu, rm.float(), rtol=2e-6, atol=0.)
                    torch.testing.assert_close(mm, mu, rtol=0., atol=0.)
                    torch.testing.assert_close(gc.squeeze(2), mu, rtol=0., atol=0.)
                    torch.testing.assert_close(sd, rs.float(), rtol=3e-6, atol=0.)
                    grad, = torch.autograd.grad(sd.sum(), x)
                    torch.testing.assert_close(grad[..., :4, :], expected_grad.float(),
                                               rtol=3e-6, atol=0.)
                    self.assertEqual(grad[..., 4, :].count_nonzero().item(), 0)

            # Test an actual selected channel with an odd reduction,
            # true zero, nonfinite real data and wide exponent span.
            t = 2. ** -25
            small = torch.tensor([[[1., 1., 1., 1., 2.],
                                   [t, t, float("inf"), 2. ** -120, 3.],
                                   [-1., -1., -1., -1., 4.],
                                   [0., -t, 0., 0., 5.],
                                   [0., 0., 0., 0., 6.]]],
                                 device=device, requires_grad=True)
            mask = torch.ones((1, 5), dtype=torch.bool, device=device)
            with torch.autocast(device, dtype=torch.bfloat16,
                                enabled=(device == "cpu" or torch.cuda.is_bf16_supported())):
                result = checkpoint(masked_mean, small, mask, use_reentrant=False)
            self.assertEqual(result[0, 0].item(), small.new_tensor(t / 5).item())
            self.assertEqual(result[0, 1].item(), 0.)
            self.assertFalse(torch.isfinite(result[0, 2]))
            self.assertEqual(result[0, 3].item(),
                             small.new_tensor(2.**-120 / 5.).item())
            self.assertEqual(result[0, 4].item(), 4.)
            g = torch.tensor([[1., -2., 0., .5, 3.]], device=device, requires_grad=True)
            gx, = torch.autograd.grad(result, small, g, create_graph=True)
            torch.testing.assert_close(gx, (g / 5).unsqueeze(-2).expand_as(small),
                                       rtol=0., atol=0.)
            gg, = torch.autograd.grad(gx.sum(), g)
            torch.testing.assert_close(gg, torch.ones_like(g), rtol=0., atol=0.)

            # Recomputing the selected mean for std's higher-order VJP
            # must keep its analytic mean derivative.
            y = torch.tensor([[[1.], [t], [-1.], [0.]]],
                             device=device, requires_grad=True)
            mask4 = torch.ones((1, 4), dtype=torch.bool, device=device)
            dy = y.detach().double().requires_grad_()
            _, sd = masked_mean_std(y, mask4)
            ref_sd = dy.std(-2, correction=0)
            grad, = torch.autograd.grad(sd.sum(), y, create_graph=True)
            ref_grad, = torch.autograd.grad(ref_sd.sum(), dy, create_graph=True)
            torch.testing.assert_close(grad, ref_grad.float(), rtol=3e-6, atol=0.)
            self.assertLess(grad[0, 3, 0].item(), 0.)
            direction = y.new_tensor([[[.1], [.2], [.3], [.4]]])
            h, = torch.autograd.grad((grad * direction).sum(), y)
            rh, = torch.autograd.grad((ref_grad * direction.double()).sum(), dy)
            torch.testing.assert_close(h, rh.float(), rtol=5e-6, atol=2e-8)

    def test_channel_attention_retains_cancelling_mean_in_learned_gate(self):
        from torch.utils.checkpoint import checkpoint

        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            mask = torch.tensor([[True, True, True, True, False], [False] * 5],
                                device=device)
            for bf16 in (False, True):
                if device == "cuda" and bf16 and not torch.cuda.is_bf16_supported():
                    continue
                for kind in ("eca", "mlp"):
                    for sign in (-1., 1.):
                        with self.subTest(device=device, bf16=bf16, kind=kind, sign=sign):
                            module = ChannelAttention(1, {**cfg, "enabled": True,
                                "type": kind, "kernel_size": 1,
                                "hidden_dims": []}).to(device)
                            with torch.no_grad():
                                if kind == "eca":
                                    weight = module.conv.weight
                                    weight.fill_(2. ** 25)
                                else:
                                    weight = module.mlp.first.weight
                                    weight.copy_(weight.new_tensor([[2. ** 25, 0.]]))
                                    module.mlp.first.bias.zero_()
                            x = torch.tensor([[[1.], [sign * 2. ** -25], [-1.], [0.],
                                               [float("nan")]], [[float("nan")]] * 5],
                                             device=device, requires_grad=True)
                            ref = x.detach()[:1, :4].double().requires_grad_()
                            rw = weight.detach().double().requires_grad_()
                            mu = ref.mean(1)
                            if kind == "eca":
                                logits = mu * rw.reshape(())
                            else:
                                logits = F.linear(torch.cat((mu, ref.std(1, correction=0)),
                                                            -1), rw)
                            expected = ref * (2 * logits.sigmoid())[:, None, :]
                            expected[0, 0, 0].backward()
                            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                out = checkpoint(module, x, mask, use_reentrant=False)
                            out[0, 0, 0].backward()
                            tol = .015 if bf16 else 3e-6
                            torch.testing.assert_close(out[0, :4], expected[0].float(),
                                                       rtol=tol, atol=0.)
                            torch.testing.assert_close(weight.grad, rw.grad.float(),
                                                       rtol=tol, atol=0.)
                            torch.testing.assert_close(x.grad[0, :4], ref.grad[0].float(),
                                                       rtol=tol, atol=0.)
                            self.assertNotEqual(weight.grad.flatten()[0].item(), 0.)
                            self.assertEqual(out[~mask].count_nonzero().item(), 0)
                            self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)

    def test_pooling_vjp_grouped_extreme_scales_and_padding(self):
        # Grouped token bank, with mixed signs, constant channels, a
        # singleton row and a completely masked row. Upstream values
        # deliberately combine with forward units outside FP32 range.
        mask = torch.tensor([[True, False, True, True],
                             [False, True, False, False],
                             [False, False, False, False]])
        bank = torch.tensor([
            [[1e30, 1e-30, 1e30], [0., 0., 0.],
             [-1e30, -2e-30, 1e30], [2e30, 3e-30, 1e30]],
            [[0., 0., 0.], [2e30, -1e-30, 4.], [0., 0., 0.], [0., 0., 0.]],
            [[0., 0., 0.]] * 4])
        bank = torch.stack((bank, -bank), dim=1)
        bank = bank.masked_fill(~mask[:, None, :, None], float("nan"))
        x = bank.requires_grad_()
        gm = torch.tensor([1e20, 1e-25, 2e20]).expand(3, 2, 3).clone()
        gs = torch.tensor([-1e20, 1e-25, -3e20]).expand(3, 2, 3).clone()
        expected_mean, expected_std = torch.zeros_like(gm), torch.zeros_like(gs)
        expected_grad, expected_mean_grad = torch.zeros_like(x), torch.zeros_like(x)
        for b in range(3):
            if not mask[b].any():
                continue
            for group in range(2):
                ref = x[b, group, mask[b]].detach().double().requires_grad_()
                mu = ref.mean(0)
                sd = ref.std(0, correction=0)
                rg, = torch.autograd.grad((mu, sd), ref,
                                          (gm[b, group].double(), gs[b, group].double()))
                expected_mean[b, group] = mu.detach().float()
                expected_std[b, group] = sd.detach().float()
                expected_grad[b, group, mask[b]] = rg.float()
                expected_mean_grad[b, group, mask[b]] = gm[b, group] / ref.shape[0]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            mu, sd = masked_mean_std(x, mask)
            mean = masked_mean(x, mask)
        self.assertEqual(mu.dtype, torch.float32)
        self.assertEqual(sd.dtype, torch.float32)
        torch.testing.assert_close(mu, expected_mean, rtol=3e-6, atol=0.)
        torch.testing.assert_close(sd, expected_std, rtol=3e-6, atol=0.)
        torch.testing.assert_close(mean, mu, rtol=0., atol=0.)
        with torch.no_grad():
            plain_mu, plain_sd = masked_mean_std(x, mask)
            torch.testing.assert_close(plain_mu, mu, rtol=0., atol=0.)
            torch.testing.assert_close(plain_sd, sd, rtol=0., atol=0.)
        actual, = torch.autograd.grad((mu, sd), x, (gm, gs))
        mean_grad, = torch.autograd.grad(mean, x, gm)
        torch.testing.assert_close(actual, expected_grad, rtol=3e-6, atol=0.)
        torch.testing.assert_close(mean_grad, expected_mean_grad, rtol=3e-6, atol=0.)
        self.assertEqual(actual.masked_select(~mask[:, None, :, None]).count_nonzero().item(), 0)

    def test_pooling_std_retains_near_mean_mixed_sign_token(self):
        # A first-token translation must not erase a real small centered
        # component when another token has the opposite large magnitude.
        # In the same bank, preserve exact translation for closely spaced
        # nonzero features: their ordinary rounded mean is not sufficient.
        a = 2. ** 24
        mask = torch.tensor([[False, True, True, True, False],
                             [False, True, False, False, False],
                             [False] * 5])
        bank = torch.tensor([
            [[0.] * 5, [a, -a, a, -a, 3.],
             [-a, a, a + 2., -a - 2., 3.],
             [.25, -.25, a + 4., -a - 4., 3.], [0.] * 5],
            [[0.] * 5, [a, -a, 1., -2., 3.], [0.] * 5,
             [0.] * 5, [0.] * 5],
            [[0.] * 5] * 5])
        bank = torch.stack((bank, -bank), dim=1)
        x = bank.masked_fill(~mask[:, None, :, None], float("nan")).requires_grad_()
        expected_mean = torch.zeros((3, 2, 5))
        expected_std = torch.zeros_like(expected_mean)
        expected_grad = torch.zeros_like(x)
        weights = torch.tensor([1., -2., .5, 1.5, -1.]).expand_as(expected_mean)
        for b in range(3):
            if not mask[b].any():
                continue
            ref = x[b, :, mask[b], :].detach().double().requires_grad_()
            mean = ref.mean(dim=-2)
            std = ref.std(dim=-2, correction=0)
            rg, = torch.autograd.grad(std, ref, weights[b].double())
            expected_mean[b] = mean.detach().float()
            expected_std[b] = std.detach().float()
            expected_grad[b, :, mask[b], :] = rg.float()
        for autocast in (False, True):
            with self.subTest(autocast=autocast):
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                    mu, sd = masked_mean_std(x, mask)
                grad, = torch.autograd.grad(sd, x, weights)
                torch.testing.assert_close(mu, expected_mean, rtol=3e-6, atol=0.)
                torch.testing.assert_close(sd, expected_std, rtol=3e-6, atol=0.)
                torch.testing.assert_close(grad, expected_grad, rtol=3e-6, atol=0.)
                self.assertNotEqual(grad[0, 0, 3, 0].item(), 0.)
                self.assertNotEqual(grad[0, 0, 3, 1].item(), 0.)
                with torch.no_grad(), torch.autocast(
                        "cpu", dtype=torch.bfloat16, enabled=autocast):
                    plain_mu, plain_sd = masked_mean_std(x, mask)
                torch.testing.assert_close(plain_mu, mu, rtol=0., atol=0.)
                torch.testing.assert_close(plain_sd, sd, rtol=0., atol=0.)

    def test_mlp_ca_std_near_mean_gradient_checkpoint(self):
        from torch.utils.checkpoint import checkpoint
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        a = 2. ** 24
        mask = torch.tensor([[True, True, True, False], [False] * 4])
        for autocast, dtype in ((False, torch.float32), (True, torch.float32),
                                (True, torch.bfloat16)):
            for small in (-.25, .25):
                with self.subTest(autocast=autocast, dtype=dtype, small=small):
                    ca = ChannelAttention(1, {**cfg, "type": "mlp", "hidden_dims": []})
                    with torch.no_grad():
                        ca.mlp.first.weight.copy_(torch.tensor([[0., 1. / a]]))
                        ca.mlp.first.bias.zero_()
                    x = torch.tensor([[[a], [-a], [small], [float("nan")]],
                                      [[float("nan")]] * 4], dtype=dtype,
                                     requires_grad=True)
                    # Independent FP64 reference from the actual stored
                    # feature and parameter values, not another CA call.
                    rx = x.detach()[:1, :3].double().requires_grad_()
                    rw = ca.mlp.first.weight.detach().double().requires_grad_()
                    rb = ca.mlp.first.bias.detach().double().requires_grad_()
                    pooled = torch.cat((rx.mean(1), rx.std(1, correction=0)), dim=-1)
                    ref = rx * (2. * torch.sigmoid(F.linear(pooled, rw, rb)))[:, None, :]
                    ref[0, 0, 0].backward()
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                        out = checkpoint(ca, x, mask, use_reentrant=False,
                                         preserve_rng_state=True)
                    out[0, 0, 0].backward()
                    tol = .015 if autocast else 3e-6
                    torch.testing.assert_close(out[0, :3], ref[0].detach().to(dtype),
                                               rtol=tol, atol=0.)
                    torch.testing.assert_close(x.grad[0, :3], rx.grad[0].to(dtype),
                                               rtol=tol, atol=0.)
                    torch.testing.assert_close(ca.mlp.first.weight.grad, rw.grad.float(),
                                               rtol=tol, atol=0.)
                    torch.testing.assert_close(ca.mlp.first.bias.grad, rb.grad.float(),
                                               rtol=tol, atol=0.)
                    self.assertNotEqual(x.grad[0, 2, 0].item(), 0.)
                    self.assertEqual(out[~mask].count_nonzero().item(), 0)
                    self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)
                    with torch.no_grad(), torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=autocast):
                        plain = ca(x, mask)
                    torch.testing.assert_close(plain, out, rtol=0., atol=0.)

    def test_pooling_gc_mean_layout_and_higher_order(self):
        # GC's optional unweighted mean uses [B,G,Q,K,C] and counts
        # [B,1,Q,1]. Its earlier edge mask must still block gradients.
        x = torch.tensor([1e30, 1e-30]).expand(2, 3, 2, 4, 2).clone().requires_grad_()
        mask = torch.tensor([[[True, False, True, False], [True]*4],
                             [[False]*4, [False, True, False, False]]])
        count = mask.sum(-1).clamp_min(1)[:, None, :, None].float()
        keep = mask[:, None, :, :, None]
        out = zero_masked_mean(x.masked_fill(~keep, 0), count)
        upstream = torch.tensor([1e20, 1e-25]).expand_as(out)
        ref = x.detach().double().requires_grad_()
        ref_out = ref.masked_fill(~keep, 0).sum(-2) / count.double()
        ref_grad, = torch.autograd.grad(ref_out, ref, upstream.double())
        actual, = torch.autograd.grad(out, x, upstream)
        torch.testing.assert_close(out, ref_out.float(), rtol=2e-6, atol=0.)
        torch.testing.assert_close(actual, ref_grad.float(), rtol=2e-6, atol=0.)

        # Higher-order derivatives at ordinary nonconstant rows; exercise
        # std alone, for which grad_mean is not materialized.
        x = torch.tensor([[[.3, -.5], [.2, .7], [-.8, .1], [.4, -.6]]],
                         requires_grad=True)
        valid = torch.tensor([[True, False, True, True]])
        ref = x.detach().double().requires_grad_()
        direction = torch.tensor([[[.7, .2], [-.1, -.3], [.2, -.6], [.3, .8]]])
        weights = torch.tensor([[.9, -.4]])
        _, sd = masked_mean_std(x, valid)
        rs = ref[:, valid[0]].std(1, correction=0)
        grad, = torch.autograd.grad(sd, x, weights, create_graph=True)
        rg, = torch.autograd.grad(rs, ref, weights.double(), create_graph=True)
        h, = torch.autograd.grad((grad * direction).sum(), x)
        rh, = torch.autograd.grad((rg * direction.double()).sum(), ref)
        torch.testing.assert_close(grad, rg.float(), rtol=3e-6, atol=2e-7)
        torch.testing.assert_close(h, rh.float(), rtol=4e-6, atol=3e-7)

    def test_eca_pooling_vjp_real_gate(self):
        # With zero pooled mean, the ECA gate is exactly one. Its real
        # sigmoid derivative sends a large finite gradient to pooling,
        # although the forward feature units are also large.
        ca = ChannelAttention(1, {"enabled": True, "type": "eca", "kernel_size": 1})
        with torch.no_grad():
            ca.conv.weight.fill_(1.)
        mask = torch.tensor([[True, True, False]])
        x = torch.tensor([[[1e30], [-1e30], [float("nan")]]], requires_grad=True)
        out = ca(x, mask)
        out[0, 0, 0].backward()
        ref = x.detach()[:, :2].double().requires_grad_()
        weight = torch.ones((), dtype=torch.float64, requires_grad=True)
        expected = ref * (2 * torch.sigmoid(ref.mean(1, keepdim=True) * weight))
        expected[0, 0, 0].backward()
        torch.testing.assert_close(out[:, :2], expected.float(), rtol=0., atol=0.)
        torch.testing.assert_close(x.grad[:, :2], ref.grad.float(), rtol=2e-6, atol=0.)
        torch.testing.assert_close(ca.conv.weight.grad, weight.grad.float().reshape_as(ca.conv.weight))
        self.assertEqual(out[0, 2, 0].item(), 0.)
        self.assertEqual(x.grad[0, 2, 0].item(), 0.)

    def test_scaled_masked_token_statistics_and_gradients(self):
        # Double precision is an independent test reference only; production
        # stays FP32, including when the containing model uses BF16 autocast.
        mask = torch.tensor([[False, True, True, True], [False]*4])
        for v in (3e38, 1e20, 1e-30, 1e-40):
            with self.subTest(amplitude=v):
                x = torch.tensor([[[float("nan")]*2, [v, v], [-v, v], [v, v]],
                                  [[float("nan")]*2]*4], requires_grad=True)
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    mean, std = masked_mean_std(x, mask)
                    pooled = masked_mean(x, mask)
                self.assertEqual(mean.dtype, torch.float32)
                self.assertEqual(std.dtype, torch.float32)
                actual = x.detach()[0, 1:].double()
                expected = actual.mean(0).float()
                expected_std = actual.std(0, correction=0).float()
                # Use relative tolerance even for subnormal results.
                torch.testing.assert_close(mean[0], expected, rtol=5e-5, atol=0.)
                torch.testing.assert_close(std[0], expected_std, rtol=5e-5, atol=0.)
                torch.testing.assert_close(pooled, mean, rtol=5e-5, atol=0.)
                self.assertEqual(std[0, 1].item(), 0.)
                self.assertEqual(mean[1].count_nonzero().item(), 0)
                self.assertEqual(std[1].count_nonzero().item(), 0)
                torch.autograd.backward((mean, std),
                                        (torch.full_like(mean, 2.), torch.full_like(std, 2.)))
                expected_grad = torch.full((3, 2), 2/3.)
                expected_grad[:, 0] += torch.tensor([1., -2., 1.]) * (2/(3*math.sqrt(2)))
                torch.testing.assert_close(x.grad[0, 1:], expected_grad, rtol=1e-5, atol=1e-6)
                self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)

        # Real MLP CA: a finite large population std is read by the
        # learned gate. Previously vector_norm overflow made this gate
        # saturate instead of reflecting the configured finite logit.
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        ca = ChannelAttention(1, {**cfg, "type": "mlp", "hidden_dims": []})
        with torch.no_grad():
            ca.mlp.first.weight.copy_(torch.tensor([[0., 1e-20]]))
            ca.mlp.first.bias.zero_()
        x = torch.tensor([[[1e20], [-1e20], [float("nan")]]], requires_grad=True)
        valid = torch.tensor([[True, True, False]])
        y = ca(x, valid)
        expected_gate = 2 * torch.sigmoid(torch.tensor(1.))
        torch.testing.assert_close(y[0, :2], x.detach()[0, :2] * expected_gate)
        self.assertEqual(y[0, 2].item(), 0.)
        (y[0, 0, 0] * 1e-20).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for param in ca.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())

        # Grouped token pooling is used by Geometry EMA, and valid-token
        # gradients must be distributed over the actual count, not capacity.
        x = torch.full((2, 3, 4, 2), 3e38, requires_grad=True)
        mean = masked_mean(x, mask)
        torch.testing.assert_close(mean[0], torch.full((3, 2), 3e38))
        self.assertEqual(mean[1].count_nonzero().item(), 0)
        mean.backward(torch.ones_like(mean))
        torch.testing.assert_close(x.grad[0, :, 1:], torch.full((3, 3, 2), 1/3.))
        self.assertEqual(x.grad[1].count_nonzero().item(), 0)
        self.assertEqual(x.grad[0, :, 0].count_nonzero().item(), 0)

    def test_ca_nonfinite_padding_cannot_contaminate_gate_gradient(self):
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        mask = torch.tensor([[True, True, False], [False, False, False]])
        initial = torch.tensor([[[1., -2.], [3., 4.], [float("nan"), float("inf")]],
                                [[float("nan"), float("inf")]]*3])
        for kind in ("eca", "mlp"):
            with self.subTest(kind=kind):
                torch.manual_seed(13)
                ca = ChannelAttention(2, {**cfg, "type": kind})
                ref = deepcopy(ca)
                x = initial.clone().requires_grad_()
                safe = initial.masked_fill(~mask[..., None], 0).requires_grad_()
                y = ca(x, mask)
                target = ref(safe, mask)
                torch.testing.assert_close(y, target)
                y.sum().backward()
                target.sum().backward()
                torch.testing.assert_close(x.grad, safe.grad)
                for a, b in zip(ca.parameters(), ref.parameters()):
                    self.assertTrue(torch.isfinite(a.grad).all())
                    torch.testing.assert_close(a.grad, b.grad)

    def test_ca_identity_padding_and_zero_variance(self):
        cfg=deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        x=torch.ones(2,4,6,requires_grad=True)
        mask=torch.tensor([[True,True,False,False],[False,False,False,False]])
        eca=ChannelAttention(6,cfg)
        torch.testing.assert_close(eca(x,mask),x.masked_fill(~mask[...,None],0))
        disabled=ChannelAttention(6,{**cfg,"enabled":False})
        self.assertIs(disabled(x,mask),x)
        cfg["type"]="mlp"
        ca=ChannelAttention(6,cfg)
        y=ca(x,mask)
        torch.testing.assert_close(y[0,0],y[0,1])
        self.assertEqual(y[~mask].count_nonzero().item(),0)
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
