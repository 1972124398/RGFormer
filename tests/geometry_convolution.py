"""Small direct-formula tests for the actual GC/CGC modules.

The reference paths materialize full concatenated edges deliberately;
they are independent of production dynamic first-layer decomposition
and chunked geometry statistics, not alternative production backends.
"""
from copy import deepcopy
from contextlib import ExitStack
import math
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
                                  DynamicEdgeMLP, _mask_owned_edges,
                                  _cgc_weighted_messages,
                                  _normalize_gc_weights, _weighted_message_sum)
from rgformer.neighborhood import Neighborhood, ContinuousGeometry, _scale_statistics
from rgformer.geometry import spatial_norm

EPS = 1e-6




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
    def test_native_population_statistics_and_empty_rows(self):
        # Independent reference uses only the selected real coordinates.
        # Include a non-axis-aligned cloud, a singleton, coincident points,
        # a thin but ordinary cloud, and an entirely empty neighborhood.
        coords = torch.tensor([
            [[.3, -.2, .5], [-.7, .4, .1], [.1, .8, -.4], [.4, -.1, .2]],
            [[.2, .3, -.6], [0., 0., 0.], [0., 0., 0.], [0., 0., 0.]],
            [[0., 0., 0.], [0., 0., 0.], [0., 0., 0.], [0., 0., 0.]],
            [[.6, -.5, .125], [.601, 0., .125], [.599, .5, .125], [0., 0., 0.]],
            [[0., 0., 0.], [0., 0., 0.], [0., 0., 0.], [0., 0., 0.]],
        ])
        valid = torch.tensor([[1, 1, 0, 1], [0, 1, 0, 0], [1, 1, 1, 0],
                              [1, 1, 1, 0], [0, 0, 0, 0]], dtype=torch.bool)
        # Use a nonzero singleton and invalid, nonfinite padding/edges.
        coords[1, 1] = torch.tensor([.2, .3, -.6])
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            m = valid.to(device)
            delta = coords.to(device).masked_fill(~m[..., None], float("nan"))
            distance = spatial_norm(coords.to(device)).masked_fill(~m, float("inf"))
            for eigenvalues in (False, True):
                with self.subTest(device=device, eigenvalues=eigenvalues):
                    with torch.autocast(device_type=device, enabled=False):
                        rms, stats = _scale_statistics(delta[None], distance[None],
                                                       m[None], 7, eigenvalues)
                    self.assertEqual(stats.dtype, torch.float32)
                    self.assertEqual(stats.shape, (1, 5, 15 if eigenvalues else 12))
                    self.assertTrue(stats.isfinite().all())
                    for i in range(len(coords)):
                        real = coords[i][valid[i]].double()
                        if not len(real):
                            self.assertEqual(stats[0, i].count_nonzero().item(), 0)
                            torch.testing.assert_close(rms[0, i], rms.new_tensor([EPS]))
                            continue
                        r = real.square().sum(-1).mean().sqrt().clamp_min(EPS)
                        normalized = real / r
                        mean = normalized.mean(0)
                        c = normalized - mean
                        cov = c.T @ c / len(real)
                        expected = torch.cat((torch.tensor([len(real)/7], dtype=torch.float64),
                                              r[None], mean, torch.stack((
                                                  cov[0,0], cov[1,1], cov[2,2],
                                                  cov[0,1], cov[0,2], cov[1,2], cov.trace()))))
                        if eigenvalues:
                            expected = torch.cat((expected, torch.linalg.eigvalsh(cov)))
                        torch.testing.assert_close(rms[0, i], r[None].float().to(device))
                        torch.testing.assert_close(stats[0, i], expected.float().to(device),
                                                   atol=3e-7, rtol=5e-6)
                    self.assertEqual(stats[0, 1, 5:12].count_nonzero().item(), 0)
                    self.assertEqual(stats[0, 2, 2:12].count_nonzero().item(), 0)
                    self.assertGreater(stats[0, 3, 5].item(), 0.)

    def test_native_statistics_first_gradients_ignore_invalid_edges(self):
        # The production observation statistics are static. Check the
        # direct formula's ordinary gradients as well as zero RMS rows.
        delta = torch.tensor([[[[.3, .4, -.2], [float("nan"), 0., 0.],
                                [-.2, .5, .6]], [[0., 0., 0.], [0., 0., 0.],
                                [float("nan"), 0., 0.]]]], requires_grad=True)
        mask = torch.tensor([[[True, False, True], [True, True, False]]])
        distance = spatial_norm(delta.masked_fill(~mask[..., None], 0))
        rms, stats = _scale_statistics(delta, distance, mask, 3, False)
        self.assertTrue(stats.isfinite().all())
        actual, = torch.autograd.grad(stats.square().sum() + rms.sum(), delta)
        self.assertTrue(actual.isfinite().all())
        self.assertEqual(actual[~mask].count_nonzero().item(), 0)
        selected = delta.detach()[0, 0, mask[0, 0]].clone().requires_grad_()
        r = selected.square().sum(-1).mean().sqrt()
        q = selected / r
        mean = q.mean(0)
        c = q - mean
        cov = c.T @ c / len(selected)
        expected = (r.square() + mean.square().sum() + cov[0,0].square()
                    + cov[1,1].square() + cov[2,2].square()
                    + cov[0,1].square() + cov[0,2].square() + cov[1,2].square()
                    + cov.trace().square() + r)
        grad, = torch.autograd.grad(expected, selected)
        torch.testing.assert_close(actual[0, 0, mask[0, 0]], grad,
                                   atol=5e-7, rtol=5e-6)
        self.assertEqual(actual[0, 1].count_nonzero().item(), 0)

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
                            [[0., 0., 0.], [1e-6, 0., 0.],
                             [3e-6, 0., 0.], [7e-6, 0., 0.]], device=device)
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

    def test_native_knn_prefix_masks_and_relative_geometry(self):
        # Native direct topk is the reference, including ordinary ties.
        # Distinct records at coincident coordinates remain independent.
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            source = torch.tensor([
                [[0.,0.,0.], [1.,0.,0.], [1.,0.,0.], [0.,2.,0.],
                 [0.,0.,4.], [float("nan"),0.,0.]],
                [[-2.,0.,0.], [3.,0.,0.], [0.,0.,0.], [0.,0.,0.],
                 [0.,0.,0.], [float("nan"),0.,0.]],
                [[float("nan"),0.,0.]] * 6], device=device)
            sm = torch.tensor([[1,1,1,1,1,0],[1,1,0,0,0,0],[0]*6],
                              dtype=torch.bool, device=device)
            query = torch.tensor([[[0.,0.,0.],[0.,1.,0.],[float("nan"),0.,0.]],
                                  [[-1.,0.,0.],[2.,0.,0.],[float("nan"),0.,0.]],
                                  [[0.,0.,0.]] * 3], device=device)
            qm = torch.tensor([[1,1,0],[1,1,0],[1,1,0]],
                              dtype=torch.bool, device=device)
            ids = torch.zeros_like(qm, dtype=torch.long)
            clean_s = source.masked_fill(~sm[..., None], 0)
            clean_q = query.masked_fill(~qm[..., None], 0)
            reference = torch.cdist(clean_q, clean_s,
                                    compute_mode="donot_use_mm_for_euclid_dist")
            reference.masked_fill_(~sm[:, None, :], torch.inf)
            for chunk in (1, 2, 8):
                with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                    enabled=(device == "cpu" and chunk == 2)):
                    g = Neighborhood(source, sm, query, qm, ids,
                                     max_neighbors=8, query_chunk=chunk)
                    expected_d, _ = reference.topk(6, largest=False, sorted=True)
                    expected_valid = torch.isfinite(expected_d) & qm[..., None]
                    torch.testing.assert_close(g.distances,
                        expected_d.masked_fill(~expected_valid, 0), rtol=0., atol=0.)
                    self.assertEqual(g.distances.dtype, torch.float32)
                    self.assertTrue(torch.equal(g.valid, expected_valid))
                    self.assertEqual(g.indices[~g.valid].count_nonzero().item(), 0)
                    self.assertEqual(set(g.indices[0, 0, :3].tolist()), {0,1,2})
                    for k in (1, 3, 8):
                        idx, delta, d, valid = g.raw_edges(0, 3, k)
                        length = min(k, 6)
                        self.assertTrue(torch.equal(idx, g.indices[..., :length]))
                        batch = torch.arange(clean_s.shape[0], device=device)[:, None, None]
                        expected_delta = (clean_s[batch, idx] -
                                          clean_q[..., None, :]).masked_fill(
                                              ~valid[..., None], 0)
                        torch.testing.assert_close(delta, expected_delta)
                        torch.testing.assert_close(d, expected_delta.norm(dim=-1))
                        self.assertEqual(d[~valid].count_nonzero().item(), 0)

    def test_direct_rounded_cutoff_uses_native_topk(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            source = torch.tensor([[[0.,0.,0.], [1.,2**-12,0.],
                                    [1.,2**-13,0.], [1.,0.,0.],
                                    [1.,2**-14,0.], [2.,0.,0.]]], device=device)
            mask = torch.ones(1, 6, dtype=torch.bool, device=device)
            query = source[:, :1]
            ids = torch.zeros(1, 1, dtype=torch.long, device=device)
            d = torch.cdist(query, source,
                            compute_mode="donot_use_mm_for_euclid_dist")
            for k in (2, 4, 6):
                expected_d, expected_idx = d.topk(k, largest=False, sorted=True)
                g = Neighborhood(source, mask, query, mask[:, :1], ids,
                                 max_neighbors=k, query_chunk=1)
                torch.testing.assert_close(g.distances, expected_d, rtol=0., atol=0.)
                self.assertTrue(torch.equal(g.indices, expected_idx))
                _, delta, physical, _ = g.raw_edges(0, 1)
                torch.testing.assert_close(delta[0, 0],
                    source[0, expected_idx[0, 0]] - query[0, 0])
                torch.testing.assert_close(physical, delta.norm(dim=-1))

    def test_auto_query_threshold_and_tail_keep_near_identity(self):
        # With a small source, auto selects MM for the 26-row block but
        # direct for its tail. Normal near-coincident identities must survive
        # both, including a genuine zero and a distinct nearby source.
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            source = torch.tensor([[[.75,.75,.75],[.75001,.75,.75],
                                    [.75003,.75,.75],[.80,.75,.75]]], device=device)
            q = source[:, :1].expand(1, 29, 3).clone()
            q[:, 1::2, 0] = .750013
            sm = torch.ones(1, 4, dtype=torch.bool, device=device)
            qm = torch.ones(1, 29, dtype=torch.bool, device=device)
            ids = torch.zeros_like(qm, dtype=torch.long)
            reference = Neighborhood(source, sm, q, qm, ids, max_neighbors=2,
                                     query_chunk=1, distance_mode="direct")
            for chunk in (1, 26, 64):
                g = Neighborhood(source, sm, q, qm, ids, max_neighbors=2,
                                 query_chunk=chunk, distance_mode="auto")
                self.assertTrue(torch.equal(g.indices, reference.indices))
                torch.testing.assert_close(g.distances, reference.distances,
                                           rtol=2e-6, atol=0.)

    def test_knn_modes_and_gc_on_normalized_geometry(self):
        """Real identities, radii and gradients across KNN modes and masks."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for mode in ("direct", "mm", "auto"):
                with self.subTest(device=device, mode=mode):
                    n = 30 if mode == "auto" else 5
                    src = torch.full((2, n, 3), float("nan"), device=device)
                    src[0, :4] = torch.tensor(
                        [[1., 0., 0.], [1., .125, 0.],
                         [1., .375, .125], [1., .875, -.125]], device=device)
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
                        # The actual learned GC consumes the selected geometry.
                        gc.zero_grad(set_to_none=True)
                        x.grad = None
                        with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                            enabled=(device == "cpu" and chunk == 1)):
                            y = gc(x, g, message_chunk=chunk)
                        self.assertTrue(y.isfinite().all())
                        self.assertEqual(y[~qm].count_nonzero().item(), 0)
                        y.float().square().sum().backward()
                        self.assertTrue(x.grad.isfinite().all())
                        self.assertEqual(x.grad[~sm].count_nonzero().item(), 0)
                        for parameter in gc.parameters():
                            if parameter.grad is not None:
                                self.assertTrue(parameter.grad.isfinite().all())

                    # Invalid and overflowing distances cannot be hidden
                    # by a smaller requested K; invalid padding is ignored.
                    small = torch.zeros((1, n, 3), device=device)
                    mask = torch.zeros((1, n), dtype=torch.bool, device=device)
                    mask[:, :2] = True
                    q0 = small[:, :1].clone()
                    args = (mask, q0, mask[:, :1], ids[:1, :1])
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
        again = g.prepare([2,8],radius_factor=1,use_eigenvalues=True,message_chunk=2)
        for first, second in zip(p.scales, again.scales):
            self.assertIs(first, second)
            torch.testing.assert_close(first.count, first.mask.sum(-1, keepdim=True))
            self.assertTrue(torch.equal(first.valid, first.mask.any(-1)))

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
            for key in ("radius", "mask", "rms", "stats", "count"):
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
        xyz = torch.tensor([[[0.,0.,0.],[1.,0.,0.]]])
        mask = torch.ones(1,2,dtype=torch.bool)
        # An ordinary real pair is valid; errors must not be treated as padding.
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
                distance = spatial_norm(delta)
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


    def test_native_edge_messages_values_and_first_gradients(self):
        # Both convolutions share this exact message module. Compare it
        # against the direct unfused expression, with grouped endpoints,
        # GC's rejected/empty rows and CGC's broadcast all-pairs bank.
        torch.manual_seed(392)
        for continuous in (False, True):
            for bf16 in (False, True):
                for hidden in ([], [7, 5]):
                    with self.subTest(continuous=continuous, bf16=bf16, hidden=hidden):
                        cfg = gc_config(bottleneck_dim=3, kernel_hidden_dims=hidden,
                                        position_hidden_dims=hidden, dropout=0.)
                        module = (ContinuousGeometryConvolution(3, 3, [.5], cfg, [])
                                  if continuous else GeometryConvolution(3, 3, [4], cfg))
                        scale = module.scales[0]
                        reference = deepcopy(scale)
                        center = torch.randn(2, 3, 3, 3)
                        neighbor = torch.randn(2, 3, 1 if continuous else 3, 4, 3)
                        eta = torch.randn(2, 3, 4, 5)
                        valid = None if continuous else torch.tensor([
                            [[True, False, True, False],
                             [False, False, False, False],
                             [True, True, False, True]],
                            [[False, False, False, False]] * 3])
                        if valid is not None:
                            # Rejected coordinates and features must not poison
                            # valid kernel/position parameter or endpoint gradients.
                            eta.masked_fill_(~valid[..., None], float("nan"))
                            neighbor.masked_fill_(~valid[:, None, ..., None], float("inf"))
                            center.masked_fill_(~valid.any(-1)[:, None, :, None], float("nan"))
                        actual_inputs = [t.requires_grad_() for t in (center, neighbor, eta)]
                        ref_inputs = [t.detach().clone().requires_grad_() for t in actual_inputs]
                        c, n, e = ref_inputs
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                            actual = scale.message(*actual_inputs, valid=valid)
                            clean_eta = e if valid is None else e.masked_fill(~valid[..., None], 0.)
                            raw_kernel = reference.kernel(clean_eta)
                            raw_position = reference.position(clean_eta)
                        # Learned affines obey feature autocast; tanh, differences,
                        # multiply and addition use FP32 regardless of that dtype.
                        self.assertEqual(raw_kernel.dtype,
                                         torch.bfloat16 if bf16 else torch.float32)
                        if valid is None:
                            delta = n.float() - c.float().unsqueeze(-2)
                            expected = (raw_kernel.float().tanh()[:, None] * delta
                                        + raw_position.float()[:, None])
                        else:
                            mask = valid[:, None, ..., None]
                            delta = (n.float().masked_fill(~mask, 0.)
                                     - c.float().unsqueeze(-2).masked_fill(~mask, 0.))
                            expected = (raw_kernel.float().tanh()[:, None] * delta
                                        + raw_position.float()[:, None]).masked_fill(~mask, 0.)
                            self.assertEqual(actual.masked_select(~mask).count_nonzero().item(), 0)
                        self.assertEqual(actual.dtype, torch.float32)
                        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=3e-7)
                        upstream = torch.randn_like(actual)
                        params = (*scale.kernel.parameters(), *scale.position.parameters())
                        ref_params = (*reference.kernel.parameters(), *reference.position.parameters())
                        grads = torch.autograd.grad(actual, (*actual_inputs, *params), upstream)
                        targets = torch.autograd.grad(expected, (*ref_inputs, *ref_params), upstream)
                        for grad, target in zip(grads, targets):
                            self.assertTrue(grad.isfinite().all())
                            torch.testing.assert_close(
                                grad, target, rtol=.03 if bf16 else 2e-5,
                                atol=.015 if bf16 else 2e-6)
                        for grad in grads[3:]:
                            self.assertGreater(grad.abs().sum().item(), 0.)
                        if valid is not None:
                            self.assertEqual(grads[0].masked_select(
                                ~valid.any(-1)[:, None, :, None]).count_nonzero().item(), 0)
                            self.assertEqual(grads[1].masked_select(
                                ~valid[:, None, ..., None]).count_nonzero().item(), 0)
                            self.assertEqual(grads[2].masked_select(
                                ~valid[..., None]).count_nonzero().item(), 0)

    def test_native_edge_message_nonfinite_valid_difference_is_visible(self):
        # No exceptional endpoint repair or hidden finite replacement.
        # Rejected differences still have the ordinary zero-mask semantics.
        scale = GeometryConvolution(1, 1, [2], gc_config(
            bottleneck_dim=1, kernel_hidden_dims=[], position_hidden_dims=[]
        )).scales[0]
        with torch.no_grad():
            scale.kernel.last.weight.zero_()
            scale.kernel.last.bias.fill_(1.)
            scale.position.last.weight.zero_()
            scale.position.last.bias.fill_(.25)
        center = torch.tensor([[[[float("-inf")], [1.]]]])
        neighbor = torch.tensor([[[[[2.], [float("nan")]],
                                   [[float("inf")], [2.]]]]])
        eta = torch.zeros(1, 2, 2, 5)
        valid = torch.tensor([[[True, False], [False, True]]])
        result = scale.message(center, neighbor, eta, valid=valid)
        self.assertTrue(torch.isposinf(result[0, 0, 0, 0, 0]))
        self.assertEqual(result[0, 0, 0, 1, 0].item(), 0.)
        self.assertEqual(result[0, 0, 1, 0, 0].item(), 0.)
        torch.testing.assert_close(result[0, 0, 1, 1, 0],
                                   torch.tanh(torch.tensor(1.)) + .25)

    def test_dynamic_affine_split_matches_concatenated_fp32(self):
        # Independent direct [v_i, v_j-v_i, eta] formula. Test both
        # per-query gathered neighbors (GC) and shared all-pairs keys (CGC).
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for hidden in ([], [6], [6, 4]):
                for continuous in (False, True):
                    with self.subTest(device=device, hidden=hidden, continuous=continuous):
                        torch.manual_seed(391)
                        edge = DynamicEdgeMLP(3, hidden, act="gelu", dropout=0.).to(device)
                        reference = deepcopy(edge)
                        v = torch.randn(2, 2, 5, 3, device=device, requires_grad=True)
                        v_ref = v.detach().clone().requires_grad_()
                        ids = torch.tensor([[0, 3, 2], [2, 0, 4]], device=device)
                        keys = torch.tensor([[[0, 2, 1, 4], [3, 2, 2, 4], [1, 2, 0, 3]],
                                             [[1, 2, 3, 0], [0, 3, 1, 4], [2, 4, 0, 3]]],
                                            device=device)
                        batch = torch.arange(2, device=device)[:, None]
                        k = 5 if continuous else keys.shape[-1]
                        valid = (None if continuous else torch.tensor(
                            [[[True, False, True, True], [False]*4, [True]*4],
                             [[True]*4, [True, False, False, True], [False]*4]],
                            device=device)[:, None])
                        # The neighborhood supplies a descriptor with invalid rows zeroed.
                        eta = torch.randn(2, 3, k, 5, device=device)
                        if valid is not None:
                            eta = eta.masked_fill(~valid[:, 0, ..., None], 0)
                        eta.requires_grad_()
                        eta_ref = eta.detach().clone().requires_grad_()

                        def centers(bank):
                            return bank.transpose(1, 2)[batch, ids].transpose(1, 2)[..., None, :]

                        def neighbors(bank):
                            if continuous:
                                return bank[:, :, None, :, :]
                            return bank.transpose(1, 2)[batch[..., None], keys].movedim(-2, 1)

                        left, right = edge.project_points(v)
                        actual = edge.from_projections(centers(left), neighbors(right),
                                                       eta, valid=valid)
                        delta = neighbors(v_ref) - centers(v_ref)
                        direct = torch.cat((centers(v_ref).expand_as(delta), delta,
                                            eta_ref[:, None].expand(-1, 2, -1, -1, -1)), -1)
                        expected = reference.mlp(direct, valid=valid).squeeze(-1)
                        self.assertEqual(actual.dtype, torch.float32)
                        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
                        upstream = torch.randn_like(actual) / actual.numel()
                        grads = torch.autograd.grad((actual * upstream).sum(),
                                                    (v, eta, *edge.parameters()))
                        target = torch.autograd.grad((expected * upstream).sum(),
                                                     (v_ref, eta_ref, *reference.parameters()))
                        for g, ref in zip(grads, target):
                            torch.testing.assert_close(g, ref, rtol=3e-5, atol=2e-7)
                        if valid is not None:
                            self.assertEqual(actual.masked_select(~valid).count_nonzero().item(), 0)
                            self.assertEqual(grads[1][~valid[:, 0]].count_nonzero().item(), 0)

    def test_dynamic_affine_bf16_projection_fp32_sum_and_gradient(self):
        # Direct concat in FP32 is a mathematical reference, not a claim
        # that the three independently rounded BF16 projections are bitwise
        # equal to a single fused projection. Empty hidden lists have FP32 output.
        devices = ["cpu"]
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            devices.append("cuda")
        for device in devices:
            for hidden in ([], [8, 4]):
                with self.subTest(device=device, hidden=hidden):
                    torch.manual_seed(392)
                    edge = DynamicEdgeMLP(4, hidden, act="silu", dropout=0.).to(device)
                    reference = deepcopy(edge)
                    v = (torch.randn(2, 3, 5, 4, device=device) * .5).requires_grad_()
                    eta = (torch.randn(2, 5, 5, 5, device=device) * .5).requires_grad_()
                    v_ref = v.detach().clone().requires_grad_()
                    eta_ref = eta.detach().clone().requires_grad_()
                    with torch.autocast(device, dtype=torch.bfloat16):
                        left, right = edge.project_points(v)
                        self.assertEqual(left.dtype, torch.bfloat16)
                        self.assertEqual(right.dtype, torch.bfloat16)
                        actual = edge.from_projections(left[..., None, :],
                                                       right[:, :, None], eta)
                        # The specified three low-precision projections,
                        # followed by FP32 sum and exactly one FP32 bias.
                        w1, w2, w3 = edge.mlp.first.weight.detach().split((4, 4, 5), 1)
                        with torch.autocast(device, enabled=False):
                            wdiff = w1 - w2
                        a = F.linear(v.detach(), wdiff)
                        b = F.linear(v.detach(), w2)
                        c = F.linear(eta.detach(), w3)
                        self.assertEqual(c.dtype, torch.bfloat16)
                        first = (a.float()[..., None, :] + b.float()[:, :, None]
                                 + c.float()[:, None] + edge.mlp.first.bias.detach())
                        prescribed = edge.mlp.after_first(first).squeeze(-1)
                    self.assertEqual(actual.dtype, torch.bfloat16 if hidden else torch.float32)
                    torch.testing.assert_close(actual, prescribed)
                    center = v_ref[..., None, :]
                    delta = v_ref[:, :, None] - center
                    direct = torch.cat((center.expand_as(delta), delta,
                                        eta_ref[:, None].expand(-1, 3, -1, -1, -1)), -1)
                    expected = reference.mlp(direct).squeeze(-1)
                    torch.testing.assert_close(actual.float(), expected, rtol=.03, atol=.008)
                    upstream = torch.randn_like(expected) / expected.numel()
                    grads = torch.autograd.grad((actual.float()*upstream).sum(),
                                                (v, eta, *edge.parameters()))
                    target = torch.autograd.grad((expected*upstream).sum(),
                                                 (v_ref, eta_ref, *reference.parameters()))
                    for grad, ref in zip(grads, target):
                        self.assertTrue(grad.isfinite().all())
                        # Ordinary BF16 rounding in forward and backward.
                        torch.testing.assert_close(grad, ref, rtol=.06, atol=5e-4)

    def test_dynamic_affine_source_projection_reused_by_chunks(self):
        # Both actual convolutions retain two point-bank projections per
        # scale and share them across query blocks, including GC replay.
        torch.manual_seed(393)
        xyz = torch.randn(1, 5, 3)
        mask = torch.ones(1, 5, dtype=torch.bool)
        for continuous in (False, True):
            with self.subTest(continuous=continuous):
                cfg = gc_config(dropout=.1, weight_hidden_dims=[5, 4])
                model = (ContinuousGeometryConvolution(4, 6, [.5, 1.], cfg, [5, 4])
                         if continuous else GeometryConvolution(4, 6, [2, 5], cfg))
                x = torch.randn(1, 2, 5, 4, requires_grad=True)
                geo = (ContinuousGeometry(xyz) if continuous else
                       Neighborhood.same_set(xyz, mask, max_neighbors=5, query_chunk=2))
                with ExitStack() as stack:
                    banks = [stack.enter_context(patch.object(
                        scale.weight, "project_points", wraps=scale.weight.project_points))
                             for scale in model.scales]
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        out = (model(x, geo, message_chunk=2) if continuous else
                               model(x, geo, message_chunk=2, checkpoint_chunks=True))
                    out.float().square().mean().backward()
                    for bank in banks:
                        self.assertEqual(bank.call_count, 1)
                        self.assertEqual(tuple(bank.call_args.args[0].shape), (1, 2, 5, 3))
                self.assertTrue(x.grad.isfinite().all())
                for scale in model.scales:
                    grad = scale.weight.mlp.first.weight.grad
                    self.assertTrue(grad.isfinite().all())
                    self.assertGreater(grad.abs().sum().item(), 0.)

    def test_native_gc_weights_grouped_duplicates_single_and_empty(self):
        # Duplicate coordinates keep independent feature identities.
        # The small real batch contains two, one and no real source points.
        torch.manual_seed(393)
        xyz = torch.zeros(3, 3, 3)
        sm = torch.tensor([[True, True, False],
                           [True, False, False],
                           [False, False, False]])
        xyz[~sm] = float("nan")
        am = torch.tensor([[True, True], [True, False], [False, False]])
        ids = torch.tensor([[0, 1], [0, 0], [0, 0]])
        dst = xyz[torch.arange(3)[:, None], ids].masked_fill(
            ~am[..., None], float("nan"))
        args = (xyz, sm, dst, am, ids)
        base = torch.randn(3, 2, 3, 2).masked_fill(
            ~sm[:, None, :, None], float("nan"))
        cfg = gc_config(bottleneck_dim=2, include_unweighted_mean=False,
                        use_eigenvalues=False, radius_factor=2.)
        original = GeometryConvolution(2, 3, [3], cfg).eval()
        ref = deepcopy(original).double()
        xr = base.double().requires_grad_()
        ar = (xyz.double(), sm, dst.double(), am, ids)
        expected = torch.stack([direct_gc(ref, xr[:, g], ar)
                                for g in range(2)], dim=1)
        upstream = torch.randn_like(expected)
        (expected * upstream).sum().backward()
        for bf16 in (False, True):
            for chunk, replay in ((1, False), (2, True)):
                with self.subTest(bf16=bf16, chunk=chunk, replay=replay):
                    model = deepcopy(original)
                    x = base.clone().requires_grad_()
                    geo = geometry(args, 3, 1)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        actual = model(x, geo, message_chunk=chunk,
                                       checkpoint_chunks=replay)
                    actual.backward(upstream.to(actual.dtype))
                    rtol, atol = (.07, .012) if bf16 else (3e-5, 3e-6)
                    torch.testing.assert_close(actual.float(), expected.float(),
                                               rtol=rtol, atol=atol)
                    torch.testing.assert_close(x.grad, xr.grad.float(),
                                               rtol=rtol, atol=atol)
                    for p, q in zip(model.parameters(), ref.parameters()):
                        self.assertIsNotNone(p.grad)
                        self.assertIsNotNone(q.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())
                        torch.testing.assert_close(p.grad, q.grad.float(),
                                                   rtol=rtol, atol=atol)
                    self.assertGreater(model.scales[0].weight.mlp.first.weight.grad
                                       .abs().max().item(), 0.)
                    self.assertEqual(actual.masked_select(
                        ~am[:, None, :, None]).count_nonzero().item(), 0)
                    self.assertEqual(x.grad.masked_select(
                        ~sm[:, None, :, None]).count_nonzero().item(), 0)

    def test_native_gc_zero_learned_weights_keep_center_and_optional_mean(self):
        # A valid scale with zero sigmoid weights is not an empty scale.
        # Its normalized aggregate is zero; the optional unweighted mean
        # and center feature still reach the original output projection.
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        use_eigenvalues=False, include_unweighted_mean=True)
        model = GeometryConvolution(1, 3, [3], cfg).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.source.weight.fill_(1.)
            model.scales[0].kernel.last.bias.fill_(.5)
            model.scales[0].position.last.bias.fill_(.2)
            model.scales[0].weight.mlp.last.bias.fill_(-1000.)
            model.out.weight[0, 0] = 1.
            model.out.weight[1, 1] = 1.
            model.out.weight[2, 3] = 1.
        xyz = torch.zeros(1, 3, 3)
        mask = torch.tensor([[True, True, False]])
        geo = Neighborhood.same_set(xyz, mask, max_neighbors=3, query_chunk=1)
        x = torch.tensor([[[.25], [.75], [float("nan")]]], requires_grad=True)
        actual = model(x, geo, message_chunk=1, checkpoint_chunks=True)
        expected = torch.tensor([[[.25, 0., .2 + .25 * math.tanh(.5)],
                                  [.75, 0., .2 - .25 * math.tanh(.5)],
                                  [0., 0., 0.]]])
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
        actual.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[[1.], [1.], [0.]]]))
        self.assertEqual(model.scales[0].weight.mlp.last.bias.grad.item(), 0.)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_gc_learned_edge_weight_gradients(self):
        # Two distinct real neighbors contribute different messages.
        # Ordinary learned logits preserve live edge-weight gradients.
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
            scale.weight.mlp.last.bias.fill_(2.)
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

    def test_geometry_kernel_gc_and_cgc_gradients(self):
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
            for bias in (2., -2.):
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
                            # CGC has an epsilon-sized descriptor: its near-zero
                            # gradient is compared at a small absolute tolerance.
                            torch.testing.assert_close(param.grad, other.grad.float(),
                                                       rtol=5e-5, atol=1e-8, msg=name)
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

    def test_native_gc_multiscale_fusion_partial_and_empty_rows(self):
        torch.manual_seed(394)
        # Cross-set fixture: one anchor has no neighbor in any radius but
        # has a real mapped center. Another has only some valid scales.
        xyz = torch.zeros(2, 6, 3)
        xyz[0, :, 0] = torch.tensor([0., .25, .75, 1.5, 3., 0.])
        sm = torch.tensor([[True]*5+[False], [False]*6])
        xyz[~sm] = float("nan")
        dst = torch.zeros(2, 4, 3)
        dst[0, :, 0] = torch.tensor([.0625, .875, 10., 0.])
        am = torch.tensor([[True, True, True, False], [True, False, False, False]])
        dst[~am] = float("nan")
        ids = torch.tensor([[0, 2, 3, 0], [0, 0, 0, 0]])
        args = xyz, sm, dst, am, ids
        base = torch.randn(2, 2, 6, 3).masked_fill(~sm[:, None, :, None], float("nan"))
        upstream = torch.randn(2, 2, 4, 4)

        for optional_mean in (False, True):
            cfg = gc_config(radius_factor=.75, bottleneck_dim=3,
                            include_unweighted_mean=optional_mean,
                            use_eigenvalues=optional_mean)
            original = GeometryConvolution(3, 4, [1, 3, 7, 3], cfg).eval()
            ref = deepcopy(original).double()
            xr = base.double().requires_grad_()
            expected = torch.stack([direct_gc(ref, xr[:, g], (
                xyz.double(), sm, dst.double(), am, ids)) for g in range(2)], dim=1)
            expected.backward(upstream.double())
            for bf16 in (False, True):
                for chunk, replay in ((1, False), (3, True)):
                    with self.subTest(mean=optional_mean, bf16=bf16, chunk=chunk):
                        model = deepcopy(original)
                        x = base.clone().requires_grad_()
                        geo = Neighborhood(*args, max_neighbors=7, query_chunk=2,
                                           cache_static_messages=True)
                        prepared = model.prepare(geo, chunk)
                        self.assertIs(prepared.scales[1], prepared.scales[3])
                        self.assertIsNot(model.scales[1].kernel.first.weight,
                                         model.scales[3].kernel.first.weight)
                        valid = torch.stack([s.valid for s in prepared.scales], -1)
                        self.assertTrue(valid[0, 1].any())
                        self.assertFalse(valid[0, 1].all())
                        self.assertFalse(valid[0, 2].any())
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                            actual = model(x, geo, message_chunk=chunk,
                                           checkpoint_chunks=replay)
                            center = model.source(x[0, :, 3])
                            empty_parts = [center] + [torch.zeros_like(center)] * (
                                3 if optional_mean else 2)
                            empty = model.out(torch.cat(empty_parts, dim=-1))
                        # Independent Linear batch shapes can round differently.
                        torch.testing.assert_close(actual[0, :, 2], empty,
                                                   rtol=2e-6, atol=2e-7)
                        # An empty anchor must not train gate, stats or
                        # scale branches through their biases or safe indices.
                        empty_params = tuple(model.scale_gate.parameters()) + tuple(
                            model.statistics.parameters()) + tuple(model.scales.parameters())
                        grads = torch.autograd.grad(actual[0, :, 2].float().sum(), empty_params,
                                                    retain_graph=True, allow_unused=True)
                        for grad in grads:
                            self.assertTrue(grad is None or grad.count_nonzero().item() == 0)
                        actual.backward(upstream.to(actual.dtype))
                        rtol, atol = (.09, .025) if bf16 else (8e-5, 8e-6)
                        torch.testing.assert_close(actual.float(), expected.float(),
                                                   rtol=rtol, atol=atol)
                        torch.testing.assert_close(x.grad, xr.grad.float(), rtol=rtol, atol=atol)
                        for (name, p), q in zip(model.named_parameters(), ref.parameters()):
                            self.assertIsNotNone(p.grad, name)
                            self.assertTrue(torch.isfinite(p.grad).all(), name)
                            torch.testing.assert_close(p.grad, q.grad.float(), rtol=rtol,
                                                       atol=atol, msg=name)
                        self.assertGreater(model.scale_gate.last.weight.grad.abs().sum().item(), 0.)
                        self.assertGreater(model.statistics.last.weight.grad.abs().sum().item(), 0.)
                        self.assertEqual(actual.masked_select(
                            ~am[:, None, :, None]).count_nonzero().item(), 0)
                        self.assertEqual(x.grad.masked_select(
                            ~sm[:, None, :, None]).count_nonzero().item(), 0)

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

    def test_gc_unweighted_mean_signed_messages_and_gradients(self):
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
            t = .125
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


    def test_continuous_geometry_native_distances_and_reference_gradients(self):
        u = torch.tensor([[[0., 0., 0.], [.3, -.4, .2],
                           [.3, -.4, .2], [-.2, .7, .4]]], requires_grad=True)
        ref = u.detach().double().requires_grad_()
        geometry = ContinuousGeometry(u)
        scales = (.5, 1.5)
        terms, expected_terms = [], []
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for start, end in ((0, 2), (2, 4)):
                delta = ref[:, None, :, :] - ref[:, start:end, None, :]
                distance = torch.linalg.vector_norm(delta, dim=-1)
                for radius, (eta, d2) in zip(scales,
                            geometry.iter_scale_geometry(start, end, scales)):
                    relative = delta / radius
                    expected_d2 = relative.square().sum(-1)
                    self.assertEqual(eta.dtype, torch.float32)
                    self.assertEqual(d2.dtype, torch.float32)
                    torch.testing.assert_close(eta[..., :3], relative.float(),
                                               rtol=2e-6, atol=1e-7)
                    torch.testing.assert_close(eta[..., 3], (distance/radius).float(),
                                               rtol=2e-6, atol=1e-7)
                    torch.testing.assert_close(
                        eta[..., 4], torch.full_like(d2, math.log(radius + EPS)),
                        rtol=2e-6, atol=1e-7)
                    torch.testing.assert_close(d2, expected_d2.float(),
                                               rtol=2e-6, atol=1e-7)
                    self.assertTrue((eta[..., 3][distance == 0] == 0).all())
                    self.assertTrue((d2[distance == 0] == 0).all())
                    weights = torch.linspace(-.7, .9, d2.numel()).reshape_as(d2)
                    terms.append(((eta[..., 3] - .4*d2) * weights).sum())
                    expected_terms.append(((distance/radius - .4*expected_d2)
                                           * weights.double()).sum())
        got, = torch.autograd.grad(sum(terms), u)
        want, = torch.autograd.grad(sum(expected_terms), ref)
        self.assertTrue(torch.isfinite(got).all())
        self.assertGreater(got.abs().sum().item(), 0.)
        torch.testing.assert_close(got, want.float(), rtol=3e-6, atol=3e-7)
        torch.testing.assert_close(got.sum(1), torch.zeros_like(got[:, 0]),
                                   rtol=0., atol=2e-6)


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


    def test_cgc_saturated_distance_kernel_reference_gradient(self):
        # A remote edge relative to the kernel width has a saturated
        # radial softmax even with ordinary finite FP32 coordinates.
        # Nearby and coincident edges must still retain finite live gradients.
        torch.manual_seed(41)
        cfg = gc_config(bottleneck_dim=2, kernel_hidden_dims=[],
                        position_hidden_dims=[], scale_gate_hidden_dims=[],
                        activation="identity", dropout=0.)
        for radius, far in ((.1, 4.), (.02, 1.)):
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
        # Check BF16 autocast and checkpoint replay for a saturated
        # remote edge and a live nearby pair using finite native geometry.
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
        positions = torch.tensor([[[0.,0.,0.],[.6,.2,0.],[32.,0.,0.]]])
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


    def test_native_cgc_weighted_messages_values_and_gradients(self):
        # Independent ordinary all-key formula, including shared geometry,
        # signed channels, noncontiguous messages and a remote finite key.
        torch.manual_seed(396)
        b0 = torch.randn(2, 3, 4, 5) * .5
        r0 = torch.randn(2, 4, 5, 3) * .6
        r0[:, :, -1, 0] = 8.
        r0[:, :, 0] = 0.
        m0 = torch.randn(2, 3, 4, 3, 5).transpose(-1, -2)
        upstream = torch.randn(2, 3, 4, 3)
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                dtype = torch.bfloat16 if bf16 else torch.float32
                b = b0.to(dtype).requires_grad_()
                r = r0.clone().requires_grad_()
                m = m0.to(dtype).requires_grad_()
                b_ref, r_ref, m_ref = [
                    a.detach().double().requires_grad_() for a in (b, r, m)]
                expected_weights = torch.softmax(
                    b_ref - r_ref.square().sum(-1)[:, None], dim=-1)
                target = (expected_weights[..., None] * m_ref).sum(-2)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    out = _cgc_weighted_messages(b, r.square().sum(-1), m)
                self.assertEqual(out.dtype, torch.float32)
                torch.testing.assert_close(out, target.float(), rtol=3e-6, atol=5e-7)
                actual = torch.autograd.grad((out * upstream).sum(), (b, r, m))
                expected = torch.autograd.grad(
                    (target * upstream.double()).sum(), (b_ref, r_ref, m_ref))
                for a, e in zip(actual, expected):
                    self.assertTrue(torch.isfinite(a).all())
                    torch.testing.assert_close(a, e.to(a.dtype),
                                               rtol=.009 if bf16 else 2e-5,
                                               atol=.002 if bf16 else 1e-6)
                self.assertGreater(actual[0].abs().sum().item(), 0.)
                self.assertGreater(actual[1].abs().sum().item(), 0.)
                # A single key has no softmax competition, not an empty row.
                b1 = b.detach()[..., :1].requires_grad_()
                r1 = r.detach()[..., :1, :].requires_grad_()
                m1 = m.detach()[..., :1, :].requires_grad_()
                out1 = _cgc_weighted_messages(b1, r1.square().sum(-1), m1)
                torch.testing.assert_close(out1, m1.squeeze(-2).float(), rtol=0., atol=0.)
                gb, gr, gm = torch.autograd.grad(out1.sum(), (b1, r1, m1))
                self.assertEqual(gb.count_nonzero().item(), 0)
                self.assertEqual(gr.count_nonzero().item(), 0)
                torch.testing.assert_close(gm, torch.ones_like(gm), rtol=0., atol=0.)

    def test_native_cgc_learned_multiscale_and_single_token(self):
        # Deliberately distinct scale modules, signed messages, geometry
        # and feature-dependent bias. All keys, including self, compete.
        torch.manual_seed(4396)
        cfg = gc_config(bottleneck_dim=3, kernel_hidden_dims=[],
                        position_hidden_dims=[], scale_gate_hidden_dims=[],
                        activation="identity", dropout=0.)
        model = ContinuousGeometryConvolution(3, 2, [.6, 1.4, .6], cfg, []).eval()
        ref = deepcopy(model).double()
        x0 = torch.tensor([[[[.2,-.4,.8],[.7,.3,-.1],[-.6,.1,.5]],
                            [[-.3,.4,.5],[.9,-.2,.1],[.4,.7,-.8]]]])
        u0 = torch.tensor([[[0.,0.,0.],[.3,-.2,.4],[1.1,.3,-.1]]])
        for count in (1, 3):
            x = x0[..., :count, :].clone().requires_grad_()
            u = u0[:, :count].clone().requires_grad_()
            xr = x.detach().double().requires_grad_()
            ur = u.detach().double().requires_grad_()
            upstream = torch.randn(1, 2, count, 2)
            target = torch.stack([direct_cgc(ref, xr[:, g], ur)
                                  for g in range(x.shape[1])], dim=1)
            actual = model(x, ContinuousGeometry(u), message_chunk=2)
            torch.testing.assert_close(actual, target.float(), rtol=3e-5, atol=2e-6)
            grads = torch.autograd.grad((actual * upstream).sum(),
                                        (x, u, *model.parameters()))
            expected = torch.autograd.grad((target * upstream.double()).sum(),
                                           (xr, ur, *ref.parameters()))
            by_name = dict(zip((n for n, _ in model.named_parameters()), grads[2:]))
            for a, e in zip(grads, expected):
                torch.testing.assert_close(a, e.float(), rtol=5e-5, atol=3e-6)
            self.assertGreater(by_name["scale_gate.linears.0.weight"].abs().sum().item(), 0.)
            for i in range(len(model.scales)):
                g = by_name[f"scales.{i}.weight.mlp.linears.0.weight"]
                if count == 1:
                    self.assertEqual(g.count_nonzero().item(), 0)
                else:
                    self.assertGreater(g.abs().sum().item(), 0.)
            if count == 1:
                self.assertEqual(grads[1].count_nonzero().item(), 0)
            else:
                self.assertGreater(grads[1].abs().sum().item(), 0.)

    def test_native_cgc_bf16_multiscale_checkpoint_first_gradients(self):
        from torch.utils.checkpoint import checkpoint
        torch.manual_seed(8396)
        cfg = gc_config(activation="tanh", dropout=0.)
        model = ContinuousGeometryConvolution(4, 3, [.55, 1.25], cfg, [4]).eval()
        ref = deepcopy(model).double()
        x0 = torch.randn(2, 2, 4, 4) * .35
        u0 = torch.randn(2, 4, 3) * .3
        u0[:, 1] = u0[:, 0]
        upstream = torch.randn(2, 2, 4, 3)
        xr, ur = [a.double().requires_grad_() for a in (x0, u0)]
        target = torch.stack([direct_cgc(ref, xr[:, g], ur) for g in range(2)], dim=1)
        expected = torch.autograd.grad((target * upstream.double()).sum(),
                                       (xr, ur, *ref.parameters()))
        ordinary = None
        grad_names = ["features", "references", *(n for n, _ in model.named_parameters())]
        for replay in (False, True):
            with self.subTest(replay=replay):
                x, u = [a.clone().requires_grad_() for a in (x0, u0)]
                def compute(a, b):
                    return model(a, ContinuousGeometry(b), message_chunk=3)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out = (checkpoint(compute, x, u, use_reentrant=False)
                           if replay else compute(x, u))
                self.assertEqual(out.dtype, torch.bfloat16)
                torch.testing.assert_close(out.float(), target.float(), rtol=.06, atol=.008)
                grads = torch.autograd.grad((out.float()*upstream).sum(),
                                            (x, u, *model.parameters()))
                for name, a, e in zip(grad_names, grads, expected):
                    self.assertTrue(torch.isfinite(a).all())
                    if name == "source.bias":
                        # One shared BF16 affine accumulates signed feature
                        # gradients from both groups and all query blocks.
                        # Near-zero components can cancel in the FP64
                        # reference. Measure vector error on that bias,
                        # not relative error against the tiny residual.
                        self.assertLessEqual((a - e.float()).norm().item(),
                                             .06 * e.norm().item() + .002)
                    else:
                        torch.testing.assert_close(a, e.float(), rtol=.10, atol=.015)
                if ordinary is None:
                    ordinary = (out.detach(), *(g.detach() for g in grads))
                else:
                    for actual, baseline in zip((out, *grads), ordinary):
                        torch.testing.assert_close(actual, baseline, rtol=0., atol=0.)
                self.assertGreater(grads[1].abs().sum().item(), 0.)

    def test_cgc_fixed_radii_grouped_chunk_and_live_reference(self):
        from rgformer.neighborhood import (_LayerContinuousGeometry,
                                           _prepare_continuous_checkpoint_geometry)
        torch.manual_seed(395)
        scales = (.3, 1.1, .3)
        model = ContinuousGeometryConvolution(4, 5, scales, gc_config(), [6]).eval()
        reference = deepcopy(model).double()
        x0 = torch.randn(2, 2, 5, 4) * .3
        u0 = torch.randn(2, 5, 3) * .4
        u0[:, 1] = u0[:, 0]
        upstream = torch.randn(2, 2, 5, 5)
        xref = x0.double().requires_grad_()
        uref = u0.double().requires_grad_()
        target = torch.stack([direct_cgc(reference, xref[:, g], uref)
                              for g in range(x0.shape[1])], dim=1)
        expected_grads = torch.autograd.grad(
            (target * upstream.double()).sum(),
            (xref, uref, *reference.parameters()))
        self.assertGreater(expected_grads[1].abs().sum().item(), 0.)
        for chunk, mode in ((1, "stream"), (2, "layer"), (3, "prepared"),
                            (5, "stream")):
            with self.subTest(chunk=chunk, mode=mode):
                x = x0.clone().requires_grad_()
                u = u0.clone().requires_grad_()
                if mode == "layer":
                    geometry = _LayerContinuousGeometry(u, scales, chunk, reuse=True)
                elif mode == "prepared":
                    geometry = _prepare_continuous_checkpoint_geometry(u, scales, chunk)
                else:
                    geometry = ContinuousGeometry(u)
                out = model(x, geometry, message_chunk=chunk)
                torch.testing.assert_close(out, target.float(), rtol=3e-5, atol=2e-6)
                grads = torch.autograd.grad((out * upstream).sum(),
                                            (x, u, *model.parameters()))
                for actual, expected in zip(grads, expected_grads):
                    self.assertTrue(torch.isfinite(actual).all())
                    torch.testing.assert_close(actual, expected.float(),
                                               rtol=8e-5, atol=5e-6)
                # A new graph uses updated U, not a previous layer bank.
                moved = u.detach().clone()
                moved[:, 3, 0] += .4
                updated = model(x.detach(), ContinuousGeometry(moved), message_chunk=chunk)
                self.assertGreater((updated - out.detach()).abs().max().item(), 1e-5)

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

    def test_standard_layer_norm_values_and_first_gradients(self):
        # Compare against the population-variance formula on ordinary
        # rows, including constant and epsilon-dominated small variance.
        # Also cover native feature dtype/autocast and optional affine.
        from contextlib import nullcontext

        self.assertIs(RangeSafeLayerNorm, torch.nn.LayerNorm)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device == "cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for amp in modes:
                for affine, bias in ((True, True), (True, False), (False, False)):
                    with self.subTest(device=device, bf16=amp, affine=affine, bias=bias):
                        norm = RangeSafeLayerNorm(4, eps=1e-5,
                            elementwise_affine=affine, bias=bias).to(device)
                        if affine:
                            with torch.no_grad():
                                norm.weight.copy_(torch.tensor([.7, 1.3, -.5, 1.1], device=device))
                                if bias:
                                    norm.bias.copy_(torch.tensor([.2, -.1, .3, .4], device=device))
                        dtype = torch.bfloat16 if amp else torch.float32
                        x = torch.tensor([[0., 0., 0., 0.],
                                          [.25, .25, .25, .25],
                                          [.001, .0012, .0008, .0011],
                                          [-1., .5, 2., -.75]],
                                         device=device, dtype=dtype).requires_grad_()
                        g = torch.tensor([[.1, -.2, .3, -.4],
                                          [-.5, .7, -.8, 1.],
                                          [.2, -.6, .9, -.1],
                                          [.3, .6, -.2, .4]], device=device)
                        params = tuple(norm.parameters())
                        context = torch.autocast(device, dtype=torch.bfloat16) if amp else nullcontext()
                        with context:
                            y = norm(x)
                        grads = torch.autograd.grad(y, (x, *params), g.to(y.dtype))

                        # Reference on the actual stored values, not the
                        # unquantized inputs of a BF16 feature tensor.
                        xd = x.detach().double().requires_grad_()
                        pd = tuple(p.detach().double().requires_grad_() for p in params)
                        centered = xd - xd.mean(dim=-1, keepdim=True)
                        ref = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True)
                                                     + norm.eps)
                        if affine:
                            ref = ref * pd[0]
                            if bias:
                                ref = ref + pd[1]
                        expected = torch.autograd.grad(ref, (xd, *pd), g.to(y.dtype).double())
                        self.assertTrue(torch.isfinite(y).all())
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        torch.testing.assert_close(y, ref.to(y.dtype),
                                                   rtol=.015 if amp else 2e-5,
                                                   atol=.004 if amp else 2e-6)
                        for actual, target in zip(grads, expected):
                            torch.testing.assert_close(actual, target.to(actual.dtype),
                                                       rtol=.025 if amp else 2e-4,
                                                       atol=.06 if amp else 3e-5)
                        self.assertEqual(tuple(norm.state_dict()),
                            ("weight", "bias") if bias else ("weight",) if affine else ())


    def test_native_gc_normalization_mask_epsilon_and_first_gradients(self):
        # The mask broadcasts over two independently weighted groups.
        # Cover ordinary, one-neighbor, zero-weight and all-invalid rows,
        # as well as an ordinary small mass where EPS is material.
        valid = torch.tensor([[[[True, True, False],
                                [True, False, False],
                                [True, True, True],
                                [False, False, False],
                                [True, True, False]]]])
        data = torch.tensor([[[[.2, .6, float("nan")],
                                [.35, float("inf"), float("nan")],
                                [0., 0., 0.],
                                [float("nan"), float("inf"), -float("inf")],
                                [2e-7, 6e-7, float("nan")]],
                               [[.7, .1, float("inf")],
                                [.2, float("nan"), float("inf")],
                                [0., 0., 0.],
                                [float("inf"), float("nan"), float("nan")],
                                [3e-7, 1e-7, float("inf")]]]])
        upstream = torch.tensor([.25, -.6, .9]).expand_as(data).clone()
        upstream = upstream.masked_fill(~valid, float("nan"))
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                # Weights may come from BF16 features, but normalization
                # and its outputs always use FP32.
                weights = data.clone().requires_grad_()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    actual = _normalize_gc_weights(weights, valid)
                ref = weights.detach().double().requires_grad_()
                safe = ref.masked_fill(~valid, 0.)
                expected = (safe / (EPS + safe.sum(-1, keepdim=True))).masked_fill(
                    ~valid, 0.)
                grad, = torch.autograd.grad(actual, weights, upstream)
                want, = torch.autograd.grad(expected, ref,
                                             upstream.double().masked_fill(~valid, 0.))
                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=1e-7)
                torch.testing.assert_close(grad, want.float(), rtol=3e-5, atol=5e-7)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertEqual(actual.masked_select(~valid).count_nonzero().item(), 0)
                self.assertEqual(grad.masked_select(~valid).count_nonzero().item(), 0)
                self.assertEqual(actual[..., 2, :].count_nonzero().item(), 0)
                self.assertGreater(grad[..., 2, :].abs().max().item(), 0.)
                self.assertTrue((actual[..., 4, :].sum(-1) < .5).all())
                with torch.no_grad():
                    torch.testing.assert_close(_normalize_gc_weights(weights, valid),
                                               actual, rtol=0., atol=0.)

    def test_native_gc_normalization_valid_nonfinite_is_visible(self):
        weights = torch.tensor([[float("nan"), .1, 8.],
                                [.4, .2, float("inf")]], requires_grad=True)
        valid = torch.tensor([[True, True, False], [True, True, False]])
        p = _normalize_gc_weights(weights, valid)
        self.assertFalse(torch.isfinite(p[0, :2]).any())
        self.assertTrue(torch.isfinite(p[1]).all())
        self.assertEqual(p[:, 2].count_nonzero().item(), 0)
        grad, = torch.autograd.grad(p, weights, torch.ones_like(p))
        self.assertFalse(torch.isfinite(grad[0, :2]).any())
        self.assertTrue(torch.isfinite(grad[1]).all())
        self.assertEqual(grad[:, 2].count_nonzero().item(), 0)

    def test_native_activation_values_and_first_gradients(self):
        from rgformer.components import fp32_softplus, activation
        cases = (
            ("gelu", learned_gelu, lambda x: F.gelu(x, approximate="none")),
            ("silu", learned_silu, F.silu),
            ("tanh", learned_tanh, torch.tanh),
            ("sigmoid", learned_gate_sigmoid, torch.sigmoid),
            ("softplus", fp32_softplus, lambda x: F.softplus(x.float())),
            ("geometry_tanh", fp32_geometry_tanh, lambda x: torch.tanh(x.float())),
        )
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            dtypes = [torch.float32]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                dtypes.append(torch.bfloat16)
            for dtype in dtypes:
                for name, fn, native in cases:
                    with self.subTest(device=device, dtype=dtype, activation=name):
                        values = torch.tensor([-20., -8., -2., -.75, 0., .5, 2., 8., 20., 21.],
                                              device=device, dtype=dtype).repeat(2, 1).T
                        x = values.detach().requires_grad_()
                        ref = values.detach().requires_grad_()
                        with torch.autocast(device, dtype=torch.bfloat16,
                                            enabled=dtype == torch.bfloat16):
                            y, expected = fn(x), native(ref)
                            if name in ("gelu", "silu", "tanh"):
                                torch.testing.assert_close(activation(name)(x), expected,
                                                           rtol=0, atol=0)
                        self.assertEqual(y.dtype, expected.dtype)
                        torch.testing.assert_close(y, expected, rtol=0, atol=0)
                        g = torch.linspace(-1., 1., y.numel(), device=device,
                                           dtype=y.dtype).reshape_as(y)
                        actual, = torch.autograd.grad(y, x, g)
                        want, = torch.autograd.grad(expected, ref, g)
                        self.assertTrue(torch.isfinite(actual).all())
                        torch.testing.assert_close(actual, want, rtol=0, atol=0)
                        self.assertEqual(actual.dtype, dtype)
                        self.assertGreater(actual[5].abs().sum().item(), 0.)
                        with torch.no_grad():
                            torch.testing.assert_close(fn(x), y, rtol=0, atol=0)


    def test_fp32_weighted_sum_native_forward_backward_and_forward_ad(self):
        """Weighted messages follow the ordinary FP32 bilinear formula."""
        from torch.autograd import forward_ad
        from rgformer.components import fp32_weighted_sum

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for dtype in (torch.float32, torch.bfloat16):
                weights = torch.tensor([[.2, .3, .5], [1., 0., 0.]],
                                       device=device, dtype=dtype, requires_grad=True)
                messages = torch.arange(24, device=device, dtype=dtype).reshape(2, 3, 4)
                messages.requires_grad_()
                actual = fp32_weighted_sum(weights, messages)
                expected = (weights.float().unsqueeze(-1) * messages.float()).sum(-2)
                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
                grad_w, grad_m = torch.autograd.grad(actual.sum(), (weights, messages))
                torch.testing.assert_close(grad_w.float(), messages.float().sum(-1),
                                           rtol=0., atol=0.)
                torch.testing.assert_close(grad_m.float(),
                    weights.float().unsqueeze(-1).expand_as(messages.float()),
                    rtol=0., atol=0.)

            # A shared item-weight vector broadcasts over batch dimensions.
            shared = torch.tensor([.2, .3, .5], device=device, requires_grad=True)
            bank = torch.arange(24., device=device).reshape(2, 3, 4).requires_grad_()
            broadcast = fp32_weighted_sum(shared, bank)
            broadcast_ref = (shared[None, :, None] * bank).sum(-2)
            torch.testing.assert_close(broadcast, broadcast_ref, rtol=0., atol=0.)
            shared_grad, = torch.autograd.grad(broadcast.sum(), (shared,))
            torch.testing.assert_close(shared_grad, bank.detach().sum((0, 2)),
                                       rtol=0., atol=0.)

            # Non-contiguous inputs and an empty item axis retain the direct
            # formula and its native JVP.
            w = torch.tensor([[.25, .75], [.5, .5], [.8, .2]], device=device).T
            m = torch.arange(36., device=device).reshape(3, 2, 6).transpose(0, 1)
            dw, dm = torch.full_like(w, .1), torch.full_like(m, -.2)
            with forward_ad.dual_level():
                wd = forward_ad.make_dual(w, dw)
                md = forward_ad.make_dual(m, dm)
                primal, tangent = forward_ad.unpack_dual(fp32_weighted_sum(wd, md))
            expected_p = (w[..., None] * m).sum(-2)
            expected_j = (dw[..., None] * m + w[..., None] * dm).sum(-2)
            torch.testing.assert_close(primal, expected_p, rtol=0., atol=0.)
            torch.testing.assert_close(tangent, expected_j, rtol=0., atol=0.)

            empty_w = torch.empty(2, 0, device=device)
            empty_m = torch.empty(2, 0, 3, device=device)
            empty = fp32_weighted_sum(empty_w, empty_m)
            self.assertEqual(tuple(empty.shape), (2, 3))
            self.assertTrue(torch.equal(empty, torch.zeros_like(empty)))


    def test_native_mlp_swiglu_checkpoint_mask_and_parameters(self):
        from torch.utils.checkpoint import checkpoint
        from rgformer.components import activation
        for act in ("gelu", "silu", "tanh", "relu", "identity", "swiglu"):
            for bf16 in (False, True):
                with self.subTest(activation=act, bf16=bf16):
                    torch.manual_seed(42)
                    swiglu = act == "swiglu"
                    model = (SwiGLU(2, dict(activation="swiglu", hidden_dim=3, dropout=0.))
                             if swiglu else MLP(2, [3], 2, act=act, dropout=0.))
                    ref = deepcopy(model)
                    ref.load_state_dict(model.state_dict(), strict=True)
                    keys = ({"gate.weight", "gate.bias", "value.weight", "value.bias",
                             "out.weight", "out.bias"} if swiglu else
                            {"linears.0.weight", "linears.0.bias",
                             "linears.1.weight", "linears.1.bias"})
                    self.assertEqual(set(model.state_dict()), keys)
                    valid = torch.tensor([[True, False, True], [False, False, False]])
                    x = torch.tensor([[[.5, -2.], [float("nan"), float("inf")], [2., 1.]],
                                      [[float("nan"), float("inf")]] * 3], requires_grad=True)
                    clean = x.detach()[valid].clone().requires_grad_()
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                        y = checkpoint(lambda a: model(a, valid=valid), x,
                                       use_reentrant=False, preserve_rng_state=True)
                        if swiglu:
                            expected = ref.out(F.silu(ref.gate(clean)) * ref.value(clean))
                        else:
                            native = {"gelu": F.gelu, "silu": F.silu, "tanh": torch.tanh,
                                      "relu": F.relu, "identity": lambda t: t}[act]
                            expected = ref.last(native(ref.first(clean)))
                    self.assertEqual(tuple(y.shape), (2, 3, 2))
                    self.assertEqual(y.dtype, torch.bfloat16 if bf16 else torch.float32)
                    tol = .02 if bf16 else 2e-6
                    torch.testing.assert_close(y[valid], expected, rtol=tol, atol=tol)
                    self.assertEqual(y[~valid].count_nonzero().item(), 0)
                    y.float().square().sum().backward()
                    expected.float().square().sum().backward()
                    self.assertTrue(torch.isfinite(x.grad).all())
                    self.assertEqual(x.grad[~valid].count_nonzero().item(), 0)
                    torch.testing.assert_close(x.grad[valid], clean.grad, rtol=tol, atol=tol)
                    for actual, want in zip(model.parameters(), ref.parameters()):
                        self.assertTrue(torch.isfinite(actual.grad).all())
                        torch.testing.assert_close(actual.grad, want.grad, rtol=tol, atol=tol)
        self.assertEqual(activation("gelu").approximate, "none")
        with self.assertRaises(ValueError):
            activation("not-an-activation")

    def test_group_residual_gate_native_group_broadcast(self):
        cfg = dict(enabled=True, groups=3, hidden_dims=[], hidden_ratio=.5, bias_init=-.2)
        for amp in (False, True):
            module = GroupResidualGate(6, cfg)
            torch.testing.assert_close(module.mlp.last.bias, torch.full((3,), -.2))
            with torch.no_grad():
                module.mlp.last.weight.copy_(
                    torch.linspace(-.15, .25, 36).reshape(3, 12))
            dtype = torch.bfloat16 if amp else torch.float32
            n = torch.linspace(-1., 1., 36).reshape(2, 6, 3).transpose(1, 2).to(dtype)
            u = torch.linspace(.3, 1.7, 36).reshape(2, 3, 6).to(dtype)
            valid = torch.tensor([[True, False, True], [False, False, False]])
            n = n.masked_fill(~valid[..., None], float("nan")).requires_grad_()
            u = u.masked_fill(~valid[..., None], float("inf")).requires_grad_()
            ref = deepcopy(module)
            n_ref, u_ref = (v.detach().clone().requires_grad_() for v in (n, u))
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                actual = module(n, u, valid=valid)
                clean_n = n_ref.masked_fill(~valid[..., None], 0.)
                clean_u = u_ref.masked_fill(~valid[..., None], 0.)
                logits = ref.mlp.last(torch.cat((clean_n, clean_u), -1))
                expected = clean_u * logits.sigmoid().to(dtype).repeat_interleave(2, dim=-1)
            self.assertEqual(actual.dtype, dtype)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            actual.float().sum().backward()
            expected.float().sum().backward()
            for got, want in zip((n, u, *module.parameters()), (n_ref, u_ref, *ref.parameters())):
                torch.testing.assert_close(got.grad, want.grad, rtol=0, atol=0)
                self.assertTrue(torch.isfinite(got.grad).all())
            self.assertTrue((module.mlp.last.bias.grad != 0).all())
            self.assertTrue((n.grad[~valid] == 0).all() and (u.grad[~valid] == 0).all())

            disabled = GroupResidualGate(6, dict(cfg, enabled=False))
            self.assertEqual(list(disabled.parameters()), [])
            self.assertIs(disabled(n, u), u)
            torch.testing.assert_close(disabled(n, u, valid=valid),
                                       u.masked_fill(~valid[..., None], 0.))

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
        # Native BF16 sigmoid may round the positive gate to one. Its
        # gradient must agree with native autograd, including that zero.
        direct = logits.expand(mask.sum().item(), -1).clone().requires_grad_()
        (direct.sigmoid() * u.detach()[mask]).float().sum().backward()
        expected = direct.grad.sum(dim=0).float()
        torch.testing.assert_close(module.mlp.last.bias.grad, expected, rtol=0, atol=0)
        self.assertEqual(module.mlp.last.bias.grad[0].item(), 0.)
        self.assertNotEqual(module.mlp.last.bias.grad[1].item(), 0.)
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
        bias = module.mlp.last.bias.detach().clone().requires_grad_()
        expected = 2*x.detach().masked_fill(~mask[...,None],0)*bias.sigmoid()
        expected.sum().backward()
        torch.testing.assert_close(y,expected.float(),rtol=2e-6,atol=0)
        y.sum().backward()
        torch.testing.assert_close(module.mlp.last.bias.grad,bias.grad.float(),
                                   rtol=3e-6,atol=0)
        self.assertEqual(module.mlp.last.bias.grad[0].item(), 0.)
        self.assertNotEqual(module.mlp.last.bias.grad[1].item(), 0.)
        self.assertTrue((x.grad[~mask]==0).all())

    def test_legacy_contraction_softmax_dot_repair(self):
        for d in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            import rgformer.components as components
            p = torch.full((1, 4), .25, device=d)
            g = torch.tensor([[0., 1., 2.**-110, -1.]], device=d)
            ordinary = (p * g).sum(-1, keepdim=True)
            restored = components._repair_softmax_dot_cancellation(
                p, g, torch.zeros_like(ordinary), ordinary,
                torch.ones_like(ordinary, dtype=torch.bool), -1)
            torch.testing.assert_close(restored, torch.full_like(ordinary,2.**-112),
                                       atol=0.,rtol=0.)

    def test_legacy_contraction_softmax_residual_repair(self):
        import rgformer.components as components
        for d in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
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

    def test_legacy_contraction_softmax_residual_exact_wide_span_streamed(self):
        """Keep the shared dot unrounded until each selected residual."""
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

    def test_legacy_contraction_softmax_final_product_single_rounding(self):
        """Selected VJP has one rounding after its actual stored probability."""
        from rgformer.components import (_repair_softmax_residual,
                                         _SelectedGradientValues)

        m = 2.**-149
        a = 2.**-125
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


    def test_native_fp32_softmax_values_and_backward(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in (torch.float32, torch.bfloat16):
                if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                    continue
                for dim in (-1, 1):
                    x = torch.randn(2, 3, 4, device=device, dtype=dtype,
                                    requires_grad=True)
                    ref = x.detach().clone().requires_grad_()
                    g = torch.randn(x.shape, device=device)
                    with torch.autocast(device, dtype=torch.bfloat16,
                                        enabled=dtype == torch.bfloat16):
                        y = fp32_softmax(x, dim)
                    expected = ref.float().softmax(dim)
                    self.assertEqual(y.dtype, torch.float32)
                    torch.testing.assert_close(y, expected)
                    y.backward(g)
                    expected.backward(g)
                    torch.testing.assert_close(x.grad, ref.grad)
                    self.assertTrue(torch.isfinite(x.grad).all())
                empty = torch.empty(2, 0, device=device, dtype=dtype,
                                    requires_grad=True)
                weights = fp32_softmax(empty)
                self.assertEqual(weights.shape, empty.shape)
                weights.sum().backward()
                self.assertEqual(empty.grad.shape, empty.shape)

    def test_masked_softmax_all_empty(self):
        # One broadcast mask spans all groups: a partial row, a full row
        # and an empty row. Invalid logits AND invalid upstreams may be
        # nonfinite without entering the actual softmax or its backward.
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in (torch.float32, torch.bfloat16):
                if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                    continue
                valid = torch.tensor([[[[True, False, True, False],
                                        [True, True, True, True],
                                        [False, False, False, False]]]], device=device)
                x = torch.randn(2, 3, 3, 4, device=device, dtype=dtype)
                mask = valid.expand_as(x)
                x = x.masked_fill(~mask, torch.nan).requires_grad_()
                g = torch.randn(x.shape, device=device).masked_fill(~mask, torch.inf)
                with torch.autocast(device, dtype=torch.bfloat16,
                                    enabled=dtype == torch.bfloat16):
                    y = masked_softmax(x, valid)
                self.assertEqual(y.dtype, torch.float32)
                self.assertTrue(torch.isfinite(y).all())
                self.assertEqual(y[~mask].count_nonzero().item(), 0)
                # Compare each nonempty row to the same computation with
                # padding removed entirely, including its ordinary VJP.
                ref = x.detach().clone().requires_grad_()
                loss = 0.
                for row in (0, 1):
                    keys = valid[0, 0, row]
                    expected = ref[:, :, row, keys].float().softmax(-1)
                    torch.testing.assert_close(y[:, :, row, keys], expected)
                    loss = loss + (expected * g[:, :, row, keys]).sum()
                loss.backward()
                y.backward(g)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)
                if dtype == torch.bfloat16:
                    torch.testing.assert_close(x.grad, ref.grad)
                else:
                    torch.testing.assert_close(x.grad, ref.grad, rtol=2e-5, atol=2e-7)

        # A lower-rank mask must align to the actual logits axes even when
        # dim is positive. A zero-length key axis is a valid empty result.
        logits = torch.randn(2, 3, 4, requires_grad=True)
        keys = torch.tensor([True, False, True, False])
        y = masked_softmax(logits, keys, dim=2)
        torch.testing.assert_close(y[..., keys], logits[..., keys].softmax(2))
        y.square().sum().backward()
        self.assertEqual(logits.grad[..., ~keys].count_nonzero().item(), 0)
        empty = torch.empty(2, 3, 0, requires_grad=True)
        result = masked_softmax(empty, torch.empty(0, dtype=torch.bool), dim=2)
        self.assertEqual(result.shape, empty.shape)
        result.sum().backward()
        self.assertEqual(empty.grad.shape, empty.shape)
        # A nonfinite value on a real lane is not padding and remains visible.
        bad = torch.tensor([[float("nan"), 0., 1.]])
        real = torch.tensor([[True, True, False]])
        bad_weights = masked_softmax(bad, real)
        self.assertTrue(torch.isnan(bad_weights[real]).all())
        self.assertEqual(bad_weights[~real].count_nonzero().item(), 0)

    def test_token_mask_and_batched_gather(self):
        from rgformer.components import gather_tokens, zero_invalid

        mask = torch.tensor([[True, False, True], [False, False, False]])
        indices = torch.tensor([[[2, 0], [0, 2]], [[0, 0], [1, 2]]])
        for grouped in (False, True):
            x = torch.randn(2, 2, 3, 4) if grouped else torch.randn(2, 3, 4)
            lane = mask[:, None, :, None] if grouped else mask[..., None]
            lane = lane.expand_as(x)
            x = x.masked_fill(~lane, torch.nan).requires_grad_()
            safe = zero_invalid(x, mask)
            self.assertTrue(torch.isfinite(safe).all())
            self.assertEqual(safe[~lane].count_nonzero().item(), 0)
            torch.testing.assert_close(safe[lane], x[lane])
            for idx in (indices[:, :, 0], indices):
                result = gather_tokens(safe, idx)
                if grouped:
                    expected = torch.stack([
                        torch.stack([safe[b, g][idx[b]] for g in range(safe.shape[1])])
                        for b in range(safe.shape[0])])
                else:
                    expected = torch.stack([safe[b][idx[b]] for b in range(safe.shape[0])])
                torch.testing.assert_close(result, expected)
            result.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertEqual(x.grad[~lane].count_nonzero().item(), 0)
            expected_grad = torch.zeros_like(x)
            if grouped:
                expected_grad[0, :, 0] = 2
                expected_grad[0, :, 2] = 2
            else:
                expected_grad[0, 0] = 2
                expected_grad[0, 2] = 2
            torch.testing.assert_close(x.grad, expected_grad)


    def test_native_masked_mean_and_population_std(self):
        # The production path is the ordinary FP32 population formula.
        # Non-finite padding is isolated before reduction; empty and
        # constant samples have zero pooled values and finite zero std grads.
        mask = torch.tensor([
            [True, True, False, True],
            [False, False, False, False],
            [True, False, True, False],
        ])
        x = torch.tensor([
            [[1., -2.], [3., 1.], [float("nan"), float("inf")], [6., 4.]],
            [[float("nan"), float("inf")]] * 4,
            [[2., -1.], [float("nan"), float("nan")], [2., -1.],
             [float("nan"), float("nan")]],
        ], requires_grad=True)
        reference = x.detach().double().requires_grad_()
        safe_reference = reference.masked_fill(~mask[..., None], 0.)
        count = mask.sum(-1).clamp_min(1).double()
        expected_mean = safe_reference.sum(-2) / count[:, None]
        centered = (safe_reference - expected_mean[:, None, :]).masked_fill(
            ~mask[..., None], 0.)
        expected_std = torch.linalg.vector_norm(centered, dim=-2) / count.sqrt()[:, None]

        with torch.autocast("cpu", dtype=torch.bfloat16):
            mean, std = masked_mean_std(x, mask)
            pooled = masked_mean(x, mask)
        self.assertEqual(mean.dtype, torch.float32)
        self.assertEqual(std.dtype, torch.float32)
        torch.testing.assert_close(mean, expected_mean.float(), rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(std, expected_std.float(), rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(pooled, mean, rtol=0., atol=0.)
        self.assertEqual(mean[1].count_nonzero().item(), 0)
        self.assertEqual(std[1].count_nonzero().item(), 0)
        self.assertEqual(std[2].count_nonzero().item(), 0)

        grad_mean = torch.tensor([[.5, -1.], [2., 3.], [-.25, .75]])
        grad_std = torch.tensor([[1.5, -.5], [.7, -.3], [2., 1.]])
        torch.autograd.backward((mean, std), (grad_mean, grad_std))
        torch.autograd.backward((expected_mean, expected_std),
                                (grad_mean.double(), grad_std.double()))
        torch.testing.assert_close(x.grad, reference.grad.float(),
                                   rtol=3e-6, atol=3e-7)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)

        empty = torch.empty(2, 0, 3, requires_grad=True)
        empty_mask = torch.empty(2, 0, dtype=torch.bool)
        empty_mean, empty_std = masked_mean_std(empty, empty_mask)
        self.assertEqual(empty_mean.count_nonzero().item(), 0)
        self.assertEqual(empty_std.count_nonzero().item(), 0)
        (empty_mean.sum() + empty_std.sum()).backward()
        self.assertEqual(empty.grad.numel(), 0)

        count = torch.zeros(1, 1, requires_grad=True)
        zero_masked_mean(torch.ones(1, 2, 3, requires_grad=True), count).sum().backward()
        self.assertIsNone(count.grad)

    def test_zero_masked_mean_broadcast_and_grouped_masked_mean(self):
        # GC's unweighted neighbor mean supplies an already-masked rank-five
        # tensor and a compact count broadcast over groups and channels.
        x = torch.randn(2, 3, 3, 4, 2, requires_grad=True)
        counts = torch.tensor([[[[2.], [1.], [0.]]],
                               [[[3.], [2.], [1.]]]])
        edge_valid = (torch.arange(4)[None, None, None, :, None]
                      < counts.unsqueeze(-1))
        safe = x.masked_fill(~edge_valid, 0.)
        pooled = zero_masked_mean(safe, counts)
        expected = safe.sum(dim=-2) / counts.clamp_min(1.)
        torch.testing.assert_close(pooled, expected, rtol=0., atol=0.)
        pooled.sum().backward()
        expected_grad = (edge_valid.float() / counts.clamp_min(1.).unsqueeze(-1)).expand_as(x)
        torch.testing.assert_close(x.grad, expected_grad, rtol=0., atol=0.)

        # Geometry EMA pools [B,G,M,C] with one shared [B,M] mask.
        grouped = torch.randn(2, 3, 4, 2, requires_grad=True)
        mask = torch.tensor([[True, False, True, True], [False, False, False, False]])
        grouped_mean = masked_mean(grouped, mask)
        valid_count = mask.sum(-1).clamp_min(1).float()[:, None, None]
        grouped_safe = grouped.masked_fill(~mask[:, None, :, None], 0.)
        grouped_reference = grouped_safe.sum(-2) / valid_count
        torch.testing.assert_close(grouped_mean, grouped_reference, rtol=0., atol=0.)
        grouped_mean.sum().backward()
        self.assertEqual(grouped.grad[1].count_nonzero().item(), 0)
        self.assertEqual(grouped.grad[0, :, 1].count_nonzero().item(), 0)
        torch.testing.assert_close(grouped.grad[0, :, [0, 2, 3]],
                                   torch.full((3, 3, 2), 1. / 3.))

    def test_four_corner_mean_native_forward_and_backward(self):
        x = torch.randn(3, 4, 7, requires_grad=True)
        upstream = torch.randn(3, 7)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = four_corner_mean(x)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, x.detach().mean(-2), rtol=0., atol=0.)
        actual.backward(upstream)
        torch.testing.assert_close(
            x.grad, (upstream / 4.).unsqueeze(-2).expand_as(x), rtol=0., atol=0.)
        for permuted in (x.detach().flip(-2), x.detach().roll(1, dims=-2)):
            torch.testing.assert_close(four_corner_mean(permuted), actual.detach(),
                                       rtol=1e-6, atol=1e-7)
        with self.assertRaises(ValueError):
            four_corner_mean(torch.randn(2, 3, 4))

    def test_channel_attention_eca_and_mlp_use_native_pooling(self):
        mask = torch.tensor([[True, True, False], [False, False, False]])
        x = torch.tensor([
            [[1., -2., .5], [3., 1., 2.], [float("nan"), float("inf"), float("nan")]],
            [[float("nan"), float("inf"), float("nan")]] * 3,
        ], requires_grad=True)
        safe = x.detach().masked_fill(~mask[..., None], 0.)

        eca = ChannelAttention(3, {"enabled": True, "type": "eca", "kernel_size": 3})
        self.assertEqual(list(eca.state_dict()), ["conv.weight"])
        self.assertEqual(eca.conv.weight.count_nonzero().item(), 0)
        torch.testing.assert_close(eca(x, mask), safe, rtol=0., atol=0.)

        mlp = ChannelAttention(3, {"enabled": True, "type": "mlp",
                                   "hidden_dims": [], "activation": "gelu"})
        self.assertEqual(set(mlp.state_dict()), {
            "mlp.linears.0.weight", "mlp.linears.0.bias"})
        with torch.no_grad():
            mlp.mlp.first.weight.zero_()
            mlp.mlp.first.bias.zero_()
            mlp.mlp.first.weight[0, 0] = .5
            mlp.mlp.first.weight[1, 4] = .25
            mlp.mlp.first.weight[2, 2] = -.75
        mean, std = masked_mean_std(x, mask)
        logits = mlp.mlp.first(torch.cat((mean, std), dim=-1))
        logits = logits.masked_fill(~mask.any(-1, keepdim=True), 0.)
        expected = safe * (2. * torch.sigmoid(logits))[:, None, :]
        output = mlp(x, mask)
        torch.testing.assert_close(output, expected, rtol=2e-6, atol=2e-7)
        output.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in mlp.parameters()))
        self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)
        disabled = ChannelAttention(3, {"enabled": False, "type": "eca"})
        self.assertIs(disabled(x, mask), x)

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

    def test_masked_token_statistics_and_gradients(self):
        # Double precision is an independent reference only; production
        # pooling remains FP32 even under the feature autocast scope.
        mask = torch.tensor([[False, True, True, True], [False] * 4])
        x = torch.tensor([
            [[float("nan"), float("inf")], [1., 2.], [-1., 2.], [3., 2.]],
            [[float("nan"), float("inf")]] * 4,
        ], requires_grad=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            mean, std = masked_mean_std(x, mask)
            pooled = masked_mean(x, mask)
        actual = x.detach()[0, 1:].double()
        expected_mean = actual.mean(0).float()
        expected_std = actual.std(0, correction=0).float()
        self.assertEqual(mean.dtype, torch.float32)
        self.assertEqual(std.dtype, torch.float32)
        torch.testing.assert_close(mean[0], expected_mean, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(std[0], expected_std, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(pooled, mean, rtol=0., atol=0.)
        self.assertEqual(std[0, 1].item(), 0.)
        self.assertEqual(mean[1].count_nonzero().item(), 0)
        self.assertEqual(std[1].count_nonzero().item(), 0)
        torch.autograd.backward((mean, std),
                                (torch.full_like(mean, 2.), torch.full_like(std, 2.)))
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)

        # A real MLP CA consumes the population standard deviation in its gate.
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["channel_attention"])
        ca = ChannelAttention(1, {**cfg, "type": "mlp", "hidden_dims": []})
        with torch.no_grad():
            ca.mlp.first.weight.zero_()
            ca.mlp.first.bias.zero_()
            ca.mlp.first.weight[0, 1] = .5
        features = torch.tensor([[[1.], [-1.], [3.], [float("nan")]]],
                                requires_grad=True)
        valid = torch.tensor([[True, True, True, False]])
        result = ca(features, valid)
        std_value = torch.tensor((8. / 3.) ** .5)
        gate = 2. * torch.sigmoid(.5 * std_value)
        torch.testing.assert_close(result[0, :3], features.detach()[0, :3] * gate,
                                   rtol=2e-6, atol=2e-7)
        self.assertEqual(result[0, 3].item(), 0.)
        result[0, 0, 0].backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        for param in ca.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())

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
