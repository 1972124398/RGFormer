"""Small direct-formula tests for the actual GC/CGC modules.

The reference paths materialize full concatenated edges deliberately;
they are independent of production dynamic first-layer decomposition
and chunked geometry statistics, not alternative production backends.
"""
from copy import deepcopy
from contextlib import ExitStack
import math
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from rgformer._defaults import DEFAULT_CONFIG
from rgformer.components import (
    ChannelAttention,
    masked_softmax,
    masked_mean,
    masked_mean_std,
    zero_masked_mean,
    GroupResidualGate,
    SwiGLU,
    MLP,
    activation,
)
from rgformer.convolution import (
    GeometryConvolution,
    ContinuousGeometryConvolution,
    DynamicEdgeMLP,
    _cgc_weighted_messages,
    _normalize_gc_weights,
    _weighted_message_sum,
    _gc_unweighted_mean,
)
from rgformer.neighborhood import Neighborhood, ContinuousGeometry, _scale_statistics
from rgformer.geometry import spatial_norm

EPS = 1e-6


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
    def test_tiny_positive_distances_and_density_evidence(self):
        from rgformer.measurement import Measurement
        from rgformer.memory import prepare_interpolation
        from rgformer.neighborhood import _median_valid
        from rgformer.geometry import stable_spatial_norm

        # Native FP32 squared-distance kernels can report all of these
        # distinct normalized positions as zero. Arrange source rows so
        # that the resulting false tie would also select the wrong K.
        t = 1e-24
        src = torch.tensor([[[2*t, 0., 0.], [0., 0., 0.], [0., 0., 0.],
                             [t, 0., 0.], [float("nan")]*3],
                            [[float("nan")]*3]*5])
        sm = torch.tensor([[1, 1, 1, 1, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
        ids = torch.tensor([[1, 3, 0, 4], [0, 0, 0, 0]])
        dst = src[torch.arange(2)[:, None], ids].clone()
        dst[1, 0] = 0.
        am = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=torch.bool)
        for mode in ("direct", "mm", "auto"):
            for chunk in (1, 8):
                g = Neighborhood(src, sm, dst, am, ids, max_neighbors=5,
                                 query_chunk=chunk, distance_mode=mode)
                self.assertEqual(g.indices[0, :3, 0].tolist(), [1, 3, 0])
                torch.testing.assert_close(
                    g.distances[0, :3, :4],
                    torch.tensor([[0., 0., t, 2*t], [0., t, t, t],
                                  [0., t, 2*t, 2*t]]),
                    rtol=2e-6, atol=0.)
                prepared = g.prepare([1, 2, 5], radius_factor=1.,
                                     use_eigenvalues=True, message_chunk=chunk)
                torch.testing.assert_close(
                    torch.stack([s.radius[0] for s in prepared.scales]),
                    torch.tensor([0., t, 2*t]), rtol=2e-6, atol=0.)
                for scale, n in zip(prepared.scales, (1, 2, 4)):
                    self.assertEqual(scale.count[0, :, 0].tolist(), [n, n, n, 0])
                    self.assertTrue(scale.stats.isfinite().all())
                    self.assertEqual(scale.stats[1].count_nonzero().item(), 0)
                    torch.testing.assert_close(scale.rms, torch.full_like(scale.rms, EPS))
                # Use the same repaired Euclidean geometry after selection.
                _, _, d, mask = g.raw_edges(0, 4)
                torch.testing.assert_close(d, g.distances, rtol=2e-6, atol=0.)
                self.assertEqual(d[~mask].count_nonzero().item(), 0)

        m = Measurement(torch.device("cpu"))
        m.begin()
        with m.activate():
            g = Neighborhood(src, sm, dst, am, ids, max_neighbors=5,
                             query_chunk=2)
            p = g.prepare([2, 5], radius_factor=.5, use_eigenvalues=False,
                          message_chunk=2)
            again = g.prepare([5, 2, 2], radius_factor=.5, use_eigenvalues=False,
                              message_chunk=1)
        m.finish()
        self.assertIs(p.scales[0], again.scales[1])
        self.assertEqual(len(m.report()["neighborhoods"]), 1)
        rows = m.report()["neighborhoods"][0]["scales"]
        self.assertEqual(rows[0]["candidate_count_histogram"], {2: 3})
        self.assertEqual(rows[0]["retained_count_histogram"], {1: 2, 2: 1})
        self.assertEqual(rows[0]["radius_pruned_anchors"], 2)
        self.assertEqual(rows[0]["zero_distance_retained_edges"], 4)
        self.assertEqual(rows[1]["empty_anchors"], 1)
        self.assertIsNone(rows[1]["nonempty_rms_range"])
        self.assertEqual(rows[2]["short_candidate_anchors"], 3)

        plan = prepare_interpolation(
            torch.tensor([[[0., 0., 0.], [t/4, 0., 0.]]]),
            torch.ones(1, 2, dtype=torch.bool), src[:1], sm[:1],
            neighbors=4, query_chunk=1, distance_mode="direct")
        self.assertEqual(plan.indices[0].tolist(), [1, 2, 3, 0])
        torch.testing.assert_close(plan.weights[0], torch.tensor([.5, .5, 0., 0.]))
        self.assertTrue((plan.weights[1] > 0).all())
        ref = torch.tensor([1., 1., 1/3, 1/7])
        torch.testing.assert_close(plan.weights[1], ref / ref.sum())

        # Midpoint must not lose an already representable subnormal.
        smallest = torch.nextafter(torch.tensor(0.), torch.tensor(1.))
        if smallest > 0:
            d = torch.stack((smallest, smallest.new_zeros(()), smallest.new_zeros(())))
            torch.testing.assert_close(stable_spatial_norm(d), smallest, rtol=0., atol=0.)
            torch.testing.assert_close(_median_valid(smallest.reshape(1, 1),
                                        torch.ones(1, 1, dtype=torch.bool)),
                                       smallest.reshape(1), rtol=0., atol=0.)
        live = torch.tensor([[t, 0., 0.], [0., 0., 0.]], requires_grad=True)
        stable_spatial_norm(live).sum().backward()
        torch.testing.assert_close(live.grad, torch.tensor([[1., 0., 0.], [0., 0., 0.]]))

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

    def test_ordered_knn_prefix_masks_and_relative_geometry(self):
        # FP32 distance then source index, including ordinary ties.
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
                    expected_d, expected_i = reference.sort(dim=-1, stable=True)
                    expected_valid = torch.isfinite(expected_d) & qm[..., None]
                    torch.testing.assert_close(g.distances,
                        expected_d.masked_fill(~expected_valid, 0), rtol=0., atol=0.)
                    self.assertEqual(g.distances.dtype, torch.float32)
                    self.assertTrue(torch.equal(g.valid, expected_valid))
                    self.assertEqual(g.indices[~g.valid].count_nonzero().item(), 0)
                    self.assertTrue(torch.equal(g.indices, expected_i.masked_fill(~expected_valid, 0)))
                    self.assertEqual(g.indices[0, 0, :3].tolist(), [0,1,2])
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

    def test_direct_rounded_cutoff_has_consistent_ordered_prefix(self):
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
                ordered_d, ordered_idx = d.sort(dim=-1, stable=True)
                expected_d, expected_idx = ordered_d[..., :k], ordered_idx[..., :k]
                g = Neighborhood(source, mask, query, mask[:, :1], ids,
                                 max_neighbors=k, query_chunk=1)
                torch.testing.assert_close(g.distances, expected_d, rtol=0., atol=0.)
                self.assertTrue(torch.equal(g.indices, expected_idx))
                _, delta, physical, _ = g.raw_edges(0, 1)
                torch.testing.assert_close(delta[0, 0],
                    source[0, expected_idx[0, 0]] - query[0, 0])
                torch.testing.assert_close(physical, delta.norm(dim=-1))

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
        for mode in ("direct", "mm"):
            points = torch.tensor([[[0., 0., 0.], [1e20, 0., 0.]]],
                                  requires_grad=True)
            mask = torch.ones(1, 2, dtype=torch.bool)
            bank = Neighborhood.same_set(points, mask, max_neighbors=2,
                                         query_chunk=1, distance_mode=mode)
            scale = bank.prepare([2], radius_factor=1., use_eigenvalues=True,
                                 message_chunk=1).scales[0]
            torch.testing.assert_close(bank.distances[..., 1],
                                       torch.full((1, 2), 1e20))
            torch.testing.assert_close(scale.rms,
                                       torch.full((1, 2, 1), 1e20 / math.sqrt(2)))
            self.assertTrue(torch.isfinite(scale.stats).all())
            grad = torch.autograd.grad(scale.rms.sum(), points)[0]
            torch.testing.assert_close(grad, torch.tensor(
                [[[-math.sqrt(2), 0., 0.], [math.sqrt(2), 0., 0.]]]))

    def test_mixed_statistic_modes_share_live_geometry(self):
        from rgformer import neighborhood as nb
        mask = torch.tensor([[True, False, True, True],
                             [False, False, False, False]])
        xyz = torch.tensor([[[0., 0., 0.], [0., 0., 0.],
                             [.4, .2, .1], [.1, .8, .2]],
                            [[0., 0., 0.]] * 4]).masked_fill(
                                ~mask[..., None], float("nan"))
        opts = dict(radius_factor=1.5, message_chunk=2)
        # Compare a private live residual's reused graph against two
        # ordinary fresh moment/descriptor computations on the same U.
        for first_eigen in (False, True):
            records = []
            for reuse in (False, True):
                u = xyz.clone().requires_grad_()
                bank = Neighborhood.same_set(u, mask, max_neighbors=3, query_chunk=2)
                self.assertIs(bank.source_xyz, bank.anchor_xyz)
                g = bank.residual_view() if reuse else bank
                a = g.prepare([3], use_eigenvalues=first_eigen, **opts)
                av = tuple(g.iter_message_geometry(a, 0, 2, 3))[0]
                with patch.object(nb, "_scale_statistics", wraps=nb._scale_statistics) as moments:
                    b = g.prepare([3], use_eigenvalues=not first_eigen, **opts)
                bv = tuple(g.iter_message_geometry(b, 0, 2, 3))[0]
                self.assertEqual(moments.call_count, 0 if reuse else 2)
                if reuse:
                    self.assertIs(a.scales[0].mask, b.scales[0].mask)
                    self.assertIs(a.scales[0].rms, b.scales[0].rms)
                    self.assertIs(av[0], bv[0])
                    self.assertIs(av[1], bv[1])
                loss = (a.scales[0].stats.square().sum() +
                        b.scales[0].stats.square().sum() +
                        sum(t.square().sum() for t in (*av, *bv)))
                grad = torch.autograd.grad(loss, u)[0]
                self.assertTrue(torch.isfinite(grad).all())
                self.assertTrue((grad[~mask] == 0).all())
                self.assertEqual(bank._scales, {})
                self.assertEqual(bank._message_geometry, {})
                records.append((a.scales[0].stats.detach(),
                                b.scales[0].stats.detach(), grad))
            for x, y in zip(*records):
                torch.testing.assert_close(x, y, rtol=3e-5, atol=3e-6)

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

    def test_gc_cross_capacity_center_projection_and_safe_mean(self):
        # Nonidentity anchor banks, including repeated and padded anchors.
        torch.manual_seed(395)
        src = torch.tensor([[[0.,0.,0.], [.5,0.,0.], [0.,0.,0.],
                             [1.5,0.,0.], [float("nan"),0.,0.]]])
        sm = torch.tensor([[True, True, True, True, False]])
        cfg = gc_config(use_eigenvalues=False, radius_factor=2.)
        original = GeometryConvolution(2, 3, [2, 7, 2], cfg).eval()
        base = torch.randn(1, 2, 5, 2).masked_fill(
            ~sm[:, None, :, None], float("nan"))
        for ids in (torch.tensor([[2, 0, -99]]),
                    torch.tensor([[2, 0, 3, 1, 2, 1, -99]])):
            am = ids >= 0
            dst = src[:, ids.clamp_min(0)[0]].masked_fill(
                ~am[..., None], float("nan"))
            args = (src, sm, dst, am, ids)
            geo = geometry(args, 7, 2)
            self.assertFalse(geo.identity_centers)
            self.assertTrue(Neighborhood.same_set(
                src, sm, max_neighbors=7, query_chunk=2).identity_centers)
            x = base.clone().requires_grad_()
            xr = base.double().requires_grad_()
            model = deepcopy(original)
            ref = deepcopy(original).double()
            expected = torch.stack([
                direct_gc(ref, xr[:, g], (src.double(), sm, dst.double(), am,
                                          ids.clamp_min(0)))
                for g in range(2)], dim=1)
            with ExitStack() as stack:
                projections = [stack.enter_context(patch.object(
                    scale.weight, "project_points", wraps=scale.weight.project_points))
                    for scale in model.scales]
                actual = model(x, geo, message_chunk=2, checkpoint_chunks=True)
                upstream = torch.randn_like(actual)
                actual.backward(upstream)
                expected.backward(upstream.double())
                for bank in projections:
                    self.assertEqual(bank.call_count, 1)
                    self.assertEqual(bank.call_args.args[0].shape[-2], src.shape[1])
                    self.assertEqual(bank.call_args.kwargs["centers"].shape[-2],
                                     dst.shape[1])
            torch.testing.assert_close(actual, expected.float(), rtol=8e-5, atol=8e-6)
            torch.testing.assert_close(x.grad, xr.grad.float(), rtol=8e-5, atol=8e-6)
            for p, q in zip(model.parameters(), ref.parameters()):
                torch.testing.assert_close(p.grad, q.grad.float(), rtol=8e-5, atol=8e-6)
        for invalid in (-1, 4, 5):
            with self.assertRaisesRegex(ValueError, "real source token"):
                geometry((src, sm, src[:, :1], sm[:, :1],
                          torch.tensor([[invalid]])), 2, 1)

        # Real GC: finite mean, overflowing unnormalized sum.
        cfg = gc_config(bottleneck_dim=1, kernel_hidden_dims=[],
                        position_hidden_dims=[], weight_hidden_dims=[],
                        stats_hidden_dims=[], scale_gate_hidden_dims=[],
                        use_eigenvalues=False, include_unweighted_mean=True)
        model = GeometryConvolution(1, 1, [3], cfg)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.scales[0].position.last.bias.fill_(2e38)
            model.out.weight[0, 3] = 1.
        xyz = torch.zeros(1, 4, 3)
        mask = torch.tensor([[True, True, True, False]])
        geo = Neighborhood.same_set(xyz, mask, max_neighbors=3, query_chunk=1)
        x = torch.zeros(1, 4, 1, requires_grad=True)
        actual = model(x, geo, message_chunk=2, checkpoint_chunks=True)
        torch.testing.assert_close(actual, torch.tensor([[[2e38],[2e38],[2e38],[0.]]]),
                                   rtol=2e-6, atol=0.)
        (actual * .125).sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        torch.testing.assert_close(model.scales[0].position.last.bias.grad,
                                   torch.tensor([.375]))

        # Avoid intermediate overflow in the reverse of the rescaling.
        limit = torch.finfo(torch.float32).max
        for count in (3, 31):
            v = torch.full((1, 1, 1, count, 1), limit, requires_grad=True)
            n = torch.tensor([[[[count]]]])
            m = _gc_unweighted_mean(v, n)
            torch.testing.assert_close(m, torch.full_like(m, limit), rtol=2e-6, atol=0.)
            grad, = torch.autograd.grad(m, v, torch.full_like(m, limit))
            torch.testing.assert_close(grad, torch.full_like(v, limit / count),
                                       rtol=2e-6, atol=0.)
        tiny = torch.nextafter(torch.tensor(0.), torch.tensor(1.))
        v = tiny.expand(1, 1, 1, 3, 1).clone()
        torch.testing.assert_close(_gc_unweighted_mean(v, torch.tensor([[[[3]]]])),
                                   tiny.reshape(1,1,1,1), rtol=0., atol=0.)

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


    def test_cgc_tiny_reference_norm_and_small_coordinate_adjoint(self):
        # A positive FP32 distance can have a squared length below the
        # representable range. Even the scaled native norm's chain rule
        # can lose a small output adjoint before its scale cancels.
        for tiny in (1e-24, 1e-39):
            with self.subTest(tiny=tiny):
                u = torch.tensor([[[0., 0., 0.], [tiny, 2*tiny, 3*tiny],
                                   [0., 0., 0.]]], requires_grad=True)
                reference = u.detach().double().requires_grad_()
                delta = reference[:, None] - reference[:, :1, None]
                want = torch.linalg.vector_norm(delta, dim=-1)
                _, actual = ContinuousGeometry(u).raw_edges(0, 1)
                torch.testing.assert_close(actual, want.float(), rtol=3e-6, atol=0)
                self.assertGreater(actual[0, 0, 1].item(), 0.)
                self.assertEqual(actual[0, 0, 2].item(), 0.)
                for upstream in (1., 1e-20):
                    weights = torch.full_like(actual, upstream)
                    got, = torch.autograd.grad((actual * weights).sum(), u, retain_graph=True)
                    expected, = torch.autograd.grad(
                        (want * weights.double()).sum(), reference, retain_graph=True)
                    torch.testing.assert_close(got, expected.float(), rtol=4e-6, atol=0)
                    self.assertGreater(got[0, 1].abs().sum().item(), 0.)
                    self.assertEqual(got[0, 2].count_nonzero().item(), 0.)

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

if __name__ == "__main__":
    unittest.main()
