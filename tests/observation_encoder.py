"""Small actual-math tests of EC-03; no alternate production backend."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from rgformer._defaults import DEFAULT_CONFIG
from rgformer.attention import SpatialAttention
from rgformer.config import load_training_config, resolve_model_config
from rgformer.convolution import GeometryConvolution, ContinuousGeometryConvolution
from rgformer.encoder import Stem, Encoder, GRCBlock, encode_observation_levels
from rgformer.geometry_ema import GeometryEMA
from rgformer.neighborhood import Neighborhood, ContinuousGeometry

ROOT = Path(__file__).resolve().parents[1]


class TestSpatialAttention(unittest.TestCase):
    def test_sdpa_native_math_forward_ad(self):
        """EC-227: actual dual dispatch for Q/K/V and additive bias."""
        from contextlib import nullcontext
        from torch.autograd import forward_ad as ad
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.nn.functional import scaled_dot_product_attention
        from rgformer.attention import _attention_sdpa

        torch.manual_seed(22701)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            dtypes = [torch.float32]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                dtypes.append(torch.bfloat16)
            for dtype in dtypes:
                q = torch.randn(2, 2, 3, 4, device=device, dtype=dtype).requires_grad_()
                k = torch.randn(2, 2, 5, 4, device=device, dtype=dtype).requires_grad_()
                v = torch.randn_like(k).requires_grad_()
                valid = torch.tensor([[1, 0, 1, 1, 0], [1, 0, 0, 0, 0]],
                                     device=device, dtype=torch.bool)[:, None, None, :]
                bias = (torch.randn(2, 2, 3, 5, device=device, dtype=dtype) * .2
                        ).masked_fill(~valid, -torch.inf).requires_grad_()
                dirs = [torch.randn_like(x) * .25 for x in (q, k, v, bias)]
                dirs[-1] = dirs[-1].masked_fill(~valid, 0)
                q64, k64, v64 = (x.detach().double() for x in (q, k, v))
                for use_bias, active in ((False, (0,)), (False, (1, 2)),
                                         (True, (3,)), (True, (0, 1, 2, 3))):
                    with self.subTest(device=device, dtype=dtype,
                                      bias=use_bias, directions=active):
                        x64 = q64 @ k64.transpose(-1, -2) / 2
                        x64 = (x64 + bias.detach().double() if use_bias
                               else x64.masked_fill(~valid, -torch.inf))
                        w = x64.softmax(-1)
                        dq, dk, dv, db = (d.detach().double() if i in active
                                          else torch.zeros_like(d, dtype=torch.float64)
                                          for i, d in enumerate(dirs))
                        ds = (dq @ k64.transpose(-1, -2)
                              + q64 @ dk.transpose(-1, -2)) / 2 + db
                        ds = ds.masked_fill(~valid, 0)
                        expected = w @ v64
                        expected_d = (w * (ds - (w * ds).sum(-1, keepdim=True))) @ v64 + w @ dv
                        for grad in (True, False):
                            with ad.dual_level(), (nullcontext() if grad else torch.no_grad()):
                                args = [ad.make_dual(x, d) if i in active else x
                                        for i, (x, d) in enumerate(zip((q, k, v, bias), dirs))]
                                mask = args[3] if use_bias else valid
                                out = _attention_sdpa(*args[:3], attn_mask=mask, dropout_p=0.)
                                primal, tangent = ad.unpack_dual(out)
                                tol = dict(rtol=.015, atol=.003) if dtype == torch.bfloat16 else dict(rtol=3e-5, atol=3e-7)
                                torch.testing.assert_close(primal, expected.to(dtype), **tol)
                                torch.testing.assert_close(tangent, expected_d.to(dtype), **tol)
                                if grad:
                                    upstream = torch.randn_like(primal)
                                    variables = (q, k, v, bias) if use_bias else (q, k, v)
                                    grads = torch.autograd.grad(primal, variables, upstream)
                                    rhs = sum((g.float() * dirs[i].float()).sum()
                                              for i, g in enumerate(grads) if i in active)
                                    torch.testing.assert_close(
                                        (tangent.float() * upstream.float()).sum(), rhs,
                                        rtol=.03 if dtype == torch.bfloat16 else 2e-4,
                                        atol=.005 if dtype == torch.bfloat16 else 2e-6)

                # Native math dropout: one call must use one common random
                # mask for value and direction, without extra RNG draws.
                with torch.random.fork_rng(devices=[q.device] if device == "cuda" else []):
                    torch.manual_seed(22702)
                    with sdpa_kernel(SDPBackend.MATH):
                        plain = scaled_dot_product_attention(q, k, v, attn_mask=valid, dropout_p=.25)
                    rng = torch.random.get_rng_state()
                    cuda_rng = torch.cuda.get_rng_state(q.device) if device == "cuda" else None
                    torch.manual_seed(22702)
                    with ad.dual_level():
                        # Outer policy excludes math; the real-dual invocation
                        # selects it locally and restores the caller's policy.
                        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                            out = _attention_sdpa(ad.make_dual(q, dirs[0]), k, v,
                                                  attn_mask=valid, dropout_p=.25)
                            self.assertFalse(torch.backends.cuda.math_sdp_enabled())
                            self.assertTrue(torch.backends.cuda.flash_sdp_enabled())
                        primal, tangent = ad.unpack_dual(out)
                        torch.testing.assert_close(primal, plain, rtol=0, atol=0)
                        up = torch.ones_like(primal)
                        g, = torch.autograd.grad(primal, q, up)
                        torch.testing.assert_close(tangent.float().sum(),
                            (g.float() * dirs[0].float()).sum(),
                            rtol=.03 if dtype == torch.bfloat16 else 2e-4,
                            atol=.005 if dtype == torch.bfloat16 else 2e-6)
                    self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
                    if cuda_rng is not None:
                        self.assertTrue(torch.equal(torch.cuda.get_rng_state(q.device), cuda_rng))
                # Even inside a dual level, ordinary calls retain native SDPA.
                with ad.dual_level():
                    plain = _attention_sdpa(q, k, v, attn_mask=valid, dropout_p=0.)
                    ref = scaled_dot_product_attention(q, k, v, attn_mask=valid)
                    self.assertIsNone(ad.unpack_dual(plain).tangent)
                    torch.testing.assert_close(plain, ref, rtol=0, atol=0)

    def test_spatial_attention_live_forward_ad(self):
        """EC-227: chunked full-key reads, live bias, dummy and padded rows."""
        from contextlib import nullcontext
        from torch.autograd import forward_ad as ad
        from torch.nn.attention import SDPBackend, sdpa_kernel

        torch.manual_seed(22703)
        for use_bias in (False, True):
            cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
            cfg.update(head_dim=2, spatial_bias=use_bias, dropout=0., projection_dropout=0.)
            m = SpatialAttention(4, 4, 2, cfg).eval()
            qm = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
            km = torch.tensor([[1, 0, 1, 1], [0, 0, 0, 0]], dtype=torch.bool)
            q = torch.randn(2, 3, 4).masked_fill(~qm[..., None], float("nan")).requires_grad_()
            k = torch.randn(2, 4, 4).masked_fill(~km[..., None], float("nan")).requires_grad_()
            qp = torch.randn(2, 3, 3).masked_fill(~qm[..., None], float("nan")).requires_grad_()
            kp = torch.randn(2, 4, 3).masked_fill(~km[..., None], float("nan")).requires_grad_()
            tensors = (q, k, qp, kp)
            directions = tuple(torch.randn_like(x).masked_fill(~mask[..., None], 0.)
                               for x, mask in zip(tensors, (qm, km, qm, km)))
            for amp in (False, True):
                with self.subTest(spatial_bias=use_bias, amp=amp):
                    cast = lambda: (torch.autocast("cpu", dtype=torch.bfloat16)
                                    if amp else nullcontext())
                    with cast(), sdpa_kernel(SDPBackend.MATH):
                        plain = m(q, qp, qm, k, kp, km, query_chunk=2)
                    for grad in (True, False):
                        with ad.dual_level(), (nullcontext() if grad else torch.no_grad()), cast():
                            dq, dk, dqp, dkp = (ad.make_dual(x, d) for x, d in zip(tensors, directions))
                            result = m(dq, dqp, qm, dk, dkp, km, query_chunk=2)
                            primal, tangent = ad.unpack_dual(result)
                            self.assertTrue(torch.isfinite(tangent).all())
                            self.assertTrue(tangent[0, :2].ne(0).any())
                            self.assertTrue((tangent[0, 2] == 0).all() and (tangent[1] == 0).all())
                            torch.testing.assert_close(primal, plain, rtol=0, atol=0)
                            if grad:
                                variables = tensors if use_bias else tensors[:2]
                                grads = torch.autograd.grad(primal.float().sum(), variables)
                                expected = sum((g * d).sum() for g, d in zip(grads, directions))
                                torch.testing.assert_close(tangent.float().sum(), expected,
                                    rtol=.03 if amp else 2e-4, atol=.012 if amp else 3e-6)

    def test_direct_full_key_and_gradient(self):
        torch.manual_seed(42)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=3, qkv_bias=False)
        module = SpatialAttention(5, 7, 2, cfg).eval()
        q = torch.randn(2, 4, 5, requires_grad=True)
        k = torch.randn(2, 6, 7, requires_grad=True)
        qp = torch.randn(2, 4, 3, requires_grad=True)
        kp = torch.randn(2, 6, 3, requires_grad=True)
        qm = torch.tensor([[1,1,0,1],[1,1,1,1]], dtype=torch.bool)
        km = torch.tensor([[1,0,1,1,0,1],[0,0,0,0,0,0]], dtype=torch.bool)
        y = module(q, qp, qm, k, kp, km, query_chunk=2)
        # Independent direct formula, only valid keys; no production SDPA.
        qi = module.q(q[0]).reshape(4, 2, 3).transpose(0, 1)
        ki = module.k(k[0, km[0]]).reshape(-1, 2, 3).transpose(0, 1)
        vi = module.v(k[0, km[0]]).reshape(-1, 2, 3).transpose(0, 1)
        delta = qp[0,:,None] - kp[0,km[0]][None]
        bias = module.bias(torch.cat([delta, torch.linalg.vector_norm(delta, dim=-1, keepdim=True)],-1))
        w = (qi @ ki.transpose(-2,-1) / (3**.5) + bias.permute(2,0,1)).softmax(-1)
        direct = module.out((w @ vi).transpose(0,1).reshape(4,6))
        direct = direct.masked_fill(~qm[0,:,None],0)
        ref = torch.stack([direct, torch.zeros_like(direct)])
        torch.testing.assert_close(y, ref, rtol=2e-5, atol=2e-6)
        variables = (q, k, qp, kp, *module.parameters())
        grads = torch.autograd.grad(y.square().sum(), variables, retain_graph=True)
        expected = torch.autograd.grad(ref.square().sum(), variables)
        for g, e in zip(grads, expected):
            torch.testing.assert_close(g, e, rtol=3e-4, atol=5e-6)
        torch.testing.assert_close(
            y, module.attend_projected(q, qp, qm, kp, km, module.project_kv(k,km), query_chunk=8))

    def test_invalid_spatial_edges_do_not_contaminate_backward(self):
        torch.manual_seed(48)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=2, spatial_bias=True)
        module = SpatialAttention(4, 4, 2, cfg).eval()
        q = torch.randn(2, 2, 4, requires_grad=True)
        k = torch.randn(2, 2, 4, requires_grad=True)
        # Valid real pair has zero relative distance. Padding and the dummy
        # key must never create a giant relative coordinate for bias MLP.
        qp = torch.tensor([[[3e38, 0., 0.], [float("nan"), 0., 0.]],
                           [[3e38, 3e38, 0.], [3e38, 0., 0.]]], requires_grad=True)
        kp = torch.tensor([[[3e38, 0., 0.], [float("nan"), 0., 0.]],
                           [[float("nan"), 0., 0.], [float("nan"), 0., 0.]]],
                          requires_grad=True)
        qm = torch.tensor([[1, 0], [1, 1]], dtype=torch.bool)
        km = torch.tensor([[1, 0], [0, 0]], dtype=torch.bool)
        y = module(q, qp, qm, k, kp, km, query_chunk=1)
        expected = module.out(module.v(k[:1, :1]))
        torch.testing.assert_close(y[:1, :1], expected)
        self.assertTrue((y[0, 1] == 0).all() and (y[1] == 0).all())
        variables = (q, k, qp, kp, *module.parameters())
        for g in torch.autograd.grad(y.square().sum(), variables):
            self.assertTrue(torch.isfinite(g).all())

    def test_inactive_query_projection_matches_removed_rows(self):
        # Real queries with an empty memory and padding queries have no
        # contribution. The old path could return [finite, zero, ...]
        # while SDPA and its projections produced NaN parameter gradients.
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=1, qkv_bias=True, spatial_bias=False,
                   dropout=0.0, projection_dropout=0.0)
        for amp in (False, True):
            for chunk in (1, 4):
                with self.subTest(amp=amp, chunk=chunk):
                    module = SpatialAttention(1, 1, 1, cfg).eval()
                    with torch.no_grad():
                        module.q.weight.fill_(1.)
                        module.q.bias.fill_(2e38)
                        module.k.weight.fill_(2.)
                        module.k.bias.zero_()
                        module.v.weight.fill_(1.)
                        module.v.bias.zero_()
                        module.out.weight.fill_(1.)
                        module.out.bias.fill_(.125)
                    ref = deepcopy(module)
                    q = torch.tensor([[[-2e38], [float("nan")]],
                                      [[2e38], [float("inf")]]], requires_grad=True)
                    k = torch.tensor([[[1.], [2.], [float("nan")]],
                                      [[float("inf")], [float("nan")], [0.]]],
                                     requires_grad=True)
                    qm = torch.tensor([[True, False], [True, True]])
                    km = torch.tensor([[True, True, False], [False, False, False]])
                    qr = q[:1, :1].detach().clone().requires_grad_()
                    kr = k[:1, :2].detach().clone().requires_grad_()
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                        kv = module.project_kv(k, km)
                        y = module.attend_projected(q, None, qm, None, km, kv,
                                                    query_chunk=chunk)
                        yr = ref(qr, None, qm[:1, :1], kr, None, km[:1, :2],
                                 query_chunk=chunk)
                    torch.testing.assert_close(y[:1, :1], yr)
                    self.assertTrue((y[0, 1] == 0).all() and (y[1] == 0).all())
                    # A nonzero upstream gradient on ignored outputs is
                    # still zeroed; do not hide failures using a loss mask.
                    y.float().sum().backward()
                    yr.float().sum().backward()
                    for actual, expected in zip(module.parameters(), ref.parameters()):
                        self.assertTrue(torch.isfinite(actual.grad).all())
                        torch.testing.assert_close(actual.grad, expected.grad,
                                                   rtol=.02 if amp else 2e-5, atol=1e-6)
                    for full, part, valid in ((q, qr, qm & km.any(-1)[:, None]),
                                               (k, kr, km)):
                        self.assertTrue(torch.isfinite(full.grad).all())
                        torch.testing.assert_close(full.grad[valid], part.grad.flatten(0, 1),
                                                   rtol=.02 if amp else 2e-5, atol=1e-6)
                        self.assertTrue((full.grad[~valid] == 0).all())

    def test_spatial_bias_ignored_hidden_rows_match_removed_edges(self):
        # All real pairs have a large finite delta cancelling the first
        # affine bias. A rejected pair has zero geometry but would run
        # 2e38 through the second affine/activation, overflowing.
        torch.manual_seed(49)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=1, spatial_bias=True, bias_hidden_dims=[1, 1],
                   dropout=0.0, projection_dropout=0.0)
        module = SpatialAttention(1, 1, 1, cfg).eval()
        with torch.no_grad():
            module.bias.first.weight.zero_()
            module.bias.first.weight[0, 0] = 1.
            module.bias.first.bias.fill_(2e38)
            module.bias.linears[1].weight.fill_(2.)
            module.bias.linears[1].bias.zero_()
            module.bias.last.weight.fill_(1.)
            module.bias.last.bias.zero_()
        ref = deepcopy(module)
        q = torch.tensor([[[float("nan")], [.2]], [[.3], [.4]]], requires_grad=True)
        k = torch.tensor([[[float("inf")], [.5], [1.]], [[.2], [.3], [.4]]],
                         requires_grad=True)
        qp = torch.tensor([[[float("nan"), 0., 0.], [-2e38, 0., 0.]],
                           [[2e38, 0., 0.], [3e38, 0., 0.]]], requires_grad=True)
        kp = torch.tensor([[[float("nan"), 0., 0.], [0., 0., 0.], [0., 0., 0.]],
                           [[float("nan"), 0., 0.]] * 3], requires_grad=True)
        qm = torch.tensor([[False, True], [True, True]])
        km = torch.tensor([[False, True, True], [False, False, False]])
        qr, qpr, kr, kpr = [x.detach().clone().requires_grad_() for x in
                            (q[:1, 1:], qp[:1, 1:], k[:1, 1:], kp[:1, 1:])]
        y = module(q, qp, qm, k, kp, km, query_chunk=1)
        yr = ref(qr, qpr, qm[:1, 1:], kr, kpr, km[:1, 1:], query_chunk=2)
        torch.testing.assert_close(y[:1, 1:], yr)
        y.sum().backward()
        yr.sum().backward()
        for a, b in zip(module.parameters(), ref.parameters()):
            self.assertTrue(torch.isfinite(a.grad).all())
            torch.testing.assert_close(a.grad, b.grad, rtol=2e-5, atol=2e-6)
        active = qm & km.any(-1)[:, None]
        for a, b, valid in ((q, qr, active), (qp, qpr, active),
                            (k, kr, km), (kp, kpr, km)):
            self.assertTrue(torch.isfinite(a.grad).all())
            torch.testing.assert_close(a.grad[valid], b.grad.flatten(0, 1),
                                       rtol=2e-5, atol=2e-6)
            self.assertTrue((a.grad[~valid] == 0).all())
        self.assertTrue((y[~active] == 0).all())
        self.assertGreater(kp.grad[0, 1:].abs().sum().item(), 0.)

    def test_attention_query_checkpoint_matches_whole_attention(self):
        from rgformer import attention
        from torch.utils.checkpoint import checkpoint

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append(True)
            for bf16 in modes:
                for bias, frozen in ((True, False), (False, False), (True, True)):
                    with self.subTest(device=device, bf16=bf16,
                                      bias=bias, frozen=frozen):
                        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
                        cfg.update(head_dim=3, spatial_bias=bias, dropout=.15,
                                   projection_dropout=.2)
                        torch.manual_seed(10603)
                        module = SpatialAttention(8, 6, 2, cfg).to(device)
                        module.train(not frozen).requires_grad_(not frozen)
                        qm = torch.tensor([[1,1,0,1,1,0,1],
                                           [1,1,1,1,1,1,1]],dtype=torch.bool,device=device)
                        km = torch.tensor([[1,0,1,1,0,1,1,1,0],
                                           [0,0,0,0,0,0,0,0,0]],dtype=torch.bool,device=device)
                        x0 = torch.randn(2,7,8,device=device).masked_fill(~qm[...,None],float("nan"))
                        y0 = torch.randn(2,9,6,device=device).masked_fill(~km[...,None],float("nan"))
                        qp0 = torch.randn(2,7,3,device=device)
                        kp0 = torch.randn(2,9,3,device=device)
                        # Coincident valid pair, plus padding and a whole
                        # empty sample: no spurious geometry/bias gradients.
                        kp0[0,0] = qp0[0,0]
                        qp0 = qp0.masked_fill(~qm[...,None],float("nan"))
                        kp0 = kp0.masked_fill(~km[...,None],float("nan"))
                        upstream = torch.randn(2,7,8,device=device)
                        results = []
                        for split in (False, True):
                            inputs = [v.detach().clone().requires_grad_()
                                      for v in (x0,y0,qp0,kp0)]
                            x,y,qp,kp = inputs
                            module.zero_grad(set_to_none=True)
                            calls, counts = [], dict.fromkeys(("q","k","v"),0)
                            def hook(name):
                                def record(*args):
                                    counts[name] += 1
                                return record
                            handles = [getattr(module,n).register_forward_hook(hook(n))
                                       for n in counts]
                            def observe(fn,*args,**kw):
                                self.assertEqual(fn.__name__,"_attend_chunk")
                                self.assertFalse(kw["use_reentrant"])
                                self.assertTrue(kw["preserve_rng_state"])
                                calls.append(args)
                                return checkpoint(fn,*args,**kw)
                            torch.manual_seed(10604)
                            try:
                                with patch.object(attention,"checkpoint",observe):
                                    with torch.autocast(device,dtype=torch.bfloat16,enabled=bf16):
                                        args = (x,qp,qm,y,kp,km)
                                        if split:
                                            out = module(*args,query_chunk=3,checkpoint_chunks=True)
                                        else:
                                            out = checkpoint(module,*args,query_chunk=3,
                                                use_reentrant=False,preserve_rng_state=True)
                                    self.assertTrue(all(n==1 for n in counts.values()))
                                    if split:
                                        self.assertEqual([a[0].shape[-2] for a in calls],[3,3,1])
                                        self.assertTrue(all(a[1] is calls[0][1] and
                                            a[2] is calls[0][2] and a[1].shape[-2]==9
                                            and a[2].shape[-2]==9 for a in calls))
                                        self.assertTrue(all(a[0].requires_grad and
                                            a[1].requires_grad and a[2].requires_grad for a in calls))
                                        if bias:
                                            self.assertTrue(all(a[3].requires_grad and
                                                a[4] is calls[0][4] for a in calls))
                                        else:
                                            self.assertTrue(all(a[3] is None and a[4] is None
                                                                for a in calls))
                                    else:
                                        self.assertEqual(calls,[])
                                    fwd_rng = torch.get_rng_state().clone()
                                    fwd_cuda = (torch.cuda.get_rng_state().clone()
                                                if device=="cuda" else None)
                                    loss = (out.float()*upstream).mean()
                                    loss.backward()
                            finally:
                                for h in handles:
                                    h.remove()
                            self.assertTrue(all(n==(1 if split else 2) for n in counts.values()))
                            active = qm & km.any(-1)[:,None]
                            self.assertTrue(torch.isfinite(out).all().item())
                            self.assertTrue((out[~active]==0).all().item())
                            self.assertTrue((x.grad[~active]==0).all().item())
                            self.assertTrue((y.grad[~km]==0).all().item())
                            if bias:
                                self.assertTrue((qp.grad[~active]==0).all().item())
                                self.assertTrue((kp.grad[~km]==0).all().item())
                                self.assertGreater(qp.grad.abs().sum().item(),0.)
                            else:
                                self.assertIsNone(qp.grad)
                                self.assertIsNone(kp.grad)
                            self.assertGreater(x.grad.abs().sum().item(),0.)
                            self.assertGreater(y.grad.abs().sum().item(),0.)
                            grads = [v.grad for v in (*inputs,*module.parameters())]
                            self.assertTrue(all(g is None or torch.isfinite(g).all().item()
                                                for g in grads))
                            results.append((out.detach(),loss.detach(),
                                tuple(g.detach().clone() if g is not None else None for g in grads),
                                (fwd_rng,fwd_cuda,torch.get_rng_state().clone(),
                                 torch.cuda.get_rng_state().clone() if device=="cuda" else None)))
                        old,new = results
                        value_tol = (dict(rtol=0,atol=0) if device=="cpu" else
                                     dict(rtol=.02 if bf16 else 2e-5,atol=2e-6))
                        grad_tol = dict(rtol=.02 if bf16 else 5e-5,
                                        atol=2e-5 if bf16 else 2e-6)
                        for a,b in zip(old[:2],new[:2]):
                            torch.testing.assert_close(a,b,**value_tol)
                        for a,b in zip(old[2],new[2]):
                            self.assertEqual(a is None,b is None)
                            if a is not None:
                                torch.testing.assert_close(a,b,**grad_tol)
                        for a,b in zip(old[3],new[3]):
                            self.assertEqual(a is None,b is None)
                            if a is not None:
                                self.assertTrue(torch.equal(a,b))
                        if frozen:
                            self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_attention_query_checkpoint_inactive_paths(self):
        from rgformer import attention
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        module = SpatialAttention(8,8,2,cfg).eval()
        x = torch.randn(1,5,8,requires_grad=True)
        xyz = torch.randn(1,5,3)
        mask = torch.ones(1,5,dtype=torch.bool)
        with patch.object(attention,"checkpoint",
                          side_effect=AssertionError("unnecessary checkpoint")):
            # The public flag does not introduce an extra frame for a
            # single query block. The caller can retain whole-module cp.
            a = module(x,xyz,mask,x,xyz,mask,query_chunk=5,checkpoint_chunks=True)
            a.square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all().item())
            with torch.no_grad():
                a = module(x,xyz,mask,x,xyz,mask,query_chunk=2,checkpoint_chunks=True)
                b = module(x,xyz,mask,x,xyz,mask,query_chunk=2)
            torch.testing.assert_close(a,b,rtol=0,atol=0)


    def test_same_set_attention_shares_live_preparation_and_replay(self):
        from torch.utils.checkpoint import checkpoint

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False, True] if (device == "cpu" or
                                      torch.cuda.is_bf16_supported()) else [False]
            for bf16 in modes:
                for bias, replay, frozen in ((True, "direct", False),
                                              (True, "whole", False),
                                              (True, "chunks", False),
                                              (False, "chunks", True)):
                    with self.subTest(device=device, bf16=bf16, bias=bias,
                                      replay=replay, frozen=frozen):
                        torch.manual_seed(16201)
                        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
                        cfg.update(head_dim=4, spatial_bias=bias, dropout=.15,
                                   projection_dropout=.2)
                        module = SpatialAttention(8, 8, 2, cfg).to(device)
                        module.train(not frozen).requires_grad_(not frozen)
                        mask = torch.tensor([[1, 0, 1, 1, 0, 1, 1],
                                             [0, 0, 0, 0, 0, 0, 0]],
                                            dtype=torch.bool, device=device)
                        # Non-contiguous input plus mixed/fully empty banks.
                        # Padding cannot enter any affine or spatial bias.
                        x0 = torch.randn(2, 8, 7, device=device).transpose(1, 2)
                        x0.masked_fill_(~mask[..., None], float("nan"))
                        if bf16:
                            x0 = x0.to(torch.bfloat16)
                        self.assertFalse(x0.is_contiguous())
                        p0 = torch.randn(2, 7, 3, device=device)
                        p0[:, 2] = p0[:, 0]
                        p0 = p0.masked_fill(~mask[..., None], float("nan"))
                        upstream = torch.randn(2, 7, 8, device=device)
                        outcomes = []
                        for shared in (False, True):
                            module.zero_grad(set_to_none=True)
                            x = x0.detach().clone().requires_grad_()
                            pos = p0.detach().clone().requires_grad_()
                            # Distinct mask objects select the original
                            # independent path without changing its values
                            # or the feature/coordinate autograd leaves.
                            km = mask if shared else mask.clone()
                            inputs = {}
                            def record(name):
                                def hook(_, args):
                                    inputs.setdefault(name, []).append(args[0])
                                return hook
                            handles = [getattr(module, name).register_forward_pre_hook(record(name))
                                       for name in ("q", "k", "v")]
                            args = (x, pos, mask, x, pos, km)
                            torch.manual_seed(16202)
                            if device == "cuda":
                                torch.cuda.manual_seed_all(16202)
                            try:
                                with patch.object(module, "_attend_chunk",
                                                  wraps=module._attend_chunk) as chunks:
                                    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                        if replay == "whole":
                                            y = checkpoint(module, *args, query_chunk=3,
                                                           use_reentrant=False, preserve_rng_state=True)
                                        else:
                                            y = module(*args, query_chunk=3,
                                                       checkpoint_chunks=replay == "chunks")
                                    q, k, v = (inputs[n][0] for n in ("q", "k", "v"))
                                    self.assertIs(k, v)
                                    self.assertEqual(q is k, shared)
                                    self.assertEqual(q.dtype, x.dtype)
                                    self.assertTrue((q[~mask] == 0).all())
                                    forward_chunks = [c.args for c in chunks.call_args_list]
                                    self.assertEqual([a[0].shape[-2] for a in forward_chunks],
                                                     [3, 3, 1])
                                    self.assertTrue(all(a[1].shape[-2] == 7 for a in forward_chunks))
                                    if bias:
                                        for a in forward_chunks:
                                            self.assertEqual(a[3].dtype, torch.float32)
                                            self.assertEqual(a[4].dtype, torch.float32)
                                            self.assertEqual(
                                                a[3].untyped_storage().data_ptr() ==
                                                a[4].untyped_storage().data_ptr(), shared)
                                            self.assertTrue(a[3].requires_grad and a[4].requires_grad)
                                    else:
                                        self.assertTrue(all(a[3] is None and a[4] is None
                                                            for a in forward_chunks))
                                    rng = torch.get_rng_state().clone()
                                    cuda_rng = (torch.cuda.get_rng_state().clone()
                                                if device == "cuda" else None)
                                    loss = (y.float() * upstream).sum()
                                    loss.backward()
                                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                                    if cuda_rng is not None:
                                        self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state()))
                                    # Chunk replay does not reconstruct Q/K/V
                                    # or the full masked coordinate tensor.
                                    self.assertTrue(all(len(vs) == (2 if replay == "whole" else 1)
                                                        for vs in inputs.values()))
                                    if replay == "whole":
                                        self.assertEqual(inputs["q"][1] is inputs["k"][1], shared)
                            finally:
                                for h in handles:
                                    h.remove()
                            self.assertTrue(torch.isfinite(y).all())
                            self.assertTrue((y[~mask] == 0).all())
                            self.assertTrue(torch.isfinite(x.grad).all())
                            self.assertTrue((x.grad[~mask] == 0).all())
                            self.assertGreater(x.grad[mask].abs().sum().item(), 0.)
                            if bias:
                                self.assertTrue(torch.isfinite(pos.grad).all())
                                self.assertTrue((pos.grad[~mask] == 0).all())
                                self.assertGreater(pos.grad[mask].abs().sum().item(), 0.)
                            else:
                                self.assertIsNone(pos.grad)
                            grads = [v.grad for v in (x, pos, *module.parameters())]
                            if not frozen:
                                for projection in (module.q, module.k, module.v):
                                    self.assertGreater(projection.weight.grad.abs().sum().item(), 0.)
                            self.assertTrue(all(g is None or torch.isfinite(g).all() for g in grads))
                            outcomes.append((y.detach(), tuple(g.clone() if g is not None else None
                                                               for g in grads), rng, cuda_rng))
                        old, new = outcomes
                        torch.testing.assert_close(old[0], new[0], rtol=0 if device == "cpu" else 2e-5,
                                                   atol=0 if device == "cpu" else 2e-6)
                        tol = dict(rtol=.04 if bf16 else 5e-5, atol=.016 if bf16 else 3e-6)
                        for a, b in zip(old[1], new[1]):
                            self.assertEqual(a is None, b is None)
                            if a is not None:
                                torch.testing.assert_close(a, b, **tol)
                        for a, b in zip(old[2:], new[2:]):
                            self.assertEqual(a is None, b is None)
                            if a is not None:
                                self.assertTrue(torch.equal(a, b))

    def test_static_attention_pairs_budget_identity_and_live_fallback(self):
        from rgformer import attention

        prepare = attention._prepare_static_attention_pairs
        original = attention._spatial_edge_features
        torch.manual_seed(16603)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=2, spatial_bias=True, dropout=0., projection_dropout=0.)
        module = SpatialAttention(4, 4, 2, cfg).eval()
        mask = torch.tensor([[True, True, False, True, True],
                             [False, False, False, False, False]])
        xyz = torch.randn(2, 5, 3)
        xyz[0, 1] = xyz[0, 0]
        xyz[~mask] = float("nan")
        x = torch.randn(2, 5, 4)
        x[~mask] = float("nan")
        layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            bank = prepare(layout, mask, query_chunk=2)
        self.assertEqual(len(bank.chunks), 3)
        self.assertEqual([p.features.shape for p in bank.chunks],
                         [(2, 2, 5, 4), (2, 2, 5, 4), (2, 1, 5, 4)])
        self.assertEqual(sum(p.features.numel() * p.features.element_size() +
                             p.valid.numel() * p.valid.element_size()
                             for p in bank.chunks), 2 * 5 * 5 * 17)
        self.assertTrue(torch.equal(bank.chunks[0].features[0, 0, 1], torch.zeros(4)))
        prepared = layout._replace(same_set_pairs=bank)

        # Only the same query coordinate object AND mask may consume the
        # descriptor, and only with its original query partition.
        for qxyz, qmask, chunk, expected_calls in (
                (xyz, mask, 2, 0), (xyz.clone(), mask, 2, 3),
                (xyz, mask.clone(), 2, 3), (xyz, mask, 3, 2)):
            with self.subTest(chunk=chunk, calls=expected_calls), torch.no_grad():
                with patch.object(attention, "_spatial_edge_features", wraps=original) as calls:
                    actual = module(x, qxyz, qmask, x, xyz, mask,
                                    query_chunk=chunk, key_layout=prepared)
                    self.assertEqual(calls.call_count, expected_calls)
                expected = module(x, qxyz, qmask, x, xyz, mask,
                                  query_chunk=chunk, key_layout=layout)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertTrue(torch.isfinite(actual).all())
                self.assertTrue((actual[~qmask] == 0).all())

        # Budget counts actual retained storage (including padding).
        # Preserve every original full-cache choice. Regular partitions
        # can retain more rows by storing only the previously uncovered
        # distance suffix; legacy choices remain for other shapes.
        for batch, capacity, query_chunk, full, distances, compact in (
                (1, 128, 64, 2, 0, 0), (1, 384, 64, 2, 0, 4),
                (1, 1024, 128, 0, 2, 0), (1, 384, 128, 1, 0, 2),
                (1, 128, 128, 1, 0, 0),
                (4, 128, 64, 1, 1, 0), (4, 256, 256, 0, 1, 0),
                (5, 256, 256, 0, 0, 0)):
            with self.subTest(batch=batch, capacity=capacity), torch.no_grad():
                valid = torch.ones(batch, capacity, dtype=torch.bool)
                positions = torch.zeros(batch, capacity, 3)
                keys = attention.prepare_attention_keys(positions, valid, spatial_bias=True)
                with patch.object(attention, "_spatial_edge_features", wraps=original) as calls:
                    result = prepare(keys, valid, query_chunk=query_chunk)
                self.assertEqual(result is not None, bool(full + distances + compact))
                self.assertEqual(calls.call_count, full)
                if result is not None:
                    self.assertEqual(sum(isinstance(p, attention._AttentionPairChunk)
                                         for p in result.chunks), full)
                    self.assertEqual(sum(isinstance(p, attention._AttentionDistanceChunk)
                                         for p in result.chunks), distances)
                    self.assertEqual(sum(isinstance(p, attention._AttentionSuffixDistanceChunk)
                                         for p in result.chunks), compact)
                    bytes_used = sum(t.untyped_storage().nbytes()
                                     for p in result.chunks if p is not None for t in p)
                    self.assertLessEqual(bytes_used, attention._STATIC_ATTENTION_PAIR_BYTES)
                    if (batch, capacity, query_chunk) == (1, 384, 128):
                        self.assertEqual(bytes_used, 1032192)
                        self.assertEqual([p.distance.shape[2] for p in result.chunks[1:]],
                                         [256, 128])
                        self.assertTrue(all(p is not None for p in result.chunks))

        # A live coordinate graph must not enter the static cache. Its
        # actual self-attention gradients, including zero padding, remain.
        live = xyz.detach().clone().requires_grad_()
        live_layout = attention.prepare_attention_keys(live, mask, spatial_bias=True)
        with patch.object(attention, "_spatial_edge_features",
                          side_effect=AssertionError("unexpected static preparation")):
            self.assertIsNone(prepare(live_layout, mask, query_chunk=2))
            self.assertIsNone(prepare(layout._replace(positions=None), mask, query_chunk=2))
        actual = module(x, live, mask, x, live, mask,
                        query_chunk=2, key_layout=live_layout, checkpoint_chunks=True)
        actual.square().sum().backward()
        self.assertTrue(torch.isfinite(live.grad).all())
        self.assertGreater(live.grad[mask].abs().sum().item(), 0.)
        self.assertTrue((live.grad[~mask] == 0).all())

    def test_static_mirrored_distances_exact_directed_geometry_and_storage(self):
        from rgformer import attention

        # Wide, tiny, duplicate and signed-zero coordinates exercise the
        # original scaled FP32 norm as well as masked and reversed edges.
        xyz = torch.tensor([[
            [1e30, -1e30, 0.], [1e-40, -0., 2e-40], [1e30, -1e30, 0.],
            [0., 0., 0.], [-1e-40, 1e-40, -0.], [float("nan")] * 3,
            [-1e30, 1e30, 1e20], [-0., -0., 0.], [1., -2., 3.], [3., 2., -1.]],
            [[float("nan")] * 3] * 10], dtype=torch.float32)
        mask = torch.tensor([[True, True, True, True, True, False, True, True, True, True],
                             [False] * 10])
        layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
        norm = attention.spatial_norm
        # A tail-only distance/full cache, nonadjacent full caches, a
        # mixed plan, no cache, and an entirely cached anchor set.
        for budget in (0, 80, 340, 1360, 1600, 3400):
            with (self.subTest(budget=budget),
                  patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", budget),
                  patch.object(attention, "_compact_distance_count", return_value=0)):
                bank = attention._prepare_static_attention_pairs(layout, mask, query_chunk=3)
                if budget == 0:
                    self.assertIsNone(bank)
                    continue
                owned = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                         for chunk in bank.chunks if chunk is not None for t in chunk}
                if all(chunk is not None for chunk in bank.chunks):
                    self.assertEqual(bank.mirror_segments, ())
                    continue
                covered = []
                for segment in bank.mirror_segments:
                    covered.extend(range(segment.start, segment.end))
                    if segment.rows is not None:
                        storage = segment.rows.untyped_storage()
                        self.assertIn(storage.data_ptr(), owned)
                        self.assertEqual(storage.nbytes(), owned[storage.data_ptr()])
                        self.assertFalse(segment.rows.requires_grad)
                self.assertEqual(covered, list(range(10)))
                self.assertLessEqual(sum(owned.values()), budget)
                missing = sum(seg.end - seg.start for seg in bank.mirror_segments
                              if seg.rows is None)
                self.assertLess(missing, 10)
                for i, chunk in enumerate(bank.chunks):
                    if chunk is not None:
                        continue
                    start, end = i * 3, min(i * 3 + 3, 10)
                    args = (layout.positions[:, start:end], layout.positions,
                            mask[:, start:end], mask)
                    direct = attention._spatial_edge_features(*args)
                    with patch.object(attention, "spatial_norm", wraps=norm) as calls:
                        mirrored = attention._spatial_edge_features(
                            *args, mirror=attention._AttentionMirroredChunk(
                                start, end, bank.mirror_segments))
                    self.assertEqual(sum(c.args[0].numel() // 3 for c in calls.call_args_list),
                                     2 * (end - start) * missing)
                    self.assertTrue(mirrored.features.is_contiguous())
                    self.assertTrue(torch.equal(mirrored.features.view(torch.int32),
                                                direct.features.view(torch.int32)))
                    self.assertTrue(torch.equal(mirrored.valid, direct.valid))
                    self.assertTrue((mirrored.features[~direct.valid] == 0).all())

        # Very small legal query partitions can create too many distinct
        # cached storages. Keep their original two-tier cache, but leave
        # vacant slots on the original whole-chunk streamed path.
        xyz = torch.randn(1, 33, 3)
        mask = torch.ones(1, 33, dtype=torch.bool)
        layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
        with patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", 10 * 33 * 17):
            bank = attention._prepare_static_attention_pairs(layout, mask, query_chunk=1)
        self.assertEqual(sum(chunk is not None for chunk in bank.chunks), 10)
        self.assertEqual(bank.mirror_segments, ())
        self.assertEqual(sum(t.untyped_storage().nbytes()
                             for chunk in bank.chunks if chunk is not None for t in chunk),
                         10 * 33 * 17)

    def test_compact_static_distance_suffix_geometry_and_replay(self):
        from rgformer import attention
        from contextlib import nullcontext

        # Three equal query blocks; with B=2, M=12, Q=4 a full row
        # costs 1632 bytes, a full distance row 384, suffixes 256/128.
        # This covers mixed full+suffix, all-distance, missing rows,
        # exactly fitting budgets, and no-gain fallback.
        torch.manual_seed(17001)
        xyz = torch.tensor([[
            [1e30, -1e30, 0.], [1e-40, -0., 2e-40], [1e30, -1e30, 0.],
            [0., 0., 0.], [-1e-40, 1e-40, -0.], [float("nan")] * 3,
            [-1e30, 1e30, 1e20], [-0., -0., 0.], [1., -2., 3.], [3., 2., -1.],
            [1e-40, -0., 2e-40], [float("nan")] * 3],
            [[float("nan")] * 3] * 12], dtype=torch.float32)
        mask = torch.tensor([[True, True, True, True, True, False,
                              True, True, True, True, True, False], [False] * 12])
        layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
        norm = attention.spatial_norm
        full, distance, suffix = (attention._AttentionPairChunk,
                                  attention._AttentionDistanceChunk,
                                  attention._AttentionSuffixDistanceChunk)
        cases = (
            (383, None, 0),
            (384, (distance, None, None), 384),
            (640, (distance, suffix, None), 640),
            (768, (distance, suffix, suffix), 768),
            (1887, (full, None, None), 1632),
            (1888, (full, suffix, None), 1888),
            (2015, (full, suffix, None), 1888),
            (2016, (full, suffix, suffix), 2016),
            (4896, (full, full, full), 4896),
        )
        # 2015 is one byte short of all-row coverage.
        for budget, types, used in cases:
            with self.subTest(budget=budget), patch.object(
                    attention, "_STATIC_ATTENTION_PAIR_BYTES", budget):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    bank = attention._prepare_static_attention_pairs(
                        layout, mask, query_chunk=4)
                if types is None:
                    self.assertIsNone(bank)
                    continue
                self.assertEqual(tuple(type(p) if p is not None else None
                                       for p in bank.chunks), types)
                owned = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                         for p in bank.chunks if p is not None for t in p}
                self.assertEqual(sum(owned.values()), used)
                for seg in bank.mirror_segments:
                    if seg.rows is not None:
                        self.assertIn(seg.rows.untyped_storage().data_ptr(), owned)
                for i, chunk in enumerate(bank.chunks):
                    start, end = 4*i, 4*i+4
                    args = (layout.positions[:, start:end], layout.positions,
                            mask[:, start:end], mask)
                    direct = attention._spatial_edge_features(*args)
                    selected = attention._prepared_static_chunk(bank, start, end)
                    with patch.object(attention, "spatial_norm", wraps=norm) as calls:
                        if isinstance(selected, full):
                            rebuilt = selected
                        elif isinstance(selected, distance):
                            rebuilt = attention._spatial_edge_features(
                                *args, distance=selected.distance)
                        else:
                            rebuilt = attention._spatial_edge_features(
                                *args, mirror=selected)
                    missing = sum(p is None for p in bank.chunks) * 4
                    self.assertEqual(sum(c.args[0].numel() // 3
                                         for c in calls.call_args_list),
                                     2*4*missing if chunk is None else 0)
                    self.assertTrue(torch.equal(rebuilt.features.view(torch.int32),
                                                direct.features.view(torch.int32)))
                    self.assertTrue(torch.equal(rebuilt.valid, direct.valid))
                    self.assertTrue(rebuilt.features.is_contiguous())
                    if isinstance(chunk, suffix):
                        self.assertEqual(chunk.distance.shape, (2, 4, 12-start, 1))
                        self.assertEqual(chunk.distance.untyped_storage().nbytes(),
                                         chunk.distance.numel()*4)
                        self.assertFalse(chunk.distance.requires_grad)

        # Direct block-checkpoint path exercises compact inputs to the
        # existing SDPA/learned bias with the same query partition/RNG.
        # Use moderate coordinates for the learned network; extreme
        # geometry above is checked separately without learned overflow.
        xyz = torch.randn(2, 12, 3)
        xyz[0, 2] = xyz[0, 0]
        xyz[~mask] = float("nan")
        layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=2, spatial_bias=True, dropout=.15, projection_dropout=.1)
        module = SpatialAttention(4, 4, 2, cfg).train()
        source = torch.randn(2, 12, 4)
        source[~mask] = float("nan")
        for amp, cp in ((False, False), (True, True)):
            results = []
            for policy in ("stream", "legacy", "compact"):
                module.zero_grad(set_to_none=True)
                x = source.clone().requires_grad_()
                with (patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", 2016),
                      patch.object(attention, "_compact_distance_count", return_value=0)
                      if policy == "legacy" else nullcontext()):
                    bank = (None if policy == "stream" else
                            attention._prepare_static_attention_pairs(layout, mask, query_chunk=4))
                keys = layout._replace(same_set_pairs=bank)
                torch.manual_seed(17002)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                    y = module(x, xyz, mask, x, xyz, mask, query_chunk=4,
                               checkpoint_chunks=cp, key_layout=keys)
                    fwd_rng = torch.get_rng_state().clone()
                    y.float().square().sum().backward()
                self.assertTrue(torch.isfinite(y).all())
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue((y[~mask] == 0).all())
                self.assertTrue((x.grad[~mask] == 0).all())
                results.append((y.detach(), x.grad.clone(), tuple(p.grad.clone()
                                for p in module.parameters()), fwd_rng,
                                torch.get_rng_state().clone()))
            for new in results[1:]:
                old = results[0]
                torch.testing.assert_close(new[0], old[0], rtol=0, atol=0)
                tol = dict(rtol=.05 if amp else 3e-5, atol=.02 if amp else 2e-6)
                torch.testing.assert_close(new[1], old[1], **tol)
                for x, y in zip(new[2], old[2]):
                    torch.testing.assert_close(x, y, **tol)
                self.assertTrue(torch.equal(new[3], old[3]))
                self.assertTrue(torch.equal(new[4], old[4]))

        # A distinct query object/partition and live coordinates must not
        # consume a compact plan, even with equal values and shared storage.
        with patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", 2016):
            bank = attention._prepare_static_attention_pairs(layout, mask, query_chunk=4)
        keys = layout._replace(same_set_pairs=bank)
        module.eval()
        x = source.nan_to_num()
        with torch.no_grad(), patch.object(attention, "_prepared_static_chunk",
                                           side_effect=AssertionError("foreign cache")):
            for qxyz, qmask, partition in ((xyz.view_as(xyz), mask, 4),
                                           (xyz, mask.clone(), 4), (xyz, mask, 3)):
                y = module(x, qxyz, qmask, x, xyz, mask, query_chunk=partition,
                           key_layout=keys)
                ref = module(x, qxyz, qmask, x, xyz, mask, query_chunk=partition,
                             key_layout=layout)
                torch.testing.assert_close(y, ref, rtol=0, atol=0)
        live = xyz.clone().requires_grad_()
        live_keys = attention.prepare_attention_keys(live, mask, spatial_bias=True)
        self.assertIsNone(attention._prepare_static_attention_pairs(
            live_keys, mask, query_chunk=4))
        y = module(x, live, mask, x, live, mask, query_chunk=4,
                   checkpoint_chunks=True, key_layout=live_keys)
        y.square().sum().backward()
        self.assertTrue(torch.isfinite(live.grad).all())
        self.assertGreater(live.grad[mask].abs().sum().item(), 0.)
        self.assertTrue((live.grad[~mask] == 0).all())

    def test_ragged_compact_static_distance_geometry_and_replay(self):
        from rgformer import attention

        torch.manual_seed(17101)
        full, distance, compact = (attention._AttentionPairChunk,
                                   attention._AttentionDistanceChunk,
                                   attention._AttentionSuffixDistanceChunk)
        norm = attention.spatial_norm
        # B=2, original 3/3/3/1 partition. Full row 0/1/2:1020 B,
        # tail:340 B. With both ends full, compact gap costs 144+72 B.
        # A tail alone is also a valid reverse-edge source for row zero.
        cases = (
            (10, 3, 555, (None, None, None, full), 340),
            (10, 3, 556, (compact, None, None, full), 556),
            (10, 3, 700, (compact, compact, None, full), 700),
            (10, 3, 772, (compact, compact, compact, full), 772),
            (10, 3, 1503, (full, None, None, full), 1360),
            (10, 3, 1504, (full, compact, None, full), 1504),
            (10, 3, 1575, (full, compact, None, full), 1504),
            (10, 3, 1576, (full, compact, compact, full), 1576),
            (10, 3, 1600, (full, compact, compact, full), 1576),
            # No full row fits: ragged 4/4/3 distance triangle, including
            # a compact short tail, versus legacy rows 0 and 2.
            (11, 4, 648, (distance, compact, compact), 648),
            # No coverage gain: retain the old noncontiguous tail choice.
            (7, 3, 224, (distance, None, distance), 224),
        )
        for count, q, budget, types, used in cases:
            with self.subTest(count=count, q=q, budget=budget):
                xyz = torch.randn(2, count, 3)
                xyz[0, 0] = torch.tensor([1e30, -1e30, 0.])
                xyz[0, 1] = torch.tensor([1e-40, -0., 2e-40])
                xyz[0, 2] = xyz[0, 0]
                xyz[0, 3] = torch.tensor([-0., 0., -0.])
                xyz[0, 4] = torch.tensor([-1e-40, 1e-40, -0.])
                mask = torch.ones(2, count, dtype=torch.bool)
                mask[0, 5] = False
                mask[1] = False
                xyz[~mask] = float("nan")
                layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
                with (patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", budget),
                      torch.autocast("cpu", dtype=torch.bfloat16)):
                    bank = attention._prepare_static_attention_pairs(
                        layout, mask, query_chunk=q)
                self.assertEqual(tuple(type(p) if p is not None else None
                                       for p in bank.chunks), types)
                owned = {v.untyped_storage().data_ptr(): v.untyped_storage().nbytes()
                         for p in bank.chunks if p is not None for v in p}
                self.assertEqual(sum(owned.values()), used)
                self.assertLessEqual(used, budget)
                for seg in bank.mirror_segments:
                    if seg.rows is not None:
                        self.assertIn(seg.rows.untyped_storage().data_ptr(), owned)
                for i, chunk in enumerate(bank.chunks):
                    start, end = i*q, min((i+1)*q, count)
                    args = (layout.positions[:, start:end], layout.positions,
                            mask[:, start:end], mask)
                    direct = attention._spatial_edge_features(*args)
                    selected = attention._prepared_static_chunk(bank, start, end)
                    with patch.object(attention, "spatial_norm", wraps=norm) as calls:
                        if isinstance(selected, full):
                            rebuilt = selected
                        elif isinstance(selected, distance):
                            rebuilt = attention._spatial_edge_features(
                                *args, distance=selected.distance)
                        else:
                            rebuilt = attention._spatial_edge_features(*args, mirror=selected)
                    missing_keys = sum(min(q, count-j*q)
                                       for j, p in enumerate(bank.chunks) if p is None)
                    self.assertEqual(sum(c.args[0].numel()//3 for c in calls.call_args_list),
                                     2*(end-start)*missing_keys if chunk is None else 0)
                    self.assertTrue(torch.equal(rebuilt.features.view(torch.int32),
                                                direct.features.view(torch.int32)))
                    self.assertTrue(torch.equal(rebuilt.valid, direct.valid))
                    self.assertTrue(rebuilt.features.is_contiguous())
                    if isinstance(chunk, compact):
                        key_end = count-1 if count == 10 else count
                        self.assertEqual(chunk.distance.shape, (2, end-start, key_end-start, 1))
                        self.assertEqual(chunk.distance.untyped_storage().nbytes(),
                                         chunk.distance.numel()*4)

        # Exercise real learned bias, independent Q/K/V and original
        # 3/3/3/1 all-key SDPA blocks with direct query-block checkpoint.
        count, q = 10, 3
        xyz = torch.randn(2, count, 3)
        mask = torch.tensor([[True, False, True, True, True, False, True, True, False, True],
                             [False]*count])
        xyz[0, 2] = xyz[0, 0]
        xyz[~mask] = float("nan")
        source = torch.randn(2, count, 4)
        source[~mask] = float("nan")
        layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
        with patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", 1576):
            bank = attention._prepare_static_attention_pairs(layout, mask, query_chunk=q)
        cached = layout._replace(same_set_pairs=bank)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=2, spatial_bias=True, dropout=.15, projection_dropout=.1)
        module = SpatialAttention(4, 4, 2, cfg).train()
        for amp, cp in ((False, False), (True, True)):
            outcomes = []
            for keys in (layout, cached):
                module.zero_grad(set_to_none=True)
                x = source.clone().requires_grad_()
                torch.manual_seed(17102)
                with (patch.object(attention, "spatial_norm", wraps=norm) as calls,
                      patch.object(attention.F, "scaled_dot_product_attention",
                                   wraps=attention.F.scaled_dot_product_attention) as sdpa):
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                        y = module(x, xyz, mask, x, xyz, mask, query_chunk=q,
                                   key_layout=keys, checkpoint_chunks=cp)
                        rng = torch.get_rng_state().clone()
                        y.float().square().sum().backward()
                    self.assertEqual(calls.call_count, 0 if keys is cached else (8 if cp else 4))
                    self.assertEqual([c.args[0].shape[-2] for c in sdpa.call_args_list[:4]],
                                     [3, 3, 3, 1])
                    self.assertTrue(all(c.args[1].shape[-2] == count for c in sdpa.call_args_list))
                self.assertTrue(torch.isfinite(y).all() and torch.isfinite(x.grad).all())
                self.assertTrue((y[~mask] == 0).all() and (x.grad[~mask] == 0).all())
                outcomes.append((y.detach(), x.grad.clone(), tuple(p.grad.clone()
                                 for p in module.parameters()), rng, torch.get_rng_state().clone()))
            old, new = outcomes
            torch.testing.assert_close(old[0], new[0], rtol=0, atol=0)
            tol = dict(rtol=.05 if amp else 3e-5, atol=.02 if amp else 2e-6)
            torch.testing.assert_close(old[1], new[1], **tol)
            for lhs, rhs in zip(old[2], new[2]):
                torch.testing.assert_close(lhs, rhs, **tol)
            self.assertTrue(torch.equal(old[3], new[3]))
            self.assertTrue(torch.equal(old[4], new[4]))

        # Cached geometry is sample-local; live or foreign query identities
        # retain the unmodified differentiable path.
        module.eval()
        with torch.no_grad(), patch.object(attention, "_prepared_static_chunk",
                                           side_effect=AssertionError("foreign cache")):
            for qxyz, qmask, partition in ((xyz.view_as(xyz), mask, q),
                                           (xyz, mask.clone(), q), (xyz, mask, 4)):
                y = module(source, qxyz, qmask, source, xyz, mask, query_chunk=partition,
                           key_layout=cached)
                ref = module(source, qxyz, qmask, source, xyz, mask, query_chunk=partition,
                             key_layout=layout)
                torch.testing.assert_close(y, ref, rtol=0, atol=0)
        live = xyz.clone().requires_grad_()
        live_keys = attention.prepare_attention_keys(live, mask, spatial_bias=True)
        self.assertIsNone(attention._prepare_static_attention_pairs(live_keys, mask, query_chunk=q))
        y = module(source, live, mask, source, live, mask, query_chunk=q,
                   key_layout=live_keys, checkpoint_chunks=True)
        y.square().sum().backward()
        self.assertTrue(torch.isfinite(live.grad).all())
        self.assertGreater(live.grad[mask].abs().sum().item(), 0.)
        self.assertTrue((live.grad[~mask] == 0).all())

    def test_dense_cache_preparation_reuses_reverse_edges_without_storage_change(self):
        from contextlib import nullcontext
        from rgformer import attention

        norm = attention.spatial_norm
        prepare = attention._prepare_static_attention_pairs
        full = attention._AttentionPairChunk
        dense = attention._AttentionDistanceChunk
        suffix = attention._AttentionSuffixDistanceChunk
        cases = (
            (2, 10, 3, 3400, (full, full, full, full), 200, 128),
            (2, 10, 3, 1360, (full, None, None, full), 80, 74),
            (2, 10, 3, 1600, (full, suffix, suffix, full), 134, 128),
            (2, 7, 3, 224, (dense, None, dense), 56, 50),
            (1, 10, 1, 1700, (full,) * 10, 100, 100),
            (1, 1024, 128, 1048576, (dense, dense) + (None,) * 6,
             262144, 245760),
        )
        torch.manual_seed(17201)
        for batch, count, partition, budget, kinds, before, after in cases:
            with self.subTest(count=count, partition=partition, budget=budget):
                xyz = torch.randn(batch, count, 3)
                tiny = torch.nextafter(torch.tensor(0.), torch.tensor(1.))
                xyz[0, :6] = torch.tensor([
                    [0., -0., 0.], [tiny, -tiny, 0.],
                    [1e30, -1e30, 1e30], [-1e30, 1e30, -1e30],
                    [0., -0., 0.], [tiny, tiny, 0.],
                ])
                mask = torch.ones(batch, count, dtype=torch.bool)
                mask[0, -1] = False
                if batch > 1:
                    mask[1] = False
                xyz[~mask] = float("nan")
                layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
                banks = []
                for use_mirror, expected in ((False, before), (True, after)):
                    policy = (nullcontext() if use_mirror else
                              patch.object(attention, "_preparation_mirror", return_value=None))
                    with (policy, patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", budget),
                          torch.autocast("cpu", dtype=torch.bfloat16),
                          patch.object(attention, "spatial_norm", wraps=norm) as calls):
                        bank = prepare(layout, mask, query_chunk=partition)
                    self.assertEqual(sum(c.args[0].numel() // 3
                                         for c in calls.call_args_list), expected)
                    self.assertEqual(tuple(type(p) if p is not None else None
                                           for p in bank.chunks), kinds)
                    banks.append(bank)
                old, new = banks
                old_bytes = new_bytes = 0
                for index, (lhs, rhs) in enumerate(zip(old.chunks, new.chunks)):
                    if lhs is None:
                        continue
                    start = index * partition
                    end = min(start + partition, count)
                    for a, b in zip(lhs, rhs):
                        self.assertTrue(b.is_contiguous())
                        self.assertFalse(b.requires_grad)
                        self.assertEqual(b.untyped_storage().nbytes(), b.numel() * b.element_size())
                        old_bytes += a.untyped_storage().nbytes()
                        new_bytes += b.untyped_storage().nbytes()
                        self.assertTrue(torch.equal(a.view(torch.int32) if a.dtype == torch.float32 else a,
                                                    b.view(torch.int32) if b.dtype == torch.float32 else b))
                    args = (layout.positions[:, start:end], layout.positions,
                            mask[:, start:end], mask)
                    direct = attention._spatial_edge_features(*args)
                    resolved = attention._prepared_static_chunk(new, start, end)
                    if isinstance(resolved, full):
                        rebuilt = resolved
                    elif isinstance(resolved, dense):
                        rebuilt = attention._spatial_edge_features(*args, distance=resolved.distance)
                    else:
                        rebuilt = attention._spatial_edge_features(*args, mirror=resolved)
                    self.assertTrue(torch.equal(direct.features.view(torch.int32),
                                                rebuilt.features.view(torch.int32)))
                    self.assertTrue(torch.equal(direct.valid, rebuilt.valid))
                self.assertEqual(new_bytes, old_bytes)
                self.assertLessEqual(new_bytes, budget)

    def test_static_descriptor_writes_final_storage_without_delta_copy(self):
        from contextlib import nullcontext
        from rgformer import attention

        # Cache types are the existing production policies, not synthetic
        # alternate descriptors. Exercise a full cache, ordinary distances,
        # a mirrored hole, and compact rectangles with a full short tail.
        torch.manual_seed(17301)
        xyz = torch.randn(2, 10, 3)
        tiny = torch.nextafter(torch.tensor(0.), torch.tensor(1.))
        xyz[0, :6] = torch.tensor([
            [0., -0., 0.], [tiny, -tiny, 0.],
            [1e30, -1e30, 1e30], [-1e30, 1e30, -1e30],
            [0., -0., 0.], [tiny, tiny, 0.],
        ])
        mask = torch.tensor([[True, True, True, True, True, True, False,
                              True, False, True], [False] * 10])
        xyz[~mask] = float("nan")
        full = attention._AttentionPairChunk
        dense = attention._AttentionDistanceChunk
        mirrored = attention._AttentionMirroredChunk
        builder = attention._spatial_edge_features
        sub = torch.sub
        for inference in (False, True):
            with (torch.inference_mode() if inference else nullcontext(),
                  torch.autocast("cpu", dtype=torch.bfloat16)):
                layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
                positions = layout.positions
                for budget, compact in ((3400, True), (1600, False), (1600, True)):
                    policy = (nullcontext() if compact else
                              patch.object(attention, "_compact_distance_count", return_value=0))
                    with (policy, patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", budget)):
                        bank = attention._prepare_static_attention_pairs(
                            layout, mask, query_chunk=3)
                    for start in range(0, 10, 3):
                        end = min(start + 3, 10)
                        args = (positions[:, start:end], positions,
                                mask[:, start:end], mask)
                        with attention.fp32(positions):
                            expected = builder(*args)
                            prepared = attention._prepared_static_chunk(bank, start, end)
                            if isinstance(prepared, full):
                                kwargs = {"static": True}
                            elif isinstance(prepared, dense):
                                kwargs = {"distance": prepared.distance}
                            else:
                                self.assertIsInstance(prepared, mirrored)
                                kwargs = {"mirror": prepared}
                            # The displacement is produced directly into the
                            # final storage, not a standalone temporary.
                            with (patch.object(attention, "_spatial_edge_delta",
                                               side_effect=AssertionError("standalone delta")),
                                  patch.object(torch, "sub", wraps=sub) as subtract):
                                actual = builder(*args, **kwargs)
                            subtract.assert_called_once()
                            delta = subtract.call_args.kwargs["out"]
                            self.assertEqual(delta.untyped_storage().data_ptr(),
                                             actual.features.untyped_storage().data_ptr())
                            self.assertEqual(delta.shape[-1], 3)
                            self.assertEqual(delta.stride(-2), 4)
                            self.assertTrue(actual.features.is_contiguous())
                            self.assertEqual(actual.features.untyped_storage().nbytes(),
                                             actual.features.numel() * 4)
                            self.assertTrue(torch.equal(expected.features.view(torch.int32),
                                                        actual.features.view(torch.int32)))
                            self.assertTrue(torch.equal(expected.valid, actual.valid))
                            if isinstance(prepared, full):
                                self.assertTrue(torch.equal(actual.features.view(torch.int32),
                                                            prepared.features.view(torch.int32)))
        # Even an explicit static hint cannot send live coordinates through
        # an out= operation. Compare their full directed geometry VJP.
        q = torch.randn(2, 3, 3, requires_grad=True)
        k = torch.randn(2, 5, 3, requires_grad=True)
        qm, km = mask[:, :3], mask[:, :5]
        upstream = torch.randn(2, 3, 5, 4)
        reference = builder(q, k, qm, km)
        ref_grads = torch.autograd.grad((reference.features * upstream).sum(), (q, k))
        with patch.object(torch, "sub", side_effect=AssertionError("static out= on live xyz")):
            live = builder(q, k, qm, km, static=True)
        self.assertTrue(torch.equal(live.features, reference.features))
        grads = torch.autograd.grad((live.features * upstream).sum(), (q, k))
        for actual, expected in zip(grads, ref_grads):
            self.assertTrue(torch.equal(actual, expected))


    def test_uncached_static_attention_direct_geometry_and_live_fallback(self):
        from contextlib import nullcontext
        from rgformer import attention

        # Non-contiguous, distinct query/key positions and masks, including
        # a wholly empty key bank, wide finite and tiny displacements.
        torch.manual_seed(17401)
        qpos = torch.randn(2, 3, 5).transpose(1, 2)
        kpos = torch.randn(2, 3, 7).transpose(1, 2)
        qm = torch.tensor([[True, False, True, True, True], [True] * 5])
        km = torch.tensor([[True, True, False, True, True, False, True],
                           [False] * 7])
        active = qm & km.any(-1, keepdim=True)
        tiny = torch.nextafter(torch.tensor(0.), torch.tensor(1.))
        qpos[0, 0] = torch.tensor([0., -0., tiny])
        kpos[0, 0] = torch.tensor([-0., 0., -tiny])
        qpos[0, 2] = torch.tensor([1e30, -1e30, 1e30])
        kpos[0, 1] = torch.tensor([-1e30, 1e30, -1e30])
        qpos[~active] = float("nan")
        kpos[~km] = float("nan")
        qbits, kbits = (x.contiguous().view(torch.int32).clone() for x in (qpos, kpos))
        builder = attention._spatial_edge_features
        args = (qpos, kpos, active, km)
        for inference in (False, True):
            with (torch.inference_mode() if inference else nullcontext(),
                  torch.autocast("cpu", dtype=torch.bfloat16), attention.fp32(qpos)):
                expected = builder(*args)
                with (patch.object(attention, "_spatial_edge_delta",
                                   side_effect=AssertionError("streamed standalone delta")),
                      patch.object(torch, "sub", wraps=torch.sub) as subtract):
                    actual = builder(*args, static=True)
                subtract.assert_called_once()
                scratch = subtract.call_args.kwargs["out"]
                self.assertEqual(scratch.untyped_storage().data_ptr(),
                                 actual.features.untyped_storage().data_ptr())
                self.assertTrue(actual.features.is_contiguous())
                self.assertTrue(torch.equal(actual.features.view(torch.int32),
                                            expected.features.view(torch.int32)))
                self.assertTrue(torch.equal(actual.valid, expected.valid))
                self.assertTrue((actual.features[~actual.valid] == 0).all())
        self.assertTrue(torch.equal(qpos.contiguous().view(torch.int32), qbits))
        self.assertTrue(torch.equal(kpos.contiguous().view(torch.int32), kbits))

        # One-sided reverse-mode graphs must retain the live path. Compare
        # the geometry VJP and ensure no out= is attempted.
        for live_query in (False, True):
            q = qpos.detach().clone().requires_grad_(live_query)
            k = kpos.detach().clone().requires_grad_(not live_query)
            live = q if live_query else k
            upstream = torch.randn(2, 5, 7, 4)
            expected = builder(q, k, active, km)
            ge, = torch.autograd.grad((expected.features * upstream).sum(), live)
            with patch.object(torch, "sub", side_effect=AssertionError("live out=")):
                actual = builder(q, k, active, km, static=True)
            ga, = torch.autograd.grad((actual.features * upstream).sum(), live)
            self.assertTrue(torch.equal(actual.features, expected.features))
            self.assertTrue(torch.equal(ga, ge))
            self.assertTrue(torch.isfinite(ga).all())
            self.assertTrue((ga[~(active if live_query else km)] == 0).all())

        # Forward duals have requires_grad=False but are NOT static.
        # Compare the actual geometry primal/tangent and refuse a dual cache.
        fad = torch.autograd.forward_ad
        with fad.dual_level():
            pos = torch.randn(2, 5, 3)
            dual = fad.make_dual(pos, torch.randn_like(pos))
            self.assertFalse(dual.requires_grad)
            layout = attention.prepare_attention_keys(dual, qm, spatial_bias=True)
            self.assertIsNone(attention._prepare_static_attention_pairs(
                layout, qm, query_chunk=2))
            reference = builder(layout.positions[:, :2], layout.positions,
                                qm[:, :2], qm)
            with patch.object(torch, "sub", side_effect=AssertionError("dual out=")):
                actual = builder(layout.positions[:, :2], layout.positions,
                                 qm[:, :2], qm, static=True)
            p, d = fad.unpack_dual(actual.features)
            rp, rd = fad.unpack_dual(reference.features)
            self.assertIsNotNone(d)
            self.assertTrue(torch.equal(p, rp))
            self.assertTrue(torch.equal(d, rd))

    def test_uncached_static_attention_real_forward_backward_and_rng(self):
        from contextlib import nullcontext
        from rgformer import attention

        torch.manual_seed(17402)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=2, spatial_bias=True, dropout=.2, projection_dropout=.1)
        module = SpatialAttention(4, 6, 2, cfg).train()
        qm = torch.tensor([[True, False, True, True, True], [True] * 5])
        km = torch.tensor([[True, True, False, True, True, False, True],
                           [False] * 7])
        qpos, kpos = torch.randn(2, 5, 3), torch.randn(2, 7, 3)
        qpos[~qm] = float("nan")
        kpos[~km] = float("nan")
        q0, k0 = torch.randn(2, 5, 4), torch.randn(2, 7, 6)
        q0[~qm] = float("nan")
        k0[~km] = float("nan")
        builder = attention._spatial_edge_features
        def old_builder(*args, **kwargs):
            # EC-173's ordinary streamed path, not an alternate network.
            return builder(*args, **dict(kwargs, static=False))
        for amp, cp in ((False, False), (True, True)):
            outcomes = []
            for old in (True, False):
                module.zero_grad(set_to_none=True)
                q, k = (v.clone().requires_grad_() for v in (q0, k0))
                torch.manual_seed(17403)
                policy = (patch.object(attention, "_spatial_edge_features", old_builder)
                          if old else nullcontext())
                with (policy, patch.object(torch, "sub", wraps=torch.sub) as subtract,
                      patch.object(attention.F, "scaled_dot_product_attention",
                                   wraps=attention.F.scaled_dot_product_attention) as sdpa):
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                        # Actual independent projections; fixed K/V reader.
                        kv = module.project_kv(k, km)
                        y = module.attend_projected(
                            q, qpos, qm, kpos, km, kv, query_chunk=2,
                            checkpoint_chunks=cp)
                    state = torch.get_rng_state().clone()
                    y.float().square().sum().backward()
                    after = torch.get_rng_state().clone()
                    direct = sum("out" in c.kwargs for c in subtract.call_args_list)
                    self.assertEqual(direct, 0 if old else (6 if cp else 3))
                    self.assertGreaterEqual(sdpa.call_count, 3)
                    self.assertTrue(all(c.args[1].shape[-2] == 7
                                        for c in sdpa.call_args_list))
                self.assertTrue((y[~(qm & km.any(-1, keepdim=True))] == 0).all())
                gradients = (q.grad, k.grad, *(p.grad for p in module.parameters()))
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                outcomes.append((y.detach(), tuple(g.clone() for g in gradients), state, after))
            old, new = outcomes
            self.assertTrue(torch.equal(old[0], new[0]))
            for a, b in zip(old[1], new[1]):
                torch.testing.assert_close(a, b, rtol=.02 if amp else 2e-5,
                                           atol=.001 if amp else 2e-6)
            self.assertTrue(torch.equal(old[2], new[2]))
            self.assertTrue(torch.equal(old[3], new[3]))

    def test_static_distance_preparation_masks_owned_displacement(self):
        from contextlib import nullcontext
        from rgformer import attention

        torch.manual_seed(17404)
        xyz = torch.randn(2, 10, 3)
        tiny = torch.nextafter(torch.tensor(0.), torch.tensor(1.))
        xyz[0, :5] = torch.tensor([[0., -0., 0.], [tiny, -tiny, 0.],
                                   [1e30, 0., -1e30], [-1e30, 0., 1e30],
                                   [0., -0., 0.]])
        mask = torch.tensor([[True, True, True, True, True, False, True,
                              False, True, True], [False] * 10])
        xyz[~mask] = float("nan")
        layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
        original = attention._spatial_edge_delta
        norm = attention.spatial_norm
        original_mask = torch.Tensor.masked_fill_
        def legacy(q, k, active, km):
            valid = active[:, :, None] & km[:, None, :]
            delta = q[:, :, None, :] - k[:, None, :, :]
            return delta.masked_fill(~valid[..., None], 0), valid
        # Dense first row, mirrored dense row, and compact suffix/short tail.
        for budget, compact in ((320, False), (1600, False), (1600, True)):
            with self.subTest(budget=budget, compact=compact):
                policy = (nullcontext() if compact else patch.object(
                    attention, "_compact_distance_count", return_value=0))
                with (policy, patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", budget),
                      patch.object(attention, "_spatial_edge_delta", legacy)):
                    expected = attention._prepare_static_attention_pairs(
                        layout, mask, query_chunk=3)
                seen = []
                def mask_inplace(self, *args, **kwargs):
                    # Capture only independent contiguous 3-word storage,
                    # not the stride-4 view of a full cached descriptor.
                    if self.ndim == 4 and self.shape[-1] == 3 and self.is_contiguous():
                        seen.append((self.untyped_storage().data_ptr(), self.numel()))
                    return original_mask(self, *args, **kwargs)
                def check_delta(*args, **kwargs):
                    before = len(seen)
                    d, v = original(*args, **kwargs)
                    self.assertEqual(len(seen), before + 1)
                    self.assertEqual(seen[-1], (d.untyped_storage().data_ptr(), d.numel()))
                    self.assertTrue((d[~v] == 0).all())
                    return d, v
                policy = (nullcontext() if compact else patch.object(
                    attention, "_compact_distance_count", return_value=0))
                with (policy, patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", budget),
                      patch.object(torch.Tensor, "masked_fill_", mask_inplace),
                      patch.object(attention, "_spatial_edge_delta", check_delta),
                      patch.object(attention, "spatial_norm", wraps=norm)):
                    actual = attention._prepare_static_attention_pairs(
                        layout, mask, query_chunk=3)
                self.assertTrue(seen)
                self.assertEqual([type(c) for c in actual.chunks],
                                 [type(c) for c in expected.chunks])
                for a, b in zip(actual.chunks, expected.chunks):
                    if a is None:
                        continue
                    for x, y in zip(a, b):
                        self.assertEqual(x.untyped_storage().nbytes(),
                                         y.untyped_storage().nbytes())
                        self.assertTrue(torch.equal(x.view(torch.int32) if x.dtype == torch.float32 else x,
                                                    y.view(torch.int32) if y.dtype == torch.float32 else y))


    def test_live_attention_owned_displacement_preserves_autograd(self):
        from rgformer import attention

        torch.manual_seed(17501)
        qm = torch.tensor([[True, False, True, True], [True] * 4])
        km = torch.tensor([[True, True, False, True, False], [False] * 5])
        active = qm & km.any(-1, keepdim=True)
        # Noncontiguous positions, one empty bank and ignored nonfinite
        # coordinates. Keep the actual source storage untouched.
        q0 = torch.randn(2, 3, 4).transpose(1, 2)
        k0 = torch.randn(2, 3, 5).transpose(1, 2)
        q0[~active], k0[~km] = float("nan"), float("nan")
        upstream = torch.randn(2, 4, 5, 4)
        builder = attention._spatial_edge_features
        original = attention._spatial_edge_delta
        original_mask = torch.Tensor.masked_fill_

        def legacy(q, k, active, km):
            valid = active[:, :, None] & km[:, None, :]
            delta = q[:, :, None, :] - k[:, None, :, :]
            return delta.masked_fill(~valid[..., None], 0), valid

        def run(old, live_query, live_key, contiguous):
            q = (q0.contiguous() if contiguous else q0.clone()).requires_grad_(live_query)
            k = (k0.contiguous() if contiguous else k0.clone()).requires_grad_(live_key)
            # Both layouts are legitimate; determine whether the original
            # subtraction has the dense layout that can be reused.
            reuse = (q[:, :, None, :] - k[:, None, :, :]).is_contiguous()
            variables = tuple(x for x in (q, k) if x.requires_grad)
            before = tuple(x.detach().contiguous().view(torch.int32).clone()
                           for x in (q, k))
            seen = []
            def mask_inplace(self, *args, **kwargs):
                if self.shape == (2, 4, 5, 3):
                    seen.append(self.untyped_storage().data_ptr())
                return original_mask(self, *args, **kwargs)
            def inspect(*args):
                delta, valid = original(*args)
                if reuse:
                    self.assertEqual(seen[-1], delta.untyped_storage().data_ptr())
                    self.assertNotIn(seen[-1], (q.untyped_storage().data_ptr(),
                                                k.untyped_storage().data_ptr()))
                else:
                    self.assertFalse(seen)
                self.assertTrue(delta.requires_grad and delta.is_contiguous())
                return delta, valid
            policy = (patch.object(attention, "_spatial_edge_delta", legacy)
                      if old else patch.object(attention, "_spatial_edge_delta", inspect))
            with (policy, patch.object(torch.Tensor, "masked_fill_", mask_inplace),
                  patch.object(torch, "sub", side_effect=AssertionError("live out="))):
                pair = builder(q, k, active, km, static=True)
            self.assertEqual(len(seen), int(not old and reuse))
            self.assertTrue((pair.features[~pair.valid] == 0).all())
            for x, bits in zip((q, k), before):
                self.assertTrue(torch.equal(x.detach().contiguous().view(torch.int32), bits))
            # Actual descriptor VJP and second derivative. Use a finite
            # nonlinear loss with nonzero valid displacements.
            grads = torch.autograd.grad(
                ((pair.features * upstream).square()).sum(), variables,
                create_graph=True)
            second = torch.autograd.grad(sum(g.square().sum() for g in grads),
                                         variables)
            for g, h, mask in zip(grads, second,
                                  [m for enabled, m in ((live_query, active),
                                   (live_key, km)) if enabled]):
                self.assertTrue(torch.isfinite(g).all() and torch.isfinite(h).all())
                self.assertTrue((g[~mask] == 0).all() and (h[~mask] == 0).all())
            return pair.features.detach(), *[g.detach() for g in grads], *second

        for contiguous in (True, False):
            for live_query, live_key in ((True, False), (False, True), (True, True)):
                with self.subTest(live_query=live_query, live_key=live_key,
                                  contiguous=contiguous):
                    old = run(True, live_query, live_key, contiguous)
                    new = run(False, live_query, live_key, contiguous)
                    for expected, actual in zip(old, new):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        # Pure forward duals must keep their tangent even though reverse
        # requires_grad is False. Compare against the actual old mask.
        fad = torch.autograd.forward_ad
        for contiguous in (True, False):
            with fad.dual_level():
                q = fad.make_dual(q0.contiguous() if contiguous else q0,
                                  torch.randn_like(q0))
                k = fad.make_dual(k0.contiguous() if contiguous else k0,
                                  torch.randn_like(k0))
                with patch.object(attention, "_spatial_edge_delta", legacy):
                    old = builder(q, k, active, km, static=True)
                new = builder(q, k, active, km, static=True)
                p, d = fad.unpack_dual(new.features)
                ep, ed = fad.unpack_dual(old.features)
                self.assertIsNotNone(d)
                torch.testing.assert_close(p, ep, rtol=0, atol=0)
                torch.testing.assert_close(d, ed, rtol=0, atol=0)
                self.assertTrue((d[~new.valid] == 0).all())

    def test_attention_bias_uses_owned_masked_descriptor(self):
        from contextlib import nullcontext
        from rgformer import attention

        torch.manual_seed(17502)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=2, spatial_bias=True, bias_hidden_dims=[7, 5],
                   dropout=.2, projection_dropout=.1)
        module = SpatialAttention(4, 4, 2, cfg).train()
        qm = torch.tensor([[True, False, True, True, True], [True] * 5])
        km = torch.tensor([[True, True, False, True, True, False, True],
                           [False] * 7])
        q0, k0 = torch.randn(2, 5, 4), torch.randn(2, 7, 4)
        qp0, kp0 = torch.randn(2, 5, 3), torch.randn(2, 7, 3)
        q0[~qm], k0[~km] = float("nan"), float("nan")
        qp0[~qm], kp0[~km] = float("nan"), float("nan")
        bias = module.bias
        original_forward = bias.forward
        def legacy_bias(x, *, valid=None, _input_masked=False, _defer_final_mask=False):
            return original_forward(x, valid=valid)
        def legacy_delta(q, k, active, km):
            valid = active[:, :, None] & km[:, None, :]
            delta = q[:, :, None, :] - k[:, None, :, :]
            return delta.masked_fill(~valid[..., None], 0), valid

        # Static streamed/cached and live independent cross-memory reads.
        # A 3/3/1 partition exercises a short tail as well as both
        # complete and distance-only cache sources, under the old budget.
        for same, live, amp, cp, budget in (
                (False, False, False, False, 0),
                (False, True, False, False, 0),
                (False, True, True, True, 0),
                (True, False, False, False, 2000),
                (True, False, True, True, 700),
                (True, False, True, True, 500),
                (True, False, False, False, 400)):
            with self.subTest(same=same, live=live, amp=amp, cp=cp, budget=budget):
                outcomes = []
                for old in (True, False):
                    module.zero_grad(set_to_none=True)
                    q, k = (x.clone().requires_grad_() for x in (q0, k0))
                    qp, kp = (x.clone().requires_grad_(live) for x in (qp0, kp0))
                    if same:
                        q, qp = k, kp
                        query_mask = km
                        layout = attention.prepare_attention_keys(kp, km, spatial_bias=True)
                        with patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", budget):
                            pairs = attention._prepare_static_attention_pairs(
                                layout, km, query_chunk=3)
                        self.assertIsNotNone(pairs)
                        types = tuple(type(chunk).__name__ if chunk is not None else None
                                      for chunk in pairs.chunks)
                        self.assertEqual(types, {
                            2000: ("_AttentionPairChunk",) * 3,
                            700: ("_AttentionDistanceChunk", "_AttentionDistanceChunk",
                                  "_AttentionPairChunk"),
                            500: ("_AttentionSuffixDistanceChunk",
                                  "_AttentionSuffixDistanceChunk", "_AttentionPairChunk"),
                            400: ("_AttentionSuffixDistanceChunk", None,
                                  "_AttentionPairChunk"),
                        }[budget])
                        layout = layout._replace(same_set_pairs=pairs)
                    else:
                        query_mask = qm
                        layout = None
                    seen, pointers = [], []
                    def before_bias(_module, args, kwargs):
                        x, = args
                        valid = kwargs["valid"]
                        self.assertTrue(kwargs["_input_masked"])
                        self.assertTrue((x[~valid] == 0).all())
                        # Keep the descriptor live only until its first
                        # affine, so allocator reuse cannot fool the test.
                        pointers.append(x)
                    def before_first(_module, args):
                        x, = args
                        desc = pointers.pop()
                        same_storage = (desc.untyped_storage().data_ptr()
                                        == x.untyped_storage().data_ptr())
                        seen.append(same_storage)
                        self.assertEqual(same_storage, not old)
                    h1 = bias.register_forward_pre_hook(before_bias, with_kwargs=True)
                    h2 = bias.first.register_forward_pre_hook(before_first)
                    torch.manual_seed(17503)
                    try:
                        with (patch.object(bias, "forward", legacy_bias) if old else nullcontext(),
                              patch.object(attention, "_spatial_edge_delta", legacy_delta)
                              if old else nullcontext()):
                            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                                y = module(q, qp, query_mask, k, kp, km, query_chunk=3,
                                           checkpoint_chunks=cp, key_layout=layout)
                            state = torch.get_rng_state().clone()
                            y.float().square().sum().backward()
                            after = torch.get_rng_state().clone()
                    finally:
                        h1.remove()
                        h2.remove()
                    self.assertEqual(len(seen), 2 * (2 if cp else 1) if not same
                                     else 3 * (2 if cp else 1))
                    self.assertFalse(pointers)
                    variables = ((k,) if same else (q, k)) + (
                        (qp, kp) if live else ()) + tuple(module.parameters())
                    grads = tuple(v.grad for v in variables)
                    self.assertTrue(all(g is not None and torch.isfinite(g).all()
                                        for g in grads))
                    self.assertTrue((y[~(query_mask & km.any(-1, keepdim=True))] == 0).all())
                    outcomes.append((y.detach(), tuple(g.clone() for g in grads),
                                     state, after))
                old, new = outcomes
                self.assertTrue(torch.equal(old[0], new[0]))
                for a, b in zip(old[1], new[1]):
                    torch.testing.assert_close(a, b, rtol=.02 if amp else 2e-5,
                                               atol=.001 if amp else 2e-6)
                self.assertTrue(torch.equal(old[2], new[2]))
                self.assertTrue(torch.equal(old[3], new[3]))

    def test_spatial_sdpa_mask_owned_layout_and_derivatives(self):
        from rgformer.attention import _spatial_sdpa_mask, prepare_attention_keys

        # Include single-head and single-key/query cases: contiguity alone
        # can allow a nonunit stride on a singleton key dimension.
        torch.manual_seed(17601)
        for queries, keys, heads in ((3, 5, 4), (1, 5, 2), (3, 1, 4),
                                     (3, 5, 1), (1, 1, 1)):
            qm = torch.ones(2, queries, dtype=torch.bool)
            km = torch.ones(2, keys, dtype=torch.bool)
            qm[0, -1] = False
            if keys > 1:
                km[0, -1] = False
            km[1] = False
            safe = prepare_attention_keys(None, km, spatial_bias=False).safe_keys
            valid = qm[:, :, None] & km[:, None, :]
            raw0 = torch.randn(2, queries, keys, heads)
            # Invalid final affine values must not enter the actual mask.
            raw0[~valid] = float("nan")
            raw0[1, 0, 0] = float("inf")
            if valid.any():
                raw0[valid] = -0.0

            def legacy(raw, dtype):
                return (raw.masked_fill(~valid[..., None], 0)
                        .permute(0, 3, 1, 2).to(dtype)
                        .masked_fill(~safe[:, None, None, :], -torch.inf))

            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(q=queries, k=keys, h=heads, dtype=dtype):
                    # Clone the same FP32 inputs; backward must be finite
                    # even when an ignored raw final affine is non-finite.
                    old_raw = raw0.clone().requires_grad_()
                    raw = raw0.clone().requires_grad_()
                    before = raw.detach().view(torch.int32).clone()
                    old = legacy(old_raw, dtype)
                    actual = _spatial_sdpa_mask(raw, valid, safe, dtype)
                    bits = torch.int32 if dtype == torch.float32 else torch.int16
                    self.assertTrue(torch.equal(actual.view(bits), old.view(bits)))
                    self.assertEqual(actual.stride(), old.stride())
                    self.assertEqual(actual.stride(-1), 1)
                    self.assertTrue(actual.is_contiguous())
                    self.assertNotEqual(actual.untyped_storage().data_ptr(),
                                        raw.untyped_storage().data_ptr())
                    self.assertTrue(torch.equal(raw.detach().view(torch.int32), before))
                    self.assertTrue((actual[1, :, :, 0] == 0).all())
                    # Nonzero upstream gradient even at discarded edges.
                    upstream = torch.randn_like(actual)
                    g, = torch.autograd.grad(actual, raw, upstream)
                    e, = torch.autograd.grad(old, old_raw, upstream)
                    torch.testing.assert_close(g, e, rtol=0, atol=0)
                    self.assertTrue(torch.isfinite(g).all())
                    self.assertTrue((g[~valid] == 0).all())
                    fad = torch.autograd.forward_ad
                    with fad.dual_level():
                        dual = fad.make_dual(raw0, torch.randn_like(raw0))
                        p, t = fad.unpack_dual(_spatial_sdpa_mask(dual, valid, safe, dtype))
                        ep, et = fad.unpack_dual(legacy(dual, dtype))
                        self.assertTrue(torch.equal(p.view(bits), ep.view(bits)))
                        torch.testing.assert_close(t, et, rtol=0, atol=0)

    def test_spatial_bias_final_mask_deferral_real_attention(self):
        from contextlib import nullcontext
        from rgformer import attention

        torch.manual_seed(17602)
        qm = torch.tensor([[True, False, True, True, True], [True] * 5])
        km = torch.tensor([[True, False, True, True, False, True, True],
                           [False] * 7])
        q0, k0 = torch.randn(2, 5, 4), torch.randn(2, 7, 4)
        qp0, kp0 = torch.randn(2, 5, 3), torch.randn(2, 7, 3)
        q0[~qm], k0[~km] = float("nan"), float("nan")
        qp0[~qm], kp0[~km] = float("nan"), float("nan")

        def legacy_mask(raw, valid, safe, dtype):
            # The legacy MLP already masks the final affine in FP32.
            return raw.permute(0, 3, 1, 2).to(dtype).masked_fill(
                ~safe[:, None, None, :], -torch.inf)

        for hidden, amp, cp, live in (([], False, False, True),
                                      ([], True, True, False),
                                      ([7], False, True, True),
                                      ([7, 5], True, True, True)):
            with self.subTest(hidden=hidden, amp=amp, cp=cp, live=live):
                cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
                cfg.update(head_dim=2, spatial_bias=True, bias_hidden_dims=hidden,
                           dropout=.2, projection_dropout=.1)
                module = SpatialAttention(4, 4, 2, cfg).train()
                with torch.no_grad():
                    module.bias.last.bias.fill_(.375)
                original = module.bias.forward
                def legacy_bias(x, *, valid=None, _input_masked=False,
                                _defer_final_mask=False):
                    return original(x, valid=valid, _input_masked=_input_masked)

                outcomes = []
                for old in (True, False):
                    module.zero_grad(set_to_none=True)
                    q, k = [x.clone().requires_grad_() for x in (q0, k0)]
                    qp, kp = [x.clone().requires_grad_(live) for x in (qp0, kp0)]
                    affine, outputs = [], []
                    def final_affine(_module, _args, output):
                        affine.append(output)
                    def final_mlp(_module, _args, kwargs, output):
                        last = affine.pop()
                        valid = kwargs["valid"]
                        self.assertTrue(kwargs["_defer_final_mask"])
                        self.assertEqual(output.untyped_storage().data_ptr() ==
                                         last.untyped_storage().data_ptr(), not old)
                        if old:
                            self.assertTrue((output[~valid] == 0).all())
                        else:
                            self.assertTrue((output[~valid] == .375).all())
                        outputs.append(output)
                    h1 = module.bias.last.register_forward_hook(final_affine)
                    h2 = module.bias.register_forward_hook(final_mlp, with_kwargs=True)
                    torch.manual_seed(17603)
                    try:
                        with (patch.object(module.bias, "forward", legacy_bias)
                              if old else nullcontext(),
                              patch.object(attention, "_spatial_sdpa_mask", legacy_mask)
                              if old else nullcontext()):
                            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                                y = module(q, qp, qm, k, kp, km, query_chunk=2,
                                           checkpoint_chunks=cp)
                            self.assertEqual(len(outputs), 3)
                            # Ensure the mask builder never mutated final affine.
                            if not old:
                                for x in outputs:
                                    self.assertTrue((x[1] == .375).all())
                            outputs.clear()
                            state = torch.get_rng_state().clone()
                            y.float().square().sum().backward()
                            after = torch.get_rng_state().clone()
                    finally:
                        h1.remove()
                        h2.remove()
                    variables = (q, k) + ((qp, kp) if live else ()) + tuple(module.parameters())
                    grads = [v.grad for v in variables]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                    self.assertTrue((y[~(qm & km.any(-1, keepdim=True))] == 0).all())
                    self.assertTrue((q.grad[~(qm & km.any(-1, keepdim=True))] == 0).all())
                    self.assertTrue((k.grad[~km] == 0).all())
                    outcomes.append((y.detach(), tuple(g.clone() for g in grads), state, after))
                old, new = outcomes
                self.assertTrue(torch.equal(old[0], new[0]))
                for a, b in zip(old[1], new[1]):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                self.assertTrue(torch.equal(old[2], new[2]))
                self.assertTrue(torch.equal(old[3], new[3]))

    def test_static_distance_chunks_exact_storage_identity_and_fallback(self):
        from rgformer import attention

        torch.manual_seed(16801)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=2, spatial_bias=True, dropout=.15, projection_dropout=.1)
        module = SpatialAttention(4, 4, 2, cfg).train()
        mask = torch.tensor([[True, False, True, True, False, True, True],
                             [False, False, False, False, False, False, False]])
        xyz = torch.randn(2, 7, 3)
        xyz[0, 2] = xyz[0, 0]
        xyz[~mask] = float("nan")
        layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
        prepare = attention._prepare_static_attention_pairs
        norm = attention.spatial_norm
        # 3/3/1 queries, distance bytes 168/168/56; even the
        # smallest FULL descriptor costs 238, so no full cache fits.
        with (patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", 224),
              patch.object(attention, "spatial_norm", wraps=norm) as calls,
              torch.autocast("cpu", dtype=torch.bfloat16)):
            bank = prepare(layout, mask, query_chunk=3)
            self.assertEqual(calls.call_count, 2)
        self.assertEqual([type(p) for p in bank.chunks],
                         [attention._AttentionDistanceChunk, type(None),
                          attention._AttentionDistanceChunk])
        self.assertEqual(sum(p.distance.untyped_storage().nbytes()
                             for p in bank.chunks if p is not None), 224)
        for i, chunk in enumerate(bank.chunks):
            if chunk is None:
                continue
            start = i * 3
            qpos, active = layout.positions[:, start:start+3], mask[:, start:start+3]
            direct = attention._spatial_edge_features(qpos, layout.positions, active, mask)
            self.assertEqual(chunk.distance.dtype, torch.float32)
            self.assertFalse(chunk.distance.requires_grad)
            self.assertTrue(chunk.distance.is_contiguous())
            self.assertEqual(chunk.distance.untyped_storage().nbytes(),
                             chunk.distance.numel() * 4)
            rebuilt = attention._spatial_edge_features(
                qpos, layout.positions, active, mask, distance=chunk.distance)
            self.assertTrue(torch.equal(rebuilt.features.view(torch.int32),
                                        direct.features.view(torch.int32)))
            self.assertTrue(torch.equal(rebuilt.valid, direct.valid))
            self.assertTrue((chunk.distance[~direct.valid] == 0).all())
        # A tail alone can fit, and a byte less must leave every chunk streamed.
        for budget, expected in ((56, [False, False, True]), (55, None)):
            with patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", budget):
                small = prepare(layout, mask, query_chunk=3)
            if expected is None:
                self.assertIsNone(small)
            else:
                self.assertEqual([p is not None for p in small.chunks], expected)

        cached = layout._replace(same_set_pairs=bank)
        source = torch.randn(2, 7, 4)
        source[~mask] = float("nan")
        for amp, cp in ((False, False), (True, True)):
            outcomes = []
            for reuse in (False, True):
                module.zero_grad(set_to_none=True)
                x = source.clone().requires_grad_()
                torch.manual_seed(16802)
                with (patch.object(attention, "spatial_norm", wraps=norm) as calls,
                      patch.object(attention.F, "scaled_dot_product_attention",
                                   wraps=attention.F.scaled_dot_product_attention) as sdpa):
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                        y = module(x, xyz, mask, x, xyz, mask, query_chunk=3,
                                   key_layout=cached if reuse else layout, checkpoint_chunks=cp)
                        fwd_rng = torch.get_rng_state().clone()
                        y.float().square().sum().backward()
                    self.assertEqual(calls.call_count, (2 if cp else 1) if reuse else (6 if cp else 3))
                    self.assertEqual(sdpa.call_count, 6 if cp else 3)
                    self.assertTrue(all(c.args[1].shape[-2] == 7 for c in sdpa.call_args_list))
                    self.assertEqual([c.args[0].shape[-2] for c in sdpa.call_args_list[:3]],
                                     [3, 3, 1])
                self.assertTrue(torch.isfinite(y).all())
                self.assertTrue((y[~mask] == 0).all())
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue((x.grad[~mask] == 0).all())
                outcomes.append((y.detach(), x.grad.clone(),
                                 tuple(p.grad.clone() for p in module.parameters()),
                                 fwd_rng, torch.get_rng_state().clone()))
            a, b = outcomes
            torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
            tol = dict(rtol=.04 if amp else 3e-5, atol=.016 if amp else 2e-6)
            torch.testing.assert_close(a[1], b[1], **tol)
            for lhs, rhs in zip(a[2], b[2]):
                torch.testing.assert_close(lhs, rhs, **tol)
            self.assertTrue(torch.equal(a[3], b[3]))
            self.assertTrue(torch.equal(a[4], b[4]))

        # Equal-valued distinct queries, masks and alternate query
        # partitions must not use a distance-only cache.
        module.eval()
        for qxyz, qmask, partition, expected in (
                (xyz.clone(), mask, 3, 3), (xyz, mask.clone(), 3, 3),
                (xyz, mask, 4, 2), (xyz, mask, 3, 1)):
            with (torch.inference_mode(),
                  patch.object(attention, "spatial_norm", wraps=norm) as calls):
                y = module(source, qxyz, qmask, source, xyz, mask,
                           query_chunk=partition, key_layout=cached)
                self.assertEqual(calls.call_count, expected)
                direct = module(source, qxyz, qmask, source, xyz, mask,
                                query_chunk=partition, key_layout=layout)
                torch.testing.assert_close(y, direct, rtol=0, atol=0)

        live = xyz.clone().requires_grad_()
        live_layout = attention.prepare_attention_keys(live, mask, spatial_bias=True)
        with patch.object(attention, "spatial_norm", wraps=norm) as calls:
            self.assertIsNone(prepare(live_layout, mask, query_chunk=3))
            self.assertEqual(calls.call_count, 0)
            y = module(source, live, mask, source, live, mask,
                       query_chunk=3, key_layout=live_layout, checkpoint_chunks=True)
            y.square().sum().backward()
            self.assertEqual(calls.call_count, 6)
        self.assertTrue(torch.isfinite(live.grad).all())
        self.assertGreater(live.grad[mask].abs().sum().item(), 0.)
        self.assertTrue((live.grad[~mask] == 0).all())

    def test_partial_static_pairs_preserve_partition_rng_and_backward(self):
        from rgformer import attention

        torch.manual_seed(16701)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=2, spatial_bias=True, dropout=.15, projection_dropout=.1)
        module = SpatialAttention(4, 4, 2, cfg).train()
        mask = torch.tensor([[True, False, True, True, False, True, True],
                             [False, False, False, False, False, False, False]])
        xyz = torch.randn(2, 7, 3)
        xyz[0, 2] = xyz[0, 0]  # a true zero-distance edge
        xyz[~mask] = float("nan")
        original = attention._spatial_edge_features
        layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
        # 2*3*7*17=714 bytes; short last tile costs 238 bytes.
        # Budget 1000 stores tiles 0 and 2 but not tile 1.
        with patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", 1000):
            with patch.object(attention, "_spatial_edge_features", wraps=original) as calls:
                pairs = attention._prepare_static_attention_pairs(layout, mask, query_chunk=3)
            self.assertEqual(calls.call_count, 2)
            self.assertEqual([p is not None for p in pairs.chunks], [True, False, True])
            self.assertEqual(sum(p.features.numel() * p.features.element_size() +
                                 p.valid.numel() * p.valid.element_size()
                                 for p in pairs.chunks if p is not None), 952)
        cached_layout = layout._replace(same_set_pairs=pairs)
        # An oversized leading chunk must not suppress a fitting final
        # short query chunk; the tuple keeps its original vacant slot.
        with patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", 250):
            tail = attention._prepare_static_attention_pairs(layout, mask, query_chunk=6)
        self.assertEqual([p is not None for p in tail.chunks], [False, True])
        self.assertEqual(tail.chunks[1].valid.shape, (2, 1, 7))

        for amp, cp in ((False, False), (True, True)):
            with self.subTest(amp=amp, checkpoint=cp):
                outcomes = []
                source = torch.randn(2, 7, 4)
                for cache in (False, True):
                    module.zero_grad(set_to_none=True)
                    x = source.detach().clone().requires_grad_()
                    with torch.no_grad():
                        x[~mask] = float("nan")
                    torch.manual_seed(16702)
                    with patch.object(attention, "_spatial_edge_features", wraps=original) as calls:
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                            out = module(x, xyz, mask, x, xyz, mask, query_chunk=3,
                                         checkpoint_chunks=cp,
                                         key_layout=cached_layout if cache else layout)
                            state = torch.get_rng_state().clone()
                            out.float().square().sum().backward()
                        count = calls.call_count
                    self.assertEqual(count, (2 if cp else 1) if cache else (6 if cp else 3))
                    self.assertTrue(torch.isfinite(out).all())
                    self.assertTrue((out[~mask] == 0).all())
                    self.assertTrue(torch.isfinite(x.grad).all())
                    self.assertTrue((x.grad[~mask] == 0).all())
                    outcomes.append((out.detach(), x.grad.clone(),
                                     tuple(p.grad.clone() for p in module.parameters()),
                                     state, torch.get_rng_state().clone()))
                a, b = outcomes
                torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
                tol = dict(rtol=.04 if amp else 3e-5, atol=.016 if amp else 2e-6)
                torch.testing.assert_close(a[1], b[1], **tol)
                for x, y in zip(a[2], b[2]):
                    torch.testing.assert_close(x, y, **tol)
                self.assertTrue(torch.equal(a[3], b[3]))
                self.assertTrue(torch.equal(a[4], b[4]))

        # The same-sized but distinct query object/mask/partition cannot
        # select a cached chunk. Missing slots always recompute normally.
        with torch.no_grad(), patch.object(attention, "_spatial_edge_features", wraps=original) as calls:
            x = torch.randn(2, 7, 4)
            module.eval()
            module(x, xyz.clone(), mask, x, xyz, mask,
                   query_chunk=3, key_layout=cached_layout)
            module(x, xyz, mask.clone(), x, xyz, mask,
                   query_chunk=3, key_layout=cached_layout)
            module(x, xyz, mask, x, xyz, mask,
                   query_chunk=4, key_layout=cached_layout)
            self.assertEqual(calls.call_count, 3 + 3 + 2)

    def test_same_set_attention_requires_identity_not_storage_or_equal_masks(self):
        from rgformer.attention import prepare_attention_features, prepare_attention_keys

        torch.manual_seed(16203)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=4, spatial_bias=True, dropout=0., projection_dropout=0.)
        module = SpatialAttention(8, 8, 2, cfg).eval()
        mask = torch.tensor([[True, True, False, True]])
        other_mask = torch.tensor([[False, True, True, False]])
        x = torch.randn(1, 4, 8, requires_grad=True)
        pos = torch.randn(1, 4, 3, requires_grad=True)
        # Distinct leaves sharing storage must never share the Q/KV graph.
        k = x.detach().requires_grad_()
        kp = pos.detach().requires_grad_()
        self.assertEqual(x.data_ptr(), k.data_ptr())
        self.assertEqual(pos.data_ptr(), kp.data_ptr())
        captured = {}
        def hook(name):
            def record(_, args):
                captured[name] = args[0]
            return record
        handles = [getattr(module, n).register_forward_pre_hook(hook(n)) for n in ("q", "k", "v")]
        try:
            with patch.object(module, "_attend_chunk", wraps=module._attend_chunk) as chunks:
                y = module(x, pos, mask, k, kp, mask, query_chunk=2)
                self.assertIsNot(captured["q"], captured["k"])
                self.assertIs(captured["k"], captured["v"])
                a = chunks.call_args.args
                self.assertNotEqual(a[3].untyped_storage().data_ptr(),
                                    a[4].untyped_storage().data_ptr())
                y.square().sum().backward()
                for v in (x, k, pos, kp):
                    self.assertTrue(torch.isfinite(v.grad).all())
                    self.assertGreater(v.grad[mask].abs().sum().item(), 0.)
                    self.assertTrue((v.grad[~mask] == 0).all())

            # Identical feature/coordinate objects but different masks:
            # each projection and spatial side uses its own real tokens.
            with torch.no_grad():
                actual = module(x, pos, mask, x, pos, other_mask, query_chunk=2)
                self.assertIsNot(captured["q"], captured["k"])
                self.assertTrue((captured["q"][~mask] == 0).all())
                self.assertTrue((captured["k"][~other_mask] == 0).all())
                expected = module(x, pos, mask, x.clone(), pos.clone(),
                                  other_mask.clone(), query_chunk=2)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

            # A caller-supplied live preparation can be reused by true
            # self-attention, but projected reads alone cannot assume
            # the key features and query features have common identity.
            with torch.inference_mode():
                features = prepare_attention_features(x, mask)
                layout = prepare_attention_keys(pos, mask, spatial_bias=True)
                actual = module(x, pos, mask, x, pos, mask, query_chunk=2,
                                prepared_features=features, key_layout=layout)
                self.assertTrue(all(v is features for v in captured.values()))
                kv = module.project_kv(k, mask)
                expected = module.attend_projected(x, pos, mask, kp, mask, kv,
                                                   query_chunk=2)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertIsNot(captured["q"], captured["k"])
        finally:
            for h in handles:
                h.remove()

    def test_no_bias_and_bf16(self):
        cfg = deepcopy(DEFAULT_CONFIG["model"]["structure_encoder"]["attention"])
        cfg["spatial_bias"] = False
        cfg["dropout"] = .7
        module = SpatialAttention(8, 6, 2, cfg).eval()
        q = torch.randn(2, 3, 8, requires_grad=True)
        k = torch.randn(2, 4, 6, requires_grad=True)
        qm = torch.tensor([[1,0,1],[1,1,1]], dtype=torch.bool)
        km = torch.tensor([[1,0,1,0],[0,0,0,0]], dtype=torch.bool)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = module(q, None, qm, k, None, km, query_chunk=1)
            z = module(q, None, qm, k, None, km, query_chunk=4)
        torch.testing.assert_close(y, z, atol=.008, rtol=.02)
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertTrue((y[1] == 0).all() and (y[0,1] == 0).all())
        y.float().square().sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all())


class TestGeometryEMA(unittest.TestCase):
    @staticmethod
    def _zero_depth_ema(width, groups, shared, scale, biases):
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["geometry_ema"])
        cfg.update(enabled=True, geometry_conv_layers=0, pointwise_hidden_dims=[],
                   share_group_weights=shared, gate_scale_init=scale,
                   gate_bias_init=0.)
        module = GeometryEMA(width, groups, cfg, lambda _: None)
        with torch.no_grad():
            for layer in module.pointwise:
                layer.last.weight.zero_()
                layer.last.bias.copy_(biases)
            module.out.weight.copy_(torch.eye(width))
            module.out.bias.zero_()
        return module


    def test_softmax_contraction_real_geometry_ema(self):
        """EC-238: both pooled cross-branch contractions reach the real gate."""
        from torch.autograd import forward_ad as ad
        from torch.func import functional_call
        from rgformer.components import fp32_weighted_sum

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device == "cpu" or torch.cuda.is_bf16_supported() else [])
            for shared in (False, True):
                for source in ("pointwise", "geometry"):
                    bias = torch.tensor([0., 0.] if source == "pointwise" else [1., -1.])
                    module = self._zero_depth_ema(4, 2, shared, 2.**26, bias).to(device).eval()
                    x = torch.full((2, 3, 4), float("nan"), device=device)
                    dx = torch.full_like(x, float("nan"))
                    mask = torch.tensor([[True, True, False], [False, False, False]], device=device)
                    b = torch.tensor([1., 2.**-25], device=device)
                    if source == "pointwise":
                        x[0, :2] = torch.tensor([[1., -1., -1., 1.],
                                                  [-1., 1., 1., -1.]], device=device)
                        dx[0, :2] = -.5
                    else:
                        x[0, :2] = 0.
                        dx[0, :2] = torch.stack((torch.cat((torch.zeros_like(b), 2*b)),
                                                torch.cat((2*b, torch.zeros_like(b)))))
                    x.requires_grad_()
                    params = dict(module.named_parameters())
                    param_dirs = {}
                    for layer in module.pointwise:
                        bk = next(k for k, p in params.items() if p is layer.last.bias)
                        if source == "pointwise":
                            wk = next(k for k, p in params.items() if p is layer.last.weight)
                            # Mean da = b, da=0 at the selected token of each group.
                            param_dirs[wk] = torch.stack((-b, torch.zeros_like(b)), dim=-1)
                            param_dirs[bk] = b
                        else:
                            # The other branch's direct message direction.
                            param_dirs[bk] = torch.full_like(b, -.5)
                    kw = {"message_chunk": 1}
                    for amp in modes:
                        with self.subTest(device=device, bf16=amp, shared=shared, source=source), \
                                torch.autocast(device, dtype=torch.bfloat16, enabled=amp,
                                               cache_enabled=False):
                            plain = module(x, mask, None, **kw)
                            with ad.dual_level():
                                replacements = {k: ad.make_dual(params[k], d)
                                                for k, d in param_dirs.items()}
                                args = (ad.make_dual(x, dx), mask, None)
                                primal, actual = ad.unpack_dual(functional_call(
                                    module, replacements, args, kw))
                                with patch("rgformer.geometry_ema.joint_softmax_contraction_sum",
                                           side_effect=lambda ga, pa, ma, gb, pb, mb, **_:
                                               fp32_weighted_sum(pa, ma) + fp32_weighted_sum(pb, mb)):
                                    old = ad.unpack_dual(functional_call(
                                        module, replacements, args, kw)).tangent
                                with torch.no_grad():
                                    nograd = ad.unpack_dual(functional_call(
                                        module, replacements, args, kw)).tangent
                                # Both cross dots have primal 0 at these tokens.
                                # Exact dp*m + p*dm = -2^-26. Gate scale makes
                                # dscore=-1; sigmoid'(0)=1/4, so dgate=-1/4.
                                expected = torch.tensor(
                                    [-.5, 0.] if source == "pointwise" else [0., -.5],
                                    dtype=actual.dtype, device=device)
                                legacy = torch.full_like(expected, -.25)
                                for at in ((0, 0, slice(0, 2)), (0, 1, slice(2, 4))):
                                    torch.testing.assert_close(actual[at], expected, rtol=0., atol=0.)
                                    torch.testing.assert_close(old[at], legacy, rtol=0., atol=0.)
                                torch.testing.assert_close(actual, nograd, rtol=0., atol=0.)
                                torch.testing.assert_close(primal, plain, rtol=0., atol=0.)
                                self.assertTrue(torch.isfinite(actual).all())
                                self.assertTrue((actual[~mask] == 0).all())
                            inputs = (x, *params.values())
                            got = torch.autograd.grad(primal.float().sum(), inputs, allow_unused=True)
                            want = torch.autograd.grad(plain.float().sum(), inputs, allow_unused=True)
                            for a, b_grad in zip(got, want):
                                if b_grad is None:
                                    self.assertIsNone(a)
                                else:
                                    self.assertTrue(torch.isfinite(a).all())
                                    torch.testing.assert_close(a, b_grad, rtol=0., atol=0.)
                            self.assertTrue((got[0][~mask] == 0).all())

    def test_joint_cross_pool_score_real_geometry_ema(self):
        """EC-239: two real cross-pool directions cancel after independent rounding."""
        from torch.autograd import forward_ad as ad
        from torch.func import functional_call
        from rgformer._softmax_contraction import softmax_weighted_sum

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device == "cpu" or torch.cuda.is_bf16_supported() else [])
            for shared in (False, True):
                module = self._zero_depth_ema(4, 2, shared, 2.**26,
                                              torch.zeros(2)).to(device).eval()
                with torch.no_grad():
                    for layer in module.pointwise:
                        layer.last.weight.copy_(-torch.eye(2, device=device))
                x = torch.full((2, 3, 4), float("nan"), device=device)
                dx = torch.full_like(x, float("nan"))
                mask = torch.tensor([[True, True, False], [False, False, False]], device=device)
                x[0, :2] = torch.tensor([[1., -1., -1., 1.],
                                          [-1., 1., 1., -1.]], device=device)
                dx[0, :2] = torch.tensor([[0., 0., 2., 0.],
                                           [2., 0., 0., 0.]], device=device)
                x.requires_grad_()
                params = dict(module.named_parameters())
                param_dirs = {}
                # At each selected token x=[1,-1], dx=0, da=0.
                # The other token has dx=[2,0], da=[2,2^-24].
                # Thus mean da=[1,2^-25], mean dz=[1,0].
                bias = torch.tensor([2., 2.**-25], device=device)
                for layer in module.pointwise:
                    bk = next(k for k, p in params.items() if p is layer.last.bias)
                    wk = next(k for k, p in params.items() if p is layer.last.weight)
                    param_dirs[bk] = bias
                    param_dirs[wk] = torch.stack((-bias, torch.zeros_like(bias)), dim=-1)
                kw = {"message_chunk": 1}
                for amp in modes:
                    with self.subTest(device=device, bf16=amp, shared=shared), \
                            torch.autocast(device, dtype=torch.bfloat16, enabled=amp,
                                           cache_enabled=False):
                        plain = module(x, mask, None, **kw)
                        with ad.dual_level():
                            replacements = {k: ad.make_dual(params[k], d)
                                            for k, d in param_dirs.items()}
                            args = (ad.make_dual(x, dx), mask, None)
                            primal, actual = ad.unpack_dual(functional_call(
                                module, replacements, args, kw))
                            # Bypass only the new joint boundary, retaining
                            # EC-238 recovery for each individual contraction.
                            with patch("rgformer.geometry_ema.joint_softmax_contraction_sum",
                                       side_effect=lambda ga, pa, ma, gb, pb, mb, **_:
                                           softmax_weighted_sum(ga, pa, ma)
                                           + softmax_weighted_sum(gb, pb, mb)):
                                old = ad.unpack_dual(functional_call(
                                    module, replacements, args, kw)).tangent
                            with torch.no_grad():
                                nograd = ad.unpack_dual(functional_call(
                                    module, replacements, args, kw)).tangent
                            # dscore=(.5-2^-26)-.5=-2^-26. After
                            # scale and sigmoid dgate=-.25; dz-da=0
                            # at the target, but z-a=[2,-2].
                            expected = torch.tensor([-.5, .5], dtype=actual.dtype, device=device)
                            for at in ((0, 0, slice(0, 2)), (0, 1, slice(2, 4))):
                                torch.testing.assert_close(actual[at], expected, rtol=0, atol=0)
                                torch.testing.assert_close(old[at], torch.zeros_like(expected),
                                                           rtol=0, atol=0)
                            torch.testing.assert_close(actual, nograd, rtol=0, atol=0)
                            torch.testing.assert_close(primal, plain, rtol=0, atol=0)
                            self.assertTrue(torch.isfinite(actual).all())
                            self.assertTrue((actual[~mask] == 0).all())
                        inputs = (x, *params.values())
                        got = torch.autograd.grad(primal.float().sum(), inputs, allow_unused=True)
                        want = torch.autograd.grad(plain.float().sum(), inputs, allow_unused=True)
                        for a, b in zip(got, want):
                            if b is None:
                                self.assertIsNone(a)
                            else:
                                torch.testing.assert_close(a, b, rtol=0, atol=0)
                        self.assertTrue((got[0][~mask] == 0).all())

    def test_gate_affine_broadcast_vjp_selected_values(self):
        """EC-243: exact selected parameter contractions over actual broadcast axes."""
        from fractions import Fraction
        from torch.autograd import forward_ad as ad
        from rgformer.components import fp32_gate_affine
        from tests.geometry_convolution import _rational_reference_bits

        hi, tiny, e = 2.**127, 2.**-149, 2.**-23
        q, rounded = 2.**46+2.**23, 2.**46+2.**24
        scores = [
            [2.**80, 1., 2.**80, 0.],
            [1.+e, 1., 0., 0.],
            [.5, .5, 0., 0.],
            [2., 1., 0., 0.],
            [2., 1., 0., 0.],
            [1., 1., 1., 0.],
            [1., 1., 1., 0.],
            [2., 3., 4., 5.],
            [2.**80, 1., 2.**80, 0.],
            [float("inf"), 1., 1., 0.],
            [0., 0., 0., 0.],
            [1., 1., 1., 0.],
        ]
        directions = [
            [2.**80, 1., -2.**80, 0.],
            [q, -rounded, 0., 0.],
            [tiny, tiny, 0., 0.],
            [hi, -2.**104, 0., 0.],
            [hi, 0., 0., 0.],
            [hi, hi, -hi, 0.],
            [-2.**100, -1., 2.**100, 0.],
            [1., 2., 3., 4.],
            [2.**80, 1., -2.**80, 0.],
            [0., 1., -1., 0.],
            [0., 0., 0., 0.],
            [hi, hi, 0., 0.],
        ]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                # [G,B,M] -> noncontiguous [B,G,M], reducing both B and M.
                sv = torch.tensor(scores, device=device).reshape(-1, 2, 2).transpose(0, 1)
                uv = torch.tensor(directions, device=device).reshape(-1, 2, 2).transpose(0, 1)
                a = sv.detach().requires_grad_()
                scale = torch.zeros((1, len(scores), 1), device=device, requires_grad=True)
                bias = torch.zeros_like(scale, requires_grad=True)
                valid = torch.ones_like(a, dtype=torch.bool)
                valid[0, 8, 0] = False  # active invalid term: preserve native row
                valid[:, 10, :] = False  # structural zero row
                output = fp32_gate_affine(a, scale, bias, valid=valid)
                native = a*scale+bias
                dg, db, dx = torch.autograd.grad(output, (scale, bias, a), uv)
                ng, nb, nx = torch.autograd.grad(native, (scale, bias, a), uv)
                torch.testing.assert_close(output, native, rtol=0, atol=0, equal_nan=True)
                torch.testing.assert_close(dx, nx, rtol=0, atol=0, equal_nan=True)
                actual_g = dg.contiguous().view(torch.int32).reshape(-1)
                actual_b = db.contiguous().view(torch.int32).reshape(-1)
                for row in range(len(scores)):
                    if row in (8, 9):
                        torch.testing.assert_close(dg[0,row,0], ng[0,row,0],
                                                   rtol=0, atol=0, equal_nan=True)
                        if row == 8:
                            torch.testing.assert_close(db[0,row,0], nb[0,row,0],
                                                       rtol=0, atol=0, equal_nan=True)
                            continue
                    else:
                        terms = [Fraction.from_float(float(v))*Fraction.from_float(float(w))
                                 for v,w in zip(scores[row],directions[row])]
                        self.assertEqual(actual_g[row].item(), _rational_reference_bits(sum(terms)))
                    self.assertEqual(actual_b[row].item(), _rational_reference_bits(
                        sum(Fraction.from_float(float(v)) for v in directions[row])))
                self.assertTrue(torch.isnan(ng[0,0,0]))
                self.assertEqual(dg[0,0,0].item(), 1.)
                self.assertEqual(db[0,0,0].item(), 1.)

                # Scalar parameters, a width crossing the product-bank
                # term budget, and independent missing parameter gradients.
                n = 65539
                v = torch.zeros(n, device=device)
                u = torch.zeros_like(v)
                v[0], v[n//2], v[-1] = 2.**80, 1., 2.**80
                u[0], u[n//2], u[-1] = 2.**80, -1., -2.**80
                p = torch.zeros((), device=device, requires_grad=True)
                z = torch.zeros((), device=device)
                for train_scale in (True, False):
                    y = fp32_gate_affine(v, p if train_scale else z,
                                         z if train_scale else p)
                    grad, = torch.autograd.grad(y,p,u)
                    self.assertEqual(grad.item(), -1.)

                # Bias may introduce an extra leading dimension after the
                # multiplication. Recover the true full broadcast sum,
                # while ordinary direct score gradients retain native order.
                v = torch.tensor([[2.**80,1.,2.**80]], device=device, requires_grad=True)
                u = torch.tensor([[2.**80,1.,0.],[0.,0.,-2.**80]],device=device)
                p = torch.zeros((1,1),device=device,requires_grad=True)
                b = torch.zeros((2,1),device=device,requires_grad=True)
                y = fp32_gate_affine(v,p,b)
                gp,gb,gv = torch.autograd.grad(y,(p,b,v),u)
                self.assertEqual(gp.item(),1.)
                torch.testing.assert_close(gb,u.sum(-1,keepdim=True),rtol=0,atol=0)
                self.assertTrue((gv==0).all())
                v = torch.zeros((1,1),device=device)
                p = torch.zeros((),device=device,requires_grad=True)
                b = torch.zeros((2,1),device=device)
                u = torch.full((2,1),hi,device=device)
                gp, = torch.autograd.grad(fp32_gate_affine(v,p,b),p,u)
                self.assertEqual(gp.item(),0.)

                # Higher derivatives of the selected value are the live
                # analytic product/sum graph, not integer work units.
                v = torch.tensor([2.**80,1.,2.**80],device=device,requires_grad=True)
                u = torch.tensor([2.**80,1.,-2.**80],device=device,requires_grad=True)
                p = torch.zeros((),device=device,requires_grad=True)
                b = torch.zeros((),device=device,requires_grad=True)
                y = fp32_gate_affine(v,p,b)
                dg,db = torch.autograd.grad(y,(p,b),u,create_graph=True)
                dv,du = torch.autograd.grad(dg,(v,u),retain_graph=True)
                torch.testing.assert_close(dv,u,rtol=0,atol=0)
                torch.testing.assert_close(du,v,rtol=0,atol=0)
                du, = torch.autograd.grad(db,u)
                torch.testing.assert_close(du,torch.ones_like(u),rtol=0,atol=0)
                # Ordinary mixed forward/reverse AD and zero-size broadcast.
                with ad.dual_level():
                    dual = ad.make_dual(p,torch.ones_like(p))
                    primal,tangent = ad.unpack_dual(fp32_gate_affine(v,dual,b))
                    torch.testing.assert_close(tangent,v,rtol=0,atol=0)
                    gp, = torch.autograd.grad(primal,p,u)
                    self.assertEqual(gp.item(),1.)
                empty = fp32_gate_affine(v[:0],p,b)
                gp,gb = torch.autograd.grad(empty.sum(),(p,b))
                self.assertEqual((gp.item(),gb.item()),(0.,0.))


    def test_joint_cross_pool_primal_selected_values(self):
        """EC-244: the two stored FP32 dots must share their final rounding."""
        from fractions import Fraction
        from torch.autograd import forward_ad as ad
        from rgformer.components import fp32_softmax, fp32_weighted_sum
        from rgformer._softmax_contraction import joint_softmax_contraction_sum
        from tests.geometry_convolution import _rational_reference_bits

        def stored_dot(p, m):
            return sum((Fraction(float(a)) * Fraction(float(b))
                        for a, b in zip(p.tolist(), m.tolist())), Fraction(0))

        # Real softmax factors, independently sized key axes and
        # non-contiguous message banks; includes zero partials at the
        # subnormal midpoint, near-max, true overflow and true nonfinite.
        h, t, mx = 2.**30, 2.**-149, torch.finfo(torch.float32).max
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                ga = torch.zeros(2, device=device, requires_grad=True)
                gb = torch.tensor([1000., -1000., -1000.], device=device,
                                  requires_grad=True)
                pa, pb = fp32_softmax(ga, dim=-1), fp32_softmax(gb, dim=-1)
                a = torch.tensor([
                    [h, 2.], [-h, -2.], [t, 0.], [-t, 0.],
                    [mx, mx], [mx, mx], [mx, mx],
                    [float("inf"), 1.], [h, 2.], [0., 0.],
                    [2., 4.], [0., 0.], [h, 2.],
                ], device=device).transpose(0, 1).requires_grad_()
                b = torch.tensor([
                    [-h/2, 0., 0.], [h/2, 0., 0.],
                    [0., 0., 0.], [0., 0., 0.],
                    [-mx, 0., 0.], [mx, 0., 0.], [-2.**103, 0., 0.],
                    [-mx, 0., 0.], [-h/2, 0., 0.], [0., 0., 0.],
                    [1., 0., 0.], [1., float("inf"), 0.], [-h/2, 0., 0.],
                ], device=device).transpose(0, 1).requires_grad_()
                valid = torch.ones(a.shape[-1], dtype=torch.bool, device=device)
                valid[-1] = False
                old = fp32_weighted_sum(pa, a) + fp32_weighted_sum(pb, b)
                got = joint_softmax_contraction_sum(ga, pa, a, gb, pb, b, valid=valid)
                for i in (0, 1, 4, 5, 6, 8):
                    exact = stored_dot(pa, a[:, i]) + stored_dot(pb, b[:, i])
                    self.assertEqual(got[i].view(torch.int32).item(),
                                     _rational_reference_bits(exact))
                self.assertEqual(old[0].item(), 0.)
                self.assertEqual(got[0].item(), 1.)
                self.assertEqual(got[1].item(), -1.)
                self.assertTrue(torch.isposinf(got[5]))
                for i in (2, 3, 7, 9, 10, 11, 12):
                    torch.testing.assert_close(got[i], old[i], rtol=0, atol=0,
                                               equal_nan=True)
                self.assertTrue(torch.isnan(got[11]))
                # Both branches contribute exact half-minsub terms that
                # disappear when rounded separately.
                p = fp32_softmax(torch.zeros(2, device=device), dim=-1)
                m = torch.tensor([[t, -t], [0., 0.]], device=device)
                out = joint_softmax_contraction_sum(p, p, m, p, p, m)
                self.assertEqual(out.view(torch.int32).tolist(), [1, -2147483647])

                # Finite reverse and mixed derivatives are those of the
                # two original stored-factor products, not the selector.
                # Select independent probabilities for the analytic VJP.
                p0 = torch.tensor([.5, .5], device=device, requires_grad=True)
                p1 = torch.tensor([1., 0., 0.], device=device, requires_grad=True)
                m0 = torch.tensor([[h, 2.], [2., 4.]], device=device,
                                  requires_grad=True)
                m1 = torch.tensor([[-h/2, 1.], [0., 0.], [0., 0.]],
                                  device=device, requires_grad=True)
                args = (p0, p1, m0, m1)
                def plain():
                    return fp32_weighted_sum(p0, m0) + fp32_weighted_sum(p1, m1)
                def repaired():
                    return joint_softmax_contraction_sum(p0, p0, m0, p1, p1, m1)
                g0 = torch.autograd.grad(plain().sum(), args, create_graph=True)
                g1 = torch.autograd.grad(repaired().sum(), args, create_graph=True)
                for v, w in zip(g0, g1):
                    torch.testing.assert_close(v, w, rtol=0, atol=0)
                gg0 = torch.autograd.grad(sum(v.sum() for v in g0), args)
                gg1 = torch.autograd.grad(sum(v.sum() for v in g1), args)
                for v, w in zip(gg0, gg1):
                    torch.testing.assert_close(v, w, rtol=0, atol=0)
                # The primal repair must also run when only one branch
                # carries a forward tangent, without dropping that tangent.
                with ad.dual_level():
                    d0 = ad.make_dual(m0, torch.ones_like(m0))
                    dual = ad.unpack_dual(joint_softmax_contraction_sum(
                        p0, p0, d0, p1, p1, m1))
                    torch.testing.assert_close(dual.primal, repaired(), rtol=0, atol=0)
                    torch.testing.assert_close(dual.tangent, torch.ones_like(dual.tangent),
                                               rtol=0, atol=0)
                # Cross the selected-row block boundary without a full
                # transposed/concatenated integer feature bank.
                n = 1025
                aa = m0.detach()[:, :1].expand(-1, n)
                bb = m1.detach()[:, :1].expand(-1, n)
                out = joint_softmax_contraction_sum(p0, p0, aa, p1, p1, bb)
                torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)

    def test_joint_cross_pool_primal_real_geometry_ema(self):
        """EC-244: the repaired score reaches the actual learned sigmoid."""
        from rgformer.components import fp32_weighted_sum

        h = 2.**30
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device == "cpu" or torch.cuda.is_bf16_supported() else [])
            for shared in (True, False):
                module = self._zero_depth_ema(4, 2, shared, 1.,
                                              torch.tensor([-h/2, -h/2])).to(device).eval()
                mask = torch.tensor([[True, False], [False, False]], device=device)
                x = torch.full((2, 2, 4), float("nan"), device=device)
                x[0, 0] = torch.tensor([h, 2., h, 2.], device=device)
                x.requires_grad_()
                for amp in modes:
                    with self.subTest(device=device, shared=shared, bf16=amp), \
                            torch.autocast(device, dtype=torch.bfloat16, enabled=amp,
                                           cache_enabled=False):
                        actual = module(x, mask, None, message_chunk=1)
                        # Same module, weights, pooled probabilities and
                        # gate; only the old independent score sum differs.
                        def old_sum(ga, pa, ma, gb, pb, mb, **_):
                            return fp32_weighted_sum(pa, ma) + fp32_weighted_sum(pb, mb)
                        with patch("rgformer.geometry_ema.joint_softmax_contraction_sum",
                                   side_effect=old_sum):
                            old = module(x, mask, None, message_chunk=1)
                        gate = torch.sigmoid(torch.tensor(1., device=device))
                        a = torch.full((4,), -h/2, device=device)
                        b = x[0, 0].detach()
                        expected = ((1. - gate)*a + gate*b).to(actual.dtype)
                        torch.testing.assert_close(actual[0, 0], expected, rtol=0, atol=0)
                        self.assertEqual(old[0, 0, 0].item(), h/4)
                        self.assertGreater(actual[0, 0, 0].item(), h/2)
                        self.assertTrue((actual[~mask] == 0).all())
                        with torch.no_grad():
                            torch.testing.assert_close(module(x, mask, None, message_chunk=1),
                                                       actual, rtol=0, atol=0)
                        # The repaired score, rather than zero, is the
                        # actual source of the learned scale derivative.
                        upstream = torch.zeros_like(actual)
                        upstream[0, 0, ::2] = 1.
                        scale, bias = torch.autograd.grad(
                            actual, (module.gate_scale, module.gate_bias), upstream)
                        old_scale, _ = torch.autograd.grad(
                            old, (module.gate_scale, module.gate_bias), upstream)
                        self.assertTrue((scale > 0).all())
                        torch.testing.assert_close(scale, bias, rtol=0, atol=0)
                        self.assertTrue((old_scale == 0).all())



    def test_cross_pool_feature_vjp_stored_products(self):
        """EC-246: preserve the unrounded logit numerator through mean + direct."""
        from fractions import Fraction
        from rgformer._softmax_contraction import (
            _cross_pool_feature_vjp, _cross_pool_logit_vjp,
            attach_geometry_cross_pool_feature_vjp, attach_geometry_cross_pool_vjp,
            joint_softmax_contraction_sum)
        from rgformer.components import masked_mean, fp32_softmax
        from tests.geometry_convolution import _rational_reference_bits

        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Three tokens: divisor 3, divisor 2, masked tail, true Inf and
            # nonfinite sources. Include two half-minsub contributions.
            p = torch.full((8, 2), .5, device=device)
            q = p.clone()
            m = torch.tensor([
                [[2.**63, 0., 0.], [0., 2.**63, 0.]],
                [[-6., 2.**-25, 0.], [0., 0., 0.]],
                [[-6., -2.**-25, 0.], [0., 0., 0.]],
                [[2., 2., 0.], [0., 0., 0.]],
                [[2., 2., 0.], [0., 0., 0.]],
                [[2.**80, 0., 0.], [0., -2.**80, 0.]],
                [[float("inf"), 0., 0.], [0., 0., 0.]],
                [[-6., 2.**-25, 0.], [0., 0., 0.]],
            ], device=device).transpose(-1,-2).contiguous().transpose(-1,-2)
            g = torch.tensor([[2.**66, -2.**66, 0.], [1.,1.,1.], [1.,1.,1.],
                              [tiny,tiny,0.], [-tiny,-tiny,0.],
                              [2.**80,2.**80,0.], [1.,0.,0.],
                              [1.,1.,1.]], device=device)
            valid = torch.tensor([[1,1,0],[1,1,1],[1,1,1],[1,1,0],
                                  [1,1,0],[1,1,0],[1,1,0],[1,1,0]],
                                 dtype=torch.bool, device=device)
            count = valid.sum(-1).clamp_min(1).float()
            dlogit = _cross_pool_logit_vjp(p, m, g, valid)
            old = (dlogit / count[:,None]).unsqueeze(-1).masked_fill(
                ~valid[:,None,:],0.) + q.unsqueeze(-1)*g.unsqueeze(-2)
            actual = _cross_pool_feature_vjp(p, q, m, g, valid)
            for r in range(6):
                pp = list(map(Fraction, p[r].cpu().tolist()))
                qq = list(map(Fraction, q[r].cpu().tolist()))
                gg = list(map(Fraction, g[r].cpu().tolist()))
                dots = [sum((Fraction(x)*y for x,y in zip(row,gg)), Fraction(0))
                        for row in m[r].cpu().tolist()]
                total = sum((a*b for a,b in zip(pp,dots)), Fraction(0))
                n = int(count[r].item())
                for k in range(2):
                    for t in range(3):
                        if not valid[r,t]:
                            self.assertEqual(actual[r,k,t].item(),0.)
                            continue
                        # Risk lanes: both the mean and direct products are
                        # still unrounded in this independent reference.
                        if r in (1,2) and k == 1:
                            continue  # ordinary strong sum is not the target
                        bits = _rational_reference_bits(
                            pp[k]*(sum(pp)*dots[k]-total)/n+qq[k]*gg[t])
                        self.assertEqual(actual[r,k,t].cpu().view(torch.int32).item(),
                                         bits, (r,k,t))
            self.assertTrue(torch.isinf(old[0,:,:2]).all())
            self.assertTrue((old[1:3,0] == 0).all())
            self.assertTrue(torch.isfinite(actual[0,:,:2]).all())
            self.assertTrue((actual[1,0] > 0).all())
            self.assertTrue((actual[2,0] < 0).all())
            torch.testing.assert_close(actual[6:],old[6:],rtol=0.,atol=0.,equal_nan=True)

            # 32769 token terms at two channels cross the exact term bank
            # budget. Only two valid endpoint positions
            # participate in the cancellation recovery.
            wide = torch.zeros(1,2,32769,device=device)
            wide[0,0,0] = -4.
            wide[0,0,-1] = 2.**-25
            wg = torch.zeros(1,32769,device=device)
            wg[0,0] = wg[0,-1] = 1.
            wm = torch.zeros_like(wg,dtype=torch.bool)
            wm[0,0] = wm[0,-1] = True
            wp = p[:1]
            recovered = _cross_pool_feature_vjp(wp,wp,wide,wg,wm)
            torch.testing.assert_close(recovered[0,0,[0,-1]],
                                       torch.full((2,),2.**-28,device=device),
                                       rtol=0.,atol=0.)
            self.assertTrue((recovered[...,1:-1] == 0).all())

            # More than 1024 selected output lanes, with a non-binary
            # divisor and one retained low product word.
            n = 1025
            long_m = torch.zeros(1,2,n,device=device)
            long_m[0,0,0] = -2.*n
            long_m[0,0,1] = 2.**-25
            long_g = torch.ones(1,n,device=device)
            long_mask = torch.ones_like(long_g,dtype=torch.bool)
            long_result = _cross_pool_feature_vjp(wp,wp,long_m,long_g,long_mask)
            bits = _rational_reference_bits(Fraction(1,2**25*4*n))
            self.assertTrue((long_result[0,0].view(torch.int32) == bits).all())

            # Actual mean producers and ordinary live second derivatives.
            a = torch.tensor([[[[.4,-.1],[.2,.7],[0.,0.]]]],device=device,
                             requires_grad=True)
            z = torch.tensor([[[[-.2,.5],[.9,-.3],[0.,0.]]]],device=device,
                             requires_grad=True)
            mask = torch.tensor([[True,True,False]],device=device)
            la,lz = masked_mean(a,mask),masked_mean(z,mask)
            pa,pz = fp32_softmax(la),fp32_softmax(lz)
            ma,mb = z.transpose(-1,-2),a.transpose(-1,-2)
            score = joint_softmax_contraction_sum(la,pa,ma,lz,pz,mb,
                                                    valid=mask[:,None,:])
            legacy = attach_geometry_cross_pool_vjp(
                score,la,pa,ma,lz,pz,mb,valid=mask[:,None,:])
            current = attach_geometry_cross_pool_feature_vjp(
                score,pa,ma,pz,mb,valid=mask[:,None,:])
            upstream = torch.tensor([[[.7,-.4,0.]]],device=device)
            old_grad = torch.autograd.grad(legacy,(a,z),upstream,create_graph=True)
            new_grad = torch.autograd.grad(current,(a,z),upstream,create_graph=True)
            for old_value,new_value in zip(old_grad,new_grad):
                torch.testing.assert_close(old_value,new_value,rtol=1e-6,atol=1e-7)
            h0 = torch.autograd.grad(sum(x.square().sum() for x in old_grad),(a,z),
                                     retain_graph=True)
            h1 = torch.autograd.grad(sum(x.square().sum() for x in new_grad),(a,z))
            for old_value,new_value in zip(h0,h1):
                torch.testing.assert_close(old_value,new_value,rtol=2e-6,atol=1e-7)


    def test_cross_pool_feature_vjp_real_geometry_ema(self):
        """EC-246: actual two-group EMA recovers representable feature gradients."""
        import rgformer.geometry_ema as gm
        from rgformer._softmax_contraction import attach_geometry_cross_pool_vjp

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device == "cpu" or torch.cuda.is_bf16_supported() else [])
            for shared in (True,False):
                module = self._zero_depth_ema(4,2,shared,1.,torch.zeros(2)).to(device).eval()
                with torch.no_grad():
                    module.gate_bias.fill_(-2.**62)
                mask = torch.tensor([[True,True,False],[False,False,False]],
                                    device=device)
                x = torch.full((2,3,4),float("nan"),device=device)
                x[0,0] = torch.tensor([2.**63,0.,2.**63,0.],device=device)
                x[0,1] = torch.tensor([0.,2.**63,0.,2.**63],device=device)
                x.requires_grad_()
                for amp in modes:
                    with self.subTest(device=device,shared=shared,bf16=amp), \
                            torch.autocast(device,dtype=torch.bfloat16,enabled=amp,
                                           cache_enabled=False):
                        results = []
                        for old in (True,False):
                            means, features = [], []
                            real_mean = gm.masked_mean
                            real_attach = gm.attach_geometry_cross_pool_feature_vjp

                            def capture_mean(*args, **kw):
                                result = real_mean(*args,**kw)
                                means.append(result)
                                return result

                            def capture_feature(module_, args, result):
                                features.append(result)

                            handles = [layer.register_forward_hook(capture_feature)
                                       for layer in module.pointwise]
                            def attach(score,pa,ma,pz,mz,**kw):
                                if old:
                                    return attach_geometry_cross_pool_vjp(
                                        score,means[0],pa,ma,means[1],pz,mz,**kw)
                                return real_attach(score,pa,ma,pz,mz,**kw)

                            try:
                                # Isolate the EC-246 private-pool boundary:
                                # EC-247 normally joins this VJP to the later
                                # complementary direct feature path.
                                with patch("rgformer.geometry_ema.masked_mean",side_effect=capture_mean), \
                                     patch("rgformer.geometry_ema.attach_geometry_cross_pool_feature_vjp",
                                           side_effect=attach), \
                                     patch("rgformer.geometry_ema._attach_geometry_ema_fused_feature_vjp",
                                           side_effect=lambda fused,*args: fused):
                                    y = module(x,mask,None,message_chunk=1)
                            finally:
                                for handle in handles:
                                    handle.remove()
                            g = torch.zeros_like(y)
                            g[0,0,::2] = 32.
                            g[0,1,1::2] = -32.
                            grads = torch.autograd.grad(y,tuple(features)+(x,),g)
                            results.append((y,grads))
                        torch.testing.assert_close(results[0][0],results[1][0],rtol=0.,atol=0.)
                        self.assertTrue((results[1][0][~mask] == 0).all())
                        for bad,good in zip(results[0][1][:-1],results[1][1][:-1]):
                            self.assertTrue(torch.isinf(bad).any())
                            self.assertTrue(torch.isfinite(good).all())
                            expected = torch.tensor([2.**127,-2.**127],device=device,
                                                    dtype=good.dtype)
                            torch.testing.assert_close(good[0,...,:2,:],
                                                       expected.expand_as(good[0,...,:2,:]),
                                                       rtol=0.,atol=0.)
                        dx = results[1][1][-1]
                        self.assertTrue(torch.isfinite(dx).all())
                        self.assertTrue((dx[~mask] == 0).all())


    def test_cross_pool_fusion_feature_vjp_exact_stored_factors(self):
        """EC-247: pool/mean/opposite-direct/fusion are one stored-product sum."""
        from fractions import Fraction
        from rgformer._softmax_contraction import joint_cross_pool_fusion_feature_vjp
        from tests.geometry_convolution import _rational_reference_bits

        def f(t):
            return Fraction.from_float(float(t))

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                # Five independent rows: cancellation with a low word,
                # a nonbinary mean divisor and intermediate overflow,
                # two half-minsub direct products, a truly empty reverse
                # direction, and a genuine nonfinite source.
                hi, eps, tiny = 2.**120, 2.**-30, 2.**-149
                prob = torch.full((5, 1, 2), .5, device=device)
                other = prob.clone()
                msg = torch.zeros(5, 1, 2, 3, device=device)
                msg[0, 0, :, 0] = torch.tensor([eps, -eps], device=device)
                msg[1, 0, :, 0] = torch.tensor([2.**65, -2.**65], device=device)
                msg[4, 0, 0, 0] = float("inf")
                score_grad = torch.zeros(5, 1, 3, device=device)
                score_grad[0, 0, 0] = -hi
                score_grad[1, 0, 0] = 2.**63
                score_grad[1, 0, 1] = -(2.**63)
                score_grad[2, 0, 0] = tiny
                score_grad[4, 0, 0] = 1.
                fusion_grad = torch.zeros_like(msg)
                fusion_grad[0, 0, :, 0] = hi
                fusion_grad[1, 0, :, 0] = -(2.**126)
                fusion_grad[2, 0, :, 0] = tiny
                coefficient = torch.full((5, 1, 1, 3), .5, device=device)
                coefficient[1, 0, 0, 0] = 2./3.
                mask = torch.tensor([[1,0,0], [1,1,1], [1,0,0],
                                     [1,0,0], [1,0,0]],
                                    dtype=torch.bool, device=device)[:, None, :]
                result = joint_cross_pool_fusion_feature_vjp(
                    prob, other, msg, score_grad, fusion_grad, coefficient,
                    mask)
                self.assertTrue((result[0, 0, :, 0] ==
                                 torch.tensor([-2.**89, 2.**89],
                                              device=device)).all())
                self.assertTrue((result[2, 0, :, 0] == tiny).all())
                self.assertTrue((result[3] == 0).all())
                self.assertTrue(torch.isnan(result[4, 0, 0, 0]))

                for row in range(3):
                    count = sum(bool(v) for v in mask[row,0])
                    P = sum(f(prob[row,0,key]) for key in range(2))
                    dots = [sum(f(score_grad[row,0,t]) * f(msg[row,0,key,t])
                                for t in range(3))
                            for key in range(2)]
                    W = sum(f(prob[row,0,key]) * dots[key] for key in range(2))
                    for key in range(2):
                        for t in range(3):
                            if not bool(mask[row,0,t]):
                                self.assertEqual(float(result[row,0,key,t]), 0.)
                                continue
                            exact = ((f(prob[row,0,key]) *
                                     (P * dots[key] - W)) / count
                                     + f(other[row,0,key]) *
                                     f(score_grad[row,0,t])
                                     + f(coefficient[row,0,0,t]) *
                                     f(fusion_grad[row,0,key,t]))
                            word = _rational_reference_bits(exact)
                            actual = int(result[row,0,key,t].contiguous().view(torch.int32))
                            if row != 1 or (key == 0 and t == 0):
                                self.assertEqual(actual, word,
                                                 (row,key,t,str(exact)[:90]))
                            else:
                                target = torch.tensor(float(exact),dtype=torch.float32,
                                                      device=device)
                                torch.testing.assert_close(result[row,0,key,t],
                                                           target,rtol=2e-7,atol=0.)
                # Ordinary differentiable values keep their analytic
                # derivative graph, not a detached exact arithmetic model.
                p_logits = torch.tensor([[[.1, -.2]]], device=device,
                                        requires_grad=True)
                q_logits = torch.tensor([[[.2, .3]]], device=device,
                                        requires_grad=True)
                messages = torch.tensor([[[[.25, -.3], [.6, .1]]]],
                                        device=device, requires_grad=True)
                sg = torch.tensor([[[.4, -.1]]], device=device,
                                  requires_grad=True)
                gf = torch.tensor([[[[.3, -.2], [.1, .5]]]],device=device,
                                  requires_grad=True)
                cf = torch.tensor([[[[.7, .4]]]], device=device,
                                  requires_grad=True)
                pp = p_logits.softmax(-1)
                qq = q_logits.softmax(-1)
                valid = torch.ones(1,1,2,dtype=torch.bool,device=device)
                actual = joint_cross_pool_fusion_feature_vjp(
                    pp, qq, messages, sg, gf, cf, valid)
                D = (messages * sg.unsqueeze(-2)).sum(-1)
                mass = pp.sum(-1,keepdim=True)
                W = (pp*D).sum(-1,keepdim=True)
                baseline = ((pp * (mass * D - W)).unsqueeze(-1)/2
                            + qq.unsqueeze(-1)*sg.unsqueeze(-2)+cf*gf)
                sources = (p_logits,q_logits,messages,sg,gf,cf)
                a_grads = torch.autograd.grad(actual.sum(), sources,
                                              retain_graph=True)
                b_grads = torch.autograd.grad(baseline.sum(), sources)
                torch.testing.assert_close(actual, baseline, rtol=1e-6, atol=1e-7)
                for a_grad, b_grad in zip(a_grads,b_grads):
                    torch.testing.assert_close(a_grad,b_grad,rtol=1e-5,atol=1e-6)

    def test_cross_pool_residual_supported_key_bank(self):
        """EC-262: both consumers use exact support and bounded dot-bank reuse."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for width in (7, 1031):
                with self.subTest(device=device, width=width):
                    shape = (2, 2, width, 7)
                    gen = torch.Generator().manual_seed(262)
                    # Noncontiguous feature and probability banks. The wide
                    # case crosses the 1024-key bound, including empty blocks.
                    m = torch.randn(shape[:2]+(7,width), generator=gen).to(device).transpose(-2,-1)
                    p = torch.zeros((2,width,2), device=device).transpose(1,2)
                    p[0,0,[0,2,width-1]] = torch.tensor([.5,2.**-149,.25],device=device)
                    p[0,0,1] = -0.
                    p[0,1,2] = 1.
                    p[1,1] = 1./width  # not selected; must remain untouched
                    q = torch.zeros_like(p)
                    q[0,0,1] = .5
                    q[0,1,width-1] = .125
                    q[1,0,0] = .5  # no private support, live opposite pool
                    g = torch.tensor([[[2.**80, 1., -2.**80, 0., 2.**-149, 1., 0.],
                                       [1., -1., 2., 0., 0., 0., 0.]],
                                      [[1., -2., 3., 0., 0., 0., 0.],
                                       [0., 0., 0., 0., 0., 0., 0.]]],device=device)
                    m[0,0,1] = 2.**100  # inactive, would overflow in a native dot
                    m[0,0,2,0] = 2.**100  # minsub probability is not inactive
                    m[...,6] = 0.  # padding
                    rows = torch.tensor([0,1,2],device=device)
                    count = torch.tensor([[6., 3.],[6., 1.]],device=device)
                    candidates = torch.zeros(shape, dtype=torch.bool,device=device)
                    candidates[0,0,[0,1,2,width-1],:6] = True
                    candidates[0,1,[2,width-1],:6] = True
                    candidates[1,0,0,:6] = True
                    ordinary = torch.full_like(m,-0.)
                    # Include a signed nonzero baseline outside the candidates.
                    ordinary[1,1] = -17.
                    p0 = torch.full_like(p,-0.)
                    p0[1,1] = -17.
                    # Count the exact D lanes, not integer primitive calls or
                    # a claimed speedup. The one-supported-key row has
                    # no competition (EC-264); the three remaining keys
                    # include the minimum subnormal probability.
                    expected_support = 3
                    expected_work = expected_support * (1 if width <= 1024 else 2)
                    for logit in (True,False):
                        with patch.object(sc,"_product_row_digits",wraps=sc._product_row_digits) as dots:
                            if logit:
                                actual = sc._cross_pool_logit_values(p,m,g,rows,p0)
                            else:
                                actual = sc._cross_pool_feature_values(
                                    p,q,m,g,count,candidates,ordinary)
                        lanes = [call.args[1][0].numel() for call in dots.call_args_list]
                        self.assertEqual(sum(lanes),expected_work)
                        self.assertTrue(all(0 < n <= 1024 for n in lanes))
                        pp,qq,mm,gg,nn,sel = [v.cpu().tolist() for v in (p,q,m,g,count,candidates)]
                        bits = actual.contiguous().view(torch.int32).cpu().tolist()
                        initial = (p0 if logit else ordinary).contiguous().view(torch.int32).cpu().tolist()
                        for b in range(2):
                            for j in range(2):
                                prob = list(map(F,pp[b][j]))
                                upstream = list(map(F,gg[b][j]))
                                D = [sum((F(v)*u for v,u in zip(row,upstream)),Fraction())
                                     for row in mm[b][j]]
                                mass = sum(prob)
                                W = sum(v*d for v,d in zip(prob,D))
                                for k in range(width):
                                    h = prob[k]*(mass*D[k]-W)
                                    if logit:
                                        expected = (initial[b][j][k] if (b,j)==(1,1)
                                                    else _rational_reference_bits(h))
                                        self.assertEqual(bits[b][j][k],expected,(b,j,k))
                                    else:
                                        for t,chosen in enumerate(sel[b][j][k]):
                                            expected = (initial[b][j][k][t] if not chosen else
                                                        _rational_reference_bits(h/F(nn[b][j])+
                                                                                 F(qq[b][j][k])*upstream[t]))
                                            self.assertEqual(bits[b][j][k][t],expected,(b,j,k,t))

    def test_cross_pool_residual_bank_real_geometry_ema(self):
        """EC-262/264: actual sparse common-message pools need no dot bank."""
        import rgformer._softmax_contraction as sc

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device=="cpu" or torch.cuda.is_bf16_supported() else [])
            for shared in (False,True):
                module = self._zero_depth_ema(
                    8,2,shared,1.,torch.tensor([2.,2.,-128.,-128.])).to(device).eval()
                with torch.no_grad():
                    module.gate_bias.fill_(-3.)
                mask = torch.ones((2,67),dtype=torch.bool,device=device)
                mask[0,[1,65]] = False
                mask[1] = False
                x = torch.full((2,67,8),float("nan"),device=device)
                x[mask] = torch.tensor([1.,1.,-128.,-128.]*2,device=device)
                x.requires_grad_()
                g = torch.zeros_like(x)
                active = torch.zeros((65,8),device=device)
                active[:64:2] = 2.**100
                active[1:64:2] = -2.**100
                g[mask] = active
                args = tuple(layer.last.bias for layer in module.pointwise)+(
                    x,module.gate_scale,module.gate_bias)
                for amp in modes:
                    with self.subTest(device=device,shared=shared,bf16=amp):
                        calls = []
                        original = sc._cross_pool_residual_blocks

                        def track(p,m,g,rows):
                            with patch.object(sc,"_product_row_digits",wraps=sc._product_row_digits) as dots:
                                yield from original(p,m,g,rows)
                            live = sc._stored_fp32_nonzero(p[torch.unravel_index(rows,p.shape[:-1])])
                            calls.append((int(live.sum()),live.numel(),
                                          sum(c.args[1][0].numel() for c in dots.call_args_list)))

                        with patch.object(sc,"_cross_pool_residual_blocks",side_effect=track):
                            with torch.autocast(device,dtype=torch.bfloat16,enabled=amp,cache_enabled=False):
                                y = module(x,mask,None,message_chunk=1)
                            grads = torch.autograd.grad(y,args,g.to(y.dtype))
                        self.assertTrue(calls)
                        # Supported messages are identical wherever the
                        # upstream is nonzero, so their exact competition
                        # vanishes even before constructing D.
                        self.assertTrue(all(0 < support < full and work==0
                                            for support,full,work in calls))
                        expected_y = torch.tensor([1.5,1.5,-128.,-128.]*2,device=device)
                        torch.testing.assert_close(y[mask].float(),expected_y.expand(65,8),rtol=0.,atol=0.)
                        # Both private means vanish exactly across the paired
                        # upstream tokens. p=q=(.5,.5,0,0), sigmoid=.5.
                        expected_dx = g*torch.tensor([.25,.25,.5,.5]*2,device=device)
                        torch.testing.assert_close(grads[-3],expected_dx,rtol=0.,atol=0.)
                        for grad in grads[:-3]+grads[-2:]:
                            torch.testing.assert_close(grad,torch.zeros_like(grad),rtol=0.,atol=0.)
                        self.assertTrue((y[~mask]==0.).all())


    def test_cross_pool_compact_moment_and_residual_support(self):
        """EC-269: both consumers preserve original sparse key/row identity."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for width in (11, 2053):
                with self.subTest(device=device, width=width):
                    shape = (2, 3, width, 5)
                    gen = torch.Generator().manual_seed(269)
                    m = torch.randint(-4,5,shape[:2]+(5,width),generator=gen).to(
                        device=device,dtype=torch.float32).transpose(-2,-1)
                    p = torch.zeros((2,width,3),device=device).transpose(1,2)
                    p[0,0,[0,2,width-1]] = torch.tensor([.5,2.**-149,.25],device=device)
                    p[0,0,1] = -0.
                    p[0,1] = .5/width  # dense row, non-unit probability mass
                    p[0,2,3] = 1.      # structurally zero competition
                    p[1,1] = 1./width  # not selected
                    p[1,2,[1,3,width-1]] = torch.tensor([.125,.375,.25],device=device)
                    g = torch.tensor([[[2.**80,1.,-2.**80,2.**-149,0.],
                                       [1.,-2.,3.,1.,0.],
                                       [1.,2.,3.,4.,0.]],
                                      [[-1.,2.,1.,0.,0.],
                                       [1.,1.,1.,1.,0.],
                                       [-2.**80,1.,2.**80,0.,0.]]],device=device)
                    # Force actual competition on every supported multi-key
                    # selected row. The unsupported key's huge finite
                    # message must not enter either probability moment.
                    m[0,0,0,0] = 2.
                    m[0,0,2,0] = -2.
                    m[0,0,1,0] = 2.**100
                    m[0,1,0] = 0.
                    m[0,1,1] = 1.
                    m[1,2,1,0] = 2.
                    m[1,2,3,0] = -2.
                    m[...,4] = 0.
                    rows = torch.tensor([0,1,2,3,5],device=device)
                    count = torch.tensor([[4.,3.,4.],[3.,1.,4.]],device=device)
                    scale = torch.tensor([[.25,-.5,1.],[0.,1.,2.**-120]],device=device)
                    q = torch.zeros_like(p)
                    q[...,1] = .25
                    q[...,width//2] = 2.**-149
                    q[...,width-1] = .5
                    candidates = torch.zeros(shape,dtype=torch.bool,device=device)
                    for b,j in ((0,0),(0,1),(0,2),(1,0),(1,2)):
                        keys = sorted({0,1,2,3,width//2,width-2,width-1})
                        candidates[b,j,keys,:4] = True
                    candidates[0,0,2,1] = False
                    # A sparse middle block can be entirely absent from p
                    # yet have an active opposite pool and a fusion term.
                    fg = torch.zeros_like(m)
                    fg[...,width//2,0] = -2.**-100
                    fg[...,1,1] = 2.
                    fc = torch.full((2,3,1,5),.5,device=device)
                    ordinary = torch.full_like(m,-0.)
                    ordinary[1,1] = -17.
                    p0 = torch.full_like(p,-0.)
                    p0[1,1] = -17.
                    for logit,affine in ((True,False),(False,False),(False,True)):
                        with patch.object(sc,"_unsigned_radix_product",
                                          wraps=sc._unsigned_radix_product) as mul, patch.object(
                                sc,"_round_scaled_fp32_radix",
                                wraps=sc._round_scaled_fp32_radix) as rnd:
                            if logit:
                                actual = sc._cross_pool_logit_values(p,m,g,rows,p0)
                            else:
                                kw = (dict(row_scale=scale,fusion_g=fg,fusion_coeff=fc)
                                      if affine else {})
                                actual = sc._cross_pool_feature_values(
                                    p,q,m,g,count,candidates,ordinary,**kw)
                        # Count actual integer product lanes, independently
                        # of the new compact-index representation.
                        work = [(c.args[0].shape[1],c.args[1].shape[1],c.args[0].shape[0])
                                for c in mul.call_args_list]
                        expected_work = width+6
                        for pair in ((6,21),(8,21)):
                            self.assertEqual(sum(n for a,b,n in work if (a,b)==pair),
                                             expected_work)
                            self.assertTrue(all(n<=1024 for a,b,n in work if (a,b)==pair))
                        if logit:
                            self.assertEqual(sum(c.args[0].shape[0] for c in rnd.call_args_list),
                                             expected_work)
                        pp,qq,mm,gg,nn,ss,sel,ff,cc = [v.cpu().tolist() for v in
                            (p,q,m,g,count,scale,candidates,fg,fc.expand_as(m))]
                        bits = actual.contiguous().view(torch.int32).cpu().tolist()
                        initial = (p0 if logit else ordinary).contiguous().view(
                            torch.int32).cpu().tolist()
                        for b in range(2):
                            for j in range(3):
                                prob = list(map(F,pp[b][j]))
                                up = list(map(F,gg[b][j]))
                                D = [sum((F(v)*u for v,u in zip(key,up)),Fraction())
                                     for key in mm[b][j]]
                                mass = sum(prob)
                                W = sum(a*d for a,d in zip(prob,D))
                                factor = F(ss[b][j]) if affine else Fraction(1)
                                for k in range(width):
                                    h = prob[k]*(mass*D[k]-W)
                                    if logit:
                                        expect = (initial[b][j][k] if (b,j)==(1,1)
                                                  else _rational_reference_bits(h))
                                        self.assertEqual(bits[b][j][k],expect,(b,j,k))
                                    else:
                                        for t,chosen in enumerate(sel[b][j][k]):
                                            if not chosen:
                                                expect = initial[b][j][k][t]
                                            else:
                                                fused = F(ff[b][j][k][t])*F(cc[b][j][k][t]) if affine else 0
                                                value = factor*(h/F(nn[b][j])+F(qq[b][j][k])*up[t])+fused
                                                expect = _rational_reference_bits(value)
                                            self.assertEqual(bits[b][j][k][t],expect,(b,j,k,t))

    def test_cross_pool_compact_support_real_geometry_ema(self):
        """EC-269: sparse competing actual pools avoid zero-p limb products."""
        import rgformer._softmax_contraction as sc

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device=="cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for shared in (False,True):
                for amp in modes:
                    with self.subTest(device=device,shared=shared,bf16=amp):
                        bias = torch.tensor([0.,0.,-128.,-128.],device=device)
                        module = self._zero_depth_ema(
                            8,2,shared,2.**-120,bias.cpu()).to(device).eval()
                        mask = torch.ones((2,134),dtype=torch.bool,device=device)
                        mask[0,[1,129]] = False
                        mask[1] = False
                        x = torch.full((2,134,8),float("nan"),device=device)
                        x[mask] = bias.repeat(2)
                        x[0,0] = torch.tensor([1.,-1.,-128.,-128.]*2,device=device)
                        x[0,2] = torch.tensor([-1.,1.,-128.,-128.]*2,device=device)
                        x.requires_grad_()
                        g = torch.zeros_like(x)
                        g[0,0,1] = g[0,0,5] = 4.
                        args = tuple(layer.last.bias for layer in module.pointwise)+(
                            x,module.gate_scale,module.gate_bias)
                        original = sc._cross_pool_residual_blocks
                        counts = []

                        def track(p,m,up,rows):
                            blocks = original(p,m,up,rows)
                            work = []
                            expected = 0
                            while True:
                                # Limit instrumentation to generator
                                # work, not subsequent consumer calls.
                                with patch.object(sc,"_unsigned_radix_product",
                                                  wraps=sc._unsigned_radix_product) as mul:
                                    try:
                                        block = next(blocks)
                                    except StopIteration:
                                        break
                                work.extend((c.args[0].shape[1],c.args[1].shape[1],
                                             c.args[0].shape[0]) for c in mul.call_args_list)
                                ix,k,stop,q,support,residual = block
                                if residual is not None:
                                    expected += int(sc._stored_fp32_nonzero(q).sum())
                                    self.assertIsNotNone(support)
                                    self.assertEqual(residual.shape[0],support.numel())
                                    self.assertTrue(torch.equal(
                                        support,sc._stored_fp32_nonzero(q).nonzero(as_tuple=True)[0]))
                                yield block
                            for pair in ((6,21),(8,21)):
                                self.assertEqual(sum(n for a,b,n in work if (a,b)==pair),expected)
                            counts.append(expected)

                        with patch.object(sc,"_cross_pool_residual_blocks",side_effect=track):
                            with torch.autocast(device,dtype=torch.bfloat16,enabled=amp,
                                                cache_enabled=False):
                                y = module(x,mask,None,message_chunk=1)
                            grads = torch.autograd.grad(y,args,g.to(y.dtype))
                        self.assertGreaterEqual(counts.count(4),2)
                        self.assertTrue(all(n in (0,4) for n in counts))
                        expected_y = torch.zeros_like(y)
                        expected_y[mask] = ((x.detach()[mask]+bias.repeat(2))/2).to(y.dtype)
                        self.assertTrue(torch.equal(y,expected_y))
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        self.assertTrue((grads[-3][~mask]==0.).all())
                        self.assertTrue(torch.equal(grads[-2],torch.zeros_like(grads[-2])))
                        self.assertTrue(torch.equal(grads[-1],-torch.ones_like(grads[-1])))
                        # The sparse pool retains a nonzero weak direction
                        # in its real parameter gradient (not just a
                        # work-count test on a private helper).
                        for grad in grads[:-3]:
                            self.assertLess(float(grad[0]),0.)
                            self.assertEqual(float(grad[1]),4. if shared else 2.)
                            self.assertTrue((grad[2:]==0.).all())

    def test_cross_pool_structural_zero_competition(self):
        """EC-264: both consumers skip only provably zero weighted residuals."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for width in (5, 1031):
                with self.subTest(device=device, width=width):
                    last = width - 1
                    tokens = 131
                    # Noncontiguous banks, multiple leading dimensions,
                    # wide rows and late-token differences.
                    m = torch.zeros((2,3,tokens,width),device=device).transpose(-2,-1)
                    p = torch.zeros((2,width,3),device=device).transpose(1,2)
                    q = torch.zeros_like(p)
                    g = torch.zeros((2,3,tokens),device=device)
                    # Common messages on nonzero p/g support, despite
                    # non-unit mass, a subnormal p, enormous exact D,
                    # signed zeros and differences outside the support.
                    p[0,0,[0,2,last]] = torch.tensor([.5,tiny,.25],device=device)
                    p[0,0,1] = -0.
                    g[0,0,[0,64,130]] = torch.tensor([2.**100,tiny,-1.],device=device)
                    m[0,0,[0,2,last],0] = 2.**100
                    m[0,0,2,64] = -0.
                    m[0,0,[0,2,last],130] = 7.
                    m[0,0,1,0] = -2.**127
                    m[0,0,last,65] = 2.**127
                    g[0,0,65] = -0.
                    # One supported key (not necessarily unit mass).
                    p[0,1,last] = .75
                    g[0,1,0] = 2.**100
                    m[0,1,last,0] = 2.**100
                    # Empty probability support and a separate all-zero
                    # upstream row must also preserve direct/fusion terms.
                    g[0,2,0] = -1.
                    p[1,0,[0,last]] = .25
                    g[1,0] = -0.
                    m[1,0,last,64] = -2.**127
                    # Genuine competition appears only in the final
                    # token tile and at the final supported key. A
                    # minimum subnormal upstream and message must not
                    # be mistaken for zero, even when a native dot loses
                    # the tiny contribution next to the common large one.
                    p[1,1,[0,last]] = torch.tensor([.5,.25],device=device)
                    g[1,1,[0,129,130]] = torch.tensor([1.,tiny,2.**100],device=device)
                    m[1,1,[0,last],0] = 2.**100
                    m[1,1,last,129] = 1.
                    m[1,1,last,130] = tiny
                    p[1,2] = .125  # unselected
                    q[...,0] = .5
                    q[...,last] = tiny
                    fg = torch.zeros_like(m)
                    fg[0,0,0,0] = -2.**100
                    fg[0,1,1,1] = -tiny
                    fg[0,2,0,0] = 3.
                    fg[1,0,last,64] = -tiny
                    c = torch.full((2,3,1,tokens),.5,device=device)
                    scale = torch.tensor([[1.,-1.,-0.],[tiny,2.**100,1.]],device=device)
                    count = torch.tensor([[131.,7.,1.],[131.,131.,1.]],device=device)
                    candidates = torch.zeros_like(m,dtype=torch.bool)
                    for b,j in ((0,0),(0,1),(0,2),(1,0),(1,1)):
                        for k in (0,1,last):
                            candidates[b,j,k,[0,1,64,130]] = True
                    initial = torch.full_like(m,-0.)
                    initial[1,2] = 17.
                    logit_initial = torch.full_like(p,-0.)
                    logit_initial[1,2] = -17.
                    rows = torch.arange(5,device=device)
                    # Independent exact reference computes D only on
                    # supported keys, not the production comparison.
                    pp,qq,mm,gg,ff,cc,nn,ss = [
                        v.cpu() for v in (p,q,m,g,fg,c,count,scale)]
                    weighted = {}
                    for b,j in ((0,0),(0,1),(0,2),(1,0),(1,1)):
                        prob = list(map(F,pp[b,j].tolist()))
                        upstream = list(map(F,gg[b,j].tolist()))
                        dot = {k:sum((F(v)*u for v,u in zip(mm[b,j,k].tolist(),upstream)),Fraction())
                               for k,pk in enumerate(prob) if pk}
                        mass = sum(prob)
                        moment = sum((prob[k]*d for k,d in dot.items()),Fraction())
                        weighted[b,j] = [pk*(mass*dot[k]-moment) if pk else Fraction()
                                         for k,pk in enumerate(prob)]
                    expected_work = 2 * (1 if width <= 1024 else 2)
                    with patch.object(sc,"_product_row_digits",wraps=sc._product_row_digits) as dots:
                        logit = sc._cross_pool_logit_values(p,m,g,rows,logit_initial)
                    self.assertEqual(sum(call.args[1][0].numel()
                                         for call in dots.call_args_list),expected_work)
                    logit_bits = logit.contiguous().view(torch.int32).cpu()
                    for (b,j),values in weighted.items():
                        self.assertEqual(logit_bits[b,j].tolist(),
                                         [_rational_reference_bits(v) for v in values])
                    self.assertTrue(torch.equal(logit_bits[1,2],
                                                 logit_initial[1,2].view(torch.int32).cpu()))
                    self.assertTrue(weighted[1,1][0] < 0 < weighted[1,1][last])
                    for scaled in (False,True):
                        with patch.object(sc,"_product_row_digits",wraps=sc._product_row_digits) as dots:
                            actual = sc._cross_pool_feature_values(
                                p,q,m,g,count,candidates,initial,
                                fusion_g=fg,fusion_coeff=c,
                                row_scale=scale if scaled else None)
                        self.assertEqual(sum(call.args[1][0].numel()
                                             for call in dots.call_args_list),expected_work)
                        self.assertTrue(all(call.args[1][0].numel() <= 1024
                                            for call in dots.call_args_list))
                        bits = actual.contiguous().view(torch.int32).cpu()
                        sel = candidates.cpu()
                        self.assertTrue(torch.equal(bits[~sel],
                            initial.contiguous().view(torch.int32).cpu()[~sel]))
                        for b,j,k,t in sel.nonzero().tolist():
                            factor = F(float(ss[b,j])) if scaled else Fraction(1)
                            value = (factor*(weighted[b,j][k]/F(float(nn[b,j]))+
                                      F(float(qq[b,j,k]))*F(float(gg[b,j,t])))+
                                      F(float(ff[b,j,k,t]))*F(float(cc[b,j,0,t])))
                            self.assertEqual(int(bits[b,j,k,t]),
                                             _rational_reference_bits(value),(b,j,k,t,scaled))

    def test_cross_pool_feature_vjp_exact_zero_mean_partition(self):
        """EC-263: zero means do not divide; nonzero integer tails still do."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            shape = (1, 5, 5, 9)
            m = torch.zeros((1,5,9,5),device=device).transpose(-2,-1)
            fg = torch.zeros_like(m)
            p = torch.tensor([[[.25,.25,.25,0.,-0.],
                               [.5,.25,tiny,0.,-0.],
                               [.5,.5,tiny,0.,0.],
                               [.5,.25,.125,0.,0.],
                               [-0.,0.,1.,0.,0.]]],device=device)
            q = torch.tensor([[[.5,.25,.25,.5,tiny],
                               [.5,0.,.125,.25,0.],
                               [0.,0.,0.,0.,0.],
                               [.5,.25,.25,0.,0.],
                               [.25,.25,.25,.25,0.]]],device=device)
            g = torch.zeros((1,5,9),device=device)
            # D=(1,0,2): the middle-of-mass key has exact zero mean,
            # alongside true competition and zero-probability keys.
            g[0,0,:4] = torch.tensor([1.,-1.,-1.,tiny],device=device)
            m[0,0,0,0],m[0,0,2,0] = 1.,2.
            m[0,0,3,0] = 2.**127
            # Distinct messages with identical exact dots, including
            # a subnormal supported key and non-unit probability mass.
            g[0,1,:2] = 1.
            m[0,1,0,:2] = torch.tensor([2.,-1.],device=device)
            m[0,1,1,:2] = torch.tensor([-1.,2.],device=device)
            m[0,1,2,0] = 1.
            # A truly nonzero residual much smaller than minsub.
            # Even when the final result rounds to zero, it must not
            # be classified as a zero mean, and negative zero survives.
            g[0,2,0] = tiny
            m[0,2,1,0] = tiny
            # Nonzero unscaled means; negative stored zero scale
            # removes them only in the scaled case, not the fusion.
            g[0,3,0] = 2.**100
            m[0,3,0,0] = 2.**-100
            m[0,3,1,0] = -2.**-100
            g[0,4,0] = -tiny
            m[0,4,2,0] = 2.**100
            # Fusion independently cancels a direct product, survives
            # zero scale, and produces a genuine negative rounded zero.
            fg[0,0,0,0] = -1.
            fg[0,0,3,1] = 1.
            fg[0,0,4,2] = -tiny
            fg[0,3,1,3] = 7.
            fg[0,4,0,0] = -tiny
            c = torch.full((1,5,1,9),.5,device=device)
            count = torch.tensor([[3.,7.,2.**40,16777220.,1.]],device=device)
            scale = torch.tensor([[1.,-2.**100,tiny,-0.,-1.]],device=device)
            selected = torch.ones(shape,dtype=torch.bool,device=device)
            selected[...,8] = False
            selected[0,1,3,::2] = False
            selected[0,4,4] = False
            ordinary = torch.full_like(m,-0.)
            ordinary[0,4,4] = 17.
            pp,qq,mm,gg,ff,cc,nn,ss,sel = [
                v.cpu().tolist()[0] for v in (p,q,m,g,fg,c,count,scale,selected)]
            initial = ordinary.contiguous().view(torch.int32).cpu().tolist()[0]
            for scaled in (False,True):
                for fusion in (False,True):
                    with self.subTest(device=device,scaled=scaled,fusion=fusion):
                        with patch.object(sc,"_WEIGHTED_REPAIR_ITEMS",33), patch.object(
                                sc,"_divide_fp32_radix_magnitude",
                                wraps=sc._divide_fp32_radix_magnitude) as divide:
                            actual = sc._cross_pool_feature_values(
                                p,q,m,g,count,selected,ordinary,
                                fusion_g=fg if fusion else None,
                                fusion_coeff=c if fusion else None,
                                row_scale=scale if scaled else None)
                        bits = actual.contiguous().view(torch.int32).cpu().tolist()[0]
                        expected_divisions = 0
                        for row in range(5):
                            pr = list(map(F,pp[row]))
                            up = list(map(F,gg[row]))
                            dots = [sum((F(v)*u for v,u in zip(key,up)),Fraction())
                                    for key in mm[row]]
                            mass = sum(pr)
                            moment = sum(a*d for a,d in zip(pr,dots))
                            factor = F(ss[row]) if scaled else Fraction(1)
                            for k in range(5):
                                mean = factor*pr[k]*(mass*dots[k]-moment)/F(nn[row])
                                expected_divisions += int(bool(mean) and any(sel[row][k]))
                                for t in range(9):
                                    if not sel[row][k][t]:
                                        expected = initial[row][k][t]
                                    else:
                                        value = mean+factor*F(qq[row][k])*up[t]
                                        if fusion:
                                            value += F(ff[row][k][t])*F(cc[row][0][t])
                                        expected = _rational_reference_bits(value)
                                    self.assertEqual(bits[row][k][t],expected,(row,k,t))
                        self.assertEqual(expected_divisions,5 if scaled else 8)
                        self.assertEqual(sum(call.args[0].shape[0]
                                             for call in divide.call_args_list),
                                         expected_divisions)
                        self.assertEqual(bits[2][0][0],-(1<<31))

    def test_cross_pool_feature_vjp_zero_mean_real_geometry_ema(self):
        """EC-263: real dense/sparse private pools with exact cancellation."""
        import rgformer._softmax_contraction as sc

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device=="cpu" or torch.cuda.is_bf16_supported() else [])
            for shared in (False,True):
                for sparse in (False,True):
                    bias = [2.,2.,-128.,-128.] if sparse else [2.,2.,2.,2.]
                    xval = [1.,1.,-128.,-128.] if sparse else [1.]*4
                    module = self._zero_depth_ema(
                        8,2,shared,1.,torch.tensor(bias)).to(device).eval()
                    with torch.no_grad():
                        module.gate_bias.fill_(-3.)
                    mask = torch.ones((2,67),dtype=torch.bool,device=device)
                    mask[0,[1,65]] = False
                    mask[1] = False
                    x = torch.full((2,67,8),float("nan"),device=device)
                    x[mask] = torch.tensor(xval*2,device=device)
                    x.requires_grad_()
                    g = torch.zeros_like(x)
                    active = torch.zeros((65,8),device=device)
                    active[:64:2] = 2.**100
                    active[1:64:2] = -2.**100
                    g[mask] = active
                    args = tuple(layer.last.bias for layer in module.pointwise)+(
                        x,module.gate_scale,module.gate_bias)
                    for amp in modes:
                        with self.subTest(device=device,shared=shared,sparse=sparse,bf16=amp):
                            calls = []
                            recover = sc._cross_pool_feature_values
                            def track(*args,**kwargs):
                                with patch.object(sc,"_divide_fp32_radix_magnitude",
                                                  wraps=sc._divide_fp32_radix_magnitude) as divide:
                                    result = recover(*args,**kwargs)
                                calls.append((int(args[5].any(-1).sum()),
                                              sum(c.args[0].shape[0] for c in divide.call_args_list)))
                                return result
                            with patch.object(sc,"_cross_pool_feature_values",side_effect=track):
                                with torch.autocast(device,dtype=torch.bfloat16,enabled=amp,
                                                    cache_enabled=False):
                                    y = module(x,mask,None,message_chunk=1)
                                grads = torch.autograd.grad(y,args,g.to(y.dtype))
                            self.assertTrue(calls)
                            self.assertTrue(all(keys>0 and divided==0 for keys,divided in calls))
                            target = [1.5,1.5,-128.,-128.] if sparse else [1.5]*4
                            # In the dense case score=.25*(1+2)*4=3,
                            # as in the sparse case, so the gate is .5.
                            torch.testing.assert_close(
                                y[mask].float(),torch.tensor(target*2,device=device).expand(65,8),
                                rtol=0.,atol=0.)
                            dx = [.25,.25,.5,.5] if sparse else [.25]*4
                            torch.testing.assert_close(grads[-3],g*torch.tensor(dx*2,device=device),
                                                       rtol=0.,atol=0.)
                            for grad in grads[:-3]+grads[-2:]:
                                torch.testing.assert_close(grad,torch.zeros_like(grad),rtol=0.,atol=0.)
                            self.assertTrue((y[~mask]==0.).all())

    def test_cross_pool_feature_vjp_mean_only_lane_reuse(self):
        """EC-268: only exact local zeros may reuse the rounded mean."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for width, tokens in ((5, 131), (1031, 5)):
                # Noncontiguous feature banks and multiple key/token
                # tiles; the far supported key affects the full moment.
                shape = (1, 3, width, tokens)
                m = torch.zeros((1, 3, tokens, width), device=device).transpose(-2, -1)
                fg = torch.zeros_like(m)
                p = torch.zeros(shape[:-1], device=device)
                q = torch.zeros_like(p)
                g = torch.zeros((1, 3, tokens), device=device)
                c = torch.full((1, 3, 1, tokens), .5, device=device)
                p[0, 0, [0, 1, 2, width-1]] = .25
                p[0, 1, :2] = .5
                p[0, 2, :2] = .25  # non-unit probability mass
                p[..., 3] = -0.
                q[0, 0, 1] = .5
                q[0, 0, 2] = -0.
                q[0, 0, -1] = tiny
                q[0, 1, 0] = tiny
                q[0, 2, 0] = 1.
                g[0, 0, 0], g[0, 0, 1] = 1., tiny
                g[0, 1, 0] = tiny
                g[0, 2, 0] = 1.
                g[..., -2] = -0.
                m[0, 0, 1, 0], m[0, 0, 2, 0] = 1., -1.
                m[0, 0, -1, 1] = 1.
                m[0, 1, 0, 0] = tiny
                m[0, 2, 1, 0] = 4.
                # Independent local paths: direct-only, fusion-only,
                # both, signed zero, and a nonzero subnormal product.
                fg[0, 0, 0, 0] = 2.
                fg[0, 0, 1, 0] = -1.
                fg[0, 0, 2, 1] = tiny
                fg[0, 0, 0, 2] = 2.**127
                c[0, 0, 0, 1] = tiny
                c[0, 0, 0, 2] = -0.
                fg[0, 1, 1, 1] = -0.
                fg[0, 2, 1, 1] = 7.
                count = torch.tensor([[float(tokens-1), 3., 7.]], device=device)
                scale = torch.tensor([[-2.**-20, 1., -0.]], device=device)
                chosen = torch.zeros(shape, dtype=torch.bool, device=device)
                chosen[..., [0, 1, 2, 3, width-1], :-1] = True
                chosen[0, 0, 1, 2::2] = False
                chosen[..., -1] = False
                ordinary = torch.full_like(m, -0.)
                ordinary[..., -1] = 17.
                pp, qq, mm, gg, ff, cc, nn, ss, sel = [
                    v.cpu().tolist()[0] for v in (p, q, m, g, fg, c, count, scale, chosen)]
                initial = ordinary.contiguous().view(torch.int32).cpu().tolist()[0]

                for scaled in (False, True):
                    for fusion in (False, True):
                        with self.subTest(device=device, width=width,
                                          scaled=scaled, fusion=fusion):
                            # Force repeated token chunks even in the
                            # narrow case, and retain a wide key boundary.
                            with patch.object(sc, "_WEIGHTED_REPAIR_ITEMS", 128), patch.object(
                                    sc, "_round_fp32_radix_floor",
                                    wraps=sc._round_fp32_radix_floor) as floor, patch.object(
                                    sc, "_accumulate_fp32_products",
                                    wraps=sc._accumulate_fp32_products) as products:
                                actual = sc._cross_pool_feature_values(
                                    p, q, m, g, count, chosen, ordinary,
                                    fusion_g=fg if fusion else None,
                                    fusion_coeff=c if fusion else None,
                                    row_scale=scale if scaled else None)
                            bits = actual.contiguous().view(torch.int32).cpu().tolist()[0]
                            mean_rounds = local_lanes = repeated_means = 0
                            for row in range(3):
                                prob = list(map(F, pp[row]))
                                up = list(map(F, gg[row]))
                                dots = [sum((F(v)*u for v,u in zip(key,up)), Fraction())
                                        for key in mm[row]]
                                mass = sum(prob)
                                moment = sum(a*d for a,d in zip(prob,dots))
                                factor = F(ss[row]) if scaled else Fraction(1)
                                for k in range(width):
                                    mean = factor*prob[k]*(mass*dots[k]-moment)/F(nn[row])
                                    quiet_mean_lanes = 0
                                    for t in range(tokens):
                                        if not sel[row][k][t]:
                                            expected = initial[row][k][t]
                                        else:
                                            direct = factor*F(qq[row][k])*up[t]
                                            fused = (F(ff[row][k][t])*F(cc[row][0][t])
                                                     if fusion else Fraction())
                                            # Test each product, not their sum:
                                            # cancellation still needs the
                                            # original unrounded mean bank.
                                            local = bool(direct or fused)
                                            local_lanes += local
                                            mean_rounds += bool(mean and local)
                                            quiet_mean_lanes += bool(mean and not local)
                                            expected = _rational_reference_bits(mean+direct+fused)
                                        self.assertEqual(bits[row][k][t], expected, (row,k,t))
                                    mean_rounds += bool(quiet_mean_lanes)
                                    repeated_means += max(0, quiet_mean_lanes-1)
                            self.assertGreater(repeated_means, 0)
                            self.assertGreater(local_lanes, 0)
                            self.assertEqual(sum(call.args[0].shape[0]
                                                 for call in floor.call_args_list), mean_rounds)
                            self.assertEqual(sum(call.args[0].shape[0]
                                                 for call in products.call_args_list),
                                             local_lanes*(2 if fusion else 1))
                            # A strictly nonzero negative mean below the
                            # representable range must keep its sign.
                            self.assertEqual(bits[1][1][2], -(1<<31))
                            self.assertEqual(bits[1][3][2], 0)

    def test_cross_pool_feature_vjp_mean_only_real_geometry_ema(self):
        """EC-268: the real early private mean survives sparse upstreams."""
        import rgformer._softmax_contraction as sc
        from fractions import Fraction
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device=="cpu" or
                               torch.cuda.is_bf16_supported() else [])
            for shared in (False, True):
                for amp in modes:
                    with self.subTest(device=device, shared=shared, bf16=amp):
                        module = self._zero_depth_ema(
                            8, 2, shared, 2.**-120, torch.zeros(4)).to(device).eval()
                        mask = torch.ones((2, 134), dtype=torch.bool, device=device)
                        mask[0, [1,129]] = False
                        mask[1] = False
                        x = torch.zeros((2,134,8), device=device)
                        x[~mask] = float("nan")
                        x[0,0] = torch.tensor([0.,1.,-1.,0.]*2, device=device)
                        x[0,2] = -x[0,0]
                        x.requires_grad_()
                        g = torch.zeros_like(x)
                        g[0,0,1] = g[0,0,5] = 4.
                        args = tuple(layer.last.bias for layer in module.pointwise)+(
                            x,module.gate_scale,module.gate_bias)
                        recover = sc._cross_pool_feature_values
                        counts = []

                        def track(*args, **kw):
                            p,q,m,up,n,selected,ordinary = args
                            with patch.object(sc, "_round_fp32_radix_floor",
                                              wraps=sc._round_fp32_radix_floor) as floor, patch.object(
                                    sc, "_accumulate_fp32_products",
                                    wraps=sc._accumulate_fp32_products) as prod:
                                value = recover(*args, **kw)
                            # Compare the actual production recovery to
                            # its exact stored-factor formula. Do not
                            # inject a selection mask or fake the pool.
                            pp,qq,mm,uu,nn,sel = [v.detach().cpu().tolist() for v in
                                                 (p,q,m,up,n,selected)]
                            scale = kw.get("row_scale")
                            ss = torch.ones_like(n).cpu().tolist() if scale is None else scale.cpu().tolist()
                            fg = kw.get("fusion_g")
                            ff = None if fg is None else fg.cpu().tolist()
                            cc = None if fg is None else kw["fusion_coeff"].expand_as(m).cpu().tolist()
                            bits = value.contiguous().view(torch.int32).cpu().tolist()
                            repeats = mean_rounds = local_lanes = 0
                            for b in range(p.shape[0]):
                                for j in range(p.shape[1]):
                                    pr = list(map(F,pp[b][j]))
                                    u = list(map(F,uu[b][j]))
                                    mass = sum(pr)
                                    dots = [sum((F(v)*z for v,z in zip(key,u)),Fraction())
                                            for key in mm[b][j]]
                                    moment = sum(a*d for a,d in zip(pr,dots))
                                    factor = F(ss[b][j])
                                    for k in range(p.shape[-1]):
                                        mean = factor*pr[k]*(mass*dots[k]-moment)/F(nn[b][j])
                                        quiet = 0
                                        for t, chosen in enumerate(sel[b][j][k]):
                                            if not chosen:
                                                continue
                                            direct = factor*F(qq[b][j][k])*u[t]
                                            fused = (Fraction() if ff is None else
                                                     F(ff[b][j][k][t])*F(cc[b][j][k][t]))
                                            local = bool(direct or fused)
                                            local_lanes += local
                                            mean_rounds += bool(mean and local)
                                            quiet += bool(mean and not local)
                                            self.assertEqual(bits[b][j][k][t],
                                                             _rational_reference_bits(mean+direct+fused))
                                        mean_rounds += bool(quiet)
                                        repeats += max(0, quiet-1)
                            rounded = sum(call.args[0].shape[0] for call in floor.call_args_list)
                            self.assertEqual(rounded, mean_rounds)
                            self.assertEqual(sum(call.args[0].shape[0]
                                                 for call in prod.call_args_list),
                                             local_lanes*(1 if fg is None else 2))
                            counts.append((repeats, rounded))
                            return value

                        with patch.object(sc, "_cross_pool_feature_values", side_effect=track):
                            with torch.autocast(device, dtype=torch.bfloat16, enabled=amp,
                                                cache_enabled=False):
                                y = module(x,mask,None,message_chunk=1)
                            grads = torch.autograd.grad(y,args,g.to(y.dtype))
                        self.assertTrue(counts)
                        self.assertGreater(sum(repeats for repeats,_ in counts), 0)
                        expected_y = torch.zeros_like(y)
                        expected_y[mask] = x.detach()[mask].to(y.dtype)/2
                        self.assertTrue(torch.equal(y,expected_y))
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                        self.assertTrue((grads[-3][~mask]==0.).all())
                        # The geometry branch and gate retain their
                        # original real-module gradient contracts.
                        self.assertTrue(torch.equal(grads[-2],torch.zeros_like(grads[-2])))
                        self.assertTrue(torch.equal(grads[-1],torch.ones_like(grads[-1])))

    def test_cross_pool_feature_vjp_mean_quotient_reuse(self):
        """EC-261: selected keys share exact quotients across token chunks."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            gen = torch.Generator().manual_seed(261)
            shape = (2, 3, 5, 263)
            tiny = 2.**-149
            # Transposed, noncontiguous feature banks; independent rows have
            # different real or synthetic stored divisors. The large counts
            # exercise the numeric kernel without allocating huge sequences.
            m = torch.randn(shape[:2]+(shape[-1],shape[-2]),
                            generator=gen).transpose(-2,-1).to(device)
            fg = torch.randn(shape[:2]+(shape[-1],shape[-2]),
                             generator=gen).transpose(-2,-1).to(device)
            g = torch.randn(shape[:2]+(shape[-1],),generator=gen).to(device)
            c = torch.rand(shape[:2]+(1,shape[-1]),generator=gen).to(device)
            p = torch.tensor([[[.5,.5,0.,-0.,0.],
                               [.5,.25,tiny,-0.,.125],
                               [.25,.25,.125,.25,.125]],
                              [[0.,1.,0.,-0.,0.],
                               [.75,.125,.125,0.,-0.],
                               [.5,.5,0.,0.,-0.]]],device=device)
            q = torch.tensor([[[.5,0.,.25,.25,-0.],
                               [tiny,.125,.75,.125,0.],
                               [.125,.25,.125,.25,.25]],
                              [[.25,0.,.25,.25,.25],
                               [.5,.5,0.,0.,-0.],
                               [0.,0.,1.,0.,-0.]]],device=device)
            count = torch.tensor([[3.,257.,16777219.],[2.**40,2.**63,1.]],
                                 device=device)
            scale = torch.tensor([[1.,-2.**100,2.**-100],[0.,-1.,1.]],
                                 device=device)
            valid = torch.ones_like(g,dtype=torch.bool)
            valid[0,0] = False
            valid[0,0,[0,2,3]] = True
            valid[0,1,[1,65,129,193,260,262]] = False
            valid[1,2] = False
            valid[1,2,0] = True
            # Cancellation across zero and an exact fractional mean at
            # count=3. Also exercise negative rounding to zero at count=1.
            m[0,0].zero_()
            g[0,0].zero_()
            fg[0,0].zero_()
            m[0,0,0,0] = 12.-2.**-20
            g[0,0,[0,2,3]] = torch.tensor([1.,-2.,2.],device=device)
            m[1,2].zero_()
            g[1,2].zero_()
            fg[1,2].zero_()
            m[1,2,0,0] = tiny
            g[1,2,0] = 1.
            # Finite full-range factors, including genuine final overflow.
            m[0,1,0,0] = 2.**120
            g[0,1,0] = 2.**30
            fg[0,2,1,4] = -2.**127
            c[0,2,0,4] = 1.
            m.masked_fill_(~valid.unsqueeze(-2),0.)
            g.masked_fill_(~valid,0.)
            fg.masked_fill_(~valid.unsqueeze(-2),0.)
            candidates = valid.unsqueeze(-2).expand(shape).clone()
            candidates[0,1,2] = False
            candidates[0,2,:,::2] = False
            candidates[1,0] = False
            candidates[1,0,1,7] = True
            candidates[1,1,4] = False
            ordinary = torch.full_like(m,17.)
            ordinary[~candidates] = -0.
            # Obtain the actual stored factors once; all expected values
            # below are independent rational arithmetic, not the old kernel.
            pp,qq,mm,gg,ff,cc,nn,ss,sel = [v.cpu().tolist() for v in
                (p,q,m,g,fg,c,count,scale,candidates)]
            # EC-263 retains the EC-261 one-division-per-key guarantee
            # for nonzero exact means only. Derive the expected bank size
            # from the same independent rational model as the value oracle.
            live_means = []
            for b in range(shape[0]):
                for j in range(shape[1]):
                    prob = list(map(F,pp[b][j]))
                    upstream = list(map(F,gg[b][j]))
                    dots = [sum((F(v)*u for v,u in zip(row,upstream)),Fraction())
                            for row in mm[b][j]]
                    mass = sum(prob)
                    moment = sum(pr*d for pr,d in zip(prob,dots))
                    live_means.extend((b,j,k) for k in range(shape[2])
                                      if any(sel[b][j][k])
                                      and prob[k]*(mass*dots[k]-moment))
            for fusion,scaled in ((False,False),(True,False),
                                  (False,True),(True,True)):
                with self.subTest(device=device,fusion=fusion,scaled=scaled):
                    expected_keys = sum(not scaled or ss[b][j] != 0.
                                        for b,j,k in live_means)
                    # Force multiple token blocks in the production helper
                    # without needing a huge artificial network capacity.
                    with patch.object(sc,"_WEIGHTED_REPAIR_ITEMS",512), patch.object(
                            sc,"_divide_fp32_radix_magnitude",
                            wraps=sc._divide_fp32_radix_magnitude) as divide:
                        result = sc._cross_pool_feature_values(
                            p,q,m,g,count,candidates,ordinary,
                            fusion_g=fg if fusion else None,
                            fusion_coeff=c if fusion else None,
                            row_scale=scale if scaled else None)
                    self.assertEqual(sum(call.args[0].shape[0]
                                         for call in divide.call_args_list),expected_keys)
                    self.assertTrue(all(call.args[0].shape[0]<=1024
                                        for call in divide.call_args_list))
                    actual = result.contiguous().view(torch.int32).cpu().tolist()
                    for b in range(shape[0]):
                        for j in range(shape[1]):
                            prob = [F(v) for v in pp[b][j]]
                            other = [F(v) for v in qq[b][j]]
                            upstream = [F(v) for v in gg[b][j]]
                            mass = sum(prob)
                            dots = [sum((F(v)*u for v,u in zip(row,upstream)),
                                        Fraction()) for row in mm[b][j]]
                            moment = sum(pr*d for pr,d in zip(prob,dots))
                            factor = F(ss[b][j]) if scaled else Fraction(1)
                            divisor = F(nn[b][j])
                            for k in range(shape[2]):
                                mean = factor*prob[k]*(mass*dots[k]-moment)/divisor
                                for t,selected in enumerate(sel[b][j][k]):
                                    if not selected:
                                        self.assertEqual(actual[b][j][k][t],-(1<<31))
                                        continue
                                    expected = mean+factor*other[k]*upstream[t]
                                    if fusion:
                                        expected += F(ff[b][j][k][t])*F(cc[b][j][0][t])
                                    self.assertEqual(actual[b][j][k][t],
                                                     _rational_reference_bits(expected),
                                                     (b,j,k,t))
                    self.assertEqual(actual[1][2][1][0],-(1<<31))

    def test_cross_pool_feature_vjp_quotient_real_geometry_ema(self):
        """EC-261: actual long shared/independent gate recovers all lanes."""
        import rgformer._softmax_contraction as sc
        from fractions import Fraction

        F = Fraction.from_float

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for shared in (False,True):
                module = self._zero_depth_ema(
                    4,2,shared,1.,torch.tensor([2.,2.])).to(device).eval()
                with torch.no_grad():
                    module.gate_bias.fill_(-2.)
                mask = torch.ones((2,67),dtype=torch.bool,device=device)
                mask[0,[1,65]] = False
                mask[1] = False
                x = torch.full((2,67,4),float("nan"),device=device)
                x[mask] = torch.tensor(
                    [2.**-30,-2.**-30,2.**-30,-2.**-30],device=device)
                x.requires_grad_()
                g = torch.zeros_like(x)
                g[mask] = 2.**120
                args = tuple(layer.last.bias for layer in module.pointwise)+(
                    x,module.gate_scale,module.gate_bias)
                calls = []
                recover = sc._cross_pool_feature_values

                def track(*args,**kwargs):
                    candidates = args[5]
                    with patch.object(sc,"_divide_fp32_radix_magnitude",
                                      wraps=sc._divide_fp32_radix_magnitude) as divide:
                        value = recover(*args,**kwargs)
                    # A selected key can have an exact zero mean (EC-263).
                    # Keep the EC-261 work-count assertion against the
                    # independent exact stored-factor formula, not a
                    # rounded logit or the recovery's own selection mask.
                    p = args[0].detach().flatten(0,-2).cpu().tolist()
                    m = args[2].detach().flatten(0,-3).cpu().tolist()
                    g = args[3].detach().flatten(0,-2).cpu().tolist()
                    selected = candidates.any(-1).reshape(-1,candidates.shape[-2]).cpu().tolist()
                    scale = kwargs.get("row_scale")
                    scales = ([1.]*len(p) if scale is None else
                              scale.detach().reshape(-1).cpu().tolist())
                    expected = 0
                    for probs, messages, upstream, keys, factor in zip(p,m,g,selected,scales):
                        if not factor or not any(keys):
                            continue
                        probs = list(map(F,probs))
                        upstream = list(map(F,upstream))
                        dots = [sum((F(v)*u for v,u in zip(key,upstream)),Fraction())
                                for key in messages]
                        mass = sum(probs)
                        moment = sum(a*d for a,d in zip(probs,dots))
                        expected += sum(bool(chosen and a*(mass*d-moment))
                                        for chosen,a,d in zip(keys,probs,dots))
                    calls.append((int(candidates.sum()),expected,
                                  sum(call.args[0].shape[0] for call in divide.call_args_list)))
                    return value

                with patch.object(sc,"_cross_pool_feature_values",side_effect=track):
                    y = module(x,mask,None,message_chunk=1)
                    grads = torch.autograd.grad(y,args,g)
                self.assertGreater(len(calls),0)
                self.assertGreater(sum(lanes for lanes,_,_ in calls),100)
                self.assertTrue(all(keys==divided for _,keys,divided in calls))
                target = torch.tensor([-2.**89,2.**89],device=device)*65
                for grad in grads[:-3]:
                    torch.testing.assert_close(grad,target*(2 if shared else 1),
                                               rtol=0.,atol=0.)
                self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                self.assertTrue((y[~mask]==0.).all())
                self.assertTrue((grads[-3][~mask]==0.).all())

    def test_cross_pool_fusion_feature_vjp_real_geometry_ema(self):
        """EC-247: full module preserves a low word across both final paths."""
        import rgformer.geometry_ema as gm
        from torch.autograd import forward_ad as ad

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + (
                [True] if device == "cpu" or torch.cuda.is_bf16_supported() else [])
            for shared in (True,False):
                module = self._zero_depth_ema(
                    4,2,shared,1.,torch.tensor([2.,2.])).to(device).eval()
                with torch.no_grad():
                    module.gate_bias.fill_(-2.)
                mask = torch.tensor([[True,False],[False,False]],
                                    device=device)
                base = torch.full((2,2,4),float("nan"),device=device)
                base[0,0] = torch.tensor(
                    [2.**-30, -2.**-30, 2.**-30, -2.**-30],device=device)
                for amp in modes:
                    with self.subTest(device=device,shared=shared,bf16=amp), \
                            torch.autocast(device,dtype=torch.bfloat16,
                                           enabled=amp,cache_enabled=False):
                        x = base.clone().requires_grad_()
                        upstream = torch.full_like(base,2.**120)
                        upstream[~mask] = 0.
                        actual = module(x,mask,None,message_chunk=1)
                        # The prior graph rounds pool and gate VJPs
                        # separately; this is a genuine same-module
                        # counterfactual, not a substituted toy expression.
                        with patch("rgformer.geometry_ema._attach_geometry_ema_fused_feature_vjp",
                                   side_effect=lambda fused,*args:fused):
                            old = module(x,mask,None,message_chunk=1)
                        torch.testing.assert_close(actual,old,rtol=0.,atol=0.)
                        self.assertTrue((actual[~mask] == 0).all())
                        params = [layer.last.bias for layer in module.pointwise]
                        new_grad = torch.autograd.grad(
                            actual,tuple(params)+(x,),upstream,
                            retain_graph=True)
                        old_grad = torch.autograd.grad(
                            old,tuple(params)+(x,),upstream)
                        expected = torch.tensor([-2.**89,2.**89],
                                                device=device)
                        for j,vec in enumerate(new_grad[:-1]):
                            target = expected * (2 if shared else 1)
                            torch.testing.assert_close(vec.float(),target,
                                                       rtol=0.,atol=0.)
                            self.assertTrue((old_grad[j] == 0).all())
                        self.assertTrue(torch.isfinite(new_grad[-1]).all())
                        self.assertTrue((new_grad[-1][~mask] == 0).all())
                        # Forward-mode remains identical to the historical
                        # live analytic tangent (EC-239/241/244).
                        primal_input = base.clone().masked_fill(~mask[...,None],0.)
                        dx = torch.tensor([[[.1,-.3,.2,.4],[0.,0.,0.,0.]],
                                           [[0.,0.,0.,0.],[0.,0.,0.,0.]]],
                                          device=device)
                        with ad.dual_level():
                            x_dual = ad.make_dual(primal_input,dx)
                            yp = module(x_dual,mask,None,message_chunk=1)
                            with patch(
                                "rgformer.geometry_ema._attach_geometry_ema_fused_feature_vjp",
                                side_effect=lambda fused,*args:fused):
                                yo = module(x_dual,mask,None,message_chunk=1)
                            xp,xt = ad.unpack_dual(yp)
                            op,ot = ad.unpack_dual(yo)
                            torch.testing.assert_close(xp,op,rtol=0.,atol=0.)
                            torch.testing.assert_close(xt,ot,rtol=0.,atol=0.)


    def test_cross_pool_affine_feature_vjp_stored_factors(self):
        """EC-248: do not round the affine score gradient before either pool."""
        from fractions import Fraction
        from rgformer._softmax_contraction import joint_cross_pool_fusion_feature_vjp
        from tests.geometry_convolution import _rational_reference_bits

        f = lambda value: Fraction(float(value))
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                # Non-contiguous two-key banks and distinct signed group scales.
                p = torch.tensor([[[.5,.5]], [[.5,.5]], [[1.,0.]],
                                  [[.5,.5]], [[.5,.5]], [[.5,.5]],
                                  [[.5,.5]], [[.5,.5]], [[.5,.5]],
                                  [[.5,.5]]], device=device)
                q = p.clone()
                m = torch.zeros(10,1,3,2,device=device).transpose(-2,-1)
                g = torch.zeros(10,1,3,device=device)
                scale = torch.tensor([2.**100, -2.**-60, 1.-2.**-23,
                                      2.**100, 2.**-1, -2.**-1,
                                      2.**100, float("inf"), 2.**100,
                                      0.], device=device).reshape(10,1,1)
                fg = torch.zeros_like(m)
                coeff = torch.ones(10,1,1,3,device=device)
                valid = torch.ones(10,1,3,dtype=torch.bool,device=device)
                g[0,0,0] = 2.**28      # intermediate +Inf, finite final direct
                g[1,0,0] = 2.**-100   # intermediate -0, large message recovers
                m[1,0,0,0] = 2.**100
                g[2,0,0] = 1.+2.**-23 # rounded product is 1, residual -2**-46
                fg[2,0,0,0] = -1.
                g[3,0,0] = 2.**29      # genuine final overflow, not clamped
                g[4,0,0] = 3.*2.**-149
                g[5,0,0] = 3.*2.**-149
                fg[4,0,0,0] = 2.**-149
                fg[5,0,0,0] = -2.**-149
                g[6,0,0] = 2.**28
                m[6,0,0,0] = float("inf") # genuine nonfinite source
                g[7,0,0] = 1.
                valid[8,0,2] = False
                g[8,0,2] = 2.**28     # active invalid source: preserve old path
                g[9,0,0] = 2.**127
                fg[9,0,0,0] = -2.
                old = joint_cross_pool_fusion_feature_vjp(
                    p,q,m,g*scale,fg,coeff,valid)
                actual = joint_cross_pool_fusion_feature_vjp(
                    p,q,m,g,fg,coeff,valid,gate_scale=scale)
                self.assertFalse(torch.isfinite(old[0,0,0,0]))
                self.assertEqual(float(old[1,0,0,0]), 0.)
                self.assertEqual(float(old[2,0,0,0]), 0.)
                for row in (0,1,2,3,4,5,9):
                    pp = [f(v) for v in p[row,0]]
                    qq = [f(v) for v in q[row,0]]
                    gg = [f(v) for v in g[row,0]]
                    s = f(scale[row,0,0])
                    D = [sum((gg[t]*f(m[row,0,k,t]) for t in range(3)),
                             Fraction(0)) for k in range(2)]
                    W = sum((a*b for a,b in zip(pp,D)),Fraction(0))
                    for k in range(2):
                        for t in range(3):
                            exact = (s*pp[k]*(sum(pp)*D[k]-W)/3
                                     + s*qq[k]*gg[t]
                                     + f(coeff[row,0,0,t])*f(fg[row,0,k,t]))
                            expected = _rational_reference_bits(exact)
                            got = int(actual[row,0,k,t].contiguous().view(torch.int32))
                            # Zero is sign-insensitive only for exact zero;
                            # underflow of a nonzero signed value uses IEEE sign.
                            if exact == 0:
                                self.assertEqual(float(actual[row,0,k,t]),0.)
                            else:
                                self.assertEqual(got,expected,(row,k,t))
                torch.testing.assert_close(actual[6:9],old[6:9],rtol=0.,atol=0.,
                                           equal_nan=True)

                # Nonbinary masked mean and more than 1024 selected lanes.
                pp = torch.full((1,1,2),.5,device=device)
                qq = pp.clone()
                mm = torch.zeros(1,1,2,515,device=device)
                gg = torch.zeros(1,1,515,device=device)
                mm[0,0,0,0] = 2.**-1
                gg[0,0,0] = 2.**28
                vv = torch.ones_like(gg,dtype=torch.bool)
                vv[..., -2:] = False
                ff = torch.zeros_like(mm)
                cc = torch.ones(1,1,1,515,device=device)
                ss = torch.full((1,1,1),2.**100,device=device)
                result = joint_cross_pool_fusion_feature_vjp(
                    pp,qq,mm,gg,ff,cc,vv,gate_scale=ss)
                for k in range(2):
                    mean = Fraction((1 if k == 0 else -1)*2**125,513)
                    for token in (0,1,511,512):
                        exact = mean + (Fraction(2**127) if token==0 else 0)
                        self.assertEqual(
                            int(result[0,0,k,token].contiguous().view(torch.int32)),
                            _rational_reference_bits(exact))
                self.assertTrue((result[..., -2:] == 0.).all())

                # Normal live graph, including derivative with respect to
                # the learned scale, agrees with the unmerged formula.
                logits = torch.tensor([[[.2,-.1]]],device=device,requires_grad=True)
                pp = logits.softmax(-1)
                qq = torch.tensor([[[.3,.7]]],device=device,requires_grad=True)
                mm = torch.tensor([[[[.2,-.3],[.4,.5]]]],device=device,
                                  requires_grad=True)
                gg = torch.tensor([[[.1,-.4]]],device=device,requires_grad=True)
                ss = torch.tensor([[[-.75]]],device=device,requires_grad=True)
                ff = torch.tensor([[[[.2,.1],[-.1,.3]]]],device=device,
                                  requires_grad=True)
                cc = torch.tensor([[[[.6,.3]]]],device=device,requires_grad=True)
                vv = torch.ones_like(gg,dtype=torch.bool)
                actual = joint_cross_pool_fusion_feature_vjp(
                    pp,qq,mm,gg,ff,cc,vv,gate_scale=ss)
                ds = gg*ss
                D = (mm*ds.unsqueeze(-2)).sum(-1)
                ref = (pp*(pp.sum(-1,keepdim=True)*D
                           -(pp*D).sum(-1,keepdim=True))).unsqueeze(-1)/2
                ref = ref + qq.unsqueeze(-1)*ds.unsqueeze(-2)+cc*ff
                inputs = (logits,qq,mm,gg,ss,ff,cc)
                da = torch.autograd.grad(actual.sum(),inputs,retain_graph=True)
                dr = torch.autograd.grad(ref.sum(),inputs)
                torch.testing.assert_close(actual,ref,rtol=1e-6,atol=1e-7)
                for a,b in zip(da,dr):
                    torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)

    def test_gate_parameter_vjp_unrounded_token_contractions(self):
        """EC-249: group parameter reductions of unrounded token derivatives."""
        from fractions import Fraction
        from rgformer.components import (_complementary_gate_logit_vjp,
                                           _gate_affine_broadcast_vjp)
        from rgformer.geometry_ema import _geometry_ema_gate_parameter_vjp
        from tests.geometry_convolution import _rational_reference_bits

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Allocate group-major storage and transpose to the real layout.
            # Multiple batch rows exercise the shared batch/token reduction.
            a = torch.zeros((9,2,3,2), device=device).transpose(0,1)
            z = torch.zeros_like(a)
            g = torch.zeros_like(a)
            x = torch.zeros((9,2,3),device=device).transpose(0,1)
            score = torch.ones_like(x)
            valid = torch.ones_like(x,dtype=torch.bool)
            z[0,0,0] = torch.tensor([2.**80,1.],device=device)
            z[1,0,0,0] = -2.**80
            g[:,0,0] = 1.
            # Mixed normal/tail slope units and a lost token derivative.
            x[0,1,0],x[1,1,0] = 160.,-161.
            z[:,1,0,0] = 2.**110
            g[:,1,0,0] = 2.**-100
            score[0,1,0],score[1,1,0] = 2.**110,-2.**110
            # Individually overflowing dlogit, but finite sum.
            z[0,2,0,0],z[1,2,0,0] = 2.**80,-2.**80
            g[:,2,0,0] = 2.**80
            z[0,2,1,0],g[0,2,1,0] = 1.,4.
            # True final overflow is not finite-clamped.
            z[0,3,0,0],g[0,3,0,0] = 2.**80,2.**80
            # Ordinary strong direction.
            z[0,4,0,0],g[0,4,0,0] = 2.,3.
            # Real nonfinite source; keep old arithmetic.
            z[0,5,0,0],g[0,5,0,0] = float("inf"),1.
            # Active invalid token prevents the group repair.
            z[:,6,0,0] = torch.tensor([2.**80,-2.**80],device=device)
            g[:,6,0,0] = 2.**80
            valid[1,6,0] = False
            # A nonfinite score blocks scale, not bias.
            z[0,7,0] = torch.tensor([2.**80,1.],device=device)
            z[1,7,0,0] = -2.**80
            g[:,7,0] = 1.
            score[0,7,0] = float("nan")
            # Negative half-min-subnormal local VJPs, joint final nonzero.
            z[:,8,:,0] = 2.**-68
            g[:,8,:,0] = -2.**-80
            dl = _complementary_gate_logit_vjp(x,a,z,g,valid)
            shape = (1,9,1)
            old_s = _gate_affine_broadcast_vjp(
                (dl*score).sum_to_size(shape),dl,score,shape,valid)
            old_b = _gate_affine_broadcast_vjp(
                dl.sum_to_size(shape),dl,None,shape,valid)
            ds,db = _geometry_ema_gate_parameter_vjp(
                dl,x,a,z,g,score,valid,shape,shape,need_scale=True,need_bias=True)
            self.assertEqual(old_b[0,0,0].item(),0.)
            self.assertTrue(torch.isnan(old_b[0,2,0]))
            self.assertEqual(old_s[0,1,0].item(),0.)
            self.assertEqual(old_b[0,8,0].item(),0.)
            # Independent rational products of the actual stored operands
            # and the specified stored slope factors, not repaired dl.
            half = torch.exp(-x.abs()*.5)
            normal = half/(1.+half*half)
            tail = torch.exp(-x.abs()*.25)
            xf,af,zf,gf,sf,nf,tf = [v.cpu().tolist() for v in
                                    (x,a,z,g,score,normal,tail)]
            F = Fraction.from_float
            sbits = ds.contiguous().view(torch.int32).flatten()
            bbits = db.contiguous().view(torch.int32).flatten()
            for group in (0,1,2,3,4,7,8):
                bias_ref = Fraction()
                scale_ref = Fraction()
                for b in range(2):
                    for t in range(3):
                        d = sum((F(gg)*(F(zz)-F(aa)) for gg,zz,aa in
                                 zip(gf[b][group][t],zf[b][group][t],
                                     af[b][group][t])),Fraction())
                        slope = (F(tf[b][group][t])**4 if abs(xf[b][group][t])>160.
                                 else F(nf[b][group][t])**2)
                        bias_ref += d*slope
                        if group!=7:
                            scale_ref += d*slope*F(sf[b][group][t])
                self.assertEqual(bbits[group].item(),_rational_reference_bits(bias_ref))
                if group!=7:
                    self.assertEqual(sbits[group].item(),_rational_reference_bits(scale_ref))
                else:
                    self.assertTrue(torch.isnan(ds[0,group,0]))
            for group in (5,6):
                torch.testing.assert_close(ds[:,group],old_s[:,group],rtol=0,atol=0,
                                           equal_nan=True)
                torch.testing.assert_close(db[:,group],old_b[:,group],rtol=0,atol=0,
                                           equal_nan=True)

            for ns,nb in ((True,False),(False,True)):
                only_s,only_b = _geometry_ema_gate_parameter_vjp(
                    dl,x,a,z,g,score,valid,shape,shape,need_scale=ns,need_bias=nb)
                if ns:
                    torch.testing.assert_close(only_s,ds,rtol=0,atol=0,equal_nan=True)
                    self.assertIsNone(only_b)
                else:
                    self.assertIsNone(only_s)
                    torch.testing.assert_close(only_b,db,rtol=0,atol=0,equal_nan=True)

            # Cross the row block boundary in the negative signed bank.
            xx = torch.zeros((1,1,1025),device=device)
            aa = torch.zeros((*xx.shape,1),device=device)
            zz = torch.full_like(aa,2.**-68)
            gg = torch.full_like(aa,-2.**-80)
            sc = torch.full_like(xx,2.**100)
            vv = torch.ones_like(xx,dtype=torch.bool)
            dd = _complementary_gate_logit_vjp(xx,aa,zz,gg,vv)
            ss,bb = _geometry_ema_gate_parameter_vjp(
                dd,xx,aa,zz,gg,sc,vv,(1,1,1),(1,1,1),
                need_scale=True,need_bias=True)
            base = -Fraction(1025,2**150)
            self.assertEqual(bb.view(torch.int32).item(),_rational_reference_bits(base))
            self.assertEqual(ss.view(torch.int32).item(),_rational_reference_bits(base*2**100))


    def test_unrounded_gate_feature_vjp_stored_factors(self):
        """EC-250: the complete gate/mean/message VJP has one final rounding."""
        from fractions import Fraction
        from rgformer.components import (_complementary_gate_logit_vjp,
                                           learned_gate_sigmoid)
        from rgformer._softmax_contraction import (
            joint_cross_pool_fusion_feature_vjp,
            repair_geometry_ema_gate_feature_vjp)
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float

        def reference(p, q, a, z, g, x, scale, mask, coefficient, messages,
                      actual, groups):
            half = torch.exp(-x.abs()*.5)
            normal = half/(1.+half*half)
            tail = torch.exp(-x.abs()*.25)
            # Read stored factors independently of all integer routines.
            pp, qq, aa, zz, gg, xx, ss, vv, cf, mm, nf, tf = [
                v.detach().cpu().tolist() for v in
                (p,q,a,z,g,x,scale,mask,coefficient,messages,normal,tail)]
            for b, group in groups:
                h = []
                for t, valid in enumerate(vv[b][group]):
                    diff = sum((F(u)*(F(v)-F(w)) for u,v,w in
                                zip(gg[b][group][t],zz[b][group][t],
                                    aa[b][group][t])),Fraction())
                    factor = (F(tf[b][group][t])**4
                              if abs(xx[b][group][t])>160.
                              else F(nf[b][group][t])**2)
                    h.append(diff*factor if valid else Fraction())
                prob = [F(v) for v in pp[b][group]]
                other = [F(v) for v in qq[b][group]]
                mass = sum(prob)
                dots = [sum((F(m)*v for m,v in zip(bank,h)),Fraction())
                        for bank in mm[b][group]]
                moment = sum((u*v for u,v in zip(prob,dots)),Fraction())
                sc = F(ss[b][group][0])
                count = sum(vv[b][group])
                for k in range(len(prob)):
                    mean = sc*prob[k]*(mass*dots[k]-moment)/count
                    for t, valid in enumerate(vv[b][group]):
                        if not valid:
                            self.assertEqual(actual[b,group,k,t].item(),0.)
                            continue
                        exact = (mean + sc*other[k]*h[t]
                                 + F(cf[b][group][0][t])*F(gg[b][group][t][k]))
                        bits = actual[b,group,k,t].contiguous().view(torch.int32).item()
                        if exact == 0:
                            self.assertEqual(bits & 0x7fffffff,0,(b,group,k,t))
                        else:
                            self.assertEqual(bits,_rational_reference_bits(exact),
                                             (b,group,k,t))

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Group-major underlying storage tests non-contiguous B/G views.
            a = torch.zeros((9,2,5,3),device=device).transpose(0,1)
            z = torch.zeros_like(a)
            g = torch.zeros_like(a)
            x = torch.zeros((9,2,5),device=device).transpose(0,1)
            scale = torch.ones((2,9,1),device=device)
            mask = torch.ones_like(x,dtype=torch.bool)
            mask[..., -2:] = False
            # Finite local underflow, then amplification via scale and
            # cross-token mean. Include the ordinary opposite-bank mass.
            z[0,0,0,0],g[0,0,0,0] = 2.**-80,2.**-69
            z[0,0,1,1],z[0,0,2,2] = 2.**20,-2.**30
            scale[0,0] = 2.**120
            # Opposite local infinities, exact normal low residual.
            z[0,1,:2,0],z[0,1,:2,1] = 2.**100,1.
            g[0,1,:2,0] = torch.tensor([2.**40,-2.**40],device=device)
            g[0,1,0,1] = 4.
            scale[0,1] = -2.**-100
            # Both sigmoid-slope representations in a single row.
            x[0,2,:2] = torch.tensor([160.,-161.],device=device)
            z[0,2,:2,0],g[0,2,:2,0] = 2.**110,2.**-100
            z[0,2,1,1] = -2.**109
            scale[0,2] = 2.**100
            # True final overflow must remain Inf.
            z[0,3,0,0],g[0,3,0,0],scale[0,3] = 2.**100,2.**40,2.**100
            # Genuine nonfinite source and an active invalid token block.
            z[0,4,0,0],g[0,4,0,0] = float("inf"),1.
            z[0,5,0,0],g[0,5,0,0] = 2.**100,2.**40
            z[0,5,4,0],g[0,5,4,0] = 1.,1.
            # Ordinary row remains identical to EC-248.
            z[0,6,0,0],g[0,6,0,0] = 2.,3.
            # Zero affine scale must not turn a finite direct VJP into NaN.
            z[0,7,0,0],g[0,7,0,0],scale[0,7] = 2.**100,2.**40,0.
            # Independent second sample, negative underflow.
            z[1,8,0,0],g[1,8,0,0] = 2.**-80,-2.**-69
            scale[1,8] = 2.**120
            # A stored probability sum differing from one is intentional.
            quarter = torch.nextafter(torch.tensor(.25,device=device),
                                      torch.tensor(0.,device=device))
            pp = torch.tensor([.5,.25,.25],device=device)
            pp[-1] = quarter
            p = pp.expand(2,9,3)
            q = torch.tensor([.25,.5,.25],device=device).expand_as(p)
            dl = _complementary_gate_logit_vjp(x,a,z,g,mask)
            c = (1.-learned_gate_sigmoid(x)).unsqueeze(-2)
            messages = z.transpose(-2,-1)
            ordinary = joint_cross_pool_fusion_feature_vjp(
                p,q,messages,dl,g.transpose(-2,-1),c,mask,gate_scale=scale)
            repaired = repair_geometry_ema_gate_feature_vjp(
                ordinary,p,q,messages,dl,x,a,z,g,c,mask,scale)
            self.assertEqual(dl[0,0,0].item(),0.)
            self.assertTrue(torch.isinf(dl[0,1,:2]).all())
            self.assertFalse(torch.equal(ordinary[0,0],repaired[0,0]))
            reference(p,q,a,z,g,x,scale,mask,c,messages,repaired,
                      [(0,k) for k in (0,1,2,3,7)]+[(1,8)])
            for group in (4,5,6):
                torch.testing.assert_close(repaired[:,group],ordinary[:,group],
                                           rtol=0.,atol=0.,equal_nan=True)

            # 129 valid tokens cross the 128-token block; 9 keys cross
            # the first block's 1024 key/token product work limit.
            a = torch.zeros((1,1,131,9),device=device)
            z = torch.zeros_like(a)
            g = torch.zeros_like(a)
            x = torch.zeros((1,1,131),device=device)
            scale = torch.full((1,1,1),2.**120,device=device)
            mask = torch.ones_like(x,dtype=torch.bool)
            mask[..., -2:] = False
            z[0,0,0,0],g[0,0,0,0] = 2.**-80,2.**-69
            z[0,0,128,8],g[0,0,128,8] = -2.**-80,2.**-69
            p = torch.full((1,1,9),1./9.,device=device)
            q = p.clone()
            dl = _complementary_gate_logit_vjp(x,a,z,g,mask)
            c = (1.-learned_gate_sigmoid(x)).unsqueeze(-2)
            messages = z.transpose(-2,-1)
            ordinary = joint_cross_pool_fusion_feature_vjp(
                p,q,messages,dl,g.transpose(-2,-1),c,mask,gate_scale=scale)
            repaired = repair_geometry_ema_gate_feature_vjp(
                ordinary,p,q,messages,dl,x,a,z,g,c,mask,scale)
            reference(p,q,a,z,g,x,scale,mask,c,messages,repaired,[(0,0)])


    def test_gate_feature_vjp_structurally_absent_mean(self):
        """EC-255: exact stored support, not magnitude, removes mean work."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Non-contiguous group-major input. Includes a 129-token row
            # and enough unsupported keys to cross the 1024-item tiling.
            groups, length, width = 7, 131, 12
            rng = torch.Generator().manual_seed(255)
            a, z, g = [torch.randn(groups, 1, length, width, generator=rng)
                       .to(device).transpose(0, 1) for _ in range(3)]
            logits = torch.zeros((1, groups, length), device=device)
            logits[..., :4] = torch.tensor([0.,160.,-161.,161.],device=device)
            c = (1.-torch.sigmoid(logits)).unsqueeze(-2)
            p = torch.zeros((1, groups, width), device=device)
            q = torch.zeros_like(p)
            p[0,0,5], p[0,1,2], p[0,2,4] = 1., .5, tiny
            p[0,3,:2] = torch.tensor([.5,.5],device=device)
            p[0,4,0] = -0.
            # A second *subnormal* supported probability is competition,
            # even when the stored mass still rounds to one.
            p[0,5,:2] = torch.tensor([1.,tiny],device=device)
            p[0,6,:2] = torch.tensor([.5,.5],device=device)
            q[0,:,1],q[0,:,9] = 1.,tiny
            q[0,4] = 0.
            scale = torch.tensor([[2.**-120,-2.**120,2.**120,-0.,1.,2.**100,0.]],
                                 device=device)
            valid = torch.zeros_like(logits,dtype=torch.bool)
            valid[0,0] = True
            valid[0,0,[1,129]] = False
            valid[0,1:,:5] = True
            # Local products may overflow but direct reconstruction is
            # finite or truly overflows only after the complete sum.
            z[0,1,0,0],g[0,1,0,0] = 2.**100,2.**40
            z[0,3,0,0],g[0,3,0,0] = 2.**100,2.**40
            # Fusion-only underflow, including a negative rounded zero.
            c[0,3,0,1] = tiny
            g[0,3,1,:2] = torch.tensor([.5,-.5],device=device)
            g[0,3,1,2:4] = torch.tensor([1.5,-1.5],device=device)
            out = torch.full_like(z.transpose(-2,-1), 17.)
            half = torch.exp(-logits.abs()*.5)
            normal = half/(1.+half*half)
            tail = torch.exp(-logits.abs()*.25)
            # Independent exact arithmetic reads the actual stored slope
            # factors, including the tail regime and device range limits.
            aa,zz,gg,pp,qq,ss,cc,nn,tt,xx,vv = [v.cpu().tolist()[0] for v in
                (a,z,g,p,q,scale,c,normal,tail,logits,valid)]
            for j in range(groups):
                row = torch.tensor([0,j],device=device)
                with patch.object(sc, "_divide_fp32_radix_magnitude",
                                  wraps=sc._divide_fp32_radix_magnitude) as divide:
                    sc._gate_feature_row_values(out,p,q,z.transpose(-2,-1),
                                                 logits,a,z,g,c,valid,scale,row)
                self.assertEqual(divide.called, j == 5)
                prob = [F(v) for v in pp[j]]
                other = [F(v) for v in qq[j]]
                mass = sum(prob)
                h = [sum((F(u)*(F(v)-F(w)) for u,v,w in
                          zip(gg[j][t],zz[j][t],aa[j][t])),Fraction()) *
                     (F(tt[j][t])**4 if abs(xx[j][t])>160 else F(nn[j][t])**2)
                     if flag else Fraction() for t,flag in enumerate(vv[j])]
                dots = [sum((F(zz[j][t][k])*v for t,v in enumerate(h)),Fraction())
                        for k in range(width)]
                moment = sum(u*v for u,v in zip(prob,dots))
                for k in range(width):
                    mean = F(ss[j])*prob[k]*(mass*dots[k]-moment)/sum(vv[j])
                    for t,flag in enumerate(vv[j]):
                        if not flag:
                            self.assertEqual(out[0,j,k,t].item(),17.)
                            continue
                        value = (mean + F(ss[j])*other[k]*h[t]
                                 + F(cc[j][0][t])*F(gg[j][t][k]))
                        bits = out[0,j,k,t].view(torch.int32).item()
                        self.assertEqual(bits,_rational_reference_bits(value),
                                         (device,j,k,t))


    def test_gate_feature_vjp_mean_quotient_reuse(self):
        """EC-257: divide the token-constant mean once, retaining sticky."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from rgformer._fp32_words import (
            _divide_fp32_radix_magnitude, _round_fp32_radix_floor)
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        tiny = 2.**-149
        radix = 1 << 30

        def bank(values, device):
            # Signed low limbs are valid input; no host float arithmetic
            # is used to construct the exact integer test values.
            return torch.tensor([
                [(-1 if v < 0 else 1) * ((abs(v) >> (30*i)) & (radix-1))
                 for i in range(78)] for v in values],
                dtype=torch.int64, device=device)

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Independent count-significand and signed-floor reference.
            # Build exact quotients near an FP32 tie and add an integer
            # term crossing zero. Exercise both signs, exact and sticky
            # ties, borrow across many zero limbs, and signed underflow.
            for count in (1, 3, 4, 129, 16777219, 2**40, 2**63):
                divisor = torch.tensor(float(count), dtype=torch.float32,
                                       device=device)
                bits = divisor.view(torch.int32).item()
                sig = (bits & ((1 << 23)-1)) | (1 << 23)
                unit = -1490 + 150 - ((bits >> 23) & 255)
                half_tiny = 1 << (-150-unit)
                half_ulp = (1 << (-unit)) + (1 << (-24-unit))
                overflow_tie = ((1 << 128)-(1 << 103)) << -unit
                targets = [0, -1, half_tiny, -half_tiny, half_ulp,
                           -half_ulp, overflow_tie, -overflow_tie]
                numerators, integer_terms, reference = [], [], []
                for target in targets:
                    for sign in (-1, 1):
                        for rem in (-1, 0, 1):
                            base = sign * (1 << (-unit))
                            value = base * sig + rem
                            integer_term = target-base
                            numerators.append(value)
                            integer_terms.append(integer_term)
                            reference.append(
                                Fraction(value, sig) * Fraction(2)**unit
                                + integer_term * Fraction(2)**unit)
                magnitude = bank([abs(v) for v in numerators], device)
                q, remainder, exponent = _divide_fp32_radix_magnitude(
                    magnitude, divisor.expand(len(numerators)))
                self.assertTrue((exponent == ((bits >> 23) & 255)).all())
                expected_remainder = torch.tensor(
                    [abs(v) % sig for v in numerators], device=device)
                torch.testing.assert_close(remainder, expected_remainder,
                                           rtol=0, atol=0)
                neg = torch.tensor([v < 0 for v in numerators], device=device)
                frac = remainder != 0
                floor = torch.where(neg[:,None], -q, q)
                floor[:,0].sub_((neg & frac).to(torch.int64))
                value = _round_fp32_radix_floor(
                    floor+bank(integer_terms, device), unit, frac)
                self.assertEqual(value.view(torch.int32).cpu().tolist(),
                    [_rational_reference_bits(v) for v in reference], count)

            # The full production reconstruction: mean magnitude tiny/12
            # with a genuine stored nonzero remainder; fusion places
            # the final result on either side of a half-subnormal tie.
            # A third, zero-p key supplies the exact gate contraction.
            for count in (3, 4, 5):
                width = 4
                length = count + 2
                z = torch.zeros((1,1,length,width), device=device)
                a, g = torch.zeros_like(z), torch.zeros_like(z)
                z[0,0,0,0] = tiny
                a.copy_(z)
                a[0,0,0,2] = -4.
                g[0,0,0,2] = 1.
                g[0,0,2,0],g[0,0,2,1] = tiny,-tiny
                g[0,0,3,0],g[0,0,3,1] = -tiny,tiny
                p = torch.tensor([[[.5,.5,0.,-0.]]], device=device)
                q = torch.tensor([[[.25,0.,.75,0.]]], device=device)
                logits = torch.zeros((1,1,length), device=device)
                c = torch.full((1,1,1,length), .5, device=device)
                valid = torch.ones_like(logits, dtype=torch.bool)
                valid[...,1] = False
                valid[...,-1] = False
                for s in (1.,-1.):
                    scale = torch.tensor([[s]], device=device)
                    out = torch.full_like(z.transpose(-2,-1),17.)
                    with patch.object(sc, "_divide_fp32_radix_magnitude",
                            wraps=sc._divide_fp32_radix_magnitude) as divide:
                        sc._gate_feature_row_values(
                            out,p,q,z.transpose(-2,-1),logits,a,z,g,c,
                            valid,scale,torch.tensor([0,0],device=device))
                    self.assertEqual(divide.call_count,1)
                    self.assertEqual(divide.call_args.args[0].shape,(2,78))
                    h = [Fraction(1)]+[Fraction()]*(length-1)
                    dots = [F(tiny),Fraction(),Fraction(),Fraction()]
                    probs = [Fraction(1,2),Fraction(1,2),Fraction(),Fraction()]
                    other = [Fraction(1,4),Fraction(),Fraction(3,4),Fraction()]
                    moment = sum(p*d for p,d in zip(probs,dots))
                    for k in range(width):
                        mean = F(s)*probs[k]*(dots[k]-moment)/count
                        for t in range(length):
                            if not valid[0,0,t].item():
                                self.assertEqual(out[0,0,k,t].item(),17.)
                                continue
                            expected = (mean + F(s)*other[k]*h[t]
                                        + F(g[0,0,t,k].item())/2)
                            self.assertEqual(
                                out[0,0,k,t].view(torch.int32).item(),
                                _rational_reference_bits(expected),
                                (device,count,s,k,t))


    def test_gate_feature_vjp_exact_zero_mean_key_partition(self):
        """EC-265: mixed rows keep nonzero quotient banks and exact zero keys."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Include a wide row whose two nonzero means lie in distinct
            # 1024-key blocks, as well as long, noncontiguous token banks.
            for width, length in ((13, 131), (1031, 3)):
                with self.subTest(device=device,width=width):
                    groups = 3 if width == 13 else 1
                    z = torch.zeros((groups,1,length,width),device=device).transpose(0,1)
                    a, g = torch.zeros_like(z), torch.zeros_like(z)
                    p = torch.zeros((1,groups,width),device=device)
                    q = torch.zeros_like(p)
                    valid = torch.ones((1,groups,length),dtype=torch.bool,device=device)
                    valid[...,1] = False
                    if length > 3:
                        valid[...,129] = False
                    logits = torch.zeros_like(valid,dtype=torch.float32)
                    c = torch.full((1,groups,1,length),.5,device=device)
                    s = torch.ones((1,groups),device=device)
                    for j in range(groups):
                        if width == 13:
                            p[0,j,:4] = torch.tensor([.25,.25,.25,tiny],device=device)
                            p[0,j,4] = -0.
                            left, right, anchor = 1, 2, 0
                            q[0,j,[anchor,2,3,4]] = torch.tensor(
                                [.5,.125,tiny,.25],device=device)
                        else:
                            p[0,j] = 2.**-11
                            left, right, anchor = 0, width-1, width//2
                            q[0,j,[anchor,left,right]] = torch.tensor(
                                [.5,.25,tiny],device=device)
                        z[0,j,0,left] = tiny if j==1 else 1.
                        z[0,j,0,right] = -z[0,j,0,left]
                        if j==1:
                            # The extra subnormal product shifts the
                            # exact moment, so even the apparently zero
                            # means are genuinely nonzero below FP32.
                            z[0,j,0,3] = tiny
                            s[0,j] = -tiny
                        elif j==2:
                            s[0,j] = -2.**100
                        a[0,j] = z[0,j]
                        source = 12 if width == 13 else 500
                        a[0,j,0,source] = -4.
                        g[0,j,0,source] = 1.
                        # For j=0 (and the wide row) the zero-mean key
                        # cancels two nonzero direct/fusion terms exactly.
                        g[0,j,0,anchor] = -1.
                        # A nonzero exact h below minsub, plus a valid
                        # negative fusion product which rounds to -0.
                        a[0,j,-1,source] = -tiny
                        g[0,j,-1,source] = 1.
                        c[0,j,0,-1] = tiny
                        g[0,j,-1,3] = -tiny
                        # Padding is not consumed or overwritten.
                        z[0,j,1,anchor] = 2.**100
                    out = torch.full_like(z.transpose(-2,-1),17.)
                    aa,zz,gg,pp,qq,ss,cc,vv = [
                        v.cpu().tolist()[0] for v in (a,z,g,p,q,s,c,valid)]
                    for j in range(groups):
                        with patch.object(sc,"_divide_fp32_radix_magnitude",
                                          wraps=sc._divide_fp32_radix_magnitude) as divide:
                            sc._gate_feature_row_values(
                                out,p,q,z.transpose(-2,-1),logits,a,z,g,c,valid,s,
                                torch.tensor([0,j],device=device))
                        prob,other = list(map(F,pp[j])),list(map(F,qq[j]))
                        h = [sum((F(u)*(F(v)-F(w)) for u,v,w in
                                  zip(gg[j][t],zz[j][t],aa[j][t])),Fraction())/4
                             if flag else Fraction() for t,flag in enumerate(vv[j])]
                        dots = [sum((F(zz[j][t][k])*d for t,d in enumerate(h)),Fraction())
                                for k in range(width)]
                        mass = sum(prob)
                        moment = sum(pr*d for pr,d in zip(prob,dots))
                        means = [F(ss[j])*pr*(mass*d-moment)/sum(vv[j])
                                 for pr,d in zip(prob,dots)]
                        expected_lanes = sum(bool(m) for m in means)
                        self.assertEqual(expected_lanes,4 if j==1 else 2)
                        self.assertEqual(sum(call.args[0].shape[0]
                                             for call in divide.call_args_list),
                                         expected_lanes)
                        if width > 1024:
                            self.assertEqual([call.args[0].shape[0]
                                              for call in divide.call_args_list],[1,1])
                        bits = out[0,j].contiguous().view(torch.int32).cpu().tolist()
                        for k in range(width):
                            for t,flag in enumerate(vv[j]):
                                expected = (means[k]+F(ss[j])*other[k]*h[t]
                                            +F(cc[j][0][t])*F(gg[j][t][k])
                                            if flag else Fraction(17))
                                self.assertEqual(bits[k][t],_rational_reference_bits(expected),
                                                 (device,j,k,t))
                        if j==0:
                            self.assertEqual(bits[anchor][0],0)
                            self.assertEqual(bits[3][-1],-(1<<31))

    def test_gate_feature_vjp_zero_mean_keys_real_geometry_ema(self):
        """EC-265: actual dual groups only divide genuinely competing keys."""
        import rgformer._softmax_contraction as sc
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for shared in (False,True):
                with self.subTest(device=device,shared=shared):
                    module = self._zero_depth_ema(
                        8,2,shared,1.,torch.zeros(4)).to(device).eval()
                    mask = torch.ones((2,258),dtype=torch.bool,device=device)
                    mask[0,[1,129]] = False
                    mask[1] = False
                    x = torch.zeros((2,258,8),device=device)
                    x[~mask] = float("nan")
                    x[0,0] = torch.tensor([0.,1.,-1.,0.]*2,device=device)
                    x[0,2] = -x[0,0]
                    x.requires_grad_()
                    g = torch.zeros_like(x)
                    g[0,0,1] = g[0,0,5] = 4.
                    params = tuple(layer.last.bias for layer in module.pointwise)
                    args = params+(x,module.gate_scale,module.gate_bias)
                    original = sc._gate_feature_row_values
                    counts = []
                    def recover(*args,**kwargs):
                        with patch.object(sc,"_divide_fp32_radix_magnitude",
                                          wraps=sc._divide_fp32_radix_magnitude) as divide:
                            original(*args,**kwargs)
                        counts.append(sum(call.args[0].shape[0]
                                          for call in divide.call_args_list))
                    with patch.object(sc,"_gate_feature_row_values",side_effect=recover):
                        y = module(x,mask,None,message_chunk=1)
                        grads = torch.autograd.grad(y,args,g)
                    # p=q=1/4, h_0=1 and all other h=0. D=(0,1,-1,0).
                    # Only two mean banks survive each actual group.
                    self.assertEqual(counts,[2,2])
                    expected_y = torch.zeros_like(y)
                    expected_y[mask] = x.detach()[mask]/2
                    self.assertTrue(torch.equal(y,expected_y))
                    expected_x = torch.zeros_like(x)
                    expected_x[0,0] = torch.tensor([.25,2.25,.25,.25]*2,device=device)
                    self.assertTrue(torch.equal(grads[-3],expected_x))
                    expected_bias = torch.tensor([.25,2.5,0.,.25],device=device)
                    for grad in grads[:-3]:
                        self.assertTrue(torch.equal(grad,expected_bias*(2 if shared else 1)))
                    self.assertTrue(torch.equal(grads[-2],torch.zeros_like(grads[-2])))
                    self.assertTrue(torch.equal(grads[-1],torch.ones_like(grads[-1])))



    def test_gate_feature_vjp_quiet_token_mean_broadcast(self):
        """EC-267: quiet valid tokens keep the exact private mean, not padding."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for width,length,groups in ((7,135,4),(1031,9,1)):
                with self.subTest(device=device,width=width):
                    # Real noncontiguous token/channel layout, including
                    # both sides of the 1024-key and 128-token boundaries.
                    z = torch.zeros((1,groups,width,length),device=device).transpose(-2,-1)
                    a,g = torch.zeros_like(z),torch.zeros_like(z)
                    p = torch.full((1,groups,width),2.**-11,device=device)
                    q = torch.zeros_like(p)
                    p[...,-1] = -0.
                    q[...,::2] = .125
                    q[...,1] = tiny
                    q[...,3] = -0.
                    q[...,-1] = .25
                    scale = torch.ones((1,groups),device=device)
                    valid = torch.ones((1,groups,length),dtype=torch.bool,device=device)
                    valid[...,1] = False
                    if length > 129:
                        valid[...,129] = False
                    logits = torch.zeros_like(valid,dtype=torch.float32)
                    c = torch.full((1,groups,1,length),.5,device=device)
                    anchor = width-1
                    for j in range(groups):
                        z[0,j,0,:anchor:2] = 1.
                        z[0,j,0,1:anchor:2] = -1.
                        a[0,j] = z[0,j]
                        # A true private competition on one gate token.
                        a[0,j,0,anchor] = -4.
                        g[0,j,0,anchor] = 1.
                        # Quiet token with signed zero and different messages.
                        # This remains valid and receives the shared mean.
                        z[0,j,2,0] = 2.**100
                        g[0,j,2,0] = -0.
                        # A nonzero stored subnormal upstream with h=0
                        # still has a fusion derivative. Never classify
                        # it as quiet using floating-point comparison.
                        g[0,j,3,anchor] = tiny
                        c[0,j,0,3] = 1.
                        # Exact gate cancellation is NOT zero upstream.
                        a[0,j,4,:2] = -4.
                        g[0,j,4,:2] = torch.tensor([1.,-1.],device=device)
                        # Tiny nonzero h and negative rounded-zero fusion.
                        a[0,j,5,anchor] = -tiny
                        g[0,j,5,anchor] = -tiny
                        c[0,j,0,5] = .25
                        # The last token lies in a later block for length=135.
                        z[0,j,-1,0] = a[0,j,-1,0] = .5
                        a[0,j,-1,anchor] = 4.
                        g[0,j,-1,anchor] = 1.
                        # Padding must not be written or included in count.
                        z[0,j,1,0] = 99.
                        g[0,j,1,0] = 99.
                        if j==1:
                            # Exact nonzero negative/positive means below
                            # half a minsub: preserve their RN-even zero sign.
                            scale[0,j] = tiny
                        elif j==2:
                            # A single supported p: all private means zero.
                            p[0,j] = 0.
                            p[0,j,0] = .5
                        elif j==3:
                            # All valid upstream vectors exactly zero.
                            g[0,j] = -0.
                            g[0,j,1,0] = 99.
                    out = torch.full_like(z.transpose(-2,-1),17.)
                    aa,zz,gg,pp,qq,ss,cc,vv = [
                        v.cpu().tolist()[0] for v in (a,z,g,p,q,scale,c,valid)]
                    for j in range(groups):
                        prob,other = list(map(F,pp[j])),list(map(F,qq[j]))
                        h = [sum((F(u)*(F(v)-F(w)) for u,v,w in
                                  zip(gg[j][t],zz[j][t],aa[j][t])),Fraction())/4
                             if flag else Fraction() for t,flag in enumerate(vv[j])]
                        dots = [sum((F(zz[j][t][k])*d for t,d in enumerate(h)),Fraction())
                                for k in range(width)]
                        mass,moment = sum(prob),sum(pr*d for pr,d in zip(prob,dots))
                        means = [F(ss[j])*pr*(mass*d-moment)/sum(vv[j])
                                 for pr,d in zip(prob,dots)]
                        local_count = sum(flag and any(v!=0. for v in gg[j][t])
                                          for t,flag in enumerate(vv[j]))
                        quiet_count = sum(vv[j])-local_count
                        with patch.object(sc,"_round_fp32_radix_floor",
                                          wraps=sc._round_fp32_radix_floor) as floor, patch.object(
                                          sc,"_accumulate_fp32_products",
                                          wraps=sc._accumulate_fp32_products) as products:
                            sc._gate_feature_row_values(
                                out,p,q,z.transpose(-2,-1),logits,a,z,g,c,valid,scale,
                                torch.tensor([0,j],device=device))
                        # One joint rounding per nonquiet mean lane, plus
                        # one mean-only rounding per live key, not per quiet
                        # token. No quiet token enters a fusion product bank.
                        self.assertEqual(sum(call.args[0].shape[0] for call in floor.call_args_list),
                            sum(bool(v) for v in means)*(local_count+bool(quiet_count)))
                        self.assertEqual(sum(call.args[0].shape[0] for call in products.call_args_list),
                                         width*local_count)
                        self.assertTrue(all(call.args[0].shape[0]<=1024
                                            for call in floor.call_args_list))
                        bits = out[0,j].contiguous().view(torch.int32).cpu().tolist()
                        for k in range(width):
                            for t,flag in enumerate(vv[j]):
                                expected = (means[k]+F(ss[j])*other[k]*h[t]
                                            +F(cc[j][0][t])*F(gg[j][t][k])
                                            if flag else Fraction(17))
                                self.assertEqual(bits[k][t],_rational_reference_bits(expected),
                                                 (device,j,k,t))
                        if j!=3:
                            self.assertEqual(bits[anchor][3],1)  # minsub fusion
                        if j==1:
                            self.assertTrue(any(m<0 and _rational_reference_bits(m)==-2147483648
                                                for m in means))
                            self.assertIn(-2147483648,[bits[k][2] for k in range(width)])

    def test_gate_feature_vjp_quiet_tokens_real_geometry_ema(self):
        """EC-267: actual dual-group backward retains the nonlocal VJP."""
        import rgformer._softmax_contraction as sc

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False]+([True] if device=="cpu" or
                             torch.cuda.is_bf16_supported() else [])
            for shared in (False,True):
                for amp in modes:
                    with self.subTest(device=device,shared=shared,bf16=amp):
                        module = self._zero_depth_ema(
                            8,2,shared,1.,torch.zeros(4)).to(device).eval()
                        mask = torch.ones((2,258),dtype=torch.bool,device=device)
                        mask[0,[1,129]] = False
                        mask[1] = False
                        x = torch.zeros((2,258,8),device=device)
                        x[~mask] = float("nan")
                        x[0,0] = torch.tensor([0.,1.,-1.,0.]*2,device=device)
                        x[0,2] = -x[0,0]
                        x.requires_grad_()
                        g = torch.zeros_like(x)
                        g[0,0,1] = g[0,0,5] = 4.
                        g[0,2,0] = -0.
                        params = tuple(layer.last.bias for layer in module.pointwise)
                        args = params+(x,module.gate_scale,module.gate_bias)
                        original = sc._gate_feature_row_values
                        counts = []
                        quiet_means = []
                        def recover(*args,**kwargs):
                            result = args[0]
                            with patch.object(sc,"_round_fp32_radix_floor",
                                              wraps=sc._round_fp32_radix_floor) as floor, patch.object(
                                              sc,"_accumulate_fp32_products",
                                              wraps=sc._accumulate_fp32_products) as products:
                                original(*args,**kwargs)
                            counts.append((sum(call.args[0].shape[0] for call in floor.call_args_list),
                                           sum(call.args[0].shape[0] for call in products.call_args_list)))
                            b,j = args[11].unbind()
                            # Actual A-branch gradient has a nonlocal mean
                            # at quiet tokens even though the input's Z branch
                            # has no such mean in this zero-depth fixture.
                            quiet_means.append(result[b,j,:,2].clone())
                        with patch.object(sc,"_gate_feature_row_values",side_effect=recover):
                            with torch.autocast(device,dtype=torch.bfloat16,enabled=amp,
                                                cache_enabled=False):
                                y = module(x,mask,None,message_chunk=1)
                                grads = torch.autograd.grad(y,args,g.to(y.dtype))
                        self.assertEqual(counts,[(4,4),(4,4)])
                        expected_mean = torch.tensor([0.,2.**-10,-2.**-10,0.],device=device)
                        for mean in quiet_means:
                            self.assertTrue(torch.equal(mean,expected_mean))
                        expected_y = torch.zeros_like(y)
                        expected_y[mask] = x.detach()[mask].to(y.dtype)/2
                        self.assertTrue(torch.equal(y,expected_y))
                        expected_x = torch.zeros_like(x)
                        expected_x[0,0] = torch.tensor([.25,2.25,.25,.25]*2,device=device)
                        self.assertTrue(torch.equal(grads[-3],expected_x))
                        expected_bias = torch.tensor([.25,2.5,0.,.25],device=device)
                        for grad in grads[:-3]:
                            self.assertTrue(torch.equal(grad,expected_bias*(2 if shared else 1)))
                        self.assertTrue(torch.equal(grads[-2],torch.zeros_like(grads[-2])))
                        self.assertTrue(torch.equal(grads[-1],torch.ones_like(grads[-1])))

    def test_gate_feature_vjp_nonzero_mean_direct_support(self):
        """EC-266: zero q never expands a direct bank, even with a live mean."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Mixed q support in both 1024-key blocks; long noncontiguous
            # token rows with wholly zero, wholly nonzero and mixed q
            # on retained means. The final key has an exactly zero mean.
            for width, length, groups in ((11,131,3),(1031,5,1)):
                with self.subTest(device=device,width=width):
                    z = torch.zeros((groups,1,length,width),device=device).transpose(0,1)
                    a,g = torch.zeros_like(z),torch.zeros_like(z)
                    p = torch.full((1,groups,width),2.**-11,device=device)
                    q = torch.zeros_like(p)
                    valid = torch.ones((1,groups,length),dtype=torch.bool,device=device)
                    valid[...,1] = False
                    if length > 129:
                        valid[...,129] = False
                    logits = torch.zeros_like(valid,dtype=torch.float32)
                    c = torch.full((1,groups,1,length),.5,device=device)
                    scale = torch.ones((1,groups),device=device)
                    anchor = width-1
                    for j in range(groups):
                        z[0,j,0,:anchor:2] = 1.
                        z[0,j,0,1:anchor:2] = -1.
                        a[0,j] = z[0,j]
                        a[0,j,0,anchor],g[0,j,0,anchor] = -4.,1.
                        # Nonzero h below FP32 minsub, and negative fusion.
                        a[0,j,-1,anchor],g[0,j,-1,anchor] = -tiny,1.
                        c[0,j,0,-1],g[0,j,-1,3] = tiny,-tiny
                        if j == 0:
                            q[0,j,[0,3,anchor]] = torch.tensor(
                                [.25,tiny,.5],device=device)
                            q[0,j,2] = -0.
                            if width > 1024:
                                q[0,j,1024] = .125
                                q[0,j,1026] = -0.
                        elif j == 1:
                            q[0,j,anchor] = 1.
                            q[0,j,2] = -0.
                            scale[0,j] = -tiny
                        else:
                            q[0,j] = .0625
                            scale[0,j] = -.75
                        # A masked token must not contribute or get written.
                        z[0,j,1,0] = 2.**100
                    out = torch.full_like(z.transpose(-2,-1),17.)
                    aa,zz,gg,pp,qq,ss,cc,vv = [
                        v.cpu().tolist()[0] for v in (a,z,g,p,q,scale,c,valid)]
                    for j in range(groups):
                        lanes = []
                        original = sc._signed_bank_product
                        def observe(bank,factor,*,width=10):
                            # Both D*p (one lane per nonzero p) and h*s*q
                            # use this signature. Only the latter depends
                            # on token support; neither should see zero.
                            if bank.shape[-1] == 54 and width == 6:
                                lanes.append((factor.numel(),int(
                                    ((factor.contiguous().view(torch.int32)
                                      & 0x7fffffff)==0).sum().item())))
                            return original(bank,factor,width=width)
                        with patch.object(sc,"_signed_bank_product",side_effect=observe):
                            sc._gate_feature_row_values(
                                out,p,q,z.transpose(-2,-1),logits,a,z,g,c,valid,scale,
                                torch.tensor([0,j],device=device))
                        prob,other = list(map(F,pp[j])),list(map(F,qq[j]))
                        h = [sum((F(u)*(F(v)-F(w)) for u,v,w in
                                  zip(gg[j][t],zz[j][t],aa[j][t])),Fraction())/4
                             if flag else Fraction() for t,flag in enumerate(vv[j])]
                        dots = [sum((F(zz[j][t][k])*d for t,d in enumerate(h)),Fraction())
                                for k in range(width)]
                        mass = sum(prob)
                        moment = sum(pr*d for pr,d in zip(prob,dots))
                        means = [F(ss[j])*pr*(mass*d-moment)/sum(vv[j])
                                 for pr,d in zip(prob,dots)]
                        self.assertEqual(sum(bool(m) for m in means),width-1)
                        self.assertEqual(sum(n for n,_ in lanes),
                            sum(bool(pr) for pr in prob)
                            +sum(bool(v) for v in other)*sum(bool(v) for v in h))
                        self.assertEqual(sum(n for _,n in lanes),0)
                        self.assertTrue(all(n<=1024 for n,_ in lanes))
                        bits = out[0,j].contiguous().view(torch.int32).cpu().tolist()
                        for k in range(width):
                            for t,flag in enumerate(vv[j]):
                                expected = (means[k]+F(ss[j])*other[k]*h[t]
                                            +F(cc[j][0][t])*F(gg[j][t][k])
                                            if flag else Fraction(17))
                                self.assertEqual(bits[k][t],_rational_reference_bits(expected),
                                                 (device,j,k,t))

    def test_gate_feature_vjp_direct_support_real_geometry_ema(self):
        """EC-266: actual sparse opposite pool, full mean and parameter VJP."""
        import rgformer._softmax_contraction as sc
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False]+([True] if device=="cpu" or
                             torch.cuda.is_bf16_supported() else [])
            for shared in (False,True):
                for amp in modes:
                    with self.subTest(device=device,shared=shared,bf16=amp):
                        module = self._zero_depth_ema(
                            4,2,shared,1.,torch.zeros(2)).to(device).eval()
                        with torch.no_grad():
                            module.gate_bias.fill_(-128.5)
                        mask = torch.tensor([[True,True,False],[False,False,False]],
                                            device=device)
                        x = torch.full((2,3,4),float("nan"),device=device)
                        x[0,:2] = torch.tensor([1.,256.,1.,256.],device=device)
                        x.requires_grad_()
                        upstream = torch.zeros_like(x)
                        sign = 1. if shared else -1.
                        upstream[0,0] = torch.tensor(
                            [2.**-24,2.**-6,sign*2.**-24,sign*2.**-6],device=device)
                        upstream[0,1,1],upstream[0,1,3] = -2.**-6,-sign*2.**-6
                        params = tuple(layer.last.bias for layer in module.pointwise)
                        args = params+(x,module.gate_scale,module.gate_bias)
                        original = sc._signed_bank_product
                        lanes = []
                        def observe(bank,factor,*,width=10):
                            if bank.shape[-1] == 54 and width == 6:
                                lanes.append((factor.numel(),int(
                                    ((factor.contiguous().view(torch.int32)
                                      & 0x7fffffff)==0).sum().item())))
                            return original(bank,factor,width=width)
                        with patch.object(sc,"_signed_bank_product",side_effect=observe):
                            with torch.autocast(device,dtype=torch.bfloat16,enabled=amp,
                                                cache_enabled=False):
                                y = module(x,mask,None,message_chunk=1)
                                grads = torch.autograd.grad(y,args,upstream.to(y.dtype))
                        # Per group: two moment lanes, two live direct
                        # lanes. The q=0 key retains its nonzero mean.
                        self.assertEqual(sum(n for n,_ in lanes),8)
                        self.assertEqual(sum(n for _,n in lanes),0)
                        expected_y = torch.zeros_like(y)
                        expected_y[mask] = x.detach()[mask].to(y.dtype)/2
                        self.assertTrue(torch.equal(y,expected_y))
                        for k in range(len(params)):
                            factor = 2. if shared else (sign if k else 1.)
                            self.assertEqual(grads[k][0].item(),factor*(-494.*2.**-29))
                            self.assertEqual(grads[k][1].item(),0. if amp else factor*2.**-20)
                        self.assertTrue((grads[-3][~mask]==0.).all())
                        self.assertTrue(all(torch.isfinite(v).all() for v in grads))


    def test_gate_feature_vjp_sparse_competing_mean(self):
        """EC-256: only stored p support needs exact mean/count work."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Sparse/non-contiguous support, overlap and disjoint q support,
            # a dense control row, and >128 valid tokens / >1024 lanes.
            groups, length, width = 4, 131, 20
            rng = torch.Generator().manual_seed(256)
            a,z,g = [torch.randn(groups,1,length,width,generator=rng)
                     .to(device).transpose(0,1) for _ in range(3)]
            logits = torch.zeros((1,groups,length),device=device)
            logits[..., :4] = torch.tensor([0.,160.,-161.,161.],device=device)
            c = (1.-torch.sigmoid(logits)).unsqueeze(-2)
            p = torch.zeros((1,groups,width),device=device)
            q = torch.zeros_like(p)
            p[0,0,[1,7,18]] = torch.tensor([.625,.375,tiny],device=device)
            p[0,0,6] = -0.
            p[0,1,1::2] = .0625  # non-unit stored mass
            p[0,2] = .03125      # dense control, also non-unit mass
            p[0,3,[2,15]] = torch.tensor([1.,tiny],device=device)
            q[0,0,[0,7,9,19]] = torch.tensor([.5,.25,tiny,.25],device=device)
            q[0,2,2] = 1.
            q[0,3,13] = tiny
            scale = torch.tensor([[2.**-120,-2.**120,-.75,2.**100]],
                                 device=device)
            valid = torch.zeros_like(logits,dtype=torch.bool)
            valid[0,:2] = True
            valid[0,:2,[1,129]] = False
            valid[0,2:,:5] = True
            # Wide local contraction, true output overflow, plus signed
            # fusion-only zeros/subnormals in p- and q-unsupported keys.
            z[0,1,0,1],g[0,1,0,1] = 2.**100,2.**40
            c[0,1,0,1] = tiny
            g[0,1,1,[0,2,4,6]] = torch.tensor([.5,-.5,1.5,-1.5],device=device)
            out = torch.full_like(z.transpose(-2,-1),17.)
            half = torch.exp(-logits.abs()*.5)
            normal = half/(1.+half*half)
            tail = torch.exp(-logits.abs()*.25)
            aa,zz,gg,pp,qq,ss,cc,nn,tt,xx,vv = [v.cpu().tolist()[0] for v in
                (a,z,g,p,q,scale,c,normal,tail,logits,valid)]
            for j in range(groups):
                row = torch.tensor([0,j],device=device)
                divide_lanes = []
                divide_impl = sc._divide_fp32_radix_magnitude
                def count_divide(numerator, count, *args, **kwargs):
                    divide_lanes.append(numerator.shape[0])
                    return divide_impl(numerator,count,*args,**kwargs)
                with patch.object(sc,"_divide_fp32_radix_magnitude",
                                  side_effect=count_divide), patch.object(
                                  sc,"_gate_token_digits",
                                  wraps=sc._gate_token_digits) as token_digits:
                    sc._gate_feature_row_values(out,p,q,z.transpose(-2,-1),
                                                logits,a,z,g,c,valid,scale,row)
                # No third token pass. EC-265 divides only the keys
                # whose complete exact mean is nonzero.
                self.assertTrue(all(n<=1024 for n in divide_lanes))
                self.assertEqual(token_digits.call_count,2*((sum(vv[j])+127)//128))
                prob = [F(v) for v in pp[j]]
                other = [F(v) for v in qq[j]]
                mass = sum(prob)
                h = [sum((F(u)*(F(v)-F(w)) for u,v,w in
                          zip(gg[j][t],zz[j][t],aa[j][t])),Fraction()) *
                     (F(tt[j][t])**4 if abs(xx[j][t])>160 else F(nn[j][t])**2)
                     if flag else Fraction() for t,flag in enumerate(vv[j])]
                dots = [sum((F(zz[j][t][k])*v for t,v in enumerate(h)),Fraction())
                        for k in range(width)]
                moment = sum(u*v for u,v in zip(prob,dots))
                self.assertEqual(sum(divide_lanes), sum(
                    bool(F(ss[j])*pr*(mass*d-moment))
                    for pr,d in zip(prob,dots)))
                for k in range(width):
                    mean = F(ss[j])*prob[k]*(mass*dots[k]-moment)/sum(vv[j])
                    for t,flag in enumerate(vv[j]):
                        if not flag:
                            self.assertEqual(out[0,j,k,t].item(),17.)
                            continue
                        expected = (mean + F(ss[j])*other[k]*h[t]
                                    + F(cc[j][0][t])*F(gg[j][t][k]))
                        self.assertEqual(out[0,j,k,t].view(torch.int32).item(),
                                         _rational_reference_bits(expected),
                                         (device,j,k,t))

    def test_normal_gate_feature_vjp_cancellation_stored_factors(self):
        """EC-251: a normal rounded dlogit can erase a later finite residual."""
        from fractions import Fraction
        from rgformer.components import (_complementary_gate_logit_vjp,
                                           learned_gate_sigmoid)
        from rgformer._softmax_contraction import (
            joint_cross_pool_fusion_feature_vjp,
            repair_geometry_ema_gate_feature_vjp)
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Non-contiguous group/token storage; six independent groups.
            a = torch.zeros((1,6,2,2),device=device).transpose(-2,-1)
            z, g = torch.zeros_like(a), torch.zeros_like(a)
            x = torch.zeros((1,6,2),device=device)
            scale = torch.tensor([-4.,1.,.75,0.,-4.,-4.],
                                 device=device).reshape(1,6,1)
            mask = torch.ones_like(x,dtype=torch.bool)
            mask[:,[0,2,3,4,5],1] = False
            for group in (0,2,3,4,5):
                z[0,group,0] = 1.
                g[0,group,0] = torch.tensor([1.,2.**-25],device=device)
            g[0,2,0,1] = .125
            # No direct fusion contribution in lane (key=0,token=0).
            # Instead, a private mean term cancels the opposite-pool
            # direct message. Both local dlogits round to +/-1.
            z[0,1] = torch.tensor([[-1.,1.],[1.,-1.]],device=device)
            g[0,1] = torch.tensor([[0.,4.],[-2.**-23,4.]],device=device)
            # Active invalid source and genuinely nonfinite source
            # cannot be sent through the finite integer reconstruction.
            z[0,4,1,0],g[0,4,1,0] = 1.,1.
            z[0,5,1,0] = float("inf")
            p = torch.full((1,6,2),.5,device=device)
            q = p.clone()
            dl = _complementary_gate_logit_vjp(x,a,z,g,mask)
            self.assertEqual(dl[0,0,0].item(),.25)
            torch.testing.assert_close(dl[0,1],
                torch.tensor([1.,-1.],device=device),rtol=0.,atol=0.)
            for messages,c in ((z.transpose(-2,-1),
                                 (1.-learned_gate_sigmoid(x)).unsqueeze(-2)),
                               (a.transpose(-2,-1),
                                 learned_gate_sigmoid(x).unsqueeze(-2))):
                old = joint_cross_pool_fusion_feature_vjp(
                    p,q,messages,dl,g.transpose(-2,-1),c,mask,gate_scale=scale)
                new = repair_geometry_ema_gate_feature_vjp(
                    old,p,q,messages,dl,x,a,z,g,c,mask,scale)
                self.assertEqual(old[0,0,0,0].item(),0.)
                self.assertEqual(new[0,0,0,0].item(),-2.**-26)
                if messages.data_ptr() == z.data_ptr():
                    self.assertEqual(old[0,1,0,0].item(),0.)
                    self.assertEqual(new[0,1,0,0].item(),-2.**-27)
                # Independent rational reference, including the mean
                # and stored probability mass for both feature banks.
                for group in (0,1):
                    active = mask[0,group].tolist()
                    h = [sum((F(float(u))*(F(float(v))-F(float(w)))
                              for u,v,w in zip(g[0,group,t],z[0,group,t],
                                               a[0,group,t])),Fraction())/4
                         if ok else Fraction() for t,ok in enumerate(active)]
                    pp = [F(float(v)) for v in p[0,group]]
                    qq = [F(float(v)) for v in q[0,group]]
                    dots = [sum((F(float(v))*d for v,d in zip(bank,h)),Fraction())
                            for bank in messages[0,group]]
                    mass = sum(pp)
                    moment = sum(u*v for u,v in zip(pp,dots))
                    s = F(float(scale[0,group,0]))
                    for k in range(2):
                        for t,ok in enumerate(active):
                            if not ok:
                                self.assertEqual(new[0,group,k,t].item(),0.)
                                continue
                            expected = (s*pp[k]*(mass*dots[k]-moment)/sum(active)
                                        + s*qq[k]*h[t]
                                        + F(float(c[0,group,0,t]))
                                          *F(float(g[0,group,t,k])))
                            value = new[0,group,k,t]
                            if expected == 0:
                                self.assertEqual(value.item(),0.)
                            else:
                                self.assertEqual(value.contiguous().view(torch.int32).item(),
                                                 _rational_reference_bits(expected))
                torch.testing.assert_close(new[:,2:],old[:,2:],
                                           rtol=0.,atol=0.,equal_nan=True)

    def test_gate_feature_vjp_final_lower_range(self):
        """EC-254: normal gate VJPs must not be rounded twice at the lower edge."""
        from fractions import Fraction
        from rgformer.components import _complementary_gate_logit_vjp
        from rgformer._softmax_contraction import (
            _gate_feature_lower_range_rows, joint_cross_pool_fusion_feature_vjp,
            repair_geometry_ema_gate_feature_vjp)
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Independent rows, noncontiguous feature storage, valid token
            # followed by padding. p=q=one-hot except the mean-only case.
            a = torch.zeros((1, 13, 4, 2), device=device).transpose(-2, -1)
            z, g = torch.zeros_like(a), torch.zeros_like(a)
            x = torch.zeros((1, 13, 2), device=device)
            valid = torch.ones_like(x, dtype=torch.bool)
            valid[..., 1] = False
            p = torch.zeros((1, 13, 4), device=device)
            p[..., 2] = 1.
            q = p.clone()
            scale = torch.full((1, 13, 1), tiny, device=device)
            for group, (main, low) in enumerate(((2., 1.), (2., -1.),
                    (6., -1.), (10., 1.), (-6., 1.), (-2., -1.),
                    (6., 0.), (10., 0.))):
                z[0, group, 0, :2] = torch.tensor([1., 2.**-10], device=device)
                g[0, group, 0, :2] = torch.tensor([main, low*2.**-20], device=device)
            # Mean-only lower-edge output: p0=p1=1/2, m0=6, m1=0,
            # h=1-epsilon -> +/-1.5 tiny minus its rounding residual.
            p[0, 8] = torch.tensor([.5, .5, 0., 0.], device=device)
            z[0, 8, 0] = torch.tensor([6., 0., 1., 2.**-10], device=device)
            g[0, 8, 0, 2:] = torch.tensor([4., -2.**-20], device=device)
            for group in range(9, 13):
                z[0, group] = z[0, 2]
                g[0, group] = g[0, 2]
            scale[0, 9] = 0.
            scale[0, 10] = 1.
            z[0, 11, 0, 0] = float("inf")
            z[0, 12, 1, 0] = g[0, 12, 1, 0] = 1.
            c = torch.full((1, 13, 1, 2), .5, device=device)
            messages = z.transpose(-2, -1)
            dl = _complementary_gate_logit_vjp(x, a, z, g, valid)
            torch.testing.assert_close(dl[0,:9,0],
                torch.tensor([.5,.5,1.5,2.5,-1.5,-.5,1.5,2.5,1.], device=device),
                rtol=0.,atol=0.)
            ordinary = joint_cross_pool_fusion_feature_vjp(
                p, q, messages, dl, g.transpose(-2, -1), c, valid, gate_scale=scale)
            with patch("rgformer._softmax_contraction._gate_feature_lower_range_rows",
                       side_effect=lambda p,q,m,n,v,o,e: torch.zeros_like(e)):
                legacy = repair_geometry_ema_gate_feature_vjp(
                    ordinary, p, q, messages, dl, x, a, z, g, c, valid, scale)
            actual = repair_geometry_ema_gate_feature_vjp(
                ordinary, p, q, messages, dl, x, a, z, g, c, valid, scale)
            # Reference combines the original stored operands in rational
            # arithmetic and rounds only the complete gradient to FP32.
            for group in range(9):
                h = sum((F(float(gg))*(F(float(zz))-F(float(aa)))
                         for gg,zz,aa in zip(g[0,group,0],z[0,group,0],a[0,group,0])),
                        Fraction()) / 4
                pp = [F(float(v)) for v in p[0,group]]
                qq = [F(float(v)) for v in q[0,group]]
                dots = [F(float(v))*h for v in messages[0,group,:,0]]
                mass, moment = sum(pp), sum(pr*d for pr,d in zip(pp,dots))
                ss = F(float(scale[0,group,0]))
                for k in range(4):
                    ref = (ss*pp[k]*(mass*dots[k]-moment) + ss*qq[k]*h
                           + F(float(g[0,group,0,k]))/2)
                    value = actual[0,group,k,0]
                    if ref == 0:
                        self.assertEqual(value.item(),0.)
                    else:
                        self.assertEqual(value.contiguous().view(torch.int32).item(),
                                         _rational_reference_bits(ref))
                self.assertTrue((actual[0,group,:,1] == 0.).all())
            self.assertEqual((legacy[0,:8,2,0]/tiny).tolist(), [0.,0.,2.,2.,-2.,-0.,2.,2.])
            self.assertEqual((actual[0,:8,2,0]/tiny).tolist(), [1.,0.,1.,3.,-1.,-1.,2.,2.])
            self.assertEqual((legacy[0,8,:2,0]/tiny).tolist(), [2.,-2.])
            self.assertEqual((actual[0,8,:2,0]/tiny).tolist(), [1.,-1.])
            torch.testing.assert_close(actual[:,9:],legacy[:,9:],
                                       rtol=0.,atol=0.,equal_nan=True)

            # No recovery for padding, unsupported output, one-key mean,
            # or a completely common supported mean, even at exact zero.
            pp = torch.tensor([[[1.,0.],[.5,.5],[.5,.5],[.5,.5]]], device=device)
            qq = torch.tensor([[[0.,1.],[0.,0.],[0.,0.],[0.,0.]]], device=device)
            mm = torch.tensor([[[[1.,0.],[2.,0.]],[[1.,0.],[1.,0.]],
                               [[1.,0.],[2.,0.]],[[1.,1.],[1.,2.]]]], device=device)
            vv = torch.tensor([[[True,False]]*4], device=device)
            nn = vv.clone()
            oo = torch.zeros_like(mm)
            oo[0,0,1,0] = 1. # lower band only on unsupported key
            ee = torch.ones((1,4),dtype=torch.bool,device=device)
            self.assertEqual(_gate_feature_lower_range_rows(pp,qq,mm,nn,vv,oo,ee).tolist(),
                             [[False,False,True,False]])

    def test_gate_feature_vjp_final_lower_range_real_geometry_ema(self):
        """EC-254: both actual feature producers receive the corrected values."""
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for shared in (False, True):
                for scenario in ("direct", "mean"):
                    with self.subTest(device=device, shared=shared, scenario=scenario):
                        if scenario == "direct":
                            biases = [0.,0.,256.]
                            vals = [1.,2.**-10,256.]
                            ups = [6.,-2.**-20,0.,10.,2.**-20,0.]
                        else:
                            biases = [256.,256.,0.,0.]
                            vals = [6.,0.,256.,2.**-10]
                            # Balance the first two channel differences by
                            # using zero upstream there; h is 1-epsilon.
                            ups = [0.,0.,2.**-6,-2.**-20]*2
                        width = len(biases)
                        module = self._zero_depth_ema(
                            2*width,2,shared,tiny,torch.tensor(biases)).to(device).eval()
                        mask = torch.tensor([[True,False],[False,False]],device=device)
                        x = torch.full((2,2,2*width),float("nan"),device=device)
                        x[0,0] = torch.tensor(vals*2,device=device)
                        x.requires_grad_()
                        upstream = torch.zeros_like(x)
                        upstream[0,0] = torch.tensor(ups,device=device)
                        params = tuple(layer.last.bias for layer in module.pointwise)
                        args = params+(x,module.gate_scale,module.gate_bias)
                        with torch.autocast(device,enabled=False):
                            y = module(x,mask,None,message_chunk=1)
                            actual = torch.autograd.grad(y,args,upstream)
                            with patch("rgformer._softmax_contraction._gate_feature_lower_range_rows",
                                       side_effect=lambda p,q,m,n,v,o,e:torch.zeros_like(e)):
                                old_y = module(x,mask,None,message_chunk=1)
                                prior = torch.autograd.grad(old_y,args,upstream)
                        torch.testing.assert_close(y,old_y,rtol=0.,atol=0.)
                        self.assertTrue((actual[-3][~mask] == 0.).all())
                        if scenario == "direct":
                            self.assertEqual((prior[-3][0,0,[2,5]]/tiny).tolist(),[2.,2.])
                            self.assertEqual((actual[-3][0,0,[2,5]]/tiny).tolist(),[1.,3.])
                            if shared:
                                self.assertEqual(actual[0][2].item(),4*tiny)
                            else:
                                self.assertEqual(actual[0][2].item(),tiny)
                                self.assertEqual(actual[1][2].item(),3*tiny)
                        else:
                            for i in range(len(params)):
                                multiplier = 2 if shared else 1
                                self.assertEqual((prior[i][:2]/tiny).tolist(),
                                                 [2.*multiplier,-2.*multiplier])
                                self.assertEqual((actual[i][:2]/tiny).tolist(),
                                                 [1.*multiplier,-1.*multiplier])
                        for lhs,rhs in zip(actual[-2:],prior[-2:]):
                            torch.testing.assert_close(lhs,rhs,rtol=0.,atol=0.)

    def test_gate_feature_vjp_common_mean_recovery(self):
        """EC-259: common stored messages or equal exact D need no mean."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            groups, length, width = 4, 131, 12
            # Non-contiguous group storage, sparse key support, signed zero
            # and differences outside support/validity, >128 valid tokens.
            z = torch.zeros((groups,1,length,width), device=device).transpose(0,1)
            p = torch.zeros((1,groups,width),device=device)
            q = torch.zeros_like(p)
            p[0,0,[1,7,11]] = torch.tensor([.625,.25,tiny],device=device)
            p[0,1,[1,7]] = torch.tensor([1.,tiny],device=device)
            p[0,2,[1,7]] = torch.tensor([.375,.5],device=device)
            p[0,3,[1,7]] = .5
            p[...,5] = -0.
            q[0,:,0] = .25
            q[0,:,9] = tiny
            q[0,0,7] = .75
            z[0,0,:,[1,7,11]] = -3.
            z[0,0,0,[1,7,11]] = tiny
            z[0,0,3,4] = 2.**100  # unsupported message is irrelevant
            z[0,1,:,7] = -0.
            # Distinct messages, but D_1 == D_7 == -6 exactly.
            z[0,2,0,[1,7]] = torch.tensor([-2.,-4.],device=device)
            z[0,2,2,[1,7]] = torch.tensor([-4.,-2.],device=device)
            # Distinct exact D despite identical rounded FP32 sums.
            # Last valid token is in a separate token block.
            z[0,3,0,[1,7]] = 2.**100
            z[0,3,130,1] = tiny
            valid = torch.ones((1,groups,length),dtype=torch.bool,device=device)
            valid[..., [1,129]] = False
            z[0,:,1,1] = 9.  # ignored padding
            a = z.clone()
            g = torch.zeros_like(z)
            for j, active in enumerate(((0,2,130),(0,2),(0,2),(0,130))):
                for token in active:
                    a[0,j,token,0] = -4.
                    g[0,j,token,0] = 1.
            # Pure fusion on a key that has neither p nor q support.
            g[0,0,2,4] = -.5
            g[0,1,2,4] = -tiny
            logits = torch.zeros_like(valid,dtype=torch.float32)
            c = torch.full((1,groups,1,length),.5,device=device)
            scale = torch.tensor([[2.**-120,-2.**100,-.75,2.**120]],
                                 device=device)
            out = torch.full_like(z.transpose(-2,-1),17.)
            for j in range(groups):
                row = torch.tensor([0,j],device=device)
                supported = sc._stored_fp32_nonzero(p[0,j]).nonzero(as_tuple=True)[0]
                tokens = valid[0,j].nonzero(as_tuple=True)[0]
                self.assertEqual(sc._gate_mean_messages_common(
                    z[0,j].transpose(-2,-1),supported,tokens),j<2)
                with patch.object(sc,"_divide_fp32_radix_magnitude",
                                  wraps=sc._divide_fp32_radix_magnitude) as divide, patch.object(
                                  sc,"_gate_token_digits",wraps=sc._gate_token_digits) as digits:
                    sc._gate_feature_row_values(out,p,q,z.transpose(-2,-1),
                                                logits,a,z,g,c,valid,scale,row)
                self.assertEqual(sum(call.args[0].shape[0] for call in divide.call_args_list),
                                 2 if j==3 else 0)
                # EC-260 excludes structurally inactive gate tokens;
                # EC-267 also compacts quiet valid tokens before blocking.
                # Every local token in this fixture now fits one block.
                # Check both passes and the exact active-token work.
                self.assertEqual(digits.call_count,(1,1,2,2)[j])
                self.assertEqual(sum(call.args[4][0].numel()
                                     for call in digits.call_args_list),
                                 (3,2,4,4)[j])
                aa,zz,gg,pp,qq,vv = [v[0,j].cpu().tolist() for v in
                                     (a,z,g,p,q,valid)]
                prob,other = [F(v) for v in pp],[F(v) for v in qq]
                h = [sum((F(u)*(F(v)-F(w)) for u,v,w in
                          zip(gg[t],zz[t],aa[t])),Fraction())/4
                     if flag else Fraction() for t,flag in enumerate(vv)]
                dots = [sum((F(zz[t][k])*d for t,d in enumerate(h)),Fraction())
                        for k in range(width)]
                mass,moment = sum(prob),sum(pr*d for pr,d in zip(prob,dots))
                for k in range(width):
                    mean = F(scale[0,j].item())*prob[k]*(mass*dots[k]-moment)/sum(vv)
                    for t,flag in enumerate(vv):
                        if not flag:
                            self.assertEqual(out[0,j,k,t].item(),17.)
                            continue
                        expected = (mean+F(scale[0,j].item())*other[k]*h[t]
                                    +F(gg[t][k])/2)
                        self.assertEqual(out[0,j,k,t].view(torch.int32).item(),
                                         _rational_reference_bits(expected),
                                         (device,j,k,t))
                if j==3:
                    self.assertGreater(out[0,j,1,2].item(),0.)
                    self.assertLess(out[0,j,7,2].item(),0.)

    def test_gate_feature_vjp_common_mean_real_geometry_ema(self):
        """EC-259: actual shared/independent feature VJPs use one pass."""
        import rgformer._softmax_contraction as sc
        maximum = torch.finfo(torch.float32).max
        v, scale = -2.**-125, 2.**127
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for shared in (False,True):
                with self.subTest(device=device,shared=shared):
                    module = self._zero_depth_ema(
                        4,2,shared,scale,torch.zeros(2)).to(device).eval()
                    with torch.no_grad():
                        module.gate_bias.fill_(-scale*v)
                    mask = torch.tensor([[True,False],[False,False]],device=device)
                    x = torch.full((2,2,4),float("nan"),device=device)
                    x[0,0] = v
                    x.requires_grad_()
                    g = torch.zeros_like(x)
                    g[0,0] = torch.tensor([-maximum,-2.**103,maximum,2.**103],device=device)
                    args = tuple(layer.last.bias for layer in module.pointwise) + (
                        x,module.gate_scale,module.gate_bias)
                    saved = sc._gate_feature_row_values
                    counts = []
                    def recover(*args,**kwargs):
                        with patch.object(sc,"_divide_fp32_radix_magnitude",
                                wraps=sc._divide_fp32_radix_magnitude) as divide, patch.object(
                                sc,"_gate_token_digits",wraps=sc._gate_token_digits) as digits:
                            saved(*args,**kwargs)
                            counts.append((divide.call_count,digits.call_count))
                    with patch.object(sc,"_gate_feature_row_values",side_effect=recover):
                        y = module(x,mask,None,message_chunk=1)
                        actual = torch.autograd.grad(y,args,g)
                    self.assertEqual(counts,[(0,1)]*4)
                    # Force the unoptimized common-message path; exact D
                    # equality still avoids division after its first pass.
                    with patch.object(sc,"_gate_mean_messages_common",return_value=False):
                        other_y = module(x,mask,None,message_chunk=1)
                        other = torch.autograd.grad(other_y,args,g)
                    torch.testing.assert_close(y,other_y,rtol=0.,atol=0.)
                    for got,want in zip(actual,other):
                        self.assertTrue(torch.equal(got.contiguous().view(torch.int32),
                                                    want.contiguous().view(torch.int32)))
                    expected = torch.tensor([2.**102,2.**127-2.**103],device=device)
                    torch.testing.assert_close(actual[-3][0,0],torch.cat((expected,-expected)),
                                               rtol=0.,atol=0.)
                    self.assertTrue((actual[-3][~mask]==0.).all())
                    if shared:
                        torch.testing.assert_close(actual[0],torch.zeros_like(expected),
                                                   rtol=0.,atol=0.)
                    else:
                        for got,want in zip(actual[:2],(expected,-expected)):
                            torch.testing.assert_close(got,want,rtol=0.,atol=0.)


    def test_gate_feature_vjp_exact_zero_token_partition(self):
        """EC-260: zero h never removes the full count, mean or fusion VJP."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        tiny = 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            length, width = 131, 6
            # Four rows: common on active tokens, genuinely competing,
            # structurally absent gate, and active but zero exact h.
            a = torch.zeros((4,1,length,width),device=device).transpose(0,1)
            z, g = torch.zeros_like(a), torch.zeros_like(a)
            p = torch.zeros((1,4,width),device=device)
            q = torch.zeros_like(p)
            p[...,0],p[...,1],p[...,2] = .5,.25,tiny
            p[...,3] = -0.
            q[...,4],q[...,5] = .25,tiny
            valid = torch.ones((1,4,length),dtype=torch.bool,device=device)
            valid[..., [1,129]] = False
            logits = torch.zeros_like(valid,dtype=torch.float32)
            coefficient = torch.full((1,4,1,length),.5,device=device)
            scale = torch.full((1,4),2.**100,device=device)
            scale[0,1] = -2.**100
            # The active rows have one large h, one exact two-channel
            # cancellation, a zero stored tail slope, and h below the
            # smallest FP32 number that is nonzero in the integer bank.
            for j in (0,1):
                z[0,j,0,:3] = torch.tensor(
                    [1.,1. if j==0 else 2.,1.],device=device)
                a[0,j,0] = z[0,j,0]
                a[0,j,0,3] = -4.
                g[0,j,0,3] = 1.
                # Supported keys agree at all structurally active
                # tokens in row 0; the ignored token is not padding.
                z[0,j,20,:3] = torch.tensor([2.**100,0.,-3.],device=device)
                a[0,j,20] = z[0,j,20]
                g[0,j,20,0] = -2.
                a[0,j,4,3:5] = -4.
                g[0,j,4,3:5] = torch.tensor([1.,-1.],device=device)
                a[0,j,6,3] = -4.
                g[0,j,6,3] = 1.
                logits[0,j,6] = 1000.
                a[0,j,130,3] = -tiny
                g[0,j,130,3] = 1.
                # Negative nonzero fusion which rounds to signed zero.
                coefficient[0,j,0,30] = tiny
                g[0,j,30,5] = -.25
            # Signed zero differences do not produce support, but
            # fusion on the same token still contributes.
            a[0,2,0,0] = -0.
            g[0,2,0,0] = -2.
            # Structurally active but exactly zero h on all tokens:
            # different messages still yield equal exact D.
            z[0,3,2,:3] = torch.tensor([1.,2.,3.],device=device)
            a[0,3,2] = z[0,3,2]
            a[0,3,2,3:5] = -4.
            g[0,3,2,3:5] = torch.tensor([1.,-1.],device=device)
            # Nonzero invalid sources are excluded by the row helper's
            # valid identities; the production selector rejects active
            # invalid source rows before calling it.
            z[0,:,1,0] = 5.
            out = torch.full_like(z.transpose(-2,-1),17.)
            for j in range(4):
                row = torch.tensor([0,j],device=device)
                with patch.object(sc,"_gate_token_digits",
                                  wraps=sc._gate_token_digits) as digits, patch.object(
                                  sc,"_divide_fp32_radix_magnitude",
                                  wraps=sc._divide_fp32_radix_magnitude) as divide:
                    sc._gate_feature_row_values(out,p,q,z.transpose(-2,-1),
                                                logits,a,z,g,coefficient,valid,scale,row)
                self.assertEqual(sum(call.args[4][0].numel()
                                     for call in digits.call_args_list),(4,8,0,2)[j])
                self.assertEqual(divide.called,j==1)
                aa,zz,gg,pp,qq,cc,vv,xx = [v[0,j].cpu().tolist() for v in
                                           (a,z,g,p,q,coefficient,valid,logits)]
                prob,other = [F(v) for v in pp],[F(v) for v in qq]
                h = [sum((F(u)*(F(v)-F(w)) for u,v,w in
                          zip(gg[t],zz[t],aa[t])),Fraction())/4
                     if flag and xx[t]==0. else Fraction()
                     for t,flag in enumerate(vv)]
                dots = [sum((F(zz[t][k])*d for t,d in enumerate(h)),Fraction())
                        for k in range(width)]
                mass,moment = sum(prob),sum(pr*d for pr,d in zip(prob,dots))
                for k in range(width):
                    mean = F(scale[0,j].item())*prob[k]*(mass*dots[k]-moment)/sum(vv)
                    for t,flag in enumerate(vv):
                        if not flag:
                            self.assertEqual(out[0,j,k,t].item(),17.)
                            continue
                        expected = (mean+F(scale[0,j].item())*other[k]*h[t]
                                    +F(cc[0][t])*F(gg[t][k]))
                        self.assertEqual(out[0,j,k,t].view(torch.int32).item(),
                                         _rational_reference_bits(expected),
                                         (device,j,k,t))
                if j<2:
                    # Exact h=2**-151, despite an independently rounded
                    # FP32 h being zero. The direct term is representable.
                    self.assertEqual(out[0,j,4,130].item(),
                                     (1. if j==0 else -1.)*2.**-53)
                if j==1:
                    # No local gate/fusion contribution at token 128,
                    # yet the competitive mean must still reach it.
                    self.assertNotEqual(out[0,j,0,128].item(),0.)

    def test_gate_feature_vjp_sparse_tokens_real_geometry_ema(self):
        """EC-260: long real module, sparse upstream and exact cancellation."""
        from fractions import Fraction
        import rgformer._softmax_contraction as sc
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for shared in (False,True):
                module = self._zero_depth_ema(
                    4,2,shared,1.,torch.zeros(2)).to(device).eval()
                with torch.no_grad():
                    module.gate_bias.fill_(-128.5)
                mask = torch.ones((2,259),dtype=torch.bool,device=device)
                mask[0,[1,129]] = False
                mask[1] = False
                x = torch.full((2,259,4),float("nan"),device=device)
                x[mask] = torch.tensor([1.,256.,1.,256.],device=device)
                x.requires_grad_()
                g = torch.zeros_like(x)
                g[0,0] = torch.tensor(
                    [2.**-24,2.**-6,2.**-24,2.**-6],device=device)
                g[0,258,1] = g[0,258,3] = -2.**-6
                # A nonzero fusion derivative survives an exact zero h.
                g[0,130] = torch.tensor([256.,-1.,256.,-1.],device=device)
                args = tuple(layer.last.bias for layer in module.pointwise)+(
                    x,module.gate_scale,module.gate_bias)
                with patch.object(sc,"_gate_token_digits",
                                  wraps=sc._gate_token_digits) as bank:
                    y = module(x,mask,None,message_chunk=1)
                    grads = torch.autograd.grad(y,args,g)
                self.assertGreater(bank.call_count,0)
                self.assertLessEqual(sum(call.args[4][0].numel()
                                         for call in bank.call_args_list),18)
                self.assertTrue((y[~mask]==0.).all())
                self.assertTrue((grads[-3][~mask]==0.).all())
                self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                # q=[0,1], p=[.5,.5], A=0, Z=[1,256], logit=0.
                # With zero pointwise weights the input VJP is the Z
                # path, whose mean vanishes; check every valid lane.
                upstream = g[0].cpu().tolist()
                actual = grads[-3][0].contiguous().view(torch.int32).cpu()
                for t,flag in enumerate(mask[0].cpu().tolist()):
                    if not flag:
                        continue
                    for j in (0,2):
                        h = (F(upstream[t][j])+256*F(upstream[t][j+1]))/4
                        for k in (j,j+1):
                            expected = h/2+F(upstream[t][k])/2
                            self.assertEqual(actual[t,k].item(),
                                             _rational_reference_bits(expected),
                                             (device,shared,t,k))
                self.assertEqual(grads[-3][0,130,0].item(),128.)
                self.assertEqual(grads[-3][0,130,1].item(),-.5)

    def test_gate_feature_vjp_wide_affine_cancellation(self):
        """EC-258: overflowing affine reference cannot hide finite cancellation."""
        from fractions import Fraction
        from rgformer.components import _complementary_gate_logit_vjp
        from rgformer._softmax_contraction import (
            _gate_feature_wide_affine_cancellation_rows,
            joint_cross_pool_fusion_feature_vjp,
            repair_geometry_ema_gate_feature_vjp)
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        selector = "rgformer._softmax_contraction._gate_feature_wide_affine_cancellation_rows"
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Real stored gate factors, transposed token/channel storage,
            # eight independent rows, one valid and one padding token.
            a = torch.zeros((1, 8, 2, 2), device=device).transpose(-2, -1)
            z, g = torch.zeros_like(a), torch.zeros_like(a)
            x = torch.zeros((1, 8, 2), device=device)
            valid = torch.ones_like(x, dtype=torch.bool)
            valid[..., 1] = False
            p = torch.full((1, 8, 2), .5, device=device)
            q = p.clone()
            scale = torch.full((1, 8, 1), 2.**127, device=device)
            maximum = torch.finfo(torch.float32).max
            z[:, :, 0] = -2.**-125
            g[:, :, 0] = torch.tensor([-maximum, -2.**103], device=device)
            g[0, 1, 0].neg_()
            # Negative scale and negative h, same positive product.
            z[0, 2, 0].neg_()
            scale[0, 2] = -2.**127
            # Affine overflow alone is not sufficient to select a row.
            z[0, 3, 0] = -2.**-123
            g[0, 3, 0] = torch.tensor([-2.**126, 0.], device=device)
            # Asymmetric opposite pool and one-supported private mean.
            p[0, 4] = torch.tensor([1., 0.], device=device)
            q[0, 4] = torch.tensor([.25, .75], device=device)
            z[0, 4, 0] = torch.tensor(
                [-2.**-123*(1.+2.**-23), 0.], device=device)
            g[0, 4, 0] = torch.tensor([-2.**127*(1.-2.**-24), 0.],
                                      device=device)
            scale[0, 4] = 2.**126
            z[0, 5, 1, 0], g[0, 5, 1, 0] = 1., 1.
            z[0, 6, 0, 0] = float("inf")
            scale[0, 7] = 0.
            c = torch.full((1, 8, 1, 2), .5, device=device)
            messages = z.transpose(-2, -1)
            dl = _complementary_gate_logit_vjp(x, a, z, g, valid)
            ordinary = joint_cross_pool_fusion_feature_vjp(
                p, q, messages, dl, g.transpose(-2, -1), c, valid,
                gate_scale=scale)
            with patch(selector, side_effect=lambda q,d,s,w,o,e: torch.zeros_like(e)):
                legacy = repair_geometry_ema_gate_feature_vjp(
                    ordinary, p, q, messages, dl, x, a, z, g, c, valid, scale)
            actual = repair_geometry_ema_gate_feature_vjp(
                ordinary, p, q, messages, dl, x, a, z, g, c, valid, scale)
            for group in (0, 1, 2, 4):
                self.assertTrue(torch.isinf(dl[0, group, 0]*scale[0, group, 0]))
                self.assertTrue(torch.isfinite(legacy[0, group, :, 0]).all())
                self.assertNotEqual(legacy[0, group, 0, 0].item(),
                                    actual[0, group, 0, 0].item())
                h = sum((F(float(u))*(F(float(v))-F(float(w)))
                         for u,v,w in zip(g[0,group,0], z[0,group,0], a[0,group,0])),
                        Fraction()) / 4
                pp = [F(float(v)) for v in p[0,group]]
                qq = [F(float(v)) for v in q[0,group]]
                dots = [F(float(v))*h for v in messages[0,group,:,0]]
                mass, moment = sum(pp), sum(pr*d for pr,d in zip(pp,dots))
                ss = F(float(scale[0,group,0]))
                for k in range(2):
                    expected = (ss*pp[k]*(mass*dots[k]-moment)
                                + ss*qq[k]*h + F(float(g[0,group,0,k]))/2)
                    self.assertEqual(actual[0,group,k,0].contiguous().view(torch.int32).item(),
                                     _rational_reference_bits(expected))
                self.assertTrue((actual[0,group,:,1] == 0.).all())
            self.assertEqual(legacy[0,0,0,0].item(), 2.**103)
            self.assertEqual(actual[0,0,0,0].item(), 2.**102)
            self.assertEqual(actual[0,1,0,0].item(), -2.**102)
            for group in (3, 5, 6, 7):
                torch.testing.assert_close(actual[:,group], legacy[:,group],
                                           rtol=0., atol=0., equal_nan=True)

            # Exercise the detached selector itself with stored subnormal
            # probabilities and an affine magnitude far beyond FP32.
            # 2**-149 * 2**120 * 2**120 * 2**-18 = 2**73.
            qq = torch.zeros((1, 7, 2), device=device)
            qq[0, :, 0] = 2.**-149
            qq[0, 2, 0] = -0.
            dd = torch.full((1, 7, 2), -2.**120, device=device)
            ss = torch.full((1, 7), -2.**120, device=device)
            wide = torch.ones_like(dd, dtype=torch.bool)
            wide[..., 1] = False
            wide[0, 3, 0] = False
            values = torch.full((1, 7, 2, 2), 2.**70, device=device)
            values[0, 1, 0, 0] = 2.**74
            values[0, 4, 0, 0] = float("inf")
            values[0, 5, 0, 0] = 2.**73
            eligible = torch.ones_like(ss, dtype=torch.bool)
            eligible[0, 6] = False
            selected = _gate_feature_wide_affine_cancellation_rows(
                qq, dd, ss, wide, values, eligible)
            self.assertEqual(selected.tolist(),
                             [[True, False, False, False, False, True, False]])

    def test_gate_feature_vjp_wide_affine_cancellation_real_geometry_ema(self):
        """EC-258: real pointwise bias and input VJP retain the finite residual."""
        maximum = torch.finfo(torch.float32).max
        v, scale = -2.**-125, 2.**127
        selector = "rgformer._softmax_contraction._gate_feature_wide_affine_cancellation_rows"
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for shared in (False, True):
                with self.subTest(device=device, shared=shared):
                    module = self._zero_depth_ema(
                        4, 2, shared, scale, torch.zeros(2)).to(device).eval()
                    with torch.no_grad():
                        module.gate_bias.fill_(-scale*v)
                    mask = torch.tensor([[True, False], [False, False]], device=device)
                    x = torch.full((2, 2, 4), float("nan"), device=device)
                    x[0, 0] = v
                    x.requires_grad_()
                    upstream = torch.zeros_like(x)
                    upstream[0,0] = torch.tensor(
                        [-maximum, -2.**103, maximum, 2.**103], device=device)
                    params = tuple(layer.last.bias for layer in module.pointwise)
                    args = params + (x, module.gate_scale, module.gate_bias)
                    with torch.autocast(device, enabled=False):
                        y = module(x, mask, None, message_chunk=1)
                        actual = torch.autograd.grad(y, args, upstream)
                        with patch(selector, side_effect=lambda q,d,s,w,o,e: torch.zeros_like(e)):
                            prior_y = module(x, mask, None, message_chunk=1)
                            prior = torch.autograd.grad(prior_y, args, upstream)
                    torch.testing.assert_close(y, prior_y, rtol=0., atol=0.)
                    expected = torch.tensor([2.**102, 2.**127-2.**103], device=device)
                    old_expected = torch.tensor([2.**103, 2.**127], device=device)
                    torch.testing.assert_close(actual[-3][0,0],
                        torch.cat((expected, -expected)), rtol=0., atol=0.)
                    torch.testing.assert_close(prior[-3][0,0],
                        torch.cat((old_expected, -old_expected)), rtol=0., atol=0.)
                    self.assertTrue((y[~mask] == 0.).all())
                    self.assertTrue((actual[-3][~mask] == 0.).all())
                    if shared:
                        torch.testing.assert_close(actual[0], torch.zeros_like(expected),
                                                   rtol=0., atol=0.)
                    else:
                        for got, want in zip(actual[:2], (expected, -expected)):
                            torch.testing.assert_close(got, want, rtol=0., atol=0.)
                    for lhs, rhs in zip(actual[-2:], prior[-2:]):
                        torch.testing.assert_close(lhs, rhs, rtol=0., atol=0.)

    def test_gate_feature_vjp_final_upper_range(self):
        """EC-253: a normal local VJP can falsely overflow at the final feature."""
        from fractions import Fraction
        from rgformer.components import _complementary_gate_logit_vjp
        from rgformer._softmax_contraction import (
            _gate_feature_upper_range_rows, joint_cross_pool_fusion_feature_vjp,
            repair_geometry_ema_gate_feature_vjp)
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        u = -2.**104 * (1. - 2.**-23)
        v = -2.**-101 * (1. + 2.**-23)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Each row has one valid token, three channels, and a padding token.
            # Both factors of h=2*(1-2**-46) are normal FP32. Only the
            # *completed* feature VJP is near overflow, not the local VJP.
            a = torch.zeros((1, 10, 3, 2), device=device).transpose(-2, -1)
            z, g = torch.zeros_like(a), torch.zeros_like(a)
            x = torch.zeros((1, 10, 2), device=device)
            valid = torch.ones_like(x, dtype=torch.bool)
            valid[..., 1] = False
            p = torch.zeros((1, 10, 3), device=device)
            p[..., 0] = 1.
            q = p.clone()
            scale = torch.full((1, 10, 1), 2.**127, device=device)
            for group in range(10):
                z[0, group, 0, 0] = v
                g[0, group, 0, 0] = u
            g[0, 1, 0, 0] = -u          # negative false overflow
            # Exact final overflow midpoint must remain Inf.
            z[0, 2:4, 0, 0] = -2.**-101
            g[0, 2, 0, 0] = -2.**104
            g[0, 3, 0, 0] = 2.**104
            # Key zero has no direct opposite-pool term. The private mean
            # transports normal h to its high-range lane, where the same
            # early rounding would otherwise cause false overflow.
            p[0, 4] = torch.tensor([.5, .5, 0.], device=device)
            q[0, 4] = torch.tensor([0., 0., 1.], device=device)
            a[0, 4, 0, 0], z[0, 4, 0, 0] = -v, 0.
            z[0, 4, 0, 1] = -4.
            scale[0, 5] = 0.
            z[0, 6, 0, 0] = float("inf")   # real nonfinite source
            a[0, 7, 1, 0], g[0, 7, 1, 0] = 1., 1.  # active invalid source
            scale[0, 8] = 2.**120          # smaller ordinary finite output
            # The reverse direction matters too: h rounds DOWN to 2,
            # so the old final VJP is finite max while the true one
            # overflows. Never silently clip a genuine nonfinite result.
            z[0, 9, 0, 0] = -2.**-101 * (1. - 2.**-24)
            g[0, 9, 0, 0] = -2.**104 * (1. + 2.**-23)
            c = torch.full((1, 10, 1, 2), .5, device=device)
            messages = z.transpose(-2, -1)
            dl = _complementary_gate_logit_vjp(x, a, z, g, valid)
            torch.testing.assert_close(dl[0, :5, 0],
                                       torch.tensor([2., -2., 2., -2., 2.], device=device),
                                       rtol=0., atol=0.)
            ordinary = joint_cross_pool_fusion_feature_vjp(
                p, q, messages, dl, g.transpose(-2, -1), c, valid, gate_scale=scale)
            with patch("rgformer._softmax_contraction._gate_feature_upper_range_rows",
                       side_effect=lambda p,q,n,v,o,e: torch.zeros_like(e)):
                legacy = repair_geometry_ema_gate_feature_vjp(
                    ordinary, p, q, messages, dl, x, a, z, g, c, valid, scale)
            actual = repair_geometry_ema_gate_feature_vjp(
                ordinary, p, q, messages, dl, x, a, z, g, c, valid, scale)
            self.assertEqual(dl[0,9,0].item(),2.)
            for group in (0,1,2,3,4,9):
                h = sum((F(float(u0))*(F(float(v0))-F(float(w0)))
                         for u0,v0,w0 in zip(g[0,group,0],z[0,group,0],a[0,group,0])),
                        Fraction()) / 4
                pp = [F(float(value)) for value in p[0,group]]
                qq = [F(float(value)) for value in q[0,group]]
                dots = [F(float(messages[0,group,k,0])) * h for k in range(3)]
                mass, moment = sum(pp), sum(pr*d for pr,d in zip(pp,dots))
                ss = F(float(scale[0,group,0]))
                for k in range(3):
                    expected = (ss*pp[k]*(mass*dots[k]-moment)
                                + ss*qq[k]*h + F(float(g[0,group,0,k]))/2)
                    value = actual[0,group,k,0]
                    if expected == 0:
                        self.assertEqual(value.item(),0.)
                    else:
                        self.assertEqual(value.contiguous().view(torch.int32).item(),
                                         _rational_reference_bits(expected))
                self.assertTrue((actual[0,group,:,1] == 0.).all())
            maximum = torch.finfo(torch.float32).max
            self.assertTrue(torch.isposinf(legacy[0,0,0,0]))
            self.assertTrue(torch.isneginf(legacy[0,1,0,0]))
            self.assertTrue(torch.isposinf(legacy[0,4,0,0]))
            self.assertEqual(actual[0,0,0,0].item(), maximum)
            self.assertEqual(actual[0,1,0,0].item(), -maximum)
            self.assertTrue(torch.isposinf(actual[0,2,0,0]))
            self.assertTrue(torch.isneginf(actual[0,3,0,0]))
            self.assertEqual(actual[0,4,0,0].item(), maximum)
            self.assertEqual(legacy[0,9,0,0].item(), maximum)
            self.assertTrue(torch.isposinf(actual[0,9,0,0]))
            torch.testing.assert_close(actual[:,5:9],legacy[:,5:9],
                                       rtol=0.,atol=0.,equal_nan=True)

            # Direct-only output with no p/q support on the affected lane
            # and padding do not trigger a pointless exact reconstruction.
            support = torch.tensor([[[1., 0.]]], device=device)
            values = torch.tensor([[[[0., float("inf")], [maximum, 0.]]]],
                                  device=device)
            eligible = torch.ones((1,1),dtype=torch.bool,device=device)
            normal = torch.tensor([[[True,False]]],device=device)
            self.assertFalse(_gate_feature_upper_range_rows(
                support,support,normal,normal,values,eligible).item())

    def test_gate_feature_vjp_final_upper_range_real_geometry_ema(self):
        """EC-253: finite FP32 pointwise bias VJP, true sharing preserved."""
        u = -2.**104 * (1. - 2.**-23)
        v = -2.**-101 * (1. + 2.**-23)
        scale = 2.**127
        maximum = torch.finfo(torch.float32).max
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for shared in (False, True):
                with self.subTest(device=device, shared=shared):
                    module = self._zero_depth_ema(
                        2,2,shared,scale,torch.zeros(1)).to(device).eval()
                    with torch.no_grad():
                        module.gate_bias.fill_(-scale*v)
                    mask = torch.tensor([[True,False],[False,False]],device=device)
                    x = torch.full((2,2,2),float("nan"),device=device)
                    x[0,0] = v
                    x.requires_grad_()
                    upstream = torch.zeros_like(x)
                    # Opposite gradients in the two groups. Independent
                    # biases reach +/- max; shared bias cancels to zero.
                    upstream[0,0] = torch.tensor([u,-u],device=device)
                    params = tuple(layer.last.bias for layer in module.pointwise)
                    args = params+(x,module.gate_scale,module.gate_bias)
                    with torch.autocast(device,enabled=False):
                        y = module(x,mask,None,message_chunk=1)
                        actual = torch.autograd.grad(y,args,upstream)
                        with patch("rgformer._softmax_contraction._gate_feature_upper_range_rows",
                                   side_effect=lambda p,q,n,v,o,e:torch.zeros_like(e)):
                            old_y = module(x,mask,None,message_chunk=1)
                            prior = torch.autograd.grad(old_y,args,upstream)
                    torch.testing.assert_close(y,old_y,rtol=0.,atol=0.)
                    self.assertTrue((y[~mask] == 0.).all())
                    if shared:
                        self.assertTrue(torch.isnan(prior[0]).all())
                        self.assertEqual(actual[0].item(),0.)
                    else:
                        self.assertTrue(torch.isposinf(prior[0]).all())
                        self.assertTrue(torch.isneginf(prior[1]).all())
                        self.assertEqual(actual[0].item(),maximum)
                        self.assertEqual(actual[1].item(),-maximum)
                    torch.testing.assert_close(actual[-3][0,0],
                        torch.tensor([maximum,-maximum],device=device),rtol=0.,atol=0.)
                    self.assertTrue((actual[-3][~mask] == 0.).all())
                    for lhs,rhs in zip(actual[-2:],prior[-2:]):
                        torch.testing.assert_close(lhs,rhs,rtol=0.,atol=0.)

    def test_gate_feature_vjp_private_mean_competition(self):
        """EC-252: normal dlogit low words survive private-mean-only cancellation."""
        from fractions import Fraction
        from rgformer.components import _complementary_gate_logit_vjp
        from rgformer._softmax_contraction import (
            _gate_mean_cancellation_rows, joint_cross_pool_fusion_feature_vjp,
            repair_geometry_ema_gate_feature_vjp)
        from tests.geometry_convolution import _rational_reference_bits

        F = Fraction.from_float
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Transposed storage, two valid tokens, a padding token and
            # independent group rows. All logits are zero (slope 1/4).
            a = torch.zeros((1,9,2,3),device=device).transpose(-2,-1)
            z, g = torch.zeros_like(a), torch.zeros_like(a)
            x = torch.zeros((1,9,3),device=device)
            mask = torch.ones_like(x,dtype=torch.bool)
            mask[...,2] = False
            scale = torch.tensor([1.,-2.,2.**-100,2.**100,1.,0.,1.,1.,1.],
                                 device=device).reshape(1,9,1)
            p = torch.full((1,9,2),.5,device=device)
            q = torch.zeros_like(p)
            q[...,1] = 1.
            p[0,1,1] = .5 + 2.**-24  # actual stored mass, not assumed one
            p[0,3] = torch.tensor([2.**-126,1.],device=device)
            p[0,4] = torch.tensor([0.,1.],device=device)
            for group in (0,3,4,5,6,7,8):
                z[0,group,:2] = torch.tensor([1.,256.],device=device)
                g[0,group,0] = torch.tensor([2.**-24,2.**-6],device=device)
                g[0,group,1,1] = -2.**-6
            # Both nonzero rounded D_i are 2560. Their competition,
            # not a zero individual token dot, loses the real low word.
            z[0,1,:2] = torch.tensor([[256.,1024.],[768.,512.]],device=device)
            g[0,1,:2] = torch.tensor([[2.**-32,2.**-8],[0.,3.*2.**-7]],device=device)
            # Finite key extrema with a range wider than FP32; dlogit
            # is normal and the exact mean residual after scale is finite.
            z[0,2,:2] = torch.tensor([-2.**127,2.**127],device=device)
            g[0,2,:2] = torch.tensor([[-2.**-125,2.**-101],[0.,-2.**-101]],
                                    device=device)
            z[0,6,2,0],g[0,6,2,0] = 1.,1.  # active invalid source
            z[0,7,0,0] = float("inf")       # genuinely nonfinite source
            # A common message across all supported keys cannot have
            # an internal Softmax competition, irrespective of dlogit.
            z[0,8,:2,0] = z[0,8,:2,1]
            g[0,8,0,0] = 2.**-32
            dl = _complementary_gate_logit_vjp(x,a,z,g,mask)
            for group, expected in ((0,[1.,-1.]),(1,[1.,3.]),
                                    (2,[2.**24,-2.**24]),(3,[1.,-1.])):
                torch.testing.assert_close(dl[0,group,:2],
                    torch.tensor(expected,device=device),rtol=0.,atol=0.)
            c = torch.full((1,9,1,3),.5,device=device)
            messages = z.transpose(-2,-1)
            ordinary = joint_cross_pool_fusion_feature_vjp(
                p,q,messages,dl,g.transpose(-2,-1),c,mask,gate_scale=scale)
            # Reproduce EC-251, before the internal-competition and
            # later lower-range selectors could recover these zero lanes.
            with patch("rgformer._softmax_contraction._gate_mean_cancellation_rows",
                       side_effect=lambda p,m,d,s,v,o,e:torch.zeros_like(e)), \
                 patch("rgformer._softmax_contraction._gate_feature_lower_range_rows",
                       side_effect=lambda p,q,m,n,v,o,e:torch.zeros_like(e)):
                legacy = repair_geometry_ema_gate_feature_vjp(
                    ordinary,p,q,messages,dl,x,a,z,g,c,mask,scale)
            actual = repair_geometry_ema_gate_feature_vjp(
                ordinary,p,q,messages,dl,x,a,z,g,c,mask,scale)

            for group in range(4):
                self.assertEqual(legacy[0,group,0,1].item(),0.)
                self.assertNotEqual(actual[0,group,0,1].item(),0.)
                h = [sum((F(float(u))*(F(float(v))-F(float(w)))
                          for u,v,w in zip(g[0,group,t],z[0,group,t],a[0,group,t])),
                         Fraction())/4 for t in range(2)]
                pp = [F(float(v)) for v in p[0,group]]
                qq = [F(float(v)) for v in q[0,group]]
                dots = [sum((F(float(messages[0,group,k,t]))*h[t]
                             for t in range(2)),Fraction()) for k in range(2)]
                mass = sum(pp)
                moment = sum(u*v for u,v in zip(pp,dots))
                s = F(float(scale[0,group,0]))
                for k in range(2):
                    for t in range(2):
                        expected = (s*pp[k]*(mass*dots[k]-moment)/2
                                    + s*qq[k]*h[t] + F(float(g[0,group,t,k]))/2)
                        value = actual[0,group,k,t]
                        if expected == 0:
                            self.assertEqual(value.item(),0.)
                        else:
                            self.assertEqual(value.contiguous().view(torch.int32).item(),
                                             _rational_reference_bits(expected))
                self.assertTrue((actual[0,group,:,2]==0.).all())
            self.assertEqual(actual[0,0,0,1].item(),-255.*2.**-29)
            self.assertEqual(actual[0,2,0,1].item(),-2.**25)
            # One-hot probability, zero scale, active invalid, genuine
            # nonfinite and common-mode rows retain the existing path.
            torch.testing.assert_close(actual[:,4:],legacy[:,4:],
                                       rtol=0.,atol=0.,equal_nan=True)
            eligible = torch.tensor([[True,True,True,True,True,False,False,False,True]],
                                    device=device)
            selected = _gate_mean_cancellation_rows(
                p,messages,dl,scale.squeeze(-1),mask,ordinary,eligible)
            self.assertEqual(selected.tolist(),[[True,True,True,True,False,False,False,False,False]])

    def test_gate_feature_vjp_private_mean_competition_real_geometry_ema(self):
        """EC-252: true private zero-softmax lane changes pointwise parameter VJP."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False]+([True] if device=="cpu" or
                             torch.cuda.is_bf16_supported() else [])
            for shared in (False,True):
                for amp in modes:
                    with self.subTest(device=device,shared=shared,bf16=amp):
                        module = self._zero_depth_ema(
                            4,2,shared,1.,torch.zeros(2)).to(device).eval()
                        with torch.no_grad():
                            module.gate_bias.fill_(-128.5)
                        mask = torch.tensor([[True,True,False],[False,False,False]],
                                            device=device)
                        x = torch.full((2,3,4),float("nan"),device=device)
                        x[0,:2] = torch.tensor([1.,256.,1.,256.],device=device)
                        x.requires_grad_()
                        upstream = torch.zeros_like(x)
                        sign = 1. if shared else -1.
                        upstream[0,0] = torch.tensor(
                            [2.**-24,2.**-6,sign*2.**-24,sign*2.**-6],device=device)
                        upstream[0,1,1],upstream[0,1,3] = -2.**-6,-sign*2.**-6
                        params = tuple(layer.last.bias for layer in module.pointwise)
                        args = params+(x,module.gate_scale,module.gate_bias)
                        # A=0, Z=[1,256] at both valid tokens, so p=[.5,.5],
                        # q=[0,1] and each gate logit is zero. The stored
                        # h_0=1+2**-26 rounds to 1, h_1=-1. Key zero has
                        # no opposite-pool direct term; at token 1 it
                        # has no direct fusion term either.
                        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp,
                                            cache_enabled=False):
                            y = module(x,mask,None,message_chunk=1)
                            new = torch.autograd.grad(y,args,upstream.to(y.dtype))
                            with patch(
                                "rgformer._softmax_contraction._gate_mean_cancellation_rows",
                                side_effect=lambda p,m,d,s,v,o,e:torch.zeros_like(e)), patch(
                                "rgformer._softmax_contraction._gate_feature_lower_range_rows",
                                side_effect=lambda p,q,m,n,v,o,e:torch.zeros_like(e)):
                                prior_y = module(x,mask,None,message_chunk=1)
                                old = torch.autograd.grad(prior_y,args,upstream.to(prior_y.dtype))
                        torch.testing.assert_close(y,prior_y,rtol=0.,atol=0.)
                        self.assertTrue((y[~mask]==0.).all())
                        for k in range(len(params)):
                            factor = 2. if shared else (sign if k else 1.)
                            # Two exact representable A-gradient terms
                            # -239*2**-29 and -255*2**-29, also BF16-exact.
                            self.assertEqual(new[k][0].item(),factor*(-494.*2.**-29))
                            self.assertEqual(old[k][0].item(),factor*2.**-25)
                            # Channel one passes through an intentional
                            # BF16 feature boundary, which can round off
                            # the tiny mean residual before the bias sum.
                            self.assertEqual(new[k][1].item(),0. if amp else factor*2.**-20)
                        for lhs,rhs in zip(new[-3:],old[-3:]):
                            torch.testing.assert_close(lhs,rhs,rtol=0.,atol=0.)

    def test_normal_gate_feature_vjp_cancellation_real_geometry_ema(self):
        """EC-251: real shared/independent EMA branches retain normal low words."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False]+([True] if device=="cpu" or
                             torch.cuda.is_bf16_supported() else [])
            for shared in (False,True):
                for amp in modes:
                    with self.subTest(device=device,shared=shared,bf16=amp):
                        module = self._zero_depth_ema(
                            4,2,shared,-4.,torch.zeros(2)).to(device).eval()
                        with torch.no_grad():
                            module.gate_bias.fill_(4.)
                        mask = torch.tensor([[True,False],[False,False]],device=device)
                        x = torch.full((2,2,4),float("nan"),device=device)
                        x[0,0] = 1.
                        x.requires_grad_()
                        upstream = torch.zeros_like(x)
                        sign = 1. if shared else -1.
                        upstream[0,0] = torch.tensor(
                            [1.,2.**-25,sign,sign*2.**-25],device=device)
                        params = tuple(layer.last.bias for layer in module.pointwise)
                        args = params+(x,module.gate_scale,module.gate_bias)
                        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp,
                                            cache_enabled=False):
                            y = module(x,mask,None,message_chunk=1)
                            new = torch.autograd.grad(y,args,upstream.to(y.dtype))
                            # Reconstruct the actual EC-250 selector for
                            # this normal-only case: it never repairs.
                            with patch(
                                "rgformer.geometry_ema.repair_geometry_ema_gate_feature_vjp",
                                side_effect=lambda ordinary,*args:ordinary):
                                prior_y = module(x,mask,None,message_chunk=1)
                                old = torch.autograd.grad(prior_y,args,upstream.to(prior_y.dtype))
                        torch.testing.assert_close(y,prior_y,rtol=0.,atol=0.)
                        expected = torch.tensor([-2.**-26,-.5],device=device)
                        expected_x = torch.zeros_like(x)
                        expected_x[0,0] = torch.cat((expected,sign*expected))
                        torch.testing.assert_close(new[-3],expected_x,rtol=0.,atol=0.)
                        self.assertEqual(old[-3][0,0,0].item(),0.)
                        self.assertEqual(old[-3][0,0,2].item(),0.)
                        for k in range(len(params)):
                            target = expected*(2. if shared else (sign if k else 1.))
                            torch.testing.assert_close(new[k],target,rtol=0.,atol=0.)
                            self.assertEqual(old[k][0].item(),0.)
                        for lhs,rhs in zip(new[-2:],old[-2:]):
                            torch.testing.assert_close(lhs,rhs,rtol=0.,atol=0.)

                        # A one-channel FP32 product's normal low word
                        # (rather than a cross-channel sum) also survives.
                        if not amp:
                            eps = 2.**-23
                            module = self._zero_depth_ema(
                                2,2,shared,-2.*(1.-eps),torch.zeros(1)).to(device).eval()
                            with torch.no_grad():
                                module.gate_bias.fill_(2.)
                            x = torch.full((1,1,2),1.+eps,device=device,requires_grad=True)
                            y = module(x,torch.ones((1,1),device=device,dtype=torch.bool),
                                       None,message_chunk=1)
                            dx, = torch.autograd.grad(y,x,torch.full_like(y,1.-eps))
                            torch.testing.assert_close(
                                dx,torch.full_like(dx,(1.-eps)*2.**-47),rtol=0.,atol=0.)

    def test_unrounded_gate_feature_vjp_real_geometry_ema(self):
        """EC-250: real A/Z gradients across a rounded-zero or Inf dlogit."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False]+([True] if device=="cpu" or
                             torch.cuda.is_bf16_supported() else [])
            for shared in (False,True):
                for amp in modes:
                    for case in ("underflow","overflow"):
                        with self.subTest(device=device,shared=shared,bf16=amp,case=case):
                            if case=="underflow":
                                scale,z,g,bias,target = (
                                    2.**120,2.**-80,2.**-69,-2.**40,2.**-31)
                            else:
                                scale,z,g,bias,target = (
                                    2.**-100,2.**100,2.**40,-1.,3.*2.**38)
                            module = self._zero_depth_ema(
                                2,2,shared,scale,torch.zeros(1)).to(device).eval()
                            with torch.no_grad():
                                module.gate_bias.fill_(bias)
                            mask = torch.tensor([[True,False],[False,False]],device=device)
                            x = torch.full((2,2,2),float("nan"),device=device)
                            x[0,0] = z
                            x.requires_grad_()
                            upstream = torch.zeros_like(x)
                            upstream[0,0] = torch.tensor([g,g if shared else -g],
                                                        device=device)
                            params = tuple(layer.last.bias for layer in module.pointwise)
                            args = params+(x,module.gate_scale,module.gate_bias)
                            with torch.autocast(device,dtype=torch.bfloat16,enabled=amp,
                                                cache_enabled=False):
                                y = module(x,mask,None,message_chunk=1)
                                new = torch.autograd.grad(y,args,upstream.to(y.dtype))
                                # Counterfactual: disable only EC-250, keep
                                # the exact same real module and EC-249.
                                with patch(
                                    "rgformer.geometry_ema.repair_geometry_ema_gate_feature_vjp",
                                    side_effect=lambda ordinary,*args:ordinary):
                                    old_y = module(x,mask,None,message_chunk=1)
                                    old = torch.autograd.grad(old_y,args,upstream.to(old_y.dtype))
                            torch.testing.assert_close(y,old_y,rtol=0.,atol=0.)
                            self.assertTrue((y[~mask]==0.).all())
                            for k in range(len(params)):
                                expected = torch.full_like(new[k],
                                    2.*target if shared else (-target if k else target))
                                torch.testing.assert_close(new[k],expected,rtol=0.,atol=0.)
                                if case=="overflow":
                                    self.assertTrue(torch.isnan(old[k]).all())
                                else:
                                    prior = g if shared else (-g/2. if k else g/2.)
                                    torch.testing.assert_close(old[k],torch.full_like(old[k],prior),
                                                               rtol=0.,atol=0.)
                            expected_x = torch.zeros_like(x)
                            expected_x[0,0] = torch.tensor(
                                [target,target if shared else -target],device=device)
                            torch.testing.assert_close(new[-3],expected_x,rtol=0.,atol=0.)
                            # Parameter gradients belong to EC-249, not this repair.
                            for lhs,rhs in zip(new[-2:],old[-2:]):
                                torch.testing.assert_close(lhs,rhs,rtol=0.,atol=0.,
                                                           equal_nan=True)

    def test_gate_parameter_vjp_real_geometry_ema(self):
        """EC-249: actual shared/independent group parameters, FP32/BF16."""
        from fractions import Fraction
        from rgformer.components import _gate_affine_broadcast_vjp
        from tests.geometry_convolution import _rational_reference_bits

        def legacy(dl,logits,a,z,g,score,valid,scale_shape,bias_shape,*,
                   need_scale,need_bias):
            ds = (_gate_affine_broadcast_vjp((dl*score).sum_to_size(scale_shape),
                                           dl,score,scale_shape,valid)
                  if need_scale else None)
            db = (_gate_affine_broadcast_vjp(dl.sum_to_size(bias_shape),
                                           dl,None,bias_shape,valid)
                  if need_bias else None)
            return ds,db

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False]+([True] if device=="cpu" or
                             torch.cuda.is_bf16_supported() else [])
            for shared in (True,False):
                for amp in modes:
                    for case in ("tail","tiny_sum","overflow_sum"):
                        with self.subTest(device=device,shared=shared,bf16=amp,case=case):
                            module = self._zero_depth_ema(
                                2,2,shared,0.,torch.zeros(1)).to(device).eval()
                            # The parameter-only case must use the same
                            # production repair when the feature paths freeze.
                            if case=="overflow_sum":
                                module.pointwise.requires_grad_(False)
                            valid = torch.tensor([[1,1,1,1,0],[0,0,0,0,0]],
                                                 device=device,dtype=torch.bool)
                            x = torch.full((2,5,2),float("nan"),device=device)
                            g = torch.zeros_like(x)
                            with torch.no_grad():
                                if case=="tail":
                                    module.gate_bias.copy_(torch.tensor([160.,-161.],device=device))
                                    x[0,:4] = 2.**110
                                    g[0,0] = torch.tensor([2.**-100,-2.**-100],device=device)
                                    h = torch.exp(torch.tensor(-80.,device=device))
                                    f0 = h/(1.+h*h)
                                    f1 = torch.exp(torch.tensor(-161./4.,device=device))
                                    expected_s = [Fraction.from_float(f0.item())**2*2**120,
                                                  -Fraction.from_float(f1.item())**4*2**120]
                                    expected_b = [Fraction(),Fraction()]
                                elif case=="tiny_sum":
                                    x[0,:4] = 2.**-68
                                    g[0,:4] = torch.tensor([2.**-80,-2.**-80],device=device)
                                    expected_s = [Fraction(),Fraction()]
                                    expected_b = [Fraction(1,2**148),-Fraction(1,2**148)]
                                else:
                                    x[0,:4] = torch.tensor(
                                        [[2.**100,2.**100],[2.**100,2.**100],[1.,1.],[0.,0.]],
                                        device=device)
                                    g[0,:3] = torch.tensor(
                                        [[2.**40,-2.**40],[-2.**40,2.**40],[4.,-4.]],
                                        device=device)
                                    expected_s = expected_b = [Fraction(1),Fraction(-1)]
                            params=(module.gate_scale,module.gate_bias)
                            with torch.autocast(device,dtype=torch.bfloat16,enabled=amp,
                                                cache_enabled=False):
                                y=module(x,valid,None,message_chunk=2)
                                grads=torch.autograd.grad(y,params,g.to(y.dtype))
                                if case=="overflow_sum":
                                    # EC-248 bypassed the composite VJP
                                    # when neither feature required grad.
                                    old_path = patch(
                                        "rgformer.geometry_ema._attach_geometry_ema_fused_feature_vjp",
                                        side_effect=lambda fused,*args:fused)
                                else:
                                    old_path = patch(
                                        "rgformer.geometry_ema._geometry_ema_gate_parameter_vjp",
                                        side_effect=legacy)
                                with old_path:
                                    old_y=module(x,valid,None,message_chunk=2)
                                    old=torch.autograd.grad(old_y,params,g.to(old_y.dtype))
                            torch.testing.assert_close(y,old_y,rtol=0,atol=0)
                            self.assertTrue((y[~valid]==0).all())
                            for value,reference in zip(grads,(expected_s,expected_b)):
                                bits=value.contiguous().view(torch.int32).cpu().tolist()
                                # Zero sign is irrelevant for an exact zero;
                                # nonzero/subnormal values use exact bits.
                                for bit,ref in zip(bits,reference):
                                    if ref==0:
                                        self.assertEqual(bit & 0x7fffffff,0)
                                    else:
                                        self.assertEqual(bit,_rational_reference_bits(ref))
                            if case=="tail":
                                self.assertTrue((old[0]==0).all())
                            elif case=="tiny_sum":
                                self.assertTrue((old[1]==0).all())
                            else:
                                self.assertTrue(torch.isnan(old[0]).all())
                                self.assertTrue(torch.isnan(old[1]).all())

    def test_cross_pool_affine_feature_vjp_real_geometry_ema(self):
        """EC-248: real learned scale overflows only its intermediate VJP."""
        import rgformer.geometry_ema as gm
        real = gm.joint_cross_pool_fusion_feature_vjp

        def legacy(p,q,m,g,fg,c,valid,*,gate_scale=None):
            # Same EC-247 production graph with its original rounded
            # score-gradient edge restored, no altered module parameters.
            return real(p,q,m,g*gate_scale,fg,c,valid)

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False]+([True] if device=="cpu" or
                             torch.cuda.is_bf16_supported() else [])
            for shared in (False,True):
                module = self._zero_depth_ema(
                    4,2,shared,2.**100,torch.zeros(2)).to(device).eval()
                with torch.no_grad():
                    module.gate_bias.fill_(-2.**30)
                valid = torch.tensor([[True,False],[False,False]],device=device)
                x = torch.full((2,2,4),float("nan"),device=device)
                x[0,0] = 2.**-70
                x.requires_grad_()
                g = torch.zeros_like(x)
                g[0,0,:2] = 2.**99
                if not shared:
                    g[0,0,2:] = -2.**99
                args = tuple(layer.last.bias for layer in module.pointwise)+(
                    x,module.gate_scale,module.gate_bias)
                for amp in modes:
                    with self.subTest(device=device,shared=shared,bf16=amp), \
                         torch.autocast(device,dtype=torch.bfloat16,enabled=amp,
                                        cache_enabled=False):
                        y = module(x,valid,None,message_chunk=1)
                        new = torch.autograd.grad(y,args,g)
                        # EC-253 would independently rescue the NaN
                        # manufactured by the deliberately regressed
                        # EC-247 path. Disable only that newer selector
                        # in the historical counterfactual, never in
                        # the production result above.
                        with patch("rgformer.geometry_ema.joint_cross_pool_fusion_feature_vjp",
                                   side_effect=legacy), patch(
                                   "rgformer._softmax_contraction._gate_feature_upper_range_rows",
                                   side_effect=lambda p,q,n,v,o,e:torch.zeros_like(e)):
                            old_y = module(x,valid,None,message_chunk=1)
                            old = torch.autograd.grad(old_y,args,g)
                        torch.testing.assert_close(y,old_y,rtol=0.,atol=0.)
                        for k in range(len(module.pointwise)):
                            target = torch.full((2,),(-1 if k else 1)*2.**127,
                                                device=device)
                            torch.testing.assert_close(new[k],target,rtol=0.,atol=0.)
                            self.assertTrue(torch.isnan(old[k]).all())
                        target_x = torch.zeros_like(x)
                        target_x[0,0,:2] = 2.**127
                        if not shared:
                            target_x[0,0,2:] = -2.**127
                        torch.testing.assert_close(new[-3],target_x,rtol=0.,atol=0.)
                        torch.testing.assert_close(new[-2],old[-2],rtol=0.,atol=0.)
                        torch.testing.assert_close(new[-1],old[-1],rtol=0.,atol=0.)
                        self.assertTrue((y[~valid]==0.).all())

    def test_cross_pool_fusion_feature_vjp_ordinary_higher_order(self):
        """EC-247: keep live second and mixed derivatives of the real EMA."""
        import rgformer.geometry_ema as gm

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for shared in (True, False):
                module = self._zero_depth_ema(
                    4, 2, shared, 1., torch.tensor([.25, -.1])
                ).to(device).eval()
                with torch.no_grad():
                    for layer in module.pointwise:
                        layer.last.weight.copy_(torch.tensor(
                            [[.35, -.2], [.15, .3]], device=device))
                    module.out.weight.copy_(torch.tensor(
                        [[.7,.1,0.,-.2], [.2,.8,.1,0.],
                         [0.,-.2,.6,.3], [.15,0.,.2,.5]], device=device))
                x = torch.tensor([
                    [[.2,-.4,.7,-.5], [.1,.6,-.2,.3], [float("nan")]*4],
                    [[-.2,.5,-.4,.8], [float("nan")]*4,
                     [float("nan")]*4]], device=device,
                    requires_grad=True)
                mask = torch.tensor([[1,1,0],[1,0,0]],
                                    device=device, dtype=torch.bool)
                upstream = torch.tensor([
                    [[.2,-.4,.15,.7], [.6,-.9,.2,1.], [0.]*4],
                    [[.5,-.6,.1,-.2], [0.]*4, [0.]*4]], device=device)
                direction = torch.tensor([
                    [[.05,.02,-.07,.04], [.03,-.01,.08,.06], [0.]*4],
                    [[.04,-.02,.03,-.05], [0.]*4, [0.]*4]], device=device)

                def evaluate(old):
                    if old:
                        with patch(
                            "rgformer.geometry_ema._attach_geometry_ema_fused_feature_vjp",
                            side_effect=lambda fused,*args:fused):
                            output = module(x, mask, None, message_chunk=2)
                    else:
                        output = module(x, mask, None, message_chunk=2)
                    params = (x, module.gate_scale, module.gate_bias)
                    direct = torch.autograd.grad(
                        output, params, upstream, create_graph=True,
                        retain_graph=True)
                    hessian = torch.autograd.grad(
                        (direct[0]*direction).sum(), x,
                        retain_graph=True)[0]
                    mixed = torch.autograd.grad(
                        direct[1].sum()+direct[2].sum(), x)[0]
                    return output, direct, hessian, mixed

                with self.subTest(device=device, shared=shared):
                    actual = evaluate(False)
                    baseline = evaluate(True)
                    torch.testing.assert_close(actual[0],baseline[0],
                                               rtol=0.,atol=0.)
                    for got,ref in zip(actual[1],baseline[1]):
                        torch.testing.assert_close(got,ref,rtol=1e-5,atol=2e-6)
                    for got,ref in zip(actual[2:],baseline[2:]):
                        torch.testing.assert_close(got,ref,rtol=3e-5,atol=3e-6)
                    self.assertTrue((actual[0][~mask] == 0.).all())
                    self.assertTrue((actual[1][0][~mask] == 0.).all())
                    self.assertTrue((actual[2][~mask] == 0.).all())
                    self.assertTrue((actual[3][~mask] == 0.).all())

    def test_cross_pool_logit_vjp_stored_products(self):
        """EC-245: token dot and private channel Softmax reverse share one rounding."""
        from fractions import Fraction
        from rgformer.components import fp32_softmax, fp32_weighted_sum
        from rgformer._softmax_contraction import attach_geometry_cross_pool_vjp
        from tests.geometry_convolution import _rational_reference_bits

        h, w, tiny = 2.**30, 2.**80, 2.**-149
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                logits = torch.zeros(8, 2, device=device)
                logits[5] = torch.tensor([1000., -1000.], device=device)
                logits.requires_grad_()
                m = torch.tensor([
                    [[h, 1.], [h, 0.]],
                    [[w, -1.], [w, 0.]],
                    [[3*tiny, 0.], [0., 0.]],
                    [[w, 0.], [-w, 0.]],
                    [[h, 1.], [h, 0.]],
                    [[0., 0.], [w, 0.]],
                    [[float("inf"), 1.], [0., 0.]],
                    [[2., 3.], [-1., 2.]],
                ], device=device).transpose(-1, -2).contiguous().transpose(-1, -2)
                m.requires_grad_()
                g = torch.tensor([[1., 1.], [w, 1.], [1., 0.], [w, 0.],
                                  [1., 1.], [w, 1.], [1., 1.], [2., -1.]],
                                 device=device)
                valid = torch.ones_like(g, dtype=torch.bool)
                valid[4, 1] = False
                p = fp32_softmax(logits)
                other = torch.zeros_like(m)
                old = fp32_weighted_sum(p, m) + fp32_weighted_sum(p, other)
                actual = attach_geometry_cross_pool_vjp(
                    old, logits, p, m, logits, p, other, valid=valid)
                d_old, dm_old = torch.autograd.grad(old, (logits, m), g,
                                                     retain_graph=True)
                d, dm = torch.autograd.grad(actual, (logits, m), g)
                torch.testing.assert_close(dm, dm_old, rtol=0., atol=0.)
                torch.testing.assert_close(actual, old, rtol=0., atol=0.,
                                           equal_nan=True)
                for i in (0, 1, 2, 3, 5):
                    pp = list(map(Fraction, p[i].detach().cpu().tolist()))
                    dots = [sum((Fraction(a)*Fraction(b)
                                 for a, b in zip(row, g[i].cpu().tolist())),
                                Fraction(0))
                            for row in m[i].detach().cpu().tolist()]
                    total = sum((a*b for a, b in zip(pp, dots)), Fraction(0))
                    bits = [_rational_reference_bits(a*(sum(pp)*b-total))
                            for a, b in zip(pp, dots)]
                    self.assertEqual(d[i].detach().cpu().contiguous()
                                     .view(torch.int32).tolist(), bits)
                self.assertEqual(d_old[0].tolist(), [0., 0.])
                self.assertTrue(torch.isnan(d_old[1]).any())
                torch.testing.assert_close(d[4], d_old[4], rtol=0., atol=0.)
                torch.testing.assert_close(d[6:], d_old[6:], rtol=0., atol=0.,
                                           equal_nan=True)

                # Two actual private Softmax producers, normal local reverse
                # and its live higher-order graph, not an independent p input.
                a = torch.tensor([[.25, -.5]], device=device, requires_grad=True)
                b = torch.tensor([[-.1, .7]], device=device, requires_grad=True)
                ma = torch.tensor([[[1., 3.], [-2., 4.]]], device=device,
                                  requires_grad=True)
                mb = torch.tensor([[[2., -1.], [4., 5.]]], device=device,
                                  requires_grad=True)
                pa, pb = fp32_softmax(a), fp32_softmax(b)
                old = fp32_weighted_sum(pa, ma) + fp32_weighted_sum(pb, mb)
                actual = attach_geometry_cross_pool_vjp(old, a, pa, ma, b, pb, mb)
                args = (a, b, ma, mb)
                d0 = torch.autograd.grad(old.sum(), args, create_graph=True)
                d1 = torch.autograd.grad(actual.sum(), args, create_graph=True)
                for u, v in zip(d0, d1):
                    torch.testing.assert_close(u, v, rtol=0., atol=0.)
                for u, v in zip(torch.autograd.grad(sum(x.square().sum() for x in d0),
                                                    args, retain_graph=True),
                                torch.autograd.grad(sum(x.square().sum() for x in d1),
                                                    args)):
                    torch.testing.assert_close(u, v, rtol=1e-6, atol=1e-7)

                # 32769 tokens at two keys cross the 65536-product bank
                # budget; the tail residual is not rounded before Softmax.
                q = torch.zeros(1, 2, device=device, requires_grad=True)
                pq = fp32_softmax(q)
                wide = torch.zeros(1, 2, 32769, device=device)
                wide[:, :, 0] = h
                wide[:, 0, -1] = 1.
                old = fp32_weighted_sum(pq, wide)
                actual = attach_geometry_cross_pool_vjp(
                    old, q, pq, wide, q.detach(), pq.detach(),
                    torch.zeros_like(wide))
                d = torch.autograd.grad(actual.sum(), q)[0]
                torch.testing.assert_close(d, torch.tensor([[.25, -.25]], device=device),
                                           rtol=0., atol=0.)

    def test_cross_pool_logit_vjp_real_geometry_ema(self):
        """EC-245: both parameter banks and CPU BF16 reach the actual pool VJP."""
        import rgformer.geometry_ema as gm
        from rgformer._softmax_contraction import attach_geometry_cross_pool_vjp

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device == "cpu" or torch.cuda.is_bf16_supported() else [])
            for shared in (True, False):
                module = self._zero_depth_ema(4, 2, shared, 2.**-40,
                                              torch.zeros(2)).to(device).eval()
                mask = torch.tensor([[True, True, False], [False, False, False]],
                                    device=device)
                x = torch.full((2, 3, 4), float("nan"), device=device)
                x[0, 0] = 2.**30
                x[0, 1] = torch.tensor([1., 0., 1., 0.], device=device)
                x.requires_grad_()
                g = torch.zeros_like(x)
                g[0, 0, ::2] = 2.**12
                g[0, 1, ::2] = 2.**42
                real_mean = gm.masked_mean
                for amp in modes:
                    with self.subTest(device=device, shared=shared, bf16=amp), \
                            torch.autocast(device, dtype=torch.bfloat16, enabled=amp,
                                           cache_enabled=False):
                        outputs, pool_grads = [], []
                        for legacy in (True, False):
                            pooled = []

                            def capture_mean(*args, **kw):
                                result = real_mean(*args, **kw)
                                pooled.append(result)
                                return result

                            # EC-246 joins the mean and direct-feature reverse.
                            # Expose the narrower EC-245 logit boundary only for
                            # this existing regression on actual module values.
                            def expose_logits(score, pa, ma, pb, mb, **kw):
                                if legacy:
                                    return score
                                return attach_geometry_cross_pool_vjp(
                                    score, pooled[0], pa, ma,
                                    pooled[1], pb, mb, **kw)

                            # Expose the historical EC-245 logit edge:
                            # the production EC-247 feature merger owns the
                            # full reverse path and is bypassed only here.
                            with patch("rgformer.geometry_ema.masked_mean",
                                       side_effect=capture_mean), patch(
                                       "rgformer.geometry_ema.attach_geometry_cross_pool_feature_vjp",
                                       side_effect=expose_logits), patch(
                                       "rgformer.geometry_ema._attach_geometry_ema_fused_feature_vjp",
                                       side_effect=lambda fused,*args: fused):
                                y = module(x, mask, None, message_chunk=1)
                            d, dx = torch.autograd.grad(y, (pooled[0], x), g.to(y.dtype))
                            outputs.append(y)
                            pool_grads.append(d)
                            self.assertTrue(torch.isfinite(dx).all())
                            self.assertTrue((dx[~mask] == 0).all())
                            self.assertTrue((y[~mask] == 0).all())
                        torch.testing.assert_close(outputs[0], outputs[1],
                                                   rtol=0., atol=0.)
                        self.assertTrue((pool_grads[0] == 0).all())
                        expected = torch.tensor([[.25, -.25], [.25, -.25]],
                                                device=device)
                        torch.testing.assert_close(pool_grads[1][0], expected,
                                                   rtol=0., atol=0.)
                        self.assertTrue((pool_grads[1][1] == 0).all())


    def test_gate_affine_broadcast_vjp_real_geometry_ema(self):
        """EC-243: real learned group parameters, batch/token cancellation."""
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device == "cpu" or torch.cuda.is_bf16_supported() else [])
            for shared in (False,True):
                module = self._zero_depth_ema(2,2,shared,0.,torch.zeros(1)).to(device).eval()
                mask = torch.tensor([[True,True,True,False],[False,False,False,False]],
                                    device=device)
                x = torch.full((2,4,2),float("nan"),device=device)
                x[0,:3] = torch.tensor([[2.**80,2.**80],[1.,1.],[2.**80,2.**80]],device=device)
                x.requires_grad_()
                for amp in modes:
                    with self.subTest(device=device,shared=shared,bf16=amp), \
                            torch.autocast(device,dtype=torch.bfloat16,enabled=amp,cache_enabled=False):
                        actual = module(x,mask,None,message_chunk=1)
                        # Recreate the historical affine-only graph, not
                        # the EC-247 composite reverse path built on top.
                        with patch("rgformer.geometry_ema.fp32_gate_affine",
                                   side_effect=lambda s,g,b,**_: s*g+b), patch(
                                   "rgformer.geometry_ema._attach_geometry_ema_fused_feature_vjp",
                                   side_effect=lambda fused,*args:fused):
                            old = module(x,mask,None,message_chunk=1)
                        torch.testing.assert_close(actual,old,rtol=0,atol=0)
                        self.assertTrue((actual[~mask]==0).all())
                        g = torch.zeros_like(actual)
                        g[0,:3] = torch.tensor([[4.,-4.],[4.,-4.],[-4.,4.]],
                                              device=device,dtype=actual.dtype)
                        scale,bias,dx = torch.autograd.grad(actual,
                            (module.gate_scale,module.gate_bias,x),g)
                        old_scale,old_bias,old_dx = torch.autograd.grad(old,
                            (module.gate_scale,module.gate_bias,x),g)
                        expected = torch.tensor([1.,-1.],device=device)
                        torch.testing.assert_close(scale,expected,rtol=0,atol=0)
                        torch.testing.assert_close(bias,expected,rtol=0,atol=0)
                        self.assertTrue(torch.isnan(old_scale).all())
                        if device == "cpu":
                            self.assertTrue((old_bias==0).all())
                        torch.testing.assert_close(dx,old_dx,rtol=0,atol=0)
                        self.assertTrue(torch.isfinite(dx).all())
                        self.assertTrue((dx[~mask]==0).all())


    def test_gate_affine_exact_selected_primal_and_direction(self):
        """EC-240: actual stored affine terms, including pre-add overflow."""
        from fractions import Fraction
        from torch.autograd import forward_ad as ad
        from rgformer.components import fp32_gate_affine
        from tests.geometry_convolution import _rational_reference_bits

        e = 2.**-23
        t = 2.**-149
        q = 2.**46 + 2.**23
        rounded = 2.**46 + 2.**24
        hi = 2.**127
        # score, scale, bias, dscore, dscale, dbias.
        rows = [
            (1.+e, q, -rounded, 0., 0., 0.),
            (1., q, -q, 1.+e, -2.**46, -2.**24),
            (2., hi, -2.**104, 2., -hi, 1.),
            (2., hi, 0., 2., 0., 0.),
            (.5, .5, 0., t, t, 0.),
            (.5, t, t, 0., 0., 0.),
            (float("inf"), 0., 1., 1., 1., 1.),
            (1.+e, q, -rounded, 1., 1., 1.),
            (2., 3., 4., 1., 2., 3.),
            (1., 1., 0., float("inf"), -float("inf"), 0.),
            (2., hi, -2.**103, 1., 0., 0.),
            (.5, -t, -t, 0., 0., 0.),
        ]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            values = torch.tensor(rows, dtype=torch.float32, device=device)
            # Strided factor views, and a masked output lane whose original
            # (unrepaired) arithmetic is preserved.
            s, g, b, ds, dg, db = [values[:, k].reshape(2, 6) for k in range(6)]
            valid = torch.ones_like(s, dtype=torch.bool)
            valid.reshape(-1)[7] = False
            for grad_mode in (True, False):
                with self.subTest(device=device, grad=grad_mode), torch.set_grad_enabled(grad_mode):
                    a, scale, bias = [v.detach().requires_grad_(grad_mode) for v in (s, g, b)]
                    old_plain = a * scale + bias
                    plain = fp32_gate_affine(a, scale, bias, valid=valid)
                    with ad.dual_level():
                        args = tuple(ad.make_dual(x, dx) for x, dx in
                                     zip((a, scale, bias), (ds, dg, db)))
                        old = ad.unpack_dual(args[0]*args[1]+args[2])
                        actual = ad.unpack_dual(fp32_gate_affine(*args, valid=valid))
                        torch.testing.assert_close(actual.primal, plain, rtol=0, atol=0,
                                                   equal_nan=True)
                        pv = actual.primal.detach().contiguous().view(torch.int32).reshape(-1)
                        dv = actual.tangent.detach().contiguous().view(torch.int32).reshape(-1)
                        stored = values.cpu().tolist()
                        for i in (0, 1, 2, 3, 4, 5, 8, 10, 11):
                            x, y, z, dx, dy, dz = map(Fraction.from_float, stored[i])
                            self.assertEqual(pv[i].item(), _rational_reference_bits(x*y+z))
                            self.assertEqual(dv[i].item(), _rational_reference_bits(dx*y+x*dy+dz))
                        self.assertEqual(pv[9].item(), 0x3f800000)
                        for i in (6, 7):
                            torch.testing.assert_close(actual.primal.reshape(-1)[i],
                                                       old.primal.reshape(-1)[i],
                                                       rtol=0, atol=0, equal_nan=True)
                        for i in (6, 7, 9):
                            torch.testing.assert_close(actual.tangent.reshape(-1)[i],
                                                       old.tangent.reshape(-1)[i],
                                                       rtol=0, atol=0, equal_nan=True)
                        self.assertEqual(old.primal.reshape(-1)[0].item(), 0.)
                        self.assertEqual(old.tangent.reshape(-1)[1].item(), 0.)
                        self.assertTrue(torch.isnan(old.tangent.reshape(-1)[2]))
                        # No score or scale direction: only the actual bias
                        # direction, broadcast across the token axis.
                        scalar = torch.tensor([[1.]], device=device)
                        with_bias = ad.make_dual(scalar, torch.tensor([[2.]], device=device))
                        bias_only = ad.unpack_dual(fp32_gate_affine(
                            torch.ones((2, 3), device=device), scalar, with_bias)).tangent
                        torch.testing.assert_close(bias_only, torch.full_like(bias_only, 2.),
                                                   rtol=0, atol=0)
                    if grad_mode:
                        got = torch.autograd.grad(plain.sum(), (a, scale, bias))
                        want = torch.autograd.grad(old_plain.sum(), (a, scale, bias))
                        for actual_grad, expected_grad in zip(got, want):
                            torch.testing.assert_close(actual_grad, expected_grad,
                                                       rtol=0, atol=0, equal_nan=True)

    def test_gate_affine_real_geometry_ema(self):
        """EC-240: actual per-group gate affine, fusion and output projection."""
        from torch.autograd import forward_ad as ad
        from torch.func import functional_call

        q = 2.**46 + 2.**23
        rounded = 2.**46 + 2.**24
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device == "cpu" or torch.cuda.is_bf16_supported() else [])
            for shared in (False, True):
                module = self._zero_depth_ema(2, 2, shared, q, torch.zeros(1)).to(device).eval()
                mask = torch.tensor([[True, False], [False, False]], device=device)
                values = torch.full((2, 2, 2), float("nan"), device=device)
                values[0, 0] = 1.+2.**-23
                with torch.no_grad():
                    module.gate_scale.copy_(torch.tensor([q, -q], device=device))
                    module.gate_bias.copy_(torch.tensor([-rounded, rounded], device=device))
                for amp in modes:
                    with self.subTest(device=device, bf16=amp, shared=shared), \
                            torch.autocast(device, dtype=torch.bfloat16, enabled=amp,
                                           cache_enabled=False):
                        # The stored score is 1+2^-23; independently
                        # rounded multiplication lost a real +/-1 logit.
                        x = values.clone().requires_grad_()
                        y = module(x, mask, None, message_chunk=1)
                        with patch("rgformer.geometry_ema.fp32_gate_affine",
                                   side_effect=lambda s,g,b,**_: s*g+b):
                            old = module(x, mask, None, message_chunk=1)
                        expected_gate = torch.tensor([1., -1.], device=device).sigmoid()
                        expected = (values[0, 0]*expected_gate).to(y.dtype)
                        torch.testing.assert_close(y[0, 0], expected, rtol=0, atol=0)
                        torch.testing.assert_close(old[0, 0], (values[0, 0]*.5).to(y.dtype),
                                                   rtol=0, atol=0)
                        self.assertTrue((y[~mask] == 0).all())
                        gb, gg = torch.autograd.grad(y.float().sum(),
                                                     (module.gate_bias, module.gate_scale))
                        slope = (expected_gate.double()*(1-expected_gate.double())).float()
                        want_b = values[0, 0]*slope
                        torch.testing.assert_close(gb, want_b, rtol=2e-6, atol=0)
                        torch.testing.assert_close(gg, want_b*values[0, 0], rtol=2e-6, atol=0)

                        # Primal score=1, primal gate logit=0; all three
                        # actual parameter/input directions now participate.
                        v = values.clone()
                        v[0, 0] = 1.
                        v.requires_grad_()
                        dx = torch.full_like(v, float("nan"))
                        dx[0, 0] = 1.+2.**-23
                        with torch.no_grad():
                            module.gate_bias.copy_(-module.gate_scale)
                        params = dict(module.named_parameters())
                        plain = module(v, mask, None, message_chunk=1)
                        with ad.dual_level():
                            args = (ad.make_dual(v, dx), mask, None)
                            replace = {
                                "gate_scale": ad.make_dual(params["gate_scale"],
                                                           torch.tensor([-2.**46, 2.**46], device=device)),
                                "gate_bias": ad.make_dual(params["gate_bias"],
                                                          torch.tensor([-2.**24, 2.**24], device=device)),
                            }
                            kw = {"message_chunk": 1}
                            primal, actual = ad.unpack_dual(functional_call(module, replace, args, kw))
                            with patch("rgformer.geometry_ema.fp32_gate_affine",
                                       side_effect=lambda s,g,b,**_: s*g+b):
                                old_jvp = ad.unpack_dual(functional_call(
                                    module, replace, args, kw)).tangent
                            with torch.no_grad():
                                nograd = ad.unpack_dual(functional_call(
                                    module, replace, args, kw)).tangent
                            expected = (dx[0, 0]*.5 + torch.tensor([.25, -.25],
                                                                  device=device)).to(actual.dtype)
                            torch.testing.assert_close(actual[0, 0], expected, rtol=0, atol=0)
                            torch.testing.assert_close(old_jvp[0, 0], (dx[0, 0]*.5).to(actual.dtype),
                                                       rtol=0, atol=0)
                            torch.testing.assert_close(actual, nograd, rtol=0, atol=0)
                            torch.testing.assert_close(primal, plain, rtol=0, atol=0)
                            self.assertTrue(torch.isfinite(actual).all())
                            self.assertTrue((actual[~mask] == 0).all())
                        inputs = (v, *params.values())
                        got = torch.autograd.grad(primal.float().sum(), inputs, allow_unused=True)
                        want = torch.autograd.grad(plain.float().sum(), inputs, allow_unused=True)
                        for a, b in zip(got, want):
                            if b is None:
                                self.assertIsNone(a)
                            else:
                                torch.testing.assert_close(a, b, rtol=0, atol=0)
                        self.assertTrue((got[0][~mask] == 0).all())
                        # Reset the forward counterexample for the next
                        # autocast mode, without modifying production config.
                        with torch.no_grad():
                            module.gate_bias.copy_(torch.tensor([-rounded, rounded], device=device))

    @staticmethod
    def _original_complementary_gate(logits, a, z, **_):
        """EC-240 boundary: actual local gate JVP, then weighted fusion."""
        from rgformer.components import learned_gate_sigmoid, fp32_weighted_sum
        gate = learned_gate_sigmoid(logits)[..., None]
        return fp32_weighted_sum(torch.cat((1.-gate, gate), -1),
                                 torch.stack((a, z), -2))

    def test_complementary_gate_direction_exact_selected_fusion(self):
        """EC-241: gate-tail, cancellation and direct terms share rounding."""
        from fractions import Fraction
        from torch.autograd import forward_ad as ad
        from rgformer.components import fp32_complementary_gate_fusion
        from tests.geometry_convolution import _rational_reference_bits

        t, hi = 2.**-149, 2.**127
        # logit, direction, A, B, dA, dB. Both ordinary and far
        # tails, signed zeros/minsub, a true overflow, a wide cancelled
        # branch difference, and genuine nonfinite source isolation.
        rows = [
            (120., 1., 0., 2.**100, 0., 0.),
            (-120., 1., 0., -2.**100, 0., 0.),
            (220., hi, 0., hi, 0., 0.),
            (-220., hi, 0., -hi, 0., 0.),
            (0., t, 0., 2.**100, 0., 0.),
            (0., 3*t, 0., 1., 0., 0.),
            (0., t, 0., -2., 0., 0.),
            (0., t, 0., 2., t, 0.),
            (0., hi, -hi, hi, 0., 0.),
            (0., hi, hi, hi, 1., 1.),
            (0., 1., 1., 2., 1., 2.),
            (120., 1., float("inf"), 1., 0., 0.),
            (120., 1., 0., 2.**100, 0., 0.),
            (120., float("inf"), 0., 2.**100, 0., 0.),
            (120., 1., 0., 2.**100, 0., float("nan")),
            (1., 1., 0., 0., 0., 0.),
            (220., hi, 0., hi, 0., -2.**-64),
            (-220., hi, 0., -hi, 2.**-64, 0.),
            (160., 1., 0., hi, 0., 0.),
            (161., 1., 0., hi, 0., 0.),
        ]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            values = torch.tensor(rows, device=device, dtype=torch.float32)
            # Construct exact cancellation against the *rounded* local
            # sigmoid direction at a normal logit. Its factor product
            # has a nonzero low word; the old fused JVP is exactly zero.
            x = values[15, 0]
            h = torch.exp(-x.abs()*.5)
            f = h/(1.+h*h)
            values[15, 3] = 1.-x.sigmoid()
            values[15, 4] = -(f*f)
            # Strided factor storage and independent output channels.
            logits, dx = values[:, 0], values[:, 1]
            a, z, da, dz = (values[:, i:i+1] for i in range(2, 6))
            a = torch.stack((a[:, 0], -a[:, 0]), 0).transpose(0, 1)
            z = torch.stack((z[:, 0], -z[:, 0]), 0).transpose(0, 1)
            da = torch.stack((da[:, 0], -da[:, 0]), 0).transpose(0, 1)
            dz = torch.stack((dz[:, 0], -dz[:, 0]), 0).transpose(0, 1)
            valid = torch.ones_like(logits, dtype=torch.bool)
            valid[12] = False
            # Independent exact rounding of the *stored* slope factors,
            # actual sigmoid/complement, source and source directions.
            exp_half = torch.exp(-logits.abs()*.5)
            square_factor = exp_half/(1.+exp_half*exp_half)
            quarter_factor = torch.exp(-logits.abs()*.25)
            coeff1 = logits.sigmoid()
            coeff0 = 1.-coeff1
            factors = torch.where(logits.abs() > 160., quarter_factor, square_factor)
            powers = torch.where(logits.abs() > 160., 4, 2).cpu().tolist()
            refs = {}
            for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 18, 19):
                for j in range(2):
                    dl, aa, zz, c0, c1, adir, zdir, f = (
                        Fraction.from_float(float(v.item())) for v in
                        (dx[i], a[i,j], z[i,j], coeff0[i], coeff1[i],
                         da[i,j], dz[i,j], factors[i]))
                    refs[i,j] = _rational_reference_bits(
                        dl*(zz-aa)*f**powers[i] + c0*adir + c1*zdir)
            for grad_mode in (True, False):
                with self.subTest(device=device, grad=grad_mode), torch.set_grad_enabled(grad_mode):
                    args = [v.detach().requires_grad_(grad_mode) for v in (logits,a,z)]
                    plain = fp32_complementary_gate_fusion(*args, valid=valid)
                    old_plain = self._original_complementary_gate(*args)
                    with ad.dual_level():
                        duals = [ad.make_dual(v,d) for v,d in zip(args,(dx,da,dz))]
                        got = ad.unpack_dual(fp32_complementary_gate_fusion(
                            *duals, valid=valid))
                        old = ad.unpack_dual(self._original_complementary_gate(*duals))
                        torch.testing.assert_close(got.primal, old_plain, rtol=0,
                                                   atol=0, equal_nan=True)
                        words = got.tangent.detach().contiguous().view(torch.int32)
                        for at, ref in refs.items():
                            self.assertEqual(words[at].item(), ref, str(at))
                        self.assertTrue((old.tangent[:5] == 0).all())
                        self.assertTrue((old.tangent[15] == 0).all())
                        self.assertTrue((got.tangent[15] != 0).all())
                        for i in (11, 12, 13, 14):
                            torch.testing.assert_close(got.tangent[i], old.tangent[i],
                                                       rtol=0, atol=0, equal_nan=True)
                        # A-only / B-only / logit-only directions are
                        # real missing tangents, not synthetic zero factors.
                        direct = ad.unpack_dual(fp32_complementary_gate_fusion(
                            args[0], duals[1], args[2], valid=valid))
                        direct_old = ad.unpack_dual(self._original_complementary_gate(
                            args[0], duals[1], args[2]))
                        torch.testing.assert_close(direct.tangent, direct_old.tangent,
                                                   rtol=0, atol=0, equal_nan=True)
                        only = ad.unpack_dual(fp32_complementary_gate_fusion(
                            duals[0], args[1], args[2], valid=valid))
                        self.assertEqual(only.tangent[4,0].item(), 2.**-51)
                    if grad_mode:
                        # Avoid introducing nonfinite upstream gradients
                        # from the deliberately invalid test rows.
                        live = [v[:11].detach().requires_grad_() for v in args]
                        y = fp32_complementary_gate_fusion(*live)
                        old_y = self._original_complementary_gate(*live)
                        weights = torch.ones_like(y)*.125
                        got_grad = torch.autograd.grad(y,live,weights)
                        old_grad = torch.autograd.grad(old_y,live,weights)
                        for actual, expected in zip(got_grad,old_grad):
                            torch.testing.assert_close(actual,expected,rtol=0,
                                                       atol=0,equal_nan=True)

            with torch.enable_grad(), ad.dual_level():
                live = [v[15:16].detach().requires_grad_()
                        for v in (logits, a, z)]
                dual = [ad.make_dual(v,d[15:16])
                        for v,d in zip(live,(dx,da,dz))]
                actual = ad.unpack_dual(fp32_complementary_gate_fusion(*dual)).tangent
                ordinary = ad.unpack_dual(self._original_complementary_gate(*dual)).tangent
                actual_grad = torch.autograd.grad(actual[0,0],live,retain_graph=True)
                ordinary_grad = torch.autograd.grad(ordinary[0,0],live)
                for result, expected in zip(actual_grad,ordinary_grad):
                    torch.testing.assert_close(result,expected,rtol=0,atol=0)

            # Cross the 1024 selected-lane work block with the actual
            # far-tail path and no direct message direction.
            with ad.dual_level(), torch.no_grad():
                x = ad.make_dual(logits[2:3].expand(1025).clone(),
                                 dx[2:3].expand(1025).clone())
                out = ad.unpack_dual(fp32_complementary_gate_fusion(
                    x, a[2:3].expand(1025,2), z[2:3].expand(1025,2))).tangent
                bits = out.contiguous().view(torch.int32)
                self.assertTrue((bits[:,0] == refs[2,0]).all())
                self.assertTrue((bits[:,1] == refs[2,1]).all())

    def test_complementary_gate_direction_real_geometry_ema(self):
        """EC-241: actual per-group bias direction survives saturated fusion."""
        from torch.autograd import forward_ad as ad
        from torch.func import functional_call
        from math import exp

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [False] + ([True] if device == "cpu" or torch.cuda.is_bf16_supported() else [])
            for shared in (False, True):
                module = self._zero_depth_ema(2, 2, shared, 0., torch.zeros(1)).to(device).eval()
                mask = torch.tensor([[True,False],[False,False]],device=device)
                for magnitude, source, direction in ((120.,2.**100,1.),
                                                      (220.,2.**127,2.**127)):
                    with torch.no_grad():
                        module.gate_bias.copy_(torch.tensor([magnitude,-magnitude],device=device))
                    x = torch.full((2,2,2),float("nan"),device=device)
                    x[0,0] = torch.tensor([source,-source],device=device)
                    x.requires_grad_()
                    params = dict(module.named_parameters())
                    d = torch.full_like(module.gate_bias,direction)
                    kw = {"message_chunk":1}
                    for amp in modes:
                        with self.subTest(device=device,shared=shared,bf16=amp,logit=magnitude), \
                                torch.autocast(device,dtype=torch.bfloat16,enabled=amp,
                                               cache_enabled=False):
                            plain = module(x,mask,None,**kw)
                            with patch("rgformer.geometry_ema.fp32_complementary_gate_fusion",
                                       side_effect=self._original_complementary_gate):
                                old_plain = module(x,mask,None,**kw)
                            with ad.dual_level():
                                replace = {"gate_bias":ad.make_dual(params["gate_bias"],d)}
                                args = (x,mask,None)
                                got = ad.unpack_dual(functional_call(module,replace,args,kw))
                                with patch("rgformer.geometry_ema.fp32_complementary_gate_fusion",
                                           side_effect=self._original_complementary_gate):
                                    old = ad.unpack_dual(functional_call(module,replace,args,kw))
                                with torch.no_grad():
                                    ng = ad.unpack_dual(functional_call(module,replace,args,kw))
                                slope = exp(-magnitude)/(1.+exp(-magnitude))**2
                                expected = torch.tensor([direction*source*slope,
                                                         -direction*source*slope],
                                                        device=device).to(got.tangent.dtype)
                                self.assertTrue((expected != 0).all())
                                self.assertTrue((old.tangent == 0).all())
                                torch.testing.assert_close(got.tangent[0,0],expected,
                                                           rtol=2e-6 if not amp else .008,atol=0)
                                torch.testing.assert_close(got.tangent,ng.tangent,rtol=0,atol=0)
                                torch.testing.assert_close(got.primal,plain,rtol=0,atol=0)
                                torch.testing.assert_close(got.primal,old_plain,rtol=0,atol=0)
                                self.assertTrue((got.tangent[~mask] == 0).all())
                                self.assertTrue((got.primal[~mask] == 0).all())
                            inputs = (x,*params.values())
                            got_grad = torch.autograd.grad(got.primal.float().sum(),inputs,
                                                           allow_unused=True)
                            old_grad = torch.autograd.grad(old_plain.float().sum(),inputs,
                                                           allow_unused=True)
                            for actual, expected in zip(got_grad,old_grad):
                                if expected is None:
                                    self.assertIsNone(actual)
                                else:
                                    torch.testing.assert_close(actual,expected,rtol=0,
                                                               atol=0,equal_nan=True)
                            self.assertTrue((got_grad[0][~mask] == 0).all())

    def test_complementary_gate_vjp_exact_selected_rows(self):
        """EC-242: the two channel dots and sigmoid slope round jointly."""
        from fractions import Fraction
        from rgformer.components import fp32_complementary_gate_fusion
        from tests.geometry_convolution import _rational_reference_bits

        t, hi = 2.**-149, 2.**127
        # logit, A, Z, upstream. Include genuine overflow and a half
        # minsub midpoint as well as finite results after local Inf.
        rows = [
            (120., [0.,0.,0.], [hi,hi,0.], [hi,hi,0.]),
            (220., [0.,0.,0.], [hi,hi,0.], [hi,hi,0.]),
            (-220., [0.,0.,0.], [-hi,-hi,0.], [hi,hi,0.]),
            (0., [hi,1.,0.], [hi,0.,0.], [1.,1.,0.]),
            (0., [hi,0.,0.], [-hi,0.,0.], [1.,0.,0.]),
            (0., [hi,1.,0.], [hi,0.,0.], [hi,1.,0.]),
            (0., [0.,0.,0.], [hi,hi,0.], [1.,1.,0.]),
            (0., [0.,0.,0.], [hi,hi,0.], [hi,hi,0.]),
            (0., [0.,0.,0.], [2.,0.,0.], [t,0.,0.]),
            (0., [0.,0.,0.], [3.,0.,0.], [t,0.,0.]),
            (0., [0.,0.,0.], [-3.,0.,0.], [t,0.,0.]),
            (0., [0.,0.,0.], [2.,1.,0.], [t,t,0.]),
            (0., [1.,2.,3.], [2.,4.,6.], [1.,1.,1.]),
            (160., [0.,0.,0.], [hi,0.,0.], [hi,0.,0.]),
            (161., [0.,0.,0.], [hi,0.,0.], [hi,0.,0.]),
            (120., [0.,0.,0.], [hi,0.,0.], [hi,0.,0.]),
            (120., [float("inf"),0.,0.], [1.,0.,0.], [1.,0.,0.]),
            (220., [0.,0.,0.], [hi,0.,0.], [float("inf"),0.,0.]),
            (float("inf"), [0.,0.,0.], [hi,0.,0.], [hi,0.,0.]),
            (0., [0.,0.,0.], [hi,hi,0.], [0.,0.,0.]),
            (0., [0.,0.,0.], [hi,hi,0.], [-1.,-1.,0.]),
        ]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                # Noncontiguous factors and nonuniform channel cotangents.
                x = torch.tensor([[row[0], 0.] for row in rows],device=device)[:,0]
                a,z,g = (torch.tensor([row[k] for row in rows],device=device)
                         .transpose(0,1).contiguous().transpose(0,1)
                         for k in (1,2,3))
                valid = torch.ones_like(x,dtype=torch.bool)
                valid[15] = False
                half = torch.exp(-x.abs()*.5)
                f = torch.where(x.abs()>160.,torch.exp(-x.abs()*.25),
                                half/(1.+half*half))
                refs = {}
                for i in (*range(15),19,20):
                    def frac(v):
                        return Fraction.from_float(float(v.item()))
                    dot = sum(frac(gg)*(frac(zz)-frac(aa))
                              for gg,zz,aa in zip(g[i],z[i],a[i]))
                    refs[i] = _rational_reference_bits(
                        dot*frac(f[i])**(4 if x[i].abs()>160. else 2))
                args = tuple(v.detach().requires_grad_() for v in (x,a,z))
                y = fp32_complementary_gate_fusion(*args,valid=valid)
                old = self._original_complementary_gate(*args)
                torch.testing.assert_close(y,old,rtol=0,atol=0,equal_nan=True)
                actual = torch.autograd.grad(y,args,g)
                baseline = torch.autograd.grad(old,args,g)
                words = actual[0].contiguous().view(torch.int32)
                for i,ref in refs.items():
                    self.assertEqual(words[i].item(),ref,str(i))
                self.assertTrue(torch.isinf(baseline[0][0]))
                self.assertTrue(torch.isnan(baseline[0][1]))
                self.assertEqual(baseline[0][3].item(),0.)
                self.assertTrue(torch.isinf(baseline[0][6]))
                self.assertTrue(torch.isfinite(actual[0][:7]).all())
                torch.testing.assert_close(actual[0][15:19],baseline[0][15:19],
                                           rtol=0,atol=0,equal_nan=True)
                for got,expected in zip(actual[1:],baseline[1:]):
                    torch.testing.assert_close(got,expected,rtol=0,atol=0,equal_nan=True)

                # Exercise the 1024 selected-row block without gradients
                # for the features, and the term block with one wide row.
                xx=x[1:2].expand(1025).clone().requires_grad_()
                y=fp32_complementary_gate_fusion(xx,a[1:2].expand(1025,3),
                                                z[1:2].expand(1025,3))
                dx,=torch.autograd.grad(y,xx,g[1:2].expand(1025,3))
                self.assertTrue((dx.contiguous().view(torch.int32)==refs[1]).all())
                wide_x=torch.zeros(1,device=device,requires_grad=True)
                wide_a=torch.full((1,65539),hi,device=device)
                wide_z=wide_a.clone()
                wide_a[0,-1]=1.
                wide_z[0,-1]=0.
                y=fp32_complementary_gate_fusion(wide_x,wide_a,wide_z)
                dx,=torch.autograd.grad(y,wide_x,torch.ones_like(y))
                self.assertEqual(dx.item(),-.25)

                # No logit grad: retain exactly the direct feature VJP.
                feature=z[12].detach().requires_grad_()
                y=fp32_complementary_gate_fusion(x[12],a[12],feature)
                dz,=torch.autograd.grad(y,feature,g[12])
                torch.testing.assert_close(dz,baseline[2][12],rtol=0,atol=0)
                # Ordinary higher-order AD must still use the live slope
                # and feature factors, not the detached numerical bank.
                args=(torch.tensor([.7],device=device,requires_grad=True),
                      a[12:13].detach().requires_grad_(),
                      z[12:13].detach().requires_grad_())
                first=[]
                second=[]
                for fn in (fp32_complementary_gate_fusion,self._original_complementary_gate):
                    y=fn(*args)
                    grad=torch.autograd.grad(y,args,g[12:13],create_graph=True)
                    first.append(grad)
                    second.append(torch.autograd.grad(sum(v.sum() for v in grad),args))
                for actual,expected in zip(first[0]+second[0],first[1]+second[1]):
                    torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-7)

    def test_complementary_gate_vjp_real_geometry_ema(self):
        """EC-242: actual group bias gradients through a real output projection."""
        from fractions import Fraction
        from tests.geometry_convolution import _rational_reference_bits
        hi=2.**127
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes=[False]+([True] if device=="cpu" or torch.cuda.is_bf16_supported() else [])
            for shared in (False,True):
                module=self._zero_depth_ema(4,2,shared,0.,torch.zeros(2)).to(device).eval()
                mask=torch.tensor([[True,False],[False,False]],device=device)
                for magnitude in (120.,220.,0.):
                    with torch.no_grad():
                        module.gate_bias.copy_(torch.tensor([magnitude,-magnitude],device=device))
                        for layer in module.pointwise:
                            layer.last.bias.copy_(torch.tensor(
                                [2.**100,1.] if magnitude==0. else [0.,0.],device=device))
                    x=torch.full((2,2,4),float("nan"),device=device)
                    if magnitude==0.:
                        x[0,0]=torch.tensor([2.**100,0.,2.**100,0.],device=device)
                        upstream=[1.,1.,-1.,-1.]
                    else:
                        x[0,0]=torch.tensor([hi,0.,-hi,0.],device=device)
                        upstream=[hi,0.,hi,0.]
                    x.requires_grad_()
                    for amp in modes:
                        with self.subTest(device=device,shared=shared,bf16=amp,logit=magnitude), \
                                torch.autocast(device,dtype=torch.bfloat16,enabled=amp,cache_enabled=False):
                            actual=module(x,mask,None,message_chunk=1)
                            # The old Sigmoid reverse must be tested
                            # without EC-247's complete output VJP.
                            with patch("rgformer.geometry_ema.fp32_complementary_gate_fusion",
                                       side_effect=self._original_complementary_gate), patch(
                                       "rgformer.geometry_ema._attach_geometry_ema_fused_feature_vjp",
                                       side_effect=lambda fused,*args:fused):
                                old=module(x,mask,None,message_chunk=1)
                            torch.testing.assert_close(actual,old,rtol=0,atol=0)
                            self.assertTrue((actual[~mask]==0).all())
                            g=torch.zeros_like(actual)
                            g[0,0]=torch.tensor(upstream,device=device,dtype=g.dtype)
                            db,dx=torch.autograd.grad(actual,(module.gate_bias,x),g)
                            old_db,=torch.autograd.grad(old,module.gate_bias,g)
                            if magnitude==0.:
                                expected=torch.tensor([-.25,.25],device=device)
                                self.assertTrue((old_db==0).all())
                            else:
                                self.assertTrue((~torch.isfinite(old_db)).all())
                                h=torch.exp(-module.gate_bias.detach().abs()*.5)
                                factors=(torch.exp(-module.gate_bias.detach().abs()*.25)
                                         if magnitude>160. else h/(1.+h*h))
                                refs=[_rational_reference_bits(
                                    sign*Fraction.from_float(hi)**2*
                                    Fraction.from_float(float(f.item()))**(4 if magnitude>160. else 2))
                                    for sign,f in zip((1,-1),factors)]
                                expected=torch.tensor(refs,device=device,dtype=torch.int32).view(torch.float32)
                            torch.testing.assert_close(db,expected,rtol=0,atol=0)
                            self.assertTrue(torch.isfinite(dx).all())
                            self.assertTrue((dx[~mask]==0).all())

    def test_tiny_channel_scores_retain_gate_scale_gradient(self):
        from torch.utils.checkpoint import checkpoint

        # Both pooled distributions are genuine learned-channel softmaxes.
        # A has alternating normal-scale +/-1 channels, B has tiny equal
        # channels. A dot b_pool cancels exactly; every B*a_pool product
        # rounds to zero in the old formula, despite a representable score.
        width = 128
        tiny = 2. ** -145
        scale = 2. ** 127
        a = torch.tensor([1., -1.] * (width // 2))
        mask = torch.tensor([[True, False], [False, False]])
        for shared in (True, False):
            for amp in ("fp32", "bf16"):
                for recompute in (False, True):
                    with self.subTest(shared=shared, amp=amp, checkpoint=recompute):
                        module = self._zero_depth_ema(width * 2, 2, shared, scale, a)
                        x = torch.full((2, 2, width * 2), float("nan"))
                        x[0, 0, :width] = tiny
                        x[0, 0, width:] = -tiny
                        x.requires_grad_()
                        def run(values):
                            return module(values, mask, None, message_chunk=1)
                        with torch.autocast("cpu", dtype=torch.bfloat16,
                                            enabled=amp == "bf16"):
                            y = (checkpoint(run, x, use_reentrant=False)
                                 if recompute else run(x))
                        # Analytic reference uses the original formula with
                        # actual FP32 values; no production reduction helper.
                        aa = a.double()
                        bb = torch.stack((torch.full((width,), tiny, dtype=torch.float64),
                                          torch.full((width,), -tiny, dtype=torch.float64)))
                        score = (bb * aa.softmax(-1)).sum(-1) + (
                            aa * bb.softmax(-1)).sum(-1)
                        gate = (scale * score).sigmoid()
                        expected = ((1 - gate[:, None]) * aa +
                                    gate[:, None] * bb).reshape(-1).to(y.dtype)
                        torch.testing.assert_close(y[0, 0], expected, rtol=0, atol=0)
                        self.assertTrue((y[~mask] == 0).all())
                        (y[0, 0, 0].float() + y[0, 0, width].float()).backward()
                        expected_grad = ((bb[:, 0] - aa[0]) * gate *
                                         (1 - gate) * score).float()
                        self.assertTrue((expected_grad != 0).all())
                        torch.testing.assert_close(module.gate_scale.grad, expected_grad,
                                                   rtol=0, atol=0)
                        self.assertTrue(torch.isfinite(x.grad).all())
                        self.assertTrue((x.grad[~mask] == 0).all())
                        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                            for p in module.parameters()))
                        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16,
                                                            enabled=amp == "bf16"):
                            torch.testing.assert_close(run(x), y, rtol=0, atol=0)

    def test_two_branch_tiny_fusion_keeps_actual_feature(self):
        from torch.utils.checkpoint import checkpoint

        # At gate=1/2 both products independently round to zero for a
        # minimum subnormal; the convex combination of identical branches
        # must still equal that stored feature, with the original VJP.
        t = 2. ** -149
        a = torch.tensor([t, -t])
        mask = torch.tensor([[True, False], [False, False]])
        for shared in (True, False):
            for recompute in (False, True):
                with self.subTest(shared=shared, checkpoint=recompute):
                    module = self._zero_depth_ema(4, 2, shared, 0., a)
                    x = torch.full((2, 2, 4), float("nan"))
                    x[0, 0] = a.repeat(2)
                    x.requires_grad_()
                    def run(values):
                        return module(values, mask, None, message_chunk=1)
                    y = (checkpoint(run, x, use_reentrant=False)
                         if recompute else run(x))
                    expected = x.detach().masked_fill(~mask[..., None], 0.)
                    torch.testing.assert_close(y, expected, rtol=0, atol=0)
                    y.sum().backward()
                    torch.testing.assert_close(x.grad, torch.full_like(x, .5).masked_fill(
                        ~mask[..., None], 0.), rtol=0, atol=0)
                    self.assertTrue((module.gate_bias.grad == 0).all())
                    self.assertTrue((module.gate_scale.grad == 0).all())
                    for layer in module.pointwise:
                        torch.testing.assert_close(layer.last.bias.grad,
                                                   torch.full_like(a, 1. if shared else .5),
                                                   rtol=0, atol=0)
                    with torch.no_grad():
                        torch.testing.assert_close(run(x), expected, rtol=0, atol=0)

    def test_saturated_geometry_ema_gate(self):
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["geometry_ema"])
        cfg.update(enabled=True, geometry_conv_layers=0, pointwise_hidden_dims=[],
                   gate_scale_init=0., gate_bias_init=20.)
        for shared in (True,False):
            with self.subTest(shared=shared):
                cfg["share_group_weights"] = shared
                module = GeometryEMA(4,2,cfg,lambda _: self.fail("unexpected GC"))
                with torch.no_grad():
                    for layer in module.pointwise:
                        layer.last.weight.zero_()
                        layer.last.bias.fill_(.5)
                    module.out.weight.copy_(torch.eye(4))
                    module.out.bias.zero_()
                    module.gate_bias[1] = -20.
                x = torch.tensor([[[2.,3.,4.,5.],[9.,9.,9.,9.],[6.,7.,8.,9.]]],
                                 requires_grad=True)
                mask = torch.tensor([[True,False,True]])
                y = module(x,mask,None,message_chunk=2)
                bias = module.gate_bias.detach().double().requires_grad_()
                g = bias.sigmoid().repeat_interleave(2)
                expected = ((1-g)*.5 + g*x.detach().double()).masked_fill(
                    ~mask[...,None],0)
                expected.sum().backward()
                torch.testing.assert_close(y,expected.float(),rtol=2e-6,atol=0)
                y.sum().backward()
                torch.testing.assert_close(module.gate_bias.grad,bias.grad.float(),
                                           rtol=3e-6,atol=0)
                self.assertGreater(module.gate_bias.grad[0].item(),0.)
                self.assertTrue((x.grad[~mask]==0).all())

    def test_gate_formula_zero_layers_and_disabled(self):
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["geometry_ema"])
        cfg.update(geometry_conv_layers=0, gate_scale_init=.7, gate_bias_init=-.3)
        def forbidden(_):
            raise AssertionError("zero-depth EMA constructed GC")
        for shared in (True, False):
            cfg["share_group_weights"] = shared
            module = GeometryEMA(6, 2, cfg, forbidden)
            x = torch.randn(2,5,6, requires_grad=True)
            mask = torch.tensor([[1,1,0,1,0],[0,0,0,0,0]], dtype=torch.bool)
            actual = module(x, mask, None, message_chunk=2)
            expected = torch.zeros_like(actual)
            banks = []
            for g in range(2):
                b = x[0,mask[0],g*3:(g+1)*3]
                a = module.pointwise[0 if shared else g](b)
                ag, bg = a.mean(0).softmax(0), b.mean(0).softmax(0)
                gate = torch.sigmoid(module.gate_scale[g]*(b @ ag + a @ bg) + module.gate_bias[g])
                banks.append((1-gate[:,None])*a + gate[:,None]*b)
            expected[0,mask[0]] = module.out(torch.cat(banks,-1))
            torch.testing.assert_close(actual, expected)
            params = (x, *module.parameters())
            reference_grads = torch.autograd.grad(expected.square().sum(), params)
            actual.square().sum().backward()
            for param, reference in zip(params, reference_grads):
                torch.testing.assert_close(param.grad, reference, rtol=3e-5, atol=3e-6)
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue((x.grad[~mask] == 0).all())
            self.assertIsNotNone(module.gate_scale.grad)
        cfg["enabled"] = False
        disabled = GeometryEMA(6,2,cfg,forbidden)
        self.assertIs(disabled(x,mask,None,message_chunk=1), x)
        self.assertEqual(sum(p.numel() for p in disabled.parameters()),0)

    def test_shared_and_independent_gc(self):
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["geometry_ema"])
        gc = deepcopy(DEFAULT_CONFIG["model"]["gc"])
        cfg.update(geometry_conv_layers=2, share_group_weights=True)
        factory = lambda width: GeometryConvolution(width,width,[2,3],gc)
        shared = GeometryEMA(8,2,cfg,factory)
        cfg["share_group_weights"] = False
        independent = GeometryEMA(8,2,cfg,factory)
        for i in range(2):
            independent.pointwise[i].load_state_dict(shared.pointwise[0].state_dict())
            independent.geometry[i].load_state_dict(shared.geometry[0].state_dict())
        independent.out.load_state_dict(shared.out.state_dict())
        with torch.no_grad():
            independent.gate_scale.copy_(shared.gate_scale)
            independent.gate_bias.copy_(shared.gate_bias)
        points = torch.randn(1,4,3)
        mask = torch.tensor([[1,1,1,0]],dtype=torch.bool)
        geometry = Neighborhood.same_set(points,mask,max_neighbors=3,query_chunk=2)
        x = torch.randn(1,4,8,requires_grad=True)
        a = shared(x,mask,geometry,message_chunk=1)
        b = independent(x,mask,geometry,message_chunk=4)
        torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
        a.square().sum().backward(retain_graph=True)
        grad = x.grad.clone()
        x.grad = None
        b.square().sum().backward()
        torch.testing.assert_close(x.grad,grad,rtol=2e-4,atol=2e-6)
        for p, p0, p1 in zip(shared.geometry[0].parameters(),
                              independent.geometry[0].parameters(), independent.geometry[1].parameters()):
            self.assertIsNot(p0,p1)
            torch.testing.assert_close(p.grad,p0.grad+p1.grad,rtol=3e-4,atol=3e-6)

    def test_continuous_reference_gradient(self):
        cfg = deepcopy(DEFAULT_CONFIG["model"]["structure_encoder"]["geometry_ema"])
        gc = DEFAULT_CONFIG["model"]["gc"]
        module = GeometryEMA(8,2,cfg,lambda w: ContinuousGeometryConvolution(w,w,[.2,.6],gc,[5]))
        u = torch.randn(1,4,3,requires_grad=True)
        x = torch.randn(1,4,8,requires_grad=True)
        mask = torch.ones(1,4,dtype=torch.bool)
        y = module(x,mask,ContinuousGeometry(u),message_chunk=2)
        y.square().sum().backward()
        self.assertTrue(torch.isfinite(u.grad).all())
        self.assertGreater(u.grad.abs().sum().item(),0)


class TestObservationPaddingIsolation(unittest.TestCase):
    """Discarded rows must not poison otherwise finite real-token gradients."""

    @staticmethod
    def _large_ignored_hidden(mlp):
        # A real row with first feature +1 makes this hidden branch inactive.
        # An ignored zero row instead produces 2e38, then an overflowing
        # second affine. Other hidden channels still exercise learned gates.
        with torch.no_grad():
            mlp.first.weight[0].zero_()
            mlp.first.weight[0, 0] = -3e38
            mlp.first.bias[0] = 2e38
            mlp.linears[1].weight[:, 0] = 2.

    def _compare(self, module, run, features, mask):
        reference = deepcopy(module)
        real = features[0, mask[0]].detach().unsqueeze(0).clone().requires_grad_()
        actual = run(module, features, mask)
        expected = run(reference, real, torch.ones_like(real[..., 0], dtype=torch.bool))
        self.assertTrue((actual[~mask] == 0).all())
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual[0, mask[0]], expected[0])
        weight = torch.linspace(.25, 1., actual.shape[-1])
        (actual * weight).sum().backward()
        (expected * weight).sum().backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        torch.testing.assert_close(features.grad[0, mask[0]], real.grad[0],
                                   rtol=3e-4, atol=3e-6)
        self.assertTrue((features.grad[~mask] == 0).all())
        for (name, p), (_, q) in zip(module.named_parameters(), reference.named_parameters()):
            with self.subTest(parameter=name):
                self.assertIsNotNone(p.grad)
                self.assertIsNotNone(q.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
                torch.testing.assert_close(p.grad, q.grad, rtol=3e-4, atol=3e-6)

    @staticmethod
    def _features(dim):
        # Non-prefix padding and an entirely empty sample.
        mask = torch.tensor([[False, True, False], [False, False, False]])
        x = torch.full((2, 3, dim), float("nan"))
        x[..., 1::2] = float("inf")
        x[0, 1] = torch.tensor([1., -1.] * (dim // 2))
        return x.requires_grad_(), mask

    def test_grc_ffn_and_local_global_gate_ignored_rows(self):
        from rgformer.config import effective_encoder_stage
        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        for branch in ("ffn", "local", "global"):
            with self.subTest(branch=branch):
                torch.manual_seed(125)
                c = effective_encoder_stage(cfg["model"], 0)
                c.update(local_conv_layers=0, attention_pre_conv_layers=0,
                         attention_post_conv_layers=0, neighbors=[1], dropout=0.)
                c["channel_attention"]["enabled"] = branch == "local"
                c["geometry_ema"]["enabled"] = False
                c["global_attention"]["enabled"] = branch == "global"
                c["local_gate"].update(enabled=True, hidden_dims=[2,2])
                c["global_gate"].update(enabled=True, hidden_dims=[2,2])
                c["ffn"].update(hidden_dim=2, dropout=0.)
                module = GRCBlock(c, 0.).eval()
                if branch == "ffn":
                    with torch.no_grad():
                        module.ffn.gate.weight[0].zero_()
                        module.ffn.gate.weight[0,0] = -2e20
                        module.ffn.gate.bias[0] = 1e20
                        module.ffn.value.weight[0].zero_()
                        module.ffn.value.bias[0] = 1e20
                elif branch == "local":
                    self._large_ignored_hidden(module.local_gate)
                else:
                    self._large_ignored_hidden(module.global_gate.mlp)

                def run(m, x, mask):
                    xyz = torch.zeros((*mask.shape, 3))
                    geometry = (Neighborhood.same_set(xyz, mask, max_neighbors=1,
                                                       query_chunk=2)
                                if branch == "local" else None)
                    return m(x, xyz, mask, geometry, 2, 2)

                self._compare(module, run, *self._features(c["channels"]))

    def test_mlp_ca_and_geometry_ema_ignored_hidden_rows(self):
        from rgformer.components import ChannelAttention
        base = DEFAULT_CONFIG["model"]["encoder"]["block"]
        torch.manual_seed(126)
        ca_cfg = deepcopy(base["channel_attention"])
        ca_cfg.update(enabled=True, type="mlp", hidden_dims=[2,2])
        ca = ChannelAttention(4, ca_cfg).eval()
        self._large_ignored_hidden(ca.mlp)
        self._compare(ca, lambda m,x,mask: m(x,mask), *self._features(4))
        for shared in (True, False):
            with self.subTest(shared=shared):
                ema_cfg = deepcopy(base["geometry_ema"])
                ema_cfg.update(enabled=True, geometry_conv_layers=0,
                               pointwise_hidden_dims=[2,2], share_group_weights=shared)
                module = GeometryEMA(4, 2, ema_cfg, lambda _: self.fail("unexpected GC")).eval()
                for mlp in module.pointwise:
                    self._large_ignored_hidden(mlp)
                self._compare(module, lambda m,x,mask: m(x,mask,None,message_chunk=2),
                              *self._features(4))


class TestObservationHierarchy(unittest.TestCase):
    def test_saturated_grc_local_residual_gate(self):
        from rgformer.config import effective_encoder_stage
        cfg = effective_encoder_stage(self.model,0)
        cfg.update(local_conv_layers=0, neighbors=[1], dropout=0.)
        cfg["channel_attention"].update(enabled=True,type="eca")
        cfg["geometry_ema"]["enabled"] = False
        cfg["global_attention"]["enabled"] = False
        cfg["local_gate"].update(enabled=True,hidden_dims=[],bias_init=20.)
        module = GRCBlock(cfg,0.).eval()
        with torch.no_grad():
            module.local_gate.last.weight.zero_()
            module.ffn_scale.weight.zero_()
        dim = cfg["channels"]
        x = torch.arange(dim,dtype=torch.float32)[None,None].repeat(1,3,1)
        x.requires_grad_()
        mask = torch.tensor([[True,False,True]])
        xyz = torch.zeros(1,3,3)
        geometry = Neighborhood.same_set(xyz,mask,max_neighbors=1,query_chunk=1)
        y = module(x,xyz,mask,geometry,1,1)
        weights = torch.linspace(-.5,1.,dim)
        with torch.no_grad():
            normalized = module.local_norm(x).masked_fill(~mask[...,None],0)
            update = module.ca(normalized,mask) * module.local_scale.weight
        bias = module.local_gate.last.bias.detach().double().requires_grad_()
        expected = x.detach().double().masked_fill(~mask[...,None],0) + update.double()*bias.sigmoid()
        (expected*weights.double()).sum().backward()
        torch.testing.assert_close(y,expected.float(),rtol=2e-6,atol=2e-7)
        (y*weights).sum().backward()
        torch.testing.assert_close(module.local_gate.last.bias.grad,bias.grad.float(),
                                   rtol=3e-6,atol=0)
        self.assertGreater(module.local_gate.last.bias.grad.abs().item(),0.)
        self.assertTrue((x.grad[~mask]==0).all())

    def setUp(self):
        torch.manual_seed(19)
        self.cfg = load_training_config(ROOT/"configs/smoke.yaml")
        self.model = self.cfg["model"]
        self.compute = self.cfg["compute"]
        self.xyz = torch.randn(2,20,3)
        self.mask = torch.arange(20)[None] < torch.tensor([[20],[3]])
        self.xyz[1,3:] = float("nan")  # padding is not input data

    def forward(self, stem, encoder, **kw):
        return encode_observation_levels(stem,encoder,self.xyz,self.mask,
                                          sampling_seed=42,grid_resolution=32,
                                          compute=self.compute,**kw)

    def test_max_k_source_identity_and_fixed_capacity(self):
        stages = self.model["encoder"]["stages"]
        stages[0]["geometry_ema"] = {"neighbors":[11,19]}
        # Add another equal-capacity stage with a larger K; no new KNN.
        stages.insert(1,dict(tokens=16,channels=40,depth=1,neighbors=[23],heads=5))
        stages[2]["transition_conv_layers"] = 2
        self.model["encoder"]["drop_path_max"] = .2
        model,_ = resolve_model_config(self.model,self.cfg["geometry"])
        stem, encoder = Stem(model).eval(), Encoder(model).eval()
        self.assertEqual(encoder.stem_max_neighbors,23)
        self.assertEqual(encoder.stage_max_neighbors[:2],(23,23))
        self.assertEqual([b.drop_path.probability for s in encoder.stages for b in s.blocks],
                         [0.,.2/3,.4/3,.2])
        before = torch.random.get_rng_state().clone()
        with patch.object(Neighborhood,"__init__",autospec=True,side_effect=Neighborhood.__init__) as init:
            levels = self.forward(stem,encoder)
        # Stem cross + shared same set; two reducing stages each cross + same.
        self.assertEqual(init.call_count,6)
        self.assertEqual([tuple(t.features.shape) for t in levels],
                         [(2,16,32),(2,16,40),(2,8,48),(2,4,64)])
        self.assertIs(levels[0].xyz,levels[1].xyz)
        self.assertIs(levels[0].mask,levels[1].mask)
        for t in levels:
            self.assertTrue(torch.isfinite(t.features).all())
            self.assertTrue((t.features[~t.mask]==0).all())
            for b in range(2):
                torch.testing.assert_close(t.xyz[b,t.mask[b]],
                                           self.xyz[b,t.input_indices[b,t.mask[b]]])
            self.assertEqual(int(t.mask[1].sum()),3)
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        self.assertFalse(set(map(id,stem.parameters())) & set(map(id,encoder.parameters())))


    def test_encoder_stage_compact_static_distance_suffix_with_checkpoint(self):
        from contextlib import nullcontext
        from rgformer import attention, encoder as implementation
        from rgformer.config import effective_encoder_stage
        from rgformer.encoder import EncoderStage, TokenSet

        cfg = effective_encoder_stage(self.model, 0)
        cfg.update(tokens=12, depth=3, neighbors=[2], local_conv_layers=0,
                   attention_pre_conv_layers=0, attention_post_conv_layers=0,
                   dropout=.1)
        cfg["channel_attention"]["enabled"] = False
        cfg["geometry_ema"]["enabled"] = False
        cfg["global_attention"].update(spatial_bias=True, dropout=.1)
        torch.manual_seed(17003)
        stage = EncoderStage(cfg, 12, cfg["channels"], [0., .05, .1]).train()
        self.assertEqual(stage.same_max_k, 0)
        mask = torch.tensor([[True, False, True, True, True, False,
                              True, True, False, True, True, False], [False]*12])
        xyz = torch.randn(2, 12, 3)
        xyz[0, 2] = xyz[0, 0]
        xyz[~mask] = float("nan")
        source = torch.randn(2, 12, cfg["channels"])
        source[~mask] = float("nan")
        indices = torch.arange(12).expand_as(mask).masked_fill(~mask, 0)
        parameters = tuple(stage.parameters())
        compute = dict(self.compute, attention_query_chunk=4)
        norm = attention.spatial_norm

        # Same actual retained bytes, but the compact plan covers the
        # third row too. Count vector rows, not just Python invocations.
        for amp, cp in ((False, False), (True, True)):
            outcomes = []
            for policy in ("stream", "legacy", "compact"):
                stage.zero_grad(set_to_none=True)
                x = source.clone().requires_grad_()
                tokens = TokenSet(x, xyz, mask, indices, indices)
                fallback = (patch.object(implementation, "_prepare_static_attention_pairs",
                                         return_value=None) if policy == "stream" else nullcontext())
                legacy = (patch.object(attention, "_compact_distance_count", return_value=0)
                          if policy == "legacy" else nullcontext())
                layouts = []
                def observe(_, args, kwargs):
                    layouts.append(kwargs["key_layout"])
                handles = [b.attention.register_forward_pre_hook(observe, with_kwargs=True)
                           for b in stage.blocks]
                torch.manual_seed(17004)
                try:
                    with (patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", 2016),
                          fallback, legacy,
                          patch.object(attention, "spatial_norm", wraps=norm) as calls):
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                            level, geometry = stage(
                                tokens, None, same_max_k=0, seed=5,
                                grid_resolution=16, compute=compute, use_checkpoint=cp)
                            self.assertIsNone(geometry)
                            fwd_count = sum(c.args[0].numel() // 3
                                            for c in calls.call_args_list)
                            fwd_rng = torch.get_rng_state().clone()
                            level.features.float().square().sum().backward()
                        counts = {"stream": (864, 1728), "legacy": (256, 352),
                                  "compact": (192, 192)}
                        self.assertEqual(fwd_count, counts[policy][0])
                        self.assertEqual(sum(c.args[0].numel() // 3
                                             for c in calls.call_args_list),
                                         counts[policy][int(cp)])
                finally:
                    for handle in handles:
                        handle.remove()
                self.assertEqual(len(layouts), 6 if cp else 3)
                self.assertTrue(all(v is layouts[0] for v in layouts))
                bank = layouts[0].same_set_pairs
                if policy == "stream":
                    self.assertIsNone(bank)
                else:
                    self.assertEqual(sum(t.untyped_storage().nbytes()
                                         for p in bank.chunks if p is not None for t in p),
                                     2016)
                    self.assertEqual([type(p) if p is not None else None
                                      for p in bank.chunks],
                                     [attention._AttentionPairChunk,
                                      attention._AttentionDistanceChunk, None]
                                     if policy == "legacy" else
                                     [attention._AttentionPairChunk,
                                      attention._AttentionSuffixDistanceChunk,
                                      attention._AttentionSuffixDistanceChunk])
                self.assertTrue(torch.isfinite(level.features).all())
                self.assertTrue((level.features[~mask] == 0).all())
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue((x.grad[~mask] == 0).all())
                outcomes.append((level.features.detach(), x.grad.clone(),
                                 tuple(p.grad.clone() for p in parameters),
                                 fwd_rng, torch.get_rng_state().clone()))
            old = outcomes[0]
            for new in outcomes[1:]:
                torch.testing.assert_close(old[0], new[0], rtol=0, atol=0)
                tol = dict(rtol=.05 if amp else 3e-5, atol=.02 if amp else 2e-6)
                torch.testing.assert_close(old[1], new[1], **tol)
                for u, v in zip(old[2], new[2]):
                    torch.testing.assert_close(u, v, **tol)
                self.assertTrue(torch.equal(old[3], new[3]))
                self.assertTrue(torch.equal(old[4], new[4]))

    def test_encoder_stage_mixed_static_distance_chunks_with_checkpoint(self):
        from contextlib import nullcontext
        from rgformer import attention, encoder as implementation
        from rgformer.config import effective_encoder_stage
        from rgformer.encoder import EncoderStage, TokenSet

        cfg = effective_encoder_stage(self.model, 0)
        cfg.update(tokens=10, depth=3, neighbors=[2], local_conv_layers=0,
                   attention_pre_conv_layers=0, attention_post_conv_layers=0,
                   dropout=.1)
        cfg["channel_attention"]["enabled"] = False
        cfg["geometry_ema"]["enabled"] = False
        cfg["global_attention"].update(spatial_bias=True, dropout=.1)
        torch.manual_seed(16803)
        stage = EncoderStage(cfg, 10, cfg["channels"], [0., .05, .1]).train()
        self.assertEqual(stage.same_max_k, 0)
        mask = torch.tensor([[True, False, True, True, True, False, True, True, False, True],
                             [False] * 10])
        xyz = torch.randn(2, 10, 3)
        xyz[0, 2] = xyz[0, 0]
        xyz[~mask] = float("nan")
        source = torch.randn(2, 10, cfg["channels"])
        source[~mask] = float("nan")
        indices = torch.arange(10).expand_as(mask).masked_fill(~mask, 0)
        parameters = tuple(stage.parameters())
        norm = attention.spatial_norm
        compute = dict(self.compute, attention_query_chunk=3)

        # For 3/3/3/1 queries, full chunks cost 1020/1020/1020/340
        # bytes, distances 240/240/240/80. EC-167 retains full 0 and
        # 3 at budget 1600; EC-168 additionally retains distance 1.
        # Budget 1360 reproduces EC-167's exact cache contents.
        for amp, cp in ((False, False), (True, True)):
            outcomes = []
            for policy, budget in (("stream", 1600), ("full", 1360),
                                   ("legacy_mixed", 1600), ("mixed_prior", 1600),
                                   ("mixed", 1600), ("compact_prior", 1600),
                                   ("compact", 1600), ("all_full_prior", 3400),
                                   ("all_full", 3400)):
                stage.zero_grad(set_to_none=True)
                x = source.clone().requires_grad_()
                tokens = TokenSet(x, xyz, mask, indices, indices)
                fallback = (patch.object(implementation, "_prepare_static_attention_pairs",
                                         return_value=None) if policy == "stream" else nullcontext())
                # Disable only the new mirror plan to exercise the real EC-168
                # two-tier production path, with identical cache allocation.
                legacy = (patch.object(attention, "_prepare_mirror_segments",
                                       return_value=()) if policy == "legacy_mixed" else nullcontext())
                old_compact = (patch.object(attention, "_compact_distance_count", return_value=0)
                               if policy not in ("compact_prior", "compact") else nullcontext())
                old_prepare = (patch.object(attention, "_preparation_mirror", return_value=None)
                               if policy.endswith("_prior") else nullcontext())
                layouts = []
                def observe(_, args, kwargs):
                    layouts.append(kwargs["key_layout"])
                handles = [block.attention.register_forward_pre_hook(
                    observe, with_kwargs=True) for block in stage.blocks]
                torch.manual_seed(16804)
                try:
                    with (patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", budget),
                          fallback, legacy, old_compact, old_prepare,
                          patch.object(attention, "spatial_norm", wraps=norm) as calls):
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                            level, geometry = stage(
                                tokens, None, same_max_k=0, seed=5,
                                grid_resolution=16, compute=compute, use_checkpoint=cp)
                            self.assertIsNone(geometry)
                            fwd_rng = torch.get_rng_state().clone()
                            level.features.float().square().sum().backward()
                        expected = {"stream": (12, 24), "full": (8, 14),
                                    "legacy_mixed": (6, 9), "mixed_prior": (6, 9),
                                    "mixed": (6, 9), "compact_prior": (4, 4),
                                    "compact": (4, 4), "all_full_prior": (4, 4),
                                    "all_full": (4, 4)}
                        self.assertEqual(calls.call_count, expected[policy][int(cp)])
                        # Same slots/bytes as EC-171; reuse reverse edges in dense entries.
                        edges = {"stream": (600, 1200), "full": (290, 506),
                                 "legacy_mixed": (320, 500), "mixed_prior": (194, 248),
                                 "mixed": (164, 218), "compact_prior": (134, 134),
                                 "compact": (128, 128), "all_full_prior": (200, 200),
                                 "all_full": (128, 128)}
                        self.assertEqual(sum(c.args[0].numel() // 3
                                             for c in calls.call_args_list),
                                         edges[policy][int(cp)])
                finally:
                    for handle in handles:
                        handle.remove()
                self.assertEqual(len(layouts), 6 if cp else 3)
                self.assertTrue(all(v is layouts[0] for v in layouts))
                bank = layouts[0].same_set_pairs
                if policy == "stream":
                    self.assertIsNone(bank)
                else:
                    full = attention._AttentionPairChunk
                    if policy in ("compact_prior", "compact"):
                        self.assertEqual([type(p) for p in bank.chunks],
                                         [full, attention._AttentionSuffixDistanceChunk,
                                          attention._AttentionSuffixDistanceChunk, full])
                        self.assertEqual([p.distance.shape[-2] for p in bank.chunks[1:3]],
                                         [6, 3])
                        expected_bytes = 1576
                    elif policy in ("all_full_prior", "all_full"):
                        self.assertEqual([type(p) for p in bank.chunks], [full] * 4)
                        expected_bytes = 3400
                    else:
                        middle = (attention._AttentionDistanceChunk
                                  if policy in ("legacy_mixed", "mixed_prior", "mixed")
                                  else type(None))
                        self.assertEqual([type(p) for p in bank.chunks],
                                         [full, middle, type(None), full])
                        expected_bytes = budget
                    self.assertEqual(sum(t.untyped_storage().nbytes()
                                         for p in bank.chunks if p is not None for t in p),
                                     expected_bytes)
                self.assertTrue(torch.isfinite(level.features).all())
                self.assertTrue((level.features[~mask] == 0).all())
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue((x.grad[~mask] == 0).all())
                outcomes.append((level.features.detach(), x.grad.clone(),
                                 tuple(p.grad.clone() for p in parameters),
                                 fwd_rng, torch.get_rng_state().clone()))
            old = outcomes[0]
            for new in outcomes[1:]:
                torch.testing.assert_close(old[0], new[0], rtol=0, atol=0)
                tol = dict(rtol=.05 if amp else 3e-5, atol=.02 if amp else 2e-6)
                torch.testing.assert_close(old[1], new[1], **tol)
                for a, b in zip(old[2], new[2]):
                    torch.testing.assert_close(a, b, **tol)
                self.assertTrue(torch.equal(old[3], new[3]))
                self.assertTrue(torch.equal(old[4], new[4]))

    def test_encoder_stage_partial_attention_pairs_with_checkpoint(self):
        from contextlib import nullcontext
        from rgformer import attention, encoder as implementation
        from rgformer.config import effective_encoder_stage
        from rgformer.encoder import EncoderStage, TokenSet

        cfg = effective_encoder_stage(self.model, 0)
        cfg.update(tokens=7, depth=3, neighbors=[2], local_conv_layers=0,
                   attention_pre_conv_layers=0, attention_post_conv_layers=0,
                   dropout=.1)
        cfg["channel_attention"]["enabled"] = False
        cfg["geometry_ema"]["enabled"] = False
        cfg["global_attention"].update(spatial_bias=True, dropout=.1)
        torch.manual_seed(16703)
        stage = EncoderStage(cfg, 7, cfg["channels"], [0., .05, .1]).train()
        self.assertEqual(stage.same_max_k, 0)
        mask = torch.tensor([[True, False, True, True, True, False, True],
                             [False, False, False, False, False, False, False]])
        xyz = torch.randn(2, 7, 3)
        xyz[0, 2] = xyz[0, 0]
        xyz[~mask] = float("nan")
        source = torch.randn(2, 7, cfg["channels"])
        source[~mask] = float("nan")
        indices = torch.arange(7).expand_as(mask).masked_fill(~mask, 0)
        parameters = tuple(stage.parameters())
        original = attention._spatial_edge_features
        compute = dict(self.compute, attention_query_chunk=3)

        for amp, cp in ((False, False), (True, True)):
            with self.subTest(amp=amp, checkpoint=cp):
                results = []
                for reuse in (False, True):
                    stage.zero_grad(set_to_none=True)
                    x = source.detach().clone().requires_grad_()
                    tokens = TokenSet(x, xyz, mask, indices, indices)
                    # A no-cache comparison still reuses EC-165 key layouts.
                    fallback = (nullcontext() if reuse else patch.object(
                        implementation, "_prepare_static_attention_pairs", return_value=None))
                    holder = []
                    def observe(_, args, kwargs):
                        holder.append(kwargs["key_layout"])
                    handles = [block.attention.register_forward_pre_hook(
                        observe, with_kwargs=True) for block in stage.blocks]
                    torch.manual_seed(16704)
                    try:
                        with (patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", 1000),
                              fallback,
                              patch.object(attention, "_spatial_edge_features", wraps=original) as calls):
                            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                                level, geometry = stage(
                                    tokens, None, same_max_k=0, seed=5,
                                    grid_resolution=16, compute=compute, use_checkpoint=cp)
                                self.assertIsNone(geometry)
                                state = torch.get_rng_state().clone()
                                level.features.float().square().sum().backward()
                            count = calls.call_count
                    finally:
                        for handle in handles:
                            handle.remove()
                    self.assertEqual(count, (8 if cp else 5) if reuse else (18 if cp else 9))
                    self.assertTrue(all(v is holder[0] for v in holder))
                    # Full-residual checkpoint re-enters the three real
                    # attention modules, preserving the SAME key layout.
                    self.assertEqual(len(holder), 6 if cp else 3)
                    if reuse:
                        self.assertEqual([p is not None for p in holder[0].same_set_pairs.chunks],
                                         [True, False, True])
                    else:
                        self.assertIsNone(holder[0].same_set_pairs)
                    self.assertTrue(torch.isfinite(level.features).all())
                    self.assertTrue((level.features[~mask] == 0).all())
                    self.assertTrue(torch.isfinite(x.grad).all())
                    self.assertTrue((x.grad[~mask] == 0).all())
                    results.append((level.features.detach(), x.grad.clone(),
                                    tuple(p.grad.clone() for p in parameters), state,
                                    torch.get_rng_state().clone()))
                old, new = results
                torch.testing.assert_close(old[0], new[0], rtol=0, atol=0)
                tol = dict(rtol=.05 if amp else 3e-5, atol=.02 if amp else 2e-6)
                torch.testing.assert_close(old[1], new[1], **tol)
                for a, b in zip(old[2], new[2]):
                    torch.testing.assert_close(a, b, **tol)
                self.assertTrue(torch.equal(old[3], new[3]))
                self.assertTrue(torch.equal(old[4], new[4]))

    def test_encoder_static_attention_pair_geometry_reuse(self):
        from collections import Counter
        from contextlib import nullcontext
        from rgformer import attention, encoder as implementation

        model = deepcopy(self.model)
        stages = model["encoder"]["stages"]
        stages[0]["depth"] = 1
        stages.insert(1, dict(tokens=16, channels=40, depth=1,
                              neighbors=[4, 8], heads=5,
                              global_attention={"spatial_bias": False}))
        stages.insert(2, dict(tokens=16, channels=40, depth=1,
                              neighbors=[4, 8], heads=5))
        stages[3]["depth"] = 1
        stages[4]["depth"] = 2
        block = model["encoder"]["block"]
        block["global_attention"].update(spatial_bias=True, dropout=.1)
        block["dropout"] = .1
        model["encoder"]["drop_path_max"] = .15
        model, _ = resolve_model_config(model, self.cfg["geometry"])
        torch.manual_seed(16601)
        stem, encoder = Stem(model), Encoder(model)
        self.assertEqual(encoder._stage_spatial_users, (2, 2, 2, 1, 2))
        compute = dict(self.compute, geometry_message_chunk=5,
                       attention_query_chunk=5, knn_query_chunk=7)
        xyz0 = self.xyz.clone()
        xyz0[0, 1] = xyz0[0, 0]
        mask = self.mask.clone()
        mask[1] = False
        xyz0[~mask] = float("nan")
        parameters = tuple(stem.parameters()) + tuple(encoder.parameters())

        for bf16, cp in ((False, False), (True, True)):
            with self.subTest(bf16=bf16, checkpoint=cp):
                outcomes = []
                for reuse in (False, True):
                    stem.zero_grad(set_to_none=True)
                    encoder.zero_grad(set_to_none=True)
                    xyz = xyz0.detach().clone().requires_grad_()
                    edge_calls, layouts = Counter(), []

                    def prepare(qpos, kpos, active, valid, **kwargs):
                        edge_calls[kpos.shape[1]] += 1
                        return original(qpos, kpos, active, valid, **kwargs)

                    def observe(module, args, kwargs):
                        layouts.append(kwargs["key_layout"])

                    original = attention._spatial_edge_features
                    handles = [block.attention.register_forward_pre_hook(
                        observe, with_kwargs=True)
                        for stage in encoder.stages for block in stage.blocks]
                    policy = (nullcontext() if reuse else
                              patch.object(implementation, "_prepare_static_attention_pairs",
                                           return_value=None))
                    torch.manual_seed(16602)
                    try:
                        with (policy, patch.object(attention, "_spatial_edge_features", prepare)):
                            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                                levels = encode_observation_levels(
                                    stem, encoder, xyz, mask, sampling_seed=42,
                                    grid_resolution=32, compute=compute, use_checkpoint=cp)
                            # The 16-token group has two biased readers and
                            # one unbiased reader. The independent 8-token
                            # set has only one biased reader; 4 has two.
                            expected = {16: 4, 8: 2, 4: 1} if reuse else {16: 8, 8: 2, 4: 2}
                            self.assertEqual(dict(edge_calls), expected)
                            self.assertEqual(len(layouts), 6)
                            if reuse:
                                first, unbiased, second, single, coarse_a, coarse_b = layouts
                                self.assertIs(first.same_set_pairs, second.same_set_pairs)
                                self.assertIs(coarse_a.same_set_pairs, coarse_b.same_set_pairs)
                                self.assertIsNot(first.same_set_pairs, coarse_a.same_set_pairs)
                                self.assertIsNone(unbiased.same_set_pairs)
                                self.assertIsNone(unbiased.positions)
                                self.assertIsNone(single)
                                for layout, level in ((first, levels[0]), (coarse_a, levels[-1])):
                                    bank = layout.same_set_pairs
                                    self.assertIs(bank.mask, level.mask)
                                    self.assertIs(bank.positions, layout.positions)
                                    self.assertFalse(bank.positions.requires_grad)
                                    self.assertEqual(bank.query_chunk, 5)
                                    for pair in bank.chunks:
                                        self.assertEqual(pair.features.dtype, torch.float32)
                                        self.assertEqual(pair.valid.dtype, torch.bool)
                                        self.assertFalse(pair.features.requires_grad)
                                        self.assertFalse(pair.valid[1].any())
                                        self.assertTrue((pair.features[~pair.valid] == 0).all())
                            else:
                                self.assertTrue(all(v is None or v.same_set_pairs is None
                                                    for v in layouts))
                            fwd_rng = torch.get_rng_state().clone()
                            loss = sum((t.features.float() * torch.linspace(
                                -.4, .7, t.features.numel()).reshape_as(t.features)).mean()
                                       for t in levels)
                            loss.backward()
                            if reuse:
                                # Neither full residual nor query-block
                                # replay rebuilds shared descriptors.
                                self.assertEqual(edge_calls[16], expected[16])
                                self.assertEqual(edge_calls[4], expected[4])
                            elif cp:
                                self.assertGreater(edge_calls[16], expected[16])
                                self.assertGreater(edge_calls[4], expected[4])
                    finally:
                        for h in handles:
                            h.remove()
                    self.assertTrue(torch.isfinite(xyz.grad).all())
                    self.assertTrue((xyz.grad[~mask] == 0).all())
                    for level in levels:
                        self.assertTrue(torch.isfinite(level.features).all())
                        self.assertTrue((level.features[~level.mask] == 0).all())
                    outcomes.append((tuple(t.features.detach() for t in levels),
                                     xyz.grad.clone(),
                                     tuple(None if p.grad is None else p.grad.clone()
                                           for p in parameters),
                                     fwd_rng, torch.get_rng_state().clone()))
                old, new = outcomes
                for a, b in zip(old[0], new[0]):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                torch.testing.assert_close(old[1], new[1], rtol=2e-5, atol=2e-6)
                for a, b in zip(old[2], new[2]):
                    self.assertEqual(a is None, b is None)
                    if a is not None:
                        self.assertTrue(torch.isfinite(b).all())
                        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
                self.assertTrue(torch.equal(old[3], new[3]))
                self.assertTrue(torch.equal(old[4], new[4]))

    def test_encoder_attention_layout_reuse_real_hierarchy(self):
        from contextlib import nullcontext
        from rgformer import attention, encoder as implementation

        # Three different anchor sets, including two equal-capacity stages
        # with independent widths and different spatial-bias settings.
        model = deepcopy(self.model)
        stages = model["encoder"]["stages"]
        stages[0].update(depth=2, global_attention={"spatial_bias": False})
        stages.insert(1, dict(tokens=16, channels=40, depth=1,
                              neighbors=[4, 8], heads=5))
        stages[2].update(depth=2, global_attention={"spatial_bias": False})
        stages[3]["depth"] = 2
        model["encoder"]["block"]["dropout"] = .1
        model["encoder"]["block"]["global_attention"]["dropout"] = .1
        model["encoder"]["drop_path_max"] = .15
        model, _ = resolve_model_config(model, self.cfg["geometry"])
        torch.manual_seed(16501)
        stem, encoder = Stem(model), Encoder(model)
        self.assertEqual(encoder._stage_attention_plans,
                         ((3, True), (3, True), (2, False), (2, True)))
        compute = dict(self.compute, geometry_message_chunk=5,
                       attention_query_chunk=3, knn_query_chunk=7)
        xyz0 = self.xyz.clone()
        xyz0[0, 1] = xyz0[0, 0]
        parameters = tuple(stem.parameters()) + tuple(encoder.parameters())
        original = attention.prepare_attention_keys

        for bf16, cp in ((False, False), (True, True)):
            with self.subTest(bf16=bf16, checkpoint=cp):
                results = []
                for reuse in (False, True):
                    stem.zero_grad(set_to_none=True)
                    encoder.zero_grad(set_to_none=True)
                    xyz = xyz0.detach().clone().requires_grad_()
                    preparations, reads = [], []

                    def prepare(positions, mask, **kwargs):
                        layout = original(positions, mask, **kwargs)
                        preparations.append((positions, mask, layout))
                        return layout

                    def observe(module, args, kwargs):
                        reads.append((module, args[1], args[2], kwargs["key_layout"]))

                    handles = [
                        block.attention.register_forward_pre_hook(observe, with_kwargs=True)
                        for stage in encoder.stages for block in stage.blocks]
                    # The reference executes the actual original GRC-local
                    # preparation at every read, including checkpoint replay.
                    policy = (nullcontext() if reuse else
                              patch.object(implementation._SharedEncoderAttention,
                                           "layout_for", return_value=None))
                    torch.manual_seed(16502)
                    try:
                        with (policy,
                              patch.object(implementation, "prepare_attention_keys", prepare),
                              patch.object(attention, "prepare_attention_keys", prepare)):
                            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                                levels = encode_observation_levels(
                                    stem, encoder, xyz, self.mask, sampling_seed=42,
                                    grid_resolution=32, compute=compute, use_checkpoint=cp)
                            self.assertEqual(len(preparations), 3 if reuse else 7)
                            self.assertEqual(len(reads), 7)
                            self.assertIs(levels[0].xyz, levels[1].xyz)
                            self.assertIs(levels[0].mask, levels[1].mask)
                            if reuse:
                                a, b, c, d, e, f, g = (entry[3] for entry in reads)
                                self.assertIs(a, b)
                                self.assertIs(a.safe_keys, c.safe_keys)
                                self.assertIs(a.has_key, c.has_key)
                                self.assertIsNone(a.positions)
                                self.assertIsNotNone(c.positions)
                                self.assertIs(d, e)
                                self.assertIsNone(d.positions)
                                self.assertIs(f, g)
                                self.assertIsNotNone(f.positions)
                                self.assertIsNot(c.safe_keys, d.safe_keys)
                                self.assertIsNot(d.safe_keys, f.safe_keys)
                                for idx, level in zip((0, 1, 2), (levels[0], levels[2], levels[3])):
                                    self.assertIs(preparations[idx][0], level.xyz)
                                    self.assertIs(preparations[idx][1], level.mask)
                            else:
                                self.assertTrue(all(entry[3] is None for entry in reads))
                            fwd_rng = torch.get_rng_state().clone()
                            loss = sum((t.features.float() * torch.linspace(
                                -.6, .7, t.features.numel()).reshape_as(t.features)).mean()
                                       for t in levels)
                            loss.backward()
                            if reuse:
                                self.assertEqual(len(preparations), 3)
                                # Replay receives exactly the original
                                # layout for that independent attention.
                                by_module = {m: layout for m, _, _, layout in reads[:7]}
                                self.assertTrue(all(layout is by_module[m]
                                                    for m, _, _, layout in reads[7:]))
                    finally:
                        for h in handles:
                            h.remove()
                    self.assertTrue(torch.isfinite(xyz.grad).all())
                    self.assertTrue((xyz.grad[~self.mask] == 0).all())
                    for level in levels:
                        self.assertTrue(torch.isfinite(level.features).all())
                        self.assertTrue((level.features[~level.mask] == 0).all())
                    results.append((tuple(t.features.detach() for t in levels),
                                    xyz.grad.clone(),
                                    tuple(None if p.grad is None else p.grad.clone()
                                          for p in parameters),
                                    fwd_rng, torch.get_rng_state().clone()))
                old, new = results
                for a, b in zip(old[0], new[0]):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                torch.testing.assert_close(old[1], new[1], rtol=3e-3, atol=2e-5)
                for a, b in zip(old[2], new[2]):
                    self.assertEqual(a is None, b is None)
                    if a is not None:
                        self.assertTrue(torch.isfinite(b).all())
                        torch.testing.assert_close(a, b, rtol=3e-3, atol=2e-5)
                self.assertTrue(torch.equal(old[3], new[3]))
                self.assertTrue(torch.equal(old[4], new[4]))

    def test_encoder_attention_layout_live_coordinates_and_isolation(self):
        from contextlib import nullcontext
        from rgformer import attention, encoder as implementation
        from rgformer.encoder import TokenSet

        model = deepcopy(self.model)
        block = model["encoder"]["block"]
        block.update(local_conv_layers=0, attention_pre_conv_layers=0,
                     attention_post_conv_layers=0, dropout=.1)
        block["channel_attention"]["enabled"] = False
        block["geometry_ema"]["enabled"] = False
        block["global_attention"].update(spatial_bias=True, dropout=.1)
        model["encoder"]["stages"] = [
            dict(tokens=16, channels=32, depth=1, neighbors=[4], heads=4),
            dict(tokens=16, channels=32, depth=1, neighbors=[4], heads=4,
                 global_attention={"enabled": False}),
            dict(tokens=16, channels=32, depth=1, neighbors=[4], heads=4)]
        model["memory"].update(fine_source_stage=0, coarse_source_stage=-1)
        model, _ = resolve_model_config(model, self.cfg["geometry"])
        torch.manual_seed(16503)
        encoder = Encoder(model)
        self.assertEqual(encoder.stem_max_neighbors, 0)
        mask = torch.arange(16)[None] < torch.tensor([[9], [0]])
        xyz0 = torch.randn(2, 16, 3)
        x0 = torch.randn(2, 16, 32)
        xyz0[~mask] = float("nan")
        x0[~mask] = float("nan")
        indices = torch.arange(16).expand_as(mask).masked_fill(~mask, 0)
        kwargs = dict(sampling_seed=42, grid_resolution=32,
                      compute=dict(self.compute, attention_query_chunk=4),
                      use_checkpoint=True)
        original = attention.prepare_attention_keys

        # Frozen learned weights still need live VJPs to the input
        # features and coordinates across independent biased blocks.
        encoder.requires_grad_(False)
        results = []
        for reuse in (False, True):
            x = x0.detach().clone().requires_grad_()
            xyz = xyz0.detach().clone().requires_grad_()
            tokens = TokenSet(x, xyz, mask, indices, indices)
            calls = []

            def prepare(positions, valid, **kw):
                layout = original(positions, valid, **kw)
                calls.append(layout)
                return layout

            policy = (nullcontext() if reuse else
                      patch.object(implementation._SharedEncoderAttention,
                                   "layout_for", return_value=None))
            torch.manual_seed(16504)
            with (policy,
                  patch.object(implementation, "prepare_attention_keys", prepare),
                  patch.object(attention, "prepare_attention_keys", prepare)):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out = encoder(tokens, None, **kwargs)[-1].features
                self.assertEqual(len(calls), 1 if reuse else 2)
                if reuse:
                    self.assertTrue(calls[0].positions.requires_grad)
                loss = (out.float() * torch.linspace(-.4, .8, out.numel()).reshape_as(out)).mean()
                loss.backward()
                if reuse:
                    self.assertEqual(len(calls), 1)
            for tensor in (out, x.grad, xyz.grad):
                self.assertTrue(torch.isfinite(tensor).all())
                self.assertTrue((tensor[~mask] == 0).all())
            self.assertGreater(xyz.grad.abs().sum().item(), 0.)
            self.assertTrue(all(p.grad is None for p in encoder.parameters()))
            results.append((out.detach(), x.grad, xyz.grad, torch.get_rng_state().clone()))
        torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
        for a, b in zip(results[0][1:3], results[1][1:3]):
            torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-6)
        self.assertTrue(torch.equal(results[0][3], results[1][3]))

        # Repeated forwards, even with identical values, never retain an
        # earlier sequence's layout or live coordinate graph.
        encoder.eval()
        with (torch.inference_mode(),
              patch.object(implementation, "prepare_attention_keys",
                           wraps=original) as shared):
            encoder(TokenSet(x0, xyz0, mask, indices, indices), None, **kwargs)
            encoder(TokenSet(x0.clone(), xyz0.clone(), mask.clone(), indices, indices),
                    None, **kwargs)
        self.assertEqual(shared.call_count, 2)
        self.assertIsNot(shared.call_args_list[0].args[0], shared.call_args_list[1].args[0])

        # One/no consumer retains the original independent/no-op path.
        for users in (0, 1):
            single = deepcopy(model)
            single["encoder"]["stages"][-1]["global_attention"] = {"enabled": False}
            single["encoder"]["stages"][0]["global_attention"] = {"enabled": bool(users)}
            module = Encoder(single).eval()
            with (torch.inference_mode(),
                  patch.object(implementation, "prepare_attention_keys",
                               side_effect=AssertionError("unexpected shared preparation")),
                  patch.object(attention, "prepare_attention_keys", wraps=original) as local):
                module(TokenSet(x0, xyz0, mask, indices, indices), None, **kwargs)
            self.assertEqual(local.call_count, users)

    def test_disabled_and_gate_only(self):
        from rgformer.config import effective_encoder_stage
        cfg = effective_encoder_stage(self.model,0)
        cfg["local_conv_layers"] = 0
        cfg["geometry_ema"]["enabled"] = False
        cfg["global_attention"]["enabled"] = False
        cfg["channel_attention"]["enabled"] = False
        x = torch.randn(1,4,32)
        xyz = torch.randn(1,4,3)
        mask = torch.tensor([[1,1,1,0]],dtype=torch.bool)
        b = GRCBlock(cfg,0).eval()
        out = b(x,xyz,mask,None,2,2)
        safe = x.masked_fill(~mask[...,None],0)
        torch.testing.assert_close(out,(safe+b.ffn_scale(b.ffn(b.ffn_norm(safe)))).masked_fill(~mask[...,None],0))
        self.assertFalse(hasattr(b,"local_norm"))
        self.assertFalse(hasattr(b,"attention"))
        cfg["channel_attention"]["enabled"] = True
        b = GRCBlock(cfg,0).eval()
        geometry = Neighborhood.same_set(xyz,mask,max_neighbors=max(cfg["neighbors"]),query_chunk=2)
        self.assertEqual(len(b.local_gc),0)
        out = b(x,xyz,mask,geometry,2,2)
        out.square().sum().backward()
        self.assertIsNotNone(b.local_gate.first.weight.grad)

    def test_static_message_geometry_reuse_real_encoder_gradients(self):
        from rgformer import neighborhood as nb

        original_raw = Neighborhood.raw_edges
        original_desc = nb.observation_descriptor
        budget = nb._STATIC_MESSAGE_CACHE_ELEMENTS
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            modes = [(False, False)]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append((True, True))
            for bf16, cp in modes:
                with self.subTest(device=device, bf16=bf16, checkpoint=cp):
                    model = deepcopy(self.model)
                    # Reuse the same ordered set through multiple real
                    # stem and stage convolutions; independent EMA groups
                    # exercise distinct learned consumers of the geometry.
                    model["stem"]["conv_layers"] = 3
                    model["encoder"]["stages"][0]["depth"] = 2
                    model["encoder"]["stages"][0]["geometry_ema"] = {
                        "share_group_weights": False, "neighbors": [3, 7]}
                    model["encoder"]["block"]["dropout"] = .1
                    model["encoder"]["drop_path_max"] = .1
                    model["gc"]["dropout"] = .1
                    model, _ = resolve_model_config(model, self.cfg["geometry"])
                    torch.manual_seed(10002)
                    stem, encoder = Stem(model).to(device), Encoder(model).to(device)
                    xyz = self.xyz.to(device)
                    mask = self.mask.to(device)
                    # Coincident real records retain their own source
                    # identity; padding contains genuine nonfinite data.
                    xyz = xyz.clone()
                    xyz[:, 1] = xyz[:, 0]
                    compute = dict(self.compute, geometry_message_chunk=5,
                                   attention_query_chunk=5, knn_query_chunk=7)
                    results = []
                    for reuse in (False, True):
                        for module in (stem, encoder):
                            module.zero_grad(set_to_none=True)
                        calls = {}
                        desc_count = [0]
                        def raw(g, *args, **kwargs):
                            calls[g] = calls.get(g, 0) + 1
                            return original_raw(g, *args, **kwargs)
                        def descriptor(*args, **kwargs):
                            desc_count[0] += 1
                            return original_desc(*args, **kwargs)
                        torch.manual_seed(10003)
                        with (patch.object(nb, "_STATIC_MESSAGE_CACHE_ELEMENTS",
                                           budget if reuse else 0),
                              patch.object(Neighborhood, "raw_edges", raw),
                              patch.object(nb, "observation_descriptor", descriptor)):
                            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                levels = encode_observation_levels(
                                    stem, encoder, xyz, mask, sampling_seed=42,
                                    grid_resolution=32, compute=compute, use_checkpoint=cp)
                            # Not the nearly constant square of normalized
                            # activations. Exercise actual feature gradients.
                            loss = sum((t.features.float() * torch.linspace(
                                -.6, .7, t.features.numel(), device=device).reshape_as(
                                    t.features)).mean() for t in levels)
                            forward_count = (sum(calls.values()), desc_count[0])
                            fwd_rng = torch.get_rng_state().clone()
                            fwd_cuda = (torch.cuda.get_rng_state().clone()
                                        if device == "cuda" else None)
                            loss.backward()
                            complete_count = (sum(calls.values()), desc_count[0])
                        same_sets = [g for g in calls if g._cache_static_messages]
                        cross_sets = [g for g in calls if not g._cache_static_messages]
                        self.assertTrue(same_sets)
                        self.assertTrue(cross_sets)
                        for g in cross_sets:
                            self.assertEqual(g._message_elements, 0)
                            self.assertEqual(g._message_geometry, {})
                        for g in same_sets:
                            self.assertLessEqual(g._message_elements, budget if reuse else 0)
                            self.assertEqual(g._message_elements, sum(
                                a.numel()+b.numel() for a,b in g._message_geometry.values()))
                            for eta, radial in g._message_geometry.values():
                                self.assertEqual(eta.dtype, torch.float32)
                                self.assertEqual(radial.dtype, torch.float32)
                                self.assertFalse(eta.requires_grad)
                                self.assertFalse(radial.requires_grad)
                        if reuse:
                            self.assertTrue(any(g._message_elements > 0 for g in same_sets))
                        grads = {}
                        for prefix, module in (("stem", stem), ("encoder", encoder)):
                            for name,p in module.named_parameters():
                                if p.grad is not None:
                                    self.assertTrue(torch.isfinite(p.grad).all().item(), name)
                                grads[prefix+"."+name] = (None if p.grad is None else
                                                           p.grad.detach().clone())
                        self.assertGreater(stem.input_projection.weight.grad.abs().sum().item(), 0.)
                        for t in levels:
                            self.assertTrue(torch.isfinite(t.features).all().item())
                            self.assertTrue((t.features[~t.mask] == 0).all().item())
                        results.append((tuple(tuple(v.detach().clone() for v in t) for t in levels),
                            grads, forward_count, complete_count,
                            (fwd_rng,fwd_cuda,torch.get_rng_state().clone(),
                             torch.cuda.get_rng_state().clone() if device == "cuda" else None)))
                    old,new = results
                    self.assertLess(new[2][0], old[2][0])
                    self.assertLess(new[2][1], old[2][1])
                    self.assertLess(new[3][0], old[3][0])
                    self.assertLess(new[3][1], old[3][1])
                    for a,b in zip(old[0],new[0]):
                        for x,y in zip(a,b):
                            if x.is_floating_point():
                                torch.testing.assert_close(x,y,
                                    rtol=0 if device=="cpu" else 2e-5,
                                    atol=0 if device=="cpu" else 2e-6)
                            else:
                                self.assertTrue(torch.equal(x,y))
                    for name,a in old[1].items():
                        b = new[1][name]
                        self.assertEqual(a is None,b is None,name)
                        if a is not None:
                            torch.testing.assert_close(a,b,
                                rtol=0 if device=="cpu" else (2e-2 if bf16 else 3e-4),
                                atol=0 if device=="cpu" else 5e-6,msg=name)
                    for a,b in zip(old[4],new[4]):
                        self.assertEqual(a is None,b is None)
                        if a is not None:
                            self.assertTrue(torch.equal(a,b))

    def test_static_message_geometry_budget_and_scale_identity(self):
        from rgformer import neighborhood as nb
        xyz = torch.tensor([[[0.,0.,0.],[0.,0.,0.],[.1,.3,0.],
                             [.2,0.,.1],[float("nan")]*3]])
        mask = torch.tensor([[True,True,True,True,False]])
        opts = dict(radius_factor=1.5,use_eigenvalues=False,message_chunk=2)
        def make(reuse):
            return Neighborhood.same_set(xyz,mask,max_neighbors=4,query_chunk=2,
                                         cache_static_messages=reuse)
        # A 2-query, 2-key cache entry takes exactly 24 FP32 values.
        with patch.object(nb,"_STATIC_MESSAGE_CACHE_ELEMENTS",24):
            cached = make(True)
            uncached = make(False)
            p = cached.prepare([2,4],**opts)
            q = uncached.prepare([2,4],**opts)
            a = tuple(cached.iter_message_geometry(p,0,2,4))
            b = tuple(cached.iter_message_geometry(p,0,2,4))
            expected = tuple(uncached.iter_message_geometry(q,0,2,4))
            self.assertEqual(cached._message_elements,24)
            self.assertIs(a[0][0],b[0][0])
            self.assertIs(a[0][1],b[0][1])
            self.assertIsNot(a[1][0],b[1][0])
            for av,bv,ev in zip(a,b,expected):
                for x,y,z in zip(av,bv,ev):
                    torch.testing.assert_close(x,y,rtol=0,atol=0)
                    torch.testing.assert_close(x,z,rtol=0,atol=0)
            # Distinct scale configuration or maxK/chunk must not read
            # a cached array of incompatible geometry.
            for altered, start, end, k in (
                    (cached.prepare([2,4],**dict(opts,radius_factor=.5)),0,2,4),
                    (cached.prepare([2,4],**dict(opts,use_eigenvalues=True)),0,2,4),
                    (cached.prepare([2],**opts),0,2,2),
                    (p,2,4,4),(p,0,1,4)):
                result = tuple(cached.iter_message_geometry(altered,start,end,k))
                self.assertIsNot(result[0][0],a[0][0])
                for static,(eta,radial) in zip(altered.scales,result):
                    self.assertEqual(eta.shape[:3],static.mask[:,start:end].shape)
                    self.assertTrue(torch.isfinite(eta).all().item())
                    self.assertTrue(torch.isfinite(radial).all().item())
                self.assertEqual(cached._message_elements,24)
            # The padded anchor's eta stays finite zero; the radial value
            # follows the original formula, with mask applied in GC.
            eta,radial = tuple(cached.iter_message_geometry(p,4,5,4))[0]
            self.assertTrue((eta==0).all().item())
            self.assertTrue((radial==1).all().item())
            with torch.inference_mode():
                other = tuple(cached.iter_message_geometry(p,0,2,4))
                self.assertIsNot(other[0][0],a[0][0])
            self.assertEqual(cached._message_elements,24)
        # An explicit request to cache differentiable coordinates must
        # not cause a detached or stale coordinate graph.
        u = xyz[:,:4].clone().requires_grad_()
        dynamic = Neighborhood.same_set(u,mask[:,:4],max_neighbors=4,
                                        query_chunk=2,cache_static_messages=True)
        p = dynamic.prepare([2,4],**opts)
        a = tuple(dynamic.iter_message_geometry(p,0,2,4))
        self.assertFalse(dynamic._cache_static_messages)
        self.assertEqual(dynamic._message_geometry,{})
        self.assertTrue(all(x.requires_grad for pair in a for x in pair))
        sum(v.sum() for pair in a for v in pair).backward()
        self.assertTrue(torch.isfinite(u.grad).all().item())
        self.assertGreater(u.grad.abs().sum().item(),0.)

    def test_gc_residual_chunk_checkpoint_matches_whole_residual(self):
        from rgformer import convolution
        from rgformer.config import effective_module_gc
        from rgformer.encoder import GCResidual
        from torch.utils.checkpoint import checkpoint

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append(True)
            for bf16 in modes:
                for cross_set, frozen in ((False, False), (True, False), (True, True)):
                    with self.subTest(device=device, bf16=bf16,
                                      cross_set=cross_set, frozen=frozen):
                        cfg = effective_module_gc(self.model, "stem")
                        cfg.update(dropout=.15, include_unweighted_mean=True)
                        torch.manual_seed(10404)
                        module = GCResidual(8, 12 if cross_set else 8, (2, 5, 7),
                                            cfg, .1, cross_set=cross_set).to(device)
                        module.train(not frozen).requires_grad_(not frozen)
                        xyz = torch.randn(2, 11, 3, device=device)
                        xyz[:, 1] = xyz[:, 0]
                        mask = torch.arange(11, device=device)[None] < torch.tensor(
                            [[10], [4]], device=device)
                        xyz = xyz.masked_fill(~mask[..., None], float("nan"))
                        ids = torch.tensor([0, 1, 3, 5, 7, 9, 10], device=device)
                        x0 = torch.randn(2, 11, 8, device=device)
                        x0 = x0.masked_fill(~mask[..., None], float("nan"))
                        outputs = []
                        for split in (False, True):
                            if cross_set:
                                g = Neighborhood(xyz, mask, xyz[:, ids], mask[:, ids],
                                    ids[None].expand(2, -1), max_neighbors=7, query_chunk=3)
                            else:
                                g = Neighborhood.same_set(xyz, mask, max_neighbors=7,
                                    query_chunk=3, cache_static_messages=True)
                            x = x0.detach().clone().requires_grad_()
                            module.zero_grad(set_to_none=True)
                            calls, source_calls = [], []
                            def observe(fn, *args, **kw):
                                self.assertEqual(fn.__name__, "_aggregate_chunk")
                                self.assertFalse(kw["use_reentrant"])
                                self.assertTrue(kw["preserve_rng_state"])
                                calls.append(args)
                                return checkpoint(fn, *args, **kw)
                            handle = module.gc.source.register_forward_hook(
                                lambda *args: source_calls.append(1))
                            torch.manual_seed(10405)
                            try:
                                with patch.object(convolution, "checkpoint", observe):
                                    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                        y = (module(x, g, 3, use_checkpoint=True) if split
                                             else checkpoint(module, x, g, 3,
                                                             use_reentrant=False,
                                                             preserve_rng_state=True))
                                    self.assertEqual(len(source_calls), 1)
                                    if split:
                                        expected = [(i, min(i+3,g.anchor_count), 7)
                                                    for i in range(0,g.anchor_count,3)]
                                        self.assertEqual([a[-3:] for a in calls], expected)
                                        # All chunks receive the same live
                                        # source bank and point projections,
                                        # not replicated/detached projections.
                                        self.assertTrue(all(a[0] is calls[0][0] and
                                                            a[2] is calls[0][2]
                                                            for a in calls))
                                        self.assertTrue(calls[0][0].requires_grad)
                                    else:
                                        self.assertEqual(calls, [])
                                    fwd_rng = torch.get_rng_state().clone()
                                    fwd_cuda = (torch.cuda.get_rng_state().clone()
                                                if device=="cuda" else None)
                                    loss = (y.float() * torch.linspace(-.7,.8,y.numel(),
                                                device=device).reshape_as(y)).mean()
                                    loss.backward()
                            finally:
                                handle.remove()
                            self.assertEqual(len(source_calls),1 if split else 2)
                            self.assertTrue(torch.isfinite(y).all().item())
                            self.assertTrue((y[~g.anchor_mask] == 0).all().item())
                            self.assertTrue(torch.isfinite(x.grad).all().item())
                            self.assertTrue((x.grad[~mask] == 0).all().item())
                            self.assertGreater(x.grad.abs().sum().item(),0.)
                            outputs.append((y.detach(), loss.detach(), x.grad.clone(),
                                {name:(p.grad.clone() if p.grad is not None else None)
                                 for name,p in module.named_parameters()},
                                (fwd_rng,fwd_cuda,torch.get_rng_state().clone(),
                                 torch.cuda.get_rng_state().clone() if device=="cuda" else None)))
                        a,b = outputs
                        value_tol = (dict(rtol=0,atol=0) if device=="cpu" else
                                     dict(rtol=.02 if bf16 else 2e-5,atol=2e-6))
                        grad_tol = dict(rtol=.02 if bf16 else 5e-5,
                                        atol=2e-5 if bf16 else 2e-6)
                        for v,w in zip(a[:2],b[:2]):
                            torch.testing.assert_close(v,w,**value_tol)
                        torch.testing.assert_close(a[2],b[2],**grad_tol)
                        for name,v in a[3].items():
                            w=b[3][name]
                            self.assertEqual(v is None,w is None,name)
                            if v is not None:
                                self.assertTrue(torch.isfinite(w).all().item(),name)
                                torch.testing.assert_close(v,w,**grad_tol,msg=name)
                        for v,w in zip(a[4],b[4]):
                            self.assertEqual(v is None,w is None)
                            if v is not None:
                                self.assertTrue(torch.equal(v,w))
                        if frozen:
                            self.assertTrue(all(p.grad is None for p in module.parameters()))
                        else:
                            self.assertGreater(module.gc.source.weight.grad.abs().sum().item(),0.)

    def test_gc_residual_checkpoint_fallback_and_no_grad(self):
        from rgformer import encoder, convolution
        from rgformer.config import effective_module_gc
        from torch.utils.checkpoint import checkpoint
        module = encoder.GCResidual(4,4,(2,3),effective_module_gc(self.model,"stem"),.1)
        xyz = torch.randn(1,5,3)
        mask = torch.ones(1,5,dtype=torch.bool)
        for live, chunk in ((False,5),(True,2)):
            u=xyz.clone().requires_grad_(live)
            g=Neighborhood.same_set(u,mask,max_neighbors=3,query_chunk=2)
            x=torch.randn(1,5,4,requires_grad=True)
            with (patch.object(encoder,"checkpoint",wraps=checkpoint) as cp,
                  patch.object(convolution,"checkpoint",
                      side_effect=AssertionError("chunk replay on fallback"))):
                y=module(x,g,chunk,use_checkpoint=True)
                self.assertEqual(cp.call_count,1)
                self.assertEqual(cp.call_args.args[0].__name__,"_residual")
                y.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all().item())
                if live:
                    self.assertIsNotNone(u.grad)
                    self.assertTrue(torch.isfinite(u.grad).all().item())
        module.eval()
        g=Neighborhood.same_set(xyz,mask,max_neighbors=3,query_chunk=2)
        with (torch.no_grad(),patch.object(encoder,"checkpoint",
                    side_effect=AssertionError("checkpoint in no_grad")),
              patch.object(convolution,"checkpoint",
                    side_effect=AssertionError("chunk checkpoint in no_grad"))):
            y=module(x,g,2,use_checkpoint=True)
            ref=module(x,g,2)
        torch.testing.assert_close(y,ref,rtol=0,atol=0)

    def test_grc_residual_checkpoints_match_whole_block(self):
        from rgformer import encoder as implementation
        from rgformer.config import effective_encoder_stage
        from torch.utils.checkpoint import checkpoint

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append(True)
            for bf16 in modes:
                for local, global_, frozen in ((True, True, False),
                                               (True, True, True),
                                               (False, True, False),
                                               (True, False, False),
                                               (False, False, True)):
                    with self.subTest(device=device, bf16=bf16, local=local,
                                      global_=global_, frozen=frozen):
                        cfg = effective_encoder_stage(self.model, 0)
                        cfg["dropout"] = .15
                        cfg["gc"]["dropout"] = .1
                        cfg["ffn"]["dropout"] = .2
                        cfg["global_attention"]["dropout"] = .1
                        if not local:
                            cfg["local_conv_layers"] = 0
                            cfg["channel_attention"]["enabled"] = False
                            cfg["geometry_ema"]["enabled"] = False
                        cfg["global_attention"]["enabled"] = global_
                        torch.manual_seed(10103)
                        module = GRCBlock(cfg, .1).to(device).train(not frozen)
                        module.requires_grad_(not frozen)
                        xyz = self.xyz[:, :11].to(device)
                        mask = self.mask[:, :11].to(device)
                        x0 = torch.randn(2, 11, cfg["channels"], device=device)
                        x0[~mask] = float("nan")
                        reference = torch.randn_like(x0)
                        states = []
                        for split in (False, True):
                            module.zero_grad(set_to_none=True)
                            x = x0.detach().clone().requires_grad_()
                            geom = (Neighborhood.same_set(xyz, mask,
                                max_neighbors=max(cfg["neighbors"]), query_chunk=4,
                                cache_static_messages=True) if local or global_ else None)
                            args = (x, xyz, mask, geom, 4, 3)
                            torch.manual_seed(10104)
                            # Observe real checkpoint boundaries; preserve the
                            # actual PyTorch checkpoint implementation.
                            names = []
                            def observed(fn, *a, **kw):
                                names.append(fn.__name__)
                                self.assertFalse(kw["use_reentrant"])
                                self.assertTrue(kw["preserve_rng_state"])
                                return checkpoint(fn, *a, **kw)
                            # Preserve the EC-101 residual-level comparison
                            # as a separate regression from EC-105's finer
                            # static multi-chunk policy.
                            with (patch.object(implementation, "_checkpoint_static_chunks",
                                               return_value=False),
                                  patch.object(implementation, "checkpoint", observed)):
                                with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                    out = (module(*args, use_checkpoint=True) if split
                                           else checkpoint(module, *args, use_reentrant=False,
                                                           preserve_rng_state=True))
                                rng = torch.get_rng_state().clone()
                                cuda_rng = (torch.cuda.get_rng_state().clone()
                                            if device == "cuda" else None)
                                loss = (out.float() * reference).mean()
                                loss.backward()
                            if split:
                                want = ((["_local_residual"] if local else []) +
                                        (["_global_residual"] if global_ else []) +
                                        ["_ffn_residual"])
                                self.assertEqual(names, want)
                            else:
                                self.assertEqual(names, [])
                            self.assertTrue(torch.isfinite(out).all().item())
                            self.assertTrue(torch.isfinite(x.grad).all().item())
                            self.assertTrue((x.grad[~mask] == 0).all().item())
                            states.append((out.detach(), loss.detach(), x.grad.clone(),
                                [p.grad.detach().clone() if p.grad is not None else None
                                 for p in module.parameters()],
                                (rng, cuda_rng, torch.get_rng_state().clone(),
                                 torch.cuda.get_rng_state().clone() if device=="cuda" else None)))
                        a, b = states
                        # Same model and input on the same backend. CUDA
                        # reductions need not be bitwise deterministic.
                        tol = (dict(rtol=0, atol=0) if device == "cpu" else
                               dict(rtol=.02 if bf16 else 3e-4,
                                    atol=2e-5 if bf16 else 5e-6))
                        for v, w in zip(a[:3], b[:3]):
                            torch.testing.assert_close(v, w, **tol)
                        for v, w in zip(a[3], b[3]):
                            self.assertEqual(v is None, w is None)
                            if v is not None:
                                self.assertTrue(torch.isfinite(w).all().item())
                                torch.testing.assert_close(v, w, **tol)
                        for v, w in zip(a[4], b[4]):
                            self.assertEqual(v is None, w is None)
                            if v is not None:
                                self.assertTrue(torch.equal(v, w))
                        if frozen:
                            self.assertTrue(all(v is None for v in b[3]))
                            self.assertGreater(b[2].abs().sum().item(), 0.)
                        else:
                            self.assertTrue(any(v is not None and v.abs().sum().item() > 0.
                                                for v in b[3]))

    def test_grc_static_chunk_replay_matches_residual_checkpoints(self):
        from rgformer import encoder as implementation, convolution, attention
        from rgformer.config import effective_encoder_stage
        from torch.utils.checkpoint import checkpoint

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            modes = [False]
            if device == "cpu" or torch.cuda.is_bf16_supported():
                modes.append(True)
            for bf16 in modes:
                for shared, frozen, local_gc, global_gc in (
                        (True, False, True, True),
                        (False, False, True, True),
                        (True, True, True, True),
                        (False, False, False, True),
                        (True, False, True, False)):
                    with self.subTest(device=device, bf16=bf16, shared=shared,
                                      frozen=frozen, local_gc=local_gc,
                                      global_gc=global_gc):
                        cfg = effective_encoder_stage(self.model, 0)
                        cfg["dropout"] = .15
                        cfg["gc"].update(dropout=.1, include_unweighted_mean=True)
                        cfg["ffn"]["dropout"] = .2
                        cfg["global_attention"]["dropout"] = .1
                        cfg["geometry_ema"]["share_group_weights"] = shared
                        if not local_gc:
                            cfg["local_conv_layers"] = 0
                            cfg["geometry_ema"]["geometry_conv_layers"] = 0
                        if not global_gc:
                            cfg["attention_pre_conv_layers"] = 0
                            cfg["attention_post_conv_layers"] = 0
                        torch.manual_seed(10503)
                        module = GRCBlock(cfg, .1).to(device).train(not frozen)
                        module.requires_grad_(not frozen)
                        xyz = self.xyz[:, :11].to(device).clone()
                        xyz[:, 1] = xyz[:, 0]
                        mask = self.mask[:, :11].to(device)
                        xyz = xyz.masked_fill(~mask[..., None], float("nan"))
                        x0 = torch.randn(2, 11, cfg["channels"], device=device)
                        x0 = x0.masked_fill(~mask[..., None], float("nan"))
                        upstream = torch.randn_like(x0)
                        gc_layers = tuple(m for m in module.modules()
                                          if isinstance(m, convolution.GeometryConvolution))
                        results = []
                        for split in (False, True):
                            module.zero_grad(set_to_none=True)
                            x = x0.detach().clone().requires_grad_()
                            geom = Neighborhood.same_set(xyz, mask,
                                max_neighbors=max(cfg["neighbors"]), query_chunk=4,
                                cache_static_messages=True)
                            args = (x, xyz, mask, geom, 4, 3)
                            calls, edge_calls, attention_calls = [], [], []
                            sources = dict.fromkeys(gc_layers, 0)
                            def record_source(layer):
                                def hook(*args):
                                    sources[layer] += 1
                                return hook
                            handles = [layer.source.register_forward_hook(
                                record_source(layer)) for layer in gc_layers]
                            def residual_cp(fn, *args, **kwargs):
                                calls.append(fn.__name__)
                                self.assertFalse(kwargs["use_reentrant"])
                                self.assertTrue(kwargs["preserve_rng_state"])
                                return checkpoint(fn, *args, **kwargs)
                            def chunk_cp(fn, *args, **kwargs):
                                self.assertEqual(fn.__name__, "_aggregate_chunk")
                                self.assertFalse(kwargs["use_reentrant"])
                                self.assertTrue(kwargs["preserve_rng_state"])
                                edge_calls.append((fn.__self__, args))
                                return checkpoint(fn, *args, **kwargs)
                            def attention_cp(fn, *args, **kwargs):
                                self.assertEqual(fn.__name__, "_attend_chunk")
                                self.assertFalse(kwargs["use_reentrant"])
                                self.assertTrue(kwargs["preserve_rng_state"])
                                attention_calls.append(args)
                                return checkpoint(fn, *args, **kwargs)
                            policy = implementation._checkpoint_static_chunks
                            torch.manual_seed(10504)
                            try:
                                with (patch.object(implementation, "_checkpoint_static_chunks",
                                    side_effect=policy if split else lambda *a: False),
                                    patch.object(implementation, "checkpoint", residual_cp),
                                    patch.object(convolution, "checkpoint", chunk_cp),
                                    patch.object(attention, "checkpoint", attention_cp)):
                                    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                        y = module(*args, use_checkpoint=True)
                                    self.assertTrue(all(v == 1 for v in sources.values()))
                                    if split:
                                        wanted = ([] if local_gc else ["_local_residual"]) + (
                                            [] if global_gc else ["_global_residual"]) + ["_ffn_residual"]
                                        self.assertEqual(calls, wanted)
                                        self.assertEqual([a[0].shape[-2] for a in attention_calls],
                                                         [3,3,3,2] if global_gc else [])
                                        if global_gc:
                                            self.assertTrue(all(
                                                a[1] is attention_calls[0][1] and
                                                a[2] is attention_calls[0][2] and
                                                a[1].shape[-2] == 11 for a in attention_calls))
                                        self.assertEqual(len(edge_calls), len(gc_layers)*3)
                                        for layer in gc_layers:
                                            entries = [a for m,a in edge_calls if m is layer]
                                            self.assertEqual([a[-3:-1] for a in entries],
                                                             [(0,4),(4,8),(8,11)])
                                            self.assertTrue(all(a[0] is entries[0][0]
                                                                and a[2] is entries[0][2]
                                                                for a in entries))
                                            self.assertTrue(entries[0][0].requires_grad)
                                    else:
                                        self.assertEqual(calls, ["_local_residual",
                                            "_global_residual","_ffn_residual"])
                                        self.assertEqual(edge_calls, [])
                                        self.assertEqual(attention_calls, [])
                                    fwd_rng = torch.get_rng_state().clone()
                                    fwd_cuda = (torch.cuda.get_rng_state().clone()
                                                if device=="cuda" else None)
                                    loss = (y.float()*upstream).mean()
                                    loss.backward()
                            finally:
                                for h in handles:
                                    h.remove()
                            self.assertTrue(all(v == (1 if split else 2)
                                                for v in sources.values()))
                            self.assertTrue(torch.isfinite(y).all().item())
                            self.assertTrue(torch.isfinite(x.grad).all().item())
                            self.assertTrue((x.grad[~mask] == 0).all().item())
                            self.assertGreater(x.grad.abs().sum().item(),0.)
                            results.append((y.detach(),loss.detach(),x.grad.clone(),
                                {name:(p.grad.clone() if p.grad is not None else None)
                                 for name,p in module.named_parameters()},
                                (fwd_rng,fwd_cuda,torch.get_rng_state().clone(),
                                 torch.cuda.get_rng_state().clone() if device=="cuda" else None)))
                        old,new = results
                        value_tol = (dict(rtol=0,atol=0) if device=="cpu" else
                                     dict(rtol=.02 if bf16 else 2e-5,atol=2e-6))
                        grad_tol = dict(rtol=.02 if bf16 else 5e-5,
                                        atol=2e-5 if bf16 else 2e-6)
                        for a,b in zip(old[:2],new[:2]):
                            torch.testing.assert_close(a,b,**value_tol)
                        torch.testing.assert_close(old[2],new[2],**grad_tol)
                        for name,a in old[3].items():
                            b = new[3][name]
                            self.assertEqual(a is None,b is None,name)
                            if a is not None:
                                self.assertTrue(torch.isfinite(b).all().item(),name)
                                torch.testing.assert_close(a,b,**grad_tol,msg=name)
                        for a,b in zip(old[4],new[4]):
                            self.assertEqual(a is None,b is None)
                            if a is not None:
                                self.assertTrue(torch.equal(a,b))
                        if frozen:
                            self.assertTrue(all(p.grad is None for p in module.parameters()))
                        else:
                            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0
                                                for p in module.parameters()))

    def test_grc_chunk_checkpoint_single_chunk_and_live_geometry_fallback(self):
        from rgformer import encoder as implementation, convolution, attention
        from rgformer.config import effective_encoder_stage
        from torch.utils.checkpoint import checkpoint

        cfg = effective_encoder_stage(self.model, 0)
        module = GRCBlock(cfg,0.).eval()
        xyz = self.xyz[:, :5]
        mask = self.mask[:, :5]
        for live,chunk in ((False,5),(True,2)):
            u = xyz.detach().clone().requires_grad_(live)
            geom = Neighborhood.same_set(u,mask,max_neighbors=max(cfg["neighbors"]),
                                         query_chunk=2)
            x = torch.randn(2,5,cfg["channels"],requires_grad=True)
            with (patch.object(implementation,"checkpoint",wraps=checkpoint) as cp,
                  patch.object(convolution,"checkpoint",
                      side_effect=AssertionError("chunk checkpoint on fallback"))):
                y = module(x,u,mask,geom,chunk,2,use_checkpoint=True)
                self.assertEqual([call.args[0].__name__ for call in cp.call_args_list],
                    ["_local_residual","_global_residual","_ffn_residual"])
                (y.float()*torch.linspace(-.5,.7,y.numel()).reshape_as(y)).mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all().item())
                if live:
                    self.assertIsNotNone(u.grad)
                    self.assertTrue(torch.isfinite(u.grad).all().item())
        geom = Neighborhood.same_set(xyz,mask,max_neighbors=max(cfg["neighbors"]),
                                     query_chunk=2,cache_static_messages=True)
        with (patch.object(implementation,"checkpoint",wraps=checkpoint) as cp,
              patch.object(attention,"checkpoint",
                           side_effect=AssertionError("single attention block replay"))):
            y = module(x,xyz,mask,geom,2,5,use_checkpoint=True)
            self.assertEqual([c.args[0].__name__ for c in cp.call_args_list],
                             ["_global_attention","_ffn_residual"])
            y.square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all().item())

        with (torch.no_grad(),patch.object(implementation,"checkpoint",
                side_effect=AssertionError("checkpoint in no_grad")),
              patch.object(convolution,"checkpoint",
                side_effect=AssertionError("chunk checkpoint in no_grad"))):
            y = module(x,xyz,mask,geom,2,2,use_checkpoint=True)
            ref = module(x,xyz,mask,geom,2,2)
        torch.testing.assert_close(y,ref,rtol=0,atol=0)

    def test_grc_checkpoint_no_grad_does_not_replay(self):
        from rgformer import encoder as implementation
        from rgformer.config import effective_encoder_stage
        cfg = effective_encoder_stage(self.model, 0)
        module = GRCBlock(cfg, 0.).eval()
        xyz, mask = self.xyz[:, :11], self.mask[:, :11]
        x = torch.randn(2, 11, cfg["channels"])
        geom = Neighborhood.same_set(xyz, mask, max_neighbors=max(cfg["neighbors"]),
                                     query_chunk=4, cache_static_messages=True)
        with (torch.no_grad(), patch.object(implementation, "checkpoint",
                                            side_effect=AssertionError("checkpoint in no_grad"))):
            actual = module(x, xyz, mask, geom, 4, 3, use_checkpoint=True)
            expected = module(x, xyz, mask, geom, 4, 3)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_checkpoint_and_runtime_chunks(self):
        self.model["encoder"]["block"]["dropout"] = .1
        self.model["encoder"]["drop_path_max"] = .1
        stem, encoder = Stem(self.model), Encoder(self.model)
        stem2, encoder2 = deepcopy(stem), deepcopy(encoder)
        torch.manual_seed(91)
        levels = self.forward(stem,encoder)
        loss = sum(t.features.square().mean() for t in levels)
        loss.backward()
        torch.manual_seed(91)
        other = self.forward(stem2,encoder2,use_checkpoint=True)
        sum(t.features.square().mean() for t in other).backward()
        for a,b in zip(levels,other):
            torch.testing.assert_close(a.features,b.features)
        for p,q in zip(list(stem.parameters())+list(encoder.parameters()),
                       list(stem2.parameters())+list(encoder2.parameters())):
            self.assertEqual(p.grad is None,q.grad is None)
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())
                torch.testing.assert_close(p.grad,q.grad,rtol=3e-4,atol=5e-6)
        stem.eval();encoder.eval()
        with torch.no_grad():
            base = self.forward(stem,encoder)
            self.compute = dict(self.compute,geometry_message_chunk=3,attention_query_chunk=5,knn_query_chunk=4)
            changed = self.forward(stem,encoder)
        for a,b in zip(base,changed):
            torch.testing.assert_close(a.features,b.features,rtol=2e-5,atol=5e-6)

    def _bf16(self, device):
        self.xyz, self.mask = self.xyz.to(device), self.mask.to(device)
        stem, encoder = Stem(self.model).to(device), Encoder(self.model).to(device)
        with torch.autocast(device,dtype=torch.bfloat16):
            levels = self.forward(stem,encoder,use_checkpoint=True)
        loss = sum(t.features.float().square().mean() for t in levels)
        loss.backward()
        for p in list(stem.parameters()) + list(encoder.parameters()):
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())
        self.assertTrue(torch.isfinite(levels[-1].features).all())
        self.assertGreater(stem.input_projection.weight.grad.abs().sum().item(),0)

    def test_cpu_bf16(self):
        self._bf16("cpu")

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "target CUDA BF16 device unavailable")
    def test_cuda_bf16(self):
        self._bf16("cuda")
