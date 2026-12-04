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
    def test_native_sdpa_mask_dropout_and_full_prefix(self):
        from rgformer.attention import _attention_sdpa

        torch.manual_seed(40001)
        q = torch.randn(2, 3, 1, 4, requires_grad=True)
        k = torch.randn(2, 3, 6, 4, requires_grad=True)
        v = torch.randn_like(k).requires_grad_()
        # The only query is the current incremental token. It must read
        # the entire supplied prefix, not just its first key.
        valid = torch.tensor([[True, False, True, True, False, True],
                              [True, True, True, True, True, True]])[:, None, None, :]
        for biased in (False, True):
            with self.subTest(biased=biased):
                bias = torch.randn(2, 3, 1, 6, requires_grad=True)
                mask = bias.masked_fill(~valid, -torch.inf) if biased else valid
                variables = (q, k, v, bias) if biased else (q, k, v)
                score = q @ k.transpose(-2, -1) / 2
                if biased:
                    score = score + bias
                expected = score.masked_fill(~valid, -torch.inf).softmax(-1) @ v
                result = _attention_sdpa(q, k, v, attn_mask=mask,
                                         dropout_p=.35, training=False)
                torch.testing.assert_close(result, expected)
                grads = torch.autograd.grad(result.square().sum(), variables,
                                            retain_graph=True)
                ref_grads = torch.autograd.grad(expected.square().sum(), variables,
                                                retain_graph=True)
                for actual, ref in zip(grads, ref_grads):
                    torch.testing.assert_close(actual, ref, rtol=2e-5, atol=2e-6)
                self.assertGreater(grads[2][:, :, -1].abs().sum().item(), 0.)
                # The native backend owns the dropout RNG. Evaluation
                # must neither drop weights nor consume its RNG.
                state = torch.get_rng_state().clone()
                repeat = _attention_sdpa(q, k, v, attn_mask=mask,
                                         dropout_p=.35, training=False)
                torch.testing.assert_close(repeat, result)
                self.assertTrue(torch.equal(torch.get_rng_state(), state))
                torch.manual_seed(40002)
                train = _attention_sdpa(q, k, v, attn_mask=mask,
                                        dropout_p=.35, training=True)
                torch.manual_seed(40002)
                native = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, dropout_p=.35, is_causal=False)
                torch.testing.assert_close(train, native)
                self.assertFalse(torch.equal(train, result))
                for grad in torch.autograd.grad(train.square().sum(), variables):
                    self.assertTrue(torch.isfinite(grad).all())

    def test_unbiased_multichunk_empty_memory_and_projection_reuse(self):
        torch.manual_seed(40003)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=3, qkv_bias=True, spatial_bias=False,
                   dropout=.3, projection_dropout=.2)
        for amp in (False, True):
            with self.subTest(bf16=amp):
                module = SpatialAttention(5, 7, 2, cfg).eval()
                qm = torch.tensor([[True, False, True, True, True],
                                   [True, True, True, True, True]])
                km = torch.tensor([[False, True, True, False, True, True],
                                   [False]*6])
                q = torch.randn(2, 5, 5).masked_fill(~qm[..., None], float("nan"))
                k = torch.randn(2, 6, 7).masked_fill(~km[..., None], float("nan"))
                q.requires_grad_()
                k.requires_grad_()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                    kv = module.project_kv(k, km, use_checkpoint=True)
                    # Both chunks reuse this exact bank, with no geometry.
                    result = module.attend_projected(q, None, qm, None, km, kv,
                                                     query_chunk=2,
                                                     checkpoint_chunks=True)
                    whole = module(q, None, qm, k, None, km, query_chunk=8)
                    # Reference physically removes all padding and the
                    # entirely empty sample. Every remaining key is read.
                    qi = module._heads(module.q(q[:1, qm[0]]))
                    ki = module._heads(module.k(k[:1, km[0]]))
                    vi = module._heads(module.v(k[:1, km[0]]))
                    with torch.autocast("cpu", enabled=False):
                        weights = (qi.float() @ ki.float().transpose(-2, -1)
                                   / (3**.5)).softmax(-1)
                        attended = (weights @ vi.float()).to(qi.dtype)
                    ref = module.out(attended.transpose(1, 2).reshape(1, -1, 6))
                active = qm & km.any(-1, keepdim=True)
                self.assertTrue((result[~active] == 0).all())
                tol = dict(rtol=.025, atol=.004) if amp else dict(rtol=3e-5, atol=3e-6)
                torch.testing.assert_close(result, whole, **tol)
                torch.testing.assert_close(result[active], ref[0], **tol)
                variables = (q, k, *module.parameters())
                grads = torch.autograd.grad(result.float().square().sum(), variables)
                ref_grads = torch.autograd.grad(whole.float().square().sum(), variables)
                # Avoid Tensor equality when locating a parameter.
                key_weight_grad = next(g for v, g in zip(variables, ref_grads)
                                       if v is module.k.weight)
                for variable, actual, expected in zip(variables, grads, ref_grads):
                    self.assertTrue(torch.isfinite(actual).all())
                    if amp:
                        # BF16 query-chunk reduction changes rounding. K bias
                        # is a common logit shift, with zero exact gradient.
                        if variable is module.k.bias:
                            scale = torch.linalg.vector_norm(key_weight_grad)
                            self.assertLessEqual(torch.linalg.vector_norm(actual).item(),
                                                 .025 * scale.item() + 1e-6)
                            self.assertLessEqual(torch.linalg.vector_norm(expected).item(),
                                                 .025 * scale.item() + 1e-6)
                        else:
                            scale = torch.linalg.vector_norm(expected)
                        error = torch.linalg.vector_norm(actual - expected)
                        self.assertLessEqual(error.item(), .025 * scale.item() + 1e-6)
                    else:
                        torch.testing.assert_close(actual, expected, **tol)
                self.assertTrue((grads[0][~active] == 0).all())
                self.assertTrue((grads[1][~km] == 0).all())
                self.assertGreater(grads[1][0, -1].abs().sum().item(), 0.)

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
        # Real pairs cancel the first affine bias; ignored pairs still
        # have nonzero learned biases. Compare with physically removed
        # rows, using ordinary geometry under the native FP32 contract.
        torch.manual_seed(49)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=1, spatial_bias=True, bias_hidden_dims=[1, 1],
                   dropout=0.0, projection_dropout=0.0)
        module = SpatialAttention(1, 1, 1, cfg).eval()
        with torch.no_grad():
            module.bias.first.weight.zero_()
            module.bias.first.weight[0, 0] = 1.
            module.bias.first.bias.fill_(2.0)
            module.bias.linears[1].weight.fill_(2.)
            module.bias.linears[1].bias.zero_()
            module.bias.last.weight.fill_(1.)
            module.bias.last.bias.zero_()
        ref = deepcopy(module)
        q = torch.tensor([[[float("nan")], [.2]], [[.3], [.4]]], requires_grad=True)
        k = torch.tensor([[[float("inf")], [.5], [1.]], [[.2], [.3], [.4]]],
                         requires_grad=True)
        qp = torch.tensor([[[float("nan"), 0., 0.], [-2.0, 0., 0.]],
                           [[2.0, 0., 0.], [3.0, 0., 0.]]], requires_grad=True)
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

    def test_native_spatial_descriptors_and_coordinate_gradients(self):
        from rgformer.attention import _spatial_edge_features, prepare_attention_keys
        torch.manual_seed(39901)
        qm = torch.tensor([[1, 1, 0, 1], [1, 0, 1, 1]], dtype=torch.bool)
        km = torch.tensor([[1, 0, 1, 1, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
        active = qm & km.any(-1, keepdim=True)
        q0 = torch.randn(2, 3, 4).transpose(1, 2)
        k0 = torch.randn(2, 3, 5).transpose(1, 2)
        q0[0, 0] = k0[0, 2]
        q0[~qm] = float("nan")
        k0[~km] = float("nan")
        upstream = torch.randn(2, 4, 5, 4)
        valid = active[:, :, None] & km[:, None, :]
        # Independent FP64 formula, with invalid coordinates isolated first.
        q64 = q0.double().masked_fill(~active[..., None], 0).requires_grad_()
        k64 = k0.double().masked_fill(~km[..., None], 0).requires_grad_()
        delta = (q64[:, :, None] - k64[:, None]).masked_fill(~valid[..., None], 0)
        reference = torch.cat((delta, torch.linalg.vector_norm(delta, dim=-1, keepdim=True)), -1)
        expected_grads = torch.autograd.grad(reference, (q64, k64), upstream.double())
        for amp in (False, True):
            for live in (False, True):
                with self.subTest(amp=amp, live=live):
                    q = q0.clone().requires_grad_(live)
                    k = k0.clone().requires_grad_(live)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                        kp = prepare_attention_keys(k, km, spatial_bias=True).positions
                        qp = q.float().masked_fill(~active[..., None], 0)
                        pair = _spatial_edge_features(qp, kp, active, km)
                    self.assertEqual(pair.features.dtype, torch.float32)
                    self.assertTrue(torch.equal(pair.valid, valid))
                    torch.testing.assert_close(pair.features, reference.float(), rtol=2e-6, atol=2e-7)
                    self.assertTrue((pair.features[~valid] == 0).all())
                    self.assertTrue((pair.features[0, 0, 2] == 0).all())
                    if live:
                        grads = torch.autograd.grad(pair.features, (q, k), upstream)
                        for g, e in zip(grads, expected_grads):
                            torch.testing.assert_close(g, e.float(), rtol=2e-5, atol=2e-6)

    def test_static_distance_cache_budget_and_identity(self):
        from rgformer import attention
        torch.manual_seed(39902)
        mask = torch.tensor([[1, 0, 1, 1, 1, 0, 1], [0]*7], dtype=torch.bool)
        xyz = torch.randn(2, 7, 3)
        xyz[0, 2] = xyz[0, 0]
        xyz[~mask] = float("nan")
        layout = attention.prepare_attention_keys(xyz, mask, spatial_bias=True)
        # One full 3-row block and the independent one-row tail fit (224 B).
        with patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", 224):
            bank = attention._prepare_static_attention_pairs(layout, mask, query_chunk=3)
        self.assertIs(bank.positions, layout.positions)
        self.assertIs(bank.mask, mask)
        self.assertEqual([d is not None for d in bank.chunks], [True, False, True])
        self.assertEqual(sum(d.numel()*d.element_size() for d in bank.chunks if d is not None), 224)
        for start, dist in zip(range(0, 7, 3), bank.chunks):
            if dist is None:
                continue
            end = min(start+3, 7)
            args = (layout.positions[:, start:end], layout.positions, mask[:, start:end], mask)
            direct = attention._spatial_edge_features(*args)
            cached = attention._spatial_edge_features(*args, distance=dist)
            torch.testing.assert_close(cached.features, direct.features, rtol=2e-6, atol=2e-7)
            self.assertTrue((dist[~direct.valid] == 0).all())
            self.assertEqual(dist.dtype, torch.float32)
            self.assertFalse(dist.requires_grad)
        with patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", 55):
            self.assertIsNone(attention._prepare_static_attention_pairs(layout, mask, query_chunk=3))
        live = attention.prepare_attention_keys(xyz.clone().requires_grad_(), mask, spatial_bias=True)
        self.assertIsNone(attention._prepare_static_attention_pairs(live, mask, query_chunk=3))
        # Real default 1024-token stage: two samples, 128-query partition.
        large = torch.randn(2, 1024, 3)
        large_mask = torch.ones(2, 1024, dtype=torch.bool)
        large_layout = attention.prepare_attention_keys(large, large_mask, spatial_bias=True)
        large_bank = attention._prepare_static_attention_pairs(large_layout, large_mask, query_chunk=128)
        self.assertEqual([d is not None for d in large_bank.chunks], [True]+[False]*7)
        self.assertEqual(large_bank.chunks[0].shape, (2, 128, 1024, 1))
        self.assertEqual(large_bank.chunks[0].numel()*4, attention._STATIC_ATTENTION_PAIR_BYTES)
        # Cache consumption is valid only for the original same-set query and mask.
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=2, spatial_bias=True, dropout=0., projection_dropout=0.)
        model = SpatialAttention(4, 4, 2, cfg).eval()
        features = torch.randn(2, 7, 4)
        layout = layout._replace(same_set_pairs=bank)
        for qp, query_mask, chunk, expect in (
                (xyz, mask, 3, [True, False, True]),
                (xyz.clone(), mask, 3, [False]*3),
                (xyz, mask.clone(), 3, [False]*3),
                (xyz, mask, 4, [False]*2)):
            with torch.no_grad(), patch.object(attention, "_spatial_edge_features",
                                              wraps=attention._spatial_edge_features) as edges:
                actual = model(features, qp, query_mask, features, xyz, mask,
                               query_chunk=chunk, key_layout=layout)
                self.assertEqual([c.kwargs.get("distance") is not None for c in edges.call_args_list], expect)
            with torch.no_grad():
                expected = model(features, qp, query_mask, features, xyz, mask, query_chunk=chunk)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)

    def test_live_spatial_coordinates_are_not_reused_after_update(self):
        from rgformer import attention
        torch.manual_seed(39903)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["global_attention"])
        cfg.update(head_dim=2, spatial_bias=True, dropout=0., projection_dropout=0.)
        module = SpatialAttention(4, 4, 2, cfg).eval()
        mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
        x = torch.randn(1, 4, 4, requires_grad=True)
        u = torch.randn(1, 4, 3, requires_grad=True)
        # A second live U differs nonuniformly from the first; its gradients
        # must flow through the update to the initial reference positions.
        step = torch.randn(1, 4, 3, requires_grad=True)
        u2 = u + .3 * step.tanh()
        for pos in (u, u2):
            layout = attention.prepare_attention_keys(pos, mask, spatial_bias=True)
            self.assertIsNone(attention._prepare_static_attention_pairs(layout, mask, query_chunk=2))
        first = module(x, u, mask, x, u, mask, query_chunk=2)
        second = module(x, u2, mask, x, u2, mask, query_chunk=2, checkpoint_chunks=True)
        direct = module(x, u2, mask, x, u2, mask, query_chunk=4)
        self.assertGreater((first-second).abs().sum().item(), 1e-5)
        torch.testing.assert_close(second, direct, rtol=2e-5, atol=2e-6)
        variables = (u, step, x, *module.parameters())
        g = torch.autograd.grad(second.square().sum(), variables, retain_graph=True)
        e = torch.autograd.grad(direct.square().sum(), variables)
        for actual, expected in zip(g, e):
            torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-6)
        self.assertGreater(g[0].abs().sum().item(), 0.)
        self.assertGreater(g[1].abs().sum().item(), 0.)
        self.assertTrue((g[0][~mask] == 0).all())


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
    def test_saturated_geometry_ema_gate(self):
        # Native FP32 sigmoid may saturate to exactly one (zero slope).
        # Negative saturation, valid-token direct paths and independent
        # group parameters must still follow the stored native formula.
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["geometry_ema"])
        cfg.update(enabled=True, geometry_conv_layers=0, pointwise_hidden_dims=[],
                   gate_scale_init=0., gate_bias_init=20.)
        for shared in (True, False):
            with self.subTest(shared=shared):
                cfg["share_group_weights"] = shared
                module = GeometryEMA(4, 2, cfg, lambda _: self.fail("unexpected GC"))
                with torch.no_grad():
                    for layer in module.pointwise:
                        layer.last.weight.zero_()
                        layer.last.bias.fill_(.5)
                    module.out.weight.copy_(torch.eye(4))
                    module.out.bias.zero_()
                    module.gate_bias[1] = -20.
                x = torch.tensor([[[2., 3., 4., 5.], [9., 9., 9., 9.],
                                   [6., 7., 8., 9.]]], requires_grad=True)
                mask = torch.tensor([[True, False, True]])
                y = module(x, mask, None, message_chunk=2)
                bias = module.gate_bias.detach().clone().requires_grad_()
                gate = bias.sigmoid().repeat_interleave(2)
                expected = ((1 - gate) * .5 + gate * x.detach()).masked_fill(
                    ~mask[..., None], 0)
                torch.testing.assert_close(y, expected, rtol=0, atol=0)
                expected.sum().backward()
                y.sum().backward()
                torch.testing.assert_close(module.gate_bias.grad, bias.grad,
                                           rtol=1e-6, atol=0)
                self.assertEqual(module.gate_bias.grad[0].item(), 0.)
                self.assertGreater(module.gate_bias.grad[1].item(), 0.)
                self.assertTrue((x.grad[~mask] == 0).all())

    def test_native_fp32_gate_affine_broadcast_and_gradients(self):
        from rgformer.components import fp32_gate_affine

        # Both batch and token axes reduce into each independent group.
        for dtype in (torch.float32, torch.bfloat16):
            score = torch.linspace(-1.5, 2., 30).reshape(3, 2, 5).transpose(0, 1)
            score = score.to(dtype).requires_grad_()
            scale = torch.tensor([.5, -.7, 1.2], dtype=dtype).reshape(1, 3, 1).requires_grad_()
            bias = torch.tensor([-.2, .3, .1], dtype=dtype).reshape(1, 3, 1).requires_grad_()
            valid = torch.tensor([[[True, False, True, True, False]],
                                  [[False, False, False, False, False]]])
            inputs = score, scale, bias
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                actual = fp32_gate_affine(*inputs, valid=valid)
            expected = score.float() * scale.float() + bias.float()
            self.assertEqual(actual.dtype, torch.float32)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            # The caller selects valid outputs; the affine itself must keep its
            # mathematical value even at a masked row.
            upstream = torch.linspace(.2, 1.3, actual.numel()).reshape_as(actual)
            upstream = upstream.masked_fill(~valid, 0)
            grads = torch.autograd.grad(actual, inputs, upstream)
            ref = torch.autograd.grad(expected, inputs, upstream)
            for got, want in zip(grads, ref):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
            self.assertTrue((grads[1] != 0).all())
            self.assertTrue((grads[2] != 0).all())
            self.assertTrue((grads[0][~valid.expand_as(score)] == 0).all())
            empty = fp32_gate_affine(score[..., :0], scale, bias)
            self.assertEqual(empty.shape, (2, 3, 0))
            ds, db = torch.autograd.grad(empty.sum(), (scale, bias))
            self.assertTrue((ds == 0).all() and (db == 0).all())

    def test_native_fp32_complementary_gate_values_and_gradients(self):
        from rgformer.components import fp32_complementary_gate_fusion

        for dtype in (torch.float32, torch.bfloat16):
            logits = torch.tensor([[-1., 0., 1.5], [30., -30., .3]],
                                  dtype=dtype, requires_grad=True)
            a = torch.linspace(-2., 1., 24).reshape(2, 4, 3).transpose(1, 2)
            a = a.to(dtype).requires_grad_()
            z = torch.linspace(1., 3., 24).reshape(2, 3, 4).to(dtype).requires_grad_()
            inputs = logits, a, z
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                actual = fp32_complementary_gate_fusion(*inputs)
            gate = logits.float().sigmoid()[..., None]
            expected = (1. - gate) * a.float() + gate * z.float()
            self.assertEqual(actual.dtype, torch.float32)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            upstream = torch.linspace(.1, 1., actual.numel()).reshape_as(actual)
            grads = torch.autograd.grad(actual, inputs, upstream)
            ref = torch.autograd.grad(expected, inputs, upstream)
            for got, want in zip(grads, ref):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
            self.assertTrue((grads[0][0] != 0).all())
            self.assertEqual(grads[0][1, 0].item(), 0.)
            self.assertTrue((grads[1][0] != 0).all() and (grads[2][0] != 0).all())

        logit = torch.tensor(0., requires_grad=True)
        a = torch.tensor([1., 2.], requires_grad=True)
        z = torch.tensor([3., 4.], requires_grad=True)
        fused = fp32_complementary_gate_fusion(logit, a, z)
        torch.testing.assert_close(fused, torch.tensor([2., 3.]))
        dl, da, dz = torch.autograd.grad(fused.sum(), (logit, a, z))
        torch.testing.assert_close(dl, torch.tensor(1.))
        torch.testing.assert_close(da, torch.full_like(a, .5))
        torch.testing.assert_close(dz, torch.full_like(z, .5))
        empty = fp32_complementary_gate_fusion(logits[:, :0], a.new_empty(2, 0, 4),
                                               z.new_empty(2, 0, 4))
        self.assertEqual(empty.shape, (2, 0, 4))

    def test_native_cross_pool_real_gc_and_cgc(self):
        """The actual GC/CGC branches reach both cross dots and both direct paths."""
        torch.manual_seed(39701)
        for continuous in (False, True):
            for shared in (False, True):
                for amp in (False, True):
                    with self.subTest(continuous=continuous, shared=shared, bf16=amp):
                        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["geometry_ema"])
                        cfg.update(enabled=True, share_group_weights=shared,
                                   geometry_conv_layers=2, pointwise_hidden_dims=[5])
                        gc = deepcopy(DEFAULT_CONFIG["model"]["gc"])
                        gc.update(kernel_hidden_dims=[5], position_hidden_dims=[5],
                                  weight_hidden_dims=[5], stats_hidden_dims=[5],
                                  scale_gate_hidden_dims=[5], dropout=0.)
                        if continuous:
                            factory = lambda w: ContinuousGeometryConvolution(
                                w, w, [.3, .7], gc, [5])
                        else:
                            factory = lambda w: GeometryConvolution(w, w, [2, 3], gc)
                        module = GeometryEMA(9, 3, cfg, factory).eval()
                        with torch.no_grad():
                            module.gate_scale.copy_(torch.tensor([.6, -1.1, 1.3]))
                            module.gate_bias.copy_(torch.tensor([-.3, .2, .5]))
                        self.assertEqual(len(module.pointwise), 1 if shared else 3)
                        self.assertEqual(len(module.geometry), 1 if shared else 3)
                        for layers in module.geometry:
                            self.assertIsNot(layers[0].source.weight, layers[1].source.weight)
                        mask = (torch.ones(2, 4, dtype=torch.bool) if continuous else
                                torch.tensor([[True, False, True, True],
                                              [False, False, False, False]]))
                        # Non-contiguous input and deliberately invalid padding.
                        x = (torch.randn(2, 9, 4).transpose(1, 2) * .7)
                        x = x.masked_fill(~mask[..., None], float("nan")).requires_grad_()
                        u = (torch.randn(2, 4, 3) * .3).requires_grad_(continuous)
                        geometry = (ContinuousGeometry(u) if continuous else
                                    Neighborhood.same_set(u, mask, max_neighbors=3, query_chunk=2))
                        a_parts, b_parts = [], []
                        def save(parts):
                            def hook(_module, _args, output):
                                parts.append(output)
                            return hook
                        handles = [layer.register_forward_hook(save(a_parts))
                                   for layer in module.pointwise]
                        handles += [layers[-1].register_forward_hook(save(b_parts))
                                    for layers in module.geometry]
                        try:
                            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                                actual = module(x, mask, geometry, message_chunk=2,
                                                checkpoint_chunks=not continuous)
                        finally:
                            for handle in handles:
                                handle.remove()
                        self.assertEqual(len(a_parts), 1 if shared else 3)
                        self.assertEqual(len(b_parts), 1 if shared else 3)
                        a = a_parts[0] if shared else torch.stack(a_parts, dim=1)
                        b = b_parts[0] if shared else torch.stack(b_parts, dim=1)
                        # An explicit per-sample, per-group oracle: select only
                        # valid tokens, pool in float64 and form matrix-vector dots.
                        fused = torch.zeros_like(x, dtype=torch.float32)
                        for n in range(x.shape[0]):
                            if not mask[n].any():
                                continue
                            for g in range(3):
                                aa = a[n, g, mask[n]].double()
                                bb = b[n, g, mask[n]].double()
                                ap = aa.mean(0).softmax(0)
                                bp = bb.mean(0).softmax(0)
                                gate = (module.gate_scale[g].double() *
                                        (bb @ ap + aa @ bp) +
                                        module.gate_bias[g].double()).sigmoid()[:, None]
                                fused[n, mask[n], g*3:(g+1)*3] = (
                                    (1 - gate) * aa + gate * bb).float()
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                            expected = module.out(fused).masked_fill(~mask[..., None], 0)
                        self.assertEqual(actual.dtype, torch.bfloat16 if amp else torch.float32)
                        torch.testing.assert_close(actual, expected,
                                                   rtol=.008 if amp else 3e-6,
                                                   atol=.004 if amp else 3e-7)
                        upstream = torch.linspace(-.7, 1.1, actual.numel()).reshape_as(actual)
                        inputs = (x, *a_parts, *b_parts, *module.parameters())
                        if continuous:
                            inputs += (u,)
                        actual_grads = torch.autograd.grad(
                            (actual.float() * upstream).sum(), inputs, retain_graph=True)
                        expected_grads = torch.autograd.grad(
                            (expected.float() * upstream).sum(), inputs)
                        for got, want in zip(actual_grads, expected_grads):
                            self.assertTrue(torch.isfinite(got).all())
                            # BF16 upstream affines accumulate rounded gradients;
                            # compare a norm-scaled error rather than relative
                            # error of nearly cancelling individual entries.
                            if amp:
                                error = (got.float() - want.float()).norm()
                                self.assertLessEqual(error.item(),
                                                     .025 * want.float().norm().item() + 3e-4)
                            else:
                                torch.testing.assert_close(got, want, rtol=4e-5, atol=2e-6)
                        self.assertTrue((actual_grads[0][~mask] == 0).all())
                        self.assertTrue((actual[~mask] == 0).all())
                        for grad in actual_grads[1:1+len(a_parts)+len(b_parts)]:
                            self.assertGreater(grad.abs().sum().item(), 0.)
                        params = tuple(module.parameters())
                        offset = 1 + len(a_parts) + len(b_parts)
                        for param in (module.gate_scale, module.gate_bias):
                            index = next(i for i, p in enumerate(params) if p is param)
                            self.assertTrue((actual_grads[offset+index].abs() > 1e-7).all())
                        if continuous:
                            self.assertGreater(actual_grads[-1].abs().sum().item(), 0.)

    def test_native_zero_depth_empty_and_checkpoint(self):
        from torch.utils.checkpoint import checkpoint

        torch.manual_seed(39702)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["geometry_ema"])
        cfg.update(enabled=True, geometry_conv_layers=0, pointwise_hidden_dims=[4])
        for shared in (False, True):
            cfg["share_group_weights"] = shared
            module = GeometryEMA(6, 2, cfg, lambda _: self.fail("unexpected convolution"))
            for amp in (False, True):
                for tokens in (0, 3):
                    with self.subTest(shared=shared, bf16=amp, tokens=tokens):
                        mask = torch.zeros(2, tokens, dtype=torch.bool)
                        x = torch.full((2, tokens, 6), float("nan"), requires_grad=True)
                        def run(values):
                            return module(values, mask, None, message_chunk=2)
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                            y = checkpoint(run, x, use_reentrant=False)
                        self.assertEqual(y.shape, x.shape)
                        self.assertEqual(y.dtype, torch.bfloat16 if amp else torch.float32)
                        self.assertTrue((y == 0).all())
                        grads = torch.autograd.grad(y.float().sum(), (x, *module.parameters()))
                        for grad in grads:
                            self.assertTrue(torch.isfinite(grad).all())
                            self.assertTrue((grad == 0).all())

    def test_gate_formula_zero_layers_and_disabled(self):
        torch.manual_seed(39703)
        cfg = deepcopy(DEFAULT_CONFIG["model"]["encoder"]["block"]["geometry_ema"])
        cfg.update(geometry_conv_layers=0, gate_scale_init=.7, gate_bias_init=-.3)
        def forbidden(_):
            raise AssertionError("zero-depth EMA constructed GC")
        for shared in (True, False):
            cfg["share_group_weights"] = shared
            module = GeometryEMA(6, 2, cfg, forbidden)
            mask = torch.tensor([[1,1,0,1,0],[0,0,0,0,0]], dtype=torch.bool)
            x = torch.randn(2,5,6).masked_fill(~mask[...,None], float("nan")).requires_grad_()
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
            self.assertTrue((module.gate_scale.grad != 0).all())
            self.assertTrue((module.gate_bias.grad != 0).all())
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
    def test_grc_local_residual_gate_gradient(self):
        from rgformer.config import effective_encoder_stage
        cfg = effective_encoder_stage(self.model,0)
        cfg.update(local_conv_layers=0, neighbors=[1], dropout=0.)
        cfg["channel_attention"].update(enabled=True,type="eca")
        cfg["geometry_ema"]["enabled"] = False
        cfg["global_attention"]["enabled"] = False
        cfg["local_gate"].update(enabled=True,hidden_dims=[],bias_init=2.)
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
                        with (patch.object(attention, "_STATIC_ATTENTION_PAIR_BYTES", 224), fallback):
                            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                                level, geometry = stage(
                                    tokens, None, same_max_k=0, seed=5,
                                    grid_resolution=16, compute=compute, use_checkpoint=cp)
                                self.assertIsNone(geometry)
                                state = torch.get_rng_state().clone()
                                level.features.float().square().sum().backward()
                    finally:
                        for handle in handles:
                            handle.remove()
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
                torch.testing.assert_close(old[0], new[0], rtol=2e-5, atol=2e-6)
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
        self.assertEqual(tuple(p.spatial_users for p in encoder._stage_plans), (2, 2, 2, 1, 2))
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
                    cached_calls, layouts = Counter(), []

                    def prepare(qpos, kpos, active, valid, **kwargs):
                        if kwargs.get("distance") is not None:
                            cached_calls[kpos.shape[1]] += 1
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
                            expected = {16: 8, 4: 2} if reuse else {}
                            self.assertEqual(dict(cached_calls), expected)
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
                                    for dist in bank.chunks:
                                        self.assertEqual(dist.dtype, torch.float32)
                                        self.assertFalse(dist.requires_grad)
                                        self.assertTrue((dist[1] == 0).all())
                            else:
                                self.assertTrue(all(v is None or v.same_set_pairs is None
                                                    for v in layouts))
                            fwd_rng = torch.get_rng_state().clone()
                            loss = sum((t.features.float() * torch.linspace(
                                -.4, .7, t.features.numel()).reshape_as(t.features)).mean()
                                       for t in levels)
                            loss.backward()
                            if reuse and cp:
                                # Checkpoint replays consume the same cached distances.
                                self.assertGreater(cached_calls[16], expected[16])
                                self.assertGreater(cached_calls[4], expected[4])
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
                    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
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
        self.assertEqual(tuple((p.attention_users, p.spatial_users) for p in encoder._stage_plans),
                         ((3, 1), (3, 1), (2, 0), (2, 2)))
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

    def test_zero_depth_and_active_consumers_across_transitions(self):
        model = deepcopy(self.model)
        model["stem"]["conv_layers"] = 1
        block = model["encoder"]["block"]
        block.update(local_conv_layers=0, attention_pre_conv_layers=0,
                     attention_post_conv_layers=0)
        block["channel_attention"]["enabled"] = False
        block["geometry_ema"]["enabled"] = False
        block["global_attention"]["enabled"] = False
        model["encoder"]["stages"] = [
            dict(tokens=16, channels=32, depth=0, neighbors=[31], heads=4),
            dict(tokens=16, channels=40, depth=0, neighbors=[29], heads=5),
            dict(tokens=16, channels=40, depth=1, neighbors=[3, 7], heads=5,
                 channel_attention={"enabled": True}),
            dict(tokens=8, channels=48, depth=0, neighbors=[5], heads=4,
                 transition_conv_layers=2),
            dict(tokens=8, channels=48, depth=1, neighbors=[2], heads=4,
                 local_gate={"enabled": False},
                 geometry_ema={"enabled": True, "neighbors": [11],
                               "share_group_weights": False}),
            dict(tokens=4, channels=64, depth=0, neighbors=[3], heads=4),
        ]
        model["memory"].update(fine_source_stage=2, coarse_source_stage=-1)
        # The public YAML schema requires positive stage depth. Exercise
        # the existing zero-block behavior at the Encoder module boundary,
        # without broadening that separate configuration contract.
        depths = [stage["depth"] for stage in model["encoder"]["stages"]]
        for stage in model["encoder"]["stages"]:
            stage["depth"] = max(1, stage["depth"])
        model, _ = resolve_model_config(model, self.cfg["geometry"])
        for stage, depth in zip(model["encoder"]["stages"], depths):
            stage["depth"] = depth
        stem, encoder = Stem(model), Encoder(model)
        self.assertEqual(encoder.stem_max_neighbors, 7)
        self.assertEqual(encoder.stage_max_neighbors, (7, 7, 7, 11, 11, 0))
        self.assertEqual([len(stage.blocks) for stage in encoder.stages],
                         [0, 0, 1, 0, 1, 0])
        self.assertTrue(all(p.attention_users == 0 for p in encoder._stage_plans))
        xyz = self.xyz.detach().clone().requires_grad_()
        with patch.object(Neighborhood, "__init__", autospec=True,
                          side_effect=Neighborhood.__init__) as init:
            levels = encode_observation_levels(
                stem, encoder, xyz, self.mask, sampling_seed=42,
                grid_resolution=32, compute=self.compute, use_checkpoint=True)
        # Cross/same Stem, cross/same 8-token set, cross-only final set.
        self.assertEqual(init.call_count, 5)
        self.assertEqual([tuple(t.features.shape) for t in levels],
                         [(2,16,32), (2,16,40), (2,16,40),
                          (2,8,48), (2,8,48), (2,4,64)])
        self.assertIs(levels[0].xyz, levels[2].xyz)
        self.assertIs(levels[0].mask, levels[2].mask)
        self.assertIs(levels[3].xyz, levels[4].xyz)
        for level in levels:
            self.assertTrue(torch.isfinite(level.features).all())
            self.assertTrue((level.features[~level.mask] == 0).all())
            for batch in range(2):
                valid = level.mask[batch]
                torch.testing.assert_close(level.xyz[batch, valid],
                    xyz.detach()[batch, level.input_indices[batch, valid]])
        sum(level.features.square().mean() for level in levels).backward()
        self.assertTrue(torch.isfinite(xyz.grad).all())
        self.assertTrue((xyz.grad[~self.mask] == 0).all())
        self.assertGreater(xyz.grad[self.mask].abs().sum().item(), 0.)
        gate = encoder.stages[2].blocks[0].local_gate
        self.assertGreater(gate.first.weight.grad.abs().sum().item(), 0.)
        ema = encoder.stages[4].blocks[0].ema
        self.assertGreater(ema.geometry[0][0].source.weight.grad.abs().sum().item(), 0.)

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
            # Same scale and block are reusable across overlapping K
            # lists, regardless of the caller's maximum prefix.
            small = cached.prepare([2], **opts)
            same = tuple(cached.iter_message_geometry(small, 0, 2, 2))
            self.assertIs(same[0][0], a[0][0])
            self.assertIs(same[0][1], a[0][1])
            # Foreign metadata and incompatible configuration/chunks
            # cannot read this owned descriptor.
            for altered, start, end, k in (
                    (cached.prepare([2,4],**dict(opts,radius_factor=.5)),0,2,4),
                    (cached.prepare([2,4],**dict(opts,use_eigenvalues=True)),0,2,4),
                    (q,0,2,4),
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
