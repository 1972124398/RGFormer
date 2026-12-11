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
        layouts = []
        for pos in (u, u2):
            layout = attention.prepare_attention_keys(pos, mask, spatial_bias=True)
            bank = attention._prepare_encoder_attention_pairs(layout, mask, query_chunk=2)
            self.assertTrue(bank.full_descriptors)
            self.assertTrue(all(d.requires_grad for d in bank.chunks))
            layouts.append(layout._replace(same_set_pairs=bank))
        self.assertIsNot(layouts[0].same_set_pairs, layouts[1].same_set_pairs)
        first = module(x, u, mask, x, u, mask, query_chunk=2, key_layout=layouts[0])
        second = module(x, u2, mask, x, u2, mask, query_chunk=2,
                        checkpoint_chunks=True, key_layout=layouts[1])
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

class TestGeometryEMA(unittest.TestCase):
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
    def setUp(self):
        torch.manual_seed(19)
        self.cfg = load_training_config(ROOT/"configs/smoke.yaml")
        self.model = self.cfg["model"]
        self.compute = self.cfg["compute"]
        self.xyz = torch.randn(2,20,3)
        self.mask = torch.arange(20)[None] < torch.tensor([[20],[3]])
        self.xyz[1,3:] = float("nan")  # synthetic padding for Token-level tests
        self.raw_observations = tuple(
            self.xyz[b, self.mask[b]].contiguous() for b in range(len(self.xyz)))

    def forward(self, stem, encoder, **kw):
        return encode_observation_levels(stem,encoder,self.raw_observations[1],
                                          compute=self.compute,**kw)

    def test_grid_free_center_coverage(self):
        from rgformer.compression import select_token_centers
        # Off-grid close pairs, an outlying real region, coincident tokens,
        # irregular padding and empty/short objects.
        xyz = torch.tensor([[[9.,0,0],[0.,0,0],[2.,0,0],[1.,0,0],[0.,0,0],[0.,0,0]],
                            [[1.,0,0]]*6, [[2.,0,0]]*6, [[0.,0,0]]*6])
        mask = torch.tensor([[True,True,True,True,True,False],
                             [True,False,True,True,False,True],
                             [False,True,False,True,False,False], [False]*6])
        xyz = xyz.masked_fill(~mask[...,None], float("nan")).requires_grad_()
        state = torch.random.get_rng_state().clone()
        ids, valid = select_token_centers(xyz, mask, 3)
        torch.testing.assert_close(ids, torch.tensor([[2,0,1],[0,2,3],[1,3,0],[0,0,0]]))
        self.assertEqual(valid.sum(-1).tolist(), [3,3,2,0])
        self.assertFalse(ids.requires_grad)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        # Distinct geometry does not depend on source ordering.
        permutation = torch.tensor([3,2,0,4,5,1])
        swapped, q = select_token_centers(xyz[:1,permutation], mask[:1,permutation],3)
        torch.testing.assert_close(xyz[0,permutation[swapped[0]]], xyz[0,ids[0]])
        self.assertTrue(q.all())
        # All-selected preserves valid source row order, not a new sort.
        all_ids, all_mask = select_token_centers(xyz,mask,6)
        for b in range(len(mask)):
            torch.testing.assert_close(all_ids[b,all_mask[b]],mask[b].nonzero().flatten())
        # Memory may request a target capacity above its source capacity.
        # All existing valid identities remain aligned; only the tail pads.
        wide_ids, wide_mask = select_token_centers(xyz, mask, 9)
        self.assertEqual(wide_ids.shape, (4,9))
        torch.testing.assert_close(wide_ids[:,:6], all_ids)
        torch.testing.assert_close(wide_mask[:,:6], all_mask)
        self.assertFalse(wide_mask[:,6:].any())
        self.assertEqual(wide_ids[:,6:].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        # Distances below the FP32 squared-distance range still cover the
        # actual separated rows rather than treating them as coincidences.
        tiny = torch.tensor([[[0.,0,0],[0.,0,0],[1e-30,0,0]]])
        a, q = select_token_centers(tiny,torch.ones(1,3,dtype=torch.bool),2)
        torch.testing.assert_close(a,torch.tensor([[0,2]]))
        self.assertTrue(q.all())

    def test_full_source_compression_and_live_transition(self):
        from rgformer.compression import LocalTokenAggregation, prepare_token_compression
        from rgformer.config import effective_encoder_stage
        from rgformer.encoder import EncoderStage, TokenSet

        # Coincident real centers, a tie, a distant noncenter, irregular
        # padding and an entirely empty object.
        xyz = torch.tensor([[[0.,0,0],[0.,0,0],[2.,0,0],[1.,0,0],[9.,0,0],[0.,0,0]],
                            [[0.,0,0]]*6, [[0.,0,0]]*6])
        mask = torch.tensor([[True,True,True,True,True,False],
                             [False,True,False,True,False,False], [False]*6])
        xyz = xyz.masked_fill(~mask[...,None], float("nan"))
        centers = torch.tensor([[0,1,2,-1],[3,-1,1,-1],[-1]*4])
        target_mask = centers >= 0
        for mode in ("direct", "mm", "auto"):
            for chunk in (1, 4, 8):
                layout = prepare_token_compression(xyz, mask, centers, target_mask,
                    query_chunk=chunk, distance_mode=mode)
                self.assertEqual(layout.owner_indices.tolist(),
                    [[0,1,2,0,2,0],[0,2,0,0,0,0],[0]*6])
                self.assertEqual(layout.counts.tolist(), [[2,1,2,0],[1,0,1,0],[0]*4])
                self.assertTrue((layout.xyz[~target_mask] == 0).all())
        duplicate = centers.clone()
        duplicate[0,1] = 0
        invalid = centers.clone()
        invalid[0,1] = 5
        missing = target_mask.clone()
        missing[0] = False
        for bad_centers, bad_mask in (
                (duplicate,target_mask), (invalid,target_mask), (centers,missing)):
            with self.assertRaises(ValueError):
                prepare_token_compression(xyz, mask, bad_centers, bad_mask,
                    query_chunk=2,distance_mode="direct")

        cfg = effective_encoder_stage(self.model,0)
        cfg.update(tokens=3,depth=0,neighbors=[1],transition_conv_layers=1)
        # Independent per-group formula on the same actual score MLP.
        # Compare both value and position adjoints, including parameters.
        torch.manual_seed(1919)
        aggregate = LocalTokenAggregation(4, cfg["gc"])
        reference = deepcopy(aggregate)
        x0 = torch.randn(3,6,4).masked_fill(~mask[...,None],float("nan"))
        x = x0.clone().requires_grad_()
        pos = xyz.clone().requires_grad_()
        layout = prepare_token_compression(pos,mask,centers,target_mask,
                    query_chunk=2,distance_mode="direct")
        actual = aggregate(x,pos,layout)
        rx = x0.clone().requires_grad_()
        rp = xyz.clone().requires_grad_()
        expected_f, expected_p = [], []
        for b in range(len(mask)):
            rows_f, rows_p = [], []
            for j in range(target_mask.shape[1]):
                if not target_mask[b,j]:
                    rows_f.append(rx.new_zeros(4))
                    rows_p.append(rp.new_zeros(3))
                    continue
                ids = mask[b] & (layout.owner_indices[b] == j)
                values, positions = rx[b,ids], rp[b,ids]
                ci = centers[b,j]
                delta = positions - rp[b,ci]
                score = reference.score(torch.cat((
                    reference.norm(values), reference.norm(rx[b,ci]).expand_as(values),
                    delta, torch.linalg.vector_norm(delta,dim=-1,keepdim=True)),dim=-1))
                alpha = score.tanh().double().softmax(dim=0)
                rows_f.append((alpha * values.double()).sum(0).float())
                rows_p.append((alpha * positions.double()).sum(0).float())
            expected_f.append(torch.stack(rows_f))
            expected_p.append(torch.stack(rows_p))
        expected_f, expected_p = torch.stack(expected_f),torch.stack(expected_p)
        torch.testing.assert_close(actual.features, expected_f)
        torch.testing.assert_close(actual.xyz, expected_p)
        self.assertNotEqual(float(actual.xyz[0,2,0].detach()),2.)
        coeff = torch.randn_like(actual.features)
        position_coeff = torch.randn_like(actual.xyz)
        (actual.features.mul(coeff).sum()+actual.xyz.mul(position_coeff).sum()).backward()
        (expected_f.mul(coeff).sum()+expected_p.mul(position_coeff).sum()).backward()
        for a,b in ((x.grad,rx.grad),(pos.grad,rp.grad)):
            torch.testing.assert_close(a,b,rtol=3e-5,atol=2e-6)
            self.assertTrue(torch.isfinite(a).all())
            self.assertTrue((a[~mask]==0).all())
        for a,b in zip(aggregate.parameters(),reference.parameters()):
            torch.testing.assert_close(a.grad,b.grad,rtol=3e-5,atol=2e-6)
        self.assertGreater(aggregate.score.last.weight.grad.abs().sum().item(),0.)

        # Real K=1 reducing stage: set scores constant to check full
        # member contributions independent of the finite local GC.
        dim = cfg["channels"]
        stage = EncoderStage(cfg,6,dim,[]).train()
        with torch.no_grad():
            stage.transition.skip.weight.copy_(torch.eye(dim))
            stage.transition.skip.bias.zero_()
            stage.transition.scale.weight.zero_()
            stage.transition.aggregation.score.last.weight.zero_()
            stage.transition.aggregation.score.last.bias.zero_()
        ids = torch.arange(6).expand_as(mask).masked_fill(~mask,0)
        raw_ids = (ids + 100).masked_fill(~mask,0)
        compute = dict(self.compute,knn_query_chunk=2,geometry_message_chunk=2)
        for amp, replay in ((False,False),(True,True)):
            with self.subTest(amp=amp,checkpoint=replay):
                x = torch.arange(18,dtype=torch.float32).view(3,6,1).expand(3,6,dim).clone()
                x = x.masked_fill(~mask[...,None],float("nan")).requires_grad_()
                pos = xyz.clone().requires_grad_()
                stage.zero_grad(set_to_none=True)
                with torch.autocast("cpu",dtype=torch.bfloat16,enabled=amp):
                    level, geometry = stage(TokenSet(x,pos,mask,ids,raw_ids),None,
                        same_max_k=0, compute=compute,
                        use_checkpoint=replay)
                self.assertIsNone(geometry)
                self.assertEqual(level.mask.sum(-1).tolist(),[3,2,0])
                torch.testing.assert_close(level.source_indices,
                    torch.tensor([[2,4,0],[1,3,0],[0,0,0]]))
                layout = prepare_token_compression(pos, mask, level.source_indices,
                    level.mask, query_chunk=2,distance_mode=compute["knn_distance_mode"])
                ref = torch.zeros_like(level.features,dtype=torch.float32)
                ref_xyz = torch.zeros_like(level.xyz)
                dx = torch.zeros_like(x)
                dp = torch.zeros_like(pos)
                for b,j in level.mask.nonzero().tolist():
                    members = mask[b] & (layout.owner_indices[b]==j)
                    ref[b,j] = x.detach()[b,members].double().mean(0).float()
                    ref_xyz[b,j] = pos.detach()[b,members].double().mean(0).float()
                    dx[b,members] = 1./members.sum()
                    dp[b,members] = 1./members.sum()
                    self.assertEqual(int(level.input_indices[b,j]),100+int(level.source_indices[b,j]))
                expected = ref.bfloat16().float() if amp else ref
                torch.testing.assert_close(level.features.float(),expected)
                torch.testing.assert_close(level.xyz,ref_xyz)
                self.assertEqual(level.xyz.dtype,torch.float32)
                (level.features.float().sum()+level.xyz.sum()).backward()
                torch.testing.assert_close(x.grad,dx)
                torch.testing.assert_close(pos.grad,dp)
                self.assertTrue((x.grad[mask] > 0).all())
                self.assertTrue(torch.isfinite(stage.transition.skip.weight.grad).all())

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
        model = resolve_model_config(model)
        for stage, depth in zip(model["encoder"]["stages"], depths):
            stage["depth"] = depth
        stem, encoder = Stem(model), Encoder(model)
        self.assertEqual(encoder.stem_max_neighbors, 7)
        self.assertEqual(tuple(plan.max_neighbors for plan in encoder._stage_plans), (7, 7, 7, 11, 11, 0))
        self.assertEqual([len(stage.blocks) for stage in encoder.stages],
                         [0, 0, 1, 0, 1, 0])
        self.assertTrue(all(p.attention_users == 0 for p in encoder._stage_plans))
        xyz = self.raw_observations[0].clone()
        with patch.object(Neighborhood, "__init__", autospec=True,
                          side_effect=Neighborhood.__init__) as init:
            levels = encode_observation_levels(
                stem, encoder, xyz, compute=self.compute, use_checkpoint=True)
        # Same-set Stem, cross/same 8-token set, cross-only final set.
        self.assertEqual(init.call_count, 4)
        self.assertEqual([tuple(t.features.shape) for t in levels],
                         [(1,16,32), (1,16,40), (1,16,40),
                          (1,8,48), (1,8,48), (1,4,64)])
        self.assertIs(levels[0].xyz, levels[2].xyz)
        self.assertIs(levels[0].mask, levels[2].mask)
        self.assertIs(levels[3].xyz, levels[4].xyz)
        for i, level in enumerate(levels):
            self.assertTrue(torch.isfinite(level.features).all())
            self.assertTrue((level.features[~level.mask] == 0).all())
            self.assertTrue(torch.isfinite(level.xyz).all())
            self.assertTrue((level.xyz[~level.mask] == 0).all())
            valid = level.mask[0]
            if i < 3:
                torch.testing.assert_close(level.xyz[0, valid],
                    xyz[level.input_indices[0, valid]], rtol=0, atol=0)
            else:
                previous = levels[i-1]
                torch.testing.assert_close(level.input_indices[0,valid],
                    previous.input_indices[0,level.source_indices[0,valid]])
                self.assertTrue(level.xyz.requires_grad)
        sum(level.features.square().mean() for level in levels).backward()
        self.assertTrue(torch.isfinite(stem.aggregation.point_mlp.first.weight.grad).all())
        self.assertGreater(stem.aggregation.point_mlp.first.weight.grad.abs().sum().item(), 0.)
        gate = encoder.stages[2].blocks[0].local_gate
        self.assertGreater(gate.first.weight.grad.abs().sum().item(), 0.)
        ema = encoder.stages[4].blocks[0].ema
        self.assertGreater(ema.geometry[0][0].source.weight.grad.abs().sum().item(), 0.)

    def test_static_message_geometry_reuse_real_encoder_gradients(self):
        from rgformer import neighborhood as nb

        original_raw = Neighborhood.raw_edges
        original_desc = nb.observation_descriptor
        budget = nb._MESSAGE_CACHE_ELEMENTS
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
                    model = resolve_model_config(model)
                    torch.manual_seed(10002)
                    stem, encoder = Stem(model).to(device), Encoder(model).to(device)
                    # Raw observation stays on CPU; only the actual
                    # model/Token banks use the selected execution device.
                    xyz = self.raw_observations[0].clone()
                    xyz[1] = xyz[0]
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
                        with (patch.object(nb, "_MESSAGE_CACHE_ELEMENTS",
                                           budget if reuse else 0),
                              patch.object(Neighborhood, "raw_edges", raw),
                              patch.object(nb, "observation_descriptor", descriptor)):
                            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                                levels = encode_observation_levels(
                                    stem, encoder, xyz, compute=compute, use_checkpoint=cp)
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
                        live_views = [g for g in calls if g._residual_live]
                        uncached_sets = [g for g in calls
                                         if not g._cache_static_messages and not g._residual_live]
                        self.assertTrue(same_sets)
                        self.assertTrue(uncached_sets)
                        self.assertTrue(live_views)
                        for g in uncached_sets:
                            self.assertEqual(g._message_elements, 0)
                            self.assertEqual(g._message_geometry, {})
                        for g in (*same_sets, *live_views):
                            self.assertLessEqual(g._message_elements, budget if reuse else 0)
                            self.assertEqual(g._message_elements, sum(
                                a.numel()+b.numel() for a,b in g._message_geometry.values()))
                            for eta, radial in g._message_geometry.values():
                                self.assertEqual(eta.dtype, torch.float32)
                                self.assertEqual(radial.dtype, torch.float32)
                                self.assertEqual(eta.requires_grad, g._residual_live)
                                self.assertEqual(radial.requires_grad, g._residual_live)
                        if reuse:
                            self.assertTrue(any(g._message_elements > 0 for g in same_sets))
                        grads = {}
                        for prefix, module in (("stem", stem), ("encoder", encoder)):
                            for name,p in module.named_parameters():
                                if p.grad is not None:
                                    self.assertTrue(torch.isfinite(p.grad).all().item(), name)
                                grads[prefix+"."+name] = (None if p.grad is None else
                                                           p.grad.detach().clone())
                        self.assertGreater(stem.aggregation.point_mlp.first.weight.grad.abs().sum().item(), 0.)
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
                                rtol=2e-2 if bf16 else 3e-4,
                                atol=5e-6,msg=name)
                    for a,b in zip(old[4],new[4]):
                        self.assertEqual(a is None,b is None)
                        if a is not None:
                            self.assertTrue(torch.equal(a,b))

    def test_gc_residual_chunk_checkpoint_matches_whole_residual(self):
        from rgformer import convolution
        from rgformer.config import effective_module_gc
        from rgformer.encoder import GCResidual
        from rgformer.compression import prepare_token_compression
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
                            x = x0.detach().clone().requires_grad_()
                            module.zero_grad(set_to_none=True)
                            members = None
                            if cross_set:
                                compression = prepare_token_compression(
                                    xyz, mask, ids[None].expand(2, -1), mask[:, ids],
                                    query_chunk=3, distance_mode="direct")
                                members = module.aggregation(x,xyz,compression)
                                g = Neighborhood(xyz, mask, members.xyz, compression.mask,
                                    compression.center_indices, max_neighbors=7, query_chunk=3)
                            else:
                                g = Neighborhood.same_set(xyz, mask, max_neighbors=7,
                                    query_chunk=3, cache_static_messages=True)
                            split_static = split and not g.anchor_xyz.requires_grad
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
                                        y = (module(x, g, 3, members=members,
                                                    use_checkpoint=True) if split
                                             else checkpoint(module, x, g, 3,
                                                             members=members,
                                                             use_reentrant=False,
                                                             preserve_rng_state=True))
                                    self.assertEqual(len(source_calls), 1)
                                    if split_static:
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
                            self.assertEqual(len(source_calls),1 if split_static else 2)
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
        stem, encoder = Stem(self.model).to(device), Encoder(self.model).to(device)
        with torch.autocast(device,dtype=torch.bfloat16):
            levels = self.forward(stem,encoder,use_checkpoint=True)
        loss = sum(t.features.float().square().mean() for t in levels)
        loss.backward()
        for p in list(stem.parameters()) + list(encoder.parameters()):
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())
        self.assertTrue(torch.isfinite(levels[-1].features).all())
        self.assertGreater(stem.aggregation.point_mlp.first.weight.grad.abs().sum().item(),0)

    def test_cpu_bf16(self):
        self._bf16("cpu")

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "target CUDA BF16 device unavailable")
    def test_cuda_bf16(self):
        self._bf16("cuda")
