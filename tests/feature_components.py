"""Ordinary feature projection, FFN and residual semantics (EC-356)."""
from copy import deepcopy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from rgformer.components import DropPath, LayerScale, MLP, SwiGLU, feature_stack


class TestFeatureComponents(unittest.TestCase):
    def test_mlp_sequence_and_fp32_output(self):
        for hidden, p, training in (([7, 5], .25, True),
                                    ([], .25, True),
                                    ([5], 0., True),
                                    ([5], .25, False)):
            for bf16 in (False, True):
                for final_fp32 in (False, True):
                    with self.subTest(hidden=hidden, p=p, training=training,
                                      bf16=bf16, final_fp32=final_fp32):
                        torch.manual_seed(356)
                        m = MLP(4, hidden, 3, dropout=p,
                                final_fp32=final_fp32).train(training)
                        ref = deepcopy(m)
                        expected_keys = [
                            f"linears.{i}.{part}" for i in range(len(hidden) + 1)
                            for part in ("weight", "bias")]
                        self.assertEqual(list(m.state_dict()), expected_keys)
                        ref.load_state_dict(m.state_dict(), strict=True)
                        x = torch.randn(2, 3, 4, requires_grad=True)
                        other = x.detach().clone().requires_grad_()
                        torch.manual_seed(357)
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                            y = m(x)
                        rng = torch.get_rng_state()
                        torch.manual_seed(357)
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                            expected = other
                            for layer in list(ref.linears)[:-1]:
                                expected = F.dropout(F.gelu(layer(expected)),
                                                     p, training)
                            if final_fp32:
                                with torch.autocast("cpu", enabled=False):
                                    expected = ref.last(expected.float())
                            else:
                                expected = ref.last(expected)
                        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                        self.assertEqual(y.dtype, torch.bfloat16
                                         if bf16 and not final_fp32 else torch.float32)
                        torch.testing.assert_close(y, expected, rtol=0, atol=0)
                        y.float().square().sum().backward()
                        expected.float().square().sum().backward()
                        torch.testing.assert_close(x.grad, other.grad, rtol=0, atol=0)
                        for a, b in zip(m.parameters(), ref.parameters()):
                            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)

    def test_feature_stack_and_split_first_affine(self):
        x = torch.randn(2, 3, 4, requires_grad=True)
        identity = feature_stack(4, [], dropout=.5)
        self.assertIsInstance(identity, nn.Identity)
        self.assertIs(identity(x), x)
        self.assertFalse(identity.state_dict())
        for widths in ([3], [6, 5, 3]):
            with self.subTest(widths=widths):
                m = feature_stack(4, widths, act="relu", dropout=.2)
                other = deepcopy(m)
                valid = torch.tensor([[True, False, True], [False, False, False]])
                a = x.detach().clone().masked_fill(~valid[..., None], float("nan"))
                a.requires_grad_()
                b = a.detach().clone().requires_grad_()
                torch.manual_seed(358)
                y = m(a, valid=valid)
                rng = torch.get_rng_state()
                torch.manual_seed(358)
                first = other.first(b.masked_fill(~valid[..., None], 0))
                z = other.after_first(first, valid=valid)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(y.shape, (2, 3, 3))
                self.assertEqual(y[~valid].count_nonzero(), 0)
                torch.testing.assert_close(y, z, rtol=0, atol=0)
                y.square().sum().backward()
                z.square().sum().backward()
                self.assertTrue(torch.isfinite(a.grad).all())
                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
                for p, q in zip(m.parameters(), other.parameters()):
                    torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_swiglu_dropout_and_residual_scale(self):
        for train, hidden, p in ((True, None, .25), (False, 7, .25), (True, 7, 0.)):
            with self.subTest(train=train, hidden=hidden, dropout=p):
                cfg = dict(activation="swiglu", hidden_dim=hidden,
                           expansion=1.5, dropout=p)
                m = SwiGLU(4, cfg).train(train)
                ref = deepcopy(m)
                self.assertEqual(m.gate.out_features, 6 if hidden is None else hidden)
                self.assertEqual(set(m.state_dict()), {
                    "gate.weight", "gate.bias", "value.weight", "value.bias",
                    "out.weight", "out.bias"})
                x = torch.randn(2, 3, 4)
                valid = torch.tensor([[True, False, True], [False, False, False]])
                x = x.masked_fill(~valid[..., None], float("nan")).detach().requires_grad_()
                b = x.detach().clone().requires_grad_()
                torch.manual_seed(359)
                y = m(x, valid=valid)
                rng = torch.get_rng_state()
                torch.manual_seed(359)
                safe = b.masked_fill(~valid[..., None], 0)
                gate = ref.gate(safe).masked_fill(~valid[..., None], 0)
                value = ref.value(safe).masked_fill(~valid[..., None], 0)
                z = ref.out(F.dropout(F.silu(gate) * value, p, train))
                z = z.masked_fill(~valid[..., None], 0)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                torch.testing.assert_close(y, z, rtol=0, atol=0)
                scale = LayerScale(4, .1)
                other_scale = LayerScale(4, .1)
                self.assertIsNot(scale.weight, other_scale.weight)
                self.assertEqual(list(scale.state_dict()), ["weight"])
                (scale(y).square().sum()).backward()
                (.1 * z).square().sum().backward()
                torch.testing.assert_close(x.grad, b.grad, rtol=0, atol=0)
                self.assertTrue(torch.isfinite(scale.weight.grad).all())
                self.assertIsNone(other_scale.weight.grad)
                for a, c in zip(m.parameters(), ref.parameters()):
                    torch.testing.assert_close(a.grad, c.grad, rtol=0, atol=0)

    def test_drop_path_sample_draw_and_disabled_identity(self):
        x = torch.randn(12, 3, 4, requires_grad=True)
        m = DropPath(.25).train()
        torch.manual_seed(360)
        y, z = m(x), m(x)
        rng = torch.get_rng_state()
        torch.manual_seed(360)
        a = torch.rand(12, 1, 1) < .75
        b = torch.rand(12, 1, 1) < .75
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(a.any() and (~a).any() and (a != b).any())
        torch.testing.assert_close(y, x.masked_fill(~a, 0) / .75, rtol=0, atol=0)
        torch.testing.assert_close(z, x.masked_fill(~b, 0) / .75, rtol=0, atol=0)
        (y.sum() + z.sum()).backward()
        expected = (a.float() / .75 + b.float() / .75).expand_as(x)
        torch.testing.assert_close(x.grad, expected)
        for disabled in (m.eval(), DropPath(0.).train()):
            rng = torch.get_rng_state()
            self.assertIs(disabled(x), x)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        with self.assertRaises(ValueError):
            DropPath(1.)
