"""EC-26: no-key cross reads must have zero residual and zero branch gradient."""
from copy import deepcopy
from pathlib import Path
import unittest

import torch

from rgformer.config import effective_module_gc, load_training_config
from rgformer.decoder import DecoderBlock
from rgformer.memory import MemoryBank, MemoryBanks
from rgformer.structure import StructureLayer

ROOT = Path(__file__).resolve().parents[1]


class TestEmptyMemoryResiduals(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(126)
        self.cfg = load_training_config(ROOT / "configs/smoke.yaml")["model"]

    def inputs(self, dim, tokens, key_dim):
        # Both samples contain real queries. Only the second has no keys.
        # Their normalized first two channels are zero vs both negative.
        x = torch.tensor([[0., 0.] + [1., -1.] * ((dim - 2) // 2),
                          [-1.] * (dim // 2) + [1.] * (dim // 2)])
        x = x[:, None, :].expand(-1, tokens, -1).clone().requires_grad_()
        f = torch.randn(2, 3, key_dim)
        f[1] = float("nan")
        f.requires_grad_()
        pos = torch.randn(2, 3, 3)
        pos[1] = float("inf")
        pos.requires_grad_()
        bank = MemoryBank(f, pos, torch.tensor([[True, False, True],
                                                [False, False, False]]))
        return x, bank

    @staticmethod
    def arm_gate(gate):
        # The finite first affine overflows only for the no-key sample.
        # GELU/second affine can then poison backward despite a zero read.
        with torch.no_grad():
            gate.mlp.first.weight.zero_()
            gate.mlp.first.weight[0, :2] = 2e38
            gate.mlp.first.bias.zero_()
            gate.mlp.linears[1].weight.fill_(1.)
            gate.mlp.linears[1].bias.zero_()
            gate.mlp.last.weight.fill_(1.)
            gate.mlp.last.bias.zero_()

    @staticmethod
    def slice_bank(bank, i):
        return MemoryBank(bank.features[i:i+1].detach().clone().requires_grad_(),
                          bank.xyz[i:i+1].detach().clone().requires_grad_(),
                          bank.mask[i:i+1])

    @staticmethod
    def objective(y):
        w = torch.linspace(-.3, .7, y.shape[-1], device=y.device)
        return (y.float() * w).sum() / y.shape[-1]

    def compare(self, module, ref, gate_name, x, bank, run):
        self.arm_gate(getattr(module, gate_name))
        ref.load_state_dict(module.state_dict())
        full = run(module, x, bank)
        refs = []
        for i in range(2):
            xr = x[i:i+1].detach().clone().requires_grad_()
            br = self.slice_bank(bank, i)
            # A mathematically absent branch has no gate contribution;
            # retain real attention, norm, other residuals and cache code.
            if i == 1:
                getattr(ref, gate_name).enabled = False
            yr = run(ref, xr, br)
            self.objective(yr).backward()
            refs.append((yr.detach(), xr, br))
        self.assertTrue(torch.isfinite(full).all(), "empty read changed real token")
        torch.testing.assert_close(full, torch.cat([a[0] for a in refs]),
                                   rtol=3e-5, atol=3e-6)
        self.objective(full).backward()
        for name, a in module.named_parameters():
            b = dict(ref.named_parameters())[name]
            if a.grad is None or b.grad is None:
                self.assertIs(a.grad, b.grad, name)
            else:
                self.assertTrue(torch.isfinite(a.grad).all(), name)
                torch.testing.assert_close(a.grad, b.grad, rtol=5e-4, atol=5e-6,
                                           msg=name)
        for a, bs in ((x, [r[1] for r in refs]),
                      (bank.features, [r[2].features for r in refs]),
                      (bank.xyz, [r[2].xyz for r in refs])):
            self.assertTrue(torch.isfinite(a.grad).all())
            torch.testing.assert_close(a.grad, torch.cat([b.grad for b in bs]),
                                       rtol=5e-4, atol=5e-6)
        self.assertTrue((bank.features.grad[~bank.mask] == 0).all())
        self.assertTrue((bank.xyz.grad[~bank.mask] == 0).all())
        self.assertGreater(getattr(module, gate_name).mlp.first.weight.grad.abs().max().item(), 0.)

    def test_structure_cross_gate_with_mixed_empty_keys(self):
        cfg = self.cfg["structure_encoder"]
        cfg.update(geometry_conv_layers=0, attention_pre_conv_layers=0,
                   attention_post_conv_layers=0, dropout=0.)
        cfg["geometry_ema"]["enabled"] = False
        cfg["channel_attention"]["enabled"] = False
        cfg["gate"].update(enabled=True, hidden_dims=[1, 1])
        module = StructureLayer(cfg, effective_module_gc(self.cfg, "structure_encoder"),
                                self.cfg["memory"]["dim"]).eval()
        x, bank = self.inputs(cfg["dim"], 2, self.cfg["memory"]["dim"])
        def run(m, z, b):
            mask = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
            u = z.new_zeros((*z.shape[:2], 3))
            features, references = m(z, u, mask, *b, 2, 1)
            # Include differentiable reference update in the real objective.
            return torch.cat((features, references), dim=-1)
        self.compare(module, deepcopy(module), "cross_gate", x, bank, run)

    def test_decoder_observation_gate_with_mixed_empty_keys(self):
        cfg = self.cfg["decoder"]
        cfg["causal_conv"].update(pre_layers=0, post_layers=0)
        cfg["memory_gate"].update(enabled=True, hidden_dims=[1, 1])
        cfg["dropout"] = 0.
        sd, od = self.cfg["structure_encoder"]["dim"], self.cfg["memory"]["dim"]
        module = DecoderBlock(cfg, sd, od).eval()
        # Keep the input exactly balanced until the observation read.
        # The genuine self/structure branches still run, including fixed KV.
        with torch.no_grad():
            module.self_scale.weight.zero_()
            module.structure_scale.weight.zero_()
        x, bank = self.inputs(cfg["dim"], 1, od)
        def run(m, z, b):
            batch = z.shape[0]
            structure = MemoryBank(z.new_zeros((batch, 2, sd)),
                                   z.new_zeros((batch, 2, 3)),
                                   torch.ones(batch, 2, dtype=torch.bool, device=z.device))
            kv = m.project_memory(MemoryBanks(b, structure))
            state = m.initial_state(kv)
            mask = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
            return m(z, state, None, structure, b, kv, mask, 1)[0]
        self.compare(module, deepcopy(module), "memory_gate", x, bank, run)
