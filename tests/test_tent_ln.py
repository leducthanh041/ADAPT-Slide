import copy
from pathlib import Path
import runpy
import unittest

import torch
from torch import nn

from eval_tent import TentLN


class Slide(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.norm = nn.LayerNorm(4)

    def forward(self, x, coords, ps):
        return self.norm(self.proj(x)).mean(0, keepdim=True)


class TestTent(unittest.TestCase):
    @torch.no_grad()
    def test_online(self):
        torch.manual_seed(11)
        model = Slide()
        initial = copy.deepcopy(model)
        head = torch.randn(4, 19, requires_grad=True)
        adapter = TentLN(model, head, None, 11)
        ref = copy.deepcopy(initial).requires_grad_(False)
        opt = torch.optim.Adam(ref.norm.requires_grad_(True).parameters(), lr=0.001)
        source = Path(__file__).resolve().parents[2] / "related_work/TTA/tent/tent.py"
        original = runpy.run_path(str(source))["forward_and_adapt"] if source.exists() else None
        for step in range(3):
            x = torch.randn(400, 4)
            def predict(batch):
                return ref(batch, None, None) @ head.detach()
            for _ in range(10):
                before = predict(x)
                if original:
                    expected = original(x, predict, opt)
                else:
                    with torch.enable_grad():
                        expected = predict(x)
                        torch.distributions.Categorical(logits=expected).entropy().mean().backward()
                        opt.step()
                        opt.zero_grad()
            actual = adapter.forward_and_adapt(x, None, None)
            torch.testing.assert_close(actual, before)
            torch.testing.assert_close(actual, expected)
            self.assertFalse(actual.requires_grad)
            self.assertIsNone(head.grad)
            self.assertFalse(model.proj.weight.requires_grad)
            self.assertEqual(adapter.optimizer.state[model.norm.weight]["step"].item(), 10 * (step + 1))
            for p, q in zip(model.parameters(), ref.parameters()):
                torch.testing.assert_close(p, q)
        self.assertFalse(torch.equal(model.norm.weight, initial.norm.weight))
        self.assertEqual(adapter.diagnostics()["adapted"], 3)
        self.assertEqual(adapter.diagnostics()["n_steps"], 10)
        self.assertEqual(adapter.diagnostics()["optimizer_steps"], 30)
