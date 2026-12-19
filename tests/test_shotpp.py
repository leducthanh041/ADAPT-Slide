from types import SimpleNamespace
import unittest

import torch
from torch import nn

from eval_shotpp import ShotPlus, refine, rotate, split_target


class Slide(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(5, 6)
        self.norm = nn.LayerNorm(6)

    def forward(self, x, coords, ps):
        return self.norm(self.proj(x) * (1 + coords[:, :1].float())).mean(0, keepdim=True)


class TestShot(unittest.TestCase):
    def test_fit(self):
        torch.manual_seed(11)
        model = Slide()
        old = {k: v.clone() for k, v in model.state_dict().items()}
        head = torch.randn(6, 4, requires_grad=True)
        adapter = ShotPlus(model, head, SimpleNamespace(shot_smoke=True), 11)
        adapter.fit_unlabeled((torch.randn(12, 5), torch.randint(5, (12, 2))) for _ in range(24))
        self.assertIsNone(head.grad)
        for k, v in model.state_dict().items():
            self.assertEqual(torch.equal(v, old[k]), k.startswith("proj"))
        self.assertEqual(adapter.stats["transfer_steps"], 1)
        self.assertGreater(adapter.stats["mixmatch_steps"], 0)

    def test_pseudo(self):
        p = torch.tensor([[.99,.01],[.55,.45],[.45,.55],[.01,.99]])
        a, b, _ = split_target(p)
        self.assertEqual(sorted(a), [0, 3])
        self.assertEqual(sorted(b), [1, 2])
        self.assertEqual(refine(p, p).tolist(), [0,0,1,1])
        xy = torch.tensor([[1,2],[4,6],[2,5]])
        self.assertTrue(torch.equal(rotate(xy, 4), xy))

    def test_prefix(self):
        from eval_mergeslide import fit_target
        x, coords = torch.randn(500, 5), torch.arange(1000).reshape(500, 2)
        splits = [(None, None, [(x, coords, 1)]), (None, None, [(x, coords, 0)])]
        seen = []
        fit_target(SimpleNamespace(fit_unlabeled=seen.extend), splits[:1], 11, 0)
        self.assertEqual(len(seen), 1)
        idx = torch.randperm(500, generator=torch.Generator().manual_seed(11))[:400]
        torch.testing.assert_close(seen[0][0], x[idx])
        torch.testing.assert_close(seen[0][1], coords[idx])
