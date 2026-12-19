"""CPU regression tests: python -m unittest discover -s tests -p test_merging_baselines.py"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from adapt_slide.merging import dop, dop_loss, mgda, nufilt, projection
from eval_mergeslide import evaluate_prefixes
from merge_baselines import require_matching, verify, digest


class MergeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.cfg = json.loads(Path("configs/merging_baselines.json").read_text())

    def test_dop_rank_and_gradients(self):
        s = torch.diag(torch.tensor([1., 0., 0.]))
        u, v = projection(s, .99999)
        self.assertEqual(u.shape, (1, 3))
        self.assertEqual(dop_loss(torch.eye(3), (u, v)), 2)
        self.assertAlmostEqual(mgda(s, -2*s).item(), 2/3)
        self.assertIsNone(projection(s*0, .99999))
        for old, new in [(s, s*0), (s, s), (s, s*2)]:
            w, _ = dop(s*0, old, new, self.cfg["dop"])
            self.assertTrue(torch.isfinite(w).all())

    def test_nufilt_projected_loss(self):
        cfg = dict(self.cfg["nufilt"], null_rank=3, rank=4, task_rank=2)
        base, old, new = torch.randn(3, 12, 9)
        merged, info = nufilt(base, old, new, cfg)
        u = torch.linalg.svd(old-base, full_matrices=False).Vh[:3].T
        v = torch.linalg.svd(new-base, full_matrices=False).Vh[:2].T
        loss = ((merged-old) @ u).square().sum() + ((merged-new) @ v).square().sum()
        torch.testing.assert_close(loss, torch.tensor(info["final_loss"]), rtol=1e-5, atol=1e-5)
        self.assertTrue(torch.equal(nufilt(base, base, new, cfg)[0], new))

    def test_checkpoint_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "merged_final.pth"
            p.write_bytes(b"valid")
            require_matching(p.with_suffix(".json"), {"sha256": digest(p)})
            verify(p)
            p.write_bytes(b"corrupt")
            with self.assertRaises(RuntimeError):
                verify(p)
            with self.assertRaises(RuntimeError):
                require_matching(p.with_suffix(".json"), {"other": 1})

    def test_interrupted_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fold = root / "fold_0"
            fold.mkdir()
            model = nn.Linear(2, 2)
            state = model.state_dict()
            torch.save({"backbone." + k: v for k, v in state.items()}, fold / "task_0.pt")
            torch.save(state, fold / "merged_final.pth")
            args = SimpleNamespace(output_dir=root, finetuned_checkpoints=root, merge_model_path=root,
                                   max_slides_per_split=0, baseline="DOP")
            params = (args, model, torch.eye(2), [(None, None, [])]*2, ["A", "B"],
                      [0, 1, 2], torch.device("cpu"), None, 42, 0)
            pred = (np.array([0]), np.array([[1., 0.]]), .1)
            with patch("eval_mergeslide.predict", side_effect=[pred, RuntimeError("stop")]):
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    evaluate_prefixes(*params)
            with patch("eval_mergeslide.predict", return_value=pred) as mock:
                res = evaluate_prefixes(*params)
                self.assertEqual(mock.call_count, 2)
                self.assertEqual(res["macc_acc"], 1.)
                self.assertEqual(res["bwt_acc"], 0.)
                self.assertEqual(res["fgt_acc"], 0.)
