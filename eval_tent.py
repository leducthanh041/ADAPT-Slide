"""Online TENT for TITAN. Reference: tent/cfgs/tent.yaml and tent/tent.py."""

import sys

import torch
from torch import nn


STEPS = 10


class TentLN:
    """Report logits from the forward pass preceding the last update."""

    @staticmethod
    def add_arguments(parser):
        pass

    @staticmethod
    def load_config(args):
        print(f"[TENT-LN] Adam lr=0.001 betas=(0.9,0.999) wd=0 steps={STEPS} "
              "episodic=False prediction=pre-update FP32", flush=True)

    def __init__(self, backbone, classifier, args, seed):
        self.model = backbone.train().requires_grad_(False)
        self.head = classifier.detach()
        for module in backbone.modules():
            if isinstance(module, nn.LayerNorm):
                module.requires_grad_(True)
        params = [p for p in backbone.parameters() if p.requires_grad]
        if not params:
            raise ValueError("No LayerNorm affine parameters")
        self.optimizer = torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.999), weight_decay=0)
        self.count = sum(p.numel() for p in params)
        self.updates = 0
        self.slides = 0
        self.entropy_sum = 0.
        print(f"[TENT-LN] new stream: trainable={self.count} classes={self.head.shape[1]}", flush=True)

    @torch.enable_grad()
    def forward_and_adapt(self, features, coords, ps):
        for step in range(STEPS):
            logits, entropy = self._step(features, coords, ps)
            if step == 0:
                self.entropy_sum += entropy
        self.slides += 1
        return logits

    def _step(self, features, coords, ps):
        logits = self.model(features, coords, ps).float() @ self.head
        loss = -(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()
        value = loss.item()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite TENT loss after {self.updates} updates")
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.updates += 1
        return logits.detach(), value

    def diagnostics(self):
        return dict(method="TENT-LN", adapted=self.slides, skipped=0, updated_params=self.count,
                    n_steps=STEPS, optimizer_steps=self.updates, lr=0.001, prediction="pre-final-update",
                    entropy_before_mean=self.entropy_sum / max(self.slides, 1))


if __name__ == "__main__":
    from eval_mergeslide import main

    names = {"mergeslide": "MergeSlide", "nufilt": "NUFILT", "dop": "DOP"}
    main(TentLN, baseline=names[sys.argv[1]] + "+TENT-LN", argv=sys.argv[2:])
