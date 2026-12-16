"""Class-IL evaluation with LayerNorm adaptation on the merged model."""

import json
from pathlib import Path

import torch

from adapt_slide.tta_losses import entropy_loss, l2_anchor_loss, select_confident_subbags
from eval_mergeslide import main


class StudentAdaptation:
    """Continual class-only LN adaptation on the merged model."""

    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--tta-config", type=Path)
        parser.add_argument("--n-steps", type=int)
        parser.add_argument("--entropy-threshold", type=float)
        parser.add_argument("--lr", type=float)
        parser.add_argument("--anchor-weight", type=float)

    @staticmethod
    def load_config(args):
        path = args.tta_config or Path(__file__).resolve().parent / f"configs/{args.setting}/best_config.json"
        config = json.loads(path.read_text())
        if config["tta_param_scope"] != "ln_only":
            raise ValueError(f"{path}: expected ln_only TTA")
        for attr, key, convert in (
            ("n_steps", "n_steps", int), ("entropy_threshold", "entropy_threshold", float),
            ("lr", "lr", float), ("anchor_weight", "beta", float),
        ):
            if getattr(args, attr) is None:
                setattr(args, attr, convert(config[key]))
        args.n_subbags = int(config["M"])
        args.subbag_size = int(config["K_sub"])
        args.top_ratio = float(config["top_ratio"])
        args.tta_config = str(path)

    def __init__(self, backbone, classifier, args, seed):
        if not (args.n_steps >= 0 and args.lr > 0 and args.anchor_weight >= 0
                and args.entropy_threshold >= 0 and args.n_subbags > 0
                and args.subbag_size > 0 and 0 < args.top_ratio <= 1):
            raise ValueError("Invalid adaptation hyperparameters")
        self.backbone = backbone.eval().requires_grad_(False)
        self.classifier = classifier if callable(classifier) else classifier.detach()
        self.args = args
        self.params = [
            p.requires_grad_(True)
            for module in backbone.modules() if isinstance(module, torch.nn.LayerNorm)
            for p in (module.weight, module.bias) if p is not None
        ]
        if not self.params:
            raise ValueError("No affine LayerNorm parameters in the merged model")
        self.anchor = [p.detach().clone() for p in self.params]
        self.optimizer = torch.optim.Adam(self.params, lr=args.lr)
        self.rng = torch.Generator().manual_seed(seed)
        self.adapted = self.skipped = 0
        self.entropy_before = self.entropy_after = 0.0
        print(f"[TTA config] {json.dumps(self.config())}", flush=True)

    def config(self):
        return {k: getattr(self.args, k) for k in (
            "tta_config", "n_steps", "entropy_threshold", "lr", "anchor_weight",
            "n_subbags", "subbag_size", "top_ratio",
        )}

    def logits(self, features, coords, ps):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=features.is_cuda):
            z = self.backbone(features, coords, ps)
        return self.classifier(z.float()) if callable(self.classifier) else z.float() @ self.classifier

    @torch.enable_grad()
    def step(self, features, coords, ps):
        n = len(features)
        bags = []
        for _ in range(self.args.n_subbags):
            idx = torch.randperm(n, generator=self.rng)[:self.args.subbag_size].to(features.device)
            bags.append(self.logits(features[idx], coords[idx], ps))
        selected, _ = select_confident_subbags(torch.cat(bags), self.args.top_ratio)
        loss = self.classification_loss(selected)
        if self.args.anchor_weight:
            loss = loss + self.args.anchor_weight * l2_anchor_loss(self.params, self.anchor)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

    def classification_loss(self, logits):
        return entropy_loss(logits)

    @torch.no_grad()
    def __call__(self, features, coords, ps, logits):
        before = entropy_loss(logits).item()
        self.entropy_before += before
        if self.args.n_steps == 0 or before < self.args.entropy_threshold:
            self.skipped += 1
            self.entropy_after += before
            return logits
        for _ in range(self.args.n_steps):
            self.step(features, coords, ps)
        self.adapted += 1
        logits = self.logits(features, coords, ps)
        self.entropy_after += entropy_loss(logits).item()
        return logits

    def diagnostics(self):
        n = self.adapted + self.skipped
        return {
            "adapted": self.adapted, "skipped": self.skipped,
            "updated_params": sum(p.numel() for p in self.params),
            "entropy_before_mean": self.entropy_before / n,
            "entropy_after_mean": self.entropy_after / n,
            "config": self.config(),
        }


if __name__ == "__main__":
    main(StudentAdaptation)
