"""Transductive SHOT++-LN on frozen WSI features (SHOT-plus/code/uda)."""

import copy
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from adapt_slide.constants import TITAN_PS_ARG


def refine(z, p):
    z = F.normalize(F.pad(z, (0, 1), value=1))
    for _ in range(2):
        active = p.argmax(1).unique(sorted=True)
        centers = F.normalize(p[:, active].T @ z)
        labels = active[(z @ centers.T).argmax(1)]
        p = F.one_hot(labels, p.size(1)).float()
    return labels


def entropy(p):
    return -(p * (p + 1e-5).log()).sum(1)


def split_target(p):
    h, y = entropy(p), p.argmax(1)
    fraction = (h < h.mean()).sum().item() / len(h)
    known, unknown = [], []
    for c in y.unique():
        ids = (y == c).nonzero().flatten()
        ids = ids[h[ids].argsort()]
        k = int(len(ids) * fraction)
        known.extend(ids[:k].tolist())
        unknown.extend(ids[k:].tolist())
    if not known or not unknown:
        raise ValueError("Empty SHOT++ entropy partition; inspect collapse or increase smoke sample size")
    return known, unknown, y


def rotate(coords, turns):
    xy = coords - coords.amin(0)
    for _ in range(turns):
        x, y = xy.unbind(1)
        xy = torch.stack((y.max() - y, x), 1)
    return xy + coords.amin(0)


def optimizer(groups):
    return torch.optim.SGD(groups, lr=.001, momentum=.9, nesterov=True, weight_decay=.001)


def schedule(opt, step, total):
    for group in opt.param_groups:
        group["lr"] = group.setdefault("base_lr", group["lr"]) * (1 + 10 * step / total) ** (-.75)


def batches(ids, size, drop=False):
    order = [ids[i] for i in torch.randperm(len(ids)).tolist()]
    if drop:
        order = order[:len(order) // size * size]
    return [order[i:i + size] for i in range(0, len(order), size)]


class ShotPlus:
    """SHOT++-LN: target-wide rotation, hypothesis transfer, then MixMatch."""

    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--shot-smoke", action="store_true", help="One epoch per phase on limited data")

    @staticmethod
    def load_config(args):
        if args.shot_smoke != bool(args.max_slides_per_split):
            raise ValueError("Use --shot-smoke together with --max-slides-per-split")

    def __init__(self, backbone, classifier, args, seed):
        self.model = backbone.eval().requires_grad_(False)
        self.head = classifier.detach()
        self.device = classifier.device
        self.ps = torch.tensor(TITAN_PS_ARG, device=self.device, dtype=torch.int32)
        self.ln = [p for m in backbone.modules() if isinstance(m, nn.LayerNorm)
                   for p in m.parameters(recurse=False)]
        if not self.ln:
            raise ValueError("Missing LayerNorm")
        self.epochs = (1, 1, 1) if args.shot_smoke else (15, 15, 100)
        self.stats = dict(method="SHOT++-LN", protocol="transductive", epochs=self.epochs,
                          updated_params=sum(p.numel() for p in self.ln))

    def __call__(self, features, coords, ps, logits):
        return logits

    def diagnostics(self):
        return self.stats

    def encode(self, x, coords):
        return self.model(x.to(self.device), coords.to(self.device), self.ps).float()

    def features(self, ids, turns=None):
        # Recompute activations per slide instead of retaining an entire WSI batch on GPU.
        outputs = []
        for j, i in enumerate(ids):
            x, coords = self.data[i]
            if turns is not None:
                coords = rotate(coords, turns[j])
            if torch.is_grad_enabled():
                z = checkpoint(self.encode, x, coords, use_reentrant=False)
            else:
                z = self.encode(x, coords)
            outputs.append(z)
        return torch.cat(outputs)

    def rotate_pretrain(self, rot, ids, epochs):
        # The frozen feature extractor allows caching all four orientations.
        with torch.no_grad():
            bank = torch.stack([self.features(ids, [r] * len(ids)) for r in range(4)])
        opt = optimizer([dict(params=rot.parameters(), lr=.01)])
        best, score, step = None, -1, 0
        total = epochs * ((len(ids) + 63) // 64)
        def pairs(batch):
            r = torch.randint(4, (len(batch),), device=self.device)
            return rot(torch.cat((bank[0, batch], bank[r, batch]), 1)), r
        for epoch in range(epochs):
            for batch in batches(ids, 64):
                step += 1
                schedule(opt, step, total)
                opt.zero_grad()
                F.cross_entropy(*pairs(batch)).backward()
                opt.step()
                if step % max(1, total // 10) == 0 or step == total:
                    with torch.no_grad():
                        pred, r = pairs(ids)
                        acc = (pred.argmax(1) == r).float().mean().item()
                        if acc > score:
                            best, score = copy.deepcopy(rot.state_dict()), acc
            print(f"[rotation] epoch={epoch+1}/{epochs} best_rotation_acc={score:.4f}", flush=True)
        rot.load_state_dict(best)
        self.stats["rotation_steps"] = step

    def transfer(self, rot, ids, epochs):
        opt = optimizer([dict(params=self.ln), dict(params=rot.parameters(), lr=.01)])
        total = epochs * ((len(ids) + 63) // 64)
        step = 0
        for epoch in range(epochs):
            with torch.no_grad():
                z = self.features(ids)
                labels = refine(z, (z @ self.head).softmax(1))
            for batch in batches(ids, 64):
                step += 1
                schedule(opt, step, total)
                opt.zero_grad()
                z = self.features(batch)
                logits = z @ self.head
                p = logits.softmax(1)
                loss = .3 * F.cross_entropy(logits, labels[batch]) + entropy(p).mean() - entropy(p.mean(0, True)).mean()
                loss.backward()
                turns = torch.randint(4, (len(batch),))
                rotated = self.features(batch, turns.tolist())
                ssl = .6 * F.cross_entropy(rot(torch.cat((z.detach(), rotated), 1)), turns.to(self.device))
                ssl.backward()
                opt.step()
            print(f"[transfer] epoch={epoch+1}/{epochs} steps={step} classes={labels.unique().numel()} "
                  f"last_loss={(loss+ssl).item():.5f}", flush=True)
        self.stats["transfer_steps"] = step

    def mixmatch(self, ids, epochs):
        with torch.no_grad():
            known, unknown, labels = split_target((self.features(ids) @ self.head).softmax(1))
        size = min(36, len(known), len(unknown))
        length = max(len(known), len(unknown)) // size
        total = epochs * length
        self.stats.update(pseudo_labeled=len(known), unlabeled=len(unknown), mix_batch=size)
        print(f"[MixMatch] {self.stats} steps={total}", flush=True)
        opt = optimizer(self.ln)
        beta = torch.distributions.Beta(.75, .75)
        left, right = [], []
        for step in range(1, total + 1):
            if not left:
                left = batches(known, size, drop=True)
            if not right:
                right = batches(unknown, size, drop=True)
            a, b = left.pop(), right.pop()
            schedule(opt, step, total)
            opt.zero_grad()
            views = [self.features(b, torch.randint(4, (size,)).tolist()) for _ in range(2)]
            with torch.no_grad():
                p = sum((z @ self.head).softmax(1) for z in views) / 2
                u = F.normalize(p.square(), p=1)
                y = torch.cat([F.one_hot(labels[a], self.head.size(1)).float(), u, u])
            z = torch.cat([self.features(a), *views])
            perm = torch.randperm(len(z), device=self.device)
            w = beta.sample().item()
            w = max(w, 1 - w)
            logits = (w * z + (1 - w) * z[perm]) @ self.head
            y = w * y + (1 - w) * y[perm]
            lx = F.cross_entropy(logits[:size], y[:size])
            lu = F.mse_loss(logits[size:].softmax(1), y[size:])
            loss = lx + 100 * step / total * lu
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite MixMatch loss")
            loss.backward()
            opt.step()
            if step % length == 0:
                print(f"[MixMatch] epoch={step//length}/{epochs} steps={step} last_loss={loss.item():.5f}", flush=True)
        self.stats["mixmatch_steps"] = total

    def fit_unlabeled(self, samples):
        self.data = list(samples)
        ids = list(range(len(self.data)))
        print(f"[SHOT++-LN] {self.stats} target_wsis={len(ids)}", flush=True)
        rot = nn.Linear(2 * self.head.shape[0], 4).to(self.device)
        self.rotate_pretrain(rot, ids, self.epochs[0])
        for p in self.ln:
            p.requires_grad_(True)
        self.transfer(rot, ids, self.epochs[1])
        self.mixmatch(ids, self.epochs[2])
        self.model.requires_grad_(False).zero_grad(set_to_none=True)
        del self.data
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


if __name__ == "__main__":
    from eval_mergeslide import main
    names = {"mergeslide": "MergeSlide", "nufilt": "NUFILT", "dop": "DOP"}
    main(ShotPlus, baseline=names[sys.argv[1]] + "+SHOT++-LN", argv=sys.argv[2:])
