"""Class-level losses and sub-bag filtering."""

import torch
import torch.nn.functional as F


def entropy_loss(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=1).clamp(min=1e-8)
    return -(probs * probs.log()).sum(dim=1).mean()


def diversity_loss(logits: torch.Tensor) -> torch.Tensor:
    mean_probs = F.softmax(logits, dim=1).mean(dim=0).clamp(min=1e-8)
    return -(mean_probs * mean_probs.log()).sum()


def select_confident_subbags(logits: torch.Tensor, top_ratio: float = 0.5):
    with torch.no_grad():
        ent = -(F.softmax(logits, dim=1).clamp(min=1e-8) *
                F.log_softmax(logits, dim=1)).sum(dim=1)
    k = max(1, int(ent.size(0) * top_ratio))
    idx = torch.argsort(ent)[:k]
    return logits[idx], idx


def l2_anchor_loss(params: list[torch.Tensor], params_0: list[torch.Tensor]):
    return sum(((p - p0) ** 2).sum() for p, p0 in zip(params, params_0))
