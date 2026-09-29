"""Naive Class-IL TTA baselines adapted to the TITAN slide aggregator.

The wrappers preserve each method's objective/state mechanism while limiting
updates to LayerNorm affine parameters for a matched parameter budget.
"""

from copy import deepcopy
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from adapt_slide.constants import K_PATCHES, TITAN_PS_ARG
from adapt_slide.tta_adapter import collect_adaptation_params, configure_backbone_for_tta


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits.float(), dim=1).clamp_min(1e-8)
    return -(probs * probs.log()).sum(dim=1)


def _information_maximization(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits.float(), dim=1).clamp_min(1e-8)
    conditional = -(probs * probs.log()).sum(dim=1).mean()
    marginal = probs.mean(dim=0)
    diversity = -(marginal * marginal.log()).sum()
    return conditional - diversity


class NaiveTTAFramework(nn.Module):
    """TENT, SHOT, EATA, Mean Teacher, and CoTTA for cached WSI features."""

    VALID = {"tent", "shot", "eata", "mean_teacher", "cotta", "no_tta"}

    def __init__(
        self,
        backbone: nn.Module,
        class_embeddings: torch.Tensor,
        device: torch.device,
        framework: str,
        M: int = 8,
        K_sub: int = 300,
        n_steps: int = 5,
        lr: float = 1e-4,
        param_scope: str = "ln_only",
        eata_entropy_ratio: float = 0.4,
        eata_d_margin: float = 0.05,
        eata_fisher_alpha: float = 2000.0,
        ema_alpha: float = 0.999,
        cotta_anchor_threshold: float = 0.1,
        cotta_aug_views: int = 32,
        cotta_restore_prob: float = 0.001,
        feature_noise_std: float = 0.005,
    ):
        super().__init__()
        if framework not in self.VALID:
            raise ValueError(f"Unsupported framework={framework}; expected {sorted(self.VALID)}")
        self.framework = framework
        self.device = device
        self.M = M
        self.K_sub = K_sub
        self.n_steps = n_steps
        self.class_embeddings = class_embeddings.detach().clone().to(device)
        self.ps = torch.tensor(TITAN_PS_ARG, device=device).int()
        self.eata_entropy_ratio = eata_entropy_ratio
        self.eata_d_margin = eata_d_margin
        self.eata_fisher_alpha = eata_fisher_alpha
        self.ema_alpha = ema_alpha
        self.cotta_anchor_threshold = cotta_anchor_threshold
        self.cotta_aug_views = cotta_aug_views
        self.cotta_restore_prob = cotta_restore_prob
        self.feature_noise_std = feature_noise_std
        self.n_adapted = 0
        self.n_skipped = 0
        self.n_optimizer_steps = 0
        self.n_eata_reliable = 0
        self.n_eata_nonredundant = 0
        self.current_model_probs: Optional[torch.Tensor] = None
        self.peak_vram_adapt_mb = 0.0
        self.peak_vram_eval_mb = 0.0

        self.backbone = configure_backbone_for_tta(backbone, param_scope)
        self.adapt_params, self.adapt_names = collect_adaptation_params(self.backbone, param_scope)
        self.param_anchor = [p.detach().clone() for p in self.adapt_params]
        self.optimizer = torch.optim.Adam(self.adapt_params, lr=lr) if framework != "no_tta" else None
        self._init_backbone = deepcopy(self.backbone.state_dict())
        self._init_optim = deepcopy(self.optimizer.state_dict()) if self.optimizer else None

        self.teacher = None
        self.anchor_model = None
        if framework in {"mean_teacher", "cotta"}:
            self.teacher = deepcopy(self.backbone).to(device).eval()
            self.teacher.requires_grad_(False)
        if framework == "cotta":
            self.anchor_model = deepcopy(self.backbone).to(device).eval()
            self.anchor_model.requires_grad_(False)

        self.fishers: Optional[List[torch.Tensor]] = None
        self.updated_params = sum(p.numel() for p in self.adapt_params)
        self.total_params = sum(p.numel() for p in self.backbone.parameters())
        self.update_ratio = self.updated_params / max(self.total_params, 1)
        self.num_ln_layers = sum(isinstance(m, nn.LayerNorm) for m in self.backbone.modules())
        print(
            f"[{framework}-LN] trainable={self.updated_params:,}/{self.total_params:,} "
            f"M={M} K_sub={K_sub} n_steps={n_steps} lr={lr}"
        )

    def _logits(self, embeds: torch.Tensor) -> torch.Tensor:
        return embeds.float() @ self.class_embeddings

    def _make_subbags(self, features: torch.Tensor, coords: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        n = features.shape[0]
        k = min(self.K_sub, n)
        feat_list, coord_list = [], []
        for _ in range(self.M):
            idx = torch.randperm(n, device=features.device)[:k]
            feat_list.append(features[idx])
            coord_list.append(coords[idx])
        return feat_list, coord_list

    def _forward_subbags(self, model: nn.Module, feat_list: Sequence[torch.Tensor], coord_list: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.cat([model(f, c, self.ps) for f, c in zip(feat_list, coord_list)], dim=0)

    def _feature_view(self, features: torch.Tensor) -> torch.Tensor:
        if self.feature_noise_std <= 0:
            return features
        scale = features.detach().float().std().clamp_min(1e-6)
        return features + torch.randn_like(features) * (self.feature_noise_std * scale)

    def _ema_update(self) -> None:
        if self.teacher is None:
            return
        with torch.no_grad():
            for teacher_param, student_param in zip(self.teacher.parameters(), self.backbone.parameters()):
                teacher_param.mul_(self.ema_alpha).add_(student_param, alpha=1.0 - self.ema_alpha)

    def _restore_cotta(self) -> None:
        if self.framework != "cotta":
            return
        with torch.no_grad():
            for param, anchor in zip(self.adapt_params, self.param_anchor):
                restore = torch.rand_like(param) < self.cotta_restore_prob
                param.copy_(torch.where(restore, anchor, param))

    def _teacher_targets(
        self,
        feat_list: Sequence[torch.Tensor],
        coord_list: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        assert self.teacher is not None
        with torch.no_grad():
            if self.framework == "cotta":
                assert self.anchor_model is not None
                anchor_embeds = self._forward_subbags(self.anchor_model, feat_list, coord_list)
                anchor_confidence = F.softmax(self._logits(anchor_embeds), dim=1).max(dim=1).values.mean()
                if anchor_confidence < self.cotta_anchor_threshold:
                    views = []
                    for _ in range(self.cotta_aug_views):
                        aug_features = [self._feature_view(f) for f in feat_list]
                        views.append(self._logits(self._forward_subbags(self.teacher, aug_features, coord_list)))
                    return torch.stack(views, dim=0).mean(dim=0).detach()
            return self._logits(self._forward_subbags(self.teacher, feat_list, coord_list)).detach()

    @staticmethod
    def _symmetric_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        student_log_probs = F.log_softmax(student_logits.float(), dim=1)
        teacher_log_probs = F.log_softmax(teacher_logits.float(), dim=1)
        student_probs = student_log_probs.exp()
        teacher_probs = teacher_log_probs.exp()
        return 0.5 * (
            F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
            + F.kl_div(teacher_log_probs, student_probs, reduction="batchmean")
        )

    def _eata_loss(self, logits: torch.Tensor) -> Tuple[Optional[torch.Tensor], dict]:
        entropies = _entropy(logits)
        e_margin = self.eata_entropy_ratio * float(torch.log(torch.tensor(logits.shape[1], device=logits.device)))
        reliable = torch.where(entropies < e_margin)[0]
        self.n_eata_reliable += int(reliable.numel())
        if reliable.numel() == 0:
            return None, {"adapt/n_selected": 0, "adapt/eata_reliable": 0}
        selected = reliable
        selected_probs = F.softmax(logits[reliable].detach(), dim=1)
        if self.current_model_probs is not None:
            cosine = F.cosine_similarity(self.current_model_probs.unsqueeze(0), selected_probs, dim=1).abs()
            nonredundant = torch.where(cosine < self.eata_d_margin)[0]
            selected = reliable[nonredundant]
        if selected.numel() == 0:
            return None, {"adapt/n_selected": 0, "adapt/eata_reliable": int(reliable.numel())}
        selected_entropy = entropies[selected]
        weights = torch.exp(-(selected_entropy.detach() - e_margin))
        loss = (weights * selected_entropy).mean()
        if self.fishers is not None:
            fisher_reg = sum((f * (p - p0).square()).sum() for p, p0, f in zip(self.adapt_params, self.param_anchor, self.fishers))
            loss = loss + self.eata_fisher_alpha * fisher_reg
        with torch.no_grad():
            # EATA updates its probability memory only from samples that
            # survive both reliability and redundancy filtering.
            current = F.softmax(logits[selected], dim=1).mean(dim=0)
            self.current_model_probs = current if self.current_model_probs is None else 0.9 * self.current_model_probs + 0.1 * current
        self.n_eata_nonredundant += int(selected.numel())
        return loss, {"adapt/n_selected": int(selected.numel()), "adapt/eata_reliable": int(reliable.numel())}

    @torch.enable_grad()
    def _adapt_step(self, features: torch.Tensor, coords: torch.Tensor) -> dict:
        feat_list, coord_list = self._make_subbags(features, coords)
        embeds = self._forward_subbags(self.backbone, feat_list, coord_list)
        logits = self._logits(embeds)
        log = {"adapt/n_selected": int(logits.shape[0])}
        if self.framework == "tent":
            loss = _entropy(logits).mean()
        elif self.framework == "shot":
            loss = _information_maximization(logits)
        elif self.framework == "eata":
            loss, eata_log = self._eata_loss(logits)
            log.update(eata_log)
            if loss is None:
                log["adapt/skipped_step"] = True
                return log
        elif self.framework in {"mean_teacher", "cotta"}:
            targets = self._teacher_targets(feat_list, coord_list)
            loss = self._symmetric_kl(logits, targets)
        else:
            raise RuntimeError(f"Cannot adapt framework={self.framework}")
        assert self.optimizer is not None
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.n_optimizer_steps += 1
        if self.framework in {"mean_teacher", "cotta"}:
            self._ema_update()
            self._restore_cotta()
        log["loss/total"] = float(loss.detach())
        log["adapt/skipped_step"] = False
        return log

    @torch.no_grad()
    def _predict(self, features: torch.Tensor, coords: torch.Tensor) -> Tuple[int, torch.Tensor]:
        model = self.teacher if self.framework in {"mean_teacher", "cotta"} else self.backbone
        assert model is not None
        model.eval()
        with torch.autocast(device_type=features.device.type, dtype=torch.bfloat16, enabled=features.device.type == "cuda"):
            logits = self._logits(model(features, coords, self.ps))
        probs = F.softmax(logits.float(), dim=1).float()
        return int(probs.argmax(dim=1)), probs.cpu()

    def _begin_vram_window(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def _end_vram_window(self, phase: str) -> None:
        if self.device.type != "cuda":
            return
        torch.cuda.synchronize(self.device)
        peak_mb = float(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2))
        if phase == "adapt":
            self.peak_vram_adapt_mb = max(self.peak_vram_adapt_mb, peak_mb)
        else:
            self.peak_vram_eval_mb = max(self.peak_vram_eval_mb, peak_mb)

    def adapt_and_predict(self, features: torch.Tensor, coords: torch.Tensor) -> Tuple[int, torch.Tensor, int, dict]:
        if self.framework == "no_tta":
            self._begin_vram_window()
            pred, probs = self._predict(features, coords)
            self._end_vram_window("eval")
            self.n_skipped += 1
            return pred, probs, -1, {"slide/adapted": False, "adapt/n_selected": 0}
        self.backbone.train()
        log = {}
        self._begin_vram_window()
        for _ in range(self.n_steps):
            log = self._adapt_step(features, coords)
        self._end_vram_window("adapt")
        self.n_adapted += 1
        self._begin_vram_window()
        pred, probs = self._predict(features, coords)
        self._end_vram_window("eval")
        log["slide/adapted"] = True
        return pred, probs, -1, log

    def compute_fisher(
        self,
        source_loaders: Iterable[Tuple[int, Iterable]],
        task_to_global_class: dict,
        max_slides_per_task: int = 0,
    ) -> None:
        """Estimate EATA's diagonal Fisher from labelled source-train WSIs."""
        if self.framework != "eata":
            return
        fisher = [torch.zeros_like(p) for p in self.adapt_params]
        n_samples = 0
        self.backbone.train()
        for task_id, loader in source_loaders:
            for slide_idx, (features, coords, label) in enumerate(loader):
                if max_slides_per_task and slide_idx >= max_slides_per_task:
                    break
                features = features.to(self.device)
                coords = coords.long().to(self.device)
                idx = torch.randperm(features.shape[0], device=self.device)[:min(K_PATCHES, features.shape[0])]
                target = torch.tensor([task_to_global_class[task_id][int(label)]], device=self.device)
                self.optimizer.zero_grad(set_to_none=True)
                logits = self._logits(self.backbone(features[idx], coords[idx], self.ps))
                F.cross_entropy(logits, target).backward()
                for accumulator, param in zip(fisher, self.adapt_params):
                    if param.grad is not None:
                        accumulator.add_(param.grad.detach().square())
                n_samples += 1
        if n_samples == 0:
            raise RuntimeError("EATA Fisher estimation found no source samples")
        self.fishers = [item.div_(n_samples) for item in fisher]
        self.optimizer.zero_grad(set_to_none=True)
        print(f"[eata-LN] Fisher estimated from {n_samples} source WSIs")

    def hard_reset(self) -> None:
        self.backbone.load_state_dict(self._init_backbone, strict=True)
        if self.optimizer is not None:
            self.optimizer.load_state_dict(self._init_optim)
        if self.teacher is not None:
            self.teacher.load_state_dict(self._init_backbone, strict=True)
        self.current_model_probs = None
        self.n_adapted = self.n_skipped = self.n_optimizer_steps = 0
        self.n_eata_reliable = self.n_eata_nonredundant = 0
