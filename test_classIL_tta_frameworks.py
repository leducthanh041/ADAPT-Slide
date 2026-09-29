"""OOD naive Class-IL evaluation for feature-space TTA framework baselines."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.metrics import balanced_accuracy_score, f1_score
from tqdm import tqdm
from transformers import AutoModel

from adapt_slide.datasets import Sequential_Generic_MIL_Dataset
from adapt_slide.tta_frameworks import NaiveTTAFramework
from adapt_slide.utils import seed_torch
from test_classIL_tta import build_class_embeddings, ensure_local_hot_storage, eval_task_tta, resolve_hot_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Naive Class-IL TTA framework baselines")
    parser.add_argument("--config", required=True)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--merge_model_path", required=True)
    parser.add_argument("--framework", required=True, choices=sorted(NaiveTTAFramework.VALID))
    parser.add_argument("--M", type=int, default=8)
    parser.add_argument("--K_sub", type=int, default=300)
    parser.add_argument("--n_steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--tta_param_scope", choices=["ln_only"], default="ln_only")
    parser.add_argument("--eata_entropy_ratio", type=float, default=0.4)
    parser.add_argument("--eata_d_margin", type=float, default=0.05)
    parser.add_argument("--eata_fisher_alpha", type=float, default=2000.0)
    parser.add_argument("--eata_fisher_max_slides_per_task", type=int, default=0)
    parser.add_argument("--ema_alpha", type=float, default=0.999)
    parser.add_argument("--cotta_anchor_threshold", type=float, default=0.1)
    parser.add_argument("--cotta_aug_views", type=int, default=32)
    parser.add_argument("--cotta_restore_prob", type=float, default=0.001)
    parser.add_argument("--feature_noise_std", type=float, default=0.005)
    parser.add_argument("--result_csv", type=str, required=True)
    parser.add_argument("--efficiency_json", type=str, required=True)
    parser.add_argument("--fold_start", type=int, default=0)
    parser.add_argument("--fold_end", type=int, default=-1)
    parser.add_argument("--local_files_only", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.framework == "no_tta" and args.n_steps != 0:
        print("[INFO] no_tta ignores --n_steps")
    local_root = ensure_local_hot_storage()
    args.save_dir = str(resolve_hot_path(args.save_dir, local_root))
    args.merge_model_path = str(resolve_hot_path(args.merge_model_path, local_root))
    args.result_csv = str(resolve_hot_path(args.result_csv, local_root))
    args.efficiency_json = str(resolve_hot_path(args.efficiency_json, local_root))

    cfg = OmegaConf.load(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_torch(device, cfg.training.seed)
    dataset = Sequential_Generic_MIL_Dataset(cfg)
    class_embeddings = build_class_embeddings(
        device, dataset.task_names, local_files_only=args.local_files_only
    )
    base_model = AutoModel.from_pretrained(
        "MahmoodLab/TITAN",
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    ).to(device)

    fold_end = cfg.training.num_folds if args.fold_end < 0 else min(args.fold_end, cfg.training.num_folds)
    if not 0 <= args.fold_start < fold_end:
        raise ValueError(f"Invalid fold range [{args.fold_start}, {fold_end})")
    rows, fold_baccs, fold_accs, fold_f1s, fold_times = [], [], [], [], []
    total_adapted = total_skipped = total_optimizer_steps = 0
    wall_start = time.perf_counter()

    for fold_id in tqdm(range(args.fold_start, fold_end), desc="Folds"):
        merge_path = Path(args.merge_model_path) / f"fold_{fold_id}" / "merged_final.pth"
        print(f"\n[Fold {fold_id}] loading {merge_path}")
        base_model.vision_encoder.load_state_dict(
            torch.load(merge_path, map_location="cpu", weights_only=True)
        )
        baseline = NaiveTTAFramework(
            backbone=base_model.vision_encoder,
            class_embeddings=class_embeddings,
            device=device,
            framework=args.framework,
            M=args.M,
            K_sub=args.K_sub,
            n_steps=args.n_steps,
            lr=args.lr,
            eata_entropy_ratio=args.eata_entropy_ratio,
            eata_d_margin=args.eata_d_margin,
            eata_fisher_alpha=args.eata_fisher_alpha,
            ema_alpha=args.ema_alpha,
            cotta_anchor_threshold=args.cotta_anchor_threshold,
            cotta_aug_views=args.cotta_aug_views,
            cotta_restore_prob=args.cotta_restore_prob,
            feature_noise_std=args.feature_noise_std,
        )
        if args.framework == "eata":
            source_loaders = []
            for task_id in range(cfg.training.num_tasks):
                train_loader, _, _ = dataset.get_data_loaders(fold_id, task_id)
                source_loaders.append((task_id, train_loader))
            baseline.compute_fisher(
                source_loaders,
                dataset.task_to_global_class,
                max_slides_per_task=args.eata_fisher_max_slides_per_task,
            )

        task_accs, task_baccs, global_preds, global_targets = [], [], [], []
        fold_elapsed = 0.0
        for task_id in range(cfg.training.num_tasks):
            _, _, test_loader = dataset.get_data_loaders(fold_id, task_id)
            result = eval_task_tta(
                test_loader=test_loader,
                task_id=task_id,
                tta_model=baseline,
                task_to_global_class=dataset.task_to_global_class,
                device=device,
                mode="naive",
                verbose_loss=False,
            )
            metrics, preds, targets, _, conv_preds, conv_targets, elapsed, _ = result
            task_acc = float(metrics["/acc"])
            task_bacc = float(balanced_accuracy_score(targets, preds))
            task_accs.append(task_acc)
            task_baccs.append(task_bacc)
            global_preds.append(conv_preds)
            global_targets.append(conv_targets)
            fold_elapsed += elapsed
            rows.append({
                "framework": args.framework,
                "fold": fold_id,
                "task_id": task_id,
                "task_name": dataset.task_names[task_id],
                "acc": task_acc,
                "bacc": task_bacc,
                "elapsed_s": elapsed,
            })
            print(f"  task={task_id} acc={task_acc * 100:.4f}% bacc={task_bacc * 100:.4f}%")

        y_pred = np.concatenate(global_preds)
        y_true = np.concatenate(global_targets)
        fold_accs.append(float(np.mean(task_accs)))
        fold_baccs.append(float(np.mean(task_baccs)))
        fold_f1s.append(float(f1_score(y_true, y_pred, average="macro")))
        fold_times.append(fold_elapsed)
        total_adapted += baseline.n_adapted
        total_skipped += baseline.n_skipped
        total_optimizer_steps += baseline.n_optimizer_steps
        print(f"[Fold {fold_id}] acc={fold_accs[-1] * 100:.4f}% bacc={fold_baccs[-1] * 100:.4f}%")
        baseline.hard_reset()

    result_path = Path(args.result_csv)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "framework": args.framework,
        "protocol": "ood_forward naive Class-IL; feature-space views for mean_teacher/cotta",
        "bacc_mean": float(np.mean(fold_baccs)), "bacc_std": float(np.std(fold_baccs)),
        "acc_mean": float(np.mean(fold_accs)), "acc_std": float(np.std(fold_accs)),
        "macro_f1_mean": float(np.mean(fold_f1s)), "macro_f1_std": float(np.std(fold_f1s)),
        "n_steps_requested": args.n_steps, "optimizer_steps": total_optimizer_steps,
        "adapted_slides": total_adapted, "skipped_slides": total_skipped,
        "elapsed_s": float(sum(fold_times)), "wall_elapsed_s": float(time.perf_counter() - wall_start),
        "updated_params": baseline.updated_params, "total_params": baseline.total_params,
        "ln_layers": baseline.num_ln_layers,
        "peak_vram_adapt_mb": baseline.peak_vram_adapt_mb,
        "peak_vram_eval_mb": baseline.peak_vram_eval_mb,
    }
    efficiency_path = Path(args.efficiency_json)
    efficiency_path.parent.mkdir(parents=True, exist_ok=True)
    efficiency_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
