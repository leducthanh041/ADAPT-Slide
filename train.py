# train.py
"""
Per-task finetuning of TITAN on sequential TCGA tasks.
Saves one checkpoint per (fold, task): checkpoints/finetuned/fold_{k}/task_{t}.pt
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from sklearn.metrics import balanced_accuracy_score
from tqdm import tqdm

from adapt_slide.constants import NUM_TASKS, NUM_CLASSES, TASK_CLASS_RANGES, K_PATCHES, TITAN_PS_ARG, TASK_NAMES
from adapt_slide.checkpoint_mirror import save_checkpoint_with_mirror
from adapt_slide.datasets import (
    IND_EXTENSION_TASKS, Sequential_Generic_MIL_Dataset,
    build_ind_extension_dataset, build_ind_stream,
)
from adapt_slide.model import build_model, build_prompt_classifier, cosine_lr, EarlyStopping
from adapt_slide.prompts_zeroshot import benchmark_class_prompts
from adapt_slide.utils import seed_torch

def format_bytes(num_bytes: int) -> str:
    """Format bytes as GiB for readable GPU memory logs."""
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def require_cuda_device() -> torch.device:
    """Require CUDA and return the active PyTorch CUDA device."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Refusing to run training on CPU. "
            "Check Slurm GPU allocation, CUDA_VISIBLE_DEVICES, driver, and PyTorch CUDA build."
        )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    return device


def print_gpu_vram(prefix: str, device: torch.device) -> None:
    """Print current GPU identity and VRAM usage."""
    device_idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device_idx)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
    allocated = torch.cuda.memory_allocated(device_idx)
    reserved = torch.cuda.memory_reserved(device_idx)
    used_by_context = total_bytes - free_bytes

    print(
        f"[GPU][{prefix}] "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')} | "
        f"torch_device={device} | "
        f"visible_gpus={torch.cuda.device_count()} | "
        f"current_device={device_idx} | "
        f"name={props.name} | "
        f"total={format_bytes(total_bytes)} | "
        f"free={format_bytes(free_bytes)} | "
        f"used_context={format_bytes(used_by_context)} | "
        f"allocated={format_bytes(allocated)} | "
        f"reserved={format_bytes(reserved)}"
    )


def train_one_task(
    train_loader, val_loader, model: nn.Module,
    num_epochs: int, lr: float, weight_decay: float, device: str,
) -> nn.Module:
    """Finetune model on a single task. Returns the trained model."""
    named_params = list(model.named_parameters())
    exclude = lambda n, p: p.ndim < 2 or any(k in n for k in ("bn","ln","bias","logit_scale"))
    gain_or_bias = [p for n, p in named_params if exclude(n, p) and p.requires_grad]
    rest = [p for n, p in named_params if not exclude(n, p) and p.requires_grad]

    optimizer = torch.optim.AdamW(
        [{"params": gain_or_bias, "weight_decay": 0.0},
         {"params": rest,         "weight_decay": weight_decay}],
        lr=lr,
    )
    total_steps = len(train_loader) * num_epochs
    lr_scheduler = cosine_lr(optimizer, lr, int(total_steps * 0.1), total_steps)
    loss_fn = nn.CrossEntropyLoss()
    scaler  = torch.cuda.amp.GradScaler()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    early_stopping = EarlyStopping(patience=2, verbose=True)

    step = 0
    ps = torch.tensor(TITAN_PS_ARG).int().to(device)

    for epoch in tqdm(range(num_epochs), desc="Epochs"):
        model.train()
        preds_all, targets_all, total_loss = [], [], 0.0

        for features, coords, label in tqdm(train_loader, leave=False):
            lr_scheduler(step)
            # Random patch sampling
            idx      = torch.randperm(features.shape[0])[:K_PATCHES]
            features, coords = features[idx].to(device), coords[idx].long().to(device)

            with torch.cuda.amp.autocast(dtype=amp_dtype):
                logits = model(features, coords, ps)
                loss   = loss_fn(logits, label.to(device))

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            preds_all.append(logits.argmax(1).cpu().numpy())
            targets_all.append(label.numpy())
            total_loss += loss.item()
            step += 1

        bacc = balanced_accuracy_score(
            np.concatenate(targets_all), np.concatenate(preds_all)
        )

        # Validation only after epoch 1 (original logic)
        if epoch > 1:
            model.eval()
            v_preds, v_targets, v_loss = [], [], 0.0
            with torch.no_grad(), torch.cuda.amp.autocast(dtype=amp_dtype):
                for features, coords, labels in val_loader:
                    idx = torch.randperm(features.shape[0])[:K_PATCHES]
                    features = features[idx].to(device)
                    coords   = coords[idx].long().to(device)
                    logits   = model(features, coords, ps)
                    v_loss  += loss_fn(logits, labels.to(device)).item()
                    v_preds.append(logits.argmax(1).cpu().numpy())
                    v_targets.append(labels.numpy())

            avg_val = v_loss / len(val_loader)
            bacc_val = balanced_accuracy_score(
                np.concatenate(v_targets), np.concatenate(v_preds)
            )
            tqdm.write(f"[Epoch {epoch}] BAcc={bacc:.4f} BAcc_val={bacc_val:.4f} "
                       f"Loss={total_loss/len(train_loader):.4f} Val={avg_val:.4f}")
            early_stopping(avg_val, model)
            if early_stopping.early_stop:
                print("Early stopping triggered.")
                break
        else:
            tqdm.write(f"[Epoch {epoch}] BAcc={bacc:.4f} "
                       f"Loss={total_loss/len(train_loader):.4f}")

    model.eval()
    return model


def save_checkpoint(model: nn.Module, save_dir: str, fold_id: int, task_id: int) -> tuple[str, str | None]:
    """Save model state_dict. Returns primary and mirror paths."""
    fold_dir = Path(save_dir) / f"fold_{fold_id}"
    path = fold_dir / f"task_{task_id}.pt"
    primary_path, mirror_path = save_checkpoint_with_mirror(model.state_dict(), path)
    return str(primary_path), str(mirror_path) if mirror_path is not None else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Per-task finetuning of TITAN")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Override checkpoints path from config")
    parser.add_argument("--fold_start", type=int, default=0)
    parser.add_argument("--fold_end",   type=int, default=10)
    parser.add_argument("--ind_extension", choices=IND_EXTENSION_TASKS)
    parser.add_argument("--extension-setting", choices=("ind", "ood"), default="ind")
    parser.add_argument("--features", help="TITAN patch feature root for the selected IND extension")
    parser.add_argument("--benchmark_root", type=Path, help="Benchmark dataset root for BRACS and UBC-OCEAN")
    parser.add_argument("--check_data_only", action="store_true", help="Check extension dataset splits and prompt order without CUDA")
    args = parser.parse_args()  # ← parse ONCE, outside fold loop

    cfg    = OmegaConf.load(args.config)
    if args.ind_extension:
        if not args.features:
            parser.error("--ind_extension requires --features")
        if args.ind_extension in IND_EXTENSION_TASKS[2:] and not args.benchmark_root:
            parser.error("BRACS and UBC-OCEAN require --benchmark_root")
        dataset, split_dir, labels = build_ind_extension_dataset(
            cfg, args.ind_extension, args.features, args.benchmark_root,
            setting=args.extension_setting)
        prompts, templates = benchmark_class_prompts(args.ind_extension, labels)
        print(f"{args.ind_extension} frozen class prompts: {dict(zip(labels, prompts))}", flush=True)
        for fold in range(args.fold_start, args.fold_end):
            subsets = dataset.return_splits(from_id=False, csv_path=split_dir / f"splits_{fold}.csv")
            print(f"Fold {fold}: train/val/test = {tuple(map(len, subsets))}", flush=True)
    if args.check_data_only:
        if not args.ind_extension:
            parser.error("--check_data_only requires --ind_extension")
        raise SystemExit(0)
    device = require_cuda_device()
    print_gpu_vram("startup", device)
    seed_torch(device, cfg.training.seed)

    save_dir = args.save_dir or cfg.paths.finetuned_checkpoints

    # Build prompt classifier ONCE (expensive — loads TITAN text encoder)
    if args.ind_extension:
        if not args.features or not args.save_dir:
            parser.error("--ind_extension requires --features and an explicit staging --save_dir")
        checkpoint_id = IND_EXTENSION_TASKS.index(args.ind_extension)
        for fold in range(args.fold_start, args.fold_end):
            path = Path(save_dir) / f"fold_{fold}" / f"task_{checkpoint_id}.pt"
            if path.exists():
                parser.error(f"Refusing to overwrite {path}; select only untrained folds")
        seq_dataset = build_ind_stream(cfg, args.ind_extension, dataset, split_dir, len(labels))
        from transformers import AutoModel

        titan = AutoModel.from_pretrained("MahmoodLab/TITAN", trust_remote_code=True).to(device).eval()
        with torch.autocast("cuda", torch.float16), torch.no_grad():
            classifier = titan.zero_shot_classifier(prompts, templates, device=str(device))
        del titan
        if classifier.ndim != 2 or classifier.shape[1] != len(labels):
            raise RuntimeError(f"Unexpected classifier shape: {tuple(classifier.shape)}")
        task_ids = [0]
    else:
        classifier, _ = build_prompt_classifier(str(device))
        seq_dataset = Sequential_Generic_MIL_Dataset(cfg)
        task_ids = range(NUM_TASKS)
    print_gpu_vram("after_prompt_classifier", device)

    for fold_id in range(args.fold_start, args.fold_end):
        print(f"\n{'='*50}\nFold {fold_id}\n{'='*50}")

        for task_id in task_ids:
            print(f"\n--- Task {task_id} ({seq_dataset.task_names[task_id]}) ---")
            print_gpu_vram(f"before_task_{task_id}", device)
            train_loader, val_loader, _ = seq_dataset.get_data_loaders(fold_id, task_id)

            model = build_model(
                task_id=task_id,
                num_classes=seq_dataset.num_classes[task_id],
                prompt_classifier=classifier,
                classifier_class_ranges=seq_dataset.classifier_class_ranges,
                device=str(device),
            )
            print_gpu_vram(f"after_build_model_task_{task_id}", device)

            t0 = time.time()
            model = train_one_task(
                train_loader, val_loader, model,
                num_epochs=cfg.training.num_epochs,
                lr=cfg.training.lr,
                weight_decay=cfg.training.weight_decay,
                device=str(device),
            )
            elapsed = time.time() - t0

            output_id = checkpoint_id if args.ind_extension else task_id
            ckpt_path, mirror_path = save_checkpoint(model, save_dir, fold_id, output_id)
            if mirror_path is not None:
                print(f"Saved: {ckpt_path} | Mirror: {mirror_path} | Time: {elapsed:.1f}s")
            else:
                print(f"Saved: {ckpt_path} | Time: {elapsed:.1f}s")

            del model
            torch.cuda.empty_cache()
            print_gpu_vram(f"after_cleanup_task_{task_id}", device)
