"""MergeSlide evaluation with frozen class prompts."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel

from adapt_slide.constants import K_PATCHES, TITAN_PS_ARG
from adapt_slide.datasets import build_extended_forward_tasks, collate_MIL
from adapt_slide.metrics import class_il_fold_metrics, class_il_scores, continual_class_il_scores
from adapt_slide.prompts_zeroshot import (
    benchmark_class_prompts, brca_prompts, cesc_prompts, esca_prompts,
    nsclc_prompts, rcc_prompts, tgct_prompts,
)
from adapt_slide.utils import seed_torch


def print_bacc_table(results, protocol="Class-IL"):
    values = np.array([row["bacc"] for row in results]) * 100
    print(f"\n{protocol} Balanced Accuracy (mean across tasks)")
    print("| Fold | bACC (%) |")
    print("|---:|---:|")
    for row, value in zip(results, values):
        print(f"| {row['fold']} | {value:.4f} |")
    print(f"| Mean ± STD | {values.mean():.4f} ± {values.std():.4f} |")
    print(f"Balanced Acc:   {values.mean():.4f}% ({values.std():.4f}%)", flush=True)


def build_prompt_groups(tasks):
    tcga = dict(BRCA=brca_prompts, RCC=rcc_prompts, NSCLC=nsclc_prompts,
                ESCA=esca_prompts, TGCT=tgct_prompts, CESC=cesc_prompts)
    groups = []
    for name, _, _, labels in tasks:
        prompts, _ = tcga[name]() if name in tcga else benchmark_class_prompts(name.lower(), labels)
        if len(prompts) != len(labels):
            raise ValueError(f"{name}: expected {len(labels)} class prompt groups")
        groups.extend(prompts)
    return groups


@torch.no_grad()
def predict(backbone, classifier, dataset, offset, device, seed, description, limit, adapt=None):
    if hasattr(adapt, "predict_dataset"):
        return adapt.predict_dataset(dataset, offset, seed, description, limit)
    if limit:
        dataset = torch.utils.data.Subset(dataset, range(min(len(dataset), limit)))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_MIL)
    rng = torch.Generator().manual_seed(seed)
    ps = torch.tensor(TITAN_PS_ARG, dtype=torch.int32, device=device)
    probabilities, ys = [], []
    elapsed = 0.0
    for features, coords, label in tqdm(loader, desc=description, leave=False):
        if features.shape[0] == 0:
            raise ValueError(f"{description}: slide has no patches")
        start = time.perf_counter()
        idx = torch.randperm(features.shape[0], generator=rng)[:K_PATCHES]
        features, coords = features[idx].to(device).float(), coords[idx].to(device).long()
        if hasattr(adapt, "forward_and_adapt"):
            logits = adapt.forward_and_adapt(features, coords, ps)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8):
                z = backbone(features, coords, ps)
            logits = classifier(z.float()) if callable(classifier) else z.float() @ classifier
            if adapt is not None:
                logits = adapt(features, coords, ps, logits)
        probabilities.append(logits.softmax(dim=1).cpu())
        ys.append(label + offset)
        elapsed += time.perf_counter() - start
    return torch.cat(ys).numpy(), torch.cat(probabilities).numpy(), elapsed


def save_progress(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def fit_target(adapt, splits, seed, limit):
    """Only transductive adapters see the unlabeled prefix before scoring."""
    if not hasattr(adapt, "fit_unlabeled"):
        return 0.
    def samples():
        for task, split in enumerate(splits):
            data = split[2]
            if limit:
                data = torch.utils.data.Subset(data, range(min(len(data), limit)))
            rng = torch.Generator().manual_seed(seed + task)
            for x, coords, _ in DataLoader(data, batch_size=1, shuffle=False, collate_fn=collate_MIL):
                if not len(x):
                    raise ValueError("Empty WSI")
                idx = torch.randperm(len(x), generator=rng)[:K_PATCHES]
                yield x[idx].float(), coords[idx].long()
    start = time.perf_counter()
    adapt.fit_unlabeled(samples())
    return time.perf_counter() - start


def evaluate_prefixes(args, backbone, classifier, splits, names, offsets, device, adapter, seed, fold):
    n = len(names)
    matrices = {key: np.full((n, n), np.nan) for key in ("acc", "bacc", "count")}
    logs = []
    for stage in range(n):
        fold_name = f"fold_{fold}"
        progress = args.output_dir / fold_name / f"stage_{stage}.json"
        if args.baseline and progress.exists():
            rows = json.loads(progress.read_text())
            if [r["test_task"] for r in rows] != names[:stage + 1]:
                raise ValueError(f"Invalid stage cache: {progress}")
            for task, row in enumerate(rows):
                for key in matrices:
                    matrices[key][stage, task] = row["n_test" if key == "count" else key]
            logs.extend(rows)
            print(f"[Resume] {fold_name} stage={stage + 1} complete")
            continue
        if stage == 0:
            ckpt = args.finetuned_checkpoints / fold_name / "task_0.pt"
        else:
            filename = "merged_final.pth" if stage == n - 1 else f"merged_task_{stage}.pth"
            ckpt = args.merge_model_path / fold_name / filename
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if stage == 0:
            state = {key.removeprefix("backbone."): value for key, value in state.items()
                     if key.startswith("backbone.")}
        backbone.load_state_dict(state)
        del state
        seed_torch(device, seed)
        head = classifier[:, :offsets[stage + 1]]
        adapt = adapter(backbone, head, args, seed) if adapter else None
        print(f"[Fold {fold}] stage={stage + 1}/{n} checkpoint={ckpt}", flush=True)
        if hasattr(adapt, "estimate_fisher"):
            adapt.estimate_fisher([s[0] for s in splits[:stage + 1]], fold, ckpt)
        fit_s = fit_target(adapt, splits[:stage + 1], seed, args.max_slides_per_split)
        for task in range(stage + 1):
            y, p, elapsed = predict(backbone, head, splits[task][2], offsets[task], device,
                                    seed + task, names[task], args.max_slides_per_split, adapt)
            scores = class_il_scores(y, p)
            for key, value in {**scores, "count": len(y)}.items():
                matrices[key][stage, task] = value
            event = {"stage": stage + 1, "test_task": names[task], **scores,
                     "n_test": len(y), "eval_s": elapsed}
            if fit_s:
                event["fit_s"] = fit_s if task == 0 else 0.
                event["eval_s"] += event["fit_s"]
            if hasattr(adapt, "estimate_fisher"):
                event["fisher_s"] = adapt.fisher_s if task == 0 else 0.
                event["total_s"] = elapsed + event["fisher_s"]
            logs.append(event)
            print(json.dumps(event), flush=True)
        if hasattr(adapt, "estimate_fisher"):
            save_progress(progress.with_name(f"diagnostics_{stage}.json"), adapt.diagnostics())
        if args.baseline:
            save_progress(progress, logs[-(stage + 1):])
        if adapt:
            print(json.dumps({"stage": stage + 1, "adaptation": adapt.diagnostics()}), flush=True)
        del adapt

    folder = args.output_dir / f"fold_{fold}"
    folder.mkdir(exist_ok=bool(args.baseline))
    for name, matrix in matrices.items():
        with (folder / f"{name}_matrix.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["state_after_task", *names])
            for i, row in enumerate(matrix):
                writer.writerow([names[i], *["" if np.isnan(x) else f"{x:.10g}" for x in row]])
    with (folder / "events.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(logs[0]))
        writer.writeheader()
        writer.writerows(logs)
    result = {"fold": fold, **continual_class_il_scores(matrices["acc"], matrices["count"])}
    if "fisher_s" in logs[0]:
        result.update({k: sum(row[k] for row in logs) for k in ("fisher_s", "eval_s", "total_s")})
    return result


def save_classification_summary(output_dir, results, limit):
    summary = {}
    keys = ("acc", "bacc", "pooled_acc", "pooled_bacc", "macro_f1", "weighted_f1", "eval_s")
    if "prior_delta_pp" in results[0]:
        keys += ("ln_bacc", "prior_delta_pp")
    for key in keys:
        values = [row[key] for row in results]
        summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    save_progress(output_dir / "summary.json", dict(summary=summary, folds=results, smoke_limit=limit))


def report_prefixes(output_dir, results, limit, *, print_table):
    labels = {"macc_acc": "Mean ACC", "fgt_acc": "FGT", "bwt_acc": "BWT"}
    values = {key: np.array([row[key] for row in results]) for key in labels}
    summary = {key: {"mean": float(v.mean()), "std": float(v.std())} for key, v in values.items()}
    (output_dir / "summary.json").write_text(json.dumps(
        {"summary": summary, "folds": results, "smoke_limit": limit}, indent=2))
    if not print_table:
        return
    print("| Fold | Mean ACC (%) | FGT (pp) | BWT (pp) |")
    print("|---:|---:|---:|---:|")
    for row in results:
        print(f"| {row['fold']} | " + " | ".join(f"{row[key] * 100:.4f}" for key in labels) + " |")
    print("| Mean +/- STD | " + " | ".join(
        f"{summary[key]['mean'] * 100:.4f} +/- {summary[key]['std'] * 100:.4f}" for key in labels
    ) + " |", flush=True)


def load_task_head(path, n_classes, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    weight = state["mlp.weight"].to(device=device, dtype=torch.float32)
    bias = state["mlp.bias"].to(device=device, dtype=torch.float32)
    if weight.ndim != 2 or weight.shape[0] != n_classes or bias.shape != (n_classes,):
        raise ValueError(f"{path}: head does not match the task label space")
    def linear(z):
        return torch.nn.functional.linear(z, weight, bias)
    linear.weight, linear.bias = weight, bias
    return linear


def main(adapter=None, *, task_il=False, argv=None, baseline=None):
    parser = argparse.ArgumentParser(description=adapter.__doc__ if adapter else __doc__)
    parser.add_argument("--setting", choices=("ind", "ood"), default="ind")
    parser.add_argument("--order", choices=("forward", "reverse"), default="forward",
                        help="Extended task order; reverse is supported for IND10")
    parser.add_argument("--config")
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--merge-model-path", type=Path)
    parser.add_argument("--prefix", action="store_true", help="Evaluate all continual checkpoints")
    parser.add_argument("--finetuned-checkpoints", type=Path, help="Mapped checkpoints for stage 1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold-start", type=int, default=0)
    parser.add_argument("--fold-end", type=int, default=10)
    parser.add_argument("--max-slides-per-split", type=int, default=0, help="Smoke-test limit per task/split")
    parser.add_argument("--check-data-only", action="store_true")
    if adapter:
        adapter.add_arguments(parser)
    args = parser.parse_args(argv)
    args.baseline = baseline
    supported_tta = ("NUFILT+ADAPT-Slide", "DOP+ADAPT-Slide",
                     "MergeSlide+SHOT++-LN", "NUFILT+SHOT++-LN", "DOP+SHOT++-LN",
                     "MergeSlide+TENT-LN", "NUFILT+TENT-LN", "DOP+TENT-LN")
    supported_tta += tuple(name + "-fast" for name in supported_tta if name.endswith("+SHOT++-LN"))
    supported_tta += tuple(name + suffix for name in ("MergeSlide", "NUFILT", "DOP")
                           for suffix in ("+EATA-LN", "+CoTTA-LN"))
    if task_il:
        supported_tta = tuple(name for name in supported_tta if not name.endswith("+ADAPT-Slide"))
        supported_tta += tuple(name + "+LN-Prior" for name in ("MergeSlide", "NUFILT", "DOP"))
    if baseline and (args.merge_model_path is None or (adapter and baseline not in supported_tta)):
        parser.error("Expected explicit merge checkpoints and a supported evaluation mode")
    if args.order == "reverse" and args.setting != "ind":
        parser.error("Reverse order requires IND10")
    if task_il and args.prefix:
        parser.error("Task-IL requires final checkpoint evaluation")
    if task_il and args.finetuned_checkpoints is None:
        args.finetuned_checkpoints = Path("checkpoint_mapping_ood8_forward" if args.setting == "ood"
                                         else f"checkpoint_mapping_ind10_{args.order}")
    if args.prefix and not args.finetuned_checkpoints:
        parser.error("--prefix requires --finetuned-checkpoints")
    if args.config is None:
        args.config = ("configs/default_ood_eval_num_workers0.yaml" if args.setting == "ood"
                       else "configs/default_eval_num_workers0.yaml")
    if args.merge_model_path is None:
        args.merge_model_path = Path("checkpoints_ood/merged_ood8_forward" if args.setting == "ood"
                                     else f"checkpoints/merged_ind10_{args.order}")
    if adapter:
        adapter.load_config(args)
    cfg = OmegaConf.load(args.config)
    if not 0 <= args.fold_start < args.fold_end <= 10 or cfg.dataset.order != "forward":
        parser.error("Use a forward config and a non-empty fold range within [0, 10)")
    if args.max_slides_per_split < 0:
        parser.error("Smoke-test limit cannot be negative")

    tasks = build_extended_forward_tasks(cfg, args.benchmark_root, args.setting)
    names = [task[0] for task in tasks]
    expected = ["CAMELYON17", "HEROHE", "BRACS", "UBC_OCEAN", "BRCA", "RCC", "NSCLC", "ESCA", "TGCT", "CESC"]
    if args.setting == "ood":
        del expected[2:4]
    if names != expected:
        raise ValueError(f"Unexpected task order: {names}")
    if args.order == "reverse":
        tasks.reverse()
        names.reverse()
    counts = [len(task[3]) for task in tasks]
    offsets = np.cumsum([0, *counts]).tolist()
    if offsets[-1] != (19 if args.setting == "ood" else 31):
        raise ValueError(f"Unexpected number of global classes: {offsets[-1]}")
    method = baseline or ('ADAPT-Slide student' if adapter else 'MergeSlide')
    print(f"[Run] setting={args.setting} order={args.order} method={method} "
          f"protocol={'Task-IL' if task_il else 'Class-IL'} "
          f"evaluation={'continual' if args.prefix else 'final'} "
          f"folds={args.fold_start}..{args.fold_end - 1} "
          f"max_slides_per_task={args.max_slides_per_split or 'all'}", flush=True)
    print(f"[Run] task order: {' -> '.join(names)} | global classes: {offsets[-1]}", flush=True)
    classes = [f"{name}/{label}" for name, _, _, labels in tasks for label in labels]
    prompts = None if task_il else build_prompt_groups(tasks)
    results = []
    if not args.check_data_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        titan = AutoModel.from_pretrained("MahmoodLab/TITAN", trust_remote_code=True).to(device).eval()
        classifier = None
        if not task_il:
            with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=device.type == "cuda"):
                classifier = titan.zero_shot_classifier(prompts, brca_prompts()[1], device=str(device))
            classifier = classifier.detach().float()
            if classifier.ndim != 2 or classifier.shape[1] != len(classes):
                raise ValueError(f"Unexpected classifier shape: {tuple(classifier.shape)}")
        backbone = titan.vision_encoder.eval().requires_grad_(False)
        del titan

    for fold in range(args.fold_start, args.fold_end):
        cached = args.output_dir / f"fold_{fold}" / "result.json"
        if baseline and not args.check_data_only and cached.exists():
            result = json.loads(cached.read_text())
            if result["fold"] != fold:
                raise ValueError(f"Invalid fold cache: {cached}")
            results.append(result)
            print(f"[Resume] {baseline} fold={fold} complete", flush=True)
            if fold == args.fold_end - 1 and baseline.endswith(("+TENT-LN", "+SHOT++-LN", "+SHOT++-LN-fast", "+EATA-LN", "+CoTTA-LN")):
                if args.prefix:
                    report_prefixes(args.output_dir, results, args.max_slides_per_split, print_table=True)
                else:
                    save_classification_summary(args.output_dir, results, args.max_slides_per_split)
            continue
        merged = args.merge_model_path / f"fold_{fold}/merged_final.pth"
        if not args.check_data_only and not merged.is_file():
            raise FileNotFoundError(merged)
        splits = []
        for name, dataset, split_dir, _ in tasks:
            data = dataset.return_splits(from_id=False, csv_path=Path(split_dir) / f"splits_{fold}.csv")
            if any(split is None or len(split) == 0 for split in data):
                raise ValueError(f"Empty split: fold {fold}, {name}")
            print(f"fold={fold} task={name} train/val/test={tuple(map(len, data))}", flush=True)
            splits.append(data)
        if args.check_data_only:
            continue

        seed = int(cfg.training.seed) + fold
        fold_dir = args.output_dir / f"fold_{fold}"
        if baseline:
            fold_dir.mkdir(exist_ok=True)
        if args.prefix:
            result = evaluate_prefixes(args, backbone, classifier, splits, names, offsets,
                                       device, adapter, seed, fold)
            if baseline:
                save_progress(fold_dir / "result.json", result)
            results.append(result)
            print(f"[Fold {fold}] Mean ACC={result['macc_acc'] * 100:.4f}% "
                  f"FGT={result['fgt_acc'] * 100:.4f} pp "
                  f"BWT={result['bwt_acc'] * 100:.4f} pp", flush=True)
            report_prefixes(args.output_dir, results, args.max_slides_per_split,
                            print_table=fold == args.fold_end - 1)
            continue
        seed_torch(device, seed)
        if task_il and hasattr(adapter, "begin_fold"):
            adapter.begin_fold(device)
        state = torch.load(merged, map_location="cpu", weights_only=True)
        backbone.load_state_dict(state)
        adapt = adapter(backbone, classifier, args, seed) if adapter and not task_il else None
        if hasattr(adapt, "estimate_fisher"):
            adapt.estimate_fisher([s[0] for s in splits], fold, merged)
        fit_s = fit_target(adapt, splits, seed, args.max_slides_per_split)
        fold_dir.mkdir(exist_ok=bool(baseline))
        ys, ps, timed, per_task = [], [], [], {}
        task_class_rows = []
        for task, data in enumerate(splits):
            head = classifier
            offset = offsets[task]
            if task_il:
                path = args.finetuned_checkpoints / f"fold_{fold}" / f"task_{task}.pt"
                head = load_task_head(path, counts[task], device)
                if adapter:
                    backbone.load_state_dict(state)
                    adapt = adapter(backbone, head, args, seed + task)
                    if hasattr(adapt, "estimate_fisher"):
                        adapt.estimate_fisher([data[0]], fold, merged, names[task])
                    print(f"[Fold {fold}] Task-IL adaptation: {names[task]}", flush=True)
                    fit_s += fit_target(adapt, [data], seed + task, args.max_slides_per_split)
                offset = 0
            y, p, elapsed = predict(backbone, head, data[2], offset, device,
                                    seed + task, names[task], args.max_slides_per_split, adapt)
            score = class_il_scores(y, p)
            if not task_il and hasattr(adapt, "take_post_ln_predictions"):
                before = adapt.take_post_ln_predictions()
                if before.shape != p.shape:
                    raise ValueError("Mismatched pre/post correction predictions")
                score["ln_only"] = class_il_scores(y, before)
                correct_before = before.argmax(1) == y
                correct_after = p.argmax(1) == y
                score["corrected"] = int((~correct_before & correct_after).sum())
                score["corrupted"] = int((correct_before & ~correct_after).sum())
                print(f"[Fold {fold}] {names[task]} bACC LN={score['ln_only']['bacc']:.4%} "
                      f"LN+C={score['bacc']:.4%} corrected={score['corrected']} "
                      f"corrupted={score['corrupted']}", flush=True)
            if task_il:
                lo, hi = offsets[task:task + 2]
                _, rows = class_il_fold_metrics(y, p, classes[lo:hi])
                task_class_rows.extend(rows)
                y = y + lo
                p = np.pad(p, ((0, 0), (lo, len(classes) - hi)))
                if adapt is not None:
                    score["adaptation"] = adapt.diagnostics()
                print(f"[Fold {fold}] {names[task]} BAcc={score['bacc'] * 100:.4f}% "
                      f"Acc={score['acc'] * 100:.4f}%", flush=True)
            ys.append(y)
            ps.append(p)
            timed.append(elapsed)
            per_task[names[task]] = score
        del state
        y, p = np.concatenate(ys), np.concatenate(ps)
        fold_metrics, per_class = class_il_fold_metrics(y, p, classes)
        if task_il:
            per_class = task_class_rows
        with (fold_dir / "per_class.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["class", "support", "precision", "recall", "auc_ovr"])
            writer.writerows(per_class)
        np.savez_compressed(fold_dir / "predictions.npz", targets=y, probabilities=p,
                            task_ids=np.repeat(np.arange(len(names)), [len(v) for v in ys]))
        result = {"fold": fold,
                  "acc": float(np.mean([row["acc"] for row in per_task.values()])),
                  "bacc": float(np.mean([row["bacc"] for row in per_task.values()])),
                  **fold_metrics,
                  "eval_s": sum(timed), "n_test": len(y), "per_task": per_task}
        if adapt is not None and not task_il:
            result["adaptation"] = adapt.diagnostics()
            if hasattr(adapt, "take_post_ln_predictions"):
                result["ln_bacc"] = float(np.mean([r["ln_only"]["bacc"] for r in per_task.values()]))
                result["prior_delta_pp"] = 100 * (result["bacc"] - result["ln_bacc"])
                print(f"[Fold {fold}] Prior delta={result['prior_delta_pp']:+.4f} pp", flush=True)
        if hasattr(adapt, "estimate_fisher"):
            fisher_s = sum(s["adaptation"]["fisher_s"] for s in per_task.values()) if task_il else adapt.fisher_s
            result.update(fisher_s=fisher_s, total_s=fisher_s + result["eval_s"])
        if fit_s:
            result.update(fit_s=fit_s, predict_s=sum(timed), eval_s=fit_s + sum(timed))
        if task_il and hasattr(adapter, "finish_fold"):
            adapter.finish_fold(result, args, device, y, p)
        if baseline:
            save_progress(fold_dir / "result.json", result)
        results.append(result)
        print(f"[Fold {fold}] BAcc={result['bacc'] * 100:.4f}%", flush=True)
        print(json.dumps(result), flush=True)
        save_classification_summary(args.output_dir, results, args.max_slides_per_split)

    if results and not args.prefix:
        print_bacc_table(results, "Task-IL" if task_il else "Class-IL")
        if task_il and hasattr(adapter, "report"):
            adapter.report(args, results)


if __name__ == "__main__":
    main()
