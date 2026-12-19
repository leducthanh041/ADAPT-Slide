"""Sequential DOP / NUFILT merging and baseline evaluation. See scripts/merging_baselines."""
import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from adapt_slide.merging import merge_stage
from eval_mergeslide import main as evaluate, save_progress
from tools.run_classil_with_pt_features import _patch_datasets, _patch_sklearn_per_class_metrics

TASKS = ["CAMELYON17", "HEROHE", "BRACS", "UBC_OCEAN", "BRCA", "RCC", "NSCLC", "ESCA", "TGCT", "CESC"]
COUNTS = [4, 2, 7, 5, 2, 3, 2, 2, 2, 2]
PHASES = ["classil", "continual", "taskil"]


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def require_matching(path, expected):
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise RuntimeError(f"Resume refused: configuration or sources changed: {path}")
    else:
        save_progress(path, expected)


def sources(args, fold):
    records = []
    for i, name in enumerate(args.names):
        j = i if args.order == "forward" else len(args.names) - 1 - i
        extra = len(args.names) - 6
        group = f"finetuned_{args.setting}{len(args.names)}_class_prompts" if j < extra else "finetuned"
        expected = args.root / group / f"fold_{fold}/task_{j if j < extra else j-extra}.pt"
        link = args.mapping / f"fold_{fold}/task_{i}.pt"
        if not link.is_file() or not link.samefile(expected) or not link.stat().st_size:
            raise RuntimeError(f"Invalid mapping: {name} {link} expected {expected}")
        stat = link.stat()
        records.append(dict(task=name, path=str(link.resolve()), size=stat.st_size, mtime=stat.st_mtime_ns))
    return records


def expert(record, reference):
    state = torch.load(record["path"], map_location="cpu", weights_only=True)
    count = COUNTS[TASKS.index(record["task"])]
    if state["mlp.weight"].shape != (count, 768) or state["mlp.bias"].shape != (count,):
        raise ValueError(f"Unexpected head: {record}")
    weights = {k[9:]: v.float() for k, v in state.items() if k.startswith("backbone.")}
    if weights.keys() != reference.keys():
        raise ValueError(f"Unexpected backbone keys: {record}")
    for k, v in weights.items():
        if v.shape != reference[k].shape or not torch.isfinite(v).all():
            raise ValueError(f"Invalid {k}: {record}")
    return weights


def stage_path(args, fold, i):
    name = "merged_final" if i == len(args.names) - 1 else f"merged_task_{i}"
    return args.dest / f"fold_{fold}/{name}.pth"


def verify(path):
    record = json.loads(path.with_suffix(".json").read_text())
    if digest(path) != record["sha256"]:
        raise RuntimeError(f"Checkpoint checksum mismatch: {path}")
    return record


def merge_fold(args, model, fold, records, device):
    reference = model.state_dict()
    prev = expert(records[0], reference)
    folder = args.dest / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    require_matching(folder / "sources.json", records)
    stats = []
    for i, record in enumerate(records[1:], 1):
        path = stage_path(args, fold, i)
        meta = path.with_suffix(".json")
        print(f"[{args.method}] fold={fold} stage={i+1}/{len(records)} {record['task']} "
              f"input={record['path']} output={path}", flush=True)
        if meta.exists():
            stats.append(verify(path))
            prev = torch.load(path, map_location="cpu", weights_only=True)
            print(f"[Resume] verified {path}")
            continue
        incoming = expert(record, reference)
        seed = 42000 + 100 * fold + i
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        prev, layers = merge_stage(model, prev, incoming, args.method, args.cfg, device)
        if not all(torch.isfinite(w).all() for w in prev.values()):
            raise FloatingPointError(path)
        info = dict(fold=fold, stage=i+1, task=record["task"], seed=seed,
                    seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                    optimized=sum("skip" not in d for d in layers.values()),
                    eligible=len(layers), other_tensors=len(prev)-len(layers))
        print(json.dumps(info), flush=True)
        tmp = path.with_suffix(".pth.partial")
        torch.save(prev, tmp)
        info.update(sha256=digest(tmp), layers=layers)
        tmp.replace(path)
        save_progress(meta, info)
        stats.append(info)
    save_progress(args.log / f"merge/fold_{fold}.json", stats)


def summarize(args, phases):
    rows = []
    for phase in phases:
        output = args.log / phase
        keys = (["macc_acc", "fgt_acc", "bwt_acc"] if phase == "continual" else
                ["bacc", "acc", "macro_f1", "weighted_f1", "pooled_acc", "pooled_bacc", "eval_s"])
        results = []
        for fold in range(10):
            path = output / f"fold_{fold}/result.json"
            if path.exists():
                result = json.loads(path.read_text())
                if result["fold"] != fold or not all(np.isfinite(result[k]) for k in keys):
                    raise ValueError(path)
                results.append(result)
        if not results:
            print(f"{phase}: no completed folds")
            continue
        summary = {}
        print(f"[{args.method}/{args.variant}/{phase}] {len(results)}/10 folds")
        primary = keys if phase == "continual" else ["bacc", "macro_f1", "weighted_f1"]
        print("fold | " + " | ".join(primary) + " (%, FGT/BWT in pp)")
        for r in results:
            print(f"{r['fold']:4d} | " + " | ".join(f"{r[k]*100:.4f}" for k in primary))
        for key in keys:
            vals = np.array([r[key] for r in results])
            mean, std = float(vals.mean()), float(vals.std())
            summary[key] = dict(mean=mean, std=std)
            scale = 1 if key == "eval_s" else 100
            unit = "s" if key == "eval_s" else "pp" if key in ("fgt_acc", "bwt_acc") else "%"
            print(f"{key}: {mean*scale:.4f} +/- {std*scale:.4f} {unit}")
            rows.append([phase, key, len(vals), mean*scale, std*scale, unit])
        save_progress(output / "summary.json", dict(method=args.method, variant=args.variant,
                      summary=summary, folds=results, smoke_limit=args.limit))
    if rows and (phases == PHASES or phases == ["classil", "continual"]):
        with (args.log / "results.csv").open("w", newline="") as f:
            csv.writer(f).writerows([["phase", "metric", "folds", "mean", "std", "unit"], *rows])


def run(args):
    args.setting, args.order = args.variant.split("_")
    args.names = TASKS[:]
    if args.setting == "ood":
        del args.names[2:4]
    if args.order == "reverse":
        args.names.reverse()
    n = len(args.names)
    key = f"{args.setting}{n}_{args.order}"
    args.mapping = Path(f"checkpoint_mapping_{key}")
    args.root = Path("checkpoints" if n == 10 else "checkpoints_ood")
    args.dest = args.root / args.method / key
    args.log = Path(f"logs/{n}_tasks/{args.variant}/merging_baselines/{args.method}")
    args.cfg = json.loads(Path("configs/merging_baselines.json").read_text())[args.method]
    adapter = None
    if args.adapt:
        if args.phase in ("merge", "taskil"):
            raise ValueError("Only Class-IL and continual evaluation support --adapt")
        from eval_adapt_slide import StudentAdaptation
        adapter = StudentAdaptation
        args.log /= "adapt_slide_fullbag"
        tta_path = Path(f"configs/{args.setting}/best_config.json")
    if args.limit:
        args.log = args.log / f"smoke_{args.limit}"
        if not adapter:
            args.dest = args.log / "checkpoints"
            args.cfg["steps"] = 2
    args.log.mkdir(parents=True, exist_ok=True)
    config = dict(method=args.method, variant=args.variant, tasks=args.names, config=args.cfg,
                  benchmark=str(args.data.resolve()), limit=args.limit, version=1)
    merge_config = config
    if adapter:
        # Smoke runs also use the original full merge checkpoints.
        merge_config = dict(config, limit=0)
        args.method = f"{args.method.upper()}+ADAPT-Slide"
        config = dict(config, method=args.method, tta=json.loads(tta_path.read_text()))
    print(json.dumps(config), flush=True)
    require_matching(args.log / "config.json", config)
    if args.phase == "summary":
        summarize(args, ["classil", "continual"] if adapter else PHASES)
        return
    folds = range(args.start, args.end)
    inputs = {f: sources(args, f) for f in folds}
    for f, records in inputs.items():
        require_matching(args.log / f"sources_{f}.json", records)
    if args.phase != "check":
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one visible CUDA GPU required")
        print("GPU:", os.environ["CUDA_VISIBLE_DEVICES"], torch.cuda.get_device_name(0))
        print("Backbone precision:", "FP32" if args.phase == "merge" or
              torch.cuda.get_device_capability()[0] < 8 else "BF16 autocast")
    if args.phase == "merge":
        from transformers import AutoModel
        args.dest.mkdir(parents=True, exist_ok=True)
        require_matching(args.dest / "config.json", config)
        (args.log / "merge").mkdir(exist_ok=True)
        model = AutoModel.from_pretrained("MahmoodLab/TITAN", trust_remote_code=True).vision_encoder
        model.eval().requires_grad_(False).float()
        for fold in folds:
            merge_fold(args, model, fold, inputs[fold], "cuda:0")
        merged = {}
        for path in sorted((args.log / "merge").glob("fold_*.json")):
            stages = json.loads(path.read_text())
            merged[path.stem] = dict(stages=len(stages), seconds=sum(s["seconds"] for s in stages),
                                     peak_mib=max(s["peak_mib"] for s in stages))
        save_progress(args.log / "merge/summary.json", merged)
        return
    output = args.log / args.phase
    argv = ["--setting", args.setting, "--order", args.order, "--benchmark-root", str(args.data),
            "--fold-start", str(args.start), "--fold-end", str(args.end),
            "--max-slides-per-split", str(args.limit), "--output-dir", str(output),
            "--finetuned-checkpoints", str(args.mapping), "--merge-model-path", str(args.dest)]
    if adapter:
        argv.extend(["--tta-config", str(tta_path)])
    if args.phase == "check":
        argv.append("--check-data-only")
    if adapter or args.phase != "check":
        if json.loads((args.dest / "config.json").read_text()) != merge_config:
            raise RuntimeError("Mismatched merge configuration")
        stages = range(1, n) if args.phase in ("continual", "check") else [n-1]
        for f in folds:
            folder = args.dest / f"fold_{f}"
            if json.loads((folder / "sources.json").read_text()) != inputs[f]:
                raise RuntimeError(f"Source mismatch: {folder}")
            hashes = [verify(stage_path(args, f, i))["sha256"] for i in stages]
            if args.phase == "check":
                print(f"[Check] {folder}: verified {len(hashes)} merged checkpoints")
                continue
            out = output / f"fold_{f}"
            out.mkdir(parents=True, exist_ok=True)
            require_matching(out / "inputs.json", dict(hashes=hashes, bf16=torch.cuda.get_device_capability()[0]>=8))
        if args.phase == "continual":
            argv.append("--prefix")
        if args.phase != "check" and all((output / f"fold_{f}/result.json").exists() for f in folds):
            print("[Resume] All requested folds complete")
            summarize(args, [args.phase])
            return
    _patch_datasets()
    _patch_sklearn_per_class_metrics()
    evaluate(adapter, argv=argv, task_il=args.phase == "taskil",
             baseline=args.method if adapter else args.method.upper())
    if args.phase != "check":
        summarize(args, [args.phase])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["check", "merge", *PHASES, "summary"])
    p.add_argument("method", choices=["dop", "nufilt"])
    p.add_argument("variant", choices=["ind_forward", "ind_reverse", "ood_forward"])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=10)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--adapt", action="store_true", help="Evaluate DOP or NUFILT checkpoints with ADAPT-Slide")
    p.add_argument("--data", type=Path, default=Path("/mmlab_students/storageStudents/nguyenvd/Thuchd/Benchmark_WSI/dataset"))
    args = p.parse_args()
    if not 0 <= args.start < args.end <= 10 or args.limit < 0:
        p.error("Invalid fold range or smoke limit")
    run(args)
