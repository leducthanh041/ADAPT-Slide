"""Final merged Task-IL evaluation: full-bag LN updates then online prior correction."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from eval_adapt_slide import StudentAdaptation
from eval_mergeslide import main, save_classification_summary, save_progress


class OnlinePrior(StudentAdaptation):
    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--reference", type=Path, required=True)

    @classmethod
    def load_config(cls, args):
        for key in ("tta_config", "n_steps", "entropy_threshold", "lr", "anchor_weight"):
            setattr(args, key, None)
        ln = super().load_config(args)
        prior = json.loads(Path(args.tta_config).with_name("prior_config.json").read_text())
        if not (0 < prior["gamma"] <= 1 and 0 <= prior["tau"] <= 1
                and 0 <= prior["alpha"] < math.inf and prior["dtype"] in ("float32", "float64")
                and prior["reset"] == "task" and prior["input"] == "post_ln_uncorrected"
                and prior["gate"] == "normalized_entropy >= tau"):
            raise ValueError("Unsupported prior configuration")
        args.prior = prior
        reference = json.loads(args.reference.read_text())
        args.refs = {r["fold"]: r for r in reference["folds"]}
        if reference.get("smoke_limit") or set(args.refs) != set(range(10)):
            raise ValueError(f"Incomplete reference: {args.reference}")
        manifest = dict(version=1, method=args.baseline, setting=args.setting, order=args.order,
                        model=str(args.merge_model_path), heads=str(args.finetuned_checkpoints),
                        dataset=str(args.benchmark_root), config=Path(args.config).read_text(),
                        limit=args.max_slides_per_split, prior=prior, ln=ln,
                        reference=str(args.reference))
        print("[Protocol]", args.baseline, args.merge_model_path, prior)
        if args.check_data_only:
            return
        out = args.output_dir
        out.mkdir(parents=True, exist_ok=True)
        path = out / "config.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError(f"Config mismatch: {path}; select a fresh output directory")
        elif any(out.glob("fold_*")):
            raise ValueError(f"Unverified cache in {out}")
        else:
            save_progress(path, manifest)
        for fold in range(args.fold_start, args.fold_end):
            folder = out / f"fold_{fold}"
            cache = folder / "result.json"
            if cache.exists():
                row = json.loads(cache.read_text())
                if (row["fold"] != fold or list(row["per_task"]) != list(args.refs[fold]["per_task"])
                        or not 0 <= row["bacc"] <= 1
                        or any(not (folder / f).is_file() for f in ("per_class.csv", "predictions.npz"))
                        or (not args.max_slides_per_split and row["n_test"] != args.refs[fold]["n_test"])):
                    raise ValueError(f"Invalid result: {cache}")

    def __init__(self, backbone, classifier, args, seed):
        super().__init__(backbone, classifier, args, seed)
        self.prior = None
        self.gated = self.changed = 0

    @torch.no_grad()
    def __call__(self, features, coords, ps, logits):
        return self.correct(super().__call__(features, coords, ps, logits))

    @torch.no_grad()
    def correct(self, z):
        cfg = self.args.prior
        if z.ndim != 2 or z.size(0) != 1 or z.size(1) < 2:
            raise ValueError("Expected one WSI with a local class head")
        z = z.to(getattr(torch, cfg["dtype"]))
        if self.prior is None:
            self.prior = torch.full_like(z, 1 / z.size(1))
        logp = z.log_softmax(1)
        p = logp.exp()
        entropy = -(p * logp).sum() / math.log(z.size(1))
        output = z
        if entropy >= cfg["tau"]:
            self.gated += 1
            output = z - cfg["alpha"] * self.prior.clamp_min(1e-6).log()
            self.changed += int(output.argmax() != z.argmax())
        # Update only after forming the prediction, including for ungated slides.
        self.prior.lerp_(p, cfg["gamma"])
        return output

    def diagnostics(self):
        return dict(super().diagnostics(), prior_gated=self.gated, prior_changed=self.changed,
                    final_prior=self.prior[0].tolist())

    @staticmethod
    def begin_fold(device):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    @staticmethod
    def finish_fold(row, args, device, y, p):
        fold = row["fold"]
        ref = args.refs[fold]
        if list(row["per_task"]) != list(ref["per_task"]):
            raise ValueError("Baseline task order mismatch")
        if not args.max_slides_per_split:
            if row["n_test"] != ref["n_test"]:
                raise ValueError("Baseline WSI count mismatch")
            row.update(baseline_bacc=ref["bacc"], delta_bacc_pp=100*(row["bacc"]-ref["bacc"]))
        for key in ("adapted", "skipped", "prior_gated", "prior_changed"):
            row[key] = sum(t["adaptation"][key] for t in row["per_task"].values())
        row["wsi_per_s"] = row["n_test"] / row["eval_s"]
        if device.type == "cuda":
            row["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
        path = args.output_dir / f"fold_{fold}/per_class.csv"
        with path.open() as handle:
            rows = list(csv.reader(handle))
        scores = f1_score(y, p.argmax(1), labels=np.arange(p.shape[1]), average=None, zero_division=0)
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(rows[0] + ["f1"])
            for record, score in zip(rows[1:], scores, strict=True):
                writer.writerow(record + [score])

    @staticmethod
    def report(args, results):
        save_classification_summary(args.output_dir, results, args.max_slides_per_split)
        path = args.output_dir / "summary.json"
        data = json.loads(path.read_text())
        for key in ("baseline_bacc", "delta_bacc_pp", "wsi_per_s", "peak_allocated_gib",
                    "adapted", "skipped", "prior_gated", "prior_changed"):
            if all(key in row for row in results):
                values = [row[key] for row in results]
                data["summary"][key] = dict(mean=float(np.mean(values)), std=float(np.std(values)))
        save_progress(path, data)
        for key, stat in data["summary"].items():
            scale = 100 if key.endswith(("acc", "f1")) else 1
            unit = " (%)" if scale == 100 else ""
            print(f"{key}{unit}: {scale*stat['mean']:.4f} +/- {scale*stat['std']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--merger", required=True, choices=("MergeSlide", "DOP", "NUFILT"))
    options, rest = parser.parse_known_args()
    main(OnlinePrior, task_il=True, argv=rest, baseline=options.merger + "+LN-Prior")
