#!/usr/bin/env python3
"""Fold-wise OOD/IND significance tests for ADAPT-Slide Class-IL bACC.

The reference values are read only from logs/final_best_tta.  Each row in a
reference CSV corresponds to one task within one CV fold, so bACC is averaged
over the six tasks before paired testing against the matched baseline fold.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


EXPECTED_FOLDS = 10
METRIC = "bacc"
SUMMARY_RE = re.compile(r"\[SUMMARY\]\s+fold=(?P<fold>\d+).*?bacc=(?P<bacc>[\d.]+)%")
FOLD_LINE_RE = re.compile(
    r"\[Fold\s+(?P<fold>\d+)\]\s+Acc=[\d.]+%\s+BAcc=(?P<bacc>[\d.]+)%"
)
CLASS_IL_FOLD_RE = re.compile(
    r"\[Fold\s+(?P<fold>\d+)\]\s+Class-IL\s+ACC=[\d.]+%\s+BAcc=(?P<bacc>[\d.]+)%"
)
RESULT_FOLD_RE = re.compile(r"(?:\[Fold\s+|\bfold=)(?P<fold>\d+)", re.IGNORECASE)
RESULT_BACC_RE = re.compile(r"\bbacc=(?P<value>[\d.]+)(?P<percent>%?)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired fold-wise Class-IL bACC tests for ADAPT-Slide."
    )
    parser.add_argument("--setting", choices=("ind", "ind_reverse", "ood"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def baseline_sources(setting: str) -> list[dict]:
    """Return the CAST-Slide baseline provenance for a single setting."""
    root = Path("/mmlab_students/storageStudents/nguyenvd/Thanhld/WSI")
    if setting == "ind":
        mergeslide = {
            "name": "MergeSlide", "family": "model_merging_baseline",
            "type": "task_csv_mean",
            "path": "logs/base_results/IND_results/test_new_run/baseline_tcp_routing_results.csv",
        }
        guided = [
            ("AdaMerging", "result_metric_log", root / "AdaMerging/logs/adamerging/ind/result.log"),
            ("AdaRank", "result_metric_log", root / "AdaRank/logs/adarank/ind_class_il/result.log"),
            ("Hi-Vec", "result_metric_log", root / "Hi-Vec/logs/hivec/ind_class_il/result.log"),
            ("MINGLE", "summary_log", root / "MINGLE/logs/mingle_prefix/ind/task_5_class_il/result.log"),
            ("Subspace Fusion", "summary_log", root / "subspace_fusion/logs/concrete_prefix/ind/task_5_class_il/ind/eval/class_il/result.log"),
            ("TCube", "summary_log", root / "TCube/logs/t3_prefix/ind/task_5_class_il/result.log"),
            ("Weight-Ensembling MoE", "summary_log", root / "weight-ensembling_MoE/logs/wemoe_prefix/ind/task_5_class_il_resume/result.log"),
        ]
        classical = [
            ("EWC Online", "regularization", root / "models/ewc_online/logs/ind/lambda_1e-3_gamma_0.9_fisher_0_k400/eval/results_class_il.csv"),
            ("LwF", "regularization", root / "models/lwf/logs/ind/alpha_0.5_temp_2.0_k400/eval/results_class_il.csv"),
            ("DER++ (buffer 10)", "rehearsal", root / "models/derpp/logs/ind/buffer_10_k400/eval/results_class_il.csv"),
            ("DER++ (buffer 30)", "rehearsal", root / "models/derpp/logs/ind/buffer_30_k400/eval/results_class_il.csv"),
            ("A-GEM (buffer 10)", "rehearsal", root / "models/agem/logs/ind/buffer_10_k400/train_eval/results_class_il.csv"),
            ("A-GEM (buffer 30)", "rehearsal", root / "models/agem/logs/ind/buffer_30_k400/train_eval/results_class_il.csv"),
            ("ER-ACE (buffer 10)", "rehearsal", root / "models/er_ace/logs/ind/buffer_10_k400/train_eval/results_class_il.csv"),
            ("ER-ACE (buffer 30)", "rehearsal", root / "models/er_ace/logs/ind/buffer_30_k400/train_eval/results_class_il.csv"),
        ]
    elif setting == "ind_reverse":
        mergeslide = {
            "name": "MergeSlide", "family": "model_merging_baseline",
            "type": "fold_line_log",
            "path": "logs/base_results/new_results/test_new_run/result_test_class_tcp_re.log",
        }
        guided = [
            ("AdaMerging", "result_metric_log", root / "AdaMerging/logs/adamerging/ind_reverse/result.log"),
            ("AdaRank", "result_metric_log", root / "AdaRank/logs/adarank/ind_reverse_class_il/result.log"),
            ("Hi-Vec", "result_metric_log", root / "Hi-Vec/logs/hivec/ind_reverse_class_il/result.log"),
            ("MINGLE", "summary_log", root / "MINGLE/logs/mingle_prefix/ind_reverse/task_5_class_il/result.log"),
            ("Subspace Fusion", "summary_log", root / "subspace_fusion/logs/concrete_prefix/ind_reverse/task_5_class_il/ind_reverse/eval/class_il/result.log"),
            ("TCube", "summary_log", root / "TCube/logs/t3_prefix/ind_reverse/task_5_class_il/result.log"),
            ("Weight-Ensembling MoE", "summary_log", root / "weight-ensembling_MoE/logs/wemoe_prefix/ind_reverse/task_5_class_il/result.log"),
        ]
        classical = [
            ("EWC Online", "regularization", root / "models/ewc_online/logs/ind_reverse/lambda_1e-3_gamma_0.9_fisher_0_k400/eval/results_class_il.csv"),
            ("LwF", "regularization", root / "models/lwf/logs/ind_reverse/alpha_0.5_temp_2.0_k400/eval/results_class_il.csv"),
            ("DER++ (buffer 10)", "rehearsal", root / "models/derpp/logs/ind_reverse/buffer_10_k400/eval/results_class_il.csv"),
            ("DER++ (buffer 30)", "rehearsal", root / "models/derpp/logs/ind_reverse/buffer_30_k400/eval/results_class_il.csv"),
            ("A-GEM (buffer 10)", "rehearsal", root / "models/agem/logs/ind_reverse/buffer_10_k400/train_eval/results_class_il.csv"),
            ("A-GEM (buffer 30)", "rehearsal", root / "models/agem/logs/ind_reverse/buffer_30_k400/train_eval/results_class_il.csv"),
            ("ER-ACE (buffer 10)", "rehearsal", root / "models/er_ace/logs/ind_reverse/buffer_10_k400/train_eval/results_class_il.csv"),
            ("ER-ACE (buffer 30)", "rehearsal", root / "models/er_ace/logs/ind_reverse/buffer_30_k400/train_eval/results_class_il.csv"),
        ]
    else:
        mergeslide = {
            "name": "MergeSlide", "family": "model_merging_baseline",
            "type": "task_csv_mean",
            "path": "logs/base_results/OOD_results/test_new_run/baseline_tcp_routing_results.csv",
        }
        guided = [
            ("AdaMerging", "class_il_fold_log", root / "AdaMerging/logs/adamerging/ood/result.log"),
            ("AdaRank", "result_metric_log", root / "AdaRank/logs/adarank_prefix/ood/task_5_class_il/result.log"),
            ("Hi-Vec", "result_metric_log", root / "Hi-Vec/logs/hivec/ood_class_il/result.log"),
            ("MINGLE", "summary_log", root / "MINGLE/logs/mingle_prefix/ood/task_5_class_il/result.log"),
            ("Subspace Fusion", "summary_log", root / "subspace_fusion/logs/concrete_prefix/ood/task_5_class_il/ood/eval/class_il/result.log"),
            ("TCube", "summary_log", root / "TCube/logs/t3_prefix/ood/task_5_class_il/result.log"),
            ("Weight-Ensembling MoE", "summary_log", root / "weight-ensembling_MoE/logs/wemoe_prefix/ood/task_5_class_il/result.log"),
        ]
        classical = [
            ("EWC Online", "regularization", root / "models/ewc_online/logs/ood/lambda_1e-3_gamma_0.9_fisher_0_k400/eval/results_class_il.csv"),
            ("LwF", "regularization", root / "models/lwf/logs/ood/alpha_0.5_temp_2.0_k400/eval/results_class_il.csv"),
            ("DER++ (buffer 10)", "rehearsal", root / "models/derpp/logs/ood/buffer_10_k400/eval/results_class_il.csv"),
            ("DER++ (buffer 30)", "rehearsal", root / "models/derpp/logs/ood/buffer_30_k400/eval/results_class_il.csv"),
            ("A-GEM (buffer 10)", "rehearsal", root / "models/agem/logs/ood/buffer_10_k400/train_eval/results_class_il.csv"),
            ("A-GEM (buffer 30)", "rehearsal", root / "models/agem/logs/ood/buffer_30_k400/train_eval/results_class_il.csv"),
            ("ER-ACE (buffer 10)", "rehearsal", root / "models/er_ace/logs/ood/buffer_10_k400/train_eval/results_class_il.csv"),
            ("ER-ACE (buffer 30)", "rehearsal", root / "models/er_ace/logs/ood/buffer_30_k400/train_eval/results_class_il.csv"),
        ]

    methods = [mergeslide]
    methods.extend({"name": name, "family": "tta_guided_merging", "type": source_type, "path": str(path)} for name, source_type, path in guided)
    methods.extend({"name": name, "family": family, "type": "csv", "path": str(path)} for name, family, path in classical)
    return methods


def normalize(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce").astype(float)
    finite = values[np.isfinite(values)]
    return values / 100.0 if not finite.empty and finite.abs().max() > 1.5 else values


def read_task_csv_mean(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"fold", METRIC}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}")
    return frame.assign(fold=pd.to_numeric(frame.fold, errors="coerce"), bacc=normalize(frame.bacc)).groupby(
        "fold", as_index=False
    ).bacc.mean().dropna(subset=["fold"]).assign(fold=lambda x: x.fold.astype(int))


def read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"fold", METRIC}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}")
    return pd.DataFrame({"fold": pd.to_numeric(frame.fold, errors="coerce"), "bacc": normalize(frame.bacc)}).dropna(
        subset=["fold"]
    ).assign(fold=lambda x: x.fold.astype(int)).drop_duplicates("fold", keep="last")


def read_pattern_log(path: Path, pattern: re.Pattern[str]) -> pd.DataFrame:
    rows = [{"fold": int(m.group("fold")), "bacc": float(m.group("bacc")) / 100.0} for m in pattern.finditer(path.read_text(errors="replace"))]
    if not rows:
        raise ValueError("no fold-level bACC lines matched")
    return pd.DataFrame(rows).drop_duplicates("fold", keep="last")


def read_result_log(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        fold = RESULT_FOLD_RE.search(line)
        bacc = RESULT_BACC_RE.search(line)
        if fold is None or bacc is None:
            continue
        value = float(bacc.group("value"))
        rows.append({"fold": int(fold.group("fold")), "bacc": value / 100.0 if bacc.group("percent") or value > 1.5 else value})
    if not rows:
        raise ValueError("no fold-level result metrics matched")
    return pd.DataFrame(rows).drop_duplicates("fold", keep="last")


def read_source(source: dict, repo_root: Path) -> tuple[pd.DataFrame, Path]:
    path = Path(source["path"])
    if not path.is_absolute():
        path = repo_root / path
    if not path.is_file():
        raise FileNotFoundError(path)
    source_type = source["type"]
    if source_type == "task_csv_mean":
        return read_task_csv_mean(path), path
    if source_type == "csv":
        return read_csv(path), path
    if source_type == "summary_log":
        return read_pattern_log(path, SUMMARY_RE), path
    if source_type == "fold_line_log":
        return read_pattern_log(path, FOLD_LINE_RE), path
    if source_type == "class_il_fold_log":
        return read_pattern_log(path, CLASS_IL_FOLD_RE), path
    if source_type == "result_metric_log":
        return read_result_log(path), path
    raise ValueError(f"unsupported source type: {source_type}")


def exact_sign_flip_greater(differences: np.ndarray) -> float:
    observed = differences.mean()
    total = 2 ** len(differences)
    count = sum(
        (differences * np.asarray(signs)).mean() >= observed - 1e-15
        for signs in itertools.product((-1.0, 1.0), repeat=len(differences))
    )
    return count / total


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def stars(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def bootstrap_ci(differences: np.ndarray, samples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(samples, len(differences)))
    return tuple(np.quantile(differences[indices].mean(axis=1), [0.025, 0.975]))


def compare(reference: pd.DataFrame, baseline: pd.DataFrame, samples: int, seed: int) -> tuple[dict | None, str | None]:
    paired = reference.merge(baseline, on="fold", suffixes=("_reference", "_baseline")).dropna()
    if len(paired) != EXPECTED_FOLDS:
        return None, f"requires {EXPECTED_FOLDS} paired folds, found {len(paired)}"
    ref = paired.bacc_reference.to_numpy(float)
    base = paired.bacc_baseline.to_numpy(float)
    diff = ref - base
    std = diff.std(ddof=1)
    ci_low, ci_high = bootstrap_ci(diff, samples, seed)
    try:
        p_wilcoxon = stats.wilcoxon(diff, alternative="greater", method="auto").pvalue
    except ValueError:
        p_wilcoxon = np.nan
    return {
        "metric": "bacc", "n_folds": len(paired), "folds": ",".join(map(str, paired.fold.tolist())),
        "reference_mean": ref.mean(), "reference_std": ref.std(ddof=1),
        "baseline_mean": base.mean(), "baseline_std": base.std(ddof=1),
        "mean_difference": diff.mean(), "ci95_low": ci_low, "ci95_high": ci_high,
        "cohen_dz": diff.mean() / std if std > 0 else math.copysign(math.inf, diff.mean()),
        "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()), "losses": int((diff < 0).sum()),
        "p_raw": exact_sign_flip_greater(diff), "p_wilcoxon_raw": p_wilcoxon,
        "p_paired_t_raw": stats.ttest_rel(ref, base, alternative="greater").pvalue,
    }, None


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    reference_path = repo_root / "logs" / "final_best_tta" / args.setting / "classil_tcp" / "results.csv"
    reference, _ = read_source({"type": "task_csv_mean", "path": str(reference_path)}, repo_root)
    reference.insert(0, "family", "ours")
    reference.insert(0, "method", "ADAPT-Slide")

    frames = [reference]
    source_rows = [{"method": "ADAPT-Slide", "family": "ours", "path": str(reference_path)}]
    coverage = [{"method": "ADAPT-Slide", "family": "ours", "bacc_folds": int(reference.bacc.notna().sum()), "status": "complete"}]
    source_errors: dict[str, str] = {}
    methods = baseline_sources(args.setting)
    for source in methods:
        try:
            frame, used_path = read_source(source, repo_root)
            status = "complete" if frame.bacc.notna().sum() == EXPECTED_FOLDS else f"bacc: {frame.bacc.notna().sum()}/{EXPECTED_FOLDS}"
            source_rows.append({"method": source["name"], "family": source["family"], "path": str(used_path)})
        except Exception as exc:
            frame = pd.DataFrame(columns=["fold", "bacc"])
            status = f"source error: {exc}"
            source_errors[source["name"]] = status
        frame.insert(0, "family", source["family"])
        frame.insert(0, "method", source["name"])
        frames.append(frame)
        coverage.append({"method": source["name"], "family": source["family"], "bacc_folds": int(frame.bacc.notna().sum()), "status": status})

    normalized = pd.concat(
        [frame for frame in frames if not frame.empty], ignore_index=True
    ).sort_values(["method", "fold"])
    normalized.to_csv(args.output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(source_rows).to_csv(args.output_dir / "source_files.csv", index=False)
    pd.DataFrame(coverage).to_csv(args.output_dir / "coverage_report.csv", index=False)

    results, skipped = [], []
    reference = normalized[normalized.method.eq("ADAPT-Slide")][["fold", "bacc"]]
    for index, source in enumerate(methods):
        baseline = normalized[normalized.method.eq(source["name"])][["fold", "bacc"]]
        result, reason = compare(reference, baseline, args.bootstrap_samples, args.seed + index)
        if result is None:
            skipped.append({"baseline": source["name"], "metric": METRIC, "reason": reason})
            continue
        result.update({"baseline": source["name"], "family": source["family"]})
        results.append(result)
    result_frame = pd.DataFrame(results)
    if not result_frame.empty:
        result_frame["p_holm"] = holm_adjust(result_frame.p_raw.to_numpy())
        result_frame["stars"] = result_frame.p_holm.map(stars)
    result_frame.to_csv(args.output_dir / "pvalues_all.csv", index=False)
    columns = [
        "baseline", "family", "n_folds", "reference_mean", "baseline_mean", "mean_difference",
        "ci95_low", "ci95_high", "cohen_dz", "wins", "ties", "losses", "p_raw", "p_holm", "stars",
    ]
    result_frame.reindex(columns=columns).to_csv(args.output_dir / "bacc_significance_table.csv", index=False)
    pd.DataFrame(
        skipped, columns=["baseline", "metric", "reason"]
    ).to_csv(args.output_dir / "skipped_comparisons.csv", index=False)

    lines = [
        f"# ADAPT-Slide {args.setting} Class-IL bACC significance report", "",
        "Reference: **ADAPT-Slide** from `logs/final_best_tta`.", "",
        "Primary test: one-sided exact paired sign-flip test (ADAPT-Slide > baseline) over 10 matched folds.",
        "Holm correction is applied across all complete baseline comparisons in this setting.", "",
        "| Baseline | ADAPT-Slide | Baseline | Delta | 95% CI | p raw | p Holm | Sig. |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in result_frame.sort_values("baseline").to_dict("records"):
        lines.append(
            f"| {row['baseline']} | {100 * row['reference_mean']:.3f} | {100 * row['baseline_mean']:.3f} | "
            f"{100 * row['mean_difference']:+.3f} | [{100 * row['ci95_low']:+.3f}, {100 * row['ci95_high']:+.3f}] | "
            f"{row['p_raw']:.6g} | {row['p_holm']:.6g} | {row['stars']} |"
        )
    lines.extend([
        "", "## Notes", "",
        "- `p raw` is the unadjusted exact sign-flip p-value; `p Holm` is used for significance stars.",
        "- Positive delta means higher ADAPT-Slide bACC.",
        "- Missing sources are listed in `coverage_report.csv` and are excluded rather than imputed.",
        "- The reference bACC is the arithmetic mean over the six task rows within each fold.",
    ])
    (args.output_dir / "statistical_report.md").write_text("\n".join(lines) + "\n")
    logging.info("Wrote %s", args.output_dir)
    logging.info("Complete comparisons: %d; skipped: %d", len(result_frame), len(skipped))


if __name__ == "__main__":
    main()
