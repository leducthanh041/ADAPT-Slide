#!/usr/bin/env python3
"""Paired IND/IND-reverse meanACC and Macro-F1 tests for ADAPT-Slide."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from compute_adapt_slide_bacc_pvalues import (
    EXPECTED_FOLDS,
    bootstrap_ci,
    exact_sign_flip_greater,
    holm_adjust,
    stars,
)


CAST_STATS_ROOT = Path("/docker/data/thanhld/MergeSlide_TTA/logs/statistical_significance")
WSI_ROOT = Path("/mmlab_students/storageStudents/nguyenvd/Thanhld/WSI")
MACC_RE = re.compile(r"\[Fold\s+(?P<fold>\d+)\]\s+mACC=(?P<mean_acc>[\d.]+)%")
METRICS = ("mean_acc", "macro_f1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired meanACC and Macro-F1 tests for ADAPT-Slide IND settings."
    )
    parser.add_argument("--setting", choices=("ind", "ind_reverse"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_csv_metric(path: Path, metric: str, column: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "fold" not in frame or column not in frame:
        raise ValueError(f"missing fold or {column}")
    return pd.DataFrame({"fold": pd.to_numeric(frame.fold, errors="coerce"), metric: pd.to_numeric(frame[column], errors="coerce")}).dropna(
        subset=["fold"]
    ).assign(fold=lambda x: x.fold.astype(int)).drop_duplicates("fold", keep="last")


def read_macc_log(path: Path) -> pd.DataFrame:
    rows = [
        {"fold": int(match.group("fold")), "mean_acc": float(match.group("mean_acc")) / 100.0}
        for match in MACC_RE.finditer(path.read_text(errors="replace"))
    ]
    if not rows:
        raise ValueError("no fold-level mACC lines matched")
    return pd.DataFrame(rows).drop_duplicates("fold", keep="last")


def method_frame(name: str, family: str, fold_metric: pd.DataFrame) -> pd.DataFrame:
    frame = fold_metric.copy()
    frame.insert(0, "family", family)
    frame.insert(0, "method", name)
    return frame


def reference_frame(repo_root: Path, setting: str) -> tuple[pd.DataFrame, list[dict], list[str]]:
    rows: list[pd.DataFrame] = []
    sources: list[dict] = []
    errors: list[str] = []
    continual = repo_root / "logs/prefix_tta_metrics" / setting / "tcp/outputs/fold_summary.csv"
    try:
        rows.append(read_csv_metric(continual, "mean_acc", "macc_acc"))
        sources.append({"method": "ADAPT-Slide", "metric": "mean_acc", "path": str(continual)})
    except Exception as exc:
        errors.append(f"mean_acc: {exc}")
    final = repo_root / "logs/final_best_tta" / setting / "classil_tcp/results.csv"
    try:
        rows.append(read_csv_metric(final, "macro_f1", "fold_macro_f1").groupby("fold", as_index=False).macro_f1.mean())
        sources.append({"method": "ADAPT-Slide", "metric": "macro_f1", "path": str(final)})
    except Exception as exc:
        errors.append(f"macro_f1: {exc}")
    merged = pd.DataFrame({"fold": range(EXPECTED_FOLDS)})
    for row in rows:
        merged = merged.merge(row, on="fold", how="left")
    return method_frame("ADAPT-Slide", "ours", merged), sources, errors


def reverse_mean_acc_sources(repo_root: Path) -> list[tuple[str, str, str, Path, str]]:
    root = WSI_ROOT
    return [
        ("MergeSlide", "model_merging_baseline", "log", repo_root / "logs/base_results/new_results/test_om_pt_run/result_om_tcp_re.log", ""),
        ("AdaMerging", "tta_guided_merging", "csv", root / "AdaMerging/logs/adamerging_prefix/ind_reverse/metrics/adamerging_ind_reverse_class_il_continual_fold_metrics.csv", "mean_acc"),
        ("AdaRank", "tta_guided_merging", "csv", root / "AdaRank/logs/adarank_prefix/ind_reverse/metrics/adarank_ind_reverse_class_il_continual_fold_metrics.csv", "mean_acc"),
        ("Hi-Vec", "tta_guided_merging", "csv", root / "Hi-Vec/logs/hivec_prefix/ind_reverse/metrics/hivec_ind_reverse_class_il_continual_fold_metrics.csv", "mean_acc"),
        ("MINGLE", "tta_guided_merging", "csv", root / "MINGLE/logs/mingle_prefix/ind_reverse/metrics/mingle_ind_reverse_class_il_continual_fold_metrics.csv", "mean_acc"),
        ("Subspace Fusion", "tta_guided_merging", "csv", root / "subspace_fusion/logs/concrete_prefix/ind_reverse/metrics/concrete_ind_reverse_class_il_continual_fold_metrics.csv", "mean_acc"),
        ("TCube", "tta_guided_merging", "csv", root / "TCube/logs/t3_prefix/ind_reverse/metrics/tcube_ind_reverse_class_il_continual_fold_metrics.csv", "mean_acc"),
        ("Weight-Ensembling MoE", "tta_guided_merging", "csv", root / "weight-ensembling_MoE/logs/wemoe_prefix/ind_reverse/metrics/wemoe_ind_reverse_class_il_continual_fold_metrics.csv", "mean_acc"),
        ("EWC Online", "regularization", "csv", root / "models/ewc_online/logs/ind_reverse/lambda_1e-3_gamma_0.9_fisher_0_k400/eval/results_class_il.csv", "mean_acc"),
        ("LwF", "regularization", "csv", root / "models/lwf/logs/ind_reverse/alpha_0.5_temp_2.0_k400/eval/results_class_il.csv", "mean_acc"),
        ("DER++ (buffer 10)", "rehearsal", "csv", root / "models/derpp/logs/ind_reverse/buffer_10_k400/eval/results_class_il.csv", "mean_acc"),
        ("DER++ (buffer 30)", "rehearsal", "csv", root / "models/derpp/logs/ind_reverse/buffer_30_k400/eval/results_class_il.csv", "mean_acc"),
        ("A-GEM (buffer 10)", "rehearsal", "csv", root / "models/agem/logs/ind_reverse/buffer_10_k400/train_eval/results_class_il.csv", "mean_acc"),
        ("A-GEM (buffer 30)", "rehearsal", "csv", root / "models/agem/logs/ind_reverse/buffer_30_k400/train_eval/results_class_il.csv", "mean_acc"),
        ("ER-ACE (buffer 10)", "rehearsal", "csv", root / "models/er_ace/logs/ind_reverse/buffer_10_k400/train_eval/results_class_il.csv", "mean_acc"),
        ("ER-ACE (buffer 30)", "rehearsal", "csv", root / "models/er_ace/logs/ind_reverse/buffer_30_k400/train_eval/results_class_il.csv", "mean_acc"),
    ]


def baseline_frames(repo_root: Path, setting: str) -> tuple[list[pd.DataFrame], list[dict], dict[str, list[str]]]:
    cast_file = CAST_STATS_ROOT / ("ind" if setting == "ind" else "ind_reverse") / (
        "ind_fold_metrics.csv" if setting == "ind" else "ind_reverse_fold_metrics.csv"
    )
    cast = pd.read_csv(cast_file)
    cast = cast[~cast.method.eq("CAST-Slide TCP")]
    methods = cast[["method", "family"]].drop_duplicates().to_dict("records")
    frames: list[pd.DataFrame] = []
    sources = [{"method": "baseline set", "metric": "macro_f1", "path": str(cast_file)}]
    errors: dict[str, list[str]] = {entry["method"]: [] for entry in methods}

    for entry in methods:
        subset = cast.loc[cast.method.eq(entry["method"]), ["fold", "macro_f1"]]
        frames.append(method_frame(entry["method"], entry["family"], subset))

    if setting == "ind":
        for entry in methods:
            subset = cast.loc[cast.method.eq(entry["method"]), ["fold", "mean_acc"]]
            frames.append(method_frame(entry["method"], entry["family"], subset))
        sources.append({"method": "baseline set", "metric": "mean_acc", "path": str(cast_file)})
        return frames, sources, errors

    for name, family, source_type, path, column in reverse_mean_acc_sources(repo_root):
        try:
            frame = read_macc_log(path) if source_type == "log" else read_csv_metric(path, "mean_acc", column)
            frames.append(method_frame(name, family, frame))
            sources.append({"method": name, "metric": "mean_acc", "path": str(path)})
        except Exception as exc:
            errors.setdefault(name, []).append(f"mean_acc: {exc}")
    return frames, sources, errors


def compare(reference: pd.DataFrame, baseline: pd.DataFrame, metric: str, samples: int, seed: int) -> tuple[dict | None, str | None]:
    paired = reference[["fold", metric]].merge(
        baseline[["fold", metric]], on="fold", suffixes=("_reference", "_baseline")
    ).dropna()
    if len(paired) != EXPECTED_FOLDS:
        return None, f"requires {EXPECTED_FOLDS} paired folds, found {len(paired)}"
    ref = paired[f"{metric}_reference"].to_numpy(float)
    base = paired[f"{metric}_baseline"].to_numpy(float)
    diff = ref - base
    std = diff.std(ddof=1)
    ci_low, ci_high = bootstrap_ci(diff, samples, seed)
    try:
        p_wilcoxon = stats.wilcoxon(diff, alternative="greater", method="auto").pvalue
    except ValueError:
        p_wilcoxon = np.nan
    return {
        "metric": metric, "n_folds": len(paired), "reference_mean": ref.mean(), "baseline_mean": base.mean(),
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
    reference, sources, ref_errors = reference_frame(repo_root, args.setting)
    baseline_rows, baseline_sources, baseline_errors = baseline_frames(repo_root, args.setting)
    sources.extend(baseline_sources)
    all_frames = [reference, *baseline_rows]
    normalized = pd.concat(all_frames, ignore_index=True).groupby(
        ["method", "family", "fold"], as_index=False
    )[["mean_acc", "macro_f1"]].first()
    normalized.to_csv(args.output_dir / "additional_fold_metrics.csv", index=False)
    pd.DataFrame(sources).to_csv(args.output_dir / "additional_source_files.csv", index=False)

    coverage_rows = []
    for method, group in normalized.groupby("method", sort=True):
        family = group.family.iloc[0]
        errors = list(ref_errors if method == "ADAPT-Slide" else baseline_errors.get(method, []))
        mean_count = int(group.mean_acc.notna().sum())
        macro_count = int(group.macro_f1.notna().sum())
        if mean_count != EXPECTED_FOLDS:
            errors.append(f"mean_acc: {mean_count}/{EXPECTED_FOLDS}")
        if macro_count != EXPECTED_FOLDS:
            errors.append(f"macro_f1: {macro_count}/{EXPECTED_FOLDS}")
        coverage_rows.append({
            "method": method, "family": family,
            "mean_acc_folds": mean_count,
            "macro_f1_folds": macro_count,
            "status": "; ".join(errors) or "complete",
        })
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(args.output_dir / "additional_coverage_report.csv", index=False)

    reference_metrics = normalized.loc[normalized.method.eq("ADAPT-Slide")]
    results, skipped = [], []
    for metric_index, metric in enumerate(METRICS):
        metric_results = []
        for method, baseline in normalized.loc[~normalized.method.eq("ADAPT-Slide")].groupby("method", sort=True):
            result, reason = compare(reference_metrics, baseline, metric, args.bootstrap_samples, args.seed + metric_index)
            if result is None:
                skipped.append({"baseline": method, "metric": metric, "reason": reason})
                continue
            result.update({"baseline": method, "family": baseline.family.iloc[0]})
            metric_results.append(result)
        if metric_results:
            frame = pd.DataFrame(metric_results)
            frame["p_holm"] = holm_adjust(frame.p_raw.to_numpy())
            frame["stars"] = frame.p_holm.map(stars)
            results.append(frame)
    result_frame = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    result_frame.to_csv(args.output_dir / "additional_pvalues_all.csv", index=False)
    result_frame.to_csv(args.output_dir / "additional_significance_table.csv", index=False)
    pd.DataFrame(skipped, columns=["baseline", "metric", "reason"]).to_csv(
        args.output_dir / "additional_skipped_comparisons.csv", index=False
    )

    lines = [
        f"# ADAPT-Slide {args.setting}: meanACC and Macro-F1 significance", "",
        "Reference: ADAPT-Slide TCP. Primary test: one-sided exact paired sign-flip over 10 matched folds.",
        "Holm correction is applied separately for meanACC and Macro-F1.", "",
        "| Metric | Baseline | ADAPT-Slide | Baseline | Delta | p raw | p Holm | Sig. |",
        "|---|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in result_frame.sort_values(["metric", "baseline"]).to_dict("records"):
        lines.append(
            f"| {row['metric']} | {row['baseline']} | {100*row['reference_mean']:.3f} | "
            f"{100*row['baseline_mean']:.3f} | {100*row['mean_difference']:+.3f} | "
            f"{row['p_raw']:.6g} | {row['p_holm']:.6g} | {row['stars']} |"
        )
    lines.extend([
        "", "## Availability", "",
        "- meanACC is read from the final-config continual TCP output.",
        "- Macro-F1 requires `fold_macro_f1` in final-best result CSV. Existing final CSVs predate this export and are therefore intentionally skipped.",
        "- MergeSlide has no published per-fold Macro-F1 source in the CAST-Slide statistics inputs, so its Macro-F1 comparison remains unavailable after ADAPT-Slide is rerun.",
    ])
    (args.output_dir / "additional_statistical_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
