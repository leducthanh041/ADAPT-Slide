#!/usr/bin/env python3
"""Paired OOD Class-IL bACC tests against naive TTA frameworks.

The comparison follows the repository's existing significance protocol:
per-task bACC is averaged within each fold, then ADAPT-Slide and each baseline
are compared over the same ten folds with a one-sided exact sign-flip test.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from compute_adapt_slide_bacc_pvalues import (
    EXPECTED_FOLDS,
    compare,
    holm_adjust,
)


FRAMEWORKS = {
    "TENT": "tent",
    "SHOT": "shot",
    "EATA": "eata",
    "CoTTA": "cotta",
}


def paper_stars(p_value: float) -> str:
    """Paper-specific significance notation requested for p-values."""
    if p_value < 0.001:
        return "****"
    if p_value < 0.01:
        return "***"
    if p_value < 0.02:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired OOD bACC tests: ADAPT-Slide vs TTA frameworks."
    )
    parser.add_argument("--adapt-mode", choices=("naive", "tcp"), default="naive")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_fold_bacc(path: Path, method: str, family: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    missing = {"fold", "task_id", "bacc"}.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame["fold"] = pd.to_numeric(frame["fold"], errors="raise").astype(int)
    frame["bacc"] = pd.to_numeric(frame["bacc"], errors="raise").astype(float)
    task_counts = frame.groupby("fold").task_id.nunique()
    invalid = task_counts[task_counts != 6]
    if not invalid.empty:
        raise ValueError(f"Expected six tasks per fold in {path}: {invalid.to_dict()}")
    folded = frame.groupby("fold", as_index=False).bacc.mean()
    folded.insert(0, "family", family)
    folded.insert(0, "method", method)
    return folded


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    output_dir = args.output_dir or (
        repo_root
        / "logs"
        / "statistical_significance"
        / "adapt_slide"
        / "ood"
        / f"tta_frameworks_{args.adapt_mode}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    adapt_path = (
        repo_root
        / "logs/final_best_tta/ood"
        / f"classil_{args.adapt_mode}"
        / "results.csv"
    )
    adapt_family = f"ours_{args.adapt_mode}"
    frames = [read_fold_bacc(adapt_path, "ADAPT-Slide", adapt_family)]
    sources = [
        {
            "method": "ADAPT-Slide",
            "family": adapt_family,
            "protocol": f"{args.adapt_mode} Class-IL",
            "path": str(adapt_path),
        }
    ]

    for display_name, directory in FRAMEWORKS.items():
        path = (
            repo_root
            / "logs/ablation_tta_frameworks/ood_forward"
            / directory
            / "results.csv"
        )
        frames.append(read_fold_bacc(path, display_name, "naive_tta_framework"))
        sources.append(
            {
                "method": display_name,
                "family": "naive_tta_framework",
                "protocol": "naive Class-IL",
                "path": str(path),
            }
        )

    metrics = pd.concat(frames, ignore_index=True).sort_values(["method", "fold"])
    metrics.to_csv(output_dir / "framework_bacc_fold_metrics.csv", index=False)
    pd.DataFrame(sources).to_csv(
        output_dir / "framework_bacc_source_files.csv", index=False
    )

    coverage = (
        metrics.groupby(["method", "family"], as_index=False)
        .agg(bacc_folds=("bacc", "count"))
        .sort_values("method")
    )
    coverage["status"] = coverage.bacc_folds.map(
        lambda count: "complete"
        if count == EXPECTED_FOLDS
        else f"bacc: {count}/{EXPECTED_FOLDS}"
    )
    coverage.to_csv(output_dir / "framework_bacc_coverage_report.csv", index=False)
    if (coverage.bacc_folds != EXPECTED_FOLDS).any():
        raise RuntimeError("Incomplete fold coverage; see coverage report")

    reference = metrics.loc[metrics.method.eq("ADAPT-Slide"), ["fold", "bacc"]]
    results = []
    for index, baseline_name in enumerate(FRAMEWORKS):
        baseline = metrics.loc[metrics.method.eq(baseline_name), ["fold", "bacc"]]
        result, reason = compare(
            reference, baseline, args.bootstrap_samples, args.seed + index
        )
        if result is None:
            raise RuntimeError(f"{baseline_name}: {reason}")
        result.update(
            {"baseline": baseline_name, "family": "naive_tta_framework"}
        )
        results.append(result)

    result_frame = pd.DataFrame(results)
    result_frame["p_holm"] = holm_adjust(result_frame.p_raw.to_numpy())
    result_frame["stars_raw"] = result_frame.p_raw.map(paper_stars)
    result_frame["stars_holm"] = result_frame.p_holm.map(paper_stars)
    result_frame.to_csv(
        output_dir / "framework_bacc_pvalues_all.csv", index=False
    )
    table_columns = [
        "baseline",
        "n_folds",
        "reference_mean",
        "reference_std",
        "baseline_mean",
        "baseline_std",
        "mean_difference",
        "ci95_low",
        "ci95_high",
        "cohen_dz",
        "wins",
        "ties",
        "losses",
        "p_raw",
        "stars_raw",
        "p_holm",
        "stars_holm",
    ]
    result_frame[table_columns].to_csv(
        output_dir / "framework_bacc_significance_table.csv", index=False
    )

    lines = [
        "# ADAPT-Slide vs TTA frameworks: OOD Class-IL bACC",
        "",
        f"Reference: ADAPT-Slide {args.adapt_mode}. Baselines: naive Class-IL TTA frameworks.",
        "Primary p_raw: one-sided exact paired sign-flip test over 10 matched folds.",
        "Holm correction is applied jointly across the four framework comparisons.",
        "",
        "| Baseline | ADAPT-Slide | Baseline | Delta | Wins | p raw | Raw sig. | p Holm | Holm sig. |",
        "|---|---:|---:|---:|---:|---:|:---:|---:|:---:|",
    ]
    for row in result_frame.sort_values("baseline").to_dict("records"):
        lines.append(
            f"| {row['baseline']} | {100 * row['reference_mean']:.3f} | "
            f"{100 * row['baseline_mean']:.3f} | "
            f"{100 * row['mean_difference']:+.3f} | "
            f"{row['wins']}/{row['n_folds']} | {row['p_raw']:.8f} | "
            f"{row['stars_raw']} | {row['p_holm']:.8f} | "
            f"{row['stars_holm']} |"
        )
    lines.extend(
        [
            "",
            "Significance: * p<0.05, ** p<0.02, *** p<0.01, **** p<0.001.",
            "bACC is the mean of the six task-level bACC values within each fold.",
        ]
    )
    (output_dir / "framework_bacc_statistical_report.md").write_text(
        "\n".join(lines) + "\n"
    )
    print(result_frame[table_columns].to_string(index=False))
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
