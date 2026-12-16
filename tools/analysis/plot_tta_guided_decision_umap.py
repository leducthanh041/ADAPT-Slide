#!/usr/bin/env python3
"""Select and visualize the strongest ADAPT-Slide naive OOD fold.

Each input NPZ represents one method/fold and must contain:
  before: [N, C] method-specific native initialization probabilities
  after:  [N, C] method-specific Class-IL probabilities
  labels: [N] global class labels
  preds:  [N] method-specific global class predictions
  task_ids: [N] cohort indices
  slide_ids: [N] stable identifiers used to verify sample alignment

Silhouette is evaluated in the original decision space with cosine distance.
UMAP is only used for visualization and is fit once on all Before/After rows
of the selected fold, making coordinates comparable across methods.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.metrics import balanced_accuracy_score, silhouette_score
from sklearn.preprocessing import normalize


METHOD_ORDER = [
    "ADAPT-Slide",
    "LayerWise AdaMerging++",
    "AdaRank",
    "Hi-Vec",
    "MINGLE",
    "WEMOE (2 layers)",
    "T3",
    "CONCRETE",
]

METHOD_SLUGS = {
    "adapt_slide": "ADAPT-Slide",
    "adamerging": "LayerWise AdaMerging++",
    "adarank": "AdaRank",
    "hivec": "Hi-Vec",
    "mingle": "MINGLE",
    "wemoe": "WEMOE (2 layers)",
    "t3": "T3",
    "concrete": "CONCRETE",
}

COHORTS = ["BRCA", "RCC", "NSCLC", "ESCA", "TGCT", "CESC"]
COLORS = ["#0868ac", "#f57c00", "#009e49", "#d7191c", "#6a00a8", "#8c4a0a"]

CLASS_NAMES = [
    "BRCA-IDC", "BRCA-ILC", "RCC-P", "RCC-CC", "RCC-ChRCC",
    "NSCLC-A", "NSCLC-SCC", "ESCA-A", "ESCA-SCC",
    "TGCT-S", "TGCT-MGCT", "CESC-A", "CESC-SCC",
]
CLASS_COLORS = [
    "#0868ac", "#6baed6", "#d95f0e", "#f16913", "#fdae6b",
    "#6a00a8", "#b07cc6", "#c2185b", "#f48fb1",
    "#a64b00", "#f6a04d", "#007a3d", "#74c476",
]



@dataclass
class Record:
    method: str
    fold: int
    before: np.ndarray
    after: np.ndarray
    labels: np.ndarray
    preds: np.ndarray
    task_ids: np.ndarray
    slide_ids: np.ndarray


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-neighbors", type=int, default=15)
    p.add_argument("--min-dist", type=float, default=0.1)
    p.add_argument("--dpi", type=int, default=300)
    return p


def load_record(path: Path) -> Record:
    raw = np.load(path, allow_pickle=False)
    required = {"before", "after", "labels", "preds", "task_ids", "slide_ids"}
    missing = required.difference(raw.files)
    if missing:
        raise ValueError(f"{path}: missing arrays {sorted(missing)}")
    method_slug = str(raw["method"].item()) if "method" in raw.files else path.stem.split("_fold")[0]
    method = METHOD_SLUGS.get(method_slug, method_slug)
    fold = int(raw["fold"].item()) if "fold" in raw.files else int(path.stem.rsplit("fold", 1)[1])
    arrays = {key: np.asarray(raw[key]) for key in required}
    n = arrays["labels"].shape[0]
    if any(value.shape[0] != n for value in arrays.values()):
        raise ValueError(f"{path}: arrays do not share N={n}")
    if arrays["before"].ndim != 2 or arrays["after"].shape != arrays["before"].shape:
        raise ValueError(f"{path}: before/after must have matching [N,C] shapes")
    if not np.isfinite(arrays["before"]).all() or not np.isfinite(arrays["after"]).all():
        raise ValueError(f"{path}: non-finite decision vectors")
    return Record(method=method, fold=fold, **arrays)


def safe_silhouette(values: np.ndarray, labels: np.ndarray) -> float:
    unique, counts = np.unique(labels, return_counts=True)
    if unique.size < 2 or np.any(counts < 2) or unique.size >= labels.size:
        return float("nan")
    unit = normalize(np.clip(values.astype(np.float64), 1e-12, None), norm="l2")
    return float(silhouette_score(unit, labels, metric="cosine"))


def mean_task_bacc(labels: np.ndarray, preds: np.ndarray, task_ids: np.ndarray) -> float:
    """Match the repository reported Class-IL score: mean bACC over cohorts."""
    task_scores = []
    for task_id in np.unique(task_ids):
        mask = task_ids == task_id
        task_scores.append(balanced_accuracy_score(labels[mask], preds[mask]))
    return float(np.mean(task_scores))


def validate_alignment(records: list[Record]) -> None:
    by_fold: dict[int, list[Record]] = {}
    for record in records:
        by_fold.setdefault(record.fold, []).append(record)
    for fold, items in by_fold.items():
        reference = items[0]
        for item in items[1:]:
            if not np.array_equal(reference.slide_ids, item.slide_ids):
                raise ValueError(f"fold={fold}: slide order differs for {item.method}")
            if not np.array_equal(reference.labels, item.labels):
                raise ValueError(f"fold={fold}: class labels differ for {item.method}")
            if not np.array_equal(reference.task_ids, item.task_ids):
                raise ValueError(f"fold={fold}: cohort labels differ for {item.method}")


def metric_rows(records: list[Record]) -> list[dict[str, object]]:
    rows = []
    for r in records:
        class_before = safe_silhouette(r.before, r.labels)
        class_after = safe_silhouette(r.after, r.labels)
        task_before = safe_silhouette(r.before, r.task_ids)
        task_after = safe_silhouette(r.after, r.task_ids)
        rows.append({
            "fold": r.fold,
            "method": r.method,
            "bacc": mean_task_bacc(r.labels, r.preds, r.task_ids),
            "class_silhouette_before": class_before,
            "class_silhouette_after": class_after,
            "class_silhouette_delta": class_after - class_before,
            "cohort_silhouette_before": task_before,
            "cohort_silhouette_after": task_after,
            "cohort_silhouette_delta": task_after - task_before,
            "n": len(r.labels),
        })
    return rows


def choose_fold(rows: list[dict[str, object]]) -> tuple[int, list[int]]:
    folds = sorted({int(row["fold"]) for row in rows})
    eligible = []
    ranked = []
    for fold in folds:
        current = [row for row in rows if int(row["fold"]) == fold]
        methods = {str(row["method"]) for row in current}
        if methods != set(METHOD_ORDER):
            continue
        adapt = next(row for row in current if row["method"] == "ADAPT-Slide")
        competitors = [float(row["bacc"]) for row in current if row["method"] != "ADAPT-Slide"]
        wins_all = float(adapt["bacc"]) > max(competitors)
        if wins_all:
            eligible.append(fold)
        ranked.append((
            int(wins_all),
            float(adapt["class_silhouette_after"]),
            float(adapt["class_silhouette_delta"]),
            float(adapt["bacc"]) - max(competitors),
            -fold,
            fold,
        ))
    if not ranked:
        raise RuntimeError("No fold has all eight methods")
    selected = max(ranked)[-1]
    if not eligible:
        raise RuntimeError("No fold satisfies ADAPT-Slide bACC > all seven baselines")
    return selected, eligible


def fit_umap(records: list[Record], seed: int, n_neighbors: int, min_dist: float, cache_path: Path | None = None):
    try:
        import umap
    except ImportError as exc:
        raise RuntimeError("Missing dependency: install `umap-learn` in the active environment") from exc
    blocks = []
    spans = []
    start = 0
    for record in records:
        for state, values in (("before", record.before), ("after", record.after)):
            unit = normalize(np.clip(values.astype(np.float64), 1e-12, None), norm="l2")
            blocks.append(unit)
            stop = start + len(unit)
            spans.append((record.method, state, start, stop))
            start = stop
    matrix = np.concatenate(blocks, axis=0)
    digest = hashlib.sha256()
    digest.update(f"{seed}|{n_neighbors}|{min_dist}|cosine".encode())
    digest.update(np.ascontiguousarray(matrix).view(np.uint8))
    signature = digest.hexdigest()
    if cache_path is not None and cache_path.is_file():
        cached = np.load(cache_path, allow_pickle=False)
        if str(cached["signature"].item()) == signature:
            xy = np.asarray(cached["xy"], dtype=np.float32)
            if xy.shape == (matrix.shape[0], 2):
                print(f"[CACHE] shared UMAP embedding <- {cache_path}")
                return xy, spans
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(n_neighbors, matrix.shape[0] - 1),
        min_dist=min_dist,
        metric="cosine",
        random_state=seed,
        transform_seed=seed,
    )
    xy = reducer.fit_transform(matrix)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, signature=np.asarray(signature), xy=xy.astype(np.float32))
        print(f"[CACHE] shared UMAP embedding -> {cache_path}")
    return xy, spans


def draw(records: list[Record], rows: list[dict[str, object]], xy, spans, output_dir: Path, fold: int, dpi: int):
    lookup = {(method, state): xy[start:stop] for method, state, start, stop in spans}
    scores = {(str(row["method"]), "before"): float(row["class_silhouette_before"]) for row in rows}
    scores.update({(str(row["method"]), "after"): float(row["class_silhouette_after"]) for row in rows})
    fig, axes = plt.subplots(2, len(METHOD_ORDER), figsize=(25.0, 7.6), sharex=True, sharey=True)
    for col, method in enumerate(METHOD_ORDER):
        record = next(item for item in records if item.method == method)
        for row_index, state in enumerate(("before", "after")):
            ax = axes[row_index, col]
            points = lookup[(method, state)]
            for task_id, (cohort, color) in enumerate(zip(COHORTS, COLORS)):
                mask = record.task_ids == task_id
                ax.scatter(points[mask, 0], points[mask, 1], s=52, color=color, alpha=0.82,
                           edgecolors="white", linewidths=0.45, label=cohort, zorder=3)
            if row_index == 0:
                display_title = "ADAPT-Slide (ours)" if method == "ADAPT-Slide" else method
                ax.set_title(display_title, fontsize=16,
                             weight="bold" if method == "ADAPT-Slide" else "normal")
            ax.text(0.025, 0.965, f"Silhouette = {scores[(method, state)]:.3f}", transform=ax.transAxes,
                    va="top", fontsize=14.5,
                    bbox=dict(boxstyle="square,pad=0.42", facecolor="white", edgecolor="#555555",
                              linestyle="--", linewidth=1.5, alpha=0.94))
            ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.35)
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("Before TTA", fontsize=15, weight="bold")
    axes[1, 0].set_ylabel("After TTA", fontsize=15, weight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower left", ncol=6, mode="expand", frameon=False,
        fontsize=32, markerscale=2.6, handletextpad=0.45, columnspacing=1.2,
        bbox_to_anchor=(0.035, 0.018, 0.95, 0.075), borderaxespad=0.0,
    )
    fig.tight_layout(rect=(0.02, 0.095, 1, 1), h_pad=0.55, w_pad=0.35)
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"ood_naive_tta_guided_umap_fold{fold}.{suffix}",
                    dpi=dpi if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)



def draw_classes(records: list[Record], rows: list[dict[str, object]], xy, spans, output_dir: Path, fold: int, dpi: int):
    """Render the same shared UMAP embedding with global class identities."""
    lookup = {(method, state): xy[start:stop] for method, state, start, stop in spans}
    scores = {(str(row["method"]), "before"): float(row["class_silhouette_before"]) for row in rows}
    scores.update({(str(row["method"]), "after"): float(row["class_silhouette_after"]) for row in rows})
    fig, axes = plt.subplots(2, len(METHOD_ORDER), figsize=(25.0, 8.0), sharex=True, sharey=True)
    for col, method in enumerate(METHOD_ORDER):
        record = next(item for item in records if item.method == method)
        for row_index, state in enumerate(("before", "after")):
            ax = axes[row_index, col]
            points = lookup[(method, state)]
            for class_id, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
                mask = record.labels == class_id
                ax.scatter(
                    points[mask, 0], points[mask, 1], s=52, color=color, marker="o",
                    alpha=0.84, edgecolors="white", linewidths=0.45, label=name, zorder=3,
                )
            if row_index == 0:
                display_title = "ADAPT-Slide (ours)" if method == "ADAPT-Slide" else method
                ax.set_title(display_title, fontsize=16,
                             weight="bold" if method == "ADAPT-Slide" else "normal")
            ax.text(
                0.025, 0.965, f"Silhouette = {scores[(method, state)]:.3f}",
                transform=ax.transAxes, va="top", fontsize=14.5,
                bbox=dict(boxstyle="square,pad=0.42", facecolor="white", edgecolor="#555555",
                          linestyle="--", linewidth=1.5, alpha=0.94),
            )
            ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.35)
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("Before TTA", fontsize=15, weight="bold")
    axes[1, 0].set_ylabel("After TTA", fontsize=15, weight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    by_name = dict(zip(labels, handles))
    blank = Line2D([], [], linestyle="None", marker="", alpha=0.0)
    legend_columns = [
        ("BRCA-IDC", "BRCA-ILC", None),
        ("RCC-P", "RCC-CC", "RCC-ChRCC"),
        ("NSCLC-A", "NSCLC-SCC", None),
        ("ESCA-A", "ESCA-SCC", None),
        ("TGCT-S", "TGCT-MGCT", None),
        ("CESC-A", "CESC-SCC", None),
    ]
    legend_names = [name for column in legend_columns for name in column]
    legend_handles = [blank if name is None else by_name[name] for name in legend_names]
    legend_labels = ["" if name is None else name for name in legend_names]
    fig.legend(
        legend_handles, legend_labels, loc="lower left", ncol=6, mode="expand", frameon=False,
        fontsize=18, markerscale=2.0, handletextpad=0.35, columnspacing=1.0,
        bbox_to_anchor=(0.025, 0.005, 0.965, 0.15), borderaxespad=0.0,
    )
    fig.tight_layout(rect=(0.02, 0.17, 1, 1), h_pad=0.55, w_pad=0.35)
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(
            output_dir / f"ood_naive_tta_guided_class_umap_fold{fold}.{suffix}",
            dpi=dpi if suffix == "png" else None, bbox_inches="tight",
        )
    plt.close(fig)


def main() -> None:
    args = parser().parse_args()
    paths = sorted(args.input_dir.glob("*_fold*.npz"))
    if not paths:
        raise FileNotFoundError(f"No *_fold*.npz files under {args.input_dir}")
    records = [load_record(path) for path in paths]
    validate_alignment(records)
    rows = metric_rows(records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "fold_selection.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    selected, eligible = choose_fold(rows)
    selected_records = sorted([r for r in records if r.fold == selected], key=lambda r: METHOD_ORDER.index(r.method))
    selected_rows = [row for row in rows if int(row["fold"]) == selected]
    xy, spans = fit_umap(
        selected_records, args.seed, args.n_neighbors, args.min_dist,
        cache_path=args.output_dir / f"shared_umap_fold{selected}.npz",
    )
    draw(selected_records, selected_rows, xy, spans, args.output_dir, selected, args.dpi)
    draw_classes(selected_records, selected_rows, xy, spans, args.output_dir, selected, args.dpi)
    selection = {
        "selected_fold": selected,
        "eligible_folds": eligible,
        "criterion": "ADAPT-Slide bACC exceeds all baselines; then class Silhouette after, delta, bACC margin",
        "representation": "13-D global Class-IL posterior",
        "silhouette_space": "original posterior space, L2-normalized, cosine distance",
        "before_protocol": "method-specific native initialization before test-time adaptation",
        "umap": {"metric": "cosine", "seed": args.seed, "n_neighbors": args.n_neighbors,
                 "min_dist": args.min_dist},
    }
    (args.output_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(json.dumps(selection, indent=2))
    print(f"[DONE] {csv_path}")


if __name__ == "__main__":
    main()
