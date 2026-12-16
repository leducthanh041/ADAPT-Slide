"""Plot class composition and OOD domain assignments from split audits."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter


PARTS = ("train", "val", "test")
PART_NAMES = ("Train", "Validation", "Test")
DATASETS = {
    "herohe": ("HEROHE", ("Negative", "Positive"), "n_slides", "laboratories", "Lab"),
    "camelyon17": ("CAMELYON17", ("negative", "itc", "micro", "macro"), "slides", "centers", "Hospital"),
}
PALETTE = ("#28678a", "#df851f", "#18856f", "#86549d")


def load(root, dataset):
    with (root / dataset / "split_audit.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {part: sorted((r for r in rows if r["split"] == part), key=lambda r: int(r["fold"]))
            for part in PARTS}


def save(fig, output, stem):
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{ext}", dpi=240)
    plt.close(fig)


def plot_composition(dataset, audits, output):
    name, classes, size_key, _, _ = DATASETS[dataset]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.1), layout="constrained")
    fig.suptitle(f"{name}: class composition by split", fontsize=17, fontweight="bold")
    for row, (mode, audit) in enumerate(zip(("IND", "OOD"), audits)):
        for col, (part, part_name) in enumerate(zip(PARTS, PART_NAMES)):
            ax = axes[row, col]
            records = audit[part]
            sizes = [int(r[size_key]) for r in records]
            folds = [int(r["fold"]) for r in records]
            bottoms = [0.0] * len(records)
            for record, n in zip(records, sizes):
                assert sum(int(record[c]) for c in classes) == n
            for label, color in zip(classes, PALETTE):
                fractions = [int(r[label]) / n for r, n in zip(records, sizes)]
                ax.bar(folds, fractions, bottom=bottoms, color=color, width=.76)
                bottoms = [a + b for a, b in zip(bottoms, fractions)]
            count = str(sizes[0]) if min(sizes) == max(sizes) else f"{min(sizes)}-{max(sizes)}"
            ax.set_title(f"{mode} {part_name}  |  {count} WSI", fontsize=11, loc="left")
            ax.set(ylim=(0, 1), xticks=folds, yticks=[0, .25, .5, .75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.tick_params(length=0, labelleft=col == 0)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.set_xlabel("Split")
    legend = [Patch(facecolor=c, label=l if l in ("Negative", "Positive") else
                    {"negative": "Negative", "itc": "ITC", "micro": "Micro", "macro": "Macro"}[l])
              for l, c in zip(classes, PALETTE)]
    fig.legend(handles=legend, loc="outside lower center", ncols=len(legend), frameon=False)
    save(fig, output, f"{dataset}_split_composition")


def plot_domains(audits, output):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), layout="constrained")
    fig.suptitle("OOD protocol: held-out domain assignments", fontsize=17, fontweight="bold")
    colors = ("#28678a", "#df851f", "#18856f")
    for ax, (dataset, audit) in zip(axes, audits.items()):
        name, _, _, key, domain_name = DATASETS[dataset]
        folds = sorted(int(r["fold"]) for r in audit["train"])
        assignments = {f: {} for f in folds}
        for i, part in enumerate(PARTS):
            for record in audit[part]:
                domain_map = assignments[int(record["fold"])]
                for domain in map(int, record[key].split(",")):
                    assert domain not in domain_map
                    domain_map[domain] = i
        domains = sorted(assignments[folds[0]])
        assert all(set(x) == set(domains) for x in assignments.values())
        matrix = [[assignments[f][d] for d in domains] for f in folds]
        ax.imshow(matrix, aspect="auto", cmap=ListedColormap(colors), vmin=-.5, vmax=2.5)
        ax.set_title(name, loc="left", fontweight="bold")
        ax.set(xticks=range(len(domains)), xticklabels=domains, yticks=range(len(folds)),
               yticklabels=folds, xlabel=f"{domain_name} ID", ylabel="Split")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(colors, PART_NAMES)],
               loc="outside lower center", ncols=3, frameon=False)
    save(fig, output, "ood_domain_assignments")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ood = {}
    for dataset in DATASETS:
        ind_audit = load(args.dataset_root / "wsi_dataset_annotation", dataset)
        ood[dataset] = load(args.dataset_root / "wsi_dataset_annotation_cross_sites", dataset)
        plot_composition(dataset, (ind_audit, ood[dataset]), args.output)
    plot_domains(ood, args.output)


if __name__ == "__main__":
    main()
