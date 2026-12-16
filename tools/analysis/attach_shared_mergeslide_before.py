#!/usr/bin/env python3
"""Attach one shared MergeSlide posterior to all method exports of a fold."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    baseline = np.load(args.before, allow_pickle=False)
    before = np.asarray(baseline["after"], dtype=np.float32)
    labels = np.asarray(baseline["labels"])
    task_ids = np.asarray(baseline["task_ids"])
    slide_ids = np.asarray(baseline["slide_ids"])
    fold = int(baseline["fold"].item())
    paths = sorted(args.after_dir.glob(f"*_fold{fold}.npz"))
    if not paths:
        raise FileNotFoundError(f"No method exports for fold {fold} under {args.after_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        raw = np.load(path, allow_pickle=False)
        for key, reference in (("labels", labels), ("task_ids", task_ids), ("slide_ids", slide_ids)):
            if not np.array_equal(raw[key], reference):
                raise ValueError(f"{path}: {key} is not aligned with shared MergeSlide output")
        method = str(raw["method"].item())
        output = args.output_dir / f"{method}_fold{fold}.npz"
        np.savez_compressed(
            output,
            method=np.asarray(method), fold=np.asarray(fold), before=before,
            after=np.asarray(raw["after"], dtype=np.float32), labels=labels,
            preds=np.asarray(raw["preds"]), task_ids=task_ids, slide_ids=slide_ids,
        )
        print(f"[DONE] {output}")


if __name__ == "__main__":
    main()
