#!/usr/bin/env python3
"""Assemble method-specific native before/after Class-IL posterior exports."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-dir", type=Path, required=True)
    parser.add_argument("--after-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.before_dir.glob("*_fold*.npz"))
    if not paths:
        raise FileNotFoundError(f"No native-before exports under {args.before_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for before_path in paths:
        before_raw = np.load(before_path, allow_pickle=False)
        method = str(before_raw["method"].item())
        fold = int(before_raw["fold"].item())
        after_path = args.after_dir / f"{method}_fold{fold}.npz"
        if not after_path.is_file():
            raise FileNotFoundError(after_path)
        after_raw = np.load(after_path, allow_pickle=False)
        for key in ("method", "fold", "labels", "task_ids", "slide_ids"):
            if not np.array_equal(before_raw[key], after_raw[key]):
                raise ValueError(f"{method} fold={fold}: before/after {key} mismatch")
        before_key = "before" if "before" in before_raw.files else "after"
        before = np.asarray(before_raw[before_key], dtype=np.float32)
        after = np.asarray(after_raw["after"], dtype=np.float32)
        if before.shape != after.shape:
            raise ValueError(f"{method} fold={fold}: before/after shape mismatch")
        output = args.output_dir / f"{method}_fold{fold}.npz"
        np.savez_compressed(output, method=np.asarray(method), fold=np.asarray(fold, dtype=np.int64), before=before, after=after, labels=np.asarray(after_raw["labels"]), preds=np.asarray(after_raw["preds"]), task_ids=np.asarray(after_raw["task_ids"]), slide_ids=np.asarray(after_raw["slide_ids"]))
        print(f"[DONE] {output}")


if __name__ == "__main__":
    main()
