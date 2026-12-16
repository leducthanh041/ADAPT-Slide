#!/usr/bin/env python3
"""Run a native baseline evaluator and capture its per-slide Class-IL outputs.

This wrapper deliberately leaves each baseline implementation untouched.  It
wraps the per-class metric function, which all seven native evaluators call
with the complete fold-level targets, predictions and probabilities.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np


METHOD_SLUGS = {
    "adamerging", "adarank", "hivec", "mingle", "wemoe", "t3", "concrete"
}
CLASS_RANGES = ((0, 1), (2, 4), (5, 6), (7, 8), (9, 10), (11, 12))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=sorted(METHOD_SLUGS))
    parser.add_argument("--module-path", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state", choices=("before", "after"), default="after")
    parser.add_argument("--t3-base-before", action="store_true", help="Evaluate T3 native pre-routing base branch with lambda fixed to zero.")
    parser.add_argument("native_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.native_args and args.native_args[0] == "--":
        args.native_args = args.native_args[1:]
    return args


def task_ids_from_global_labels(labels: np.ndarray) -> np.ndarray:
    output = np.full(labels.shape, -1, dtype=np.int64)
    for task_id, (start, stop) in enumerate(CLASS_RANGES):
        output[(labels >= start) & (labels <= stop)] = task_id
    if np.any(output < 0):
        raise ValueError("Captured labels are outside the forward 13-class layout")
    return output


def main() -> None:
    args = parse_args()
    module_path = args.module_path.resolve()
    if not module_path.is_file():
        raise FileNotFoundError(module_path)
    project_root = module_path.parents[1]
    protocol_root = Path(__file__).resolve().parents[2]
    os.environ.setdefault("WSI_PROTOCOL_ROOT", str(protocol_root))
    # Native runners use both package imports and top-level imports from
    # their src directory (for example ``ties_merging_utils``).
    for path in (module_path.parent, project_root, protocol_root):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    spec = importlib.util.spec_from_file_location(f"native_{args.method}", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    if args.t3_base_before:
        if args.method != "t3":
            raise ValueError("--t3-base-before is only valid with --method t3")

        def base_lambda(self, logits_base, logits_expert):
            del logits_expert
            return logits_base.new_zeros(())

        module.WSIT3Model.dynamic_lambda = base_lambda

    captured: dict[str, np.ndarray] = {}
    patched = False
    for function_name in ("compute_per_class_metrics", "per_class_metrics"):
        original = getattr(module, function_name, None)
        if original is None:
            continue

        def wrapper(*call_args, __original=original, **call_kwargs):
            if len(call_args) >= 3:
                labels = np.asarray(call_args[0], dtype=np.int64)
                preds = np.asarray(call_args[1], dtype=np.int64)
                probabilities = np.asarray(call_args[2], dtype=np.float32)
                if probabilities.ndim == 2 and len(labels) == probabilities.shape[0]:
                    captured["labels"] = labels
                    captured["preds"] = preds
                    captured[args.state] = probabilities
            return __original(*call_args, **call_kwargs)

        setattr(module, function_name, wrapper)
        patched = True
    if not patched:
        raise RuntimeError(f"{module_path} has no supported per-class metric function")

    sys.argv = [str(module_path), *args.native_args]
    module.main()
    if not {"labels", "preds", args.state}.issubset(captured):
        raise RuntimeError(
            "Native evaluation finished without a fold-level probability capture. "
            "Use Class-IL evaluation and a single fold."
        )
    labels = captured["labels"]
    task_ids = task_ids_from_global_labels(labels)
    counters = np.zeros(len(CLASS_RANGES), dtype=np.int64)
    slide_ids = []
    for task_id in task_ids:
        slide_ids.append(f"task{task_id}_slide{counters[task_id]:05d}")
        counters[task_id] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        method=np.asarray(args.method),
        fold=np.asarray(args.fold, dtype=np.int64),
        **{args.state: captured[args.state].astype(np.float32)},
        labels=labels,
        preds=captured["preds"],
        task_ids=task_ids,
        slide_ids=np.asarray(slide_ids),
    )
    print(f"[DONE] captured {len(labels)} slides -> {args.output}")


if __name__ == "__main__":
    main()
