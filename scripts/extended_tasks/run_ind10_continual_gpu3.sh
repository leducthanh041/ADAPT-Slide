#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
PY="${PYTHON_BIN:-/mmlab_students/storageStudents/nguyenvd/anaconda3/envs/mergePre/bin/python}"
DATA="${BENCHMARK_ROOT:-/mmlab_students/storageStudents/nguyenvd/Thuchd/Benchmark_WSI/dataset}"
LOG="${LOG_DIR:-logs/10_tasks/ind_forward/continual}"
START="${FOLD_START:-0}"
END="${FOLD_END:-10}"
MAP=checkpoint_mapping_ind10_forward
MERGED=checkpoints/merged_ind10_forward
[[ "$START" =~ ^[0-9]$ && "$END" =~ ^([1-9]|10)$ ]] && (( START < END )) || exit 2

for ((f=START; f<END; f++)); do
    [[ -s "$MAP/fold_$f/task_0.pt" && -s "$MERGED/fold_$f/merged_final.pth" ]] || exit 1
    for t in {1..8}; do
        [[ -s "$MERGED/fold_$f/merged_task_$t.pth" ]] || exit 1
    done
done

for method in mergeslide adapt_slide; do
    out="$LOG/$method"
    if [[ "$method" == adapt_slide ]]; then out+="_fullbag"; fi
    extra=()
    if [[ "$method" == adapt_slide ]]; then
        entry=eval_adapt_slide.py
        extra+=(--tta-config configs/ind/best_config.json)
    else
        entry=eval_mergeslide.py
    fi
    if [[ "${MAX_SLIDES:-0}" != 0 ]]; then extra+=(--max-slides-per-split "$MAX_SLIDES"); fi
    for ((f=START; f<END; f++)); do
        [[ ! -e "$out/fold_$f" ]] || { echo "Output exists: $out/fold_$f; use a separate LOG_DIR" >&2; exit 1; }
    done
    mkdir -p "$out"
    "$PY" -u tools/run_classil_with_pt_features.py --entrypoint "$entry" \
        --setting ind --config configs/default_eval_num_workers0.yaml --benchmark-root "$DATA" \
        --prefix --finetuned-checkpoints "$MAP" --merge-model-path "$MERGED" \
        --fold-start "$START" --fold-end "$END" --output-dir "$out" "${extra[@]}" \
        2>&1 | tee "$out/stdout.log"
done
