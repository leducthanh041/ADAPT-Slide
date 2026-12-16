#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PY="${PYTHON_BIN:-/mmlab_students/storageStudents/nguyenvd/anaconda3/envs/mergePre/bin/python}"
DATA="${BENCHMARK_ROOT:-/mmlab_students/storageStudents/nguyenvd/Thuchd/Benchmark_WSI/dataset}"
LOG="${LOG_DIR:-logs/10_tasks/taskil_ind_forward}"
START="${FOLD_START:-0}"
END="${FOLD_END:-10}"
MAP=checkpoint_mapping_ind10_forward
MERGED=checkpoints/merged_ind10_forward

case "${1:-all}" in
    all) methods=(mergeslide adapt_slide) ;;
    mergeslide|adapt_slide) methods=("$1") ;;
    *) printf 'Usage: %s [all|mergeslide|adapt_slide]\n' "$0" >&2; exit 2 ;;
esac
[[ "$START" =~ ^[0-9]$ && "$END" =~ ^([1-9]|10)$ ]] && (( START < END )) || exit 2

for ((f=START; f<END; f++)); do
    [[ -s "$MERGED/fold_$f/merged_final.pth" ]] || { echo "Missing merged fold $f" >&2; exit 1; }
    for task in {0..9}; do
        [[ -s "$MAP/fold_$f/task_$task.pt" ]] || { echo "Missing head: fold $f task $task" >&2; exit 1; }
    done
    for method in "${methods[@]}"; do
        out="$LOG/$method/fold_$f"
        [[ ! -e "$out" ]] || { echo "Output exists: $out; select other folds or LOG_DIR" >&2; exit 1; }
    done
done

for method in "${methods[@]}"; do
    out="$LOG/$method"
    extra=()
    if [[ "$method" == adapt_slide ]]; then extra+=(--tta-config configs/ind/best_config.json); fi
    if [[ "${MAX_SLIDES:-0}" != 0 ]]; then extra+=(--max-slides-per-split "$MAX_SLIDES"); fi
    mkdir -p "$out"
    "$PY" -u tools/run_classil_with_pt_features.py --entrypoint test_taskIL_ind10.py \
        --method "$method" --setting ind --benchmark-root "$DATA" \
        --config configs/default_eval_num_workers0.yaml \
        --finetuned-checkpoints "$MAP" --merge-model-path "$MERGED" \
        --fold-start "$START" --fold-end "$END" --output-dir "$out" "${extra[@]}" \
        2>&1 | tee "$out/stdout.log"
done
