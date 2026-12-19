#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PY="${PYTHON_BIN:-/mmlab_students/storageStudents/nguyenvd/anaconda3/envs/mergePre/bin/python}"
DATA="${BENCHMARK_ROOT:-/mmlab_students/storageStudents/nguyenvd/Thuchd/Benchmark_WSI/dataset}"
START="${FOLD_START:-0}"
END="${FOLD_END:-10}"
SETTING="${SETTING:-ind}"
ORDER="${ORDER:-forward}"
case "$SETTING/$ORDER" in
    ind/forward|ind/reverse)
        MAP="checkpoint_mapping_ind10_$ORDER"
        MERGED="checkpoints/merged_ind10_$ORDER"
        CFG=configs/default_eval_num_workers0.yaml
        ROOT="logs/10_tasks/ind_$ORDER"
        TASKS=10
        ;;
    ood/forward)
        MAP=checkpoint_mapping_ood8_forward
        MERGED=checkpoints_ood/merged_ood8_forward
        CFG=configs/default_ood_eval_num_workers0.yaml
        ROOT=logs/8_tasks/ood_forward
        TASKS=8
        ;;
    *) echo "Unsupported setting/order: $SETTING/$ORDER" >&2; exit 2 ;;
esac
LOG="${LOG_DIR:-$ROOT/task_il/baseline}"

case "${1:-all}" in
    all) methods=(mergeslide adapt_slide) ;;
    mergeslide|adapt_slide) methods=("$1") ;;
    *) printf 'Usage: %s [all|mergeslide|adapt_slide]\n' "$0" >&2; exit 2 ;;
esac
if [[ "$SETTING/$ORDER" != ind/forward && "${1:-all}" != mergeslide ]]; then
    echo "Use the mergeslide argument for $SETTING/$ORDER." >&2
    exit 2
fi
[[ "$START" =~ ^[0-9]$ && "$END" =~ ^([1-9]|10)$ ]] && (( START < END )) || exit 2

for ((f=START; f<END; f++)); do
    [[ -s "$MERGED/fold_$f/merged_final.pth" ]] || { echo "Missing merged fold $f" >&2; exit 1; }
    for ((task=0; task<TASKS; task++)); do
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
        --method "$method" --setting "$SETTING" --order "$ORDER" --benchmark-root "$DATA" \
        --config "$CFG" \
        --finetuned-checkpoints "$MAP" --merge-model-path "$MERGED" \
        --fold-start "$START" --fold-end "$END" --output-dir "$out" "${extra[@]}" \
        2>&1 | tee "$out/stdout.log"
done
