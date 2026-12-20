#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export MERGESLIDE_DISABLE_CHECKPOINT_MIRROR=1
PY="${PYTHON_BIN:-/mmlab_students/storageStudents/nguyenvd/anaconda3/envs/mergePre/bin/python}"
DATA="${BENCHMARK_ROOT:-/mmlab_students/storageStudents/nguyenvd/Thuchd/Benchmark_WSI/dataset}"
CFG=configs/default_ood_eval_num_workers0.yaml
NEW=checkpoints_ood/finetuned_ood8_class_prompts
OLD=checkpoints_ood/finetuned
MAP=checkpoint_mapping_ood8_forward
MERGED=checkpoints_ood/merged_ood8_forward
LOG="${LOG_DIR:-logs/8_tasks/ood_forward}"
START="${FOLD_START:-0}"
END="${FOLD_END:-10}"
PHASE="${1:-all}"
case "$PHASE" in
    all|finetune|map|merge|final|continual) ;;
    *) printf 'Usage: %s [all|finetune|map|merge|final|continual]\n' "$0" >&2; exit 2 ;;
esac
[[ "$START" =~ ^[0-9]$ && "$END" =~ ^([1-9]|10)$ ]] && (( START < END )) || exit 2
mkdir -p "$LOG"
run() { "$PY" -u tools/run_classil_with_pt_features.py --entrypoint "$@"; }
want() { [[ "$PHASE" == all || "$PHASE" == "$1" ]]; }

if want finetune; then
    for f in $(seq "$START" "$((END-1))"); do
        for t in {0..5}; do
            [[ -s "$OLD/fold_$f/task_$t.pt" ]] || { echo "Missing $OLD/fold_$f/task_$t.pt" >&2; exit 1; }
        done
    done
    for t in 0 1; do
        if (( t == 0 )); then
            task=camelyon17
            features="$DATA/CAMELYON17/All/10x_256px_0px_overlap"
        else
            task=herohe
            features=../dataset/HEROHE
        fi
        for ((f=START; f<END; f++)); do
            [[ ! -s "$NEW/fold_$f/task_$t.pt" ]] || continue
            run train.py --config "$CFG" --ind_extension "$task" --extension-setting ood \
                --features "$features" --save_dir "$NEW" --fold_start "$f" --fold_end "$((f+1))" \
                2>&1 | tee "$LOG/finetune_${task}_fold_$f.log"
        done
    done
fi

if want map; then
    for ((f=START; f<END; f++)); do
        mkdir -p "$MAP/fold_$f"
        for t in {0..7}; do
            if (( t < 2 )); then src="$NEW/fold_$f/task_$t.pt"
            else src="$OLD/fold_$f/task_$((t-2)).pt"; fi
            link="$MAP/fold_$f/task_$t.pt"
            [[ -s "$src" ]] || { echo "Missing $src" >&2; exit 1; }
            if [[ -L "$link" ]]; then
                [[ "$(readlink "$link")" == "../../$src" ]] || { echo "Unexpected target: $link" >&2; exit 1; }
            else
                ln -s "../../$src" "$link"
            fi
            printf '%s -> %s\n' "$link" "$src"
        done
    done | tee "$LOG/checkpoint_mapping.log"
fi

if want merge; then
    TMP_CFG=$(mktemp /tmp/mergeslide-ood8.XXXXXX.yaml)
    trap 'rm -f -- "$TMP_CFG"' EXIT
    "$PY" -c 'import sys; from omegaconf import OmegaConf; cfg = OmegaConf.load(sys.argv[1]); cfg.training.num_tasks = 8; OmegaConf.save(cfg, sys.argv[2])' "$CFG" "$TMP_CFG"
    for ((f=START; f<END; f++)); do
        for t in {0..7}; do
            [[ -s "$MAP/fold_$f/task_$t.pt" ]] || { echo "Missing mapping fold=$f task=$t" >&2; exit 1; }
        done
        if [[ -s "$MERGED/fold_$f/merged_final.pth" ]]; then
            for t in {1..7}; do
                [[ -s "$MERGED/fold_$f/merged_task_$t.pth" ]] || { echo "Incomplete existing merge for fold $f" >&2; exit 1; }
            done
            continue
        fi
        "$PY" -u merge.py --config "$TMP_CFG" --fold_start "$f" --fold_end "$((f+1))" \
            --finetuned_checkpoints "$MAP" --merged_checkpoints "$MERGED" \
            2>&1 | tee "$LOG/merge_fold_$f.log"
    done
fi

evaluate() {
    local kind="$1" method="$2" entry="$3"
    local out="$LOG/$kind/$method"
    if [[ "$method" == adapt_slide ]]; then out+="_fullbag"; fi
    local -a extra=()
    if [[ "$kind" == continual ]]; then extra+=(--prefix --finetuned-checkpoints "$MAP"); fi
    if [[ "$method" == adapt_slide ]]; then extra+=(--tta-config configs/ood/best_config.json); fi
    if [[ "${MAX_SLIDES:-0}" != 0 ]]; then extra+=(--max-slides-per-split "$MAX_SLIDES"); fi
    for ((f=START; f<END; f++)); do
        [[ ! -e "$out/fold_$f" ]] || { echo "Output exists: $out/fold_$f; use a separate LOG_DIR" >&2; exit 1; }
    done
    mkdir -p "$out"
    run "$entry" --setting ood --config "$CFG" --benchmark-root "$DATA" \
        --merge-model-path "$MERGED" --fold-start "$START" --fold-end "$END" \
        --output-dir "$out" "${extra[@]}" 2>&1 | tee "$out/stdout.log"
}

for kind in final continual; do
    if want "$kind"; then
        evaluate "$kind" mergeslide eval_mergeslide.py
        evaluate "$kind" adapt_slide eval_adapt_slide.py
    fi
done
