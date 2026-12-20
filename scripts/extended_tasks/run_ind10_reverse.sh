#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export MERGESLIDE_DISABLE_CHECKPOINT_MIRROR=1
PY="${PYTHON_BIN:-/mmlab_students/storageStudents/nguyenvd/anaconda3/envs/mergePre/bin/python}"
DATA="${BENCHMARK_ROOT:-/mmlab_students/storageStudents/nguyenvd/Thuchd/Benchmark_WSI/dataset}"
CFG=configs/default_eval_num_workers0.yaml
FORWARD=checkpoint_mapping_ind10_forward
MAP=checkpoint_mapping_ind10_reverse
MERGED=checkpoints/merged_ind10_reverse
LOG="${LOG_DIR:-logs/10_tasks/ind_reverse}"
START="${FOLD_START:-0}"
END="${FOLD_END:-10}"
PHASE="${1:-all}"
METHOD="${METHOD:-all}"
case "$PHASE" in
    all|check|map|merge|final|continual) ;;
    *) echo "Usage: $0 [all|check|map|merge|final|continual]" >&2; exit 2 ;;
esac
case "$METHOD" in all|mergeslide|adapt_slide) ;; *) exit 2 ;; esac
[[ "$START" =~ ^[0-9]$ && "$END" =~ ^([1-9]|10)$ ]] && (( START < END )) || exit 2
want() { [[ "$PHASE" == all || "$PHASE" == "$1" ]]; }
fail() { echo "$*" >&2; exit 1; }

names=(CESC TGCT ESCA NSCLC RCC BRCA UBC_OCEAN BRACS HEROHE CAMELYON17)
check_sources() {
    for ((f=START; f<END; f++)); do
        for t in "${!names[@]}"; do
            src="$FORWARD/fold_$f/task_$((9-t)).pt"
            if (( t < 6 )); then expected="checkpoints/finetuned/fold_$f/task_$((5-t)).pt"
            else expected="checkpoints/finetuned_ind10_class_prompts/fold_$f/task_$((9-t)).pt"; fi
            [[ -s "$src" && "$src" -ef "$expected" ]] || fail "Invalid forward source: $src (expected $expected)"
            printf 'fold=%s reverse_task=%s %s -> %s\n' "$f" "$t" "${names[t]}" "$expected"
        done
    done
}
if [[ "$PHASE" == check ]]; then
    check_sources
    exit
fi

mkdir -p "$LOG"
if want map; then
    check_sources > "$LOG/checkpoint_sources.log"
    for ((f=START; f<END; f++)); do
        mkdir -p "$MAP/fold_$f"
        for t in "${!names[@]}"; do
            src="$FORWARD/fold_$f/task_$((9-t)).pt"
            link="$MAP/fold_$f/task_$t.pt"
            if [[ -e "$link" || -L "$link" ]]; then
                [[ -L "$link" && "$link" -ef "$src" ]] || fail "Unexpected mapping: $link"
            else
                ln -s "../../$src" "$link"
            fi
            printf '%s %s -> %s\n' "$link" "${names[t]}" "$src"
        done
    done | tee "$LOG/checkpoint_mapping.log"
fi

if want merge; then
    check_sources > "$LOG/checkpoint_sources.log"
    TMP_CFG=$(mktemp /tmp/mergeslide-ind10-reverse.XXXXXX.yaml)
    trap 'rm -f -- "$TMP_CFG"' EXIT
    "$PY" -c 'import sys; from omegaconf import OmegaConf; cfg = OmegaConf.load(sys.argv[1]); cfg.training.num_tasks = 10; OmegaConf.save(cfg, sys.argv[2])' "$CFG" "$TMP_CFG"
    for ((f=START; f<END; f++)); do
        for t in "${!names[@]}"; do
            [[ "$MAP/fold_$f/task_$t.pt" -ef "$FORWARD/fold_$f/task_$((9-t)).pt" ]] ||
                fail "Invalid reverse mapping: fold=$f task=$t (run map first)"
        done
        if [[ -s "$MERGED/fold_$f/merged_final.pth" ]]; then
            for t in {1..9}; do
                [[ -s "$MERGED/fold_$f/merged_task_$t.pth" ]] || fail "Incomplete existing merge: fold=$f stage=$t"
            done
            continue
        fi
        "$PY" -u merge.py --config "$TMP_CFG" --fold_start "$f" --fold_end "$((f+1))" \
            --finetuned_checkpoints "$MAP" --merged_checkpoints "$MERGED" \
            2>&1 | tee "$LOG/merge_fold_$f.log"
    done
fi

evaluate() {
    local kind="$1" method="$2" entry="$3" f t
    local out="$LOG/$kind/$method"
    if [[ "$method" == adapt_slide ]]; then out+="_fullbag"; fi
    local -a extra=()
    if [[ "$kind" == continual ]]; then extra+=(--prefix --finetuned-checkpoints "$MAP"); fi
    if [[ "$method" == adapt_slide ]]; then extra+=(--tta-config configs/ind/best_config.json); fi
    if [[ "${MAX_SLIDES:-0}" != 0 ]]; then extra+=(--max-slides-per-split "$MAX_SLIDES"); fi
    for ((f=START; f<END; f++)); do
        [[ -s "$MERGED/fold_$f/merged_final.pth" ]] || fail "Missing reverse merge: fold=$f"
        if [[ "$kind" == continual ]]; then
            [[ "$MAP/fold_$f/task_0.pt" -ef "$FORWARD/fold_$f/task_9.pt" ]] || fail "Invalid CESC seed checkpoint: fold=$f"
            for t in {1..8}; do
                [[ -s "$MERGED/fold_$f/merged_task_$t.pth" ]] || fail "Missing reverse prefix: fold=$f stage=$t"
            done
        fi
        [[ ! -e "$out/fold_$f" ]] || fail "Output exists: $out/fold_$f; use a separate LOG_DIR"
    done
    mkdir -p "$out"
    "$PY" -u tools/run_classil_with_pt_features.py --entrypoint "$entry" \
        --setting ind --order reverse --config "$CFG" --benchmark-root "$DATA" \
        --merge-model-path "$MERGED" --fold-start "$START" --fold-end "$END" \
        --output-dir "$out" "${extra[@]}" 2>&1 | tee "$out/stdout.log"
}

for kind in final continual; do
    if want "$kind"; then
        if [[ "$METHOD" != adapt_slide ]]; then evaluate "$kind" mergeslide eval_mergeslide.py; fi
        if [[ "$METHOD" != mergeslide ]]; then evaluate "$kind" adapt_slide eval_adapt_slide.py; fi
    fi
done
