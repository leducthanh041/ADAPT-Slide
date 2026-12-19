#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
method="${1:?Expected dop or nufilt}"
shift
case "$method" in
    dop) default_gpu=6 ;;
    nufilt) default_gpu=5 ;;
    *) echo "Unsupported method: $method"; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="${GPU:-$default_gpu}"
export HF_HUB_OFFLINE=1 HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
py="${PYTHON_BIN:-/mmlab_students/storageStudents/nguyenvd/anaconda3/envs/mergePre/bin/python}"
limit="${MAX_SLIDES:-0}"
[[ "$limit" =~ ^(0|[1-9][0-9]*)$ && "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ ]] || exit 2
for dir in logs checkpoints checkpoints_ood; do
    [[ -L "$dir" && -d "$dir" ]] || { echo "Missing storage link: $dir"; exit 1; }
done
opts=(--adapt --start "${FOLD_START:-0}" --end "${FOLD_END:-10}" --limit "$limit")
if [[ -n "${BENCHMARK_ROOT:-}" ]]; then opts+=(--data "$BENCHMARK_ROOT"); fi
case "${1:-all}" in
    all) phases=(check classil continual summary) ;;
    check|summary) phases=("$1") ;;
    classil|continual) phases=("$1" summary) ;;
    *) echo "Usage: $0 [all|check|classil|continual|summary]"; exit 2 ;;
esac
case "${VARIANT:-all}" in
    all) variants=(ind_forward ind_reverse ood_forward) ;;
    ind_forward|ind_reverse|ood_forward) variants=("$VARIANT") ;;
    *) echo "Invalid VARIANT"; exit 2 ;;
esac
for variant in "${variants[@]}"; do
    n=10
    if [[ "$variant" == ood_forward ]]; then n=8; fi
    root="logs/${n}_tasks/$variant/merging_baselines/$method/adapt_slide_fullbag"
    if ((limit)); then root+="/smoke_$limit"; fi
    mkdir -p "$root"
    exec 9>"$root/.lock"
    flock -n 9 || { echo "Already running: $root"; exit 1; }
    for phase in "${phases[@]}"; do
        mkdir -p "$root/$phase"
        log="$root/$phase/stdout.log"
        echo "[$(date -Is)] GPU=$CUDA_VISIBLE_DEVICES ${method^^}+ADAPT-Slide $variant $phase" | tee -a "$log"
        "$py" -u merge_baselines.py "$phase" "$method" "$variant" "${opts[@]}" 2>&1 | tee -a "$log" ||
            { echo "Failed: $log. Rerun the same command to resume."; exit 1; }
    done
    exec 9>&-
done
