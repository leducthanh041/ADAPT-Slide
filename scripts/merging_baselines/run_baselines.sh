#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-5}}"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[567]$ ]] || { echo "Choose one GPU: 5, 6 or 7" >&2; exit 2; }
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
PY="${PYTHON_BIN:-/mmlab_students/storageStudents/nguyenvd/anaconda3/envs/mergePre/bin/python}"
methods=(nufilt dop)
variants=(ind_forward ind_reverse ood_forward)
case "${METHOD:-all}" in
    all) ;;
    dop|nufilt) methods=("$METHOD") ;;
    *) exit 2 ;;
esac
case "${SETTING:-all}/${ORDER:-all}" in
    all/all) ;;
    ind/all) variants=(ind_forward ind_reverse) ;;
    ind/forward|ind/reverse) variants=("ind_$ORDER") ;;
    ood/all|ood/forward) variants=(ood_forward) ;;
    *) exit 2 ;;
esac
case "${1:-all}" in
    all) phases=(check merge classil continual taskil summary) ;;
    check|merge|classil|continual|taskil|summary) phases=("$1") ;;
    *) echo "Usage: $0 [all|check|merge|classil|continual|taskil|summary]" >&2; exit 2 ;;
esac
limit="${MAX_SLIDES:-0}"
[[ "$limit" =~ ^(0|[1-9][0-9]*)$ ]] || exit 2
opts=(--start "${FOLD_START:-0}" --end "${FOLD_END:-10}" --limit "$limit")
if [[ -n "${BENCHMARK_ROOT:-}" ]]; then opts+=(--data "$BENCHMARK_ROOT"); fi
for dir in logs checkpoints checkpoints_ood; do
    [[ -L "$dir" && -d "$dir" ]] || { echo "Missing storage symlink: $dir" >&2; exit 1; }
done
for variant in "${variants[@]}"; do
    n=10
    if [[ "$variant" == ood_forward ]]; then n=8; fi
    for method in "${methods[@]}"; do
        root="logs/${n}_tasks/$variant/merging_baselines/$method"
        if (( limit )); then root+="/smoke_$limit"; fi
        mkdir -p "$root"
        exec 9>"$root/.lock"
        flock -n 9 || { echo "Already running: $root" >&2; exit 1; }
        for phase in "${phases[@]}"; do
            mkdir -p "$root/$phase"
            log="$root/$phase/stdout.log"
            printf '\n[%s] GPU=%s %s %s %s\n' "$(date -Is)" "$CUDA_VISIBLE_DEVICES" "$variant" "$method" "$phase" | tee -a "$log"
            "$PY" -u merge_baselines.py "$phase" "$method" "$variant" "${opts[@]}" 2>&1 | tee -a "$log" ||
                { echo "Failed: $log. Rerun the same command to resume." >&2; exit 1; }
        done
        exec 9>&-
    done
done
