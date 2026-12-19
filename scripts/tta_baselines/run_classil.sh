#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
case "$1" in
    tent) entry=eval_tent.py; experiment=tent_ln_10steps ;;
    shotpp) entry=eval_shotpp.py; experiment=shotpp_ln_transductive ;;
    *) exit 2 ;;
esac
shift
export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
py="${PYTHON_BIN:-/mmlab_students/storageStudents/nguyenvd/anaconda3/envs/mergePre/bin/python}"
data="${BENCHMARK_ROOT:-/mmlab_students/storageStudents/nguyenvd/Thuchd/Benchmark_WSI/dataset}"
start=${FOLD_START:-0}
end=${FOLD_END:-10}
limit=${MAX_SLIDES:-0}
[[ $start =~ ^[0-9]$ && $end =~ ^([1-9]|10)$ && $limit =~ ^(0|[1-9][0-9]*)$ ]] && ((start < end)) || exit 2
case "${1:-all}" in
    all) methods=(mergeslide nufilt dop) ;;
    mergeslide|nufilt|dop) methods=("$1") ;;
    *) exit 2 ;;
esac
case "${2:-all}" in
    all) phases=(classil continual) ;;
    classil|continual|check) phases=("$2") ;;
    *) exit 2 ;;
esac
case "${VARIANT:-all}" in
    all) variants=(ind_forward ind_reverse ood_forward) ;;
    ind_forward|ind_reverse|ood_forward) variants=("$VARIANT") ;;
    *) exit 2 ;;
esac
require_file() {
    [[ -s $1 ]] || { echo "Missing checkpoint: $1" >&2; exit 1; }
}
for phase in "${phases[@]}"; do
  for method in "${methods[@]}"; do
    for variant in "${variants[@]}"; do
        setting=${variant%_*}
        order=${variant#*_}
        n=10
        root=checkpoints
        if [[ $setting == ood ]]; then n=8; root=checkpoints_ood; fi
        key="${setting}${n}_$order"
        merged="$root/$method/$key"
        if [[ $method == mergeslide ]]; then merged="$root/merged_$key"; fi
        mapping="checkpoint_mapping_$key"
        echo "[$experiment] GPU=$CUDA_VISIBLE_DEVICES $method $variant $phase folds=[$start,$end) $merged"
        for ((f=start; f<end; f++)); do
            require_file "$merged/fold_$f/merged_final.pth"
            if [[ $phase != classil ]]; then
                require_file "$mapping/fold_$f/task_0.pt"
                for ((i=1; i<n-1; i++)); do
                    require_file "$merged/fold_$f/merged_task_$i.pth"
                done
            fi
        done
        if [[ $phase == check ]]; then continue; fi
        [[ -L logs && -d logs ]] || exit 1
        out="logs/${n}_tasks/$variant/tta_baselines/$method/$experiment"
        if ((limit)); then out+="/smoke_$limit"; fi
        if ((start != 0 || end != 10)); then out+="/folds_${start}_to_$((end-1))"; fi
        out+="/$phase"
        mkdir -p "$out"
        exec 9>"$out/.lock"
        flock -n 9 || { echo "Already running $out"; exit 1; }
        opts=()
        if [[ $entry == eval_shotpp.py && $limit != 0 ]]; then opts+=(--shot-smoke); fi
        if [[ $phase == continual ]]; then opts+=(--prefix --finetuned-checkpoints "$mapping"); fi
        "$py" -u tools/run_classil_with_pt_features.py --entrypoint "$entry" "$method" \
            --setting "$setting" --order "$order" --merge-model-path "$merged" \
            --benchmark-root "$data" --output-dir "$out" --max-slides-per-split "$limit" \
            --fold-start "$start" --fold-end "$end" "${opts[@]}" 2>&1 | tee -a "$out/stdout.log"
        exec 9>&-
    done
  done
done
