#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
py=${PYTHON:-python}
data=${BENCHMARK_ROOT:-/mmlab_students/storageStudents/nguyenvd/Thuchd/Benchmark_WSI/dataset}
start=${FOLD_START:-0}
end=${FOLD_END:-10}
limit=${MAX_SLIDES:-0}
[[ $start =~ ^[0-9]$ && $end =~ ^([1-9]|10)$ && $limit =~ ^(0|[1-9][0-9]*)$ ]] && ((start < end)) || exit 2
require() { [[ -s "$1" ]] || { echo "Missing: $1" >&2; exit 1; }; }
for pass in check run; do
    for variant in ind_forward ind_reverse ood_forward; do
        setting=${variant%_*}
        order=${variant#*_}
        n=10
        root=checkpoints
        if [[ $setting == ood ]]; then n=8; root=checkpoints_ood; fi
        key="${setting}${n}_$order"
        heads="checkpoint_mapping_$key"
        base="logs/${n}_tasks/$variant"
        require "configs/$setting/best_config.json"
        require "configs/$setting/prior_config.json"
        for method in MergeSlide DOP NUFILT; do
            tag=${method,,}
            model="$root/$tag/$key"
            ref="$base/merging_baselines/$tag/taskil/summary.json"
            if [[ $method == MergeSlide ]]; then
                model="$root/merged_$key"
                ref="$base/task_il/baseline/mergeslide/summary.json"
            fi
            if [[ $pass == check ]]; then
                require "$ref"
                for ((f=start; f<end; f++)); do
                    require "$model/fold_$f/merged_final.pth"
                    for ((i=0; i<n; i++)); do require "$heads/fold_$f/task_$i.pt"; done
                done
                echo "[OK] $variant $method $model $heads"
                continue
            fi
            out="$base/task_il/adapt_slide/$tag"
            if ((limit)); then out="$base/task_il/adapt_slide_smoke_$limit/$tag"; fi
            mkdir -p "$out"
            (
                flock -n 9 || { echo "Already running: $out"; exit 1; }
                echo "[Start] $(date -Is) GPU=$CUDA_VISIBLE_DEVICES $variant $method"
                "$py" -u tools/run_classil_with_pt_features.py --entrypoint eval_taskil_adapt_slide.py \
                    --merger "$method" --setting "$setting" --order "$order" --benchmark-root "$data" \
                    --merge-model-path "$model" --finetuned-checkpoints "$heads" --reference "$ref" \
                    --fold-start "$start" --fold-end "$end" --max-slides-per-split "$limit" --output-dir "$out"
                echo "[Done] $(date -Is) $variant $method"
            ) 9>"$out/.lock" 2>&1 | tee -a "$out/stdout.log"
        done
    done
    if [[ ${CHECK_ONLY:-0} == 1 ]]; then exit 0; fi
done
