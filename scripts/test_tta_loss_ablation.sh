#!/bin/bash
#
# ADAPT-Slide TCP loss ablation for forward IND/OOD Class-IL evaluation.
# Each run records bACC plus prefix mean ACC, FGT, BWT, and routing accuracy.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/mmlab_students/storageStudents/nguyenvd/Thanhld/WSI/MergeSlide_TTA_v1}"
cd "$PROJECT_ROOT"

SETTING="${SETTING:-all}"
ORDER="${ORDER:-forward}"
# The full objective is the selected ADAPT-Slide configuration and its
# results already exist. Run progressive-pruning and leave-one-out variants.
RUN_IDS="${RUN_IDS:-pruning_A1_without_margin pruning_A2_without_task_and_margin pruning_A3_class_only loo_without_class loo_without_task loo_without_margin loo_without_rforget}"
LOG_BASE="${LOG_BASE:-logs/ablation_loss}"
RUN_CLASSIL="${RUN_CLASSIL:-1}"
RUN_OTHER_METRICS="${RUN_OTHER_METRICS:-1}"
PREFIX_WSI_NUM_WORKERS="${PREFIX_WSI_NUM_WORKERS:-0}"
FOLD_START="${FOLD_START:-0}"
FOLD_END="${FOLD_END:-}"

case "$ORDER" in
    forward) ;;
    *) echo "[ERROR] Loss ablation supports ORDER=forward only, got: $ORDER" >&2; exit 1 ;;
esac
case "$SETTING" in
    ind) SETTINGS=(ind) ;;
    ood) SETTINGS=(ood) ;;
    all) SETTINGS=(ind ood) ;;
    *) echo "[ERROR] SETTING must be ind, ood, or all; got: $SETTING" >&2; exit 1 ;;
esac
for enabled in "$RUN_CLASSIL" "$RUN_OTHER_METRICS"; do
    case "$enabled" in 0|1) ;; *) echo "[ERROR] RUN_* must be 0 or 1" >&2; exit 1 ;; esac
done
case "$PREFIX_WSI_NUM_WORKERS" in
    ''|*[!0-9]*) echo "[ERROR] PREFIX_WSI_NUM_WORKERS must be a non-negative integer" >&2; exit 1 ;;
esac

should_run() {
    local run_id="$1"
    local selected
    [ -z "$RUN_IDS" ] && return 0
    for selected in $RUN_IDS; do
        [ "$selected" = "$run_id" ] && return 0
    done
    return 1
}

is_positive() {
    awk -v value="$1" 'BEGIN { exit !(value + 0 > 0) }'
}

load_best_value() {
    local setting_name="$1"
    local key="$2"
    local config="configs/${setting_name}/best_config.json"
    python - "$config" "$key" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    config = json.load(handle)
print(config.get(sys.argv[2], ""))
PY
}

run_ablation() {
    local setting_name="$1"
    local run_id="$2"
    local description="$3"
    local class_loss_weight="$4"
    local alpha="$5"
    local beta="$6"
    local gamma_margin="$7"

    if ! should_run "$run_id"; then
        echo "[INFO] Filtered out: $setting_name/$run_id"
        return 0
    fi

    local run_dir="$LOG_BASE/${setting_name}_forward/$run_id"
    local classil_dir="$run_dir/classil"
    local metrics_dir="$run_dir/classil_other_metrics"
    mkdir -p "$classil_dir" "$metrics_dir"

    printf '%s\n' \
        "id=$run_id" \
        "description=$description" \
        "mode=tcp" \
        "class_loss_weight=$class_loss_weight" \
        "alpha=$alpha" \
        "beta=$beta" \
        "task_agreement=enabled_when_L_task_is_enabled" \
        "gamma_margin=$gamma_margin" \
        "selection=intersection (unchanged)" \
        "teacher_and_prompt_ema=unchanged" \
        "trainable_parameters=LayerNorm affine only" \
        > "$run_dir/ablation_config.env"

    echo
    echo "[INFO] ===== $setting_name / $run_id ====="
    echo "[INFO] $description"

    local common_env=(
        "SETTING=$setting_name"
        "ORDER=forward"
        "MODE=tcp"
        "TTA_CLASS_LOSS_WEIGHT=$class_loss_weight"
        "TTA_ALPHA=$alpha"
        "TTA_BETA=$beta"
        "TTA_NO_TASK_AGREEMENT=0"
        "TTA_GAMMA_MARGIN=$gamma_margin"
    )

    if [ "$RUN_CLASSIL" = "1" ]; then
        env "${common_env[@]}" \
            "LOG_DIR=$classil_dir" \
            "TTA_RESULT_CSV=$classil_dir/results.csv" \
            "TTA_EFFICIENCY_JSON=$classil_dir/efficiency.json" \
            bash scripts/test_classIL_tta.sh
    fi

    if [ "$RUN_OTHER_METRICS" = "1" ]; then
        env "${common_env[@]}" \
            "FOLD_START=$FOLD_START" \
            "FOLD_END=$FOLD_END" \
            "PREFIX_WSI_NUM_WORKERS=$PREFIX_WSI_NUM_WORKERS" \
            "LOG_ROOT=$metrics_dir" \
            "OUTPUT_DIR=$metrics_dir/outputs" \
            bash scripts/test_classIL_tta_prefix_other_metrics.sh
    fi
}

for setting_name in "${SETTINGS[@]}"; do
    base_alpha="$(load_best_value "$setting_name" alpha)"
    base_beta="$(load_best_value "$setting_name" beta)"
    base_gamma_margin="$(load_best_value "$setting_name" gamma_margin)"
    base_alpha="${base_alpha:-0.5}"
    base_beta="${base_beta:-1.0}"
    base_gamma_margin="${base_gamma_margin:-0.0}"

    if is_positive "$base_gamma_margin"; then
        run_ablation "$setting_name" "pruning_A1_without_margin" \
            "L_class + alpha L_task + beta R_forget" \
            1.0 "$base_alpha" "$base_beta" 0.0
    else
        echo "[INFO] $setting_name/pruning_A1_without_margin skipped: gamma_margin is already zero in the selected config."
    fi
    run_ablation "$setting_name" "pruning_A2_without_task_and_margin" \
        "L_class + beta R_forget" \
        1.0 0.0 "$base_beta" 0.0
    run_ablation "$setting_name" "pruning_A3_class_only" \
        "L_class" \
        1.0 0.0 0.0 0.0

    run_ablation "$setting_name" "loo_without_class" \
        "alpha L_task + gamma_m L_margin + beta R_forget" \
        0.0 "$base_alpha" "$base_beta" "$base_gamma_margin"
    if is_positive "$base_gamma_margin"; then
        run_ablation "$setting_name" "loo_without_task" \
            "L_class + gamma_m L_margin + beta R_forget" \
            1.0 0.0 "$base_beta" "$base_gamma_margin"
    else
        echo "[INFO] $setting_name/loo_without_task reuses pruning_A2_without_task_and_margin: gamma_margin is zero."
    fi
    run_ablation "$setting_name" "loo_without_rforget" \
        "L_class + alpha L_task + gamma_m L_margin" \
        1.0 "$base_alpha" 0.0 "$base_gamma_margin"
    if is_positive "$base_gamma_margin"; then
        echo "[INFO] $setting_name/loo_without_margin reuses pruning_A1_without_margin: identical objective."
    else
        echo "[INFO] $setting_name/loo_without_margin skipped: gamma_margin is already zero in the selected config."
    fi
done

echo
echo "[INFO] Completed ADAPT-Slide loss ablation: $LOG_BASE"
