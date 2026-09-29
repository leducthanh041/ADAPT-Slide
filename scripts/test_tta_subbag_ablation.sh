#!/bin/bash
#
# ADAPT-Slide sub-bag-count ablation for forward IND/OOD protocols.
# Sweeps M while retaining the selected setting-specific hyperparameters.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/mmlab_students/storageStudents/nguyenvd/Thanhld/WSI/MergeSlide_TTA_v1}"
cd "$PROJECT_ROOT"

SETTING="${SETTING:-all}"
ORDER="${ORDER:-forward}"
M_VALUES="${M_VALUES:-2 4 12}"
MODES="${MODES:-tcp naive}"
TCP_N_STEPS="${TCP_N_STEPS:-5}"
NAIVE_N_STEPS="${NAIVE_N_STEPS:-5}"
TASKIL_N_STEPS="${TASKIL_N_STEPS:-5}"
LOG_BASE="${LOG_BASE:-logs/ablation_subbags}"
USE_BEST_CONFIG="${USE_BEST_CONFIG:-1}"
RUN_CLASSIL="${RUN_CLASSIL:-1}"
RUN_OTHER_METRICS="${RUN_OTHER_METRICS:-1}"
RUN_TASKIL="${RUN_TASKIL:-1}"
PREFIX_WSI_NUM_WORKERS="${PREFIX_WSI_NUM_WORKERS:-0}"

case "$ORDER" in
    forward) ;;
    *) echo "[ERROR] Sub-bag ablation supports ORDER=forward only, got ORDER=$ORDER" >&2; exit 1 ;;
esac

case "$SETTING" in
    ind) SETTINGS=(ind) ;;
    ood) SETTINGS=(ood) ;;
    all) SETTINGS=(ind ood) ;;
    *) echo "[ERROR] SETTING must be ind, ood, or all; got $SETTING" >&2; exit 1 ;;
esac

for enabled in "$RUN_CLASSIL" "$RUN_OTHER_METRICS" "$RUN_TASKIL"; do
    case "$enabled" in
        0|1) ;;
        *) echo "[ERROR] RUN_* switches must be 0 or 1" >&2; exit 1 ;;
    esac
done

for m in $M_VALUES; do
    if ! [[ "$m" =~ ^[1-9][0-9]*$ ]]; then
        echo "[ERROR] Each M value must be a positive integer; got $m" >&2
        exit 1
    fi
done

for mode_name in $MODES; do
    case "$mode_name" in
        tcp|naive) ;;
        *) echo "[ERROR] MODES accepts only tcp and naive; got $mode_name" >&2; exit 1 ;;
    esac
done

case "$PREFIX_WSI_NUM_WORKERS" in
    ''|*[!0-9]*)
        echo "[ERROR] PREFIX_WSI_NUM_WORKERS must be a non-negative integer" >&2
        exit 1
        ;;
esac

echo "[INFO] ADAPT-Slide sub-bag ablation"
echo "[INFO] settings=${SETTINGS[*]} M_values=$M_VALUES modes=$MODES"
echo "[INFO] TCP n_steps=$TCP_N_STEPS | naive n_steps=$NAIVE_N_STEPS | Task-IL n_steps=$TASKIL_N_STEPS"
echo "[INFO] classil=$RUN_CLASSIL other_metrics=$RUN_OTHER_METRICS taskil=$RUN_TASKIL"
echo "[INFO] log_base=$LOG_BASE prefix_loader_workers=$PREFIX_WSI_NUM_WORKERS"

run_classil() {
    local setting_name="$1"
    local mode_name="$2"
    local m="$3"
    local n_steps="$4"
    local run_dir="$LOG_BASE/${setting_name}_forward/classil/${mode_name}/M_${m}"

    echo
    echo "[INFO] Class-IL setting=$setting_name mode=$mode_name M=$m n_steps=$n_steps"
    SETTING="$setting_name" \
    ORDER=forward \
    MODE="$mode_name" \
    TTA_M="$m" \
    TTA_N_STEPS="$n_steps" \
    LOG_DIR="$run_dir" \
    TTA_RESULT_CSV="$run_dir/results.csv" \
        bash scripts/test_classIL_tta.sh
}

run_other_metrics() {
    local setting_name="$1"
    local mode_name="$2"
    local m="$3"
    local n_steps="$4"
    local run_root="$LOG_BASE/${setting_name}_forward/classil_other_metrics/M_${m}"

    echo
    echo "[INFO] Class-IL prefix metrics setting=$setting_name mode=$mode_name M=$m n_steps=$n_steps"
    SETTING="$setting_name" \
    ORDER=forward \
    MODE="$mode_name" \
    USE_BEST_CONFIG="$USE_BEST_CONFIG" \
    TTA_M="$m" \
    TTA_N_STEPS="$n_steps" \
    LOG_ROOT="$run_root" \
    PREFIX_WSI_NUM_WORKERS="$PREFIX_WSI_NUM_WORKERS" \
        bash scripts/test_classIL_tta_prefix_other_metrics.sh
}

run_taskil() {
    local setting_name="$1"
    local m="$2"
    local run_dir="$LOG_BASE/${setting_name}_forward/taskil/M_${m}"

    echo
    echo "[INFO] Task-IL setting=$setting_name M=$m n_steps=$TASKIL_N_STEPS"
    SETTING="$setting_name" \
    ORDER=forward \
    TTA_M="$m" \
    TTA_N_STEPS="$TASKIL_N_STEPS" \
    LOG_DIR="$run_dir" \
        bash scripts/test_taskIL_tta.sh
}

for setting_name in "${SETTINGS[@]}"; do
    for m in $M_VALUES; do
        if [ "$RUN_CLASSIL" = "1" ]; then
            for mode_name in $MODES; do
                if [ "$mode_name" = "tcp" ]; then
                    run_classil "$setting_name" "$mode_name" "$m" "$TCP_N_STEPS"
                else
                    run_classil "$setting_name" "$mode_name" "$m" "$NAIVE_N_STEPS"
                fi
            done
        fi

        if [ "$RUN_OTHER_METRICS" = "1" ]; then
            for mode_name in $MODES; do
                if [ "$mode_name" = "tcp" ]; then
                    run_other_metrics "$setting_name" "$mode_name" "$m" "$TCP_N_STEPS"
                else
                    run_other_metrics "$setting_name" "$mode_name" "$m" "$NAIVE_N_STEPS"
                fi
            done
        fi

        if [ "$RUN_TASKIL" = "1" ]; then
            run_taskil "$setting_name" "$m"
        fi
    done
done

echo
echo "[INFO] Completed sub-bag ablation"
echo "[INFO] Results: $LOG_BASE"
