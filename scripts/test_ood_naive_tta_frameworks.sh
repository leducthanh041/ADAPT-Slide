#!/bin/bash
# OOD naive Class-IL framework baselines with a fixed five-step budget.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/mmlab_students/storageStudents/nguyenvd/Thanhld/WSI/MergeSlide_TTA_v1}"
USER_NAME="${USER:-thanhld}"
PROJECT_NAME="$(basename "$PROJECT_ROOT")"
export MERGESLIDE_LOCAL_ROOT="${MERGESLIDE_LOCAL_ROOT:-/docker/data/$USER_NAME/$PROJECT_NAME}"
PYTHON_BIN="${PYTHON_BIN:-/mmlab_students/storageStudents/nguyenvd/anaconda3/envs/mergePre/bin/python3.10}"
FRAMEWORKS="${FRAMEWORKS:-tent shot eata mean_teacher cotta}"
LOG_ROOT="${LOG_ROOT:-logs/ablation_tta_frameworks/ood_forward}"
CONFIG="${CONFIG:-configs/default_ood_eval_num_workers0.yaml}"
SAVE_DIR="${SAVE_DIR:-./checkpoints_ood/finetuned}"
MERGE_MODEL_PATH="${MERGE_MODEL_PATH:-./checkpoints_ood/merged}"
TTA_M="${TTA_M:-8}"
TTA_K_SUB="${TTA_K_SUB:-300}"
TTA_N_STEPS="${TTA_N_STEPS:-5}"
TTA_LR="${TTA_LR:-1e-4}"
EATA_ENTROPY_RATIO="${EATA_ENTROPY_RATIO:-0.4}"
EATA_D_MARGIN="${EATA_D_MARGIN:-0.05}"
EATA_FISHER_ALPHA="${EATA_FISHER_ALPHA:-2000.0}"
EATA_FISHER_MAX_SLIDES_PER_TASK="${EATA_FISHER_MAX_SLIDES_PER_TASK:-0}"
EMA_ALPHA="${EMA_ALPHA:-0.999}"
COTTA_ANCHOR_THRESHOLD="${COTTA_ANCHOR_THRESHOLD:-0.1}"
COTTA_AUG_VIEWS="${COTTA_AUG_VIEWS:-32}"
COTTA_RESTORE_PROB="${COTTA_RESTORE_PROB:-0.001}"
FEATURE_NOISE_STD="${FEATURE_NOISE_STD:-0.005}"
FOLD_START="${FOLD_START:-0}"
FOLD_END="${FOLD_END:--1}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}"
RUN_PREFIX_METRICS="${RUN_PREFIX_METRICS:-1}"
RUN_TASKIL="${RUN_TASKIL:-1}"

cd "$PROJECT_ROOT"
mkdir -p "$MERGESLIDE_LOCAL_ROOT/logs" "$MERGESLIDE_LOCAL_ROOT/tmp"
export TMPDIR="${TMPDIR:-$MERGESLIDE_LOCAL_ROOT/tmp}"
export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"

for framework in $FRAMEWORKS; do
    case "$framework" in tent|shot|eata|mean_teacher|cotta|no_tta) ;; *)
        echo "[ERROR] Unsupported framework: $framework" >&2; exit 2;; esac
    out_dir="$LOG_ROOT/$framework"
    mkdir -p "$out_dir"
    result_log="$out_dir/result.log"
    error_log="$out_dir/error.log"
    cmd=("$PYTHON_BIN" -u test_classIL_tta_frameworks.py
        --config "$CONFIG"
        --save_dir "$SAVE_DIR"
        --merge_model_path "$MERGE_MODEL_PATH"
        --framework "$framework"
        --M "$TTA_M" --K_sub "$TTA_K_SUB" --n_steps "$TTA_N_STEPS" --lr "$TTA_LR"
        --eata_entropy_ratio "$EATA_ENTROPY_RATIO" --eata_d_margin "$EATA_D_MARGIN"
        --eata_fisher_alpha "$EATA_FISHER_ALPHA"
        --eata_fisher_max_slides_per_task "$EATA_FISHER_MAX_SLIDES_PER_TASK"
        --ema_alpha "$EMA_ALPHA" --cotta_anchor_threshold "$COTTA_ANCHOR_THRESHOLD"
        --cotta_aug_views "$COTTA_AUG_VIEWS" --cotta_restore_prob "$COTTA_RESTORE_PROB"
        --feature_noise_std "$FEATURE_NOISE_STD"
        --fold_start "$FOLD_START" --fold_end "$FOLD_END"
        --result_csv "$out_dir/results.csv" --efficiency_json "$out_dir/summary.json")
    if [ "$LOCAL_FILES_ONLY" = "1" ]; then
        cmd+=(--local_files_only)
    fi
    printf '[INFO] %q ' "${cmd[@]}" | tee "$result_log"
    printf '\n' | tee -a "$result_log"
    "${cmd[@]}" >> "$result_log" 2> "$error_log"
    if [ "$RUN_PREFIX_METRICS" = "1" ]; then
        prefix_dir="$out_dir/classil_continual"
        "$PYTHON_BIN" -u test_classIL_tta_prefix_other_metrics.py \
            --config "$CONFIG" --save_dir "$SAVE_DIR" --merge_model_path "$MERGE_MODEL_PATH" \
            --output_dir "$prefix_dir" --mode naive --framework "$framework" \
            --M "$TTA_M" --K_sub "$TTA_K_SUB" --n_steps "$TTA_N_STEPS" --lr "$TTA_LR" \
            --eata_entropy_ratio "$EATA_ENTROPY_RATIO" --eata_d_margin "$EATA_D_MARGIN" \
            --eata_fisher_alpha "$EATA_FISHER_ALPHA" \
            --eata_fisher_max_slides_per_task "$EATA_FISHER_MAX_SLIDES_PER_TASK" \
            --ema_alpha "$EMA_ALPHA" --cotta_anchor_threshold "$COTTA_ANCHOR_THRESHOLD" \
            --cotta_aug_views "$COTTA_AUG_VIEWS" --cotta_restore_prob "$COTTA_RESTORE_PROB" \
            --feature_noise_std "$FEATURE_NOISE_STD" --fold_start "$FOLD_START" --fold_end "$FOLD_END" \
            >> "$result_log" 2>> "$error_log"
    fi
    if [ "$RUN_TASKIL" = "1" ]; then
        "$PYTHON_BIN" -u test_taskIL_tta.py \
            --config "$CONFIG" --save_dir "$SAVE_DIR" --merge_model_path "$MERGE_MODEL_PATH" \
            --framework "$framework" --M "$TTA_M" --K_sub "$TTA_K_SUB" \
            --n_steps "$TTA_N_STEPS" --lr "$TTA_LR" \
            --eata_entropy_ratio "$EATA_ENTROPY_RATIO" --eata_d_margin "$EATA_D_MARGIN" \
            --eata_fisher_alpha "$EATA_FISHER_ALPHA" \
            --eata_fisher_max_slides_per_task "$EATA_FISHER_MAX_SLIDES_PER_TASK" \
            --ema_alpha "$EMA_ALPHA" \
            --cotta_anchor_threshold "$COTTA_ANCHOR_THRESHOLD" --cotta_aug_views "$COTTA_AUG_VIEWS" \
            --cotta_restore_prob "$COTTA_RESTORE_PROB" --feature_noise_std "$FEATURE_NOISE_STD" \
            --fold_start "$FOLD_START" --fold_end "$FOLD_END" \
            --result_csv "$out_dir/taskil_results.csv" \
            --efficiency_json "$out_dir/taskil_summary.json" \
            $( [ "$LOCAL_FILES_ONLY" = "1" ] && printf '%s' '--local_files_only' ) \
            >> "$result_log" 2>> "$error_log"
    fi
done
