#!/usr/bin/env bash
# =============================================================================
# BlitzGS - COLMAP dataset train/render/evaluate template
#
# Defaults target Mill_19/building-pixsfm. Override paths and stages with env:
#
#   bash scripts/train_mill19_building.sh
#   DATASET_NAME=rubble bash scripts/train_mill19_building.sh
#   MAX_ITERS=30000 NPROC_PER_NODE=2 bash scripts/train_mill19_building.sh
#   RUN_TRAIN=0 RUN_RENDER=1 RUN_METRICS=1 bash scripts/train_mill19_building.sh
#   DEBUG_CUDA=1 bash scripts/train_mill19_building.sh
# =============================================================================

set -euo pipefail

# -----------------------------------------------------------------------------
# Environment
# -----------------------------------------------------------------------------
CONDA_BASE="${CONDA_BASE:-/data1/jzy/miniconda3}"
CONDA_ENV="${CONDA_ENV:-blitzgs}"
source "${CONDA_BASE}/etc/profile.d/conda.sh"

# Conda activation scripts may reference unset variables.
set +u
conda activate "${CONDA_ENV}"
set -u

echo "[ENV] conda=${CONDA_ENV} python=$(command -v python)"

# -----------------------------------------------------------------------------
# Paths and dataset contract
# -----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
cd "${PROJECT_DIR}"

DATASET_NAME="${DATASET_NAME:-building}"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_DIR}/data/Mill_19/${DATASET_NAME}-pixsfm}"
TRAIN_SPLIT="${TRAIN_SPLIT:-train}"
EVAL_SPLIT="${EVAL_SPLIT:-val}"
IMAGES_DIR="${IMAGES_DIR:-rgbs}"

TRAIN_PATH="${DATASET_ROOT}/${TRAIN_SPLIT}"
EVAL_PATH="${DATASET_ROOT}/${EVAL_SPLIT}"

MAX_ITERS="${MAX_ITERS:-100000}"
if (( MAX_ITERS % 1000 == 0 )); then
    ITERATION_LABEL="$((MAX_ITERS / 1000))k"
else
    ITERATION_LABEL="${MAX_ITERS}"
fi
MODEL_PATH="${MODEL_PATH:-${PROJECT_DIR}/output/${DATASET_NAME}_${ITERATION_LABEL}}"
LOG_ROOT="${LOG_ROOT:-${PROJECT_DIR}/logs}"
TRAIN_LOG="${LOG_ROOT}/${DATASET_NAME}_train.log"
RENDER_LOG="${LOG_ROOT}/${DATASET_NAME}_${EVAL_SPLIT}_render.log"
METRICS_LOG="${LOG_ROOT}/${DATASET_NAME}_${EVAL_SPLIT}_metrics.log"

# -----------------------------------------------------------------------------
# Runtime controls
# -----------------------------------------------------------------------------
NPROC="${NPROC_PER_NODE:-4}"
METRIC_GPUS="${METRIC_GPUS:-${NPROC}}"
BATCH_SIZE="${BATCH_SIZE:-4}"
RESOLUTION="${RESOLUTION:-4}"
RENDER_ITERATION="${RENDER_ITERATION:-${MAX_ITERS}}"

RUN_TRAIN="${RUN_TRAIN:-1}"
RUN_RENDER="${RUN_RENDER:-1}"
RUN_METRICS="${RUN_METRICS:-1}"
DEBUG_CUDA="${DEBUG_CUDA:-0}"

for flag_name in RUN_TRAIN RUN_RENDER RUN_METRICS DEBUG_CUDA; do
    flag_value="${!flag_name}"
    if [[ "${flag_value}" != "0" && "${flag_value}" != "1" ]]; then
        echo "[ERROR] ${flag_name} must be 0 or 1, got '${flag_value}'" >&2
        exit 1
    fi
done

mkdir -p "${LOG_ROOT}" "$(dirname "${MODEL_PATH}")"

require_dir() {
    local path="$1"
    if [[ ! -d "${path}" ]]; then
        echo "[ERROR] required directory not found: ${path}" >&2
        exit 1
    fi
}

check_colmap_split() {
    local split_path="$1"
    require_dir "${split_path}/${IMAGES_DIR}"
    require_dir "${split_path}/sparse/0"
}

if [[ "${RUN_TRAIN}" == "1" ]]; then
    check_colmap_split "${TRAIN_PATH}"
fi
if [[ "${RUN_RENDER}" == "1" ]]; then
    check_colmap_split "${EVAL_PATH}"
fi

echo "============================================================"
echo " BlitzGS train/render/evaluate"
echo "============================================================"
echo " Dataset:          ${DATASET_NAME}"
echo " Train source:     ${TRAIN_PATH}"
echo " Eval source:      ${EVAL_PATH}"
echo " Images directory: ${IMAGES_DIR}"
echo " Model output:     ${MODEL_PATH}"
echo " GPUs:             ${NPROC}"
echo " Iterations:       ${MAX_ITERS}"
echo " Batch size:       ${BATCH_SIZE}"
echo " Resolution:       ${RESOLUTION}"
echo " Stages:           train=${RUN_TRAIN} render=${RUN_RENDER} metrics=${RUN_METRICS}"
echo "============================================================"

COMMON_ENV=(
    "NCCL_ASYNC_ERROR_HANDLING=1"
    "TORCH_SHOW_CPP_STACKTRACES=1"
)
if [[ "${DEBUG_CUDA}" == "1" ]]; then
    COMMON_ENV+=("CUDA_LAUNCH_BLOCKING=1" "BLITZGS_FINITE_CHECK=1")
    echo "[DEBUG] CUDA launch blocking and finite checks enabled"
fi

# -----------------------------------------------------------------------------
# Train: the complete train split is used for optimization.
# -----------------------------------------------------------------------------
if [[ "${RUN_TRAIN}" == "1" ]]; then
    echo "[TRAIN] start $(date --iso-8601=seconds)"
    if env "${COMMON_ENV[@]}" \
        torchrun --standalone --nnodes=1 --nproc-per-node="${NPROC}" train.py \
            --bsz "${BATCH_SIZE}" \
            --source_path "${TRAIN_PATH}" \
            --model_path "${MODEL_PATH}" \
            --images "${IMAGES_DIR}" \
            --dataset_type colmap \
            --split_strategy all \
            --resolution "${RESOLUTION}" \
            --iterations "${MAX_ITERS}" \
            --test_iterations 999999 \
            --densify_until_iter 20000 \
            --densification_interval 500 \
            --simp_iteration1 15000 \
            --simp_iteration2 40000 \
            --imp_metric outdoor \
            > "${TRAIN_LOG}" 2>&1; then
        echo "[TRAIN OK] finish $(date --iso-8601=seconds)"
    else
        echo "[TRAIN FAILED] see ${TRAIN_LOG}" >&2
        exit 1
    fi
fi

# -----------------------------------------------------------------------------
# Render: load the independent eval split and render it into MODEL_PATH/test.
# Set RENDER_ITERATION=-1 to select the latest saved iteration instead.
# -----------------------------------------------------------------------------
if [[ "${RUN_RENDER}" == "1" ]]; then
    require_dir "${MODEL_PATH}/point_cloud"
    echo "[RENDER] split=${EVAL_SPLIT} start $(date --iso-8601=seconds)"
    if env "${COMMON_ENV[@]}" \
        torchrun --standalone --nnodes=1 --nproc-per-node="${NPROC}" render_c.py \
            --model_path "${MODEL_PATH}" \
            --source_path "${EVAL_PATH}" \
            --images "${IMAGES_DIR}" \
            --dataset_type colmap \
            --split_strategy all \
            --resolution "${RESOLUTION}" \
            --bsz "${BATCH_SIZE}" \
            --iteration "${RENDER_ITERATION}" \
            --skip_train \
            --eval \
            > "${RENDER_LOG}" 2>&1; then
        echo "[RENDER OK] output=${MODEL_PATH}/test"
    else
        echo "[RENDER FAILED] see ${RENDER_LOG}" >&2
        exit 1
    fi
fi

# -----------------------------------------------------------------------------
# Metrics: render_c always names the rendered evaluation mode "test".
# -----------------------------------------------------------------------------
if [[ "${RUN_METRICS}" == "1" ]]; then
    require_dir "${MODEL_PATH}/test"
    echo "[METRICS] start $(date --iso-8601=seconds)"
    if python metrics.py \
        --model_paths "${MODEL_PATH}" \
        --mode test \
        --num_gpus "${METRIC_GPUS}" \
        > "${METRICS_LOG}" 2>&1; then
        echo "[METRICS OK] results=${MODEL_PATH}/results_test.json"
    else
        echo "[METRICS FAILED] see ${METRICS_LOG}" >&2
        exit 1
    fi
fi

echo "[DONE] model=${MODEL_PATH}"
