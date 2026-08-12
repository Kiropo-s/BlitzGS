#!/usr/bin/env bash
# =============================================================================
# BlitzGS - canonical dataset train/render/evaluate template
#
# Defaults target the dataset-toolkit Mill-19 building output.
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
DATASET_ROOT="${DATASET_ROOT:-/data1/jzy/Projects/datasets/processed/Mill_19/${DATASET_NAME}}"
TRAIN_SPLIT="${TRAIN_SPLIT:-train}"
EVAL_SPLIT="${EVAL_SPLIT:-val}"

MAX_ITERS="${MAX_ITERS:-100000}"
if (( MAX_ITERS % 1000 == 0 )); then
    ITERATION_LABEL="$((MAX_ITERS / 1000))k"
else
    ITERATION_LABEL="${MAX_ITERS}"
fi
RUN_LABEL="${RUN_LABEL:-${DATASET_NAME}_${ITERATION_LABEL}_new}"
MODEL_PATH="${MODEL_PATH:-${PROJECT_DIR}/output/${RUN_LABEL}}"
BASELINE_PATH="${BASELINE_PATH:-${PROJECT_DIR}/output/${DATASET_NAME}_${ITERATION_LABEL}_old}"
LOG_ROOT="${LOG_ROOT:-${PROJECT_DIR}/logs}"
TRAIN_LOG="${LOG_ROOT}/${RUN_LABEL}_train.log"
RENDER_LOG="${LOG_ROOT}/${RUN_LABEL}_${EVAL_SPLIT}_render.log"
METRICS_LOG="${LOG_ROOT}/${RUN_LABEL}_${EVAL_SPLIT}_metrics.log"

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

require_dir "${DATASET_ROOT}"
if [[ ! -f "${DATASET_ROOT}/dataset.json" ]]; then
    echo "[ERROR] canonical dataset manifest not found: ${DATASET_ROOT}/dataset.json" >&2
    exit 1
fi

if [[ "${RUN_TRAIN}" == "1" && -d "${MODEL_PATH}" ]] && find "${MODEL_PATH}" -mindepth 1 -print -quit | grep -q .; then
    echo "[ERROR] model output is not empty: ${MODEL_PATH}" >&2
    echo "[ERROR] choose a new RUN_LABEL or MODEL_PATH; existing results are never overwritten" >&2
    exit 1
fi

echo "============================================================"
echo " BlitzGS train/render/evaluate"
echo "============================================================"
echo " Dataset:          ${DATASET_NAME}"
echo " Scene root:       ${DATASET_ROOT}"
echo " Train split:      ${TRAIN_SPLIT}"
echo " Eval split:       ${EVAL_SPLIT}"
echo " Model output:     ${MODEL_PATH}"
echo " Baseline:         ${BASELINE_PATH}"
echo " GPUs:             ${NPROC}"
echo " Iterations:       ${MAX_ITERS}"
echo " Batch size:       ${BATCH_SIZE}"
echo " Resolution:       ${RESOLUTION}"
echo " Stages:           train=${RUN_TRAIN} render=${RUN_RENDER} metrics=${RUN_METRICS}"
echo "============================================================"

COMMON_ENV=(
    "NCCL_ASYNC_ERROR_HANDLING=1"
    "PYTHONUNBUFFERED=1"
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
            --source_path "${DATASET_ROOT}" \
            --split "${TRAIN_SPLIT}" \
            --model_path "${MODEL_PATH}" \
            --resolution "${RESOLUTION}" \
            --iterations "${MAX_ITERS}" \
            --test_iterations 999999 \
            --densify_until_iter 20000 \
            --densification_interval 500 \
            --simp_iteration1 15000 \
            --simp_iteration2 40000 \
            --imp_metric outdoor \
            2>&1 | tee "${TRAIN_LOG}"; then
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
            --source_path "${DATASET_ROOT}" \
            --split "${EVAL_SPLIT}" \
            --resolution "${RESOLUTION}" \
            --bsz "${BATCH_SIZE}" \
            --iteration "${RENDER_ITERATION}" \
            --skip_train \
            --eval \
            2>&1 | tee "${RENDER_LOG}"; then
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
    if python -u metrics.py \
        --model_paths "${MODEL_PATH}" \
        --mode test \
        --num_gpus "${METRIC_GPUS}" \
        2>&1 | tee "${METRICS_LOG}"; then
        echo "[METRICS OK] results=${MODEL_PATH}/results_test.json"
    else
        echo "[METRICS FAILED] see ${METRICS_LOG}" >&2
        exit 1
    fi

    if [[ -f "${BASELINE_PATH}/results_test.json" ]]; then
        python - "${BASELINE_PATH}/results_test.json" "${MODEL_PATH}/results_test.json" <<'PY'
import json
import sys

baseline_path, candidate_path = sys.argv[1:]
with open(baseline_path, encoding="utf-8") as handle:
    baseline = next(iter(json.load(handle).values()))
with open(candidate_path, encoding="utf-8") as handle:
    candidate = next(iter(json.load(handle).values()))

print("[COMPARE] candidate - baseline")
for metric in ("PSNR", "SSIM", "LPIPS"):
    old = float(baseline[metric])
    new = float(candidate[metric])
    print(f"[COMPARE] {metric}: old={old:.7f} new={new:.7f} delta={new - old:+.7f}")
PY
    else
        echo "[COMPARE] baseline results not found: ${BASELINE_PATH}/results_test.json"
    fi
fi

echo "[DONE] model=${MODEL_PATH}"
