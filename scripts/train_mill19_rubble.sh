#!/usr/bin/env bash
# =============================================================================
# BlitzGS - Mill-19 rubble train/render/evaluate
#
#   bash scripts/train_mill19_rubble.sh
#   MAX_ITERS=30000 NPROC_PER_NODE=2 bash scripts/train_mill19_rubble.sh
#   RUN_TRAIN=0 RUN_RENDER=1 RUN_METRICS=1 \
#       MODEL_PATH=/path/to/model bash scripts/train_mill19_rubble.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Keep rubble-specific paths here while sharing the validated Mill-19 training
# parameters and train/render/metrics workflow with the building script.
export DATASET_NAME="${DATASET_NAME:-rubble}"
export DATASET_ROOT="${DATASET_ROOT:-/data1/jzy/Projects/datasets/processed/Mill_19/rubble}"

exec bash "${SCRIPT_DIR}/train_mill19_building.sh" "$@"
