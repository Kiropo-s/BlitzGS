#!/usr/bin/env bash
# =============================================================================
# BlitzGS - Mill-19 building flattened Gaussian experiment
#
# This is the plane-oriented Gaussian variant. It reuses the original
# Mill-19 building workflow and enables the PGSR-style minimum-scale loss.
#
#   bash scripts/train_mill19_building_flat.sh
#   MAX_ITERS=30000 NPROC_PER_NODE=2 \
#       bash scripts/train_mill19_building_flat.sh
#   FLAT_SCALE_LOSS_WEIGHT=30 FLAT_SCALE_LOSS_FROM_ITER=7000 \
#       bash scripts/train_mill19_building_flat.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MAX_ITERS="${MAX_ITERS:-100000}"
if (( MAX_ITERS % 1000 == 0 )); then
    ITERATION_LABEL="$((MAX_ITERS / 1000))k"
else
    ITERATION_LABEL="${MAX_ITERS}"
fi

export SCALE_LOSS_WEIGHT="${FLAT_SCALE_LOSS_WEIGHT:-30.0}"
export SCALE_LOSS_FROM_ITER="${FLAT_SCALE_LOSS_FROM_ITER:-7000}"
export RUN_LABEL="${RUN_LABEL:-building_${ITERATION_LABEL}_flat_w${SCALE_LOSS_WEIGHT}_from${SCALE_LOSS_FROM_ITER}}"

exec bash "${SCRIPT_DIR}/train_mill19_building.sh" "$@"
