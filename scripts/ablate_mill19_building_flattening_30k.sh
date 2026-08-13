#!/usr/bin/env bash
# =============================================================================
# BlitzGS - Mill-19 building 30k flattening ablation
#
# Default matched experiments:
#   baseline  weight=0,   start=0
#   w10       weight=10,  start=7000
#   w30       weight=30,  start=7000
#   w100      weight=100, start=7000
#   w30_from0      weight=30, start=0
#   w30_from15000  weight=30, start=15000
#
# Usage:
#   bash scripts/ablate_mill19_building_flattening_30k.sh
#   EXPERIMENTS=w10,w30 RUN_RENDER=0 RUN_METRICS=0 \
#       bash scripts/ablate_mill19_building_flattening_30k.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_SCRIPT="${SCRIPT_DIR}/train_mill19_building.sh"
FLAT_SCRIPT="${SCRIPT_DIR}/train_mill19_building_flat.sh"

MAX_ITERS=30000
FLAT_START_ITER="${FLAT_START_ITER:-7000}"
EXPERIMENTS="${EXPERIMENTS:-baseline,w10,w30,w100,w30_from0,w30_from15000}"
RUN_LABEL_PREFIX="${RUN_LABEL_PREFIX:-building_30k_ablation}"

run_experiment() {
    local experiment="$1"
    local run_label
    local experiment_script
    local weight
    local start_iter

    case "${experiment}" in
        baseline)
            experiment_script="${BASELINE_SCRIPT}"
            run_label="${RUN_LABEL_PREFIX}_baseline_no_flat"
            weight="0.0"
            start_iter="0"
            ;;
        w10)
            experiment_script="${FLAT_SCRIPT}"
            run_label="${RUN_LABEL_PREFIX}_flat_w10_from${FLAT_START_ITER}"
            weight="10.0"
            start_iter="${FLAT_START_ITER}"
            ;;
        w30)
            experiment_script="${FLAT_SCRIPT}"
            run_label="${RUN_LABEL_PREFIX}_flat_w30_from${FLAT_START_ITER}"
            weight="30.0"
            start_iter="${FLAT_START_ITER}"
            ;;
        w100)
            experiment_script="${FLAT_SCRIPT}"
            run_label="${RUN_LABEL_PREFIX}_flat_w100_from${FLAT_START_ITER}"
            weight="100.0"
            start_iter="${FLAT_START_ITER}"
            ;;
        w30_from0)
            experiment_script="${FLAT_SCRIPT}"
            run_label="${RUN_LABEL_PREFIX}_flat_w30_from0"
            weight="30.0"
            start_iter="0"
            ;;
        w30_from15000)
            experiment_script="${FLAT_SCRIPT}"
            run_label="${RUN_LABEL_PREFIX}_flat_w30_from15000"
            weight="30.0"
            start_iter="15000"
            ;;
        *)
            echo "[ERROR] unknown experiment '${experiment}'" >&2
            echo "[ERROR] valid names: baseline,w10,w30,w100,w30_from0,w30_from15000" >&2
            exit 1
            ;;
    esac

    echo "============================================================"
    echo " 30k flattening ablation: ${experiment}"
    echo " Run label:               ${run_label}"
    echo " Scale loss weight:       ${weight}"
    echo " Scale loss from:         ${start_iter}"
    echo "============================================================"

    RUN_LABEL="${run_label}" \
    MAX_ITERS="${MAX_ITERS}" \
    SCALE_LOSS_WEIGHT="${weight}" \
    SCALE_LOSS_FROM_ITER="${start_iter}" \
    FLAT_SCALE_LOSS_WEIGHT="${weight}" \
    FLAT_SCALE_LOSS_FROM_ITER="${start_iter}" \
        bash "${experiment_script}"
}

IFS=',' read -r -a experiment_list <<< "${EXPERIMENTS}"
if (( ${#experiment_list[@]} == 0 )); then
    echo "[ERROR] EXPERIMENTS must not be empty" >&2
    exit 1
fi

for experiment in "${experiment_list[@]}"; do
    run_experiment "${experiment}"
done

echo "[ABLATION DONE] experiments=${EXPERIMENTS}"
