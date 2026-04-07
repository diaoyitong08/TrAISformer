#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

DEVICE="${DEVICE:-auto}"
RUN_PREFIX="${RUN_PREFIX:-ct_dma_compare}"

COMMON_ARGS=("$@")

for model in lstm gru; do
  run_name="${RUN_PREFIX}_${model}"
  echo "============================================================"
  echo "Running recurrent baseline: ${model}"
  echo "Run name: ${run_name}"
  echo "Device: ${DEVICE}"
  echo "============================================================"
  python run_sequence_baseline.py \
    --device "${DEVICE}" \
    --model "${model}" \
    --run-name "${run_name}" \
    "${COMMON_ARGS[@]}"
done
