#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

DEVICE="${DEVICE:-auto}"
RUN_PREFIX="${RUN_PREFIX:-paper_ablation}"

COMMON_ARGS=("$@")

ABLATIONS=(
  full
  standard_transformer
  mlp_embedding
  regression_loss
)

for ablation in "${ABLATIONS[@]}"; do
  run_name="${RUN_PREFIX}_${ablation}"
  echo "============================================================"
  echo "Running ablation: ${ablation}"
  echo "Run name: ${run_name}"
  echo "Device: ${DEVICE}"
  echo "============================================================"
  python trAISformer.py \
    --device "${DEVICE}" \
    --ablation "${ablation}" \
    --run-name "${run_name}" \
    "${COMMON_ARGS[@]}"
done
