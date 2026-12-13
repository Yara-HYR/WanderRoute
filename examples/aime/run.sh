#!/usr/bin/env bash
set -euo pipefail

python -m wanderroute.aime run \
  --dev "${AIME2024_DATA:?Set AIME2024_DATA to a local AIME 2024 file}" \
  --test "${AIME2025_DATA:?Set AIME2025_DATA to a local AIME 2025 file}" \
  --out-dir "${AIME_OUTPUT_DIR:-outputs/aime}" \
  --small-url "${SMALL_URL:-http://localhost:8100/v1}" \
  --large-url "${LARGE_URL:-http://localhost:8101/v1}" \
  --small-model "${SMALL_MODEL:-Qwen3-1.7B}" \
  --large-model "${LARGE_MODEL:-Qwen3-32B}" \
  --seeds 0,1,2,3,4 --target 0.30 \
  --w 32 --c 3 --kappa 0.10 \
  --temperature 0.6 --top-p 0.95 --thinking on --max-tokens 32768 \
  --baselines --small-params 1.7 --large-params 32 \
  "$@"
