#!/usr/bin/env bash
# Draft single-command eval wrapper for competition/reproduce_eval.sh (DO NOT EDIT LIVE SCRIPTS).
# Evaluates a served model (base or fine-tuned) on the public HF eval split with strict screen_step grading.
# Usage:
#   BASE_URL=http://localhost:8000/v1 MODEL=google/gemma-4-26B-A4B-it bash competition/reproduce_eval.sh
#   (or pass --model <served-model> --base_url <url> --num_samples 3)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${CONFIG:-competition/configs/gemma4-26b-a4b-screen-step-lora-ep1.yaml}"
DATASET_ID="${DATASET_ID:-kamikaze-san/halo-screen-steps-v8}"   # default config, split test = test_human
SPLIT="${SPLIT:-test}"
BASE_URL="${BASE_URL:-http://localhost:8000/v1}"
MODEL="${MODEL:-google/gemma-4-26B-A4B-it}"
NUM_SAMPLES="${NUM_SAMPLES:-3}"
TEMPERATURE="${TEMPERATURE:-1.0}"
OUT_DIR="${OUT_DIR:-${HALO_SCRATCH:-/tmp}/halo-screen-step-eval}"
mkdir -p "$OUT_DIR"

# Note: eval_env.py does NOT accept a --seed CLI flag as shipped; if judges pass --seed N,
# either handle/strip it here or add --seed support to eval_env.py if stochastic seeding is needed.
exec python3 scripts/environments/inference/eval_env.py \
  --env_type screen_step \
  --training_config "$CONFIG" \
  --env_kwargs '{"click_tolerance_px": 0, "text_match": "exact"}' \
  --dataset "$DATASET_ID" \
  --split "$SPLIT" \
  --context_fields screenshot_b64 \
  --group_by action_type \
  --id_field id \
  --base_url "$BASE_URL" \
  --model "$MODEL" \
  --temperature "$TEMPERATURE" \
  --max_tokens 600 \
  --num_examples 0 \
  --num_samples "$NUM_SAMPLES" \
  --max_workers 16 \
  --output_path "$OUT_DIR/eval_results.json" \
  "$@"
