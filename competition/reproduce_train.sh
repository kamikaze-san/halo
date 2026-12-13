#!/usr/bin/env bash
# Draft single-command training reproduction wrapper for competition/reproduce_train.sh (DO NOT EDIT LIVE SCRIPTS).
# Runs on a single 2-GPU node with Docker (Halo's docker-compose.vllm.yml) OR against an already-running
# vLLM server when VLLM_URL is provided.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${CONFIG:-competition/configs/gemma4-26b-a4b-screen-replay-lora-ep1.yaml}"
DATASET_ID="${DATASET_ID:-kamikaze-san/halo-screen-steps-v8}"
OUT_DIR="${OUT_DIR:-${HALO_SCRATCH:-/tmp}/halo-screen-step-out}"
mkdir -p "$OUT_DIR"

export HALO_FLEX_SLIDING="${HALO_FLEX_SLIDING:-0}"

# Mode 1: Inside an already-provisioned trainer container pointing at a running vLLM server
if [ -n "${VLLM_URL:-}" ] || curl -sf -m 2 "http://localhost:8000/health" >/dev/null 2>&1; then
  SERVER="${VLLM_URL:-http://localhost:8000}"
  exec torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py "$CONFIG" \
    --dataset="$DATASET_ID" \
    --rollout_server_configs="[{\"url\": \"$SERVER\", \"group_port\": 51216}]" \
    --output_dir="$OUT_DIR" \
    --report_to=none
fi

# Mode 2: On a 2-GPU host with Docker + Halo images (reuses upstream docker-compose.vllm.yml)
export HALO_SCRATCH="${HALO_SCRATCH:-/tmp/halo-scratch}"
mkdir -p "$HALO_SCRATCH"
export VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
export TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:blackwell-1.3.0}"
export VLLM_MODEL="${VLLM_MODEL:-google/gemma-4-26B-A4B-it}"
export VLLM_CUDA_DEVICES="${VLLM_CUDA_DEVICES:-1}"
export TRAINER_CUDA_DEVICES="${TRAINER_CUDA_DEVICES:-0}"
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-0}"
export VLLM_TOOL_CALLING_FLAGS=""
export VLLM_EXTRA_ARGS='--max-model-len 8192 --mm-processor-kwargs {"max_soft_tokens":1120}'

cleanup() { docker compose -f docker-compose.vllm.yml down >/dev/null 2>&1 || true; }
trap cleanup EXIT

docker compose -f docker-compose.vllm.yml up -d vllm-server
docker compose -f docker-compose.vllm.yml run --rm --no-deps \
  -e HALO_FLEX_SLIDING=0 \
  training \
  torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py "$CONFIG" \
    --dataset="$DATASET_ID" \
    --output_dir="$OUT_DIR" \
    --report_to=none
