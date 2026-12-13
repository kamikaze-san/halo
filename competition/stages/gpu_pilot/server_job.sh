#!/bin/bash
# Server side of the two-job pilot: Halo's vLLM image serving Gemma 4. It shuts itself down when the trainer job stops
# answering (or never shows up), so a lost launcher cannot leave it billing until the timeout.
set -u
MODEL=${MODEL:-google/gemma-4-26B-A4B-it}
TRAINER_URL=${TRAINER_URL:-http://${HF_NETWORK_GROUP_PREFIX:-}trainer:9000/alive}
IMAGE_TOKENS=${IMAGE_TOKENS:-1120}   # must equal image_max_soft_tokens in the training config
GONE_S=${GONE_S:-180}; NEVER_S=${NEVER_S:-900}; POLL_S=${POLL_S:-15}; LOG=${LOG:-/tmp/vllm.log}
export HF_HOME=${HF_HOME:-/tmp/hf} VLLM_SERVER_DEV_MODE=1 PYTHONUNBUFFERED=1
# The older vLLM model runner: in 0.32.0 the V2 runner drops Gemma 4's two-way image attention for any image longer
# than the 1024-token sliding window (ours: about 1100), so the server reads screenshots unlike the trainer
# (RESULTS_halo.md §93, vllm#50539). The image itself sets VLLM_USE_V2_MODEL_RUNNER=1, so it is overwritten here,
# never defaulted; PILOT_V2_RUNNER=1 keeps V2. Value must be 0 or 1.
export VLLM_USE_V2_MODEL_RUNNER=${PILOT_V2_RUNNER:-0}
say() { echo "[$(date -u +%T)] $*"; }

say "SERVER_START VLLM_USE_V2_MODEL_RUNNER=$VLLM_USE_V2_MODEL_RUNNER"
if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,memory.total --format=csv; fi
if [ -n "${VLLM_CMD:-}" ]; then
  $VLLM_CMD > "$LOG" 2>&1 &
else
  # [modal] VLLM_HOST: vLLM's listen address; the default 0.0.0.0 is exactly what vllm serve would
  # use on its own (unchanged on Hugging Face). Modal's i6pn network is IPv6-only, so the Modal
  # launcher passes VLLM_HOST="::" - without it the trainer's http://[i6pn-addr]:8000 is refused.
  vllm serve "$MODEL" --host "${VLLM_HOST:-0.0.0.0}" --port 8000 --dtype auto --gpu-memory-utilization 0.9 --max-model-len 8192 --moe-backend triton \
    --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
    --enable-prefix-caching --mm-processor-kwargs "{\"max_soft_tokens\": $IMAGE_TOKENS}" > "$LOG" 2>&1 &
fi
V=$!
tail -n +1 -F "$LOG" 2>/dev/null | grep --line-buffered -vE "GET /(health|metrics)" &
T=$!
trap 'kill $V $T 2>/dev/null' EXIT
START=$(date +%s); LAST=0; N=0
while kill -0 $V 2>/dev/null; do
  NOW=$(date +%s)
  if [ "$VLLM_USE_V2_MODEL_RUNNER" = 0 ] && grep -q "Using V2 Model Runner" "$LOG" 2>/dev/null; then
    say "SERVER_FAILED vLLM started its V2 runner although VLLM_USE_V2_MODEL_RUNNER=0"; exit 1
  fi
  if python3 -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)" "$TRAINER_URL" >/dev/null 2>&1; then
    LAST=$NOW
  elif [ "$LAST" -gt 0 ] && [ $((NOW - LAST)) -gt "$GONE_S" ]; then
    say "SERVER_EXIT trainer unreachable for $GONE_S s"; exit 0
  elif [ "$LAST" -eq 0 ] && [ $((NOW - START)) -gt "$NEVER_S" ]; then
    say "SERVER_FAILED trainer never appeared within $NEVER_S s"; exit 1
  fi
  N=$((N + 1))
  [ $((N % 4)) -eq 0 ] && say "SERVER_BEAT up=$((NOW - START))s trainer_seen=$([ "$LAST" -gt 0 ] && echo yes || echo no)"
  sleep "$POLL_S"
done
say "SERVER_FAILED the vLLM process ended"
tail -c 6000 "$LOG"
exit 1
