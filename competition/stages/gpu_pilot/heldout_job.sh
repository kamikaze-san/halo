#!/bin/bash
# Runs in a Hugging Face job on the Halo image (vLLM inside): serve bf16 Gemma 4 26B-A4B with three UNMERGED LoRA adapters
# (a685 = whole2:685, x125 = warmx1b:125 attention+MLP, z50 = warmz10:50) and score the 51 held-out episodes against it with
# local_eval/score_endpoint.py. No secrets in this job. Every failure ends it with HELDOUT_FAILED; results go to the bucket
# as soon as they exist (heldout/out/*).
set -u -o pipefail
BUCKET=${BUCKET:-/bucket}; W=${W_DIR:-/work}; JOB_BUDGET_S=${JOB_BUDGET_S:-3000}; PORT=8000
JOB_START=$(date +%s)
say() { echo "[$(date -u +%T)] $*"; }
left() { echo $(( JOB_BUDGET_S - ($(date +%s) - JOB_START) )); }
die() { say "HELDOUT_FAILED $*"; [ -f $W/vllm.log ] && { say "--- vllm log tail"; tail -40 $W/vllm.log; }; exit 1; }
mkdir -p "$W" "$BUCKET/heldout/out" && export W HOME=$W PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
say "HELDOUT_START cores=$(nproc) mem_gb=$(free -g | awk '/Mem:/{print $2}') python=$(python3 --version 2>&1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || die "no GPU"
[ -s "$BUCKET/heldout/bundle.tgz" ] || die "no bundle in the bucket"
tar xzf "$BUCKET/heldout/bundle.tgz" -C "$W" || die "unpack"
python3 - <<'P' || { say "installing pandas pyarrow pillow"; python3 -m pip install -q pandas pyarrow pillow > $W/pip.log 2>&1 || { tail -5 $W/pip.log; die "pip"; }; }
import pandas, pyarrow, PIL
P
say "vllm $(python3 -c 'import vllm;print(vllm.__version__)' 2>&1 | tail -1)"
VD=$(python3 -c 'import vllm,os;print(os.path.dirname(vllm.__file__))' 2>/dev/null | tail -1)
say "disk: $(df -h $W | tail -1 | awk '{print $4" free"}'); vllm dir $VD"
grep -rl "SupportsLoRA" "$VD/model_executor/models/"gemma4*.py > $W/lora_models.txt 2>/dev/null
say "gemma4 model files declaring SupportsLoRA: $(wc -l < $W/lora_models.txt)"
[ -s $W/lora_models.txt ] || say "WARNING: no gemma4 model file declares SupportsLoRA here; vllm startup will say if LoRA really fails"
say "downloading base weights"
if [ -n "${TEST_SKIP_DOWNLOAD:-}" ]; then say "TEST: skipping weights download"; sleep 1 > /dev/null & else
python3 - > $W/dl.log 2>&1 <<'P' &
import os
from huggingface_hub import snapshot_download
p = snapshot_download("google/gemma-4-26B-A4B-it", local_dir=os.environ["W"] + "/model", allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "tokenizer*"])
print("weights at", p)
P
fi
DP=$!
while kill -0 $DP 2>/dev/null; do say "downloading: $(du -sm $W/model 2>/dev/null | cut -f1) MB so far"; [ "$(left)" -gt 900 ] || die "download too slow, $(left) s left"; sleep 30; done
wait $DP || { tail -5 $W/dl.log; die "weights download"; }
say "WEIGHTS_DONE after $(( $(date +%s) - JOB_START )) s"
cd $W
export VLLM_USE_V2_MODEL_RUNNER=0  # as the Halo server: V1 runner for Gemma 4 two-way image attention
nohup ${VLLM_BIN:-vllm} serve $W/model --served-model-name google/gemma-4-26B-A4B-it --port $PORT --dtype auto --moe-backend triton \
  --enable-lora --max-lora-rank 16 --max-loras 3 \
  --lora-modules a685=$W/adapters/a685 z50=$W/adapters/z50 x125=$W/adapters/x125 \
  --max-model-len 8192 --max-num-seqs 8 --limit-mm-per-prompt '{"image":1}' \
  --mm-processor-kwargs '{"max_soft_tokens":1120}' --gpu-memory-utilization 0.9 --enable-prefix-caching > $W/vllm.log 2>&1 &
VP=$!
for i in $(seq 1 120); do
  curl -sf localhost:$PORT/health > /dev/null && break
  kill -0 $VP 2>/dev/null || die "vllm exited during startup"
  [ "$(left)" -gt 600 ] || die "vllm not ready with $(left) s of budget left"
  [ $((i % 6)) = 0 ] && say "waiting for vllm: $((i*10)) s"
  sleep 10
done
curl -sf localhost:$PORT/health > /dev/null || die "vllm never became healthy"
say "VLLM_READY after $(( $(date +%s) - JOB_START )) s; models: $(curl -s localhost:$PORT/v1/models | python3 -c 'import sys,json;print([m["id"] for m in json.load(sys.stdin)["data"]])')"
export HELDOUT_EXPORT=$W/export HELDOUT_IMAGES=$W/export/images
SC="python3 $W/halo_competition/local_eval/score_endpoint.py --url http://localhost:$PORT/v1"
# adapter-effect check: first 3 episodes, base vs a685, greedy; the replies must differ somewhere
$SC --model google/gemma-4-26B-A4B-it --tag base --limit 3 --out $W/smoke/base.jsonl > $W/smoke_base.log 2>&1 || { tail -15 $W/smoke_base.log; die "smoke base"; }
$SC --model a685 --tag a685 --limit 3 --out $W/smoke/a685.jsonl > $W/smoke_a685.log 2>&1 || { tail -15 $W/smoke_a685.log; die "smoke a685"; }
python3 - <<'P' || die "adapter has no effect (replies identical to base) or smoke check broken"
import json
import os
W = os.environ["W"]
def ans(p): return [t["answer"] for l in open(p) for t in json.loads(l)["per_turn"]]
b, a = ans(W + "/smoke/base.jsonl"), ans(W + "/smoke/a685.jsonl")
n = min(len(b), len(a)); d = sum(b[i] != a[i] for i in range(n))
print(f"ADAPTER_EFFECT {d}/{n} turns differ (base {len(b)} turns, a685 {len(a)} turns)")
raise SystemExit(0 if d > 0 else 1)
P
say "SMOKE_OK after $(( $(date +%s) - JOB_START )) s; scoring three adapters in parallel"
PIDS=""
for n in a685 x125 z50; do
  timeout "$(( $(left) - 120 ))" $SC --model $n --tag $n --out $W/out/held_$n.jsonl > $W/out_$n.log 2>&1 &
  PIDS="$PIDS $!"
done
alive() { for p in $PIDS; do kill -0 $p 2>/dev/null && return 0; done; return 1; }
while alive; do
  for n in a685 x125 z50; do say "progress $n: $(wc -l < $W/out/held_$n.jsonl 2>/dev/null || echo 0)/51 episodes"; done
  cp $W/out/held_*.jsonl "$BUCKET/heldout/out/" 2>/dev/null
  sleep 60
  [ "$(left)" -gt 60 ] || break
done
wait $PIDS  # the scorers only: a bare wait would also wait for the vllm server forever
cp $W/out/*.jsonl $W/out/*.summary.json $W/out_*.log $W/smoke_*.log "$BUCKET/heldout/out/" 2>/dev/null
for n in a685 x125 z50; do say "RESULT $n: $(tail -c 700 $W/out/held_$n.jsonl.summary.json 2>/dev/null | tr -d '\n ')"; done
kill $VP 2>/dev/null
say "HELDOUT_OK after $(( $(date +%s) - JOB_START )) s"
