#!/bin/bash
# One HF job on the Halo image: vLLM serving bf16 Gemma 4 26B-A4B with three UNMERGED LoRA adapters (z50, x125, w7_50), four act_shims
# (base + 3 adapters), and 4 shards x 4 arms = 16 live_agent.py workers (headless Chromium) on the 60 WebGym test tasks, 30 turns, 12000-token
# episode budget, --fix-dates (as the Mac base30/trained30 runs). No secrets. The judge runs later on the Mac. Results sync to the bucket (live_w7/out).
set -u -o pipefail
BUCKET=${BUCKET:-/bucket}; W=${W_DIR:-/work}; JOB_BUDGET_S=${JOB_BUDGET_S:-3000}; PORT=8000; NSHARD=${NSHARD:-4}
JOB_START=$(date +%s); OUTB="$BUCKET/live_w7/out"
say() { echo "[$(date -u +%T)] $*"; }
left() { echo $(( JOB_BUDGET_S - ($(date +%s) - JOB_START) )); }
sync_out() { mkdir -p "$OUTB"; cp $W/live/out/*.jsonl $W/live/out/*.log "$OUTB/" 2>/dev/null; cp -rn $W/live/out/shots "$OUTB/" 2>/dev/null; }
die() { say "LIVE_FAILED $*"; [ -f $W/vllm.log ] && { say "--- vllm log tail"; tail -30 $W/vllm.log; }; sync_out; exit 1; }
mkdir -p "$W" && export W HOME=$W PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
say "LIVE_START cores=$(nproc) python=$(python3 --version 2>&1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || die "no GPU"
[ -s "$BUCKET/live_w7/bundle.tgz" ] || die "no bundle in the bucket"
tar xzf "$BUCKET/live_w7/bundle.tgz" -C "$W" || die "unpack"
mkdir -p $W/live && mv $W/live-eval $W/live/ 2>/dev/null; L=$W/live/live-eval; mkdir -p $W/live/out
say "downloading base weights; installing browser in parallel"
python3 - > $W/dl.log 2>&1 <<'P' &
import os
from huggingface_hub import snapshot_download
snapshot_download("google/gemma-4-26B-A4B-it", local_dir=os.environ["W"] + "/model", allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "tokenizer*"])
print("weights done")
P
DP=$!
( python3 -c "import pandas, pyarrow, PIL" 2>/dev/null || python3 -m pip install -q pandas pyarrow pillow
  python3 -m pip install -q playwright==1.60.0 && python3 -m playwright install chromium && python3 -m playwright install-deps chromium ) > $W/browser.log 2>&1 &
BP=$!
while kill -0 $DP 2>/dev/null; do say "downloading: $(du -sm $W/model 2>/dev/null | cut -f1) MB so far"; [ "$(left)" -gt 1500 ] || die "download too slow, $(left) s left"; sleep 30; done
wait $DP || { tail -5 $W/dl.log; die "weights download"; }
wait $BP || { tail -8 $W/browser.log; die "browser install"; }
say "WEIGHTS_AND_BROWSER_DONE after $(( $(date +%s) - JOB_START )) s"
cd $W; export VLLM_USE_V2_MODEL_RUNNER=0
nohup ${VLLM_BIN:-vllm} serve $W/model --served-model-name google/gemma-4-26B-A4B-it --port $PORT --dtype auto --moe-backend triton \
  --enable-lora --max-lora-rank 16 --max-loras 3 \
  --lora-modules z50=$W/adapters/z50 x125=$W/adapters/x125 w7_50=$W/adapters/w7_50 \
  --max-model-len 8192 --max-num-seqs 16 --limit-mm-per-prompt '{"image":1}' \
  --mm-processor-kwargs '{"max_soft_tokens":1120}' --gpu-memory-utilization 0.9 --enable-prefix-caching > $W/vllm.log 2>&1 &
VP=$!
for i in $(seq 1 120); do
  curl -sf localhost:$PORT/health > /dev/null && break
  kill -0 $VP 2>/dev/null || die "vllm exited during startup"
  [ "$(left)" -gt 900 ] || die "vllm not ready with $(left) s left"
  sleep 10
done
curl -sf localhost:$PORT/health > /dev/null || die "vllm never became healthy"
say "VLLM_READY after $(( $(date +%s) - JOB_START )) s; models: $(curl -s localhost:$PORT/v1/models | python3 -c 'import sys,json;print([m["id"] for m in json.load(sys.stdin)["data"]])')"
# shims: base 8330, z50 8331, x125 8332, w7_50 8333
U=http://127.0.0.1:$PORT/v1
python3 $L/act_shim.py --port 8330 --url $U --model google/gemma-4-26B-A4B-it --base > $W/live/out/shim_base.log 2>&1 &
i=1; for n in z50 x125 w7_50; do python3 $L/act_shim.py --port $((8330+i)) --url $U --model $n --adapter-dir $W/adapters/$n > $W/live/out/shim_$n.log 2>&1 & i=$((i+1)); done
sleep 5
for p in 8330 8331 8332 8333; do curl -sf localhost:$p/health > /dev/null || die "shim on $p not healthy"; done
cd $L && python3 shard_tsv.py data/webgym_test.tsv $NSHARD $W/live/out/tasks > /dev/null || die "shard"
PIDS=""
i=0; for arm in base z50 x125 w7_50; do
  gain=1.0; [ $arm = base ] && gain=0.0
  for k in $(seq 0 $((NSHARD-1))); do
    kk=$(printf %02d $k)
    python3 live_agent.py --gain $gain --arm $arm --server http://127.0.0.1:$((8330+i)) --fix-dates --max-turns 30 --episode-tokens 12000 \
      --tasks $W/live/out/tasks.$kk.tsv --out $W/live/out/${arm}_$kk.jsonl --shots-root $W/live/out/shots > $W/live/out/${arm}_$kk.log 2>&1 &
    PIDS="$PIDS $!"
  done
  i=$((i+1))
done
say "WORKERS_STARTED $(echo $PIDS | wc -w) after $(( $(date +%s) - JOB_START )) s"
sleep 120
for p in $PIDS; do kill -0 $p 2>/dev/null || { say "a worker already exited:"; for f in $W/live/out/*_0?.log; do tail -3 $f; done; die "worker died in the first 2 minutes"; }; done
alive() { for p in $PIDS; do kill -0 $p 2>/dev/null && return 0; done; return 1; }
while alive; do
  say "progress: $(for a in base z50 x125 w7_50; do echo -n "$a=$(cat $W/live/out/${a}_0?.jsonl 2>/dev/null | wc -l)/60 "; done)"
  sync_out
  sleep 60
  [ "$(left)" -gt 150 ] || { say "time is up, stopping workers"; kill $PIDS 2>/dev/null; break; }
done
wait $PIDS 2>/dev/null
sync_out
for a in base z50 x125 w7_50; do say "RESULT $a: $(cat $W/live/out/${a}_0?.jsonl 2>/dev/null | python3 -c 'import sys,json,collections;c=collections.Counter(json.loads(l)["status"] for l in sys.stdin if l.strip());print(dict(c))')"; done
kill $VP 2>/dev/null
say "LIVE_OK after $(( $(date +%s) - JOB_START )) s"
