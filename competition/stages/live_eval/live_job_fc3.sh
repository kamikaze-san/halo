#!/bin/bash
# fc2 (13 Dec): same infra as live_job_fc.sh, but the workers are run by gpu_pilot/fc2/orchestrate.py (2 lanes = the Firecrawl concurrency limit, resume from the earlier results). Original header: One HF job on the Halo image: vLLM serving bf16 Gemma 4 26B-A4B with three UNMERGED LoRA adapters (z50, x125, w7_50), four act_shims
# (base + 3 adapters), and 4 shards x 4 arms = 16 live_agent.py workers (headless Chromium) on the 60 WebGym test tasks, 30 turns, 12000-token
# episode budget, --fix-dates (as the Mac base30/trained30 runs). No secrets. The judge runs later on the Mac. Results sync to the bucket (live_w7/out).
set -u -o pipefail
BUCKET=/out; W=${W_DIR:-/work}; JOB_BUDGET_S=${JOB_BUDGET_S:-3000}; PORT=8000; NSHARD=${NSHARD:-4}
JOB_START=$(date +%s); OUTB="$BUCKET/live_fc3/out"
say() { echo "[$(date -u +%T)] $*"; }
left() { echo $(( JOB_BUDGET_S - ($(date +%s) - JOB_START) )); }
sync_out() { mkdir -p "$OUTB"; cp $W/live/out/*.jsonl $W/live/out/*.log "$OUTB/" 2>/dev/null; cp -rn $W/live/out/shots "$OUTB/" 2>/dev/null; }
die() { say "LIVE_FAILED $*"; [ -f $W/vllm.log ] && { say "--- vllm log tail"; tail -30 $W/vllm.log; }; sync_out; exit 1; }
mkdir -p "$W" && export W HOME=$W PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
say "LIVE_START cores=$(nproc) python=$(python3 --version 2>&1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || die "no GPU"
[ -s /bundle.tgz ] || die "no bundle"
tar xzf /bundle.tgz -C "$W" || die "unpack"
mkdir -p $W/live && mv $W/live-eval $W/live/ 2>/dev/null; L=$W/live/live-eval; mkdir -p $W/live/out
# plan check (no earlier results) and the executable invariant: the search proxy must be on
python3 /tools/orchestrate.py --plan-only --tasks $L/data/live_big.tsv --arms "${ARMS:-base x125 w7_50}" --adapters $W/adapters --work $W/live/out --deadline 0 \
  --require-agent-flag=--search-proxy --agent-args "--search-proxy http://127.0.0.1:8765 --headed --chrome --fix-dates --max-turns 30 --episode-tokens 12000" || die "plan/invariant check failed"
# search page (Tavily) -- the CAPTCHA fix (KNOWN_ISSUES.md); the key is written to a 600 file inside the container, never printed
[ -n "${TAVILY_API_KEY:-}" ] || die "no Tavily key in the job env"
mkdir -p $W/.config/tavily $W/Downloads/halo-data && ( umask 077; printf %s "$TAVILY_API_KEY" > $W/.config/tavily/key )
nohup python3 /tools/serp.py --port 8765 --cap ${SERP_CAP:-450} > $W/live/out/serp.log 2>&1 &
SP=$!
sleep 3
curl -sf "http://127.0.0.1:8765/search?q=weather+in+paris+today" | grep -q 'class="r"' || die "search page returned no results (Tavily key/credits/network)"
say "SERP_OK search page works (one test query)"
# headed Google Chrome under a virtual display
Xvfb :99 -screen 0 1400x900x24 -nolisten tcp > $W/xvfb.log 2>&1 &
XP=$!
export DISPLAY=:99
sleep 2
kill -0 $XP 2>/dev/null || die "Xvfb did not start"
[ -x /opt/google/chrome/chrome ] || die "Google Chrome is not installed in the image"
say "downloading base weights; installing browser in parallel"
python3 - > $W/dl.log 2>&1 <<'P' &
import os
from huggingface_hub import snapshot_download
snapshot_download("google/gemma-4-26B-A4B-it", local_dir=os.environ["W"] + "/model", allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "tokenizer*"])
print("weights done")
P
DP=$!
BP=""
while kill -0 $DP 2>/dev/null; do say "downloading: $(du -sm $W/model 2>/dev/null | cut -f1) MB so far"; [ "$(left)" -gt 240 ] || die "download too slow, $(left) s left"; sleep 30; done
wait $DP || { tail -5 $W/dl.log; die "weights download"; }
python3 -c "import playwright, pandas" || die "image lacks playwright"
say "WEIGHTS_AND_BROWSER_DONE after $(( $(date +%s) - JOB_START )) s"
cd $W; export VLLM_USE_V2_MODEL_RUNNER=0
nohup ${VLLM_BIN:-vllm} serve $W/model --served-model-name google/gemma-4-26B-A4B-it --port $PORT --dtype auto --moe-backend triton \
  --enable-lora --max-lora-rank 16 --max-loras 3 \
  --lora-modules z50=$W/adapters/z50 x125=$W/adapters/x125 w7_50=$W/adapters/w7_50 \
  --max-model-len 8192 --max-num-seqs 24 --limit-mm-per-prompt '{"image":1}' \
  --mm-processor-kwargs '{"max_soft_tokens":1120}' --gpu-memory-utilization 0.9 --enable-prefix-caching > $W/vllm.log 2>&1 &
VP=$!
for i in $(seq 1 120); do
  curl -sf localhost:$PORT/health > /dev/null && break
  kill -0 $VP 2>/dev/null || die "vllm exited during startup"
  [ "$(left)" -gt 240 ] || die "vllm not ready with $(left) s left"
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
LIMIT_ARG=""
[ -z "${LIMIT:-}" ] || { head -n $((LIMIT+1)) $L/data/live_big.tsv > $W/rr.tsv && cp $W/rr.tsv $L/data/live_big.tsv; }
say "starting the orchestrator (${LANES:-18} lanes)"
python3 /tools/orchestrate.py --tasks $L/data/live_big.tsv --arms "${ARMS:-base x125 w7_50}" \
  --adapters $W/adapters --work $W/live/out --sync "$OUTB" --shots-root $W/live/out/shots --lanes ${LANES:-18} --stall-s 480 --health-timeout 480 --stagger ${STAGGER:-5} \
  --rotate-arms --require-agent-flag=--search-proxy --serp-cap ${SERP_CAP:-450} --serp-cache $W/Downloads/halo-data/serp_cache --serp-log $W/live/out/serp.log \
  --deadline $((JOB_START + JOB_BUDGET_S)) --agent-cmd "python3 live_agent.py" --agent-cwd $L \
  --agent-args "--search-proxy http://127.0.0.1:8765 --headed --chrome --fix-dates --max-turns 30 --episode-tokens 12000"
RC=$?
kill $VP $SP $XP 2>/dev/null
sync_out
if [ $RC -eq 0 ]; then say "LIVE_OK after $(( $(date +%s) - JOB_START )) s"; else say "LIVE_NOT_OK orchestrator rc $RC after $(( $(date +%s) - JOB_START )) s (see LIVE_FAILED / LIVE_INCOMPLETE above)"; exit $RC; fi
