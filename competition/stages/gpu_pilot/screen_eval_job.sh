#!/bin/bash
# Browser-free screen_step eval, the same command as competition/reproduce_eval.sh, run for the base model and the published adapter
# (wzmix7 step 50) on test_human (226 screens), 3 samples each, strict grading. MODE=mock (CPU, fake model server, plumbing check) or MODE=real (GPU, vLLM).
# No secrets are used: the base model is downloaded without a token and the adapter/data are in the bundle.
set -u -o pipefail
BUCKET=/out; W=${W_DIR:-/work}; MODE=${MODE:?}; JOB_BUDGET_S=${JOB_BUDGET_S:-2400}; PORT=8000
EVPY=${EVPY:-/opt/evalenv/bin/python}; JOB_START=$(date +%s); OUTB="$BUCKET/screen_eval_$MODE"; mkdir -p "$OUTB" "$W"
export W HOME=$W PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
say() { echo "[$(date -u +%T)] $*"; }
left() { echo $(( JOB_BUDGET_S - ($(date +%s) - JOB_START) )); }
sync_out() { cp $W/out/*.json $W/out/*.log "$OUTB/" 2>/dev/null; }
die() { say "EVAL_FAILED $*"; [ -f $W/vllm.log ] && { say "--- vllm log tail"; tail -30 $W/vllm.log; }; [ -f $W/out/eval.log ] && tail -20 $W/out/eval.log; sync_out; exit 1; }
mkdir -p $W/out; say "EVAL_START mode=$MODE cores=$(nproc)"
[ -s /bundle.tgz ] || die "no bundle"; tar xzf /bundle.tgz -C $W || die "unpack"
cd $W/halo-src || die "no halo-src"; export PYTHONPATH=$W/halo-src
$EVPY -c "import halo.environments.tasks.screen_step as s, scripts.environments.inference.eval_env as e; print('HALO_FROM', s.__file__)" || die "halo import (needs our patch)"
for f in $W/data/test.parquet $W/adapter/adapter_model.safetensors $W/adapter/adapter_config.json competition/configs/gemma4-26b-a4b-screen-step-lora-ep1.yaml; do [ -s "$f" ] || die "missing $f"; done
BASE=google/gemma-4-26B-A4B-it; ADAPTER=w7_50
if [ "$MODE" = mock ]; then
  cat > $W/mock_server.py <<'P'
import json, http.server
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        d = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
    def do_GET(self):
        if self.path.startswith("/health"): self._send(200, {})
        else: self._send(200, {"object": "list", "data": [{"id": "google/gemma-4-26B-A4B-it", "object": "model"}, {"id": "w7_50", "object": "model"}]})
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); b = json.loads(self.rfile.read(n) or b"{}")
        self._send(200, {"id": "m", "object": "chat.completion", "model": b.get("model"), "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"name": "scroll", "params": {"delta_y": 600}}'}}], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}})
http.server.ThreadingHTTPServer(("127.0.0.1", 8000), H).serve_forever()
P
  nohup python3 $W/mock_server.py > $W/mock.log 2>&1 & VP=$!; sleep 2
  LIMIT=${LIMIT:-12}
else
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || die "no GPU"
  say "downloading base weights"
  python3 - <<'P' || die "weights download"
import os
from huggingface_hub import snapshot_download
snapshot_download("google/gemma-4-26B-A4B-it", local_dir=os.environ["W"] + "/model", allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "tokenizer*"])
P
  say "WEIGHTS_READY after $(( $(date +%s) - JOB_START )) s"
  export VLLM_USE_V2_MODEL_RUNNER=0
  nohup ${VLLM_BIN:-vllm} serve $W/model --served-model-name $BASE --port $PORT --dtype auto --moe-backend triton --max-model-len 8192 \
    --enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules $ADAPTER=$W/adapter \
    --mm-processor-kwargs '{"max_soft_tokens":1120}' --gpu-memory-utilization 0.9 --enable-prefix-caching > $W/vllm.log 2>&1 &
  VP=$!
  for i in $(seq 1 120); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $VP 2>/dev/null || die "vllm exited during startup"; [ "$(left)" -gt 300 ] || die "vllm not ready in time"; sleep 10; done
  curl -sf localhost:$PORT/health >/dev/null || die "vllm never healthy"
  say "VLLM_READY after $(( $(date +%s) - JOB_START )) s; models: $(curl -s localhost:$PORT/v1/models | python3 -c 'import sys,json;print([m["id"] for m in json.load(sys.stdin)["data"]])')"
  LIMIT=0
fi
for M in $BASE $ADAPTER; do
  N=$(echo $M | tr '/' '_'); say "EVAL $M (examples ${LIMIT:-0}, 3 samples)"
  $EVPY scripts/environments/inference/eval_env.py --env_type screen_step --training_config competition/configs/gemma4-26b-a4b-screen-step-lora-ep1.yaml \
    --env_kwargs '{"click_tolerance_px": 0, "text_match": "exact"}' --dataset $W/data/test.parquet --split test --context_fields screenshot_b64 --group_by action_type --id_field id \
    --base_url http://127.0.0.1:$PORT/v1 --model $M --temperature 1.0 --max_tokens 600 --num_examples ${LIMIT:-0} --num_samples 3 --max_workers 16 \
    --output_path $W/out/eval_$N.json > $W/out/eval_$N.log 2>&1
  RC=$?; tail -n 25 $W/out/eval_$N.log
  [ $RC = 0 ] || { cp $W/out/eval_$N.log $W/out/eval.log; die "eval_env exited $RC for $M"; }
  [ -s $W/out/eval_$N.json ] || die "no output json for $M"
done
python3 - <<'P' || die "summary"
import json, glob, os
for f in sorted(glob.glob(os.environ["W"] + "/out/eval_*.json")):
    d = json.load(open(f)); print("FILE", os.path.basename(f), "top-level keys:", list(d)[:8] if isinstance(d, dict) else type(d).__name__, "| size", os.path.getsize(f))
P
kill $VP 2>/dev/null; sync_out
say "EVAL_OK mode=$MODE after $(( $(date +%s) - JOB_START )) s"
