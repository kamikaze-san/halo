#!/bin/bash
# CPU rehearsal of "a cut job resumes": the real environmental GRPO script on the tiny Gemma 4 against cpu_e2e/fake_vllm.py,
# SIGKILLed mid-run once checkpoint-4 exists, then the SAME command again (--resume_from_checkpoint=true).
# Usage: ./resume_rehearsal.sh <dir holding tiny/, data/screen_steps/scroll.parquet and test.yaml> <empty work dir>
set -eu
SRC=$1; W=$2
HERE=$(cd "$(dirname "$0")" && pwd)
H=~/Downloads/halo-work/halo-private
PY=~/Downloads/halo-work/halo/.venv-mac/bin/python
export PYTHONPATH=$H HF_HUB_OFFLINE=1
mkdir -p "$W"; cp -R "$SRC/data" "$SRC/test.yaml" "$W/"; cd "$W"
$PY "$HERE/../screen_env/cpu_e2e/fake_vllm.py" "$SRC/tiny" > fake.log 2>&1 &
FAKE=$!
trap 'kill $FAKE 2>/dev/null || true; pkill -9 -f "$W/out" 2>/dev/null || true' EXIT
for i in $(seq 90); do curl -s -m 2 localhost:8000/health >/dev/null && break; kill -0 $FAKE || { tail fake.log; exit 1; }; sleep 2; done
run() {
  $PY "$HERE/../screen_env/cpu_e2e/harness.py" $H/scripts/training/grpo/environmental.py test.yaml --model_name_or_path="$SRC/tiny" \
    --use_liger_kernel=false --use_cpu=true --bf16=false --gradient_accumulation_steps=8 --rollout_actor_budget=4 --max_concurrent_rollouts=8 \
    --warmup_steps=0 --max_steps=12 --save_strategy=steps --save_steps=2 --save_total_limit=2 --output_dir="$W/out" --resume_from_checkpoint=true
}
run > run1.log 2>&1 &
P=$!
for i in $(seq 600); do [ -f out/checkpoint-4/trainer_state.json ] && break; kill -0 $P 2>/dev/null || break; sleep 0.2; done
if kill -0 $P 2>/dev/null; then kill -9 $P; echo "KILLED run 1 mid-training"; else echo "run 1 ended before the kill"; fi
wait $P 2>/dev/null || true
pkill -9 -f "ray::" 2>/dev/null && echo "(stray ray workers removed)" || true
echo "--- after the kill:"; ls out; for d in out/checkpoint-*; do echo "$d: $(ls $d | tr '\n' ' ')"; done
run > run2.log 2>&1 && echo "RUN2_OK" || echo "RUN2_FAILED"
echo "--- run 2:"; grep -iE "resum|incomplete|Error|Traceback" run2.log | cut -c1-220 | head -20
echo "--- after run 2:"; ls out; ls -d out/checkpoint-*
$PY - <<'PY'
import json, glob
state = json.load(open(sorted(glob.glob("out/checkpoint-*/trainer_state.json"), key=lambda p: int(p.split("checkpoint-")[1].split("/")[0]))[-1]))
print("global_step", state["global_step"])
for row in state["log_history"]:
    if "loss" in row:
        print({k: row.get(k) for k in ("step", "learning_rate", "loss", "grad_norm", "sampling/is_masked_frac")})
PY
