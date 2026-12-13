#!/bin/bash
# Runs trainer_job.sh and server_job.sh themselves on the Mac: tiny Gemma 4, cpu_e2e/fake_vllm.py in place of vLLM, a local
# clone in place of GitHub, no NCCL transport check, no model download. Runs the trainer twice (the second must resume).
# Usage: ./rehearse.sh <dir holding tiny/ and data/screen_steps/scroll.parquet> <empty work dir>
set -u
SRCDIR=$1; W=$2
HERE=$(cd "$(dirname "$0")" && pwd)
H=~/Downloads/halo-work/halo-private
V=~/Downloads/halo-work/halo/.venv-mac/bin
export HF_HUB_OFFLINE=1
mkdir -p "$W/bucket/data/screen_steps"
$V/python -c "
import pandas as pd
rows = pd.read_parquet('$SRCDIR/data/screen_steps/scroll.parquet')
rows.to_parquet('$W/bucket/data/screen_steps/train.parquet'); rows.head(8).to_parquet('$W/bucket/data/screen_steps/test.parquet')
rows.tail(8).to_parquet('$W/bucket/data/screen_steps/dev.parquet')
"
cp -R "$W/bucket/data/screen_steps" "$W/bucket/data/screen_steps_v6"
# A second data folder of another kind (stage 2 trains on new rows): the Molmo page-graph rows whose reward is a scroll.
mkdir -p "$W/bucket/data/screen_steps_v8"
$V/python - "$W" <<'PY'
import json, os, sys
import pandas as pd
W = sys.argv[1]
g = pd.read_parquet(os.path.expanduser("~/Downloads/halo-data/molmo_graph_v1_ds/train.parquet"))
def scroll_wins(a):
    a = json.loads(a)["params"]
    return min(a["scroll"].values()) < a["distance"]
g = g[g.answer.map(scroll_wins)]
print("v8 rehearsal rows", len(g))
g.to_parquet(W + "/bucket/data/screen_steps_v8/train.parquet")
old = pd.read_parquet(W + "/bucket/data/screen_steps/test.parquet")
old.to_parquet(W + "/bucket/data/screen_steps_v8/test.parquet")
pd.read_parquet(W + "/bucket/data/screen_steps/dev.parquet").to_parquet(W + "/bucket/data/screen_steps_v8/dev.parquet")
PY
# The jobs bound their commands with `timeout`, which macOS lacks: a stand-in with the same exit code and group kill.
mkdir -p "$W/bin" && cat > "$W/bin/timeout" <<'PY'
#!/usr/bin/env python3
import os, signal, subprocess, sys
args, grace = sys.argv[1:], 5.0
if args[0] == "-k":
    grace, args = float(args[1]), args[2:]
child = subprocess.Popen(args[1:], start_new_session=True)
try:
    sys.exit(child.wait(float(args[0])))
except subprocess.TimeoutExpired:
    os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(grace)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
    sys.exit(124)
PY
chmod +x "$W/bin/timeout"
# A trainer that hangs after its work, to run into the time limit (the weight push is left alone).
cat > "$W/slowtrain.sh" <<'SH'
"$@"; rc=$?
case "$*" in *--save_steps=100000*) ;; *) sleep 600 ;; esac
exit $rc
SH
BASE=$(sed -n 's/^base_commit: *"\([0-9a-f]*\)".*/\1/p' $H/competition/submission.yaml)
PATCH_B64=$(git -C $H diff --binary "$BASE" HEAD | gzip -9 | base64 | tr -d '\n')
PROBE_B64=$(gzip -9 -c "$HERE/probe_gap.py" | base64 | tr -d '\n')
FAKE_SOFT_TOKENS=${FAKE_SOFT_TOKENS-1120} $V/python "$HERE/../screen_env/cpu_e2e/fake_vllm.py" "$SRCDIR/tiny" > "$W/fake.log" 2>&1 &
FAKE=$!
SERVER_PID=""
trap 'kill $FAKE $SERVER_PID 2>/dev/null' EXIT
for i in $(seq 90); do curl -s -m 2 localhost:8000/health >/dev/null && break; sleep 2; done

VLLM_USE_V2_MODEL_RUNNER=1 VLLM_CMD="sleep 3600" LOG="$W/server_vllm.log" TRAINER_URL=http://localhost:9000/alive GONE_S=20 NEVER_S=300 POLL_S=2 \
  bash "$HERE/server_job.sh" > "$W/server.log" 2>&1 &
SERVER_PID=$!

trainer() {
  PATH="$W/bin:$V:$PATH" DATA_NAME=${DATASET:-screen_steps} SCORE_AFTER=${AFTER:-0} SCORE_AT="${MIDS:-}" SCAN_REQUIRED=${REQUIRED:-0} JOB_BUDGET_S=${BOUND_S:-0} SCORE_RESERVE_S=${RESERVE:-720} TRAIN_MIN_S=1 RUN_NAME=${NAME:-rehearsal} SCAN_ROWS=24 SCAN_CHUNK=8 MIN_MIXED=${MINMIX:-4} SCAN_BUDGET_S=${BUDGET:-1200} STEPS=${ST:-$1} SAVE_STEPS=2 BASE=$BASE PATCH_B64=$PATCH_B64 PROBE_B64=$PROBE_B64 PROBE_SCREENS=3 PROBE_TRIES=2 PROBE_MAX_MASKED=${MASKED:-1} REUSE_SCAN_FROM=${REUSE:-} START_FROM=${START:-} START_DATA_NAME=${STARTDATA:-} SCORE_RUN=${SCORE:-} PUSH_PROOF="Environmental GRPO (screen_step) training completed" BUCKET="$W/bucket" SRC="$W/src$1" HALO_REPO=$H \
  SERVER=http://localhost:8000 MODEL="$SRCDIR/tiny" PY=$V/python TMP_DIR="$W/tmp$1" HF_HOME=~/.cache/huggingface SKIP_DOWNLOAD=1 SKIP_TRANSPORT=1 \
  EVAL_ARGS="--num_examples 8" TRAIN="${WRAP:-} $V/python $HERE/../screen_env/cpu_e2e/harness.py scripts/training/grpo/environmental.py" \
  EXTRA_TRAIN_ARGS="--model_name_or_path=$SRCDIR/tiny --use_liger_kernel=false --use_cpu=true --bf16=false --gradient_accumulation_steps=8 --rollout_actor_budget=4 --max_concurrent_rollouts=8" \
  bash "$HERE/trainer_job.sh"
}
mkdir -p "$W/tmp2" "$W/tmp4"
trainer 2 > "$W/trainer1.log" 2>&1; echo "first run exit $?"
trainer 4 > "$W/trainer2.log" 2>&1; echo "second run exit $?"
# A scan that runs out of time after its first part still chooses and trains.
mkdir -p "$W/tmp3"
NAME=cutscan BUDGET=1 trainer 3 > "$W/trainer3.log" 2>&1; echo "cut-scan run exit $?"
# With a limit no reply share can meet the probe must stop the run before training; the second submission of that run
# keeps the saved verdict. The first of them takes its screen choice from the first run instead of scanning.
mkdir -p "$W/tmp5" "$W/tmp6"
NAME=probestop MASKED=-1 REUSE=rehearsal trainer 5 > "$W/trainer4.log" 2>&1; echo "probe-stop run exit $?"
NAME=probestop MASKED=-1 REUSE=rehearsal trainer 6 > "$W/trainer5.log" 2>&1; echo "probe-stop rerun exit $?"
# Scoring a finished run: untrained, push of its last checkpoint, trained; the second submission keeps what is saved.
mkdir -p "$W/tmp7" "$W/tmp8"
ls -R "$W/bucket/runs/rehearsal/train" | cksum > "$W/before.sum"
NAME=scoring SCORE=rehearsal trainer 7 > "$W/trainer6.log" 2>&1; echo "score run exit $?"
NAME=scoring SCORE=rehearsal trainer 8 > "$W/trainer7.log" 2>&1; echo "score rerun exit $?"
ls -R "$W/bucket/runs/rehearsal/train" | cksum | cmp -s - "$W/before.sum" && echo SCORED_RUN_UNTOUCHED || echo SCORED_RUN_CHANGED
# The long run's shape: its own data folder, a required mixed list, practice scores before and after training. The
# second submission continues it, keeps the untrained score and scores the new last checkpoint. Then a trainer that
# overruns its limit must still score its last checkpoint, and a scan with too few mixed screens must end the job.
mkdir -p "$W/tmp9" "$W/tmp10" "$W/tmp11" "$W/tmp12" "$W/tmp13" "$W/tmp14"
ST=4 MIDS=2 NAME=long DATASET=screen_steps_v6 AFTER=1 REQUIRED=1 BOUND_S=3000 trainer 9 > "$W/trainer8.log" 2>&1; echo "long run exit $?"
ST=6 MIDS=2 NAME=long DATASET=screen_steps_v6 AFTER=1 REQUIRED=1 BOUND_S=3000 trainer 10 > "$W/trainer9.log" 2>&1; echo "long run continued exit $?"
ST=4 MIDS=2 NAME=overrun DATASET=screen_steps_v6 AFTER=1 REUSE=long BOUND_S=1000 RESERVE=700 WRAP="bash $W/slowtrain.sh" trainer 11 > "$W/trainer10.log" 2>&1; echo "overrun exit $?"
ST=4 NAME=thinscan DATASET=screen_steps_v6 AFTER=1 REQUIRED=1 MINMIX=100000 trainer 12 > "$W/trainer11.log" 2>&1; echo "thin-scan exit $? (1 expected)"
# An attempt that reached a scoring step but never scored it must score it without retraining, then go on.
ST=2 NAME=midway DATASET=screen_steps_v6 REUSE=long trainer 13 > "$W/trainer12.log" 2>&1; echo "midway first exit $?"
ST=4 MIDS=2 NAME=midway DATASET=screen_steps_v6 AFTER=1 BOUND_S=3000 trainer 14 > "$W/trainer13.log" 2>&1; echo "midway second exit $?"
# Stage 2: a new run continues the checkpoint of the finished "long" run on other data. That checkpoint is pushed and scored
# first (label untrained), the scan then runs on it, the checkpoint is copied in, training goes on from it to a higher step.
mkdir -p "$W/tmp15" "$W/tmp16"
LONGLAST=$(ls -d "$W"/bucket/runs/long/train/checkpoint-* | sed 's/.*checkpoint-//' | sort -n | tail -1)
ST=$((LONGLAST + 4)) MIDS=$((LONGLAST + 2)) NAME=stage2 DATASET=screen_steps_v8 AFTER=1 REQUIRED=1 BOUND_S=3000 START=long:$LONGLAST STARTDATA=screen_steps_v6 trainer 15 > "$W/trainer14.log" 2>&1; echo "stage 2 exit $? (long ends at $LONGLAST)"
ST=$((LONGLAST + 4)) MIDS=$((LONGLAST + 2)) NAME=stage2 DATASET=screen_steps_v8 AFTER=1 REQUIRED=1 BOUND_S=3000 START=long:$LONGLAST STARTDATA=screen_steps_v6 trainer 16 > "$W/trainer15.log" 2>&1; echo "stage 2 rerun exit $? (nothing left to do)"
# The failure of main2's first attempt: a stage-2 run whose folder already holds a "stop" verdict that was measured after the
# push (no fresh_base mark) must ignore it, run the probe first on the fresh server, and then train.
mkdir -p "$W/tmp17" "$W/bucket/runs/stage2b"
echo '{"verdict": "stop"}' > "$W/bucket/runs/stage2b/probe_gap.json"
ST=$((LONGLAST + 2)) MIDS= NAME=stage2b DATASET=screen_steps_v8 AFTER=1 REQUIRED=1 BOUND_S=3000 START=long:$LONGLAST STARTDATA=screen_steps_v6 trainer 17 > "$W/trainer16.log" 2>&1; echo "stage 2b (stale stop verdict) exit $?"
echo "=== stage 2b"; grep -E "^\[.*\] (PROBE|SCORE|PUSH|PILOT_|TRAIN_|SCAN|SEED|START)|probe verdict|PROBE_VERDICT|SCORE_SUMMARY|Traceback|Error:" "$W/trainer16.log" | cut -c1-230
# A stage-2 relaunch cut after the start score was saved but before the scan's choice: the fresh server must get the start
# checkpoint again BEFORE the scan (no new score), then scan, seed and train.
mkdir -p "$W/tmp18" "$W/bucket/runs/stage2c"
cp "$W/bucket/runs/stage2/untrained.json" "$W/bucket/runs/stage2/untrained.replies.jsonl" "$W/bucket/runs/stage2c/"
ST=$((LONGLAST + 2)) MIDS= NAME=stage2c DATASET=screen_steps_v8 AFTER=1 REQUIRED=1 BOUND_S=3000 START=long:$LONGLAST STARTDATA=screen_steps_v6 trainer 18 > "$W/trainer17.log" 2>&1; echo "stage 2c (cut mid-scan relaunch) exit $?"
echo "=== stage 2c"; grep -E "^\[.*\] (PROBE_START|PUSH|SCORE|SCAN part_000|SEED|TRAIN_START|PILOT_|START_FROM)" "$W/trainer17.log" | cut -c1-150
grep -E "^\[.*\] (PROBE_START|PUSH of|SCAN part_000|SEED)" "$W/trainer17.log" | awk '{print $2}' | tr '\n' ' ' | grep -q "^PROBE_START PUSH SCAN SEED" && echo STAGE2C_ORDER_OK || echo STAGE2C_ORDER_WRONG
echo "=== stage 2"; grep -E "^\[.*\] (SCORE|PUSH|PILOT_|TRAIN_|SCAN|SEED|START)|SCORE_SUMMARY|SCAN_CHOICE|Traceback|Error:" "$W/trainer14.log" | cut -c1-230
grep -E "^\[.*\] (PROBE_START|PUSH of|SCAN part_000|SEED)" "$W/trainer14.log" | head -4 | cut -c1-120 | awk '{print $2}' | tr '\n' ' ' | grep -q "^PROBE_START PUSH SCAN SEED" && echo STAGE2_ORDER_OK || echo STAGE2_ORDER_WRONG
echo "=== stage 2 rerun"; grep -E "^\[.*\] (SCORE|PUSH|PILOT_|TRAIN_|SCAN|SEED|START)|SCORE_SUMMARY|Traceback|Error:" "$W/trainer15.log" | cut -c1-230
ls "$W/bucket/runs/stage2" "$W/bucket/runs/stage2/train"
cmp -s "$W/bucket/runs/stage2/untrained.json" "$W/bucket/runs/stage2/untrained.json" && [ -s "$W/bucket/runs/stage2/untrained.json" ] && echo STAGE2_START_SCORE_SAVED
[ ! -e "$W/bucket/runs/thinscan/train_data.txt" ] && echo THIN_SCAN_NOT_RECORDED || echo THIN_SCAN_RECORDED
for f in trainer8 trainer9 trainer10 trainer11 trainer13; do echo "=== $f"; grep -E "^\[.*\] (SCORE|PUSH|PILOT_|TRAIN_|SCAN|DATA)|SCORE_SUMMARY|SCAN_CHOICE|SCAN_SUMMARY|PROBE_VERDICT|HALO_FROM|Traceback|Error:" "$W/$f.log" | cut -c1-230; done
ls "$W/bucket/runs/long" "$W/bucket/runs/long/train"
[ ! -e "$W/bucket/runs/long/base_eval.json" ] && [ -s "$W/bucket/runs/rehearsal/base_eval.json" ] && echo GRADING_SCREENS_LEFT_ALONE || echo GRADING_EVAL_UNEXPECTED
for f in trainer6 trainer7; do echo "=== $f"; grep -E "SCORE|PUSH|PILOT_|Resuming|parity|overall" "$W/$f.log" | cut -c1-260; done
grep -c "" "$W/bucket/runs/scoring/push.log"; grep -E "[0-9]+/[0-9]+ \[|global step|TRAIN" "$W/bucket/runs/scoring/push.log" | tail -3 | cut -c1-200
for f in trainer4 trainer5; do echo "=== $f"; grep -E "PROBE|PILOT_|TRAIN_" "$W/$f.log" | cut -c1-260; done
KEY="PROBE|TRAIN_BAND|SCAN|TRAIN_DATA|PILOT_|HALO_FROM|ROWS|SERVER_HEALTHY|BASE_EVAL|base eval|TRAIN_|SUMMARY|Resuming training|mean_reward|PEAK"
for f in trainer1 trainer2 trainer3; do echo "=== $f"; grep -E "$KEY" "$W/$f.log" | cut -c1-260; done
echo "=== server job: waiting for it to notice the trainer is gone"
for i in $(seq 40); do kill -0 $SERVER_PID 2>/dev/null || break; sleep 2; done
wait $SERVER_PID; echo "server job exit $?"
SERVER_PID=""
grep -E "SERVER_" "$W/server.log" | tail -4
# The server image presets the V2 switch to 1; the job must still start vLLM with 0.
grep -q "SERVER_START VLLM_USE_V2_MODEL_RUNNER=0" "$W/server.log" && echo RUNNER_OK || { echo RUNNER_BROKEN; exit 1; }
echo "=== learning rate over both runs (must stay at the configured value after warmup)"
$V/python - "$W" "$H" <<'PY'
import glob, json, re, sys, yaml
config = yaml.safe_load(open(sys.argv[2] + "/competition/configs/gemma4-26b-a4b-screen-step-lora-ep1.yaml"))
states = sorted(glob.glob(sys.argv[1] + "/bucket/runs/rehearsal/**/checkpoint-*/trainer_state.json", recursive=True), key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)))
rates = {row["step"]: row["learning_rate"] for row in json.load(open(states[-1]))["log_history"] if "learning_rate" in row}
print(rates)
late = {step: rate for step, rate in rates.items() if step > config["warmup_steps"]}
ok = max(rates) == 4 and len(late) == 4 - config["warmup_steps"] and all(abs(rate - config["learning_rate"]) < 1e-12 for rate in late.values())
print("LR_OK" if ok else "LR_BROKEN")
sys.exit(0 if ok else 1)
PY
