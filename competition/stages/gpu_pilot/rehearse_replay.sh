#!/bin/bash
# Local Mac rehearsal for stage-4 screen_replay training + scoring with BOTH speed and dither/partial-push overlays ON
# and a REAL weight push into replay_catcher.py (in place of stubbing _sync_weights_to_engine).
# Usage: ./rehearse_replay.sh <dir holding tiny/ and data/screen_steps/scroll.parquet> <empty work dir>
set -u
SRCDIR=$1; W=$2
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
H=~/Downloads/halo-work/halo-private
V=~/Downloads/halo-work/halo/.venv-mac/bin
export HF_HUB_OFFLINE=1

mkdir -p "$W/bucket/data/screen_replay_v2" "$W/bucket/data/screen_steps_v9" "$W/bin"
$V/python - "$SRCDIR" "$W" "$REPO" <<'PY'
import json, os, sys, tarfile
import pandas as pd
from PIL import Image

srcdir, w, repo = sys.argv[1:]
sys.path.insert(0, os.path.join(repo, "gemini", "scratch"))
sys.path.insert(0, os.path.expanduser("~/Downloads/halo-work/halo-private"))  # not the venv's other halo
from screen_replay import format_initial_prompt

img_dir = os.path.join(w, "raw_imgs", "graphs")
os.makedirs(img_dir, exist_ok=True)
img_path = os.path.join(img_dir, "tiny.jpg")
Image.new("RGB", (64, 64), (120, 160, 200)).save(img_path, format="JPEG")

def make_split(prefix, hosts, out_parquet):
    rows = []
    for i, host in enumerate(hosts):
        ep = {
            "episode_id": f"{prefix}_{i}",
            "host": host,
            "site": host,
            "task": f"Scroll down on {host}",
            "history": [],
            "start_state": "s0",
            "goal_states": ["s1"],
            "start_distance": 1,
            "needed_moves": 0,
            "states": {
                "s0": {
                    "kind": "graph",
                    "url": f"https://{host}/",
                    "width": 64,
                    "height": 64,
                    "image_path": "graphs/tiny.jpg",
                    "distance": 1,
                    "scroll": {"down": "s1", "up": "s0"},
                    "boxes": [],
                },
                "s1": {
                    "kind": "graph",
                    "url": f"https://{host}/",
                    "width": 64,
                    "height": 64,
                    "image_path": "graphs/tiny.jpg",
                    "distance": 0,
                    "scroll": {"down": None, "up": None},
                    "boxes": [],
                },
            },
        }
        rows.append({
            "id": ep["episode_id"],
            "prompt": format_initial_prompt(ep),
            "answer": json.dumps(ep, separators=(",", ":")),
            "kind": "graph",
            "host": host,
        })
    pd.DataFrame(rows).to_parquet(out_parquet, index=False)

out_dir = os.path.join(w, "bucket", "data", "screen_replay_v2")
make_split("tr", ["alpha-example.com", "beta-example.org", "gamma-example.net", "delta-example.io"], os.path.join(out_dir, "train.parquet"))
make_split("te", ["heldout-one.com", "heldout-two.org", "heldout-three.net", "heldout-four.io"], os.path.join(out_dir, "test.parquet"))
with tarfile.open(os.path.join(out_dir, "replay_images.tar"), "w") as tf:
    tf.add(img_path, arcname="graphs/tiny.jpg")

scroll = pd.read_parquet(os.path.join(srcdir, "data", "screen_steps", "scroll.parquet"))
scroll.head(8).to_parquet(os.path.join(w, "bucket", "data", "screen_steps_v9", "dev.parquet"), index=False)
print("REHEARSAL_DATA_READY", out_dir)
PY

cat > "$W/bin/timeout" <<'PY'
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

BASE=$(sed -n 's/^base_commit: *"\([0-9a-f]*\)".*/\1/p' "$H/competition/submission.yaml")
PATCH_B64=$($V/python -c "import sys; sys.path.insert(0, '$REPO/gemini/scratch'); from make_replay_patch import build_combined_patch; print(build_combined_patch('$H')[2])")
OVERLAY_PATH="$HERE/speed/speed_overlay.patch"
DITHER_PATH="$REPO/gemini/scratch/dither_test/dither_overlay.patch"
OVERLAY_B64=$(gzip -9 -c "$OVERLAY_PATH" | base64 | tr -d '\n')
OVERLAY_SHA256=$(shasum -a 256 "$OVERLAY_PATH" | awk '{print $1}')
DITHER_OVERLAY_B64=$(gzip -9 -c "$DITHER_PATH" | base64 | tr -d '\n')
DITHER_OVERLAY_SHA256=$(shasum -a 256 "$DITHER_PATH" | awk '{print $1}')

FAKE_SOFT_TOKENS=${FAKE_SOFT_TOKENS-1120} $V/python "$HERE/replay_catcher.py" --serve "$SRCDIR/tiny" --catch-log "$W/caught_pushes.jsonl" > "$W/catcher.log" 2>&1 &
CATCHER=$!
SERVER_PID=""
trap 'kill $CATCHER $SERVER_PID 2>/dev/null' EXIT
for i in $(seq 90); do curl -sf -m 2 http://127.0.0.1:8000/health >/dev/null && break; sleep 1; done

VLLM_USE_V2_MODEL_RUNNER=1 VLLM_CMD="sleep 3600" LOG="$W/server_vllm.log" TRAINER_URL=http://127.0.0.1:9000/alive GONE_S=20 NEVER_S=300 POLL_S=2 \
  bash "$HERE/server_job.sh" > "$W/server.log" 2>&1 &
SERVER_PID=$!

run_replay() {
  local tag=$1
  mkdir -p "$W/tmp_$tag"
  PATH="$W/bin:$V:$PATH" \
  RUN_NAME=${NAME:-stage4} \
  DATA_NAME=screen_replay_v2 \
  STEPS=${ST:-2} \
  SAVE_STEPS=${SV:-2} \
  START_FROM=${START:-} \
  SPEED=1 \
  OVERLAY_B64="$OVERLAY_B64" \
  OVERLAY_SHA256="$OVERLAY_SHA256" \
  DITHER=1 \
  PUSH_CHANGED_ONLY=1 \
  DITHER_OVERLAY_B64="$DITHER_OVERLAY_B64" \
  DITHER_OVERLAY_SHA256="$DITHER_OVERLAY_SHA256" \
  SCORE_REPLAY=${SCR_R:-1} \
  SCORE_SCREEN_STEP=${SCR_S:-1} \
  JOB_BUDGET_S=${BUDGET_S:-0} \
  BASE="$BASE" \
  PATCH_B64="$PATCH_B64" \
  BUCKET="$W/bucket" \
  SRC="$W/src_$tag" \
  HALO_REPO="$H" \
  SERVER="http://127.0.0.1:8000" \
  MODEL="$SRCDIR/tiny" \
  PY="$V/python" \
  TMP_DIR="$W/tmp_$tag" \
  HF_HOME=~/.cache/huggingface \
  SKIP_DOWNLOAD=1 \
  SKIP_TRANSPORT=1 \
  EVAL_ARGS="--num_examples 4" \
  TRAIN="$V/python $HERE/replay_catcher.py --harness scripts/training/grpo/environmental.py" \
  EXTRA_TRAIN_ARGS="--model_name_or_path=$SRCDIR/tiny --use_liger_kernel=false --use_cpu=true --bf16=false --gradient_accumulation_steps=8 --rollout_actor_budget=4 --max_concurrent_rollouts=8" \
  bash "$HERE/trainer_job_replay.sh"
}

NAME=seed ST=2 SV=2 START= SCR_R=0 SCR_S=0 run_replay seed > "$W/seed.log" 2>&1
echo "seed exit $? (expected 0)"
NAME=stage4 ST=4 SV=2 START=seed:2 SCR_R=1 SCR_S=1 BUDGET_S=3600 run_replay stage4 > "$W/stage4.log" 2>&1
echo "stage4 exit $? (expected 0)"

echo "=== stage4 log highlights ==="
grep -E "SPEED_OVERLAY_SHA256|DITHER_OVERLAY_SHA256|DITHER_ON|PUSH_CHANGED_ONLY_ON|ROLLOUT_PUSH_VERIFIED|SPEED_CONFIG|PUSH |weight sync: sent|Weight-sync parity probe|REPLAY_SCORE|SCREEN_STEP_SCORE|PILOT_DONE|PILOT_FAILED" "$W/stage4.log" | cut -c1-240

echo "=== caught pushes ==="
cat "$W/caught_pushes.jsonl" 2>/dev/null | cut -c1-240 || true

$V/python - "$W" <<'PY'
import json, os, sys
w = sys.argv[1]
run = os.path.join(w, "bucket", "runs", "stage4")
for fn in ("step0.json", "step4.json", "screen_step_step4.json", "screen_step_step4.replies.jsonl", "push_step0.log", "push_step4.log"):
    p = os.path.join(run, fn)
    assert os.path.isfile(p) and os.path.getsize(p) > 0, f"missing or empty {p}"
pushes = [json.loads(line) for line in open(os.path.join(w, "caught_pushes.jsonl"))]
assert len(pushes) >= 4, f"expected >=4 real pushes (seed + step0 + train + step4), got {len(pushes)}"
for rec in pushes:
    assert rec["tensor_count"] > 0 and rec["matched_keys"] > 0, rec
    assert all(not n.endswith("embed_tokens.weight") for n in rec["tensor_names"]), "push_changed_only leaked embed_tokens"
print(f"REHEARSE_REPLAY_OK pushes={len(pushes)} tensor_counts={[p['tensor_count'] for p in pushes]}")
PY

for i in $(seq 30); do kill -0 $SERVER_PID 2>/dev/null || break; sleep 2; done
wait $SERVER_PID 2>/dev/null || true
SERVER_PID=""
grep -E "SERVER_" "$W/server.log" | tail -4
