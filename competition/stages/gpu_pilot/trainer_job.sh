#!/bin/bash
# Trainer side of the two-job pilot: environmental GRPO on Gemma 4 screen_step beside a vLLM server in another job.
# Cheap checks first, every failure ends the job with PILOT_FAILED, output goes to the bucket, the same RUN_NAME resumes.
# Every path and address can be overridden by environment variable, so rehearse.sh runs this same file on the Mac.
# SPEED=1 (launcher --speed): the trainer additionally applies the speed-switch overlay patch on top of the committed
# diff and trains with reuse_vision_features, skip_inactive_row_compute, no_grad_scoring_batch_size=8 and
# log_phase_times — only on the training legs' own config (every push, score, scan and probe uses the unswitched
# config exactly as before). If a training leg then dies before completing any step, the job retries ONCE without
# the switches (SPEED_FALLBACK, recorded in the run folder); a death after any step keeps today's resume behaviour.
set -u -o pipefail
: "${RUN_NAME:?}" "${BASE:?}" "${PATCH_B64:?}"
SPEED=${SPEED:-0}
DITHER=${DITHER:-0}; PUSH_CHANGED_ONLY=${PUSH_CHANGED_ONLY:-0}
STEPS=${STEPS:-20}; SAVE_STEPS=${SAVE_STEPS:-5}
BUCKET=${BUCKET:-/bucket}; SRC=${SRC:-/tmp/halo-src}; HALO_REPO=${HALO_REPO:-https://github.com/whitecircle/halo.git}
SERVER=${SERVER:-http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000}
MODEL=${MODEL:-google/gemma-4-26B-A4B-it}
PY=${PY:-python3}; TRAIN=${TRAIN:-torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py}
EXTRA_TRAIN_ARGS=${EXTRA_TRAIN_ARGS:-}; EVAL_ARGS=${EVAL_ARGS:---num_examples 0}
SERVER_WAIT_S=${SERVER_WAIT_S:-720}; HB_PORT=${HB_PORT:-9000}; TMP=${TMP_DIR:-/tmp}
RUN=$BUCKET/runs/$RUN_NAME
D=$BUCKET/data/${DATA_NAME:-screen_steps}
SCREENS=$D/dev.parquet            # practice screens: scored before and after training, and by SCORE_RUN
SCORE_AFTER=${SCORE_AFTER:-0}     # 1: score the untrained model before training and the last checkpoint after it
SCAN_REQUIRED=${SCAN_REQUIRED:-0} # 1: end the job instead of training on all rows when the scan gives no mixed list
JOB_BUDGET_S=${JOB_BUDGET_S:-0}   # the job's own time limit; training stops early enough to leave SCORE_RESERVE_S
SCORE_RESERVE_S=${SCORE_RESERVE_S:-720}; TRAIN_MIN_S=${TRAIN_MIN_S:-600}
SCORE_AT=${SCORE_AT:-}            # with SCORE_AFTER: also pause and score at these steps (increasing, below STEPS)
SKIP_SERVER_CHECKS=${SKIP_SERVER_CHECKS:-0}  # rehearsal only: skip the health wait and the screenshot-size check
JOB_START=$(date +%s)
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=${HF_HOME:-$TMP/hf}
# Plain SDPA: Halo's compiled FlexAttention kernel for Gemma 4 needs 144 KB of GPU shared memory, as data-center Blackwell
# has; the rtx-pro-6000 has 99 KB and the first forward dies ("No valid triton configs"). Seen 2026-12-04.
export HALO_FLEX_SLIDING=${HALO_FLEX_SLIDING:-0}

say() { echo "[$(date -u +%T)] $*"; }
die() { say "PILOT_FAILED $*"; exit 1; }
limit() { if command -v timeout >/dev/null; then timeout "$@"; else shift; "$@"; fi; }

say "PILOT_START run=$RUN_NAME steps=$STEPS"
# The server job watches this: when it stops answering, the server shuts itself down.
mkdir -p "$TMP/hb" && echo ok > "$TMP/hb/alive"
$PY -m http.server "$HB_PORT" --directory "$TMP/hb" > "$TMP/hb.log" 2>&1 &
HB=$!
MEM=""
SPEED_SMI=""; SPEED_SMI_COPY=""
trap ': > "$TMP/smi_stop" 2>/dev/null; kill $HB $MEM $SPEED_SMI $SPEED_SMI_COPY 2>/dev/null' EXIT

if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,memory.total --format=csv; fi
for f in train test; do [ -s "$D/$f.parquet" ] || die "data missing: $D/$f.parquet"; done
[ "$SCORE_AFTER" != 1 ] || [ -s "$SCREENS" ] || die "practice screens missing: $SCREENS"
mkdir -p "$RUN" && echo "$(date -u +%FT%TZ) steps=$STEPS base=$BASE" >> "$RUN/attempts.txt" || die "run directory not writable"

git clone --quiet "$HALO_REPO" "$SRC" || die "clone"
cd "$SRC" || die "cd"
git checkout --quiet "$BASE" || die "checkout $BASE"
echo "$PATCH_B64" | base64 -d | gunzip > "$TMP/pilot.patch" && git apply "$TMP/pilot.patch" || die "patch does not apply"
if [ "$SPEED" = 1 ]; then
  # The speed switches ride on top of the committed diff as an overlay; nothing was committed for them.
  : "${OVERLAY_B64:?SPEED=1 needs OVERLAY_B64}" "${OVERLAY_SHA256:?SPEED=1 needs OVERLAY_SHA256}"
  echo "$OVERLAY_B64" | base64 -d | gunzip > "$TMP/speed_overlay.patch" || die "speed overlay did not decode (sha256 $OVERLAY_SHA256)"
  GOT=$($PY -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$TMP/speed_overlay.patch") \
    || die "speed overlay hash could not be computed"
  [ "$GOT" = "$OVERLAY_SHA256" ] || die "speed overlay sha256 mismatch: decoded $GOT, expected $OVERLAY_SHA256"
  say "SPEED_OVERLAY_SHA256 $OVERLAY_SHA256"
  git apply --check "$TMP/speed_overlay.patch" && git apply "$TMP/speed_overlay.patch" \
    || die "speed overlay does not apply (sha256 $OVERLAY_SHA256)"
fi
if [ "$DITHER" = 1 ] || [ "$PUSH_CHANGED_ONLY" = 1 ]; then
  # Applied second so it works both on top of the speed overlay and on HEAD alone; fails early if it does not apply.
  : "${DITHER_OVERLAY_B64:?DITHER/PUSH_CHANGED_ONLY needs DITHER_OVERLAY_B64}" "${DITHER_OVERLAY_SHA256:?DITHER/PUSH_CHANGED_ONLY needs DITHER_OVERLAY_SHA256}"
  echo "$DITHER_OVERLAY_B64" | base64 -d | gunzip > "$TMP/dither_overlay.patch" || die "dither overlay did not decode (sha256 $DITHER_OVERLAY_SHA256)"
  GOT=$($PY -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$TMP/dither_overlay.patch") \
    || die "dither overlay hash could not be computed"
  [ "$GOT" = "$DITHER_OVERLAY_SHA256" ] || die "dither overlay sha256 mismatch: decoded $GOT, expected $DITHER_OVERLAY_SHA256"
  say "DITHER_OVERLAY_SHA256 $DITHER_OVERLAY_SHA256"
  git apply --check "$TMP/dither_overlay.patch" && git apply "$TMP/dither_overlay.patch" \
    || die "dither overlay does not apply (sha256 $DITHER_OVERLAY_SHA256)"
fi
export PYTHONPATH=$SRC
$PY -c "
import halo, pandas as pd
import halo.environments.tasks.screen_step
print('HALO_FROM', halo.__file__)
print('ROWS', len(pd.read_parquet('$D/train.parquet')), len(pd.read_parquet('$D/test.parquet')))
" || die "import or data read"
if [ "$SPEED" = 1 ]; then
  $PY -c "import halo.diagnostics.step_profile, halo.trainers.grpo.environmental.vision_rows, halo.models.attention.backend_setup, halo.trainers.grpo.environmental.trainer" \
    || die "the speed overlay did not bring halo's speed modules (trainer included)"
fi
CONFIG=$TMP/pilot.yaml
sed -e "s|http://localhost:8000|$SERVER|" -e "s|\./data/screen_steps/train\.parquet|$D/train.parquet|" \
  competition/configs/gemma4-26b-a4b-screen-step-lora-ep1.yaml > "$CONFIG"
grep -qF "$SERVER" "$CONFIG" && grep -qF "$D/train.parquet" "$CONFIG" || die "config rewrite"
if [ "$DITHER" = 1 ]; then
  echo "rollout_weight_dither: true" >> "$CONFIG"
  say "DITHER_ON rollout_weight_dither=true (fixed-dither bf16 weight push enabled)"
fi
if [ "$PUSH_CHANGED_ONLY" = 1 ]; then
  echo "rollout_push_changed_only: true" >> "$CONFIG"
  say "PUSH_CHANGED_ONLY_ON rollout_push_changed_only=true (sending LoRA fold targets only)"
fi
if [ "$DITHER" = 1 ] || [ "$PUSH_CHANGED_ONLY" = 1 ]; then
  $PY - "$CONFIG" "$DITHER" "$PUSH_CHANGED_ONLY" <<'PY' || die "dither/partial-push config rejected by Halo parser"
import sys
from trl import GRPOConfig
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
cfg_path, want_dither, want_changed = sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1"
parser = HaloArgumentParser((EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig, ModelArguments, ParallelismArguments))
_, _, async_cfg, _, _, _ = parser.parse_dict(parser.load_values([cfg_path]))
if want_dither and not getattr(async_cfg, "rollout_weight_dither", False):
    raise SystemExit("rollout_weight_dither did not parse as True")
if want_changed and not getattr(async_cfg, "rollout_push_changed_only", False):
    raise SystemExit("rollout_push_changed_only did not parse as True")
print(f"ROLLOUT_PUSH_VERIFIED dither={async_cfg.rollout_weight_dither} push_changed_only={async_cfg.rollout_push_changed_only}")
PY
fi
cp "$CONFIG" "$RUN/pilot.yaml"

DL=""
if [ -z "${SKIP_DOWNLOAD:-}" ]; then
  say "downloading $MODEL"
  $PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))" > "$TMP/dl.log" 2>&1 &
  DL=$!
fi

# SKIP_SERVER_CHECKS is a rehearsal hook: without REHEARSAL=1 (which a real launch never sets) it is ignored,
# so a real run always waits for the server and checks the screenshot size.
if [ "${SKIP_SERVER_CHECKS:-0}" = 1 ]; then
  if [ "${REHEARSAL:-0}" = 1 ]; then
    say "server checks skipped (REHEARSAL=1, rehearsal only)"
  else
    say "SKIP_SERVER_CHECKS ignored: a real run always checks the server"
    SKIP_SERVER_CHECKS=0
  fi
fi
if [ "$SKIP_SERVER_CHECKS" = 1 ]; then
  :
else
  say "waiting for the server at $SERVER"
  START=$(date +%s); BEAT=$START
  until curl -sf -m 5 "$SERVER/health" >/dev/null; do
    NOW=$(date +%s)
    [ $((NOW - START)) -gt "$SERVER_WAIT_S" ] && die "server not healthy after $SERVER_WAIT_S s"
    [ $((NOW - BEAT)) -ge 60 ] && { BEAT=$NOW; say "still waiting for the server ($((NOW - START)) s)"; }
    sleep 5
  done
  say "SERVER_HEALTHY after $(($(date +%s) - START)) s"
fi
if [ -n "$DL" ]; then
  while kill -0 "$DL" 2>/dev/null; do say "model download running"; sleep 30; done
  wait "$DL" || { tail -c 2000 "$TMP/dl.log"; die "model download"; }
  say "MODEL_READY"
fi

# One screenshot through the server must come back with exactly the image tokens the trainer's processor makes at the
# config's budget; otherwise every episode would be dropped from training.
if [ "$SKIP_SERVER_CHECKS" = 1 ]; then
  :
else
limit 300 $PY - "$CONFIG" "$D/test.parquet" "$SERVER" "$MODEL" <<'PY' || die "server and trainer disagree on screenshot size"
import base64, io, json, sys, urllib.request
import pandas as pd, yaml
from PIL import Image
from transformers import AutoProcessor
config, data, server, model = sys.argv[1:]
shot = pd.read_parquet(data).screenshot_b64.iloc[0]
processor = AutoProcessor.from_pretrained(model)
budget = yaml.safe_load(open(config)).get("image_max_soft_tokens")
if budget:
    processor.image_processor.max_soft_tokens = budget
image = Image.open(io.BytesIO(base64.b64decode(shot))).convert("RGB")
expected = int(processor.image_processor(images=[image], return_tensors="pt")["num_soft_tokens_per_image"].sum())
content = [{"type": "text", "text": "Describe."}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{shot}"}}]
body = json.dumps(dict(model=model, messages=[{"role": "user", "content": content}], max_tokens=1, temperature=0,
                       return_token_ids=True, logprobs=True)).encode()
request = urllib.request.Request(f"{server}/v1/chat/completions", body, {"Content-Type": "application/json"})
reply = json.load(urllib.request.urlopen(request, timeout=240))
found = sum(t == processor.image_token_id for t in reply["prompt_token_ids"])
print(f"IMAGE_TOKENS budget={budget} trainer={expected} server={found}")
sys.exit(0 if found == expected else 1)
PY
fi

if [ -z "${SKIP_TRANSPORT:-}" ]; then
  # Pushes the input embedding, unchanged, over the same NCCL path training uses: proves the two jobs can sync weights.
  transport() { limit 600 $PY scripts/profiling/weight_sync_transport.py --server_url "$SERVER" --backend vllm --model_id "$MODEL" --json "$@"; }
  if ! transport; then
    OWN=$(getent hosts "${HF_NETWORK_GROUP_PREFIX:-}trainer" | awk '{print $1; exit}')
    say "transport check failed; retrying with the group address $OWN"
    [ -n "$OWN" ] || die "weight-sync transport (no own address to retry with)"
    export VLLM_GROUP_HOST=$OWN
    transport --group_host "$OWN" || die "weight-sync transport"
  fi
  say "TRANSPORT_OK"
fi

# Scoring on the practice screens, strict, temperature 0. A part already saved is kept.
latest_checkpoint() { ls -d "$1"/train/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n | tail -1; }
score() {  # <label>: strict scores and the reply texts
  [ -s "$RUN/$1.json" ] && [ -s "$RUN/$1.replies.jsonl" ] && { say "SCORE $1 already saved"; return 0; }
  say "SCORE $1"
  limit 900 $PY scripts/environments/inference/eval_env.py --env_type screen_step --training_config "$CONFIG" \
    --env_kwargs '{"click_tolerance_px": 0, "text_match": "exact"}' --dataset "$SCREENS" --split train \
    --context_fields screenshot_b64 --group_by action_type --id_field id --base_url "$SERVER/v1" --model "$MODEL" \
    --temperature 0 --max_tokens 600 --max_workers 16 --output_path "$TMP/$1.json" --save_trajectories "$TMP/$1.traj.jsonl" \
    $EVAL_ARGS > "$TMP/$1.log" 2>&1 || { tail -n 20 "$TMP/$1.log" | cut -c1-300; cp "$TMP/$1.log" "$RUN/$1.log"; die "scoring $1"; }
  grep -E "^overall|^ +[a-z_]+: n=" "$TMP/$1.log" | cut -c1-200
  $PY - "$TMP/$1.traj.jsonl" "$RUN/$1.replies.jsonl" <<'PY' || die "replies of $1 not saved"
import json, sys
with open(sys.argv[2], "w") as out:
    for line in open(sys.argv[1]):
        e = json.loads(line)
        if e.get("type") == "episode":
            said = [m.get("content") for m in e.get("messages", []) if m.get("role") == "assistant"]
            out.write(json.dumps(dict(id=e["id"], reward=e["reward"], reply=said[-1] if said else None)) + "\n")
PY
  cp "$TMP/$1.json" "$RUN/$1.json" && cp "$TMP/$1.log" "$RUN/$1.log" || die "scores of $1 not saved"
  rm -f "$TMP/$1.traj.jsonl"
}
# The checkpoint is pushed to the same server by Halo's own resume (max_steps = the checkpoint's step, so it has nothing
# left to train), then scored. Nothing is written into the checkpoint's run.
push_checkpoint() {  # <run directory that holds the checkpoint> <step> <label (names the push log)>
  say "PUSH of checkpoint-$2 of run $(basename "$1")"
  rm -rf "$TMP/score_train"
  limit 600 $TRAIN "$CONFIG" $EXTRA_TRAIN_ARGS --output_dir="$TMP/score_train" --resume_from_checkpoint="$1/train/checkpoint-$2" \
    --max_steps="$2" --save_steps=100000 > "$TMP/push.log" 2>&1
  local rc=$? log=$RUN/push.log
  [ "$3" = trained ] || log=$RUN/push_$3.log
  cp "$TMP/push.log" "$log"
  grep -E "Resuming training|parity probe|weight sync: sent |IS trust region|[0-9]+/[0-9]+ \[" "$TMP/push.log" | tail -n 6 | cut -c1-260
  [ "$rc" = 0 ] || { tail -n 25 "$TMP/push.log" | cut -c1-300; die "weight push exited $rc"; }
  # Halo checks the first push itself against the trainer's log-probs. HF Trainer takes one more step after this
  # resume; nothing pushes after it, so the server keeps the checkpoint's weights.
  local proof=${PUSH_PROOF:-"Weight-sync parity probe: the engine's log-probs sit"}
  grep -qF "$proof" "$TMP/push.log" || die "no sign the weights were pushed (missing: $proof)"
  if [ "$DITHER" = 1 ] || [ "$PUSH_CHANGED_ONLY" = 1 ]; then
    local want_d=False want_p=False sync_line
    [ "$DITHER" = 1 ] && want_d=True
    [ "$PUSH_CHANGED_ONLY" = 1 ] && want_p=True
    sync_line=$(grep -oE "weight sync: sent [0-9]+/[0-9]+ dense tensors \(fold targets [0-9]+, dither=${want_d}, push_changed_only=${want_p}\)" "$TMP/push.log" | tail -n 1 || true)
    [ -n "$sync_line" ] || die "missing dense sync summary for dither=$want_d push_changed_only=$want_p"
    say "$sync_line"
    if [ "$PUSH_CHANGED_ONLY" = 1 ]; then
      local sent_n fold_f
      sent_n=$(printf '%s\n' "$sync_line" | sed -E 's#.*sent ([0-9]+)/[0-9]+ dense tensors.*#\1#')
      fold_f=$(printf '%s\n' "$sync_line" | sed -E 's#.*fold targets ([0-9]+),.*#\1#')
      [ "$sent_n" = "$fold_f" ] || die "push_changed_only expected sent ($sent_n) == fold targets ($fold_f)"
    fi
  fi
  say "PUSH_DONE"
}
push_and_score() {  # <run directory that holds the checkpoint> <step> <label>
  [ -s "$RUN/$3.json" ] && [ -s "$RUN/$3.replies.jsonl" ] && { say "SCORE $3 already saved"; return 0; }
  push_checkpoint "$1" "$2" "$3"
  score "$3"
}
compare() {  # <untrained label> <trained label>
  $PY - "$RUN/$1.replies.jsonl" "$RUN/$2.replies.jsonl" "$2" <<'PY' || die "comparison"
import json, math, sys
a, b = ({r["id"]: r for r in map(json.loads, open(p))} for p in sys.argv[1:3])
assert set(a) == set(b), "the two scorings cover different screens"
right = lambda r: r["reward"] is not None and r["reward"] > 0.999
def malformed(r):  # not the asked {"thought": ..., "action": {...}} shape
    try:
        return not isinstance(json.loads(r["reply"])["action"], dict)
    except Exception:
        return True
won = sum(right(b[i]) and not right(a[i]) for i in a); lost = sum(right(a[i]) and not right(b[i]) for i in a)
p = min(1.0, 2 * sum(math.comb(won + lost, k) for k in range(min(won, lost) + 1)) / 2 ** (won + lost)) if won + lost else 1.0
print(f"SCORE_SUMMARY {sys.argv[3]} screens {len(a)}  untrained right {sum(map(right, a.values()))}  trained right {sum(map(right, b.values()))}  "
      f"only trained {won}  only untrained {lost}  p={p:.3f}  replies changed {sum(a[i]['reply'] != b[i]['reply'] for i in a)}  "
      f"malformed {sum(map(malformed, a.values()))} -> {sum(map(malformed, b.values()))}")
PY
}

# Score a finished run's trained weights (SCORE_RUN=<run name>) without training.
if [ -n "${SCORE_RUN:-}" ]; then
  FROM_RUN=$BUCKET/runs/$SCORE_RUN
  [ -s "$SCREENS" ] || die "practice screens missing: $SCREENS"
  CKPT=$(latest_checkpoint "$FROM_RUN")
  [ -n "$CKPT" ] || die "no checkpoint in run $SCORE_RUN"
  if [ "$(cat "$FROM_RUN/train_data.txt" 2>/dev/null)" = mixed ]; then
    sed -e "s|$D/train.parquet|$FROM_RUN/train_mixed.parquet|" "$CONFIG" > "$CONFIG.mixed" && mv "$CONFIG.mixed" "$CONFIG"
    grep -qF "$FROM_RUN/train_mixed.parquet" "$CONFIG" || die "config rewrite to the mixed list"
  fi
  cp "$CONFIG" "$RUN/score.yaml"
  score untrained
  push_and_score "$FROM_RUN" "$CKPT" trained
  compare untrained trained
  say "PILOT_DONE"
  exit 0
fi

if [ "$SCORE_AFTER" = 1 ]; then
  say "base eval of the grading screens skipped: this run is judged on the practice screens"
elif [ -s "$RUN/base_eval.json" ]; then
  say "base eval already in the run directory; skipped"
else
  say "base eval (strict, temperature 0, held-out sites)"
  # Not fatal: the training run is the point, and a failed eval can be redone later.
  limit 900 $PY scripts/environments/inference/eval_env.py --env_type screen_step --training_config "$CONFIG" \
    --env_kwargs '{"click_tolerance_px": 0, "text_match": "exact"}' --dataset "$D/test.parquet" --split train \
    --context_fields screenshot_b64 --group_by action_type --id_field id --base_url "$SERVER/v1" --model "$MODEL" \
    --temperature 0 --max_tokens 600 --max_workers 16 --output_path "$RUN/base_eval.json" $EVAL_ARGS > "$TMP/base_eval.log" 2>&1
  EVAL_RC=$?
  tail -n 25 "$TMP/base_eval.log" | cut -c1-300
  cp "$TMP/base_eval.log" "$RUN/base_eval.log"
  say "BASE_EVAL_EXIT=$EVAL_RC"
fi

# Gap probe (probe_gap.py, RESULTS_halo.md §92-95): earlier runs skipped every update because the server read
# screenshots unlike the trainer. Before training with Halo's own band, the probe measures the gap on this server; its
# verdict is saved and a continued run keeps it. The probe rescores the server's replies with the BASE model, so it is only
# valid while the server still holds base weights (probe_gap.py docstring): a START_FROM run (stage 2) therefore runs it
# FIRST, before pushing the start checkpoint (main2's first attempt ran it after the push and measured trained-vs-base,
# a false stop, RESULTS_halo.md §266). The saved verdict says so ("fresh_base"); a START_FROM run ignores a saved verdict
# without that mark.
run_probe() {
  [ "${PROBE:-1}" = 1 ] || return 0
  : "${PROBE_B64:?}"
  local VERDICT="" PROBE_DATA PROBE_RC
  if [ -s "$RUN/probe_gap.json" ]; then
    if [ -z "$START_FROM" ] || $PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("fresh_base") else 1)' "$RUN/probe_gap.json"; then
      VERDICT=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["verdict"])' "$RUN/probe_gap.json") \
        && say "probe verdict of an earlier attempt kept: $VERDICT"
    else
      say "probe verdict of an earlier attempt IGNORED: not measured on a fresh base-weight server"
    fi
  fi
  if [ -z "$VERDICT" ]; then
    PROBE_DATA=$D/train.parquet
    [ "$(cat "$RUN/train_data.txt" 2>/dev/null)" = mixed ] && [ -s "$RUN/train_mixed.parquet" ] && PROBE_DATA=$RUN/train_mixed.parquet
    echo "$PROBE_B64" | base64 -d | gunzip > "$TMP/probe_gap.py" || die "probe script"
    say "PROBE_START data=$PROBE_DATA"
    limit 900 $PY "$TMP/probe_gap.py" "$CONFIG" "$PROBE_DATA" "$SERVER" "$MODEL" "$TMP/probe_gap.json" 2>&1
    PROBE_RC=$?
    case $PROBE_RC in 0) VERDICT=train ;; 3) VERDICT=stop ;; *) die "gap probe failed (exit $PROBE_RC)" ;; esac
    $PY - "$TMP/probe_gap.json" "${START_FROM:+1}" <<'PY' || die "probe result not marked"
import json, sys
d = json.load(open(sys.argv[1])); d["fresh_base"] = bool(sys.argv[2]) or d.get("fresh_base", True); json.dump(d, open(sys.argv[1], "w"))
PY
    cp "$TMP/probe_gap.json" "$RUN/probe_gap.json" || die "probe result not saved"
  fi
  if [ "$VERDICT" = stop ]; then say "PILOT_DONE the gap probe says do not train"; exit 0; fi
}

# Stage 2 (START_FROM=<run>:<step>, e.g. main1:250): this run continues another run's checkpoint. The scan below must judge the
# screens against THOSE weights, not the base model, so the checkpoint is pushed to the server first and scored on the practice
# screens under the label "untrained" (the step-0 reference of this run; the later comparison reads it). The checkpoint is
# resumed on the data its own run used (as SCORE_RUN does). It is copied into this run only after the scan, because a run that
# already has checkpoints skips the scan.
START_FROM=${START_FROM:-}; SRC_RUN=""; SRC_STEP=""
if [ -n "$START_FROM" ]; then
  [ "$SCORE_AFTER" = 1 ] || die "START_FROM needs SCORE_AFTER=1"
  SRC_RUN=$BUCKET/runs/${START_FROM%%:*}; SRC_STEP=${START_FROM##*:}
  [ -d "$SRC_RUN/train/checkpoint-$SRC_STEP" ] || die "START_FROM: no checkpoint-$SRC_STEP in $SRC_RUN"
  if [ "$(cat "$SRC_RUN/train_data.txt" 2>/dev/null)" = mixed ]; then SRC_DATA=$SRC_RUN/train_mixed.parquet
  else SRC_DATA=$BUCKET/data/${START_DATA_NAME:?START_FROM needs START_DATA_NAME (the data of ${START_FROM%%:*})}/train.parquet; fi
  [ -s "$SRC_DATA" ] || die "START_FROM: data of the source run missing: $SRC_DATA"
  run_probe   # server is at base weights here: nothing has been pushed yet
  if ls -d "$RUN"/train/checkpoint-* >/dev/null 2>&1; then
    say "START_FROM: this run already has checkpoints; its training resume pushes them"
  else
    CONFIG_NEW=$CONFIG; CONFIG=$TMP/start.yaml
    sed -e "s|$D/train.parquet|$SRC_DATA|" "$CONFIG_NEW" > "$CONFIG"; grep -qF "$SRC_DATA" "$CONFIG" || die "config rewrite for START_FROM"
    if [ -s "$RUN/untrained.json" ] && [ -s "$RUN/untrained.replies.jsonl" ]; then
      # Scored by an earlier attempt, but this server is fresh (base weights). A scan still to run must see the start
      # checkpoint, so it is pushed again (no new score); a finished scan needs nothing: training's resume pushes.
      if [ ! -s "$RUN/train_data.txt" ] && [ "${SCAN:-1}" = 1 ]; then
        say "START_FROM: scan still to run on a fresh server: pushing the start checkpoint again"
        push_checkpoint "$SRC_RUN" "$SRC_STEP" untrained_again
      else
        say "START_FROM: already scored, scan finished by an earlier attempt"
      fi
    else
      push_and_score "$SRC_RUN" "$SRC_STEP" untrained
    fi
    CONFIG=$CONFIG_NEW
  fi
fi

# Mixed-screen scan: the untrained model tries every training screen SCAN_K times under the training run's own sampling
# and reward; training then uses only the screens whose attempts did not all score alike (the others give no gradient).
# Done in parts that are saved as they finish, so a cut job resumes; bounded by SCAN_BUDGET_S; never fatal (on any
# trouble training uses all rows). The choice is written once and a continued run keeps it.
SCAN=${SCAN:-1}; SCAN_K=${SCAN_K:-8}; SCAN_BUDGET_S=${SCAN_BUDGET_S:-1200}; SCAN_CHUNK=${SCAN_CHUNK:-38}
SCAN_ROWS=${SCAN_ROWS:-0}; MIN_MIXED=${MIN_MIXED:-8}
ALL_ROWS=$D/train.parquet; MIXED_ROWS=$RUN/train_mixed.parquet
# A new run may take over the screen choice of an earlier one instead of scanning again.
FROM=${REUSE_SCAN_FROM:-}
if [ -n "$FROM" ] && [ ! -s "$RUN/train_data.txt" ]; then
  [ -s "$BUCKET/runs/$FROM/train_data.txt" ] || die "no screen choice to take from run $FROM"
  if [ "$(cat "$BUCKET/runs/$FROM/train_data.txt")" = mixed ]; then cp "$BUCKET/runs/$FROM/train_mixed.parquet" "$MIXED_ROWS" || die "copy of the mixed list"; fi
  cp "$BUCKET/runs/$FROM/train_data.txt" "$RUN/train_data.txt" || die "copy of the screen choice"
  say "SCAN choice taken from run $FROM"
fi
if [ -s "$RUN/train_data.txt" ]; then
  say "SCAN choice of an earlier attempt kept: $(cat "$RUN/train_data.txt")"
elif ls -d "$RUN"/train/checkpoint-* >/dev/null 2>&1; then
  say "SCAN skipped: this run already has checkpoints trained on all rows"
elif [ "$SCAN" = 1 ]; then
  mkdir -p "$RUN/scan" "$TMP/scan"
  $PY - "$ALL_ROWS" "$TMP/scan" "$SCAN_CHUNK" "$SCAN_ROWS" <<'PY' || say "SCAN_SPLIT_FAILED"
import sys
import pandas as pd
rows = pd.read_parquet(sys.argv[1]).sample(frac=1, random_state=0)  # shuffled, so a cut-off scan is a fair sample
size, limit = int(sys.argv[3]), int(sys.argv[4])
rows = rows.head(limit) if limit else rows
for n, start in enumerate(range(0, len(rows), size)):
    rows.iloc[start:start + size].to_parquet(f"{sys.argv[2]}/part_{n:03d}.parquet")
print(f"SCAN_PARTS {-(-len(rows) // size)} of up to {size} screens, {len(rows)} screens")
PY
  SCAN_START=$(date +%s)
  for part in "$TMP"/scan/part_*.parquet; do
    [ -s "$part" ] || break
    name=$(basename "$part" .parquet)
    [ -s "$RUN/scan/$name.json" ] && { say "SCAN $name already done"; continue; }
    used=$(($(date +%s) - SCAN_START))
    [ "$used" -ge "$SCAN_BUDGET_S" ] && { say "SCAN_BUDGET reached after $used s; choosing from the parts done"; break; }
    # A part prints nothing while it runs: its own limit stays under the launcher's 12-minute silence cancel.
    left=$((SCAN_BUDGET_S - used + 120)); [ "$left" -gt 600 ] && left=600
    if limit "$left" $PY scripts/environments/inference/eval_env.py --env_type screen_step --training_config "$CONFIG" \
      --dataset "$part" --split train --context_fields screenshot_b64 --group_by action_type --id_field id --base_url "$SERVER/v1" \
      --model "$MODEL" --num_examples 0 --num_samples "$SCAN_K" --max_workers 32 --output_path "$TMP/scan/$name.json" \
      --save_trajectories "$TMP/scan/$name.traj.jsonl" > "$TMP/scan/$name.log" 2>&1 && [ -s "$TMP/scan/$name.json" ]; then
      # The attempts' texts without the screenshots: for reading failures, and as ready-made right/wrong pairs.
      $PY - "$TMP/scan/$name.traj.jsonl" "$RUN/scan/$name.replies.jsonl" <<'PY' || say "SCAN_REPLIES_NOT_SAVED $name"
import json, sys
with open(sys.argv[2], "w") as out:
    for line in open(sys.argv[1]):
        e = json.loads(line)
        if e.get("type") == "episode":
            said = [m.get("content") for m in e.get("messages", []) if m.get("role") == "assistant"]
            out.write(json.dumps(dict(id=e["id"], sample=e["sample_index"], reward=e["reward"], reply=said[-1] if said else None)) + "\n")
PY
      # Scores only: the dump also holds every attempt's screenshot (about 0.5 GB over all screens).
      $PY -c 'import json, sys
keep = lambda s: {k: s[k] for k in ("reward", "success", "error", "generation_error") if k in s}
json.dump([dict(id=r["id"], group=r["group"], samples=[keep(s) for s in r["samples"]]) for r in json.load(open(sys.argv[1]))], open(sys.argv[2], "w"))' \
        "$TMP/scan/$name.json" "$TMP/scan/$name.scores" && mv "$TMP/scan/$name.scores" "$RUN/scan/$name.json" || { say "SCAN_PART_FAILED $name (scores not saved)"; break; }
      rm -f "$TMP/scan/$name.json" "$TMP/scan/$name.traj.jsonl"
      grep -E "^overall" "$TMP/scan/$name.log" | cut -c1-200
      say "SCAN $name done at $(($(date +%s) - SCAN_START)) s"
    else
      tail -n 15 "$TMP/scan/$name.log" | cut -c1-300; cp "$TMP/scan/$name.log" "$RUN/scan/$name.log"
      say "SCAN_PART_FAILED $name; choosing from the parts done"
      break
    fi
  done
  $PY - "$ALL_ROWS" "$RUN/scan" "$MIXED_ROWS" "$RUN/train_data.txt" "$MIN_MIXED" "$SCAN_REQUIRED" <<'PY' || { [ "$SCAN_REQUIRED" != 1 ] || die "no usable mixed list; the same run name continues the scan"; say "SCAN_CHOICE_FAILED; training on all rows"; }
import collections, glob, json, sys
import pandas as pd
rows = pd.read_parquet(sys.argv[1])
kinds, mixed = collections.defaultdict(collections.Counter), []
for path in sorted(glob.glob(sys.argv[2] + "/part_*.json")):
    for result in json.load(open(path)):
        rewards = [s["reward"] for s in result["samples"] if s.get("reward") is not None and "error" not in s and "generation_error" not in s]
        if len(rewards) < 2:
            verdict = "unscored"
        elif max(rewards) - min(rewards) > 1e-9:
            verdict = "mixed"
            mixed.append(result["id"])
        else:
            verdict = "all_right" if rewards[0] > 0.999 else "all_wrong" if rewards[0] < 1e-9 else "all_partial"
        kinds[result["group"]][verdict] += 1
total = sum(kinds.values(), collections.Counter())
print(f"SCAN_SUMMARY screens {sum(total.values())}/{len(rows)} {dict(total)}")
for kind, count in sorted(kinds.items()):
    print(f"SCAN_KIND {kind} {dict(count)}")
chosen = rows[rows.id.isin(mixed)]
if len(chosen) >= int(sys.argv[5]):
    chosen.to_parquet(sys.argv[3])
    choice = "mixed"
else:
    choice = "all"
    if sys.argv[6] == "1":
        sys.exit(f"SCAN_CHOICE refused: {len(chosen)} mixed screens, at least {sys.argv[5]} needed")
open(sys.argv[4], "w").write(choice + "\n")
print(f"SCAN_CHOICE {choice}: {len(chosen)} mixed screens (at least {sys.argv[5]} needed)")
PY
fi
if [ "$(cat "$RUN/train_data.txt" 2>/dev/null)" = mixed ]; then
  [ -s "$MIXED_ROWS" ] || die "the mixed list is recorded but missing: $MIXED_ROWS"
  sed -e "s|$ALL_ROWS|$MIXED_ROWS|" "$CONFIG" > "$CONFIG.mixed" && mv "$CONFIG.mixed" "$CONFIG"
  grep -qF "$MIXED_ROWS" "$CONFIG" || die "config rewrite to the mixed list"
fi
cp "$CONFIG" "$RUN/pilot.yaml"
say "TRAIN_DATA $(grep -A1 '^dataset:' "$CONFIG" | tail -n 1)"

# The speed switches ride ONLY on the training legs' config; every push, score, scan and probe uses $CONFIG
# exactly as before. A fallback swaps TRAIN_CFG back to $CONFIG (the overlay is default-off in halo, so the
# unswitched legs run today's code paths byte for byte).
TRAIN_CFG=$CONFIG
if [ "$SPEED" = 1 ]; then
  SPEED_CFG=${CONFIG%.yaml}.speed.yaml   # halo reads a config only if its name ends in .yaml
  cp "$CONFIG" "$SPEED_CFG"
  cat >> "$SPEED_CFG" <<'YAML'
reuse_vision_features: true
skip_inactive_row_compute: true
no_grad_scoring_batch_size: 8
log_phase_times: true
YAML
  cp "$SPEED_CFG" "$RUN/pilot_speed.yaml"
  TRAIN_CFG=$SPEED_CFG
  say "SPEED_CONFIG reuse_vision_features=true skip_inactive_row_compute=true no_grad_scoring_batch_size=8 log_phase_times=true"
fi

[ -n "$START_FROM" ] || run_probe
if [ -n "$START_FROM" ] && ! ls -d "$RUN"/train/checkpoint-* >/dev/null 2>&1; then
  mkdir -p "$RUN/train" && cp -r "$SRC_RUN/train/checkpoint-$SRC_STEP" "$RUN/train/checkpoint-$SRC_STEP.part" \
    && mv "$RUN/train/checkpoint-$SRC_STEP.part" "$RUN/train/checkpoint-$SRC_STEP" || die "copy of the start checkpoint"
  say "SEED checkpoint-$SRC_STEP of $(basename "$SRC_RUN") is now this run's checkpoint-$SRC_STEP"
fi
[ "$SCORE_AFTER" != 1 ] || score untrained   # before training: the server holds the base weights, or the START_FROM checkpoint (then already scored)

if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > "$TMP/mem.log" 2>&1 &
  MEM=$!
fi
# Utilisation+memory every 10 s into the run folder (SPEED=1): a background sampler on a redirected fd,
# copied once a minute and at the end — it can never fail the training or hold the job's console open.
if [ "$SPEED" = 1 ] && command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv,nounits -l 10 > "$TMP/speed_smi.csv" 2>/dev/null &
  SPEED_SMI=$!
  ( while [ ! -f "$TMP/smi_stop" ]; do sleep 60; cp "$TMP/speed_smi.csv" "$RUN/nvidia_smi.csv" 2>/dev/null || :; done ) > /dev/null 2>&1 &
  SPEED_SMI_COPY=$!
fi
# The final score_last must fit inside the time the job still owes after training stops: the push is bounded
# at 600 s and the score at 900 s, so the reserve is floored at 1560 s (600 + 900 + 60 for the comparison and
# the final saves). The launcher leaves SCORE_RESERVE_S unset and the 720 s default would let the job's own
# timeout kill the final push or score mid-run — no PILOT_DONE, the money already spent. The reserve only
# feeds train_to's limit, so the floor only applies to a job with a budget.
if [ "$JOB_BUDGET_S" -gt 0 ] && [ "$SCORE_RESERVE_S" -lt 1560 ]; then
  say "SCORE_RESERVE_S raised $SCORE_RESERVE_S -> 1560 (push limit 600 s + score limit 900 s + 60 s)"
  SCORE_RESERVE_S=1560
fi
# Training runs in legs: up to each step of SCORE_AT, then to STEPS, each resumed from the run's last checkpoint.
CUT=0; RC=0
train_to() {  # <step>: sets RC and CUT; returns 1 when the job has too little time left to start
  local limit=0 bound="" began
  if [ "$JOB_BUDGET_S" -gt 0 ]; then
    limit=$((JOB_BUDGET_S - ($(date +%s) - JOB_START) - SCORE_RESERVE_S))
    [ "$limit" -ge "$TRAIN_MIN_S" ] || { say "only $limit s left for training"; return 1; }
    bound="timeout -k 120 $limit"
  fi
  say "TRAIN_START to_step=$1 limit_s=$limit from_checkpoint=$(latest_checkpoint "$RUN")"
  began=$(date +%s)
  if [ "$SPEED" = 1 ]; then
    # tee keeps the console stream today's watcher needs; the copy lets the fallback tell whether any step
    # completed before the leg died (HF logs one dict per step: logging_steps=1, logging_first_step=true).
    { $bound $TRAIN "$TRAIN_CFG" $EXTRA_TRAIN_ARGS --output_dir="$RUN/train" --resume_from_checkpoint=true --max_steps="$1" --save_steps="$SAVE_STEPS" 2>&1; } | tee "$TMP/train_leg.log"
  else
    $bound $TRAIN "$TRAIN_CFG" $EXTRA_TRAIN_ARGS --output_dir="$RUN/train" --resume_from_checkpoint=true --max_steps="$1" --save_steps="$SAVE_STEPS" 2>&1
  fi
  RC=$?
  say "TRAIN_EXIT_CODE=$RC"
  if [ "$limit" -gt 0 ] && { [ "$RC" = 124 ] || [ "$RC" = 137 ]; } && [ $(($(date +%s) - began)) -ge "$limit" ]; then
    CUT=1; RC=0; say "TRAIN_TIME_LIMIT reached after $limit s"
  fi
}
score_last() {  # push the run's last checkpoint, score it and compare with the untrained model
  local at; at=$(latest_checkpoint "$RUN")
  [ -n "$at" ] || { say "no checkpoint to score"; return 0; }
  push_and_score "$RUN" "$at" "trained_step$at"
  compare untrained "trained_step$at"
}
train_legs() {  # every leg this attempt owes: 0 done (or halted cleanly), 1 a leg failed, 2 too little time
  HALTED=0  # a leg that was cut or stopped early ends the training; its checkpoint is still scored below
  if [ "$SCORE_AFTER" = 1 ]; then
    for AT in $SCORE_AT; do
      [ "$AT" -lt "$STEPS" ] || continue
      HAVE=$(latest_checkpoint "$RUN"); HAVE=${HAVE:-0}
      [ "$HAVE" -le "$AT" ] || continue       # an earlier attempt went past this step
      if [ "$HAVE" -lt "$AT" ]; then
        train_to "$AT" || { HALTED=1; break; }
        [ "$RC" = 0 ] || return 1
        HAVE=$(latest_checkpoint "$RUN")
        { [ "$CUT" = 0 ] && [ "${HAVE:-0}" -ge "$AT" ]; } || { HALTED=1; break; }
      fi
      score_last
    done
  fi
  if [ "$HALTED" = 0 ]; then
    train_to "$STEPS" || return 2
  fi
  return 0
}
SEED_CKPT=$(latest_checkpoint "$RUN")  # nothing this attempt has trained yet; a new checkpoint means steps were taken
train_legs; LEGS_RC=$?
# The one-shot speed fallback: a leg died (LEGS_RC=1 from a score-at leg, or a non-zero RC after the final
# leg — train_to's own return only signals the time-shortage path), NOTHING durable exists from it (no new
# checkpoint) and its log shows no completed step (HF logs one dict per step) — so retry once with today's
# unswitched config. A death after any step, a time cut or a second death keeps today's behaviour: die, resume.
if [ "$SPEED" = 1 ] && { [ "$LEGS_RC" = 1 ] || [ "$RC" != 0 ]; } && [ "$TRAIN_CFG" != "$CONFIG" ] \
   && [ "$SEED_CKPT" = "$(latest_checkpoint "$RUN")" ] \
   && [ -s "$TMP/train_leg.log" ] \
   && ! grep -q "'loss':" "$TMP/train_leg.log"; then
  say "SPEED_FALLBACK: training with the speed switches exited $RC before completing a step; retrying once without them"
  echo "$(date -u +%FT%TZ) SPEED_FALLBACK rc=$RC before any completed step; training retried once without the speed switches" >> "$RUN/speed.txt"
  cp "$TMP/train_leg.log" "$RUN/train_flags_failed.log" 2>/dev/null || :
  cp "$TRAIN_CFG" "$RUN/pilot_speed_failed.yaml" 2>/dev/null || :
  TRAIN_CFG=$CONFIG
  RC=0; CUT=0
  train_legs; LEGS_RC=$?
fi
if [ "$LEGS_RC" != 0 ]; then
  [ "$LEGS_RC" = 2 ] && die "not enough time left to train; give the job a longer limit"
  die "training exited $RC"
fi
[ -n "$MEM" ] && kill "$MEM" 2>/dev/null
[ -n "${SPEED_SMI:-}" ] && kill "$SPEED_SMI" 2>/dev/null
[ -n "${SPEED_SMI_COPY:-}" ] && { : > "$TMP/smi_stop"; kill "$SPEED_SMI_COPY" 2>/dev/null; }
[ -s "$TMP/speed_smi.csv" ] && cp "$TMP/speed_smi.csv" "$RUN/nvidia_smi.csv" 2>/dev/null || :
[ -s "$TMP/mem.log" ] && say "PEAK_GPU_MEM_MiB=$(sort -n "$TMP/mem.log" | tail -1)"
$PY - "$RUN/train" <<'PY' || true
import glob, json, re, sys
states = sorted(glob.glob(sys.argv[1] + "/checkpoint-*/trainer_state.json"), key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)))
if states:
    state = json.load(open(states[-1]))
    print("SUMMARY global_step", state["global_step"])
    for row in state["log_history"]:
        keep = {k: v for k, v in row.items() if re.search(r"^step$|^loss$|grad_norm|masked_frac|is_ratio_mean|reward|invalid|logratio_mean|latency", k)}
        print("SUMMARY_ROW", json.dumps(keep)[:900])
PY
[ "$RC" = 0 ] || die "training exited $RC"
LAST=$(latest_checkpoint "$RUN")
if [ "$CUT" = 0 ] && [ "${LAST:-0}" -lt "$STEPS" ]; then
  say "TRAIN_SHORT training ended on its own with checkpoint ${LAST:-none} of $STEPS (early stop: see the log)"
fi
[ "$SCORE_AFTER" != 1 ] || score_last
if [ "$CUT" = 1 ]; then say "PILOT_DONE partial: checkpoint ${LAST:-none} of $STEPS; the same run name continues"; else say "PILOT_DONE"; fi
