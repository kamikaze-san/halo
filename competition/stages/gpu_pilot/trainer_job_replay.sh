#!/bin/bash
# Trainer side of the two-job stage-4 replay run: environmental GRPO on Gemma 4 screen_replay beside a vLLM server.
# Derived from trainer_job.sh and trainer_job_replay.sh: unpacks replay_images.tar to local NVMe, supports SPEED=1,
# DITHER=1, PUSH_CHANGED_ONLY=1 overlays with fail-early checks and log proof checks, START_FROM (e.g. main3:500),
# scores held-out replay episodes at start and end, and also scores screen_steps_v9 dev (482 single screens) at end
# with the final checkpoint pushed unless time is short.
set -u -o pipefail
: "${RUN_NAME:?}" "${BASE:?}" "${PATCH_B64:?}"
SPEED=${SPEED:-0}
DITHER=${DITHER:-0}; PUSH_CHANGED_ONLY=${PUSH_CHANGED_ONLY:-0}
STEPS=${STEPS:-510}; SAVE_STEPS=${SAVE_STEPS:-5}
BUCKET=${BUCKET:-/bucket}; SRC=${SRC:-/tmp/halo-src}; HALO_REPO=${HALO_REPO:-https://github.com/whitecircle/halo.git}
SERVER=${SERVER:-http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000}
MODEL=${MODEL:-google/gemma-4-26B-A4B-it}
PY=${PY:-python3}; TRAIN=${TRAIN:-torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py}
EXTRA_TRAIN_ARGS=${EXTRA_TRAIN_ARGS:-}; EVAL_ARGS=${EVAL_ARGS:---num_examples 0}
SERVER_WAIT_S=${SERVER_WAIT_S:-720}; HB_PORT=${HB_PORT:-9000}; TMP=${TMP_DIR:-/tmp}
RUN=$BUCKET/runs/$RUN_NAME
D=$BUCKET/data/${DATA_NAME:-screen_replay_v2}
IMAGES_DIR=$TMP/replay_images
SCREENS=$D/test.parquet
V9_SCREENS=${V9_SCREENS:-$BUCKET/data/screen_steps_v9/dev.parquet}
BASE_EVAL=${BASE_EVAL:-0}
PROBE=${PROBE:-0}
SCAN=${SCAN:-0}
SCORE_AFTER=${SCORE_AFTER:-0}
SCORE_REPLAY=${SCORE_REPLAY:-1}
SCORE_SCREEN_STEP=${SCORE_SCREEN_STEP:-1}
SCORE_AT=${SCORE_AT:-}
JOB_BUDGET_S=${JOB_BUDGET_S:-0}
SCORE_RESERVE_S=${SCORE_RESERVE_S:-1560}; TRAIN_MIN_S=${TRAIN_MIN_S:-600}; REPLAY_MIN_S=${REPLAY_MIN_S:-300}; SCREEN_STEP_MIN_S=${SCREEN_STEP_MIN_S:-420}
JOB_START=$(date +%s)
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=${HF_HOME:-$TMP/hf}
export HALO_FLEX_SLIDING=${HALO_FLEX_SLIDING:-0}

say() { echo "[$(date -u +%T)] $*"; }
die() { say "PILOT_FAILED $*"; exit 1; }
limit() { if command -v timeout >/dev/null; then timeout "$@"; else shift; "$@"; fi; }

say "PILOT_START run=$RUN_NAME steps=$STEPS data=${DATA_NAME:-screen_replay_v2}"
mkdir -p "$TMP/hb" && echo ok > "$TMP/hb/alive"
# [modal] HB_BIND: optional --bind for the heartbeat server; unset on Hugging Face (same behaviour as before).
# Modal's i6pn network is IPv6-only, so the Modal launcher passes HB_BIND="::" to serve the trainer's i6pn address.
if [ -n "${HB_BIND:-}" ]; then
  $PY -m http.server "$HB_PORT" --bind "$HB_BIND" --directory "$TMP/hb" > "$TMP/hb.log" 2>&1 &
else
  $PY -m http.server "$HB_PORT" --directory "$TMP/hb" > "$TMP/hb.log" 2>&1 &
fi
HB=$!
MEM=""
SPEED_SMI=""; SPEED_SMI_COPY=""
trap ': > "$TMP/smi_stop" 2>/dev/null; kill $HB $MEM $SPEED_SMI $SPEED_SMI_COPY 2>/dev/null' EXIT

if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,memory.total --format=csv; fi
for f in train test; do [ -s "$D/$f.parquet" ] || die "data missing: $D/$f.parquet"; done
[ -s "$D/replay_images.tar" ] || die "images archive missing: $D/replay_images.tar"
mkdir -p "$RUN" && echo "$(date -u +%FT%TZ) steps=$STEPS base=$BASE" >> "$RUN/attempts.txt" || die "run directory not writable"

DATA_SHA=$($PY - "$D/train.parquet" <<'PY'
import hashlib, sys
print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())
PY
)
[ -n "$DATA_SHA" ] || die "could not hash $D/train.parquet"
if [ -s "$RUN/data_sha256.txt" ]; then
  PREV_SHA=$(cat "$RUN/data_sha256.txt")
  [ "$PREV_SHA" = "$DATA_SHA" ] || die "data_sha256 mismatch for RUN_NAME=$RUN_NAME ($PREV_SHA != $DATA_SHA); use a fresh --run-name after repacking data"
else
  printf '%s\n' "$DATA_SHA" > "$RUN/data_sha256.txt"
fi

START_FROM=${START_FROM:-}; SRC_RUN=""; SRC_STEP=""
if [ -n "$START_FROM" ]; then
  SRC_RUN=$BUCKET/runs/${START_FROM%%:*}; SRC_STEP=${START_FROM##*:}
  [ -d "$SRC_RUN/train/checkpoint-$SRC_STEP" ] || die "START_FROM: no checkpoint-$SRC_STEP in $SRC_RUN"
  [ "$STEPS" -gt "$SRC_STEP" ] || die "STEPS=$STEPS must exceed START_FROM step $SRC_STEP"
fi

# [warm-start] WARM_START_FROM=<run>:<step> (mutually exclusive with START_FROM): the checkpoint is located
# exactly as START_FROM's, but instead of resuming, the Halo config key adapter_warm_start_path (added by a
# separate Halo patch; used only when not resuming) loads its adapter_model.safetensors into the fresh
# adapter. Nothing is copied into this run's train/ dir, so training starts at step 0 and runs STEPS steps.
WARM_START_FROM=${WARM_START_FROM:-}
if [ -n "$WARM_START_FROM" ]; then
  [ -z "$START_FROM" ] || die "WARM_START_FROM and START_FROM are mutually exclusive"
  SRC_RUN=$BUCKET/runs/${WARM_START_FROM%%:*}; SRC_STEP=${WARM_START_FROM##*:}
  [ -s "$SRC_RUN/train/checkpoint-$SRC_STEP/adapter_model.safetensors" ] \
    || die "WARM_START_FROM: no adapter_model.safetensors in $SRC_RUN/train/checkpoint-$SRC_STEP"
fi

rm -rf "$IMAGES_DIR" && mkdir -p "$IMAGES_DIR"
tar -xf "$D/replay_images.tar" -C "$IMAGES_DIR" || die "unpack replay_images.tar"

rm -rf "$SRC"
git clone --quiet "$HALO_REPO" "$SRC" || die "clone"
cd "$SRC" || die "cd"
git checkout --quiet "$BASE" || die "checkout $BASE"
echo "$PATCH_B64" | base64 -d | gunzip > "$TMP/pilot.patch" && git apply "$TMP/pilot.patch" || die "patch does not apply"

if [ "$SPEED" = 1 ]; then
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
  : "${DITHER_OVERLAY_B64:?DITHER/PUSH_CHANGED_ONLY needs DITHER_OVERLAY_B64}" "${DITHER_OVERLAY_SHA256:?DITHER/PUSH_CHANGED_ONLY needs DITHER_OVERLAY_SHA256}"
  echo "$DITHER_OVERLAY_B64" | base64 -d | gunzip > "$TMP/dither_overlay.patch" || die "dither overlay did not decode (sha256 $DITHER_OVERLAY_SHA256)"
  GOT=$($PY -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$TMP/dither_overlay.patch") \
    || die "dither overlay hash could not be computed"
  [ "$GOT" = "$DITHER_OVERLAY_SHA256" ] || die "dither overlay sha256 mismatch: decoded $GOT, expected $DITHER_OVERLAY_SHA256"
  say "DITHER_OVERLAY_SHA256 $DITHER_OVERLAY_SHA256"
  git apply --check "$TMP/dither_overlay.patch" && git apply "$TMP/dither_overlay.patch" \
    || die "dither overlay does not apply (sha256 $DITHER_OVERLAY_SHA256)"
fi

# [modal] IPV6_OVERLAY_B64: Halo's weight sync resolves hosts with gethostbyname and listens on IPv4 only, and Modal's
# private network (i6pn) is IPv6 only; this overlay makes it dual-stack (IPv4 unchanged). Unset on Hugging Face.
if [ -n "${IPV6_OVERLAY_B64:-}" ]; then
  : "${IPV6_OVERLAY_SHA256:?IPV6_OVERLAY_B64 needs IPV6_OVERLAY_SHA256}"
  echo "$IPV6_OVERLAY_B64" | base64 -d | gunzip > "$TMP/ipv6_overlay.patch" || die "ipv6 overlay did not decode (sha256 $IPV6_OVERLAY_SHA256)"
  GOT=$($PY -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$TMP/ipv6_overlay.patch") \
    || die "ipv6 overlay hash could not be computed"
  [ "$GOT" = "$IPV6_OVERLAY_SHA256" ] || die "ipv6 overlay sha256 mismatch: decoded $GOT, expected $IPV6_OVERLAY_SHA256"
  say "IPV6_OVERLAY_SHA256 $IPV6_OVERLAY_SHA256"
  git apply --check "$TMP/ipv6_overlay.patch" && git apply "$TMP/ipv6_overlay.patch" \
    || die "ipv6 overlay does not apply (sha256 $IPV6_OVERLAY_SHA256)"
  say "IPV6_OVERLAY_APPLIED"
fi

# [modal] WARMSTART_OVERLAY_B64: the Halo patch that adds the adapter_warm_start_path config key (warm start /
# lora targets); the Modal launcher sends it only when --warm-start-from or --lora-targets are set. Unset elsewhere.
if [ -n "${WARMSTART_OVERLAY_B64:-}" ]; then
  : "${WARMSTART_OVERLAY_SHA256:?WARMSTART_OVERLAY_B64 needs WARMSTART_OVERLAY_SHA256}"
  echo "$WARMSTART_OVERLAY_B64" | base64 -d | gunzip > "$TMP/warmstart_overlay.patch" || die "warm-start overlay did not decode (sha256 $WARMSTART_OVERLAY_SHA256)"
  GOT=$($PY -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$TMP/warmstart_overlay.patch") \
    || die "warm-start overlay hash could not be computed"
  [ "$GOT" = "$WARMSTART_OVERLAY_SHA256" ] || die "warm-start overlay sha256 mismatch: decoded $GOT, expected $WARMSTART_OVERLAY_SHA256"
  say "WARMSTART_OVERLAY_SHA256 $WARMSTART_OVERLAY_SHA256"
  git apply --check "$TMP/warmstart_overlay.patch" && git apply "$TMP/warmstart_overlay.patch" \
    || die "warm-start overlay does not apply (sha256 $WARMSTART_OVERLAY_SHA256)"
  say "WARMSTART_OVERLAY_APPLIED"
fi

export PYTHONPATH=$SRC

CONFIG=$TMP/pilot.yaml
# [modal] CONFIG_B64/CONFIG_SHA256: when set (the Modal launcher carries the local --config file so
# the container trains with exactly the config that was validated on the Mac), decode it and use it
# in place of the in-repo yaml; unset on Hugging Face, which keeps using the in-repo file as before.
CONFIG_BASE=competition/configs/gemma4-26b-a4b-screen-replay-lora-ep1.yaml
if [ -n "${CONFIG_B64:-}" ]; then
  : "${CONFIG_SHA256:?CONFIG_B64 needs CONFIG_SHA256}"
  echo "$CONFIG_B64" | base64 -d > "$TMP/config_in.yaml" || die "config decode (sha256 $CONFIG_SHA256)"
  GOT=$($PY -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$TMP/config_in.yaml") \
    || die "config hash could not be computed"
  [ "$GOT" = "$CONFIG_SHA256" ] || die "config sha256 mismatch: decoded $GOT, expected $CONFIG_SHA256"
  say "CONFIG_FROM_B64 sha256 $CONFIG_SHA256 (the validated config travels with the job)"
  CONFIG_BASE=$TMP/config_in.yaml
fi
sed \
  -e "s|http://localhost:8000|$SERVER|" \
  -e "s|\./data/screen_replay/train\.parquet|$D/train.parquet|" \
  -e "s|\./data/screen_replay/images|$IMAGES_DIR|" \
  "$CONFIG_BASE" > "$CONFIG"
grep -qF "$SERVER" "$CONFIG" && grep -qF "$D/train.parquet" "$CONFIG" && grep -qF "$IMAGES_DIR" "$CONFIG" || die "config rewrite"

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
# [warm-start] snapshot of the config before the warm-start line and the LORA_TARGETS rewrite: the step-0 push
# resumes the SOURCE checkpoint, whose adapter layout is the original targets; Halo refuses a layout mismatch
cp "$CONFIG" "$TMP/src_targets_config.yaml"
if [ -n "$WARM_START_FROM" ]; then
  # the adapter_warm_start_path key comes from the warm-start overlay (applied above); without it Halo would
  # reject the config as an unknown key, so refuse here instead of failing deep inside training
  [ -n "${WARMSTART_OVERLAY_B64:-}" ] || die "warm start needs the warm-start overlay"
  echo "adapter_warm_start_path: $SRC_RUN/train/checkpoint-$SRC_STEP" >> "$CONFIG"
  say "WARM_START_ON adapter_warm_start_path=$SRC_RUN/train/checkpoint-$SRC_STEP (from $WARM_START_FROM; training starts at step 0, not a resume)"
fi
if [ -n "${LORA_TARGETS:-}" ]; then
  # overwrite, not append: the base config already carries a lora_target_modules line, and a duplicate
  # yaml key would silently win anyway; sed deletes the old line, echo writes the new one
  sed -i '/^lora_target_modules:/d' "$CONFIG"
  echo "lora_target_modules: '$LORA_TARGETS'" >> "$CONFIG"
  grep -qF "lora_target_modules: '$LORA_TARGETS'" "$CONFIG" || die "lora_target_modules rewrite"
  say "LORA_TARGETS $LORA_TARGETS"
fi
cp "$CONFIG" "$RUN/pilot.yaml"

STEP_CONFIG=""
if [ "$SCORE_SCREEN_STEP" = 1 ] && [ -s "$V9_SCREENS" ]; then
  STEP_CONFIG=$TMP/step_eval.yaml
  sed \
    -e "s|http://localhost:8000|$SERVER|" \
    -e "s|\./data/screen_steps/train\.parquet|$V9_SCREENS|" \
    competition/configs/gemma4-26b-a4b-screen-step-lora-ep1.yaml > "$STEP_CONFIG"
  grep -qF "$SERVER" "$STEP_CONFIG" && grep -qF "$V9_SCREENS" "$STEP_CONFIG" || die "step eval config rewrite"
  cp "$STEP_CONFIG" "$RUN/step_eval.yaml"
fi

# Fail-fast local check before model download or server wait: verify registry, config parse, speed modules, parquet schema, and unpacked JPEG read.
$PY - "$CONFIG" "$D/train.parquet" "$D/test.parquet" "$IMAGES_DIR" <<'PY' || die "replay import or data read"
import sys, pandas as pd, yaml
import halo
from halo.environments.episodes.episode_keys import ANSWER_KEY
from halo.environments.registry import build_environment, get_registered_environments
assert "screen_replay" in get_registered_environments(), get_registered_environments()
cfg = yaml.safe_load(open(sys.argv[1]))
assert cfg["environment_kwargs"].get("max_view_images") == 1, cfg["environment_kwargs"]
tr, te = pd.read_parquet(sys.argv[2]), pd.read_parquet(sys.argv[3])
assert len(tr) > 0 and len(te) > 0, (len(tr), len(te))
env = build_environment(cfg["environment_type"], {"max_turns": cfg["max_turns"], **cfg["environment_kwargs"]})
for split_name, df in (("train", tr), ("test", te)):
    ids, steps = env.reset([df.prompt.iloc[0]], [{ANSWER_KEY: df.answer.iloc[0]}])
    assert len(steps) == 1 and not steps[0].done, split_name
    env.cleanup(ids)
print("HALO_FROM", halo.__file__)
print("REPLAY_ROWS", len(tr), len(te), "images_root", sys.argv[4])
PY
if [ "$SPEED" = 1 ]; then
  $PY -c "import halo.diagnostics.step_profile, halo.trainers.grpo.environmental.vision_rows, halo.models.attention.backend_setup, halo.trainers.grpo.environmental.trainer" \
    || die "the speed overlay did not bring halo's speed modules (trainer included)"
fi

DL=""
if [ -z "${SKIP_DOWNLOAD:-}" ]; then
  say "downloading $MODEL"
  $PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))" > "$TMP/dl.log" 2>&1 &
  DL=$!
fi

say "waiting for the server at $SERVER"
START=$(date +%s); BEAT=$START
until curl -sf -m 5 "$SERVER/health" >/dev/null; do
  NOW=$(date +%s)
  [ $((NOW - START)) -gt "$SERVER_WAIT_S" ] && die "server not healthy after $SERVER_WAIT_S s"
  [ $((NOW - BEAT)) -ge 60 ] && { BEAT=$NOW; say "still waiting for the server ($((NOW - START)) s)"; }
  sleep 5
done
say "SERVER_HEALTHY after $(($(date +%s) - START)) s"
if [ -n "$DL" ]; then
  while kill -0 "$DL" 2>/dev/null; do say "model download running"; sleep 30; done
  wait "$DL" || { tail -c 2000 "$TMP/dl.log"; die "model download"; }
  say "MODEL_READY"
fi

# Verify trainer image processor and vLLM server agree on soft-token count for the first replay screenshot.
limit 300 $PY - "$CONFIG" "$D/train.parquet" "$SERVER" "$MODEL" "$IMAGES_DIR" <<'PY' || die "server and trainer disagree on screenshot size"
import base64, io, json, os, sys, urllib.request
import pandas as pd, yaml
from PIL import Image
from transformers import AutoProcessor
config, data, server, model, img_dir = sys.argv[1:]
ep = json.loads(pd.read_parquet(data).answer.iloc[0])
rel = ep["states"][ep["start_state"]]["image_path"]
shot = open(os.path.join(img_dir, rel), "rb").read()
b64 = base64.b64encode(shot).decode()
processor = AutoProcessor.from_pretrained(model)
budget = yaml.safe_load(open(config)).get("image_max_soft_tokens")
if budget:
    processor.image_processor.max_soft_tokens = budget
image = Image.open(io.BytesIO(shot)).convert("RGB")
expected = int(processor.image_processor(images=[image], return_tensors="pt")["num_soft_tokens_per_image"].sum())
content = [{"type": "text", "text": "Describe."}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]
body = json.dumps(dict(model=model, messages=[{"role": "user", "content": content}], max_tokens=1, temperature=0,
                       return_token_ids=True, logprobs=True)).encode()
request = urllib.request.Request(f"{server}/v1/chat/completions", body, {"Content-Type": "application/json"})
reply = json.load(urllib.request.urlopen(request, timeout=240))
found = sum(t == processor.image_token_id for t in reply["prompt_token_ids"])
print(f"IMAGE_TOKENS budget={budget} trainer={expected} server={found}")
sys.exit(0 if found == expected else 1)
PY

if [ -z "${SKIP_TRANSPORT:-}" ]; then
  transport() { limit 600 $PY scripts/profiling/weight_sync_transport.py --server_url "$SERVER" --backend vllm --model_id "$MODEL" --json "$@"; }
  if ! transport; then
    # [modal] OWN_IP_OVERRIDE: on Hugging Face the group address comes from getent as before;
    # Modal has no container DNS, so the Modal launcher passes the trainer's own i6pn IPv6 address here.
    OWN=${OWN_IP_OVERRIDE:-$(getent hosts "${HF_NETWORK_GROUP_PREFIX:-}trainer" | awk '{print $1; exit}')}
    say "transport check failed; retrying with group address $OWN"
    [ -n "$OWN" ] || die "weight-sync transport"
    export VLLM_GROUP_HOST=$OWN
    transport --group_host "$OWN" || die "weight-sync transport"
  fi
  say "TRANSPORT_OK"
fi

latest_checkpoint() { ls -d "$1"/train/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n | tail -1; }

push_checkpoint() {
  say "PUSH checkpoint-$2 of run $(basename "$1") ($3)"
  rm -rf "$TMP/score_train"
  local cfg_src=$CONFIG
  # 4th arg "src": push with the pre-rewrite config (source checkpoint's own lora targets)
  [ "${4:-}" = src ] && cfg_src=$TMP/src_targets_config.yaml
  # [warm-start] the live config can carry adapter_warm_start_path, which Halo refuses together with
  # --resume_from_checkpoint; every push resumes, so push from a copy without that line (identical when absent)
  sed '/^adapter_warm_start_path:/d' "$cfg_src" > "$TMP/push_config.yaml"
  limit 600 $TRAIN "$TMP/push_config.yaml" $EXTRA_TRAIN_ARGS --output_dir="$TMP/score_train" --resume_from_checkpoint="$1/train/checkpoint-$2" \
    --max_steps="$2" --save_steps=100000 > "$TMP/push_$3.log" 2>&1
  local rc=$?
  cp "$TMP/push_$3.log" "$RUN/push_$3.log" || true
  grep -E "Resuming training|parity probe|weight sync: sent |IS trust region|[0-9]+/[0-9]+ \[" "$TMP/push_$3.log" | tail -n 6 | cut -c1-260
  # [modal] the push process can finish its work (parity probe logged) and then hang at exit until the limit kills it
  # (warmz3, 12 Dec: probe at +2.6 min, killed at +10 min, rc 124). The weights are on the server by then: accept rc 124
  # when the parity proof line is in the log, so a teardown hang no longer fails the whole run.
  local proof0=${PUSH_PROOF:-"Weight-sync parity probe: the engine's log-probs sit"}
  if [ "$rc" = 124 ] && grep -qF "$proof0" "$TMP/push_$3.log"; then
    say "PUSH_HANG_TOLERATED ($3): parity proof present, process did not exit before the limit (rc 124); continuing"; rc=0
  fi
  [ "$rc" = 0 ] || { tail -n 25 "$TMP/push_$3.log" | cut -c1-300; die "weight push ($3) exited $rc"; }
  local proof=${PUSH_PROOF:-"Weight-sync parity probe: the engine's log-probs sit"}
  grep -qF "$proof" "$TMP/push_$3.log" || die "no sign weights pushed for $3 (missing: $proof)"
  if [ "$DITHER" = 1 ] || [ "$PUSH_CHANGED_ONLY" = 1 ]; then
    local want_d=False want_p=False sync_line
    [ "$DITHER" = 1 ] && want_d=True
    [ "$PUSH_CHANGED_ONLY" = 1 ] && want_p=True
    sync_line=$(grep -oE "weight sync: sent [0-9]+/[0-9]+ dense tensors \(fold targets [0-9]+, dither=${want_d}, push_changed_only=${want_p}\)" "$TMP/push_$3.log" | tail -n 1 || true)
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

# [mixed env] the training config may carry environment_kwargs that only the training env accepts (live_max_turns of
# screen_mixed); the replay scorer builds a plain screen_replay env from the same kwargs and would reject them (PILOT_FAILED
# step0, 13 Dec wzmix3). Score with a copy that drops those keys; the training config itself is untouched.
mk_score_config() {
  SCORE_CONFIG=$TMP/score_config.yaml
  grep -v '^[[:space:]]*live_max_turns:' "$CONFIG" > "$SCORE_CONFIG" || die "score config"
  [ -s "$SCORE_CONFIG" ] || die "score config empty"
}

score_replay() {
  mk_score_config
  [ -s "$RUN/$1.json" ] && [ -s "$RUN/$1.replies.jsonl" ] && { say "REPLAY_SCORE $1 already saved"; return 0; }
  local eval_limit=900
  if [ "$JOB_BUDGET_S" -gt 0 ] && [ "$1" != step0 ]; then
    local rem=$((JOB_BUDGET_S - ($(date +%s) - JOB_START)))
    if [ "$rem" -lt "$REPLAY_MIN_S" ]; then
      say "REPLAY_SCORE_SKIPPED $1 time short (${rem}s left < ${REPLAY_MIN_S}s needed)"
      return 0
    fi
    local avail=$((rem - 60))
    [ "$avail" -lt "$eval_limit" ] && eval_limit=$avail
  fi
  say "REPLAY_SCORE $1 on held-out episodes ($SCREENS, limit=${eval_limit}s)"
  limit "$eval_limit" $PY scripts/environments/inference/eval_env.py --env_type screen_replay --training_config "$SCORE_CONFIG" \
    --dataset "$SCREENS" --split train --group_by kind --id_field id --base_url "$SERVER/v1" --model "$MODEL" \
    --temperature 0 --max_tokens 400 --max_workers 16 --num_examples 0 --output_path "$TMP/$1.json" \
    --save_trajectories "$TMP/$1.traj.jsonl" $EVAL_ARGS > "$TMP/$1.log" 2>&1
  local rc=$?
  cp "$TMP/$1.log" "$RUN/$1.log" || true
  if [ "$rc" != 0 ]; then
    tail -n 20 "$TMP/$1.log" | cut -c1-300
    if [ "$JOB_BUDGET_S" -gt 0 ] && [ "$1" != step0 ] && { [ "$rc" = 124 ] || [ "$rc" = 137 ]; }; then
      say "REPLAY_SCORE_SKIPPED $1 timed out after ${eval_limit}s (rc=$rc)"
      return 0
    fi
    die "replay scoring $1 (rc=$rc)"
  fi
  $PY - "$TMP/$1.traj.jsonl" "$RUN/$1.replies.jsonl" <<'PY' || true
import json, sys
with open(sys.argv[2], "w") as out:
    for line in open(sys.argv[1]):
        e = json.loads(line)
        if e.get("type") == "episode":
            said = [m.get("content") for m in e.get("messages", []) if m.get("role") == "assistant"]
            out.write(json.dumps(dict(id=e["id"], reward=e["reward"], reply=said[-1] if said else None)) + "\n")
PY
  cp "$TMP/$1.json" "$RUN/$1.json" || die "could not save replay score $1"
  rm -f "$TMP/$1.traj.jsonl"
  grep -E "^overall|^  *[a-z]+:" "$RUN/$1.log" | cut -c1-200 || true
  $PY - "$RUN/$1.json" "$1" <<'PY' || true
import collections, json, sys
rows = json.load(open(sys.argv[1]))
all_r, by_g = [], collections.defaultdict(list)
for r in rows:
    rews = [s["reward"] for s in r.get("samples", []) if s.get("reward") is not None]
    if rews:
        m = sum(rews) / len(rews)
        all_r.append(m)
        by_g[r.get("group") or "all"].append(m)
parts = " ".join(f"{k}={sum(v)/len(v):.4f}({len(v)})" for k, v in sorted(by_g.items()))
print(f"REPLAY_SCORE_LINE {sys.argv[2]} n={len(all_r)} mean_reward={sum(all_r)/max(1, len(all_r)):.4f} {parts}")
PY
}

compare_replay() {
  [ -s "$RUN/$1.json" ] && [ -s "$RUN/$2.json" ] || { say "REPLAY_SCORE_COMPARE_SKIPPED missing $1 or $2"; return 0; }
  $PY - "$RUN/$1.json" "$RUN/$2.json" "$RUN/$1.replies.jsonl" "$RUN/$2.replies.jsonl" "$1" "$2" <<'PY' || die "replay comparison ($1 vs $2)"
import json, math, os, sys
def load_scores(path):
    out = {}
    for row in json.load(open(path)):
        rews = [s["reward"] for s in row.get("samples", []) if s.get("reward") is not None]
        if rews:
            out[row["id"]] = sum(rews) / len(rews)
    return out
a, b = load_scores(sys.argv[1]), load_scores(sys.argv[2])
assert a and set(a) == set(b), f"the two replay scorings cover different episode ids: {len(a)} vs {len(b)}, diff={len(set(a) ^ set(b))}"
solved = lambda r: r > 0.999
won = sum(solved(b[i]) and not solved(a[i]) for i in a)
lost = sum(solved(a[i]) and not solved(b[i]) for i in a)
p = min(1.0, 2 * sum(math.comb(won + lost, k) for k in range(min(won, lost) + 1)) / 2 ** (won + lost)) if won + lost else 1.0
m0, m1 = sum(a.values()) / len(a), sum(b.values()) / len(b)
extra = ""
if os.path.isfile(sys.argv[3]) and os.path.isfile(sys.argv[4]):
    ra = {r["id"]: r for r in map(json.loads, open(sys.argv[3]))}
    rb = {r["id"]: r for r in map(json.loads, open(sys.argv[4]))}
    assert set(ra) == set(a) and set(rb) == set(a), "replies.jsonl episode ids do not match scores json"
    def malformed(r):
        try:
            return not isinstance(json.loads(r["reply"])["action"], dict)
        except Exception:
            return True
    changed = sum(ra[i]["reply"] != rb[i]["reply"] for i in a)
    extra = f"  replies_changed={changed}  malformed={sum(map(malformed, ra.values()))}->{sum(map(malformed, rb.values()))}"
print(f"REPLAY_SCORE_SUMMARY {sys.argv[6]} episodes={len(a)}  {sys.argv[5]}_solved={sum(map(solved, a.values()))} (mean={m0:.4f})  "
      f"{sys.argv[6]}_solved={sum(map(solved, b.values()))} (mean={m1:.4f})  delta={m1 - m0:+.4f}  won={won}  lost={lost}  p={p:.3f}{extra}")
PY
}

score_screen_step() {
  local label=$1
  [ -s "$RUN/$label.json" ] && [ -s "$RUN/$label.replies.jsonl" ] && { say "SCREEN_STEP_SCORE $label already saved"; return 0; }
  [ -s "$V9_SCREENS" ] && [ -n "$STEP_CONFIG" ] || { say "SCREEN_STEP_SKIPPED missing $V9_SCREENS"; return 0; }
  local eval_limit=900
  if [ "$JOB_BUDGET_S" -gt 0 ]; then
    local rem=$((JOB_BUDGET_S - ($(date +%s) - JOB_START)))
    local need_s=$SCREEN_STEP_MIN_S
    [ "${PUSHED_LAST:-0}" = 0 ] && need_s=$((need_s + 300))
    if [ "$rem" -lt "$need_s" ]; then
      say "SCREEN_STEP_SKIPPED time short (${rem}s left < ${need_s}s needed)"
      return 0
    fi
    local avail=$((rem - 60))
    [ "$avail" -lt "$eval_limit" ] && eval_limit=$avail
  fi
  if [ "${PUSHED_LAST:-0}" = 0 ]; then
    push_checkpoint "$RUN" "$LAST" "step$LAST"
    PUSHED_LAST=1
  fi
  say "SCREEN_STEP_SCORE $label on $V9_SCREENS (limit=${eval_limit}s)"
  limit "$eval_limit" $PY scripts/environments/inference/eval_env.py --env_type screen_step --training_config "$STEP_CONFIG" \
    --env_kwargs '{"click_tolerance_px": 0, "text_match": "exact"}' --dataset "$V9_SCREENS" --split train \
    --context_fields screenshot_b64 --group_by action_type --id_field id --base_url "$SERVER/v1" --model "$MODEL" \
    --temperature 0 --max_tokens 600 --max_workers 16 --output_path "$TMP/$label.json" --save_trajectories "$TMP/$label.traj.jsonl" \
    $EVAL_ARGS > "$TMP/$label.log" 2>&1
  local rc=$?
  cp "$TMP/$label.log" "$RUN/$label.log" || true
  if [ "$rc" != 0 ]; then
    tail -n 20 "$TMP/$label.log" | cut -c1-300
    if [ "$JOB_BUDGET_S" -gt 0 ] && { [ "$rc" = 124 ] || [ "$rc" = 137 ]; }; then
      say "SCREEN_STEP_SKIPPED timed out after ${eval_limit}s (rc=$rc)"
      return 0
    fi
    die "screen_step scoring $label (rc=$rc)"
  fi
  grep -E "^overall|^ +[a-z_]+: n=" "$TMP/$label.log" | cut -c1-200 || true
  $PY - "$TMP/$label.traj.jsonl" "$RUN/$label.replies.jsonl" <<'PY' || die "replies of $label not saved"
import json, sys
with open(sys.argv[2], "w") as out:
    for line in open(sys.argv[1]):
        e = json.loads(line)
        if e.get("type") == "episode":
            said = [m.get("content") for m in e.get("messages", []) if m.get("role") == "assistant"]
            out.write(json.dumps(dict(id=e["id"], reward=e["reward"], reply=said[-1] if said else None)) + "\n")
PY
  cp "$TMP/$label.json" "$RUN/$label.json" || die "scores of $label not saved"
  rm -f "$TMP/$label.traj.jsonl"
  $PY - "$RUN/$label.json" "$label" <<'PY' || true
import json, sys
rows = json.load(open(sys.argv[1]))
rs = [s["reward"] for r in rows for s in r.get("samples", []) if s.get("reward") is not None]
right = sum(r > 0.999 for r in rs)
print(f"SCREEN_STEP_SCORE_LINE {sys.argv[2]} n={len(rs)} right={right} mean_reward={sum(rs)/max(1, len(rs)):.4f}")
PY
}

if [ "$SCORE_REPLAY" = 1 ] && [ ! -s "$RUN/step0.json" ]; then
  # [warm-start] with WARM_START_FROM the step-0 model is identical to the source checkpoint (the warm
  # start copies its adapter tensors; every uncovered adapter stays at its zero init), so scoring step0
  # pushes that checkpoint, exactly as START_FROM does
  if [ -n "$START_FROM" ]; then
    push_checkpoint "$SRC_RUN" "$SRC_STEP" step0
  elif [ -n "$WARM_START_FROM" ]; then
    push_checkpoint "$SRC_RUN" "$SRC_STEP" step0 src
  fi
  score_replay step0
fi

if [ -n "$START_FROM" ] && ! ls -d "$RUN"/train/checkpoint-* >/dev/null 2>&1; then
  mkdir -p "$RUN/train" && cp -r "$SRC_RUN/train/checkpoint-$SRC_STEP" "$RUN/train/checkpoint-$SRC_STEP.part" \
    && mv "$RUN/train/checkpoint-$SRC_STEP.part" "$RUN/train/checkpoint-$SRC_STEP" || die "copy of checkpoint-$SRC_STEP"
  say "SEED checkpoint-$SRC_STEP of $(basename "$SRC_RUN") is now this run's checkpoint-$SRC_STEP"
fi

if [ "$BASE_EVAL" = 1 ] && [ ! -s "$RUN/base_eval.json" ]; then
  say "optional eval on held-out test split"
  mk_score_config
  limit 900 $PY scripts/environments/inference/eval_env.py --env_type screen_replay --training_config "$SCORE_CONFIG" \
    --dataset "$SCREENS" --split train --group_by kind --id_field id --base_url "$SERVER/v1" --model "$MODEL" \
    --temperature 0 --max_tokens 600 --max_workers 16 --output_path "$RUN/base_eval.json" $EVAL_ARGS > "$TMP/base_eval.log" 2>&1
  cp "$TMP/base_eval.log" "$RUN/base_eval.log" || true
fi

TRAIN_CFG=$CONFIG
if [ "$SPEED" = 1 ]; then
  SPEED_CFG=${CONFIG%.yaml}.speed.yaml
  cp "$CONFIG" "$SPEED_CFG"
  cat >> "$SPEED_CFG" <<'YAML'
reuse_vision_features: true
skip_inactive_row_compute: true
no_grad_scoring_batch_size: 2
log_phase_times: true
YAML
  cp "$SPEED_CFG" "$RUN/pilot_speed.yaml"
  TRAIN_CFG=$SPEED_CFG
  say "SPEED_CONFIG reuse_vision_features=true skip_inactive_row_compute=true no_grad_scoring_batch_size=2 log_phase_times=true"
fi

if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > "$TMP/mem.log" 2>&1 &
  MEM=$!
fi
if [ "$SPEED" = 1 ] && command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv,nounits -l 10 > "$TMP/speed_smi.csv" 2>/dev/null &
  SPEED_SMI=$!
  ( while [ ! -f "$TMP/smi_stop" ]; do sleep 60; cp "$TMP/speed_smi.csv" "$RUN/nvidia_smi.csv" 2>/dev/null || :; done ) > /dev/null 2>&1 &
  SPEED_SMI_COPY=$!
fi

# [modal] the reserve only exists to leave time for the end-of-run scoring; when both scorings are
# off (SCORE_REPLAY=0 SCORE_SCREEN_STEP=0, e.g. the Modal --smoke run) there is nothing to reserve
# for and the raise would leave less than TRAIN_MIN_S for training. Hugging Face always runs with
# both on, so behaviour there is unchanged.
if [ "$JOB_BUDGET_S" -gt 0 ] && [ "$((SCORE_REPLAY + SCORE_SCREEN_STEP))" -gt 0 ] && [ "$SCORE_RESERVE_S" -lt 1560 ]; then
  say "SCORE_RESERVE_S raised $SCORE_RESERVE_S -> 1560 (push limit 600 s + replay score limit 900 s + 60 s)"
  SCORE_RESERVE_S=1560
fi
CUT=0; RC=0
train_to() {
  local limit=0 bound="" began
  if [ "$JOB_BUDGET_S" -gt 0 ]; then
    limit=$((JOB_BUDGET_S - ($(date +%s) - JOB_START) - SCORE_RESERVE_S))
    [ "$limit" -ge "$TRAIN_MIN_S" ] || { say "only $limit s left for training"; return 1; }
    bound="timeout -k 120 $limit"
  fi
  say "TRAIN_START to_step=$1 limit_s=$limit from_checkpoint=$(latest_checkpoint "$RUN")"
  # [warm-start] Halo refuses adapter_warm_start_path together with a resume. First leg of a warm-started run (no
  # checkpoint of its own yet): no resume flag, the config's warm start seeds the adapter. Any later leg (restart,
  # speed fallback after a saved step): resume own checkpoint, from a config copy without the warm-start line.
  local resume_arg="--resume_from_checkpoint=true" leg_cfg="$TRAIN_CFG"
  if [ -n "$WARM_START_FROM" ]; then
    if [ -z "$(latest_checkpoint "$RUN")" ]; then
      resume_arg=""; say "WARM_START_LEG fresh (no own checkpoint): no resume flag"
    else
      sed '/^adapter_warm_start_path:/d' "$TRAIN_CFG" > "$TMP/train_resume_cfg.yaml"; leg_cfg=$TMP/train_resume_cfg.yaml
      say "WARM_START_LEG resume own checkpoint $(latest_checkpoint "$RUN"): warm-start line dropped"
    fi
  fi
  began=$(date +%s)
  if [ "$SPEED" = 1 ]; then
    { $bound $TRAIN "$leg_cfg" $EXTRA_TRAIN_ARGS --output_dir="$RUN/train" $resume_arg --max_steps="$1" --save_steps="$SAVE_STEPS" 2>&1; } | tee "$TMP/train_leg.log"
  else
    $bound $TRAIN "$leg_cfg" $EXTRA_TRAIN_ARGS --output_dir="$RUN/train" $resume_arg --max_steps="$1" --save_steps="$SAVE_STEPS" 2>&1
  fi
  RC=$?
  say "TRAIN_EXIT_CODE=$RC"
  if [ "$limit" -gt 0 ] && { [ "$RC" = 124 ] || [ "$RC" = 137 ]; } && [ $(($(date +%s) - began)) -ge "$limit" ]; then
    CUT=1; RC=0; say "TRAIN_TIME_LIMIT reached after $limit s"
  fi
  return 0
}

SEED_CKPT=$(latest_checkpoint "$RUN")
train_to "$STEPS" || die "not enough time left to train; give the job a longer limit"
if [ "$SPEED" = 1 ] && [ "$RC" != 0 ] && [ "$TRAIN_CFG" != "$CONFIG" ] \
   && [ "$SEED_CKPT" = "$(latest_checkpoint "$RUN")" ] \
   && [ -s "$TMP/train_leg.log" ] \
   && ! grep -q "'loss':" "$TMP/train_leg.log"; then
  say "SPEED_FALLBACK: training with the speed switches exited $RC before completing a step; retrying once without them"
  echo "$(date -u +%FT%TZ) SPEED_FALLBACK rc=$RC before any completed step; training retried once without the speed switches" >> "$RUN/speed.txt"
  cp "$TMP/train_leg.log" "$RUN/train_flags_failed.log" 2>/dev/null || :
  cp "$TRAIN_CFG" "$RUN/pilot_speed_failed.yaml" 2>/dev/null || :
  TRAIN_CFG=$CONFIG
  RC=0; CUT=0
  train_to "$STEPS" || die "not enough time left to train on fallback"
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

PUSHED_LAST=0
if [ -n "${LAST:-}" ]; then
  if [ "$SCORE_REPLAY" = 1 ]; then
    if [ ! -s "$RUN/step$LAST.json" ] || [ ! -s "$RUN/step$LAST.replies.jsonl" ]; then
      if [ "$JOB_BUDGET_S" -gt 0 ]; then
        rem=$((JOB_BUDGET_S - ($(date +%s) - JOB_START)))
        if [ "$rem" -lt $((REPLAY_MIN_S + 180)) ]; then
          say "REPLAY_SCORE_SKIPPED step$LAST time short before push (${rem}s left)"
        else
          push_checkpoint "$RUN" "$LAST" "step$LAST"
          PUSHED_LAST=1
          score_replay "step$LAST"
        fi
      else
        push_checkpoint "$RUN" "$LAST" "step$LAST"
        PUSHED_LAST=1
        score_replay "step$LAST"
      fi
    else
      score_replay "step$LAST"
    fi
    compare_replay "step0" "step$LAST"
  fi
  if [ "$SCORE_SCREEN_STEP" = 1 ]; then
    score_screen_step "screen_step_step$LAST"
  fi
fi

if [ "$CUT" = 1 ]; then
  say "PILOT_DONE partial: checkpoint ${LAST:-none} of $STEPS; the same run name continues"
else
  say "PILOT_DONE checkpoint=${LAST:-none} target=$STEPS"
fi
