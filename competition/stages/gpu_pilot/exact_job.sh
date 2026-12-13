#!/bin/bash
# One-GPU job: exact_score.py on a finished checkpoint in the bucket. Every failure ends the job with PILOT_FAILED;
# replies are saved in the run directory as they are made, so the same command resumes.
# Every path can be overridden by environment variable, so exact_rehearse.sh runs this same file on the Mac.
set -u -o pipefail
: "${RUN_NAME:?}" "${STEP:?}" "${BASE:?}" "${PATCH_B64:?}" "${SCORE_B64:?}"
BUCKET=${BUCKET:-/bucket}; SRC=${SRC:-/tmp/halo-src}; HALO_REPO=${HALO_REPO:-https://github.com/whitecircle/halo.git}
MODEL=${MODEL:-google/gemma-4-26B-A4B-it}; PY=${PY:-python3}; TMP=${TMP_DIR:-/tmp}
DATA=$BUCKET/data/${DATA_NAME:-screen_steps_v6}/dev.parquet
RUN=$BUCKET/runs/$RUN_NAME
JOB_BUDGET_S=${JOB_BUDGET_S:-4200}; MARGIN_S=${MARGIN_S:-240}; SCORE_ARGS=${SCORE_ARGS:-}
JOB_START=$(date +%s)
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=${HF_HOME:-$TMP/hf} HALO_FLEX_SLIDING=${HALO_FLEX_SLIDING:-0}

say() { echo "[$(date -u +%T)] $*"; }
die() { say "PILOT_FAILED $*"; exit 1; }

say "EXACT_START run=$RUN_NAME step=$STEP"
if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,memory.total --format=csv; fi
for f in "$DATA" "$RUN/pilot.yaml" "$RUN/untrained.replies.jsonl" "$RUN/train/checkpoint-$STEP/trainer_state.json" \
  "$RUN/train/checkpoint-$STEP/adapter_model.safetensors"; do [ -s "$f" ] || die "missing: $f"; done
git clone --quiet "$HALO_REPO" "$SRC" || die "clone"
cd "$SRC" || die "cd"
git checkout --quiet "$BASE" || die "checkout $BASE"
echo "$PATCH_B64" | base64 -d | gunzip > "$TMP/exact.patch" && git apply "$TMP/exact.patch" || die "patch does not apply"
export PYTHONPATH=$SRC
echo "$SCORE_B64" | base64 -d | gunzip > "$TMP/exact_score.py" || die "score script"
$PY -c "import halo.environments.tasks.screen_step as s; print('HALO_FROM', s.__file__)" || die "import"

if [ -z "${SKIP_DOWNLOAD:-}" ]; then
  say "downloading $MODEL"
  $PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))" > "$TMP/dl.log" 2>&1 &
  DL=$!
  while kill -0 "$DL" 2>/dev/null; do say "model download running"; sleep 30; done
  wait "$DL" || { tail -c 2000 "$TMP/dl.log"; die "model download"; }
  say "MODEL_READY"
fi

BUDGET=$((JOB_BUDGET_S - ($(date +%s) - JOB_START) - MARGIN_S))
[ "$BUDGET" -ge 300 ] || die "only $BUDGET s left for scoring"
$PY "$TMP/exact_score.py" --run-dir "$RUN" --step "$STEP" --data "$DATA" --model "$MODEL" --budget-s "$BUDGET" $SCORE_ARGS 2>&1 \
  | tee "$TMP/exact.log"
RC=${PIPESTATUS[0]}
cp "$TMP/exact.log" "$RUN/exact_step$STEP.log" || say "log not copied"
[ "$RC" = 0 ] || die "scoring exited $RC"
if grep -q "EXACT_CUT" "$TMP/exact.log"; then say "PILOT_DONE partial; the same command resumes"; else say "PILOT_DONE"; fi
