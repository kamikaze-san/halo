#!/bin/bash
# One-GPU job: (1) recount router picks untrained vs trained on the full model, (2) cut the model down to a given expert
# list, (3) exact_score.py on the pruned build with the same adapter, (4) compare with the full model's exact replies.
# Every needed failure ends with PILOT_FAILED; results are saved in the run directory, so the same command resumes.
set -u -o pipefail
: "${RUN_NAME:?}" "${STEP:?}" "${BASE:?}" "${PATCH_B64:?}" "${SCORE_B64:?}" "${RECOUNT_B64:?}" "${PRUNE_B64:?}" "${COMPARE_B64:?}" "${KEPT_B64:?}" "${IDS_B64:?}" "${TAG:?}"
BUCKET=${BUCKET:-/bucket}; SRC=${SRC:-/tmp/halo-src}; HALO_REPO=${HALO_REPO:-https://github.com/whitecircle/halo.git}
MODEL=${MODEL:-google/gemma-4-26B-A4B-it}; PY=${PY:-python3}; TMP=${TMP_DIR:-/tmp}
DATA_DIR=$BUCKET/data/${DATA_NAME:-screen_steps_v6}
RUN=$BUCKET/runs/$RUN_NAME; FULL=$RUN/exact_step$STEP; OUT=$RUN/exact_step$STEP$TAG
JOB_BUDGET_S=${JOB_BUDGET_S:-4200}; MARGIN_S=${MARGIN_S:-240}; SCORE_ARGS=${SCORE_ARGS:-}; RECOUNT_ARGS=${RECOUNT_ARGS:-}
CONSUME=${CONSUME:---consume}
JOB_START=$(date +%s)
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=${HF_HOME:-$TMP/hf} HALO_FLEX_SLIDING=${HALO_FLEX_SLIDING:-0}

say() { echo "[$(date -u +%T)] $*"; }
die() { say "PILOT_FAILED $*"; exit 1; }

say "PRUNE_START run=$RUN_NAME step=$STEP tag=$TAG"
if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,memory.total --format=csv; fi
for f in "$DATA_DIR/dev.parquet" "$DATA_DIR/train.parquet" "$RUN/pilot.yaml" "$RUN/untrained.replies.jsonl" "$FULL/untrained.jsonl" \
  "$FULL/trained.jsonl" "$RUN/train/checkpoint-$STEP/trainer_state.json" "$RUN/train/checkpoint-$STEP/adapter_model.safetensors"; do
  [ -s "$f" ] || die "missing: $f"; done
git clone --quiet "$HALO_REPO" "$SRC" || die "clone"
cd "$SRC" || die "cd"
git checkout --quiet "$BASE" || die "checkout $BASE"
echo "$PATCH_B64" | base64 -d | gunzip > "$TMP/prune.patch" && git apply "$TMP/prune.patch" || die "patch does not apply"
J=$TMP/job; mkdir -p "$J" "$OUT" || die "directories"
unpack() { echo "$1" | base64 -d | gunzip > "$J/$2" && [ -s "$J/$2" ] || die "unpack $2"; }
unpack "$SCORE_B64" exact_score.py; unpack "$RECOUNT_B64" recount.py; unpack "$PRUNE_B64" prune_moe_hf.py
unpack "$COMPARE_B64" prune_compare.py; unpack "$KEPT_B64" kept.json; unpack "$IDS_B64" ids.json
cp "$J/kept.json" "$OUT/kept_experts.json" || die "kept list not saved"
export PYTHONPATH=$SRC:$J
$PY -c "import halo.environments.tasks.screen_step as s; print('HALO_FROM', s.__file__)" || die "import"

if [ -z "${SKIP_DOWNLOAD:-}" ]; then
  say "downloading $MODEL"
  # progress bars go to stderr; the directory is printed with a marker on stdout, so neither can be taken for the other
  $PY -c "from huggingface_hub import snapshot_download; print('SNAPDIR=' + snapshot_download('$MODEL'))" > "$TMP/dl.out" 2> "$TMP/dl.log" &
  DL=$!
  while kill -0 "$DL" 2>/dev/null; do say "model download running"; sleep 30; done
  wait "$DL" || { tail -c 2000 "$TMP/dl.log"; die "model download"; }
  SNAP=$(grep -a '^SNAPDIR=' "$TMP/dl.out" | tail -1); SNAP=${SNAP#SNAPDIR=}; say "MODEL_READY $SNAP"
else
  SNAP=$MODEL
fi
[ -s "$SNAP/config.json" ] || die "no model directory at $SNAP"

# The recount is a side question: if it fails, say so and still score the pruned build.
LIMIT=""; command -v timeout >/dev/null && LIMIT="timeout 900"  # the Mac rehearsal has no timeout command
$LIMIT $PY "$J/recount.py" --run-dir "$RUN" --step "$STEP" --data "$DATA_DIR/train.parquet" --model "$SNAP" \
  --kept "$J/kept.json" --ids "$J/ids.json" --out "$OUT" $RECOUNT_ARGS 2>&1 | tee "$TMP/recount.log" || say "RECOUNT_FAILED"

say "PRUNE_BUILD"; df -h "$TMP" | tail -1
$PY "$J/prune_moe_hf.py" "$SNAP" "$TMP/pruned" "$J/kept.json" $CONSUME || die "prune"

BUDGET=$((JOB_BUDGET_S - ($(date +%s) - JOB_START) - MARGIN_S))
[ "$BUDGET" -ge 300 ] || die "only $BUDGET s left for scoring"
$PY "$J/exact_score.py" --run-dir "$RUN" --step "$STEP" --tag "$TAG" --data "$DATA_DIR/dev.parquet" --model "$TMP/pruned" \
  --budget-s "$BUDGET" $SCORE_ARGS 2>&1 | tee "$TMP/exact.log"
RC=${PIPESTATUS[0]}
$PY "$J/prune_compare.py" "$FULL" "$OUT" 2>&1 | tee "$TMP/compare.log" || say "COMPARE_FAILED"
cat "$TMP/recount.log" "$TMP/exact.log" "$TMP/compare.log" > "$RUN/prune_step$STEP$TAG.log" || say "log not copied"
[ "$RC" = 0 ] || die "scoring exited $RC"
if grep -q "EXACT_CUT" "$TMP/exact.log"; then say "PILOT_DONE partial; the same command resumes"; else say "PILOT_DONE"; fi
