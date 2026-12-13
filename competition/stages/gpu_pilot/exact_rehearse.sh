#!/bin/bash
# Runs exact_job.sh itself on the Mac: tiny Gemma 4, local clone in place of GitHub, a local directory as the bucket.
# Usage: ./exact_rehearse.sh <dir made by the tiny-checkpoint setup: tiny_win/, run/, dev.parquet> <empty work dir>
set -u
SRCDIR=$1; W=$2
HERE=$(cd "$(dirname "$0")" && pwd)
H=~/Downloads/halo-work/halo-private
V=~/Downloads/halo-work/halo/.venv-mac/bin
export HF_HUB_OFFLINE=1
mkdir -p "$W/bucket/data/screen_steps_v6" "$W/bucket/runs" "$W/tmp1" "$W/tmp2"
cp "$SRCDIR/dev.parquet" "$W/bucket/data/screen_steps_v6/dev.parquet"
cp -R "$SRCDIR/run" "$W/bucket/runs/tiny"; rm -rf "$W/bucket/runs/tiny/exact_step4"
BASE=$(sed -n 's/^base_commit: *"\([0-9a-f]*\)".*/\1/p' $H/competition/submission.yaml)
PATCH_B64=$(git -C $H diff --binary "$BASE" HEAD | gzip -9 | base64 | tr -d '\n')
SCORE_B64=$(gzip -9 -c "$HERE/exact_score.py" | base64 | tr -d '\n')
job() {  # <tmp dir> <step>
  PATH="$V:$PATH" RUN_NAME=tiny STEP=$2 BASE=$BASE PATCH_B64=$PATCH_B64 SCORE_B64=$SCORE_B64 BUCKET="$W/bucket" SRC="$W/src$1" HALO_REPO=$H \
    MODEL="$SRCDIR/tiny_win" PY=$V/python TMP_DIR="$W/tmp$1" HF_HOME=~/.cache/huggingface SKIP_DOWNLOAD=1 \
    SCORE_ARGS="--expect-adapted 7 --check-n 4 --min-agree 0 --max-tokens 30" bash "$HERE/exact_job.sh" > "$W/job$1.log" 2>&1
}
job 1 4; echo "run exit $?"
job 2 9; echo "missing-checkpoint run exit $? (1 expected)"
for n in 1 2; do echo "=== job$n"; grep -E "^\[.*(EXACT|PILOT|SERVER|SCREENS|GRADER|PROMPT)|HALO_FROM|Traceback" "$W/job$n.log" | cut -c1-200; done
ls "$W/bucket/runs/tiny/exact_step4" "$W/bucket/runs/tiny/exact_step4.log"
