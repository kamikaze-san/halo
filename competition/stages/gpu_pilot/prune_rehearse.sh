#!/bin/bash
# Runs prune_job.sh itself on the Mac (CPU): tiny Gemma 4 with 4 experts cut to 3, local clone in place of GitHub, a local
# directory as the bucket. Usage: ./prune_rehearse.sh <tiny-checkpoint setup dir> <finished exact_rehearse work dir> <empty work dir>
set -u
SRCDIR=$1; EX=$2; W=$3
HERE=$(cd "$(dirname "$0")" && pwd)
H=~/Downloads/halo-work/halo-private
V=~/Downloads/halo-work/halo/.venv-mac/bin
export HF_HUB_OFFLINE=1
B=$W/bucket; mkdir -p "$B/data/screen_steps_v6" "$B/runs" "$W/tmp1" "$W/tmp2" "$W/tmp3"
cp "$SRCDIR/dev.parquet" "$B/data/screen_steps_v6/dev.parquet"
cp -R "$SRCDIR/run" "$B/runs/tiny"; rm -rf "$B/runs/tiny/exact_step4"
cp -R "$EX/bucket/runs/tiny/exact_step4" "$B/runs/tiny/exact_step4"   # the "full model" replies to compare with
IDS=$(~/Downloads/MARCH-Orz/.venv-mlxvlm082/bin/python -c "
import pandas as pd,os,json,sys
d=pd.read_parquet(os.path.expanduser('~/Downloads/halo-data/screen_steps_v6/train.parquet')).head(4); d.to_parquet(sys.argv[1]); print(json.dumps(list(d.id)))" "$B/data/screen_steps_v6/train.parquet")
BASE=$(sed -n 's/^base_commit: *"\([0-9a-f]*\)".*/\1/p' $H/competition/submission.yaml)
pack() { gzip -9 -c "$1" | base64 | tr -d '\n'; }
PATCH_B64=$(git -C $H diff --binary "$BASE" HEAD | gzip -9 | base64 | tr -d '\n')
# The download branch runs too: each job gets its own Hugging Face cache holding the tiny model as the repo rehearse/tiny
# (blobs and symlinks, as a real download leaves them; the prune consumes them), and a Python that, like the real download,
# writes a progress line to stderr after finishing.
cat > "$W/noisypy" <<PY
#!/bin/bash
$V/python "\$@"; rc=\$?
case "\$*" in *snapshot_download*) printf 'Reconstruction complete: 100%%|##########| 51.6GB / 51.6GB, 3.54GB/s  \n' >&2 ;; esac
exit \$rc
PY
chmod +x "$W/noisypy"
job() {  # <n> <step>
  local repo="$W/hf$1/hub/models--rehearse--tiny" f
  mkdir -p "$repo/blobs" "$repo/refs" "$repo/snapshots/0000000000000000000000000000000000000000"
  printf 0000000000000000000000000000000000000000 > "$repo/refs/main"
  for f in "$SRCDIR"/tiny_win/*; do cp "$f" "$repo/blobs/$(basename "$f")"; ln -s "../../blobs/$(basename "$f")" "$repo/snapshots/0000000000000000000000000000000000000000/$(basename "$f")"; done
  PATH="$V:$PATH" RUN_NAME=tiny STEP=$2 TAG=_K3 BASE=$BASE PATCH_B64=$PATCH_B64 SCORE_B64=$(pack "$HERE/exact_score.py") \
    RECOUNT_B64=$(pack "$HERE/recount.py") PRUNE_B64=$(pack "$HERE/../pruning/prune_moe_hf.py") COMPARE_B64=$(pack "$HERE/prune_compare.py") \
    KEPT_B64=$(echo '[[0,1,3],[1,2,3]]' | gzip -9 | base64 | tr -d '\n') IDS_B64=$(echo "$IDS" | gzip -9 | base64 | tr -d '\n') \
    BUCKET="$B" SRC="$W/src$1" HALO_REPO=$H MODEL=rehearse/tiny PY="$W/noisypy" TMP_DIR="$W/tmp$1" HF_HOME="$W/hf$1" \
    RECOUNT_ARGS="--expect-adapted 7" SCORE_ARGS="--expect-adapted 7 --check-n 4 --min-agree 0 --max-tokens 30" \
    bash "$HERE/prune_job.sh" > "$W/job$1.log" 2>&1
}
job 1 4; echo "run exit $?"
job 2 4; echo "second run (resume) exit $?"
job 3 9; echo "missing-input run exit $? (1 expected)"
for n in 1 2 3; do echo "=== job$n"; grep -E "(EXACT|PILOT|PRUNE|RECOUNT|COMPARE|SERVER|SCREENS|GRADER|experts_after)|HALO_FROM|Traceback|Error" "$W/job$n.log" | cut -c1-260; done
echo "source shard blobs left after job 1: $(ls "$W/hf1/hub/models--rehearse--tiny/blobs" | grep -c safetensors$)"
ls "$B/runs/tiny/exact_step4_K3" "$B/runs/tiny/prune_step4_K3.log"
