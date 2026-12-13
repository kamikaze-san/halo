#!/bin/bash
# Runs in a Hugging Face job on the Halo image: unpack the bundle from the bucket, install the browser and the sites' packages,
# run browser_test.py (RESULTS_halo.md §243). No secrets in this job. Every failure ends it with BROWSER_TEST_FAILED.
set -u -o pipefail
BUCKET=${BUCKET:-/bucket}; W=${W_DIR:-/work}; JOB_BUDGET_S=${JOB_BUDGET_S:-1200}
JOB_START=$(date +%s)
say() { echo "[$(date -u +%T)] $*"; }
die() { say "BROWSER_TEST_FAILED $*"; exit 1; }
mkdir -p "$W" && export HOME=$W PYTHONUNBUFFERED=1 WEBHARBOR_NO_SANDBOX=1 PYTHONDONTWRITEBYTECODE=1
say "BROWSER_TEST_START cores=$(nproc) mem_gb=$(free -g | awk '/Mem:/{print $2}') user=$(id -un) os=$(. /etc/os-release; echo "$PRETTY_NAME") python=$(python3 --version 2>&1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || say "no nvidia-smi"
[ -s "$BUCKET/envtest/bundle.tgz" ] || die "no bundle in the bucket"
tar xzf "$BUCKET/envtest/bundle.tgz" -C "$W" || die "unpack"
LE=$W/halo_competition/live_env
say "installing playwright and pillow"
python3 -m pip install -q playwright pillow > $W/pip_pw.log 2>&1 || { tail -5 $W/pip_pw.log; die "pip playwright"; }
say "installing chromium"
python3 -m playwright install --with-deps chromium > $W/pw_install.log 2>&1 || { tail -8 $W/pw_install.log; die "playwright install"; }
say "making the sites' python environment"
VENV=$W/Downloads/halo-data/venvs/webharbor
python3 -m venv "$VENV" > $W/venv.log 2>&1 || { python3 -m pip install -q virtualenv >> $W/venv.log 2>&1 && python3 -m virtualenv -q "$VENV" >> $W/venv.log 2>&1; } || { tail -5 $W/venv.log; die "venv"; }
"$VENV/bin/python" -m pip install -q -r "$W/requirements.txt" > $W/pip_sites.log 2>&1 || { tail -8 $W/pip_sites.log; die "pip sites"; }
say "SETUP_DONE after $(( $(date +%s) - JOB_START )) s"
cd "$LE" || die "cd"
remaining=$(( JOB_BUDGET_S - ($(date +%s) - JOB_START) ))
timeout "$remaining" python3 browser_test.py "$W/test_out" 2>&1 | tail -n 200
code=${PIPESTATUS[0]}
[ -s "$W/test_out/summary.json" ] && { mkdir -p "$BUCKET/envtest"; cp "$W/test_out/summary.json" "$BUCKET/envtest/summary.json"; }
tail -3 "$W/pw_install.log" | sed 's/^/pw_install: /'
[ "$code" = 0 ] || die "browser_test.py exit $code"
say "BROWSER_TEST_OK after $(( $(date +%s) - JOB_START )) s"
