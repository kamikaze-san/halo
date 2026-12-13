"""Submit prune_job.sh (recount experts, prune to a saved list, exact score of the pruned build) as ONE Hugging Face job
and watch it. Default is a DRY RUN. Same fail-clean rules as exact_launch.py: one attempt, server-side timeout, spend
cap, cancel on failure, stall, no schedule, or when this watcher stops. Resume: the same command.
Usage (.venv-mlxvlm082): python prune_launch.py --run-name main1 --step 250 --keep chosen_K80 [--go]
"""
import argparse, base64, configparser, gzip, os, re, subprocess, sys, time

from huggingface_hub import HfApi, Volume

HERE = os.path.dirname(os.path.realpath(__file__))
HALO = os.path.expanduser("~/Downloads/halo-work/halo-private")
IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
LIVE = ("RUNNING", "SCHEDULING")

ap = argparse.ArgumentParser()
ap.add_argument("--go", action="store_true", help="actually submit (spends credit)")
ap.add_argument("--run-name", required=True)
ap.add_argument("--step", type=int, required=True)
ap.add_argument("--keep", default="chosen_K80", help="expert list saved by the earlier pruning, ~/Downloads/prune-data/screen/kept_<name>.json")
ap.add_argument("--bucket", default="halo-runs")
ap.add_argument("--flavor", default="rtx-pro-6000")
ap.add_argument("--timeout-min", type=int, default=75)
ap.add_argument("--max-usd", type=float, default=4.0)
ap.add_argument("--schedule-min", type=float, default=12.0)
ap.add_argument("--stall-min", type=float, default=12.0)
ap.add_argument("--poll-s", type=int, default=20)
args = ap.parse_args()


def git(*parts):
    return subprocess.run(["git", "-C", HALO, *parts], check=True, capture_output=True).stdout


def pack(data):
    return base64.b64encode(gzip.compress(data, 9)).decode()


dirty = git("status", "--porcelain").decode().strip()
if dirty:
    sys.exit(f"halo-private has uncommitted changes:\n{dirty[:600]}")
base = re.search(r'^base_commit:\s*"([0-9a-f]{40})"', open(f"{HALO}/competition/submission.yaml").read(), re.M).group(1)
patch = pack(git("diff", "--binary", base, "HEAD"))
score = pack(open(f"{HERE}/exact_score.py", "rb").read())
import json
import pandas as pd

kept_bytes = open(os.path.expanduser(f"~/Downloads/prune-data/screen/kept_{args.keep}.json"), "rb").read()
keep_n = len(json.loads(kept_bytes)[0])
tag = f"_K{keep_n}"
# the rows the earlier expert pick was counted on (screen_calibrate.py --chosen); those no longer in v6 are left out
ids = list(pd.read_parquet(os.path.expanduser("~/Downloads/halo-data/screen_steps_v4/train.parquet"), columns=["id"]).sample(n=120, random_state=0).id)
extra = dict(RECOUNT_B64=pack(open(f"{HERE}/recount.py", "rb").read()), PRUNE_B64=pack(open(f"{HERE}/../pruning/prune_moe_hf.py", "rb").read()),
             COMPARE_B64=pack(open(f"{HERE}/prune_compare.py", "rb").read()), KEPT_B64=pack(kept_bytes), IDS_B64=pack(json.dumps(ids).encode()),
             TAG=tag, SCORE_ARGS="--check-n 24 --min-agree 0.5")
assert all(len(v) < 120_000 for v in (patch, score, *extra.values()))

config = configparser.ConfigParser()
config.read(os.path.expanduser("~/.cache/huggingface/stored_tokens"))
api = HfApi(token=config["hf_credit"]["hf_token"])
bucket = f"{api.whoami()['name']}/{args.bucket}"
assert api.bucket_info(bucket).private, f"bucket {bucket} is not private"
price = {h.name: h for h in api.list_jobs_hardware()}[args.flavor].unit_cost_usd  # dollars per minute
timeout_min = min(args.timeout_min, int(args.max_usd / price + 1e-6))
prefix = f"runs/{args.run_name}/train/checkpoint-{args.step}"
there = {f.path.rsplit("/", 1)[-1] for f in api.list_bucket_tree(bucket, prefix=prefix, recursive=True)
         if f.path.startswith(prefix + "/")}
complete = {"trainer_state.json", "adapter_model.safetensors", "adapter_config.json"} <= there
full = f"runs/{args.run_name}/exact_step{args.step}"
have = {f.path for f in api.list_bucket_tree(bucket, prefix=full, recursive=True)}
complete = complete and {f"{full}/untrained.jsonl", f"{full}/trained.jsonl"} <= have
env = dict(RUN_NAME=args.run_name, STEP=str(args.step), BASE=base, PATCH_B64=patch, SCORE_B64=score,
           JOB_BUDGET_S=str(timeout_min * 60), **extra)
print(f"one {args.flavor} job at ${price * 60:.2f}/h; timeout {timeout_min} min => worst case ${timeout_min * price:.2f} (cap ${args.max_usd:.2f})")
print(f"pruned build {args.keep} ({keep_n} experts) with checkpoint-{args.step} of {args.run_name}: {'inputs in the bucket' if complete else 'INPUTS MISSING'}; no secrets in the job")
if not args.go:
    print("DRY RUN: nothing submitted. Add --go to do it.")
    sys.exit(0)
if not complete:
    sys.exit("inputs are missing; nothing submitted")

job_id, log, reason = None, None, None


def stage():
    return str(api.inspect_job(job_id=job_id).status.stage).split(".")[-1]


def cancel(why):
    for attempt in range(8):
        try:
            if stage() in LIVE:
                print(f"!! CANCEL ({why})", flush=True)
                api.cancel_job(job_id=job_id)
            return
        except Exception as error:
            print(f"cancel attempt {attempt + 1} failed: {type(error).__name__}: {error}", flush=True)
            time.sleep(10)
    print(f"!! COULD NOT CANCEL {job_id}; its own timeout still ends it", flush=True)


submitted, running, seen = time.time(), None, []
try:
    job = api.run_job(image=IMAGE, command=["bash", "-c", open(f"{HERE}/prune_job.sh").read()], env=env, secrets={},
                      flavor=args.flavor, timeout=f"{timeout_min}m", attempts=1, name=f"halo-prune-{args.run_name}",
                      volumes=[Volume(type="bucket", source=bucket, mount_path="/bucket")])
    job_id = job.id
    log = open(f"{HERE}/job_prune_{args.run_name}_{time.strftime('%m%d-%H%M')}.log", "w")
    print(f"SUBMITTED prune {job.id} {job.url}", flush=True)
    last_new = time.time()
    while reason is None:
        time.sleep(args.poll_s)
        now = time.time()
        try:
            current = stage()
            lines = list(api.fetch_job_logs(job_id=job_id))
            for line in lines[len(seen):]:
                log.write(line + "\n")
                if re.search(r"EXACT|RECOUNT|PRUNE|COMPARE|MODEL_READY|PILOT|SCREENS|PROMPT|SERVER_AGREEMENT|UNCACHED|GRADER|RESUME|LOADED|Error|Traceback", line):
                    print(f"  {line[:400]}", flush=True)
            if len(lines) > len(seen):
                seen, last_new = lines, now
            log.flush()
        except Exception as error:  # a blip must not drop the watch; the timeout still bounds the cost
            print(f"poll failed: {type(error).__name__}: {error}", flush=True)
            last_new = now
            continue
        if current == "RUNNING" and running is None:
            running = last_new = now
        spent = (now - running) / 60 * price if running else 0.0
        print(f"[{(now - submitted) / 60:5.1f} min] {current}  est spend ${spent:.2f}", flush=True)
        if current not in LIVE:
            reason = f"job ended: {current}"
        elif spent >= args.max_usd:
            reason = f"spend cap ${args.max_usd:.2f}"
        elif running is None and (now - submitted) / 60 > args.schedule_min:
            reason = f"not running after {args.schedule_min:.0f} min"
        elif running and (now - last_new) / 60 > args.stall_min:
            reason = f"printed nothing for {args.stall_min:.0f} min"
except BaseException as error:
    reason = f"watcher stopped by {type(error).__name__}: {error}"
finally:
    if job_id:
        cancel(reason or "watcher ending")
    spent = (time.time() - running) / 60 * price if running else 0.0
    print(f"FINAL reason={reason} estimated spend ${spent:.2f}", flush=True)
    if job_id:
        try:
            whole = list(api.fetch_job_logs(job_id=job_id))
            if whole:
                log.seek(0)
                log.truncate()
                log.write("\n".join(whole) + "\n")
        except Exception as error:
            print(f"whole log not fetched: {type(error).__name__}", flush=True)
