"""Submit exact_job.sh (the fp32-layer score of a checkpoint) as ONE Hugging Face job and watch it. Default is a DRY
RUN: reads prices and the bucket, prints the plan and the worst-case cost, submits nothing.

Fail-clean rules: one attempt, server-side timeout, spend cap, cancel when the job fails, stalls, is not scheduled in
time, or this watcher stops for any reason. Resume: the same command (saved replies are kept).

Usage (.venv-mlxvlm082): python exact_launch.py --run-name main1 --step 250 [--go]
The token is the `hf_credit` entry of ~/.cache/huggingface/stored_tokens; it is never printed or sent to the job.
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
ap.add_argument("--bucket", default="halo-runs")
ap.add_argument("--score-args", default="", help="extra arguments for exact_score.py, e.g. '--min-agree 0.0'")
ap.add_argument("--data-name", default="screen_steps_v6", help="folder under data/ in the bucket whose dev.parquet is scored")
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
assert len(patch) < 120_000 and len(score) < 120_000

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
env = dict(RUN_NAME=args.run_name, STEP=str(args.step), BASE=base, PATCH_B64=patch, SCORE_B64=score,
           JOB_BUDGET_S=str(timeout_min * 60), DATA_NAME=args.data_name, SCORE_ARGS=args.score_args)
print(f"one {args.flavor} job at ${price * 60:.2f}/h; timeout {timeout_min} min => worst case ${timeout_min * price:.2f} (cap ${args.max_usd:.2f})")
print(f"scores checkpoint-{args.step} of {args.run_name}: {'complete in the bucket' if complete else 'NOT THERE YET'}; no secrets in the job")
if not args.go:
    print("DRY RUN: nothing submitted. Add --go to do it.")
    sys.exit(0)
if not complete:
    sys.exit("the checkpoint is not complete; nothing submitted")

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
    job = api.run_job(image=IMAGE, command=["bash", "-c", open(f"{HERE}/exact_job.sh").read()], env=env, secrets={},
                      flavor=args.flavor, timeout=f"{timeout_min}m", attempts=1, name=f"halo-exact-{args.run_name}",
                      volumes=[Volume(type="bucket", source=bucket, mount_path="/bucket")])
    job_id = job.id
    log = open(f"{HERE}/job_exact_{args.run_name}_{time.strftime('%m%d-%H%M')}.log", "w")
    print(f"SUBMITTED exact {job.id} {job.url}", flush=True)
    last_new = time.time()
    while reason is None:
        time.sleep(args.poll_s)
        now = time.time()
        try:
            current = stage()
            lines = list(api.fetch_job_logs(job_id=job_id))
            for line in lines[len(seen):]:
                log.write(line + "\n")
                if re.search(r"EXACT|PILOT|SCREENS|PROMPT|SERVER_AGREEMENT|UNCACHED|GRADER|RESUME|LOADED|Error|Traceback", line):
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
