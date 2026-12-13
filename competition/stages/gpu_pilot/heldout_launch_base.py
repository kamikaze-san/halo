"""Submit heldout_job_base.sh as ONE Hugging Face job on the Halo image and watch it (RESULTS_halo.md §243). Default is a
DRY RUN: reads prices and the bucket, prints the plan and the worst-case cost, submits nothing.
Fail-clean rules as exact_launch.py: one attempt, server-side timeout, spend cap, cancel when the job fails, stalls, is not
scheduled in time, or this watcher stops. No secrets in the job. The bundle must already be in the bucket
(python heldout_pack.py --upload).
Usage (.venv-mlxvlm082): python browser_test_launch.py [--go]
The token is the `hf_credit` entry of ~/.cache/huggingface/stored_tokens; it is never printed or sent to the job."""
import argparse, configparser, os, re, sys, time

from huggingface_hub import HfApi, Volume

HERE = os.path.dirname(os.path.realpath(__file__))
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
LIVE = ("RUNNING", "SCHEDULING")

ap = argparse.ArgumentParser()
ap.add_argument("--go", action="store_true", help="actually submit (spends credit)")
ap.add_argument("--bucket", default="halo-runs")
ap.add_argument("--flavor", default="rtx-pro-6000")
ap.add_argument("--timeout-min", type=int, default=50)
ap.add_argument("--max-usd", type=float, default=3.0)
ap.add_argument("--schedule-min", type=float, default=12.0)
ap.add_argument("--stall-min", type=float, default=12.0)
ap.add_argument("--poll-s", type=int, default=15)
args = ap.parse_args()

config = configparser.ConfigParser()
config.read(os.path.expanduser("~/.cache/huggingface/stored_tokens"))
api = HfApi(token=config["hf_credit"]["hf_token"])
bucket = f"{api.whoami()['name']}/{args.bucket}"
assert api.bucket_info(bucket).private, f"bucket {bucket} is not private"
price = {h.name: h for h in api.list_jobs_hardware()}[args.flavor].unit_cost_usd  # dollars per minute
timeout_min = min(args.timeout_min, int(args.max_usd / price + 1e-6))
there = {f.path for f in api.list_bucket_tree(bucket, prefix="heldout_w7", recursive=True)}
print(f"one {args.flavor} job at ${price * 60:.2f}/h; timeout {timeout_min} min => worst case ${timeout_min * price:.2f} (cap ${args.max_usd:.2f})")
print(f"bundle in the bucket: {'heldout_w7/bundle.tgz' in there}; no secrets in the job; image {IMAGE}")
if not args.go:
    print("DRY RUN: nothing submitted. Add --go to do it.")
    sys.exit(0)
if "heldout_w7/bundle.tgz" not in there:
    sys.exit("the bundle is not in the bucket; nothing submitted")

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
    job = api.run_job(image=IMAGE, command=["bash", "-c", open(f"{HERE}/heldout_job_base.sh").read()], env=dict(JOB_BUDGET_S=str((timeout_min - 2) * 60)),
                      secrets={}, flavor=args.flavor, timeout=f"{timeout_min}m", attempts=1, name="halo-heldout-eval-base",
                      volumes=[Volume(type="bucket", source=bucket, mount_path="/bucket")])
    job_id = job.id
    log = open(f"{HERE}/job_heldout_base_{time.strftime('%m%d-%H%M')}.log", "w")
    print(f"SUBMITTED {job.id} {job.url}", flush=True)
    last_new = time.time()
    while reason is None:
        time.sleep(args.poll_s)
        now = time.time()
        try:
            current = stage()
            lines = list(api.fetch_job_logs(job_id=job_id))
            for line in lines[len(seen):]:
                log.write(line + "\n")
                if re.search(r"HELDOUT|WEIGHTS_DONE|VLLM_READY|SMOKE_OK|ADAPTER_EFFECT|progress|RESULT|vllm |Error|Traceback", line):
                    print(f"  {line[:420]}", flush=True)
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
        if int(now - submitted) % 60 < args.poll_s:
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
            if whole and log:
                log.seek(0)
                log.truncate()
                log.write("\n".join(whole) + "\n")
        except Exception as error:
            print(f"final log fetch failed: {error}", flush=True)
    if log:
        log.close()
