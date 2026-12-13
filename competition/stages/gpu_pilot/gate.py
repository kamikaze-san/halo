"""Stop rule written before main1 (RESULTS_halo.md §107): when checkpoint 50, and later 125, is complete in the bucket,
measure on the Mac the share of the adapter update Halo's bf16 push keeps (rounding/retained.py). Under the threshold:
cancel both jobs (checkpoints stay in the bucket; the same run name resumes). A measurement that fails cancels nothing
and says so. Runs beside the launcher and reads the job ids from its log.
Usage (.venv-mlxvlm082): gate.py --run main1 --launcher-log <log> --steps 50 125 [--threshold 0.10]"""
import argparse, configparser, json, os, re, subprocess, sys, time

from huggingface_hub import HfApi

HERE = os.path.dirname(os.path.realpath(__file__))
TORCH_PY = os.path.expanduser("~/Downloads/halo-work/halo/.venv-mac/bin/python")
BASE_DIR = os.path.expanduser("~/Downloads/halo-data/round_base")
FILES = ("adapter_config.json", "adapter_model.safetensors")
LIVE = ("RUNNING", "SCHEDULING")

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--launcher-log", required=True)
ap.add_argument("--steps", type=int, nargs="+", default=[50, 125])
ap.add_argument("--threshold", type=float, default=0.10)
ap.add_argument("--poll-s", type=int, default=60)
args = ap.parse_args()

config = configparser.ConfigParser()
config.read(os.path.expanduser("~/.cache/huggingface/stored_tokens"))
api = HfApi(token=config["hf_credit"]["hf_token"])
bucket = f"{api.whoami()['name']}/halo-runs"
out_dir = os.path.expanduser(f"~/Downloads/halo-data/{args.run}_gates")
os.makedirs(out_dir, exist_ok=True)


def say(text):
    print(f"[{time.strftime('%T')}] {text}", flush=True)


def job_ids():
    found = dict(re.findall(r"^SUBMITTED (server|trainer) (\w+)", open(args.launcher_log).read(), re.M))
    return found if len(found) == 2 else None


def stage(job_id):
    return str(api.inspect_job(job_id=job_id).status.stage).split(".")[-1]


def cancel_both(ids):
    done = True
    for role, job_id in ids.items():
        for attempt in range(8):
            try:
                if stage(job_id) in LIVE:
                    api.cancel_job(job_id=job_id)
                    say(f"cancelled {role} {job_id}")
                break
            except Exception as error:
                say(f"cancel {role} attempt {attempt + 1} failed: {type(error).__name__}: {error}")
                time.sleep(10)
        else:
            done = False
    return done


def record(step, **result):
    path = f"{out_dir}/gate_{step}.json"
    with open(path + ".part", "w") as handle:
        json.dump(dict(step=step, threshold=args.threshold, **result), handle)
    os.replace(path + ".part", path)


def checkpoint_complete(step):
    prefix = f"runs/{args.run}/train/checkpoint-{step}"
    names = {f.path[len(prefix) + 1:] for f in api.list_bucket_tree(bucket, prefix=prefix, recursive=True)
             if f.path.startswith(prefix + "/")}
    return {"trainer_state.json", *FILES} <= names  # Halo writes trainer_state.json last


def measure(step):
    local = f"{out_dir}/checkpoint-{step}"
    os.makedirs(local, exist_ok=True)
    api.download_bucket_files(bucket, files=[(f"runs/{args.run}/train/checkpoint-{step}/{n}", f"{local}/{n}") for n in FILES])
    done = subprocess.run([TORCH_PY, "-I", f"{HERE}/../rounding/retained.py", "measure", f"{HERE}/../rounding/targets.json",
                           BASE_DIR, local], capture_output=True, text=True, timeout=900)
    if done.returncode:
        raise RuntimeError(done.stderr[-600:])
    return json.loads(done.stdout.strip().splitlines()[-1])


def wait_for(step):
    """True once the checkpoint is complete, False when the trainer is gone without it."""
    beat = 0
    while True:
        try:
            ids = job_ids()
            gone = ids is not None and stage(ids["trainer"]) not in LIVE
            if checkpoint_complete(step):
                return True
            if gone:
                return False
        except Exception as error:
            say(f"poll failed: {type(error).__name__}: {error}")
        if time.time() - beat > 900:
            beat = time.time()
            say(f"waiting for checkpoint {step}")
        time.sleep(args.poll_s)


for step in args.steps:
    if not wait_for(step):
        record(step, verdict="no_checkpoint")
        say(f"GATE step={step} NO_CHECKPOINT the trainer ended first")
        sys.exit(2)
    result = None
    for attempt in range(4):
        try:
            result = measure(step)
            break
        except Exception as error:
            say(f"measure attempt {attempt + 1} failed: {type(error).__name__}: {error}")
            time.sleep(60)
    if result is None:
        record(step, verdict="measure_failed")
        say(f"GATE step={step} MEASURE_FAILED nothing cancelled; measure by hand")
        sys.exit(3)
    passed = result["retained"] >= args.threshold
    say(f"GATE step={step} retained={result['retained']:.3f} update/weight={result['update_over_weight_norm']:.2e} "
        f"{'PASS' if passed else 'STOP'}")
    if passed:
        record(step, verdict="pass", **result)
        continue
    ids = job_ids()
    cancelled = cancel_both(ids) if ids else False
    record(step, verdict="stop", cancelled=cancelled, **result)
    say(f"GATE stopped the run; both jobs cancelled={cancelled}; checkpoints kept, same run name resumes")
    sys.exit(1)
say("GATE all steps passed")
