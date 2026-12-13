"""Two Hugging Face jobs on a private network: Halo's vLLM server (server_job.sh) and the environmental-GRPO trainer
(trainer_job.sh) on Gemma 4 screen_step. Default is a DRY RUN: reads prices, prints the plan and the worst-case cost,
writes nothing anywhere. --go creates the private bucket if missing, uploads the data, submits both jobs and watches them.

Fail-clean rules: one attempt, server-side timeout on both jobs, a spend cap, and both jobs are cancelled when the trainer
ends, either job dies, nothing is scheduled in time, the trainer stalls, or this watcher stops for any reason. The server
also shuts itself down when the trainer disappears. Resume: submit again with the same --run-name.

Usage (.venv-mlxvlm082): python launch_pilot.py [--go] [--run-name pilot1] [--steps 20] [--max-usd 8]
The 250-step run: --run-name main1 --data v6 --steps 250 --save-steps 25 --score-after --scan-required --min-mixed 120
--scan-budget-s 2400 --score-at 125 --timeout-min 510 --max-usd 48 --poll-s 30
Stage 3: --run-name main3 --data v9 --start-from main2:375 --start-data v8 --steps 500 --save-steps 25 --score-after
--score-at 400 425 --scan-required --min-mixed 120 --scan-budget-s 2400 --max-usd 25 --timeout-min 300 --speed
With --speed the trainer additionally applies out/speed_overlay.patch (the CPU-equivalence-tested halo speed
switches) on top of the committed diff and trains with reuse_vision_features, skip_inactive_row_compute,
no_grad_scoring_batch_size=8 and log_phase_times; the job falls back once without them if training dies before
its first completed step. Without --speed nothing changes anywhere.
The token is the `hf_credit` entry of ~/.cache/huggingface/stored_tokens; it is never printed or sent to a job.
"""
import hashlib
import inspect
import argparse, base64, configparser, gzip, json, os, re, shutil, subprocess, sys, tempfile, time

from huggingface_hub import HfApi, Volume

HERE = os.path.dirname(os.path.realpath(__file__))
HALO = os.path.expanduser("~/Downloads/halo-work/halo-private")
SERVER_EXTRA_MIN = 15  # the server's limit outlasts the trainer's, which may start later and must still score
IMAGES = {"server": "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", "trainer": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"}

ap = argparse.ArgumentParser()
ap.add_argument("--go", action="store_true", help="actually submit (spends credit)")
ap.add_argument("--run-name", default="pilot1")
ap.add_argument("--bucket", default="halo-runs")
ap.add_argument("--flavor", default="rtx-pro-6000")
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--save-steps", type=int, default=5)
ap.add_argument("--max-usd", type=float, default=8.0, help="cancel both jobs when the estimated spend of both reaches this")
ap.add_argument("--timeout-min", type=int, default=75, help="server-side timeout of each job")
ap.add_argument("--schedule-min", type=float, default=12.0)
ap.add_argument("--score-run", default="", help="score the last checkpoint of this finished run instead of training")
ap.add_argument("--reuse-scan-from", default="", help="earlier run name whose screen choice the new run takes over")
ap.add_argument("--stall-min", type=float, default=12.0, help="cancel if the running trainer prints nothing this long")
ap.add_argument("--data", default="v4", choices=("v4", "v6", "v8", "v9"), help="screen_steps build to train on")
ap.add_argument("--start-from", default="", help="<run>:<step>: continue that run's checkpoint as a new run (needs --score-after and --start-data)")
ap.add_argument("--warm-start-from", default="", help="<run>:<step>: seed the adapter from that checkpoint's adapter_model.safetensors (config key adapter_warm_start_path) and still train from step 0; mutually exclusive with --start-from")
ap.add_argument("--lora-targets", default="", choices=("attn", "attn_mlp", "attn_mlp_experts"),
                help="overwrite lora_target_modules in the trainer config with this target set (attn = the in-repo regex)")
ap.add_argument("--start-data", default="", choices=("", "v4", "v6", "v8", "v9"), help="screen_steps build the --start-from run was trained on")
ap.add_argument("--score-after", action="store_true", help="score the practice screens before and after training, and stop training early enough to do it")
ap.add_argument("--score-at", type=int, nargs="*", default=[], help="with --score-after: also pause and score at these steps")
ap.add_argument("--scan-budget-s", type=int, default=1200)
ap.add_argument("--min-mixed", type=int, default=8)
ap.add_argument("--scan-required", action="store_true", help="end the job rather than train on all rows without a mixed list")
ap.add_argument("--speed", action="store_true", help="train with the halo speed switches (overlay patch + four config keys); off is exactly today")
ap.add_argument("--overlay", default=os.path.join(HERE, "speed", "speed_overlay.patch"),
               help="the speed-switch halo diff applied on top of the committed diff (with --speed)")
ap.add_argument("--dither", action="store_true", help="push weights with fixed-dither stochastic rounding (second overlay + rollout_weight_dither: true); off is unchanged")
ap.add_argument("--push-changed-only", action="store_true", help="push only LoRA fold targets during weight sync (rollout_push_changed_only: true); off sends all dense weights")
ap.add_argument("--dither-overlay", default=os.path.join(os.path.dirname(HERE), "gemini", "scratch", "dither_test", "dither_overlay.patch"),
               help="the dither/partial-push halo diff applied after any speed overlay")
ap.add_argument("--poll-s", type=int, default=15)
args = ap.parse_args()
if args.score_at and (not args.score_after or args.score_at != sorted(set(args.score_at))
                      or any(at <= 0 or at >= args.steps or at % args.save_steps for at in args.score_at)):
    sys.exit("--score-at: needs --score-after; increasing multiples of --save-steps below --steps")
if args.start_from and (not args.score_after or not args.start_data or not re.fullmatch(r"[a-z0-9-]{1,24}:\d+", args.start_from)):
    sys.exit("--start-from <run>:<step> needs --score-after and --start-data")
if args.start_from and args.steps <= int(args.start_from.split(":")[1]):
    sys.exit(f"--steps is the step to STOP at and must exceed the --start-from step, else nothing trains: got {args.steps} from {args.start_from}")
if args.warm_start_from and args.start_from:
    sys.exit("--warm-start-from and --start-from are mutually exclusive: --start-from resumes the checkpoint, --warm-start-from only seeds the adapter and trains from step 0")
if args.warm_start_from and not re.fullmatch(r"[a-z0-9-]{1,24}:\d+", args.warm_start_from):
    sys.exit("--warm-start-from must look like <run>:<step>")
if not re.fullmatch(r"[a-z0-9-]{1,24}", args.run_name):
    sys.exit("--run-name: 1-24 lowercase letters, digits or dashes")

# the same lora_target_modules regexes as modal_run/grpo_modal.py --lora-targets
LORA_TARGET_PATTERNS = {
    "attn": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    "attn_mlp": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"|.*language_model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)",
    # TODO(expert naming): the expert entries assume the HF Gemma MoE module names
    # ...mlp.experts.<i>.gate_up_proj / down_proj; verify against Halo's expert_lora docs before use.
    "attn_mlp_experts": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                        r"|.*language_model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)"
                        r"|.*language_model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_up_proj|down_proj)",
}
if args.lora_targets == "attn_mlp_experts":
    sys.exit("--lora-targets attn_mlp_experts is not wired yet (expert targets must be list entries, not a regex)")
lora_target_re = LORA_TARGET_PATTERNS[args.lora_targets] if args.lora_targets else ""


def git(*parts):
    return subprocess.run(["git", "-C", HALO, *parts], check=True, capture_output=True).stdout


dirty = git("status", "--porcelain").decode().strip()
if dirty:
    sys.exit(f"halo-private has uncommitted changes; commit first so the job runs a known commit:\n{dirty[:600]}")
base = re.search(r'^base_commit:\s*"([0-9a-f]{40})"', open(f"{HALO}/competition/submission.yaml").read(), re.M).group(1)
head = git("rev-parse", "HEAD").decode().strip()
patch = base64.b64encode(gzip.compress(git("diff", "--binary", base, "HEAD"), 9)).decode()
if len(patch) > 120_000:
    sys.exit(f"patch is {len(patch)} bytes of base64; an environment variable holds at most about 128k")
probe = base64.b64encode(gzip.compress(open(f"{HERE}/probe_gap.py", "rb").read(), 9)).decode()
# --speed: the halo speed switches ride as an overlay on top of the committed diff — nothing is committed for
# them. Refused here, at dry run and at submit, if the patch does not apply at HEAD.
overlay_b64 = overlay_sha = ""
if args.speed:
    if not os.path.isfile(args.overlay) or os.path.getsize(args.overlay) == 0:
        sys.exit(f"--speed needs the overlay patch {args.overlay}: missing or empty")
    overlay_bytes = open(args.overlay, "rb").read()
    overlay_sha = hashlib.sha256(overlay_bytes).hexdigest()
    overlay_b64 = base64.b64encode(gzip.compress(overlay_bytes, 9)).decode()
    if len(overlay_b64) > 120_000:
        sys.exit(f"the overlay is {len(overlay_b64)} bytes of base64; an environment variable holds at most about 128k")
    check = subprocess.run(["git", "-C", HALO, "apply", "--check", "-"], input=overlay_bytes, capture_output=True)
    if check.returncode != 0:
        sys.exit(f"--speed: the overlay patch does not apply to halo-private at HEAD "
                 f"({check.stderr.decode()[:400]}); regenerate it against a clean halo/")
dither_overlay_b64 = dither_overlay_sha = ""
if args.dither or args.push_changed_only:
    flag_label = "--dither" if args.dither else "--push-changed-only"
    if not os.path.isfile(args.dither_overlay) or os.path.getsize(args.dither_overlay) == 0:
        sys.exit(f"{flag_label} needs the dither overlay patch {args.dither_overlay}: missing or empty")
    dither_overlay_bytes = open(args.dither_overlay, "rb").read()
    dither_overlay_sha = hashlib.sha256(dither_overlay_bytes).hexdigest()
    dither_overlay_b64 = base64.b64encode(gzip.compress(dither_overlay_bytes, 9)).decode()
    if len(dither_overlay_b64) > 120_000:
        sys.exit(f"the dither overlay is {len(dither_overlay_b64)} bytes of base64; an environment variable holds at most about 128k")
    dcheck = subprocess.run(["git", "-C", HALO, "apply", "--check", "-"], input=dither_overlay_bytes, capture_output=True)
    if dcheck.returncode != 0:
        sys.exit(f"{flag_label}: {args.dither_overlay} does not apply to halo-private at HEAD "
                 f"({dcheck.stderr.decode()[:400]})")
    if args.speed:
        # Check stacked apply (speed_overlay then dither_overlay) on a temp copy of touched files without mutating HALO.
        touched = set(re.findall(r"^\+\+\+ b/(.+)$", overlay_bytes.decode(errors="ignore") + "\n" + dither_overlay_bytes.decode(errors="ignore"), re.M))
        with tempfile.TemporaryDirectory() as tmpdir:
            for rel in touched:
                src = os.path.join(HALO, rel)
                if os.path.isfile(src):
                    dst = os.path.join(tmpdir, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
            subprocess.run(["git", "-C", tmpdir, "init", "-q"], check=True)
            s1 = subprocess.run(["git", "-C", tmpdir, "apply", "-"], input=overlay_bytes, capture_output=True)
            s2 = subprocess.run(["git", "-C", tmpdir, "apply", "--check", "-"], input=dither_overlay_bytes, capture_output=True)
            if s1.returncode != 0 or s2.returncode != 0:
                err = (s1.stderr or s2.stderr).decode()[:400]
                sys.exit(f"--speed + {flag_label}: dither overlay does not stack on top of speed overlay ({err})")
DATA = os.path.expanduser(f"~/Downloads/halo-data/screen_steps_{args.data}")
data_name = "screen_steps" if args.data == "v4" else f"screen_steps_{args.data}"  # v4 keeps the first runs' bucket path
files = {f"data/{data_name}/{n}.parquet": f"{DATA}/{n}.parquet" for n in ("train", "test", "dev")}

config = configparser.ConfigParser()
config.read(os.path.expanduser("~/.cache/huggingface/stored_tokens"))
api = HfApi(token=config["hf_credit"]["hf_token"])
price = {h.name: h for h in api.list_jobs_hardware()}[args.flavor].unit_cost_usd  # dollars per minute per job
# The timeout bounds the worst case even with no watcher: both jobs billing until it.
extra = SERVER_EXTRA_MIN if args.score_after else 0
timeout_min = min(args.timeout_min, int((args.max_usd / price - extra) / 2 + 1e-6))  # the worst case stays inside the cap
timeouts = {"server": timeout_min + extra, "trainer": timeout_min}
worst = sum(timeouts.values()) * price

# The dry run must fail where the submission would: an older huggingface_hub has no `attempts` (one try, no retry).
try:
    inspect.signature(HfApi.run_job).bind(api, image="", command=[], env={}, secrets={}, flavor="", timeout="1m", attempts=1,
                                          network_group="g", network_aliases=["a"], name="n", volumes=[])
except TypeError as error:
    sys.exit(f"this Python's huggingface_hub cannot submit the jobs ({error}); run with ~/Downloads/MARCH-Orz/.venv-mlxvlm082/bin/python")
namespace = api.whoami()["name"]
bucket = f"{namespace}/{args.bucket}"
group = f"pilot-{args.run_name}-{int(time.time()) % 1000000}"
commands = {role: ["bash", "-c", open(f"{HERE}/{role}_job.sh").read()] for role in ("server", "trainer")}
trainer_env = dict(RUN_NAME=args.run_name, STEPS=str(args.steps), SAVE_STEPS=str(args.save_steps),
                   BASE=base, PATCH_B64=patch, PROBE_B64=probe,
                   REUSE_SCAN_FROM=args.reuse_scan_from, SCORE_RUN=args.score_run, DATA_NAME=data_name,
                   START_FROM=args.start_from, WARM_START_FROM=args.warm_start_from, LORA_TARGETS=lora_target_re, START_DATA_NAME=("screen_steps" if args.start_data == "v4" else f"screen_steps_{args.start_data}") if args.start_data else "",
                   SCORE_AFTER=str(int(args.score_after)), SCORE_AT=" ".join(map(str, args.score_at)), SCAN_REQUIRED=str(int(args.scan_required)),
                   SCAN_BUDGET_S=str(args.scan_budget_s), MIN_MIXED=str(args.min_mixed),
                   JOB_BUDGET_S=str(timeout_min * 60 if args.score_after else 0))
if args.speed:
    trainer_env.update(SPEED="1", OVERLAY_B64=overlay_b64, OVERLAY_SHA256=overlay_sha)
if args.dither or args.push_changed_only:
    trainer_env.update(DITHER_OVERLAY_B64=dither_overlay_b64, DITHER_OVERLAY_SHA256=dither_overlay_sha)
if args.dither:
    trainer_env["DITHER"] = "1"
if args.push_changed_only:
    trainer_env["PUSH_CHANGED_ONLY"] = "1"
envs = {"server": {}, "trainer": trainer_env}

print(f"flavor {args.flavor} x 2 jobs at ${price * 60:.2f}/h each; timeouts {timeouts} min  =>  worst case ${worst:.2f} (cap ${args.max_usd:.2f})")
print(f"images: {IMAGES}")
print(f"code: competition base {base[:12]} + diff to {head[:12]} ({len(patch)} bytes in an env var); no secrets in either job")
print(f"private bucket {bucket}, mounted at /bucket in the trainer; run directory runs/{args.run_name}; network group {group}")
for target, source in files.items():
    print(f"  data {os.path.getsize(source) / 1e6:.0f} MB -> {target}")
print(f"steps {args.steps}, checkpoint every {args.save_steps}, practice scores at 0{''.join(f', {at}' for at in args.score_at)}, {args.steps}" if args.score_after else f"steps {args.steps}, checkpoint every {args.save_steps}")
if args.warm_start_from:
    # WARM_START_FROM/LORA_TARGETS are default-off switches: trainer_job.sh must grow the same handling
    # trainer_job_replay.sh already has for them to take effect on this HF path.
    print(f"warm start: adapter_warm_start_path=/bucket/runs/{args.warm_start_from.split(':')[0]}/train/checkpoint-"
          f"{args.warm_start_from.split(':')[1]} (from --warm-start-from {args.warm_start_from}); NOT a resume: "
          f"training starts at step 0 and runs --steps={args.steps} steps")
if args.lora_targets:
    print(f"lora targets: {args.lora_targets} -> lora_target_modules '{lora_target_re}'")
if args.speed:
    print(f"speed switches ON: overlay {args.overlay} (sha256 {overlay_sha}, {len(overlay_b64)} bytes) on top of the committed diff; "
          "training gets reuse_vision_features=true, skip_inactive_row_compute=true, no_grad_scoring_batch_size=8, log_phase_times=true; "
          "one fallback without them if training dies before its first completed step")
if args.dither or args.push_changed_only:
    keys_on = (["rollout_weight_dither=true"] if args.dither else []) + (["rollout_push_changed_only=true"] if args.push_changed_only else [])
    print(f"dither overlay ON: {args.dither_overlay} (sha256 {dither_overlay_sha}, {len(dither_overlay_b64)} bytes); config sets {', '.join(keys_on)}")
if not args.go:
    print("DRY RUN: nothing created, uploaded or submitted. Add --go to do it.")
    sys.exit(0)

api.create_bucket(bucket, private=True, exist_ok=True)
info = api.bucket_info(bucket)
if not info.private:
    sys.exit(f"bucket {bucket} is not private; nothing uploaded")
present = {f.path: f.size for f in api.list_bucket_tree(bucket, prefix="data", recursive=True) if getattr(f, "size", None) is not None}
missing = [(source, target) for target, source in files.items() if present.get(target) != os.path.getsize(source)]
if missing:
    print(f"uploading {len(missing)} data file(s)", flush=True)
    api.batch_bucket_files(bucket, add=missing)
print("data in place", flush=True)

jobs, logs = {}, {}
stamp = time.strftime("%m%d-%H%M")


def submit(role, **extra):
    job = api.run_job(image=IMAGES[role], command=commands[role], env=envs[role], secrets={}, flavor=args.flavor,
                      timeout=f"{timeouts[role]}m", attempts=1, network_group=group,
                      network_aliases=["vllm" if role == "server" else "trainer"], name=f"halo-{args.run_name}-{role}", **extra)
    jobs[role] = job.id
    logs[role] = open(f"{HERE}/job_{args.run_name}_{stamp}_{role}.log", "w")
    print(f"SUBMITTED {role} {job.id} {job.url}", flush=True)


def stage_of(role):
    return str(api.inspect_job(job_id=jobs[role]).status.stage).split(".")[-1]


def cancel_all(why):
    print(f"!! CANCEL ({why})", flush=True)
    for role, job_id in jobs.items():
        for attempt in range(5):
            try:
                if stage_of(role) in ("RUNNING", "SCHEDULING"):
                    api.cancel_job(job_id=job_id)
                    print(f"cancelled {role} {job_id}", flush=True)
                break
            except Exception as error:
                print(f"cancel {role} attempt {attempt + 1} failed: {type(error).__name__}: {error}", flush=True)
                time.sleep(10)


CRASH = {"trainer": re.compile(r"PILOT_FAILED|OutOfMemoryError|CUDA out of memory"),
         "server": re.compile(r"SERVER_FAILED|OutOfMemoryError|CUDA out of memory")}
SHOW = {"trainer": re.compile(r""), "server": re.compile(r"SERVER_|ERROR|Error|Traceback|throughput|startup complete")}
running, ended, stages, reason = {}, {}, {}, None
TAIL, tails = 4000, {}  # each poll reads only the log's end; the whole log is fetched once at the finish


def new_lines(role, window):
    """The lines of this window that follow the last five already seen (all of them if those scrolled away)."""
    before = tails.get(role, [])
    fresh = window
    for end in range(len(window), len(before) - 1, -1):
        if before and window[end - len(before):end] == before:
            fresh = window[end:]
            break
    tails[role] = (before + fresh)[-5:]
    return fresh
submitted = time.time()
try:
    submit("server")
    submit("trainer", volumes=[Volume(type="bucket", source=bucket, mount_path="/bucket")])
    last_new, crashed = time.time(), None
    while reason is None:
        time.sleep(args.poll_s)
        try:
            for role in jobs:
                stages[role] = stage_of(role)
                new = new_lines(role, list(api.fetch_job_logs(job_id=jobs[role], tail=TAIL)))
                for line in new:
                    logs[role].write(line + "\n")
                    if SHOW[role].search(line):
                        print(f"  {role[0]}| {line[:600]}", flush=True)
                    if CRASH[role].search(line) and crashed is None:
                        crashed = time.time()
                logs[role].flush()
                if role == "trainer" and new:
                    last_new = time.time()
        except Exception as error:  # a network blip must not drop the watch; the timeout and the cap still bound the cost
            print(f"poll failed: {type(error).__name__}: {error}", flush=True)
            last_new = time.time()  # silence we could not observe (network, sleeping laptop) is not a stalled trainer
        now = time.time()
        for role, stage in stages.items():
            if stage == "RUNNING":
                running.setdefault(role, now)
            elif stage != "SCHEDULING" and role in running:
                ended.setdefault(role, now)
        spent = sum((ended.get(role, now) - start) / 60 * price for role, start in running.items())
        elapsed = (now - submitted) / 60
        print(f"[{elapsed:5.1f} min] {stages}  est spend ${spent:.2f}", flush=True)
        if stages.get("trainer") not in (None, "RUNNING", "SCHEDULING"):
            reason = f"trainer ended: {stages['trainer']}"
        elif stages.get("server") not in (None, "RUNNING", "SCHEDULING"):
            reason = f"server ended: {stages['server']}"
        elif spent >= args.max_usd:
            reason = f"spend cap ${args.max_usd:.2f}"
        elif elapsed > args.schedule_min and "SCHEDULING" in stages.values():
            reason = f"not running after {args.schedule_min:.0f} min"
        elif "trainer" in running and (now - max(last_new, running["trainer"])) / 60 > args.stall_min:
            reason = f"trainer printed nothing for {args.stall_min:.0f} min"
        elif crashed and now - crashed > 90:
            reason = "failure marker, still running 90 s later"
    cancel_all(reason)
except BaseException as error:  # Ctrl+C, a network error, anything: never leave a billing job behind
    reason = f"watcher stopped by {type(error).__name__}: {error}"
    cancel_all(reason)
finally:
    now = time.time()
    spent = sum((ended.get(role, now) - start) / 60 * price for role, start in running.items())
    final = {}
    for role in jobs:
        try:
            final[role] = stage_of(role)
        except Exception as error:
            final[role] = f"unknown ({type(error).__name__})"
    if any(stage in ("RUNNING", "SCHEDULING") for stage in final.values()):
        cancel_all("final safety cancel")
    print(f"\nFINAL {final} reason={reason} estimated spend ${spent:.2f}")
    for role in jobs:
        try:
            whole = list(api.fetch_job_logs(job_id=jobs[role]))
            if whole:
                logs[role].seek(0)
                logs[role].truncate()
                logs[role].write("\n".join(whole) + "\n")
                logs[role].flush()
        except Exception as error:
            print(f"whole {role} log not fetched: {type(error).__name__}: {error}", flush=True)
    json.dump(dict(run=args.run_name, jobs=jobs, final=final, reason=reason, est_usd=round(spent, 2), flavor=args.flavor, base=base, head=head),
              open(f"{HERE}/job_{args.run_name}_{stamp}.json", "w"))
