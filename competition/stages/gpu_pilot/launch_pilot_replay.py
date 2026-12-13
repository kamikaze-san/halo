"""Two Hugging Face jobs on a private network for multi-turn ScreenReplay GRPO (dry-run by default).

Stage 4 launcher adapted from launch_pilot.py / launch_pilot_replay.py:
- Starts from main3:500, trains +10 steps (max_steps 510, save every 5) on screen_replay_v2.
- Supports the same speed (--speed / --overlay) and weight-push (--dither / --push-changed-only / --dither-overlay)
  options as launch_pilot.py, with fail-early patch/stack checks.
- Scores the 100 held-out replay episodes at start and end, and at the end (with the final checkpoint pushed) also
  scores the 482 screen_steps_v9 dev single screens under screen_step unless time is short.
- Prints worst-case cost for both --timeout-min and --max-usd (rehearsal cap $6).
"""

from __future__ import annotations

import argparse
import base64
import configparser
import gzip
import hashlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

from huggingface_hub import HfApi, Volume

HERE = os.path.dirname(os.path.realpath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
HALO = os.path.expanduser("~/Downloads/halo-work/halo-private")
PATCH_MOD_PATH = os.path.join(REPO, "gemini", "scratch", "make_replay_patch.py")
_spec = importlib.util.spec_from_file_location("make_replay_patch_pinned", PATCH_MOD_PATH)
assert _spec and _spec.loader, f"cannot load {PATCH_MOD_PATH}"
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
build_combined_patch = _mod.build_combined_patch

SERVER_EXTRA_MIN = 15  # server outlasts trainer so final push + replay & screen_step evals complete
IMAGES = {"server": "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", "trainer": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"}
OFFLINE_PRICE_PER_MIN = 2.75 / 60.0  # rtx-pro-6000 reference rate ($2.75/h, RESULTS_halo.md §3060)


def validate_server_script(server_sh_path: str, server_env: dict[str, str] | None = None) -> str:
    """Ensure server_job.sh exists, disables vLLM V2 runner (vllm#50539), and uses --max-model-len 8192."""
    if not os.path.isfile(server_sh_path):
        sys.exit(f"missing server script: {server_sh_path}")
    server_sh_text = open(server_sh_path, encoding="utf-8").read()
    if not re.search(r"export\s+VLLM_USE_V2_MODEL_RUNNER=(?:0|\$\{PILOT_V2_RUNNER:-0\})(?=\s|$)", server_sh_text):
        sys.exit(f"{server_sh_path} must set VLLM_USE_V2_MODEL_RUNNER=0 (vLLM 0.32 Gemma 4 attention bug)")
    if (server_env or {}).get("PILOT_V2_RUNNER", "0") != "0":
        sys.exit("server env must keep PILOT_V2_RUNNER=0")
    if "--max-model-len 8192" not in server_sh_text:
        sys.exit(f"{server_sh_path} does not match expected --max-model-len 8192")
    if "--mm-processor-kwargs" not in server_sh_text:
        sys.exit(f"{server_sh_path} missing --mm-processor-kwargs")
    if '--host "${VLLM_HOST:-0.0.0.0}"' not in server_sh_text:
        sys.exit(f'{server_sh_path} must pass --host "${{VLLM_HOST:-0.0.0.0}}" to vllm serve '
                 "(default identical to vLLM's own; the Modal launcher sets VLLM_HOST=:: for its IPv6-only i6pn network)")
    return server_sh_text


def preflight_bucket(api, bucket: str, run_name: str, start_from: str, resume: bool = False) -> None:
    """Refuse before paying if runs/<run_name> conflicts with --resume or --start-from checkpoint is missing."""
    run_prefix = f"runs/{run_name}"
    existing = [
        f
        for f in api.list_bucket_tree(bucket, prefix=run_prefix, recursive=True)
        if f.path == run_prefix or f.path.startswith(run_prefix + "/")
    ]
    if existing and not resume:
        sys.exit(
            f"run {bucket}/{run_prefix} already exists ({len(existing)} entries); "
            "pass --resume to continue it or use a fresh --run-name"
        )
    if resume and not existing:
        sys.exit(f"--resume requested, but {bucket}/{run_prefix} does not exist yet")
    if start_from:
        src_run, src_step = start_from.split(":", 1)
        ckpt_prefix = f"runs/{src_run}/train/checkpoint-{src_step}"
        ckpt_files = [
            f
            for f in api.list_bucket_tree(bucket, prefix=ckpt_prefix, recursive=True)
            if f.path == ckpt_prefix or f.path.startswith(ckpt_prefix + "/")
        ]
        if not ckpt_files:
            sys.exit(f"START_FROM checkpoint not found in bucket: {bucket}/{ckpt_prefix}")


def validate_trainer_config(config_path: str, steps: int, start_from: str, require_equal: bool = True) -> None:
    """Trainer-config preflight, shared with modal_run/grpo_modal.py (import, do not copy).

    Refuses before paying when the trainer config's max_steps disagrees with --steps (unless
    require_equal=False, used by the Modal --smoke run whose steps are start+2), sits at or below
    the resume step (a resume can then train zero steps and still exit successfully after the
    full-timeout bill), or has max_turns under 10 (whole-task episodes carry up to
    start_distance+2 = 10 turns, and the env's effective cap is min(config max_turns, episode
    max_turns), so a 4 would truncate every 5-8-step episode to an unreachable goal)."""
    cfg = os.path.abspath(os.path.expanduser(config_path))
    if not os.path.isfile(cfg):
        sys.exit(f"--config: no such file {cfg}")
    cfg_text = open(cfg, encoding="utf-8").read()
    m = re.search(r"^\s*max_steps:\s*(\d+)\s*$", cfg_text, re.M)
    if not m:
        sys.exit(f"--config: no 'max_steps:' line found in {cfg}")
    cfg_steps = int(m.group(1))
    if require_equal and cfg_steps != steps:
        sys.exit(f"config max_steps ({cfg_steps}) != --steps ({steps}); set them equal before paying")
    if start_from and cfg_steps <= int(start_from.split(":")[1]):
        sys.exit(f"config max_steps ({cfg_steps}) must exceed the --start-from step "
                 f"({start_from.split(':')[1]}), or the resume trains zero steps")
    m = re.search(r"^\s*max_turns:\s*(\d+)\s*$", cfg_text, re.M)
    if not m:
        sys.exit(f"--config: no 'max_turns:' line found in {cfg}")
    if int(m.group(1)) < 10:
        sys.exit(f"config max_turns ({m.group(1)}) is below 10: whole-task episodes run up to "
                 f"start_distance + 2 = 10 turns and would be truncated short of the goal")


def _encode_overlay(flag_label: str, path: str) -> tuple[bytes, str, str]:
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        sys.exit(f"{flag_label} needs the overlay patch {path}: missing or empty")
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(gzip.compress(raw, 9)).decode()
    if len(b64) > 120_000:
        sys.exit(f"{flag_label}: overlay is {len(b64)} bytes of base64; limit is 120000")
    check = subprocess.run(["git", "-C", HALO, "apply", "--check", "-"], input=raw, capture_output=True)
    if check.returncode != 0:
        sys.exit(f"{flag_label}: {path} does not apply to halo-private at HEAD ({check.stderr.decode()[:400]})")
    return raw, sha, b64


def verify_overlay_stack(overlay_bytes: bytes, dither_overlay_bytes: bytes, flag_label: str) -> None:
    """Fail early when the dither/partial-push overlay does not apply on top of the speed overlay.
    Shared with modal_run/grpo_modal.py (import, do not copy)."""
    touched = set(
        re.findall(
            r"^\+\+\+ b/(.+)$",
            overlay_bytes.decode(errors="ignore") + "\n" + dither_overlay_bytes.decode(errors="ignore"),
            re.M,
        )
    )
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="actually submit (spends credit)")
    ap.add_argument("--offline", action="store_true", help="dry-run without reading stored_tokens or hitting HF network")
    ap.add_argument("--run-name", default="replay-rehearsal")
    ap.add_argument("--bucket", default="halo-runs")
    ap.add_argument("--flavor", default="rtx-pro-6000")
    ap.add_argument("--steps", type=int, default=510, help="Global max_steps (510 = +10 steps from main3:500)")
    ap.add_argument("--save-steps", type=int, default=5)
    ap.add_argument("--max-usd", type=float, default=11.0, help="cancel both jobs when estimated spend reaches this")
    ap.add_argument("--timeout-min", type=int, default=110, help="trainer timeout in minutes (server gets +15m)")
    ap.add_argument("--resume", action="store_true", help="continue an existing runs/<run-name> (reuses step0 & latest checkpoint)")
    ap.add_argument("--schedule-min", type=float, default=12.0)
    ap.add_argument("--stall-min", type=float, default=12.0)
    ap.add_argument("--data-dir", default=os.path.expanduser("~/Downloads/halo-data/screen_replay"))
    ap.add_argument("--data-name", default="screen_replay_v2")
    ap.add_argument("--v9-dev", default=os.path.expanduser("~/Downloads/halo-data/screen_steps_v9/dev.parquet"),
                    help="482 screen_steps_v9 dev screens for end screen_step scoring (bucket data/screen_steps_v9/dev.parquet)")
    ap.add_argument("--start-from", default="main3:500", help="<run>:<step> (or '' to start from base)")
    ap.add_argument("--config", default="", help="the trainer config yaml; when given, its max_steps is checked against --steps before paying")
    ap.add_argument("--speed", action="store_true", help="train with halo speed switches (overlay patch + 4 config keys)")
    ap.add_argument("--overlay", default=os.path.join(HERE, "speed", "speed_overlay.patch"),
                    help="the speed-switch halo diff applied on top of the replay patch (with --speed)")
    ap.add_argument("--dither", action="store_true", help="push weights with fixed-dither stochastic rounding (second overlay + rollout_weight_dither: true)")
    ap.add_argument("--push-changed-only", action="store_true", help="push only LoRA fold targets during weight sync (rollout_push_changed_only: true)")
    ap.add_argument("--dither-overlay", default=os.path.join(REPO, "gemini", "scratch", "dither_test", "dither_overlay.patch"),
                    help="the dither/partial-push halo diff applied after any speed overlay")
    ap.add_argument("--step-min", type=float, default=5.0,
                    help="minutes budgeted per training step in the pre-pay timeout check (whole1 measured ~1.0-1.4 at 10 turns)")
    ap.add_argument("--poll-s", type=int, default=15)
    args = ap.parse_args()

    if args.go and args.offline:
        sys.exit("--go and --offline cannot be combined")
    if not re.fullmatch(r"[a-z0-9-]{1,24}", args.run_name):
        sys.exit("--run-name: 1-24 lowercase letters, digits or dashes")
    if args.timeout_min <= 0:
        sys.exit(f"--timeout-min must be positive, got {args.timeout_min}")
    if args.max_usd <= 0:
        sys.exit(f"--max-usd must be positive, got {args.max_usd}")
    if args.start_from:
        if not re.fullmatch(r"[a-z0-9-]{1,24}:\d+", args.start_from):
            sys.exit("--start-from must look like <run>:<step>")
        src_step = int(args.start_from.split(":")[1])
        if args.steps <= src_step:
            sys.exit(f"--steps ({args.steps}) must exceed --start-from step ({src_step}); use e.g. --steps {src_step + 10}")
    if args.config:
        # the trainer's config must agree with --steps (and sit above the resume step), or a resume
        # can train zero steps and still exit successfully after the full-timeout bill; and max_turns
        # must be 10: whole-task episodes carry up to start_distance+2 = 10 turns, and the env's
        # effective cap is min(config max_turns, episode max_turns), so a 4 would truncate every
        # 5-8-step episode to an unreachable goal
        validate_trainer_config(args.config, args.steps, args.start_from)

    base, head, patch = build_combined_patch()
    if len(patch) > 120_000:
        sys.exit(f"patch is {len(patch)} bytes of base64; limit is 120000")

    overlay_bytes = b""
    overlay_sha = overlay_b64 = ""
    if args.speed:
        overlay_bytes, overlay_sha, overlay_b64 = _encode_overlay("--speed", args.overlay)

    dither_overlay_bytes = b""
    dither_overlay_sha = dither_overlay_b64 = ""
    if args.dither or args.push_changed_only:
        flag_label = "--dither" if args.dither else "--push-changed-only"
        dither_overlay_bytes, dither_overlay_sha, dither_overlay_b64 = _encode_overlay(flag_label, args.dither_overlay)
        if args.speed:
            verify_overlay_stack(overlay_bytes, dither_overlay_bytes, flag_label)

    data_dir = os.path.abspath(os.path.expanduser(args.data_dir))
    files = {
        f"data/{args.data_name}/train.parquet": os.path.join(data_dir, "train.parquet"),
        f"data/{args.data_name}/test.parquet": os.path.join(data_dir, "test.parquet"),
        f"data/{args.data_name}/replay_images.tar": os.path.join(data_dir, "replay_images.tar"),
    }
    for target, source in files.items():
        if not os.path.isfile(source) or os.path.getsize(source) == 0:
            sys.exit(f"missing or empty data file {source} (for {target}); run pack_replay_train.py first")

    v9_dev = os.path.abspath(os.path.expanduser(args.v9_dev)) if args.v9_dev else ""
    if v9_dev and os.path.isfile(v9_dev) and os.path.getsize(v9_dev) > 0:
        files["data/screen_steps_v9/dev.parquet"] = v9_dev

    api = None
    price = OFFLINE_PRICE_PER_MIN
    namespace = "dry-run"
    price_note = "offline fallback rate"
    if not args.offline:
        try:
            config = configparser.ConfigParser()
            config.read(os.path.expanduser("~/.cache/huggingface/stored_tokens"))
            api = HfApi(token=config["hf_credit"]["hf_token"])
            price = {h.name: h for h in api.list_jobs_hardware()}[args.flavor].unit_cost_usd
            namespace = api.whoami()["name"]
            price_note = "live HF rate"
        except Exception as err:
            if args.go:
                sys.exit(f"HF lookup failed for --go: {err}")
            api = None
            price_note = f"offline fallback ({type(err).__name__})"

    extra = SERVER_EXTRA_MIN
    uncapped_timeouts = {"server": args.timeout_min + extra, "trainer": args.timeout_min}
    uncapped_worst = sum(uncapped_timeouts.values()) * price
    cap_trainer_min = int((args.max_usd / price - extra) / 2 + 1e-6)
    while cap_trainer_min > 0 and (2 * cap_trainer_min + extra) * price > args.max_usd + 1e-9:
        cap_trainer_min -= 1
    timeout_min = min(args.timeout_min, cap_trainer_min)
    if timeout_min <= 0:
        sys.exit(f"--max-usd ({args.max_usd}) is too small for price ${price * 60:.2f}/h")
    n_steps = (args.steps - int(args.start_from.split(":")[1])) if args.start_from else args.steps
    min_trainer_min = (26 + 10) if args.resume else int(25 + args.step_min * n_steps + 26 + 0.999)
    if timeout_min < min_trainer_min:
        min_usd = (2 * min_trainer_min + extra) * price
        why = (
            f"26m reserve + 10m TRAIN_MIN_S"
            if args.resume
            else f"25m pre-training + {n_steps}x{args.step_min:g}m steps + 26m reserve"
        )
        sys.exit(
            f"budget too small: effective trainer timeout {timeout_min}m < required {min_trainer_min}m ({why}); "
            f"set --timeout-min >= {min_trainer_min} and --max-usd >= {min_usd:.2f} (or pass --resume)"
        )
    timeouts = {"server": timeout_min + extra, "trainer": timeout_min}
    worst = sum(timeouts.values()) * price

    try:
        inspect.signature(HfApi.run_job).bind(
            api,
            image="",
            command=[],
            env={},
            secrets={},
            flavor="",
            timeout="1m",
            attempts=1,
            network_group="g",
            network_aliases=["a"],
            name="n",
            volumes=[],
        )
    except TypeError as error:
        msg = f"this Python's huggingface_hub cannot submit the jobs ({error}); run with ~/Downloads/MARCH-Orz/.venv-mlxvlm082/bin/python"
        if args.offline and not args.go:
            print(f"WARN (offline dry-run): {msg}")
        else:
            sys.exit(msg)

    server_env: dict[str, str] = {}
    server_sh_text = validate_server_script(os.path.join(HERE, "server_job.sh"), server_env)
    trainer_sh_path = os.path.join(HERE, "trainer_job_replay.sh")
    if not os.path.isfile(trainer_sh_path):
        sys.exit(f"missing trainer script: {trainer_sh_path}")

    bucket = f"{namespace}/{args.bucket}"
    group = f"replay-{args.run_name}-{int(time.time()) % 1000000}"
    commands = {
        "server": ["bash", "-c", server_sh_text],
        "trainer": ["bash", "-c", open(trainer_sh_path, encoding="utf-8").read()],
    }
    trainer_env = dict(
        RUN_NAME=args.run_name,
        STEPS=str(args.steps),
        SAVE_STEPS=str(args.save_steps),
        BASE=base,
        PATCH_B64=patch,
        DATA_NAME=args.data_name,
        START_FROM=args.start_from,
        RESUME=str(int(args.resume)),
        SCORE_AFTER="0",
        SCORE_REPLAY="1",
        SCORE_SCREEN_STEP="1",
        PROBE="0",
        SCAN="0",
        BASE_EVAL="0",
        JOB_BUDGET_S=str(timeout_min * 60),
    )
    if args.speed:
        trainer_env.update(SPEED="1", OVERLAY_B64=overlay_b64, OVERLAY_SHA256=overlay_sha)
    if args.dither or args.push_changed_only:
        trainer_env.update(DITHER_OVERLAY_B64=dither_overlay_b64, DITHER_OVERLAY_SHA256=dither_overlay_sha)
    if args.dither:
        trainer_env["DITHER"] = "1"
    if args.push_changed_only:
        trainer_env["PUSH_CHANGED_ONLY"] = "1"
    envs = {"server": server_env, "trainer": trainer_env}

    print(
        f"flavor {args.flavor} x 2 jobs at ${price * 60:.2f}/h each ({price_note}); "
        f"--timeout-min {args.timeout_min} (timeouts {uncapped_timeouts} min => worst case ${uncapped_worst:.2f}); "
        f"--max-usd ${args.max_usd:.2f} => effective timeouts {timeouts} min => worst case ${worst:.2f}"
    )
    print(f"images: {IMAGES}")
    print(f"code: base {base[:12]} + head {head[:12]} + screen_replay patch ({len(patch)} bytes base64); no secrets in jobs")
    print(f"private bucket {bucket} -> /bucket; run runs/{args.run_name}; start_from={args.start_from or 'base'}; resume={args.resume}; target_steps={args.steps}; save_steps={args.save_steps}; network_group={group}")
    print(
        f"eval: held-out replay episodes (data/{args.data_name}/test.parquet) at start and step {args.steps}; "
        f"at end with final checkpoint pushed also score screen_steps_v9 dev (482 single screens, screen_step) unless time is short"
    )
    if args.speed:
        print(
            f"speed switches ON: overlay {args.overlay} (sha256 {overlay_sha}, {len(overlay_b64)} bytes); "
            "training gets reuse_vision_features=true, skip_inactive_row_compute=true, no_grad_scoring_batch_size=2, log_phase_times=true; "
            "max_view_images=1 kept; one fallback without speed switches if training dies before first completed step"
        )
    if args.dither or args.push_changed_only:
        keys_on = (["rollout_weight_dither=true"] if args.dither else []) + (["rollout_push_changed_only=true"] if args.push_changed_only else [])
        print(f"dither overlay ON: {args.dither_overlay} (sha256 {dither_overlay_sha}, {len(dither_overlay_b64)} bytes); config sets {', '.join(keys_on)}")
    for target, source in files.items():
        print(f"  data {os.path.getsize(source) / 1e6:.1f} MB -> {target}")
    if not args.go:
        if api is not None:
            try:
                preflight_bucket(api, bucket, args.run_name, args.start_from, resume=args.resume)
            except SystemExit as err:
                print(f"WARN (--go would refuse): {err}")
            except Exception as err:
                print(f"WARN (bucket preflight skipped in dry-run: {type(err).__name__}: {err})")
        print("DRY RUN: nothing created, uploaded or submitted. Add --go to submit.")
        sys.exit(0)

    api.create_bucket(bucket, private=True, exist_ok=True)
    info = api.bucket_info(bucket)
    if not info.private:
        sys.exit(f"bucket {bucket} is not private; nothing uploaded")
    preflight_bucket(api, bucket, args.run_name, args.start_from, resume=args.resume)
    present = {f.path: f.size for f in api.list_bucket_tree(bucket, prefix="data", recursive=True) if getattr(f, "size", None) is not None}
    missing = [(source, target) for target, source in files.items() if present.get(target) != os.path.getsize(source)]
    if missing:
        print(f"uploading {len(missing)} file(s)", flush=True)
        api.batch_bucket_files(bucket, add=missing)
    print("data in place", flush=True)

    jobs, logs = {}, {}
    stamp = time.strftime("%m%d-%H%M")

    def submit(role, **extra):
        job = api.run_job(
            image=IMAGES[role],
            command=commands[role],
            env=envs[role],
            secrets={},
            flavor=args.flavor,
            timeout=f"{timeouts[role]}m",
            attempts=1,
            network_group=group,
            network_aliases=["vllm" if role == "server" else "trainer"],
            name=f"halo-{args.run_name}-{role}",
            **extra,
        )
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

    CRASH = {
        "trainer": re.compile(r"PILOT_FAILED|OutOfMemoryError|CUDA out of memory"),
        "server": re.compile(r"SERVER_FAILED|OutOfMemoryError|CUDA out of memory"),
    }
    running, ended, stages, reason = {}, {}, {}, None
    TAIL, tails = 4000, {}

    def new_lines(role, window):
        before = tails.get(role, [])
        fresh = window
        for end in range(len(window), len(before) - 1, -1):
            if before and window[end - len(before) : end] == before:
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
                        if role == "trainer" or re.search(r"SERVER_|ERROR|Error|Traceback|throughput|startup complete", line):
                            print(f"  {role[0]}| {line[:600]}", flush=True)
                        if CRASH[role].search(line) and crashed is None:
                            crashed = time.time()
                    logs[role].flush()
                    if role == "trainer" and new:
                        last_new = time.time()
            except Exception as error:
                print(f"poll failed: {type(error).__name__}: {error}", flush=True)
                last_new = time.time()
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
    except BaseException as error:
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
        json.dump(
            dict(run=args.run_name, jobs=jobs, final=final, reason=reason, est_usd=round(spent, 2), flavor=args.flavor, base=base, head=head),
            open(f"{HERE}/job_{args.run_name}_{stamp}.json", "w"),
        )


if __name__ == "__main__":
    main()
