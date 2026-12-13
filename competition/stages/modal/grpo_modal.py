"""The real port: the two-job replay GRPO pilot from Hugging Face Jobs to Modal.

Two Modal functions in one region with i6pn=True - the vLLM rollout server (Halo vLLM image) and
the Halo trainer (Halo trainer image), each on one RTX PRO 6000 - mount the Volume `halo-runs-modal`
at /bucket (seeded by modal_run/seed_volume.py), exchange their i6pn IPv6 addresses through a
modal.Dict (keys namespaced by run name, cleared at the end), and run the SAME job scripts the HF
jobs ran: gpu_pilot/server_job.sh (its TRAINER_URL env switch takes the trainer's
http://[i6pn-addr]:9000/alive, and its [modal] VLLM_HOST switch makes vLLM listen on "::" - without
it vLLM binds 0.0.0.0 and the trainer's http://[i6pn-addr]:8000 is refused) and
gpu_pilot/trainer_job_replay.sh (three default-off [modal] switches: OWN_IP_OVERRIDE replaces the
getent lookup for the NCCL group host, HB_BIND="::" serves the heartbeat on IPv6, CONFIG_B64 carries
the validated --config file into the container; unset on HF, so HF behaviour is identical).

Everything paid is opt-in: default is a dry-run that prints the plan and the worst-case cost from
Modal's per-second rates (price x region multiplier, hard per-call function timeouts equal to the
capped wall time so a lost laptop cannot bill past them, a spend cap that cancels both functions at
--max-usd counted from container request, and stall/crash/no-start detection ported from the HF
launcher); --go submits. Preflights are imported from gpu_pilot/launch_pilot_replay.py, not copied:
validate_trainer_config (config max_steps vs --steps, max_turns >= 10, image_max_soft_tokens vs the
server's 1120), preflight_bucket (runs/<run-name> conflict, START_FROM checkpoint present - via a
small adapter that lists the Modal Volume), validate_server_script, and the patch/overlay checks.
--smoke: steps = start+2, save_steps=1 (so a checkpoint is really written), both long evals off via
the existing SCORE_REPLAY / SCORE_SCREEN_STEP switches, SCORE_RESERVE_S=60 (the script's unconditional
1560 s reserve would otherwise leave no time to train), trainer timeout capped at 45 minutes.

Run (see modal_run/README.md for the staged sequence):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/Downloads/MARCH-Orz/.venv-modal/bin/modal run modal_run/grpo_modal.py --smoke
  ... check the printed plan, then add --go.

Cannot be tested here (assumptions, also listed in README.md): Modal region strings and their
price multipliers (defaults: us-east, worst-case 1.75x), the exact RTX PRO 6000 rate on Modal's
pricing page, Volume.iterdir / batch_upload / commit, FunctionCall.get(timeout=)'s exception
type, cancel(), Function.options(gpu=, timeout=, ephemeral_disk=) in client 1.7.0, torch+vLLM
weight-sync binding an IPv6 group host (only the --smoke run proves it; --bind-all sets
HALO_WEIGHT_SYNC_BIND_ALL=1 as the documented fallback), and whether
google/gemma-4-26B-A4B-it downloads without a token (the old HF jobs may have had the submitting
token injected; Modal containers get no secrets, per the rules).
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import os
import re
import socket
import subprocess
import sys
import threading
import time
from collections import namedtuple

import modal

REGION_DEFAULT = "us-east"
# ONE price table for the Modal port. Source: Modal's GPU pricing page as quoted in the project
# brief (RTX-PRO-6000 about $3.39/h; L4 $0.74/h used by nccl_test.py). The $2.75/h in
# launch_pilot_replay.OFFLINE_PRICE_PER_MIN is HF Jobs' own flavor rate, not Modal's, and is never
# used here. Verify against modal.com/pricing before --go (hand-check 1 in README.md).
PRICE_PER_H_DEFAULT = 3.39  # RTX PRO 6000 on Modal
REGION_MULT_DEFAULT = 1.75  # worst of the two documented region multipliers (1.15x / 1.75x)
IMAGE_SOFT_TOKENS = 1120  # must equal server_job.sh's IMAGE_TOKENS default and the config's image_max_soft_tokens

# --lora-targets: the regex written into the trainer config's lora_target_modules. "attn" is exactly the
# regex in gemma4-26b-a4b-screen-replay-lora-ep1.yaml; the others add alternatives to it (PEFT fullmatches
# the combined pattern per module name, so each alternative can keep its own .*... anchor).
LORA_TARGET_PATTERNS = {
    "attn": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    "attn_mlp": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"|.*language_model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)",
    # TODO(expert naming): the expert entries below assume the HF Gemma MoE module names
    # ...mlp.experts.<i>.gate_up_proj / down_proj. The Halo docs are not visible here; the dither overlay
    # only hints that Halo has native expert LoRA (halo.models.moe.expert_lora_spec, has_expert_lora).
    # Verify the exact expert_lora naming against Halo before trusting attn_mlp_experts.
    "attn_mlp_experts": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                        r"|.*language_model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)"
                        r"|.*language_model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_up_proj|down_proj)",
}

HERE = os.path.dirname(os.path.realpath(__file__))
REPO = os.path.dirname(HERE)
LAUNCHER_PATH = os.path.join(REPO, "gpu_pilot", "launch_pilot_replay.py")

# Imported for its preflights (validate_trainer_config, preflight_bucket, validate_server_script,
# verify_overlay_stack, _encode_overlay). This runs on the Mac only: Modal mounts just this file's
# directory into the container, so gpu_pilot/ is absent there and the import quietly yields None;
# the entrypoint refuses to run without it. Also needs huggingface_hub in the modal venv.
lpr = None
try:
    _spec = importlib.util.spec_from_file_location("launch_pilot_replay_pinned", LAUNCHER_PATH)
    if _spec and _spec.loader:
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        lpr = _mod
except Exception:  # noqa: BLE001 - container-side (no gpu_pilot/ there) or missing huggingface_hub
    lpr = None


def _argv_region(default: str) -> str:
    for i, a in enumerate(sys.argv):
        if a == "--region" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--region="):
            return a.split("=", 1)[1]
    return default


REGION = _argv_region(REGION_DEFAULT)
WH_MODE = "--wh" in sys.argv  # live WebHarbor rows: a trainer image with chromium + the site bundle (same layers as modal_run/wh_cpu_smoke.py)

SERVER_IMAGE = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0").run_commands(
    # Modal's runtime needs a bare `python` with its own dependencies (grpclib, ...), which the vLLM image's python3
    # lacks. Give Modal a separate venv so vLLM's packages stay untouched; job scripts use python3 only.
    "python3 -m venv /opt/modalpy",
    "/opt/modalpy/bin/pip install --no-cache-dir modal==1.7.0 'huggingface_hub>=1.8.0'",
    # a wrapper, not a symlink: a symlink loses the venv (python looks for pyvenv.cfg next to the path it was called by)
    "printf '#!/bin/sh\\nexec /opt/modalpy/bin/python \"$@\"\\n' > /usr/local/bin/python && chmod +x /usr/local/bin/python",
    # fail the BUILD (not a crash-looping container) if the runtime cannot import
    "/usr/local/bin/python -c 'import modal, grpclib, typing_extensions; print(\"modal runtime ok\", modal.__version__)'",
).entrypoint([])
TRAINER_IMAGE = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
WH_DIR = os.path.expanduser("~/Downloads/halo-work/collab/wh-env")
WH_ENV = dict(  # what the trainer needs to run live WebHarbor episodes (all proven by modal_run/wh_cpu_smoke.py on this image)
    WH_BASE="/opt/wh_base", WH_VENV="/opt/whvenv", WH_WORK="/tmp/whwork", WH_DRIVER_PYTHON="/opt/whdriver/bin/python",
    WH_PLAYWRIGHT_BROWSERS_PATH="/opt/ms-playwright", WH_CHROMIUM_ARGS="--no-sandbox --disable-dev-shm-usage",
    WH_CHILD_UID="3984", WH_CHILD_GID="3984", WH_HARDEN="1", WH_MAX_SLOTS="8", WH_BASELINE="dummy",
)
if WH_MODE:
    TRAINER_IMAGE = (
        TRAINER_IMAGE
        .add_local_file(f"{WH_DIR}/modal_bundle/wh_requirements.txt", "/tmp/wh_requirements.txt", copy=True)
        .run_commands(
            "chmod 1777 /tmp",  # the base image's /tmp lacks the sticky world-writable mode: apt cannot make temp files
            "python3 -m venv /opt/whvenv && /opt/whvenv/bin/pip install --no-cache-dir -r /tmp/wh_requirements.txt",
            "python3 -m venv /opt/whdriver && /opt/whdriver/bin/pip install --no-cache-dir playwright pillow",
            "PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright /opt/whdriver/bin/playwright install --with-deps chromium",
            "chmod -R a+rX /opt/ms-playwright /opt/whvenv /opt/whdriver",
            "groupadd -g 3984 whchild && useradd -u 3984 -g 3984 -M -s /usr/sbin/nologin whchild",
        )
        .add_local_dir(f"{WH_DIR}/modal_bundle/wh_base", "/opt/wh_base", copy=True)
        .add_local_dir(f"{WH_DIR}/live", "/opt/whcode/live", copy=True)
        .add_local_dir(f"{WH_DIR}/cua_env", "/opt/whcode/cua_env", copy=True)
        .add_local_file(f"{WH_DIR}/wh_live.py", "/opt/whcode/wh_live.py", copy=True)
        .add_local_file(f"{WH_DIR}/screen_mixed.py", "/opt/whcode/screen_mixed.py", copy=True)
        # the job script resets PYTHONPATH to the Halo clone, so /opt/whcode is put on the path with a .pth file instead
        .run_commands("python3 -c \"import sysconfig; open(sysconfig.get_paths()['purelib'] + '/whcode.pth', 'w').write('/opt/whcode\\n')\"")
    )
VOLUME_NAME = "halo-runs-modal"

app = modal.App("halo-grpo-modal")
# created by seed_volume.py; a missing volume must fail loudly here instead of being auto-created
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False, version=2)
addrs = modal.Dict.from_name("halo-grpo-addrs", create_if_missing=True)

EXCHANGE_TIMEOUT_S = 900  # container-start skew; usually seconds, but the first run can build one
#                        # image much slower than the other (stage 1 already caches both images)
LOG_TAIL_LINES = 200
COMMIT_EVERY_S = 300
HEARTBEAT_S = 60
CRASH_MARKERS = re.compile(r"PILOT_FAILED|SERVER_FAILED|OutOfMemoryError|CUDA out of memory")
# The decorator timeout is only a backstop: _spawn refuses to run without the per-call
# .options(timeout=<capped wall time>), so this value should never apply (and must stay survivable
# if it ever does: 2 x 3 h x $5.93/h = $35.60, not 2 x 24 h).
FALLBACK_TIMEOUT_S = 3 * 3600
# C2: the trainer puts the ~52 GB model + 18.5 GiB replay_images.tar (tar + unpacked) + the Halo
# clone on the container's ephemeral disk, as on HF; 150 GiB leaves headroom. [unverified kwarg]
# no ephemeral_disk request: Modal gives 512 GiB by default (its minimum for a request), enough for model + replay images


def _own_addr() -> str:
    return socket.getaddrinfo("i6pn.modal.local", None, socket.AF_INET6)[0][4][0]


def _iface_for(addr: str) -> str:
    want = socket.inet_pton(socket.AF_INET6, addr).hex()
    for line in open("/proc/net/if_inet6"):
        parts = line.split()
        if parts and parts[0].lower() == want:
            return parts[-1]
    return ""


def _wait_peer(key: str) -> str:
    deadline = time.time() + EXCHANGE_TIMEOUT_S
    while time.time() < deadline:
        v = addrs.get(key)
        if v:
            return v
        time.sleep(2)
    # RuntimeError, not TimeoutError: the watcher's _poll treats timeout-named exceptions as
    # "still running", and this failure must surface as terminal with its message
    raise RuntimeError(f"peer address never appeared in the Dict (key {key})")

PROBE_PORT = 17400


def _start_probe_listener() -> None:
    """Server side: accept-and-close on PROBE_PORT so the trainer can test the i6pn path early."""
    srv = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        srv.bind(("::", PROBE_PORT))
    except OSError as err:  # an earlier listener in this container still serves the port; that is fine
        print(f"[server] probe port {PROBE_PORT} already bound ({err}); reusing it", flush=True)
        return
    srv.listen(8)

    def loop() -> None:
        while True:
            try:
                conn, _ = srv.accept()
                conn.close()
            except Exception:  # noqa: BLE001
                return

    threading.Thread(target=loop, daemon=True).start()


def _probe_peer(addr: str, tries: int = 4, per_try_s: float = 15.0) -> str:
    """Trainer side: dial the server's probe port; '' on success, else the last error."""
    last = ""
    for i in range(tries):
        try:
            with socket.create_connection((addr, PROBE_PORT), timeout=per_try_s):
                return ""
        except Exception as err:  # noqa: BLE001
            last = f"{type(err).__name__}: {err}"
            print(f"[trainer] probe {i + 1}/{tries} to [{addr}]:{PROBE_PORT} failed: {last}", flush=True)
            time.sleep(2)
    return last


def _container_main(spec: dict, role: str) -> dict:
    """Runs inside the container: publish address, wait for the peer, exec the job script, save logs."""
    own = _own_addr()
    iface = _iface_for(own)
    print(f"[{role}] i6pn={own} iface={iface or 'UNKNOWN'} host={socket.gethostname()}", flush=True)
    if not iface:
        addrs[f"{spec['run']}:{role}_status"] = "failed rc=98"
        return {"role": role, "rc": 98, "error": "no interface carries the i6pn address (NCCL_SOCKET_IFNAME unknown)"}
    print(f"[{role}] placement: cloud={os.environ.get('MODAL_CLOUD_PROVIDER', '?')} region={os.environ.get('MODAL_REGION', '?')}", flush=True)
    # publish the cloud string at once so the watcher can compare the two placements within seconds
    # (a mismatched or UNSPECIFIED pair never passes the i6pn probe, so do not pay for the probe first)
    addrs[f"{spec['run']}:{role}_cloud"] = os.environ.get("MODAL_CLOUD_PROVIDER", "")
    if role == "server":
        _start_probe_listener()  # before publishing the address, so the trainer's dial always finds it
    addrs[f"{spec['run']}:{role}_addr"] = own
    peer_addr = _wait_peer(f"{spec['run']}:{'trainer' if role == 'server' else 'server'}_addr")
    if role == "trainer":
        # i6pn only connects containers in the same region AND cloud ("us-east" spans several clouds): check the
        # path in about a minute instead of after the server's 5 minute boot (smoke test 9 Dec lost 8 minutes)
        err = _probe_peer(peer_addr)
        if err:
            addrs[f"{spec['run']}:{role}_status"] = "failed rc=97"
            print(f"[{role}] NO i6pn PATH to the server at {peer_addr}: {err}", flush=True)
            return {"role": role, "rc": 97, "error": f"no i6pn path to the server ({err}); the two containers landed in "
                    "different clouds/regions - rerun with --cloud pinned"}
        print(f"[{role}] i6pn path to the server OK", flush=True)
        addrs[f"{spec['run']}:probe"] = "ok"

    env = dict(os.environ)
    env.update(spec["env"])
    env.update(
        NCCL_SOCKET_FAMILY="AF_INET6",
        NCCL_SOCKET_IFNAME=iface,
        GLOO_SOCKET_IFNAME=iface,
        NCCL_IB_DISABLE="1",  # i6pn between containers is plain TCP; do not let NCCL probe for RDMA
        NCCL_NET_PLUGIN="none",  # the images load the Libfabric (EFA) plugin, which hangs on Modal's plain network: use built-in sockets
    )
    if role == "server":
        env["TRAINER_URL"] = f"http://[{peer_addr}]:9000/alive"  # server_job.sh already takes this env switch
        env["VLLM_HOST"] = "::"  # [modal] switch in server_job.sh: vLLM must listen on IPv6 for i6pn
    else:
        env["SERVER"] = f"http://[{peer_addr}]:8000"  # trainer_job_replay.sh already takes this env switch
        env["OWN_IP_OVERRIDE"] = own  # [modal] switch in trainer_job_replay.sh: replaces the getent lookup
        env["VLLM_GROUP_HOST"] = own  # the weight-sync group address the server dials: this container's i6pn address
        env["HB_BIND"] = "::"        # [modal] switch in trainer_job_replay.sh: heartbeat server on IPv6
        if spec.get("bind_all"):
            env["HALO_WEIGHT_SYNC_BIND_ALL"] = "1"

    run_key = f"{spec['run']}:{role}"
    addrs[f"{run_key}_status"] = "running"
    addrs[f"{run_key}_hb"] = time.time()

    stop = threading.Event()

    def committer() -> None:  # Volume writes are only durable after commit(); logs must survive a cancel
        while not stop.wait(COMMIT_EVERY_S):
            try:
                vol.commit()
                print(f"[{role}] volume committed (periodic)", flush=True)
            except Exception as err:  # noqa: BLE001
                print(f"[{role}] periodic volume commit failed: {type(err).__name__}: {err}", flush=True)

    def heartbeat() -> None:  # the watcher's stall detection reads this (M7)
        while not stop.wait(HEARTBEAT_S):
            try:
                addrs[f"{run_key}_hb"] = time.time()
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=committer, daemon=True).start()
    threading.Thread(target=heartbeat, daemon=True).start()

    # C3: stream every line to the Volume as it arrives, so a cancel (spend cap, wall cap, crash)
    # still leaves a usable log; the periodic committer makes it durable within 5 minutes.
    log_f = None
    log_path = f"/bucket/runs/{spec['run']}/logs/{role}.log"
    try:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        log_f = open(log_path, "w", encoding="utf-8", buffering=1)
    except Exception as err:  # noqa: BLE001
        print(f"[{role}] cannot open {log_path} for streaming: {type(err).__name__}: {err}", flush=True)

    proc = subprocess.Popen(
        ["bash", "-c", spec["script"]],
        env=env,
        cwd="/",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",  # a stray byte in the trainer's output (cut multi-byte char) must not kill the reader thread
        bufsize=1,
        start_new_session=True,  # own process group, so leftovers can be killed when the script ends
    )
    lines: list[str] = []
    crash_marked = False

    def pump() -> None:
        nonlocal crash_marked, lines
        for line in proc.stdout:
            print(f"[{role}] {line.rstrip()}", flush=True)  # visible with `modal app logs halo-grpo-modal`
            lines.append(line)
            if log_f:
                log_f.write(line)
            if len(lines) > 40000:
                lines = lines[-20000:]
            if not crash_marked and CRASH_MARKERS.search(line):  # M7: port of the HF launcher's CRASH regexes
                addrs[f"{run_key}_crash"] = line[:200]
                crash_marked = True

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    # Wait for the script itself, not for the output pipe: a background child it left behind (the trainer's model
    # download) keeps the pipe open and used to hold the container up for minutes after the script had failed.
    try:
        rc = proc.wait()
    except BaseException:  # the input was cancelled/interrupted: the script and vLLM must not outlive it
        try:
            os.killpg(proc.pid, 9)
        except Exception:  # noqa: BLE001
            pass
        raise
    reader.join(timeout=15)  # drain the last lines
    if reader.is_alive():
        print(f"[{role}] script ended (rc={rc}) but a leftover child still holds the output; killing its process group", flush=True)
        try:
            os.killpg(proc.pid, 9)
        except Exception:  # noqa: BLE001
            pass
        reader.join(timeout=5)
    stop.set()
    if log_f:
        try:
            log_f.close()
        except Exception:  # noqa: BLE001
            pass

    try:
        vol.commit()
        print(f"[{role}] full log streamed to /runs/{spec['run']}/logs/{role}.log and committed", flush=True)
    except Exception as err:  # noqa: BLE001
        print(f"[{role}] final volume commit failed: {type(err).__name__}: {err}", flush=True)

    status = "done" if rc == 0 else f"failed rc={rc}"
    addrs[f"{spec['run']}:{role}_status"] = status
    return {"role": role, "rc": rc, "addr": own, "iface": iface, "status": status, "log_tail": lines[-LOG_TAIL_LINES:]}


@app.function(image=SERVER_IMAGE, gpu="RTX-PRO-6000", i6pn=True, region=REGION,
              volumes={"/bucket": vol}, timeout=FALLBACK_TIMEOUT_S)
def server_container(spec: dict) -> dict:
    return _container_main(spec, "server")


@app.function(image=TRAINER_IMAGE, gpu="RTX-PRO-6000", i6pn=True, region=REGION,
              volumes={"/bucket": vol}, timeout=FALLBACK_TIMEOUT_S)
def trainer_container(spec: dict) -> dict:
    return _container_main(spec, "trainer")


_TreeEntry = namedtuple("_TreeEntry", "path size")


class VolumeTreeApi:
    """Adapter so lpr.preflight_bucket() can run unchanged against a Modal Volume listing."""

    def __init__(self, listing: dict[str, int | None]):
        self._listing = listing

    def list_bucket_tree(self, bucket: str, prefix: str = "", recursive: bool = True):
        prefix = prefix.strip("/")
        if not prefix:  # an empty prefix means the whole tree, not "paths starting with '/'" (C6)
            return [_TreeEntry(path, size) for path, size in self._listing.items()]
        return [
            _TreeEntry(path, size)
            for path, size in self._listing.items()
            if path == prefix or path.startswith(prefix + "/")
        ]


def _list_volume() -> dict[str, int | None]:
    attempts = (
        ("iterdir('/', recursive=True)", lambda: vol.iterdir("/", recursive=True)),
        ("iterdir('/')", lambda: vol.iterdir("/")),
    )
    last_err = None
    for label, call in attempts:
        try:
            iterator = call()
        except (TypeError, AttributeError) as err:
            last_err = f"{label}: {type(err).__name__}: {err}"
            continue
        try:
            entries: dict[str, int | None] = {}
            for e in iterator:
                path = str(getattr(e, "path", e)).lstrip("/")
                if getattr(e, "is_dir", lambda: False)() or not path:
                    continue
                entries[path] = getattr(e, "size", None)
            return entries
        except Exception as err:  # noqa: BLE001
            last_err = f"{label}: {type(err).__name__}: {err}"
    raise RuntimeError(f"cannot list the Volume ({last_err}); run `modal volume ls {VOLUME_NAME} /` by hand")


def _spawn(fn, spec: dict, timeout_s: int, gpu: str, role: str, cloud: str = ""):
    """Spawn with the per-call capped timeout; NEVER fall back to the decorator timeout (M1).

    A swallowed .options() failure would run both containers with the 3 h decorator fallback -
    uncapped relative to the printed worst case - so any error here is fatal before spend."""
    try:
        opts = fn.with_options(gpu=gpu, timeout=timeout_s, **({"cloud": cloud} if cloud else {}))
    except Exception as err:  # noqa: BLE001
        sys.exit(f"cannot set per-call gpu/timeout on {role} (gpu={gpu}, timeout={timeout_s}s): "
                 f"{type(err).__name__}: {err}; refusing to submit without the capped timeout")
    try:
        return opts.spawn(spec)
    except Exception as err:  # noqa: BLE001
        sys.exit(f"spawn of {role} failed: {type(err).__name__}: {err}")


def _cancel_all(calls: dict, why: str) -> None:
    print(f"!! CANCEL ({why})", flush=True)
    for role, call in calls.items():
        try:
            call.cancel(terminate_containers=True)
            print(f"cancelled {role}", flush=True)
        except Exception as err:  # noqa: BLE001
            print(f"cancel {role} failed ({type(err).__name__}: {err}); stopping the whole app", flush=True)
            try:
                subprocess.run([os.path.join(os.path.dirname(sys.executable), "modal"), "app", "stop", "halo-grpo-modal"],
                               check=False, timeout=120)
            except Exception as err2:  # noqa: BLE001
                print(f"`modal app stop` also failed: {type(err2).__name__}: {err2}; "
                      "stop it by hand: modal app stop halo-grpo-modal", flush=True)
            return


_poll_timeout_note_shown = False


def _poll(calls: dict, role: str, poll_s: int):
    """Wait up to poll_s on the call; returns ('running', None) or ('ended', value-or-error-string).

    M3: only builtin TimeoutError and exception classes whose name contains 'timeout' count as
    'still running'; any other exception that re-raises at once (a finished call surfaces its real
    error immediately) is terminal, while a slow one is treated as a timeout variant and only
    bounded by the wall cap. The class name is printed once so a mismatch is visible."""
    global _poll_timeout_note_shown
    t0 = time.time()
    try:
        return "ended", calls[role].get(timeout=poll_s)
    except TypeError:  # client without get_result(timeout=...): fall back to status keys + wall cap
        time.sleep(poll_s)
        return "running", None
    except TimeoutError:
        return "running", None
    except Exception as err:  # noqa: BLE001
        name = type(err).__name__
        if "timeout" in name.lower():
            return "running", None
        if time.time() - t0 < 2.0:  # a finished call re-raises instantly; a timeout waits the full poll
            return "ended", f"{name}: {err}"
        if not _poll_timeout_note_shown:
            print(f"note: get_result raised {name} after {time.time() - t0:.0f}s; treating it as a "
                  f"timeout variant - report this class name if the watcher misbehaves", flush=True)
            _poll_timeout_note_shown = True
        return "running", None


def _fetch(call, timeout_s: int):
    try:
        return call.get(timeout=timeout_s)
    except TypeError:
        return call.get()  # blocking, but the call has ended (or was cancelled) by now


def _await_placement(run_name: str, max_wait_s: float = 360.0, poll_s: float = 5.0) -> str:
    """After a spawn: 'bad' as soon as both containers' published cloud strings are known and they
    differ or either is UNSPECIFIED (every such pair so far failed the i6pn probe anyway, so cancel
    without waiting for it), 'ok' once the trainer's i6pn probe to the server succeeded (matching
    clouds keep the probe as the final check), 'bad' if the trainer reported rc=97 (the probe itself
    found no path), 'other' if the trainer failed for another reason, 'timeout' if there was no
    verdict in max_wait_s (the normal watcher then takes over)."""
    t0 = time.time()
    clouds_checked = False
    while time.time() - t0 < max_wait_s:
        if not clouds_checked:
            server_cloud = addrs.get(f"{run_name}:server_cloud") or ""
            trainer_cloud = addrs.get(f"{run_name}:trainer_cloud") or ""
            if server_cloud and trainer_cloud:
                clouds_checked = True
                if server_cloud != trainer_cloud or "UNSPECIFIED" in server_cloud or "UNSPECIFIED" in trainer_cloud:
                    print(f"EARLY_CLOUD_MISMATCH server={server_cloud} trainer={trainer_cloud}", flush=True)
                    return "bad"
        if addrs.get(f"{run_name}:probe") == "ok":
            return "ok"
        st = addrs.get(f"{run_name}:trainer_status") or ""
        if st == "failed rc=97":
            return "bad"
        if st.startswith("failed"):
            return "other"
        time.sleep(poll_s)
    return "timeout"


@app.local_entrypoint()
def main(
    go: bool = False,
    run_name: str = "modal1",
    steps: int = 700,
    save_steps: int = 5,
    max_usd: float = 27.0,
    timeout_min: int = 130,
    resume: bool = False,
    poll_s: int = 15,
    stall_min: float = 12.0,
    schedule_min: float = 12.0,
    data_name: str = "screen_replay_v2",
    start_from: str = "whole2:685",
    answer_decider_key_file: str = "",  # file holding a capped OpenRouter key; goes into the job as OPENROUTER_API_KEY (answer decider, never printed)
    warm_start_from: str = "",  # <run>:<step>: seed the adapter from that checkpoint (adapter_warm_start_path) and train from step 0; NOT a resume, mutually exclusive with --start-from
    lora_targets: str = "",  # attn|attn_mlp|attn_mlp_experts: overwrite lora_target_modules in the trainer config
    config: str = "",
    speed: bool = False,
    overlay: str = "",
    dither: bool = False,
    push_changed_only: bool = False,
    dither_overlay: str = "",
    step_min: float = 5.0,
    smoke: bool = False,
    region: str = "",
    placement_tries: int = 4,  # respawn both containers when the i6pn probe says they cannot reach each other
    placement_usd: float = 2.0,  # extra spend allowed for failed placements (not counted in the worst case below)
    cloud: str = "",  # pin both containers to one cloud (aws|gcp|oci): i6pn is region-scoped and "us-east" spans clouds
    region_mult: float = REGION_MULT_DEFAULT,
    price_per_h: float = PRICE_PER_H_DEFAULT,
    gpu: str = "RTX-PRO-6000",
    bind_all: bool = False,
    wh: bool = False,  # live WebHarbor rows (kind=webharbor) beside the replay episodes: screen_mixed env + the WebHarbor trainer image
) -> None:
    if wh != WH_MODE:
        sys.exit("--wh was not seen when the images were defined; pass --wh on the command line (not through a wrapper) and rerun")
    if lpr is None:
        sys.exit(f"could not import preflights from {LAUNCHER_PATH}; run on the Mac from the repo "
                 "and install huggingface_hub into the modal venv (see modal_run/README.md)")
    if region and region != REGION:  # M6: REGION is pinned at import from the same argv, so a
        sys.exit(f"--region {region} was NOT applied (functions were pinned to {REGION} at import); "
                 "this should not happen - rerun with --region before other flags or edit REGION_DEFAULT")
    overlay = overlay or os.path.join(REPO, "gpu_pilot", "speed", "speed_overlay.patch")
    dither_overlay = dither_overlay or os.path.join(REPO, "gemini", "scratch", "dither_test", "dither_overlay.patch")

    if not re.fullmatch(r"[a-z0-9-]{1,24}", run_name):
        sys.exit("--run-name: 1-24 lowercase letters, digits or dashes")
    if max_usd <= 0 or timeout_min <= 0 or step_min <= 0:
        sys.exit("--max-usd, --timeout-min and --step-min must be positive")
    src_step = 0
    if start_from:
        if not re.fullmatch(r"[a-z0-9-]{1,24}:\d+", start_from):
            sys.exit("--start-from must look like <run>:<step> (or '' to start from base)")
        src_step = int(start_from.split(":")[1])
    if warm_start_from and start_from:
        sys.exit("--warm-start-from and --start-from are mutually exclusive: --start-from resumes the "
                 "checkpoint, --warm-start-from only seeds the adapter and trains from step 0")
    if warm_start_from:
        if not re.fullmatch(r"[a-z0-9-]{1,24}:\d+", warm_start_from):
            sys.exit("--warm-start-from must look like <run>:<step>")
        if resume:
            sys.exit("--warm-start-from seeds the adapter of a fresh run and cannot be combined with --resume")
    lora_target_re = ""
    if lora_targets:
        if lora_targets not in LORA_TARGET_PATTERNS:
            sys.exit(f"--lora-targets must be one of: {', '.join(LORA_TARGET_PATTERNS)}")
        if lora_targets == "attn_mlp_experts":
            sys.exit("--lora-targets attn_mlp_experts is not wired yet: Halo takes expert targets as list entries "
                     "(gate_up_proj/down_proj or experts), not inside a regex, and Gemma 4 experts live at layers.N.experts")
        lora_target_re = LORA_TARGET_PATTERNS[lora_targets]
    if smoke:
        steps = src_step + 2 if start_from else 2
        save_steps = 1  # so the smoke really writes and commits a checkpoint
        timeout_min = 45  # B1: 40 min cannot fit cold start (model download + tar + transport check) + 2 steps
        print(f"--smoke: steps={steps} (start+2), save_steps=1, SCORE_RESERVE_S=60, long evals off "
              f"(SCORE_REPLAY=0 SCORE_SCREEN_STEP=0), trainer timeout capped at {timeout_min} minutes")
    if steps <= src_step:
        sys.exit(f"--steps ({steps}) must exceed --start-from step ({src_step})")
    config_b64 = config_sha = ""
    if config:
        # C1: validate the file AND ship it - the container would otherwise train with the in-repo
        # yaml, not the file checked here (CONFIG_B64 is the default-off switch that carries it).
        lpr.validate_trainer_config(config, steps, start_from, require_equal=not smoke)
        raw = open(os.path.abspath(os.path.expanduser(config)), "rb").read()
        config_sha = hashlib.sha256(raw).hexdigest()
        config_b64 = base64.b64encode(raw).decode()
        cfg_text = raw.decode("utf-8", errors="replace")
        m = re.search(r"^\s*image_max_soft_tokens:\s*(\d+)\s*$", cfg_text, re.M)
        if m and int(m.group(1)) != IMAGE_SOFT_TOKENS:
            sys.exit(f"config image_max_soft_tokens ({m.group(1)}) != server IMAGE_TOKENS "
                     f"({IMAGE_SOFT_TOKENS}); the in-run check would refuse after the model download")
        if not m:
            print(f"WARN: --config has no image_max_soft_tokens line; the in-run check compares the "
                  f"trainer's processor against the server's {IMAGE_SOFT_TOKENS} anyway")

    if wh:
        sys.path.insert(0, os.path.join(REPO, "gemini", "scratch"))
        import make_mixed_patch  # the replay patch plus the screen_mixed registry lines
        base, head, patch = make_mixed_patch.build_combined_patch()
    else:
        base, head, patch = lpr.build_combined_patch()
    if len(patch) > 120_000:
        sys.exit(f"patch is {len(patch)} bytes of base64; limit is 120000")
    overlay_bytes = b""
    overlay_sha = overlay_b64 = ""
    if speed:
        overlay_bytes, overlay_sha, overlay_b64 = lpr._encode_overlay("--speed", overlay)
    dither_overlay_bytes = b""
    dither_overlay_sha = dither_overlay_b64 = ""
    if dither or push_changed_only:
        flag_label = "--dither" if dither else "--push-changed-only"
        dither_overlay_bytes, dither_overlay_sha, dither_overlay_b64 = lpr._encode_overlay(flag_label, dither_overlay)
        if speed:
            lpr.verify_overlay_stack(overlay_bytes, dither_overlay_bytes, flag_label)

    # Halo's weight sync is IPv4-only; Modal's i6pn is IPv6-only, so the Modal path always carries the IPv6 overlay
    ipv6_overlay_path = os.path.join(HERE, "halo_ipv6_overlay.patch")
    _, ipv6_overlay_sha, ipv6_overlay_b64 = lpr._encode_overlay("ipv6 overlay", ipv6_overlay_path)

    # The Halo patch adding the adapter_warm_start_path config key ships with the job whenever warm start - or the
    # lora-target rewrite that pairs with it - is requested (default off, like the other env-gated overlays).
    warmstart_overlay_sha = warmstart_overlay_b64 = ""
    if warm_start_from or lora_targets:
        warmstart_overlay_path = os.path.join(HERE, "warmstart_overlay.patch")
        _, warmstart_overlay_sha, warmstart_overlay_b64 = lpr._encode_overlay("warm-start overlay", warmstart_overlay_path)

    # volume preflight: data files, START_FROM checkpoint, run-name conflict (lpr.preflight_bucket)
    try:
        listing = _list_volume()
        listing_note = f"{len(listing)} files listed"
    except RuntimeError as err:
        listing = None
        listing_note = f"listing FAILED ({err})"
    if listing is None:
        if go:
            sys.exit(f"refusing --go: cannot preflight the Volume; {listing_note}")
        print(f"WARN: dry-run without volume preflight: {listing_note}")

    if listing is not None:
        for name in ("train.parquet", "test.parquet", "replay_images.tar"):
            size = listing.get(f"data/{data_name}/{name}")
            if not size:
                sys.exit(f"missing or empty on the Volume: data/{data_name}/{name}; run modal_run/seed_volume.py first")
        v9_present = bool(listing.get("data/screen_steps_v9/dev.parquet"))
        api = VolumeTreeApi(listing)
        try:
            lpr.preflight_bucket(api, VOLUME_NAME, run_name, start_from, resume=resume)
        except SystemExit as err:
            if go:
                raise
            print(f"WARN (--go would refuse): {err}")
        if warm_start_from:
            # located exactly as --start-from's checkpoint (runs/<run>/train/checkpoint-<step>), but the
            # adapter file is required: the Halo key adapter_warm_start_path loads adapter_model.safetensors
            ws_run, ws_step = warm_start_from.split(":", 1)
            ws_prefix = f"runs/{ws_run}/train/checkpoint-{ws_step}/"
            ws_ckpt = f"{ws_prefix}adapter_model.safetensors"
            err = None
            if not any(p.startswith(ws_prefix) for p in listing):
                err = f"--warm-start-from: no checkpoint runs/{ws_run}/train/checkpoint-{ws_step} on the Volume"
            elif not listing.get(ws_ckpt):
                err = f"--warm-start-from: {ws_ckpt} is missing (the warm start loads the adapter file)"
            if err:
                if go:
                    sys.exit(err)
                print(f"WARN (--go would refuse): {err}")
    else:
        v9_present = True  # unknown; the trainer skips the 482-screen scoring gracefully if absent
        if warm_start_from:
            print(f"WARN: cannot preflight the --warm-start-from checkpoint {warm_start_from} (no volume listing)")
    v9_label = "present" if v9_present and listing is not None else ("absent -> skipped" if listing is not None else "unknown (cannot list volume)")

    # cost model: Modal per-second rates, printed before anything is spent
    price_h = price_per_h * region_mult
    price_min = price_h / 60
    extra = lpr.SERVER_EXTRA_MIN  # server outlasts the trainer by 15 min, as on HF
    cap_trainer_min = int((max_usd / price_min - extra) / 2 + 1e-6)
    while cap_trainer_min > 0 and (2 * cap_trainer_min + extra) * price_min > max_usd + 1e-9:
        cap_trainer_min -= 1
    trainer_timeout = min(timeout_min, cap_trainer_min)
    if trainer_timeout <= 0:
        sys.exit(f"--max-usd ({max_usd}) is too small for ${price_h:.2f}/h x 2 containers")
    n_steps = steps - src_step
    if not smoke:
        min_trainer_min = (26 + 10) if resume else int(25 + step_min * n_steps + 26 + 0.999)
        if trainer_timeout < min_trainer_min:
            min_usd = (2 * min_trainer_min + extra) * price_min
            sys.exit(
                f"budget too small: effective trainer timeout {trainer_timeout}m < required {min_trainer_min}m; "
                f"set --timeout-min >= {min_trainer_min} and --max-usd >= {min_usd:.2f} (or --resume, or --smoke)"
            )
    server_timeout = trainer_timeout + extra
    worst = (server_timeout + trainer_timeout) * price_min
    wall_cap_min = server_timeout + 30

    score_replay = "0" if smoke else "1"
    score_screen_step = "0" if (smoke or not v9_present) else "1"
    trainer_env = dict(
        RUN_NAME=run_name,
        STEPS=str(steps),
        SAVE_STEPS=str(save_steps),
        BASE=base,
        PATCH_B64=patch,
        DATA_NAME=data_name,
        START_FROM=start_from,
        WARM_START_FROM=warm_start_from,  # trainer_job_replay.sh resolves it like START_FROM but only seeds the adapter
        LORA_TARGETS=lora_target_re,  # trainer_job_replay.sh overwrites lora_target_modules with this regex
        RESUME=str(int(resume)),
        SCORE_AFTER="0",
        SCORE_REPLAY=score_replay,
        SCORE_SCREEN_STEP=score_screen_step,
        PROBE="0",
        SCAN="0",
        BASE_EVAL="0",
        JOB_BUDGET_S=str(trainer_timeout * 60),
    )
    if wh:
        trainer_env.update(WH_ENV)
    if answer_decider_key_file:
        _k = open(os.path.expanduser(answer_decider_key_file), encoding="utf-8").read().strip()
        if not _k:
            sys.exit("--answer-decider-key-file is empty")
        trainer_env["OPENROUTER_API_KEY"] = _k
        print(f"answer decider key: from {answer_decider_key_file} ({len(_k)} chars; value not shown), passed to the trainer container only")
    if smoke:
        # B1: with both scorings off the script no longer raises its 1560 s reserve, and a small
        # explicit reserve keeps train_to's limit honest (the budget check below still needs 600 s)
        trainer_env["SCORE_RESERVE_S"] = "60"
    if config_b64:
        trainer_env.update(CONFIG_B64=config_b64, CONFIG_SHA256=config_sha)
    trainer_env.update(IPV6_OVERLAY_B64=ipv6_overlay_b64, IPV6_OVERLAY_SHA256=ipv6_overlay_sha)
    if warm_start_from or lora_targets:
        trainer_env.update(WARMSTART_OVERLAY_B64=warmstart_overlay_b64, WARMSTART_OVERLAY_SHA256=warmstart_overlay_sha)
    if speed:
        trainer_env.update(SPEED="1", OVERLAY_B64=overlay_b64, OVERLAY_SHA256=overlay_sha)
    if dither or push_changed_only:
        trainer_env.update(DITHER_OVERLAY_B64=dither_overlay_b64, DITHER_OVERLAY_SHA256=dither_overlay_sha)
    if dither:
        trainer_env["DITHER"] = "1"
    if push_changed_only:
        trainer_env["PUSH_CHANGED_ONLY"] = "1"

    server_sh_text = lpr.validate_server_script(os.path.join(REPO, "gpu_pilot", "server_job.sh"), {})
    trainer_sh_text = open(os.path.join(REPO, "gpu_pilot", "trainer_job_replay.sh"), encoding="utf-8").read()

    print(f"Modal: 2 x {gpu} at ${price_per_h:.2f}/h x {region_mult} region multiplier = ${price_h:.2f}/h each, "
          f"region={REGION}; timeouts server {server_timeout}m + trainer {trainer_timeout}m => worst case ${worst:.2f}; "
          f"spend cap (counted from container request, pulls included) cancels both at --max-usd ${max_usd:.2f}; "
          f"wall cap {wall_cap_min}m; per-call function timeouts = the capped wall times")
    print(f"price table: RTX PRO 6000 ${price_per_h:.2f}/h and region multiplier {region_mult} are Modal "
          "rates as quoted in the project brief (worst-case 1.75x of Modal's documented 1.15x/1.75x); "
          "verify both on modal.com/pricing before --go, or pass --price-per-h/--region-mult")
    print("images: server public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, "
          "trainer public.ecr.aws/whitecircle/halo:blackwell-1.3.0 (first run pulls ~45 GB each)")
    print(f"code: base {base[:12]} + head {head[:12]} + screen_replay patch ({len(patch)} bytes base64); "
          f"no secrets in either container (the model download must work without a token - see README)")
    if wh:
        print(f"WebHarbor live rows ON: screen_mixed env, trainer image with chromium + {WH_ENV['WH_BASE']} site bundle; "
              f"children run as uid {WH_ENV['WH_CHILD_UID']}, {WH_ENV['WH_MAX_SLOTS']} slots; the job key is never given to a child")
    print(f"volume {VOLUME_NAME} (v2) -> /bucket in both; run runs/{run_name}; start_from={start_from or 'base'}; "
          f"resume={resume}; target_steps={steps}; save_steps={save_steps}; volume: {listing_note}")
    if warm_start_from:
        print(f"warm start: adapter_warm_start_path=/bucket/runs/{warm_start_from.split(':')[0]}/train/checkpoint-"
              f"{warm_start_from.split(':')[1]} (from --warm-start-from {warm_start_from}); NOT a resume: "
              f"training starts at step 0 and runs --steps={steps} steps")
    if lora_targets:
        print(f"lora targets: {lora_targets} -> lora_target_modules '{lora_target_re}'")
    print(f"eval: SCORE_REPLAY={score_replay} SCORE_SCREEN_STEP={score_screen_step} "
          f"(dev.parquet {v9_label}); JOB_BUDGET_S={trainer_timeout * 60}")
    if speed:
        print(f"speed switches ON: overlay sha256 {overlay_sha}, {len(overlay_b64)} bytes base64")
    if dither or push_changed_only:
        print(f"dither overlay ON ({'dither' if dither else ''}{'+push-changed-only' if push_changed_only else ''}): "
              f"sha256 {dither_overlay_sha}, {len(dither_overlay_b64)} bytes base64")
    if bind_all:
        print("HALO_WEIGHT_SYNC_BIND_ALL=1 (trainer binds every interface for the NCCL group)")
    print(f"IPv6 weight-sync overlay ON (always on Modal): sha256 {ipv6_overlay_sha}")
    if warm_start_from or lora_targets:
        print(f"warm-start overlay ON: sha256 {warmstart_overlay_sha}")
    print("logs: run `modal app logs halo-grpo-modal --follow` in a second terminal; full logs are written to "
          f"/runs/{run_name}/logs/ on the volume")
    if not go:
        print("DRY RUN: nothing submitted. Add --go to submit (spends Modal credit).")
        return

    stamp = time.strftime("%m%d-%H%M")
    spec_server = {"run": run_name, "env": {}, "script": server_sh_text, "bind_all": False}
    spec_trainer = {"run": run_name, "env": trainer_env, "script": trainer_sh_text, "bind_all": bind_all}
    calls: dict[str, object] = {}
    spent_prev = 0.0  # spend of placements that were cancelled because the two containers could not reach each other
    for attempt in range(1, placement_tries + 1):
        calls.clear()
        try:
            # trainer first: if the server spawn fails, the trainer is cancelled instead of left waiting
            addrs.clear()  # no stale status/address/heartbeat keys from an earlier run
            calls["trainer"] = _spawn(trainer_container, spec_trainer, trainer_timeout * 60, gpu, "trainer", cloud)
            calls["server"] = _spawn(server_container, spec_server, server_timeout * 60, gpu, "server", cloud)
        except BaseException:
            for call in calls.values():
                try:
                    call.cancel(terminate_containers=True)
                except Exception:  # noqa: BLE001
                    pass
            raise
        print(f"submitted server + trainer (run {run_name}, placement attempt {attempt}/{placement_tries}); watching", flush=True)

        # M4: spend counts from container request (spawn), so image pulls and startup are inside the cap
        started: dict[str, float] = {role: time.time() for role in calls}
        t_spawn = time.time()
        verdict = _await_placement(run_name)
        print(f"placement verdict: {verdict} after {(time.time() - t_spawn) / 60:.1f} min", flush=True)
        if verdict != "bad":
            break
        spent_prev += (time.time() - t_spawn) / 3600 * len(calls) * price_h
        _cancel_all(calls, "bad placement: the containers' clouds differ/are unspecified or the i6pn probe failed")
        print(f"spend on failed placements so far ~${spent_prev:.2f} (limit ${placement_usd:.2f})", flush=True)
        if attempt == placement_tries or spent_prev >= placement_usd:
            sys.exit(f"gave up: {attempt} placement attempts all landed on unreachable networks "
                     f"(~${spent_prev:.2f} spent); see RESULTS_halo.md section 361 for the single-container fallback")
        time.sleep(20)  # let the cancelled containers stop writing to the Dict before it is cleared
    started = dict(started)
    finished: dict[str, float] = {}
    statuses: dict[str, str] = {}
    results: dict[str, dict] = {}
    crash_seen: dict[str, float] = {}
    reason = None

    def note_status() -> None:
        for role in calls:
            st = addrs.get(f"{run_name}:{role}_status")
            if st:
                statuses[role] = st
                if st != "running" and role not in finished:
                    finished[role] = time.time()

    try:
        while reason is None:
            state, value = _poll(calls, "trainer", poll_s)
            if state == "ended":
                results["trainer"] = value if isinstance(value, dict) else {"role": "trainer", "fatal": str(value)}
                reason = "trainer call ended"
                break
            note_status()
            for role in calls:  # M7: crash markers, ported from the HF launcher's CRASH regexes
                if role not in crash_seen and addrs.get(f"{run_name}:{role}_crash"):
                    crash_seen[role] = time.time()
                    print(f"!! crash marker in {role} log: {addrs.get(f'{run_name}:{role}_crash')}", flush=True)
            now = time.time()
            if statuses.get("trainer") not in (None, "running"):
                reason = f"trainer ended: {statuses['trainer']}"
                break
            if statuses.get("server") not in (None, "running"):
                reason = f"server ended first ({statuses['server']}); trainer cannot finish without it"
                _cancel_all(calls, reason)
                break
            if crash_seen and now - max(crash_seen.values()) > 90:  # HF waits 90 s for self-exit
                reason = f"crash marker, still running 90 s later: {[r for r in crash_seen]}"
                _cancel_all(calls, reason)
                break
            if "trainer" in statuses:  # M7: trainer silent for --stall-min (heartbeat is 60 s-granular)
                hb = addrs.get(f"{run_name}:trainer_hb")
                if hb and now - hb > stall_min * 60:
                    reason = f"trainer heartbeat silent for {stall_min:.0f} min"
                    _cancel_all(calls, reason)
                    break
            if "server" not in statuses and "trainer" not in statuses and (now - t_spawn) / 60 > schedule_min:
                reason = f"neither container started within {schedule_min:.0f} min (image pull or scheduling)"
                _cancel_all(calls, reason)
                break
            elapsed = (now - t_spawn) / 60
            spend = spent_prev + sum((min(now, finished.get(r, now)) - t0) / 3600 for r, t0 in started.items()) * price_h
            print(f"[{elapsed:5.1f} min] statuses={ {r: statuses.get(r, 'starting') for r in calls} }  est spend ${spend:.2f}", flush=True)
            if spend >= max_usd:
                reason = f"spend cap ${max_usd:.2f}"
                _cancel_all(calls, reason)
            elif elapsed > wall_cap_min:
                reason = f"wall cap {wall_cap_min}m"
                _cancel_all(calls, reason)
    except BaseException as err:  # noqa: BLE001
        reason = f"watcher stopped by {type(err).__name__}: {err}"
        _cancel_all(calls, reason)

    # fetch whatever results are available; give the server a grace period to self-exit
    # (server_job.sh stops itself within GONE_S=180 s of losing the trainer heartbeat)
    trainer_finished_cleanly = bool(reason) and ("trainer call ended" in reason or reason.startswith("trainer ended: done"))
    for role in calls:
        if role in results:
            continue
        try:
            results[role] = _fetch(calls[role], 240 if role == "server" and trainer_finished_cleanly else 5)
        except Exception as err:  # noqa: BLE001
            results[role] = {"role": role, "fatal": f"{type(err).__name__}: {err}"}
    # anything still running (e.g. the server when the watcher cancelled the trainer, or a fetch
    # that timed out) must not keep billing: cancel is a no-op on finished calls
    for role, call in calls.items():
        try:
            call.cancel(terminate_containers=True)
        except Exception:  # noqa: BLE001
            pass

    for key in (f"{run_name}:server_addr", f"{run_name}:trainer_addr",
                f"{run_name}:server_status", f"{run_name}:trainer_status",
                f"{run_name}:server_cloud", f"{run_name}:trainer_cloud", f"{run_name}:probe"):
        try:
            del addrs[key]
        except Exception:  # noqa: BLE001
            pass

    print(f"\nFINAL reason={reason}")
    for role in ("trainer", "server"):
        r = results.get(role, {})
        rc = r.get("rc", r.get("fatal", "?"))
        print(f"  {role}: rc={rc} status={r.get('status', '-')} addr={r.get('addr', '-')}")
        tail = r.get("log_tail") or []
        log_path = os.path.join(HERE, f"job_{run_name}_{stamp}_{role}.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(tail) + "\n")
        print(f"    last lines -> {log_path} (tail only; full log on the volume)")
        for line in tail[-8:]:
            print(f"    {role[0]}| {line[:400]}")
    print(f"\nfull logs and checkpoints: modal volume get {VOLUME_NAME} /runs/{run_name} modal_run/get_{run_name}_{stamp}")
    summary = dict(run=run_name, reason=reason, results={r: {k: v for k, v in (results.get(r) or {}).items() if k != "log_tail"}
                                                         for r in ("trainer", "server")},
                   base=base, head=head, steps=steps, start_from=start_from, warm_start_from=warm_start_from,
                   lora_targets=lora_targets, smoke=smoke, gpu=gpu, region=REGION)
    with open(os.path.join(HERE, f"job_{run_name}_{stamp}.json"), "w", encoding="utf-8") as f:
        import json

        json.dump(summary, f, indent=1)
    trainer_rc = results.get("trainer", {}).get("rc")
    if trainer_rc not in (0,):
        print(f"trainer did not finish cleanly (rc={trainer_rc}); check the log tails above and "
              f"/runs/{run_name}/logs/trainer.log on the volume")
        sys.exit(1)
    print("PILOT_DONE" if not smoke else "SMOKE_DONE")
