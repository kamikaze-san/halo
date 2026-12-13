"""Live WebHarbor mirror episodes as a stdlib-only library (ref/webharbor.py without the model).

One LiveEpisode = one running mirror of one site: a Flask server on this slot's port, a database copied
fresh from instance_seed, a browser driver (ref/driver.py) over JSON lines, and the task's own verifier
run at grade() time. Slots follow ref/webharbor.py place(): slot 0 is the one download when $WH_BASE's
run folder is writable, and every slot that runs from a copy (slot k > 0 always, slot 0 too when
$WH_BASE is read-only) gets that copy under $WH_WORK, with its own database and port (canonical + 1000*k).

Security: the training process holds an API key in its environment. Every subprocess here (site server,
verifier, browser driver, PNG converter) gets an explicit minimal environment -- PATH, HOME = the site
run folder, webharbor.py's CLEAN settings, a TMPDIR under $WH_WORK, and for the browser driver the
playwright paths it cannot see under HOME=run -- never a copy of os.environ. No network use beyond
localhost. If WH_NO_SANDBOX is unset and sandbox-exec is missing or fails here, we continue without a
sandbox and log one line.
"""

import atexit
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

__all__ = ["LiveEpisode", "SlotPool", "FileSlotPool", "PoolBusy", "shared_pool", "place", "meta", "tasks",
           "verdict", "sandbox", "base", "venv", "work_root", "episode_seconds", "max_slots",
           "redact", "kill_all_live", "child_ids"]

CLEAN = dict(PATH="/usr/bin:/bin", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", NO_PROXY="*")

# the domains of the mirrored sites: an agent that types one is taken to the same path on the mirror
REAL = dict(amtrak=["amtrak.com"], bestbuy=["bestbuy.com"], ryanair=["ryanair.com"], cookpad=["cookpad.com"],
            adopt_a_pet=["adoptapet.com"], google_shopping=["google.com"], fedex=["fedex.com"])
# the verifiers' names for our actions (ref/webharbor.py VERB)
VERB = dict(goto="navigate", keyboard_type="input", keyboard_press="press", send_msg_to_user="done", go_back="back")

PYSQLITE3 = '''import fcntl, glob, os, sqlite3, sys


def _flock(fd, operation, real=fcntl.flock, here=os.path.dirname(os.path.abspath(__file__))):
    # macOS only: a whole-file lock on the database collides with SQLite's own locks (Linux keeps the two apart)
    number = fd if isinstance(fd, int) else fd.fileno()
    if any(os.stat(p).st_ino == os.fstat(number).st_ino for p in glob.glob(here + "/instance*/*.db")):
        return None
    return real(fd, operation)


fcntl.flock = _flock
sys.modules[__name__] = sqlite3
'''

CONVERT_CODE = "import sys\nfrom PIL import Image\nImage.open(sys.argv[1]).save(sys.argv[2], 'PNG')\n"

_WORK_LOCK = threading.Lock()
_WORK_COUNT = [0]
_POOL_LOCK = threading.Lock()
_SHARED_POOL = None
_PNG_LOCK = threading.Lock()
_BASELINE_LOCK = threading.Lock()
_DUMMY_CACHE = {}  # (site, task_number) -> a healthy (ok=True) dummy verdict only, never a failed one
_DUMMY_LOCKS = {}  # (site, task_number) -> Lock: one dummy-baseline verifier run per (site, task)
_SANDBOX_LOCK = threading.Lock()
_SANDBOX_OK = [None]
_DRIVER_LOCK = threading.Lock()
_DRIVER_ENV = [None]
_LIVE_EPISODES = set()  # every LiveEpisode that started and has not closed (atexit + SIGTERM/SIGINT)
_LIVE_LOCK = threading.Lock()
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # localhost checks: never the environment's proxies
_SPAWN_Q = queue.SimpleQueue()
_SPAWNER = [None]
_SPAWNER_LOCK = threading.Lock()


def _home():
    return os.path.expanduser("~")


def base():
    """Site code root: $WH_BASE, or ref/webharbor.py's Mac default when unset."""
    return os.environ.get("WH_BASE") or f"{_home()}/Downloads/halo-data/third_party/webharbor"


def venv():
    """The python the sites run under: $WH_VENV, or ref/webharbor.py's Mac default when unset."""
    return os.environ.get("WH_VENV") or f"{_home()}/Downloads/halo-data/venvs/webharbor"


def work_root():
    """Writable work root: $WH_WORK, or ref/webharbor.py's OUT default when unset. A default that cannot be
    written (a read-only home) falls back to a work folder next to this file, which every checkout has."""
    root = os.environ.get("WH_WORK") or f"{_home()}/Downloads/halo-data/webharbor_runs"
    if not os.environ.get("WH_WORK"):
        parent = os.path.dirname(root)
        if not os.path.isdir(parent) or not os.access(parent, os.W_OK):
            return os.path.join(os.path.dirname(os.path.realpath(__file__)), "work")
    return root


def episode_seconds():
    try:
        return float(os.environ.get("WH_EPISODE_SECONDS", "600"))
    except ValueError:
        return 600.0


def max_slots():
    try:
        return max(1, int(os.environ.get("WH_MAX_SLOTS", "16")))
    except ValueError:
        return 16


def driver_timeout():
    try:
        return float(os.environ.get("WH_DRIVER_TIMEOUT", "180"))
    except ValueError:
        return 180.0


def baseline_mode():
    """"dummy" (default): the baseline of the earned share is a DUMMY episode of the same shape as a
    lazy agent, graded once per (site, task) and cached in memory. "empty": the zero-step grade."""
    return (os.environ.get("WH_BASELINE") or "dummy").strip().lower()


# ------------------------------------------------------------------ secrets, confinement, spawning

_KEY_RE = re.compile(r"(?i)\bOPENROUTER_API_KEY\b\s*[=: ]\s*\S+")
_SK_RE = re.compile(r"sk-[A-Za-z0-9_-]{16,}")


def redact(text):
    """Server/verifier output before it can reach a note or a log: no API-key value survives."""
    if not text:
        return text
    return _SK_RE.sub("sk-<redacted>", _KEY_RE.sub("OPENROUTER_API_KEY=<redacted>", text))


def child_ids():
    """(uid, gid) from WH_CHILD_UID/WH_CHILD_GID, or (-1, -1) when unset or invalid."""
    def one(name):
        try:
            return int(os.environ.get(name, "") or "-1")
        except ValueError:
            return -1
    return one("WH_CHILD_UID"), one("WH_CHILD_GID")


def _drop_child_ids(uid, gid):
    """Run in the child before exec: become the dedicated unprivileged uid (Linux, as root)."""
    os.setgid(gid)
    os.setgroups([])
    os.setuid(uid)


def _linux_preexec():
    """preexec_fn for children on Linux: PR_SET_PDEATHSIG(SIGKILL) so a child dies with the trainer
    even between the signal handler and exit, and, when WH_CHILD_UID/WH_CHILD_GID are set and we run
    as root, drop to that uid/gid first (S2: downloaded site/verifier code must not share ours)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except Exception:
        pass
    uid, gid = child_ids()
    if uid >= 0 and os.geteuid() == 0:
        _drop_child_ids(uid, gid if gid >= 0 else uid)


def _preexec():
    """preexec_fn for every child Popen: None off Linux (nothing to guard), _linux_preexec on Linux."""
    return _linux_preexec if sys.platform.startswith("linux") else None


def _chown_for_children(path):
    """Give the WH_CHILD_UID user this folder tree (Linux, as root, when asked). No effect otherwise."""
    uid, gid = child_ids()
    if uid < 0 or not sys.platform.startswith("linux") or os.geteuid() != 0:
        return
    for root, dirs, files in os.walk(path):
        for name in [root, *(os.path.join(root, d) for d in dirs), *(os.path.join(root, f) for f in files)]:
            try:
                os.chown(name, uid, gid if gid >= 0 else uid)
            except OSError:
                pass


def _harden_once():
    """WH_HARDEN=1 on Linux: PR_SET_DUMPABLE 0, so other same-uid processes cannot ptrace or /proc-read us."""
    if not (os.environ.get("WH_HARDEN") and sys.platform.startswith("linux")):
        return
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(4, 0)  # PR_SET_DUMPABLE
    except Exception:
        pass


def _spawn_loop():
    while True:
        fn, box = _SPAWN_Q.get()
        if fn is None:
            return
        try:
            box["proc"] = fn()
        except BaseException as e:  # re-raised in the caller's thread
            box["error"] = e
        finally:
            box["ready"].set()


def _popen(*args, **kwargs):
    """Popen in one long-lived spawner thread. A child's PR_SET_PDEATHSIG parent is the *thread* that
    spawned it, so a long-lived child started from a short-lived rollout thread would be killed the
    moment that thread ends; every child (server, driver, converter, verifier) starts here instead."""
    box = dict(ready=threading.Event(), proc=None, error=None)
    with _SPAWNER_LOCK:
        if _SPAWNER[0] is None or not _SPAWNER[0].is_alive():
            _SPAWNER[0] = threading.Thread(target=_spawn_loop, name="wh-live-spawner", daemon=True)
            _SPAWNER[0].start()
    _SPAWN_Q.put((lambda: subprocess.Popen(*args, **kwargs), box))
    box["ready"].wait()
    if box["error"] is not None:
        raise box["error"]
    return box["proc"]


def kill_all_live():
    """Close every live episode (kill its process groups, reap, remove its files): atexit and SIGTERM/SIGINT."""
    with _LIVE_LOCK:
        episodes = list(_LIVE_EPISODES)
    for episode in episodes:
        try:
            episode.close()
        except Exception:
            pass


def _install_exit_hooks():
    """atexit + SIGTERM/SIGINT cleanup (P1): a killed trainer leaves no server, driver or work folder
    behind. The handler never exits the process itself; it chains to whatever handled the signal before."""
    atexit.register(kill_all_live)
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            previous = signal.getsignal(sig)
        except (OSError, ValueError):  # not the main thread, or signals unsupported here
            continue

        def _cleanup(signum, frame, _previous=previous):
            kill_all_live()
            if callable(_previous) and _previous not in (signal.SIG_DFL, signal.SIG_IGN):
                _previous(signum, frame)

        try:
            signal.signal(sig, _cleanup)
        except (OSError, ValueError):
            pass


def meta(site):
    return json.load(open(f"{base()}/repo/harbor/sites-metadata.json"))[site]


def tasks(site):
    return [json.loads(x) for x in open(f"{base()}/run/{site}/tasks.jsonl") if x.strip()]


def databases(folder):  # an empty file is what a seeding run that failed leaves behind
    found = os.listdir(folder) if os.path.isdir(folder) else []
    return [n for n in found if n.endswith(".db") and os.path.getsize(os.path.join(folder, n))]


def source(path):
    return open(path, encoding="utf-8").read() if os.path.exists(path) else ""


def tmp_dir():
    """A writable TMPDIR for children (this machine's outer sandbox denies /tmp); created once under $WH_WORK.
    Long-lived children get a per-episode dir instead (LiveEpisode.tmp, removed in close())."""
    path = f"{work_root()}/tmp"
    with _WORK_LOCK:
        os.makedirs(path, exist_ok=True)
    return path


def _prune_empty(path):
    """Remove now-empty episode parent folders (live/, tmp/ and their slot parents), never anything
    at or above the work root; a non-empty folder stops the walk (P3: no empty-dir residue)."""
    try:
        root = os.path.realpath(work_root())
    except Exception:
        return
    while path and os.path.isdir(path) and os.path.realpath(path) != root:
        try:
            os.rmdir(path)
        except OSError:
            return
        path = os.path.dirname(path)


def place(site, slot=0):
    """(site run folder, work folder, port); ref/webharbor.py place(), with every folder returned writable.

    Slot 0 keeps the downloaded site under $WH_BASE when that folder is writable, as on the training machine;
    when $WH_BASE is read-only (some sandboxes), slot 0 runs from a copy under $WH_WORK like every slot > 0.
    Slot copies always live under $WH_WORK, never under $WH_BASE.
    """
    port = meta(site)["port"] + 1000 * slot
    if slot == 0 and os.access(f"{base()}/run/{site}", os.W_OK):
        return f"{base()}/run/{site}", f"{work_root()}/{site}", port
    return f"{work_root()}/slots/{slot}/run/{site}", f"{work_root()}/slots/{slot}/work/{site}", port


def _sandbox_available():
    """True when sandbox-exec exists and actually works here (a process inside a sandbox cannot nest one)."""
    with _SANDBOX_LOCK:
        if _SANDBOX_OK[0] is not None:
            return _SANDBOX_OK[0]
        ok = False
        if shutil.which("sandbox-exec"):
            try:
                done = subprocess.run(["sandbox-exec", "-p", "(version 1)(allow default)", "/usr/bin/true"],
                                      env=dict(CLEAN, HOME=_home()), capture_output=True, timeout=30)
                ok = done.returncode == 0
            except Exception:
                ok = False
        _SANDBOX_OK[0] = ok
        if not ok:
            print("[wh_live] sandbox-exec unavailable here; running the site without a sandbox", flush=True)
        return ok


def sandbox(site, slot=0):
    """ref/webharbor.py's sandbox-exec profile with our paths; [] when sandboxing is off or unavailable."""
    if os.environ.get("WH_NO_SANDBOX") or os.environ.get("WEBHARBOR_NO_SANDBOX"):
        return []
    if not _sandbox_available():
        return []
    run, work, _ = place(site, slot)
    reads = " ".join(f'(subpath "{p}")' for p in (run, work, venv()))
    return ["sandbox-exec", "-p", '(version 1)(allow default)(deny network-outbound (remote ip "*:*"))(allow network-outbound (remote ip "localhost:*"))'
            f'(deny file-read-data (subpath "{_home()}"))(allow file-read-data {reads})'
            f'(deny file-write* (subpath "{_home()}"))(allow file-write* (subpath "{run}") (subpath "{work}"))']


def site_python(site, *args, cwd=None, timeout=240, slot=0, tmp=None):
    """Run the site venv python (server-side scripts, verifiers) with the minimal environment."""
    run = place(site, slot)[0]
    proc = _popen([*sandbox(site, slot), f"{venv()}/bin/python", *args], cwd=cwd or run,
                  env=dict(CLEAN, HOME=run, TMPDIR=tmp or tmp_dir()), stdout=subprocess.PIPE,
                  stderr=subprocess.PIPE, text=True, preexec_fn=_preexec())
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return None, "", f"timeout after {timeout}s"
    return proc.returncode, out, err


def stand_ins(run, site):
    """ref/webharbor.py stand_ins for one run folder (slot copies normally carry them from slot 0)."""
    try:
        with _WORK_LOCK:
            if "import pysqlite3" in source(f"{run}/app.py"):  # a Linux-only package; the local sqlite3 stands in
                with open(f"{run}/pysqlite3.py", "w") as f:
                    f.write(PYSQLITE3)
            if "import simpleArgParser" in source(f"{run}/verify/verify_lib.py"):  # shipped in the repo, not in the archive
                src = f"{base()}/repo/harbor/templates/tests/simpleArgParser"
                if os.path.isdir(src):
                    shutil.copytree(src, f"{run}/verify/simpleArgParser", dirs_exist_ok=True)
    except Exception as e:
        print(f"[wh_live] stand-ins for {site} left as they are: {str(e)[-150:]}", flush=True)


def verdict(out, err, code):
    """ref/webharbor.py verdict(): the verifier's JSON, its checks, and what held. ok=False means no score."""
    found = None
    lines = out.splitlines()
    for i in [i for i, x in enumerate(lines) if x.strip().startswith("{")][::-1] + [0]:
        try:
            found = json.loads("\n".join(lines[i:]))
            break
        except ValueError:
            continue
    if not isinstance(found, dict) or found.get("infra_error"):  # the verifier could not read the episode: no score
        why = (err or out).strip()[-400:] if not isinstance(found, dict) else str(found.get("evidence"))[-400:]
        return dict(ok=False, passed=None, checks=0, held=0, error=redact(f"exit {code}: {why}"))
    held = total = 0
    for e in found.get("evidence") or []:
        text = str(e)
        good = e.get("pass") if isinstance(e, dict) else text.lstrip("[").startswith("PASS") or None
        if good is None and not text.lstrip("[").startswith("FAIL"):
            continue
        total += 1
        held += bool(good)
    return dict(ok=True, passed=bool(found.get("pass")), checks=total, held=held, error="", verdict=found)


def _convert_png(src, dst, home, tmp=None):
    """JPEG (what ref/driver.py writes) -> PNG (what the verifiers accept) via the site venv's PIL.
    A failed conversion is never latched (B4): the next shot tries again; this one logs one line."""
    with _PNG_LOCK:
        try:
            proc = _popen([f"{venv()}/bin/python", "-c", CONVERT_CODE, src, dst],
                          cwd=os.path.dirname(src), env=dict(CLEAN, HOME=home, TMPDIR=tmp or tmp_dir()),
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, preexec_fn=_preexec())
            try:
                _out, err = proc.communicate(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise RuntimeError("conversion timed out")
            if proc.returncode != 0 or not os.path.exists(dst) or os.path.getsize(dst) == 0:
                raise RuntimeError((err or "").strip()[-200:] or "no output")
            return True
        except Exception as e:
            print(f"[wh_live] PNG conversion failed for {os.path.basename(src)} ({str(e)[-200:]}); "
                  f"the shot stays as the driver wrote it", flush=True)
            return False


def _driver_python_env():
    """Extra keys the browser driver's python needs under HOME=<site run folder>, probed once.

    With HOME pointed at the run folder, python no longer sees the user site-packages where playwright often
    lives, and playwright no longer sees ~/Library/Caches/ms-playwright, so both are named explicitly. The
    probe subprocess itself gets the minimal environment too (HOME only, no key can ride along).
    """
    with _DRIVER_LOCK:
        if _DRIVER_ENV[0] is not None:
            return _DRIVER_ENV[0]
        env = {}
        py = os.environ.get("WH_DRIVER_PYTHON", "python3")
        try:
            done = subprocess.run(
                [py, "-c", "import playwright, os; print(os.path.dirname(os.path.dirname(playwright.__file__)))"],
                env=dict(CLEAN, HOME=_home()), capture_output=True, text=True, timeout=60)
            parent = done.stdout.strip()
        except Exception:
            parent = ""
        if parent and os.path.isdir(parent):
            env["PYTHONPATH"] = parent
        browsers = os.environ.get("WH_PLAYWRIGHT_BROWSERS_PATH")
        if not browsers:
            for candidate in (f"{_home()}/Library/Caches/ms-playwright", f"{_home()}/.cache/ms-playwright"):
                if os.path.isdir(candidate):
                    browsers = candidate
                    break
        if browsers and os.path.isdir(browsers):
            env["PLAYWRIGHT_BROWSERS_PATH"] = browsers
        if os.environ.get("WH_CHROMIUM_ARGS"):
            env["WH_CHROMIUM_ARGS"] = os.environ["WH_CHROMIUM_ARGS"]
        _DRIVER_ENV[0] = env
        return env


class PoolBusy(Exception):
    """Raised by SlotPool.acquire when no slot came free within the wait time."""


class SlotPool:
    """Thread-safe hand-out of slot numbers 0..n-1 (n from WH_MAX_SLOTS, default 8)."""

    def __init__(self, n=None):
        self.n = max_slots() if n is None else int(n)
        if self.n < 1:
            raise ValueError(f"SlotPool needs at least one slot, got {self.n}")
        self._free = list(range(self.n - 1, -1, -1))  # pop() hands out 0 first
        self._cond = threading.Condition()

    def acquire(self, timeout=None):
        """A free slot number, or PoolBusy after `timeout` seconds (None: wait forever)."""
        with self._cond:
            deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
            while not self._free:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise PoolBusy(f"no free slot among {self.n} within {timeout}s")
                self._cond.wait(0.5 if remaining is None else min(remaining, 0.5))
            return self._free.pop()

    def release(self, slot):
        with self._cond:
            slot = int(slot)
            if 0 <= slot < self.n and slot not in self._free:
                self._free.append(slot)
            self._cond.notify_all()

    @property
    def free(self):
        with self._cond:
            return len(self._free)


class FileSlotPool(SlotPool):
    """A SlotPool shared by every process on the machine (13 Dec wzmix6): Halo runs the environment in ~16 Ray actor
    processes, and a slot number fixes the port (+1000*slot) and the work folders, so one in-memory pool per process
    handed slot 0 to several processes at once and their episodes collided (about half failed at reset). Here a slot
    is an exclusive flock on a file; the lock goes with the process if it dies, so a crash cannot leak a slot."""

    def __init__(self, n=None, lock_dir=None):
        super().__init__(n)
        import fcntl  # noqa: F401  (Linux/macOS only; checked here, not at import)
        self._lock_dir = lock_dir or os.environ.get("WH_SLOT_LOCK_DIR") or "/tmp/wh_slot_locks"
        os.makedirs(self._lock_dir, mode=0o777, exist_ok=True)
        self._held = {}  # slot -> open fd, in this process

    def acquire(self, timeout=None):
        import fcntl
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        while True:
            for slot in range(self.n):
                with self._cond:
                    if slot in self._held:
                        continue
                    fd = os.open(f"{self._lock_dir}/slot_{slot}.lock", os.O_CREAT | os.O_RDWR, 0o666)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError:
                        os.close(fd)
                        continue
                    self._held[slot] = fd
                    return slot
            if deadline is not None and time.monotonic() >= deadline:
                raise PoolBusy(f"no free slot among {self.n} within {timeout}s")
            time.sleep(0.25)

    def release(self, slot):
        import fcntl
        with self._cond:
            fd = self._held.pop(int(slot), None)
            if fd is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)
            self._cond.notify_all()

    @property
    def free(self):
        with self._cond:
            return self.n - len(self._held)


def shared_pool():
    """The machine-wide slot pool (WH_MAX_SLOTS): one run has one pool across all sites AND all environment
    processes (file locks, see FileSlotPool)."""
    global _SHARED_POOL
    with _POOL_LOCK:
        if _SHARED_POOL is None:
            _SHARED_POOL = FileSlotPool()
        return _SHARED_POOL


class LiveEpisode:
    """One live WebHarbor task: server + fresh database + browser driver created in start(), removed in close()."""

    def __init__(self, site, task_number, slot=0, allow_go_back=False):
        self.site, self.number, self.slot = site, int(task_number), int(slot)
        self.allow_go_back = allow_go_back
        self.run, self._slot_work, self.port = place(site, self.slot)
        self.db = meta(site)["db_name"]
        self.base = f"http://localhost:{self.port}"
        self.work = self.tmp = None
        self.proc = self._driver = self.log = None
        self._pgid_server = self._pgid_driver = None  # start_new_session: the pgid is the pid, recorded at spawn
        self.seen, self.shots, self.steps, self.answer = {}, [], [], None
        self.answered = self.broken = self.expired = self._closed = self._started = False
        self.empty = self._graded = None
        self.dummy = None
        self._made_run = False
        self.stop = "step limit"
        self.deadline = None
        self._last_png = b""
        self._png_cache = {}

    # ---------------------------------------------------------------- start / act

    def start(self):
        """Boot everything and return the first screenshot as PNG bytes."""
        if self._started:
            raise RuntimeError("this episode already started")
        try:
            self._start()
            self._started = True
            with _LIVE_LOCK:
                _LIVE_EPISODES.add(self)  # atexit + SIGTERM/SIGINT cleanup finds it (P1)
            return self._last_png
        except Exception:
            self.close()
            raise

    def _start(self):
        if not 0 <= self.number < len(tasks(self.site)):
            raise RuntimeError(f"{self.site}: task number {self.number} is out of range")
        if not os.path.exists(f"{base()}/run/{self.site}/verify/verify_{self.number}.py"):
            raise RuntimeError(f"{self.site}: no verifier verify_{self.number}.py")
        with _WORK_LOCK:
            _WORK_COUNT[0] += 1
            self.work = f"{self._slot_work}/live/e{os.getpid()}_{_WORK_COUNT[0]}"  # our own corner of the slot's work
            self.tmp = f"{work_root()}/tmp/e{os.getpid()}_{_WORK_COUNT[0]}"  # this episode's TMPDIR (P3)
        os.makedirs(self.tmp, exist_ok=True)
        _chown_for_children(self.tmp)
        self.deadline = time.monotonic() + episode_seconds()
        src = f"{base()}/run/{self.site}"
        if os.path.normpath(self.run) != os.path.normpath(src):  # a copy under $WH_WORK, as a read-only $WH_BASE needs
            self._made_run = True
            shutil.copytree(src, self.run, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("instance"))
        stand_ins(self.run, self.site)
        try:  # a server left over from an earlier run would silently answer for this one
            _LOCAL_OPENER.open(self.base + "/", timeout=2).read()
            raise RuntimeError(f"port {self.port} is already served: stop that process first")
        except OSError:
            pass
        shutil.rmtree(f"{self.run}/instance", ignore_errors=True)
        if not databases(f"{self.run}/instance_seed"):
            raise RuntimeError(f"{self.site}: no seed database in {self.run}/instance_seed (run webharbor.py prepare)")
        shutil.copytree(f"{self.run}/instance_seed", f"{self.run}/instance")
        os.makedirs(f"{self.work}/shots", exist_ok=True)
        self.log = open(f"{self.work}/server.log", "w")
        _chown_for_children(self.work)  # the driver and the converter write the shots
        _chown_for_children(self.run)  # the server writes instance/ and its logs
        self.proc = _popen([*sandbox(self.site, self.slot), f"{venv()}/bin/python", "-c",
                            f"from app import app; app.run(host='127.0.0.1', port={self.port}, debug=False, use_reloader=False, threaded=True)"],
                           cwd=self.run, env=dict(CLEAN, HOME=self.run, TMPDIR=self.tmp),
                           stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True,
                           preexec_fn=_preexec())
        self._pgid_server = self.proc.pid  # start_new_session: the process group id is the leader's pid
        for _ in range(240):
            try:
                _LOCAL_OPENER.open(self.base + "/", timeout=5).read()
                break
            except Exception:
                if self.proc.poll() is not None:
                    break
                time.sleep(0.5)
        else:
            raise RuntimeError(f"{self.site} did not start: {self._log_tail()}")
        if self.proc.poll() is not None:
            raise RuntimeError(f"{self.site} did not start: {self._log_tail()}")
        self._start_driver()
        shot0 = f"{self.work}/shots/step_0.jpg"
        self.seen = self._call(cmd="reset", base=self.base, url=self.base + "/",
                               aliases=REAL[self.site] + (["localhost"] if self.slot else []), shot=shot0)
        if not os.path.exists(shot0):
            raise RuntimeError(f"{self.site}: no first screen: {self.seen.get('note')}")
        self.shots = [shot0]
        self._last_png = self._png_bytes(shot0)
        # what holds when nothing has been done: the baseline of the "earned" share (ref/webharbor.py episode())
        self.empty = self._grade([], None, f"{self.work}/grade_empty", self.shots)
        if baseline_mode() != "empty":  # the lazy-agent baseline: what any do-nothing episode already holds
            self.dummy = self._dummy_baseline()

    def _dummy_baseline(self):
        """Grade a DUMMY episode of the same shape as a lazy agent: one model-shaped scroll down,
        then the answer "[ANSWER] test". Graded once per (site, task) under a per-key lock (R2: one
        verifier run per (site, task); concurrent starters wait for it, they never double-run it)
        and cached in memory. Only a healthy verdict is cached (R1): a failed one is recomputed on
        the next episode and is NEVER served as a baseline nor silently replaced by the empty one.
        This baseline stops the reward leak where process checks (screenshots exist, the answer is
        non-empty, not withdrawn, not contradicted, no wrong entity) paid 0.5 x their share for an
        episode that did nothing."""
        key = (self.site, self.number)
        with _BASELINE_LOCK:
            lock = _DUMMY_LOCKS.setdefault(key, threading.Lock())
        with lock:
            with _BASELINE_LOCK:
                cached = _DUMMY_CACHE.get(key)
            if cached is not None and cached.get("ok"):
                return cached
            shots = list(self.shots)
            action = {"name": "scroll", "direction": "down"}  # exactly the model's scroll action (R10)
            step = dict(url=self.seen.get("url", self.base + "/"), action=VERB.get("scroll", "scroll"),
                        params={k: v for k, v in action.items() if k != "name"}, thought="")
            try:  # a real scroll down, for a screenshot of the page the lazy agent would see
                shot = f"{self.work}/shots/dummy_1.jpg"
                seen = self._call(cmd="act", action=action, shot=shot)
                if os.path.exists(shot):
                    shots.append(shot)
                step["observed_text"], step["url_after"] = seen.get("text", ""), seen.get("url", "")
            except Exception:  # the driver is unhealthy: the empty shot stands in; the shape is what matters
                step["observed_text"], step["url_after"] = self.seen.get("text", ""), self.seen.get("url", "")
            answer = "[ANSWER] test"
            done = dict(url=self.seen.get("url", self.base + "/"), action=VERB["send_msg_to_user"],
                        params={"text": answer}, thought="", observed_text=step["observed_text"],
                        url_after=step["url_after"])
            result = self._grade([step, done], answer, f"{self.work}/grade_dummy", shots)
            if result.get("ok"):  # R1: never cache a failed dummy baseline
                with _BASELINE_LOCK:
                    _DUMMY_CACHE[key] = result
            return result

    def _start_driver(self):
        here = os.path.dirname(os.path.realpath(__file__))
        driver = os.environ.get("WH_DRIVER")
        if not driver:  # ref/driver.py needs its cua_env sibling package: live/driver.py with cua_env/ next to it
            driver = next((p for p in (f"{here}/live/driver.py", f"{here}/driver.py") if os.path.exists(p)), None)
        if not driver or not os.path.exists(driver):
            raise RuntimeError(f"browser driver not found (set WH_DRIVER)")
        env = dict(CLEAN, HOME=self.run, TMPDIR=self.tmp)  # never a copy of os.environ
        env.update(_driver_python_env())
        self._driver = _popen([os.environ.get("WH_DRIVER_PYTHON", "python3"), driver],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              env=env, start_new_session=True, preexec_fn=_preexec())
        self._pgid_driver = self._driver.pid  # start_new_session: the process group id is the leader's pid

    def _call(self, **command):
        if self._driver is None or self._driver.poll() is not None:
            raise RuntimeError("the browser driver stopped")
        try:
            self._driver.stdin.write(json.dumps(command) + "\n")
            self._driver.stdin.flush()
        except (BrokenPipeError, ValueError):
            raise RuntimeError("the browser driver stopped")
        line = self._read_reply()
        if not line:
            raise RuntimeError("the browser driver stopped")
        return json.loads(line)

    def _read_reply(self):
        box, out = {}, []
        reader = threading.Thread(target=lambda: out.append(self._driver.stdout.readline()), daemon=True)
        reader.start()
        reader.join(driver_timeout())
        return out[0] if out else ""

    def _png_file(self, src):
        if src in self._png_cache:
            return self._png_cache[src]
        dst = f"{src}.png"
        out = dst if _convert_png(src, dst, self.run) else src
        self._png_cache[src] = out
        return out

    def _png_bytes(self, src):
        with open(self._png_file(src), "rb") as f:
            return f.read()

    def act(self, action):
        """One model action -> (PNG bytes, note). send_msg_to_user records the answer and ends the episode."""
        if self._closed or not self._started:
            raise RuntimeError("this episode is closed or was never started")
        if self.deadline is not None and time.monotonic() > self.deadline:
            self.expired, self.stop = True, "time limit"
            return self._last_png, "episode time limit reached; no action taken"
        name = action.get("name")
        record = dict(url=self.seen.get("url", self.base + "/"), action=VERB.get(name, name),
                      params={k: v for k, v in action.items() if k != "name"}, thought="")
        if name == "send_msg_to_user":  # sending does nothing in the browser: the screen stays as it was
            self.answer, self.answered, self.stop = str(action.get("text", "")), True, "answered"
            self.steps.append(dict(record, observed_text=self.seen.get("text", ""), url_after=self.seen.get("url", "")))
            return self._last_png, "answer recorded; the episode ends"
        shot = f"{self.work}/shots/step_{len(self.shots)}.jpg"
        if os.path.exists(shot):
            os.remove(shot)
        seen = (self._call(cmd="back", shot=shot) if (name == "go_back" and self.allow_go_back)
                else self._call(cmd="act", action=action, shot=shot))
        self.steps.append(dict(record, observed_text=seen.get("text", ""), url_after=seen.get("url", "")))
        self.seen = seen
        note = seen.get("note") or ""
        if not os.path.exists(shot):
            self.broken, self.stop = True, "page broke"
            return self._last_png, (note + " | " if note else "") + "the page broke"
        self.shots.append(shot)
        self._last_png = self._png_bytes(shot)
        return self._last_png, note

    # ---------------------------------------------------------------- grade / close

    def _grade(self, steps, answer, keep, shots):
        """ref/webharbor.py Site.grade(): build the verifier's run folder, run it, parse the verdict.
        steps: [{url, action, params, thought, observed_text, url_after}]."""
        run, work = self.run, self.work
        canonical = meta(self.site)["port"]
        base = f"http://localhost:{canonical}"  # what the verifiers compare every visited address with
        if self.port != canonical:  # a copy of the site runs on another port; some verifiers trust only the task's own
            steps = json.loads(json.dumps(steps).replace(f"localhost:{self.port}", f"localhost:{canonical}"))
        folder = f"{work}/grading"
        shutil.rmtree(folder, ignore_errors=True)
        for sub in ("initial_state", "after_state", "screenshots"):
            os.makedirs(f"{folder}/{sub}")
        for path, src in ((f"{folder}/initial.db", "instance_seed"), (f"{folder}/initial_state/{self.db}", "instance_seed"), (f"{folder}/initial_state.db", "instance_seed"),
                          (f"{folder}/after.db", "instance"), (f"{folder}/after_state/{self.db}", "instance"), (f"{folder}/after_state.db", "instance")):
            shutil.copy(f"{run}/{src}/{self.db}", path)
        names = []
        for i, shot in enumerate(shots):
            names.append(f"screenshots/step_{i}.png")  # the verifiers accept PNG evidence only
            shutil.copy(self._png_file(shot), f"{folder}/{names[-1]}")
        task = tasks(self.site)[self.number]
        # Sending the answer does nothing in the browser, so the screen after it is the screen before it. Without a
        # name here the verifiers' screenshot check fails every such episode. A page that broke still has none.
        after = lambda i, s: names[i + 1] if i + 1 < len(names) else (names[i] if s["action"] == "done" and i < len(names) else None)
        record = [dict(step=i + 1, extracted_content="", screenshot_before=names[i] if i < len(names) else None,
                       screenshot_after=after(i, s), **s) for i, s in enumerate(steps)]
        last = steps[-1] if steps else {}
        json.dump(dict(task=task["ques"], task_id=task["id"], start_url=base + "/", model="gemma", steps=record,
                       terminated=answer is not None, termination_reason="agent_done" if answer is not None else "step limit",
                       final_answer=answer or "", final_url=last.get("url_after", base + "/"),
                       final_observed_text=last.get("observed_text", "")),
                  open(f"{folder}/trajectory.json", "w"), indent=1)
        extra = []  # without these two paths such a verifier asks Docker for the databases
        if "initial_db" in source(f"{run}/verify/verify_lib.py"):
            extra = ["--initial_db", f"{folder}/initial.db", "--after_db", f"{folder}/after.db"]
        code, out, err = site_python(self.site, f"{run}/verify/verify_{self.number}.py", "--run_dir", folder, *extra,
                                     cwd=f"{run}/verify", slot=self.slot, tmp=self.tmp)
        shutil.rmtree(keep, ignore_errors=True)
        shutil.copytree(folder, keep)
        return verdict(out, err, code)

    def grade(self):
        """dict(reward in [0,1], passed, earned): 1.0 on a full pass with evidence (checks > 0), else
        0.5 x webharbor.py's 'earned' share. The baseline of the share is the dummy lazy-agent episode
        (WH_BASELINE=dummy, default) or the zero-step grade (WH_BASELINE=empty); a dummy that cannot
        be computed means reward 0.0 with the error in the dict, NEVER a silent fall-back to the
        empty baseline (that re-opens the reward leak)."""
        if self._graded is not None:
            return self._graded
        if not self._started:
            raise RuntimeError("this episode was never started")
        graded = self._grade(self.steps, self.answer, f"{self.work}/grade", self.shots)
        self._strip_shot_files()  # screenshots are the disk bulk: gone once graded, unless WH_KEEP_WORK=1
        out = dict(reward=0.0, passed=False, earned=0.0, checks=0, held=0, held_empty=None, baseline="",
                   error="", stop=self.stop)
        if not graded["ok"]:
            out["error"] = graded["error"]
            self._graded = out
            return out
        out["checks"], out["held"], out["passed"] = graded["checks"], graded["held"], bool(graded["passed"])
        start = self.dummy if baseline_mode() != "empty" else self.empty
        if baseline_mode() != "empty" and not (start is not None and start.get("ok")):
            # the dummy could not be computed: reward 0.0 with the error reported, never a silent empty baseline
            out["baseline"] = "dummy"
            out["error"] = f"the dummy baseline could not be computed: {(start or {}).get('error') or 'missing'}"
            self._graded = out
            return out
        if start is not None and start["ok"]:
            out["held_empty"], out["baseline"] = start["held"], ("dummy" if start is self.dummy else "empty")
            room = graded["checks"] - start["held"]
            out["earned"] = max(0, graded["held"] - start["held"]) / room if room > 0 else (
                1.0 if out["passed"] and out["checks"] else 0.0)
        else:  # no usable start baseline: fall back to the share of all checks that hold
            out["error"] = (start or {}).get("error", "") if isinstance(start, dict) else "no start grade"
            out["earned"] = graded["held"] / graded["checks"] if graded["checks"] else 0.0
        # 1.0 on a full pass WITH evidence (R8: a bare pass:true with zero checks pays nothing), else
        # 0.5 x the share of the checks the baseline does not already hold, floor 0
        out["reward"] = (1.0 if out["passed"] and out["checks"] > 0
                         else max(0.0, min(1.0, 0.5 * float(out["earned"]))))
        self._graded = out
        return out

    def _strip_shot_files(self):
        """Screenshots are the bulk of an episode's disk use: once graded they are not needed (P3)."""
        if os.environ.get("WH_KEEP_WORK"):
            return
        shutil.rmtree(f"{self.work}/shots", ignore_errors=True)
        for keep in ("grade", "grade_dummy", "grade_empty"):
            shutil.rmtree(f"{self.work}/{keep}/screenshots", ignore_errors=True)

    def close(self):
        """Idempotent: kill the recorded process groups (the leader may already be dead) and reap,
        remove this episode's files: the work folder, the per-episode TMPDIR and now-empty parents."""
        if self._closed:
            return
        self._closed = True
        with _LIVE_LOCK:
            _LIVE_EPISODES.discard(self)
        for proc, pgid in ((self.proc, self._pgid_server), (self._driver, self._pgid_driver)):
            if proc is None:
                continue
            if pgid is not None:  # the recorded group id, not the leader: the leader may be dead (P2)
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:  # the whole group is already gone
                    pass
                except OSError:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            else:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=30)  # reap: no zombie left behind
            except Exception:
                pass
            for pipe in (proc.stdin, proc.stdout):
                try:
                    if pipe is not None:
                        pipe.close()
                except Exception:
                    pass
        if self.log is not None:
            try:
                self.log.close()
            except Exception:
                pass
        try:
            if self._made_run:  # the copy under $WH_WORK this episode made in start(); never anything else
                shutil.rmtree(self.run, ignore_errors=True)
                _prune_empty(os.path.dirname(self.run))
            else:
                shutil.rmtree(f"{self.run}/instance", ignore_errors=True)
        except Exception:
            pass
        if self.tmp:  # this episode's TMPDIR: no chromium profile dir accumulates in $WH_WORK/tmp (P3)
            shutil.rmtree(self.tmp, ignore_errors=True)
            _prune_empty(os.path.dirname(self.tmp))
        if self.work and not os.environ.get("WH_KEEP_EPISODES"):
            shutil.rmtree(self.work, ignore_errors=True)
            _prune_empty(os.path.dirname(self.work))

    def _log_tail(self):
        try:
            with open(self.log.name) as f:
                return redact(f.read()[-800:])  # server output: no secret may ride into a note or log
        except Exception:
            return "(no server log)"


_install_exit_hooks()
_harden_once()
