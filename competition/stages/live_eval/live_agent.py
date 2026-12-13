"""Live screenshot-only browser agent over the benchmark TSVs; one pass per arm (--gain 0 | 1).

Runs in ~/Downloads/MARCH-Orz/.venv-fara (playwright + chromium + PIL; no mlx). The agent IS the
training one, imported (never copied) from ref/screen_replay.py through ref/muse_agent.py's halo
shim: its SYSTEM_PROMPT (+ GO_BACK_CLAUSE when --allow-go-back, the default), its user-message
format ("Task: ...\nSteps so far:\n...\nNext step JSON:" + one screenshot), its _history_line,
parse_action and _to_pixel ([y,x] on a 0-1000 grid, y first). Requires the halo-private checkout
(--halo) because screen_replay imports halo modules through the shim, as in ref/muse_agent.py.

Per task: open the start URL in Chromium (--headless by default, viewport --viewport 1280x720),
loop up to --max-turns (default 10, the training ENV_MAX_TURNS; live probes may pass more) within
the training episode token budget (--episode-tokens, default 2400: the episode ends when the
budget no longer fits one 400-token turn): screenshot -> training-format message -> POST /act on
model_server -> parse_action -> execute in the browser -> record. A length-cut or empty reply gets
the training recovery nudge (LENGTH_CUTOFF_NUDGE / EMPTY_TURN_NUDGE) as the next user turn and
records no history line, exactly like training; invalid JSON wastes the turn. keyboard_type clicks
the field, select-alls, types and (by default) presses Enter in a submitting field, as training
submissions did (--no-enter measures the difference). Ends on send_msg_to_user, the turn cap, the
token budget, or a CAPTCHA/"unusual traffic" wall (status "captcha" -- never solved or bypassed).
Page-load timeouts and crashes are recorded per task and never abort the run. Resume:
(benchmark, task id) records of the same arm and adapter sha256 already in the output jsonl are
skipped; records of another arm/gain in --out exit at startup.

Safety: the agent never logs in, buys, submits payment or posts content. Navigation to
checkout/payment/login URLs (blocked_url(), main-frame navigations only, path segments matched) is
aborted at the network layer and ends the task as "blocked"; password fields and
credential-looking text are never typed; downloads are denied in the browser context. Tasks that
need login/payment (SKIP_TASK_RES) are marked "skipped"; tasks about a past event (an explicit
past-year date under --fix-dates) are marked "skipped" as "past_event".

  .venv-fara/bin/python live_agent.py --gain 0 --out runs/base.jsonl
  .venv-fara/bin/python live_agent.py --gain 1 --out runs/trained.jsonl
"""
import argparse
import base64
import datetime
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import csv

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.realpath(__file__))
REF = os.path.join(HERE, "ref")
DEFAULT_HALO = os.path.expanduser("~/Downloads/halo-work/halo-private/halo")
DEFAULT_SERVER = "http://127.0.0.1:8321"
JPEG_QUALITY = 90

# Safety guard (finding 5): a main-frame navigation is aborted when the host is a login/checkout/
# pay host or one PATH SEGMENT is a guard word. Query strings and fragments are ignored, so
# "?session=..." or "=auth" never match; a guard-word segment directly after a content segment
# (wikipedia's /wiki/Payment and friends) is an article page, not an app route, and is allowed.
# Every block is printed with its URL (new_context / run_task / execute_action).
GUARD_SEGMENTS = frozenset((
    "login", "logins", "log-in", "log_in", "signin", "sign-in", "sign_in", "signup", "sign-up",
    "sign_up", "register", "registration", "checkout", "payment", "payments", "billing",
    "place-order", "purchase", "paypal", "pay", "auth", "session"))
CONTENT_PARENT_SEGMENTS = frozenset((
    "wiki", "topic", "article", "articles", "blog", "news", "help", "reference", "learn", "tag",
    "tags", "category", "categories", "explore", "definition", "definitions", "q", "question",
    "questions", "story", "stories", "book", "books", "word", "words", "person", "people"))
GUARD_HOST_RE = re.compile(r"^(accounts\.|checkout\.|pay\.|secure\.)|(^|\.)paypal\.com$", re.I)


def blocked_url(url):
    """True when a navigation to `url` must be aborted (login/checkout/payment flow)."""
    try:
        u = urllib.parse.urlsplit(str(url or ""))
    except ValueError:
        return False
    host = (u.hostname or "").lower()
    if not host:
        return False
    if GUARD_HOST_RE.search(host):
        return True
    segs = [s.lower() for s in u.path.split("/") if s]
    for i, seg in enumerate(segs):
        base = seg.rsplit(".", 1)[0] if seg.endswith((".html", ".htm", ".php", ".aspx", ".jsp")) else seg
        if base in GUARD_SEGMENTS and (i == 0 or segs[i - 1] not in CONTENT_PARENT_SEGMENTS):
            return True
    return False


# Finding 3: live outcome -> the EXACT training feedback literals. They are inline strings in
# ref/screen_replay.py (_step_single / ScreenReplayEnvironment._step_graph), so they cannot be
# imported as names; each entry cites its source line and must stay byte-for-byte identical. The
# length-cut and empty-turn nudges ARE imported (class attributes, see run_task). Deliberate
# divergences with NO training literal (kept as live strings, see the comments at their use sites):
# - goto: no graph state has a goto transition, so goto ALWAYS failed in training with
#   NOTE["no_transition"]; live honours it because live tasks may need direct navigation.
# - keyboard_press: no graph transition either; live presses the key and reports the training
#   no-transition literal (the screenshot shows the real page either way).
NOTE = {
    "invalid_json": "Reply was not valid action JSON; page unchanged.",                         # _step_single
    "click_bad_coords": "Invalid click coordinates; page unchanged.",                          # _step_graph
    "click_navigated": "Clicked element; navigated to next page.",                            # _step_graph
    "click_outside": "Clicked outside any captured link; page unchanged.",                    # _step_graph
    "click_input": "Focused input field; page unchanged.",                                    # _step_graph
    "bad_scroll_dir": "Invalid scroll direction; page unchanged.",                            # _step_graph
    "scroll": "Scrolled {direction}.",                                                        # _step_graph
    "cannot_scroll": "Cannot scroll {direction}; page unchanged.",                             # _step_graph
    "type_bad_coords": "Invalid keyboard_type coordinates; page unchanged.",                  # _step_graph
    "type_not_input": "Point did not hit an input field; page unchanged.",                     # _step_graph
    "type_submitted": "Submitted search query; results loaded.",                               # _step_graph
    "type_no_match": "Typed query did not match any captured search result; page unchanged.",  # _step_graph
    "no_transition": "Action {name!r} has no captured transition; page unchanged.",             # _step_graph
}

# Fix 2: a CAPTCHA / "unusual traffic" wall (Google's /sorry interstitial and friends) is NEVER
# solved or bypassed -- detection ends the task with status "captcha" and summarize.py excludes
# such tasks from both arms' rates and from the paired comparison. URL marker: Google's
# sorry page; text markers: the wall's own words in the page's VISIBLE text (inner_text, so
# scripts and hidden elements never match). The text check runs on every site, so a page that
# legitimately shows one of these phrases (a visible captcha widget) also ends as "captcha";
# every stop is printed with its URL for auditing, and the exclusion is symmetric.
CAPTCHA_URL_MARKER = "google.com/sorry"
CAPTCHA_TEXT_RES = (re.compile(r"unusual traffic", re.I),
                    re.compile(r"captcha", re.I),
                    # Cloudflare / similar interstitials (were missed: Muse kept clicking on them)
                    re.compile(r"verify you are human|verifying you are human|performing security verification|"
                               r"just a moment\.\.\.|checking if the site connection is secure|"
                               r"checking your browser before|press (&|and) hold|are you a robot|"
                               r"needs to review the security of your connection", re.I),
                    re.compile(r"not a robot", re.I))

# Text the agent must never type (credential shapes, card numbers). The password-FIELD check in
# execute_action is the main login guard; these catch the explicit cases.
CREDENTIAL_TEXT_RE = re.compile(r"\b(pass(word|phrase)?|pwd|secret|api[-_ ]?key|token)\b\s*[:=]", re.I)
CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")

# Tasks that need an account or a payment are skipped (recorded with the matched reason, so the
# list is auditable). "without login" style negations and calculation-only "loan payment" tasks
# are deliberately NOT skipped -- see NOTES.md.
SKIP_TASK_RES = [
    ("login", re.compile(r"(?<!without )(?<!no )(?<!not )\b(log ?in|log ?into|sign ?in|sign[- ]?up|register)\b", re.I)),
    ("payment", re.compile(r"\b(purchase|purchasing|buy|buying|bought|checkout|subscribe|subscription|"
                           r"donate|donation|bid|gift ?card)\b", re.I)),
    ("pay", re.compile(r"\bpay(ing|ment)?\b", re.I)),
    ("order", re.compile(r"\bplace (an?|the|my) order\b|\border\b.*\b(pizza|food|meal|delivery|takeout)\b", re.I)),
    ("post", re.compile(r"\b(post|publish|tweet|upload|share)\b\s+(a|an|the|my|this|it)\b|\bpost\b.*\bcomment\b", re.I)),
    ("save-to-list", re.compile(r"\bsave\b.*\b(result|list|cart|watch ?list|wish ?list|favorite|later)\b", re.I)),
]
SKIP_PAY_EXEMPT_RE = re.compile(r"\b(loan|estimate|estimated|calculate|monthly|payment amount)\b", re.I)

KEY_MAP = {"enter": "Enter", "return": "Enter", "tab": "Tab", "escape": "Escape", "esc": "Escape",
           "backspace": "Backspace", "delete": "Delete", "space": " ", "arrowup": "ArrowUp", "up": "ArrowUp",
           "arrowdown": "ArrowDown", "down": "ArrowDown", "arrowleft": "ArrowLeft", "left": "ArrowLeft",
           "arrowright": "ArrowRight", "right": "ArrowRight", "home": "Home", "end": "End",
           "pageup": "PageUp", "pagedown": "PageDown"}


class StopRun(Exception):
    """The model server is gone or out of memory: stop the pass, resume later."""


class ModelError(Exception):
    """A failed /act call for this task only; recorded and the run continues."""


# ---------------------------------------------------------------- training env (imported, not copied)
def load_env(halo_dir):
    """ref/muse_agent.py's halo shim over ref/screen_replay.py; muse_agent.REF is patched because
    muse_agent.py sits inside ref/ in this repo (it computes <its own dir>/ref there). Also imports
    ref/run_heldout_local for the training limits (MAX_TOKENS / EPISODE_TOKENS / ENV_MAX_TURNS,
    finding 6) -- imported, never copied; its heavy imports are lazy."""
    if not os.path.isdir(halo_dir):
        sys.exit(f"halo not found at {halo_dir} (the env shim needs halo-private; see --halo)")
    sys.path.insert(0, REF)
    import muse_agent as M
    M.REF = REF
    import run_heldout_local as H
    return M, M.load_env_module(halo_dir), H


# ---------------------------------------------------------------- task loading
MONTH_NAMES = ["", "January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]
MONTH_NUM = {m[:3].lower(): i for i, m in enumerate(MONTH_NAMES) if i}
MONTH_RE = r"(?:January|February|March|April|May|June|July|August|September|October|November|December|" \
           r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\.?"
DATE_MD = re.compile(r"\b(" + MONTH_RE + r")\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{4}))?\b", re.I)
DATE_DM = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + MONTH_RE + r")\.?(?:\s*,?\s*(\d{4}))?\b", re.I)


def _mk_date(day, month, year, today):
    try:
        return datetime.date(int(year) if year else today.year, MONTH_NUM[month[:3].lower()], int(day))
    except (KeyError, ValueError):
        return None


def fix_dates(text, today):
    """Move every past date forward by ONE common whole-week offset (finding 1), so date-to-date
    gaps survive exactly ('depart Jan 19 / return Jan 26' stays one week apart, on the original
    weekdays): all stale dates shift by the same whole number of weeks, landing the earliest one
    4-5 weeks out. Dates already in the future stay untouched. A date with an EXPLICIT past year
    pins a historical fact ('the NBA games played on December 25, 2025'), so such tasks are NOT
    rewritten: fix_dates flags them and load_tasks skips them as "past_event".
    Returns (new_text, changes, past_event) where changes are '"old" -> "new"' strings.
    """
    found = []
    for m in DATE_MD.finditer(text):
        found.append((m.span(), _mk_date(m.group(2), m.group(1), m.group(3), today), bool(m.group(3)), m.group(0)))
    for m in DATE_DM.finditer(text):
        found.append((m.span(), _mk_date(m.group(1), m.group(2), m.group(3), today), bool(m.group(3)), m.group(0)))
    dated = [f for f in found if f[1] is not None]
    if any(f[2] and f[1] < today for f in dated):
        return text, [], True
    stale = sorted((f for f in dated if f[1] < today), key=lambda f: f[0][0])
    if not stale:
        return text, [], False
    earliest = min(f[1] for f in stale)
    delta_days = (today + datetime.timedelta(days=28) - earliest).days
    offset = datetime.timedelta(weeks=(delta_days + 6) // 7)  # ceil to whole weeks: 4-5 weeks out
    out, changes, last = [], [], 0
    for (start, end), d, had_year, raw in stale:
        new = d + offset
        repl = f"{MONTH_NAMES[new.month]} {new.day}" + (f", {new.year}" if had_year else "")
        out.append(text[last:start])
        out.append(repl)
        last = end
        changes.append(f'"{raw}" -> "{repl}"')
    out.append(text[last:])
    return "".join(out), changes, False


def skip_reason(task_text):
    for name, rx in SKIP_TASK_RES:
        if rx.search(task_text):
            if name == "pay" and SKIP_PAY_EXEMPT_RE.search(task_text):
                continue  # "car loan payment amount" etc. is a calculation, not a payment
            return name
    return None


HINTS = {}


def load_tasks(args):
    if getattr(args, "hints", None):
        HINTS.update(json.load(open(args.hints)))
    tasks = []
    for path in args.tasks:
        benchmark = os.path.splitext(os.path.basename(path))[0]
        with open(path, newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if not (row.get("id") and row.get("site") and row.get("task")):
                    print(f"  skipping a malformed row in {os.path.basename(path)}: {row}", flush=True)
                    continue
                row["benchmark"] = benchmark
                tasks.append(dict(row))
    if not tasks:
        sys.exit("no tasks loaded")
    today = datetime.date.today()
    seen = set()
    for t in tasks:
        if (t["benchmark"], t["id"]) in seen:
            sys.exit(f"duplicate task id {t['benchmark']}:{t['id']}")
        seen.add((t["benchmark"], t["id"]))
        t["fixes"] = []
        t["task_run"] = t["task"]
        t["past_event"] = False
        if args.fix_dates:
            t["task_run"], t["fixes"], t["past_event"] = fix_dates(t["task"], today)
            for ch in t["fixes"]:
                print(f"  date fix {t['id']}: {ch}", flush=True)
            if t["past_event"]:
                print(f"  past event, skipped by --fix-dates: {t['id']}: {t['task'][:90]}", flush=True)
        if getattr(args, "hints", None):
            h = HINTS.get(t["id"])
            if h:
                t["task_run"] = t["task_run"] + "\n\n" + h
        t["skip_reason"] = None
        if not args.no_skip:
            t["skip_reason"] = "past_event" if t["past_event"] else skip_reason(t["task_run"])
        t["host"] = re.sub(r"^www\.", "", t["site"].split("/")[2] if "://" in t["site"] else t["site"])
    return tasks


# ---------------------------------------------------------------- model server client
def server_identity(args):
    """The run identity from GET /health (finding 11): which adapter (path + sha256 of its
    adapter_model.safetensors + size/mtime), model dir and soft-token/max-token values served this
    pass. Copied into every record and the judge cache key, so a restarted server with a different
    checkpoint can never be mistaken for the same arm."""
    try:
        with urllib.request.urlopen(args.server.rstrip("/") + "/health", timeout=30) as r:
            h = json.loads(r.read())
    except Exception as e:
        sys.exit(f"model server not reachable at {args.server}/health ({type(e).__name__}: {e}); "
                 "start model_server.py first")
    need = ("adapter", "adapter_sha256", "adapter_size", "adapter_mtime", "model",
            "soft_tokens", "max_tokens")
    missing = [k for k in need if k not in h]
    if missing:
        sys.exit(f"/health lacks {missing}; the model server is an older build -- restart it from "
                 "this directory (finding 11)")
    return {k: h[k] for k in need}


def act(args, convo, shot_bytes, gain):
    """POST the training-format view to /act. The view = the conversation with the screenshot
    appended to the last user turn only (training max_view_images=1). Retries a 5xx once."""
    messages = [dict(m) for m in convo]
    for m in reversed(messages):
        if m["role"] == "user":
            m["content"] = list(m["content"]) + [{"type": "image"}]
            break
    body = json.dumps({"messages": messages,
                       "image_b64": base64.b64encode(shot_bytes).decode(),
                       "gain": gain}).encode()
    last_err = None
    for attempt in (1, 2):
        req = urllib.request.Request(args.server.rstrip("/") + "/act", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=args.act_timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode()[:300]
            if e.code == 503 and "memory_stop" in detail:
                raise StopRun("model server low on memory: " + detail)
            last_err = f"HTTP {e.code}: {detail}"
            if e.code >= 500 and attempt == 1:
                time.sleep(5)
                continue
            raise ModelError(last_err)
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt == 1:
                time.sleep(5)
                continue
            raise StopRun("model server unreachable: " + last_err)
    raise ModelError(last_err or "unreachable")


# ---------------------------------------------------------------- browser helpers
def crashed(e):
    return "crashed" in str(e).lower() or "target closed" in str(e).lower() or "browser has been closed" in str(e).lower()


def settle(page, ms=1500):
    try:
        page.wait_for_load_state("domcontentloaded", timeout=8000)
    except Exception:
        pass
    try:
        page.wait_for_load_state("networkidle", timeout=3000)
    except Exception:
        pass
    try:
        page.wait_for_timeout(ms)
    except Exception:
        pass


def safe_url(page):
    try:
        return page.url
    except Exception:
        return "?"


TRACKING_PARAMS = ("gclid", "fbclid")  # utm_* handled by prefix


def clean_url(url):
    """The visited-URL key: tracking params (utm_*, gclid, fbclid) removed, everything else
    (path, other query params, fragment) kept. None when the URL is not a real page URL
    (safe_url's '?' placeholder included)."""
    try:
        u = urllib.parse.urlsplit(str(url or ""))
    except ValueError:
        return None
    if not (u.scheme and u.netloc):
        return None
    q = [(k, v) for k, v in urllib.parse.parse_qsl(u.query, keep_blank_values=True)
         if not k.lower().startswith("utm_") and k.lower() not in TRACKING_PARAMS]
    return urllib.parse.urlunsplit((u.scheme, u.netloc, u.path, urllib.parse.urlencode(q), u.fragment))


def visited_urls(per_turn, final_url):
    """Distinct page URLs in order (goal-page harvest): url_after of every turn plus the final
    page, tracking params removed, de-duplicated keeping first occurrence."""
    out, seen = [], set()
    for u in [t.get("url_after") for t in (per_turn or [])] + [final_url]:
        c = clean_url(u)
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def captcha_hit(page):
    """Fix 2: True when the current page is a CAPTCHA / "unusual traffic" wall (URL marker or
    visible page text). The caller stops the task with status "captcha" -- a CAPTCHA is never
    solved or bypassed. Read failures count as no captcha."""
    if CAPTCHA_URL_MARKER in safe_url(page).lower():
        return True
    try:
        body = page.inner_text("body", timeout=2000).lower()
    except Exception:
        return False
    return any(rx.search(body) for rx in CAPTCHA_TEXT_RES)


def element_at(page, x, y):
    """{tag, text, type, submits} of the topmost element at a viewport point (click labels, the
    password-field check of finding 13, and whether keyboard_type's Enter would submit, finding 2);
    None when the read fails."""
    try:
        return page.evaluate(
            "([x, y]) => { const e = document.elementFromPoint(x, y); if (!e) return null;"
            " const t = (e.innerText || e.value || e.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim();"
            " const ty = (e.getAttribute('type') || '').toLowerCase();"
            " const submits = !!(e.form || (e.closest && (e.closest('form') || e.closest('[role=\"searchbox\"]')))"
            " || ty === 'search' || e.getAttribute('role') === 'searchbox');"
            " return {tag: e.tagName, text: t.slice(0, 60), type: ty, submits: submits}; }",
            [round(x), round(y)])
    except Exception:
        return None


def element_at_point(page, x, y):
    """{tag, text, href} of the topmost element at a viewport point for the per-turn record
    (goal-page harvest): the tag, <= 80 chars of its visible text, and the href of the closest
    <a> ancestor, if any; None when the read fails. Evaluated BEFORE the action runs."""
    try:
        return page.evaluate(
            "([x, y]) => { const e = document.elementFromPoint(x, y); if (!e) return null;"
            " const t = (e.innerText || e.value || e.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim();"
            " const a = e.closest && e.closest('a');"
            " return {tag: e.tagName, text: t.slice(0, 80), href: a ? a.href : null}; }",
            [round(x), round(y)])
    except Exception:
        return None


def active_element(page):
    try:
        return page.evaluate(
            "() => { const e = document.activeElement; if (!e) return null;"
            " const ty = (e.getAttribute('type') || '').toLowerCase();"
            " const submits = !!(e.form || (e.closest && (e.closest('form') || e.closest('[role=\"searchbox\"]')))"
            " || ty === 'search' || e.getAttribute('role') === 'searchbox');"
            " return {tag: e.tagName, type: ty, submits: submits}; }")
    except Exception:
        return None


def follow_new_tab(ctx, page, n_before):
    """Track popup/new-tab clicks like ref/agent_loop_V1.12.py: follow the first new page."""
    new = list(ctx.pages)[n_before:]
    if not new:
        return page
    page = new[0]
    try:
        page.bring_to_front()
        page.wait_for_load_state("domcontentloaded", timeout=5000)
    except Exception:
        pass
    return page

_ENGINES = {"google": ("/", "/search", "/webhp"), "bing.com": ("/", "/search"), "duckduckgo.com": ("/", "/html", "/lite"),
            "search.brave.com": ("/", "/search"), "search.yahoo.com": ("/", "/search")}


def search_redirect(url, proxy):
    """Where a page load of a search engine's home/results page goes instead (local serp.py, Tavily-backed), or None."""
    from urllib.parse import urlsplit, parse_qs, quote
    parts = urlsplit(url); host = (parts.hostname or "").lower()
    for eng, paths in _ENGINES.items():
        if (host == eng or host.endswith("." + eng) or (eng == "google" and re.match(r"(www\.)?google\.[a-z.]+$", host))) and parts.path in paths:
            q = (parse_qs(parts.query).get("q") or parse_qs(parts.query).get("p") or [""])[0]
            return proxy.rstrip("/") + ("/search?q=" + quote(q) if q else "/")
    return None


class _PageScope:
    """Stands in for a Playwright BrowserContext when --profile-dir is used: one task = one page (plus its route guard) inside the shared persistent
    context; close() removes the guard and closes the task's pages, never the profile."""

    def __init__(self, ctx, keep):
        self.ctx, self.keep, self.routes = ctx, keep, []

    def route(self, pattern, handler):
        self.ctx.route(pattern, handler)
        self.routes.append((pattern, handler))

    @property
    def pages(self):  # the task's own tabs (the profile's spare first page is not counted)
        return [pg for pg in self.ctx.pages if pg is not self.keep]

    def new_page(self):
        return self.ctx.new_page()

    def close(self):
        for pattern, handler in self.routes:
            try:
                self.ctx.unroute(pattern, handler)
            except Exception:
                pass
        for pg in list(self.ctx.pages):
            if pg is not self.keep:
                try:
                    pg.close()
                except Exception:
                    pass


class _SharedProfile:
    """The browser object for --profile-dir: ONE persistent Chromium profile (cookies/storage/cache survive across the tasks of this worker)."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.keep = ctx.pages[0] if ctx.pages else ctx.new_page()

    def new_context(self, **kw):
        return _PageScope(self.ctx, self.keep)

    def close(self):
        self.ctx.close()


def new_context(args, browser, task_id=""):
    ctx = browser.new_context(viewport={"width": args.width, "height": args.height},
                               device_scale_factor=1, accept_downloads=False)
    blocked = {"url": None}

    def guard(route):
        # Finding 5: main-frame navigations only (an ad iframe hitting .../login must not mark the
        # whole task blocked), path segments only (query strings never match), and every block is
        # printed with its URL. Non-navigation requests continue immediately.
        req = route.request
        if getattr(args, "search_proxy", "") and req.resource_type == "document":
            go = search_redirect(req.url, args.search_proxy)
            if go:
                try:
                    return route.fulfill(status=302, headers={"Location": go})
                except Exception:
                    return
        try:
            if req.is_navigation_request():
                frame = req.frame
                if frame is not None and frame.parent_frame is None and blocked_url(req.url):
                    blocked["url"] = req.url
                    print(f"BLOCK {task_id}: {req.url[:160]}", flush=True)
                    return route.abort()
        except Exception:
            pass
        try:
            route.continue_()
        except Exception:
            pass

    ctx.route("**/*", guard)
    page = ctx.new_page()
    page.set_default_timeout(30000)
    return ctx, page, blocked


def save_shot(args, task_id, step, data):
    d = os.path.join(args.shots_root, args.arm, task_id.replace(":", "_"))
    os.makedirs(d, exist_ok=True)
    name = (f"{step:03d}.jpg" if isinstance(step, int) else f"{step}.jpg")
    with open(os.path.join(d, name), "wb") as f:
        f.write(data)
    return os.path.join(args.arm, task_id.replace(":", "_"), name)  # relative to --shots-root


# ---------------------------------------------------------------- action execution
def execute_action(S, page, ctx, action, blocked, args):
    """Run one parsed action in the browser. Returns (page, note, submitted, error_kind);
    error_kind is None or 'crash'. Sets blocked['url'] on a safety stop. Every note is the exact
    training literal from NOTE (finding 3) unless a comment says otherwise."""
    W, H = args.width, args.height
    name = "scroll" if action.get("name") == "scroll_at" else action.get("name")
    url_before = safe_url(page)
    n_before = len(ctx.pages)
    try:
        if name == "click":
            px_py = S._to_pixel(action.get("point"), W, H)
            if px_py is None:
                return page, NOTE["click_bad_coords"], False, None
            page.mouse.click(px_py[0], px_py[1])
            settle(page, 2000)
            page = follow_new_tab(ctx, page, n_before)
            if safe_url(page) != url_before:
                return page, NOTE["click_navigated"], False, None
            el = element_at(page, px_py[0], px_py[1]) or {}
            if (el.get("tag") or "").upper() in ("INPUT", "TEXTAREA"):
                return page, NOTE["click_input"], False, None
            return page, NOTE["click_outside"], False, None
        if name == "scroll":
            d = action.get("direction")
            if d not in S.SCROLL_DIRECTIONS:
                return page, NOTE["bad_scroll_dir"], False, None
            try:
                y0 = page.evaluate("() => window.scrollY")
            except Exception:
                y0 = None
            page.keyboard.press("PageDown" if d == "down" else "PageUp")
            settle(page, 1500)
            try:
                y1 = page.evaluate("() => window.scrollY")
            except Exception:
                y1 = None
            scrolled = y0 is not None and y1 is not None and y1 != y0
            return page, (NOTE["scroll"] if scrolled else NOTE["cannot_scroll"]).format(direction=d), False, None
        if name == "keyboard_type":
            px_py = S._to_pixel(action.get("point"), W, H)
            if px_py is None:
                return page, NOTE["type_bad_coords"], False, None
            text = str(action.get("text") or "")
            if CREDENTIAL_TEXT_RE.search(text) or CARD_RE.search(text):
                blocked["url"] = "credential-like text: " + text[:40]
                return page, "Refused to type credential-like text; page unchanged.", False, None
            page.mouse.click(px_py[0], px_py[1])
            page.wait_for_timeout(300)
            # Finding 13: check BOTH the element at the point and the focused element -- a click on
            # a wrapper, inside a shadow root or on a page that moves focus hides type=password
            # from document.activeElement alone.
            el, act_el = element_at(page, px_py[0], px_py[1]) or {}, active_element(page) or {}
            if el.get("type") == "password" or act_el.get("type") == "password":
                blocked["url"] = "password field"
                return page, "Refused to type into a password field; page unchanged.", False, None
            if not any((e.get("tag") or "").upper() in ("INPUT", "TEXTAREA") for e in (el, act_el)):
                return page, NOTE["type_not_input"], False, None
            page.keyboard.press("ControlOrMeta+a")  # select-all: replace pre-filled text, never append
            page.keyboard.type(text, delay=30)
            if args.enter and (el.get("submits") or act_el.get("submits")):
                # Finding 2: in training a matched keyboard_type submitted and loaded the results
                # page, so live presses Enter in a submitting field too; --no-enter measures the
                # difference. A non-submitting field, or an Enter that loads nothing, gets the
                # training no-match literal.
                page.keyboard.press("Enter")
                settle(page, 2000)
                page = follow_new_tab(ctx, page, n_before)
                if safe_url(page) != url_before:
                    return page, NOTE["type_submitted"], True, None
                return page, NOTE["type_no_match"], False, None
            settle(page, 1500)
            return page, NOTE["type_no_match"], False, None
        if name == "keyboard_press":
            # Training literal: no graph state has a keyboard_press transition, so the model never
            # saw this action succeed; the screenshot shows the real page (finding 3).
            key = KEY_MAP.get(S._norm_key(action.get("key")))
            if key:
                page.keyboard.press(key)
                settle(page, 2000)
                page = follow_new_tab(ctx, page, n_before)
            return page, NOTE["no_transition"].format(name="keyboard_press"), False, None
        if name == "goto":
            # Deliberate divergence (finding 3): goto ALWAYS failed in training (no graph
            # transition), so there is no training success literal; live honours it because live
            # tasks may need direct navigation.
            url = str(action.get("url") or "")
            if not re.match(r"^https?://", url):
                url = "https://" + url.lstrip()
            if blocked_url(url):
                blocked["url"] = url
                print(f"BLOCK (goto): {url[:160]}", flush=True)
                return page, "Navigation to a blocked URL; page unchanged.", False, None
            if getattr(args, "no_goto", False):
                return page, "Typing addresses is not available here; reach pages by clicking links and buttons.", False, None
            if getattr(args, "no_search_engines", False) and re.search(
                    r"^https?://([^/]*\.)?(google|bing|duckduckgo|yahoo|baidu|yandex)\.[a-z.]+/(search|html|\?q=|web)", url):
                return page, "Search engines are not available here; use the site's own menus, links or search box.", False, None
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=45000)
                try:
                    page.wait_for_load_state("networkidle", timeout=6000)
                except Exception:
                    pass
                page.wait_for_timeout(1000)
                return page, "Navigated to the page.", False, None
            except Exception as e:
                if crashed(e):
                    raise
                return page, "Navigation failed or timed out; page unchanged.", False, None
        if name == "go_back":
            if not args.allow_go_back:
                return page, "Action 'go_back' is not allowed; page unchanged.", False, None
            try:
                page.go_back(wait_until="domcontentloaded", timeout=15000)
            except Exception:
                pass
            settle(page, 1000)
            moved = safe_url(page) != url_before
            return page, ("Went back to the previous page." if moved
                          else "This is the first page; go_back did nothing."), False, None
        return page, NOTE["no_transition"].format(name=name), False, None
    except Exception as e:
        if crashed(e):
            return page, "The page or browser crashed.", False, "crash"
        return page, f"Action failed ({type(e).__name__}); page unchanged.", False, None


# ---------------------------------------------------------------- one task
def click_state_stub(S, page, args, point):
    """The state dict S._history_line expects for a click: a one-box page whose box labels the
    click target, so the history line reads exactly like training ('I clicked "<label>".')."""
    W, H = args.width, args.height
    px_py = S._to_pixel(point, W, H)
    if px_py is None:
        return {"width": W, "height": H, "boxes": []}
    el = element_at(page, px_py[0], px_py[1]) or {}
    return {"width": W, "height": H,
            "boxes": [{"x": px_py[0] - 1, "y": px_py[1] - 1, "w": 2, "h": 2,
                       "text": el.get("text") or "", "next_state": "live", "tag": el.get("tag") or ""}]}


def run_task(args, S, t, browser):
    ident = args.identity
    rec = {"id": t["id"], "benchmark": t["benchmark"], "site": t["site"], "site_name": t.get("host"), "task": t["task"],
           "task_run": t["task_run"], "arm": args.arm, "gain": args.gain,
           "adapter": ident["adapter"], "adapter_sha256": ident["adapter_sha256"],
           "adapter_size": ident["adapter_size"], "adapter_mtime": ident["adapter_mtime"],
           "model": ident["model"], "soft_tokens": ident["soft_tokens"], "max_tokens": ident["max_tokens"],
           "max_turns": args.max_turns, "episode_tokens": args.episode_tokens,
           "date_fixes": t["fixes"], "status": None, "answer": None,
           "history": [], "per_turn": [], "shots": [], "n_invalid": 0, "blocked_url": None,
           "error": None, "final_url": None, "visited": [], "generated_tokens": 0,
           "started": datetime.datetime.now().isoformat(timespec="seconds")}
    if t.get("skip_reason"):
        rec["status"], rec["skip_reason"] = "skipped", t["skip_reason"]
        return rec
    ctx = None
    generated = 0
    t_start = time.time()
    try:
        ctx, page, blocked = new_context(args, browser, t["id"])
        try:
            page.goto(t["site"], wait_until="domcontentloaded", timeout=45000)
        except Exception as e:
            if crashed(e):
                raise
            rec["status"], rec["error"] = "load_error", f"{type(e).__name__}: {str(e)[:160]}"
            return rec
        settle(page, 2000)
        if blocked_url(safe_url(page)):
            rec["status"], rec["blocked_url"] = "blocked", safe_url(page)
            print(f"BLOCK {t['id']}: {safe_url(page)[:160]}", flush=True)
            return rec
        if captcha_hit(page):
            rec["status"] = "captcha"
            print(f"CAPTCHA {t['id']}: {safe_url(page)[:160]}", flush=True)
            return rec
        sys_prompt = S.system_prompt_for({"allow_go_back": args.allow_go_back})
        convo = [{"role": "system", "content": sys_prompt}]
        hist, note = [], None
        known_pages = len(ctx.pages)
        pending_nudge = None
        for step in range(1, args.max_turns + 1):
            if len(ctx.pages) > known_pages:  # a popup landed after the last action
                page = follow_new_tab(ctx, page, known_pages)
                if captcha_hit(page):  # fix 2: a captcha popup ends the task before the next turn
                    rec["status"] = "captcha"
                    print(f"CAPTCHA {t['id']}: {safe_url(page)[:160]}", flush=True)
                    break
            known_pages = len(ctx.pages)
            url_before = safe_url(page)  # per-turn record: the page the model acted on
            shot_bytes = page.screenshot(type="jpeg", quality=JPEG_QUALITY)
            rec["shots"].append(save_shot(args, t["id"], step, shot_bytes))
            if step == 1:
                text = S.format_initial_prompt({"task": t["task_run"], "history": []})
            elif pending_nudge is not None:
                # Finding 4: the training recovery sends the nudge ALONE as the next user turn
                # (ref/screen_replay.py's _recover_length_cutoff / _recover_empty_turn).
                text, pending_nudge = pending_nudge, None
            else:
                hist_block = "\n".join(hist[-S._MAX_HISTORY:]) or "none"
                text = f"Task: {t['task_run']}\nSteps so far:\n{hist_block}\n{note}\nNext step JSON:"
            convo.append({"role": "user", "content": [{"type": "text", "text": text}]})
            res = act(args, convo, shot_bytes, args.gain)
            answer, raw = res.get("answer", ""), res.get("raw", "")
            finish = res.get("finish_reason") or ""
            generated += int(res.get("tokens") or 0)
            convo.append({"role": "assistant", "content": answer})
            cut, empty = finish in ("length", "abort"), not str(answer).strip()
            if cut or empty:
                # Finding 4: a cut or empty reply records NO history line and gets the imported
                # training nudge as the next user turn; the turn is spent, as in training.
                pending_nudge = (S.ScreenReplayEnvironment.LENGTH_CUTOFF_NUDGE if cut
                                 else S.ScreenReplayEnvironment.EMPTY_TURN_NUDGE)
                note = pending_nudge
                rec["per_turn"].append({"step": step, "raw": raw, "answer": answer, "action": None,
                                        "note": note, "url_before": url_before, "url_after": safe_url(page),
                                        "element": None,
                                        "seconds": res.get("seconds"), "finish_reason": finish,
                                        "invalid": False, "recovery": "length" if cut else "empty"})
                if args.episode_tokens - generated < args.max_tokens_per_turn:
                    rec["status"] = "turn_cap"
                    break
                continue
            parsed = S.parse_action(answer)
            invalid = not isinstance(parsed, dict)
            rec["n_invalid"] += int(invalid)
            submitted, err = False, None
            el_info = None
            if invalid:
                note = NOTE["invalid_json"]
                stub = {"width": args.width, "height": args.height, "boxes": []}
            else:
                stub = click_state_stub(S, page, args, parsed.get("point")) \
                    if parsed.get("name") == "click" \
                    else {"width": args.width, "height": args.height, "boxes": []}
                # goal-page harvest: the element at the point BEFORE the action
                if parsed.get("name") in ("click", "keyboard_type"):
                    px_py = S._to_pixel(parsed.get("point"), args.width, args.height)
                    if px_py is not None:
                        el_info = element_at_point(page, px_py[0], px_py[1])
                page, note, submitted, err = execute_action(S, page, ctx, parsed, blocked, args)
                known_pages = len(ctx.pages)
            hist.append(S._history_line(step, None if invalid else parsed, stub,
                                        submitted=submitted and parsed.get("name") == "keyboard_type"))
            rec["per_turn"].append({"step": step, "raw": raw, "answer": answer, "action": parsed,
                                    "note": note, "url_before": url_before, "url_after": safe_url(page),
                                    "element": el_info,
                                    "seconds": res.get("seconds"), "finish_reason": res.get("finish_reason"),
                                    "invalid": invalid})
            rec["history"] = list(hist)
            if isinstance(parsed, dict) and parsed.get("name") == "send_msg_to_user":
                rec["status"], rec["answer"] = "done", str(parsed.get("text") or "")
                break
            if blocked.get("url"):
                rec["status"], rec["blocked_url"] = "blocked", blocked["url"]
                print(f"BLOCK {t['id']}: {blocked['url'][:160]}", flush=True)
                break
            if err == "crash":
                rec["status"] = "crash"
                break
            if blocked_url(safe_url(page)):
                rec["status"], rec["blocked_url"] = "blocked", safe_url(page)
                print(f"BLOCK {t['id']}: {safe_url(page)[:160]}", flush=True)
                break
            if captcha_hit(page):  # fix 2: never solved or bypassed; the task ends here
                rec["status"] = "captcha"
                print(f"CAPTCHA {t['id']}: {safe_url(page)[:160]}", flush=True)
                break
            if args.episode_tokens - generated < args.max_tokens_per_turn:
                # Finding 6: the training episode budget (run_heldout_local.play's cap_left) -- the
                # episode ends when the budget no longer fits one 400-token turn.
                rec["status"] = "turn_cap"
                break
        else:
            rec["status"] = "turn_cap"
        rec["final_url"] = safe_url(page)
        try:
            rec["shots"].append(save_shot(args, t["id"], "final", page.screenshot(type="jpeg", quality=JPEG_QUALITY)))
        except Exception:
            pass
    except (StopRun,):
        raise
    except ModelError as e:  # keep the partial trajectory; the run continues with the next task
        rec["status"], rec["error"] = "model_error", str(e)[:200]
    except Exception as e:
        rec["status"] = "crash" if crashed(e) else "error"
        rec["error"] = f"{type(e).__name__}: {str(e)[:160]}"
        if crashed(e) and ctx is not None:
            try:
                ctx.close()
            except Exception:
                pass
            ctx = None
    finally:
        if ctx is not None:
            try:
                ctx.close()
            except Exception:
                pass
    rec["generated_tokens"] = generated
    rec["visited"] = visited_urls(rec.get("per_turn"), rec.get("final_url"))
    rec["seconds"] = round(time.time() - t_start, 1)
    return rec


# ---------------------------------------------------------------- main

# ---------------------------------------------------------------- Firecrawl hosted browser (optional)
_FC = {"id": None, "key": None}


def _fc_key(args):
    k = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not k and os.path.exists(args.firecrawl_key_file):
        k = open(args.firecrawl_key_file).read().strip()
    if not k:
        raise StopRun("--firecrawl needs a key (env FIRECRAWL_API_KEY or --firecrawl-key-file)")
    return k


def _fc_call(method, path, key, body=None):
    req = urllib.request.Request("https://api.firecrawl.dev" + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"firecrawl {method} {path}: HTTP {e.code} {e.read().decode()[:160]}".replace(key, "***"))


def fc_open(args):
    """New Firecrawl session (default settings) -> its CDP URL. The previous session of this pass is closed first."""
    fc_close()
    key = _fc_key(args)
    for attempt in range(10):  # Firecrawl rate-limits session creation (a few per minute): back off and retry on HTTP 429
        try:
            s = _fc_call("POST", "/v2/interact", key, {"ttl": args.firecrawl_ttl, "activityTtl": 900})
            break
        except RuntimeError as e:
            if "HTTP 429" not in str(e) or attempt == 9:
                raise
            m = re.search(r'retry_after_seconds"?\s*:\s*(\d+)', str(e))  # Firecrawl: ~2 session creations per minute on this plan; honour its retry_after
            wait = max(20, int(m.group(1)) + 5) if m else 20
            print(f"firecrawl rate limit on session create (try {attempt + 1}/10), waiting {wait} s", flush=True)
            time.sleep(wait)
    _FC["id"], _FC["key"] = s["id"], key
    return s["cdpUrl"]


def fc_close():
    if _FC["id"]:
        sid, key = _FC["id"], _FC["key"]
        _FC["id"] = None
        try:
            d = _fc_call("DELETE", f"/v2/interact/{sid}", key)
            print(f"firecrawl session closed (credits billed {d.get('creditsBilled')}, {d.get('sessionDurationMs')} ms)", flush=True)
        except Exception as e:
            print(f"firecrawl session close failed: {type(e).__name__}: {str(e)[:120]}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--gain", type=float, required=True, choices=(0.0, 1.0), help="0 = base, 1 = trained")
    p.add_argument("--tasks", nargs="+", default=["data/webvoyager.tsv", "data/online_mind2web.tsv"])
    p.add_argument("--out", default="", help="default: runs/<arm>.jsonl")
    p.add_argument("--shots-root", default="runs/shots", help="screenshots; paths in records are relative to it")
    p.add_argument("--arm", default="", help="default: 'base' for gain 0, 'trained' for gain 1")
    p.add_argument("--server", default=DEFAULT_SERVER)
    p.add_argument("--halo", default=DEFAULT_HALO, help="halo-private/halo path for the env shim")
    p.add_argument("--max-turns", type=int, default=0,
                   help="default: the training turn cap (ENV_MAX_TURNS=10 in ref/run_heldout_local.py); "
                        "live probes may need more, e.g. 15 -- logged in every record (finding 6)")
    p.add_argument("--episode-tokens", type=int, default=0,
                   help="default: the training episode budget (EPISODE_TOKENS=2400 in ref/"
                        "run_heldout_local.py); an episode ends when the budget no longer fits one "
                        "400-token turn (finding 6)")
    p.add_argument("--no-enter", dest="enter", action="store_false", default=True,
                   help="keyboard_type does NOT press Enter in a submitting field (to measure the "
                        "difference; training submissions always loaded the results page -- finding 2)")
    p.add_argument("--viewport", default="1280x720", help="WxH; match the training screenshots (see NOTES.md)")
    p.add_argument("--headed", action="store_true", help="show the browser (default headless)")
    p.add_argument("--chrome", action="store_true", help="drive the installed regular Google Chrome (Playwright channel \"chrome\") instead of Playwright's bundled Chromium")
    p.add_argument("--profile-dir", default="", help="use ONE persistent Chromium profile in this directory for all tasks of this pass (cookies and storage "
                   "carry over between tasks; default: a fresh isolated context per task). Use a separate directory per worker/arm; delete it between runs")
    p.add_argument("--firecrawl", action="store_true",
                   help="use a Firecrawl Browser Sandbox session (default settings, CDP) instead of a local Chromium; one session per pass, "
                        "closed on exit. Key: --firecrawl-key-file or env FIRECRAWL_API_KEY; never printed")
    p.add_argument("--firecrawl-key-file", default=os.path.expanduser("~/.config/firecrawl/key"))
    p.add_argument("--firecrawl-ttl", type=int, default=3300, help="session lifetime in seconds (API maximum 3600)")
    p.add_argument("--allow-go-back", dest="allow_go_back", action="store_true", default=True,
                   help="SYSTEM_PROMPT + GO_BACK_CLAUSE, as the training config (default)")
    p.add_argument("--no-allow-go-back", dest="allow_go_back", action="store_false")
    p.add_argument("--search-proxy", default="",
                   help="redirect search-engine pages to a local search page (serp.py, e.g. http://localhost:8765)")
    p.add_argument("--hints", default="", help="json {task id: extra text appended to the task the agent sees}")
    p.add_argument("--no-goto", action="store_true", help="refuse every goto action (clicks only)")
    p.add_argument("--no-search-engines", action="store_true",
                   help="refuse goto to web search engines (keeps the agent on the task site)")
    p.add_argument("--fix-dates", action="store_true",
                   help="move ALL past dates ~4-5 weeks ahead by ONE common whole-week offset "
                        "(gaps and weekdays preserved); tasks with an explicit past-year date are "
                        "skipped as past_event")
    p.add_argument("--no-skip", action="store_true", help="run even the login/payment-suspected tasks")
    p.add_argument("--ids", default="", help="comma-separated task ids (default: file order)")
    p.add_argument("--limit", type=int, default=0, help="run at most N pending tasks (0 = all)")
    p.add_argument("--act-timeout", type=int, default=900, help="seconds for one /act call")
    args = p.parse_args()
    args.gain = float(args.gain)
    args.arm = args.arm or ("base" if args.gain == 0.0 else "trained")
    args.out = args.out or os.path.join("runs", f"{args.arm}.jsonl")
    try:
        args.width, args.height = (int(x) for x in args.viewport.lower().split("x"))
    except ValueError:
        sys.exit(f"bad --viewport {args.viewport!r}, expected WxH like 1280x720")

    _, S, H = load_env(args.halo)
    if not args.max_turns:
        args.max_turns = H.ENV_MAX_TURNS
    if not args.episode_tokens:
        args.episode_tokens = H.EPISODE_TOKENS
    args.max_tokens_per_turn = H.MAX_TOKENS
    args.identity = server_identity(args)
    print(f"env imported from ref/screen_replay.py (parse_action, SYSTEM_PROMPT, _history_line, _to_pixel); "
          f"system prompt {'with' if args.allow_go_back else 'without'} GO_BACK_CLAUSE", flush=True)
    print(f"training limits (ref/run_heldout_local.py): max_turns {args.max_turns}, episode budget "
          f"{args.episode_tokens} tokens, {args.max_tokens_per_turn} per turn; "
          f"keyboard_type {'presses Enter' if args.enter else 'does NOT press Enter (--no-enter)'}",
          flush=True)
    print(f"server identity: adapter {args.identity['adapter']} "
          f"(adapter_model.safetensors sha256 {args.identity['adapter_sha256'][:16]}..., "
          f"{args.identity['adapter_size']} bytes) on model {args.identity['model']}", flush=True)
    tasks = load_tasks(args)
    if args.ids:
        want = {x.strip() for x in args.ids.split(",") if x.strip()}
        missing = want - {t["id"] for t in tasks}
        if missing:
            sys.exit(f"ids not in the task files: {', '.join(sorted(missing))}")
        tasks = [t for t in tasks if t["id"] in want]
    skipped = [t["id"] for t in tasks if t.get("skip_reason")]
    if skipped:
        print(f"skip-listed ({len(skipped)}): " + ", ".join(skipped), flush=True)

    done, stale_adapter = set(), 0
    if os.path.exists(args.out):
        for line in open(args.out):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Finding 7: never mix arms in one output file; every existing record must match this pass.
            try:
                g = float(r.get("gain"))
            except (TypeError, ValueError):
                g = None
            if r.get("arm") != args.arm or g != args.gain:
                sys.exit(f"{args.out} already holds a record for arm {r.get('arm')!r} gain {r.get('gain')} "
                         f"({r.get('benchmark')}:{r.get('id')}); refusing to mix arms in one output file")
            # Findings 7/9/11: resume keys on (benchmark, task id, arm, adapter sha256) -- records
            # made with a different adapter are re-run, never silently reused.
            if r.get("adapter_sha256") != args.identity["adapter_sha256"]:
                stale_adapter += 1
                continue
            done.add((r.get("benchmark"), r.get("id")))
    if stale_adapter:
        print(f"{stale_adapter} existing record(s) were made with a different adapter sha256; "
              "those tasks are re-run", flush=True)
    pending = [t for t in tasks if (t["benchmark"], t["id"]) not in done]
    if args.limit:
        pending = pending[:args.limit]
    print(f"{len(tasks)} tasks | {len(done)} already in {args.out} | running {len(pending)} | "
          f"arm {args.arm} (gain {args.gain}, adapter sha {args.identity['adapter_sha256'][:16]}) | "
          f"server {args.server} | viewport {args.width}x{args.height}", flush=True)
    if not pending:
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    started = time.time()

    def t_row(args, t):
        """The identity fields every result row carries (findings 7/9/11), for the minimal
        records built in main's exception handlers."""
        i = args.identity
        return {"id": t["id"], "benchmark": t["benchmark"], "site": t["site"],
                "site_name": t.get("host"), "task": t["task"], "task_run": t["task_run"],
                "arm": args.arm, "gain": args.gain, "adapter": i["adapter"],
                "adapter_sha256": i["adapter_sha256"], "max_turns": args.max_turns,
                "episode_tokens": args.episode_tokens}

    def launch_browser():
        """Finding 12: a failed Chromium launch is retried 3x with backoff inside the pass instead
        of killing it; after that the run stops cleanly and resume picks up."""
        last = None
        for attempt in (1, 2, 3):
            try:
                if args.firecrawl:
                    return pw.chromium.connect_over_cdp(fc_open(args))
                if args.profile_dir:
                    os.makedirs(args.profile_dir, exist_ok=True)
                    return _SharedProfile(pw.chromium.launch_persistent_context(
                        args.profile_dir, headless=not args.headed, **({"channel": "chrome"} if args.chrome else {}), viewport={"width": args.width, "height": args.height},
                        device_scale_factor=1, accept_downloads=False,
                        args=[f"--window-size={args.width},{args.height}", "--disable-infobars", "--force-device-scale-factor=1"]))
                return pw.chromium.launch(
                    headless=not args.headed, **({"channel": "chrome"} if args.chrome else {}),
                    args=[f"--window-size={args.width},{args.height}", "--disable-infobars",
                          "--force-device-scale-factor=1"])
            except Exception as e:
                last = e
                print(f"chromium launch failed (attempt {attempt}/3): {e}", flush=True)
                time.sleep(5 * attempt)
        raise StopRun(f"chromium would not launch after 3 attempts: {last}")

    if args.firecrawl:
        import atexit, signal
        atexit.register(fc_close)
        signal.signal(signal.SIGTERM, lambda *_: (fc_close(), sys.exit(143)))
    with sync_playwright() as pw:
        browser = None
        for k, t in enumerate(pending, 1):
            if browser is None:
                try:
                    browser = launch_browser()
                except StopRun as e:
                    print(f"STOP: {e}; rerun this command to resume", flush=True)
                    return
            try:
                rec = run_task(args, S, t, browser)
            except StopRun as e:
                print(f"STOP at {t['id']}: {e}; rerun this command to resume", flush=True)
                return
            except ModelError as e:
                rec = {**t_row(args, t), "status": "model_error", "error": str(e)[:200]}
            except Exception as e:  # browser gone etc.: record, relaunch, keep going
                rec = {**t_row(args, t), "status": "crash" if crashed(e) else "error",
                       "error": f"{type(e).__name__}: {str(e)[:160]}"}
                try:
                    browser.close()
                except Exception:
                    pass
                browser = None
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{k}/{len(pending)}] {t['id']} [{rec['status']}] turns {len(rec.get('per_turn', []))}/"
                  f"{args.max_turns} invalid {rec.get('n_invalid', 0)}"
                  + (f" blocked {rec.get('blocked_url', '')[:60]}" if rec.get("status") == "blocked" else "")
                  + f" {rec.get('seconds', 0)}s elapsed {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
