"""Which captured pages complete a task? Muse Ember looks at every captured page of the task's site (up to 3 scroll
slices) and says whether a person ending there has done the task. Key read in-process, never printed.
    python3 -I goal_judge.py <folder with picked.jsonl, graph.json, img/> [--workers 6] [--max-calls N]
                             [--strict] [--slices 3]
Writes <folder>/goal_judge.jsonl (resume-safe): {sample_id, page, url, complete, why}; the row format is
stable -- complete can be true, false or null (null = unreadable/failed call, never treated as a no), and
failed calls add an "error" field so the build can tell "not judged" from "judged false" (it refuses on
unjudged pages unless told otherwise). --strict asks a second, adversarially-worded question for every
page the first pass called complete and keeps the page only if both say yes (~one extra call per
confirmed page; the judge is free). Cost: one call per (task, page of its site) -- at 600 tasks on ~150
sites that is roughly 10k-25k calls, 3-4x the label pass; jobs are interleaved round-robin over tasks so
a --max-calls cut spreads over all tasks instead of leaving whole sites unjudged. Used at build time
only (no API call during training)."""
import argparse, base64, io, json, os, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

try:
    from PIL import Image
except ImportError:  # fail fast: python3 -I may not see PIL; use the venv python that has it
    sys.exit("goal_judge.py needs PIL (for the page screenshots); run it with a python that has PIL "
             "(e.g. the halo venv), not a bare python3 -I")

URL = "https://api.meta.ai/v1/chat/completions"
MODEL = "muse-ember-1.1"
ASK = """A person was given this web task:

{task}

Below are screenshots (top to bottom) of ONE web page, address: {url}
The person ended up on this page. Did they finish the task? Answer yes if this page shows what the task asks for
(the page, item, result list or content requested, with the requested filters or search applied where the task
needs them). Scrolling within this page to read more is fine. Dates and time words in the task ("recent", "this
week") cannot be checked and are ignored. Answer no for a different item, a general listing or home page, a search
box without the requested results, a sign-in or consent wall, an error page, or a page that only leads toward the
answer. If the screenshots are unreadable, answer null.

Answer with ONLY this JSON object: {{"complete": true|false|null, "why": "<at most 15 words>"}}"""
ASK2 = """A person was given this web task:

{task}

A first judge said the page below SATISFIES it. Check the page strictly and look for reasons it does NOT:
an item that is about the topic but violates the task's stated conditions (time window or date range, filters,
quantities), an outdated or upcoming item, results that are only partial, a listing instead of the requested
content, or a page that only links toward the answer. Today is {today}; apply the task's own date words
("recent", "within the last month") against today. Answer false if any condition fails, true only if the page
clearly meets every stated condition, null if the screenshots are unreadable.

Page address: {url}. Answer with ONLY this JSON object: {{"complete": true|false|null, "why": "<at most 15 words>"}}"""


def jpeg(path, width=1280):
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def call(key, text, images):
    content = [dict(type="text", text=text)] + [
        dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + b)) for b in images]
    body = dict(model=MODEL, max_completion_tokens=16000, reasoning_effort="low",
                messages=[dict(role="user", content=content)])
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "eval-client/1.0"})
    err = ""
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                return json.load(r), None
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read().decode()[:200]}".replace(key, "***")
            if e.code not in (429, 500, 502, 503, 529):
                return None, err
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            err = type(e).__name__
        time.sleep(10 * (attempt + 1))
    return None, err


def host_of(key):
    return key.split("/")[0].split("?")[0].lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-calls", type=int, default=0)
    ap.add_argument("--slices", type=int, default=3)
    ap.add_argument("--strict", action="store_true",
                    help="re-ask every page the first pass called complete, with adversarial wording; "
                         "keep it only if both passes say yes")
    a = ap.parse_args()
    D = os.path.expanduser(a.folder)
    key = open(os.path.expanduser("~/.config/meta/key")).read().strip()
    g = json.load(open(f"{D}/graph.json"))
    pages = g["pages"]
    by_page = {}
    for sid, s in g["states"].items():
        by_page.setdefault(s["page"], []).append((s["k"], s))
    tasks = [json.loads(x) for x in open(f"{D}/picked.jsonl")]
    out = f"{D}/goal_judge.jsonl"
    last = {}
    if os.path.exists(out):
        for r in map(json.loads, open(out)):
            last[(r["sample_id"], r["page"])] = r  # appended chronologically: the last row wins
    # a strict run re-judges pages a previous run confirmed (a fresh pass-1 + adversarial pass-2 row is
    # appended and wins); every other page with a row is done
    done = {k for k, r in last.items() if not (a.strict and r.get("complete"))}
    today = time.strftime("%Y-%m-%d", time.gmtime())
    jobs = []
    for t in tasks:
        site = (t.get("site") or t.get("host") or "").lower()
        want = {addr for addr in pages
                if (lambda h: h == site or h.endswith("." + site))(host_of(addr))}
        for k, _ in t["addrs"]:  # the task's own path addresses, whatever host they are on
            if k in pages:
                want.add(k)
        for addr in sorted(want):
            if (t["sample_id"], addr) not in done:
                jobs.append((t, addr, pages[addr]))
    per_task = {}
    for job in jobs:
        per_task.setdefault(job[0]["sample_id"], []).append(job)
    queues = [list(v) for _, v in sorted(per_task.items())]
    jobs = []
    while any(queues):
        for q in queues:
            if q:
                jobs.append(q.pop(0))
    if a.max_calls:
        jobs = jobs[: a.max_calls]
    print(f"{len(jobs)} pages to judge ({len(done)} already done)", flush=True)
    lock, stats = threading.Lock(), dict(ok=0, fail=0, skip=0, tin=0, tout=0)
    f = open(out, "a")

    def write(t, addr, complete, why, error=None):
        row = dict(sample_id=t["sample_id"], page=addr, complete=complete, why=why)
        if error:
            row["error"] = error  # stable format: one optional field marking an unreadable/failed call
        f.write(json.dumps(row) + "\n")
        f.flush()

    def ask(t, addr, images, text):
        reply, err = call(key, text.format(task=t["instruction"], url=addr, today=today), images)
        found = reply and re.search(r"\{.*\}", reply["choices"][0]["message"].get("content") or "", re.S)
        with lock:
            u = (reply or {}).get("usage") or {}
            stats["tin"] += u.get("prompt_tokens", 0)
            stats["tout"] += u.get("completion_tokens", 0)
        try:
            got = json.loads(found.group(0))
            complete = None if got.get("complete") is None else bool(got["complete"])
            return complete, got.get("why", ""), None
        except (AttributeError, KeyError, TypeError, json.JSONDecodeError):
            return None, "", err or "unreadable reply"

    def one(job):
        t, addr, pid = job
        slices = sorted(by_page.get(pid, []), key=lambda x: x[0])[: a.slices]
        try:
            images = [jpeg(os.path.join(D, s["image"])) for _, s in slices]
        except Exception as e:
            # a missing image is a SKIPPED page (null row), never a silent "not complete"
            with lock:
                stats["skip"] += 1
                write(t, addr, None, "", f"unreadable image: {type(e).__name__}")
            print("skipped", addr[:60], type(e).__name__, flush=True)
            return
        complete, why, err = ask(t, addr, images, ASK)
        if err is not None:
            with lock:
                stats["fail"] += 1
                write(t, addr, None, "", err)
            print("failed", addr[:60], err, flush=True)
            return
        if complete and a.strict:
            complete2, why2, err2 = ask(t, addr, images, ASK2)
            if err2 is not None:
                with lock:
                    stats["fail"] += 1
                    write(t, addr, None, "", err2)
                print("failed(second pass)", addr[:60], err2, flush=True)
                return
            if not complete2:
                complete = False
                why = f"strict pass rejected: {why2}"
        with lock:
            stats["ok"] += 1
            write(t, addr, complete, why)

    start = time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, jobs))
    f.close()
    rows, bad_lines = [], 0
    for x in open(out):  # a killed run can leave one torn line; it must not kill the summary
        try:
            rows.append(json.loads(x))
        except json.JSONDecodeError:
            bad_lines += 1
    confirmed = {}
    for r in rows:
        if r.get("complete"):
            confirmed.setdefault(r["sample_id"], set()).add(r["page"])
    zero = [t["sample_id"][:12] for t in tasks if t["sample_id"] not in confirmed]
    unjudged = sum(1 for r in rows if r.get("complete") is None)
    print(f"{stats['ok']} judged, {stats['fail']} failed, {stats['skip']} skipped, "
          f"tokens in {stats['tin']} out {stats['tout']}, {time.time() - start:.0f}s")
    print(f"{len(confirmed)} tasks with a confirmed page; {len(zero)} tasks with NONE "
          f"(first few: {zero[:6]}); {unjudged} null/unjudged rows"
          f"{f'; {bad_lines} torn lines ignored' if bad_lines else ''}")
    if stats["fail"] or stats["skip"]:
        sys.exit(1)


main()
