"""Second labeller for the whole-task sheets: Muse Ember via the Meta API (key read in-process, never printed).
    python3 -I label_muse.py <whole_task dir> [model] [--workers 6] [--max-calls N]
(--workers N and --max-calls N work in both the --flag N and --flag=N forms; the model can also be given
as --model NAME.) Writes labels_muse.jsonl (resume-safe: done (id, step) pairs are skipped). One call per
sheet: LEFT recording with the person's action, RIGHT today. --workers parallel calls (back-off on 429
inside call()); --max-calls caps the calls made this run (0 = no cap). Exits non-zero if the failure cap
fires (10 unreadable/failed calls), so a broken key or model name cannot pass silently."""
import base64, json, os, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor


def _parse(argv):
    pos, flags, i = [], {}, 0
    while i < len(argv):
        x = argv[i]
        if x.startswith("--"):
            name = x[2:]
            if "=" in name:
                k, v = name.split("=", 1)
                flags[k] = v
            else:
                flags[name] = argv[i + 1] if i + 1 < len(argv) else ""
                i += 1
        else:
            pos.append(x)
        i += 1
    return pos, flags


_pos, _flags = _parse(sys.argv[1:])
D = _pos[0]
MODEL = _flags.get("model") or (_pos[1] if len(_pos) > 1 else "muse-ember-1.1")
WORKERS = int(_flags.get("workers", 6))
MAX_CALLS = int(_flags.get("max-calls", 0))
URL = "https://api.meta.ai/v1/chat/completions"
ASK = """A person did a web task; one of their steps is shown. LEFT: the screenshot they saw, with their action marked in
red or blue. RIGHT: today's capture of the same address (or a grey NOT CAPTURED panel).

Task: {task}
Step kind: {kind}

Answer with ONLY this JSON object:
{{"today_matches": true|false, "sensible": true|false, "why": "<at most 15 words>"}}
- today_matches: same page and content as the left, IGNORING layout shifts, scroll position, dates, ads, changing
  counts and other dynamic content. false when the right side is an error page, a wall or NOT CAPTURED, or the
  thing the person acted on is missing or different.
- sensible: judging the LEFT side only. true if a competent agent doing this task would plausibly do exactly this
  action on this screen. false for misclicks, clicking blank space or a heading, pointless scrolling or detours."""


def call(key, text, image):
    body = dict(model=MODEL, max_completion_tokens=16000, reasoning_effort="low", messages=[dict(role="user", content=[
        dict(type="text", text=text), dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + image))])])
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "eval-client/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r), None
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read().decode()[:200]}".replace(key, "***")
            if e.code not in (429, 500, 502, 503, 529):
                return None, err
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            err = type(e).__name__
        time.sleep(10 * (attempt + 1))
    return None, err


def main():
    key = open(os.path.expanduser("~/.config/meta/key")).read().strip()
    rows = [json.loads(x) for x in open(f"{D}/labels_request.jsonl")]
    out = f"{D}/labels_muse.jsonl"
    done = {(r["id"], r["step"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    todo = [r for r in rows if (r["id"], r["step"]) not in done]
    lock = threading.Lock()
    state = dict(calls=0, failed=0, tokens=[0, 0])  # shared under lock
    start = time.time()

    def work(row):
        with lock:
            if state["failed"] >= 10 or (MAX_CALLS and state["calls"] >= MAX_CALLS):
                return
            state["calls"] += 1
        image = base64.b64encode(open(f"{D}/{row['image']}", "rb").read()).decode()
        reply, err = call(key, ASK.format(task=row.get("task"), kind=row.get("kind")), image)
        with lock:
            if reply:
                u = reply.get("usage") or {}
                state["tokens"][0] += u.get("prompt_tokens", 0)
                state["tokens"][1] += u.get("completion_tokens", 0)
            found = reply and re.search(r"\{.*\}", reply["choices"][0]["message"].get("content") or "", re.S)
            try:
                got = json.loads(found.group(0))
                with open(out, "a") as f:
                    f.write(json.dumps(dict(id=row["id"], step=row["step"],
                                            today_matches=bool(got["today_matches"]),
                                            sensible=bool(got["sensible"]), why=got.get("why", ""))) + "\n")
            except (AttributeError, KeyError, json.JSONDecodeError):
                state["failed"] += 1
                print("failed", row["id"][:12], row["step"], err or "unreadable reply", flush=True)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(work, todo))
    got = [json.loads(x) for x in open(out)]
    print(f"{MODEL}: {len(got)} labelled ({len(todo)} attempted this run, {state['calls']} calls, "
          f"{state['failed']} failed), tokens in {state['tokens'][0]} out {state['tokens'][1]}, "
          f"{time.time() - start:.0f}s")
    for k in ("today_matches", "sensible"):
        print(k, sum(r[k] for r in got), "of", len(got))
    done_now = {(r["id"], r["step"]) for r in got}
    if MAX_CALLS and state["calls"] >= MAX_CALLS and len(done_now) < len(rows):
        print(f"--max-calls {MAX_CALLS} reached; rerun to label the remaining "
              f"{len(rows) - len(done_now)} sheets")
    if state["failed"] >= 10:
        print(f"FAILURE CAP: {state['failed']} failed calls, {len(rows) - len(done_now)} sheets still "
              f"unlabelled (first few: {sorted({r['id'] for r in rows} - {r['id'] for r in got})[:3]})")
        sys.exit(1)


main()
