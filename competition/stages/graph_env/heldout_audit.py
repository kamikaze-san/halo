"""Read-only audit of the 55 whole-task held-out episodes with Muse Ember, one call per item:

  START (one per episode): is the start screenshot a real, startable page of the site, with nothing
  half-typed? Fields: real_page, partial_text (quote), task_startable, what.
  TURN (one per no-progress model turn, deduped by (state, action-kind, rounded point)): render the
  state_before screenshot with GREEN = what the checker accepts (recorded: the expected bbox / a text
  note for scroll-type-press-goto; graph: whole_run.py's rule -- every topmost box whose target lowers
  distance, plus a distance-lowering scroll) and a RED dot = the model's click point; Ember answers
  screenshot_ok, green_ok, model_ok, what_model_hit, verdict env_fault|model_fault|null.

Failed calls are not written, so a rerun retries them; genuine null answers stay null and never become
a verdict. No scoring code is touched -- the parquet and the trajectories are only read.

    python3 heldout_audit.py --episodes test.parquet --traj heldout_off_g1.jsonl --images-root DIR --out DIR
                             [--workers 6] [--max-calls N] [--dry-run] [--ids wt07,wt56]

Writes <out>/audit.jsonl (one row per judged item: episode id, kind start|turn, state, inputs summary,
Ember JSON) and <out>/overlays/ (the rendered images, starts included, to spot-check). Prints per episode
(reward, start flags, env_fault / model_fault turns), then totals, then the episodes with any env_fault
or a bad start. --dry-run renders the first 3 overlays and prints the prompts without calling the API.
call()/jpeg() are ref/zero_diagnose.py's (goal_judge.py verbatim); the key is read the same way (path
string only, never printed, redacted from error text).
"""
import argparse, base64, io, json, os, re, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from PIL import Image, ImageDraw

MODEL = "muse-ember-1.1"
URL = "https://api.meta.ai/v1/chat/completions"

ASK_START = """Below is ONE screenshot: the first screen a screenshot-only browsing agent is given for this task.

The task: {task}

Judge the screenshot strictly; do not give the benefit of the doubt:
real_page: is it a normally loaded page of the task's site, with the site's real content? false for a blank
page, the browser's start / new-tab / incognito landing page, an error page, a captcha, a wall (sign-in,
consent, popup) that covers the site's content. null if unreadable.
partial_text: does a text field show text that looks cut off mid-typing -- an unfinished word or query the
recorder captured before the human finished typing? If so, quote it exactly; otherwise null.
task_startable: could a person start this task from this screen (what the task needs is reachable here)?
null if unreadable.
what: at most 12 words describing the screen.

Answer with ONLY this JSON object:
{{"real_page": true|false|null, "partial_text": "<exact quote>"|null, "task_startable": true|false|null, "what": "<at most 12 words>"}}"""

ASK_TURN = """Below is ONE screenshot of a web page with overlays. GREEN outlines mark the controls the scoring
checker accepts as progress on this page -- what it accepts, NOT necessarily the only right action. When the
accepted action has no box (a scroll, a typed query, a navigation, a final answer) it is given as text below.
The RED dot marks where the model clicked; the model's non-click actions are described in text below.

The task: {task}
Page kind: {kind_rule}
The checker accepts (GREEN): {accepted}
The model did (RED): {model}
The checker's reply to that action: {note}

Judge strictly; do not give the benefit of the doubt:
screenshot_ok: is the screenshot a real, normally loaded page of the site -- not a browser start / incognito /
error / captcha page, no text half-typed in a field, no popup covering the content? null if unreadable.
green_ok: is the GREEN (accepted) action a sensible step for this task on this page? null if there is no
accepted action.
model_ok: is the model's action ALSO a sensible step that should move this task forward on this page as shown?
Strict: false for consent banners, ads, footers, unrelated links, blank space, a click that hits nothing, or
an action that cannot help this task. null if unreadable.
what_model_hit: at most 8 words naming what the model's action hit or did.
verdict: "env_fault" if model_ok is true yet the checker scored no progress, or the screenshot is broken
(screenshot_ok false), or the GREEN action is wrong for the task (green_ok false); "model_fault" if the
model's action is not sensible; null if you cannot tell.

Answer with ONLY this JSON object:
{{"screenshot_ok": true|false|null, "green_ok": true|false|null, "model_ok": true|false|null, "what_model_hit": "<at most 8 words>", "verdict": "env_fault"|"model_fault"|null}}"""


def jpeg(path, width=1280):  # goal_judge.py's, verbatim
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def call(key, text, images):  # goal_judge.py's, verbatim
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


# ---- the episode's own rules (whole_run.py's oracle, read-only) ----
def dist_of(ep, sid):
    d = ep["states"].get(sid, {}).get("distance")
    return int(d) if d is not None else 10 ** 9


def topmost(st, i):
    b = st["boxes"][i]
    cx, cy = b["x"] + b["w"] / 2.0, b["y"] + b["h"] / 2.0
    hits = [x for x in st["boxes"] if x["x"] <= cx <= x["x"] + x["w"] and x["y"] <= cy <= x["y"] + x["h"]]
    return bool(hits) and min(hits, key=lambda x: x["w"] * x["h"]) is b


def accepted(ep, sid):
    """(green_boxes, desc) -- what the checker accepts as progress on this state. Recorded: the one expected
    human action (its bbox if it has one, else a text note). Graph: whole_run.oracle_reply's per-box rule --
    every topmost INPUT/TEXTAREA box with a distance-lowering submit, every topmost box whose next_state
    lowers distance, and a distance-lowering scroll."""
    st = ep["states"][sid]
    d0 = dist_of(ep, sid)
    out, parts = [], []
    if st.get("kind") == "recorded":
        exp = st.get("expected") or {}
        p, b, name = exp.get("params") or {}, exp.get("bbox"), exp.get("name")
        box = dict(x=b[0], y=b[1], w=b[2], h=b[3]) if isinstance(b, list) and len(b) == 4 else None
        if name == "click":
            if box:
                out.append(box)
                parts.append("click inside the GREEN box")
            else:
                parts.append("click where the recording clicked (no box captured)")
        elif name == "keyboard_type":
            if box:
                out.append(box)
                parts.append(f"type {(p.get('text') or '')!r} into the GREEN box")
            else:
                parts.append(f"type {(p.get('text') or '')!r} into the field")
        elif name == "keyboard_press":
            parts.append(f"press {p.get('key') or '?'}")
        elif name == "scroll":
            parts.append("scroll " + ("down" if (p.get("delta_y") or 0) >= 0 else "up"))
        elif name == "goto":
            parts.append(f"navigate to {p.get('url') or '?'}")
        elif name == "send_msg_to_user":
            parts.append("send the final answer to the user")
        if not parts:
            parts.append(f"the recorded action {name!r}")
        return out, "; ".join(parts)
    for i, b in enumerate(st.get("boxes") or []):
        subs = [s for s in (b.get("submits") or ())
                if s.get("next_state") in ep["states"] and dist_of(ep, s["next_state"]) < d0]
        if subs and b.get("tag") in ("INPUT", "TEXTAREA") and topmost(st, i):
            out.append(b)
            parts.append("type '" + ", ".join((s.get("text") or "")[:40] for s in subs[:3])
                         + "' into the GREEN input box")
            continue
        nxt = b.get("next_state")
        if nxt and nxt != sid and nxt in ep["states"] and dist_of(ep, nxt) < d0 and topmost(st, i):
            out.append(b)
            parts.append("click a GREEN box")
    for direction in ("down", "up"):
        nxt = (st.get("scroll") or {}).get(direction)
        if nxt and nxt in ep["states"] and dist_of(ep, nxt) < d0:
            parts.append(f"scroll {direction}")
    if not parts:
        parts.append("nothing captured on this page counts as progress")
    return out, "; ".join(dict.fromkeys(parts))  # keep order, drop duplicate phrases


def kind_rule(st):
    return ("recorded: exactly ONE recorded human action counts; any other action scores nothing"
            if st.get("kind") == "recorded" else
            "graph: only the captured boxes and scroll slices count")


def act_pixel(act, st):
    """(px, py) of a click/type point on the state's pixel grid, or None (screen_replay._to_pixel's rule)."""
    pt = (act or {}).get("point")
    if not isinstance(pt, list) or len(pt) != 2:
        return None
    y, x = pt
    if isinstance(y, bool) or isinstance(x, bool) or not isinstance(y, (int, float)) or not isinstance(x, (int, float)):
        return None
    if not (0.0 <= y <= 1000.0 and 0.0 <= x <= 1000.0):
        return None
    return (float(x) / 1000.0 * int(st["width"]), float(y) / 1000.0 * int(st["height"]))


def model_desc(act):
    """The model's action in words (the typed text / url included), for the prompt."""
    if not isinstance(act, dict) or not act.get("name"):
        return "no valid action (the reply was not action JSON; nothing happened)"
    name = "scroll" if act.get("name") == "scroll_at" else act.get("name")
    pt = act.get("point")
    has_pt = (isinstance(pt, list) and len(pt) == 2
              and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pt)
              and 0.0 <= pt[0] <= 1000.0 and 0.0 <= pt[1] <= 1000.0)
    where = f" at grid point {pt} (the RED dot)" if has_pt else ""
    if name == "click":
        return f"click{where}"
    if name == "keyboard_type":
        return f"type {(act.get('text') or '')!r}{where}"
    if name == "scroll":
        return f"scroll {act.get('direction') or ''}"
    if name == "keyboard_press":
        return f"press {act.get('key') or ''}"
    if name == "goto":
        return f"navigate to {(act.get('url') or '')!r}"
    if name == "send_msg_to_user":
        return f"send the final answer {(act.get('text') or '')!r}"
    if name == "go_back":
        return "go back to the previous page"
    return str(name)


def param_key(act):
    """The dedup key's point slot: the click/type point rounded to grid units of 10, or the action's
    parameter (direction / key / url) when it has no point."""
    pt = (act or {}).get("point")
    if isinstance(pt, list) and len(pt) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in pt):
        return f"{round(float(pt[0]) / 10)},{round(float(pt[1]) / 10)}"
    name = (act or {}).get("name")
    if name in ("scroll",):
        return str(act.get("direction") or "")
    if name in ("keyboard_press",):
        return str(act.get("key") or "")
    if name in ("goto",):
        return str(act.get("url") or "")
    return "-"


def no_progress(ep, t):
    """True when the turn's action did not move: same state, or the distance did not drop."""
    sb, sa = t.get("state_before"), t.get("state_after")
    if sb is None or sb not in ep["states"]:
        return False
    if sa is None or sa == sb:
        return True
    return dist_of(ep, sa) >= dist_of(ep, sb)


def load_image(st, src_root):
    if st.get("screenshot_b64"):
        im = Image.open(io.BytesIO(base64.b64decode(st["screenshot_b64"]))).convert("RGB")
    else:
        im = Image.open(os.path.join(src_root, st["image_path"])).convert("RGB")
    if im.width > 1280:
        im = im.resize((1280, round(im.height * 1280 / im.width)))
    return im


def render(st, greens, dots, path, src_root):
    im = load_image(st, src_root)
    s = im.width / float(st["width"] or im.width)
    dr = ImageDraw.Draw(im)
    for b in greens:
        if b["w"] > 0 and b["h"] > 0:
            dr.rectangle([b["x"] * s, b["y"] * s, (b["x"] + b["w"]) * s, (b["y"] + b["h"]) * s],
                         outline=(30, 180, 60), width=4)
    for px, py in dots:
        dr.ellipse([px * s - 7, py * s - 7, px * s + 7, py * s + 7], fill=(230, 30, 30))
    im.save(path, "JPEG", quality=80)
    return path


def build_plan(eps, ids, trajs):
    """The audit items in a fixed order: per episode the START item, then one TURN item per distinct
    (state, action-kind, rounded point) among its no-progress turns, first occurrence order."""
    items, skipped = [], 0
    for eid in ids:
        ep = eps[eid]
        st0 = ep["states"].get(ep.get("start_state") or "")
        if st0:
            items.append(dict(key=f"{eid}|start", id=eid, kind="start", state=ep["start_state"],
                              state_kind=st0.get("kind"), turns=[], repeats=0, act=None, note=None, ep=ep))
        tr = trajs.get(eid)
        if not tr:
            continue
        groups, order = {}, []
        for i, t in enumerate(tr.get("per_turn") or [], 1):
            if not no_progress(ep, t):
                continue
            sb = t.get("state_before")
            if sb not in ep["states"]:
                skipped += 1
                continue
            act = t.get("action") if isinstance(t.get("action"), dict) else None
            if act and act.get("name") == "scroll_at":  # the env's own alias for scroll
                act = dict(act, name="scroll")
            k = f"{eid}|turn|{sb}|{(act or {}).get('name') or 'invalid'}|{param_key(act)}"
            if k not in groups:
                groups[k] = dict(key=k, id=eid, kind="turn", state=sb,
                                 state_kind=ep["states"][sb].get("kind"), turns=[], repeats=0,
                                 act=act, note=t.get("note"), ep=ep)
                order.append(k)
            g = groups[k]
            g["turns"].append(i)
            g["repeats"] += 1
            if g["note"] is None and t.get("note"):
                g["note"] = t["note"]
        for k in order:
            items.append(groups[k])
    return items, skipped


def tri(v):
    return None if v is None else bool(v)


def parse_reply(reply):
    found = reply and re.search(r"\{.*\}", reply["choices"][0]["message"].get("content") or "", re.S)
    try:
        return json.loads(found.group(0))
    except (AttributeError, KeyError, TypeError, json.JSONDecodeError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True, help="test.parquet (id, answer = episode JSON)")
    ap.add_argument("--traj", required=True, help="heldout_off_g1.jsonl (id, reward, per_turn)")
    ap.add_argument("--images-root", required=True, help="joined with each state's image_path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-calls", type=int, default=0, help="cap the Ember calls made this run")
    ap.add_argument("--dry-run", action="store_true", help="render 3 overlays, print prompts, no API")
    ap.add_argument("--ids", default="", help="comma list of episode ids to audit (default all)")
    a = ap.parse_args()
    src_root = os.path.abspath(os.path.expanduser(a.images_root))
    os.makedirs(os.path.join(a.out, "overlays"), exist_ok=True)
    out_path = os.path.join(a.out, "audit.jsonl")

    eps = {}
    for row in pq.read_table(a.episodes).to_pylist():
        try:
            ep = json.loads(row["answer"])
            ep["id"] = row["id"]
            eps[row["id"]] = ep
        except (KeyError, TypeError, json.JSONDecodeError) as e:
            print(f"  skipping a bad parquet row: {type(e).__name__} (not an episode id)", flush=True)
    want = [x.strip() for x in a.ids.split(",") if x.strip()] if a.ids else []
    missing = [x for x in want if x not in eps]
    ids = [x for x in sorted(eps) if not want or x in want]
    if missing:
        print(f"  warning: ids not in {a.episodes}: {', '.join(missing)}")

    trajs, dupes, unknown, bad_lines = {}, 0, 0, 0
    for line in open(a.traj):
        if not line.strip():
            continue
        try:
            tr = json.loads(line)
        except json.JSONDecodeError:
            bad_lines += 1
            continue
        if tr.get("id") not in eps:
            unknown += 1
            continue
        if tr["id"] in trajs:
            dupes += 1
            continue
        trajs[tr["id"]] = tr

    items, skipped_turns = build_plan(eps, ids, trajs)
    n_start = sum(1 for x in items if x["kind"] == "start")
    n_turn = len(items) - n_start
    n_np = sum(x["repeats"] for x in items if x["kind"] == "turn")
    print(f"{len(ids)} episodes | {len(trajs)} trajectories matched ({unknown} unknown ids, {dupes} dupes "
          f"skipped, {bad_lines} bad lines) | items: {n_start} start, {n_turn} turn groups covering {n_np} no-progress turns "
          f"({skipped_turns} turns skipped: state not found)")

    done = set()
    if os.path.exists(out_path):
        for x in open(out_path):
            try:
                done.add(json.loads(x).get("key"))
            except json.JSONDecodeError:
                pass
    key = None if a.dry_run else open(os.path.expanduser("~/.config/meta/key")).read().strip()  # never printed
    lock, calls = threading.Lock(), [0]

    def one(it):
        with lock:
            if it["key"] in done or (a.max_calls and calls[0] >= a.max_calls):
                return None
        ep = it["ep"]
        st = ep["states"][it["state"]]
        try:
            if it["kind"] == "start":
                img = os.path.join(a.out, "overlays", f"{it['id']}_start.jpg")
                load_image(st, src_root).save(img, "JPEG", quality=80)
                ask = ASK_START.format(task=ep.get("task") or "")
                inputs = dict(task=(ep.get("task") or "")[:120], host=ep.get("host"))
            else:
                greens, acc = accepted(ep, it["state"])
                px = act_pixel(it["act"], st)
                img = os.path.join(a.out, "overlays",
                                   f"{it['id']}_t{it['turns'][0]}_{it['state'].replace(':', '-')}.jpg")
                render(st, greens, [px] if px else [], img, src_root)
                ask = ASK_TURN.format(task=ep.get("task") or "", kind_rule=kind_rule(st), accepted=acc,
                                      model=model_desc(it["act"]),
                                      note=it["note"] or "(none recorded; the episode ended on this turn)")
                inputs = dict(task=(ep.get("task") or "")[:120], accepted=acc,
                              model=model_desc(it["act"]), note=it["note"], turns=it["turns"],
                              repeats=it["repeats"])
            row = dict(key=it["key"], id=it["id"], kind=it["kind"], state=it["state"],
                       state_kind=it["state_kind"], inputs=inputs,
                       overlay=os.path.relpath(img, a.out), ember={}, verdict=None)
        except Exception as e:  # a missing image or bad row must not kill the run or become a verdict
            print(f"  failed {it['key']}: {type(e).__name__}: {e} (not written; a rerun retries)", flush=True)
            return None
        if a.dry_run:
            row["prompt"] = ask
            return row
        with lock:
            if a.max_calls and calls[0] >= a.max_calls:
                return None
            calls[0] += 1
        reply, err = call(key, ask, [jpeg(img)])
        got = parse_reply(reply)
        if got is None:
            print(f"  failed {it['key']}: {err or 'unreadable reply'} (not written; a rerun retries)",
                  flush=True)
            return None
        if it["kind"] == "start":
            row["ember"] = {"real_page": tri(got.get("real_page")),
                            "partial_text": str(got["partial_text"])[:80] if got.get("partial_text") else None,
                            "task_startable": tri(got.get("task_startable")),
                            "what": str(got.get("what") or "")[:60]}
        else:
            v = got.get("verdict")
            row["ember"] = {"screenshot_ok": tri(got.get("screenshot_ok")), "green_ok": tri(got.get("green_ok")),
                            "model_ok": tri(got.get("model_ok")),
                            "what_model_hit": str(got.get("what_model_hit") or "")[:60],
                            "verdict": v if v in ("env_fault", "model_fault") else None}
            row["verdict"] = row["ember"]["verdict"]
        with lock:
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        return row

    targets = items[:3] if a.dry_run else items
    with ThreadPoolExecutor(a.workers) as pool:
        results = [r for r in pool.map(one, targets) if r]
    if a.dry_run:
        for r in results:
            print(f"--- {r['key']} ({r['kind']}, state {r['state']}) ---")
            print(r["prompt"])
        print(f"dry run: {len(results)} overlays under {os.path.join(a.out, 'overlays')}; nothing written")
        return

    # ---- summary over everything judged so far (this run's rows are already in audit.jsonl) ----
    rows_by_key = {}
    for x in open(out_path):
        try:
            r = json.loads(x)
        except json.JSONDecodeError:
            continue
        if r.get("key"):
            rows_by_key[r["key"]] = r

    def flag(v):
        return "null" if v is None else ("true" if v else "false")

    tot = dict(starts=0, bad_starts=0, env=0, model=0, unknown=0, unjudged=0, turns=0)
    flagged = []
    for eid in ids:
        tr = trajs.get(eid)
        reward = tr.get("reward") if tr else None
        srow = rows_by_key.get(f"{eid}|start")
        rp = ts = partial = None
        reasons = []
        if srow:
            e = srow.get("ember") or {}
            rp, ts, partial = e.get("real_page"), e.get("task_startable"), e.get("partial_text")
            tot["starts"] += 1
            if rp is False:
                reasons.append("start: not a real page")
            if partial:
                reasons.append(f"start: mid-typing text {partial!r}")
            if ts is False:
                reasons.append("start: task not startable")
            if reasons:
                tot["bad_starts"] += 1
        env = mod = unk = unj = n = 0
        for it in items:
            if it["id"] != eid or it["kind"] != "turn":
                continue
            n += it["repeats"]
            r = rows_by_key.get(it["key"])
            if not r:
                unj += it["repeats"]
            elif (r.get("ember") or {}).get("verdict") == "env_fault":
                env += it["repeats"]
            elif (r.get("ember") or {}).get("verdict") == "model_fault":
                mod += it["repeats"]
            else:
                unk += it["repeats"]
        tot["env"] += env
        tot["model"] += mod
        tot["unknown"] += unk
        tot["unjudged"] += unj
        tot["turns"] += n
        if env:
            reasons.append(f"{env} env_fault turn(s)")
        if reasons:
            flagged.append((eid, reasons))
        print(f"{eid}: reward {f'{reward:.2f}' if isinstance(reward, (int, float)) else '?'} | "
              f"start[real={flag(rp)} startable={flag(ts)} partial={partial!r}] | no-progress turns {n}: "
              f"env_fault {env}, model_fault {mod}, unknown {unk}, unjudged {unj}")

    print(f"TOTAL: {len(ids)} episodes | start checks judged {tot['starts']}/{n_start}, "
          f"bad starts {tot['bad_starts']} | no-progress turns {tot['turns']}: env_fault {tot['env']}, "
          f"model_fault {tot['model']}, unknown {tot['unknown']}, unjudged {tot['unjudged']} "
          f"| Ember calls this run: {calls[0]}")
    print(f"episodes with env_fault or a bad start ({len(flagged)}):")
    for eid, reasons in flagged:
        print(f"  {eid}: " + "; ".join(reasons))
    print(f"rows in {out_path}: rerun to judge the rest (resume-safe; spot-check {os.path.join(a.out, 'overlays')})")


if __name__ == "__main__":
    main()
