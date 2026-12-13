"""Diagnose the zero-reward graph-start episodes: cluster each episode's first-turn click points, render
the start screenshot with captured boxes (blue), the 3 biggest click clusters (red, numbered) and the
route's next control (green), and ask Muse Ember per red dot whether it sits on a control that would
plausibly move the task forward (an environment gap: the capture lacks the control) or on something
irrelevant (a model mistake). Writes <out>/zero_diagnose.jsonl (resume-safe; failures are not written,
so a rerun retries them; nulls never become a verdict) and prints per episode: clicks outside /
plausible-but-uncaptured / wrong, then totals.

    python3 zero_diagnose.py --train train_v2.parquet --completions-dir DIR --images-root DIR --out DIR
                            [--workers 6] [--max-calls N] [--dry-run]

--dry-run renders the first 3 overlays to <out>/overlays/ and prints the prompts without calling the
API. A rollout is matched to its episode by the first prompt (stripped); prompts shared by two train
episodes identify neither and are skipped (counted). Ember's call/jpeg are goal_judge.py's, copied
verbatim (that file runs main() at import); the route control is whole_run.py's oracle rule (a submit
input, else a distance-reducing topmost link box, else a scroll), in box form.
"""
import argparse, base64, io, json, os, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from PIL import Image, ImageDraw

MODEL = "muse-ember-1.1"
URL = "https://api.meta.ai/v1/chat/completions"
ASK = """Below is ONE screenshot of a web page with overlays. BLUE outlines are the interactive elements the capture
found. The numbered RED dots mark where a model clicked on its first turn. The GREEN box (if any) is the next
control on a known route toward finishing the task.

The task the model was given: {task}

For each numbered red dot, look at the control that actually sits under or nearest the dot -- the screenshot may
show controls the blue outlines do not cover. plausible: would clicking it plausibly move this task forward (a
search field, a menu or filter it should open, a next-page control, a relevant item or link)? false for
cookie/consent banners, ads, footer or unrelated links, blank space, or anything that cannot help this task.
null if unreadable. what: at most 8 words naming the control.

route_box_obvious: is the GREEN box's control an obvious next step for this task? null if there is no green box.

Answer with ONLY this JSON object:
{{"dots": [{{"i": 1, "plausible": true|false|null, "what": "<control>"}}, ...], "route_box_obvious": true|false|null}}"""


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


# ---- the episode's own rules (whole_run.py's oracle + screen_replay's click hit) ----
def dist_of(ep, sid):
    d = ep["states"].get(sid, {}).get("distance")
    return int(d) if d is not None else 10 ** 9


def topmost(st, i):
    b = st["boxes"][i]
    cx, cy = b["x"] + b["w"] / 2.0, b["y"] + b["h"] / 2.0
    hits = [x for x in st["boxes"] if x["x"] <= cx <= x["x"] + x["w"] and x["y"] <= cy <= x["y"] + x["h"]]
    return bool(hits) and min(hits, key=lambda x: x["w"] * x["h"]) is b


def hit_box(boxes, px, py, tol=20.0):
    """screen_replay._hit_box's rule: the smallest box containing the point (with tolerance)."""
    best, best_a = None, None
    for b in boxes:
        if b["x"] - tol <= px <= b["x"] + b["w"] + tol and b["y"] - tol <= py <= b["y"] + b["h"] + tol:
            if best is None or b["w"] * b["h"] < best_a:
                best, best_a = b, b["w"] * b["h"]
    return best


def route_box(ep, sid):
    """whole_run.oracle_reply's graph branch, in box form: (kind, box|None, note) -- the control the
    known route uses next (a submit input, else a distance-reducing topmost link box, else a scroll)."""
    st = ep["states"][sid]
    d0 = dist_of(ep, sid)
    for i, b in enumerate(st.get("boxes", [])):
        for sub in b.get("submits") or ():
            if dist_of(ep, sub["next_state"]) < d0 and b.get("tag") in ("INPUT", "TEXTAREA") and topmost(st, i):
                return "submit", b, (sub.get("text") or "")[:40]
        nxt = b.get("next_state")
        if nxt and nxt != sid and dist_of(ep, nxt) < d0 and topmost(st, i):
            return "click", b, (b.get("text") or "")[:40]
    for direction in ("down", "up"):
        nxt = (st.get("scroll") or {}).get(direction)
        if nxt and dist_of(ep, nxt) < d0:
            return "scroll", None, direction
    return None, None, ""


def first_click(completion):
    """(y, x) of the first assistant turn's click action on the 0-1000 grid, or None."""
    seg = completion.split("[assistant]", 1)
    if len(seg) < 2:
        return None
    body = seg[1].split("[user]", 1)[0]
    m = re.search(r"\{.*\}", body, re.S)  # assistant turns are one JSON object (sometimes fenced)
    if not m:
        return None
    try:
        act = (json.loads(m.group(0)) or {}).get("action") or {}
    except json.JSONDecodeError:
        return None
    pt = act.get("point")
    if act.get("name") != "click" or not isinstance(pt, list) or len(pt) != 2:
        return None
    return float(pt[0]), float(pt[1])


def clusters(points, radius=25.0):
    """Greedy clusters (the first cluster whose running mean is within radius of the point), the 3
    biggest kept (count, then position). Each cluster: n, mx, my -- the mean in screenshot pixels
    (points are (py, px))."""
    cl = []
    for py, px in points:
        for c in cl:
            if (py - c["my"]) ** 2 + (px - c["mx"]) ** 2 <= radius * radius:
                c["n"] += 1
                c["mx"] += (px - c["mx"]) / c["n"]
                c["my"] += (py - c["my"]) / c["n"]
                break
        else:
            cl.append(dict(n=1, mx=px, my=py))
    cl.sort(key=lambda c: (-c["n"], round(c["my"]), round(c["mx"])))
    return cl[:3]


def render(st, cl, route, path, src_root):
    im = Image.open(os.path.join(src_root, st["image_path"])).convert("RGB")
    if im.width > 1280:
        im = im.resize((1280, round(im.height * 1280 / im.width)))
    s = im.width / float(st["width"])
    dr = ImageDraw.Draw(im)
    for b in st.get("boxes", []):
        dr.rectangle([b["x"] * s, b["y"] * s, (b["x"] + b["w"]) * s, (b["y"] + b["h"]) * s],
                     outline=(40, 90, 220), width=2)
    kind, box, note = route
    if box is not None:
        dr.rectangle([box["x"] * s, box["y"] * s, (box["x"] + box["w"]) * s, (box["y"] + box["h"]) * s],
                     outline=(30, 180, 60), width=4)
    for i, c in enumerate(cl, 1):
        cx, cy = c["mx"] * s, c["my"] * s
        dr.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(230, 30, 30))
        dr.text((cx + 9, cy - 8), str(i), fill=(230, 30, 30))
    im.save(path, "JPEG", quality=80)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="train_v2.parquet (id, prompt, kind, host, answer)")
    ap.add_argument("--completions-dir", required=True, help="folder with the completions parquets")
    ap.add_argument("--images-root", required=True, help="joined with each state's image_path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-calls", type=int, default=0, help="cap the Ember calls made this run")
    ap.add_argument("--dry-run", action="store_true", help="render 3 overlays, print prompts, no API")
    a = ap.parse_args()
    src_root = os.path.abspath(os.path.expanduser(a.images_root))
    os.makedirs(os.path.join(a.out, "overlays"), exist_ok=True)

    eps, by_prompt = {}, {}
    for row in pq.read_table(a.train).to_pylist():
        ep = json.loads(row["answer"])
        ep["id"], ep["row_prompt"] = row["id"], (row.get("prompt") or "").strip()
        eps[row["id"]] = ep
        by_prompt.setdefault(ep["row_prompt"], []).append(row["id"])
    shared = {p for p, ids in by_prompt.items() if len(ids) > 1}  # cannot identify one episode

    rollouts = {}
    for name in sorted(os.listdir(a.completions_dir)):
        if not name.endswith(".parquet"):
            continue
        t = pq.read_table(os.path.join(a.completions_dir, name),
                          columns=["prompt", "completion", "environment_reward"])
        for row in t.to_pylist():
            p = (row.get("prompt") or "").strip()
            if p not in shared and p in by_prompt:
                rollouts.setdefault(p, []).append(row)

    zero = []
    for p, ids in by_prompt.items():
        rows = rollouts.get(p) or []
        if not rows or any(float(r.get("environment_reward") or 0) != 0 for r in rows):
            continue
        ep = eps[ids[0]]
        st = ep["states"].get(ep.get("start_state") or "")
        if st and st.get("kind") == "graph":
            zero.append(ep)
    print(f"{len(zero)} graph-start episodes with all-zero rollouts "
          f"({len(shared)} prompts shared by two episodes skipped)")

    out_path = os.path.join(a.out, "zero_diagnose.jsonl")
    done = set()
    if os.path.exists(out_path):
        for x in open(out_path):
            try:
                done.add(json.loads(x).get("id"))
            except json.JSONDecodeError:
                pass
    key = open(os.path.expanduser("~/.config/meta/key")).read().strip()  # never printed
    lock, calls = threading.Lock(), [0]

    def one(ep):
        with lock:
            if ep["id"] in done or (a.max_calls and calls[0] >= a.max_calls):
                return None
        try:
            st = ep["states"][ep["start_state"]]
            w, h = int(st["width"]), int(st["height"])
            points = []
            for r in rollouts[ep["row_prompt"]]:
                pt = first_click(r.get("completion") or "")
                if pt:
                    points.append((pt[0] / 1000.0 * h, pt[1] / 1000.0 * w))  # (py, px)
            cl = clusters(points)
            route = route_box(ep, ep["start_state"])
            img = render(st, cl, route, os.path.join(a.out, "overlays", f"{ep['id']}.jpg"), src_root)
        except Exception as e:  # a missing image or bad row must not kill the run or become a verdict
            print(f"  failed {ep['id']}: {type(e).__name__}: {e} (not written; a rerun retries)", flush=True)
            return None
        ask = ASK.format(task=ep.get("task") or "")
        row = dict(id=ep["id"], host=ep.get("host"), task=(ep.get("task") or "")[:80],
                   rollouts=len(rollouts[ep["row_prompt"]]), clicks=len(points),
                   outside=sum(1 for p in points if not hit_box(st.get("boxes") or [], p[1], p[0])),
                   clusters=[], route=dict(kind=route[0], what=route[2] or (route[1] or {}).get("text", ""),
                                           obvious=None))
        for i, c in enumerate(cl, 1):
            row["clusters"].append(dict(i=i, n=c["n"], x=round(c["mx"]), y=round(c["my"]),
                                         on_box=bool(hit_box(st.get("boxes") or [], c["mx"], c["my"])),
                                         plausible=None, what=""))
        if a.dry_run:
            row["prompt"] = ask
            return row
        with lock:
            if a.max_calls and calls[0] >= a.max_calls:
                return None
            calls[0] += 1
        reply, err = call(key, ask, [jpeg(img)])
        found = reply and re.search(r"\{.*\}", reply["choices"][0]["message"].get("content") or "", re.S)
        try:
            got = json.loads(found.group(0))
            for d in got.get("dots") or []:
                for c in row["clusters"]:
                    if c["i"] == d.get("i"):
                        c["plausible"] = None if d.get("plausible") is None else bool(d["plausible"])
                        c["what"] = str(d.get("what") or "")[:40]
            row["route"]["obvious"] = (None if got.get("route_box_obvious") is None
                                       else bool(got.get("route_box_obvious")))
        except (AttributeError, KeyError, TypeError, json.JSONDecodeError):
            print(f"  failed {ep['id']}: {err or 'unreadable reply'} (not written; a rerun retries)",
                  flush=True)
            return None
        row["wrong"] = sum(c["n"] for c in row["clusters"] if c["plausible"] is False)
        row["plausible"] = sum(c["n"] for c in row["clusters"] if c["plausible"] is True)
        row["unknown"] = sum(c["n"] for c in row["clusters"] if c["plausible"] is None)
        row["on_box_clicks"] = sum(c["n"] for c in row["clusters"] if c["on_box"])
        with lock:
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        return row

    targets = zero[:3] if a.dry_run else zero
    with ThreadPoolExecutor(a.workers) as pool:
        results = [r for r in pool.map(one, targets) if r]
    if a.dry_run:
        for r in results:
            print(f"--- {r['id']} ({r['rollouts']} rollouts, {r['clicks']} first-turn clicks) ---")
            print(r["prompt"][:1500])
        print(f"dry run: {len(results)} overlays under {os.path.join(a.out, 'overlays')}; nothing written")
        return
    tot = dict(outside=0, plausible=0, wrong=0, unknown=0, on_box=0)
    for r in results:
        tot["outside"] += r.get("outside", 0)
        tot["plausible"] += r.get("plausible", 0)
        tot["wrong"] += r.get("wrong", 0)
        tot["unknown"] += r.get("unknown", 0)
        tot["on_box"] += r.get("on_box_clicks", 0)
        print(f"{r['id']}: outside {r['outside']}/{r['clicks']} clicks | clustered: "
              f"plausible-but-uncaptured {r.get('plausible', 0)}, wrong {r.get('wrong', 0)}, "
              f"unknown {r.get('unknown', 0)}, on-captured-box {r.get('on_box_clicks', 0)} | "
              f"route {r['route']['kind']} '{r['route']['what'][:30]}' "
              f"{'obvious' if r['route'].get('obvious') else ''}")
    n = len(results)
    print(f"TOTAL over {n} episodes diagnosed this run: outside {tot['outside']}, "
          f"plausible-but-uncaptured {tot['plausible']}, wrong {tot['wrong']}, unknown {tot['unknown']}, "
          f"on-captured-box {tot['on_box']}")
    print(f"rows in {out_path}: rerun to diagnose the rest (resume-safe)")


main()
