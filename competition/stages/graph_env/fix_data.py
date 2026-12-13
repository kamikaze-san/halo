"""Repair the whole-task episodes (export_v2 -> export_v3) using the page_audit.py Muse audit; Muse
re-checks every box shift before it is applied, and the oracle gate (whole_run.py's rule) must pass on
every kept episode. Images are never touched; only the episode JSON in the `answer` column changes, so
the image tar stays the same. call()/jpeg()/parse logic are page_audit.py's (goal_judge.py verbatim);
the key is read the same way (path string only, never printed, redacted from error text).

    python3 fix_data.py --in-dir export_v2 --pages page_audit_out/pages.jsonl \
        --frames page_audit_out/frames.jsonl --images-root DIR [--images-root DIR2 ...] \
        --out-dir export_v3 [--workers 6] [--max-calls N] [--dry-run]

Reads every *.parquet in --in-dir (column `answer` = episode JSON) and writes the SAME columns and
schema to --out-dir, minus dropped rows:

1. Bad recorded frames (frames.jsonl: real_page false or partial_text). An episode whose recorded START
   state is a bad frame moves its start to next_state, repeatedly while the new start is also a bad
   frame; start_state, start_distance (the new state's distance) and needed_moves are updated the way
   the builder set them (needed_moves = URL-changing transitions along the oracle route; history is
   left alone). The episode is dropped when the moved start reaches a goal state or the chain runs out,
   or when the oracle route passes through a bad recorded frame that is not the start.
2. Shifted graph pages (pages.jsonl: shift up/down/left/right with shift_px >= 15 screenshot px, or any
   drawn scoring box judged off target; mixed / null / none shifts are skipped and counted). One
   multiple-choice Muse call: a 2x3 grid of panels A-F in ONE image, A = the original boxes, B-F = all
   boxes moved by 0.5/0.75/1.0/1.25/1.5 x Muse's estimate along its direction (which letter is which is
   randomised, seeded per page so reruns reproduce it; the mapping is recorded). Then a verification
   call with page_audit's PAGE prompt on the chosen shift alone; the fix is applied to EVERY box of
   EVERY state sharing the page's image only if every drawn scoring box is on_target true and the
   page-wide shift is "none". Unfixed or mixed pages stay as they are.
3. An episode is dropped when its (possibly moved) START state sits on a page that is still bad
   (page_ok false or misaligned and unfixed), or when the oracle route needs a scoring box on a page
   that is still misaligned.
4. Every kept episode must let the oracle (whole_run.py's rule) reach a goal within max_turns;
   failures are dropped and counted.

Resume-safe: every Muse answer (the grid choice and the verification) is cached in
<out-dir>/muse_cache.jsonl keyed by page + candidate set, so a rerun makes no repeat calls; failed
calls are not cached; null answers are cached but never become a fix. --max-calls caps the calls made
this run. --dry-run calls nothing, renders 3 candidate grids, prints the prompts and the frame-driven
changes, and writes no parquets and no report.
"""
import argparse, base64, collections, hashlib, io, json, os, random, re, sys, threading, time
import urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

MODEL = "muse-ember-1.1"
URL = "https://api.meta.ai/v1/chat/completions"

ASK_PAGE = """Below is ONE screenshot of a web page with numbered outline boxes drawn on it. The outlines were
captured from the page's code, NOT read off the image: each numbered outline is labelled below with the
HTML tag and text of the control it is supposed to mark, and the two can disagree -- an outline may sit
offset from the control that is actually drawn, and that is exactly what must be checked. At most 12
captured boxes are outlined; the page may contain more.

Page URL: {url}

The numbered outlines:
{boxes_block}

Judge strictly; do not give the benefit of the doubt:
boxes: for EACH numbered outline, on_target -- does the outline sit on the control its tag and text say
it marks? It must cover the visible control named by its text: a box labelled with a search field's
placeholder text covers that search field, a box labelled "Submit search" covers the button that submits
the search. true = on the control; false = offset onto other content or empty space; null = cannot tell.
shift: overall, where are the REAL controls relative to their outlines? "none" (the outlines sit on their
controls), "up", "down", "left" or "right" (the real control lies that way from its outline), "mixed"
(different boxes point different ways), null if you cannot tell. Ignore offsets of only a few pixels.
shift_px: the rough size of that overall offset in screenshot pixels, an integer (0 if none), null if
you cannot tell.
page_ok: is this a normally loaded page with the site's real content -- not blank, half-loaded, an error
page, or a consent / sign-in / popup wall covering the content? null if unreadable.

Answer with ONLY this JSON object:
{{"boxes": {{"<number>": true|false|null, ...}}, "shift": "none"|"up"|"down"|"left"|"right"|"mixed"|null, "shift_px": <integer>|null, "page_ok": true|false|null}}"""

ASK_GRID = """Below is ONE image with SIX panels of the same web page screenshot, arranged in a 2-column, 3-row
grid. Each panel has a big letter on a black square in its top-left corner: A B on the top row, C D on
the middle row, E F on the bottom row. Every panel shows the SAME numbered outline boxes drawn over the
same screenshot. The outlines were captured from the page's code, NOT read off the image, and may be
offset from the controls that are actually drawn. In panel A the outlines sit exactly where they were
captured; in each other panel ALL outlines have been moved by the same amount in one direction (a
different amount per panel). At most 12 captured boxes are outlined; the page may contain more.

Page URL: {url}

The numbered outlines (the same boxes with the same numbers in every panel):
{boxes_block}

Judge strictly; do not give the benefit of the doubt. Which panel's numbered outlines sit on the
controls their labels name -- each outline must cover the visible control named by its text? Pick the
ONE panel whose outlines line up best. If no panel's outlines sit on their controls, answer "none";
if you cannot tell, answer "null".

Answer with ONLY this JSON object:
{{"panel": "A"|"B"|"C"|"D"|"E"|"F"|"none"|"null"}}"""

# where the REAL control lies relative to the outline -> the unit vector the boxes must move along
DIRS = {"up": (0.0, -1.0), "down": (0.0, 1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0)}
MULTS = [0.5, 0.75, 1.0, 1.4, -1.0]  # [claude] -1.0 = opposite way: Flash saw Muse reverse the direction 2/12
PANEL_W, GUT = 640, 8  # 6 panels: 2 columns x 3 rows
RECORDED_ACTIONS = {"click", "keyboard_type", "keyboard_press", "scroll", "goto", "send_msg_to_user"}


# ---------------- shared with page_audit.py (copied, not imported) ----------------


# [claude] Flash review: Muse calls real pages with a cookie/consent/newsletter popup "not real"; a real agent
# must handle those, so they stay. Bad = the browser's own start page (Incognito / new tab / blank) or text cut
# off mid-typing.
_BROWSER_PAGE = re.compile(r"incognito|new[- ]tab|blank page|about:blank|not \w+ (site|website)", re.I)


def bad_frame(e):
    if e.get("partial_text"):
        return True
    return e.get("real_page") is False and bool(_BROWSER_PAGE.search(str(e.get("what") or "")))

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


def tri(v):
    if isinstance(v, str):  # models sometimes answer "true"/"false"/"null" as strings
        s = v.strip().lower()
        return True if s == "true" else (False if s == "false" else None)
    return None if v is None else bool(v)


def parse_reply(reply):  # heldout_audit.py's, verbatim
    found = reply and re.search(r"\{.*\}", reply["choices"][0]["message"].get("content") or "", re.S)
    try:
        return json.loads(found.group(0))
    except (AttributeError, KeyError, TypeError, json.JSONDecodeError):
        return None


def scoring_box(b):
    """A box that can score on this page (screen_replay's oracle only moves through these)."""
    return ((b.get("tag") in ("INPUT", "TEXTAREA") and bool(b.get("submits")))
            or b.get("next_state") is not None)


def pick_boxes(boxes, max_n=12):
    """The drawn boxes: labelled scoring boxes first, then labelled others largest first, then the rest."""
    txt = lambda b: bool(str(b.get("text") or "").strip())
    area = lambda b: -float(b.get("w") or 0) * float(b.get("h") or 0)
    sc = [b for b in boxes if scoring_box(b)]
    rest = sorted((b for b in boxes if not scoring_box(b)), key=area)
    return ([b for b in sc if txt(b)] + [b for b in rest if txt(b)] + [b for b in sc if not txt(b)]
            + [b for b in rest if not txt(b)])[:max_n]


def safe_name(key):
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)


def load_image(st, roots):
    if st.get("screenshot_b64"):
        im = Image.open(io.BytesIO(base64.b64decode(st["screenshot_b64"]))).convert("RGB")
    else:
        path = None
        for r in roots:  # train and test images live in different roots; first hit wins
            p = os.path.join(r, st["image_path"])
            if os.path.exists(p):
                path = p
                break
        if path is None:
            raise FileNotFoundError(f"image {st.get('image_path')!r} not under any --images-root")
        im = Image.open(path).convert("RGB")
    if im.width > 1280:
        im = im.resize((1280, round(im.height * 1280 / im.width)))
    return im


def parse_page_answer(got, drawn):
    """(boxes dict, shift, shift_px, page_ok) with the answer coerced and validated; anything
    unreadable stays null and never becomes a verdict."""
    raw, out = got.get("boxes"), {}
    if isinstance(raw, dict):
        pairs = [(str(k), v) for k, v in raw.items()]
    elif isinstance(raw, list):
        pairs = [(str(i + 1), v) for i, v in enumerate(raw)]
    else:
        pairs = []
    known = {str(d["n"]) for d in drawn}
    for k, v in pairs:
        if k in known:
            out[k] = tri(v)
    shift = got.get("shift")
    shift = shift.strip().lower() if isinstance(shift, str) else None
    if shift not in ("none", "up", "down", "left", "right", "mixed"):
        shift = None
    px = got.get("shift_px")
    if isinstance(px, bool) or px is None:
        px = None
    elif isinstance(px, (int, float)):
        px = int(px)
    elif isinstance(px, str) and re.fullmatch(r"-?\d+", px.strip()):
        px = int(px.strip())
    else:
        px = None
    return out, shift, px, tri(got.get("page_ok"))


def read_rows(path):
    rows = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                if r.get("key"):
                    rows[r["key"]] = r
            except json.JSONDecodeError:
                pass
    return rows


def page_flags(row):
    """(scoring boxes judged off target, scoring boxes drawn, is this page bad?)"""
    e = row.get("ember") or {}
    drawn = (row.get("inputs") or {}).get("drawn") or []
    sc = [d for d in drawn if d.get("scoring")]
    boxes = e.get("boxes") or {}
    off = sum(1 for d in sc if boxes.get(str(d["n"])) is False)
    bad = (e.get("page_ok") is False) or off > 0 or (e.get("shift") not in ("none", None))
    return off, len(sc), bool(bad)


# ---------------- episode / state keys (page_audit.py's construction) ----------------

def state_key(pqn, eid, sid, st):
    return st.get("image_path") or f"b64:{pqn}:{eid}:{sid}"


# ---------------- the oracle (whole_run.py's rule) ----------------

def dist_of(ep, sid):
    d = (ep.get("states") or {}).get(sid, {}).get("distance")
    return int(d) if d is not None else 10 ** 9


def topmost(st, i):
    b = st["boxes"][i]
    cx, cy = b["x"] + b["w"] / 2.0, b["y"] + b["h"] / 2.0
    hits = [x for x in st["boxes"] if x["x"] <= cx <= x["x"] + x["w"] and x["y"] <= cy <= x["y"] + x["h"]]
    return bool(hits) and min(hits, key=lambda x: x["w"] * x["h"]) is b


def oracle_next(ep, sid):
    """(next state id, the move needs a scoring box) with whole_run.oracle_reply's exact pick;
    (None, False) = the oracle is stuck here."""
    st = (ep.get("states") or {}).get(sid)
    if not isinstance(st, dict):
        return None, False
    if st.get("kind") == "recorded":
        if (st.get("expected") or {}).get("name") not in RECORDED_ACTIONS:
            return None, False  # whole_run would raise on an unexpected recorded action
        nxt = st.get("next_state")
        return (nxt, False) if nxt in (ep.get("states") or {}) else (None, False)
    d0 = dist_of(ep, sid)
    for i, b in enumerate(st.get("boxes") or []):
        for sub in b.get("submits") or ():
            if dist_of(ep, sub.get("next_state")) < d0 and b.get("tag") in ("INPUT", "TEXTAREA") and topmost(st, i):
                return sub["next_state"], True
        nxt = b.get("next_state")
        if nxt and nxt != sid and dist_of(ep, nxt) < d0 and topmost(st, i):
            return nxt, True
    for direction in ("down", "up"):
        nxt = (st.get("scroll") or {}).get(direction)
        if nxt and dist_of(ep, nxt) < d0:
            return nxt, False
    return None, False


def oracle_route(ep, start, max_len=None):
    """(route state ids, reached a goal, per-step 'used a scoring box') walking whole_run's rule."""
    goals = set(ep.get("goal_states") or [])
    if max_len is None:
        max_len = len(ep.get("states") or {}) + 2
    route, via = [start], []
    while route[-1] not in goals:
        if len(route) - 1 >= max_len:
            return route, False, via
        nxt, used_box = oracle_next(ep, route[-1])
        if nxt is None:
            return route, False, via
        route.append(nxt)
        via.append(used_box)
    return route, True, via


def count_url_changes(ep, route):
    """The builder's needed_moves: transitions that change the page's URL (link + submit; scroll
    slices and same-address steps do not count)."""
    n, states = 0, ep.get("states") or {}
    for a, b in zip(route, route[1:]):
        if str((states.get(a) or {}).get("url") or "") != str((states.get(b) or {}).get("url") or ""):
            n += 1
    return n


def episode_max_turns(ep):
    try:
        return int(ep.get("max_turns") or 10)
    except (TypeError, ValueError):
        return 10


# ---------------- rendering (page_audit.py's drawing, plus the panel grid) ----------------

def summarize(drawn):
    out = []
    for n, b in enumerate(drawn, 1):
        out.append(dict(n=n, tag=b.get("tag"), text=" ".join(str(b.get("text") or "").split())[:60],
                        scoring=scoring_box(b), x=b.get("x"), y=b.get("y"),
                        w=b.get("w"), h=b.get("h")))
    return out


def boxes_block(drawn):
    lines = [f'{d["n"]}. {d.get("tag") or "?"} "{d.get("text") or ""}"' for d in summarize(drawn)]
    return "\n".join(lines) if lines else "(no boxes were captured on this page; there are no outlines to judge)"


def drawn_sig(drawn):
    payload = [[b.get("x"), b.get("y"), b.get("w"), b.get("h"), b.get("tag"), b.get("text")] for b in drawn]
    return hashlib.sha1(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()[:16]


def letter_chip(letter, size=56):
    """A big black square with the panel letter: the answer hinge, so it must be unmistakable."""
    try:
        f = ImageFont.load_default(size=size - 10)  # Pillow >= 10.1
    except TypeError:
        f = None
    w, h = size + 18, size + 10
    chip = Image.new("RGB", (w, h), (0, 0, 0))
    if f is not None:
        ImageDraw.Draw(chip).text((9, 5), letter, fill=(255, 255, 0), font=f)
    else:  # very old Pillow: magnify the tiny default font; blocky but big and clear
        small = Image.new("RGB", (w // 5, h // 5), (0, 0, 0))
        ImageDraw.Draw(small).text((2, 1), letter, fill=(255, 255, 0))
        chip = small.resize((w, h), Image.NEAREST)
    return chip


def render_numbered(im, state_w, drawn, dx, dy, path):
    """page_audit's numbered overlay, with every drawn box offset by (dx, dy) page px (the verify render)."""
    s = im.width / float(state_w or im.width)
    dr = ImageDraw.Draw(im)
    for n, b in enumerate(drawn, 1):
        bx = (float(b.get("x") or 0) + dx) * s
        by = (float(b.get("y") or 0) + dy) * s
        bw, bh = float(b.get("w") or 0) * s, float(b.get("h") or 0) * s
        dr.rectangle([bx, by, bx + bw, by + bh], outline=(255, 90, 0), width=4)
        cx, cy = max(0, min(int(bx), im.width - 26)), max(0, int(by) - 18)
        dr.rectangle([cx, cy, cx + 26, cy + 16], fill=(0, 0, 0))
        dr.text((cx + 5, cy + 2), str(n), fill=(255, 255, 0))
    im.save(path, "JPEG", quality=80)


def render_grid(im0, state_w, drawn, direction, est_page, mapping, path):
    """The 2x3 panel grid: A = original, B-F = moved by their multiplier along Muse's direction."""
    unit = DIRS[direction]
    ph = max(1, round(im0.height * PANEL_W / im0.width))
    cols, rows = 2, 3
    canvas = Image.new("RGB", (cols * PANEL_W + (cols + 1) * GUT, rows * ph + (rows + 1) * GUT),
                       (255, 255, 255))
    s = PANEL_W / float(state_w or PANEL_W)
    for idx, letter in enumerate("ABCDEF"):
        r, c = divmod(idx, cols)
        panel = im0.resize((PANEL_W, ph))
        k = mapping[letter]
        dr = ImageDraw.Draw(panel)
        for n, b in enumerate(drawn, 1):
            bx = (float(b.get("x") or 0) + unit[0] * k * est_page) * s
            by = (float(b.get("y") or 0) + unit[1] * k * est_page) * s
            bw, bh = float(b.get("w") or 0) * s, float(b.get("h") or 0) * s
            dr.rectangle([bx, by, bx + bw, by + bh], outline=(255, 90, 0), width=3)
            cx, cy = max(0, min(int(bx), PANEL_W - 18)), max(0, int(by) - 15)
            dr.rectangle([cx, cy, cx + 18, cy + 13], fill=(0, 0, 0))
            dr.text((cx + 4, cy + 1), str(n), fill=(255, 255, 0))
        dr.rectangle([0, 0, PANEL_W - 1, ph - 1], outline=(140, 140, 140), width=2)
        panel.paste(letter_chip(letter), (5, 5))
        canvas.paste(panel, (GUT + c * (PANEL_W + GUT), GUT + r * (ph + GUT)))
    canvas.save(path, "JPEG", quality=80)


def parse_panel(got):
    """'A'..'F', 'none', or None (null / unreadable); a null answer is cached but never becomes a fix."""
    if not isinstance(got, dict):
        return None
    v = got.get("panel")
    if v is None:
        v = got.get("choice")
    if not isinstance(v, str):
        return None
    v = v.strip().upper()
    if v == "NONE":
        return "none"
    if v == "NULL":
        return None
    return v if v in ("A", "B", "C", "D", "E", "F") else None


# ---------------- section 2: candidate pages and the Muse fixes ----------------

def select_candidates(prows):
    """Candidate pages per the audit: a directional shift >= 15 screenshot px, or any drawn scoring
    box judged off target. Mixed / null / none shifts are skipped and counted (none has no direction
    to move the boxes in; mixed and null are deferred per the task)."""
    cands, counts = [], collections.Counter()
    for pkey in sorted(prows):
        row = prows[pkey]
        e = row.get("ember") or {}
        shift = e.get("shift") if isinstance(e.get("shift"), str) else None
        px = e.get("shift_px")
        off, nsc, bad = page_flags(row)
        if not ((shift in DIRS and isinstance(px, int) and px >= 15) or off > 0):
            continue
        counts["candidates"] += 1
        if shift == "mixed":
            counts["skipped_mixed"] += 1
        elif shift is None:
            counts["skipped_null"] += 1
        elif shift not in DIRS:  # "none": a scoring box is off but there is no direction to move in
            counts["skipped_none"] += 1
        elif not isinstance(px, int) or px < 1:
            counts["skipped_no_estimate"] += 1
        else:
            cands.append(dict(key=pkey, row=row))
    return cands, counts


def prep_grid(cand, ctx):
    """Render the candidate grid, build the prompt and the (deterministic) letter mapping. No API."""
    pkey, row = cand["key"], cand["row"]
    e = row.get("ember") or {}
    shift, px = e.get("shift"), e.get("shift_px")
    inputs = row.get("inputs") or {}
    drawn_sum = inputs.get("drawn") or []
    st = None
    rep = ctx["eps"].get((row.get("parquet"), row.get("episode")))
    if rep is not None:
        cand_st = (rep.get("states") or {}).get(row.get("state"))
        if isinstance(cand_st, dict):
            st = cand_st
    if st is not None:
        drawn = pick_boxes(st.get("boxes") or [])
        eff_w = int(st.get("width") or 0) or int(inputs.get("width") or 0) or 1280
        url = str(st.get("url") or inputs.get("url") or "?")[:160]
    elif drawn_sum and not pkey.startswith("b64:"):  # representative gone: rebuild enough to render
        drawn = [dict(x=d.get("x") or 0, y=d.get("y") or 0, w=d.get("w") or 0, h=d.get("h") or 0,
                      tag=d.get("tag"), text=d.get("text")) for d in drawn_sum]
        eff_w = int(inputs.get("width") or 0) or 1280
        url = str(inputs.get("url") or "?")[:160]
        st = dict(image_path=pkey, width=eff_w, height=int(inputs.get("height") or 0) or 720)
    else:
        return dict(fail_status="rep_missing",
                    error="representative state not found and no renderable image")
    if not drawn:
        return dict(fail_status="no_boxes", error="no boxes captured on this page")
    try:
        im0 = load_image(st, ctx["roots"])
    except Exception as ex:
        return dict(fail_status="render_failed", error=f"image: {type(ex).__name__}: {ex}")
    # Muse's shift_px is in the screenshot it saw; page px = the state's own box space
    est_page = px * eff_w / float(im0.width)
    dsig = drawn_sig(drawn)
    # seed the letter shuffle per page so a rerun reproduces the same grid -> cache hits
    rng = random.Random(hashlib.sha1(f"{pkey}|{shift}|{px}|{dsig}".encode()).hexdigest())
    mults = list(MULTS)
    rng.shuffle(mults)
    mapping = dict([("A", 0.0)] + list(zip("BCDEF", mults)))
    path = os.path.join(ctx["odir"], "cand_" + safe_name(pkey) + ".jpg")
    try:
        render_grid(im0, eff_w, drawn, shift, est_page, mapping, path)
    except Exception as ex:
        return dict(fail_status="render_failed", error=f"grid: {type(ex).__name__}: {ex}")
    ask = ASK_GRID.format(url=url, boxes_block=boxes_block(drawn))
    return dict(path=path, ask=ask, mapping=mapping, est_page=est_page, drawn=drawn,
                sums=summarize(drawn), im0=im0, eff_w=eff_w, sent_w=im0.width, url=url,
                dsig=dsig, shift=shift, px=px)


def cache_write(ctx, row):
    with ctx["lock"]:
        with open(ctx["cache_path"], "a") as f:
            f.write(json.dumps(row) + "\n")
        ctx["cache"][row["key"]] = row


def muse_call(ctx, ask, img_path, what, pkey):
    """(answer dict or None, error string). Failed calls are not cached, so a rerun retries them."""
    with ctx["lock"]:
        if ctx["max_calls"] and ctx["calls"][0] >= ctx["max_calls"]:
            return None, "call budget reached before the " + what
        ctx["calls"][0] += 1
    reply, err = call(ctx["api_key"], ask, [jpeg(img_path)])
    got = parse_reply(reply)
    if not isinstance(got, dict):
        msg = err or "unreadable reply"
        print(f"  failed {what} {pkey}: {msg} (not cached; a rerun retries)", flush=True)
        return None, msg
    return got, None


def process_candidate(cand, ctx):
    """Grid question, then the verify question on the chosen shift; returns the page's fix status."""
    pkey = cand["key"]
    e = cand["row"].get("ember") or {}
    shift, px = e.get("shift"), e.get("shift_px")
    out = dict(key=pkey, direction=shift, shift_px=px, status="unprocessed",
               panel=None, multiplier=None, dx=None, dy=None, mapping=None, verify=None, detail="")
    g = prep_grid(cand, ctx)
    if g.get("error"):
        out["status"], out["detail"] = g.get("fail_status", "render_failed"), g["error"]
        return out
    mapping = g["mapping"]
    out["mapping"] = mapping
    ck = (f"grid|{pkey}|{shift}|{px}|{g['dsig']}|"
          + ",".join(f"{L}:{mapping[L]}" for L in "ABCDEF"))
    ans = (ctx["cache"].get(ck) or {}).get("answer")
    if not isinstance(ans, dict):
        ans, err = muse_call(ctx, g["ask"], g["path"], "grid", pkey)
        if ans is None:
            out["detail"] = err
            return out
        cache_write(ctx, dict(key=ck, kind="grid", page=pkey, direction=shift, shift_px=px,
                              mapping=mapping, drawn_sig=g["dsig"], answer=ans))
    panel = parse_panel(ans)
    out["panel"] = panel
    if panel is None:
        out["status"] = "grid_null"  # a null answer is cached but never becomes a fix
        return out
    if panel == "none":
        out["status"] = "grid_none"
        return out
    k = mapping[panel]
    out["multiplier"] = k
    unit = DIRS[shift]
    dx, dy = unit[0] * k * g["est_page"], unit[1] * k * g["est_page"]
    out.update(dx=int(round(dx)), dy=int(round(dy)), rep_width=g["eff_w"], sent_width=g["sent_w"])
    # verify: the chosen shift alone, with page_audit's PAGE prompt
    vpath = os.path.join(ctx["odir"], "fix_" + safe_name(pkey) + ".jpg")
    try:
        render_numbered(g["im0"], g["eff_w"], g["drawn"], dx, dy, vpath)
    except Exception as ex:
        out["status"], out["detail"] = "render_failed", f"verify render: {type(ex).__name__}: {ex}"
        return out
    vask = ASK_PAGE.format(url=g["url"], boxes_block=boxes_block(g["drawn"]))
    vck = f"verify|{pkey}|{shift}|{px}|{g['dsig']}|{k}"
    vans = (ctx["cache"].get(vck) or {}).get("answer")
    if not isinstance(vans, dict):
        vans, err = muse_call(ctx, vask, vpath, "verify", pkey)
        if vans is None:
            out["detail"] = err
            return out
        cache_write(ctx, dict(key=vck, kind="verify", page=pkey, direction=shift, shift_px=px,
                              multiplier=k, panel=panel, drawn_sig=g["dsig"], answer=vans))
    boxes, vshift, vpx, vok = parse_page_answer(vans, g["sums"])
    n_sc = sum(1 for d in g["sums"] if d.get("scoring"))
    n_on = sum(1 for d in g["sums"] if d.get("scoring") and boxes.get(str(d["n"])) is True)
    out["verify"] = dict(shift=vshift, shift_px=vpx, page_ok=vok, scoring_on_target=f"{n_on}/{n_sc}")
    if vshift == "none" and n_on == n_sc:  # every drawn scoring box on target and no residual shift
        if k:
            out["status"] = "fixed"
            print(f"  fixed {pkey}: {shift} {px}px x{k:g} -> dx={out['dx']} dy={out['dy']} (panel {panel})",
                  flush=True)
        else:
            out["status"] = "original_confirmed"  # Muse says the audit's shift was a false positive
            print(f"  original confirmed {pkey}: panel A verified, audit shift was a false positive",
                  flush=True)
    else:
        out["status"] = "verify_failed"
        print(f"  rejected {pkey}: panel {panel} x{k:g} failed verify "
              f"(shift {vshift}, scoring on target {n_on}/{n_sc})", flush=True)
    return out


def process_candidate_safe(cand, ctx):
    try:
        return process_candidate(cand, ctx)
    except Exception as ex:  # one broken page must not kill the run
        return dict(key=cand["key"], direction=None, shift_px=None, status="render_failed",
                    panel=None, multiplier=None, dx=None, dy=None, mapping=None, verify=None,
                    detail=f"{type(ex).__name__}: {ex}")


# ---------------- sections 1b / 3 / 4: the per-episode checks ----------------

def check_episode(pqn, eid, ep, bad_frames, still_bad):
    """(drop reason, detail) or (None, None) to keep: bad frames on the oracle route, bad pages at the
    start or needed by the route, then the oracle-within-max_turns gate."""
    states = ep.get("states") or {}
    start = ep.get("start_state")
    st0 = states.get(start)
    if not isinstance(st0, dict) or not (ep.get("goal_states") or []):
        return "broken", f"start state {start!r} missing or no goal_states"
    route, reached, via = oracle_route(ep, start)
    for sid in route[1:]:
        st = states.get(sid) or {}
        if st.get("kind") == "recorded" and state_key(pqn, eid, sid, st) in bad_frames:
            return "route_bad_frame", f"route passes a bad frame at state {sid}"
    if st0.get("kind") == "graph" and state_key(pqn, eid, start, st0) in still_bad:
        return "start_bad_page", f"start state {start} sits on a still-bad page"
    for i in range(1, len(route) - 1):
        sid = route[i]
        st = states.get(sid) or {}
        if st.get("kind") == "graph" and via[i] and state_key(pqn, eid, sid, st) in still_bad:
            return "route_bad_page", f"oracle needs a scoring box on a still-bad page at state {sid}"
    cap = episode_max_turns(ep)
    steps = len(route) - 1
    if not reached:
        return "oracle_fail", f"stuck at {route[-1]} after {steps} turns (max_turns {cap})"
    if steps > cap:
        return "oracle_fail", f"needs {steps} turns > max_turns {cap}"
    return None, None


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="export_v2: parquets with column answer = episode JSON")
    ap.add_argument("--pages", required=True, help="page_audit.py's pages.jsonl")
    ap.add_argument("--frames", required=True, help="page_audit.py's frames.jsonl")
    ap.add_argument("--images-root", required=True, action="append",
                    help="dir joined with each image_path; repeat, resolved in order")
    ap.add_argument("--out-dir", required=True, help="export_v3: repaired parquets + fix_report.json")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-calls", type=int, default=0, help="cap the Muse calls made this run")
    ap.add_argument("--dry-run", action="store_true",
                    help="no API: render 3 candidate grids, print the frame-driven changes, write nothing")
    a = ap.parse_args()
    roots = [os.path.abspath(os.path.expanduser(x)) for x in a.images_root]
    odir = os.path.join(a.out_dir, "overlays")
    os.makedirs(odir, exist_ok=True)
    cache_path = os.path.join(a.out_dir, "muse_cache.jsonl")

    # ---- the audit answers ----
    prows, frows = read_rows(a.pages), read_rows(a.frames)
    bad_frames = {k for k, r in frows.items()
                  if bad_frame(r.get("ember") or {})}
    bad_page_rows = {k: r for k, r in prows.items() if page_flags(r)[2]}

    # ---- the episodes ----
    pq_names = sorted(f for f in os.listdir(a.in_dir) if f.endswith(".parquet"))
    if not pq_names:
        sys.exit(f"no *.parquet under --in-dir {a.in_dir}")
    eps, row_lists, schemas, unparsed = {}, {}, {}, collections.Counter()
    for pqn in pq_names:
        tab = pq.read_table(os.path.join(a.in_dir, pqn))
        schemas[pqn] = tab.schema
        rows = tab.to_pylist()
        row_lists[pqn] = rows
        for row in rows:
            try:
                ep = json.loads(row["answer"])
                eid = row["id"]
                if not isinstance(ep, dict):
                    raise TypeError("answer is not an episode object")
            except (KeyError, TypeError, json.JSONDecodeError):
                unparsed[pqn] += 1
                continue
            eps[(pqn, eid)] = ep
    page_keys_in_eps = {state_key(p, e, sid, st)
                        for (p, e), ep in eps.items()
                        for sid, st in (ep.get("states") or {}).items()
                        if isinstance(st, dict) and st.get("kind") == "graph"}
    unaudited = sorted(page_keys_in_eps - set(prows))
    print(f"{len(pq_names)} parquet(s) | {len(eps)} episodes | pages judged {len(prows)} "
          f"({len(bad_page_rows)} bad, {len(unaudited)} graph pages never audited) | "
          f"frames judged {len(frows)} ({len(bad_frames)} bad)", flush=True)
    if sum(unparsed.values()):
        print(f"  {sum(unparsed.values())} parquet row(s) are not episode JSON: kept untouched "
              f"({dict(unparsed)})", flush=True)

    changes = {}    # (pqn, eid) -> per-episode change record
    pending_nm = []  # moved starts whose needed_moves is (re)computed after the page fixes

    # ---- 1. bad recorded frames at the start: move the start past them, or drop ----
    for (pqn, eid) in sorted(eps):
        ep = eps[(pqn, eid)]
        states = ep.get("states") or {}
        start = ep.get("start_state")
        st0 = states.get(start) or {}
        if st0.get("kind") != "recorded" or state_key(pqn, eid, start, st0) not in bad_frames:
            continue
        chain, drop, detail = [], None, None
        seen_chain = {start}
        while True:
            if start in set(ep.get("goal_states") or []):
                drop, detail = "start_reached_goal", f"start chain reached goal state {start}"
                break
            st = states.get(start) or {}
            if st.get("kind") != "recorded" or state_key(pqn, eid, start, st) not in bad_frames:
                break  # a clean start: recorded-and-judged-good, unjudged, or a graph state
            nxt = st.get("next_state")
            if not nxt or nxt not in states or nxt in seen_chain:
                drop, detail = "start_ran_out", f"bad start {start} has no usable next_state"
                break
            chain.append(dict(frm=start, to=nxt))
            seen_chain.add(nxt)
            start = nxt
        if drop is None:
            st = states.get(start) or {}
            d = st.get("distance")
            if start in set(ep.get("goal_states") or []):
                drop, detail = "start_reached_goal", f"start chain reached goal state {start}"
            elif isinstance(d, bool) or not isinstance(d, (int, float)) or d < 1:
                drop, detail = "start_no_distance", f"new start {start} has no usable distance ({d!r})"
        rec = changes.setdefault((pqn, eid), {})
        if drop:
            rec["dropped"], rec["drop_detail"] = drop, detail
            continue
        rec["start_moved"] = chain
        rec["fields"] = {"start_state": [ep.get("start_state"), start],
                         "start_distance": [ep.get("start_distance"), int(d)],
                         "needed_moves": [ep.get("needed_moves"), None]}
        # start_state / start_distance now; needed_moves after the page fixes (the route may change)
        ep["start_state"] = start
        ep["start_distance"] = int(d)
        pending_nm.append((pqn, eid))

    # ---- 2. shifted graph pages: multiple choice, then verify ----
    cands, pcounts = select_candidates(prows)
    print(f"page-fix candidates: {pcounts['candidates']} trigger-matching, {len(cands)} to try "
          f"(skipped: mixed {pcounts['skipped_mixed']}, null {pcounts['skipped_null']}, "
          f"none+off-target {pcounts['skipped_none']}, no estimate {pcounts['skipped_no_estimate']})",
          flush=True)
    key = None if a.dry_run else open(os.path.expanduser("~/.config/meta/key")).read().strip()  # never printed
    ctx = dict(api_key=key, cache=read_rows(cache_path), cache_path=cache_path,
               lock=threading.Lock(), calls=[0], max_calls=a.max_calls or 0,
               roots=roots, odir=odir, eps=eps)

    if a.dry_run:
        for (pqn, eid) in pending_nm:  # needed_moves on unfixed pages: no API has been called
            ep = eps[(pqn, eid)]
            nm = count_url_changes(ep, oracle_route(ep, ep["start_state"])[0])
            changes[(pqn, eid)]["fields"]["needed_moves"][1] = nm
        for cand in cands[:3]:
            g = prep_grid(cand, ctx)
            if g.get("error"):
                print(f"--- candidate {cand['key']}: {g.get('fail_status')}: {g['error']}")
                continue
            print(f"--- candidate grid {cand['key']} "
                  f"(overlay {os.path.relpath(g['path'], a.out_dir)})")
            print(f"    shift {g['shift']} {g['px']}px (screenshot) ~= {g['est_page']:.1f} page px; "
                  f"letter mapping {g['mapping']}")
            print(g["ask"])
        if not cands:
            print("--- no candidate pages")
        print()
        for pqn in pq_names:
            lines = []
            for (p, eid) in sorted(eps):
                if p != pqn:
                    continue
                rec = changes.get((p, eid)) or {}
                if rec.get("start_moved"):
                    f = rec["fields"]
                    chain = " -> ".join([m["frm"] for m in rec["start_moved"]]
                                        + [eps[(p, eid)]["start_state"]])
                    lines.append(f"{eid}: start moved {chain} (start_distance {f['start_distance'][0]} "
                                 f"-> {f['start_distance'][1]}, needed_moves {f['needed_moves'][0]} "
                                 f"-> {f['needed_moves'][1]})")
                if rec.get("dropped"):
                    lines.append(f"{eid}: DROP {rec['dropped']} ({rec['drop_detail']})")
                else:
                    try:
                        reason, detail = check_episode(p, eid, eps[(p, eid)], bad_frames, set())
                    except Exception:
                        reason = None
                    if reason == "route_bad_frame":
                        lines.append(f"{eid}: DROP {reason} ({detail}) [computed without page fixes]")
            print(f"=== {pqn} (dry run; frame-driven changes only, page fixes not attempted):")
            for text in lines:
                print(f"  {text}")
            if not lines:
                print("  (no frame-driven changes)")
        print("dry run: no API calls; nothing written except the candidate-grid overlays above.")
        return

    with ThreadPoolExecutor(a.workers) as pool:
        results = list(pool.map(lambda c: process_candidate_safe(c, ctx), cands))
    res_counts = collections.Counter(r["status"] for r in results)
    fixed_pages = {r["key"]: r for r in results if r["status"] in ("fixed", "original_confirmed")}

    # ---- apply the verified shifts to every state sharing the fixed pages ----
    for (pqn, eid) in sorted(eps):
        if (changes.get((pqn, eid)) or {}).get("dropped"):
            continue
        ep = eps[(pqn, eid)]
        for sid, st in (ep.get("states") or {}).items():
            if not isinstance(st, dict) or st.get("kind") != "graph":
                continue
            fx = fixed_pages.get(state_key(pqn, eid, sid, st))
            if not fx or not fx.get("multiplier"):
                continue
            w = int(st.get("width") or 0) or fx.get("rep_width") or 1280
            est = fx["shift_px"] * w / float(fx.get("sent_width") or 1280)
            d = fx["multiplier"] * est
            ux, uy = DIRS[fx["direction"]]
            dx, dy = int(round(ux * d)), int(round(uy * d))
            if dx == 0 and dy == 0:
                continue
            for b in st.get("boxes") or []:
                b["x"] = int(b.get("x") or 0) + dx
                b["y"] = int(b.get("y") or 0) + dy
            changes.setdefault((pqn, eid), {}).setdefault("boxes_shifted", []).append(
                dict(state=sid, page=fx["key"], direction=fx["direction"], shift_px=fx["shift_px"],
                     multiplier=fx["multiplier"], dx=dx, dy=dy))

    # ---- needed_moves for the moved starts, on the fixed data ----
    for (pqn, eid) in pending_nm:
        ep = eps[(pqn, eid)]
        nm = count_url_changes(ep, oracle_route(ep, ep["start_state"])[0])
        changes[(pqn, eid)]["fields"]["needed_moves"][1] = nm
        ep["needed_moves"] = nm

    # ---- 1b / 3 / 4: bad frames on the route, bad pages, the oracle gate ----
    still_bad = set(bad_page_rows) - set(fixed_pages)
    drop_reasons = {pqn: collections.Counter() for pqn in pq_names}
    for (pqn, eid) in sorted(eps):
        rec = changes.get((pqn, eid))
        if rec and rec.get("dropped"):
            drop_reasons[pqn][rec["dropped"]] += 1
            continue
        try:
            reason, detail = check_episode(pqn, eid, eps[(pqn, eid)], bad_frames, still_bad)
        except Exception as ex:  # malformed episode data must not kill the run
            reason, detail = "broken", f"check failed: {type(ex).__name__}: {ex}"
        if reason:
            rec = changes.setdefault((pqn, eid), {})
            rec["dropped"], rec["drop_detail"] = reason, str(detail)
            drop_reasons[pqn][reason] += 1

    # ---- write the repaired parquets (same schema and columns; only `answer` changes) ----
    os.makedirs(a.out_dir, exist_ok=True)
    kept_rows = {}
    for pqn in pq_names:
        out_rows = []
        for row in row_lists[pqn]:
            ep = eps.get((pqn, row.get("id")))
            if ep is None:  # not episode JSON: kept untouched
                out_rows.append(row)
                continue
            rec = changes.get((pqn, row.get("id"))) or {}
            if rec.get("dropped"):
                continue
            if rec.get("start_moved") or rec.get("boxes_shifted"):
                row = dict(row)
                row["answer"] = json.dumps(ep, separators=(",", ":"))
            out_rows.append(row)
        pq.write_table(pa.Table.from_pylist(out_rows, schema=schemas[pqn]),
                       os.path.join(a.out_dir, pqn))
        kept_rows[pqn] = len(out_rows)

    # ---- fix_report.json + the summary ----
    tried = sum(res_counts[s] for s in
                ("fixed", "original_confirmed", "grid_none", "grid_null", "verify_failed"))
    unprocessed = sum(res_counts[s] for s in ("unprocessed", "rep_missing", "render_failed", "no_boxes"))
    splits = {}
    for pqn in pq_names:
        ids = [eid for (p, eid) in eps if p == pqn]
        splits[pqn] = dict(
            episodes=len(ids), rows_in=len(row_lists[pqn]), unparsed_rows=unparsed[pqn],
            rows_kept=kept_rows[pqn],
            kept=sum(1 for eid in ids if not (changes.get((pqn, eid)) or {}).get("dropped")),
            dropped=dict(sorted(drop_reasons[pqn].items())),
            start_moved=sum(1 for eid in ids if (changes.get((pqn, eid)) or {}).get("start_moved")),
            boxes_shifted=sum(1 for eid in ids if (changes.get((pqn, eid)) or {}).get("boxes_shifted")))
    episodes_report = {pqn: {} for pqn in pq_names}
    for (pqn, eid) in sorted(changes):
        episodes_report[pqn][eid] = changes[(pqn, eid)]
    report = dict(
        config=dict(in_dir=os.path.abspath(a.in_dir), out_dir=os.path.abspath(a.out_dir),
                    pages=os.path.abspath(a.pages), frames=os.path.abspath(a.frames),
                    images_roots=roots, workers=a.workers, max_calls=a.max_calls,
                    dry_run=False, muse_calls_this_run=ctx["calls"][0]),
        pages=dict(
            audited=len(prows), bad=len(bad_page_rows), unaudited=len(unaudited),
            candidates=pcounts["candidates"], attempted=len(cands),
            skipped=dict(mixed=pcounts["skipped_mixed"], null=pcounts["skipped_null"],
                         none_off_target=pcounts["skipped_none"], no_estimate=pcounts["skipped_no_estimate"]),
            tried=tried, grid_none=res_counts["grid_none"], grid_null=res_counts["grid_null"],
            verify_failed=res_counts["verify_failed"], fixed=res_counts["fixed"],
            original_confirmed=res_counts["original_confirmed"], unprocessed=unprocessed,
            statuses=dict(res_counts),
            fixed_pages={r["key"]: {k: r.get(k) for k in
                                    ("direction", "shift_px", "panel", "multiplier", "dx", "dy", "verify")}
                         for r in results if r["status"] == "fixed"},
            original_confirmed_pages={r["key"]: {k: r.get(k) for k in
                                                 ("direction", "shift_px", "panel", "verify")}
                                      for r in results if r["status"] == "original_confirmed"},
            failed_pages={r["key"]: {k: r.get(k) for k in
                                     ("status", "direction", "shift_px", "panel", "verify", "detail")}
                          for r in results
                          if r["status"] in ("grid_none", "grid_null", "verify_failed")},
            unprocessed_pages={r["key"]: {k: r.get(k) for k in ("status", "detail")}
                               for r in results
                               if r["status"] in ("unprocessed", "rep_missing", "render_failed", "no_boxes")}),
        splits=splits,
        episodes=episodes_report)
    with open(os.path.join(a.out_dir, "fix_report.json"), "w") as f:
        json.dump(report, f, indent=1)

    print(f"PAGES: {pcounts['candidates']} candidates | tried {tried} | fixed {res_counts['fixed']} "
          f"(+{res_counts['original_confirmed']} original confirmed) | grid none {res_counts['grid_none']} "
          f"| grid null {res_counts['grid_null']} | verify failed {res_counts['verify_failed']} "
          f"| unprocessed {unprocessed} | Muse calls this run {ctx['calls'][0]}")
    for pqn in pq_names:
        s = splits[pqn]
        dr = ", ".join(f"{k} {v}" for k, v in s["dropped"].items()) or "none"
        print(f"{pqn}: {s['episodes']} episodes | kept {s['kept']} | dropped "
              f"{sum(s['dropped'].values())} ({dr}) | start moved {s['start_moved']} | "
              f"box-shifted episodes {s['boxes_shifted']} | rows {s['rows_in']} -> {s['rows_kept']}")
    print(f"wrote {', '.join(pq_names)} + fix_report.json under {a.out_dir}; candidate grids and "
          f"verified fixes under {odir}")
    if unprocessed:
        print(f"WARNING: {unprocessed} candidate page(s) unprocessed (call budget or failed calls) are "
              f"treated as unfixed, so the export above may drop episodes a completed run would keep; "
              f"rerun the same command to finish, then use the rewritten parquets.")
    if unaudited:
        print(f"note: {len(unaudited)} graph page(s) were never audited by page_audit.py; they are "
              f"treated as good (nulls never flag); the oracle gate still ran on every kept episode.")


if __name__ == "__main__":
    main()
