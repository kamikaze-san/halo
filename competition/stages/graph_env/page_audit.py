"""Read-only audit of every captured graph page and every recorded frame in the whole-task parquets,
with Muse Ember, one call per distinct image:

  PAGE (one per distinct graph image_path, across all episodes and parquets, ~1,250): render the
  screenshot with up to 12 captured boxes outlined and numbered -- always the boxes that matter for
  scoring (INPUT/TEXTAREA with submits, boxes with a next_state), then others largest first -- and
  ask, per numbered box, on_target (does the outline sit on the control its tag/text says it marks?),
  plus page-wide shift ("none"/"up"/"down"/"left"/"right"/"mixed": where the REAL controls are
  relative to the outlines), shift_px (screenshot px) and page_ok. This catches the wt144 class of bug:
  a captured TEXTAREA sitting ~140 px below the real search bar, so a correct click scores nothing.
  FRAME (one per distinct recorded image_path that an episode starts on or passes through): the
  heldout_audit START questions -- real_page, partial_text (quote), what -- with the task of the first
  episode that uses the frame, but no task_startable question.

Failed calls are not written, so a rerun retries them; genuine null answers stay null and never
become a verdict. No scoring code is touched -- the parquets and the screenshots are only read.
call()/jpeg()/parse logic are heldout_audit.py's (goal_judge.py verbatim); the key is read the same
way (path string only, never printed, redacted from error text).

    python3 page_audit.py --parquet test.parquet [--parquet train.parquet ...] \
        --images-root DIR [--images-root DIR2 ...] --out DIR \
        [--workers 6] [--max-calls N] [--dry-run] [--limit-pages N]

Train and test images live in different roots: each image_path is resolved against the roots in
order, first hit wins. Writes <out>/pages.jsonl, <out>/frames.jsonl and <out>/overlays/ (numbered
page overlays + the frame screenshots, to spot-check). Prints totals (pages judged, page_ok false,
pages with any scoring box off target, shift histogram; frames with real_page false or partial_text),
then per parquet the episode ids that touch a bad page / bad frame, marking START states.
--dry-run renders 3 page overlays + 2 frame overlays and prints the prompts without calling the API.
"""
import argparse, base64, collections, io, json, os, re, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from PIL import Image, ImageDraw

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

ASK_FRAME = """Below is ONE screenshot from a human recording of a browsing task, the state right before a recorded action.

The task of the episode it belongs to: {task}

Judge the screenshot strictly; do not give the benefit of the doubt:
real_page: is it a normally loaded page of the task's site, with the site's real content? false for a
blank page, the browser's start / new-tab / incognito landing page, an error page, a captcha, a wall
(sign-in, consent, popup) that covers the site's content. null if unreadable.
partial_text: does a text field show text that looks cut off mid-typing -- an unfinished word or query
the recorder captured before the human finished typing? If so, quote it exactly; otherwise null.
what: at most 12 words describing the screen.

Answer with ONLY this JSON object:
{{"real_page": true|false|null, "partial_text": "<exact quote>"|null, "what": "<at most 12 words>"}}"""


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


# ---- page logic ----
def scoring_box(b):
    """A box that can score on this page (screen_replay's oracle only moves through these)."""
    return ((b.get("tag") in ("INPUT", "TEXTAREA") and bool(b.get("submits")))
            or b.get("next_state") is not None)


def pick_boxes(boxes, max_n=12):
    """The drawn boxes: every scoring box in capture order, then the rest largest first, capped."""
    # [claude] labelled boxes first (an outline with no text cannot be judged on_target): scoring+text,
    # other+text largest first, then the unlabelled scoring boxes, then the rest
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


def box_scale(st, im):
    """Boxes live in the state's own width/height pixel space; scale them onto the screenshot the
    same way heldout_audit.py's render did (one scale factor, from the widths)."""
    w = int(st.get("width") or 0) or im.width
    return im.width / float(w)


def prepare_page(it, roots, odir):
    """Render the numbered overlay and build the prompt. Returns (overlay path, prompt, drawn list)."""
    st = it["st"]
    boxes = st.get("boxes") or []
    drawn = pick_boxes(boxes)
    im = load_image(st, roots)
    s = box_scale(st, im)
    dr = ImageDraw.Draw(im)
    for n, b in enumerate(drawn, 1):
        bx, by = float(b.get("x") or 0) * s, float(b.get("y") or 0) * s
        bw, bh = float(b.get("w") or 0) * s, float(b.get("h") or 0) * s
        dr.rectangle([bx, by, bx + bw, by + bh], outline=(255, 90, 0), width=4)
        cx, cy = max(0, min(int(bx), im.width - 26)), max(0, int(by) - 18)  # number chip
        dr.rectangle([cx, cy, cx + 26, cy + 16], fill=(0, 0, 0))
        dr.text((cx + 5, cy + 2), str(n), fill=(255, 255, 0))
    img = os.path.join(odir, "page_" + safe_name(it["key"]) + ".jpg")
    im.save(img, "JPEG", quality=80)
    lines, summary = [], []
    for n, b in enumerate(drawn, 1):
        txt = " ".join(str(b.get("text") or "").split())[:60]
        lines.append(f'{n}. {b.get("tag") or "?"} "{txt}"')
        summary.append(dict(n=n, tag=b.get("tag"), text=txt, scoring=scoring_box(b),
                            x=b.get("x"), y=b.get("y"), w=b.get("w"), h=b.get("h")))
    block = ("\n".join(lines) if lines else
             "(no boxes were captured on this page; there are no outlines to judge)")
    ask = ASK_PAGE.format(url=str(st.get("url") or "?")[:160], boxes_block=block)
    return img, ask, summary


def prepare_frame(it, roots, odir):
    st = it["st"]
    img = os.path.join(odir, "frame_" + safe_name(it["key"]) + ".jpg")
    load_image(st, roots).save(img, "JPEG", quality=80)
    return img, ASK_FRAME.format(task=it["task"] or "(unknown)")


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


def build_items(eps):
    """The audit plan: one PAGE item per distinct graph image_path, one FRAME item per distinct
    recorded image_path, both deduped across all episodes and parquets. The representative state is
    the first encountered (parquet CLI order, then sorted episode id, then sorted state id); every
    (parquet, episode, state) user is kept for the per-parquet report."""
    pages, frames = {}, {}
    for (pqn, eid), ep in eps.items():
        states = ep.get("states") or {}
        start = ep.get("start_state")
        for sid in sorted(states):
            st = states[sid] or {}
            key = st.get("image_path") or f"b64:{pqn}:{eid}:{sid}"
            if st.get("kind") == "graph":
                it = pages.setdefault(key, dict(key=key, kind="page", parquet=pqn, episode=eid,
                                               state=sid, st=st, users=[]))
                it["users"].append((pqn, eid, sid))
            elif st.get("kind") == "recorded":
                is_start = sid == start
                it = frames.setdefault(key, dict(key=key, kind="frame", parquet=pqn, episode=eid,
                                                 state=sid, st=st, is_start=is_start,
                                                 task=ep.get("task") or "", users=[]))
                it["users"].append((pqn, eid, sid, is_start))
    return sorted(pages.values(), key=lambda i: i["key"]), sorted(frames.values(), key=lambda i: i["key"])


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, action="append",
                    help="episode parquet (id, answer); repeat for train and test")
    ap.add_argument("--images-root", required=True, action="append",
                    help="dir joined with each image_path; repeat, resolved in order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-calls", type=int, default=0, help="cap the Ember calls made this run")
    ap.add_argument("--dry-run", action="store_true", help="render 3 page + 2 frame overlays, print prompts, no API")
    ap.add_argument("--limit-pages", type=int, default=0, help="only check the first N distinct pages")
    a = ap.parse_args()
    roots = [os.path.abspath(os.path.expanduser(x)) for x in a.images_root]
    odir = os.path.join(a.out, "overlays")
    os.makedirs(odir, exist_ok=True)
    ppath, fpath = os.path.join(a.out, "pages.jsonl"), os.path.join(a.out, "frames.jsonl")

    eps, bad_rows = {}, 0  # (parquet name, episode id) -> episode, in parquet CLI order
    for path in a.parquet:
        pqn = os.path.basename(path)
        batch = {}
        for row in pq.read_table(path).to_pylist():
            try:
                ep = json.loads(row["answer"])
                ep["id"] = row["id"]
                batch[row["id"]] = ep
            except (KeyError, TypeError, json.JSONDecodeError):
                bad_rows += 1
        if bad_rows:
            print(f"  skipped {bad_rows} bad parquet row(s) so far (no id / not episode JSON)", flush=True)
        for eid in sorted(batch):
            eps[(pqn, eid)] = batch[eid]
    pq_names = [os.path.basename(x) for x in a.parquet]
    page_items, frame_items = build_items(eps)
    n_start_frames = sum(1 for it in frame_items if any(u[3] for u in it["users"]))
    total_pages = len(page_items)
    limited = bool(a.limit_pages) and a.limit_pages < total_pages
    if limited:
        page_items = page_items[:a.limit_pages]
    note = f" (checking the first {len(page_items)} of {total_pages})" if limited else ""
    print(f"{len(pq_names)} parquet(s) | {len(eps)} episodes | {total_pages} distinct graph pages{note} | "
          f"{len(frame_items)} distinct recorded frames "
          f"({n_start_frames} used as a start state)", flush=True)

    done = {k: set(read_rows(p).keys()) for k, p in (("page", ppath), ("frame", fpath))}
    key = None if a.dry_run else open(os.path.expanduser("~/.config/meta/key")).read().strip()  # never printed
    lock, calls = threading.Lock(), [0]

    def one(it):
        with lock:
            if it["key"] in done[it["kind"]] or (a.max_calls and calls[0] >= a.max_calls):
                return None
        try:
            if it["kind"] == "page":
                img, ask, drawn = prepare_page(it, roots, odir)
                st = it["st"]
                inputs = dict(parquet=it["parquet"], episode=it["episode"], state=it["state"],
                              url=str(st.get("url") or "")[:160], width=st.get("width"),
                              height=st.get("height"), n_boxes=len(st.get("boxes") or []),
                              n_scoring=sum(1 for b in st.get("boxes") or [] if scoring_box(b)),
                              n_users=len(it["users"]), drawn=drawn)
            else:
                img, ask = prepare_frame(it, roots, odir)
                inputs = dict(parquet=it["parquet"], episode=it["episode"], state=it["state"],
                              is_start=it["is_start"], task=(it["task"] or "")[:120],
                              n_users=len(it["users"]))
            row = dict(key=it["key"], kind=it["kind"], parquet=it["parquet"],
                       episode=it["episode"], state=it["state"], inputs=inputs,
                       overlay=os.path.relpath(img, a.out), ember={})
        except Exception as e:  # a missing image or bad row must not kill the run or become a verdict
            print(f"  failed {it['kind']} {it['key']}: {type(e).__name__}: {e} (not written; a rerun retries)",
                  flush=True)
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
            print(f"  failed {it['kind']} {it['key']}: {err or 'unreadable reply'} (not written; a rerun retries)",
                  flush=True)
            return None
        if it["kind"] == "page":
            boxes, shift, px, ok = parse_page_answer(got, inputs["drawn"])
            row["ember"] = dict(boxes=boxes, shift=shift, shift_px=px, page_ok=ok)
        else:
            row["ember"] = dict(real_page=tri(got.get("real_page")),
                               partial_text=str(got["partial_text"])[:80] if got.get("partial_text") else None,
                               what=str(got.get("what") or "")[:60])
        out = ppath if it["kind"] == "page" else fpath
        with lock:
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
        return row

    if a.dry_run:
        targets = page_items[:3] + frame_items[:2]
    else:
        targets = page_items + frame_items
    with ThreadPoolExecutor(a.workers) as pool:
        results = [r for r in pool.map(one, targets) if r]
    if a.dry_run:
        for r in results:
            print(f"--- {r['kind']} {r['key']} (episode {r['episode']}, state {r['state']}) ---")
            print(r["prompt"])
        print(f"dry run: {len(results)} overlays under {odir}; nothing written")
        return

    # ---- summary over everything judged so far (this run's rows are already in the jsonl files) ----
    prows, frows = read_rows(ppath), read_rows(fpath)
    judged_p = [it for it in page_items if it["key"] in prows]
    judged_f = [it for it in frame_items if it["key"] in frows]
    ok_false = off_pages = 0
    hist = collections.Counter()
    for it in judged_p:
        e = prows[it["key"]].get("ember") or {}
        off, nsc, bad = page_flags(prows[it["key"]])
        ok_false += e.get("page_ok") is False
        off_pages += off > 0
        hist[e.get("shift") or "null"] += 1
    rp_false = partial = 0
    bad_frames = []
    for it in judged_f:
        e = frows[it["key"]].get("ember") or {}
        if e.get("real_page") is False:
            rp_false += 1
        if e.get("partial_text"):
            partial += 1
        if e.get("real_page") is False or e.get("partial_text"):
            bad_frames.append((it, e))
    print(f"PAGES: {len(page_items)} in plan | judged {len(judged_p)} | page_ok false {ok_false} | "
          f"pages with any scoring box off target {off_pages} | shift: "
          + ", ".join(f"{k} {hist[k]}" for k in ("none", "up", "down", "left", "right", "mixed", "null")
                      if hist[k]) + f" | Ember calls this run: {calls[0]}")
    print(f"FRAMES: {len(frame_items)} in plan | judged {len(judged_f)} | real_page false {rp_false} | "
          f"partial_text {partial}")
    for it, e in bad_frames:
        u = it["users"][0]
        print(f"  bad frame {it['key']} (episode {u[1]}, state {u[2]}{' START' if u[3] else ''}): "
              f"real_page={e.get('real_page')}, partial_text={e.get('partial_text')!r}, what={e.get('what')!r}")

    # ---- per parquet: the episode ids that touch a bad page / bad frame ----
    for pqn in pq_names:
        lines = {}  # eid -> list of description strings
        for it in page_items:
            row = prows.get(it["key"])
            if not row:
                continue
            off, nsc, bad = page_flags(row)
            if not bad:
                continue
            e = row.get("ember") or {}
            for p, eid, sid in it["users"]:
                if p != pqn:
                    continue
                is_start = sid == eps.get((pqn, eid), {}).get("start_state")
                why = [f"shift {e.get('shift')}", f"{off}/{nsc} scoring boxes off target"]
                if e.get("page_ok") is False:
                    why.append("page_ok false")
                lines.setdefault(eid, []).append(
                    f"page {it['key']} (state {sid}{', START' if is_start else ''}): " + "; ".join(why))
        for it in frame_items:
            row = frows.get(it["key"])
            if not row:
                continue
            e = row.get("ember") or {}
            if not (e.get("real_page") is False or e.get("partial_text")):
                continue
            for p, eid, sid, is_start in it["users"]:
                if p != pqn:
                    continue
                why = []
                if e.get("real_page") is False:
                    why.append("real_page false")
                if e.get("partial_text"):
                    why.append(f"partial_text {e['partial_text']!r}")
                lines.setdefault(eid, []).append(
                    f"frame {it['key']} (state {sid}{', START' if is_start else ''}): " + "; ".join(why))
        if not lines:
            print(f"=== {pqn}: no episode touches a bad page or bad frame")
            continue
        print(f"=== {pqn}: episodes touching a bad page / bad frame ({len(lines)}):")
        for eid in sorted(lines):
            print(f"  {eid}:")
            for text in lines[eid][:6]:
                print(f"    {text}")
            if len(lines[eid]) > 6:
                print(f"    ... and {len(lines[eid]) - 6} more")
    unj = len(page_items) - len(judged_p) + len(frame_items) - len(judged_f)
    print(f"rerun the same command to judge the rest ({unj} unjudged; resume-safe; "
          f"spot-check {odir}; nulls never became a verdict)")


if __name__ == "__main__":
    main()
