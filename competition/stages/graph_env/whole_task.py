"""Whole-task replay episodes for the picked recordings of one data folder (the trial's 20 or the scale
pipeline's hundreds; --out selects it), in the ScreenReplayEnvironment
format and loaded by screen_replay.py itself (its additions: the optional per-episode "partial_credit"
factor, 0.5 here, multiplies the non-goal partial score; opt-in "allow_go_back" adds the go_back action
and its prompt clause via screen_replay.system_prompt_for; per-episode "max_turns" overrides the env's
turn cap. Episodes without the fields behave exactly as before).

  steps          dump the raw recorded steps (with params) of the picked recordings from the local Molmo
                 shards into whole_task/steps_raw.jsonl, and print the params of one step per action kind,
                 the extracted click points and the local screenshot coverage. The point field of a click
                 step is the one thing this file cannot know in advance: it reads params.point / params.x+y /
                 params.bbox (center); confirm the printed example and switch --point-order/--point-units if
                 the extraction looks wrong. No capture, no network.
  sheets         the mechanical step chain per recording (see build_chain), then one side-by-side JPG per
                 chain step under whole_task/sheets/ (LEFT: the recording's screenshot at that step with the
                 person's action drawn; RIGHT: today's capture of the step's address, or a gray NOT CAPTURED
                 panel), plus labels_request.jsonl and INSTRUCTIONS.txt. A separate vision model writes
                 whole_task/labels.jsonl (first labeller) or whole_task/labels_muse.jsonl (label_muse.py;
                 read FIRST by build, first row wins per (id, step)): one row per request row,
                 {"id", "step", "today_matches", "sensible", "bad_step", "submit_only"} (muse omits
                 bad_step/submit_only; the offline labeller omits sensible).
  build          whole_task/episodes.jsonl from steps_raw + labels + graph.json + pages_meta.json. Rules:
                   - the chain folds a click on the field + typing + Enter / the address-changing search
                     click into ONE typing step (the submit lands on the results; no separate submit step);
                     goto to the same address (the initial navigation) and the trailing reading steps on the
                     goal page are dropped; the goal is the last recorded address (its slices, or the
                     recording's screenshot after the last move when that page is not captured or its
                     landing step is not labelled today_matches)
                   - a step is today's captured page under graph rules only if its address is captured, the
                     label says today_matches AND the move really exists on today's page (a resolving link
                     box / a text box); otherwise the recording's own screenshot with the person's action
                     (recorded rules). No task is dropped because a later page does not match. A recorded
                     step whose screenshot is missing is skipped with a printed reason; if it is a move
                     (or the goal shot), the task is dropped with that reason -- never silently ungraded
                   - a link that jumps ahead may skip only link moves on today-matched pages: no typing,
                     filtering (same path, query-only move) or recorded-screen step may be skipped. Side
                     pages are included only when a click on them would actually move under these same
                     rules (a way back that the episode really offers); otherwise that click does nothing
                   - score 1.0 at the goal (episode ends), else partial_credit * closed / start_distance at
                     the final state; max_turns = start_distance + 2; at most 8 path steps (longer chains
                     start later) and midway variants starting 2 and 3 steps from the end
                   - junk filter (muse labels, sensible: false): click/link/press steps are skipped, the
                     detour's address change attaching to the previous kept MOVE only (a scroll or stray
                     click must never become a free navigation; without an honest carrier the junk link is
                     kept as a graded click); not-sensible scrolls are kept (dropping one breaks screen
                     continuity); typing/submit steps are never dropped, but no episode may start on or
                     before a not-sensible one. Each episode embeds only the states reachable from its
                     start (see reachable_states); episodes are streamed to disk, not accumulated
                   - goals: <out>/goal_judge.jsonl (goal_judge.py [--strict], Muse Ember judging every
                     captured page of the task's site plus its path addresses) is REQUIRED -- the goal
                     means any page Ember confirmed complete and the recorded end no longer counts by
                     itself (--legacy-goal restores the old recorded-end goal on purpose; the build
                     also refuses while site pages are unjudged, --allow-unjudged overrides). The chain
                     family is kept only when the chain's final address is confirmed; confirmed
                     PATH pages' slices become extra goal states (alternatives on the route count,
                     shortcut rules unchanged), but a confirmed SIDE page is not a chain goal: side
                     links are exempt from the path rules, so one linked from the start page would be
                     a one-click solve that skips the recorded route. A graph family (wtNNg*): start
                     on today's capture of the recording's first address, goal = all confirmed pages,
                     state space = the task's captured site subgraph with every captured transition
                     (links, fragment jumps, scrolls, the task's own typed queries with captured
                     results); distance = the shortest route over env-clickable boxes only (topmost),
                     starts 2 and 3 steps from the goal along it (history matching the screen), at
                     most 3 episodes, distance 1..8, a start on a goal is dropped. Covers tasks whose
                     recorded end is NOT confirmed but another captured page is. Run whole_run.py
                     oracle after every build: it is the gate that proves solvability.
                   - --holdout-tasks N --split-seed S: whole sites move to a test split until N test
                     tasks; split.json is reused while the built task set and N hold, and is
                     recomputed (with a printed note) once either changes
  sample_clicks  side pages chosen by our own model: for every captured path page, the same prompt and image
                 the env would show, --samples replies from model_server.py, click points mapped to every
                 link of the raw capture, ranked by hit count, terms/privacy/cookie/login/social links
                 dropped, --max-side per page. With --go the wanted ones are captured with whole_trial's
                 capture code under --max-credits and appended to graph.json / pages_meta.json (rerun build
                 afterwards). Sampling is cached per page, so --go resumes.
  export         whole_task/export/{train,test}.parquet (columns id, prompt, kind, host, answer; kind is
                 always "whole_task" -- cut_replay_episodes.py must NOT run on this parquet) plus
                 replay_images.tar (every episode image under its image_path; unpack it as the images
                 root, e.g. ./data/<data-name>/images). Refuses to finish if the schema differs from an
                 existing pack_replay_train parquet.

  python3 whole_task.py steps|sheets|build|sample_clicks|export [--out DIR] [--labels F ...] [--go] [--port N]
                 [--holdout-tasks N] [--split-seed S]
"""
import argparse, collections, glob, gzip, hashlib, json, os, re, shutil, sys, traceback
from collections import deque

from PIL import Image, ImageDraw

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.expanduser("~/Downloads/halo-data/whole_trial")  # window_fetch.DATA/whole_trial, as whole_trial.OUT_DIR
MAX_STEPS = 8
PARTIAL_CREDIT = 0.5
TYPE_KEYS = ("text", "value")
INPUT_TAGS = ("INPUT", "TEXTAREA")
BANNED_SIDE = re.compile(
    r"(terms|privacy|cookie|consent|login|log-?in|sign-?in|sign-?up|register|password|facebook|twitter|"
    r"instagram|tiktok|youtube|linkedin|pinterest|social|newsletter|subscribe|unsubscribe|do ?not ?sell)", re.I)


def task_dir(out):
    return os.path.join(out, "whole_task")


def _heavy():
    """halo-private imports (whole_trial pulls window_fetch / firecrawl_capture / molmo_env / traj_feasibility).
    Every subcommand needs them (sheets/build included); only the pure helpers above stay importable
    outside the halo venv (requests/check_chains.py uses those)."""
    for p in (os.path.expanduser("~/Downloads/halo-work/halo-private"),
              os.path.abspath(os.path.join(_HERE, "..", "gemini", "scratch")), _HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    import whole_trial as wt
    return wt


def norm_fns():
    """(tnorm, strip_tracking, unwrapped) exactly as whole_trial's resolver uses them."""
    _heavy()
    from molmo_env import strip_tracking, unwrapped
    from traj_feasibility import norm as tnorm
    return tnorm, strip_tracking, unwrapped


class TaskError(Exception):
    pass


# ---------------------------------------------------------------- pure step helpers (no halo imports)
def step_text(step):
    p = step.get("params") or {}
    for k in TYPE_KEYS:
        v = p.get(k)
        if isinstance(v, str) and v.strip():
            return " ".join(v.split())
        if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            s = "".join(v)
            if s.strip():
                return " ".join(s.split())
    return None


def step_key(step):
    p = step.get("params") or {}
    return str(p.get("key") or p.get("keys") or "Enter")


def scroll_dir(step):
    p = step.get("params") or {}
    d = p.get("direction")
    if isinstance(d, str) and d.strip():
        return "up" if d.strip().lower() in ("up", "-1") else "down"
    for k in ("delta_y", "dy", "y", "scroll_y"):
        v = p.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return "down" if v >= 0 else "up"
    return "down"


def extract_point(step, w, h, order="xy", units="auto"):
    """The person's click point in screenshot pixels, or None. Reads params.point / params.x+y / params.bbox
    (center); --point-order/--point-units switch the interpretation (the steps subcommand prints raw steps
    so the reading can be confirmed)."""
    p = step.get("params") or {}
    pt = None
    for key in ("point", "click_point", "xy", "coords", "position"):
        v = p.get(key)
        if (isinstance(v, (list, tuple)) and len(v) == 2
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)):
            pt = [float(v[0]), float(v[1])]
            break
    if pt is None:
        x, y = p.get("x"), p.get("y")
        if (isinstance(x, (int, float)) and not isinstance(x, bool)
                and isinstance(y, (int, float)) and not isinstance(y, bool)):
            pt = [float(x), float(y)]
    if pt is None:
        b = p.get("bbox") or p.get("box")
        if isinstance(b, (list, tuple)) and len(b) >= 4 and all(isinstance(v, (int, float)) for v in b[:4]):
            pt = [float(b[0]) + float(b[2]) / 2.0, float(b[1]) + float(b[3]) / 2.0]
    if pt is None:
        return None
    if order == "yx":
        pt = [pt[1], pt[0]]
    if units == "auto":
        units = "norm" if all(0.0 <= v <= 1.0 for v in pt) else "px"
    if units == "norm":
        pt = [pt[0] * w, pt[1] * h]
    return [min(max(pt[0], 0.0), float(w)), min(max(pt[1], 0.0), float(h))]


def point_box(pt, w, h, r=15):
    x0, y0 = max(0, int(round(pt[0])) - r), max(0, int(round(pt[1])) - r)
    x1, y1 = min(int(w), int(round(pt[0])) + r), min(int(h), int(round(pt[1])) + r)
    return [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]


def step_bbox(step, w, h):
    """The raw step's own element box (MolmoWeb records one per step) clipped to the screenshot, or None."""
    b = step.get("bbox")
    if (isinstance(b, (list, tuple)) and len(b) >= 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in b[:4])
            and b[2] > 0 and b[3] > 0):
        x0, y0 = max(0, int(round(b[0]))), max(0, int(round(b[1])))
        x1, y1 = min(int(w), int(round(b[0] + b[2]))), min(int(h), int(round(b[1] + b[3])))
        if x1 > x0 and y1 > y0:
            return [x0, y0, x1 - x0, y1 - y0]
    return None


def click_expected_box(step, pt, w, h):
    """The recorded element box when the extracted point lies in it, else a box around the point."""
    bb = step_bbox(step, w, h)
    if bb is not None and pt is not None and (bb[0] <= pt[0] <= bb[0] + bb[2] and bb[1] <= pt[1] <= bb[1] + bb[3]):
        return bb
    return point_box(pt, w, h) if pt is not None else bb


def topmost(st, i):
    """True when slice state st's box i is the box screen_replay._hit_box returns at its own center
    (tolerance 0): the env's own clickability rule."""
    b = st["boxes"][i]
    cx, cy = b["x"] + b["w"] / 2.0, b["y"] + b["h"] / 2.0
    hits = [x for x in st["boxes"] if x["x"] <= cx <= x["x"] + x["w"] and x["y"] <= cy <= x["y"] + x["h"]]
    return bool(hits) and min(hits, key=lambda x: x["w"] * x["h"]) is b


def build_chain(steps, addrs, enter_keys=("enter", "return")):
    """The recording as an ordered chain of steps, folding exactly as molmo_capture.units: a click on the
    field + the typing + the Enter press or the address-changing search click become ONE typing step
    (kind submit when the address changes, else kind type); consecutive typing steps merge; goto to the
    same address (the initial navigation) is dropped. Trailing reading steps on the goal page are dropped
    (they serve the ungraded answer). Returns (chain, error)."""
    n = len(steps)
    after = lambda i: addrs[i + 1] if i + 1 < n else None
    chain, i = [], 0
    while i < n:
        s, name, here = steps[i], steps[i].get("name"), addrs[i]
        if name == "send_msg_to_user":
            i += 1
            continue
        if name in ("goto", "browser_nav"):
            if after(i) in (here, None):
                i += 1
                continue
            chain.append(dict(kind="goto", first=i, last=i, src=here, dst=after(i)))
            i += 1
            continue
        if name == "keyboard_type":
            src = here
            if i > 0 and steps[i - 1].get("name") == "click" and addrs[i - 1] not in (here, None):
                # instant search (NPR-style): the field was focused on the previous page and the box
                # navigated while typing, so the typing step's own address is already the results
                # page. Attribute the group to the page the field was focused on -- otherwise the
                # typed-query edge starts on the results page and the start page loses its only
                # search edge (the whole task then drops for "no route"). The focus-click fold below
                # still applies: the previous click is on that same page, directly before the group.
                src = addrs[i - 1]
            j, texts = i, []
            while j < n and steps[j].get("name") == "keyboard_type" and addrs[j] == here:
                t = step_text(steps[j])
                if t and (not texts or texts[-1] != t):
                    texts.append(t)
                j += 1
            if j < n and steps[j].get("name") == "keyboard_press" and addrs[j] == here \
                    and step_key(steps[j]).strip().lower() in enter_keys:
                j += 1
            if j < n and steps[j].get("name") == "click" and addrs[j] == here and after(j) not in (here, None):
                j += 1  # the search button: the address changes right after this click
            dst = after(j - 1)
            kind = "submit" if dst not in (src, None) else "type"
            chain.append(dict(kind=kind, first=i, last=j - 1, src=src,
                              dst=dst if kind == "submit" else None, text=" ".join(texts) or None))
            i = j
            continue
        if name in ("scroll", "scroll_at"):
            chain.append(dict(kind="scroll", first=i, last=i, src=here, dst=None, direction=scroll_dir(s)))
            i += 1
            continue
        if name == "keyboard_press":
            chain.append(dict(kind="press", first=i, last=i, src=here, dst=None, key=step_key(s)))
            i += 1
            continue
        if name == "click":
            chain.append(dict(kind="link" if after(i) not in (here, None) else "click",
                              first=i, last=i, src=here, dst=after(i)))
            i += 1
            continue
        chain.append(dict(kind="other", first=i, last=i, src=here, dst=None, name=str(name)))
        i += 1
    out = []
    for c in chain:  # the click immediately before a typing group is that step's focus click
        if (c["kind"] in ("type", "submit") and out and out[-1]["kind"] == "click"
                and out[-1]["src"] == c["src"] and out[-1]["last"] == c["first"] - 1):
            c["focus_raw"] = out.pop()["first"]
        out.append(c)
    moves = [k for k, c in enumerate(out) if c["dst"]]
    if not moves:
        return out, "no address-changing step"
    return out[: moves[-1] + 1], None


def apply_labels(mech, labels, addrs):
    """labels: {mech position: row}. bad_step drops a non-move; submit_only folds a click/press into the
    preceding typing step (making it the submit when the address then changes)."""
    n_raw = len(addrs)
    addr_after = lambda idx: addrs[idx + 1] if idx + 1 < n_raw else None
    out, warns = [], []
    for pos, c in enumerate(mech, 1):
        lab = labels.get(pos) or {}
        if lab.get("bad_step"):
            if c["dst"]:
                warns.append(f"step {pos} ({c['kind']}) changes the address; bad_step ignored")
            else:
                continue
        if lab.get("submit_only"):
            if c["kind"] in ("submit", "type"):
                warns.append(f"step {pos}: submit_only on a typing step; ignored, step kept")
            else:
                prev = out[-1] if out else None
                if (prev is not None and prev["kind"] == "type" and prev["src"] == c["src"]
                        and c["kind"] in ("link", "press", "click")):
                    prev["last"] = c["last"]
                    nxt = addr_after(c["last"])
                    if c["kind"] == "link":
                        prev["kind"], prev["dst"] = "submit", c["dst"]
                    elif nxt not in (None, prev["src"]):
                        prev["kind"], prev["dst"] = "submit", nxt
                    continue  # folded into the typing step: the submit itself is gone from the chain
                warns.append(f"step {pos}: submit_only without a preceding typing step; dropped")
                continue
        c["pos"] = pos
        out.append(c)
    for ci, c in enumerate(out):
        c["ci"] = ci
    return out, warns


def apply_sensible(chain, labels):
    """The muse labeller's sensible:false skips click/link/press steps: the previous kept action leads
    straight to the screen of the next kept step, and a junk step's address change attaches to the
    previous kept step -- but only when that step is already a navigation; attaching it to a scroll or a
    same-address click would make any down-scroll (or stray click) navigate, a free move with a history
    line that contradicts the screen. When no honest carrier exists the junk link is kept as a graded
    non-move click (the only thing that can carry the address change); a junk link at the chain head is
    dropped and the episode starts at the next kept step. Not-sensible scrolls are kept: dropping one
    mid-segment makes the screen change with no action, and a scroll is scored on direction only.
    Typing and submit steps are never dropped; a not-sensible one only forces every episode start after
    it (a task whose only remaining start is on it is dropped -- the labeller called the typed query
    wrong, so replaying it from its start would train garbage). Graph moves and recorded steps live in
    the same chain, so both are filtered alike. Returns (chain, index of the first not-sensible typing
    step or None, warns)."""
    out, warns, first_bad_type = [], [], None
    last_move_i = max((i for i, c in enumerate(chain) if c.get("dst")), default=-1)
    for i, c in enumerate(chain):
        bad = (labels.get(c["pos"]) or {}).get("sensible") is False
        if bad and c["kind"] in ("click", "link", "press"):
            if c["dst"] and out and out[-1].get("dst"):
                out[-1]["dst"] = c["dst"]  # the detour's address change comes along
                warns.append(f"step {c['pos']} ({c['kind']}) not sensible: skipped, dst -> previous move")
                continue
            if c["dst"] and i == last_move_i:
                # the last move carries the goal address: it is kept as a graded move, whatever the
                # label says -- dropping or stripping it would end the chain on a non-move and move
                # the goal to an earlier address
                warns.append(f"step {c['pos']} ({c['kind']}) not sensible: kept -- the last move carries the goal")
                out.append(c)
                continue
            if c["dst"] and out:
                c = dict(c, dst=None)  # kept as the graded carrier; a scroll must not become a move
                warns.append(f"step {c['pos']} ({c['kind']}) not sensible: kept as the only carrier of its address change")
                out.append(c)
            else:
                warns.append(f"step {c['pos']} ({c['kind']}) not sensible: skipped")
            continue
        if bad and c["kind"] == "scroll":
            warns.append(f"step {c['pos']} (scroll) not sensible: kept (dropping breaks screen continuity)")
        if bad and c["kind"] in ("submit", "type") and first_bad_type is None:
            first_bad_type = len(out)
        out.append(c)
    for ci, c in enumerate(out):
        c["ci"] = ci
    return out, first_bad_type, warns


def reachable_states(states, start, goals):
    """Only the states the env can actually present from this start: BFS over every relation _step_graph
    and _step_recorded follow (recorded next_state, graph scroll links, click box targets and their
    submit targets), plus the start and goal states. The env checks membership before every move, so an
    accidentally missing state would be an inert click, not a crash -- but the BFS follows exactly the
    fields the env reads. This is what keeps the m2/m3 variants (and the file) small."""
    keep, dq = set(goals) | {start}, deque(set(goals) | {start})
    while dq:
        u = dq.popleft()
        st = states.get(u)
        if st is None:
            continue
        nxt = []
        if st.get("kind") == "recorded":
            nxt.append(st.get("next_state"))
        nxt.extend((st.get("scroll") or {}).values())
        for b in st.get("boxes") or []:
            if b.get("next_state"):
                nxt.append(b["next_state"])
            for s in b.get("submits") or []:
                if s.get("next_state"):
                    nxt.append(s["next_state"])
        for v in nxt:
            if v and v in states and v not in keep:
                keep.add(v)
                dq.append(v)
    return {k: states[k] for k in states if k in keep}


def segments(chain):
    """[{addr, steps, move}] in chain order; a move's action belongs to its source segment and opens the
    next one; the goal segment (the last address) has no steps."""
    segs = []
    for c in chain:
        if not segs or segs[-1]["addr"] != c["src"]:
            segs.append(dict(addr=c["src"], steps=[], move=None))
        segs[-1]["steps"].append(c)
        if c["dst"]:
            segs[-1]["move"] = c
            segs.append(dict(addr=c["dst"], steps=[], move=None))
    return segs


def is_filter(move):
    """A URL-changing move that only changes the query (same path): a filtering step."""
    return move["src"].partition("?")[0] == move["dst"].partition("?")[0] and move["src"] != move["dst"]


def history_line(c, n):
    k = c["kind"]
    if k in ("link", "click"):
        return f"{n}. click() - I clicked a link."
    if k == "submit":
        return f'{n}. keyboard_type(text="{(c.get("text") or "")[:60]}") - I typed and submitted the query.'
    if k == "type":
        return f'{n}. keyboard_type(text="{(c.get("text") or "")[:60]}") - I typed into the field.'
    if k == "press":
        return f"{n}. keyboard_press({c.get('key', '')}) - I pressed {c.get('key', '')}."
    if k == "scroll":
        return f"{n}. scroll({c['direction']}) - I scrolled {c['direction']}."
    return f"{n}. {k}() - I did {k}."


def format_prompt(task, hist):
    return f"Task: {task}\nSteps so far:\n" + ("\n".join(hist[-6:]) or "none") + "\nNext step JSON:"


def make_expected(c, steps, w, h, opts):
    kind = c["kind"]
    exp = {"width": w, "height": h, "bbox": None}
    if kind in ("link", "click"):
        s = steps[c["first"]]
        pt = extract_point(s, w, h, opts.point_order, opts.point_units)
        if pt is None:
            raise TaskError(f"no readable click point on raw step {c['first']}; check --point-order/--point-units")
        exp.update(name="click", params={"x": int(round(pt[0])), "y": int(round(pt[1]))},
                   bbox=click_expected_box(s, pt, w, h))
        return exp
    if kind in ("submit", "type"):
        if not c.get("text"):
            raise TaskError(f"typing step without readable text (raw step {c['first']})")
        if c.get("focus_raw") is not None:
            f = steps[c["focus_raw"]]
            fpt = extract_point(f, w, h, opts.point_order, opts.point_units)
            exp["bbox"] = click_expected_box(f, fpt, w, h)
        exp.update(name="keyboard_type", params={"text": c["text"]})
        return exp
    if kind == "press":
        exp.update(name="keyboard_press", params={"key": c.get("key") or "Enter"})
        return exp
    if kind == "scroll":
        exp.update(name="scroll", params={"delta_y": 600 if c.get("direction") != "up" else -600})
        return exp
    if kind == "goto":
        exp.update(name="goto", params={"url": str(steps[c["first"]].get("url") or "")})
        return exp
    raise TaskError(f"cannot build an expected action for kind {kind!r}")


def server_generate(port, system, prompt, image, temperature, n, max_tokens=600, timeout=7200):
    import urllib.request
    body = json.dumps(dict(system=system, prompt=prompt, image=image, temperature=temperature,
                          n=n, max_tokens=max_tokens)).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.load(r)
    except Exception as e:
        sys.exit(f"model server error ({e}); start graph_env/model_server.py in the mlx venv first")
    if "replies" not in out:
        sys.exit(f"model server error: {out.get('error')}")
    return out["replies"]


# ---------------------------------------------------------------- graph context (halo venv: tnorm lives in halo-private)
class Ctx:
    def __init__(self, out, graph, meta):
        self.out = out
        self.pages = graph["pages"]            # address key -> pid
        self.gstates = graph["states"]         # "pid:k" -> slice state (molmo_capture format)
        self.meta = meta
        self._slices = collections.defaultdict(list)
        for st in graph["states"].values():
            self._slices[st["page"]].append(st)
        for v in self._slices.values():
            v.sort(key=lambda s: s["k"])
        self._key_of = {pid: k for k, pid in graph["pages"].items()}
        tnorm, strip, unwrapped = norm_fns()
        by_clean = {}
        for url, pid in self.pages.items():
            c = strip(url)
            if c in by_clean and by_clean[c] != pid:
                by_clean[c] = None
            else:
                by_clean[c] = pid

        def resolve(href):
            addr = tnorm(href or "")
            if addr in self.pages:
                return self.pages[addr]
            c = strip(addr)
            if c in by_clean:
                return by_clean[c]
            for t in unwrapped(href):
                if t in self.pages:
                    return self.pages[t]
                if by_clean.get(strip(t)) is not None:
                    return by_clean[strip(t)]
            return None
        self.resolve = resolve
        self._sizes = {}

    def slices(self, pid):
        return self._slices.get(pid) or []

    def n_slices(self, pid):
        return len(self._slices.get(pid) or [])

    def key_of(self, pid):
        return self._key_of.get(pid)

    def link_exists(self, pid_src, pid_dst):
        for st in self.slices(pid_src):
            for i, b in enumerate(st["boxes"]):
                if (b.get("href") or "").startswith("http") and self.resolve(b["href"]) == pid_dst and topmost(st, i):
                    return True
        return False

    def input_exists(self, pid):
        for st in self.slices(pid):
            for i, b in enumerate(st["boxes"]):
                if b.get("tag") in INPUT_TAGS and topmost(st, i):
                    return True
        return False

    def anchor_slice(self, pid, jump_y):
        best = 0
        for st in self.slices(pid):
            if st["scroll_y"] <= jump_y < st["scroll_y"] + st["height"]:
                return st["k"]
            if jump_y >= st["scroll_y"] + st["height"]:
                best = st["k"]
        return best

    def shot(self, sid, i):
        """(w, h, path relative to --out) of the recorded screenshot; window_fetch's local copy is copied
        in so every image resolves under one root."""
        rel = f"rec/{sid[:20]}_{int(i):03d}.jpg"
        p = os.path.join(self.out, rel)
        if not os.path.exists(p):
            wt = _heavy()
            alt = wt.local_shot(sid, int(i))
            if alt and os.path.exists(alt):
                shutil.copyfile(alt, p)
        if not os.path.exists(p):
            raise TaskError(f"missing recorded screenshot {rel}; run whole_trial.py fetch --go first")
        if rel not in self._sizes:
            with Image.open(p) as im:
                self._sizes[rel] = im.size
        return self._sizes[rel][0], self._sizes[rel][1], rel

    def side_links(self, sid, path_addrs):
        """(candidates, links): this task's captured side pages hanging off its path addresses, and per
        side page the set of pids its boxes resolve to. Whether a resolved link is an action the episode
        offers is build_task's decision (jump rules), not this one."""
        path_set = set(path_addrs)
        cand = [k for k, m in self.meta.items()
                if m.get("kind") == "side" and m.get("sid") == sid and m.get("src") in path_set and k in self.pages]
        links = {}
        for k in cand:
            tgt = set()
            for st in self.slices(self.pages[k]):
                for b in st["boxes"]:
                    if (b.get("href") or "").startswith("http"):
                        q = self.resolve(b["href"])
                        if q is not None:
                            tgt.add(q)
            links[k] = tgt
        return cand, links


# ---------------------------------------------------------------- episode construction
def build_task(ti, rec, raw, labels, ctx, opts, goal_addrs=None):
    """The chain family. goal_addrs: the address keys Ember confirmed complete (goal_judge.jsonl), or
    None to fall back to today's behaviour (the recorded end address is the goal). With goal_judge, the
    chain is kept only when its final address is confirmed, and every confirmed captured page's slices
    become goal states too (alternatives count, shortcut rules unchanged)."""
    if goal_addrs is not None and not goal_addrs:
        raise TaskError("no confirmed goal page (goal_judge)")
    steps, addrs = raw["steps"], raw["urls"]
    shot_i_of = lambda idx: int(steps[idx].get("i", idx + 1))
    mech, err = build_chain(steps, addrs)
    if err:
        raise TaskError(err)
    chain, warns = apply_labels(mech, labels, addrs)
    chain, first_bad_type, junk = apply_sensible(chain, labels)
    warns += junk
    if not chain:
        raise TaskError("every step is skipped (junk/not sensible)")
    if not any(c.get("dst") for c in chain):
        raise TaskError("no address-changing step left after the sensible filter")
    segs = segments(chain)
    if len({s["addr"] for s in segs}) != len(segs):
        warns.append("the path visits an address twice; jump rules use its first visit")
    pages = ctx.pages

    # segment representation: today's page only when captured, matched, and the move really exists there
    for seg in segs:
        A, m = seg["addr"], seg["move"]
        ok = A in pages and all((labels.get(c["pos"]) or {}).get("today_matches") for c in seg["steps"])
        if ok and m is not None:
            if m["kind"] == "link" and m["dst"] in pages:
                ok = ctx.link_exists(pages[A], pages[m["dst"]])
            elif m["kind"] == "submit" and m["dst"] in pages:
                ok = ctx.input_exists(pages[A])
            else:
                ok = False
        seg["graph"] = bool(ok)
        seg["kept"] = [c for c in seg["steps"] if c["dst"] or not seg["graph"]]

    # the goal page obeys its own label -- the today_matches of the step that lands on it; a mismatched
    # or unlabelled goal falls back to the recorded screenshot after the last move, never to a bare URL
    if len(segs) >= 2 and segs[-1]["graph"]:
        landing = segs[-2]["move"]
        if landing is None or not (labels.get(landing["pos"]) or {}).get("today_matches"):
            segs[-1]["graph"] = False

    # recorded steps need their screenshot: a missing one skips the step (or the task, when the step is a
    # move) with the reason printed -- a step is never kept without the image it is graded against
    for seg in segs:
        if seg["graph"]:
            continue
        keep = []
        for c in seg["kept"]:
            try:
                ctx.shot(rec["sample_id"], shot_i_of(c.get("focus_raw", c["first"])))
            except TaskError as e:
                if c["dst"]:
                    raise TaskError(f"move step {c['pos']}: {e}") from None
                warns.append(f"step {c['pos']} skipped: {e}")
                continue
            keep.append(c)
        seg["kept"] = keep

    entries = {}
    for si, seg in enumerate(segs):
        if seg["graph"]:
            entries[si] = f"g{pages[seg['addr']]}:0"
        elif seg["kept"]:
            entries[si] = f"r{ti}:{seg['kept'][0]['pos']}"
        elif seg["move"] is None:
            entries[si] = f"r{ti}:goal"  # the goal address: not captured or not matched
        else:
            raise TaskError(f"segment {seg['addr']} lost all its steps")

    states, edges, goal_states = {}, collections.defaultdict(set), []
    path_pos = {}
    for si, seg in enumerate(segs):
        if seg["addr"] in pages:
            path_pos.setdefault(pages[seg["addr"]], si)

    def jump_ok(i, j):
        for x in range(i, j):
            seg, m = segs[x], segs[x]["move"]
            if not seg["graph"] or m is None or m["kind"] != "link" or is_filter(m):
                return False
        return True

    def path_target_ok(q, owner_si):
        """Would a click to path page q be allowed from owner's page? (target_for's own path rule.)"""
        j = path_pos[q]
        if owner_si is None:
            return j <= min(path_pos.values())
        return j <= owner_si or j == owner_si + 1 or jump_ok(owner_si, j)

    def target_for(q, si_owner):
        if q in path_pos:
            return entries[path_pos[q]] if path_target_ok(q, si_owner) else None
        if q in side_pids:
            return f"g{q}:0"
        return None

    # side pages count only when a click on them would really move under those same rules: the way back
    # must be an action the episode offers, not just any captured link (fixpoint: path action, or an
    # action to another side page that already has one)
    cand, links = ctx.side_links(rec["sample_id"], [s["addr"] for s in segs])
    sides = set()
    changed = True
    while changed:
        changed = False
        kept_pids = {pages[k] for k in sides if k in pages}
        for k in cand:
            if k in sides:
                continue
            src_addr = ctx.meta.get(k, {}).get("src")
            owner_si = path_pos.get(pages.get(src_addr)) if src_addr in pages else None
            if any((q in path_pos and path_target_ok(q, owner_si)) or q in kept_pids for q in links[k]):
                sides.add(k)
                changed = True
    side_pids = {pages[k] for k in sides if k in pages}

    submits_by_page = collections.defaultdict(list)
    for si, seg in enumerate(segs):
        m = seg["move"]
        if seg["graph"] and m is not None and m["kind"] == "submit":
            submits_by_page[pages[seg["addr"]]].append({"text": m.get("text") or "", "next_state": entries[si + 1]})

    def emit_boxes(st, si_owner, pid, subs):
        boxes = []
        for i, b in enumerate(st["boxes"]):
            nxt = None
            if (b.get("href") or "").startswith("http"):
                q = ctx.resolve(b["href"])
                if q is not None:
                    if q == pid:
                        # a same-page link: only a recorded fragment target (jump_y) is a real action;
                        # anything else must not fake a navigation to the top slice
                        if b.get("jump_y") is not None:
                            k = ctx.anchor_slice(pid, b["jump_y"])
                            nxt = f"g{pid}:{k}" if k is not None and k != st["k"] else None
                    else:
                        nxt = target_for(q, si_owner)
            e = dict(x=b["x"], y=b["y"], w=b["w"], h=b["h"], tag=b.get("tag") or "",
                     text=(b.get("text") or "")[:120], next_state=nxt)
            if nxt and topmost(st, i):
                # only a box the env can actually hit at its own center counts toward distance: a
                # box fully covered by a smaller one is unreachable for the oracle's center click,
                # and an edge through it would make the episode unsolvable in its own max_turns
                edges[f"g{pid}:{st['k']}"].add(nxt)
            if b.get("tag") in INPUT_TAGS and subs and topmost(st, i):
                e["submits"] = subs
                for s2 in subs:
                    edges[f"g{pid}:{st['k']}"].add(s2["next_state"])
            boxes.append(e)
        return boxes

    for si, seg in enumerate(segs):
        if not seg["graph"]:
            continue
        pid = pages[seg["addr"]]
        subs = submits_by_page.get(pid) or []
        for st in ctx.slices(pid):
            sid = f"g{pid}:{st['k']}"
            k, ns = st["k"], ctx.n_slices(pid)
            scroll = dict(down=f"g{pid}:{k + 1}" if k + 1 < ns else None,
                          up=f"g{pid}:{k - 1}" if k > 0 else None)
            for d in scroll.values():
                if d:
                    edges[sid].add(d)
            states[sid] = dict(kind="graph", url=seg["addr"], width=st["width"], height=st["height"],
                               image_path=st["image"], scroll=scroll, boxes=emit_boxes(st, si, pid, subs))

    for k_addr in sorted(sides):  # kept by the way-back fixpoint above, under the episode's own rules
        pid = pages[k_addr]
        src_addr = ctx.meta.get(k_addr, {}).get("src")
        owner_si = path_pos.get(pages.get(src_addr)) if src_addr in pages else None
        for st in ctx.slices(pid):
            sid = f"g{pid}:{st['k']}"
            k, ns = st["k"], ctx.n_slices(pid)
            scroll = dict(down=f"g{pid}:{k + 1}" if k + 1 < ns else None,
                          up=f"g{pid}:{k - 1}" if k > 0 else None)
            for d in scroll.values():
                if d:
                    edges[sid].add(d)
            states[sid] = dict(kind="graph", url=k_addr, width=st["width"], height=st["height"],
                               image_path=st["image"], scroll=scroll, boxes=emit_boxes(st, owner_si, pid, None))

    for si, seg in enumerate(segs):
        if seg["graph"]:
            continue
        for idx, c in enumerate(seg["kept"]):
            sid = f"r{ti}:{c['pos']}"
            w, h, rel = ctx.shot(rec["sample_id"], shot_i_of(c.get("focus_raw", c["first"])))
            nxt = f"r{ti}:{seg['kept'][idx + 1]['pos']}" if idx + 1 < len(seg["kept"]) else entries[si + 1]
            states[sid] = dict(kind="recorded", url=c["src"], width=w, height=h, image_path=rel,
                              distance=None, expected=make_expected(c, steps, w, h, opts), next_state=nxt)
            edges[sid].add(nxt)

    if goal_addrs is not None and not goal_addrs:
        raise TaskError("no confirmed goal page (goal_judge)")
    last_seg = segs[-1]
    if last_seg["graph"]:
        goal_states = [f"g{pages[last_seg['addr']]}:{st['k']}"
                       for st in ctx.slices(pages[last_seg["addr"]])]
    else:
        last_move_si = max(si for si, seg in enumerate(segs) if seg["move"] is not None)
        last = segs[last_move_si]["move"]["last"]
        shot_idx = next((x for x in range(last + 1, len(steps)) if addrs[x] == last_seg["addr"]), None)
        if shot_idx is None:
            raise TaskError("no recorded screenshot on the goal address")
        w, h, rel = ctx.shot(rec["sample_id"], shot_i_of(shot_idx))
        states[f"r{ti}:goal"] = dict(kind="graph", url=last_seg["addr"], width=w, height=h, image_path=rel,
                                     distance=None, scroll=dict(down=None, up=None), boxes=[])
        goal_states = [f"r{ti}:goal"]
    if goal_addrs is not None:
        # the goal means any page Ember confirmed complete; the recorded end no longer counts by itself
        if last_seg["addr"] not in goal_addrs:
            raise TaskError("recorded end address is not a confirmed goal (goal_judge)")
        goals = list(goal_states)  # the end page's own states (its slices, or the recorded r:goal)
        path_addrs = {s["addr"] for s in segs}
        for a in sorted(goal_addrs):
            if a not in path_addrs:
                # a confirmed SIDE page is not a chain goal: side links are offered from any page
                # that links to them (no path_target_ok/jump_ok rule), so one linked from the start
                # page would make the episode a one-click solve that skips the recorded route. The
                # graph family covers off-path confirmed pages with its own route distances.
                continue
            pid = pages.get(a)
            if pid is None:
                continue  # never captured: Ember cannot have judged it, so this cannot happen
            for k in range(ctx.n_slices(pid)):
                g = f"g{pid}:{k}"
                if g in states and g not in goals:
                    goals.append(g)
        goal_states = goals

    rev = collections.defaultdict(list)
    for u, vs in edges.items():
        for v in vs:
            rev[v].append(u)
    dist = {g: 0 for g in goal_states}
    dq = deque(goal_states)
    while dq:
        u = dq.popleft()
        for v in rev.get(u, ()):
            if v not in dist:
                dist[v] = dist[u] + 1
                dq.append(v)
    for sid in states:
        states[sid]["distance"] = dist.get(sid)
        if sid not in dist:
            warns.append(f"state {sid} cannot reach the goal")

    env_steps = []  # the transitions the episode actually walks: recorded steps + graph moves
    for si, seg in enumerate(segs):
        for c in seg["kept"]:
            if seg["graph"]:
                if c.get("dst"):
                    env_steps.append((c, entries[si]))
            else:
                env_steps.append((c, f"r{ti}:{c['pos']}"))
    if not env_steps:
        raise TaskError("no emittable step")

    main_k = max(0, len(env_steps) - MAX_STEPS)
    if first_bad_type is not None:
        # a not-sensible typing step is kept, but no episode may start on or before it
        min_k = sum(1 for c, _ in env_steps if c["ci"] <= first_bad_type)
        if min_k >= len(env_steps):
            raise TaskError("only a not-sensible typing step left to start from")
        main_k = max(main_k, min_k)
    starts = [("main", main_k)]  # main first, so whole_run --limit smoke-tests the real episode
    for tag, k in (("m2", len(env_steps) - 2), ("m3", len(env_steps) - 3)):
        if len(env_steps) >= (2 if tag == "m2" else 3) and k > main_k:
            starts.append((tag, k))
    episodes = []
    for tag, k in starts:
        c0, sid0 = env_steps[k]
        hist = [history_line(c, n) for n, c in enumerate(chain[: c0["ci"]], 1)]
        sd = dist.get(sid0)
        if not sd or sd < 1:
            raise TaskError(f"start {tag} has distance {sd}")
        ep = dict(episode_id=f"wt{ti:02d}" + ("" if tag == "main" else tag),
                  host=rec.get("host"), site=rec.get("site"), sample_id=rec["sample_id"],
                  task=rec["instruction"], history=hist, window_start_step=c0["ci"] + 1,
                  start_state=sid0, goal_states=list(goal_states), start_distance=int(sd),
                  needed_moves=sum(1 for c in chain if c.get("dst")), max_turns=int(sd) + 2,
                  partial_credit=PARTIAL_CREDIT, allow_go_back=True,
                  states=reachable_states(states, sid0, goal_states))
        ep["prompt"] = format_prompt(rec["instruction"], hist)
        episodes.append(ep)
    stats = dict(chain=len(chain), env_steps=len(env_steps), goal_graph=bool(last_seg["graph"]),
                 sides=len(sides), dists={tag: ep["start_distance"] for (tag, _), ep in zip(starts, episodes)},
                 segs="".join("G" if s["graph"] else "R" for s in segs), junk=len(junk))
    return episodes, warns, stats


# ---------------------------------------------------------------- graph-only episodes
def site_pages(rec, ctx):
    """Every captured page of the task's site (goal_judge's own rule: host == site or a subdomain of
    it) plus the task's own captured path addresses, whatever host they are on. Falls back to the
    host when the picked row has no site, exactly like goal_judge."""
    site = (rec.get("site") or rec.get("host") or "").lower()
    host_of = lambda a: a.split("/")[0].split("?")[0].lower()
    want = {a for a in ctx.pages if (lambda h: h == site or h.endswith("." + site))(host_of(a))}
    for k, _ in rec["addrs"]:
        if k in ctx.pages:
            want.add(k)
    return want


def build_graph_task(ti, rec, raw, ctx, goal_addrs):
    """The graph family: start on today's capture of the recording's FIRST address, goal = every slice
    of every page Ember confirmed complete. The state space is the task's captured site subgraph with
    every captured transition: link boxes, same-page fragment jumps, scrolls, and the task's own typed
    queries where the results page was captured. Distance is the shortest route over those transitions
    (a deterministic one: always step to the smallest neighbour one closer to the goal); starts 2 and 3
    steps from the goal along that route make up to 3 episodes per task. Distance must be 1..8; a start
    already on a goal, an uncaptured first address or no route at all drops the family with a reason.
    Returns (episodes, warns, stats)."""
    if not goal_addrs:
        raise TaskError("no confirmed goal page (goal_judge)")
    steps, addrs = raw["steps"], raw["urls"]
    mech, err = build_chain(steps, addrs)
    if err:
        raise TaskError(err)
    pages = ctx.pages
    first = rec["addrs"][0][0]
    if first not in pages:
        raise TaskError("the recording's first address is not captured")
    want = site_pages(rec, ctx)
    goals = sorted(a for a in goal_addrs if a in pages and a in want)
    if not goals:
        raise TaskError("no confirmed goal page is captured in the task's site subgraph")
    if first in goal_addrs:
        raise TaskError("the start page is itself a confirmed goal")

    states, edges, via = {}, collections.defaultdict(set), {}
    by_pid_subs = collections.defaultdict(list)  # the task's typed queries with captured results
    for c in mech:
        if c.get("dst") and c["kind"] == "submit" and c["src"] in pages and c["dst"] in pages:
            by_pid_subs[pages[c["src"]]].append(
                {"text": c.get("text") or "", "next_state": f"g{pages[c['dst']]}:0"})

    def emit(st, pid, subs):
        boxes = []
        for i, b in enumerate(st["boxes"]):
            nxt = None
            act = None
            if (b.get("href") or "").startswith("http"):
                q = ctx.resolve(b["href"])
                if q is not None:
                    if q == pid:
                        if b.get("jump_y") is not None:  # a real same-page fragment jump
                            k = ctx.anchor_slice(pid, b["jump_y"])
                            nxt = f"g{pid}:{k}" if k is not None and k != st["k"] else None
                            act = ("jump", None) if nxt else None
                    elif ctx.key_of(q) in want:
                        nxt = f"g{q}:0"  # a captured transition to another page of the site subgraph
                        act = ("link", None)
            e = dict(x=b["x"], y=b["y"], w=b["w"], h=b["h"], tag=b.get("tag") or "",
                     text=(b.get("text") or "")[:120], next_state=nxt)
            if nxt and topmost(st, i):
                # only a box the env can hit at its own center counts toward distance (the oracle
                # clicks centers); a covered box's edge would make the episode unsolvable in its
                # own max_turns. The next_state stays: a click on an uncovered point still moves.
                edges[f"g{pid}:{st['k']}"].add(nxt)
                via[(f"g{pid}:{st['k']}", nxt)] = act
            if b.get("tag") in INPUT_TAGS and subs and topmost(st, i):
                e["submits"] = subs
                for s2 in subs:
                    edges[f"g{pid}:{st['k']}"].add(s2["next_state"])
                    via[(f"g{pid}:{st['k']}", s2["next_state"])] = ("submit", s2["text"])
            boxes.append(e)
        return boxes

    for a in sorted(want):
        pid = pages[a]
        subs = by_pid_subs.get(pid) or []
        for st in ctx.slices(pid):
            sid = f"g{pid}:{st['k']}"
            k, ns = st["k"], ctx.n_slices(pid)
            scroll = dict(down=f"g{pid}:{k + 1}" if k + 1 < ns else None,
                          up=f"g{pid}:{k - 1}" if k > 0 else None)
            for d, name in ((scroll.get("down"), ("scroll", "down")),
                            (scroll.get("up"), ("scroll", "up"))):
                if d:
                    edges[sid].add(d)
                    via[(sid, d)] = name
            states[sid] = dict(kind="graph", url=a, width=st["width"], height=st["height"],
                               image_path=st["image"], scroll=scroll, distance=None,
                               boxes=emit(st, pid, subs))
    goal_states = [f"g{pages[a]}:{st['k']}" for a in goals for st in ctx.slices(pages[a])]
    if not any(g in states for g in goal_states):
        raise TaskError("no confirmed goal page is in the site subgraph")

    rev = collections.defaultdict(list)
    for u, vs in edges.items():
        for v in vs:
            rev[v].append(u)
    dist = {g: 0 for g in goal_states}
    dq = deque(goal_states)
    while dq:
        u = dq.popleft()
        for v in rev.get(u, ()):
            if v not in dist:
                dist[v] = dist[u] + 1
                dq.append(v)
    for sid in states:
        states[sid]["distance"] = dist.get(sid)
    start = f"g{pages[first]}:0"
    if dist.get(start) is None:
        raise TaskError("no route from the start page to any confirmed goal")
    if dist[start] > MAX_STEPS:
        raise TaskError(f"the shortest route is {dist[start]} steps (over the {MAX_STEPS}-step cap)")
    route, cur = [start], start
    while dist[cur] > 0:  # deterministic: the smallest neighbour one closer to the goal
        cur = min(n for n in sorted(edges[cur]) if dist.get(n) == dist[cur] - 1)
        route.append(cur)

    def route_hist(idx):
        """The route prefix as history lines, so a midway start's history matches its screen."""
        url0 = rec["addrs"][0][1]
        goto = dict(kind="goto", first=0, last=0, src=addrs[0], dst=addrs[0], url=url0)
        hist = [history_line(goto, 1)]
        for n in range(1, idx + 1):  # the actions that walked route[0] up to the start state
            act = via.get((route[n - 1], route[n]))
            if act and act[0] == "scroll":
                hist.append(f"{n + 1}. scroll({act[1]}) - I scrolled {act[1]}.")
            elif act and act[0] == "submit":
                hist.append(f'{n + 1}. keyboard_type(text="{act[1][:60]}") - I typed and submitted the query.')
            else:
                hist.append(f"{n + 1}. click() - I clicked a link.")
        return hist

    starts = [("main", start, 0)]
    for tag, back in (("m2", 2), ("m3", 3)):
        if len(route) > back and route[-1 - back] != start:  # never duplicate the main start
            starts.append((tag, route[-1 - back], len(route) - 1 - back))

    episodes, warns = [], []
    for tag, s0, idx in starts:
        sd = dist[s0]
        hist = route_hist(idx)
        ep = dict(episode_id=f"wt{ti:02d}g" + ("" if tag == "main" else tag),
                  host=rec.get("host"), site=rec.get("site"), sample_id=rec["sample_id"],
                  task=rec["instruction"], history=hist, window_start_step=idx + 2,
                  start_state=s0, goal_states=list(goal_states), start_distance=int(sd),
                  needed_moves=int(sd), max_turns=int(sd) + 2,
                  partial_credit=PARTIAL_CREDIT, allow_go_back=True,
                  states=reachable_states(states, s0, goal_states))
        ep["prompt"] = format_prompt(rec["instruction"], hist)
        episodes.append(ep)
    stats = dict(episodes=len(episodes), goals=len(goal_states), pages=len(want),
                 dists={t: int(dist[s0]) for t, s0, _ in starts})
    return episodes, warns, stats


# ---------------------------------------------------------------- commands
def load_jsonl(path, what):
    """Tolerant jsonl reader: a killed writer can leave one torn last line, and that must never kill the
    stage that turns the spent credits into episodes (skipped with a count, never silent)."""
    rows, bad = [], 0
    with open(path) as f:
        for x in f:
            if not x.strip():
                continue
            try:
                rows.append(json.loads(x))
            except json.JSONDecodeError:
                bad += 1
    if bad:
        print(f"WARN: {bad} unparsable lines skipped in {path} ({what})", file=sys.stderr)
    return rows


def load_steps_raw(out):
    sr = os.path.join(task_dir(out), "steps_raw.jsonl")
    if not os.path.exists(sr):
        sys.exit(f"no {sr}; run the steps subcommand first")
    return {r["sample_id"]: r for r in load_jsonl(sr, "steps_raw") if r.get("sample_id")}


def cmd_steps(a):
    wt = _heavy()
    recs = wt.load_picked(a.out)
    want = {r["sample_id"]: r for r in recs}
    found = {}
    for path in sorted(glob.glob(os.path.join(wt.wf.MOLMO, "text", "shard-*.jsonl.gz"))):
        if len(found) == len(want):
            break
        with gzip.open(path, "rt") as f:
            for line in f:
                t = json.loads(line)
                if t.get("sample_id") in want and t["sample_id"] not in found:
                    found[t["sample_id"]] = t
                    if len(found) == len(want):
                        break
    if len(found) < len(want):
        print(f"WARN: {len(want) - len(found)} recordings not found in {wt.wf.MOLMO}/text: "
              f"{sorted(set(want) - set(found))[:3]}")
    os.makedirs(task_dir(a.out), exist_ok=True)
    with open(os.path.join(task_dir(a.out), "steps_raw.jsonl"), "w") as f:
        for rec in recs:
            t = found.get(rec["sample_id"])
            if t is None:
                continue
            steps = t.get("steps") or []
            f.write(json.dumps(dict(sample_id=rec["sample_id"], host=rec["host"], instruction=rec["instruction"],
                                    shard=rec["shard"], row_group=rec["row_group"],
                                    urls=[wt.tnorm(str(s.get("url") or "")) for s in steps], steps=steps)) + "\n")
    kinds = collections.defaultdict(collections.Counter)
    for t in found.values():
        for s in t.get("steps") or []:
            kinds[s.get("name")][",".join(sorted((s.get("params") or {}).keys()))] += 1
    print("params key sets per action name (confirm the click point field):")
    for name in sorted(kinds):
        print(f"  {name}: {dict(kinds[name].most_common(4))}")
    for name in ("click", "keyboard_type", "keyboard_press", "scroll"):
        ex = next((s for t in found.values() for s in t.get("steps") or [] if s.get("name") == name), None)
        if ex is not None:
            print(f"one raw {name} step: {json.dumps(ex)[:400]}")
    print("extracted click points on the first recorded steps that have a screenshot:")
    shown = 0
    for rec in recs:
        t = found.get(rec["sample_id"])
        if t is None:
            continue
        have = 0
        for s in t.get("steps") or []:
            p_rec = wt.rec_shot(a.out, rec["sample_id"], int(s.get("i", 0)))
            p_loc = wt.local_shot(rec["sample_id"], int(s.get("i", 0)))
            have += os.path.exists(p_rec) or os.path.exists(p_loc)
            if shown < 8 and s.get("name") in ("click", "scroll") and (os.path.exists(p_rec) or os.path.exists(p_loc)):
                with Image.open(p_rec if os.path.exists(p_rec) else p_loc) as im:
                    pt = extract_point(s, *im.size, a.point_order, a.point_units)
                print(f"  {rec['sample_id'][:12]} step {s.get('i')} {s.get('name')} img {im.size} -> point {pt}")
                shown += 1
        print(f"  {rec['sample_id'][:12]} {rec['host']}: {have}/{len(t.get('steps') or [])} screenshots local "
              f"(run whole_trial.py fetch --go for the rest)")
    print(f"wrote {len(found)} rows to {task_dir(a.out)}/steps_raw.jsonl")


def describe_action(c, steps, opts):
    k = c["kind"]
    if k in ("link", "click"):
        return f"click (person's point from the raw step)"
    if k in ("submit", "type"):
        return f'type "{(c.get("text") or "?")[:48]}"'
    if k == "press":
        return f"press {c.get('key')}"
    if k == "scroll":
        return f"scroll {c.get('direction')}"
    if k == "goto":
        return "goto"
    return k


def cmd_sheets(a):
    wt = _heavy()
    recs = wt.load_picked(a.out)
    raws = load_steps_raw(a.out)
    gp = os.path.join(a.out, "graph.json")
    graph = json.load(open(gp)) if os.path.exists(gp) else None
    if graph is None:
        sys.exit("no graph.json; run whole_trial.py capture first")
    sheets_dir = os.path.join(task_dir(a.out), "sheets")
    os.makedirs(sheets_dir, exist_ok=True)
    request_rows = []
    for rec in recs:
        raw = raws.get(rec["sample_id"])
        if raw is None:
            print(f"skip {rec['sample_id'][:12]}: no steps_raw row")
            continue
        chain, err = build_chain(raw["steps"], raw["urls"])
        if err:
            print(f"skip {rec['sample_id'][:12]}: {err}")
            continue
        tdir = os.path.join(sheets_dir, rec["sample_id"][:16])
        os.makedirs(tdir, exist_ok=True)
        for pos, c in enumerate(chain, 1):
            shot_i = int(raw["steps"][c.get("focus_raw", c["first"])].get("i", c["first"] + 1))
            left = wt.rec_shot(a.out, rec["sample_id"], shot_i)
            if not os.path.exists(left):
                left = wt.local_shot(rec["sample_id"], shot_i)
            if not os.path.exists(left):
                print(f"  skip {rec['sample_id'][:12]} step {pos}: no recorded screenshot "
                      f"({os.path.basename(left)}) -- the sheet is not made, so no label is asked")
                continue
            pid = graph["pages"].get(c["src"])
            st0 = graph["states"].get(f"{pid}:0") if pid is not None else None
            right = os.path.join(a.out, st0["image"]) if st0 else None
            img_path = os.path.join(tdir, f"{pos:02d}.jpg")
            _sheet_jpg(left, right, img_path,
                       f"{rec['sample_id'][:8]} #{pos}/{len(chain)} {describe_action(c, raw['steps'], a)} "
                       f"{c['src'][:60]} -> {(c.get('dst') or '')[:40]}",
                       c, raw["steps"], a)
            request_rows.append(dict(id=rec["sample_id"], step=pos, image=os.path.relpath(img_path, task_dir(a.out)),
                                     task=rec["instruction"], kind=c["kind"], src=c["src"], dst=c.get("dst"),
                                     action=describe_action(c, raw["steps"], a)))
    with open(os.path.join(task_dir(a.out), "labels_request.jsonl"), "w") as f:
        for row in request_rows:
            f.write(json.dumps(row) + "\n")
    with open(os.path.join(task_dir(a.out), "INSTRUCTIONS.txt"), "w") as f:
        f.write(_SHEET_INSTRUCTIONS)
    print(f"{len(request_rows)} sheets under {sheets_dir}; labels_request.jsonl + INSTRUCTIONS.txt written; "
          f"the vision model's labels.jsonl is read by the build subcommand")
    kinds = collections.Counter(r["kind"] for r in request_rows)
    print("chain step kinds:", dict(kinds.most_common()))


_SHEET_INSTRUCTIONS = """\
For every row of labels_request.jsonl, open its image: LEFT is the recording's screenshot at that step
with the person's action drawn; RIGHT is today's capture of the same address (or a gray NOT CAPTURED panel).
Write one JSON line per row to labels.jsonl in this directory:
  {"id": "<id>", "step": <step>, "today_matches": true|false, "sensible": true|false, "bad_step": true|false, "submit_only": true|false}
- today_matches: the RIGHT page shows the same page and content as the LEFT one (ignore layout shifts,
  dynamic content such as dates, ads, result counts, and scroll position). false when the right panel is
  NOT CAPTURED.
- sensible: judging the LEFT side only. true if a competent agent doing this task would plausibly do
  exactly this action on this screen. false for misclicks, clicking blank space or a heading, pointless
  scrolling or detours. (The build's junk filter reads this field; a step with no sensible value is kept.)
- bad_step: the person's action here was a misclick or pointless and should be skipped (cookie banners,
  accidental clicks, opening something unrelated). Never mark a step whose dst differs from its src.
- submit_only: this step only submits what was typed in the previous step (pressing Enter, clicking the
  search or submit button) and should be folded into it. Only for click / keyboard_press steps.
Copy id and step exactly from labels_request.jsonl. One line per row.
"""


def _sheet_jpg(left_path, right_path, out_path, caption, c, steps, opts, height=700):
    def fit(p, note=None):
        if p and os.path.exists(p):
            im = Image.open(p).convert("RGB")
        else:
            im = Image.new("RGB", (900, height), (120, 120, 120))
            ImageDraw.Draw(im).text((20, height // 2), note or "missing image", fill=(255, 60, 60))
        return im.resize((max(1, round(im.width * height / im.height)), height))

    L, R = fit(left_path), fit(right_path, "NOT CAPTURED")
    d = ImageDraw.Draw(L)
    if c["kind"] in ("link", "click") and left_path and os.path.exists(left_path):
        pt = extract_point(steps[c["first"]], L.width, L.height, opts.point_order, opts.point_units)
        if pt:
            x, y, r = pt[0], pt[1], 14
            d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 0, 0), width=4)
            d.line([x - r - 8, y, x + r + 8, y], fill=(255, 0, 0), width=2)
            d.line([x, y - r - 8, x, y + r + 8], fill=(255, 0, 0), width=2)
    if c["kind"] in ("submit", "type"):
        idx = c.get("focus_raw", c["first"])
        if left_path and os.path.exists(left_path):
            pt = extract_point(steps[idx], L.width, L.height, opts.point_order, opts.point_units)
            if pt:
                bx, by, bw, bh = point_box(pt, L.width, L.height, r=22)
                d.rectangle([bx, by, bx + bw, by + bh], outline=(0, 0, 255), width=4)
    canvas = Image.new("RGB", (L.width + R.width + 8, height + 30), (255, 255, 255))
    ImageDraw.Draw(canvas).rectangle([0, 0, canvas.width, 30], fill=(255, 255, 160))
    ImageDraw.Draw(canvas).text((6, 8), caption[:170], fill=(0, 0, 0))
    canvas.paste(L, (0, 30))
    canvas.paste(R, (L.width + 8, 30))
    canvas.save(out_path, "JPEG", quality=85)
    return out_path


def holdout_split(out_eps, site_of, holdout_tasks, seed):
    """Whole-site holdout: whole sites (fixed seed order) move to test until at least holdout_tasks
    tasks are held out, so no test site appears in train. All episode variants of a test task (main,
    m2, m3) go to test. Deterministic for a fixed built task set and seed."""
    import random
    by_site = {}
    for ep in out_eps:
        if ep["episode_id"].endswith(("m2", "m3")):
            continue
        by_site.setdefault(site_of.get(ep["sample_id"]) or "", set()).add(ep["sample_id"])
    sites = sorted(s for s in by_site if s)
    random.Random(seed).shuffle(sites)
    test_ids, chosen = set(), []
    for site in sites:
        if len(test_ids) >= holdout_tasks or len(chosen) == len(sites) - 1:
            break  # never hold out the whole data set: at least one site stays in train
        chosen.append(site)
        test_ids.update(by_site[site])
    return dict(seed=seed, holdout_tasks=holdout_tasks, test_sites=chosen, test=sorted(test_ids),
                tasks=sorted({e["sample_id"] for e in out_eps}))  # reuse only while the task set holds


def cmd_export(a):
    """Export episodes to exactly what launch_pilot_replay.py's --data-dir reads: train.parquet,
    test.parquet (columns id, prompt, kind, host, answer -- the prompt is the first user message the
    env replays with the start screenshot appended, so it must be the episode's own prompt field) and
    replay_images.tar with every episode image under its image_path (assumption: the trainer unpacks
    the tar as the images root). kind is always "whole_task": never "recorded", which would invite
    cut_replay_episodes.py to cut these 4-10-turn mixed rows as 4-step recordings. The episode JSON in
    answer keeps partial_credit/allow_go_back/max_turns, and the env derives the system prompt per
    episode. Rows are streamed in batches; nothing accumulates but the image paths. The schema is
    checked against an existing pack_replay_train parquet and the command refuses to finish on
    mismatch."""
    import tarfile
    import pyarrow as pa
    import pyarrow.parquet as pq
    split_path = os.path.join(task_dir(a.out), "split.json")
    test_ids = set(json.load(open(split_path))["test"]) if os.path.exists(split_path) else set()
    if test_ids:
        print(f"split: {len(test_ids)} test tasks ({split_path})")
    else:
        print("no split.json; everything goes to train.parquet")
    ex_dir = os.path.join(task_dir(a.out), "export")
    os.makedirs(ex_dir, exist_ok=True)
    schema = pa.schema([("id", pa.string()), ("prompt", pa.string()), ("kind", pa.string()),
                       ("host", pa.string()), ("answer", pa.string())])
    writers = {split: pq.ParquetWriter(os.path.join(ex_dir, f"{split}.parquet"), schema)
               for split in ("train", "test")}  # both files always exist: the launcher requires both
    buf, images, counts = {"train": [], "test": []}, set(), collections.Counter()

    def flush(split):
        if buf[split]:
            writers[split].write_table(pa.Table.from_pylist(buf[split], schema=schema))
            buf[split] = []

    for ep in load_jsonl(os.path.join(task_dir(a.out), "episodes.jsonl"), "episodes"):
        split = "test" if ep.get("sample_id") in test_ids else "train"
        buf[split].append({"id": ep["episode_id"], "prompt": ep.get("prompt") or "", "kind": "whole_task",
                           "host": ep.get("host") or "",
                           "answer": json.dumps(ep, ensure_ascii=False, separators=(",", ":"))})
        counts[split] += 1
        if len(buf[split]) >= 256:
            flush(split)
        for st in ep["states"].values():
            if st.get("image_path"):
                images.add(st["image_path"])
    n_rows = sum(counts.values())
    for split in writers:
        flush(split)
        writers[split].close()
        print(f"wrote {os.path.join(ex_dir, f'{split}.parquet')}: {counts[split]} rows")
    if not n_rows:
        sys.exit("no episodes to export")
    tar_path = os.path.join(ex_dir, "replay_images.tar")
    with tarfile.open(tar_path, "w") as tar:
        for rel in sorted(images):
            tar.add(os.path.join(a.out, rel), arcname=rel)
    print(f"wrote {tar_path}: {len(images)} images")
    ref = os.path.join(os.path.expanduser("~/Downloads/halo-data/screen_replay"), "train.parquet")
    print(f"schema ours: {[(f.name, str(f.type)) for f in schema]}")
    if os.path.exists(ref):
        ref_schema = pq.read_schema(ref)
        ref_cols = [(f.name, str(f.type)) for f in ref_schema]
        print(f"reference columns ({ref}): {ref_cols}")
        logical = lambda t: str(t).replace("large_", "")  # large_string == string to the reader
        ours_map = {f.name: logical(f.type) for f in schema}
        theirs_map = {f.name: logical(f.type) for f in ref_schema}
        missing = [k for k in theirs_map if k not in ours_map]
        typed = [k for k in theirs_map if k in ours_map and ours_map[k] != theirs_map[k]]
        extra = [k for k in ours_map if k not in theirs_map]
        print(f"column order and physical width differ, which the trainer ignores; "
              f"missing from ours: {missing or 'none'}; type mismatches: {typed or 'none'}; "
              f"extra in ours: {extra or 'none'}")
        if missing or typed:
            sys.exit(f"schema mismatch with {ref}: the trainer's columns {missing or typed} are not "
                     f"exported correctly; fix the export before the launch")
    else:
        print("CHECK: diff the schema against a fresh pack_replay_train.py output before the launch")


def cmd_build(a):
    wt = _heavy()
    recs = wt.load_picked(a.out)
    raws = load_steps_raw(a.out)
    labels = {}
    any_labels = False
    paths = a.labels or [os.path.join(task_dir(a.out), f) for f in ("labels_muse.jsonl", "labels.jsonl")]
    if not a.labels and not any(os.path.exists(p) for p in paths):
        print(f"WARN: no label file in {task_dir(a.out)}; building UNLABELLED: every step uses the "
              f"recording's own screenshot (recorded rules) and every goal is the recorded post-move screenshot")
    for path in paths:
        if not os.path.exists(path):
            continue
        any_labels = True
        rows = load_jsonl(path, "labels")
        cov = collections.Counter()
        for row in rows:
            cov.update(k for k in ("today_matches", "sensible", "bad_step", "submit_only") if k in row)
            if row.get("id") is None or row.get("step") is None:
                continue
            labels.setdefault((str(row.get("id")), int(row.get("step"))), row)
        print(f"labels {os.path.basename(path)}: {len(rows)} rows "
              f"(today_matches {cov['today_matches']}, sensible {cov['sensible']}, "
              f"bad_step {cov['bad_step']}, submit_only {cov['submit_only']})")
    if any_labels and not any("sensible" in r for r in labels.values()):
        print("WARN: no label row carries 'sensible' -- the junk filter will do nothing "
              "(only the offline labeller's file was found; run label_muse.py)")
    gp, mp = os.path.join(a.out, "graph.json"), os.path.join(a.out, "pages_meta.json")
    if not (os.path.exists(gp) and os.path.exists(mp)):
        sys.exit("no graph.json/pages_meta.json; run whole_trial.py capture first")
    ctx = Ctx(a.out, json.load(open(gp)), json.load(open(mp)))
    # Ember's confirmed pages: {sample_id: set(address keys)}. The goal file is required (the recorded
    # end no longer counts by itself); --legacy-goal restores the old recorded-end goal on purpose.
    gj_path = os.path.join(a.out, "goal_judge.jsonl")
    goals_by_sid, judged, why_by_key = None, set(), {}
    if os.path.exists(gj_path):
        last = {}
        for row in load_jsonl(gj_path, "goal_judge"):
            if row.get("sample_id") and row.get("page"):
                last[(row["sample_id"], row["page"])] = row  # appended chronologically: last wins
        confirmed = collections.defaultdict(set)
        for (sid, page), row in last.items():
            judged.add(sid)
            if row.get("complete"):
                confirmed[sid].add(page)
                why_by_key[(sid, page)] = row.get("why") or ""
        goals_by_sid = dict(confirmed)
        print(f"goals: {len(goals_by_sid)} tasks with a confirmed page "
              f"({sum(len(v) for v in goals_by_sid.values())} confirmed pages, "
              f"{sum(1 for r in last.values() if r.get('complete') is None)} null/unjudged rows)")
        for (sid, page), why in sorted(why_by_key.items()):  # eyeball every verdict before the export
            print(f"  confirmed {sid[:12]} {page[:70]}: {why[:70]}")
        unjudged = [r["sample_id"] for r in recs if r["sample_id"] not in judged]
        if unjudged:
            print(f"WARN: {len(unjudged)} picked tasks have no goal_judge rows at all (first: "
                  f"{[s[:12] for s in unjudged[:3]]}); run goal_judge.py for them")
    elif a.legacy_goal:
        print(f"no {gj_path} and --legacy-goal given; goals are the recorded end address (the old "
              f"behaviour, on purpose)")
    else:
        sys.exit(f"no {gj_path}; run graph_env/goal_judge.py on this folder first (or pass "
                 f"--legacy-goal for the old recorded-end goal, which is usually not what you want)")
    # a page whose call failed is NOT a "no": refuse to build on unjudged pages unless told to
    if goals_by_sid is not None and not a.allow_unjudged:
        rows_by_sid = collections.Counter(sid for sid, _p in last)  # unique pages judged per task
        short = [(rec["sample_id"][:12], rows_by_sid[rec["sample_id"]], len(site_pages(rec, ctx)))
                 for rec in recs if rows_by_sid[rec["sample_id"]] < len(site_pages(rec, ctx))]
        if short:
            sys.exit(f"{len(short)} tasks have unjudged site pages (judged/expected, first few: "
                     f"{short[:5]}); run goal_judge.py to finish them, or pass --allow-unjudged")

    drops, meta_rows, site_of = [], [], {}
    n_eps = junk_steps = lenient = 0
    fam_eps = collections.Counter()
    dist_hist = collections.Counter()
    fam_drops = collections.Counter()
    confirmed_tasks = dropped_no_goal = dropped_unreachable = 0
    out_path = os.path.join(task_dir(a.out), "episodes.jsonl")
    os.makedirs(task_dir(a.out), exist_ok=True)
    from halo.environments.tasks.screen_step import load_expected  # validate at build time, not mid-run
    with open(out_path, "w") as fo:  # streamed: nothing accumulates but the small per-episode rows
        for ti, rec in enumerate(recs):
            raw = raws.get(rec["sample_id"])
            if raw is None:
                drops.append((rec["sample_id"], "no steps_raw row"))
                continue
            lab = {k[1]: v for k, v in labels.items() if k[0] == rec["sample_id"]}
            goal = (goals_by_sid.get(rec["sample_id"]) or set()) if goals_by_sid is not None else None
            if goal:
                confirmed_tasks += 1
            families, fam_errs = [], {}
            try:
                episodes, warns, stats = build_task(ti, rec, raw, lab, ctx, a, goal_addrs=goal)
                families.append(("chain", episodes, stats, warns))
            except TaskError as e:
                fam_errs["chain"] = str(e)
            except Exception as e:
                # one bad family must never kill the build: count it, keep going, and fail the run at
                # the end so the crash is visible in the summary, not just a traceback-shaped hole
                fam_errs["chain"] = f"UNEXPECTED {type(e).__name__}: {e}"
                print(f"  chain {rec['sample_id'][:12]}: UNEXPECTED {type(e).__name__}: {e}")
                traceback.print_exc()
            if goals_by_sid is not None:
                try:
                    geps, gwarns, gstats = build_graph_task(ti, rec, raw, ctx, goal)
                    families.append(("graph", geps, gstats, gwarns))
                except TaskError as e:
                    fam_errs["graph"] = str(e)
                except Exception as e:
                    fam_errs["graph"] = f"UNEXPECTED {type(e).__name__}: {e}"
                    print(f"  graph {rec['sample_id'][:12]}: UNEXPECTED {type(e).__name__}: {e}")
                    traceback.print_exc()
            if not families:
                why = " / ".join(f"{k}: {v}" for k, v in fam_errs.items())
                drops.append((rec["sample_id"], why))
                print(f"DROP {rec['sample_id'][:12]}: {why}")
                if "no confirmed goal" in why:
                    dropped_no_goal += 1
                else:
                    dropped_unreachable += 1
                continue
            for fam in fam_errs:
                fam_drops[f"{fam}: {fam_errs[fam]}"] += 1
            line = f"{rec['sample_id'][:12]} {rec['host'][:28]:28s}"
            for fam, eps, stats, fam_warns in families:
                for w in fam_warns:
                    print(f"  warn {rec['sample_id'][:12]}: {w}")
                if fam == "chain":
                    line += (f" chain {stats['chain']} env_steps {stats['env_steps']} segs {stats['segs']} "
                             f"sides {stats['sides']} goal {'graph' if stats['goal_graph'] else 'recorded'} "
                             f"dists {stats['dists']}")
                    junk_steps += stats["junk"]
                else:
                    line += f" | graph {stats['episodes']} eps dists {stats['dists']} pages {stats['pages']}"
                fam_eps[fam] += len(eps)
                for ep in eps:
                    for st in ep["states"].values():
                        if st.get("kind") == "recorded":
                            load_expected(st["expected"])
                            if (st.get("expected") or {}).get("name") == "keyboard_type" \
                                    and not st["expected"].get("bbox"):
                                lenient += 1
                    fo.write(json.dumps(ep) + "\n")
                    n_eps += 1
                    dist_hist[ep["start_distance"]] += 1
                    meta_rows.append(dict(episode_id=ep["episode_id"], sample_id=rec["sample_id"]))
            if goals_by_sid is not None:
                line += f" | goals {len(goal)}"
            for fam, why in fam_errs.items():
                line += f" | {fam} dropped: {why}"
            print(line)
            site_of[rec["sample_id"]] = rec.get("site") or ""
    print(f"recorded typing steps with no focus box (any point accepted): {lenient}")
    per_task = len({r["sample_id"] for r in meta_rows})
    n_unexpected = sum(1 for _, why in drops if "UNEXPECTED" in why)
    if goals_by_sid is not None:
        print(f"confirmed-goal tasks: {confirmed_tasks}; dropped no confirmed goal: {dropped_no_goal}; "
              f"dropped unreachable/over-cap/start-on-goal: {dropped_unreachable}")
    print(f"episodes per family: {dict(fam_eps)}; "
          f"start-distance histogram: {dict(sorted(dist_hist.items()))}")
    if fam_drops:
        print(f"per-family drops (the other family may still cover the task): "
              f"{dict(fam_drops.most_common())}")
    print(f"wrote {n_eps} episodes ({per_task} tasks) to {out_path}; "
          f"junk-flagged steps handled: {junk_steps} (skipped, kept as carrier or kept scroll); "
          f"labels {'applied' if any_labels else 'none (all recorded)'}; dropped {len(drops)}: {drops}")
    if n_unexpected:
        sys.exit(f"{n_unexpected} tasks crashed the builder (UNEXPECTED above); fix before exporting")
    if not n_eps:
        sys.exit("no episodes built")
    if a.holdout_tasks:
        split_path = os.path.join(task_dir(a.out), "split.json")
        split = json.load(open(split_path)) if os.path.exists(split_path) else None
        cur_tasks = sorted({r["sample_id"] for r in meta_rows})
        if split is not None and (split.get("tasks") != cur_tasks
                                   or split.get("holdout_tasks") != a.holdout_tasks):
            print("the task set (or holdout size) changed since split.json was written; "
                  "recomputing the holdout so no previously held-out site leaks into train")
            split = None
        if split is not None:
            gone = sorted(set(split["test"]) - set(cur_tasks))
            print(f"reusing {split_path}: {len(split['test'])} test tasks on "
                  f"{len(split['test_sites'])} held-out sites (no longer built: {gone or 'none'})")
        else:
            split = holdout_split(meta_rows, site_of, a.holdout_tasks, a.split_seed)
            json.dump(split, open(split_path, "w"), indent=1)
            n_train = per_task - len(set(split["test"]))
            print(f"split: {len(split['test'])} test tasks on {len(split['test_sites'])} held-out sites "
                  f"({n_train} train tasks) -> {split_path}")


def cmd_sample_clicks(a):
    wt = _heavy()
    import firecrawl_capture as fc
    from screen_replay import SYSTEM_PROMPT, system_prompt_for
    from halo.environments.tasks.screen_step import parse_action
    sys_for = system_prompt_for({"allow_go_back": True}, SYSTEM_PROMPT)  # what whole-task episodes show
    recs = wt.load_picked(a.out)
    raws = load_steps_raw(a.out)
    graph = json.load(open(os.path.join(a.out, "graph.json")))
    meta = json.load(open(os.path.join(a.out, "pages_meta.json")))
    pages = graph["pages"]
    tnorm = wt.tnorm
    clicks_dir = os.path.join(task_dir(a.out), "clicks")
    os.makedirs(clicks_dir, exist_ok=True)
    c0 = fc.credits()  # before the sampling loop: nothing below may spend unseen credits
    rows, wanted = [], []
    for rec in recs:
        raw = raws.get(rec["sample_id"])
        if raw is None:
            continue
        chain, err = build_chain(raw["steps"], raw["urls"])
        if err:
            continue
        for key, url in rec["addrs"]:
            if key not in pages:
                continue
            st0 = graph["states"].get(f"{pages[key]}:0")
            if not st0:
                continue
            pos = next((k for k, c in enumerate(chain) if c["src"] == key), len(chain))
            hist = "\n".join(history_line(c, n) for n, c in enumerate(chain[:pos], 1)) or "none"
            rows.append(dict(sid=rec["sample_id"], key=key, url=url, w=st0["width"], h=st0["height"],
                             image=os.path.join(a.out, st0["image"]),
                             prompt=f"Task: {rec['instruction']}\nSteps so far:\n{hist}\nNext step JSON:"))
    print(f"{len(rows)} captured path pages to sample ({a.samples} samples each, temperature {a.temperature})")
    for row in rows:
        cache = os.path.join(clicks_dir, f"{row['sid'][:12]}_{hashlib.md5(row['key'].encode()).hexdigest()[:8]}.json")
        entry = json.load(open(cache)) if os.path.exists(cache) else None
        if (not entry or entry.get("n") != a.samples or entry.get("temperature") != a.temperature
                or entry.get("system") != sys_for):
            replies = server_generate(a.port, sys_for, row["prompt"], row["image"], a.temperature, a.samples)
            entry = dict(n=a.samples, temperature=a.temperature, system=sys_for, replies=replies)
            json.dump(entry, open(cache, "w"))
        # the mapping reads the raw capture whole_trial actually fetched (meta url), and never pays:
        # a page whose raw cache is somehow absent is skipped, not fetched
        url = (meta.get(row["key"]) or {}).get("url") or row["url"]
        if not wt.cached_raw(a.out, url):
            print(f"  {row['key'][:50]}: no raw capture for {url[:70]}; skipped (never paid for here)")
            continue
        try:
            data, js, full = fc.fetch(url, a.out)
        except Exception as e:
            print(f"  {row['key'][:50]}: raw capture unreadable ({type(e).__name__}); skipped")
            continue
        scale = full.width / js["width"]
        counts, href_of, text_of = collections.Counter(), {}, {}
        for reply in entry["replies"]:
            act = parse_action(reply)
            if not act or act.get("name") != "click" or not isinstance(act.get("point"), list) or len(act["point"]) != 2:
                continue
            px, py = act["point"][1] / 1000.0 * row["w"], act["point"][0] / 1000.0 * row["h"]
            hits = [e for e in js["els"] if (e.get("href") or "").startswith("http")
                    and e["x"] * scale <= px <= (e["x"] + e["w"]) * scale
                    and e["y"] * scale <= py <= (e["y"] + e["h"]) * scale]
            if not hits:
                continue
            e = min(hits, key=lambda e: e["w"] * e["h"])
            k = tnorm(e["href"])
            if k not in href_of:
                href_of[k], text_of[k] = e["href"], e.get("text") or ""
            counts[k] += 1
        cand = [(k, c) for k, c in counts.items() if k not in pages and k not in meta
                and not BANNED_SIDE.search(f"{href_of[k]} {text_of[k]}")]
        cand.sort(key=lambda kv: (-kv[1], kv[0]))
        for k, c in cand[: a.max_side]:
            wanted.append(dict(key=k, url=href_of[k], src=row["key"], sid=row["sid"], count=c))
        if cand:
            print(f"  {row['key'][:60]}: wanted {[(k[:60], c) for k, c in cand[:a.max_side]]}")
    with open(os.path.join(task_dir(a.out), "side_wanted.jsonl"), "w") as f:
        for row in wanted:
            f.write(json.dumps(row) + "\n")
    print(f"{len(wanted)} side pages wanted -> side_wanted.jsonl")
    if not a.go:
        print("dry run: nothing captured; rerun with --go to spend the credits")
        return
    import molmo_capture as mc
    for row in wanted:
        if row["key"] in pages:
            continue
        if c0 - fc.credits() >= a.max_credits:
            print("credit cap reached; rerun with --go to resume")
            break
        try:
            data, js, full = fc.fetch(row["url"], a.out)
        except Exception as e:
            print(f"failed {row['url'][:80]} {type(e).__name__}: {str(e)[:100]}")
            continue
        if not js["els"]:
            print(f"0 boxes {row['url'][:80]} -- script-built page, skipped")
            continue
        pid = max(pages.values()) + 1
        pages[row["key"]] = pid
        graph["states"].update(mc.slice_page(a.out, pid, row["key"], data, js, full))
        meta[row["key"]] = dict(kind="side", pid=pid, host=wt.host_of_key(row["key"]).rstrip("?"),
                                url=row["url"], sid=row["sid"], src=row["src"])
        print(f"[side] {row['url'][:80]} pid {pid} wanted by {row['count']} clicks", flush=True)
    json.dump(graph, open(os.path.join(a.out, "graph.json"), "w"))
    json.dump(meta, open(os.path.join(a.out, "pages_meta.json"), "w"))
    print(f"graph.json {len(pages)} pages; credits used {c0 - fc.credits()}; rerun the build subcommand")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("steps", "sheets", "build", "sample_clicks", "export"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--point-order", choices=("xy", "yx"), default="xy")
    ap.add_argument("--point-units", choices=("auto", "px", "norm"), default="auto")
    ap.add_argument("--go", action="store_true", help="sample_clicks: spend capture credits")
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-side", type=int, default=3)
    ap.add_argument("--max-credits", type=int, default=60)
    ap.add_argument("--holdout-tasks", type=int, default=0,
                    help="build: move whole held-out sites to a test split until this many test tasks")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--legacy-goal", action="store_true",
                    help="build: use the recorded end address as the goal (the old behaviour, on purpose)")
    ap.add_argument("--allow-unjudged", action="store_true",
                    help="build: proceed even when goal_judge.jsonl has unjudged site pages "
                         "(those pages simply cannot be confirmed)")
    a = ap.parse_args()
    dict(steps=cmd_steps, sheets=cmd_sheets, build=cmd_build, sample_clicks=cmd_sample_clicks,
         export=cmd_export)[a.cmd](a)


if __name__ == "__main__":
    main()
