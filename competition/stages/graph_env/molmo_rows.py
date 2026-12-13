"""One-screen training rows from a Molmo capture (molmo_capture.py output), in the page-graph row format that
halo-private's competition/data/build_screen_steps.py (--graph-train / --graph-test) turns into screen_step "progress"
rows: the reward of a reply is a pure function of the row (1 iff it lowers the graph distance to the recording's last
page), no browser and no judge at training time.

  python3 molmo_rows.py <capture dir> [<capture dir> ...] --out rows.jsonl [--exclude-hosts hosts.txt]
                        [--per-rec 6] [--off-path 1] [--seed 0]

Per recording (task = the recorded instruction, target = the last recorded address): the states on the shortest route
from the start page (page slices, scrolls and recorded submit edges included) each give a row with the true history of
that route; up to --off-path further states of the graph (empty history) give recovery rows. Rows where no click and no
scroll lowers the distance carry no gradient and are left out; so are "any scroll" rows (both directions lower it: the
direction carries no signal). A typing step is walked over (history line) but gives no row here.
Split: every sixth registered site goes to "test" (held out by site, not by recording).
Exclusions: --exclude-hosts is a list of hosts (one per line); a recording is dropped when its start, any recorded
address or its target belongs to the same registered name as one of them ("amazon.com" also removes amazon.co.uk).
Prints counts, and the same check as build_rows.py: the stored oracle reply must score 1 on every row."""
import argparse, collections, hashlib, json, os, random, re, sys
from collections import deque
from urllib.parse import urlsplit

from molmo_env import MolmoEnv

HISTORY = 6
SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu"}


def brand(host):
    """Registered name: 'discuss.huggingface.co' and 'huggingface.co' -> 'huggingface'; 'amazon.co.uk' -> 'amazon'."""
    host = (host or "").lower().split(":")[0].removeprefix("www.")
    labels = [x for x in host.split(".") if x]
    if len(labels) >= 3 and labels[-2] in SECOND_LEVEL and len(labels[-1]) == 2:
        return labels[-3]
    return labels[-2] if len(labels) >= 2 else (labels[0] if labels else "")


def addr_host(addr):
    return (addr or "").split("/", 1)[0].split("?", 1)[0]


def split_of(b):
    return "test" if int(hashlib.sha256(b.encode()).hexdigest(), 16) % 6 == 5 else "train"


class Graph:
    """MolmoEnv plus the forward and reverse state graph computed once (MolmoEnv.neighbours is slow)."""

    def __init__(self, root):
        self.root = root
        self.env = MolmoEnv(root)
        self.fwd = {sid: self.env.neighbours(sid) for sid in self.env.states}
        self.rev = collections.defaultdict(list)
        for sid, nb in self.fwd.items():
            for _, t in nb:
                self.rev[t].append(sid)

    def dist(self, goal_pid):
        goal = [sid for sid, s in self.env.states.items() if s["page"] == goal_pid]
        d, q = {g: 0 for g in goal}, deque(goal)
        while q:
            u = q.popleft()
            for v in self.rev.get(u, []):
                if v not in d:
                    d[v] = d[u] + 1
                    q.append(v)
        return d


def entry(n, action, env, sid):
    if action["action"] == "click":
        b = env.hit(sid, action["x"], action["y"]) or {}
        return f"{n}. click() - I clicked \"{(b.get('text') or '')[:60]}\"."
    if action["action"] == "scroll":
        return f"{n}. scroll({'down' if action['dy'] > 0 else 'up'}) - I scrolled to look further."
    return f"{n}. keyboard_type(text=\"{action['text'][:60]}\") - I typed the search into the text box and submitted it."


def make_row(g, t, sid, history, d):
    env, s = g.env, g.env.states[sid]
    dist = d[sid]
    boxes = []
    for b in s["boxes"]:
        after = env.target_state(b, sid) or sid
        boxes.append(dict(x=b["x"], y=b["y"], w=b["w"], h=b["h"], next_dist=d.get(after, 10 ** 9), text=b.get("text", "")))
    k, p = s["k"], s["page"]
    scroll = {}
    for key, kk in (("down", k + 1), ("up", k - 1)):
        scroll[key] = d.get(f"{p}:{kk}", dist) if 0 <= kk < env.n_scroll[p] else dist
    click_gain = any(b["next_dist"] < dist for b in boxes)
    gains = scroll["down"] < dist, scroll["up"] < dist
    if (not click_gain and all(gains)) or (not click_gain and not any(gains)):
        return None
    # an oracle reply, as build_rows.py: the cheapest strictly-closer click, else the scroll that is closer
    row = dict(image=os.path.abspath(os.path.join(g.root, s["image"])), task=t["instruction"], history=list(history[-HISTORY:]),
                url=s["url"] if "//" in s["url"] else "https://" + s["url"], sid=f"{sid}|{t['sample_id']}", distance=dist, width=s["width"], height=s["height"], boxes=boxes, scroll=scroll)
    # an oracle reply that really scores 1: a closer box whose centre is not covered by a smaller box, else the closer scroll
    for b in sorted((b for b in boxes if b["next_dist"] < dist), key=lambda b: b["next_dist"]):
        try_ = dict(name="click", point=[(b["y"] + b["h"] / 2) / s["height"] * 1000, (b["x"] + b["w"] / 2) / s["width"] * 1000])
        if score(row, try_):
            row["oracle"] = try_
            return row
    if any(gains):
        row["oracle"] = dict(name="scroll", direction="down" if gains[0] else "up")
        return row
    return None  # every closer link is covered by a smaller box: no reply the rule can reach from here


def score(row, action):
    """The reward rule of screen_step's progress rows (halo-private screen_step.py), re-stated for the self-test."""
    dist, w, h = row["distance"], row["width"], row["height"]
    point = action.get("point")
    if action.get("name") == "click" and isinstance(point, list) and len(point) == 2:
        x, y = point[1] / 1000 * w, point[0] / 1000 * h
        hits = [b for b in row["boxes"] if b["x"] <= x <= b["x"] + b["w"] and b["y"] <= y <= b["y"] + b["h"]]
        after = min(hits, key=lambda b: b["w"] * b["h"])["next_dist"] if hits else dist
    elif action.get("name") == "scroll":
        after = row["scroll"]["down" if action.get("direction") == "down" else "up"]
    else:
        after = dist
    return int(after < dist)


def walk(g, t, d, start_sid):
    """(sid, history) along the shortest route to the target, and the number of steps it took."""
    out, sid, history = [], start_sid, []
    for _ in range(40):
        if d.get(sid, 10 ** 9) == 0:
            break
        out.append((sid, list(history)))
        best = [(a, nxt) for a, nxt in g.fwd[sid] if d.get(nxt, 10 ** 9) < d[sid]]
        if not best:
            break
        a, nxt = min(best, key=lambda at: d[at[1]])
        history.append(entry(len(history) + 1, a, g.env, sid))
        sid = nxt
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-hosts")
    ap.add_argument("--per-rec", type=int, default=6)
    ap.add_argument("--off-path", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    banned = set()
    if a.exclude_hosts:
        banned = {brand(x.strip()) for x in open(a.exclude_hosts) if x.strip()}
    rows, drops = [], collections.Counter()
    for root in a.roots:
        g = Graph(root)
        for sid_, t in g.env.trajs.items():
            addrs = [t["start"], t["goal"]] + [u.get(k) for u in t["units"] for k in ("src", "dst") if u.get(k)]
            if banned & {brand(addr_host(x)) for x in addrs}:
                drops["excluded site"] += 1
                continue
            if t["start"] not in g.env.pages or t["goal"] not in g.env.pages:
                drops["start or target not captured"] += 1
                continue
            d = g.dist(g.env.pages[t["goal"]])
            start = f"{g.env.pages[t['start']]}:0"
            split = split_of(brand(addr_host(t["start"])))
            on_route = d.get(start, 0) >= 1
            if not on_route:
                drops["start cannot reach the target: recovery rows only"] += 1
            path = walk(g, t, d, start) if on_route else []
            cand = [(s, h) for s, h in path]
            finite = [s for s, dd in d.items() if 0 < dd < 10 ** 8 and s not in {c[0] for c in cand}]
            for s in rng.sample(finite, min(a.off_path if on_route else a.per_rec // 2, len(finite))):
                cand.append((s, []))
            made = []
            for s, h in cand:
                row = make_row(g, t, s, h, d)
                if row:
                    row.update(split=split, sample_id=t["sample_id"], capture=os.path.basename(os.path.normpath(root)))
                    made.append(row)
                else:
                    drops["no row gains"] += 1
            rng.shuffle(made)
            rows += made[:a.per_rec + a.off_path]
            drops["recordings used" if made else "recordings with no row"] += 1
        print(f"{root}: {len(rows)} rows so far", file=sys.stderr)
    bad = sum(score(r, r["oracle"]) != 1 for r in rows)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    hosts = {brand(addr_host(r["url"].split("//", 1)[-1])) for r in rows}
    print(f"{len(rows)} rows ({sum(r['split'] == 'train' for r in rows)} train, {sum(r['split'] == 'test' for r in rows)} test) "
          f"on {len(hosts)} sites; oracle scores 1 on all but {bad}; drops {dict(drops)}")
    kinds = collections.Counter("click" if r["oracle"]["name"] == "click" else "scroll" for r in rows)
    print("what earns the reward:", dict(kinds))


if __name__ == "__main__":
    main()
