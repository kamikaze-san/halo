"""One-screen training rows from a captured page graph, with a reward that is a pure function of the model's reply: a
reply scores 1 when it strictly reduces the graph distance to the row's target page. Every row is self-contained -- the
score() below is the single scoring function, shared by this builder's self-test and any trainer; no graph, no browser
needed at training time.
  python3 build_rows.py <graph dir> <out jsonl> [--rows N] [--seed 0]
Each row: image (absolute path), task, history (gemma_graph.py's line format; empty for off-path states), split
("train"/"held", held-out by target page: every fifth target url), url, sid, distance, width, height, boxes
[[x, y, w, h, next_dist, text], ...] and scroll {"down": d, "up": d} -- the distance after each reply the environment
could carry. Replies that do nothing score against the current distance, i.e. 0.
Skipped candidate rows: those where no reply can score 1 (no gradient), and "any scroll" rows where the only rewarding
replies are scrolls in BOTH directions (the direction carries no signal). States are sampled both on the expert path
and off it (recovery states, empty history)."""
import json, os, random, re, sys

from env import GraphEnv

ROW = 300  # default --rows


def good(point):
    return isinstance(point, list) and len(point) == 2 and all(isinstance(v, (int, float)) for v in point)


def score(row, action):
    """1 iff the parsed model reply strictly reduces the distance to the row's target. Mirrors gemma_graph.move."""
    if not action:
        return 0
    dist, w, h = row["distance"], row["width"], row["height"]
    point = action.get("point")
    xy = (point[1] / 1000 * w, point[0] / 1000 * h) if good(point) else None
    if action.get("name") == "click" and xy:
        hits = [b for b in row["boxes"] if b["x"] <= xy[0] <= b["x"] + b["w"] and b["y"] <= xy[1] <= b["y"] + b["h"]]
        after = min(hits, key=lambda b: b["w"] * b["h"])["next_dist"] if hits else dist  # topmost smallest, as env.hit
    elif action.get("name") == "scroll":  # gemma_graph.move: anything but "down" scrolls up
        after = row["scroll"]["down" if action.get("direction") == "down" else "up"]
    else:
        after = dist
    return int(after < dist)


def task_text(url):
    """The wording of gemma_graph.py --clean / --pylib, so training rows and the task test ask the same thing."""
    title = env.states[f"{env.pages[url]}:0"]["title"]
    title = re.sub(r" \S Python [\d.]+ documentation$", "", title).replace(" | MDN", "").replace(" - HTML", "")
    site = "Python" if env.g.get("host") == "docs.python.org" else "MDN"
    return (f"Find the {site} documentation page titled \"{title}\" and open it. "
            "The site search is not available here; get there with the links on the pages.")


def make_row(url, sid, history, d):
    s = env.states[sid]
    dist = d[sid]
    boxes = []
    for b in s["boxes"]:
        after = env.target_state(b, sid) or sid
        boxes.append(dict(x=b["x"], y=b["y"], w=b["w"], h=b["h"], next_dist=d.get(after, 10 ** 9), text=b.get("text", "")))
    k, p = s["k"], s["page"]
    scroll = {}
    for key, kk in (("down", k + 1), ("up", k - 1)):
        scroll[key] = d.get(f"{p}:{kk}", dist) if 0 <= kk < env.n_scroll[p] else dist
    row = dict(image=os.path.abspath(os.path.join(root, s["image"])), task=task_text(url), history=history,
               url=url, sid=sid, distance=dist, width=s["width"], height=s["height"],
               boxes=boxes, scroll=scroll)
    click_gain = any(b["next_dist"] < dist for b in boxes)
    scrolls_gain = scroll["down"] < dist, scroll["up"] < dist
    if not click_gain and all(scrolls_gain):  # only "any scroll" scores: no signal in the direction
        return None
    if not click_gain and not any(scrolls_gain):  # nothing scores: no gradient
        return None
    was = env.sid  # oracle_action reads env.sid: point it at this row's state, then put it back
    env.sid = sid
    a = env.oracle_action(d)  # a strictly-reducing action, written as a model reply; the self-test must score it 1
    row["oracle"] = (dict(name="click", point=[a["y"] / s["height"] * 1000, a["x"] / s["width"] * 1000]) if a["action"] == "click"
                     else dict(name="scroll", direction="down" if a["dy"] > 0 else "up"))
    env.sid = was
    return row


def expert_path(url, d):
    """(sid, history) pairs along the oracle's route, in gemma_graph.py's line format."""
    env.reset(url)
    path = [(env.sid, [])]
    for _ in range(40):
        a = env.oracle_action(d)
        if a is None or a["action"] == "done":
            break
        sid = env.sid
        said = (f"{len(path)}. click() - I clicked \"{env.hit(sid, a['x'], a['y']).get('text', '')[:60]}\"."
                if a["action"] == "click" else f"{len(path)}. scroll({'down' if a['dy'] > 0 else 'up'}) - I scrolled to look further.")
        _, _, done, _ = env.step(a)
        if done:
            break
        path.append((env.sid, path[-1][1] + [said]))
    return path


def build(n_rows, seed):
    rng = random.Random(seed)
    urls = sorted(u for u in env.pages if any(s["url"] == u for s in env.states.values()))
    held = {u for i, u in enumerate(urls) if i % 5 == 4}  # held-out split by target page
    rows, seen, tries = [], set(), 0
    while len(rows) < n_rows and tries < 400 * n_rows:
        tries += 1
        url, _ = env.sample_task(rng)
        if url is None:
            break
        d = env.dist_to(url)
        candidates = expert_path(url, d)  # on-path states with their true history prefixes
        finite = [sid for sid, dist in d.items() if 0 < dist < 10 ** 8]
        if finite:
            for sid in rng.sample(finite, min(2, len(finite))):  # off-path recovery states, empty history
                if sid not in [c[0] for c in candidates]:
                    candidates.append((sid, []))
        for sid, history in candidates:
            if (url, sid) in seen or d.get(sid, 0) <= 0:
                continue
            seen.add((url, sid))
            row = make_row(url, sid, history, d)
            if row:
                row["split"] = "held" if url in held else "train"
                rows.append(row)
            if len(rows) >= n_rows:
                break
    return rows


def self_test(rows, rng):
    """score() must agree with the environment (gemma_graph.move semantics) on random replies, and the oracle must
    always score 1. Any mismatch is a bug in the row, not in the model."""
    bad = oracle_bad = checked = 0
    for row in rows:
        if score(row, row["oracle"]) != 1:
            oracle_bad += 1
        s, sid, d = env.states[row["sid"]], row["sid"], env.dist_to(row["url"])
        for _ in range(8):
            checked += 1
            if rng.random() < 0.5:
                action = dict(name="click", point=[rng.uniform(0, 1000), rng.uniform(0, 1000)])
            else:
                action = dict(name="scroll", direction=rng.choice(("down", "up")))
            if score(row, action) != int(d.get(move(sid, action), 10 ** 9) < row["distance"]):
                bad += 1
    print(f"self-test: oracle scored 1 on {len(rows) - oracle_bad}/{len(rows)} rows; "
          f"score() matched the environment on {checked - bad}/{checked} random replies")
    return oracle_bad == 0 and bad == 0


def move(sid, action):
    """gemma_graph.move, against the live environment, for the equivalence check."""
    s = env.states[sid]
    if action.get("name") == "click" and good(action.get("point")):
        b = env.hit(sid, action["point"][1] / 1000 * s["width"], action["point"][0] / 1000 * s["height"])
        return (env.target_state(b, sid) if b else None) or sid
    if action.get("name") == "scroll":
        k = s["k"] + (1 if action.get("direction") == "down" else -1)
        return f"{s['page']}:{k}" if 0 <= k < env.n_scroll[s["page"]] else sid
    return sid


if __name__ == "__main__":
    root = sys.argv[1]
    out_path = sys.argv[2]
    n_rows = int(sys.argv[sys.argv.index("--rows") + 1]) if "--rows" in sys.argv else ROW
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
    env = GraphEnv(root)
    rows = build(n_rows, seed)
    with open(out_path, "w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    held = sum(r["split"] == "held" for r in rows)
    dists = [r["distance"] for r in rows]
    print(f"rows {len(rows)} ({held} held) over {len({r['url'] for r in rows})} target pages; "
          f"distance min/median/max {min(dists)}/{sorted(dists)[len(dists) // 2]}/{max(dists)}")
    ok = self_test(rows, random.Random(1))
    print("SELF-TEST", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)
