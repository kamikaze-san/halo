import json, math, os, sys, collections
sys.path.insert(0, os.path.expanduser("~/Downloads/halo-work/halo-private"))
import pandas as pd
from halo.environments.tasks.screen_step import parse_action, load_expected, score_action
R = os.path.expanduser("~/Downloads/halo-data/main1_replies")
d = pd.read_parquet(os.path.expanduser("~/Downloads/halo-data/screen_steps_v6/dev.parquet"))
rows = {r.id: r for r in d.itertuples()}
exp = {i: load_expected(r.answer) for i, r in rows.items()}
def load(n): return {x["id"]: x for x in map(json.loads, open(f"{R}/{n}.jsonl"))}
runs = {n: load(n) for n in ("exact_untrained", "exact_trained", "server_untrained", "server_trained")}
for n, v in runs.items():
    assert set(v) == set(rows), (n, len(v))
def right(n, i, tol=0.0):
    x = runs[n][i]
    if x.get("cut"): return False
    return score_action(parse_action(x["reply"] or ""), exp[i], tol, "exact") > 0.999
for n in runs: print(n, sum(right(n, i) for i in rows), "stored", sum((x["reward"] or 0) > 0.999 for x in runs[n].values()))
clicks = [i for i in rows if exp[i]["name"] == "click"]
def look(n, i):
    a = parse_action(runs[n][i]["reply"] or "")
    if not a: return ("unreadable", None, None)
    if a.get("name") != "click": return (a.get("name"), None, None)
    p = a.get("point")
    if not (isinstance(p, list) and len(p) == 2): return ("bad point", None, None)
    e = exp[i]; l, t, w, h = e["bbox"]
    y, x = p[0] / 1000 * e["height"], p[1] / 1000 * e["width"]
    dist = math.hypot(max(l - x, 0, x - l - w), max(t - y, 0, y - t - h))
    return ("click", dist, (x, y))
print("\nclick screens", len(clicks), "box median w,h px", pd.Series([exp[i]["bbox"][2] for i in clicks]).median(), pd.Series([exp[i]["bbox"][3] for i in clicks]).median(),
      "screen", exp[clicks[0]]["width"], exp[clicks[0]]["height"])
for route in ("exact", "server"):
    u, t = route + "_untrained", route + "_trained"
    print(f"\n== {route} ==")
    for n in (u, t):
        c = collections.Counter()
        for i in clicks:
            k, dist, _ = look(n, i)
            if k != "click": c["other: " + str(k)] += 1
            elif dist == 0: c["inside box"] += 1
            elif dist <= 20: c["miss by 0-20px"] += 1
            elif dist <= 60: c["miss by 20-60px"] += 1
            elif dist <= 200: c["miss by 60-200px"] += 1
            else: c["miss by >200px"] += 1
        print(n, dict(sorted(c.items())))
    for tol in (0, 10, 20, 40, 80, 150):
        a = [right(u, i, tol) for i in clicks]; b = [right(t, i, tol) for i in clicks]
        print(f"tolerance {tol:3d}px: untrained {sum(a)} trained {sum(b)}  only trained {sum(y and not x for x, y in zip(a, b))} only untrained {sum(x and not y for x, y in zip(a, b))}")
    both = [(i, look(u, i), look(t, i)) for i in clicks]
    both = [(i, a, b) for i, a, b in both if a[0] == "click" and b[0] == "click"]
    moved = [math.dist(a[2], b[2]) for _, a, b in both]
    print("both arms click:", len(both), " same spot (<=15px):", sum(m <= 15 for m in moved), " 15-60px apart:", sum(15 < m <= 60 for m in moved), " >60px apart:", sum(m > 60 for m in moved))
    for label, keep in (("only trained right", lambda i: right(t, i) and not right(u, i)), ("only untrained right", lambda i: right(u, i) and not right(t, i))):
        print(" ", label)
        for i in clicks:
            if keep(i):
                a, b = look(u, i), look(t, i)
                f = lambda z: z[0] if z[0] != "click" else f"click miss {z[1]:.0f}px"
                gap = f", spots {math.dist(a[2], b[2]):.0f}px apart" if a[2] and b[2] else ""
                print(f"    {i[:8]}:{i.split(':')[1]:>3} {rows[i].host:20s} box {exp[i]['bbox'][2]:.0f}x{exp[i]['bbox'][3]:.0f} | untrained {f(a)} | trained {f(b)}{gap}")
# action-name choice over all screens (before any pixel or text detail)
print()
for route in ("exact", "server"):
    for n in (route + "_untrained", route + "_trained"):
        ok = sum((parse_action(runs[n][i]["reply"] or "") or {}).get("name") == exp[i]["name"] for i in rows)
        pred = collections.Counter(str((parse_action(runs[n][i]["reply"] or "") or {}).get("name")) for i in rows)
        okc = sum((parse_action(runs[n][i]["reply"] or "") or {}).get("name") == "click" for i in clicks)
        print(n, "right action type", ok, "/ 237; on click screens chose click", okc, "/ 79; chose", dict(pred))
print("human", dict(collections.Counter(e["name"] for e in exp.values())))
# per task
task = lambda i: (rows[i].prompt if isinstance(rows[i].prompt, str) else rows[i].prompt[-1]["content"]).split("\n")[0]
print("\nfirst task line sample:", task(clicks[0])[:150])
for route in ("exact", "server"):
    g = collections.defaultdict(lambda: [0, 0, 0, ""])
    for i in rows:
        k = g[task(i)]; k[0] += 1; k[1] += right(route + "_untrained", i); k[2] += right(route + "_trained", i); k[3] = rows[i].host
    ahead = sum(v[2] > v[1] for v in g.values()); behind = sum(v[2] < v[1] for v in g.values()); n = ahead + behind
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(ahead, behind) + 1)) / 2 ** n)
    diffs = [v[2] - v[1] for v in g.values()]
    # exact sign-flip test on the per-task net differences
    nz = [abs(x) for x in diffs if x]
    dist = collections.Counter({0: 1})
    for x in nz:
        new = collections.Counter()
        for s, c in dist.items(): new[s + x] += c; new[s - x] += c
        dist = new
    pf = sum(c for s, c in dist.items() if abs(s) >= abs(sum(diffs))) / 2 ** len(nz)
    print(f"{route}: tasks {len(g)} ahead {ahead} behind {behind} tied {len(g)-n} sign p={p:.3f}; net {sum(diffs)} task-level sign-flip p={pf:.3f}; net per task {sorted(diffs)}")
    s = collections.defaultdict(lambda: [0, 0, 0])
    for v in g.values():
        s[v[3]][0] += v[0]; s[v[3]][1] += v[1]; s[v[3]][2] += v[2]
    print("  by site (n, untrained, trained):", dict(s))
