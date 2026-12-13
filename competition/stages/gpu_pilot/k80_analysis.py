import collections, json, math, os, random, re
import pandas as pd
H = os.path.expanduser("~/Downloads/halo-data/")
dev = pd.read_parquet(H + "screen_steps_v6/dev.parquet", columns=["id", "answer", "action_type", "host"])
def load(p):
    return {d["id"]: d for d in map(json.loads, open(H + "main1_replies/" + p))}
A = {"full_u": load("exact_untrained.jsonl"), "full_t": load("exact_trained.jsonl"), "k80_u": load("k80/untrained.jsonl"), "k80_t": load("k80/trained.jsonl")}
ids = [i for i in dev.id if all(i in A[a] for a in A)]
kind = dict(zip(dev.id, dev.action_type)); host = dict(zip(dev.id, dev.host))
r = {a: {i: float(A[a][i]["reward"] >= 1) for i in ids} for a in A}
def name(a, i):
    m = re.search(r"\{.*\}", A[a][i]["reply"], re.S)
    try: return json.loads(m.group(0))["action"]["name"]
    except Exception: return "unreadable"
print("rows", len(ids), {a: int(sum(r[a].values())) for a in A})
def sign(w, l):
    return min(1.0, 2 * sum(math.comb(w + l, k) for k in range(min(w, l) + 1)) / 2 ** (w + l)) if w + l else 1.0
for a, b in (("k80_u", "k80_t"), ("full_u", "full_t")):
    t = collections.defaultdict(float)
    for i in ids: t[i.split(":")[0]] += r[b][i] - r[a][i]
    w = sum(v > 0 for v in t.values()); l = sum(v < 0 for v in t.values())
    random.seed(0); vals = list(t.values()); obs = sum(vals)
    flips = sum(abs(sum(v * random.choice((1, -1)) for v in vals)) >= abs(obs) for _ in range(100000)) / 100000
    print(f"{a}->{b} tasks ahead {w} behind {l} tied {len(t)-w-l} sign p={sign(w,l):.3f} flip p={flips:.3f}")
    sites = collections.defaultdict(lambda: [0, 0, 0])
    for i in ids:
        s = sites[host[i]]; s[0] += 1; s[1] += r[a][i]; s[2] += r[b][i]
    print("  sites", {k: (v[0], int(v[1]), int(v[2])) for k, v in sites.items()})
clicks = [i for i in ids if kind[i] == "click"]
habit = [i for i in clicks if name("full_u", i) == "keyboard_type"]
for a in A:
    print(a, "click screens: chose click", sum(name(a, i) == "click" for i in clicks), "typed", sum(name(a, i) == "keyboard_type" for i in clicks),
          "| of full-untrained's 21 typed screens: clicks", sum(name(a, i) == "click" for i in habit), "right", int(sum(r[a][i] for i in habit)),
          "| click rows right outside those", int(sum(r[a][i] for i in clicks if i not in habit)))
for a in A:
    sc = [i for i in ids if kind[i] == "scroll"]
    print(a, "scroll screens: chose", dict(collections.Counter(name(a, i) for i in sc).most_common(4)))
own = [i for i in clicks if name("k80_u", i) == "keyboard_type"]
print("pruned untrained typed on", len(own), "click screens; pruned trained clicks", sum(name("k80_t", i) == "click" for i in own), "right", int(sum(r["k80_t"][i] for i in own)))
rest = [i for i in ids if i not in own]
print("k80 without its own habit screens", int(sum(r["k80_u"][i] for i in rest)), "->", int(sum(r["k80_t"][i] for i in rest)), "of", len(rest))
msg = [i for i in ids if kind[i] == "send_msg_to_user"]
for a in A:
    other = [i for i in ids if kind[i] != "send_msg_to_user"]
    print(a, "says done: on the 15 real finish screens", sum(name(a, i) == "send_msg_to_user" for i in msg), "| on the other", len(other), "screens", sum(name(a, i) == "send_msg_to_user" for i in other))
