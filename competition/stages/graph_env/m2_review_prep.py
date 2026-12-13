"""Contact sheets for reviewing the Molmo 2 graph episodes: per episode a strip of the oracle path (each hop's
screenshot with the clicked box outlined in red, then the goal page), plus items.jsonl with task, answer rule,
hops and Muse's result. Usage: python3 m2_review_prep.py DATA_DIR OUT_DIR"""
import json, os, sys, collections
from PIL import Image, ImageDraw

D, OUT = sys.argv[1], sys.argv[2]
IMG = os.path.join(D, "export", "imgs")
os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
E = [json.loads(l) for l in open(os.path.join(D, "episodes.jsonl"))]
muse = {r["id"]: r for r in map(json.loads, open(os.path.join(D, "export", "muse_agent.jsonl")))}
rules = {}
for r in map(json.loads, open(os.path.join(D, "goal_judge.jsonl"))):
    if r.get("answer_rule"): rules[r["sample_id"]] = r["answer_rule"]
picked = {r["task_id"]: r for r in map(json.loads, open(os.path.join(D, "picked.jsonl")))}

def path(ep):
    st, goals = ep["states"], set(ep["goal_states"])
    q, prev = collections.deque([ep["start_state"]]), {ep["start_state"]: None}
    while q:
        s = q.popleft()
        if s in goals:
            out = []
            while prev[s]:
                p, bi = prev[s]; out.append((p, bi, s)); s = p
            return out[::-1]
        S = st[s]
        for i, b in enumerate(S["boxes"]):
            n = b.get("next_state")
            if n and n in st and n not in prev: prev[n] = (s, i); q.append(n)
        for d, n in (S.get("scroll") or {}).items():
            if n in st and n not in prev: prev[n] = (s, ("scroll", d)); q.append(n)
    return None

W = 560
items = []
for n, ep in enumerate(E):
    P = path(ep)
    if not P: continue
    tiles, hops = [], []
    for s, bi, t in P:
        S = ep["states"][s]; im = Image.open(os.path.join(IMG, S["image_path"])).convert("RGB")
        dr = ImageDraw.Draw(im)
        if isinstance(bi, int):
            b = S["boxes"][bi]; dr.rectangle([b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]], outline="red", width=6)
            hops.append(f"click {b['tag']} '{(b.get('text') or '')[:50]}'")
        else:
            hops.append(f"scroll {bi[1]}")
        tiles.append(im)
    G = ep["states"][P[-1][2]]; tiles.append(Image.open(os.path.join(IMG, G["image_path"])).convert("RGB"))
    tiles = tiles[:6]
    th = [t.resize((W, int(t.height * W / t.width))) for t in tiles]
    cols = min(3, len(th)); rows = -(-len(th) // cols); H = max(t.height for t in th)
    sheet = Image.new("RGB", (cols * W, rows * H), "white")
    for i, t in enumerate(th): sheet.paste(t, ((i % cols) * W, (i // cols) * H))
    name = f"img/ep{n:02d}.jpg"; sheet.save(os.path.join(OUT, name), quality=80)
    m = muse.get(ep["episode_id"], {})
    pk = picked.get(ep["sample_id"], {})
    items.append(dict(n=n, id=ep["episode_id"], image=name, task=ep["task"], kind=pk.get("kind"),
                      start_url=ep["states"][ep["start_state"]]["url"], goal_url=G["url"],
                      answer_rule=rules.get(ep["sample_id"]), hops=hops, tiles="start page, then each hop's result, last = goal page",
                      muse=dict(success=m.get("success"), reward=m.get("reward"), turns=m.get("turns"))))
with open(os.path.join(OUT, "items.jsonl"), "w") as f:
    for it in items: f.write(json.dumps(it) + "\n")
print(len(items), "items")
