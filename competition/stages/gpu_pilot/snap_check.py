"""snap_to_element (agent_loop_V1.12.py, defined there but never called) applied to saved model points."""
import ast, base64, io, json, math, os, re, sys
import cv2, numpy as np, pandas as pd
from PIL import Image
H = os.path.expanduser("~/Downloads/halo-data/")
src = open(os.path.expanduser("~/Downloads/MARCH-Orz/agent_loop_V1.12.py")).read()
node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "snap_to_element")
exec(compile(ast.Module([node], []), "snap", "exec"))
cv2.setNumThreads(2)

def point_of(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        p = json.loads(m.group(0))["action"]["point"]
        return float(p[1]), float(p[0])  # x, y on 0-1000
    except Exception:
        return None

def dist(x, y, box):
    left, top, w, h = box
    return math.hypot(max(left - x, 0, x - (left + w)), max(top - y, 0, y - (top + h)))

def rows_of(name):
    d = pd.read_parquet(H + name, columns=["id", "answer", "action_type", "screenshot_b64"])
    return {r.id: r for r in d.itertuples() if json.loads(r.answer).get("bbox") and r.action_type in ("click", "keyboard_type")}

practice = rows_of("screen_steps_v6/dev.parquet"); graded = rows_of("screen_steps_v6/test.parquet")
def load(path, key="reply", arm=None):
    out = {}
    for d in map(json.loads, open(H + path)):
        if arm is None or d.get("arm") == arm:
            out[d["id"]] = d[key]
    return out
SETS = [("practice, GPU untrained", practice, load("main1_replies/exact_untrained.jsonl")),
        ("practice, GPU trained", practice, load("main1_replies/exact_trained.jsonl")),
        ("practice, Mac untrained type-with-point", practice, load("setup_test/replies_typepoint.jsonl", "raw")),
        ("graded test, Mac untrained", graded, load("setup_test/replies_graded.jsonl", "raw", "fmt1120"))]
for label, rows, replies in SETS:
    items = [(i, point_of(replies[i])) for i in rows if i in replies and point_of(replies[i])]
    print(f"\n{label}: {len(items)} points on screens with a target box")
    for radius in (60, 30, 15):
        for tol in (0, 20):
            before = after = won = lost = 0; near = fixed = 0; moved = []
            for i, (x, y) in items:
                a = json.loads(rows[i].answer)
                jpeg = base64.b64decode(rows[i].screenshot_b64)
                w, h = Image.open(io.BytesIO(jpeg)).size
                assert (w, h) == (a["width"], a["height"])
                px, py = x / 1000 * w, y / 1000 * h
                sx, sy = snap_to_element(jpeg, x, y, search_radius=radius)
                d0, d1 = dist(px, py, a["bbox"]), dist(sx, sy, a["bbox"])
                h0, h1 = d0 <= tol, d1 <= tol
                before += h0; after += h1; won += h1 and not h0; lost += h0 and not h1
                if 0 < d0 <= 40: near += 1; fixed += d1 == 0
                moved.append(math.hypot(sx - px, sy - py))
            print(f"  radius {radius:2d}, tolerance {tol:2d}px: hits {before} -> {after} (fixed {won}, broke {lost}); near misses (<=40px) {near}, now inside {fixed}; median move {np.median(moved):.0f}px")
