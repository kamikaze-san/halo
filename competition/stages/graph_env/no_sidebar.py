"""Variant of the links-only MDN graph with the right-hand "In this article" column painted out. Its entries are in-page
jumps that a page graph cannot carry, and their stored boxes sit about 110 px above where they are drawn; no box in that
column leads to another captured page, so dropping them removes no transition. Unchanged images are hard-linked.
  python no_sidebar.py <links-only graph dir> <new dir>"""
import json, os, sys
from PIL import Image, ImageDraw

LEFT, TOP = 1360, 100  # main text ends at x 1344; the header ends above y 100 (1920x1080 captures)

src, out = sys.argv[1], sys.argv[2]
os.makedirs(f"{out}/img", exist_ok=False)
g = json.load(open(f"{src}/graph.json"))
painted = dropped = 0
for state in g["states"].values():
    source, target = os.path.join(src, state["image"]), os.path.join(out, state["image"])
    if state["k"] == 0:  # later screens are slices without the header and the column
        image = Image.open(source).convert("RGB")
        ImageDraw.Draw(image).rectangle((LEFT, TOP, image.width, image.height), fill="white")
        image.save(target, quality=85)
        painted += 1
    elif not os.path.exists(target):
        os.link(source, target)
    keep = [b for b in state["boxes"] if not (b["x"] >= LEFT and (b["y"] >= TOP or state["k"] > 0))]
    dropped += len(state["boxes"]) - len(keep)
    state["boxes"] = keep
json.dump(g, open(f"{out}/graph.json", "w"))
print(f"states {len(g['states'])}: painted {painted}, boxes dropped {dropped}")
