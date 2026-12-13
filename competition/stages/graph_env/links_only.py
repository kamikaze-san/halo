"""Variant of the captured MDN graph with the site search painted out of the header (first screen of each page), because a
link graph cannot carry a search. Unchanged images are hard-linked.  python links_only.py <graph dir> <new dir>"""
import json, os, sys
from PIL import Image, ImageDraw

SEARCH = (1522, 10, 1665, 58)  # search field and sign-in icon in the 1920-wide header

src, out = sys.argv[1], sys.argv[2]
os.makedirs(f"{out}/img", exist_ok=False)
g = json.load(open(f"{src}/graph.json"))
painted = dropped = 0
for state in g["states"].values():
    source, target = os.path.join(src, state["image"]), os.path.join(out, state["image"])
    if state["k"] == 0:
        image = Image.open(source).convert("RGB")
        ImageDraw.Draw(image).rectangle(SEARCH, fill="white")
        image.save(target, quality=85)
        painted += 1
        keep = [b for b in state["boxes"] if not (b["y"] < SEARCH[3] and b["x"] + b["w"] > SEARCH[0] and b["x"] < SEARCH[2])]
        dropped += len(state["boxes"]) - len(keep)
        state["boxes"] = keep
    elif not os.path.exists(target):
        os.link(source, target)
json.dump(g, open(f"{out}/graph.json", "w"))
print(f"states {len(g['states'])}: painted {painted}, boxes dropped {dropped}")
