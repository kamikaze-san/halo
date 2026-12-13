"""Re-cut a Firecrawl capture into one state per scroll position, down to the bottom of every page, from the saved
full-page screenshots. No network, no credits. Page order and ids are those of the source graph.
  python3 recut.py <source graph dir> <new dir> [x0,y0,x1,y1 regions to drop, as in filter_graph.py ...]"""
import hashlib, json, os, sys
from PIL import Image, ImageDraw

from capture import norm

Image.MAX_IMAGE_PIXELS = None
src, out, regions = sys.argv[1], sys.argv[2], [tuple(map(int, r.split(","))) for r in sys.argv[3:]]
old = json.load(open(os.path.join(src, "graph.json")))
VW, VH = old["viewport"]
STEP = int(VH * 0.8)
os.makedirs(os.path.join(out, "img"))
states, dropped, total = {}, 0, 0
for url, pid in old["pages"].items():
    tag = hashlib.md5(url.encode()).hexdigest()[:16]
    saved = json.load(open(os.path.join(src, "raw", tag + ".json")))
    full = Image.open(os.path.join(src, "raw", tag + "_full.png")).convert("RGB")
    page, (W, H) = saved["js"], full.size
    scale = W / page["width"]
    count = max(0, -(-(H - VH) // STEP)) if H > VH else 0
    for k in range(count + 1):
        top = min(k * STEP, max(0, H - VH))
        tile = full.crop((0, top, W, min(H, top + VH)))
        # A dropped region is painted over too: links that look clickable but do nothing would mislead the model.
        for a, b, c, d in regions:
            first = b if k == 0 else 0
            if first < tile.size[1]:
                ImageDraw.Draw(tile).rectangle([a, first, c - 1, min(d, tile.size[1]) - 1], fill="white")
        image = f"img/p{pid:04d}_s{k}.jpg"
        tile.save(os.path.join(out, image), quality=85)
        boxes = []
        for e in page["els"]:
            x, y, w, h = e["x"] * scale, e["y"] * scale - top, e["w"] * scale, e["h"] * scale
            if y + h <= 0 or y >= tile.size[1] or x + w <= 0 or x >= W:
                continue
            x0, y0 = max(0, x), max(0, y)
            box = dict(e, x=round(x0), y=round(y0), w=round(min(W, x + w) - x0), h=round(min(tile.size[1], y + h) - y0),
                       href=norm(e["href"]) if (e["href"] or "").startswith("http") else e["href"])
            total += 1
            if (box["tag"] == "A" and not box["text"]) or any(
                    box["x"] >= a and box["y"] >= (b if k == 0 else 0) and box["x"] + box["w"] <= c and box["y"] + box["h"] <= d
                    for a, b, c, d in regions):
                dropped += 1
                continue
            boxes.append(box)
        states[f"{pid}:{k}"] = dict(page=pid, k=k, url=url, title=page["title"], image=image, scroll_y=top, width=W,
                                    height=tile.size[1], boxes=boxes,
                                    text=(saved["data"].get("markdown") or "")[:4000] if k == 0 else "")
json.dump(dict(old, states=states), open(os.path.join(out, "graph.json"), "w"))
print(f"pages {len(old['pages'])}, states {len(states)} (before {len(old['states'])}); boxes dropped {dropped} of {total}")
