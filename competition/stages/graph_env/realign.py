"""Repairs the vertical drift of a Firecrawl capture from its saved full-page images (no network, no credits), then cuts
all screens again. On long pages the full-page screenshot drifts from the measured rectangles in steps of tens of px
(RESULTS_halo.md §170). Link text is coloured, so for each page the offset along the page is fitted from where coloured
pixels sit under the link rectangles: one offset per link, a penalty for every change (Viterbi). Other elements and jump
targets take the offset of the link just above them. The left column and the top 150 px are left as measured. The page
footer (its offset differs and nothing coloured pins it; it repeats the top bar) is painted out and its areas dropped,
as are text areas that land on uniform background. The header search field can be painted out too, since a page graph
cannot carry a search.
  python3 realign.py <firecrawl graph dir> <new dir> [--footer PX] [--footer-from TEXT] [--hide x0,y0,x1,y1]
  (--footer: the lowest PX pixels of a long page are painted out, default 255; --footer-from: every element from the last
  link with this text onwards, in document order, is the footer and is dropped; python docs: Python)"""
import hashlib, json, os, sys

import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None
OFFSETS = np.arange(-200, 41, 2)
CHANGE = 0.15          # cost of changing the offset between neighbouring links (a link scores at most about 0.3)
LEFT, TOP, VH = 340, 150, 1080
STEP = int(VH * 0.8)


def fit(colour, links):
    """offsets (page px) per link, links sorted by y: (x, y, w, h)."""
    score = np.zeros((len(links), len(OFFSETS)))
    H, W = colour.shape
    for i, (x, y, w, h) in enumerate(links):
        for j, d in enumerate(OFFSETS):
            y0, y1 = y + d, y + d + h
            if y0 >= 0 and y1 <= H:
                score[i, j] = colour[y0:y1, x:x + w].mean()
    best = score[0] - CHANGE * (OFFSETS != 0)  # the top of a page starts aligned
    back = np.zeros((len(links), len(OFFSETS)), int)
    for i in range(1, len(links)):
        j = int(best.argmax())
        stay = best >= best[j] - CHANGE
        back[i] = np.where(stay, np.arange(len(OFFSETS)), j)
        best = np.where(stay, best, best[j] - CHANGE) + score[i]
    path = [int(best.argmax())]
    for i in range(len(links) - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    path = path[::-1]
    return OFFSETS[path], float(score[np.arange(len(links)), path].mean()), float(score[:, list(OFFSETS).index(0)].mean())


def main():
    src, out = sys.argv[1], sys.argv[2]
    footer = int(sys.argv[sys.argv.index("--footer") + 1]) if "--footer" in sys.argv else 255
    tail = sys.argv[sys.argv.index("--footer-from") + 1] if "--footer-from" in sys.argv else None
    old = json.load(open(os.path.join(src, "graph.json")))
    VW = old["viewport"][0]
    os.makedirs(os.path.join(out, "img"))
    hide = tuple(map(int, sys.argv[sys.argv.index("--hide") + 1].split(","))) if "--hide" in sys.argv else None
    states, moved, dropped, before_all, after_all = {}, 0, 0, [], []
    for url, pid in old["pages"].items():
        tag = hashlib.md5(url.encode()).hexdigest()[:16]
        saved = json.load(open(os.path.join(src, "raw", tag + ".json")))
        full = Image.open(os.path.join(src, "raw", tag + "_full.png")).convert("RGB")
        page, (W, H) = saved["js"], full.size
        scale = W / page["width"]
        pixels = np.asarray(full, dtype=np.int16)
        colour = (pixels.max(2) - pixels.min(2)) > 60
        found = [i for i, e in enumerate(page["els"]) if tail and e["tag"] == "A" and e["text"] == tail]
        body = page["els"][:found[-1]] if len(found) > 1 else page["els"]
        dropped += len(page["els"]) - len(body)
        els = [dict(e, x=e["x"] * scale, y=e["y"] * scale, w=e["w"] * scale, h=e["h"] * scale,
                    jump=None if e.get("jump") is None else e["jump"] * scale) for e in body]
        movable = lambda e: e["x"] >= LEFT and e["y"] >= TOP
        links = sorted((e for e in els if movable(e) and e["tag"] == "A" and e["text"] and e["h"] <= 26 and e["x"] + e["w"] <= W),
                       key=lambda e: e["y"])
        ys, shift = [], []
        if len(links) >= 3:
            boxes = [(int(e["x"]), int(e["y"]), max(1, int(e["w"])), max(1, int(e["h"]))) for e in links]
            shift, after, before = fit(colour, boxes)
            ys = [e["y"] for e in links]
            before_all.append(before)
            after_all.append(after)

        def at(y):
            if not len(ys) or y < TOP:
                return 0
            return int(shift[max(0, int(np.searchsorted(ys, y, side="right")) - 1)])

        for e in els:
            if e["jump"] is not None:
                e["jump"] += at(e["jump"])
            if movable(e):
                d = at(e["y"])
                moved += d != 0
                e["y"] += d
        grey = np.asarray(full.convert("L"), dtype=np.float32)

        draw = ImageDraw.Draw(full)
        if H > VH:  # the footer's own links would otherwise be drawn and do nothing
            draw.rectangle((0, H - footer, W, H), fill="white")
        if hide:
            draw.rectangle(hide, fill="white")

        def kept(e):
            if H > VH and e["y"] + e["h"] / 2 > H - footer:
                return False
            if hide and e["x"] < hide[2] and e["x"] + e["w"] > hide[0] and e["y"] < hide[3] and e["y"] + e["h"] > hide[1]:
                return False
            if not e["text"]:
                return True
            patch = grey[max(0, int(e["y"])):max(0, int(e["y"] + e["h"])), max(0, int(e["x"])):max(0, int(e["x"] + e["w"]))]
            return patch.size > 0 and float(np.abs(patch - patch.mean()).mean()) >= 3.0

        total = len(els)
        els = [e for e in els if kept(e)]
        dropped += total - len(els)
        count = max(0, -(-(H - VH) // STEP)) if H > VH else 0
        for k in range(count + 1):
            top = min(k * STEP, max(0, H - VH))
            tile = full.crop((0, top, W, min(H, top + VH)))
            image = f"img/p{pid:04d}_s{k}.jpg"
            tile.save(os.path.join(out, image), quality=85)
            boxes = []
            for e in els:
                x, y, w, h = e["x"], e["y"] - top, e["w"], e["h"]
                if y + h <= 4 or y >= tile.size[1] - 4 or x + w <= 0 or x >= W:  # slivers at a screen edge are not offered
                    continue
                x0, y0 = max(0, x), max(0, y)
                href = e.get("href")
                boxes.append(dict(x=round(x0), y=round(y0), w=round(min(W, x + w) - x0), h=round(min(tile.size[1], y + h) - y0),
                                  tag=e["tag"], text=e["text"], jump_y=None if e["jump"] is None else round(e["jump"]),
                                  href=__import__("capture").norm(href) if (href or "").startswith("http") else href))
            states[f"{pid}:{k}"] = dict(page=pid, k=k, url=url, title=page["title"], image=image, scroll_y=top, width=W,
                                        height=tile.size[1], boxes=boxes,
                                        text=(saved["data"].get("markdown") or "")[:4000] if k == 0 else "")
    json.dump(dict(old, viewport=[VW, VH], states=states), open(os.path.join(out, "graph.json"), "w"))
    print(f"pages {len(old['pages'])}, states {len(states)}; elements moved {moved}, dropped {dropped}; mean coloured share under link boxes "
          f"{np.mean(before_all):.3f} -> {np.mean(after_all):.3f} over {len(after_all)} pages")


if __name__ == "__main__":
    main()
