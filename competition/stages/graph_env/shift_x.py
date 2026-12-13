"""Repairs a sideways offset between a capture's link areas and its drawn text (no network). The MDN captures measure the
page about 7 px left of where the screenshot draws it (RESULTS_halo.md §175). The offset is the shift that puts the most
blue pixels under the blue links of a sample of screens; every area of every screen is moved by it. Images are unchanged
(hard-linked).
  python shift_x.py <graph dir> <new dir> [--dx N]      (--dx: move by N px instead of the measured offset)"""
import json, os, random, sys

import numpy as np
from PIL import Image

REACH, SAMPLE = 20, 150


def measure(root, graph):
    """(offset in px, share of the nearby blue pixels inside the areas at offset 0, the same at the offset, links used)."""
    states = random.Random(0).sample(sorted(graph["states"]), min(SAMPLE, len(graph["states"])))
    total, links = np.zeros(2 * REACH + 1), 0
    for sid in states:
        state = graph["states"][sid]
        pixels = np.asarray(Image.open(os.path.join(root, state["image"])).convert("RGB"), dtype=np.int16)
        blue = (pixels[:, :, 2] - pixels[:, :, 0]) > 60
        height, width = blue.shape
        for b in state["boxes"]:
            x, y, w, h = b["x"], b["y"], b["w"], b["h"]
            if b.get("tag") != "A" or not b.get("text") or h > 26 or y < 100 or x < REACH or x + w + REACH >= width or y + h > height:
                continue
            columns = blue[y:y + h, x - REACH:x + w + REACH].sum(0)
            inside = np.array([columns[d:d + w].sum() for d in range(2 * REACH + 1)], float)
            if inside.max() >= 20:
                total += inside / columns.sum()
                links += 1
    assert links >= 30, f"only {links} blue links to measure on"
    best = np.flatnonzero(total >= total.max() * 0.999) - REACH
    offset = int(best[np.abs(best - best.mean()).argmin()])
    return offset, total[REACH] / links, total[REACH + offset] / links, links


def main():
    src, out = sys.argv[1], sys.argv[2]
    graph = json.load(open(os.path.join(src, "graph.json")))
    offset, before, after, links = measure(src, graph)
    if "--dx" in sys.argv:
        offset = int(sys.argv[sys.argv.index("--dx") + 1])
    os.makedirs(os.path.join(out, "img"))
    for state in graph["states"].values():
        target = os.path.join(out, state["image"])
        if not os.path.exists(target):
            os.link(os.path.join(src, state["image"]), target)
        for b in state["boxes"]:
            right = min(state["width"], b["x"] + b["w"] + offset)
            b["x"] = max(0, b["x"] + offset)
            b["w"] = max(0, right - b["x"])
    json.dump(graph, open(os.path.join(out, "graph.json"), "w"))
    print(f"measured on {links} blue links: share under their areas {before:.3f} as captured, {after:.3f} moved; "
          f"moved every area by {offset} px")
    print(f"check of the new graph: offset {measure(out, graph)[0]} px left over")


if __name__ == "__main__":
    main()
