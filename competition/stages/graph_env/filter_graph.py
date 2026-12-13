"""Drop boxes inside given screen regions from a captured graph, keeping the original as graph_unfiltered.json.
Used where a full-page screenshot lays a region out differently from the measurement pass (MDN's left sidebar).
  python3 filter_graph.py <graph dir> x0,y0,x1,y1 [...]      a box goes when it lies wholly inside a region
On scrolled states (k > 0) a region starts at the top of the screen. Links with no visible text also go: on this crawl they
are entries of collapsed menus that the capture script of that run did not detect as hidden.
"""
import json, os, shutil, sys
root, regions = sys.argv[1], [tuple(map(int, r.split(","))) for r in sys.argv[2:]]
path, keep = os.path.join(root, "graph.json"), os.path.join(root, "graph_unfiltered.json")
if not os.path.exists(keep): shutil.copy(path, keep)
g = json.load(open(keep)); dropped = total = 0
for s in g["states"].values():
    boxes = [b for b in s["boxes"] if not (b["tag"] == "A" and not b["text"])
             and not any(b["x"] >= x0 and b["y"] >= (y0 if s["k"] == 0 else 0) and b["x"] + b["w"] <= x1 and b["y"] + b["h"] <= y1 for x0, y0, x1, y1 in regions)]
    total += len(s["boxes"]); dropped += len(s["boxes"]) - len(boxes); s["boxes"] = boxes
json.dump(g, open(path, "w")); print(f"dropped {dropped} of {total} boxes")
