"""No-model checks on a captured page graph; run before any model work on a new graph. NOT sufficient on their own: the
faulty MDN graph passes them (RESULTS_halo.md §165) -- its misplaced side-column rectangles sit over other text, and
in-page jumps are only 20% of all boxes. Also draw the stored rectangles over a few screens and look.
  python3 validate.py <graph dir>          (exit 1 if a threshold is crossed)
Checks, over all states:
  blank  a text-bearing box whose image crop is near-uniform (grayscale mean absolute deviation < 3 of 255): the stored
         rectangle is misplaced or invisible. Reported as a share of all text boxes and grouped into 200-px x buckets --
         a whole misplaced column shows as one bucket. Fails above 5% overall, or any bucket with >= 10 text boxes
         above 30% blank (the MDN column held a dozen-plus entries in ~130 px of x).
  dead   boxes whose click does nothing in the environment: same-page links without a recorded jump target (in-page
         jumps), href-less buttons, and links leaving the captured graph -- reported as shares of all boxes, with the
         jump-carrying same-page links (jump_y, firecrawl captures) counted separately. Fails above 30% same-page: the
         faulty MDN run sat near 60% of clicks there, and a usable page graph must let most clicks carry a transition.
  reach  pages no state can reach from the start state (BFS over the environment's own transitions). Fails above 10%:
         unreachable pages can never be targets and were wasted capture credits.
"""
import collections, os, sys

import numpy as np
from PIL import Image
from env import GraphEnv

BLANK_MAD, BUCKET = 3.0, 200


def crop_blank(image, box):
    x, y, w, h = box["x"], box["y"], box["w"], box["h"]
    if w < 1 or h < 1 or y + h < 0 or x + w < 0 or y >= image.shape[0] or x >= image.shape[1]:
        return None
    patch = image[max(0, y):min(image.shape[0], y + h), max(0, x):min(image.shape[1], x + w)]
    if patch.size == 0:
        return None
    return float(np.abs(patch - patch.mean()).mean()) < BLANK_MAD


def main():
    root = sys.argv[1]
    env = GraphEnv(root)
    text_boxes = blank = 0
    buckets = collections.defaultdict(lambda: [0, 0])  # x bucket -> [text boxes, blank]
    kinds = collections.Counter()
    for sid, s in env.states.items():
        image = np.asarray(Image.open(os.path.join(root, s["image"])).convert("L"))
        pid = s["page"]
        for b in s["boxes"]:
            href = b.get("href") or ""
            if b.get("jump_y") is not None and env.pages.get(href) == pid:
                kinds["jump (carried to its slice)"] += 1
            elif href and env.pages.get(href) == pid:
                kinds["same-page, no jump (in-page jump, dead)"] += 1
            elif not href:
                kinds["no href (button, dead)"] += 1
            elif href not in env.pages:
                kinds["leaves the graph"] += 1
            else:
                kinds["link inside the graph"] += 1
            if b.get("text"):
                text_boxes += 1
                blank_add = 1 if crop_blank(image, b) else 0
                blank += blank_add
                bucket = buckets[b["x"] // BUCKET * BUCKET]
                bucket[0] += 1
                bucket[1] += blank_add
    reachable = set()
    start = f"{env.pages[env.g['start']]}:0"
    queue, seen = [start], {start}
    while queue:
        u = queue.pop()
        reachable.add(env.states[u]["page"])
        for _, t in env.neighbours(u):
            if t not in seen:
                seen.add(t)
                queue.append(t)
    stranded = [u for u in env.pages if env.pages[u] not in reachable]

    total = sum(kinds.values())
    same_page = kinds["same-page, no jump (in-page jump, dead)"]
    bad_buckets = {k: v for k, v in buckets.items() if v[0] >= 10 and v[1] / v[0] > 0.30}
    print(f"states {len(env.states)}, pages {len(env.pages)}, boxes {total}")
    print("boxes by kind:", dict(kinds))
    print(f"blank-with-text crops: {blank}/{text_boxes} ({100 * blank / max(text_boxes, 1):.1f}%)")
    top = sorted(buckets.items(), key=lambda kv: -kv[1][1] / kv[1][0])[:5]
    print("blankest x buckets (x, text boxes, blank share):",
          [(k, v[0], round(v[1] / v[0], 2)) for k, v in top if v[1]])
    print(f"unreachable pages: {len(stranded)}/{len(env.pages)}", stranded[:8])
    fail = []
    if text_boxes and blank / text_boxes > 0.05:
        fail.append(f"blank-with-text share {100 * blank / text_boxes:.1f}% > 5%")
    if bad_buckets:
        fail.append(f"x buckets with >30% blank text boxes: {sorted(bad_buckets)}")
    if total and same_page / total > 0.30:
        fail.append(f"same-page (dead) box share {100 * same_page / total:.1f}% > 30%")
    if stranded and len(stranded) / len(env.pages) > 0.10:
        fail.append(f"unreachable pages {len(stranded)}/{len(env.pages)} > 10%")
    if fail:
        print("FAIL:", "; ".join(fail))
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
