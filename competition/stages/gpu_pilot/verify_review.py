import base64, io, importlib.util, json, os, re, collections
import pandas as pd
from PIL import Image, ImageDraw
HALO = os.path.expanduser("~/Downloads/halo-work/halo-private")
spec = importlib.util.spec_from_file_location("b", HALO + "/competition/data/build_screen_steps.py"); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
H = os.path.expanduser("~/Downloads/halo-data/screen_steps_v7/")
for split in ("train", "dev", "test"):
    d = pd.read_parquet(H + split + ".parquet")
    rows = d.to_dict("records")
    print(split, "blind answers (strict):", {k: round(v, 3) for k, v in b.blind_scores(rows).items()})
    nul = [r for r in rows if r["action_type"] == "keyboard_type" and not json.loads(r["answer"]).get("bbox")]
    last = collections.Counter()
    for r in nul:
        hist = r["prompt"].split("Steps so far:\n", 1)[1].rsplit("\nNext step JSON:", 1)[0]
        found = re.findall(r"(?m)^\d+\. (\w+)\(", hist)
        last[found[-1] if found else "none"] += 1
    print(f"  typing rows without a box {len(nul)}; last history step: {dict(last)}")
    merged = [r for r in rows if r["action_type"] == "keyboard_type" and json.loads(r["answer"]).get("bbox")]
    big = [r["id"][:8] for r in merged if (lambda a: a["bbox"][2] * a["bbox"][3] > 0.05 * a["width"] * a["height"])(json.loads(r["answer"]))]
    print(f"  merged rows {len(merged)}; target box over 5% of the screen: {len(big)}")

def tiles(split, rows, path):
    cells = []
    for r in rows:
        a = json.loads(r["answer"]); im = Image.open(io.BytesIO(base64.b64decode(r["screenshot_b64"]))).convert("RGB")
        x, y, w, h = a["bbox"]; cx, cy = x + w / 2, y + h / 2
        ImageDraw.Draw(im).rectangle([x - 3, y - 3, x + w + 3, y + h + 3], outline=(255, 0, 0), width=4)
        left = int(max(0, min(cx - 350, im.width - 700))); top = int(max(0, min(cy - 150, im.height - 300)))
        crop = im.crop((left, top, left + 700, top + 300)).resize((420, 180))
        cell = Image.new("RGB", (420, 204), "white"); cell.paste(crop, (0, 24))
        ImageDraw.Draw(cell).text((4, 6), f"{len(cells)+1}. {r['id'][:6]}  types: {a['params']['text'][:48]}", fill="black")
        cells.append(cell)
    n = len(cells); sheet = Image.new("RGB", (1272, 208 * ((n + 2) // 3)), (90, 90, 90))
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % 3) * 426, (i // 3) * 208))
    sheet.save(path); print("saved", path, sheet.size)
dev = pd.read_parquet(H + "dev.parquet"); train = pd.read_parquet(H + "train.parquet")
pick = lambda d: [r for r in d.to_dict("records") if r["action_type"] == "keyboard_type" and json.loads(r["answer"]).get("bbox")]
tiles("dev", pick(dev), "merged_dev.png")
t = pick(train); import random; random.seed(0); tiles("train", random.sample(t, 24), "merged_train24.png")
