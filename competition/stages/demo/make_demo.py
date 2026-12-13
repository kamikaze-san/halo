"""Build a demo video from REAL live-eval episodes (x125 adapter, Tavily search page, headed Chrome on Modal): each frame = the screenshot the model saw,
a red ring where it clicked, and a caption with its one-line thought and action. Episodes are chosen where the trained arm succeeded (both judges) and base failed,
and never one where a thought mentions a CAPTCHA/verification. Uses only Pillow and Playwright's bundled ffmpeg (VP8 webm). Usage: python3 make_demo.py"""
import glob, json, os, subprocess, sys, textwrap
from PIL import Image, ImageDraw, ImageFont
R = os.path.expanduser("~/Downloads/halo-work/collab/live-eval/runs/fc3")
OUT = os.path.dirname(os.path.abspath(__file__)); FRAMES = f"{OUT}/frames"; os.makedirs(FRAMES, exist_ok=True)
FF = os.path.expanduser("~/Library/Caches/ms-playwright/ffmpeg-1011/ffmpeg-mac")
PICK = sys.argv[1:] or ["webvoyager:8", "online_mind2web:43", "webvoyager:5"]
FONT = lambda n: ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", n)
rows = {}
for f in glob.glob(f"{R}/out/x125_L*.jsonl"):
    for l in open(f):
        r = json.loads(l); rows[r["id"]] = r
BAD = ("captcha", "verify you are human", "robot", "cloudflare", "unusual traffic")
def thought(t):
    raw = t.get("raw") or ""
    try:
        return json.loads(raw.strip().strip("`").replace("json\n", "", 1)).get("thought", "")
    except Exception:
        return ""
n = 0
for tid in PICK:
    r = rows[tid]; pt = r["per_turn"]; thoughts = [thought(t) for t in pt]
    assert r["status"] == "done" and not any(b in x.lower() for x in thoughts for b in BAD), f"{tid} not usable"
    shots = [f"{R}/out/shots/{s}" for s in r["shots"]]
    for k, shot in enumerate(shots):
        im = Image.open(shot).convert("RGB").resize((1280, 720)); d = ImageDraw.Draw(im)
        act = pt[k]["action"] if k < len(pt) else None
        if act and act.get("point"):
            x, y = act["point"]; d.ellipse([x - 22, y - 22, x + 22, y + 22], outline=(230, 30, 30), width=5)
        bar = Image.new("RGB", (1280, 190), (18, 18, 24)); b = ImageDraw.Draw(bar)
        for j, line in enumerate(textwrap.wrap("Task: " + r["task"], 105)[:2]): b.text((20, 8 + 26 * j), line, font=FONT(21), fill=(255, 255, 255))
        if act:
            a = act["name"] + ("(" + (act.get("text") or act.get("direction") or "") + ")" if act["name"] in ("keyboard_type", "scroll") else "")
            b.text((20, 66), f"Step {k + 1}/{len(pt)}   action: {a}", font=FONT(22), fill=(120, 200, 255))
            for j, line in enumerate(textwrap.wrap("Model: " + thoughts[k], 120)[:2]): b.text((20, 98 + 27 * j), line, font=FONT(20), fill=(210, 210, 210))
        else:
            b.text((20, 66), "Final answer sent", font=FONT(22), fill=(120, 230, 140))
            for j, line in enumerate(textwrap.wrap((r.get("answer") or "")[:330], 120)[:2]): b.text((20, 98 + 27 * j), line, font=FONT(20), fill=(210, 210, 210))
        b.text((660, 164), "Gemma 4 26B-A4B + GRPO LoRA (x125) | screenshots only | live eval", font=FONT(15), fill=(150, 150, 160))
        fr = Image.new("RGB", (1280, 910)); fr.paste(im, (0, 0)); fr.paste(bar, (0, 720))
        for _ in range(2 if k < len(pt) else 4): fr.save(f"{FRAMES}/{n:04d}.jpg", quality=92); n += 1   # hold 2 (or 4 on the last) ticks
print("frames", n)
open(f"{OUT}/all.mjpeg", "wb").write(b"".join(open(f, "rb").read() for f in sorted(glob.glob(f"{FRAMES}/*.jpg"))))   # bundled ffmpeg: no image2/pipe, only a file of joined JPEGs
subprocess.run([FF, "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", "1.2", "-i", f"{OUT}/all.mjpeg", "-c:v", "libvpx", "-b:v", "1500k", "-r", "10", f"{OUT}/demo.webm"], check=True)
frames = [Image.open(f).resize((800, 568)).convert("P", palette=Image.ADAPTIVE, colors=128) for f in sorted(glob.glob(f"{FRAMES}/*.jpg"))]
frames[0].save(f"{OUT}/demo.gif", save_all=True, append_images=frames[1:], duration=800, loop=0, optimize=True)
print({f: round(os.path.getsize(f"{OUT}/{f}") / 1e6, 2) for f in ("demo.webm", "demo.gif")}, "MB")
