"""Demo video v2 (product style) built from REAL live-eval episodes of the published adapter (w7_50, headed Chrome on Modal, Tavily search page).
Per step: the screenshot the model saw inside a browser mockup (real URL from the run log), an animated cursor that glides to the model's click point,
click ripple, typed text appearing character by character, scroll arrows, and a side panel with the model's one-line thought streamed word by word.
Episodes must be 'done', judged successful by BOTH judges for w7_50, with no CAPTCHA wording in any thought (selection rule of the writeup).
(Click points are [y, x] on the model 0-1000 grid and are mapped to the 1280x720 viewport.) Usage: python3 make_demo2.py [episode ids ...]  -> demo2.mp4 (1920x1080, 30 fps) ; frames are streamed to ffmpeg, nothing large is kept."""
import glob, json, math, os, subprocess, sys, textwrap
from urllib.parse import urlparse
from PIL import Image, ImageDraw, ImageFont, ImageFilter

R = os.path.expanduser("~/Downloads/halo-work/collab/live-eval/runs/fc3")
OUT = os.path.dirname(os.path.abspath(__file__))
FFMPEG = "/opt/homebrew/bin/ffmpeg"
ARM = "w7_50"
PICK = sys.argv[1:] or ["webvoyager:45", "online_mind2web:43", "webgym_test:300772"]
W, H, FPS = 1920, 1080, 30
BAD = ("captcha", "verify you are human", "robot", "cloudflare", "unusual traffic", "access denied")
F = lambda n, bold=False: ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", n, index=1 if bold else 0)

rows = {}
for f in glob.glob(f"{R}/out/{ARM}_L*.jsonl"):
    for l in open(f):
        r = json.loads(l); rows[r["id"]] = r
judged = {}
for pat in ("norm/judged_[wo]*.jsonl", "norm/judged_glm_*.jsonl"):
    for f in glob.glob(f"{R}/{pat}"):
        for l in open(f):
            r = json.loads(l)
            if r["arm"] == ARM and r.get("success") is not None: judged.setdefault(r["id"], []).append(bool(r["success"]))

def thought(t):
    try: return json.loads((t.get("raw") or "").strip().strip("`").replace("json\n", "", 1)).get("thought", "")
    except Exception: return ""

# ---------- static art ----------
def background():
    im = Image.new("RGB", (W, H)); px = im.load()
    for y in range(H):
        for x in range(0, W, 1):
            t = (x / W * 0.4 + y / H * 0.6)
            px[x, y] = (int(14 + 20 * t), int(16 + 18 * t), int(34 + 40 * t))
    return im
BG = background().filter(ImageFilter.GaussianBlur(2))
WIN = (60, 96, 1340, 96 + 720 + 60)           # browser window rect (x0,y0,x1,y1) incl. toolbar
VIEW = (WIN[0], WIN[1] + 60)                   # top-left of the 1280x720 viewport

def window_frame(url):
    im = BG.copy(); d = ImageDraw.Draw(im)
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0)); ImageDraw.Draw(sh).rounded_rectangle([WIN[0] + 6, WIN[1] + 18, WIN[2] + 6, WIN[3] + 18], 18, fill=(0, 0, 0, 150))
    im.paste(sh.filter(ImageFilter.GaussianBlur(22)), (0, 0), sh.filter(ImageFilter.GaussianBlur(22)))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle(WIN, 16, fill=(236, 237, 240))
    d.rounded_rectangle([WIN[0], WIN[1], WIN[2], WIN[1] + 60], 16, fill=(222, 224, 229)); d.rectangle([WIN[0], WIN[1] + 40, WIN[2], WIN[1] + 60], fill=(222, 224, 229))
    for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))): d.ellipse([WIN[0] + 20 + 26 * i, WIN[1] + 20, WIN[0] + 36 + 26 * i, WIN[1] + 36], fill=c)
    d.rounded_rectangle([WIN[0] + 130, WIN[1] + 12, WIN[2] - 40, WIN[1] + 48], 18, fill=(250, 250, 252))
    u = urlparse(url or ""); shown = (u.netloc + u.path)[:96] if u.netloc else (url or "")[:96]
    d.text((WIN[0] + 154, WIN[1] + 20), "\U0001F512" if False else "", font=F(18))
    d.text((WIN[0] + 156, WIN[1] + 20), shown, font=F(19), fill=(60, 64, 72))
    return im

def cursor(im, x, y, down=0.0):
    d = ImageDraw.Draw(im, "RGBA"); s = 1.0 - 0.12 * down
    pts = [(0, 0), (0, 26), (7, 20), (12, 31), (17, 29), (12, 18), (21, 18)]
    poly = [(x + px_ * s + 2, y + py_ * s + 3) for px_, py_ in pts]
    d.polygon([(a + 2, b + 3) for a, b in poly], fill=(0, 0, 0, 90))
    d.polygon(poly, fill=(255, 255, 255, 255), outline=(20, 20, 20, 255))

def ripple(im, x, y, t):                       # t in 0..1
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    r = 10 + 46 * t; a = int(220 * (1 - t))
    d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 70, 70, a), width=5); d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=(255, 70, 70, a))
    im.paste(ov, (0, 0), ov)

_M = ImageDraw.Draw(Image.new("RGB", (4, 4)))
def fit(text, size, maxw, bold=False, minsize=15):
    """Largest font <= size where text fits maxw; else truncate with an ellipsis. Returns (text, font)."""
    sz = size
    while sz > minsize and _M.textlength(text, font=F(sz, bold)) > maxw: sz -= 1
    f = F(sz, bold)
    while len(text) > 1 and _M.textlength(text, font=f) > maxw: text = text[:-2].rstrip() + "…"
    return text, f
def wrap_lines(text, width, maxlines):
    ls = textwrap.wrap(text, width)
    if len(ls) > maxlines: ls = ls[:maxlines]; ls[-1] = ls[-1][: max(0, width - 1)].rstrip() + "…"
    return ls

def ease(t): return t * t * (3 - 2 * t)

def panel(im, task, k, n, thought_txt, act_label, answer=None, thought_frac=1.0):
    d = ImageDraw.Draw(im); x0 = 1400
    d.rounded_rectangle([x0, 96, 1860, 96 + 780], 20, fill=(24, 27, 46), outline=(60, 66, 110), width=2)
    d.text((x0 + 28, 118), "Gemma 4 26B-A4B + GRPO LoRA", font=F(24, True), fill=(255, 255, 255))
    d.text((x0 + 28, 154), "screenshots in, one action out · live browser", font=F(18), fill=(150, 156, 190))
    for j, line in enumerate(wrap_lines("Task: " + task, 34, 5)): d.text((x0 + 28, 208 + 28 * j), line, font=F(21), fill=(220, 224, 245))
    bw = (460 - 56) / max(1, n)
    for j in range(n): d.rounded_rectangle([x0 + 28 + j * bw + 1, 372, x0 + 28 + (j + 1) * bw - 2, 380], 3, fill=(90, 200, 250) if j < k + 1 else (50, 55, 90))
    d.text((x0 + 28, 394), f"Step {min(k + 1, n)} of {n}", font=F(19), fill=(150, 156, 190))
    if answer is None:
        d.text((x0 + 28, 440), "THOUGHT", font=F(16, True), fill=(120, 130, 190))
        words = thought_txt.split(); shown = " ".join(words[: int(len(words) * thought_frac + 0.999)])
        for j, line in enumerate(wrap_lines(shown, 34, 7)): d.text((x0 + 28, 466 + 30 * j), line, font=F(22), fill=(255, 255, 255))
        lab, lf = fit("ACTION  " + act_label, 22, 350, True); d.rounded_rectangle([x0 + 28, 736, x0 + 432, 786], 25, fill=(36, 88, 150)); d.text((x0 + 52, 761 - lf.size // 2 - 1), lab, font=lf, fill=(255, 255, 255))
    else:
        d.text((x0 + 28, 440), "FINAL ANSWER", font=F(16, True), fill=(120, 230, 150))
        for j, line in enumerate(wrap_lines(answer, 34, 13)): d.text((x0 + 28, 466 + 30 * j), line, font=F(22), fill=(255, 255, 255))
    return im

def title_card(lines, sub=None):
    im = BG.copy(); d = ImageDraw.Draw(im); y = 400
    for ln, sz, col in lines:
        w = d.textlength(ln, font=F(sz, True)); d.text(((W - w) / 2, y), ln, font=F(sz, True), fill=col); y += int(sz * 1.5)
    if sub:
        w = d.textlength(sub, font=F(26)); d.text(((W - w) / 2, y + 30), sub, font=F(26), fill=(150, 156, 190))
    return im

# ---------- ffmpeg sink ----------
enc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", "-movflags", "+faststart", f"{OUT}/demo2_new.mp4"], stdin=subprocess.PIPE)
nframes = 0
def emit(im, count=1):
    global nframes
    import io
    b = io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=93); data = b.getvalue()
    for _ in range(count): enc.stdin.write(data); nframes += 1
def fade(a, b, frames):
    for i in range(frames): emit(Image.blend(a.convert("RGB"), b.convert("RGB"), ease((i + 1) / frames)))

intro = title_card([("A screenshot-only browser agent", 64, (255, 255, 255)), ("trained with on-policy GRPO in Halo", 40, (120, 200, 255))],
                   "Real runs of the published adapter on live websites · no DOM, no accessibility tree, no scripts")
emit(intro, FPS * 3)

for ep in PICK:
    r = rows[ep]; pt = r["per_turn"]; ths = [thought(t) for t in pt]
    assert r["status"] == "done" and judged.get(ep, []).count(True) == 2 and not any(b in x.lower() for x in ths for b in BAD), f"{ep} not usable"
    n = len(pt); cx, cy = 640, 360; prev = None
    for k, t in enumerate(pt):
        shot = Image.open(f"{R}/out/shots/{r['shots'][k]}").convert("RGB").resize((1280, 720))
        nxt = Image.open(f"{R}/out/shots/{r['shots'][k + 1]}").convert("RGB").resize((1280, 720)) if k + 1 < len(r["shots"]) else None
        act = t.get("action") or {}; name = act.get("name", ""); raw_pt = act.get("point"); pnt = (raw_pt[1] / 1000 * 1280, raw_pt[0] / 1000 * 720) if raw_pt else None; label = name + (f"  “{act.get('text')}”" if name == "keyboard_type" and act.get("text") and len(act["text"]) <= 12 else "") + (f"  {act.get('direction')}" if name == "scroll" else "")
        base = window_frame(t.get("url_before") or "")
        def compose(view, thought_frac, cur, down=0.0, rip=None, typed=None, scroll=None, final=False):
            im = base.copy(); im.paste(view, VIEW)
            if typed and pnt:
                d = ImageDraw.Draw(im); tx, ty = VIEW[0] + pnt[0], VIEW[1] + pnt[1]
                shown_t = typed if len(typed) <= 34 else "…" + typed[-33:]          # keep the newest characters inside the chip
                cw = int(d.textlength(shown_t + "|", font=F(24))) + 28
                tx = max(VIEW[0] + 12, min(tx - 10, VIEW[0] + 1280 - 20 - cw)); ty = min(ty + 22, VIEW[1] + 720 - 60)
                d.rounded_rectangle([tx, ty, tx + cw, ty + 40], 10, fill=(25, 30, 55), outline=(90, 200, 250), width=2); d.text((tx + 14, ty + 6), shown_t + "|", font=F(24), fill=(255, 255, 255))
            if scroll:
                d = ImageDraw.Draw(im, "RGBA"); sx, sy = VIEW[0] + 640, VIEW[1] + 360; dy = 70 if scroll == "down" else -70
                for q in range(3):
                    a = int(200 * (1 - q / 3)); yy = sy + dy * q * 0.8
                    d.polygon([(sx - 40, yy), (sx + 40, yy), (sx, yy + (40 if dy > 0 else -40))], fill=(90, 200, 250, a))
            if rip: ripple(im, VIEW[0] + pnt[0], VIEW[1] + pnt[1], rip)
            if not final: cursor(im, VIEW[0] + cur[0], VIEW[1] + cur[1], down)
            return panel(im, r["task"], k, n, ths[k], label, answer=(r.get("answer") or "").replace("[ANSWER]", "").strip() if final else None, thought_frac=thought_frac)
        if name == "send_msg_to_user":
            for i in range(int(FPS * 0.5)): emit(compose(shot, 1.0, (cx, cy), final=True))
            emit(compose(shot, 1.0, (cx, cy), final=True), FPS * 5); break
        # 1) thought streams while the cursor rests (0.9 s)
        for i in range(int(FPS * 0.9)): emit(compose(shot, (i + 1) / (FPS * 0.9), (cx, cy)))
        # 2) cursor glides to the point (0.7 s) / scroll arrows (0.8 s)
        if pnt:
            for i in range(int(FPS * 0.7)):
                e = ease((i + 1) / (FPS * 0.7)); emit(compose(shot, 1.0, (cx + (pnt[0] - cx) * e, cy + (pnt[1] - cy) * e)))
            cx, cy = pnt
            for i in range(int(FPS * 0.4)): emit(compose(shot, 1.0, (cx, cy), down=1.0 if i < 5 else 0.0, rip=(i + 1) / (FPS * 0.4)))
            if name == "keyboard_type" and act.get("text"):
                txt = act["text"]
                for i in range(int(FPS * 0.9)): emit(compose(shot, 1.0, (cx, cy), typed=txt[: int(len(txt) * (i + 1) / (FPS * 0.9) + 0.999)]))
        elif name == "scroll":
            for i in range(int(FPS * 0.9)): emit(compose(shot, 1.0, (cx, cy), scroll=act.get("direction", "down")))
        else:
            for i in range(int(FPS * 0.5)): emit(compose(shot, 1.0, (cx, cy)))
        # 3) crossfade to the next real screenshot
        if nxt is not None:
            hold = compose(shot, 1.0, (cx, cy), typed=(act.get("text") if name == "keyboard_type" else None))
            base2 = window_frame(t.get("url_after") or t.get("url_before") or ""); im2 = base2.copy(); im2.paste(nxt, VIEW)
            fade(hold, panel(im2, r["task"], min(k + 1, n - 1), n, ths[min(k + 1, n - 1)], "", thought_frac=0.0), int(FPS * 0.35))
    emit(title_card([("Next task", 54, (255, 255, 255))]), FPS * 1)

outro = title_card([("Gemma 4 26B-A4B · GRPO LoRA · Halo", 54, (255, 255, 255)), ("Browser-free screen_step: 0.358 → 0.370 (no significant gain)", 34, (120, 200, 255)),
                    ("Live agent: fewer invalid actions, fewer loops, more finished tasks", 34, (120, 200, 255))], "WhiteCircle Halo post-training competition · track ft-gemma")
emit(outro, FPS * 4)
enc.stdin.close(); enc.wait()
print("frames", nframes, "seconds", round(nframes / FPS, 1), os.path.getsize(f"{OUT}/demo2_new.mp4") / 1e6, "MB")
