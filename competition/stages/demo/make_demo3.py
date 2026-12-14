"""Demo video v3 (neon Tokyo style, browsing only: no intro card, no stats text) built from REAL live-eval episodes of the published adapter (w7_50, headed Chrome on Modal, Tavily search page).
Per step: the screenshot the model saw inside a browser mockup (real URL from the run log), an animated cursor that glides to the model's click point,
click ripple, typed text appearing character by character, scroll arrows, and a side panel with the model's one-line thought streamed word by word.
Episodes must be 'done', judged successful by BOTH judges for w7_50, with no CAPTCHA wording in any thought (selection rule of the writeup).
(Click points are [y, x] on the model 0-1000 grid and are mapped to the 1280x720 viewport.) Usage: python3 make_demo2.py [episode ids ...]  -> demo3.mp4 (1920x1080, 30 fps) ; frames are streamed to ffmpeg, nothing large is kept."""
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
F = lambda n, bold=False: ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", n, index=1 if bold else 0)
INK=(10,6,18); CARD=(21,13,43); PINK=(255,46,136); CYAN=(34,232,255); ACID=(245,247,73); VIO=(139,92,246); TXT=(241,238,255); MUT=(185,176,221); LINE=(58,42,107)
def spaced(d, xy, text, font, fill, sp=2):
    x, y = xy
    for ch in text: d.text((x, y), ch, font=font, fill=fill); x += d.textlength(ch, font=font) + sp
    return x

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
import numpy as np
def background():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); t = yy / H
    img = np.zeros((H, W, 3), np.float32)
    img[..., 0] = 10 + 10 * t; img[..., 1] = 6 + 4 * t; img[..., 2] = 18 + 30 * t
    for cx, cy, rx, ry, col, k in ((W * .5, H * 1.02, W * .6, H * .55, (255, 46, 136), .42), (W * .78, H * 1.02, W * .4, H * .42, (34, 232, 255), .30)):
        g = np.clip(1 - np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2), 0, 1) ** 1.6 * k
        for c in range(3): img[..., c] += g * col[c]
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im, "RGBA")
    for x in range(0, W, 40): d.line([(x, 0), (x, H)], fill=(139, 92, 246, 16))
    for y in range(0, H, 40): d.line([(0, y), (W, y)], fill=(139, 92, 246, 16))
    sky = Image.new("RGBA", (W, H), (0, 0, 0, 0)); sd = ImageDraw.Draw(sky); x = -10; i = 0; base = H
    while x < W:
        w = 44 + ((i * 37) % 60); h = 70 + ((i * 53) % 230) + (i % 7 == 3) * 110; c = (255, 46, 136) if i % 3 == 0 else (34, 232, 255)
        sd.rectangle([x, base - h, x + w, base], fill=(10, 6, 18, 255), outline=c + (140,))
        for r in range(h // 38):
            for k in range(w // 20):
                if (i * 7 + r * 3 + k * 5) % 4 == 0: sd.rectangle([x + 8 + k * 20, base - h + 18 + r * 38, x + 14 + k * 20, base - h + 28 + r * 38], fill=c + (200,))
        x += w + 6; i += 1
    glow = sky.filter(ImageFilter.GaussianBlur(7)); im = Image.alpha_composite(im.convert("RGBA"), glow); im = Image.alpha_composite(im, sky)
    return im.convert("RGB")
BG = background()
WIN = (60, 96, 1340, 96 + 720 + 60)           # browser window rect (x0,y0,x1,y1) incl. toolbar
VIEW = (WIN[0], WIN[1] + 60)                   # top-left of the 1280x720 viewport

def window_frame(url):
    im = BG.copy()
    gl = Image.new("RGBA", (W, H), (0, 0, 0, 0)); ImageDraw.Draw(gl).rectangle([WIN[0] - 3, WIN[1] - 3, WIN[2] + 3, WIN[3] + 3], outline=PINK + (255,), width=6)
    gl = gl.filter(ImageFilter.GaussianBlur(14)); im.paste(gl, (0, 0), gl)
    d = ImageDraw.Draw(im)
    d.rectangle([WIN[0] - 3, WIN[1] - 3, WIN[2] + 3, WIN[3] + 3], fill=PINK); d.rectangle(WIN, fill=CARD)
    d.rectangle([WIN[0], WIN[1], WIN[2], WIN[1] + 60], fill=(26, 16, 52))
    for i, c in enumerate((PINK, ACID, CYAN)): d.rectangle([WIN[0] + 20 + 26 * i, WIN[1] + 22, WIN[0] + 34 + 26 * i, WIN[1] + 36], fill=c)
    d.rectangle([WIN[0] + 130, WIN[1] + 12, WIN[2] - 40, WIN[1] + 48], fill=INK, outline=LINE, width=2)
    u = urlparse(url or ""); shown = (u.netloc + u.path)[:80] if u.netloc else (url or "")[:80]
    d.text((WIN[0] + 150, WIN[1] + 20), shown, font=F(19), fill=CYAN)
    return im

def cursor(im, x, y, down=0.0):
    d = ImageDraw.Draw(im, "RGBA"); s = 1.0 - 0.12 * down
    pts = [(0, 0), (0, 26), (7, 20), (12, 31), (17, 29), (12, 18), (21, 18)]
    poly = [(x + px_ * s + 2, y + py_ * s + 3) for px_, py_ in pts]
    d.polygon([(a + 2, b + 3) for a, b in poly], fill=(0, 0, 0, 90))
    d.polygon(poly, fill=(255, 255, 255, 255), outline=(34, 232, 255, 255))

def ripple(im, x, y, t):                       # t in 0..1
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    r = 10 + 46 * t; a = int(220 * (1 - t))
    d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 46, 136, a), width=5); d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=(34, 232, 255, a))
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
    d = ImageDraw.Draw(im); x0, y0, x1, y1 = 1400, 96, 1860, 876; nt = 18
    d.polygon([(x0, y0), (x1 - nt, y0), (x1, y0 + nt), (x1, y1), (x0 + nt, y1), (x0, y1 - nt)], fill=CYAN)
    d.polygon([(x0 + 3, y0 + 3), (x1 - nt - 1, y0 + 3), (x1 - 3, y0 + nt + 1), (x1 - 3, y1 - 3), (x0 + nt + 1, y1 - 3), (x0 + 3, y1 - nt - 1)], fill=CARD)
    spaced(d, (x0 + 28, 120), "GEMMA 4 26B-A4B", F(21, True), PINK); spaced(d, (x0 + 28, 150), "+ GRPO LORA", F(18, True), MUT)
    d.text((x0 + 28, 182), "screenshots in, one action out", font=F(16), fill=MUT)
    spaced(d, (x0 + 28, 226), "TASK", F(14, True), CYAN)
    for j, line in enumerate(wrap_lines(task, 33, 5)): d.text((x0 + 28, 250 + 26 * j), line, font=F(19), fill=TXT)
    bw = (460 - 56) / max(1, n)
    for j in range(n): d.rectangle([x0 + 28 + j * bw + 1, 396, x0 + 28 + (j + 1) * bw - 3, 410], fill=CYAN if j < k + 1 else (40, 28, 78))
    spaced(d, (x0 + 28, 420), f"STEP {min(k + 1, n)}/{n}", F(15, True), MUT)
    if answer is None:
        spaced(d, (x0 + 28, 462), "THOUGHT", F(14, True), CYAN)
        words = thought_txt.split(); shown = " ".join(words[: int(len(words) * thought_frac + 0.999)])
        for j, line in enumerate(wrap_lines(shown, 32, 8)): d.text((x0 + 28, 488 + 28 * j), line, font=F(20), fill=TXT)
        lab, lf = fit(act_label, 20, 330, True)
        d.polygon([(x0 + 28, 780), (x0 + 424, 780), (x0 + 432, 788), (x0 + 432, 836), (x0 + 36, 836), (x0 + 28, 828)], outline=ACID, fill=(34, 28, 6), width=2)
        spaced(d, (x0 + 46, 790), "ACTION", F(12, True), ACID); d.text((x0 + 46, 806), lab, font=lf, fill=TXT)
    else:
        spaced(d, (x0 + 28, 462), "FINAL ANSWER", F(14, True), (74, 222, 128))
        for j, line in enumerate(wrap_lines(answer, 32, 13)): d.text((x0 + 28, 488 + 28 * j), line, font=F(20), fill=TXT)
    return im

# ---------- ffmpeg sink ----------
enc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", "-movflags", "+faststart", f"{OUT}/demo3_new.mp4"], stdin=subprocess.PIPE)
nframes = 0
import io
def _overlay():
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    for y in range(0, H, 3): d.line([(0, y), (W, y)], fill=(0, 0, 0, 46))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); r = np.sqrt(((xx - W / 2) / (W * .75)) ** 2 + ((yy - H / 2) / (H * .75)) ** 2)
    a = (np.clip((r - .55) / .6, 0, 1) * 150).astype(np.uint8)
    vg = Image.fromarray(np.stack([np.zeros_like(a)] * 3 + [a], -1), "RGBA")
    return Image.alpha_composite(vg, ov)
OVERLAY = _overlay()
CH = ["CH 01"]
def hud(im):
    d = ImageDraw.Draw(im); t = nframes; p = lambda n: f"{n:02d}"
    tc = f"{p(t // 108000)}:{p(t // 1800 % 60)}:{p(t // 30 % 60)}:{p(t % 30)}"
    if (t // 15) % 2 == 0: d.ellipse([62, 40, 78, 56], fill=PINK)
    spaced(d, (88, 36), "REC", F(22, True), PINK); spaced(d, (150, 36), "PLAY \u25b6", F(22, True), CYAN); spaced(d, (270, 36), tc, F(22, True), TXT)
    r = "PLAYBACK: REAL RUN   " + CH[0] + " \u00b7 VHS SP"; w = sum(d.textlength(c, font=F(18, True)) + 2 for c in r); spaced(d, (1860 - w, 40), r, F(18, True), MUT)
def emit(im, count=1):
    global nframes
    for _ in range(count):
        f = im.convert("RGBA").copy(); hud(f); f = Image.alpha_composite(f, OVERLAY)
        b = io.BytesIO(); f.convert("RGB").save(b, "JPEG", quality=93); enc.stdin.write(b.getvalue()); nframes += 1
def slash(a, b, frames):
    """Katana slash transition: a bright diagonal line sweeps left to right; the old frame is dimmed behind it, the new one revealed ahead."""
    a = a.convert("RGB"); b = b.convert("RGB")
    for i in range(frames):
        p = ease((i + 1) / frames); cut = int(-300 + (W + 600) * p); sk = 260
        m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).polygon([(0, 0), (cut + sk, 0), (cut - sk, H), (0, H)], fill=255)
        im = Image.composite(Image.blend(a, Image.new("RGB", (W, H), (0, 0, 0)), .5), b, m); d = ImageDraw.Draw(im)
        d.line([(cut + sk, 0), (cut - sk, H)], fill=(255, 255, 255), width=5); d.line([(cut + sk + 7, 0), (cut - sk + 7, H)], fill=CYAN, width=3)
        emit(im)
def fade(a, b, frames):
    for i in range(frames): emit(Image.blend(a.convert("RGB"), b.convert("RGB"), ease((i + 1) / frames)))

prev_end = None
for ep in PICK:
    r = rows[ep]; pt = r["per_turn"]; ths = [thought(t) for t in pt]
    assert r["status"] == "done" and judged.get(ep, []).count(True) == 2 and not any(b in x.lower() for x in ths for b in BAD), f"{ep} not usable"
    n = len(pt); cx, cy = 640, 360; prev = None; CH[0] = f"CH {PICK.index(ep) + 1:02d}"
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
                cw = int(d.textlength(shown_t + "|", font=F(22))) + 28
                tx = max(VIEW[0] + 12, min(tx - 10, VIEW[0] + 1280 - 20 - cw)); ty = min(ty + 22, VIEW[1] + 720 - 60)
                d.rectangle([tx, ty, tx + cw, ty + 40], fill=INK, outline=CYAN, width=2); d.text((tx + 14, ty + 6), shown_t + "|", font=F(22), fill=TXT)
            if scroll:
                d = ImageDraw.Draw(im, "RGBA"); sx, sy = VIEW[0] + 640, VIEW[1] + 360; dy = 70 if scroll == "down" else -70
                for q in range(3):
                    a = int(200 * (1 - q / 3)); yy = sy + dy * q * 0.8
                    d.polygon([(sx - 40, yy), (sx + 40, yy), (sx, yy + (40 if dy > 0 else -40))], fill=(34, 232, 255, a))
            if rip: ripple(im, VIEW[0] + pnt[0], VIEW[1] + pnt[1], rip)
            if not final: cursor(im, VIEW[0] + cur[0], VIEW[1] + cur[1], down)
            return panel(im, r["task"], k, n, ths[k], label, answer=(r.get("answer") or "").replace("[ANSWER]", "").strip() if final else None, thought_frac=thought_frac)
        if k == 0:                                 # entry: fade in from black (first run) or katana slash from the previous run
            f0 = compose(shot, 0.0, (cx, cy))
            if prev_end is None: fade(Image.new("RGB", (W, H), (0, 0, 0)), f0, int(FPS * 0.4))
            else: slash(prev_end, f0, int(FPS * 0.4))
        if name == "send_msg_to_user":
            for i in range(int(FPS * 0.5)): emit(compose(shot, 1.0, (cx, cy), final=True))
            prev_end = compose(shot, 1.0, (cx, cy), final=True)
            emit(prev_end, FPS * 5); break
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

enc.stdin.close(); enc.wait()
print("frames", nframes, "seconds", round(nframes / FPS, 1), os.path.getsize(f"{OUT}/demo3_new.mp4") / 1e6, "MB")
