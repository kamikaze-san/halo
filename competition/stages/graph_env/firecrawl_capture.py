"""Capture pages into the same page-graph format as capture.py, through Firecrawl (for sites that block a local headless browser).
One request per page: a full-page screenshot plus every clickable element's rectangle in page coordinates (1 credit on our tests); scroll states are cut
locally from the full-page image. Key from ~/.config/firecrawl/key (never printed).
The measuring pass first sets every position:fixed/sticky element to static, so the stored rectangles and the single full-page
screenshot agree (the MDN capture had a sticky column ~110 px off). Same-page fragment links record the target's page y as
box "jump_y" (image px), so env.py can carry the click as a scroll to the slice that shows the target; graphs and raw files
captured with the previous script have no jump_y and behave exactly as before.

  python3 firecrawl_capture.py --start https://www.allrecipes.com/ --out out/allrecipes --max-pages 8 --depth 1 --max-credits 12
Afterwards check and repair the areas: shift_x.py (sideways offset) and, on long pages, realign.py (drift).
"""
from __future__ import annotations
import argparse, hashlib, io, json, os, time, urllib.request, urllib.error
from collections import deque
from urllib.parse import urlparse
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # full-page screenshots of long documents
from capture import norm

JS = """(() => { const out=[];
 for (const el of document.querySelectorAll('*')) { const cs=getComputedStyle(el);
  if (cs.position==='fixed'||cs.position==='sticky') el.style.position='static'; }  // sticky/fixed move with the viewport while a full-page screenshot draws the page once; neutralise so rectangles and image agree
 for (const el of document.querySelectorAll('a[href],button,input,select,textarea,[role=button],[onclick]')) {
  const r=el.getBoundingClientRect(); if (r.width<4||r.height<4) continue; const cs=getComputedStyle(el); if (cs.visibility==='hidden'||cs.display==='none'||+cs.opacity===0) continue; if (el.checkVisibility && !el.checkVisibility({opacityProperty:true,visibilityProperty:true,contentVisibilityAuto:true})) continue;
  let jump=null; const raw=el.getAttribute('href')||''; const frag=el.hash?el.hash.slice(1):(raw.startsWith('#')?raw.slice(1):'');
  if (frag && el.hostname===location.hostname && el.pathname===location.pathname) {  // same-page fragment: record the target's page y so env.py can carry the click as a scroll
    const t=document.getElementById(frag)||document.getElementsByName(frag)[0];
    if (t) { const tr=t.getBoundingClientRect(); jump=Math.round(tr.top+scrollY); } }
  out.push({x:Math.round(r.left+scrollX),y:Math.round(r.top+scrollY),w:Math.round(r.width),h:Math.round(r.height),tag:el.tagName,href:el.href||null,jump,text:(el.innerText||el.value||el.getAttribute('aria-label')||'').trim().slice(0,80)}); }
 return JSON.stringify({title:document.title,width:innerWidth,height:document.documentElement.scrollHeight,els:out}); })()"""


def key():
    k = open(os.path.expanduser("~/.config/firecrawl/key")).read().strip()
    return k.split("=", 1)[1].strip() if k.startswith(("FIRECRAWL_API_KEY=", "API_KEY=")) else k


def api(path, data=None):
    req = urllib.request.Request("https://api.firecrawl.dev" + path, data=json.dumps(data).encode() if data else None, headers={"Authorization": "Bearer " + key(), "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r: return json.load(r)


def credits(): return api("/v2/team/credit-usage")["data"]["remainingCredits"]


def fetch(url, out):
    """(scrape data, measured page, full-page image) of one address; saved under <out>/raw and never paid for twice."""
    tag = hashlib.md5(url.encode()).hexdigest()[:16]; rj = os.path.join(out, "raw", tag + ".json"); rp = os.path.join(out, "raw", tag + "_full.png")
    if os.path.exists(rj) and os.path.exists(rp):
        saved = json.load(open(rj)); return saved["data"], saved["js"], Image.open(rp).convert("RGB")
    r = api("/v2/scrape", dict(url=url, maxAge=0, formats=["markdown"], actions=[{"type": "wait", "milliseconds": 1500}, {"type": "executeJavascript", "script": JS}, {"type": "screenshot", "fullPage": True}]))
    d = r["data"]; v = d["actions"]["javascriptReturns"][0]; v = v["value"] if isinstance(v, dict) and "value" in v else v; j = json.loads(v) if isinstance(v, str) else v
    raw = urllib.request.urlopen(d["actions"]["screenshots"][0], timeout=120).read(); open(rp, "wb").write(raw)
    json.dump(dict(url=url, fetched=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), js=j, data=dict(markdown=d.get("markdown"), metadata=d.get("metadata"))), open(rj, "w"))
    return d, j, Image.open(io.BytesIO(raw)).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True); ap.add_argument("--out", required=True); ap.add_argument("--max-pages", type=int, default=8); ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--max-credits", type=int, default=15); ap.add_argument("--view-h", type=int, default=1080); ap.add_argument("--max-scroll", type=int, default=2); ap.add_argument("--prefix", default=""); ap.add_argument("--delay", type=float, default=1.0)
    a = ap.parse_args(); os.makedirs(os.path.join(a.out, "img"), exist_ok=True); os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    host = urlparse(a.start).netloc; start = norm(a.start); q = deque([(start, 0)]); seen = {start}; states = {}; pages = {}; c0 = credits()
    while q and len(pages) < a.max_pages:
        if c0 - credits() >= a.max_credits: print("credit cap reached"); break
        url, depth = q.popleft()
        try:
            d, j, full = fetch(url, a.out)
        except urllib.error.HTTPError as e: print("skip", url, e.code, e.read().decode()[:200]); continue
        except Exception as e: print("skip", url, type(e).__name__, str(e)[:150]); continue
        pid = len(pages); pages[url] = pid; W, H = full.size; scale = W / j["width"]; VH = a.view_h; step = int(VH * 0.8)
        n_off = min(a.max_scroll, max(0, -(-(H - VH) // step))) if H > VH else 0
        for k in range(n_off + 1):
            top = min(k * step, max(0, H - VH)); tile = full.crop((0, top, W, min(H, top + VH))); img = f"img/p{pid:04d}_s{k}.png"; tile.save(os.path.join(a.out, img)); boxes = []
            for e in j["els"]:
                x, y, w, h = e["x"] * scale, e["y"] * scale - top, e["w"] * scale, e["h"] * scale
                if y + h <= 0 or y >= tile.size[1] or x + w <= 0 or x >= W: continue
                x0, y0 = max(0, x), max(0, y)
                jump = e.get("jump")  # page y of a same-page fragment target (CSS px -> image px); None on old captures
                boxes.append(dict(x=round(x0), y=round(y0), w=round(min(W, x + w) - x0), h=round(min(tile.size[1], y + h) - y0),
                                  tag=e["tag"], text=e["text"], jump_y=round(jump * scale) if jump is not None else None,
                                  href=norm(e["href"]) if (e["href"] or "").startswith("http") else e["href"]))
            states[f"{pid}:{k}"] = dict(page=pid, k=k, url=url, title=j["title"], image=img, scroll_y=top, width=W, height=tile.size[1], boxes=boxes, text=(d.get("markdown") or "")[:4000] if k == 0 else "")
        for e in j["els"]:
            h = e.get("href") or ""
            if h.startswith("http"):
                h = norm(h)
                if urlparse(h).netloc == host and h.startswith(a.prefix) and h not in seen and depth < a.depth: seen.add(h); q.append((h, depth + 1))
        print(f"[{len(pages)}/{a.max_pages}] {url} full {W}x{H} js width {j['width']} elements {len(j['els'])} states {n_off + 1} status {d.get('metadata', {}).get('statusCode')}", flush=True); time.sleep(a.delay)
    json.dump(dict(start=start, host=host, viewport=[1920, a.view_h], pages=pages, states=states), open(os.path.join(a.out, "graph.json"), "w"))
    print("pages", len(pages), "states", len(states), "credits used", c0 - credits())


if __name__ == "__main__":
    main()
