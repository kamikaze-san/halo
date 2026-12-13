"""Capture a website into a browserless page-graph environment (build time only; needs playwright + chromium).

BFS-crawl same-host pages with a real browser. For every page and scroll offset ("state") save the viewport screenshot and the
rectangle (viewport pixels), destination and text of every visible link/button, plus the page text. The saved graph.json + PNGs are
all an environment needs at run time: a click inside a stored rectangle goes to that link's state, no browser involved.

  python3 capture.py --start https://books.toscrape.com/ --out out/books --max-pages 60 --depth 2
"""
from __future__ import annotations
import argparse, json, os, re, time
from collections import deque
from urllib.parse import urljoin, urldefrag, urlparse

BOXES_JS = """() => { const out=[]; const vw=innerWidth, vh=innerHeight;
 for (const el of document.querySelectorAll('a[href],button,input,select,textarea,[role=button],[onclick]')) {
  const r=el.getBoundingClientRect(); if (r.width<4||r.height<4||r.bottom<=0||r.right<=0||r.top>=vh||r.left>=vw) continue;
  const cs=getComputedStyle(el); if (cs.visibility==='hidden'||cs.display==='none'||+cs.opacity===0) continue; if (el.checkVisibility && !el.checkVisibility({opacityProperty:true,visibilityProperty:true,contentVisibilityAuto:true})) continue;
  const x=Math.max(0,r.left), y=Math.max(0,r.top), x2=Math.min(vw,r.right), y2=Math.min(vh,r.bottom);
  out.push({x:Math.round(x),y:Math.round(y),w:Math.round(x2-x),h:Math.round(y2-y),tag:el.tagName,href:el.href||null,text:(el.innerText||el.value||el.getAttribute('aria-label')||'').trim().slice(0,80)}); }
 return out; }"""


def norm(url: str) -> str:
    u, _ = urldefrag(url)
    return u.rstrip("/") if urlparse(u).path not in ("", "/") else u.rstrip("/") + "/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True); ap.add_argument("--out", required=True); ap.add_argument("--max-pages", type=int, default=60)
    ap.add_argument("--depth", type=int, default=2); ap.add_argument("--viewport", default="1024x720"); ap.add_argument("--max-scroll", type=int, default=2, help="extra scroll offsets per page")
    ap.add_argument("--delay", type=float, default=0.3); ap.add_argument("--prefix", default="", help="only follow links whose URL starts with this (keeps the crawl inside one section)"); ap.add_argument("--har", action="store_true", help="also record a HAR (large; not for publishing)")
    a = ap.parse_args()
    VW, VH = map(int, a.viewport.split("x")); os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    from playwright.sync_api import sync_playwright
    host = urlparse(a.start).netloc
    start = norm(a.start); queue = deque([(start, 0)]); seen = {start}; states = {}; page_ids = {}
    with sync_playwright() as pw:
        br = pw.chromium.launch(); ctx = br.new_context(viewport=dict(width=VW, height=VH), record_har_path=os.path.join(a.out, "site.har") if a.har else None)
        page = ctx.new_page()
        while queue and len(page_ids) < a.max_pages:
            url, depth = queue.popleft()
            try:
                page.goto(url, wait_until="load", timeout=25000); page.wait_for_timeout(300)
            except Exception as e:
                print("skip", url, str(e)[:80]); continue
            pid = len(page_ids); page_ids[url] = pid
            title = page.title(); text = page.evaluate("() => document.body.innerText")[:4000]
            height = page.evaluate("() => document.documentElement.scrollHeight"); n_off = min(a.max_scroll, max(0, -(-(height - VH) // int(VH * 0.8)))) if height > VH else 0
            for k in range(n_off + 1):
                page.evaluate(f"window.scrollTo(0,{int(k * VH * 0.8)})"); page.wait_for_timeout(120)
                img = f"img/p{pid:04d}_s{k}.png"; page.screenshot(path=os.path.join(a.out, img))
                sy = page.evaluate("() => Math.round(scrollY)"); boxes = page.evaluate(BOXES_JS)
                for b in boxes:
                    if b["href"] and b["href"].startswith("http"):
                        b["href"] = norm(b["href"])
                states[f"{pid}:{k}"] = dict(page=pid, k=k, url=url, title=title, image=img, scroll_y=sy, width=VW, height=VH, boxes=boxes, text=text if k == 0 else "")
                for b in boxes:
                    h = b.get("href")
                    if h and urlparse(h).netloc == host and h.startswith(a.prefix or a.start.rstrip('/')[:0]) and h not in seen and depth < a.depth: seen.add(h); queue.append((h, depth + 1))
            print(f"[{len(page_ids)}/{a.max_pages}] depth {depth} {url} ({n_off + 1} states)", flush=True); time.sleep(a.delay)
        br.close() if not a.har else (ctx.close(), br.close())
    json.dump(dict(start=start, host=host, viewport=[VW, VH], pages=page_ids, states=states), open(os.path.join(a.out, "graph.json"), "w"))
    print("pages", len(page_ids), "states", len(states))


if __name__ == "__main__":
    main()
