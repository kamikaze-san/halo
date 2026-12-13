"""Buy (Firecrawl scrape, 1 credit each) only the pages on Muse's judged-successful paths. Dry run by default.
python3 buy_paths.py --out DIR --paths path_pages.jsonl --max-credits 130 [--go]"""
import argparse, json, os, re, sys
from urllib.parse import urlsplit, urlunsplit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import molmo2_graph as M
import targeted as T

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--paths", required=True)
ap.add_argument("--max-credits", type=int, required=True); ap.add_argument("--go", action="store_true")
a = ap.parse_args()
have = {M.tnorm(r["url"]) for r in M.load_jsonl(os.path.join(a.out, "captured.jsonl")) if r.get("url")}
def root(h): return ".".join(h.lower().removeprefix("www.").split(".")[-2:])
todo, seen = [], set()
for r in map(json.loads, open(a.paths)):
    start = urlsplit(r["start_url"]).netloc
    for u in r["visited"]:
        p = urlsplit(u)
        if "archive.org" in p.netloc or root(p.netloc) != root(start):
            continue  # archive copies / off-site pages are not the site's own pages
        u = urlunsplit((p.scheme, p.netloc, p.path, p.query, ""))  # fragments are the same page
        if re.search(r"(^|[?&])(s|q|query|search|k|keyword)=|/search|dvm360_sanity", u):
            continue  # typed-search results: reached by typing, not by a clickable link; skipped
        k = M.tnorm(u)
        if k in have or k in seen:
            continue
        seen.add(k); todo.append((r["id"], u))
print(f"{len(todo)} pages to buy (already captured or filtered out: the rest); cap {a.max_credits}")
if not a.go:
    for t, u in todo[:15]: print("  ", t, u[:100])
    sys.exit(0)
b = T.Budget(a.max_credits, True)
n = 0
for t, u in todo:
    if not b.ok(1): print("budget reached"); break
    try:
        ok, boxes, cr = T.fetch_paid(u, a.out, b)
    except Exception as e:
        print("fail", u[:80], type(e).__name__); continue
    b.spent += cr
    if ok: T.append_captured(a.out, u); n += 1
print(f"added {n} pages; spent {b.refresh():.0f}")
