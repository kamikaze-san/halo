"""A local search page for the live browser: a search box and a results page filled by the Tavily search API, so the agent never
loads Google, Bing or DuckDuckGo (they answer a headless browser with a bot check, an error or spam; RESULTS_halo.md §244).
The agent sees an ordinary results page and clicks a result, which opens the real site. Nothing is disguised.
  python3 serp.py [--port 8765] [--stub]        --stub: fixed fake results, no key and no network (tests)
The key is read from ~/.config/tavily/key on every call and never printed. Results are cached on disk by query (the same query
costs nothing twice and a rerun sees the same page); calls are counted and stop at --cap (default 300). The answer field of
the API is NOT used: the agent has to open pages, as on a real search engine."""
import argparse, hashlib, html, json, os, sys, threading, time, urllib.error, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOME = os.path.expanduser("~")
KEY_FILE = f"{HOME}/.config/tavily/key"
CACHE = f"{HOME}/Downloads/halo-data/serp_cache"
ENDPOINT = "https://api.tavily.com/search"
LOCK = threading.Lock()
ARGS = None

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>{title}</title><style>
body{{font-family:Arial,sans-serif;margin:0;color:#202124}} .top{{padding:18px 28px;border-bottom:1px solid #ddd;display:flex;gap:16px;align-items:center}}
.logo{{font-size:26px;color:#4285f4;font-weight:bold}} form{{margin:0;flex:1}}
input[name=q]{{width:560px;max-width:70%;padding:10px 16px;font-size:16px;border:1px solid #ccc;border-radius:24px}}
button{{padding:10px 18px;font-size:15px;border-radius:20px;border:1px solid #ccc;background:#f8f9fa;cursor:pointer}}
.main{{padding:16px 28px 40px 160px;max-width:760px}} .r{{margin:0 0 26px}} .r a.t{{font-size:19px;color:#1a0dab;text-decoration:none}}
.r a.t:hover{{text-decoration:underline}} .u{{color:#006621;font-size:13px;margin:2px 0}} .s{{font-size:14px;color:#4d5156;line-height:1.5}}
.home{{text-align:center;padding-top:190px}} .home .logo{{font-size:60px;margin-bottom:28px}} .note{{color:#70757a;font-size:13px;margin-bottom:18px}}
</style></head><body>{body}</body></html>"""


def box(q=""):
    return (f'<form action="/search" method="get"><input name="q" value="{html.escape(q)}" autofocus autocomplete="off"> '
            f'<button type="submit">Search</button></form>')


def home():
    return PAGE.format(title="Search", body=f'<div class="home"><div class="logo">Search</div>{box()}</div>')


def results_page(q, results, note=""):
    items = "".join(
        f'<div class="r"><div class="u">{html.escape(r["url"][:90])}</div><a class="t" href="{html.escape(r["url"])}">{html.escape(r["title"][:110])}</a>'
        f'<div class="s">{html.escape(r["snippet"][:300])}</div></div>' for r in results)
    if not items:
        items = '<div class="s">No results found.</div>'
    top = f'<div class="top"><div class="logo">Search</div>{box(q)}</div>'
    return PAGE.format(title=f"{q} - Search", body=f'{top}<div class="main">{f"<div class=note>{html.escape(note)}</div>" if note else ""}{items}</div>')


def calls_made():
    path = f"{CACHE}/calls.count"
    return int(open(path).read() or 0) if os.path.exists(path) else 0


def search(q):
    """[{title, url, snippet}] and a note. Cached by query."""
    if ARGS.stub:
        return [dict(title=f"{q} - result {i}", url=f"https://example.org/{i}?q={urllib.parse.quote(q)}", snippet=f"Stub snippet {i} for {q}.") for i in range(1, 6)], ""
    os.makedirs(CACHE, exist_ok=True)
    cached = f"{CACHE}/{hashlib.sha256(q.strip().lower().encode()).hexdigest()[:24]}.json"
    with LOCK:
        if os.path.exists(cached):
            return json.load(open(cached)), ""
        if calls_made() >= ARGS.cap:
            return [], f"Search limit reached ({ARGS.cap} calls)."
        if not os.path.exists(KEY_FILE):
            return [], "Search is not set up."
        key = open(KEY_FILE).read().strip()
        body = json.dumps(dict(query=q, max_results=8, search_depth="basic", include_answer=False)).encode()
        request = urllib.request.Request(ENDPOINT, data=body, headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "eval-client/1.0"})
        try:
            reply = json.loads(urllib.request.urlopen(request, timeout=30).read())
        except urllib.error.HTTPError as e:
            print(f"serp: http {e.code}", file=sys.stderr, flush=True)
            return [], f"Search failed (http {e.code})."
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            print(f"serp: {type(e).__name__}", file=sys.stderr, flush=True)
            return [], "Search failed."
        n = calls_made() + 1   # read BEFORE opening for write: open(...,"w") truncates the file (the old one-liner always wrote 1)
        with open(f"{CACHE}/calls.count", "w") as f:
            f.write(str(n))
        results = [dict(title=r.get("title") or r.get("url", ""), url=r.get("url", ""), snippet=r.get("content") or "") for r in reply.get("results", []) if r.get("url")]
        json.dump(results, open(cached, "w"))
        return results, ""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parts = urllib.parse.urlsplit(self.path)
        q = (urllib.parse.parse_qs(parts.query).get("q") or [""])[0].strip()
        if parts.path == "/search" and q:
            results, note = search(q)
            page = results_page(q, results, note)
        elif parts.path in ("/", "/search"):
            page = home()
        else:
            self.send_error(404)
            return
        data = page.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--stub", action="store_true")
    p.add_argument("--cap", type=int, default=300)
    ARGS = p.parse_args()
    print(f"serp on http://localhost:{ARGS.port} ({'stub' if ARGS.stub else 'tavily, cache ' + CACHE})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
