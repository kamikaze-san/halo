#!/usr/bin/env python3
"""Graph-only whole-task episodes from Molmo 2 RL tasks (task text + start URL; no recordings).

Molmo 2 RL tasks (ref/molmo2_schema.txt) have no human recording, so only the graph-only family of
ref/whole_scale.py applies: start on the task's start page and reach a goal page that Muse Ember
confirmed for the task, moving only along captured page-graph edges. Everything the old pipeline
got from the recording (path addresses, side pages, judge prompts, oracle paths) is derived here
from the task text and the captured site instead. One self-contained file; code is copied from ref/
(firecrawl_capture.py, whole_scale.py, goal_judge.py, expand_capture.py, whole_run.py, pool.py,
traj_feasibility.py, screen_replay.py) rather than imported, so no PYTHONPATH is needed. Keys are
read in-process from ~/.config/firecrawl/key and ~/.config/meta/key and never printed.

Stages (halo venv python; PIL + pyarrow needed; every stage dry-run by default, --go to act,
resume-safe, --out folder separate from ~/Downloads/halo-data/whole_scale):

  pick     N tasks (default 200) from the rl_tasks parquet with pool.py's exclusions (graded/dev
           sites, github/amazon/arxiv in the task, search engines), at most 2 per site, and also
           excluding: hosts of the export_x held-out episodes, task ids/hosts of the live held-out
           and gate TSVs, and near-duplicates of the export_x train tasks (content-word Jaccard
           >= 0.6, or same host and >= 0.4). Tasks whose finish looks like a page state
           (find/navigate/filter/list) are preferred; information tasks are kept (kind=info) up to
           --info-frac of the draw. Writes picked.jsonl.
  capture  Firecrawl page graph of every task's start page, then same-site side pages by
           whole_scale's ranking (task-word overlap, then bigger area) for one wave, then
           expand_capture's rule (nav first, then other slices; skip/asset/adult/tracking filters)
           for the deeper waves (--depth 2 default) so start-page boxes lead somewhere. Hard
           --max-credits cap (default 2500, ~1 credit per page): checked before each batch with
           the batch's projected cost counted (per-request credits read from the scrape response,
           because the team credit-usage endpoint lags actual spend); at the cap no new page is
           paid for, but every page already under raw/ is still loaded and kept. Refused (403) and
           script-built (0 boxes) hosts are skipped for the rest of the run. Writes graph.json +
           pages_meta.json (+ captured.jsonl, skipped.jsonl, img/ slices) in whole_scale's format.
  judge    goal_judge.py's tolerant wording (the ASK prompt of the current data, not --strict) on
           every captured page of each task's site, resume-safe per (task, page). For kind=info
           tasks, every page the first pass calls complete gets a second call asking Ember for an
           answer_rule: the short facts a correct final answer must contain, read off that page
           (e.g. {"must_mention": ["$129"], "any_of": [...]}), or null if the page shows no
           checkable answer. Writes goal_judge.jsonl rows {sample_id, page, complete, why,
           [answer_rule]}; the reward does not use answer_rule yet.
  build    Graph-only episodes (whole_run.py's id convention: main ...g, midway ...gm2/...gm3):
           per task, the states are the captured pages of the task's site, edges are the captured
           hrefs (plus same-page fragment jumps as scrolls), goals are the Ember-confirmed pages,
           distances are BFS from the goals. Drops tasks with no confirmed goal (the build refuses
           to run without goal_judge.jsonl), keeps start_distance <= --max-start-distance (default
           4), adds 2-3-step midway starts (history = the oracle's own first moves), sets
           max_turns = start_distance, partial_credit 0.5, allow_go_back true, and for info tasks
           an answer_rule key (per confirmed goal page). The oracle (whole_run.py's rule) must
           reach a goal within max_turns on every episode or the task is dropped. Writes
           episodes.jsonl, export/train.parquet (columns id, prompt, answer = episode JSON) and
           export/replay_images.tar (entries are the episode-relative image paths).
  oracle   Re-run the oracle gate over episodes.jsonl (model-free); nonzero exit if any episode
           fails.
  diagnose Read-only post-mortem of build's drops (no --go, no network): the same cascade as
           build, printing per reason the count and --examples examples (task id, task text,
           start url, confirmed goal address), and for unreachable goals a class + the nearest
           captured ancestor (pages_meta src + the raw element list of that page): inbound link
           below the captured slices, filtered element, JS navigation, or no recorded link.

  python3 molmo2_graph.py pick|capture|judge|build|oracle|diagnose [--go] [--out DIR] [stage flags]
"""
import argparse, ast, base64, collections, hashlib, io, json, os, random, re, sys, threading, time
import urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

try:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None  # full-page screenshots of long documents
except ImportError:
    sys.exit("molmo2_graph.py needs PIL (page screenshots); run it with the halo venv python")

DEFAULT_OUT = os.path.expanduser("~/Downloads/halo-data/molmo2_graph")
SOURCE = os.path.expanduser("~/Downloads/halo-data/third_party/molmoweb/rl_tasks/train.parquet")
EXPORT_X = os.path.expanduser("~/Downloads/halo-data/whole_scale/whole_task/export_x")
LIVE = os.path.expanduser("~/Downloads/MARCH-Orz/halo_competition/live_env")
LIVE_TSVS = ("heldout40.tsv", "heldout_rest.tsv", "heldout_moving15.tsv",
             "gate_tasks_v1.tsv", "gate_run_v1.tsv")

# traj_feasibility.py: graded and development sites
EVAL = {"github.com", "amazon.com", "arxiv.org"}
DEV = {"huggingface.co", "allrecipes.com", "coursera.org", "popularmechanics.com"}
# pool.py: search-engine starts
SEARCH = re.compile(r"(^|\.)(google\.[a-z.]+|bing\.com|duckduckgo\.com|search\.yahoo\.com|"
                    r"yandex\.[a-z]+|baidu\.com)$")
BRAND = re.compile(r"\b(github|amazon|arxiv)\b", re.I)
# info task: asks to report a fact/summary/answer rather than end on a page state
INFO_RE = re.compile(r"\b(report|tell me|what is|what's|what was|what are|who is|who was|who won|"
                     r"how many|how much|how old|how tall|how long|when (did|is|was|will)|"
                     r"where (is|was|does|can)|which year|find out|look ?up|summar\w*|"
                     r"the (answer|total|sum|average|population|price|salary|release date)|"
                     r"price of|cost of|contact (info|information|details)|email address|"
                     r"phone number)\b", re.I)
# screen_replay.py's stopword list: the content words of the near-duplicate check
STOPWORDS = frozenset("""a about an and are as at be by for from has have how in into is it its of on or
that the this to was were what when where which who why will with""".split())
# expand_capture.py's side-link filters (BANNED_SIDE of whole_task.py is not in ref/; this is the
# same idea from the file that is in ref/)
SKIP = re.compile(r"(log-?in|sign-?in|sign-?up|register|password|account|cart|basket|checkout|wishlist|"
                  r"orders?|privacy|terms|conditions|cookie|consent|newsletter|subscribe|unsubscribe|"
                  r"contact|sitemap|accessibility|advertise|careers?|jobs|gift-?card|store-?locator|"
                  r"help|support|faq|feedback|mailto:|tel:|javascript:|do ?not ?sell)", re.I)
ADULT = re.compile(r"(porn|xxx|nsfw|escort|viagra|cialis|onlyfans|webcam|torrent|1337x|"
                   r"thepiratebay|putlocker|soap2day|fmovies)", re.I)
ASSET = re.compile(r"\.(pdf|zip|rar|7z|dmg|exe|msi|apk|docx?|xlsx?|pptx?|csv|iso|mp3|mp4|m4a|avi|mkv|"
                   r"mov|wav|jpe?g|png|gif|svg|webp|ico)($|[?#])", re.I)
TRACK = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid",
         "yclid", "msclkid", "igshid", "mc_cid", "mc_eid", "ref", "ref_src", "source"}

VIEW_H, MAX_SCROLL = 1080, 5   # firecrawl_capture.py's slice geometry (goal_judge sees 3 slices)
NAV_PX = 216                    # expand_capture.py's nav band: max(160, 20% of a 1080 slice)

META_URL = "https://api.meta.ai/v1/chat/completions"
META_MODEL = "muse-ember-1.1"
ASK = """A person was given this web task:

{task}

Below are screenshots (top to bottom) of ONE web page, address: {url}
The person ended up on this page. Did they finish the task? Answer yes if this page shows what the task asks for
(the page, item, result list or content requested, with the requested filters or search applied where the task
needs them). Scrolling within this page to read more is fine. Dates and time words in the task ("recent", "this
week") cannot be checked and are ignored. Answer no for a different item, a general listing or home page, a search
box without the requested results, a sign-in or consent wall, an error page, or a page that only leads toward the
answer. If the screenshots are unreadable, answer null.

Answer with ONLY this JSON object: {{"complete": true|false|null, "why": "<at most 15 words>"}}"""
ASK_RULE = """A person was given this web task:

{task}

The page below (address: {url}) was judged to COMPLETE it. Read the page and write the short facts a
correct final answer to the task must contain, read off this page: the specific names, numbers, dates,
amounts or titles the task asks for. must_mention: strings every correct answer must contain (numbers
exact, e.g. "$129"); any_of: alternative strings of which any one is enough; empty lists when not
applicable. If the page does not show a checkable answer, write null.

Answer with ONLY this JSON object: {{"answer_rule": {{"must_mention": ["..."], "any_of": ["..."]}} | null}}"""

# firecrawl_capture.py's measuring pass: sticky/fixed elements are neutralised so the rectangles
# and the single full-page screenshot agree; same-page fragment links record the target's page y
JS = """(() => { const out=[];
 for (const el of document.querySelectorAll('*')) { const cs=getComputedStyle(el);
  if (cs.position==='fixed'||cs.position==='sticky') el.style.position='static'; }
 for (const el of document.querySelectorAll('a[href],button,input,select,textarea,[role=button],[onclick]')) {
  const r=el.getBoundingClientRect(); if (r.width<4||r.height<4) continue; const cs=getComputedStyle(el); if (cs.visibility==='hidden'||cs.display==='none'||+cs.opacity===0) continue; if (el.checkVisibility && !el.checkVisibility({opacityProperty:true,visibilityProperty:true,contentVisibilityAuto:true})) continue;
  let jump=null; const raw=el.getAttribute('href')||''; const frag=el.hash?el.hash.slice(1):(raw.startsWith('#')?raw.slice(1):'');
  if (frag && el.hostname===location.hostname && el.pathname===location.pathname) {
    const t=document.getElementById(frag)||document.getElementsByName(frag)[0];
    if (t) { const tr=t.getBoundingClientRect(); jump=Math.round(tr.top+scrollY); } }
  out.push({x:Math.round(r.left+scrollX),y:Math.round(r.top+scrollY),w:Math.round(r.width),h:Math.round(r.height),tag:el.tagName,href:el.href||null,jump,text:(el.innerText||el.value||el.getAttribute('aria-label')||'').trim().slice(0,80)}); }
 return JSON.stringify({title:document.title,width:innerWidth,height:document.documentElement.scrollHeight,els:out}); })()"""


# ---------------------------------------------------------------- shared helpers
def norm_key(key):
    """Canonical address key of any stored form: the '#fragment' and an empty query's trailing
    '?' stripped, so 'labnews.co.uk?' and 'labnews.co.uk' are one key whatever wrote the row."""
    head = (key or "").split("#", 1)[0]
    head, _, query = head.partition("?")
    return head + ("?" + query if query else "")


def tnorm(url):
    """Address key: traj_feasibility.norm (whole_trial's tnorm, the key the capture and build
    use), canonicalised by norm_key so an empty query leaves no trailing '?'."""
    p = urlsplit(url or "")
    return norm_key(f"{p.netloc.lower().removeprefix('www.')}{p.path.rstrip('/')}?{p.query}")


def host_of(url):
    """pool.py's host."""
    return urlsplit(url or "").netloc.lower().split(":")[0].removeprefix("www.")


def host_of_key(key):
    """goal_judge.py's host of an address key."""
    return key.split("/")[0].split("?")[0].lower()


def same_site_key(key, site):
    h = host_of_key(key)
    return bool(site) and (h == site or h.endswith("." + site))


def dedupe_key(key):
    """expand_capture.py: the address key without tracking parameters."""
    head, _, rest = key.partition("?")
    keep = [p for p in rest.split("&") if p and p.split("=", 1)[0].lower() not in TRACK]
    return head + ("?" + "&".join(sorted(keep)) if keep else "")


def load_pages(graph):
    """graph.json's {address key: pid} map with canonical keys: earlier runs may store either
    key form, so every lookup goes through norm_key (first pid wins on a collision)."""
    pages = {}
    for k, pid in graph["pages"].items():
        pages.setdefault(norm_key(k), pid)
    return pages


def raw_words(text):
    return set(re.sub(r"\W+", " ", str(text or "").lower()).strip().split())


def content_words(text):
    """screen_replay.py's content words: raw words minus its stopword list."""
    w = raw_words(text)
    f = w - STOPWORDS
    return f if f else w


def under(h, sites):
    return any(h == s or h.endswith("." + s) for s in sites)


def picked_path(out):
    return os.path.join(out, "picked.jsonl")


def load_picked(out):
    p = picked_path(out)
    if not os.path.exists(p):
        sys.exit(f"no {p}; run `pick --go` first")
    return [json.loads(x) for x in open(p) if x.strip()]


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    for x in open(path):
        if x.strip():
            try:
                rows.append(json.loads(x))
            except json.JSONDecodeError:
                pass  # a torn line after a crash; the summary counts it
    return rows


# ---------------------------------------------------------------- firecrawl (copied)
def fc_key():
    k = open(os.path.expanduser("~/.config/firecrawl/key")).read().strip()
    return k.split("=", 1)[1].strip() if k.startswith(("FIRECRAWL_API_KEY=", "API_KEY=")) else k


def fc_api(path, data=None):
    req = urllib.request.Request("https://api.firecrawl.dev" + path,
                                 data=json.dumps(data).encode() if data else None,
                                 headers={"Authorization": "Bearer " + fc_key(),
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


def fc_credits():
    return fc_api("/v2/team/credit-usage")["data"]["remainingCredits"]


def fc_fetch(url, out):
    """(scrape data, measured page, full-page image, credits charged) of one address; saved
    under <out>/raw and never paid for twice (credits 0 on a cache hit)."""
    tag = hashlib.md5(url.encode()).hexdigest()[:16]
    rj = os.path.join(out, "raw", tag + ".json")
    rp = os.path.join(out, "raw", tag + "_full.png")
    if os.path.exists(rj) and os.path.exists(rp):
        saved = json.load(open(rj))
        return saved["data"], saved["js"], Image.open(rp).convert("RGB"), 0
    r = fc_api("/v2/scrape", dict(url=url, maxAge=0, formats=["markdown"],
                                  actions=[{"type": "wait", "milliseconds": 1500},
                                           {"type": "executeJavascript", "script": JS},
                                           {"type": "screenshot", "fullPage": True}]))
    cr = r.get("credits")
    cr = cr if isinstance(cr, (int, float)) and cr >= 0 else 1  # the response's own cost, ~1/page
    d = r["data"]
    v = d["actions"]["javascriptReturns"][0]
    v = v["value"] if isinstance(v, dict) and "value" in v else v
    j = json.loads(v) if isinstance(v, str) else v
    raw = urllib.request.urlopen(d["actions"]["screenshots"][0], timeout=120).read()
    open(rp, "wb").write(raw)
    json.dump(dict(url=url, fetched=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), js=j,
                   data=dict(markdown=d.get("markdown"), metadata=d.get("metadata"))), open(rj, "w"))
    return d, j, Image.open(io.BytesIO(raw)).convert("RGB"), cr


def cached_raw(out, url):
    tag = hashlib.md5(url.encode()).hexdigest()[:16]
    return (os.path.exists(os.path.join(out, "raw", tag + ".json"))
            and os.path.exists(os.path.join(out, "raw", tag + "_full.png")))


def slice_page(out, pid, url, data, js, full):
    """Scroll states cut locally from the full-page image: firecrawl_capture.py's geometry."""
    states = {}
    W, H = full.size
    scale = W / js["width"]
    VH = VIEW_H
    step = int(VH * 0.8)
    n_off = min(MAX_SCROLL, max(0, -(-(H - VH) // step))) if H > VH else 0
    for k in range(n_off + 1):
        top = min(k * step, max(0, H - VH))
        tile = full.crop((0, top, W, min(H, top + VH)))
        img = f"img/p{pid:04d}_s{k}.png"
        tile.save(os.path.join(out, img))
        boxes = []
        for e in js["els"]:
            x, y, w, h = e["x"] * scale, e["y"] * scale - top, e["w"] * scale, e["h"] * scale
            if y + h <= 0 or y >= tile.size[1] or x + w <= 0 or x >= W:
                continue
            x0, y0 = max(0, x), max(0, y)
            href = e.get("href") or ""
            jump = e.get("jump")
            boxes.append(dict(x=round(x0), y=round(y0), w=round(min(W, x + w) - x0),
                              h=round(min(tile.size[1], y + h) - y0),
                              tag=e["tag"], text=e.get("text") or "",
                              jump_y=round(jump * scale) if jump is not None else None,
                              href=tnorm(href) if href.startswith("http") else href))
        states[f"{pid}:{k}"] = dict(page=pid, k=k, url=url, title=js.get("title") or "",
                                     image=img, scroll_y=round(top), width=W, height=tile.size[1],
                                     boxes=boxes,
                                     text=(data.get("markdown") or "")[:4000] if k == 0 else "")
    return states


# ---------------------------------------------------------------- exclusion inputs (pick)
def live_ids_hosts(live):
    """Task ids (first column) and hosts (url-like / bare-domain cells) of the live held-out and
    gate TSVs. Over-excluding a host mentioned in a task text is safe; leaking one is not."""
    ids, hosts = set(), set()
    for name in LIVE_TSVS:
        p = os.path.join(live, name)
        if not os.path.exists(p):
            print(f"WARN: no {p}; that exclusion set is skipped", file=sys.stderr)
            continue
        for line in open(p):
            if not line.strip():
                continue
            cells = line.rstrip("\n").split("\t")
            if cells and cells[0].strip().lower() in ("id", "task_id"):
                continue  # header
            if cells:
                ids.add(cells[0].strip())
            for c in cells[1:]:
                for m in re.findall(r"https?://([^/\s\"']+)", c):
                    hosts.add(host_of("https://" + m))
                cc = c.strip().lower()
                if re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}", cc):
                    hosts.add(cc.removeprefix("www."))
    return ids, hosts


def export_parquet_hosts(export_x, name):
    """Hosts of the episodes in an export_x parquet (the `host` key of the episode JSON in the
    `answer` column, plus a top-level host column if there is one)."""
    import pyarrow.parquet as pq
    p = os.path.join(export_x, name)
    if not os.path.exists(p):
        sys.exit(f"no {p}; the held-out/train exclusion needs it")
    hosts = set()
    tb = pq.read_table(p)
    if "host" in tb.column_names:
        hosts.update(str(h).lower() for h in tb.column("host").to_pylist() if h)
    for v in tb.column("answer").to_pylist():
        try:
            ep = json.loads(v) if isinstance(v, str) else v
        except Exception:
            continue
        if isinstance(ep, dict) and ep.get("host"):
            hosts.add(str(ep["host"]).lower())
    return hosts


def export_train_words(export_x):
    """(content words, host) of every task we already train on, for the near-duplicate check."""
    import pyarrow.parquet as pq
    p = os.path.join(export_x, "train.parquet")
    if not os.path.exists(p):
        sys.exit(f"no {p}; the near-duplicate exclusion needs it")
    out = []
    for v in pq.read_table(p, columns=["answer"]).column("answer").to_pylist():
        try:
            ep = json.loads(v) if isinstance(v, str) else v
        except Exception:
            continue
        if isinstance(ep, dict) and ep.get("task"):
            out.append((content_words(ep["task"]), str(ep.get("host") or "").lower()))
    return out


def near_dup(w, host, train):
    """Content-word Jaccard >= 0.6 with any trained task, or the same host and >= 0.4."""
    if not w:
        return False
    lw = len(w)
    for tw, th in train:
        inter = len(w & tw) if tw else 0
        if not inter:
            continue
        if th == host and inter / len(w | tw) >= 0.4:
            return True
        # Jaccard >= 0.6 needs inter >= 0.6 * max(len), so min/max >= 0.6: cheap length prefilter
        lt = len(tw)
        if min(lw, lt) >= 0.6 * max(lw, lt) and inter / len(w | tw) >= 0.6:
            return True
    return False


# ---------------------------------------------------------------- pick
def cmd_pick(a):
    import pyarrow.parquet as pq
    if not os.path.exists(a.source):
        sys.exit(f"no {a.source}")
    excl_ids, excl_hosts = live_ids_hosts(a.live)
    held = export_parquet_hosts(a.export_x, "test.parquet")
    train = export_train_words(a.export_x)
    already = {r["task_id"] for r in load_jsonl(picked_path(a.out))}
    print(f"exclusion sets: {len(excl_ids)} live held-out/gate task ids, "
          f"{len(excl_hosts)} live hosts, {len(held)} held-out hosts (export_x test), "
          f"{len(train)} trained tasks (export_x train) as near-duplicate pool")
    cands, drops, seen_text = [], collections.Counter(), set()
    rows = pq.read_table(a.source).to_pylist()
    for r in rows:
        m = r.get("metadata")
        if isinstance(m, str):
            try:
                m = ast.literal_eval(m)  # pool.py: the metadata may come back as a string
            except (ValueError, SyntaxError):
                m = None
        if not isinstance(m, dict):
            drops["unreadable metadata"] += 1
            continue
        task = " ".join(str(m.get("task") or "").split())
        url = str(m.get("start_url") or "").strip()
        tid = str(m.get("task_id") or "")
        if not task or not url.startswith("http"):
            drops["no task text or http start url"] += 1
            continue
        h = host_of(url)
        if not h:
            drops["no host in the start url"] += 1
            continue
        reason = ("graded site" if under(h, EVAL) else
                  "github/amazon/arxiv in the task" if BRAND.search(task) else
                  "development site" if under(h, DEV) else
                  "search engine start" if SEARCH.search(h) else
                  "live held-out/gate task id" if tid in excl_ids else
                  "live held-out/gate host" if h in excl_hosts else
                  "held-out host (export_x test)" if h in held else "")
        if reason:
            drops[reason] += 1
            continue
        if tid in already:
            drops["task id already picked in this folder"] += 1
            continue
        dkey = (task, tnorm(url))
        if dkey in seen_text:
            drops["duplicate task text + start address"] += 1
            continue
        seen_text.add(dkey)
        cands.append(dict(task_id=tid, start_url=url, task=task, host=h, site=h,
                          kind="info" if INFO_RE.search(task) else "page"))
    # the expensive near-duplicate check runs last, on the otherwise-eligible rows only
    kept, nd_cache = [], {}
    for c in cands:
        ck = (c["task"], c["host"])
        if ck not in nd_cache:
            nd_cache[ck] = near_dup(content_words(c["task"]), c["host"], train)
        if nd_cache[ck]:
            drops["near-duplicate of a trained task (>= 0.6, or same host >= 0.4)"] += 1
        else:
            kept.append(c)
    random.Random(a.seed).shuffle(kept)
    page = [c for c in kept if c["kind"] == "page"]
    info = [c for c in kept if c["kind"] == "info"]
    n_info = min(len(info), round(a.n * a.info_frac))
    chosen, per = [], collections.Counter()

    def draw(pool, want):
        got = 0
        for c in pool:
            if got >= want:
                break
            if per[c["site"]] >= a.max_per_site:
                continue
            per[c["site"]] += 1
            chosen.append(c)
            got += 1

    draw(page, a.n - n_info)      # page-state finishes first (prefer)
    draw(info, a.n - len(chosen))  # information tasks fill the rest (keep)
    kinds = collections.Counter(c["kind"] for c in chosen)
    print(f"source rows {len(rows)}; eligible {len(kept)} of {len(cands)} after exclusions")
    print(f"drops: {dict(drops)}")
    print(f"picked {len(chosen)} tasks on {len(per)} sites ({a.max_per_site}/site cap): "
          f"{kinds.get('page', 0)} page-state, {kinds.get('info', 0)} info "
          f"(info target {n_info} of {a.n} at --info-frac {a.info_frac})")
    if len(chosen) < a.n:
        print(f"WARN: only {len(chosen)} tasks fit the caps (wanted {a.n})", file=sys.stderr)
    if not a.go:
        print("dry run: nothing written; rerun with --go to write picked.jsonl")
        return
    p = picked_path(a.out)
    if os.path.exists(p) and not a.force:
        sys.exit(f"{p} already exists; --force to overwrite (the resume-safe way is to leave it)")
    os.makedirs(a.out, exist_ok=True)
    with open(p, "w") as f:
        for c in chosen:
            f.write(json.dumps(c) + "\n")
    print(f"wrote {len(chosen)} rows to {p}")


# ---------------------------------------------------------------- capture
def cmd_capture(a):
    recs = load_picked(a.out)
    if not recs:
        sys.exit("picked.jsonl is empty")
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    lock = threading.Lock()
    refused, dead, ok, cands = set(), set(), set(), {}
    paid = {"credits": 0.0, "pages": 0}  # this run's locally counted spend (see spent())
    f_cap = open(os.path.join(a.out, "captured.jsonl"), "a")
    prev = {}
    for row in load_jsonl(os.path.join(a.out, "captured.jsonl")):
        if row.get("key") and row.get("url"):
            prev[norm_key(row["key"])] = row["url"]  # earlier runs may store either key form

    def grab(key, url):
        host = host_of_key(key)
        with lock:
            if host in refused or host in dead:
                return
        for attempt in range(4):
            try:
                data, js, full, cr = fc_fetch(url, a.out)
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 529) and attempt < 3:
                    time.sleep(min(60, 5 * 2 ** attempt))
                    continue
                with lock:
                    refused.add(host)
                print(f"refused {url[:90]} {e.code} -- skipping the rest of {host}", flush=True)
                return
            except Exception as e:
                if attempt < 1:
                    time.sleep(3)
                    continue
                print(f"failed {url[:90]} {type(e).__name__} {str(e)[:120]}", flush=True)
                return
            if cr:  # count every paid request locally (0-box pages are paid too)
                with lock:
                    paid["credits"] += cr
                    paid["pages"] += 1
            if not js["els"]:
                with lock:
                    dead.add(host)
                print(f"0 boxes {url[:90]} -- script-built page, skipping the rest of {host}",
                      flush=True)
                return
            with lock:
                if key not in ok:
                    ok.add(key)
                    f_cap.write(json.dumps(dict(key=key, url=url)) + "\n")
                    f_cap.flush()
                ph = host_of_key(key)
                seen_dk, cand = set(), []
                for e in js["els"]:
                    h = (e.get("href") or "").split("#", 1)[0]
                    if not h.startswith("http"):
                        continue
                    hk = tnorm(h)
                    if hk == key:
                        continue
                    ch = host_of_key(hk)
                    if not (ch == ph or ch.endswith("." + ph)):  # same-site side candidates only
                        continue
                    if SKIP.search(f"{h} {e.get('text') or ''}") or ADULT.search(h) or ASSET.search(h):
                        continue
                    dk = dedupe_key(hk)
                    if dk in seen_dk:
                        continue
                    seen_dk.add(dk)
                    cand.append((hk, h, e.get("text") or "", e["w"] * e["h"], e["y"] <= NAV_PX))
                cands[key] = cand  # small tuples only; the measured page stays in the raw cache
            return
        print(f"retries exhausted {url[:90]}", flush=True)

    def run_batch(pairs):
        with ThreadPoolExecutor(a.parallel) as pool:
            list(pool.map(lambda kv: grab(*kv), pairs))

    c0 = [None]
    last_spent = [0]

    def spent():
        """This run's spend: the max of the team counter (catches pages paid but lost to a
        crash) and the locally counted per-request credits. The team credit-usage endpoint
        lags behind actual use (and is only re-read between batches), so gating the cap on it
        alone let parallel batches run past the cap; the local count is exact."""
        if c0[0] is None:  # dry run: never touch the network
            return 0
        try:
            last_spent[0] = c0[0] - fc_credits()  # a network blip must never abort before graph.json
        except Exception as e:
            print(f"credits() unreadable ({type(e).__name__}); using max(last known "
                  f"{last_spent[0]:.0f}, locally counted {paid['credits']:.0f})", flush=True)
        return max(last_spent[0], paid["credits"])

    def batch_cost(batch):
        """Projected credits of a batch: its not-yet-cached pages at the observed per-page
        average (1 credit until the first paid request reports its own cost)."""
        n = sum(1 for kv in batch if not cached_raw(a.out, kv[1]))
        with lock:
            per = paid["credits"] / paid["pages"] if paid["pages"] else 1.0
        return n * per

    capped = [False]

    def fetch_wave(pairs, tag):
        pairs = [(k, u) for k, u in pairs
                 if host_of_key(k) not in refused and host_of_key(k) not in dead]
        for i in range(0, len(pairs), a.parallel):
            batch = pairs[i:i + a.parallel]
            if not a.go:
                batch = [kv for kv in batch if cached_raw(a.out, kv[1])]  # dry run pays nothing
            elif capped[0] or spent() + batch_cost(batch) > a.max_credits:
                # cap reached, or this batch's own size would cross it (checked before the
                # batch starts): stop paying, but keep loading every page already in raw/ (free),
                # so a small cap never drops pages captured earlier from graph.json
                capped[0] = True
                batch = [kv for kv in batch if cached_raw(a.out, kv[1])]
            if not batch:
                continue
            if a.go:
                run_batch(batch)
            else:
                for kv in batch:
                    grab(*kv)  # free: only cached pages reach the dry run
            if a.go and i % (10 * a.parallel) == 0:
                print(f"[{tag} {i}/{len(pairs)}] credits used "
                      f"{max(last_spent[0], paid['credits']):.0f}", flush=True)

    # resume: re-measure every page captured by an earlier run (all cached, all free)
    if a.go:
        c0[0] = fc_credits()
    fetch_wave(sorted(prev.items()), "resume")
    starts = {}
    for r in recs:
        starts.setdefault(tnorm(r["start_url"]), r["start_url"])
    todo = [(k, u) for k, u in sorted(starts.items()) if k not in ok]
    print(f"{len(recs)} tasks, {len(starts)} distinct start pages "
          f"({sum(cached_raw(a.out, u) for u in starts.values())} already under raw/, free); "
          f"sides up to {a.w1}+{a.w2}+{a.w3} per task = "
          f"{(a.w1 + a.w2 + a.w3) * len(recs)} more; cap {a.max_credits} credits")
    fetch_wave(todo, "start")

    def site_pages_of(site):
        return sorted(k for k in ok if same_site_key(k, site))

    def select_wave(wave, cap):
        """Per task: up to cap new side keys. Wave 1 ranks by whole_scale's rule (task-word
        overlap, then bigger area); deeper waves by expand_capture's rule (nav band first), with
        overlap as the next key."""
        picks, picked_keys = {}, set(ok)
        for r in recs:
            site, tw = r["host"], content_words(r["task"])
            ranked, seen = [], set()
            for pk in site_pages_of(site):
                for hk, h, text, area, nav in cands.get(pk, ()):
                    if hk in picked_keys or hk in seen:
                        continue
                    seen.add(hk)
                    ov = len(content_words(text) & tw)
                    ranked.append(((-ov, -area, h, hk) if wave == 1
                                   else ((0 if nav else 1), -ov, -area, h, hk), hk, h, pk))
            ranked.sort(key=lambda x: x[0])
            got = 0
            for _, hk, h, pk in ranked:
                if got >= cap:
                    break
                if hk in picks:
                    continue
                picks[hk] = dict(url=h, sid=r["task_id"], src=pk)
                picked_keys.add(hk)
                got += 1
        return picks

    meta = {norm_key(k): v for k, v in
            json.load(open(os.path.join(a.out, "pages_meta.json"))).items()} \
        if os.path.exists(os.path.join(a.out, "pages_meta.json")) else {}
    for k, u in starts.items():
        meta[k] = dict(kind="start", wave=0, url=u, sid="", src="")
    waves = (a.w1, a.w2, a.w3)
    for wave in range(1, a.depth + 1):
        cap = waves[wave - 1] if wave <= len(waves) else 0
        if cap <= 0:
            break
        picks = select_wave(wave, cap)
        for hk, v in picks.items():
            meta[hk] = dict(kind="side", wave=wave, url=v["url"], sid=v["sid"], src=v["src"])
        todo = [(k, v["url"]) for k, v in sorted(picks.items()) if k not in ok]
        print(f"wave {wave}: {len(picks)} side pages wanted, {len(todo)} not captured yet "
              f"({sum(cached_raw(a.out, v['url']) for v in picks.values())} cached, free)")
        fetch_wave(todo, f"wave{wave}")
        if capped[0]:
            print(f"credit cap reached in wave {wave}; deeper waves are skipped", flush=True)
            break
    if not a.go:
        est = sum(1 for u in starts.values() if not cached_raw(a.out, u)) + sum(
            1 for k in meta if k not in ok and k not in starts
            and not cached_raw(a.out, meta[k]["url"]))
        more = ("" if ok else " (side pages need the start pages fetched first, so the "
                              "first dry run underestimates the waves)")
        print(f"dry run: {len(ok)} pages measured so far ({len(prev)} from earlier runs); "
              f"the plan starts at about {est} credits to pay now{more}; rerun with --go")
        f_cap.close()
        return
    # rebuild: one page at a time from the raw cache (never paid for twice; nothing large in memory)
    url_of = dict(prev)
    url_of.update(starts)
    for k, v in meta.items():
        if k not in url_of and v.get("url"):
            url_of[k] = v["url"]
    keys = sorted(k for k in ok if k in url_of)
    unkeyed = len(ok) - len(keys)
    pages = {k: i for i, k in enumerate(keys)}
    states = {}
    for i, k in enumerate(keys):
        data, js, full, _ = fc_fetch(url_of[k], a.out)
        states.update(slice_page(a.out, i, k, data, js, full))
        full = None  # one page in memory at a time
    if unkeyed:
        print(f"WARN: {unkeyed} measured pages had no url recorded and were left out of graph.json",
              file=sys.stderr)
    json.dump(dict(start="", pages=pages, states=states),
              open(os.path.join(a.out, "graph.json"), "w"))
    for k in meta:  # meta rows whose page never measured keep their kind for the next run
        meta[k]["pid"] = pages.get(k)
    json.dump(meta, open(os.path.join(a.out, "pages_meta.json"), "w"))
    with open(os.path.join(a.out, "skipped.jsonl"), "w") as f:
        for h in sorted(refused):
            f.write(json.dumps(dict(host=h, reason="firecrawl refusal")) + "\n")
        for h in sorted(dead):
            f.write(json.dumps(dict(host=h, reason="0 boxes: script-built page, "
                                                  "rest of the host not paid for")) + "\n")
    starts_ok = sum(k in ok for k in starts)
    tasks_ok = sum(1 for r in recs if tnorm(r["start_url"]) in ok)
    print(f"tasks in {len(recs)}, start pages captured for {tasks_ok} "
          f"({len(refused)} refused hosts, {len(dead)} script-built hosts)")
    print(f"pages {len(pages)} (starts {starts_ok}, sides {sum(1 for k in pages if k not in starts)}), "
          f"{len(states)} states, credits used {spent()}"
          f"{' -- CAPPED, rerun --go to resume from raw/' if capped[0] else ''}")
    f_cap.close()


# ---------------------------------------------------------------- judge (goal_judge.py, adapted)
def jpeg(path, width=1280):
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def meta_call(key, text, images):
    content = [dict(type="text", text=text)] + [
        dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + b)) for b in images]
    body = dict(model=META_MODEL, max_completion_tokens=16000, reasoning_effort="low",
                messages=[dict(role="user", content=content)])
    req = urllib.request.Request(META_URL, data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json",
        "User-Agent": "eval-client/1.0"})
    err = ""
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                return json.load(r), None
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read().decode()[:200]}".replace(key, "***")
            if e.code not in (429, 500, 502, 503, 529):
                return None, err
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            err = type(e).__name__
        time.sleep(10 * (attempt + 1))
    return None, err


def cmd_judge(a):
    D = a.out
    key = open(os.path.expanduser("~/.config/meta/key")).read().strip()
    g = json.load(open(os.path.join(D, "graph.json")))
    pages = load_pages(g)
    by_page = {}
    for sid, st in g["states"].items():
        by_page.setdefault(st["page"], []).append((st["k"], st))
    tasks = load_picked(D)
    kind = {t["task_id"]: t.get("kind", "page") for t in tasks}
    out = os.path.join(D, "goal_judge.jsonl")
    last = {}
    for r in load_jsonl(out):
        r["page"] = norm_key(r.get("page") or "")  # earlier runs may store either key form
        last[(r["sample_id"], r["page"])] = r  # appended chronologically: the last row wins

    def row_done(r):
        if r.get("complete") is not True:
            return True  # judged false, or null (retried), or a failed call with an error field
        return "answer_rule" in r or kind.get(r["sample_id"]) != "info"

    done = {k for k, r in last.items() if row_done(r)}
    jobs, missing = [], collections.Counter()
    for t in tasks:
        site = (t.get("site") or t["host"]).lower()
        want = {addr for addr in pages if same_site_key(addr, site)}
        want.add(tnorm(t["start_url"]))  # the task's own start address, whatever host it is on
        for addr in sorted(want):
            if (t["task_id"], addr) in done:
                continue
            if addr not in pages:  # never captured (refused, script-built, capped): skip, count
                missing[addr] += 1
                continue
            jobs.append((t, addr, pages[addr]))
    per_task = {}
    for job in jobs:  # interleaved round-robin over tasks so a --max-calls cut spreads evenly
        per_task.setdefault(job[0]["task_id"], []).append(job)
    queues = [list(v) for _, v in sorted(per_task.items())]
    jobs = []
    while any(queues):
        for q in queues:
            if q:
                jobs.append(q.pop(0))
    if a.max_calls:
        jobs = jobs[: a.max_calls]
    extra = (f"; {sum(missing.values())} addresses not in graph.json skipped, not judged "
             f"(first few: {sorted(missing)[:6]})") if missing else ""
    print(f"{len(jobs)} pages to judge ({len(done)} already done{extra})", flush=True)
    if not a.go:
        print("dry run: nothing judged; rerun with --go to call the judge")
        return
    lock, stats = threading.Lock(), dict(ok=0, fail=0, skip=0, tin=0, tout=0, rules=0)
    f = open(out, "a")

    def write(tid, addr, complete, why, error=None, answer_rule=None, has_rule=False):
        row = dict(sample_id=tid, page=addr, complete=complete, why=why)
        if error:
            row["error"] = error
        if has_rule:
            row["answer_rule"] = answer_rule
        f.write(json.dumps(row) + "\n")
        f.flush()

    def one(job):
        t, addr, pid = job
        tid = t["task_id"]
        slices_ = sorted(by_page.get(pid, []), key=lambda x: x[0])[: a.slices]
        try:
            images = [jpeg(os.path.join(D, s["image"])) for _, s in slices_]
        except Exception as e:
            with lock:  # a missing image is a SKIPPED page (null row), never a silent "not complete"
                stats["skip"] += 1
                write(tid, addr, None, "", f"unreadable image: {type(e).__name__}")
            print("skipped", addr[:60], type(e).__name__, flush=True)
            return

        def ask(text_tmpl, parse):
            reply, err = meta_call(key, text_tmpl.format(task=t["task"], url=addr), images)
            found = reply and re.search(r"\{.*\}",
                                       reply["choices"][0]["message"].get("content") or "", re.S)
            with lock:
                u = (reply or {}).get("usage") or {}
                stats["tin"] += u.get("prompt_tokens", 0)
                stats["tout"] += u.get("completion_tokens", 0)
            try:
                return parse(json.loads(found.group(0))), None
            except (AttributeError, KeyError, TypeError, json.JSONDecodeError):
                return None, err or "unreadable reply"

        got, err = ask(ASK, lambda j: (None if j.get("complete") is None else bool(j.get("complete")),
                                        j.get("why", "")))
        if err is not None or got is None:
            with lock:
                stats["fail"] += 1
                write(tid, addr, None, "", err or "unreadable reply")
            print("failed", addr[:60], err, flush=True)
            return
        complete, why = got
        if complete and kind.get(tid) == "info":
            rule, err2 = ask(ASK_RULE, lambda j: j.get("answer_rule"))
            if err2 is not None:
                with lock:  # the page stays not-done (no answer_rule row) and is re-asked next run
                    stats["fail"] += 1
                    write(tid, addr, None, "", err2)
                print("failed(rule)", addr[:60], err2, flush=True)
                return
            with lock:
                stats["ok"] += 1
                stats["rules"] += 1
                write(tid, addr, complete, why, answer_rule=rule, has_rule=True)
            return
        with lock:
            stats["ok"] += 1
            write(tid, addr, complete, why)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, jobs))
    f.close()
    rows = load_jsonl(out)
    confirmed, rules = {}, 0
    for r in rows:
        if r.get("complete"):
            confirmed.setdefault(r["sample_id"], set()).add(r["page"])
        if r.get("complete") and "answer_rule" in r:
            rules += 1
    zero = [t["task_id"] for t in tasks if t["task_id"] not in confirmed]
    unjudged = sum(1 for r in rows if r.get("complete") is None)
    print(f"{stats['ok']} judged, {stats['fail']} failed, {stats['skip']} skipped, "
          f"{stats['rules']} answer rules written (info tasks), "
          f"tokens in {stats['tin']} out {stats['tout']}")
    print(f"tasks with a confirmed goal page: {len(confirmed)} of {len(tasks)}; "
          f"with NONE: {len(zero)} (first few: {zero[:6]}); {unjudged} null/unjudged rows")
    if stats["fail"] or stats["skip"]:
        sys.exit(1)


# ---------------------------------------------------------------- build (graph-only family)
def slices_by_pid(graph):
    by = collections.defaultdict(dict)
    for sid, st in graph["states"].items():
        by[st["page"]][st["k"]] = st
    return {pid: [d[k] for k in sorted(d)] for pid, d in by.items()}


def episode_states(pids, slices, pages, want_keys):
    """The task's states: whole_task's site_pages + emit rules -- a box moves only when the page
    behind its href was captured and belongs to the task's site; a same-page fragment jump is
    carried as a scroll to the slice that shows the target."""
    states = {}
    for pid in pids:
        sl = slices.get(pid) or []
        for st in sl:
            k = st["k"]
            sid = f"g{pid}:{k}"
            boxes = []
            for b in st["boxes"]:
                nxt = None
                href = b.get("href")
                if b.get("jump_y") is None and isinstance(href, str) and href \
                        and not href.startswith(("#", "javascript:", "mailto:", "tel:")):
                    # capture stores hrefs as address keys without the scheme ("host/path"); older graphs kept
                    # "http..." forms: norm_key accepts both (the old startswith("http") test dropped every
                    # normalised link, so build found no edges)
                    hk = norm_key(href)
                    if hk in want_keys:
                        nxt = f"g{pages[hk]}:0"
                elif b.get("jump_y") is not None:
                    target = None
                    for st2 in sl:
                        if st2["scroll_y"] <= b["jump_y"] < st2["scroll_y"] + st2["height"]:
                            target = st2["k"]
                            break
                    if target is None:
                        target = sl[-1]["k"] if b["jump_y"] >= sl[0]["scroll_y"] else 0
                    if target != k:
                        nxt = f"g{pid}:{target}"
                boxes.append(dict(x=b["x"], y=b["y"], w=b["w"], h=b["h"], tag=b["tag"],
                                  text=b.get("text") or "", next_state=nxt))
            scroll = {}
            if k + 1 < len(sl):
                scroll["down"] = f"g{pid}:{k + 1}"
            if k > 0:
                scroll["up"] = f"g{pid}:{k - 1}"
            states[sid] = dict(kind="graph", page=pid, k=k, url=st["url"],
                               title=st.get("title") or "", width=st["width"],
                               height=st["height"], image_path=st["image"],
                               scroll_y=st.get("scroll_y", 0), scroll=scroll, boxes=boxes,
                               distance=None)
    return states


def set_distances(states, goal_states):
    radj = collections.defaultdict(list)
    for sid, st in states.items():
        for b in st["boxes"]:
            n = b.get("next_state")
            if n and n in states and n != sid:
                radj[n].append(sid)
        for n in (st.get("scroll") or {}).values():
            if n and n in states and n != sid:
                radj[n].append(sid)
    dist = {g: 0 for g in goal_states if g in states}
    dq = collections.deque(dist)
    while dq:
        cur = dq.popleft()
        for p in radj[cur]:
            if p not in dist:
                dist[p] = dist[cur] + 1
                dq.append(p)
    for sid in states:
        states[sid]["distance"] = dist.get(sid)


def dist_of(ep, sid):
    d = ep["states"].get(sid, {}).get("distance")
    return int(d) if d is not None else 10 ** 9


def topmost(st, i):
    """whole_run.py's topmost: the box is the smallest box containing its own centre."""
    b = st["boxes"][i]
    cx, cy = b["x"] + b["w"] / 2.0, b["y"] + b["h"] / 2.0
    hits = [x for x in st["boxes"] if x["x"] <= cx <= x["x"] + x["w"] and x["y"] <= cy <= x["y"] + x["h"]]
    return bool(hits) and min(hits, key=lambda x: x["w"] * x["h"]) is b


def oracle_walk(ep, start_sid, cap):
    """whole_run.py's oracle rule replayed over graph states: a strictly distance-reducing
    topmost box click, else a distance-reducing scroll, at every state. Returns (states, actions)
    of the walk, or None if it sticks."""
    states, actions, sid = [start_sid], [], start_sid
    goals = set(ep["goal_states"])
    for _ in range(cap):
        if sid in goals:
            return states, actions
        st = ep["states"][sid]
        d0 = dist_of(ep, sid)
        nxt, act = None, None
        for i, b in enumerate(st.get("boxes", [])):
            n = b.get("next_state")
            if n and n != sid and dist_of(ep, n) < d0 and topmost(st, i):
                nxt, act = n, ("click", (b.get("text") or "")[:60])
                break
        if nxt is None:
            for direction in ("down", "up"):
                n = (st.get("scroll") or {}).get(direction)
                if n and dist_of(ep, n) < d0:
                    nxt, act = n, ("scroll", direction)
                    break
        if nxt is None:
            return None
        states.append(nxt)
        actions.append(act)
        sid = nxt
    return (states, actions) if sid in goals else None


def history_line(n, act):
    kind, val = act
    if kind == "click":
        return f'{n}. click() - I clicked "{val}".'
    return f"{n}. scroll({val}) - I scrolled {val}."


def format_initial_prompt(ep):
    """screen_replay.py's initial user prompt (the training observation's first turn)."""
    hist = "\n".join((ep.get("history") or [])[-6:]) or "none"
    return f"Task: {ep['task']}\nSteps so far:\n{hist}\nNext step JSON:"


def make_episode(eid, tid, r, states, start_sid, d, goal_states, history, answer_rule=None):
    ep = dict(episode_id=eid, sample_id=tid, host=r["host"], site=r.get("site") or r["host"],
              task=r["task"], start_state=start_sid, goal_states=goal_states,
              start_distance=d, needed_moves=d, partial_credit=0.5, allow_go_back=True,
              max_turns=d + TURN_SLACK[0], states=states)
    if history:
        ep["history"] = history
        ep["window_start_step"] = len(history) + 1
    if answer_rule is not None:
        ep["answer_rule"] = answer_rule
    return ep


TURN_SLACK = [0]  # set by cmd_build from --turn-slack; max_turns = start_distance + slack


def cmd_build(a):
    TURN_SLACK[0] = a.turn_slack
    D = a.out
    jpath = os.path.join(D, "goal_judge.jsonl")
    if not os.path.exists(jpath):
        sys.exit("no goal_judge.jsonl; run `judge --go` first "
                 "(the build refuses tasks with no confirmed goal)")
    recs = load_picked(D)
    g = json.load(open(os.path.join(D, "graph.json")))
    pages = load_pages(g)
    slices = slices_by_pid(g)
    judge = {}
    for r in load_jsonl(jpath):
        judge[(r["sample_id"], norm_key(r.get("page") or ""))] = r  # last row wins
    drops = collections.Counter()
    eps, goals_confirmed = [], 0
    for idx, r in enumerate(recs):
        tid, site = r["task_id"], r["host"]
        start_key = tnorm(r["start_url"])
        if start_key not in pages:
            drops["start page not captured (refused or script-built)"] += 1
            continue
        confirmed = sorted(p for (s, p), row in judge.items()
                           if s == tid and row.get("complete") is True and p in pages)
        if not confirmed:
            drops["no confirmed goal page"] += 1
            continue
        goals_confirmed += 1
        if start_key in confirmed:
            drops["goal page is the start page (start_distance 0)"] += 1
            continue
        want = {k for k in pages if same_site_key(k, site)}
        want.add(start_key)
        pids = sorted({pages[k] for k in want})
        states = episode_states(pids, slices, pages, want)
        goal_states = sorted(f"g{pages[k]}:{k2}" for k in confirmed
                             for k2 in range(len(slices.get(pages[k]) or [])))
        set_distances(states, goal_states)
        start_sid = f"g{pages[start_key]}:0"
        d0 = states.get(start_sid, {}).get("distance")
        if d0 is None:
            drops["goal unreachable from the start page"] += 1
            continue
        if d0 > a.max_start_distance:
            drops[f"start_distance {d0} over the cap {a.max_start_distance}"] += 1
            continue
        walk = oracle_walk(dict(states=states, goal_states=goal_states), start_sid,
                           d0 + a.turn_slack)
        if walk is None:
            drops["oracle cannot reach the goal (no topmost reducing box)"] += 1
            continue
        hop_states, hop_actions = walk
        slug = re.sub(r"\W+", "_", tid).strip("_") or f"{idx:04d}"
        base = f"m2_{slug}"
        rules = None
        if r.get("kind") == "info":
            rules = {p: judge.get((tid, p), {}).get("answer_rule") for p in confirmed}
        eps.append(make_episode(base + "g", tid, r, states, start_sid, d0, goal_states,
                                [], rules))
        for k, name in ((2, "gm2"), (3, "gm3")):  # 2-3-step midway starts, the graph family's
            if d0 >= k + 1:
                at = d0 - k
                hist = [history_line(n + 1, hop_actions[n]) for n in range(at)]
                eps.append(make_episode(base + name, tid, r, states, hop_states[at], k,
                                        goal_states, hist, rules))
    # the oracle gate: every episode must reach a goal within its own max_turns
    passed, failed = 0, []
    for ep in eps:
        if oracle_walk(ep, ep["start_state"], ep["max_turns"]) is not None:
            passed += 1
        else:
            failed.append(ep["episode_id"])
    for eid in failed:
        eps = [e for e in eps if e["episode_id"] != eid]  # a failed gate drops the episode
    if failed:
        drops["episodes dropped by the oracle gate"] += len(failed)
    missing = sorted({st["image_path"] for ep in eps for st in ep["states"].values()
                      if st.get("image_path")
                      and not os.path.exists(os.path.join(D, st["image_path"]))})
    n_states = sum(len(e["states"]) for e in eps)
    n_mid = sum(1 for e in eps if e["episode_id"].endswith(("gm2", "gm3")))
    print(f"tasks in {len(recs)}; goals confirmed for {goals_confirmed}; kept "
          f"{len({e['sample_id'] for e in eps})} tasks; drops: {dict(drops)}")
    print(f"episodes built {len(eps)} ({len(eps) - n_mid} main, {n_mid} midway), "
          f"{n_states} states, {len(missing)} missing images; "
          f"oracle pass {passed}/{passed + len(failed)}")
    if missing:
        sys.exit(f"episodes reference missing images (first: {missing[:3]}); fix img/ first")
    if not eps:
        sys.exit("no episodes built; nothing to export")
    if not a.go:
        print("dry run: nothing written; rerun with --go to write episodes.jsonl and the export")
        return
    with open(os.path.join(D, "episodes.jsonl"), "w") as f:
        for ep in eps:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
    import pyarrow as pa
    import pyarrow.parquet as pq
    import tarfile
    os.makedirs(a.export_dir, exist_ok=True)
    table = pa.table({
        "id": pa.array([e["episode_id"] for e in eps], pa.string()),
        "prompt": pa.array([format_initial_prompt(e) for e in eps], pa.string()),
        "answer": pa.array([json.dumps(e, ensure_ascii=False) for e in eps], pa.string()),
    })
    parquet_path = os.path.join(a.export_dir, "train.parquet")
    pq.write_table(table, parquet_path)
    imgs = sorted({st["image_path"] for e in eps for st in ep_all_states(e)})
    tar_path = os.path.join(a.export_dir, "replay_images.tar")
    with tarfile.open(tar_path, "w") as tf:
        for rel in imgs:
            tf.add(os.path.join(D, rel), arcname=rel)
    print(f"wrote {parquet_path} ({len(eps)} rows), {tar_path} ({len(imgs)} images), "
          f"episodes.jsonl; credits used 0")


def ep_all_states(ep):
    return ep["states"].values()


# ---------------------------------------------------------------- diagnose (read-only)
def cmd_diagnose(a):
    """Post-mortem of the build's drops, mirroring cmd_build's cascade task by task: per drop
    reason the count and --examples examples (task id, task text, start url, confirmed goal
    address). Unreachable goals are classified per goal page -- a slice-visible inbound box
    (then why its source page is unreachable), else the nearest captured ancestor (pages_meta
    src) and its raw element list tell the rest apart: link below the captured slices, filtered
    element, no link element (JS nav / other href), or no ancestor recorded. Read-only."""
    D = a.out
    jpath = os.path.join(D, "goal_judge.jsonl")
    gpath = os.path.join(D, "graph.json")
    if not os.path.exists(jpath):
        sys.exit(f"no {jpath}; run `judge --go` first")
    if not os.path.exists(gpath):
        sys.exit(f"no {gpath}; run `capture --go` first")
    recs = load_picked(D)
    g = json.load(open(gpath))
    pages = load_pages(g)
    key_of = {v: k for k, v in pages.items()}
    slices = slices_by_pid(g)
    meta = {}
    if os.path.exists(os.path.join(D, "pages_meta.json")):
        meta = {norm_key(k): v for k, v in
                json.load(open(os.path.join(D, "pages_meta.json"))).items()}
    skipped = {r.get("host"): r.get("reason")
               for r in load_jsonl(os.path.join(D, "skipped.jsonl")) if r.get("host")}
    judge, rows_by_task = {}, collections.defaultdict(list)
    for r in load_jsonl(jpath):
        judge[(r.get("sample_id"), norm_key(r.get("page") or ""))] = r
        rows_by_task[r.get("sample_id")].append(r)

    def covered_px(h):  # the top-of-page range slice_page cuts states from (css px)
        h = h or VIEW_H
        if h <= VIEW_H:
            return h
        step = int(VIEW_H * 0.8)
        return min(min(MAX_SCROLL, -(-(h - VIEW_H) // step)) * step, h - VIEW_H) + VIEW_H

    def raw_js(url):
        tag = hashlib.md5((url or "").encode()).hexdigest()[:16]
        p = os.path.join(D, "raw", tag + ".json")
        if not os.path.exists(p):
            return None
        try:
            return json.load(open(p)).get("js")
        except Exception:
            return None

    def holder_pages(gk, pids):  # pages with a slice-visible box linking to address gk
        dk, out = dedupe_key(gk), set()
        for st in g["states"].values():
            if st["page"] not in pids:
                continue
            for b in st.get("boxes") or []:
                href = b.get("href")
                if (isinstance(href, str) and href.startswith("http")
                        and dedupe_key(norm_key(href)) == dk):
                    out.add(st["page"])
        return out

    CLASS_ORDER = [  # most-fixable first; the per-task headline is the best-ranked goal
        "inbound box exists but its source page is itself unreachable",
        "inbound link below the captured slices of the nearest ancestor",
        "inbound link element in the slice range but no box edge in the graph",
        "inbound link element filtered (tiny/hidden) on the nearest ancestor",
        "no link element to the goal on the nearest ancestor (JS nav or other href)",
        "goal page is another task's start page; no inbound link recorded",
        "no inbound link recorded at all (no ancestor in pages_meta)",
    ]

    def classify(gk, site, pids):
        """(class, detail) for one unreachable confirmed goal page."""
        note = "" if host_of_key(gk) == site else \
            f"; goal host {host_of_key(gk)} != start host {site}"
        if pages.get(gk) not in pids:
            return (CLASS_ORDER[6], f"goal {gk} is outside the task's site page set{note}")
        holders = holder_pages(gk, pids)
        if holders:
            hk = key_of[min(holders)]
            src = (meta.get(hk) or {}).get("src") or "none"
            return (CLASS_ORDER[0], f"nearest captured ancestor {hk} (itself unreachable; "
                                     f"its own source page: {src}){note}")
        src = (meta.get(gk) or {}).get("src") or ""
        if not src:
            if (meta.get(gk) or {}).get("kind") == "start":
                return (CLASS_ORDER[5], f"start page {gk} of another task{note}")
            return (CLASS_ORDER[6], f"pages_meta has no src for {gk}{note}")
        js = raw_js((meta.get(norm_key(src)) or meta.get(src) or {}).get("url"))
        if not js:
            return ("nearest ancestor not re-readable (raw cache miss)", f"ancestor {src}{note}")
        dk, covered, fallback = dedupe_key(gk), covered_px(js.get("height")), None
        for e in js.get("els") or []:
            href = e.get("href") or ""
            if not href.startswith("http") or dedupe_key(tnorm(href)) != dk:
                continue
            if (e.get("y") or 0) >= covered:
                return (CLASS_ORDER[1], f"ancestor {src}: link at y={e.get('y')} "
                                        f"(slices cover y < {covered}){note}")
            small = (e.get("w") or 0) < 4 or (e.get("h") or 0) < 4
            fallback = fallback or (
                (CLASS_ORDER[3], f"ancestor {src}: element {e.get('w')}x{e.get('h')} "
                                 f"at y={e.get('y')}")
                if small else
                (CLASS_ORDER[2], f"ancestor {src}: element at y={e.get('y')} < covered "
                                 f"{covered} but no box edge to the goal"))
        return (fallback or (CLASS_ORDER[4], f"ancestor {src}{note}"))

    drops, order, ex = collections.Counter(), [], collections.defaultdict(list)
    why = collections.Counter()
    unconf_kinds, false_whys, judged_n = collections.Counter(), collections.Counter(), []

    def count(reason, r, extra):
        drops[reason] += 1
        if reason not in order:
            order.append(reason)
        if len(ex[reason]) < a.examples:
            ex[reason].append((r, extra))

    for r in recs:  # cmd_build's cascade, reason for reason
        tid, site = r["task_id"], r["host"]
        start_key = tnorm(r["start_url"])
        if start_key not in pages:
            count("start page not captured (refused or script-built)", r,
                  f"host {site}: {skipped.get(site) or 'not in skipped.jsonl (capped run?)'}")
            continue
        confirmed = sorted(p for (s, p), row in judge.items()
                           if s == tid and row.get("complete") is True and p in pages)
        if not confirmed:
            rows = rows_by_task.get(tid) or []
            n_ok = sum(1 for x in rows if x.get("complete") is not None)
            judged_n.append(n_ok)
            unconf_kinds[r.get("kind", "page")] += 1
            unconf_kinds["never judged (all rows null)"] += (n_ok == 0)
            for x in rows:
                if x.get("complete") is False:
                    false_whys[str(x.get("why") or "")[:70]] += 1
            site_n = sum(1 for k in pages if same_site_key(k, site))
            count("no confirmed goal page", r,
                  f"{n_ok} pages judged "
                  f"({sum(1 for x in rows if x.get('complete') is None)} null rows), "
                  f"{site_n} captured site pages")
            continue
        if start_key in confirmed:
            count("goal page is the start page (start_distance 0)", r,
                  f"start page judged complete (kind {r.get('kind', 'page')})")
            continue
        want = {k for k in pages if same_site_key(k, site)}
        want.add(start_key)
        pids = sorted({pages[k] for k in want})
        states = episode_states(pids, slices, pages, want)
        goal_states = sorted(f"g{pages[k]}:{k2}" for k in confirmed
                            for k2 in range(len(slices.get(pages[k]) or [])))
        set_distances(states, goal_states)
        d0 = states.get(f"g{pages[start_key]}:0", {}).get("distance")
        if d0 is None:
            classes = [classify(k, site, pids) for k in confirmed]
            cls, detail = min(classes, key=lambda c: CLASS_ORDER.index(c[0])
                              if c[0] in CLASS_ORDER else len(CLASS_ORDER))
            why[cls] += 1
            count("goal unreachable from the start page", r,
                  f"goal {'; '.join(k[:90] for k in confirmed)} -> {cls} ({detail})")
            continue
        if d0 > a.max_start_distance:
            count(f"start_distance {d0} over the cap {a.max_start_distance}", r,
                  f"distance {d0}")
            continue
        if oracle_walk(dict(states=states, goal_states=goal_states),
                       f"g{pages[start_key]}:0", d0) is None:
            count("oracle cannot reach the goal (no topmost reducing box)", r, f"distance {d0}")
            continue
        count("kept (episode builds)", r, f"distance {d0}")

    print(f"diagnose over {len(recs)} picked tasks (read-only; drop reasons mirror build)")
    for reason in order:
        print(f"{drops[reason]:4d}  {reason}")
    if why:
        print("\nwhy unreachable (headline class per task, most-fixable first):")
        for c in CLASS_ORDER + [c for c in why if c not in CLASS_ORDER]:
            if why.get(c):
                print(f"{why[c]:4d}  {c}")
    if judged_n:
        print(f"\nunconfirmed tasks: {dict(unconf_kinds)}; pages judged per task "
              f"min {min(judged_n)} / mean {sum(judged_n) / len(judged_n):.1f} / max {max(judged_n)}")
        print("top judge 'why' strings on complete=false rows of unconfirmed tasks (top 10):")
        for w, n in false_whys.most_common(10):
            print(f"{n:4d}  {w}")
    for reason in order:
        if not ex[reason]:
            continue
        print(f"\n-- {reason} ({drops[reason]}); {len(ex[reason])} examples of {a.examples}")
        for r, extra in ex[reason]:
            print(f"   {r['task_id']} [{r.get('kind', 'page')}] {r['task'][:110]}")
            print(f"      start {r['start_url'][:110]}")
            if extra:
                print(f"      {extra}")


def cmd_oracle(a):
    path = os.path.join(a.out, "episodes.jsonl")
    eps = load_jsonl(path)
    if not eps:
        sys.exit(f"no episodes in {path}; run `build --go` first")
    TURN_SLACK[0] = 0
    bad = 0
    for ep in eps:
        cap = int(ep.get("max_turns") or 0) + TURN_SLACK[0]
        ok = oracle_walk(ep, ep["start_state"], cap) is not None
        bad += not ok
        print(f"{ep['episode_id']}: dist {ep['start_distance']} "
              f"{'ok' if ok else 'ORACLE FAIL'} within max_turns {cap}")
    print(f"ORACLE {'OK' if not bad else 'FAILED'}: {len(eps) - bad}/{len(eps)} "
          f"episodes reach the goal")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("pick", "capture", "judge", "build", "oracle", "diagnose"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--go", action="store_true", help="write picked.jsonl / spend credits / "
                                                      "call the judge / write the export")
    ap.add_argument("--source", default=SOURCE, help="pick: the Molmo 2 RL tasks parquet")
    ap.add_argument("--export-x", default=EXPORT_X, help="pick: the existing export folder "
                                                         "(train/test exclusions)")
    ap.add_argument("--live", default=LIVE, help="pick: the live_env folder of the TSV sets")
    ap.add_argument("--n", type=int, default=200, help="pick: how many tasks to draw")
    ap.add_argument("--max-per-site", type=int, default=2, help="pick: tasks per site")
    ap.add_argument("--info-frac", type=float, default=0.2,
                    help="pick: fraction of the draw reserved for kind=info tasks")
    ap.add_argument("--seed", type=int, default=7, help="pick: the shuffle seed")
    ap.add_argument("--force", action="store_true", help="pick: overwrite picked.jsonl")
    ap.add_argument("--max-credits", type=int, default=2500, help="capture: ~1 credit per page")
    ap.add_argument("--parallel", type=int, default=4, help="capture: concurrent page requests")
    ap.add_argument("--depth", type=int, default=2, help="capture: side waves past the start page")
    ap.add_argument("--w1", type=int, default=6, help="capture: wave-1 sides per task")
    ap.add_argument("--w2", type=int, default=4, help="capture: wave-2 sides per task")
    ap.add_argument("--w3", type=int, default=0, help="capture: wave-3 sides per task (--depth 3)")
    ap.add_argument("--workers", type=int, default=6, help="judge: concurrent calls")
    ap.add_argument("--max-calls", type=int, default=0, help="judge: cut after N calls (0 = all)")
    ap.add_argument("--slices", type=int, default=3, help="judge: screenshots per page")
    ap.add_argument("--max-start-distance", type=int, default=4, help="build: distance cap")
    ap.add_argument("--turn-slack", type=int, default=0,
                    help="build: max_turns = start_distance + slack")
    ap.add_argument("--export-dir", default="", help="build: export folder (default <out>/export)")
    ap.add_argument("--examples", type=int, default=5,
                    help="diagnose: example tasks printed per drop reason")
    a = ap.parse_args()
    a.out = os.path.abspath(os.path.expanduser(a.out))
    if not a.export_dir:
        a.export_dir = os.path.join(a.out, "export")
    dict(pick=cmd_pick, capture=cmd_capture, judge=cmd_judge, build=cmd_build,
         oracle=cmd_oracle, diagnose=cmd_diagnose)[a.cmd](a)


if __name__ == "__main__":
    main()
