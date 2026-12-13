"""Targeted Molmo 2 capture: find each unresolved task's goal page BEFORE paying to scrape it.

Per task (page/info tasks whose start page is captured but no goal page was confirmed):
  1. Firecrawl /v2/map with `search` = the task (1 credit per call): site URLs ranked by relevance, with titles.
  2. Ember reads the task + that list and names at most 2 candidate goal pages (free), or says none/unsure.
  3. Only confident candidates are scraped (1 credit each, raw/ cache, same capture as molmo2_graph).
Then (free) `capture --go --max-credits 0` re-reads the cache into the graph, `judge --go` judges the new pages,
`build --go --turn-slack 2` builds. Goals that are confirmed but not linked from a captured page are handled by
the `parents` subcommand: the URL-path ancestors of the goal (cheapest chain start -> /a -> /a/b -> goal).

Hard budget: --max-credits is checked before EVERY paid call; credits are read from the account before/after.
Dry run by default (prints the plan; map results needing credits are NOT fetched without --go).

  python3 targeted.py plan   --out DIR [--n 10] [--seed 1]            # which tasks (free)
  python3 targeted.py run    --out DIR --ids a,b --max-credits 40 [--go]
  python3 targeted.py parents --out DIR --ids a,b --max-credits 30 [--go]
"""
import argparse, json, os, random, re, sys, time
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import molmo2_graph as M

T = "targeted"


def paths(out):
    d = os.path.join(out, T)
    os.makedirs(d, exist_ok=True)
    return d


def load(out):
    picked = {r["task_id"]: r for r in M.load_picked(out)}
    judged = [r for r in M.load_jsonl(os.path.join(out, "goal_judge.jsonl"))]
    confirmed = {r["sample_id"] for r in judged if r.get("complete") is True}
    starts = set()
    for r in M.load_jsonl(os.path.join(out, "captured.jsonl")):
        k = M.norm_key(r.get("key") or "")
        if k:
            starts.add(M.host_of_key(k))
    return picked, confirmed, starts


def unresolved(out):
    picked, confirmed, hosts = load(out)
    return [t for t in picked.values() if t["task_id"] not in confirmed
            and M.host_of_key(M.tnorm(t["start_url"])) in hosts]


class Budget:
    def __init__(self, cap, go):
        self.cap, self.go, self.spent = cap, go, 0.0
        self.c0 = M.fc_credits() if go else None

    def ok(self, n=1):
        return self.spent + n <= self.cap

    def refresh(self):
        if self.go:
            self.spent = self.c0 - M.fc_credits()
        return self.spent


def cmd_plan(a):
    U = unresolved(a.out)
    random.Random(a.seed).shuffle(U)
    print(f"{len(U)} unresolved tasks with a captured start page; kinds:",
          {k: sum(1 for t in U if t.get('kind') == k) for k in ('page', 'info')})
    for t in U[: a.n]:
        print(t["task_id"], t.get("kind"), t["start_url"], "|", t["task"][:110])


def map_site(t, d, budget):
    p = os.path.join(d, "map_" + t["task_id"].replace("/", "_") + ".json")
    if os.path.exists(p):
        return json.load(open(p)), 0
    if not budget.ok(1):
        return None, 0
    q = re.sub(r"\s+", " ", t["task"])[:200]
    r = M.fc_api("/v2/map", dict(url=t["start_url"], search=q, limit=80))
    json.dump(r, open(p, "w"))
    return r, 1


def links_of(r):
    out = []
    for l in (r or {}).get("links") or []:
        if isinstance(l, str):
            out.append(dict(url=l, title="", description=""))
        elif isinstance(l, dict) and l.get("url"):
            out.append(dict(url=l["url"], title=l.get("title") or "", description=(l.get("description") or "")[:160]))
    return out


PICK = """You help build a web-navigation training set. A person was asked:
TASK: {task}
(kind: {kind}. For 'page' the goal is reaching the page the task asks for; for 'info' it is the page that shows the answer.)
Start page: {start}
Below are pages of that site (url | title | description) ranked by a search for the task. Pick at most 2 pages that a
person would stop on for this task. Be strict: pick only if the title/url clearly matches the task (a specific
article, product, category or section page). If none clearly matches, say so. Reply ONLY with JSON:
{{"candidates": [{{"url": "...", "why": "<12 words"}}], "confident": true|false}}

PAGES:
{pages}
"""


def pick(t, links, key):
    txt = "\n".join(f"{i}. {l['url']} | {l['title'][:90]} | {l['description'][:110]}" for i, l in enumerate(links[:70]))
    resp, err = M.meta_call(key, PICK.format(task=t["task"], kind=t.get("kind"), start=t["start_url"], pages=txt), [])
    if not resp:
        return None, err
    s = resp["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", s, flags=re.S)
    try:
        out = json.loads(m.group(0))
    except Exception:
        return None, "unparsed"
    start = M.tnorm(t["start_url"])
    out["candidates"] = [c for c in (out.get("candidates") or []) if isinstance(c, dict)
                         and str(c.get("url", "")).startswith("http") and M.tnorm(c["url"]) != start]
    out["confident"] = bool(out.get("confident")) and bool(out["candidates"])  # no candidate = nothing to buy
    return out, None


def append_captured(out, url):
    k = M.tnorm(url)
    with open(os.path.join(out, "captured.jsonl"), "a") as f:
        f.write(json.dumps(dict(key=k, url=url)) + "\n")
    return k


def fetch_paid(url, out, budget):
    """One scrape (1 credit). Never twice (raw cache). Returns (ok, boxes, credits)."""
    if not budget.ok(1):
        return False, 0, 0
    data, js, full, cr = M.fc_fetch(url, out)
    return bool(js.get("els")), len(js.get("els") or []), cr


def cmd_run(a):
    d = paths(a.out)
    picked, confirmed, _ = load(a.out)
    ids = [x for x in a.ids.split(",") if x]
    key = open(os.path.expanduser("~/.config/meta/key")).read().strip()
    budget = Budget(a.max_credits, a.go)
    log = open(os.path.join(d, "run.jsonl"), "a")
    for tid in ids:
        t = picked[tid]
        if not a.go:
            print(f"[dry] {tid}: would map {t['start_url']} (1 credit), pick with Ember, scrape <=2 pages")
            continue
        r, c = map_site(t, d, budget)
        if r is None:
            print("budget exhausted before", tid); break
        budget.spent += c
        links = links_of(r)
        res, err = pick(t, links, key) if links else (None, "empty map")
        rec = dict(task_id=tid, n_links=len(links), pick=res, err=err, fetched=[])
        if res and res.get("confident") and not a.no_fetch:
            for cnd in (res.get("candidates") or [])[:2]:
                u = cnd.get("url") or ""
                if not u.startswith("http") or urlsplit(u).netloc.lower().removeprefix("www.").split(":")[0] != \
                        urlsplit(t["start_url"]).netloc.lower().removeprefix("www.").split(":")[0]:
                    continue  # same host only
                ok, boxes, cr = fetch_paid(u, a.out, budget)
                budget.spent += cr
                if ok:
                    append_captured(a.out, u)
                rec["fetched"].append(dict(url=u, ok=ok, boxes=boxes, credits=cr))
        budget.refresh()
        rec["spent_total"] = round(budget.spent, 1)
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(tid, "links", len(links), "| confident", bool(res and res.get("confident")),
              "| fetched", [f["url"][-50:] for f in rec["fetched"]], "| spent", rec["spent_total"], flush=True)
    print(f"total spent {budget.refresh():.0f} credits of cap {a.max_credits}")


def ancestors(url):
    p = urlsplit(url)
    segs = [s for s in p.path.split("/") if s]
    return [f"{p.scheme}://{p.netloc}/" + "/".join(segs[:i]) for i in range(1, len(segs))]


def cmd_parents(a):
    picked, _, _ = load(a.out)
    budget = Budget(a.max_credits, a.go)
    have = {M.tnorm(r["url"]) for r in M.load_jsonl(os.path.join(a.out, "captured.jsonl")) if r.get("url")}
    n = 0
    for tid in [x for x in a.ids.split(",") if x]:
        goals = [json.loads(l) for l in open(os.path.join(a.out, T, "run.jsonl"))
                 if json.loads(l)["task_id"] == tid]
        for rec in goals:
            for f in rec["fetched"]:
                for anc in ancestors(f["url"]):
                    if M.tnorm(anc) in have:
                        continue
                    print(("[dry] " if not a.go else "") + f"{tid}: parent {anc}")
                    if a.go and budget.ok(1):
                        ok, boxes, cr = fetch_paid(anc, a.out, budget)
                        budget.spent += cr
                        if ok:
                            append_captured(a.out, anc); have.add(M.tnorm(anc)); n += 1
    print(f"parents fetched {n}; spent {budget.refresh():.0f} of cap {a.max_credits}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "run", "parents"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ids", default="")
    ap.add_argument("--max-credits", type=int, default=0)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--no-fetch", action="store_true", help="run: map + pick only, no scraping")
    a = ap.parse_args()
    {"plan": cmd_plan, "run": cmd_run, "parents": cmd_parents}[a.cmd](a)


if __name__ == "__main__":
    main()
