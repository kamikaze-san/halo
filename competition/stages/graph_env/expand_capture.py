"""Expand the capture around the pages a task actually starts on, so a start page stops being a dead end.

The problem, measured on the 20 zero-score episodes (data/zero_diagnose.jsonl + data/zero20_episodes.jsonl):
11,902 captured boxes on their start pages, 10,948 with `next_state: null`. 386 of 451 first clicks landed on a
captured box, but a box only moves if the page behind its `href` was captured, and `capture` fetched at most
`--max-side 8` links per task (ranked by task-word overlap, same site only) plus the recordings' own path
addresses. Everything else on the page is a dead control.

What the code says about the three questions (all verified by reading, this turn):

  (a) The destination lives on the box itself, in graph.json: `states["<pid>:<k>"].boxes[i]["href"]`, already
      normalised by `firecrawl_capture.norm` (molmo_capture.slice_page keeps it). It is turned into
      `next_state` only later, in `whole_task.build_graph_task.emit`, and only for
      `ctx.key_of(ctx.resolve(href)) in want`, i.e. for pages that were captured. The built episodes
      (episodes.jsonl) no longer carry `href` -- so this script reads graph.json, not the episodes, for URLs.
  (b) A link gets a target today only if its page is one of: the recordings' distinct path addresses, or one of
      the `--max-side 8` per task that the side ranking picked (same site, `BANNED_SIDE` filtered, measured from
      the *path* pages only). There is no depth crawl in the scale pipeline, so a start page's nav bar is worth
      ~8 edges at most -- hence ~8% of boxes moving.
  (c) A newly captured page becomes reachable with no builder change: `capture` adds it to `graph.json["pages"]`
      and `graph.json["states"]` (via `molmo_capture.slice_page`) and to `pages_meta.json` as
      `kind="side"` with `sid` (task) and `src` (the page it hangs off). `whole_task.site_pages` then includes
      every captured page of the task's site, `emit` resolves the start page's href to it and writes
      `next_state: g<pid>:0`, and the page's own boxes become a state with its own edges. `goal_judge.py`
      judges every captured page of the site and is resume-safe per (sample_id, page), so a rerun adds only the
      new pages as goal candidates.

What this script does: picks up to --per-task (default 15) new same-site URLs per task, in this order --
  1. the hrefs of the boxes the model actually clicked in the start state (zero_diagnose clusters: x,y are pixel
     centres in the start state's screenshot; mapped to the smallest box containing the point),
  2. the start page's top-level navigation links (tag A, href http, centre in the top ~160 px or 20% of the
     slice, text 1..40 chars),
  3. the remaining links of the start page's other scroll slices, in slice order,
skipping login/cart/privacy/terms/cookie/social/mailto/tel, file downloads, adult/pirate hosts, pages already
captured, and query-string duplicates that differ only in tracking parameters. It writes
`<out>/whole_task/extra_pages.jsonl` ({"key","url","src","sid","why","task"}) and prints the per-task list with
the credit estimate (1 credit per page not already under raw/, 2 concurrent, ~12 pages/minute).

Capture and build are unchanged except one addition to `whole_scale.py capture`: `--extra FILE` (see the patch
note in this turn's report) which merges the list into its side pages and fetches those first.

  python3 -I expand_capture.py --out DIR --from-zero-diagnose [--per-task 15] [--diagnose F] [--episodes F]
  python3 -I expand_capture.py --out DIR --samples ids.txt          # one sample_id per line or jsonl
  python3 -I expand_capture.py --out DIR --from-zero-diagnose --report     # before/after box counts

Not verified from here: that Firecrawl returns the same `els` for a fresh URL as for the trial's captures (it
did for every page in pages_meta), and how many of the picked URLs a site will serve without a consent wall --
the dry run is the place to look, and `capture` skips a refused host for the rest of its run.
"""
import argparse
import collections
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.expanduser("~/Downloads/halo-work/halo-private"),
           os.path.join(_REPO, "gemini", "scratch"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import whole_task as WT  # noqa: E402  (BANNED_SIDE only: one ban list, not two)
import whole_trial as wt  # noqa: E402  (tnorm = the address key the builder and capture use, host_of_key)

DEFAULT_OUT = os.path.expanduser("~/Downloads/halo-data/whole_scale")  # whole_scale.DEFAULT_OUT
PAGES_PER_MIN = 12.0  # 2 concurrent, measured on the trial's capture
SKIP = re.compile(
    r"(log-?in|sign-?in|sign-?up|register|password|account|cart|basket|checkout|wishlist|orders?|"
    r"privacy|terms|conditions|cookie|consent|newsletter|subscribe|unsubscribe|contact|sitemap|"
    r"accessibility|advertise|careers?|jobs|gift-?card|store-?locator|help|support|faq|feedback|"
    r"mailto:|tel:|javascript:|do ?not ?sell)", re.I)
ADULT = re.compile(r"(porn|xxx|nsfw|escort|viagra|cialis|onlyfans|webcam|torrent|1337x|"
                   r"thepiratebay|putlocker|soap2day|fmovies)", re.I)
ASSET = re.compile(r"\.(pdf|zip|rar|7z|dmg|exe|msi|apk|docx?|xlsx?|pptx?|csv|iso|mp3|mp4|m4a|avi|mkv|"
                   r"mov|wav|jpe?g|png|gif|svg|webp|ico)($|[?#])", re.I)
TRACK = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid",
         "yclid", "msclkid", "igshid", "mc_cid", "mc_eid", "ref", "ref_src", "source"}


def load_jsonl(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def host_of(key):
    return key.split("/")[0].split("?")[0].lower()


def dedupe_key(key):
    """The address key without tracking parameters: '?utm_source=x' collapses, '?id=7' does not."""
    head, _, rest = key.partition("?")
    keep = [p for p in rest.split("&") if p and p.split("=", 1)[0].lower() not in TRACK]
    return head + ("?" + "&".join(sorted(keep)) if keep else "")


def same_site(url, site):
    """goal_judge's own rule: the page's host is the site or a subdomain of it."""
    h = host_of(wt.tnorm(url))
    return bool(site) and (h == site or h.endswith("." + site))


def slices_of(graph, pid):
    out = collections.defaultdict(dict)
    for sid, st in graph["states"].items():
        p, _, k = sid.rpartition(":")
        if p.isdigit() and int(p) == pid:
            out[pid][int(k)] = st
    return [out[pid][k] for k in sorted(out[pid])]


def tasks_to_expand(args, out, pages=None):
    """One row per task: episode id, sample id, site, start state, start page key."""
    eps = []
    for path in (args.episodes, os.path.join(out, "whole_task", "episodes.jsonl"),
                 os.path.join(_REPO, "data", "zero20_episodes.jsonl")):
        if path and os.path.exists(path):
            eps = [e for e in load_jsonl(path) if e.get("states")]
            break
    if not eps:
        sys.exit("no episodes file; pass --episodes (episodes.jsonl or data/zero20_episodes.jsonl)")
    want_ids, want_tasks = set(), []  # (host, task prefix): the stable key across rebuilds
    if args.samples:
        rows = (load_jsonl(args.samples) if args.samples.endswith((".jsonl", ".json"))
                else ({"sample_id": x.strip()} for x in open(args.samples) if x.strip()))
        for row in rows:
            want_ids.add(str(row.get("sample_id") or row.get("id") or ""))
    elif args.from_zero_diagnose:
        for row in load_jsonl(args.diagnose):
            want_ids.add(str(row.get("id") or ""))
            # episode ids are assigned by index in each build, so a diagnose row from an older build will not
            # match one; (host, first 40 chars of the task) does match, the task text comes from the recording
            want_tasks.append(((row.get("host") or "").lower(), str(row.get("task") or "")[:40]))
    rows, seen_pairs = [], set()
    for ep in eps:
        eid, sid = ep.get("episode_id", ""), ep.get("sample_id", "")
        host, text = (ep.get("host") or "").lower(), ep.get("task") or ""
        pair = (host, text[:40])
        hit = not (want_ids or want_tasks) or eid in want_ids or sid in want_ids or pair in want_tasks
        if not hit:
            continue
        seen_pairs.add(pair)
        start = str(ep.get("start_state") or "")
        start_url = (ep.get("states") or {}).get(start, {}).get("url") or ""
        pid = (pages or {}).get(start_url)  # the page id is the only thing that identifies the start page
        if pid is None:  # older builds: "g560:0"; the chain family starts on "r7:3", whose url is the way in
            pid = int(re.sub(r"\D", "", start.split(":")[0]) or -1) if start.startswith("g") else -1
        if ":" not in start or pid is None or pid < 0:
            print(f"warning: {eid or sid[:12]}: cannot resolve start page {start} ({start_url[:60]})")
            continue
        rows.append(dict(eid=eid, sid=sid, host=host, site=(ep.get("site") or "").lower(),
                         start_state=start, start_pid=pid, task=text))
    if not rows:
        sys.exit("no task matched --samples/--from-zero-diagnose; check the ids against the episodes file")
    lost = [t for t in want_tasks if t not in seen_pairs]
    if lost:
        print(f"warning: {len(lost)} of {len(want_tasks)} requested tasks are not in the episodes file "
              f"(first: {lost[0][0]} {lost[0][1][:50]!r})")
    return rows


def pick_for(task, graph, pages, clusters, per_task):
    """Up to per_task (url, key, why) rows for one task, priority: clicked box, nav, other slices."""
    pid = task["start_pid"]
    sl = slices_of(graph, pid)
    if not sl:
        return [], "start page has no captured state"
    start_key = sl[0]["url"]
    site = task["site"] or host_of(start_key)
    chosen, keys, reasons = [], set(), collections.Counter()

    def offer(url, why, text=""):
        if len(chosen) >= per_task or not isinstance(url, str) or not url.startswith("http"):
            return
        blurb = f"{url} {text}"
        if SKIP.search(blurb) or ADULT.search(url) or ASSET.search(url) or not same_site(url, site):
            return
        key = wt.tnorm(url.split("#", 1)[0])
        if key in pages or key in keys or key == start_key:
            return
        dk = dedupe_key(key)
        if any(dedupe_key(k) == dk for k in keys):
            return
        keys.add(key)
        chosen.append(dict(key=key, url=url.split("#", 1)[0], src=start_key, sid=task["sid"], why=why,
                           task=task["eid"]))
        reasons[why] += 1

    def hit(boxes, x, y):
        hits = [b for b in boxes if b["x"] <= x <= b["x"] + b["w"] and b["y"] <= y <= b["y"] + b["h"]]
        return min(hits, key=lambda b: b["w"] * b["h"]) if hits else None

    for cl in clusters:  # 1. what the model clicked
        if cl.get("x") is None or cl.get("y") is None:
            continue
        box = hit(sl[0].get("boxes") or [], cl["x"], cl["y"])
        if box is not None and (box.get("href") or "").startswith("http"):
            offer(box["href"], "clicked", box.get("text") or "")
    for st in sl[:1]:  # 2. top-level navigation of the first slice
        edge = max(160, int(0.2 * int(st.get("height") or 1080)))
        for b in sorted(st.get("boxes") or [], key=lambda b: (b["y"], b["x"])):
            mid = b["y"] + b["h"] / 2.0
            text = (b.get("text") or "").strip()
            if (b.get("tag") or "").upper() == "A" and mid <= edge and 1 <= len(text) <= 40:
                offer(b.get("href"), "nav", text)
    for st in sl[1:]:  # 3. the rest of the page
        for b in sorted(st.get("boxes") or [], key=lambda b: (b["y"], b["x"])):
            if (b.get("tag") or "").upper() == "A":
                offer(b.get("href"), "slice", (b.get("text") or "").strip())
    return chosen, dict(reasons)


def report(out, tasks, rows, graph, pages, episodes_path):
    """Boxes with/without a destination on each task's start page: now, and against the saved snapshot."""
    snap_path = os.path.join(out, "whole_task", "expand_before.json")
    snap = json.load(open(snap_path)) if os.path.exists(snap_path) else {}
    eps = [e for e in load_jsonl(episodes_path)] if os.path.exists(episodes_path) else []
    by_sid = collections.defaultdict(list)
    for ep in eps:
        by_sid[ep.get("sample_id")].append(ep)
    chosen_by_sid = collections.defaultdict(list)
    for row in rows:
        chosen_by_sid[row["sid"]].append(row["key"])
    for t in tasks:
        sl = slices_of(graph, t["start_pid"])
        start_key = sl[0]["url"] if sl else ""
        states = [st for ep in by_sid.get(t["sid"], []) for st in ep["states"].values()
                  if st.get("url") == start_key]
        if states:  # authoritative: the built episode's own next_state
            boxes = sum(len(st.get("boxes") or []) for st in states)
            with_next = sum(1 for st in states for b in st.get("boxes") or [] if b.get("next_state"))
            targets = {b["next_state"] for st in states for b in st.get("boxes") or [] if b.get("next_state")}
        else:  # before the build: resolve hrefs the way emit will
            bags = [b for st in sl if st.get("url") == start_key for b in st.get("boxes") or []]
            boxes = len(bags)
            with_next = sum(1 for b in bags if (b.get("href") or "").startswith("http")
                            and wt.tnorm(b["href"].split("#", 1)[0]) in pages)
            targets = {wt.tnorm(b["href"].split("#", 1)[0]) for b in bags
                       if (b.get("href") or "").startswith("http")
                       and wt.tnorm(b["href"].split("#", 1)[0]) in pages}
        mine = chosen_by_sid.get(t["sid"], [])
        captured = [k for k in mine if k in pages]
        ep_list = by_sid.get(t["sid"], [])
        state_of = {st.get("url"): sid for ep in ep_list for sid, st in ep["states"].items()}
        all_targets = {b["next_state"] for ep in ep_list for st in ep["states"].values()
                       for b in st.get("boxes") or [] if b.get("next_state")}
        as_states = [k for k in mine if k in state_of]
        reachable = [k for k in as_states if state_of[k] in all_targets]
        print(f"{t['eid']:9s} {t['site'][:26]:26s} start {start_key[:52]:52s} "
              f"boxes {boxes:4d} moving {with_next:4d} targets {len(targets):3d} "
              f"| chosen {len(mine):2d} captured {len(captured):2d} states {len(as_states):2d} "
              f"reachable {len(reachable):2d}")
        if mine and not as_states:  # sides are kept only when a click leads back to the path (fixpoint)
            print("          none of the chosen pages became a state: their only boxes resolve to the start "
                  "page, or nowhere -- the way-back rule dropped them")
        elif as_states and not reachable:
            print("          states exist but no box points at them: nothing on the task's pages links there")
        before = snap.get(t["sid"])
        if before:
            print(f"          before: boxes {before['boxes']:4d} moving {before['moving']:4d} "
                  f"targets {before['targets']:3d}  ->  after: moving {with_next:4d} "
                  f"(+{with_next - before['moving']})")
        elif not states:
            print("          no episodes.jsonl yet: counts are the href-resolves-to-a-captured-page estimate; "
                  "rerun after `whole_task.py build` for the authoritative numbers")


def snapshot(out, tasks, graph, pages, episodes_path):
    """Baseline box counts, written once so --report can show before/after."""
    path = os.path.join(out, "whole_task", "expand_before.json")
    if os.path.exists(path):
        return
    eps = [e for e in load_jsonl(episodes_path)] if os.path.exists(episodes_path) else []
    by_sid = collections.defaultdict(list)
    for ep in eps:
        by_sid[ep.get("sample_id")].append(ep)
    base = {}
    for t in tasks:
        sl = slices_of(graph, t["start_pid"])
        start_key = sl[0]["url"] if sl else ""
        states = [st for ep in by_sid.get(t["sid"], []) for st in ep["states"].values()
                  if st.get("url") == start_key]
        boxes = [b for st in states for b in st.get("boxes") or []]
        base[t["sid"]] = dict(start=start_key, boxes=len(boxes),
                              moving=sum(1 for b in boxes if b.get("next_state")),
                              targets=len({b["next_state"] for b in boxes if b.get("next_state")}))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(base, open(path, "w"), indent=1)
    print(f"wrote baseline {path} (before the expansion)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=DEFAULT_OUT, help="the whole_scale folder (graph.json, pages_meta.json)")
    ap.add_argument("--samples", default="", help="file of sample ids (one per line or jsonl)")
    ap.add_argument("--from-zero-diagnose", action="store_true", help="use the ids in --diagnose")
    ap.add_argument("--diagnose", default=os.path.join(_REPO, "data", "zero_diagnose.jsonl"))
    ap.add_argument("--episodes", default="", help="episodes.jsonl or data/zero20_episodes.jsonl")
    ap.add_argument("--per-task", type=int, default=15)
    ap.add_argument("--report", action="store_true", help="print boxes with/without destination, before/after")
    ap.add_argument("--no-write", action="store_true", help="print only; do not write extra_pages.jsonl")
    a = ap.parse_args(argv)
    if not a.report and not a.samples and not a.from_zero_diagnose:
        sys.exit("nothing selected: pass --samples FILE or --from-zero-diagnose (never expand all tasks by "
                 "accident: that is one credit per page across every task)")
    if a.from_zero_diagnose and not os.path.exists(a.diagnose):
        sys.exit(f"no {a.diagnose}; pass --diagnose FILE or use --samples")

    out = os.path.abspath(os.path.expanduser(a.out))
    graph_path = os.path.join(out, "graph.json")
    if not os.path.exists(graph_path):
        sys.exit(f"no {graph_path}; run whole_scale.py capture --go first")
    graph = json.load(open(graph_path))
    pages = graph["pages"]  # address key -> pid
    eps_path = a.episodes or next((p for p in (os.path.join(out, "whole_task", "episodes.jsonl"),
                                               os.path.join(_REPO, "data", "zero20_episodes.jsonl"))
                                   if os.path.exists(p)), "")
    tasks = tasks_to_expand(a, out, pages)

    if a.report:
        pick_path = os.path.join(out, "whole_task", "extra_pages.jsonl")
        rows = [r for r in load_jsonl(pick_path)] if os.path.exists(pick_path) else []
        print(f"{len(tasks)} tasks, {len(rows)} chosen pages from {pick_path or 'none'}")
        report(out, tasks, rows, graph, pages, eps_path)
        return

    clusters = {}
    if a.from_zero_diagnose and os.path.exists(a.diagnose):
        for row in load_jsonl(a.diagnose):
            cl = row.get("clusters") or []
            clusters[str(row.get("id"))] = cl
            clusters[((row.get("host") or "").lower(), str(row.get("task") or "")[:40])] = cl
    rows, total_free, skipped, dup = [], 0, 0, 0
    picked = {}  # key -> task: a page is picked once; two episodes of one sample often start on the same page
    for t in tasks:
        cl = clusters.get(t["eid"]) or clusters.get((t["host"], t["task"][:40])) or []
        chosen, why = pick_for(t, graph, pages, cl, a.per_task)
        if isinstance(why, str):
            print(f"{t['eid']:9s} {t['site'][:26]:26s} SKIP: {why}")
            skipped += 1
            continue
        fresh = []
        for r in chosen:
            if r["key"] in picked:
                dup += 1
                continue
            picked[r["key"]] = t["eid"]
            fresh.append(r)
        chosen = fresh
        free = sum(1 for r in chosen if wt.cached_raw(out, r["url"]))
        total_free += free
        rows.extend(chosen)
        print(f"{t['eid']:9s} {t['site'][:26]:26s} {len(chosen):2d} urls "
              f"({why.get('clicked', 0)} clicked, {why.get('nav', 0)} nav, {why.get('slice', 0)} slice; "
              f"{free} already in raw/):")
        for r in chosen:
            print(f"    [{r['why']:7s}] {r['url'][:110]}")
    pay = len(rows) - total_free
    print(f"\n{len(rows)} pages for {len(tasks) - skipped} tasks: {pay} credits to spend "
          f"({total_free} already cached, {dup} duplicate picks dropped), "
          f"about {pay / PAGES_PER_MIN:.0f} min at 2 concurrent ({pay / (2 * PAGES_PER_MIN):.0f} min at 4)")
    print("run: whole_scale.py capture --go --extra " + os.path.join(out, "whole_task", "extra_pages.jsonl"))
    if a.no_write or not rows:
        return
    os.makedirs(os.path.join(out, "whole_task"), exist_ok=True)
    pick_path = os.path.join(out, "whole_task", "extra_pages.jsonl")
    with open(pick_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {pick_path} ({len(rows)} rows); pass the same file to every capture rerun (cached rows cost 0)")
    snapshot(out, tasks, graph, pages, eps_path)


if __name__ == "__main__":
    main()
