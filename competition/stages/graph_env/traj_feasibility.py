"""Which recorded MolmoWeb human trajectories could be replayed on a captured page graph, where a state is a URL and its
scroll position (text scan only; no screenshots, no network). A step is carried when the graph can hold its effect:
  link      a click after which the address is different            scroll    the address is the same
  goto      an address typed                                          back      browser back/forward
  submit    typing (after an optional click on the field, with an optional Enter) after which the address is different:
            it can become an edge "type this at that box -> that page"
  answer    the closing message(s)
Anything else (a click or key that changes the page but not its address: menus, filters, dialogs, date pickers, typing
without a new address, drag) is not carried. A trajectory is replayable when every step is carried.
  python traj_feasibility.py <molmo-data dir> [--out file.jsonl]"""
import collections, glob, gzip, json, os, sys
from urllib.parse import urlsplit

EVAL = {"github.com", "amazon.com", "arxiv.org"}  # sites of the graded screens: never a training environment
DEV = {"huggingface.co", "allrecipes.com", "coursera.org", "popularmechanics.com"}


def norm(url):
    """Address without fragment and trailing slash."""
    p = urlsplit(url or "")
    return f"{p.netloc.lower().removeprefix('www.')}{p.path.rstrip('/')}?{p.query}"


def carry(steps):
    """(kinds per carried unit, name of the first step that is not carried or None, addresses seen)."""
    kinds, urls, i, n = [], [], 0, len(steps)
    after = lambda j: norm(steps[j + 1]["url"]) if j + 1 < n else None
    while i < n:
        s = steps[i]
        name, here = s["name"], norm(s["url"])
        urls.append(here)
        if name == "send_msg_to_user":
            kinds.append("answer"); i += 1; continue
        if name in ("scroll", "scroll_at") and after(i) in (here, None):
            kinds.append("scroll"); i += 1; continue
        if name in ("goto", "browser_nav"):
            kinds.append("goto" if name == "goto" else "back"); i += 1; continue
        # typing, possibly after the click that focused the field and before Enter
        j = i
        if name == "click" and after(i) == here and j + 1 < n and steps[j + 1]["name"] == "keyboard_type":
            j += 1
        if steps[j]["name"] == "keyboard_type":
            k = j
            if k + 1 < n and steps[k + 1]["name"] == "keyboard_press" and str(steps[k + 1]["params"].get("key", "")).lower() == "enter":
                k += 1
            if after(k) not in (here, None):
                kinds.append("submit"); i = k + 1; continue
            return kinds, "typing without a new address", urls
        if name == "click":
            if after(i) not in (here, None):
                kinds.append("link"); i += 1; continue
            return kinds, "click that keeps the address", urls
        return kinds, f"{name} " + ("that keeps the address" if after(i) == here else "otherwise"), urls
    return kinds, None, urls


def main():
    root = sys.argv[1]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    total, whole, why, hosts, kinds_all, rows = 0, 0, collections.Counter(), collections.defaultdict(lambda: [0, 0, set()]), collections.Counter(), []
    for path in sorted(glob.glob(os.path.join(root, "text", "shard-*.jsonl.gz"))):
        with gzip.open(path, "rt") as f:
            for line in f:
                t = json.loads(line)
                if not t["steps"]:
                    continue
                total += 1
                top = max(t["hosts"], key=lambda h: h[1])[0].removeprefix("www.") if t["hosts"] else ""
                kinds, stop, urls = carry(t["steps"])
                hosts[top][0] += 1
                if stop:
                    why[stop] += 1
                    continue
                whole += 1
                hosts[top][1] += 1
                moves = [k for k in kinds if k != "answer"]
                kinds_all.update(moves)
                hosts[top][2].update(urls)
                rows.append(dict(sample_id=t["sample_id"], host=top, instruction=t["instruction"], kinds=kinds,
                                 urls=sorted(set(urls)), shard=t["shard"], row_group=t["row_group"], row=t["row"]))
    print(f"trajectories {total}; replayable start to end {whole} ({whole / total:.1%})")
    print("first step not carried:", why.most_common(8))
    real = [r for r in rows if {"link", "submit"} & set(r["kinds"])]
    print(f"replayable with at least one link click or submission: {len(real)}; moves in replayable ones: {dict(kinds_all)}")
    good = collections.defaultdict(list)
    for r in real:
        good[r["host"]].append(r)
    print(f"{'site':32} {'all':>5} {'replayable+moves':>16} {'with submit':>11} {'distinct addresses':>18}  role")
    for h, rs in sorted(good.items(), key=lambda kv: -len(kv[1]))[:25]:
        addresses = len({u for r in rs for u in r["urls"]})
        role = "EVAL (excluded)" if h in EVAL else "dev" if h in DEV else ""
        print(f"{h[:32]:32} {hosts[h][0]:5} {len(rs):16} {sum('submit' in r['kinds'] for r in rs):11} {addresses:18}  {role}")
    train = [r for r in real if r["host"] not in EVAL | DEV]
    print(f"outside eval and dev sites: {len(train)} trajectories on {len({r['host'] for r in train})} sites, "
          f"{len({u for r in train for u in r['urls']})} distinct addresses")
    if out:
        with open(out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in real)


if __name__ == "__main__":
    main()
