"""Do the links a recorded human clicked still exist on today's pages? Pilot for turning MolmoWeb tasks into page-graph
environments. Takes trajectories that need only scrolling and link clicks (traj_feasibility.py output), captures their
distinct addresses once through Firecrawl (saved under <out>/raw, never paid for twice; a refusal is recorded and left
alone), and checks for every recorded click whether the captured source page has a link leading to the recorded next
address.
  python replay_pilot.py <traj_replayable.jsonl> <molmo-data dir> <out dir> [--sites a.com,b.com] [--max-pages 70]"""
import argparse, collections, gzip, json, os, random, sys, urllib.error

import firecrawl_capture as fc
from traj_feasibility import DEV, EVAL, norm

SITES = "apple.com,bbc.com,espn.com,medlineplus.gov,cnbc.com,simplyrecipes.com,finance.yahoo.com,kfc.com"


def clicks(steps):
    """(source address, recorded next address) of every click that changed the address."""
    return [(s["url"], t["url"]) for s, t in zip(steps, steps[1:]) if s["name"] == "click" and norm(s["url"]) != norm(t["url"])]


def pick(rows, sites, max_pages):
    """Round robin over the sites until the addresses reach the cap; fixed order, so a rerun picks the same ones."""
    queues = {}
    for h in sites:
        own = [r for r in rows if r["host"] == h and "link" in r["kinds"] and not {"submit", "back"} & set(r["kinds"])
               and "goto" not in [k for k in r["kinds"] if k != "answer"][1:]]
        random.Random(0).shuffle(own)
        queues[h] = own
    chosen, pages = [], set()
    while any(queues.values()):
        for h in sites:
            if not queues[h]:
                continue
            r = queues[h].pop()
            if len(pages | set(r["urls"])) <= max_pages:
                chosen.append(r)
                pages |= set(r["urls"])
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows"); ap.add_argument("molmo"); ap.add_argument("out")
    ap.add_argument("--sites", default=SITES); ap.add_argument("--max-pages", type=int, default=70)
    a = ap.parse_args()
    sites = a.sites.split(",")
    assert not set(sites) & (EVAL | DEV), "graded and development sites are never training environments"
    chosen = pick([json.loads(x) for x in open(a.rows)], sites, a.max_pages)
    want, steps = {r["sample_id"] for r in chosen}, {}
    for shard in sorted({r["shard"] for r in chosen}):
        name = shard if isinstance(shard, str) else f"shard-{shard:05d}"
        with gzip.open(os.path.join(a.molmo, "text", os.path.basename(name).split(".")[0] + ".jsonl.gz"), "rt") as f:
            for line in f:
                t = json.loads(line)
                if t["sample_id"] in want:
                    steps[t["sample_id"]] = t["steps"]
    # the address as recorded (first occurrence per normalised form) of every page a click starts or ends on
    pages = {}
    for r in chosen:
        for src, dst in clicks(steps[r["sample_id"]]):
            pages.setdefault(norm(src), src)
            pages.setdefault(norm(dst), dst)
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    c0, got, failed = fc.credits(), {}, {}
    print(f"trajectories {len(chosen)}, distinct pages {len(pages)}, credits before {c0}", flush=True)
    for i, (key, url) in enumerate(pages.items()):
        try:
            data, js, full = fc.fetch(url, a.out)
            status = (data.get("metadata") or {}).get("statusCode")
            got[key] = dict(url=url, status=status, size=full.size, hrefs=[e["href"] for e in js["els"] if (e.get("href") or "").startswith("http")])
            print(f"[{i + 1}/{len(pages)}] {status} {url[:90]} full {full.size} links {len(got[key]['hrefs'])}", flush=True)
        except urllib.error.HTTPError as e:
            failed[key] = f"{e.code} {e.read().decode()[:120]}"
            print(f"[{i + 1}/{len(pages)}] refused {url[:90]} {failed[key]}", flush=True)
        except Exception as e:
            failed[key] = f"{type(e).__name__} {str(e)[:120]}"
            print(f"[{i + 1}/{len(pages)}] failed {url[:90]} {failed[key]}", flush=True)
    results, tally = [], collections.defaultdict(collections.Counter)
    for r in chosen:
        marks = []
        for src, dst in clicks(steps[r["sample_id"]]):
            page, end = got.get(norm(src)), got.get(norm(dst))
            if page is None or page["status"] != 200:
                mark = "source not captured"
            elif end is None or end["status"] != 200:
                mark = "target not captured"
            else:
                links = {norm(h) for h in page["hrefs"]}
                if norm(dst) in links:
                    mark = "linked"
                elif norm(dst).split("?")[0] in {x.split("?")[0] for x in links}:
                    mark = "linked but for the query"
                else:
                    mark = "no such link"
            marks.append(dict(src=src, dst=dst, mark=mark))
            tally[r["host"]][mark] += 1
        whole = all(m["mark"].startswith("linked") for m in marks)
        tally[r["host"]]["trajectories"] += 1
        tally[r["host"]]["whole"] += whole
        results.append(dict(r, clicks=marks, whole=whole))
    json.dump(dict(results=results, failed=failed), open(os.path.join(a.out, "replay.json"), "w"), indent=1)
    keys = ["trajectories", "whole", "linked", "linked but for the query", "no such link", "source not captured", "target not captured"]
    print("\nsite | " + " | ".join(keys))
    for h, c in list(tally.items()) + [("ALL", sum(tally.values(), collections.Counter()))]:
        print(f"{h} | " + " | ".join(str(c[k]) for k in keys))
    print("credits used", c0 - fc.credits())


if __name__ == "__main__":
    main()
