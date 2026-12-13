"""First batch of 100 MolmoWeb trajectories to replay as page-graph environments, chosen from data/traj_replayable.jsonl
(traj_feasibility.py output; 3,178 replayable recordings, 433 hosts). Rules, all local (no network here):
  excluded hosts: graded sites (github.com, amazon.com, arxiv.org); developer-doc hosts used for our dev work
                  (developer.mozilla.org, docs.python.org); the dev sites of traj_feasibility.py (huggingface.co,
                  coursera.org, popularmechanics.com, allrecipes.com) -- never a training environment;
  refused hosts (Firecrawl 403, seen in replay_pilot.py): simplyrecipes.com, allrecipes.com -- add as they refuse;
  at most 3 per host; at least one link or submit step; fewer than 6 distinct addresses;
  a mix of kinds: round-robin over three classes -- "submit" (a submit somewhere), "multi" (3+ distinct addresses),
                  "link-only" -- so all shapes land in the batch despite wolframalpha.com alone having 297 submits.
Writes out/molmo_batch1.tsv (sample_id, host, instruction, kinds, urls; tabs inside fields become spaces) and prints
the distinct addresses to capture = credits needed (one credit per address; a page already under the capture dir's
raw/ is never paid for again, so recaptures are cheap).
  python3 molmo_pick.py [--rows data/traj_replayable.jsonl] [--out out/molmo_batch1.tsv] [--batch 100] [--per-host 3]"""
import argparse, collections, hashlib, json, sys

EXCLUDE = {"github.com", "arxiv.org", "amazon.com",              # graded sites
           "developer.mozilla.org", "docs.python.org",            # developer-doc hosts used for dev
           "huggingface.co", "coursera.org", "popularmechanics.com", "allrecipes.com"}  # traj_feasibility DEV set
REFUSE = {"simplyrecipes.com", "allrecipes.com"}  # Firecrawl 403 (replay_pilot.py); append as they refuse


def load(path):
    return [json.loads(line) for line in open(path)]


def kind_class(row):
    if "submit" in row["kinds"]:
        return "submit"
    if len(row["urls"]) >= 3:
        return "multi"
    return "link-only"


def clean(text):
    return " ".join(str(text).split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="data/traj_replayable.jsonl")
    ap.add_argument("--out", default="out/molmo_batch1.tsv")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--per-host", type=int, default=3)
    ap.add_argument("--skip-tsv", default="", help="comma list of earlier batch tsv files: their recordings are not picked again")
    ap.add_argument("--drop-hosts", default="", help="comma list of hosts whose captures replayed 0 of >=2 recordings (RESULTS_halo.md section 246)")
    a = ap.parse_args()
    done = {line.split("\t")[0] for f in filter(None, a.skip_tsv.split(",")) for line in open(f)}
    drop = set(filter(None, a.drop_hosts.split(",")))
    rows = load(a.rows)
    usable = [r for r in rows
              if r["host"] not in EXCLUDE | REFUSE | drop and r["sample_id"] not in done
              and {"link", "submit"} & set(r["kinds"])
              and len(r["urls"]) < 6]
    by_class = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in usable:
        by_class[kind_class(r)][r["host"]].append(r)
    for hosts in by_class.values():  # fixed order: a rerun picks the same ones
        for rs in hosts.values():
            rs.sort(key=lambda r: r["sample_id"])
    order = ["submit", "multi", "link-only"]
    picked, per_host, have = [], collections.Counter(), set()
    while len(picked) < a.batch:
        took = False
        for cls in order:  # one trajectory per class per pass: the three shapes stay in the mix, not host counts
            for host in sorted(by_class[cls], key=lambda h: hashlib.sha1(h.encode()).hexdigest()):  # a fixed pseudo-random order, not a-to-c first
                if per_host[host] >= a.per_host or not by_class[cls][host]:
                    continue
                r = by_class[cls][host].pop(0)
                if r["sample_id"] in have:
                    continue
                picked.append(r)
                have.add(r["sample_id"])
                per_host[host] += 1
                took = True
                break
            if len(picked) >= a.batch:
                break
        if not took:
            break
    with open(a.out, "w") as out:
        for r in picked:
            out.write("\t".join([r["sample_id"], r["host"], clean(r["instruction"]),
                                 ",".join(r["kinds"]), " ".join(r["urls"])]) + "\n")
    pages = {u for r in picked for u in r["urls"]}
    print(f"pool {len(rows)} replayable; usable after the rules {len(usable)}; batch {len(picked)}")
    print("by class:", dict(collections.Counter(kind_class(r) for r in picked)))
    print("by host:", dict(per_host.most_common()))
    print(f"distinct addresses to capture = credits needed: {len(pages)} (raw/ pages already captured are free)")
    if len(picked) < a.batch:
        print("WARN: pool exhausted before the batch size", file=sys.stderr)


if __name__ == "__main__":
    main()
