"""Scale pipeline for the whole-task environment: same stages as the trial, but up to ~600 recordings in a
fresh folder (default ~/Downloads/halo-data/whole_scale; the trial folder is never touched; every command
takes --out). Stages (halo venv, like whole_trial):

  pick     dry run by default. window_fetch's eligibility and exclusions (used sample ids, also the ones
           already picked in this folder and in whole_trial; excluded/graded/dev/held-out hosts, game and
           captcha hosts), 5-10 actions, >= 2 distinct addresses, at most --max-per-site per site, then
           row groups greedily by eligible-recording count until --n recordings or the --max-new-gib
           download estimate is used up. Prints task/site/row-group counts. --go writes picked.jsonl
           (whole_trial's row format, so whole_task.py steps/sheets/build and whole_run.py work
           unchanged; run it once -- the other subcommands read it).
  fetch    dry run by default. With --go: the picked recordings' screenshots from the HuggingFace row
           groups (whole_trial's reader), saved as rec/{sid[:20]}_{i:03d}.jpg (blank screenshots are
           skipped and counted -- the build drops those steps cleanly). Resume-safe via
           rg_<shard>_<rg>.done markers; the hard byte cap counts NEW row groups only (baseline in
           budget_baseline.json); a row group that does not fit is skipped, not fatal. Only the picked
           recordings' own screenshots are kept. --prune rewrites picked.jsonl to the fully fetched
           recordings (original kept as picked.jsonl.preprune).
  capture  dry run by default. Recordings whose screenshots were not fully fetched are skipped first
           (no credits on rows the build would drop). With --go: every distinct path address first,
           then side links per task (whole_trial's ranking: task-word overlap first, then bigger links;
           same site; terms/privacy/cookie/login/social dropped) up to --max-side per task, under the
           hard --max-credits cap, fetching --parallel pages at a time with exponential back-off on
           429/5xx; a refused (403) or script-built (0 boxes) host is skipped for the rest of the run.
           Resume-safe (a page under raw/ is never paid for twice; an unreadable credit count falls
           back to the last known value instead of aborting). Writes graph.json + pages_meta.json
           (whole_trial's format). No model-sampled side clicks. Memory: only small side-candidate
           tuples per path page are kept; the rebuild re-reads every measured page from the raw cache
           one at a time. The credit cap can be overshot by at most --parallel credits.

Then the existing commands, each with --out, IN THIS ORDER: whole_task.py steps, whole_task.py sheets,
label_muse.py <out>/whole_task [--max-calls N], goal_judge.py <out> [--strict] (the confirmed-goal
stage: the build REFUSES to run without goal_judge.jsonl unless --legacy-goal), whole_task.py build
--holdout-tasks 50, whole_run.py oracle (model-free; a non-ORACLE-OK exit must stop the pipeline -- it is
the only gate that proves every episode is solvable in its own distance), whole_task.py export (kind is
"whole_task": cut_replay_episodes.py must NOT run on the exported parquet).

  python3 whole_scale.py pick|fetch|capture [--go] [--out DIR] [--n 600] [--max-new-gib 18.5]
         [--max-per-site 4] [--max-side 8] [--max-credits 8300] [--parallel 4]"""
import argparse, collections, glob, gzip, io, json, os, re, sys, threading, time, urllib.error
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.expanduser("~/Downloads/halo-work/halo-private"), os.path.join(_REPO, "gemini", "scratch"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import firecrawl_capture as fc
import molmo_capture as mc
import window_fetch as wf
import whole_trial as wt
import whole_task as WT
from molmo_env import words
from traj_feasibility import norm as tnorm

DEFAULT_OUT = os.path.join(wf.DATA, "whole_scale")


def rec_shot(out, sid, i):
    return os.path.join(out, "rec", f"{sid[:20]}_{i:03d}.jpg")


def rg_done(out):
    done = {}
    for f in glob.glob(os.path.join(out, "rg_*_*.done")):
        m = re.fullmatch(r"rg_(\d+)_(\d+)\.done", os.path.basename(f))
        if m:
            try:
                done[(int(m.group(1)), int(m.group(2)))] = int(open(f).read().strip() or 0)
            except ValueError:
                pass
    return done


# ---------------------------------------------------------------- pick
def cmd_pick(a):
    excl_sites, excl_brands, used = wf.load_bans(wf.MOLMO, wf.DATA)
    for extra in (a.out, wt.OUT_DIR):  # never pick a task twice: this folder and the trial folder
        p = wt.picked_path(extra)
        if os.path.exists(p):
            n = len(used)
            used.update(r["sample_id"] for r in wt.load_picked(extra))
            print(f"excluding {len(used) - n} sample ids already picked in {p}")
    cands, drops = [], collections.Counter()
    for path in sorted(glob.glob(os.path.join(wf.MOLMO, "text", "shard-*.jsonl.gz"))):
        with gzip.open(path, "rt") as f:
            for line in f:
                t = json.loads(line)
                sid = t["sample_id"]
                if sid in used:
                    drops["sample already in molmo_states*"] += 1
                    continue
                steps = t.get("steps") or []
                if not (a.min_actions <= len(steps) <= a.max_actions):
                    drops["not %d-%d actions" % (a.min_actions, a.max_actions)] += 1
                    continue
                if not str(t.get("instruction") or "").strip():
                    drops["no instruction"] += 1
                    continue
                urls = [str(s.get("url") or "") for s in steps]
                if any(not u.startswith("http") for u in urls):
                    drops["step without an http url"] += 1
                    continue
                addrs, seen = [], set()
                for u in urls:
                    k = tnorm(u)
                    if k not in seen:
                        seen.add(k)
                        addrs.append((k, u))  # address key, and the recorded url (what Firecrawl is asked for)
                if len(addrs) < a.min_addrs:
                    drops["fewer than %d distinct addresses" % a.min_addrs] += 1
                    continue
                hosts = {wf.host_of(u) for u in urls}
                if t.get("hosts"):
                    hosts.add(wf.host_of(t["hosts"][0][0]))
                if any(wt.captcha_host(h) for h in hosts if h):
                    drops["captcha host"] += 1
                    continue
                if wf.record_excluded(t, excl_sites, excl_brands):
                    drops["excluded or game site"] += 1
                    continue
                host = wf.host_of(urls[0])
                site = wf.site_key(host)
                if not site:
                    drops["no site key"] += 1
                    continue
                cands.append(dict(sample_id=sid, host=host, site=site,
                                  instruction=" ".join(str(t["instruction"]).split()),
                                  shard=int(t["shard"]), row_group=int(t["row_group"]),
                                  n_actions=len(steps), actions=dict(collections.Counter(s["name"] for s in steps)),
                                  local_shots=0,
                                  addrs=addrs,
                                  steps=[dict(i=int(s["i"]), name=s["name"], url=tnorm(u), shot=s.get("screenshot"))
                                         for s, u in zip(steps, urls)]))
    # greedy by row group: most eligible recordings first, until --n tasks or the download estimate is used up
    per_rg = collections.defaultdict(list)
    for c in cands:
        per_rg[(c["shard"], c["row_group"])].append(c)
    sizes = rg_done(a.out)  # real sizes once fetched; the estimate until then
    budget, est = int(a.max_new_gib * 2 ** 30), wt.EST_RG_BYTES
    site_used, chosen, est_bytes = collections.Counter(), [], 0
    for pair in sorted(per_rg, key=lambda p: (-len(per_rg[p]), p)):
        if len(chosen) >= a.n:
            break
        rg_bytes = sizes.get(pair, est)
        if est_bytes + rg_bytes > budget:
            continue
        take = [c for c in per_rg[pair] if site_used[c["site"]] < a.max_per_site and len(chosen) < a.n]
        if not take:
            continue
        chosen.extend(take)
        est_bytes += rg_bytes
        for c in take:
            site_used[c["site"]] += 1
    rgs = {(c["shard"], c["row_group"]) for c in chosen}
    addrs = {k for c in chosen for k, _ in c["addrs"]}
    acts = collections.Counter()
    for c in chosen:
        acts.update(c["actions"])
    print(f"pool {len(cands)} candidates on {len({c['site'] for c in cands})} sites (drops: {dict(drops)})")
    print(f"picked {len(chosen)} tasks on {len({c['site'] for c in chosen})} sites "
          f"({a.max_per_site}/site cap), {len(rgs)} row groups, est download "
          f"{est_bytes / 2 ** 30:.2f} of {a.max_new_gib:.2f} GiB; actions: {dict(acts)}")
    print(f"path addresses {len(addrs)} = capture credits before side links; "
          f"sides up to {a.max_side}/task = {a.max_side * len(chosen)} more")
    if len(chosen) < a.n:
        print(f"WARN: only {len(chosen)} recordings fit the caps (wanted {a.n})", file=sys.stderr)
    if not a.go:
        print("dry run: nothing written; rerun with --go to write picked.jsonl")
        return
    os.makedirs(a.out, exist_ok=True)
    with open(wt.picked_path(a.out), "w") as f:
        for c in chosen:
            f.write(json.dumps(c) + "\n")
    print(f"wrote {len(chosen)} rows to {wt.picked_path(a.out)}")


# ---------------------------------------------------------------- fetch
def cmd_fetch(a):
    recs = wt.load_picked(a.out)
    by_sid = {r["sample_id"]: r for r in recs}
    rgs = collections.defaultdict(list)
    for r in recs:
        rgs[(r["shard"], r["row_group"])].append(r["sample_id"])
    done = rg_done(a.out)
    base_path = os.path.join(a.out, "budget_baseline.json")
    if a.go and not os.path.exists(base_path):  # the cap counts only row groups fetched from now on
        json.dump(sorted(map(list, done)), open(base_path, "w"))
    baseline = {tuple(k) for k in json.load(open(base_path))} if os.path.exists(base_path) else set(done)
    new_bytes = sum(v for k, v in done.items() if k not in baseline)
    budget = int(a.max_new_gib * 2 ** 30)
    todo = sorted(k for k in rgs if k not in done)
    print(f"{len(recs)} recordings in {len(rgs)} row groups; fetched here already {len(done)} "
          f"({new_bytes / 2 ** 30:.2f} GiB NEW); to fetch {len(todo)} "
          f"(est {len(todo) * wt.EST_RG_BYTES / 2 ** 30:.2f} GiB, cap {a.max_new_gib:.2f} GiB NEW)")
    covered = 0
    for r in recs:
        if all(os.path.exists(rec_shot(a.out, r["sample_id"], s["i"])) for s in r["steps"]):
            covered += 1
    print(f"recordings with all screenshots already local: {covered} of {len(recs)}")
    if not a.go:
        print("dry run: nothing downloaded; rerun with --go")
        return
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    os.makedirs(os.path.join(a.out, "rec"), exist_ok=True)
    fs = HfFileSystem()
    skipped = 0
    for (shard, group), sids in sorted(rgs.items()):
        if (shard, group) in done:
            continue
        pq_path = f"datasets/allenai/MolmoWeb-HumanTrajs/data/train-{int(shard):05d}.parquet"
        pf = pq.ParquetFile(fs.open(pq_path, block_size=2 ** 23))
        if int(group) >= pf.metadata.num_row_groups:
            print(f"shard {shard} group {group}: no such row group, skipped")
            continue
        size = pf.metadata.row_group(int(group)).total_byte_size
        if new_bytes + size > budget:
            skipped += 1  # one oversized row group must not end the download; smaller ones may still fit
            print(f"skipping shard {shard} group {group}: {size / 2 ** 30:.2f} GiB would exceed the "
                  f"{a.max_new_gib:.2f} GiB NEW cap", flush=True)
            continue
        need = {sid: {s["shot"] for s in by_sid[sid]["steps"]} for sid in sids}
        tb = pf.read_row_group(int(group), columns=["sample_id", "images", "image_paths"])
        imgs = {}
        for sid, ims, paths in zip(tb.column("sample_id").to_pylist(), tb.column("images").to_pylist(),
                                   tb.column("image_paths").to_pylist()):
            if sid in need:
                imgs[sid] = {p: (im["bytes"] if isinstance(im, dict) else im)
                             for p, im in zip(paths, ims) if p in need[sid]}
        saved = missing = blank = 0
        for sid in sids:
            for s in by_sid[sid]["steps"]:
                fp = rec_shot(a.out, sid, s["i"])
                if os.path.exists(fp):
                    continue
                raw = imgs.get(sid, {}).get(s["shot"])
                if not raw:
                    missing += 1
                    continue
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                if wf.is_blank_image(im):  # never graded on a blank screen; the build drops the step
                    blank += 1
                    continue
                im.save(fp, "JPEG", quality=85)
                saved += 1
        open(os.path.join(a.out, f"rg_{shard}_{group}.done"), "w").write(str(size))
        new_bytes += size
        print(f"shard {shard} group {group}: saved {saved} screenshots, {missing} missing, {blank} blank "
              f"(NEW bytes {new_bytes / 2 ** 30:.2f} GiB)", flush=True)
    covered = [r for r in recs
               if all(os.path.exists(rec_shot(a.out, r["sample_id"], s["i"])) for s in r["steps"])]
    print(f"done: {new_bytes / 2 ** 30:.2f} GiB NEW in this folder, cap {a.max_new_gib:.2f} GiB; "
          f"{skipped} row groups skipped (oversized); {len(covered)} of {len(recs)} recordings fully fetched")
    if a.prune and len(covered) < len(recs):
        # keep the pipeline (capture, sheets, labels, build) on the subset that can really become
        # episodes; the original pick is kept beside it
        src = wt.picked_path(a.out)
        bak = os.path.join(a.out, "picked.jsonl.preprune")
        if not os.path.exists(bak):
            os.replace(src, bak)
        with open(src, "w") as f:
            for r in covered:
                f.write(json.dumps(r) + "\n")
        print(f"pruned {src} to the {len(covered)} fully fetched recordings "
              f"(original kept as {bak})")
    elif len(covered) < len(recs):
        print(f"{len(recs) - len(covered)} recordings are not fully fetched; capture will skip them; "
              f"rerun with --prune to rewrite picked.jsonl to the fetched subset")


# ---------------------------------------------------------------- capture
def cmd_capture(a):
    recs = wt.load_picked(a.out)
    covered = [r for r in recs
               if all(os.path.exists(rec_shot(a.out, r["sample_id"], s["i"])) for s in r["steps"])]
    if len(covered) < len(recs):
        # credits are never spent on a recording whose recorded screenshots are missing: the build would
        # drop it anyway (a move step without its screenshot is a dropped task)
        print(f"{len(recs) - len(covered)} of {len(recs)} recordings skipped: their screenshots were not "
              f"fetched (blank or over the byte cap); no credits are spent on them")
    recs = covered
    if not recs:
        sys.exit("no fully fetched recordings; run fetch first (or fetch --prune to rewrite picked.jsonl)")
    path = {}  # address key -> (recorded url, first sample_id using it)
    for r in recs:
        for k, u in r["addrs"]:
            path.setdefault(k, (u, r["sample_id"]))
    have = sum(wt.cached_raw(a.out, u) for u, _ in path.values())
    print(f"{len(recs)} recordings, {len(path)} distinct path addresses ({have} already under raw/, free); "
          f"sides up to {a.max_side}/task = {a.max_side * len(recs)} more; cap {a.max_credits} credits")
    if not a.go:
        print("dry run: nothing captured; rerun with --go to spend the credits")
        return
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    c0 = fc.credits()
    lock = threading.Lock()
    refused, dead, ok, cands = set(), set(), set(), {}
    # ok: keys fetched with measurable elements; cands: per path page, only the small side-candidate
    # tuples (key, href, text, area) -- never the measured page itself, which is re-read from the raw
    # cache in the rebuild; a full js dict per page would be gigabytes at this scale

    def grab(key, url):
        host = wt.host_of_key(key)
        with lock:
            if host in refused or host in dead:
                return
        for attempt in range(4):
            try:
                data, js, full = fc.fetch(url, a.out)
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
            if not js["els"]:
                with lock:
                    dead.add(host)
                print(f"0 boxes {url[:90]} -- script-built page, skipping the rest of {host}", flush=True)
                return
            with lock:
                ok.add(key)
                if key in path:  # side candidates for this path page, pre-filtered (small tuples only)
                    seen, cand = set(), []
                    for e in js["els"]:
                        h = (e.get("href") or "").split("#", 1)[0]
                        if not h.startswith("http"):
                            continue
                        hk = tnorm(h)
                        if hk in path or hk == key or hk in seen:
                            continue
                        if wt.host_of_key(hk) in refused or wt.host_of_key(hk) in dead:
                            continue
                        if wf.site_key(wf.host_of(h)) != wf.site_key(wf.host_of(url)):
                            continue
                        if WT.BANNED_SIDE.search(f"{h} {e.get('text') or ''}"):
                            continue
                        seen.add(hk)
                        cand.append((hk, h, e.get("text") or "", e["w"] * e["h"]))
                    cands[key] = cand
            return
        print(f"retries exhausted {url[:90]}", flush=True)

    def run_batch(pairs):
        with ThreadPoolExecutor(a.parallel) as pool:
            list(pool.map(lambda kv: grab(*kv), pairs))

    last_spent = [0]

    def spent():
        try:
            last_spent[0] = c0 - fc.credits()  # a network blip must never abort before graph.json
        except Exception as e:
            print(f"credits() unreadable ({type(e).__name__}); using last known {last_spent[0]}", flush=True)
        return last_spent[0]

    def under_cap(tag, n):
        if spent() >= a.max_credits:
            print(f"credit cap reached at {tag}; rerun with --go to resume from raw/", flush=True)
            return False
        print(f"[{tag} {n}] credits used {last_spent[0]}", flush=True)
        return True

    pairs = sorted(((k, v[0]) for k, v in path.items()),
                   key=lambda kv: (wt.host_of_key(kv[0]), kv[0]))
    for i in range(0, len(pairs), a.parallel):
        if not under_cap(f"path {i}/{len(pairs)}", i):
            break
        run_batch(pairs[i:i + a.parallel])
    print(f"path addresses fetched: {sum(k in ok for k in path)} of {len(path)}")

    side, done_side = {}, set()  # side key -> (url, owning sample_id, path page it hangs off)
    for r in recs:
        task_words = set(words(r["instruction"]))
        count = 0
        for k, u in r["addrs"]:
            if count >= a.max_side:
                break
            if k not in cands or k in done_side:
                continue
            done_side.add(k)
            ranked = sorted((-len(set(words(text)) & task_words), -area, h, hk)
                            for hk, h, text, area in cands[k])
            # task-word overlap first, then the bigger link; deterministic
            for _, _, h, hk in ranked:
                if count >= a.max_side or hk in side or wt.host_of_key(hk) in refused \
                        or wt.host_of_key(hk) in dead:
                    continue
                side[hk] = (h, r["sample_id"], k)
                count += 1
    extra_keys = set()
    if a.extra:  # expand_capture.py: the pages behind the dead links of the start pages, paid for first
        with open(a.extra) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                u = row.get("url") or ""
                k = row.get("key") or tnorm(u)
                if not k or not u.startswith("http") or k in side or k in path \
                        or wt.host_of_key(k) in refused or wt.host_of_key(k) in dead:
                    continue
                side[k] = (u, row.get("sid") or "", row.get("src") or "")
                extra_keys.add(k)
        print(f"extra pages from {a.extra}: {len(extra_keys)} new (side pages now {len(side)})")
    print(f"side pages wanted: {len(side)} (cap {a.max_side}/task)")
    pairs = sorted(((k, v[0]) for k, v in side.items()),
                   key=lambda kv: (0 if kv[0] in extra_keys else 1, wt.host_of_key(kv[0]), kv[0]))
    capped = False
    for i in range(0, len(pairs), a.parallel):
        batch = pairs[i:i + a.parallel]
        if capped or not under_cap(f"side {i}/{len(pairs)}", i):
            # cap reached: stop paying, but keep loading every page already in raw/ (free), so a rerun with a
            # small cap never drops pages captured earlier from graph.json
            capped = True
            batch = [kv for kv in batch if wt.cached_raw(a.out, kv[1])]
            if not batch:
                continue
        run_batch(batch)

    # rebuild: one page at a time from the raw cache (never paid for twice; nothing large in memory)
    url_of = {k: v[0] for k, v in path.items()}
    url_of.update({k: v[0] for k, v in side.items()})
    keys = sorted(k for k in url_of if k in ok)
    pages = {k: i for i, k in enumerate(keys)}
    states = {}
    for i, k in enumerate(keys):
        data, js, full = fc.fetch(url_of[k], a.out)
        states.update(mc.slice_page(a.out, i, k, data, js, full))
        full = None  # one page in memory at a time
    meta = {}
    for k in keys:
        if k in side:
            h, sid, src = side[k]
            meta[k] = dict(kind="side", pid=pages[k], host=wt.host_of_key(k).rstrip("?"), url=h, sid=sid, src=src)
        else:
            meta[k] = dict(kind="path", pid=pages[k], host=wt.host_of_key(k).rstrip("?"), url=path[k][0], sid=path[k][1])
    json.dump(dict(start="", pages=pages, states=states), open(os.path.join(a.out, "graph.json"), "w"))
    json.dump(meta, open(os.path.join(a.out, "pages_meta.json"), "w"))
    with open(os.path.join(a.out, "skipped.jsonl"), "w") as f:
        for h in sorted(refused):
            f.write(json.dumps(dict(host=h, reason="firecrawl refusal")) + "\n")
        for h in sorted(dead):
            f.write(json.dumps(dict(host=h, reason="0 boxes: script-built page, rest of the host not paid for")) + "\n")
    print(f"captured {sum(k in ok for k in path)} of {len(path)} path addresses, "
          f"{sum(k in ok for k in side)} of {len(side)} side pages, {len(states)} states; "
          f"credits used {spent()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pick", "fetch", "capture"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--go", action="store_true", help="write picked.jsonl / spend bytes / spend credits")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--min-actions", type=int, default=5)
    ap.add_argument("--max-actions", type=int, default=10)
    ap.add_argument("--min-addrs", type=int, default=2)
    ap.add_argument("--max-per-site", type=int, default=4)
    ap.add_argument("--max-new-gib", type=float, default=18.5)
    ap.add_argument("--prune", action="store_true",
                    help="fetch: after downloading, rewrite picked.jsonl to the fully fetched recordings")
    ap.add_argument("--max-side", type=int, default=8, help="capture: side pages per task")
    ap.add_argument("--max-credits", type=int, default=8300)
    ap.add_argument("--parallel", type=int, default=4, help="capture: concurrent page requests")
    ap.add_argument("--extra", default="",
                    help="capture: jsonl of {key,url,src,sid} pages (expand_capture.py) fetched before sides")
    a = ap.parse_args()
    dict(pick=cmd_pick, fetch=cmd_fetch, capture=cmd_capture)[a.cmd](a)


if __name__ == "__main__":
    main()
