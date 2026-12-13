"""TRIAL: whole MolmoWeb recordings end to end, with side routes captured from today's web. Today's multi-step data is
4-action windows with ONE path; this trial runs WHOLE recordings (5-10 actions) to learn (a) how many survive today's
web and (b) how much side routes add. Reuses window_fetch.py (site bans, host/site helpers, the HuggingFace row-group
reader), firecrawl_capture.py (fetch/credits/raw cache; the key file is never printed), molmo_capture.py (slice_page:
the same scroll slicing and link boxes as today's capture) and molmo_env.py (strip_tracking/unwrapped/words, so box
hrefs resolve to pages exactly as molmo_env.resolve does). Address keys are the trajectory normalisation everywhere.

  pick      local only. 20 recordings of 5-10 actions, >= 2 distinct addresses, one per SITE (so different hosts),
            window_fetch's site exclusions (graded/dev/heldout/excluded_hosts_stage2) plus no captcha hosts (game
            hosts are already banned there); prefer recordings with screenshots already local under replay_windows/img,
            then recordings that pack into few row groups. Writes picked.jsonl (deterministic order; rerunning
            rewrites the same file -- run it once, the other subcommands read it).
  capture   dry run by default: the path addresses and the credit estimate, nothing paid. With --go: every distinct
            path address once, then up to --max-side side links per path page (same site as the page, link text
            overlapping the task words first, then bigger links), under a --max-credits cap. Resume-safe: a page under
            raw/ is never paid for twice; a host that refuses (403) or serves a script-built page (0 boxes) is skipped
            for the rest of the run. Writes graph.json (molmo_capture format), pages_meta.json (path/side + owner),
            skipped.jsonl.
  fetch     dry run by default. With --go: the recorded screenshots of the picked recordings from HuggingFace row
            groups (window_fetch's reader), saved as rec/{sid[:20]}_{i:03d}.jpg with .done markers per row group and a
            hard cap --max-new-gib on NEW bytes (this trial's own budget; the approved MolmoWeb total is 5 GiB).
  report    local only. Per recording: actions, distinct addresses, addresses captured, end address captured, recorded
            link clicks that still exist on today's capture (alive/checkable/total), free shortcuts (links on a path
            page that lead to a path page TWO OR MORE steps later, so the recorded route is excluded), captured side
            pages and how many link back onto the path. Plus one side-by-side JPG per recording (recorded final
            screenshot left, today's capture of the final address -- its top slice -- right) under side/, and
            ends.jsonl (id, task, image) for a vision model to judge "same end page?". Writes report.jsonl.
            The end address is the LAST STEP's address (steps[i].url is the address at step i, as window_fetch reads
            it); a recording whose final action navigates away has no recorded end page and is only visible as a
            mismatch in the side-by-side.

Not verified from here (halo-private is not readable in this copy): capture.norm / traj_feasibility.norm / env.py
behaviour -- molmo_capture and molmo_env already assume the two norms agree, and this trial assumes the same.
Step fields are used exactly as window_fetch uses them (steps[].i/name/url/screenshot, sample_id, shard, row_group,
instruction, hosts). Whether this venv has huggingface_hub/pyarrow is not checked; window_fetch used them.
  python3 whole_trial.py pick|capture|fetch|report [--go] [--out ~/Downloads/halo-data/whole_trial]"""
import argparse, collections, glob, gzip, hashlib, io, json, os, re, sys, urllib.error

from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.expanduser("~/Downloads/halo-work/halo-private"), os.path.join(_REPO, "gemini", "scratch"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import firecrawl_capture as fc
import molmo_capture as mc
import window_fetch as wf
from molmo_env import strip_tracking, unwrapped, words
from traj_feasibility import norm as tnorm

OUT_DIR = os.path.join(wf.DATA, "whole_trial")
CAPTCHA_TOKENS = {"captcha", "recaptcha", "hcaptcha", "funcaptcha", "arkose", "turnstile", "geetest"}
EST_RG_BYTES = int(0.35 * 2 ** 30)  # window_fetch's estimate until real row-group sizes exist


def picked_path(out):
    return os.path.join(out, "picked.jsonl")


def load_picked(out):
    p = picked_path(out)
    if not os.path.exists(p):
        sys.exit(f"no {p}; run the pick subcommand first")
    return [json.loads(line) for line in open(p) if line.strip()]


def host_of_key(key):
    return key.split("/")[0]  # address keys are "host/path..." (no scheme), as in molmo_capture


def rec_shot(out, sid, i):
    return os.path.join(out, "rec", f"{sid[:20]}_{i:03d}.jpg")


def local_shot(sid, i):
    """window_fetch's saved screenshot for step i, if it fetched a window covering it."""
    return os.path.join(wf.OUT_DIR, "img", f"{sid[:20]}_{i:03d}.jpg")


def est_rg_bytes():
    sizes = []
    for f in glob.glob(os.path.join(wf.OUT_DIR, "rg_*_*.done")):  # window_fetch stores the row-group byte size there
        try:
            v = int(open(f).read().strip() or 0)
        except ValueError:
            v = 0
        if v > 0:
            sizes.append(v)
    return sum(sizes) // len(sizes) if sizes else EST_RG_BYTES


# ---------------------------------------------------------------- pick
def captcha_host(host):
    return any(t in CAPTCHA_TOKENS for t in re.split(r"[.\-_/]", (host or "").lower()) if t)


def local_shots_index(replay_img):
    """{sid[:20] -> set(step i)} from window_fetch's screenshot filenames."""
    out = collections.defaultdict(set)
    if os.path.isdir(replay_img):
        for fn in os.listdir(replay_img):
            m = re.fullmatch(r"(.+)_(\d{3})\.jpg", fn)
            if m:
                out[m.group(1)].add(int(m.group(2)))
    return out


def select(cands, n):
    """One recording per site; local screenshots first, then the candidates that pack into fewest row groups."""
    chosen, sites = [], set()
    for c in sorted((c for c in cands if c["local_shots"]), key=lambda c: (-c["local_shots"], c["sample_id"])):
        if len(chosen) >= n:
            break
        if c["site"] in sites:
            continue
        chosen.append(c)
        sites.add(c["site"])
    while len(chosen) < n:
        counts = collections.Counter()
        for c in cands:
            if c["site"] not in sites:
                counts[(c["shard"], c["row_group"])] += 1
        if not counts:
            break
        best = max(sorted(counts), key=lambda p: counts[p])
        for c in sorted((c for c in cands if (c["shard"], c["row_group"]) == best and c["site"] not in sites),
                        key=lambda c: (-c["local_shots"], c["sample_id"])):
            if len(chosen) >= n:
                break
            chosen.append(c)
            sites.add(c["site"])
    return chosen


def cmd_pick(a):
    excl_sites, excl_brands, used = wf.load_bans(wf.MOLMO, wf.DATA)
    have_local = local_shots_index(os.path.join(wf.OUT_DIR, "img"))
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
                        addrs.append((k, u))  # the address key, and the recorded url (what Firecrawl is asked for)
                if len(addrs) < a.min_addrs:
                    drops["fewer than %d distinct addresses" % a.min_addrs] += 1
                    continue
                hosts = {wf.host_of(u) for u in urls}
                if t.get("hosts"):
                    hosts.add(wf.host_of(t["hosts"][0][0]))
                if any(captcha_host(h) for h in hosts if h):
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
                                  local_shots=len({int(s["i"]) for s in steps} & have_local.get(sid[:20], set())),
                                  addrs=addrs,
                                  steps=[dict(i=int(s["i"]), name=s["name"], url=tnorm(u), shot=s.get("screenshot"))
                                         for s, u in zip(steps, urls)]))
    chosen = select(cands, a.n)
    os.makedirs(a.out, exist_ok=True)
    with open(picked_path(a.out), "w") as f:
        for c in chosen:
            f.write(json.dumps(c) + "\n")
    addrs = {k for c in chosen for k, _ in c["addrs"]}
    rgs = {(c["shard"], c["row_group"]) for c in chosen}
    est = est_rg_bytes()
    print(f"pool {len(cands)} candidates on {len({c['site'] for c in cands})} sites "
          f"(drops: {dict(drops)}); picked {len(chosen)} recordings on {len({c['site'] for c in chosen})} sites")
    print(f"path addresses {len(addrs)} = capture credits before side links; row groups {len(rgs)} "
          f"(est {len(rgs) * est / 2 ** 30:.2f} GiB to download); "
          f"recordings with local screenshots {sum(c['local_shots'] > 0 for c in chosen)}")
    for c in chosen:
        print(f"  {c['sample_id']} {c['host']} actions {c['n_actions']} addrs {len(c['addrs'])} "
              f"local {c['local_shots']} shard {c['shard']} rg {c['row_group']}")
    if len(chosen) < a.n:
        print(f"WARN: only {len(chosen)} recordings found", file=sys.stderr)


# ---------------------------------------------------------------- capture
def cached_raw(out, url):
    tag = hashlib.md5(url.encode()).hexdigest()[:16]  # fc.fetch's own cache names
    return (os.path.exists(os.path.join(out, "raw", tag + ".json"))
            and os.path.exists(os.path.join(out, "raw", tag + "_full.png")))


def cmd_capture(a):
    recs = load_picked(a.out)
    path = {}  # address key -> (recorded url, first sample_id using it)
    for r in recs:
        for k, u in r["addrs"]:
            path.setdefault(k, (u, r["sample_id"]))
    have = sum(cached_raw(a.out, u) for u, _ in path.values())
    print(f"{len(recs)} recordings, {len(path)} distinct path addresses ({have} already under raw/, free)")
    print("hosts:", dict(collections.Counter(host_of_key(k) for k in path).most_common()))
    print(f"side links: up to {a.max_side} per path page -> worst case {len(path) * (1 + a.max_side)} credits, "
          f"cap {a.max_credits}")
    if not a.go:
        print("dry run: nothing captured; rerun with --go to spend the credits")
        return
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    c0 = fc.credits()
    refused, dead, got = set(), set(), {}

    def grab(key, url):
        if host_of_key(key) in refused | dead:
            return
        try:
            data, js, full = fc.fetch(url, a.out)
        except urllib.error.HTTPError as e:
            refused.add(host_of_key(key))
            print(f"refused {url[:90]} {e.code} -- skipping the rest of {host_of_key(key)}", flush=True)
            return
        except Exception as e:
            print(f"failed {url[:90]} {type(e).__name__} {str(e)[:120]}", flush=True)
            return
        if not js["els"]:
            dead.add(host_of_key(key))
            print(f"0 boxes {url[:90]} -- script-built page, skipping the rest of {host_of_key(key)}", flush=True)
            return
        got[key] = (data, js, full)

    spent = lambda: c0 - fc.credits()

    for n, (key, (url, sid)) in enumerate(sorted(path.items(), key=lambda kv: (host_of_key(kv[0]), kv[0])), 1):
        if spent() >= a.max_credits:
            print("credit cap reached; rerun with --go to resume from raw/")
            break
        grab(key, url)
        if key in got:
            print(f"[path {n}/{len(path)}] {url[:90]}", flush=True)

    side, done_side = {}, set()  # side key -> (url, owning sample_id, path page it hangs off)
    for r in recs:
        task_words = set(words(r["instruction"]))
        for k, u in r["addrs"]:
            if k not in got or k in done_side:
                continue
            done_side.add(k)
            ranked, seen_t = [], set()
            for e in got[k][1]["els"]:
                h = (e.get("href") or "").split("#", 1)[0]
                if not h.startswith("http"):
                    continue
                hk = tnorm(h)
                if hk in path or hk in side or hk == k or hk in seen_t:
                    continue
                if host_of_key(hk) in refused | dead:
                    continue
                if wf.site_key(wf.host_of(h)) != wf.site_key(wf.host_of(u)):  # side pages from today's site
                    continue
                seen_t.add(hk)
                ranked.append((-len(set(words(e.get("text") or "")) & task_words), -(e["w"] * e["h"]), h, hk))
            ranked.sort()  # task-word overlap first, then the bigger link; deterministic
            for _, _, h, hk in ranked[: a.max_side]:
                if spent() >= a.max_credits:
                    print("credit cap reached; rerun with --go to resume from raw/")
                    break
                grab(hk, h)
                if hk in got:
                    side[hk] = (h, r["sample_id"], k)

    keys = sorted(got)
    pages = {k: i for i, k in enumerate(keys)}
    states = {}
    for i, k in enumerate(keys):
        states.update(mc.slice_page(a.out, i, k, *got[k]))
    json.dump(dict(start="", pages=pages, states=states), open(os.path.join(a.out, "graph.json"), "w"))
    meta = {}
    for k in keys:
        if k in side:
            h, sid, src = side[k]
            meta[k] = dict(kind="side", pid=pages[k], host=host_of_key(k), url=h, sid=sid, src=src)
        else:
            meta[k] = dict(kind="path", pid=pages[k], host=host_of_key(k), url=path[k][0], sid=path[k][1])
    json.dump(meta, open(os.path.join(a.out, "pages_meta.json"), "w"))
    with open(os.path.join(a.out, "skipped.jsonl"), "w") as f:
        for h in sorted(refused):
            f.write(json.dumps(dict(host=h, reason="firecrawl refusal")) + "\n")
        for h in sorted(dead):
            f.write(json.dumps(dict(host=h, reason="0 boxes: script-built page, rest of the host not paid for")) + "\n")
    print(f"captured {sum(k in got for k in path)} of {len(path)} path addresses, {len(side)} side pages, "
          f"{len(states)} states; credits used {spent()}")


# ---------------------------------------------------------------- fetch
def cmd_fetch(a):
    recs = load_picked(a.out)
    by_sid = {r["sample_id"]: r for r in recs}
    rgs = collections.defaultdict(list)
    for r in recs:
        rgs[(r["shard"], r["row_group"])].append(r["sample_id"])
    done = {}
    for f in glob.glob(os.path.join(a.out, "rg_*_*.done")):
        m = re.fullmatch(r"rg_(\d+)_(\d+)\.done", os.path.basename(f))
        if m:
            try:
                done[(int(m.group(1)), int(m.group(2)))] = int(open(f).read().strip() or 0)
            except ValueError:
                pass
    est, budget = est_rg_bytes(), int(a.max_new_gib * 2 ** 30)
    todo = sorted(k for k in rgs if k not in done)
    print(f"{len(recs)} recordings in {len(rgs)} row groups; fetched here already {len(done)}; "
          f"to fetch {len(todo)} (est {len(rgs) * est / 2 ** 30:.2f} GiB total, cap {a.max_new_gib:.2f} GiB NEW)")
    if not a.go:
        print("dry run: nothing downloaded; rerun with --go")
        for r in recs:
            final = r["steps"][-1]
            have = (os.path.exists(rec_shot(a.out, r["sample_id"], final["i"]))
                    or os.path.exists(local_shot(r["sample_id"], final["i"])))
            print(f"  {r['sample_id']} shard {r['shard']} rg {r['row_group']} steps {r['n_actions']} "
                  f"final shot {'local' if have else 'to fetch'}")
        return
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    os.makedirs(os.path.join(a.out, "rec"), exist_ok=True)
    fs = HfFileSystem()
    new_bytes = sum(done.values())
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
            print(f"stopping: this row group ({size / 2 ** 30:.2f} GiB) would exceed the "
                  f"{a.max_new_gib:.2f} GiB NEW cap")
            break
        need = {sid: {s["shot"] for s in by_sid[sid]["steps"]} for sid in sids}
        tb = pf.read_row_group(int(group), columns=["sample_id", "images", "image_paths"])
        imgs = {}
        for sid, ims, paths in zip(tb.column("sample_id").to_pylist(), tb.column("images").to_pylist(),
                                   tb.column("image_paths").to_pylist()):
            if sid in need:
                imgs[sid] = {p: (im["bytes"] if isinstance(im, dict) else im)
                             for p, im in zip(paths, ims) if p in need[sid]}
        saved = missing = 0
        for sid in sids:
            for s in by_sid[sid]["steps"]:
                fp = rec_shot(a.out, sid, s["i"])
                if os.path.exists(fp):
                    continue
                raw = imgs.get(sid, {}).get(s["shot"])
                if not raw:
                    missing += 1
                    continue
                Image.open(io.BytesIO(raw)).convert("RGB").save(fp, "JPEG", quality=85)
                saved += 1
        open(os.path.join(a.out, f"rg_{shard}_{group}.done"), "w").write(str(size))
        new_bytes += size
        print(f"shard {shard} group {group}: saved {saved} screenshots, {missing} missing "
              f"(NEW bytes {new_bytes / 2 ** 30:.2f} GiB)", flush=True)
    print(f"done: {new_bytes / 2 ** 30:.2f} GiB NEW in this trial; the approved MolmoWeb total is 5 GiB "
          f"with about 2.4 GiB used before it")


# ---------------------------------------------------------------- report
def make_resolver(pages):
    """molmo_env.resolve's logic against a bare pages dict: exact, then tracking-stripped (only if unambiguous),
    then click-through wrapper targets."""
    by_clean = {}
    for url, pid in pages.items():
        c = strip_tracking(url)
        if c in by_clean and by_clean[c] != pid:
            by_clean[c] = None
        else:
            by_clean[c] = pid

    def resolve(href):
        addr = tnorm(href or "")
        if addr in pages:
            return pages[addr]
        c = strip_tracking(addr)
        if c in by_clean:
            return by_clean[c]
        for t in unwrapped(href):
            if t in pages:
                return pages[t]
            if by_clean.get(strip_tracking(t)) is not None:
                return by_clean[strip_tracking(t)]
        return None
    return resolve


def page_boxes(graph):
    """pid -> set of (href, text): every link box on any slice of the page, deduplicated."""
    per = collections.defaultdict(set)
    for st in graph["states"].values():
        for b in st["boxes"]:
            if b.get("href"):
                per[st["page"]].add((b["href"], b.get("text") or ""))
    return per


def side_by_side_img(left_path, right_path, out_path, height=540):
    fit = lambda im: im.resize((max(1, round(im.width * height / im.height)), height))
    L, R = fit(Image.open(left_path).convert("RGB")), fit(Image.open(right_path).convert("RGB"))
    canvas = Image.new("RGB", (L.width + R.width + 8, height), (255, 255, 255))
    canvas.paste(L, (0, 0))
    canvas.paste(R, (L.width + 8, 0))
    canvas.save(out_path, "JPEG", quality=85)
    return out_path


def cmd_report(a):
    recs = load_picked(a.out)
    gp, mp = os.path.join(a.out, "graph.json"), os.path.join(a.out, "pages_meta.json")
    graph = json.load(open(gp)) if os.path.exists(gp) else None
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    if graph is None:
        print("no graph.json: run capture first; reporting pick/fetch facts only")
    pages, states = (graph["pages"], graph["states"]) if graph else ({}, {})
    boxes = page_boxes(graph) if graph else {}
    resolve = make_resolver(pages) if graph else (lambda h: None)
    key_of = {pid: k for k, pid in pages.items()}
    side_dir = os.path.join(a.out, "side")
    os.makedirs(side_dir, exist_ok=True)
    rows, ends = [], []
    for r in recs:
        sid = r["sample_id"]
        addrs = [k for k, _ in r["addrs"]]
        pos = {k: i for i, k in enumerate(addrs)}
        path_pids = {pages[k] for k in addrs if k in pages}
        row = dict(id=sid, host=r["host"], task=r["instruction"], actions=r["n_actions"],
                   action_counts=r["actions"], distinct_addresses=len(addrs),
                   addresses_captured=sum(k in pages for k in addrs),
                   end_address=addrs[-1], end_captured=addrs[-1] in pages,
                   recorded_link_clicks=0, recorded_links_checkable=0, recorded_links_alive=0,
                   free_shortcuts=0, side_pages_captured=0, side_pages_link_to_path=0,
                   final_shot=False, side_by_side=None)
        if graph:
            for i in range(len(r["steps"]) - 1):  # a click whose next step has a new address = a recorded link click
                s, t2 = r["steps"][i], r["steps"][i + 1]
                if s["name"] != "click" or t2["url"] == s["url"]:
                    continue
                row["recorded_link_clicks"] += 1
                if s["url"] in pages and t2["url"] in pages:
                    row["recorded_links_checkable"] += 1
                    if any(resolve(h) == pages[t2["url"]] for h, _ in boxes.get(pages[s["url"]], ())):
                        row["recorded_links_alive"] += 1
            shortcuts = set()
            for p, k in enumerate(addrs):  # links to a path page two or more steps later: the recorded route excluded
                if k not in pages:
                    continue
                for h, _ in boxes.get(pages[k], ()):
                    tk = key_of.get(resolve(h))
                    if tk is not None and tk in pos and pos[tk] >= p + 2:
                        shortcuts.add((p, pos[tk]))
            row["free_shortcuts"] = len(shortcuts)
            mine = [k for k, m in meta.items() if m.get("kind") == "side" and m.get("sid") == sid]
            row["side_pages_captured"] = len(mine)
            row["side_pages_link_to_path"] = sum(
                any(resolve(h) in path_pids for h, _ in boxes.get(pages[k], ())) for k in mine)
            later = {pages[k] for k in addrs[1:] if k in pages} - {pages.get(addrs[0])}
            row["side_pages_link_past_start"] = sum(
                any(resolve(h) in later for h, _ in boxes.get(pages[k], ())) for k in mine)
            row["side_pages_link_to_goal"] = sum(
                any(resolve(h) == pages.get(addrs[-1]) for h, _ in boxes.get(pages[k], ())) for k in mine)
        final = r["steps"][-1]
        left = rec_shot(a.out, sid, final["i"])
        if not os.path.exists(left):
            left = local_shot(sid, final["i"])
        row["final_shot"] = os.path.exists(left)
        if row["final_shot"] and row["end_captured"]:
            right = os.path.join(a.out, states[f"{pages[addrs[-1]]}:0"]["image"])
            row["side_by_side"] = side_by_side_img(left, right, os.path.join(side_dir, f"{sid[:20]}.jpg"))
            ends.append(dict(id=sid, task=r["instruction"], image=row["side_by_side"]))
        rows.append(row)
    with open(os.path.join(a.out, "report.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    with open(os.path.join(a.out, "ends.jsonl"), "w") as f:
        for e in ends:
            f.write(json.dumps(e) + "\n")
    print(f"recordings {len(rows)}; end address captured {sum(r['end_captured'] for r in rows)}; "
          f"all addresses captured {sum(r['addresses_captured'] == r['distinct_addresses'] for r in rows)}; "
          f"final shot present {sum(r['final_shot'] for r in rows)}")
    print(f"recorded link clicks {sum(r['recorded_link_clicks'] for r in rows)} "
          f"(checkable {sum(r['recorded_links_checkable'] for r in rows)}, "
          f"alive on today's capture {sum(r['recorded_links_alive'] for r in rows)}); "
          f"free shortcuts {sum(r['free_shortcuts'] for r in rows)}")
    print(f"side pages {sum(r['side_pages_captured'] for r in rows)}, "
          f"linking back onto the path {sum(r['side_pages_link_to_path'] for r in rows)}; "
          f"side-by-side JPGs {len(ends)} -> ends.jsonl for the vision check")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pick", "capture", "fetch", "report"))
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--go", action="store_true", help="spend credits / download; without it nothing leaves the machine")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--min-actions", type=int, default=5)
    ap.add_argument("--max-actions", type=int, default=10)
    ap.add_argument("--min-addrs", type=int, default=2)
    ap.add_argument("--max-credits", type=int, default=400)
    ap.add_argument("--max-side", type=int, default=5)
    ap.add_argument("--max-new-gib", type=float, default=1.5)
    a = ap.parse_args()
    dict(pick=cmd_pick, capture=cmd_capture, fetch=cmd_fetch, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
