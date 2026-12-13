"""Captures every distinct address of a chosen MolmoWeb batch once (Firecrawl, about one credit per address) and writes
what molmo_env.py runs on. Dry-run by default: prints the addresses and the credits needed, touches no network;
--capture spends them. Resume-safe: a page already under <out>/raw is never paid for twice (firecrawl_capture.fetch);
a refusal (403 etc.) is recorded, and every trajectory of a refused host is dropped -- not worked around. A captured
page with no boxes at all (script-built) marks its host dead and its remaining pages are not paid for.
  python3 molmo_capture.py <batch.tsv> <molmo-data dir> <out dir> [--capture] [--max-credits 400]
Writes: <out>/graph.json (pages keyed by the trajectory-normalised address; states = scroll slices, as in
firecrawl_capture), <out>/traj.jsonl (per trajectory: start, goal, ordered units with the typed text of submits),
<out>/skipped.jsonl (refusals). The keyboard_type step's text parameter name in the shards is not verified -- the dry
run prints one submit step so it can be confirmed before anything is paid."""
import argparse, collections, gzip, json, os, sys, urllib.error

import firecrawl_capture as fc
from traj_feasibility import norm

VIEW_H, MAX_SCROLL = 1080, 2
KEYS = ("text", "value")  # tried in order on the keyboard_type step's params


def units(steps):
    """The recording as ordered units, mirroring traj_feasibility.carry but keeping src/dst and the typed text."""
    out, i, n = [], 0, len(steps)
    after = lambda j: norm(steps[j + 1]["url"]) if j + 1 < n else None
    while i < n:
        s = steps[i]
        name, here = s["name"], norm(s["url"])
        if name == "send_msg_to_user":
            out.append(dict(kind="answer", src=here))
            i += 1
            continue
        if name in ("scroll", "scroll_at") and after(i) in (here, None):
            out.append(dict(kind="scroll", src=here))
            i += 1
            continue
        if name in ("goto", "browser_nav"):
            out.append(dict(kind="goto" if name == "goto" else "back", src=here, dst=after(i)))
            i += 1
            continue
        j = i
        if name == "click" and after(i) == here and j + 1 < n and steps[j + 1]["name"] == "keyboard_type":
            j += 1
        if steps[j]["name"] == "keyboard_type":
            k = j
            if k + 1 < n and steps[k + 1]["name"] == "keyboard_press" and str(steps[k + 1]["params"].get("key", "")).lower() == "enter":
                k += 1
            if after(k) not in (here, None):
                p = steps[j].get("params") or {}
                out.append(dict(kind="submit", src=here, dst=after(k), text=next((p[x] for x in KEYS if p.get(x)), None)))
                i = k + 1
                continue
            return None, "typing without a new address"
        if name == "click":
            if after(i) not in (here, None):
                out.append(dict(kind="link", src=here, dst=after(i)))
                i += 1
                continue
            return None, "click that keeps the address"
        return None, f"{name} otherwise"
    return out, None


def slice_page(out, pid, url, d, j, full):
    """States for one captured address; the same slicing as firecrawl_capture.main, kept here so the working MDN
    capture path is untouched. The states' url is the trajectory-normalised address (molmo_env matches on it)."""
    W, H = full.size
    scale = W / j["width"]
    step = int(VIEW_H * 0.8)
    n_off = min(MAX_SCROLL, max(0, -(-(H - VIEW_H) // step))) if H > VIEW_H else 0
    states = {}
    for k in range(n_off + 1):
        top = min(k * step, max(0, H - VIEW_H))
        tile = full.crop((0, top, W, min(H, top + VIEW_H)))
        img = f"img/p{pid:04d}_s{k}.png"
        tile.save(os.path.join(out, img))
        boxes = []
        for e in j["els"]:
            x, y, w, h = e["x"] * scale, e["y"] * scale - top, e["w"] * scale, e["h"] * scale
            if y + h <= 0 or y >= tile.size[1] or x + w <= 0 or x >= W:
                continue
            x0, y0 = max(0, x), max(0, y)
            jump = e.get("jump")
            boxes.append(dict(x=round(x0), y=round(y0), w=round(min(W, x + w) - x0), h=round(min(tile.size[1], y + h) - y0),
                              tag=e["tag"], text=e["text"], jump_y=round(jump * scale) if jump is not None else None,
                              href=fc.norm(e["href"]) if (e["href"] or "").startswith("http") else e["href"]))
        states[f"{pid}:{k}"] = dict(page=pid, k=k, url=url, title=j["title"], image=img, scroll_y=top,
                                    width=W, height=tile.size[1], boxes=boxes,
                                    text=(d.get("markdown") or "")[:4000] if k == 0 else "")
    return states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch"); ap.add_argument("molmo"); ap.add_argument("out")
    ap.add_argument("--rows", default="data/traj_replayable.jsonl")
    ap.add_argument("--capture", action="store_true", help="spend credits; without it nothing leaves the machine")
    ap.add_argument("--max-credits", type=int, default=400)
    a = ap.parse_args()
    ids = [line.split("\t")[0] for line in open(a.batch) if line.strip()]
    meta = {r["sample_id"]: r for r in map(json.loads, open(a.rows)) if r["sample_id"] in set(ids)}
    missing = [i for i in ids if i not in meta]
    assert not missing, f"batch ids not in {a.rows}: {missing[:3]}"
    want = set(ids)
    steps = {}
    for shard in sorted({meta[i]["shard"] for i in ids}):
        name = shard if isinstance(shard, str) else f"shard-{shard:05d}"
        with gzip.open(os.path.join(a.molmo, "text", os.path.basename(name).split(".")[0] + ".jsonl.gz"), "rt") as f:
            for line in f:
                t = json.loads(line)
                if t["sample_id"] in want:
                    steps[t["sample_id"]] = t["steps"]
    trajs, pages = [], {}
    for i in ids:
        us, stop = units(steps[i])
        if stop:
            print("skip", i, stop, file=sys.stderr)
            continue
        goal = next((u["dst"] for u in reversed(us) if u.get("dst")), None) \
            or next((u["src"] for u in reversed(us) if u["kind"] != "answer"), None)
        trajs.append(dict(sample_id=i, host=meta[i]["host"], instruction=meta[i]["instruction"],
                          start=norm(steps[i][0]["url"]), goal=goal, units=us,
                          n_answers=sum(u["kind"] == "answer" for u in us)))
        for s in steps[i]:
            pages.setdefault(norm(s["url"]), s["url"])  # the recorded address of first occurrence, as recorded
    textless = sum(u.get("text") is None for t in trajs for u in t["units"] if u["kind"] == "submit")
    print(f"trajectories {len(trajs)} (of {len(ids)}), distinct addresses {len(pages)} = credits needed")
    print("hosts:", dict(collections.Counter(t["host"] for t in trajs).most_common()))
    print(f"submit units without readable text: {textless}" + (" -- check the params key in the step below" if textless else ""))
    first_submit = next((s for t in trajs for u in t["units"] if u["kind"] == "submit"
                         for s in steps[t["sample_id"]] if s["name"] == "keyboard_type"), None)
    if first_submit:
        print("one keyboard_type step as stored (confirm the text parameter):",
              json.dumps(first_submit.get("params", first_submit))[:300])
    if not a.capture:
        print("dry run: nothing captured; rerun with --capture to spend the credits")
        return
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    c0, refused_hosts, dead_hosts, got = fc.credits(), set(), set(), {}
    # fetch grouped by address host: a host that refuses or serves a script-built page (0 boxes) is skipped before
    # its remaining pages are paid for; its trajectories then drop out via the keep filter below
    ordered = sorted(pages.items(), key=lambda kv: (kv[0].split("/")[0], kv[0]))
    for n, (key, url) in enumerate(ordered, 1):
        if key.split("/")[0] in refused_hosts | dead_hosts:
            continue
        if c0 - fc.credits() >= a.max_credits:
            print("credit cap reached; rerun to resume from raw/")
            break
        try:
            data, js, full = fc.fetch(url, a.out)
        except urllib.error.HTTPError as e:
            refused_hosts.add(key.split("/")[0])
            print(f"[{n}/{len(pages)}] refused {url[:90]} {e.code}", flush=True)
            continue
        except Exception as e:
            print(f"[{n}/{len(pages)}] failed {url[:90]} {type(e).__name__} {str(e)[:120]}", flush=True)
            continue
        if not js["els"]:
            dead_hosts.add(key.split("/")[0])
            print(f"[{n}/{len(pages)}] 0 boxes {url[:90]} -- script-built page, skipping the rest of {key.split('/')[0]}", flush=True)
            continue
        got[key] = (data, js, full)
        print(f"[{n}/{len(pages)}] {url[:90]} status {(data.get('metadata') or {}).get('statusCode')}", flush=True)
    keep = [t for t in trajs if t["host"] not in refused_hosts
            and all(u["src"] in got and (u.get("dst") is None or u["dst"] in got)
                    for u in t["units"] if u["kind"] != "answer")]
    state_pages, states = {}, {}
    for pid, key in enumerate(sorted(got)):
        state_pages[key] = pid
        states.update(slice_page(a.out, pid, key, *got[key]))
    with open(os.path.join(a.out, "skipped.jsonl"), "w") as f:
        for h in sorted(refused_hosts):
            f.write(json.dumps(dict(host=h, reason="firecrawl refusal")) + "\n")
        for h in sorted(dead_hosts):
            f.write(json.dumps(dict(host=h, reason="0 boxes: script-built page, rest of the host not paid for")) + "\n")
    json.dump(dict(start="", pages=state_pages, states=states), open(os.path.join(a.out, "graph.json"), "w"))
    with open(os.path.join(a.out, "traj.jsonl"), "w") as f:
        for t in keep:
            f.write(json.dumps(t) + "\n")
    print(f"kept {len(keep)} trajectories over {len(got)} captured addresses "
          f"(dropped {len(trajs) - len(keep)}: refused or uncaptured); credits used {c0 - fc.credits()}")


if __name__ == "__main__":
    main()
