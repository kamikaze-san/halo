"""Failure breakdown of live-eval result files (stdlib). Per arm: status mix; for every non-success status the final host (and the path of Google
walls); how many episodes opened Google/Bing; error texts. Run it after EVERY eval, before anyone proposes a fix.
  python3 failure_breakdown.py runs/gpu_w7/*_0?.jsonl"""
import collections, json, sys, urllib.parse

def host(u):
    return urllib.parse.urlparse(u or "").netloc.replace("www.", "") or "?"

rows = []
for f in sys.argv[1:]:
    for line in open(f):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
if not rows:
    sys.exit("no rows")
arms = sorted({r.get("arm") for r in rows})
print(f"{len(rows)} rows, arms {arms}")
for arm in arms:
    R = [r for r in rows if r.get("arm") == arm]
    st = collections.Counter(r.get("status") for r in R)
    goog = sum(1 for r in R if any(k in (u or "") for u in (r.get("visited") or []) for k in ("google.", "bing.")))
    print(f"\n== {arm}: {len(R)} episodes {dict(st)} | opened google/bing: {goog}")
    for s in ("captcha", "blocked", "load_error", "error", "crash", "model_error"):
        S = [r for r in R if r.get("status") == s]
        if not S:
            continue
        hosts = collections.Counter(host(r.get("final_url") or r.get("blocked_url")) for r in S)
        paths = collections.Counter(urllib.parse.urlparse(r.get("final_url") or "").path[:12] for r in S if "google." in (r.get("final_url") or ""))
        errs = collections.Counter((r.get("error") or "")[:70] for r in S if r.get("error"))
        print(f"  {s}: {len(S)}  final hosts {hosts.most_common(5)}" + (f"  google paths {dict(paths)}" if paths else "") + (f"  errors {errs.most_common(2)}" if errs else ""))
tot = collections.Counter(r.get("status") for r in rows)
cap = [r for r in rows if r.get("status") == "captcha"]
g = sum(1 for r in cap if "google." in (r.get("final_url") or ""))
print(f"\nTOTAL statuses {dict(tot)}")
if cap:
    print(f"CAPTCHA episodes: {len(cap)}; on a Google page: {g}; on the task's own site: {sum(1 for r in cap if host(r.get('final_url')) == host(r.get('site')))}")
    if g > 0.3 * len(cap):
        print("  -> MOST CAPTCHAS ARE GOOGLE: run with --search-proxy (see KNOWN_ISSUES.md)")
