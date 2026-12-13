"""Check every expected action of an export (train.parquet, test.parquet) against the env loader's rules
(screen_env/screen_step.py load_expected), without importing halo. Run before uploading any export.
Usage: python3 validate_export.py <export dir> [more dirs]   -> exit 1 if any row would raise at episode start."""
import collections, json, os, re, sys
import pyarrow.parquet as pq

TF = {"keyboard_type": "text", "send_msg_to_user": "msg", "keyboard_press": "key"}
words = lambda s: re.findall(r"[a-z0-9]+", str(s or "").lower())
isnum = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)

def host(u):
    m = re.match(r"^(?:https?://)?([^/\s]+)", str(u or ""))
    return m.group(1) if m else ""

def check(x):
    n = {"scroll_at": "scroll"}.get(x["name"], x["name"]); p = x.get("params") or {}
    if n == "click":
        b = x.get("bbox")
        if not (isinstance(b, list) and len(b) == 4 and all(map(isnum, b)) and b[2] > 0 and b[3] > 0): return "click bbox"
        if not (x.get("width", 0) > 0 and x.get("height", 0) > 0): return "click size"
    elif n == "scroll":
        if not p.get("delta_y"): return "scroll delta_y"
    elif n == "goto":
        if not host(p.get("url")): return "goto url"
    elif n in TF:
        w = p.get(TF[n])
        if not words(w) or str(w).strip() == "[EXIT]": return n + " text"
    else:
        return "unknown action " + n

bad_total = 0
for d in sys.argv[1:]:
    for split in ("train", "test"):
        p = os.path.join(d, split + ".parquet")
        if not os.path.exists(p): continue
        rows = pq.read_table(p).to_pylist(); bad = collections.Counter(); eps = set()
        for r in rows:
            if r["kind"] == "webharbor": continue
            a = json.loads(r["answer"])
            for s in a["states"].values():
                e = s.get("expected")
                for x in ([e] if isinstance(e, dict) else (e or [])):
                    err = check(x)
                    if err: bad[(r["kind"], err)] += 1; eps.add(r["id"])
        print(f"{d} {split}: {len(rows)} episodes, invalid rows {dict(bad) or 0}, episodes affected {len(eps)}")
        bad_total += sum(bad.values())
sys.exit(1 if bad_total else 0)
