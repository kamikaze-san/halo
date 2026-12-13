"""export_m = export_k (replay) + a small share of live WebHarbor rows (kind "webharbor"). Test split = export_k's replay held-out.
Usage: build_export_m.py <export_k dir> <wh_train.parquet> <webharbor base (WH_BASE)> <out dir>"""
import json, os, shutil, sys
import pyarrow as pa, pyarrow.parquet as pq
k, whp, base, out = (os.path.abspath(os.path.expanduser(a)) for a in sys.argv[1:5])
os.makedirs(out, exist_ok=True)
# more tasks from the sites where the 685 adapter earned partial credit in the 13 Dec play (adopt_a_pet, google_shopping, cookpad);
# bestbuy is left out: its verifier is pass/fail only (no partial credit) and the model never passes
SHARE = dict(adopt_a_pet=8, google_shopping=8, cookpad=6, amtrak=3, ryanair=3, fedex=2)
t = pq.read_table(os.path.join(k, "train.parquet")); rows = t.to_pylist()
wh = pq.read_table(whp).to_pylist()
picked = []
for site, n in SHARE.items():
    cand = sorted((r for r in wh if r["host"] == site and json.loads(r["answer"])["site"] == site),
                  key=lambda r: json.loads(r["answer"])["task_number"])
    assert len(cand) >= n, (site, len(cand), n)
    # spread over the task numbers instead of taking the first n
    step = len(cand) / n
    picked += [cand[int(i * step)] for i in range(n)]
for r in picked:
    a = json.loads(r["answer"])
    assert os.path.exists(f"{base}/run/{a['site']}/verify/verify_{a['task_number']}.py"), r["id"]
ids = [r["id"] for r in rows] + [r["id"] for r in picked]
assert len(ids) == len(set(ids)), "duplicate ids"
cols = ["id", "prompt", "kind", "host", "answer"]
allrows = [{c: r[c] for c in cols} for r in rows + picked]
pq.write_table(pa.Table.from_pylist(allrows, schema=pa.schema([pa.field(c, pa.large_string()) for c in cols])), os.path.join(out, "train.parquet"), compression="snappy")
shutil.copy(os.path.join(k, "test.parquet"), os.path.join(out, "test.parquet"))
dst = os.path.join(out, "replay_images.tar")
if os.path.exists(dst): os.remove(dst)
os.link(os.path.join(k, "replay_images.tar"), dst)  # same volume: a hard link, not a 2 GB copy
n = len(picked)
print(f"train {len(rows)} replay + {n} webharbor = {len(allrows)} (live share {n/len(allrows):.1%}); per site {SHARE}")
