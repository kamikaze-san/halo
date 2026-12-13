"""Image-integrity audit for an export dir (content based, tolerant of renumbering).
For every episode in <dir>/{train,test}.parquet: all referenced images must exist in <dir>/replay_images.tar, and each image's
bytes must occur among the images of the SAME episode id in one of its source builds (parquet + tar pairs).
Catches the 12 Dec name collision where 418 screenshots of whole_task episodes were silently replaced by other pages.
Usage: audit_images.py <export dir> KIND=parquet:tar[,parquet:tar...] ...   (KIND = value of the row's 'kind' column)
Exit 1 on any missing image or episode whose bytes are not found in its source."""
import hashlib, json, os, sys, tarfile, collections
import pyarrow.parquet as pq

def tar_hashes(tp, want=None):
    h = {}
    with tarfile.open(os.path.realpath(tp)) as t:
        for m in t:
            if m.isfile():
                n = m.name.lstrip("./")
                if want is None or n in want: h[n] = hashlib.md5(t.extractfile(m).read()).hexdigest()
    return h

def imgs(a): return [s["image_path"] for s in a.get("states", {}).values() if s.get("image_path")]  # live webharbor rows have no states
d = sys.argv[1]; src = {}
for a in sys.argv[2:]:
    k, v = a.split("=", 1); src[k] = [tuple(os.path.realpath(os.path.expanduser(x)) for x in pair.split(":")) for pair in v.split(",")]
rows = []
for split in ("train", "test"):
    for r in pq.read_table(os.path.join(d, split + ".parquet")).to_pylist(): rows.append((split, r["kind"], r["id"], imgs(json.loads(r["answer"]))))
mine = tar_hashes(os.path.join(d, "replay_images.tar"), {p for *_, ps in rows for p in ps})
S = {}
for kind, pairs in src.items():
    S[kind] = {}
    for pq_path, tp in pairs:
        th = tar_hashes(tp)
        for r in pq.read_table(pq_path).to_pylist():
            S[kind].setdefault(r["id"], set()).update(th[p] for p in imgs(json.loads(r["answer"])) if p in th)
missing = 0; bad = collections.Counter(); badeps = set(); nimg = 0
for split, kind, eid, ps in rows:
    for p in ps:
        nimg += 1
        if p not in mine: missing += 1; continue
        if kind not in S: bad[(kind, "no source given")] += 1; continue
        if mine[p] not in S[kind].get(eid, set()): bad[(kind, split, "bytes not in episode's source")] += 1; badeps.add((kind, eid))
print(f"{d}: {len(rows)} episodes, {nimg} image refs, missing in tar {missing}, problems {dict(bad) or 0}, bad episodes {len(badeps)}")
sys.exit(1 if (missing or bad) else 0)
