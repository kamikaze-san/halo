"""export_k = export_j minus 9 episodes with no working search page, minus 12 trivial always-solved tasks, plus the wt06 typed-text fix.
Usage: build_export_k.py <export_j dir> <out dir>"""
import json, os, shutil, sys
import pyarrow as pa, pyarrow.parquet as pq
src, out = (os.path.abspath(os.path.expanduser(a)) for a in sys.argv[1:3])
os.makedirs(out, exist_ok=True)
NO_SEARCH = ["m2_webgym_131789_d1g", "m2_webgym_131789_d1gm2", "wt364g", "m2_webgym_135842gm2", "m2_webgym_20227g",
             "m2_webgym_70990gm2", "wt30gm2", "wt285g", "m2_webgym_29530gm2"]
TRIVIAL = ["wt85m2", "wt69", "m2_webgym_138019g", "m2_webgym_109426_d1g", "m2_webgym_58648g", "molmo2:93363",
           "m2_webgym_119877g", "m2_webgym_88269g", "m2_webgym_36224g", "molmo2:129498", "molmo2:936", "molmo2:274071"]
drop = set(NO_SEARCH) | set(TRIVIAL)
t = pq.read_table(os.path.join(src, "train.parquet")); rows = t.to_pylist()
have = {r["id"] for r in rows}; missing = drop - have
assert not missing, f"ids not in export_j: {missing}"
keep = [r for r in rows if r["id"] not in drop]
fixed = 0
for r in keep:
    if r["id"] == "wt06":
        a = json.loads(r["answer"])
        for s in a["states"].values():
            p = (s.get("expected") or {}).get("params") or {}
            if p.get("text") == "p privacy tools": p["text"] = "privacy tools"; fixed += 1
        r["answer"] = json.dumps(a, separators=(",", ":"), ensure_ascii=False)
assert fixed == 1, fixed
pq.write_table(pa.Table.from_pylist(keep, schema=t.schema), os.path.join(out, "train.parquet"), compression="snappy")
for f in ("test.parquet", "replay_images.tar"): shutil.copy(os.path.join(src, f), os.path.join(out, f))
print(f"train {len(rows)} -> {len(keep)} (dropped {len(drop)}), wt06 fixed {fixed}")
