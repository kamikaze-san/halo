"""export_j = export_i + the search-result pages captured by collab/search-capture (useful episodes only).
Usage: build_export_j.py <export_i dir> <search-capture out dir> <out dir>"""
import json, os, shutil, sys, tarfile, io
import pyarrow as pa, pyarrow.parquet as pq
src, cap, out = (os.path.abspath(os.path.expanduser(a)) for a in sys.argv[1:4])
os.makedirs(out, exist_ok=True)
rep = json.load(open(os.path.join(cap, "report.json"))); merged = json.load(open(os.path.join(cap, "episodes_merged.json")))
useful = set()
for e in rep["episodes"]:
    if e["verdict"] != "useful": continue
    ep = merged[e["episode_id"]]; nd = ep["states"][e["new_state"]].get("distance"); sd = ep["states"][e["source_state"]].get("distance")
    # keep only if the goal is still reachable inside the turn cap through the search page:
    # turns already used to reach the source page + 1 (the search) + distance of the result page <= max_turns
    orig_ep = next(json.loads(r["answer"]) for r in pq.read_table(os.path.join(src, "train.parquet")).to_pylist() if r["id"] == e["episode_id"])
    used = orig_ep["start_distance"] - sd if sd is not None else 0
    if nd is not None and sd is not None and used + 1 + nd <= orig_ep["max_turns"]: useful.add(e["episode_id"])
    else: print("skipped (goal not reachable inside the turn cap via the search page):", e["episode_id"], "new", nd, "source", sd)
t = pq.read_table(os.path.join(src, "train.parquet")); rows = t.to_pylist(); n = 0; need = set()
for r in rows:
    if r["id"] in useful:
        ep = merged[r["id"]]; orig = json.loads(r["answer"])
        # the capture tool recomputed every distance from its own edge set and lengthened some original states (one episode 3 -> 8):
        # distances may only SHRINK, originals keep their value otherwise, and the turn limit stays the original one
        for sid, st in ep["states"].items():
            o = orig["states"].get(sid)
            if o is not None and o.get("distance") is not None:
                st["distance"] = min(o["distance"], st["distance"]) if st.get("distance") is not None else o["distance"]
        ep["start_distance"] = ep["states"][ep["start_state"]]["distance"]
        ep["max_turns"] = orig.get("max_turns", ep.get("max_turns"))
        r["answer"] = json.dumps(ep, separators=(",", ":"), ensure_ascii=False); n += 1
        need |= {s["image_path"] for s in ep["states"].values() if s.get("image_path", "").startswith("sc/")}
pq.write_table(pa.Table.from_pylist(rows, schema=t.schema), os.path.join(out, "train.parquet"), compression="snappy")
shutil.copy(os.path.join(src, "test.parquet"), os.path.join(out, "test.parquet"))
shutil.copy(os.path.join(src, "replay_images.tar"), os.path.join(out, "replay_images.tar"))
with tarfile.open(os.path.join(out, "replay_images.tar"), "a") as tw:
    for p in sorted(need):
        data = open(os.path.join(cap, p), "rb").read(); ti = tarfile.TarInfo(p); ti.size = len(data); tw.addfile(ti, io.BytesIO(data))
print(f"episodes replaced {n} of {len(useful)} useful; sc images appended {len(need)}")
