"""export_n = export_m + the reviewed-keep Multimodal-Mind2Web episodes (kind m2w_rec).
Usage: build_export_n.py <export_m> <mm2w export dir> <mm2w-review dir> <out dir>"""
import glob, json, os, shutil, subprocess, sys, tarfile
import pyarrow as pa, pyarrow.parquet as pq
m, mm, rev, out = (os.path.abspath(os.path.expanduser(a)) for a in sys.argv[1:5])
os.makedirs(out, exist_ok=True)
items = {json.loads(l)["n"]: json.loads(l)["id"] for l in open(f"{rev}/items.jsonl") if l.strip()}
keep = {items[json.load(open(f))["n"]] for f in glob.glob(f"{rev}/reviews/*.json") if json.load(open(f))["verdict"] == "keep"}
drop = set(json.load(open(f"{rev}/oracle_unsolved.json"))) if os.path.exists(f"{rev}/oracle_unsolved.json") else set()  # scripted oracle did not reach the goal in the real env
keep -= drop; print("dropped (oracle unsolved):", len(drop))
cols = ["id", "prompt", "kind", "host", "answer"]
base = pq.read_table(f"{m}/train.parquet").to_pylist()
add = [r for r in pq.read_table(f"{mm}/train.parquet").to_pylist() if r["id"] in keep]
def fix_scroll(r):
    """the pilot converter wrote scroll as {"direction": "down"}; the env and every other export use {"delta_y": 600} (+ = down)"""
    a = json.loads(r["answer"]); n = 0
    for st in a["states"].values():
        e = st.get("expected")
        for x in ([e] if isinstance(e, dict) else (e or [])):
            if x.get("name") == "scroll" and "direction" in x.get("params", {}):
                d = x["params"]["direction"]; assert d in ("down", "up"), d
                x["params"] = {"delta_y": 600 if d == "down" else -600}; n += 1
    a["max_turns"] = min(int(a["start_distance"]) + 5, 13)   # the pilot converter used +2; every other kind uses shortest path + 5 spare turns, capped at the config's 13
    r["answer"] = json.dumps(a, separators=(",", ":")); return n
fixed = sum(fix_scroll(r) for r in add); print("scroll rows converted direction -> delta_y:", fixed)
assert len(add) == len(keep), (len(add), len(keep))
ids = [r["id"] for r in base + add]; assert len(ids) == len(set(ids)), "duplicate ids"
pq.write_table(pa.Table.from_pylist([{c: r[c] for c in cols} for r in base + add], schema=pa.schema([pa.field(c, pa.large_string()) for c in cols])), f"{out}/train.parquet", compression="snappy")
shutil.copy(f"{m}/test.parquet", f"{out}/test.parquet")
dst = f"{out}/replay_images.tar"
if os.path.exists(dst): os.remove(dst)
shutil.copyfile(f"{m}/replay_images.tar", dst)          # a COPY: appending must not touch export_k/m (hard-linked)
have = set(tarfile.open(dst).getnames())
new = tarfile.open(f"{mm}/replay_images.tar").getnames()
clash = [n for n in new if n in have]; assert not clash, clash[:5]
ex = os.path.join(out, "_mm_tmp"); os.makedirs(ex, exist_ok=True)
subprocess.check_call(["tar", "-xf", f"{mm}/replay_images.tar", "-C", ex]); subprocess.check_call(["bash", "-c", f"cd {ex} && tar -rf {dst} rec"])  # names must be rec/..., not ./rec/...
shutil.rmtree(ex)
print(f"train {len(base)} + {len(add)} m2w_rec = {len(base)+len(add)}; tar members +{len(new)}")
