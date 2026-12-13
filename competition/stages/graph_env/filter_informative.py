"""Drop train episodes that gave no learning signal in a finished run: every draw had all 8 attempts solved.
Usage: python -I filter_informative.py <export_dir> <completions_dir> <out_dir>
Maps rollouts to episodes by the exact first prompt (ambiguous prompts shared by 2+ episodes are always kept).
Writes <out_dir>/train.parquet (kept rows); test.parquet and replay_images.tar are cloned unchanged."""
import collections, json, os, shutil, subprocess, sys
import pyarrow as pa, pyarrow.parquet as pq

exp, comp, out = (os.path.expanduser(a) for a in sys.argv[1:4])
tr = pq.read_table(os.path.join(exp, "train.parquet"))
rows = tr.to_pylist()
by_prompt = collections.defaultdict(list)
for r in rows:
    by_prompt[r["prompt"].strip()].append(r["id"])
draws = collections.defaultdict(list)  # prompt -> per-group reward lists
groups = collections.defaultdict(list)
for f in sorted(x for x in os.listdir(comp) if x.endswith(".parquet")):
    for r in pq.read_table(os.path.join(comp, f)).to_pylist():
        groups[(int(r["step"]), r["prompt"].strip())].append(float(r["environment_reward"]))
for (s, p), v in groups.items():
    draws[p].append(v)
drop = set()
for p, gs in draws.items():
    ids = by_prompt.get(p) or []
    if len(ids) != 1:
        continue
    if all(min(g) >= 1.0 for g in gs):
        drop.add(ids[0])
keep = [r for r in rows if r["id"] not in drop]
os.makedirs(out, exist_ok=True)
pq.write_table(pa.Table.from_pylist(keep, schema=tr.schema), os.path.join(out, "train.parquet"))
for n in ("test.parquet", "replay_images.tar"):
    dst = os.path.join(out, n)
    if not os.path.exists(dst):
        subprocess.run(["cp", "-c", os.path.join(exp, n), dst], check=True)
print(f"train {len(rows)} -> {len(keep)} episodes; dropped {len(drop)} always-solved; drawn episodes {sum(1 for p in draws if len(by_prompt.get(p, [])) == 1)}")
dist = collections.Counter(json.loads(r["answer"])["start_distance"] for r in keep)
print("kept start distance", dict(sorted(dist.items())), "| sites", len({r["host"] for r in keep}))
