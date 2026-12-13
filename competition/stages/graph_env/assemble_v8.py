"""Stage-2 data (screen_steps_v8) from the Molmo page-graph rows and the older rows.
  train = graph train rows + a stratified sample of old (v7) train rows, at most --old-share of the total
  dev   = the 237 practice screens of v6 (the step-0 reference of the earlier run) + the graph test rows (held-out sites),
          so one scoring pass reads both; ids tell them apart (graph rows start with "graph:")
  test  = v7 test (halo's placeholder split; not used for decisions)
Screens are removed from train when their bytes equal any dev/test screen, and graph-train screens equal to a graph-test screen
go too. Prints counts. Usage: python assemble_v8.py <out dir> [--old-share 0.3] [--seed 0]"""
import argparse, hashlib, json, os, sys
import pandas as pd

D = os.path.expanduser("~/Downloads/halo-data/")
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--old-share", type=float, default=0.3); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
h = lambda df: df.screenshot_b64.map(lambda b: hashlib.sha256(b.encode()).hexdigest())
gt, gd = (pd.read_parquet(D + f"molmo_graph_v1_ds/{s}.parquet") for s in ("train", "test"))
old = pd.read_parquet(D + "screen_steps_v7/train.parquet")
dev6, test7 = pd.read_parquet(D + "screen_steps_v6/dev.parquet"), pd.read_parquet(D + "screen_steps_v7/test.parquet")
dev = pd.concat([dev6, gd], ignore_index=True)
banned = set(h(dev)) | set(h(test7)) | set(h(pd.read_parquet(D + "screen_steps_v7/dev.parquet"))) | set(h(pd.read_parquet(D + "screen_steps_v6/test.parquet")))
n0 = len(gt); gt = gt[~h(gt).isin(banned)]; print("graph train: dropped", n0 - len(gt), "screens equal to a dev/test screen")
n0 = len(old); old = old[~h(old).isin(banned)]; print("old train: dropped", n0 - len(old))
want = int(len(gt) * a.old_share / (1 - a.old_share))
share = pd.concat([g.sample(n=max(1, round(want * len(g) / len(old))), random_state=a.seed) for _, g in old.groupby("action_type")])
train = pd.concat([gt, share], ignore_index=True).sample(frac=1, random_state=a.seed).reset_index(drop=True)
assert train.id.is_unique, "ids repeat"
assert not set(train.id) & set(dev.id), "train and dev share an id"
os.makedirs(a.out, exist_ok=True)
train.to_parquet(a.out + "/train.parquet"); dev.to_parquet(a.out + "/dev.parquet"); test7.to_parquet(a.out + "/test.parquet")
print(f"train {len(train)} = {len(gt)} graph + {len(share)} old ({len(share) / len(train):.0%}); dev {len(dev)} = {len(dev6)} old practice + {len(gd)} graph test; test {len(test7)}")
print("train by type", dict(train.action_type.value_counts())); print("dev by type", dict(dev.action_type.value_counts()))
