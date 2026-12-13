"""Which experts the router picks on calibration screens (prompt tokens only), untrained against the trained attention
adapter, on the FULL model, both through exact_score.py's fp32 route. Compares the two top-K lists with each other and
with the list used for the pruned build. Needs exact_score.py beside it and halo on PYTHONPATH."""
import argparse, json, os, re, sys, time

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
from transformers.utils import logging as hf_logging

from exact_score import ARMS, encode, exact_weights, say, use_arm

ap = argparse.ArgumentParser()
for name in ("--run-dir", "--data", "--model", "--kept", "--ids", "--out"):
    ap.add_argument(name, required=True)
ap.add_argument("--step", type=int, required=True)
ap.add_argument("--expect-adapted", type=int, default=115)
args = ap.parse_args()
if os.path.exists(f"{args.out}/recount.json"):
    say("RECOUNT already saved:", open(f"{args.out}/recount.json").read())
    sys.exit(0)
hf_logging.set_verbosity_warning()
started = time.time()
kept = json.load(open(args.kept))
K, L = len(kept[0]), len(kept)
ids = json.load(open(args.ids))
data = pd.read_parquet(args.data)
data = data[data.id.isin(ids)].drop_duplicates("id").sort_values("id")
assert len(data) >= 0.8 * len(ids), f"only {len(data)} of {len(ids)} calibration rows found"

processor = AutoProcessor.from_pretrained(args.model)
config = yaml.safe_load(open(f"{args.run_dir}/pilot.yaml"))
if config.get("image_max_soft_tokens"):
    processor.image_processor.max_soft_tokens = config["image_max_soft_tokens"]
device = "cuda" if torch.cuda.is_available() else "cpu"
implementation = "sdpa"
if device == "cuda":
    from halo.model_loading.model_preparation import apply_family_patches

    implementation = apply_family_patches(AutoConfig.from_pretrained(args.model), "sdpa")
model = AutoModelForImageTextToText.from_pretrained(
    args.model, dtype=torch.bfloat16 if device == "cuda" else torch.float32, attn_implementation=implementation,
    device_map=device).eval()
weights = exact_weights(model, f"{args.run_dir}/train/checkpoint-{args.step}", args.expect_adapted)

routers = {}
for name, module in model.named_modules():
    if type(module).__name__ == "Gemma4TextRouter":
        routers[int(re.search(r"layers\.(\d+)\.", name).group(1))] = module
assert sorted(routers) == list(range(L)), f"{len(routers)} routers, the kept list has {L} layers"
E = model.config.text_config.num_experts
picks = {}
for layer, module in routers.items():
    module.register_forward_hook(lambda m, inp, out, layer=layer: picks.__setitem__(layer, out[2].detach().cpu()))
counts = {arm: np.zeros((L, E), np.int64) for arm in ARMS}
moved = total = 0
for n, row in enumerate(data.itertuples(), 1):
    inputs = encode(processor, row, device)
    seen = {}
    for arm in ARMS:
        use_arm(weights, arm)
        picks.clear()
        with torch.no_grad():
            model(**inputs, use_cache=False, logits_to_keep=1)
        assert len(picks) == L, "a router was not called"
        seen[arm] = dict(picks)
        for layer, index in picks.items():
            counts[arm][layer] += np.bincount(index.reshape(-1).numpy(), minlength=E)
    for layer in range(L):
        a, b = (seen[arm][layer].reshape(-1, seen[arm][layer].shape[-1]) for arm in ARMS)
        same = (a[:, :, None] == b[:, None, :]).any(-1)
        moved += int((~same).sum())
        total += same.numel()
    if n % 20 == 0 or n == 1:
        say(f"RECOUNT rows {n}/{len(data)} after {time.time() - started:.0f} s")
top = {arm: [set(np.argsort(-counts[arm][layer], kind="stable")[:K].tolist()) for layer in range(L)] for arm in ARMS}
used = [set(x) for x in kept]
shared = lambda x, y: sum(len(a & b) for a, b in zip(x, y))
result = dict(rows=len(data), keep=K, layers=L, experts=E, picks_changed_by_adapter=moved / total,
              top_untrained_vs_trained=shared(top["untrained"], top["trained"]), top_used_vs_untrained=shared(used, top["untrained"]),
              top_used_vs_trained=shared(used, top["trained"]), out_of=K * L)
os.makedirs(args.out, exist_ok=True)
np.savez(f"{args.out}/recount_counts.npz", **counts)
json.dump({arm: [sorted(x) for x in top[arm]] for arm in ARMS}, open(f"{args.out}/recount_top.json", "w"))
json.dump(result, open(f"{args.out}/recount.json", "w"))
say("RECOUNT_RESULT", json.dumps(result))
