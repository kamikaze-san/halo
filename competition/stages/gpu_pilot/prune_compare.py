"""Paired right/wrong counts between the full model's exact replies and a pruned build's, from the bucket."""
import json, math, sys

full, small = sys.argv[1], sys.argv[2]
load = lambda d, arm: {r["id"]: r["reward"] > 0.999 for r in map(json.loads, open(f"{d}/{arm}.jsonl"))}
runs = {"full_untrained": load(full, "untrained"), "full_trained": load(full, "trained"),
        "pruned_untrained": load(small, "untrained"), "pruned_trained": load(small, "trained")}
for a, b in (("pruned_untrained", "pruned_trained"), ("full_untrained", "pruned_untrained"),
             ("full_trained", "pruned_trained"), ("full_untrained", "pruned_trained")):
    ids = sorted(set(runs[a]) & set(runs[b]))
    won = sum(runs[b][i] and not runs[a][i] for i in ids)
    lost = sum(runs[a][i] and not runs[b][i] for i in ids)
    p = min(1.0, 2 * sum(math.comb(won + lost, k) for k in range(min(won, lost) + 1)) / 2 ** (won + lost)) if won + lost else 1.0
    print(f"COMPARE {a} {sum(runs[a][i] for i in ids)} -> {b} {sum(runs[b][i] for i in ids)} of {len(ids)}: "
          f"only {b} {won}, only {a} {lost}, p={p:.3f}", flush=True)
