"""What the pilot's scan says (untrained 16-bit Gemma 4, 8 tries per v4 training screen, temperature 1.0): mixed screens
by action type under the training reward and under strict grading, how often the tries are right inside a mixed screen,
and how many mixed screens 2 or 4 tries would have found (exact average over all subsets of the 8). CPU only.
Run: PYTHONPATH=<halo checkout> .venv-mac/bin/python scan_analysis.py [results dir]"""
import collections, glob, itertools, json, os, sys

import pandas as pd

from halo.environments.tasks.screen_step import load_expected, parse_action, score_action

R = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/Downloads/halo-data/pilot1_results")
rows = pd.read_parquet(os.path.expanduser("~/Downloads/halo-data/screen_steps_v4/train.parquet"), columns=["id", "answer", "action_type", "host"]).set_index("id")

replies = collections.defaultdict(dict)
for path in glob.glob(R + "/scan/*.replies.jsonl"):
    for r in map(json.loads, open(path)):
        replies[r["id"]][r["sample"]] = r
assert set(replies) == set(rows.index) and all(len(v) == 8 for v in replies.values()), "scan is not 8 tries on every training screen"

training, strict, wrong_kind = {}, {}, {}
disagree = 0
for i, tries in replies.items():
    expected = load_expected(rows.at[i, "answer"])
    parsed = [parse_action(tries[s]["reply"] or "") for s in sorted(tries)]
    training[i] = [tries[s]["reward"] for s in sorted(tries)]
    again = [score_action(a, expected, click_tolerance_px=20, text_match="f1") for a in parsed]
    disagree += sum(abs(a - b) > 1e-6 for a, b in zip(again, training[i]))
    strict[i] = [score_action(a, expected) for a in parsed]
    wrong_kind[i] = [("unreadable" if a is None else a.get("name", "?")) for a in parsed]
print(f"screens {len(replies)}; re-graded replies that differ from the saved reward: {disagree}/{8 * len(replies)}")


def mixed(values):
    return max(values) - min(values) > 1e-9


def found_by(values, k):
    """Chance that k of the 8 tries, picked at random, do not all score alike."""
    subsets = list(itertools.combinations(values, k))
    return sum(mixed(s) for s in subsets) / len(subsets)


kinds = [k for k, _ in rows.action_type.value_counts().items()]
for name, rewards in (("training reward (click 20 px, text F1)", training), ("strict grading", strict)):
    print(f"\n== {name}")
    print(f"{'action type':18s}{'screens':>8s}{'mixed':>7s}{'share':>7s}{'all wrong':>11s}{'all right':>11s}{'mixed found by 2 tries':>24s}{'by 4':>7s}{'by 8':>6s}")
    for kind in kinds + ["TOTAL"]:
        ids = [i for i in rows.index if kind in ("TOTAL", rows.at[i, "action_type"])]
        m = sum(mixed(rewards[i]) for i in ids)
        wrong = sum(max(rewards[i]) < 1e-9 for i in ids); right = sum(min(rewards[i]) > 0.999 for i in ids)
        two, four = (sum(found_by(rewards[i], k) for i in ids) for k in (2, 4))
        print(f"{kind:18s}{len(ids):8d}{m:7d}{m / len(ids):7.2f}{wrong:11d}{right:11d}{two:24.1f}{four:7.1f}{m:6d}")
    spread = collections.Counter(sum(v > 0.5 for v in rewards[i]) for i in rows.index if mixed(rewards[i]))
    print("mixed screens by how many of the 8 tries scored above one half:", {k: spread[k] for k in sorted(spread)})
    print(f"mean reward over all tries: {sum(map(sum, rewards.values())) / (8 * len(rewards)):.3f}")

print("\n== what the model did on screens where all 8 tries scored zero (training reward), share of those tries by action chosen")
for kind in kinds:
    ids = [i for i in rows.index if rows.at[i, "action_type"] == kind and max(training[i]) < 1e-9]
    chosen = collections.Counter(a for i in ids for a in wrong_kind[i])
    total = sum(chosen.values())
    if total:
        print(f"  person did {kind:18s} ({len(ids):3d} screens): " + ", ".join(f"{a} {n / total:.0%}" for a, n in chosen.most_common(4)))

base = json.load(open(R + "/base_eval.json"))
results = base["results"] if isinstance(base, dict) and "results" in base else base
grading = pd.read_parquet(os.path.expanduser("~/Downloads/halo-data/screen_steps_v4/test.parquet"), columns=["id", "action_type"]).set_index("id")
score = {r["id"]: r["samples"][0]["reward"] for r in results}
print(f"\n== untrained 16-bit model on the grading rows, strict, temperature 0: {int(sum(score.values()))}/{len(score)}")
for kind in grading.action_type.value_counts().index:
    ids = [i for i in score if grading.at[i, "action_type"] == kind]
    print(f"  {kind:18s}{int(sum(score[i] for i in ids)):4d}/{len(ids)}")
