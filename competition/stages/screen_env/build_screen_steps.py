"""Turn the collected HumanTrajs states (states.jsonl + img/) into the screen_step dataset: parquet splits `train` (training sites)
and `test` (held-out sites, md5(host)%10==0). Rows that cannot be graded are dropped and counted.
Run: python build_screen_steps.py --states-dir ~/Downloads/halo-data/molmo_states --out ~/Downloads/halo-data/screen_steps"""
import argparse, base64, collections, json, os
from datasets import Dataset
from screen_step import SCREENSHOT_KEY, load_expected
ap = argparse.ArgumentParser(); ap.add_argument("--states-dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
d = os.path.expanduser(a.states_dir); out = os.path.expanduser(a.out); os.makedirs(out, exist_ok=True)
rows = {"train": [], "test": []}; dropped = collections.Counter(); seen = set()
for line in open(f"{d}/states.jsonl"):
    s = json.loads(line)
    if s["id"] in seen: continue
    seen.add(s["id"])
    answer = dict(name=s["human"], params=s["params"], bbox=s["bbox"], width=s["width"], height=s["height"])
    try: load_expected(answer)
    except ValueError: dropped[s["human"]] += 1; continue
    split = "test" if s["heldout"] else "train"
    if a.limit and len(rows[split]) >= a.limit: continue
    rows[split].append({"id": s["id"], "prompt": f"Task: {s['task']}\nSteps so far:\n{s['history']}\nNext step JSON:", SCREENSHOT_KEY: base64.b64encode(open(f"{d}/{s['image']}", "rb").read()).decode(),
                        "answer": json.dumps(answer), "action_type": "scroll" if s["human"] == "scroll_at" else s["human"], "host": s["host"]})
for split, r in rows.items():
    if not r: continue
    Dataset.from_list(r).to_parquet(f"{out}/{split}.parquet")
    print(split, len(r), dict(collections.Counter(x["action_type"] for x in r)), "hosts", len({x["host"] for x in r}))
print("dropped (cannot be graded)", dict(dropped))
