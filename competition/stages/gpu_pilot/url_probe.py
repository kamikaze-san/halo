import collections, json, os, re
from urllib.parse import urlsplit, unquote_plus
import pandas as pd
H = os.path.expanduser("~/Downloads/halo-data/")
state = {}
for folder in ("molmo_states", "molmo_states_more"):
    p = H + folder + "/states.jsonl"
    if os.path.exists(p):
        for line in open(p):
            s = json.loads(line); state[s["id"]] = s
for split in ("train", "dev", "test"):
    d = pd.read_parquet(H + f"screen_steps_v7/{split}.parquet", columns=["id", "answer", "action_type"])
    have = [r for r in d.itertuples() if r.id in state and state[r.id].get("url")]
    print(split, "rows", len(d), "with a URL", len(have))
    gt = [r for r in have if r.action_type == "goto"]
    same = sum(state[r.id]["url"].rstrip("/") == json.loads(r.answer)["params"]["url"].rstrip("/") for r in gt)
    typed = [r for r in have if r.action_type == "keyboard_type"]
    leak = sum(re.sub(r"\W+", " ", json.loads(r.answer)["params"]["text"].lower()).strip() in re.sub(r"\W+", " ", unquote_plus(state[r.id]["url"]).lower()) for r in typed)
    print(f"  goto rows {len(gt)}: current URL already equals the target on {same} | typing rows {len(typed)}: URL already holds the typed text on {leak}")
    lengths = sorted(len(state[r.id]["url"]) for r in have)
    print("  URL length median", lengths[len(lengths)//2], "90th", lengths[int(.9*len(lengths))], "max", lengths[-1])
