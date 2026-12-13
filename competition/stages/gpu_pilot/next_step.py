import collections, configparser, gzip, json, os
import pandas as pd
from huggingface_hub import HfApi
H = os.path.expanduser("~/Downloads/")
TEXT = {}
for f in sorted(os.listdir(H + "molmo-data/text")):
    if f.endswith(".jsonl.gz"):
        for line in gzip.open(H + "molmo-data/text/" + f, "rt"):
            d = json.loads(line); TEXT[d["sample_id"]] = d
for split in ("train", "dev"):
    d = pd.read_parquet(H + f"halo-data/screen_steps_v7/{split}.parquet", columns=["id", "action_type", "answer"])
    typed = d[d.action_type == "keyboard_type"]
    nxt = collections.Counter()
    for r in typed.itertuples():
        sid, step = r.id.rsplit(":", 1)
        s = int(step) + (1 if json.loads(r.answer).get("bbox") else 0)  # a merged row sits at the click's step
        t = TEXT.get(sid)
        later = [x for x in (t or {}).get("steps", []) if x["i"] > s]
        if not t: nxt["not found"] += 1
        elif not later: nxt["end"] += 1
        else:
            x = later[0]; key = (x.get("params") or {}).get("key")
            nxt[x["name"] + (f"({key})" if x["name"] == "keyboard_press" else "")] += 1
    print(split, "typing rows", len(typed), "the person's step after typing:", dict(nxt.most_common(6)))
c = configparser.ConfigParser(); c.read(os.path.expanduser("~/.cache/huggingface/stored_tokens"))
api = HfApi(token=c["hf_credit"]["hf_token"])
live = [j for j in api.list_jobs() if str(j.status.stage).split(".")[-1] in ("RUNNING", "SCHEDULING", "QUEUED")]
print("HF jobs running now:", len(live))
