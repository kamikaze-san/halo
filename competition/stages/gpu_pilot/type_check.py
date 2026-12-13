import collections, gzip, json, os, re
import pandas as pd
H = os.path.expanduser("~/Downloads/")
dev = pd.read_parquet(H + "halo-data/screen_steps_v6/dev.parquet", columns=["id", "prompt", "answer", "action_type", "host"])
train = pd.read_parquet(H + "halo-data/screen_steps_v6/train.parquet", columns=["id", "prompt", "answer", "action_type", "host"])

def last_step(prompt):
    body = prompt.split("Steps so far:\n", 1)[1].rsplit("\nNext step JSON:", 1)[0]
    if body.strip() == "none":
        return "none"
    found = re.findall(r"(?m)^\d+\. (\w+)\(", body)
    return found[-1] if found else "?"

for name, df in (("practice", dev), ("train", train)):
    typed = df[df.action_type == "keyboard_type"]
    c = collections.Counter(last_step(p) for p in typed.prompt)
    print(name, "rows", len(df), "human typed", len(typed), "previous step:", dict(c.most_common()))

TEXT = {}
for f in sorted(os.listdir(H + "molmo-data/text")):
    if f.endswith(".jsonl.gz"):
        for line in gzip.open(H + "molmo-data/text/" + f, "rt"):
            d = json.loads(line); TEXT[d["sample_id"]] = d

def reply_map(path):
    out = {}
    for line in open(path):
        d = json.loads(line); out[d["id"]] = d
    return out
U = reply_map(H + "halo-data/main1_replies/exact_untrained.jsonl")
T = reply_map(H + "halo-data/main1_replies/exact_trained.jsonl")

def name_of(rec):
    text = rec.get("reply") or rec.get("text") or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0))["action"]["name"]
    except Exception:
        return None

def next_human(rid):
    sid, step = rid.rsplit(":", 1)
    t = TEXT.get(sid)
    if not t:
        return "not found"
    later = [s for s in t["steps"] if s["i"] > int(step)]
    return later[0]["name"] if later else "end"

clicks = dev[dev.action_type == "click"]
group = [r for r in clicks.itertuples() if r.id in U and name_of(U[r.id]) == "keyboard_type"]
print("practice click rows", len(clicks), "untrained typed on", len(group))
print("person's NEXT step after that click:", dict(collections.Counter(next_human(r.id) for r in group)))
print("all practice click rows, person's next step:", dict(collections.Counter(next_human(r.id) for r in clicks.itertuples())))
tc = [r for r in group if name_of(T.get(r.id, {})) == "click"]
print("of the 21: trained clicks", len(tc), "right", sum(1 for r in tc if T[r.id]["reward"] >= 1), "| of those, person typed next:", sum(next_human(r.id) == "keyboard_type" for r in tc))
typed_rows = dev[dev.action_type == "keyboard_type"]
print("practice typing rows: untrained right", sum(U[i]["reward"] >= 1 for i in typed_rows.id), "trained right", sum(T[i]["reward"] >= 1 for i in typed_rows.id),
      "| trained clicks again there:", sum(name_of(T[i]) == "click" for i in typed_rows.id), "untrained:", sum(name_of(U[i]) == "click" for i in typed_rows.id))
