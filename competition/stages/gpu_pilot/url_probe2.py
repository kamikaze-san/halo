import collections, gzip, json, os
H = os.path.expanduser("~/Downloads/")
TEXT = []
for line in gzip.open(H + "molmo-data/text/shard-00000.jsonl.gz", "rt"):
    TEXT.append(json.loads(line))
norm = lambda u: (u or "").rstrip("/")
c = collections.Counter()
for t in TEXT[:20000]:
    steps = t["steps"]
    for prev, s, after in zip([None] + steps[:-1], steps, steps[1:] + [None]):
        name = s["name"]
        if name == "goto":
            target = norm(s["params"].get("url"))
            c["goto"] += 1
            c["goto: own url == target"] += norm(s["url"]) == target
            if prev: c["goto: previous step url == target"] += norm(prev["url"]) == target; c["goto with previous"] += 1
        if name in ("scroll", "scroll_at") and prev and after:
            c["scroll"] += 1; c["scroll: own == previous"] += norm(s["url"]) == norm(prev["url"]); c["scroll: own == next"] += norm(s["url"]) == norm(after["url"])
        if name == "click" and prev and after:
            if norm(s["url"]) != norm(prev["url"]): c["click: own differs from previous"] += 1; prevname = prev["name"]; c[f"  ...previous action was {prevname}"] += 1
            if norm(s["url"]) != norm(after["url"]): c["click: next differs from own"] += 1
            c["click"] += 1
for k, v in c.items(): print(k, v)
ex = next(t for t in TEXT if any(x["name"] == "goto" for x in t["steps"][1:]))
for x in ex["steps"][:6]: print(x["i"], x["name"], (x["url"] or "")[:70], "| target", str(x["params"].get("url") or "")[:50])
