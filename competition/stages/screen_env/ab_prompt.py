"""Paired test of the system prompt on the states already sampled with prompt v1: same states, same k, same seeds.
Run: PYTHONPATH=<halo>:. python ab_prompt.py"""
import base64, collections, json, os
from concurrent.futures import ThreadPoolExecutor
import requests
from screen_step import SYSTEM_PROMPT, load_expected, parse_action, score_action
d = os.path.expanduser("~/Downloads/halo-data/molmo_states")
states = {s["id"]: s for s in map(json.loads, open(f"{d}/states.jsonl"))}
old = {r["id"]: r for r in map(json.loads, open(f"{d}/samples_promptv1.jsonl"))}
def run(i):
    s = states[i]; b64 = base64.b64encode(open(f"{d}/{s['image']}", "rb").read()).decode()
    user = [dict(type="text", text=f"Task: {s['task']}\nSteps so far:\n{s['history']}\nNext step JSON:"), dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + b64))]
    outs = []
    for j in range(4):
        r = requests.post("http://localhost:1234/v1/chat/completions", json=dict(model="gemma-4-26b-a4b-it-mlx", messages=[dict(role="system", content=SYSTEM_PROMPT), dict(role="user", content=user)], temperature=0.8, max_tokens=1500, reasoning_effort="none", seed=100 + j), timeout=600)
        r.raise_for_status(); outs.append(r.json()["choices"][0]["message"]["content"])
    return i, outs
with ThreadPoolExecutor(4) as ex: new = dict(ex.map(run, list(old)))
json.dump(new, open(f"{d}/ab_promptv2.json", "w"))
T = collections.defaultdict(lambda: [0, 0, 0, collections.Counter(), collections.Counter()])
for i, outs in new.items():
    s = states[i]
    e = load_expected(dict(name=s["human"], params=s["params"], bbox=s["bbox"], width=s["width"], height=s["height"]))
    for key in (e["name"], "ALL"):
        t = T[key]; t[0] += 1
        for col, oo in ((1, old[i]["outs"]), (2, outs)):
            t[col] += sum(score_action(parse_action(o), e, 20.0, "f1") for o in oo) / 4
            t[col + 2].update((parse_action(o) or {}).get("name") for o in oo)
print(f"{'type':18s} {'n':>4} {'v1':>6} {'v2':>6}")
for k, t in sorted(T.items(), key=lambda kv: -kv[1][0]): print(f"{k:18s} {t[0]:4d} {t[1]/t[0]:6.3f} {t[2]/t[0]:6.3f}")
print("actions chosen v1", dict(T["ALL"][3])); print("actions chosen v2", dict(T["ALL"][4])); print("on click states v1", dict(T["click"][3]), "\n                v2", dict(T["click"][4]))
