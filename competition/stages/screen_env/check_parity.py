"""screen_step's scoring against the generator's rule rewards on every sample collected so far.
Expected differences: send_msg_to_user only (the generator credits any message; screen_step compares the text)."""
import collections, json, os
from screen_step import load_expected, parse_action, score_action
d = os.path.expanduser("~/Downloads/halo-data/molmo_states")
states = {s["id"]: s for s in map(json.loads, open(f"{d}/states.jsonl"))}
diff = collections.Counter(); n = collections.Counter(); drop = collections.Counter(); by = collections.defaultdict(list); examples = []
for r in map(json.loads, open(f"{d}/samples.jsonl")):
    s = states[r["id"]]
    try: e = load_expected(dict(name=s["human"], params=s["params"], bbox=s["bbox"], width=s["width"], height=s["height"]))
    except ValueError: drop[s["human"]] += 1; continue
    strict = [score_action(parse_action(o), e) for o in r["outs"]]; len_ = [score_action(parse_action(o), e, 20.0, "f1") for o in r["outs"]]
    n[e["name"]] += 1; by[e["name"]].append((strict, len_))
    for mine, theirs, tag in ((strict, r["strict"], "strict"), (len_, r["lenient"], "lenient")):
        if any(abs(a - b) > 0.006 for a, b in zip(mine, theirs)):
            diff[(e["name"], tag)] += 1
            if e["name"] != "send_msg_to_user": examples.append((e["name"], tag, mine, theirs, r["outs"][0][:200]))
print("states", dict(n), "ungradable", dict(drop)); print("states whose rewards differ", dict(diff))
for x in examples[:5]: print(x)
tot_s, tot_l, mixed, N = 0, 0, 0, 0
print(f"{'type':18s} {'states':>6} {'strict':>7} {'lenient':>8} {'mixed(lenient)':>15}")
for k, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
    st = sum(sum(a)/len(a) for a, _ in v)/len(v); le = sum(sum(b)/len(b) for _, b in v)/len(v); m = sum(len(set(b)) > 1 for _, b in v)
    print(f"{k:18s} {len(v):6d} {st:7.3f} {le:8.3f} {m:9d} ({m/len(v):.0%})"); tot_s += st*len(v); tot_l += le*len(v); mixed += m; N += len(v)
print(f"{'ALL':18s} {N:6d} {tot_s/N:7.3f} {tot_l/N:8.3f} {mixed:9d} ({mixed/N:.0%})")
