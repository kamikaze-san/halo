"""For each episode changed by search capture: typing the captured query into the source box must land in the new state in the REAL env
(_step_graph), and from there the oracle must reach the goal. Usage: test_search_route.py <export_j dir> <search-capture dir>"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.expanduser("~/Downloads/halo-work/halo-private"), os.path.join(HERE, "..", "graph_env"), os.path.join(HERE, "..", "gemini", "scratch")]
import pyarrow.parquet as pq
from test_screen_replay import oracle_reply_for_state
from screen_replay import ScreenReplayEnvironment
d, cap = sys.argv[1:3]; targets = {t["episode_id"]: t for t in json.load(open(os.path.join(cap, "targets.json")))}
rep = {e["episode_id"]: e for e in json.load(open(os.path.join(cap, "out_full", "report.json")))["episodes"]}
env = ScreenReplayEnvironment(max_turns=13); ok = bad = 0
for r in pq.read_table(os.path.join(d, "train.parquet")).to_pylist():
    e = json.loads(r["answer"]); eid = r["id"]
    if rep.get(eid, {}).get("verdict") != "useful" or not any(k.startswith("gsc") for k in e["states"]): continue
    t = targets[eid]; src = e["states"][rep[eid]["source_state"]]; new = rep[eid]["new_state"]
    box = next(b for b in src["boxes"] if any(s["next_state"] == new for s in (b.get("submits") or [])))
    w, h = src["width"], src["height"]; cx, cy = box["x"] + box["w"] / 2, box["y"] + box["h"] / 2
    act = {"name": "keyboard_type", "point": [round(cy / h * 1000, 2), round(cx / w * 1000, 2)], "text": t["query"]}
    nxt, note = env._step_graph(e, src, act)
    path_ok = False
    if nxt == new:
        cur, n = new, 0
        while cur not in e["goal_states"] and n < 12:
            try: rep_json = json.loads(oracle_reply_for_state(e, cur)); 
            except RuntimeError: break
            a = rep_json["action"]; st = e["states"][cur]
            step = env._step_recorded if st["kind"] == "recorded" else env._step_graph
            nn, _ = step(e, st, a)
            if nn is None: break
            cur, n = nn, n + 1
        path_ok = cur in e["goal_states"]
    status = "OK" if (nxt == new and path_ok) else "FAIL"; ok += status == "OK"; bad += status != "OK"
    print(f"{status:4s} {eid:26s} query {t['query']!r:34s} lands in new state: {nxt == new} | goal reachable from it: {path_ok} | {note[:60] if nxt != new else ''}")
print(f"\n{ok} ok, {bad} fail"); sys.exit(1 if bad else 0)
