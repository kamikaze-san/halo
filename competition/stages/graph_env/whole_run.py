"""Base-model local run over the whole-task episodes: drives the ScreenReplayEnvironment itself, so what we
test locally is what we train on. Needs graph_env/model_server.py running in the mlx venv for "run"; "oracle"
needs no model and must reach the goal on every episode (the builder's own gate). Resume-safe: finished
attempts are never redone. halo venv:

  PYTHONPATH=~/Downloads/halo-work/halo-private ~/Downloads/halo-work/halo/.venv-mac/bin/python whole_run.py \\
      oracle | run | report [--out DIR] [--episodes FILE] [--limit N] [--attempts 8] [--port 8123]

  run      8 attempts per episode (main + midway variants), one reply per turn at --temperature (default
           1.0, the training value: attempts differ and "differing scores" measures sampling variance;
           --temperature 0 gives identical greedy attempts, a determinism check). The prompt is the
           accumulated trajectory (every user text and reply, like the training observation) with the
           last two screenshots. Writes whole_task/run/attempts.jsonl (one row per finished attempt, with
           the per-turn log) and noops.jsonl (every action that did nothing: episode, attempt, turn,
           state, kind, action, point, the nearest element text within 60 px and its offset, the env's
           history line). Resume-safe per (config, episode, attempt).
  oracle   replays each episode once with a strictly distance-reducing action at every state; exits nonzero
           if any episode fails, printing where it stuck.
  report   per task: the 8 scores of the main episode and the furthest step reached, how many tasks have
           differing scores, where the failed attempts ended, and the noop counts per episode.
"""
import argparse, collections, json, os, sys, time
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.expanduser("~/Downloads/halo-work/halo-private"),
           os.path.abspath(os.path.join(_HERE, "..", "gemini", "scratch")), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from screen_replay import (  # noqa: E402  (halo venv: the env we train on, imported directly)
    EPISODE_KEY,
    ScreenReplayEnvironment,
    SYSTEM_PROMPT,
    _hit_box,
    _to_pixel,
    format_initial_prompt,
    system_prompt_for,
)
from halo.environments.episodes.episode_keys import SOLVE_RATE_KEY  # noqa: E402
from halo.environments.tasks.screen_step import parse_action  # noqa: E402


def run_dir(a):
    return os.path.join(a.out, "whole_task", "run")


def server_generate(port, system, prompt, images, temperature, max_tokens=600, timeout=3600):
    body = json.dumps(dict(system=system, prompt=prompt, images=images, temperature=temperature,
                           n=1, max_tokens=max_tokens)).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.load(r)
    except Exception as e:
        sys.exit(f"model server error ({e}); start graph_env/model_server.py in the mlx venv first")
    if "replies" not in out:
        sys.exit(f"model server error: {out.get('error')}")
    return out["replies"][0]


def dist_of(ep, sid):
    d = ep["states"].get(sid, {}).get("distance")
    return int(d) if d is not None else 10 ** 9


def near_text(ep, sid, action):
    """(text, offset px) of the box at the action's point on a graph state: the exact hit first, else the
    nearest actionable box within 60 px (screen_replay's own tolerance fallback), so a near-miss is
    nameable; ("", None) when nothing is near."""
    st = ep["states"][sid]
    if st.get("kind") != "graph" or not isinstance(action, dict):
        return "", None
    px_py = _to_pixel(action.get("point"), int(st["width"]), int(st["height"]))
    if not px_py:
        return "", None
    box = _hit_box(st.get("boxes", []), *px_py, tolerance_px=60.0)
    if not box:
        return "", None
    cx, cy = box["x"] + box["w"] / 2.0, box["y"] + box["h"] / 2.0
    return (box.get("text") or "")[:60], round(((cx - px_py[0]) ** 2 + (cy - px_py[1]) ** 2) ** 0.5, 1)


def topmost(st, i):
    b = st["boxes"][i]
    cx, cy = b["x"] + b["w"] / 2.0, b["y"] + b["h"] / 2.0
    hits = [x for x in st["boxes"] if x["x"] <= cx <= x["x"] + x["w"] and x["y"] <= cy <= x["y"] + x["h"]]
    return bool(hits) and min(hits, key=lambda x: x["w"] * x["h"]) is b


def oracle_reply(ep, sid):
    st = ep["states"][sid]
    w, h = int(st["width"]), int(st["height"])
    reply = lambda action: json.dumps({"thought": "step", "action": action})
    if st.get("kind") == "recorded":
        exp, p, b = st["expected"], st["expected"].get("params") or {}, st["expected"].get("bbox")
        if exp["name"] == "click":
            return reply({"name": "click", "point": [round((b[1] + b[3] / 2) / h * 1000, 2),
                                                     round((b[0] + b[2] / 2) / w * 1000, 2)]})
        if exp["name"] == "keyboard_type":
            pt = [round((b[1] + b[3] / 2) / h * 1000, 2), round((b[0] + b[2] / 2) / w * 1000, 2)] if b else [500, 500]
            return reply({"name": "keyboard_type", "point": pt, "text": p["text"]})
        if exp["name"] == "keyboard_press":
            return reply({"name": "keyboard_press", "key": p.get("key")})
        if exp["name"] == "scroll":
            return reply({"name": "scroll", "direction": "down" if p.get("delta_y", 0) >= 0 else "up"})
        if exp["name"] == "goto":
            return reply({"name": "goto", "url": p.get("url")})
        if exp["name"] == "send_msg_to_user":
            return reply({"name": "send_msg_to_user", "text": p.get("msg", "")})
        raise AssertionError(f"unexpected recorded action {exp['name']!r}")
    d0 = dist_of(ep, sid)
    for i, b in enumerate(st.get("boxes", [])):
        for sub in b.get("submits") or ():
            if dist_of(ep, sub["next_state"]) < d0 and b.get("tag") in ("INPUT", "TEXTAREA") and topmost(st, i):
                cx, cy = b["x"] + b["w"] / 2.0, b["y"] + b["h"] / 2.0
                return reply({"name": "keyboard_type", "point": [round(cy / h * 1000, 2), round(cx / w * 1000, 2)],
                              "text": sub["text"]})
        nxt = b.get("next_state")
        if nxt and nxt != sid and dist_of(ep, nxt) < d0 and topmost(st, i):
            cx, cy = b["x"] + b["w"] / 2.0, b["y"] + b["h"] / 2.0
            return reply({"name": "click", "point": [round(cy / h * 1000, 2), round(cx / w * 1000, 2)]})
    for direction in ("down", "up"):
        nxt = (st.get("scroll") or {}).get(direction)
        if nxt and dist_of(ep, nxt) < d0:
            return reply({"name": "scroll", "direction": direction})
    raise AssertionError(f"no oracle action at {sid} (distance {d0})")


def _msg_text(m):
    content = getattr(m, "content", None)
    if content is None:
        try:
            content = m["content"]
        except Exception:
            return ""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content
                   if isinstance(p, dict) and p.get("type") == "text" and p.get("text"))


def run_episode(env, ep, get_reply, noop_sink=None, meta=None):
    ids, [step] = env.reset([format_initial_prompt(ep)], [{EPISODE_KEY: ep}])
    rs = step.trajectory.info["_replay"]
    try:
        best = dist_of(ep, rs["cur_state"])
        turns, imgs = [], []
        while not step.done:
            sid = rs["cur_state"]
            st = ep["states"][sid]
            img = st.get("image_path")
            img = img if (img and os.path.isabs(img)) else os.path.join(rs["images_root"], img)
            imgs.append(img)
            # the training observation: every user text and every reply of the trajectory, plus the last
            # two screenshots (screen_replay.observation_view keeps 2 images in view)
            convo = []
            for m in step.trajectory.messages:
                role = getattr(m, "role", None)
                if role == "system":
                    continue
                text = _msg_text(m)
                if text:
                    convo.append(f"{'User' if role == 'user' else 'Assistant'}: {text}")
            reply = get_reply("\n\n".join(convo), imgs[-2:], sid)
            [step] = env.step(ids, [reply])
            new_sid = rs["cur_state"]
            action = parse_action(reply)
            moved = new_sid != sid
            best = min(best, dist_of(ep, new_sid))
            hit_text, hit_off = near_text(ep, sid, action)
            row = dict(turn=len(turns) + 1, state=sid, kind=st.get("kind"), action=action, moved=moved,
                       hit_text=hit_text, hit_off=hit_off, history=rs["history"][-1])
            turns.append(row)
            if noop_sink is not None and not moved:
                noop_sink(dict(meta or {}, **row))
        info = step.trajectory.info
        return dict(reward=step.trajectory.total_reward, solved=bool(info.get(SOLVE_RATE_KEY)),
                    end=rs["cur_state"], end_url=ep["states"][rs["cur_state"]].get("url"),
                    best_closed=max(0, ep["start_distance"] - best), turns=len(turns),
                    cut_short=bool(rs.get("cut_short")), turn_rows=turns)
    finally:
        env.cleanup(ids)


def load_episodes(a):
    path = a.episodes or os.path.join(a.out, "whole_task", "episodes.jsonl")
    eps = [json.loads(x) for x in open(path) if x.strip()]

    def kind(e):
        eid = e["episode_id"]
        for s in ("gm2", "gm3", "m2", "m3"):
            if eid.endswith(s):
                return s
        return "g" if eid.endswith("g") else "main"  # wtNNg: the graph-only family

    if a.kinds != "all":
        want = set(a.kinds.split(","))
        eps = [e for e in eps if kind(e) in want]
    return eps[: a.limit] if a.limit else eps


def cmd_oracle(a):
    eps = load_episodes(a)
    bad = 0
    for ep in eps:
        # the wrapper cap is the training config's max_turns; the episode's own max_turns field governs
        # (screen_replay honours it per episode), so the local run reproduces training's shape exactly
        env = ScreenReplayEnvironment(images_root=a.out, max_turns=a.env_max_turns,
                                      click_tolerance_px=a.click_tolerance_px, text_match="f1")
        try:
            rec = run_episode(env, ep, lambda prompt, images, sid: oracle_reply(ep, sid))
        except AssertionError as e:
            print(f"ORACLE FAIL {ep['episode_id']}: {e}")
            bad += 1
            continue
        mark = "ok" if rec["reward"] == 1.0 else f"FAIL reward {rec['reward']}"
        print(f"{ep['episode_id']}: dist {ep['start_distance']} {mark} in {rec['turns']} turns "
              f"(closed {rec['best_closed']}, end {rec['end_url'][:60] if rec['end_url'] else rec['end']})")
        bad += rec["reward"] != 1.0
    print(f"ORACLE {'OK' if not bad else 'FAILED'}: {len(eps) - bad}/{len(eps)} episodes reach the goal")
    sys.exit(1 if bad else 0)


def cfg_tag(a):
    """The run configuration in the attempt rows and the resume key: changing temperature, max tokens or
    click tolerance must start a fresh set of attempts instead of skipping everything."""
    return f"t{a.temperature:g}-m{a.max_tokens}-c{a.click_tolerance_px:g}"


def cmd_run(a):
    eps = load_episodes(a)
    cfg = cfg_tag(a)
    os.makedirs(run_dir(a), exist_ok=True)
    attempts_path = os.path.join(run_dir(a), "attempts.jsonl")
    noops_path = os.path.join(run_dir(a), "noops.jsonl")
    done = set()
    if os.path.exists(attempts_path):
        for x in open(attempts_path):
            try:
                r = json.loads(x)
            except json.JSONDecodeError:
                continue  # a partially written line after a crash: skip, the attempt reruns
            if r.get("episode_id"):
                done.add((r.get("cfg"), r["episode_id"], int(r["attempt"])))
    noop_f = open(noops_path, "a")
    t0, n_done = time.time(), 0
    for ep in eps:
        for attempt in range(1, a.attempts + 1):
            if (cfg, ep["episode_id"], attempt) in done:
                continue
            env = ScreenReplayEnvironment(images_root=a.out, max_turns=a.env_max_turns,
                                           click_tolerance_px=a.click_tolerance_px, text_match="f1")
            meta = dict(episode=ep["episode_id"], attempt=attempt, sample_id=ep.get("sample_id"), host=ep.get("host"))

            def sink(row, meta=meta):
                noop_f.write(json.dumps({**meta, **row}) + "\n")
                noop_f.flush()

            sys_prompt = system_prompt_for(ep, SYSTEM_PROMPT)  # the prompt the env shows this episode
            rec = run_episode(env, ep,
                              lambda prompt, images, sid: server_generate(a.port, sys_prompt, prompt,
                                                                           images, a.temperature, a.max_tokens),
                              sink, meta)
            row = dict(meta, cfg=cfg_tag(a), reward=rec["reward"], solved=rec["solved"], end=rec["end"],
                       end_url=rec["end_url"], start_distance=ep["start_distance"],
                       best_closed=rec["best_closed"], turns=rec["turns"], cut_short=rec["cut_short"],
                       turn_log=rec["turn_rows"])
            with open(attempts_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            n_done += 1
            print(f"{ep['episode_id']} attempt {attempt}: reward {rec['reward']} closed {rec['best_closed']} "
                  f"turns {rec['turns']} end {(rec['end_url'] or '')[:50]}  {int(time.time() - t0)}s "
                  f"({n_done} this run)", flush=True)
    noop_f.close()
    print("DONE run; now: whole_run.py report")


def cmd_report(a):
    path = os.path.join(run_dir(a), "attempts.jsonl")
    rows = []
    if os.path.exists(path):
        for x in open(path):
            try:
                rows.append(json.loads(x))
            except json.JSONDecodeError:
                continue
    if not rows:
        sys.exit("no attempts yet; run whole_run.py run first")
    for cfg in sorted({r.get("cfg") or "?" for r in rows}):
        differing = 0
        rs_cfg = [r for r in rows if (r.get("cfg") or "?") == cfg]
        by_ep = collections.defaultdict(list)
        for r in rs_cfg:
            by_ep[r["episode_id"]].append(r)
        print(f"=== config {cfg} (temperature-maxtokens-clicktolerance): {len(by_ep)} episodes")
        for eid in sorted(by_ep):
            rs = sorted(by_ep[eid], key=lambda r: r["attempt"])
            scores = [round(r["reward"], 4) for r in rs]
            tag = eid[-2:] if eid.endswith(("m2", "m3")) else "main"
            print(f"{eid} ({tag}) {(rs[0].get('sample_id') or '')[:12]} {(rs[0].get('host') or '')[:26]:26s} "
                  f"scores {scores} furthest {max(r['best_closed'] for r in rs)}/{rs[0].get('start_distance', '?')} "
                  f"solved {sum(r['solved'] for r in rs)}/{len(rs)}")
            if len(set(scores)) > 1:
                differing += 1
            for r in rs:
                if r["solved"]:
                    continue
                tl = r.get("turn_log") or []
                cnt = collections.Counter(t["state"] for t in tl)
                stall, stall_n = (cnt.most_common(1)[0] if cnt else ("?", 0))
                acts = collections.Counter((t.get("action") or {}).get("name")
                                           for t in tl if t["state"] == stall)
                print(f"    attempt {r['attempt']}: reward {r['reward']} closed {r['best_closed']} "
                      f"turns {r['turns']}; stalled {stall_n}x at {stall} trying {dict(acts)}; "
                      f"ended at {(r.get('end_url') or r.get('end') or '')[:70]}")
        mains = [eid for eid in by_ep if not eid.endswith(("m2", "m3"))]
        solved = sum(any(r["solved"] for r in by_ep[eid]) for eid in mains)
        mean = sum(r["reward"] for eid in mains for r in by_ep[eid]) / max(1, sum(len(by_ep[eid]) for eid in mains))
        print(f"tasks {len(mains)}; any-attempt solved {solved}/{len(mains)}; main mean reward {mean:.3f}; "
              f"episodes with differing scores {differing}")
    noops_path = os.path.join(run_dir(a), "noops.jsonl")
    if os.path.exists(noops_path):
        counts = collections.Counter(json.loads(x)["episode"] for x in open(noops_path) if x.strip())
        print("no-ops per episode (details in whole_task/run/noops.jsonl):", dict(counts.most_common(10)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("oracle", "run", "report"))
    ap.add_argument("--out", default=os.path.expanduser("~/Downloads/halo-data/whole_trial"))
    ap.add_argument("--episodes", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--kinds", default="all", help="all | comma list of main,m2,m3,g,gm2,gm3")
    ap.add_argument("--attempts", type=int, default=8)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--click-tolerance-px", type=float, default=20.0)
    ap.add_argument("--env-max-turns", type=int, default=10,
                    help="the env wrapper's cap, as in the training config; each episode's own "
                         "max_turns field governs (screen_replay honours it per episode)")
    a = ap.parse_args()
    dict(oracle=cmd_oracle, run=cmd_run, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
