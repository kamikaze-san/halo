"""Does the captured MDN graph give a usable training signal for the untrained Gemma 4 (MLX 4-bit, thinking off, 1120
image tokens, screen_step prompt)?  RULE (RESULTS_halo.md §143), written before the run:
  mixed:  30 states (seed 0) along the expert's path to random targets, 8 replies each at temperature 1. A reply scores 1
          if its action lands on a screen closer to the target. Usable if at least 8 of 30 states are mixed (>= 25%).
  greedy: 15 tasks from the start page, temperature 0, at most 20 steps; success = the target page is reached.
          Room to train if 3 to 11 of 15 succeed (20-70%).
goto is not carried out (the model could type the page's address from memory). Resume-safe.
  python gemma_graph.py mixed|greedy|score [--links-only | --clean | --pylib | --described]"""
import collections, json, os, random, re, sys, time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "echo_env"), os.path.join(HERE, "..", "setup_test")]
from env import GraphEnv
from run import entry, parse

DESCRIBED = "--described" in sys.argv  # Python docs, the page described instead of named (§179); greedy only
PYLIB = DESCRIBED or "--pylib" in sys.argv  # second site: Python library docs, realigned Firecrawl capture (realign.py, §170)
CLEAN = "--clean" in sys.argv  # right-hand column painted out (no_sidebar.py, §164) and click areas realigned (shift_x.py, §175)
LINKS = PYLIB or CLEAN or "--links-only" in sys.argv  # search painted out and the task says so (RESULTS_halo.md §145)
ROOT = os.path.expanduser("~/Downloads/halo-data/graphs/" + ("pylib_fix" if PYLIB else "mdn_aligned" if CLEAN else "mdn_links" if LINKS else "mdn_full"))
D = os.path.expanduser("~/Downloads/halo-data/graph_gemma" + ("_pylib_described" if DESCRIBED else "_pylib" if PYLIB else "_aligned" if CLEAN else "_links" if LINKS else ""))
NOTE = " The site search is not available here; get there with the links on the pages." if LINKS else ""
K, STATES, TASKS, STEPS, WINDOW = 8, 30, 15, 20, 6
env = GraphEnv(ROOT)


def title(url):
    t = env.states[f"{env.pages[url]}:0"]["title"]
    return re.sub(r" \S Python [\d.]+ documentation$", "", t).replace(" | MDN", "").replace(" - HTML", "")


def task_text(url):
    if DESCRIBED:
        with open(os.path.join(HERE, "pylib_described.json")) as f:
            return f"Find the Python documentation page of the standard library module for {json.load(f)[url.rsplit('/', 1)[-1]]}, and open it.{NOTE}"
    return f"Find the {'Python' if PYLIB else 'MDN'} documentation page titled \"{title(url)}\" and open it.{NOTE}"


def box_text(sid, action):
    point = action.get("point")
    s = env.states[sid]
    b = env.hit(sid, point[1] / 1000 * s["width"], point[0] / 1000 * s["height"]) if good(point) else None
    return (b or {}).get("text", "")


def good(point):
    return isinstance(point, list) and len(point) == 2 and all(isinstance(v, (int, float)) for v in point)


def move(sid, action):
    """The state after a parsed action; the same state when it does nothing."""
    if not action:
        return sid
    s = env.states[sid]
    if action.get("name") == "click" and good(action.get("point")):
        b = env.hit(sid, action["point"][1] / 1000 * s["width"], action["point"][0] / 1000 * s["height"])
        return (env.target_state(b, sid) if b else None) or sid  # fragment links (jump_y) go to their slice
    if action.get("name") == "scroll":
        k = s["k"] + (1 if action.get("direction") == "down" else -1)
        return f"{s['page']}:{k}" if 0 <= k < env.n_scroll[s["page"]] else sid
    return sid


def sample_states():
    rng, out, seen = random.Random(0), [], set()
    while len(out) < STATES:
        url, _ = env.sample_task(rng)
        d = env.dist_to(url)
        env.reset(url)
        path = [(env.sid, [])]
        for _ in range(40):
            a = env.oracle_action(d)
            if a is None or a["action"] == "done":
                break
            sid = env.sid
            said = f"{len(path)}. click() - I clicked \"{env.hit(sid, a['x'], a['y']).get('text', '')[:60]}\"." if a["action"] == "click" \
                else f"{len(path)}. scroll({'down' if a['dy'] > 0 else 'up'}) - I scrolled to look further."
            _, _, done, _ = env.step(a)
            if done:
                break
            path.append((env.sid, path[-1][1] + [said]))
        sid, history = rng.choice(path)
        if (url, sid) not in seen and d.get(sid, 0) > 0:
            seen.add((url, sid))
            out.append(dict(key=f"{url}|{sid}", url=url, sid=sid, history=history, distance=d[sid]))
    return out


def load_model():
    import type_point_check as T
    import run_arms as R
    from screen_render import render
    from PIL import Image
    print("free before load", T.guard(70, "before load"), "%", flush=True)
    import mlx.core as mx
    from mlx_vlm import generate, load
    mx.set_cache_limit(2 * 1024 ** 3)
    model, processor = load(R.MODEL)
    processor.image_processor.max_soft_tokens = 1120

    def ask(sid, url, history, temperature):
        T.guard(15, "during run")
        prompt = "Task: {}\nSteps so far:\n{}\nNext step JSON:".format(task_text(url), "\n".join(history[-WINDOW:]) or "none")
        image = Image.open(os.path.join(ROOT, env.states[sid]["image"])).convert("RGB")
        return generate(model, processor, render(prompt, T.SYSTEM, True), image=[image], max_tokens=300, temperature=temperature, verbose=False).text

    return ask, mx


def lines(name):
    path = f"{D}/{name}.jsonl"
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def mixed():
    os.makedirs(D, exist_ok=True)
    done = {r["key"] for r in lines("mixed")}
    ask, mx = load_model()
    mx.random.seed(0)
    started = time.time()
    for n, s in enumerate(sample_states(), 1):
        if s["key"] in done:
            continue
        d = env.dist_to(s["url"])
        replies, rewards = [], []
        for _ in range(K):
            text = ask(s["sid"], s["url"], s["history"], 1.0)
            action, _ = parse(text)
            after = move(s["sid"], action)
            replies.append(text)
            rewards.append(int(d.get(after, 10 ** 9) < s["distance"]))
        with open(f"{D}/mixed.jsonl", "a") as out:
            out.write(json.dumps(dict(s, replies=replies, rewards=rewards)) + "\n")
        print(f"state {n}/{STATES}: rewards {sum(rewards)}/{K}  distance {s['distance']}  {(time.time() - started) / 60:.1f} min", flush=True)
    print("DONE mixed")


def greedy():
    os.makedirs(D, exist_ok=True)
    done = {r["url"] for r in lines("greedy")}
    ask, _ = load_model()
    rng, tasks = random.Random(1), []
    while len(tasks) < TASKS:
        url, dist = env.sample_task(rng)
        if url not in [t[0] for t in tasks]:
            tasks.append((url, dist))
    started = time.time()
    for url, dist in tasks:
        if url in done:
            continue
        env.reset(url)
        sid, history, steps, won, said = env.sid, [], [], False, False
        for n in range(1, STEPS + 1):
            text = ask(sid, url, history, 0.0)
            action, thought = parse(text)
            steps.append(dict(sid=sid, raw=text))
            if action is None or action.get("name") == "send_msg_to_user":
                said = bool(action)
                break
            if action.get("name") == "click":
                thought = thought or box_text(sid, action)
            sid = move(sid, action)
            history.append(entry(n, action, thought))
            if env.states[sid]["url"] == url:
                won = True
                break
        with open(f"{D}/greedy.jsonl", "a") as out:
            out.write(json.dumps(dict(url=url, shortest=dist, success=won, said_done=said, steps=steps)) + "\n")
        print(f"{title(url)[:50]}: success={won} steps={len(steps)} shortest={dist}  {(time.time() - started) / 60:.1f} min", flush=True)
    print("DONE greedy")


def score():
    m, g = lines("mixed"), lines("greedy")
    if m:
        mix = sum(0 < sum(r["rewards"]) < K for r in m)
        print(f"mixed: states {len(m)}/{STATES}: mixed {mix}, all closer {sum(sum(r['rewards']) == K for r in m)}, none closer {sum(sum(r['rewards']) == 0 for r in m)}")
        kinds = collections.Counter((parse(t)[0] or {}).get("name", "unreadable") for r in m for t in r["replies"])
        print("  replies by action:", dict(kinds))
        if len(m) == STATES:
            print("  RULE:", "usable signal" if mix >= 8 else "too few mixed states")
    if g:
        won = sum(r["success"] for r in g)
        print(f"greedy: tasks {len(g)}/{TASKS}: success {won}, said done without reaching {sum(r['said_done'] and not r['success'] for r in g)}")
        if len(g) == TASKS:
            print("  RULE:", "room to train" if 3 <= won <= 11 else "too easy" if won > 11 else "too hard from the start")


if __name__ == "__main__":
    {"mixed": mixed, "greedy": greedy, "score": score}[sys.argv[1]]()
