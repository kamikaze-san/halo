"""Sanity test: the oracle must solve every sampled task; a random clicker should mostly fail."""
import random, sys
from env import GraphEnv
env = GraphEnv(sys.argv[1]); rng = random.Random(0); solved = rand_solved = n = 0; lens = []
for i in range(40):
    url, dist = env.sample_task(rng)
    if url is None: break
    n += 1; env.reset(url); d = env.dist_to(url); done = False
    for _ in range(env.max_steps):
        a = env.oracle_action(d)
        if a is None: break
        _, r, done, _ = env.step(a)
        if done: break
    solved += int(done and r == 1.0); lens.append(dist)
    env.reset(url); ok = False
    for _ in range(env.max_steps):
        s = env.states[env.sid]; b = rng.choice(s["boxes"]) if s["boxes"] else None
        _, r, ok, _ = env.step(dict(action="click", x=b["x"] + 1, y=b["y"] + 1) if b else dict(action="scroll", dy=1))
        if ok: break
    rand_solved += int(r == 1.0)
print(f"tasks {n}: oracle solved {solved}, random-click solved {rand_solved}; mean shortest path {sum(lens)/max(len(lens),1):.1f} actions; pages {len(env.pages)}, states {len(env.states)}")
