"""Browserless page-graph environment over a captured site (capture.py output). No browser, no network at run time.

  env = GraphEnv("out/books"); obs = env.reset(target_url); obs, reward, done, info = env.step({"action":"click","x":100,"y":200})
Actions: click{x,y} (image pixels), scroll{dy} (positive = down one step), back, done. Success = the current page is the target page.
`oracle_action()` gives the best next action from the current state (shortest path), also after a mistake: expert data at any state.
"""
from __future__ import annotations
import json, os, random
from collections import deque


class GraphEnv:
    def __init__(self, root):
        self.root = root; g = json.load(open(os.path.join(root, "graph.json"))); self.g = g
        self.states = g["states"]; self.pages = g["pages"]; self.page_url = {v: k for k, v in self.pages.items()}
        self.n_scroll = {}
        for s in self.states.values(): self.n_scroll[s["page"]] = max(self.n_scroll.get(s["page"], 0), s["k"] + 1)
        self.max_steps = 12

    # ---- transitions
    def hit(self, sid, x, y):
        """Topmost (smallest) stored box containing the point."""
        c = [b for b in self.states[sid]["boxes"] if b["x"] <= x <= b["x"] + b["w"] and b["y"] <= y <= b["y"] + b["h"]]
        return min(c, key=lambda b: b["w"] * b["h"]) if c else None

    def slice_for(self, pid, y):
        """The state of page pid whose window shows page-pixel y; None if no captured window does (a jump the graph
        cannot show is a dead click, not a landing somewhere else)."""
        for sid, s in self.states.items():
            if s["page"] == pid and s["scroll_y"] <= y < s["scroll_y"] + s["height"]:
                return sid
        return None

    def target_state(self, box, sid=None):
        """A same-page fragment link with a recorded jump target goes to the slice that shows the target (nowhere if none does); everything
        else as before (boxes without jump_y, and all graphs captured before it, behave exactly as they did)."""
        b = box or {}
        if sid is not None and b.get("jump_y") is not None and self.pages.get(b.get("href") or "") == self.states[sid]["page"]:
            return self.slice_for(self.states[sid]["page"], b["jump_y"])
        pid = self.pages.get(b.get("href") or "")
        return f"{pid}:0" if pid is not None else None

    def neighbours(self, sid):
        """[(action, next_sid)] with the click placed at each link's box centre; scrolls included."""
        s = self.states[sid]; out = []
        for b in s["boxes"]:
            t = self.target_state(b, sid)
            if not t or t == sid: continue
            x, y = b["x"] + b["w"] // 2, b["y"] + b["h"] // 2
            if self.target_state(self.hit(sid, x, y), sid) == t: out.append((dict(action="click", x=x, y=y), t))  # covered links are not offered
        k, p = s["k"], s["page"]
        if k + 1 < self.n_scroll[p]: out.append((dict(action="scroll", dy=1), f"{p}:{k + 1}"))
        if k > 0: out.append((dict(action="scroll", dy=-1), f"{p}:{k - 1}"))
        return out

    # ---- episode
    def reset(self, target_url, start_sid=None):
        self.target = target_url; self.sid = start_sid or f"{self.pages[self.g['start']]}:0"; self.hist = []; self.t = 0
        return self.obs()

    def obs(self):
        s = self.states[self.sid]; return dict(image=os.path.join(self.root, s["image"]), url=s["url"], step=self.t)

    def step(self, a):
        self.t += 1; info = {}; name = a.get("action")
        if name == "click":
            b = self.hit(self.sid, a["x"], a["y"]); t = self.target_state(b, self.sid) if b else None
            if t: self.hist.append(self.sid); self.sid = t
            else: info["noop"] = "no link there" if not b else "link leaves the captured site"
        elif name == "scroll":
            s = self.states[self.sid]; k = s["k"] + (1 if a.get("dy", 1) > 0 else -1)
            if 0 <= k < self.n_scroll[s["page"]]: self.hist.append(self.sid); self.sid = f"{s['page']}:{k}"
            else: info["noop"] = "cannot scroll"
        elif name == "back":
            if self.hist: self.sid = self.hist.pop()
        elif name == "done": return self.obs(), float(self.states[self.sid]["url"] == self.target), True, info
        ok = self.states[self.sid]["url"] == self.target
        return self.obs(), float(ok), ok or self.t >= self.max_steps, info

    # ---- expert
    def dist_to(self, target_url):
        """BFS distance (in actions) from every state to any state of the target page."""
        goal = [sid for sid, s in self.states.items() if s["url"] == target_url]; rev = {}
        for sid in self.states:
            for _, t in self.neighbours(sid): rev.setdefault(t, []).append(sid)
        d = {g: 0 for g in goal}; q = deque(goal)
        while q:
            u = q.popleft()
            for v in rev.get(u, []):
                if v not in d: d[v] = d[u] + 1; q.append(v)
        return d

    def oracle_action(self, d=None):
        d = d or self.dist_to(self.target); here = d.get(self.sid)
        if here == 0: return dict(action="done")
        best = [(a, t) for a, t in self.neighbours(self.sid) if d.get(t, 1e9) < (here if here is not None else 1e9)]
        return min(best, key=lambda at: d[at[1]])[0] if best else None

    def sample_task(self, rng, min_dist=2):
        start = f"{self.pages[self.g['start']]}:0"
        for _ in range(200):
            url = rng.choice([u for u in self.pages]); d = self.dist_to(url)
            if d.get(start, 0) >= min_dist: return url, d[start]
        return None, None
