"""Browserless environment that replays one recorded MolmoWeb trajectory over the captured page graph of its batch
(molmo_capture.py output). One episode = one recording: the model starts on the first recorded address with the
recorded instruction as its task; actions are screen_step (click, scroll, keyboard_type, send_msg_to_user), the same
format gemma_graph.py scores. Rewards, a pure function of the state and the reply:
  link click    1 iff the clicked box leads to the NEXT recorded address (in recording order); 0 otherwise. A wrong
                link still navigates, as on the MDN graph -- the episode is recovery practice, not a locked path.
  scroll        as on the MDN graph: 1 iff the new slice is closer (BFS distance over links + recorded submit edges)
                to the goal (the last recorded address); invalid scrolls stay put and score 0.
  keyboard_type 1 iff the point hits a stored INPUT/TEXTAREA box on a page from which the person submitted, and the
  (submit)       text equals the person's query after normalisation (lower case, punctuation dropped, word sequence)
                  or token-F1 >= 0.8; then the page becomes the recorded result page. Otherwise nothing happens, 0.
  send_msg_     the answer step: token-F1 against the recorded answer, paid only if the model is on the goal page.
  to_user       Needs an answers file (sample_id -> answer text); without it the step ends the episode and the reward
                is 0 with info["answer_scored"] = False.
What is NOT possible (there is no server behind a capture): a different query than the person's, filters, dropdowns,
pop-ups, date pickers, pagination buttons, login -- only the recorded transitions exist. Mid-recording goto/browser_nav
units cannot be replayed (no goto action; they are skipped by the expected-address pointer and reported).
  python3 molmo_env.py selftest <out dir> [--answers answers.tsv]   (no model: replays every recording, expects 1s)"""
import collections, json, os, re, sys
from urllib.parse import unquote_plus, urlsplit

from env import GraphEnv
from traj_feasibility import norm as tnorm

ANSWER_F1 = 0.5  # written before any run; revisit once real answers exist
WORDS = re.compile(r"[a-z0-9]+")
TRACKING_EXACT = {"_gl", "fbclid", "gclid", "ocid", "cvid", "srsltid", "wfExp", "intcmp"}  # session/campaign/experiment ids
TRACKING_PREFIX = ("_ga", "utm_")  # _ga, _ga_*, utm_source, ... -- dropping these cannot merge two real pages


def words(text):
    return WORDS.findall(str(text).lower())


def f1(a, b):
    A, B = collections.Counter(words(a)), collections.Counter(words(b))
    same = sum((A & B).values())
    return 2 * same / (sum(A.values()) + sum(B.values())) if same else 0.0


def same_query(typed, recorded):
    return bool(recorded) and (words(typed) == words(recorded) or f1(typed, recorded) >= 0.8)


def strip_tracking(addr):
    """A trajectory-normalised address without tracking parameters; meaningful ones (q, query, id, page, batch, ...)
    stay. Used only as a fallback after the exact match, never to merge graph pages."""
    base, _, query = addr.partition("?")
    if not query:
        return addr
    keep = [kv for kv in query.split("&")
            if not (kv.split("=")[0] in TRACKING_EXACT or any(kv.startswith(p) for p in TRACKING_PREFIX))]
    return base + "?" + "&".join(keep)


def unwrapped(href):
    """Landing addresses inside click-through wrapper parameters (google /url?q=..., vsearch ...url=...): only the
    named wrapper parameters, only when the target is another host's http address. Clicking the wrapper really does
    land there, so this is fidelity, not a guess."""
    addr = tnorm(href or "")
    base, _, query = addr.partition("?")
    wrapper_host = base.split("/")[0]
    out = []
    for kv in query.split("&") if query else []:
        key, _, value = kv.partition("=")
        target = unquote_plus(value)
        if key in ("url", "u", "q") and target.startswith(("http://", "https://")) \
                and urlsplit(target).netloc.lower().removeprefix("www.") != wrapper_host:
            out.append(tnorm(target))
    return out


def good(point):
    return isinstance(point, list) and len(point) == 2 and all(isinstance(v, (int, float)) for v in point)


class MolmoEnv(GraphEnv):
    def __init__(self, root, answers=None, max_steps=15):
        super().__init__(root)  # graph.json: pages keyed by the trajectory-normalised address; states' url the same
        self.trajs = {t["sample_id"]: t for t in map(json.loads, open(os.path.join(root, "traj.jsonl")))}
        self.submits = {}
        for t in self.trajs.values():
            for u in t["units"]:
                if u["kind"] == "submit" and u.get("text"):
                    self.submits.setdefault(u["src"], []).append((u["text"], u["dst"]))
        self.answers = dict(csv_answers(answers)) if answers else {}
        self.max_steps = max_steps
        self.by_clean = {}
        for url, pid in self.pages.items():  # fallback index: tracking-stripped page keys; ambiguous ones never match
            clean = strip_tracking(url)
            if clean in self.by_clean and self.by_clean[clean] != pid:
                self.by_clean[clean] = None
            else:
                self.by_clean[clean] = pid

    def resolve(self, href):
        """The page id a box's href leads to: exact match, then tracking-tolerant (only if unambiguous), then
        click-through wrapper targets. None when nothing matches -- a missing match beats a wrong one."""
        addr = tnorm(href or "")
        if addr in self.pages:
            return self.pages[addr]
        clean = strip_tracking(addr)
        if clean in self.by_clean:
            return self.by_clean[clean]  # None when two pages differ only by tracking: no match rather than a wrong one
        for target in unwrapped(href):
            pid = self.pages.get(target)
            if pid is None and strip_tracking(target) in self.by_clean:
                pid = self.by_clean[strip_tracking(target)]
            if pid is not None:
                return pid
        return None

    def target_state(self, box, sid=None):
        """As env.py, but addresses match on the trajectory normalisation (no scheme)."""
        b = box or {}
        pid = self.resolve(b.get("href"))
        if sid is not None and b.get("jump_y") is not None and pid == self.states[sid]["page"]:
            return self.slice_for(self.states[sid]["page"], b["jump_y"])
        return f"{pid}:0" if pid is not None else None

    def neighbours(self, sid):
        """Graph links plus the recorded submit edges, so BFS distances and the oracle see them."""
        out = super().neighbours(sid)
        for text, dst in self.submits.get(self.page_url[self.states[sid]["page"]], []):
            out.append((dict(action="keyboard_type", text=text), f"{self.pages[dst]}:0"))
        return out

    # ---- episode
    def reset(self, sample_id):
        self.traj = self.trajs[sample_id]
        self.units = [u for u in self.traj["units"] if u["kind"] != "answer"]
        self.pointer = 0  # the next unit that changes the address
        self.goal = self.traj["goal"]
        self.dist = self.dist_to(self.goal)
        self.sid = f"{self.pages[self.traj['start']]}:0"
        self.hist, self.t = [], 0
        return self.obs()

    def expected(self):
        """The (t-normalised) next recorded address, or None when the recording has no address change left."""
        for u in self.units[self.pointer:]:
            if u.get("dst"):
                return u["dst"]
        return None

    def advance(self):
        """The matched unit is the first dst unit at/after the pointer; step past it."""
        self.pointer = 1 + next(i for i in range(self.pointer, len(self.units)) if self.units[i].get("dst"))

    def goal_state(self):
        return self.states[self.sid]["page"] == self.pages.get(self.goal)

    def step(self, a):
        self.t += 1
        info, reward = {}, 0
        s = self.states[self.sid]
        point = a.get("point")
        xy = (point[1] / 1000 * s["width"], point[0] / 1000 * s["height"]) if good(point) else None
        if a.get("name") == "send_msg_to_user":
            answer = self.answers.get(self.traj["sample_id"])
            scored = answer is not None
            reward = float(scored and self.goal_state() and f1(a.get("text", ""), answer) >= ANSWER_F1)
            return self.obs(), reward, True, dict(answer_scored=scored, on_goal_page=self.goal_state())
        if a.get("name") == "click" and xy:
            b = self.hit(self.sid, *xy)
            t = self.target_state(b, self.sid) if b else None
            if t:
                self.hist.append(self.sid)
                self.sid = t
            else:
                info["noop"] = "no link there" if not b else "link leaves the captured set"
            if t and self.states[t]["page"] == self.pages.get(self.expected()):
                reward, _ = 1, self.advance()
        elif a.get("name") == "keyboard_type" and xy:
            b = self.hit(self.sid, *xy)
            page = self.page_url[s["page"]]
            target = None
            if b and b.get("tag") in ("INPUT", "TEXTAREA"):
                target = next((dst for text, dst in self.submits.get(page, [])
                               if same_query(a.get("text", ""), text)), None)
            if target:
                self.hist.append(self.sid)
                self.sid = f"{self.pages[target]}:0"
                reward, _ = 1, self.advance()
            else:
                info["noop"] = "not a text box" if not b or b.get("tag") not in ("INPUT", "TEXTAREA") else "query does not match"
        elif a.get("name") == "scroll":
            k = s["k"] + (1 if a.get("direction") != "up" else -1)
            if 0 <= k < self.n_scroll[s["page"]]:
                new = f"{s['page']}:{k}"
                reward = int(self.dist.get(new, 10 ** 9) < self.dist.get(self.sid, 10 ** 9))
                self.hist.append(self.sid)
                self.sid = new
            else:
                info["noop"] = "cannot scroll"
        else:
            info["noop"] = "no effect"
        return self.obs(), reward, self.goal_state() or self.t >= self.max_steps, info


def csv_answers(path):
    for line in open(path):
        sid, _, text = line.rstrip("\n").partition("\t")
        yield sid, text


def selftest(root, answers=None):
    """No model, no network: replay every recording and expect each link and submit unit to score 1 -- the offline
    yield measure (RESULTS_halo.md: batch 1 had 63 of 129 link units matched, 33 of 94 recordings end to end). A link
    counts when SOME slice of the source page has a box resolving to the recorded next address. goto/back units are
    reported, not replayed; scroll units are replayed but only checked for not crashing."""
    env = MolmoEnv(root, answers)
    found = ok = link_fail = submit_fail = no_box = whole = 0
    for sample_id, traj in sorted(env.trajs.items()):
        env.reset(sample_id)
        all_ok = True
        for u in env.units:
            if u["kind"] in ("goto", "back"):
                continue
            width, height = env.states[env.sid]["width"], env.states[env.sid]["height"]
            page = env.states[env.sid]["page"]
            if u["kind"] == "link":
                box = hit = None
                for st in env.states.values():  # every scroll slice of this page, not just the recorded one
                    if st["page"] != page:
                        continue
                    for b in st["boxes"]:
                        if env.resolve(b.get("href")) == env.pages.get(u["dst"]):
                            box = b
                            if st["k"] == env.states[env.sid]["k"]:  # clickable now, topmost (as env.neighbours requires)
                                x, y = b["x"] + b["w"] // 2, b["y"] + b["h"] // 2
                                if env.target_state(env.hit(env.sid, x, y), env.sid) == f"{env.pages[u['dst']]}:0":
                                    hit = (x, y)
                            break
                    if box:
                        break
                if box is None:
                    link_fail += 1
                    all_ok = False
                    continue
                found += 1  # carried by the graph; whether the model can click it is the replay number below
                if hit is not None:
                    _, r, _, _ = env.step(dict(name="click", point=[hit[1] / height * 1000, hit[0] / width * 1000]))
                    ok += r == 1
                if env.states[env.sid]["page"] != env.pages.get(u["dst"]):  # keep the walk on the recorded path
                    env.hist.append(env.sid)
                    env.sid = f"{env.pages[u['dst']]}:0"
            elif u["kind"] == "submit":
                box = next((b for st in env.states.values() if st["page"] == page
                            for b in st["boxes"] if b.get("tag") in ("INPUT", "TEXTAREA")), None)
                if box is None:
                    no_box += 1
                    all_ok = False
                    continue
                found += 1
                x, y = box["x"] + box["w"] // 2, box["y"] + box["h"] // 2
                _, r, _, _ = env.step(dict(name="keyboard_type", text=u.get("text"),
                                           point=[y / height * 1000, x / width * 1000]))
                ok += r == 1
                submit_fail += r != 1
                if env.states[env.sid]["page"] != env.pages.get(u["dst"]):  # keep the walk on the recorded path
                    env.hist.append(env.sid)
                    env.sid = f"{env.pages[u['dst']]}:0"
            elif u["kind"] == "scroll":
                env.step(dict(name="scroll", direction="down"))
        whole += all_ok
    print(f"trajectories {len(env.trajs)}; link+submit units carried by the graph {found} "
          f"(link units with no resolving box on any slice {link_fail}, pages with no text box {no_box}); "
          f"of those, replayed from the recorded slice and scored 1: {ok}, submits scoring 0: {submit_fail}")
    print(f"recordings with every recorded link and submit carried: {whole} of {len(env.trajs)}")
    print("SELFTEST", "OK" if link_fail == no_box == 0 else "REVIEW")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest(sys.argv[2], sys.argv[sys.argv.index("--answers") + 1] if "--answers" in sys.argv else None)
