"""Run Muse Ember as the AGENT over the whole-task replay episodes (train + test parquets).

Same environment and scorer as the eval (ref/run_heldout_local.py): the halo shim (load_env_module)
over ref/screen_replay.py, make_env with the eval settings (max_turns 10, click_tolerance_px 20,
text_match f1, max_view_images 1), and the play loop that mirrors halo's play_episode +
EnvironmentBase.step. No Gemma, no GPU: the generator is a Muse Ember chat completion
(api.meta.ai/v1, model muse-ember-1.1, reasoning_effort low, max_completion_tokens 16000),
one multi-turn conversation per episode (the env's system prompt and observation texts unchanged,
screenshots as jpeg image parts <= 1280 px wide, Muse's own raw replies as the assistant turns).

Coordinates: Muse's convention is [x, y] on the 0-1000 grid (x first; ref/click_check_muse.py). The
system prompt is converted to tell Muse exactly that ([y,x] -> [x,y], "y first, x second" -> "x first,
y second"); everything else in the prompt and the observations is kept as the env gives it. Each
reply is parsed with the env's own parse_action (code fences and all), the point is swapped to the
env's [y, x] in code, and the reply is re-serialized into a text that parse_action maps to the
converted action before env._step_single sees it (the re-parse is verified; per_turn records both
the raw reply and the converted action).

  python3 muse_agent.py --parquet train.parquet --parquet test.parquet --images-root DIR --out DIR
                        [--ids a,b] [--limit N] [--workers 6] [--dry-run]

Writes <out>/muse_agent.jsonl, one line per episode like run_heldout_local.py's (id, split, reward,
success, turns, per_turn with raw reply / converted action / state_before / state_after / note),
resume-safe by episode id: ids already in the file are skipped. A failed API call ends that episode
as "api_error" and the line is NOT written (a rerun retries it). Prints one line per episode and
totals (mean reward, solved) per split. --dry-run builds the first episode's first request and
prints it (images as sizes), no API call, nothing written. The key is read from
~/.config/meta/key (path only, never printed; redacted from error text), as ref/heldout_audit.py.
"""
import argparse, base64, io, json, os, re, sys, threading, time, types
import urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from PIL import Image

HERE = os.path.dirname(os.path.realpath(__file__))
REF = os.path.join(HERE, "ref")
HALO_DEFAULT = os.path.join(os.path.expanduser("~"), "Downloads/halo-work/halo-private/halo")
MODEL = "muse-ember-1.1"
URL = "https://api.meta.ai/v1/chat/completions"
KEY_PATH = "~/.config/meta/key"  # path only; the key value is never printed
MAX_COMPLETION_TOKENS = 16000
REASONING_EFFORT = "low"
ENV_MAX_TURNS = 10  # as run_heldout_local.make_env; whole-task episodes carry their own lower caps

LOCK = threading.Lock()
FOLD = [False]  # set when the endpoint rejects the system role; the prompt goes into the first user turn


class MuseApiError(Exception):
    pass


# ---------------------------------------------------------------- halo env shim (from ref/run_heldout_local.py)
def load_env_module(halo_dir):
    """The real screen_replay.py and screen_step.py over a halo package whose torch-importing root is bypassed."""
    if "screen_replay" in sys.modules:
        return sys.modules["screen_replay"]
    for name, path in (("halo", halo_dir), ("halo.environments", os.path.join(halo_dir, "environments")),
                       ("halo.environments.episodes", os.path.join(halo_dir, "environments", "episodes")),
                       ("halo.environments.tasks", os.path.join(halo_dir, "environments", "tasks")),
                       ("halo.inference", os.path.join(halo_dir, "inference"))):
        module = types.ModuleType(name)
        module.__path__ = [path]
        sys.modules[name] = module

    response = types.ModuleType("halo.inference.response")
    response.FINISH_REASON_LENGTH, response.FINISH_REASON_ABORT = "length", "abort"
    response.ENGINE_CUT_FINISH_REASONS = ("length", "abort")
    sys.modules[response.__name__] = response

    from halo.config_validation import require_finite

    scoring = types.ModuleType("halo.environments.episodes.episode_scoring")

    @dataclass(frozen=True)
    class EpisodeGrade:
        objective: float
        shaping: dict = field(default_factory=dict)

        def __post_init__(self):
            require_finite("EpisodeGrade", ge=0, le=1, objective=self.objective)

    scoring.EpisodeGrade = EpisodeGrade
    sys.modules[scoring.__name__] = scoring

    from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY
    from halo.environments.episodes.messages import Message, Trajectory, engine_view
    from halo.environments.episodes.turn_recovery import TurnRecoveryMixin

    base = types.ModuleType("halo.environments.environment_base")

    class EnvironmentBase(TurnRecoveryMixin):
        """The parts of halo's EnvironmentBase that screen_replay uses (defaults as halo: max_turns 10,
        max_length_cutoff_recoveries None, carry_reasoning False)."""
        DEFAULT_MAX_TURNS = 10
        requires_answer = False
        system_prompt = None

        def __init__(self, max_turns=None, max_length_cutoff_recoveries=None, carry_reasoning=False, **kwargs):
            if kwargs:
                raise TypeError(f"unexpected environment option(s) {sorted(kwargs)}")
            self.max_turns = self.DEFAULT_MAX_TURNS if max_turns is None else max_turns
            self._init_turn_recovery(max_length_cutoff_recoveries)
            self.carry_reasoning = carry_reasoning

        def observation_view(self, messages):
            return engine_view(messages, self.carry_reasoning)

        @staticmethod
        def _init_trajectory(prompt, context=None, system_prompt=None, extra_info=None):
            traj = Trajectory()
            if system_prompt:
                traj.add_message(Message.system(system_prompt))
            if isinstance(prompt, str):
                traj.add_message(Message.user(prompt))
            else:
                for msg in prompt:
                    traj.add_message(Message.from_dict(msg))
            traj.info.update({CONTEXT_KEY: context or {}, COMPLETED_KEY: False})
            if extra_info:
                traj.info.update(extra_info)
            return traj

        @staticmethod
        def _invalid_grade(trajectory, reason):
            trajectory.info["episode_invalid"] = True
            trajectory.info["episode_invalid_reason"] = reason
            return EpisodeGrade(0.0)

    base.EnvironmentBase = EnvironmentBase
    sys.modules[base.__name__] = base
    sys.path.insert(0, REF)
    import screen_replay
    return screen_replay


def make_env(S, images_root):
    return S.ScreenReplayEnvironment(max_turns=ENV_MAX_TURNS, click_tolerance_px=20, text_match="f1",
                                     max_view_images=1, images_root=images_root)


# ---------------------------------------------------------------- Muse client (ref/heldout_audit.py's call)
def load_key():
    return open(os.path.expanduser(KEY_PATH)).read().strip()  # the key is never printed


def muse_call(key, messages, timeout=240):
    """One chat completion; 5 attempts (429/5xx retried), the key redacted from any error text."""
    body = json.dumps(dict(model=MODEL, max_completion_tokens=MAX_COMPLETION_TOKENS,
                           reasoning_effort=REASONING_EFFORT, messages=messages)).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "eval-client/1.0"})
    err = ""
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read().decode()[:200]}".replace(key, "***")
            if e.code not in (429, 500, 502, 503, 529):
                raise MuseApiError(err)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            err = type(e).__name__
        if attempt < 4:
            time.sleep(10 * (attempt + 1))
    raise MuseApiError(err or "no response")


# ---------------------------------------------------------------- conversation building
def muse_system_prompt(text):
    """The env's system prompt with only the point spec converted to Muse's [x, y] (x first) convention."""
    return text.replace("y first, x second", "x first, y second").replace("[y,x]", "[x,y]")


def image_to_jpeg(part):
    """(jpeg_base64, size_note) for one env image part, <= 1280 px wide as heldout_audit.py's jpeg()."""
    url = part.get("image_url")
    url = url.get("url") if isinstance(url, dict) else url
    b64 = None
    if isinstance(url, str) and ";base64," in url:
        b64 = url.split(";base64,", 1)[1]
    elif isinstance(part.get("data"), str):
        b64 = part["data"]
    if not b64:
        raise ValueError(f"unreadable image part (keys {sorted(part)})")
    im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    ow, oh = im.size
    if im.width > 1280:
        im = im.resize((1280, round(im.height * 1280 / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode(), f"{ow}x{oh} -> {im.width}x{im.height} jpeg {len(buf.getvalue()) // 1024}KB"


def api_messages(view, raws, fold, S):
    """The env's observation view as Muse API messages: the system prompt converted to [x,y], the env's
    user turns (text + jpeg image parts), and Muse's OWN raw replies as the assistant turns (the env's
    trajectory holds the converted answers; the model should see what it actually said)."""
    msgs, infos, raw_i, sys_text = [], [], 0, None
    for m in view:
        role, content = m["role"], m["content"]
        if role == "assistant":
            fallback = content if isinstance(content, str) else \
                "".join(p.get("text", "") for p in content if p.get("type") == "text")
            msgs.append({"role": "assistant", "content": raws[raw_i] if raw_i < len(raws) else fallback})
            raw_i += 1
        elif role == "system":
            text = content if isinstance(content, str) else \
                "".join(p.get("text", "") for p in content if p.get("type") == "text")
            sys_text = muse_system_prompt(text)
            if not fold:
                msgs.append({"role": "system", "content": sys_text})
        elif isinstance(content, str):
            msgs.append({"role": role, "content": content})
        else:
            parts = []
            for p in content:
                if p.get("type") == "text":
                    if p.get("text"):
                        parts.append({"type": "text", "text": p["text"]})
                elif p.get("type") in ("image_url", S.IMAGE_PART_TYPE) or isinstance(p.get("image_url"), (str, dict)):
                    b64, note = image_to_jpeg(p)
                    parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}})
                    infos.append(note)
                else:
                    raise ValueError(f"unexpected message part (keys {sorted(p)})")
            msgs.append({"role": role, "content": parts})
    if fold and sys_text:
        for m in msgs:
            if m["role"] != "user":
                continue
            if isinstance(m["content"], str):
                m["content"] = sys_text + "\n\n" + m["content"]
            else:
                m["content"] = [{"type": "text", "text": sys_text + "\n\n"}] + m["content"]
            break
    return msgs, infos


# ---------------------------------------------------------------- reply -> env action (Muse [x,y] -> env [y,x])
def json_of_reply(raw):
    """Best-effort JSON object from the reply (code fences, prose); used only to carry the thought over."""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return v if isinstance(v, dict) else None


def convert_turn(S, raw):
    """(muse_action, env_action, answer_text, conversion) for one Muse reply.

    muse_action: the env's parse_action on the raw reply (Muse's [x, y] points).
    env_action:  the same action with the point swapped to the env's [y, x].
    answer_text: what env._step_single gets -- the raw reply with the point numbers swapped (keeping
                 Muse's fences/thought/fields), or a canonical JSON the env's parse_action is verified
                 to map onto env_action.
    """
    muse_action = S.parse_action(raw)
    if not isinstance(muse_action, dict):
        return muse_action, None, raw, "unreadable"
    pt = muse_action.get("point")
    if not (isinstance(pt, list) and len(pt) == 2):
        return muse_action, muse_action, raw, "no_point"

    def num(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
        return v

    x, y = num(pt[0]), num(pt[1])
    if x is None or y is None:
        return muse_action, muse_action, raw, "bad_point"
    clean = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pt)
    env_action = dict(muse_action, point=[pt[1], pt[0]] if clean else [y, x])

    cands = []
    m = re.search(r'"point"\s*:\s*\[\s*("[^"]*"|[\w.\-+]+)\s*,\s*("[^"]*"|[\w.\-+]+)\s*\]', raw)
    if m:  # swap the two literals in place; everything else stays exactly as Muse wrote it
        cands.append(raw[:m.start(1)] + m.group(2) + raw[m.end(1):m.start(2)] + m.group(1) + raw[m.end(2):])
    j = json_of_reply(raw)
    if isinstance(j, dict) and isinstance(j.get("thought"), str):
        cands.append(json.dumps({"thought": j["thought"], "action": env_action}))
    cands.append(json.dumps({"action": env_action}))
    cands.append(json.dumps(env_action))
    for c in cands:
        try:
            if S.parse_action(c) == env_action:
                return muse_action, env_action, c, "swapped"
        except Exception:
            continue
    return muse_action, env_action, cands[-1], "fallback"  # unverified; the env re-parses it either way


# ---------------------------------------------------------------- one episode (ref/run_heldout_local.py's play)
def play(S, row, key, images_root, fold):
    """One whole-task episode with Muse as the agent, through the same env code as the eval. Raises
    MuseApiError on a failed API call (the episode is then not written; a rerun retries it)."""
    from halo.environments.episodes.episode_keys import LAST_TURN_KEY, SOLVE_RATE_KEY
    from halo.environments.episodes.messages import Message

    env = make_env(S, images_root)
    ans = row["answer"]
    ep0 = json.loads(ans) if isinstance(ans, str) else ans
    prompt = row.get("prompt") or S.format_initial_prompt(ep0)
    traj = env._reset_single(prompt, {"answer": ans})
    rs = traj.info[S._REPLAY_STATE_KEY]
    ep = rs["episode"]
    t_start = time.time()
    raws, turns, ptok, ctok = [], [], 0, 0
    for _ in range(env.max_turns):
        if traj.done:
            break
        view = [m.to_dict() for m in env.observation_view(traj.messages)]
        state_before = rs["cur_state"]
        t0 = time.time()
        reply = muse_call(key, api_messages(view, raws, fold, S)[0])
        try:
            choice = reply["choices"][0]
            raw = choice["message"].get("content") or ""
            finish = choice.get("finish_reason") or "stop"
        except (KeyError, IndexError, TypeError):
            raise MuseApiError("malformed reply: " + json.dumps(reply)[:200].replace(key, "***"))
        usage = reply.get("usage") or {}
        ptok += int(usage.get("prompt_tokens") or 0)
        ctok += int(usage.get("completion_tokens") or 0)
        raws.append(raw)

        muse_action, action, answer, conversion = convert_turn(S, raw)
        traj.add_message(Message.assistant(answer, truncated=finish in ("length", "abort")))
        result = env._step_single(traj, answer, {LAST_TURN_KEY: False, "finish_reason": finish})
        done, truncated = result.done, result.truncated
        if traj.num_turns >= env.max_turns and not done:
            done = truncated = True
        traj.done, traj.truncated = done, truncated

        note = None
        if traj.messages[-1].role == "user":
            text = traj.messages[-1].content if isinstance(traj.messages[-1].content, str) else \
                "".join(p.get("text", "") for p in traj.messages[-1].content if p.get("type") == "text")
            note = text.rsplit("\n", 2)[-2] if "\nNext step JSON:" in text else text
        turns.append(dict(raw=raw, muse_action=muse_action, action=action, converted_answer=answer,
                          conversion=conversion, unreadable=action is None, state_before=state_before,
                          state_after=rs["cur_state"], note=note, finish_reason=finish,
                          seconds=round(time.time() - t0, 2),
                          usage={k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}))
        if done:
            break
    if not traj.done:
        traj.done = traj.truncated = True
    final_state = rs["cur_state"]
    grade = env._grade_episode(traj)
    return dict(id=row["id"], reward=float(grade.objective), success=bool(traj.info.get(SOLVE_RATE_KEY)),
                turns=traj.num_turns, max_turns=int(ep.get("max_turns") or env.max_turns),
                start_distance=int(ep["start_distance"]), final_state=final_state,
                final_distance=ep["states"][final_state].get("distance"),
                prompt_tokens=ptok, completion_tokens=ctok,
                seconds=round(time.time() - t_start, 1), per_turn=turns)


# ---------------------------------------------------------------- runs
def rows_of(parquets):
    import pyarrow.parquet as pq
    rows, seen, bad = [], {}, 0
    for p in parquets:
        split = os.path.splitext(os.path.basename(p))[0]
        for r in pq.read_table(p).to_pylist():
            try:
                eid, ans = r["id"], r["answer"]
                if isinstance(ans, str):
                    json.loads(ans)
            except (KeyError, TypeError, json.JSONDecodeError) as e:
                bad += 1
                print(f"  skipping a bad parquet row in {os.path.basename(p)}: {type(e).__name__}", flush=True)
                continue
            if eid in seen:
                print(f"  duplicate episode id {eid} in {os.path.basename(p)}; keeping the one from {seen[eid]}",
                      flush=True)
                continue
            seen[eid] = split
            rows.append(dict(id=eid, prompt=r.get("prompt"), answer=ans, split=split,
                             parquet=os.path.basename(p)))
    if bad:
        print(f"  ({bad} non-episode parquet rows skipped)", flush=True)
    return rows


def dry_run(args, rows):
    S = load_env_module(args.halo)
    env = make_env(S, args.images_root)
    row = rows[0]
    ans = row["answer"]
    prompt = row.get("prompt") or S.format_initial_prompt(json.loads(ans) if isinstance(ans, str) else ans)
    traj = env._reset_single(prompt, {"answer": row["answer"]})
    view = [m.to_dict() for m in env.observation_view(traj.messages)]
    msgs, infos = api_messages(view, [], False, S)
    print(f"DRY RUN: {URL} | model {MODEL} | max_completion_tokens {MAX_COMPLETION_TOKENS} | "
          f"reasoning_effort {REASONING_EFFORT} | no API call, nothing written")
    print(f"episode {row['id']} [{row['split']}] (first of {len(rows)} selected); "
          f"system prompt = the env's with the point spec converted [y,x] -> [x,y] for Muse\n")
    for i, m in enumerate(msgs):
        print(f"--- message {i} (role {m['role']}) ---")
        c = m["content"]
        if isinstance(c, str):
            print(c)
        else:
            for p in c:
                if p["type"] == "text":
                    print(p["text"])
                else:
                    print(f"[image part: {infos.pop(0)}, data:image/jpeg;base64,<elided>]")
        print()


def run(args):
    rows = rows_of(args.parquet)
    if args.ids:
        want = [x.strip() for x in args.ids.split(",") if x.strip()]
        missing = [x for x in want if x not in {r["id"] for r in rows}]
        if missing:
            print(f"warning: ids not in the parquets: {', '.join(missing)}", flush=True)
        rows = [r for r in rows if r["id"] in want]
    if not rows:
        sys.exit("no episodes selected")
    out_path = os.path.join(os.path.abspath(args.out), "muse_agent.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if args.dry_run:
        return dry_run(args, rows)

    done = set()
    if os.path.exists(out_path):
        for x in open(out_path):
            try:
                done.add(json.loads(x)["id"])
            except (json.JSONDecodeError, KeyError):
                pass
    pending = [r for r in rows if r["id"] not in done]
    if args.limit:
        pending = pending[:args.limit]
    print(f"{len(rows)} episodes selected | {len(done)} already in {out_path} | running {len(pending)} "
          f"with {args.workers} worker(s) | {MODEL} at {URL}", flush=True)
    if not pending:
        print("nothing to run (all requested episodes are in the output)")
        return totals(out_path)

    S = load_env_module(args.halo)
    key = load_key()
    counter = {"k": 0}
    stats = {"played": 0, "api_error": 0, "error": 0}

    def one(row):
        fold = FOLD[0]
        try:
            rec = play(S, row, key, args.images_root, fold)
        except MuseApiError as e:
            if not str(e).startswith("400") or FOLD[0]:
                return fail(row, pending, counter, stats, f"api_error: {e}")
            with LOCK:
                first = not FOLD[0]
                FOLD[0] = True
            if first:
                print("note: HTTP 400 -- the endpoint may not accept the system role; the system prompt is "
                      "now folded into the first user message for the rest of the run", flush=True)
            fold = True
            try:
                rec = play(S, row, key, args.images_root, fold)
            except MuseApiError as e2:
                return fail(row, pending, counter, stats, f"api_error: {e2}")
            except Exception as e2:
                return fail(row, pending, counter, stats, f"error: {type(e2).__name__}: {e2}")
        except Exception as e:  # a local problem (missing image, bad row); not written either
            return fail(row, pending, counter, stats, f"error: {type(e).__name__}: {e}")
        rec.update(split=row["split"], parquet=row["parquet"], model=MODEL,
                   system_role="folded_into_user" if fold else "system")
        with LOCK:
            counter["k"] += 1
            stats["played"] += 1
            with open(out_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            nswap = sum(1 for t in rec["per_turn"] if t["conversion"] == "swapped")
            print(f"[{counter['k']}/{len(pending)}] {row['id']} [{row['split']}] reward {rec['reward']} "
                  f"success {rec['success']} turns {rec['turns']}/{rec['max_turns']} unreadable "
                  f"{sum(t['unreadable'] for t in rec['per_turn'])} swapped {nswap} "
                  f"tokens {rec['completion_tokens']} {sum(t['seconds'] for t in rec['per_turn'])}s", flush=True)
        return rec

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, pending))
    print(f"this run: played {stats['played']}, api_error {stats['api_error']}, local errors {stats['error']} "
          f"(api errors are not written; a rerun retries them)")
    totals(out_path)


def fail(row, pending, counter, stats, why):
    with LOCK:
        counter["k"] += 1
        stats["api_error" if why.startswith("api_error") else "error"] += 1
        print(f"[{counter['k']}/{len(pending)}] {row['id']} [{row['split']}] {why}; not written, a rerun retries",
              flush=True)
    return None


def totals(path):
    recs = []
    if os.path.exists(path):
        for x in open(path):
            try:
                recs.append(json.loads(x))
            except json.JSONDecodeError:
                pass
    if not recs:
        print("no episodes in the output yet")
        return
    mean = lambda rs: round(sum(r["reward"] for r in rs) / len(rs), 4)
    print(f"TOTAL: {len(recs)} episodes in {path} | mean reward {mean(recs)} | "
          f"solved {sum(bool(r['success']) for r in recs)}")
    by_split = {}
    for r in recs:
        by_split.setdefault(r.get("split") or "?", []).append(r)
    for s in sorted(by_split):
        rs = by_split[s]
        print(f"  {s}: {len(rs)} episodes, mean reward {mean(rs)}, solved {sum(bool(r['success']) for r in rs)}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--parquet", action="append", required=True,
                   help="train/test parquet with columns id, prompt, answer (repeatable)")
    p.add_argument("--images-root", required=True, help="joined with each state's image_path")
    p.add_argument("--out", required=True, help="output dir; writes <out>/muse_agent.jsonl")
    p.add_argument("--ids", default="", help="comma-separated episode ids (default: parquet order)")
    p.add_argument("--limit", type=int, default=0, help="episodes to run this invocation (0 = all pending)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--dry-run", action="store_true", help="build the first episode's first request, print it, no API")
    p.add_argument("--halo", default=HALO_DEFAULT, help="halo-private/halo path for the shimmed env modules")
    args = p.parse_args()
    if not os.path.isdir(args.halo):
        sys.exit(f"halo not found at {args.halo} (the env shim needs halo-private; see --halo)")
    run(args)


if __name__ == "__main__":
    main()
