"""WebJudge-style LLM judge (Muse Ember, free) over live_agent.py records. Fix 2: per-task key
points shared by every arm + 3 majority votes, so both arms face identical criteria.

Runs in the fara venv (or any stdlib + Pillow python). Two Ember phases, both via
ref/muse_agent.py's load_key/muse_call (the key is read from ~/.config/meta/key and never
printed or logged):

1. KEY POINTS, once per task (fix 2): Ember lists the task's key requirements (WebJudge-style
   key points: 3-6 short, objective statements derived only from the task text). The list is
   cached by task key = sha256(benchmark, task id, task_run) -- in memory for this run and in
   the output rows for later runs -- and SHARED by every arm, so both arms are judged against
   identical criteria.
2. VERDICT, per run record: the task text, the shared key points, the agent's final answer,
   the recorded action history and the last 3 screenshots (downscaled JPEG) go to Ember THREE
   times (independent calls). Each reply is parsed STRICTLY: "success" must be a boolean or a
   "yes"/"no" string, anything else is an unparseable vote, never success. Majority wins
   (>= 2 of 3); all votes are stored in the row. Unparseable key points or no strict majority
   -> a judge_error row (success null), retried on the next run.

Judgements are cached by cache_key = sha256(benchmark, task id, arm, gain, adapter path+sha256,
status, answer, history, per_turn, shots): a record rewritten by a fixed harness never reuses
its old judgement. Rows written before fix 2 (no votes/key_points) are ignored, so old judged
files are re-judged under the new scheme. Judge.py works unchanged on run rows written by the
current live_agent.py (it reads status/answer/history/shots/task_run; the new "captcha" status
is judged like any other failed episode, and summarize.py excludes it from the rates).

  .venv-fara/bin/python judge.py --runs runs/base.jsonl runs/trained.jsonl --out runs/judged.jsonl
"""
import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import time

from PIL import Image

HERE = os.path.dirname(os.path.realpath(__file__))
REF = os.path.join(HERE, "ref")
MAX_SHOTS = 3
SHOT_WIDTH = 768  # judge input downscale (muse_agent sends the agent <= 1280 px)
VOTES = 3  # fix 2: independent votes per record; a strict majority (>= 2 of 3) wins

JUDGE_SYSTEM = (
    "You are a strict judge of web-browsing agent trajectories (WebJudge style). You are given the task, "
    "the task's key requirements, the agent's final answer, its recorded action history, and the last "
    "screenshots of the episode (in order; the last one is the final page state). Decide whether the AGENT "
    "completed the task.\n"
    "Rules:\n"
    "- success only if EVERY key requirement is met, done on the open web.\n"
    "- apply the key requirements as written; do not invent requirements the task does not state.\n"
    "- each key requirement must be supported by the screenshots and the action history: fail the run if "
    "the answer states facts you cannot verify there, or answers a different question than the task.\n"
    "- partial progress, the wrong page, a blocked checkout/login, or no final answer is failure.\n"
    "- be strict: when in doubt, fail.\n"
    "Reply with ONE JSON object only: {\"success\": true, \"reason\": \"...\"} or "
    "{\"success\": false, \"reason\": \"...\"} with a one-sentence reason."
)
NUDGE = 'Reply with ONE JSON object only: {"success": true|false, "reason": "..."}'

# Fix 2, phase 1: the task's key requirements, asked once per task and shared by every arm.
KP_SYSTEM = (
    "You write WebJudge-style evaluation criteria for web-browsing tasks. Given a task, list its key "
    "requirements: short, objective, verifiable statements of what a completed task must show (pages "
    "reached, information found, actions done). Derive them ONLY from the task text; do not invent "
    "requirements the task does not state (for example a specific number of results when the task does "
    "not name one).\n"
    "Reply with ONE JSON object only: {\"key_points\": [\"...\", ...]} with 3 to 6 points."
)
KP_NUDGE = 'Reply with ONE JSON object only: {"key_points": ["...", ...]}'


def load_muse():
    sys.path.insert(0, REF)
    import muse_agent as M
    return M


def shot_part(path):
    im = Image.open(path).convert("RGB")
    if im.width > SHOT_WIDTH:
        im = im.resize((SHOT_WIDTH, round(im.height * SHOT_WIDTH / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return {"type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


def task_key(rec):
    """The key-points cache identity: the TASK (benchmark, id, task text as run, i.e. after
    --fix-dates) -- never the arm or the record, so both arms of one task share one list.
    Rows written by the current live_agent.py all carry task_run; the fallback keeps older
    rows judgeable."""
    payload = {"benchmark": rec.get("benchmark"), "id": rec.get("id"),
               "task": rec.get("task_run") or rec.get("task") or ""}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def cache_key(rec):
    """Finding 9 + guidance: the cache identity = benchmark + task id + arm (gain) + adapter path
    and adapter_model.safetensors sha256 + everything the judge sees (status, answer, history,
    per_turn, shots), hashed: a record rewritten after a harness fix is judged again."""
    payload = {"benchmark": rec.get("benchmark"), "id": rec.get("id"), "arm": rec.get("arm"),
               "gain": rec.get("gain"), "adapter": rec.get("adapter"),
               "adapter_sha256": rec.get("adapter_sha256"), "status": rec.get("status"),
               "answer": rec.get("answer"), "history": rec.get("history"),
               "per_turn": rec.get("per_turn"), "shots": rec.get("shots")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def parse_judgement(text):
    """(success, reason) or None when the reply carries no strict verdict. Finding 8: "success"
    must be a JSON boolean or the string "yes"/"no"; a stringified "false", a 1 or junk is
    unparseable (retried, never success)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
    except (json.JSONDecodeError, AttributeError, TypeError):
        return None
    if not isinstance(v, dict):
        return None
    reason = str(v.get("reason") or "")[:500]
    s = v.get("success")
    if s is True:
        return True, reason
    if s is False:
        return False, reason
    if isinstance(s, str):
        low = s.strip().lower()
        if low == "yes":
            return True, reason
        if low == "no":
            return False, reason
    return None


def parse_key_points(text):
    """Non-empty list of key-point strings, or None when the reply carries none (strict: a
    "key_points" list of non-empty strings only, exactly as fix 2 requires)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
    except (json.JSONDecodeError, AttributeError, TypeError):
        return None
    if not isinstance(v, dict):
        return None
    kps = v.get("key_points")
    if not isinstance(kps, list) or not kps:
        return None
    out = []
    for s in kps:
        if not isinstance(s, str):
            return None
        s = s.strip()
        if s:
            out.append(s[:300])
    return out or None


def ask(M, key, system_text, content, nudge, fold_state, parse, attempts=3):
    """Up to `attempts` strict exchanges -> parse(raw) of the first strict-parsable reply, else
    None. The nudge text is prepended to the user content from the second attempt on. The first
    HTTP 400 (endpoint rejecting the system role) folds the system prompt into the user turn for
    the rest of the run, as ref/muse_agent.py does, without consuming an attempt. Raises
    MuseApiError on failed calls (nothing is written; a rerun retries)."""
    for attempt in range(attempts):
        parts = []
        if fold_state["fold"]:
            parts.append({"type": "text", "text": system_text})
        if attempt:  # retry: nudge for strict JSON
            parts.append({"type": "text", "text": nudge})
        user = {"role": "user", "content": parts + list(content)}
        msgs = ([{"role": "system", "content": system_text}] if not fold_state["fold"] else []) + [user]
        try:
            reply = M.muse_call(key, msgs)
        except M.MuseApiError as e:
            if str(e).startswith("400") and not fold_state["fold"]:
                fold_state["fold"] = True
                print("note: HTTP 400 -- folding the system prompt into the user turn for the rest of the run",
                      flush=True)
                continue
            raise
        try:
            raw = reply["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            raise M.MuseApiError("malformed judge reply: " + json.dumps(reply)[:200])
        out = parse(raw)
        if out is not None:
            return out
    return None


def judge_content(rec, shots_root, kps):
    task = rec.get("task_run") or rec.get("task") or ""
    answer = rec.get("answer") or "(The agent sent no final answer.)"
    hist = "\n".join(rec.get("history") or []) or "(no actions recorded)"
    kps_block = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(kps or []))
    text = (f"Task: {task}\nStart URL: {rec.get('site') or '?'}\n"
            f"Key requirements for this task (shared by every arm):\n{kps_block}\n"
            f"Agent's final answer: {answer}\n"
            f"Episode status: {rec.get('status') or '?'}\n"
            f"Action history:\n{hist}\nFinal URL: {rec.get('final_url') or '?'}\n\n"
            f"The last {MAX_SHOTS} screenshots follow, in order (the final one is the end state).")
    content = [{"type": "text", "text": text}]
    present, missing = [], []  # finding 9: missing shots are counted, never silently dropped
    for rel in (rec.get("shots") or [])[-MAX_SHOTS:]:
        path = os.path.join(shots_root, rel)
        if os.path.exists(path):
            present.append(rel)
            content.append(shot_part(path))
        else:
            missing.append(rel)
    return content, present, missing


def get_key_points(M, key, rec, kp_cache, fold_state):
    """The task's key points, from the cache or from ONE Ember call (fix 2: identical criteria
    for every arm of the task). Returns the list, or None when the reply never parses strictly
    (the record then becomes a judge_error row; a rerun retries). Raises MuseApiError on failed
    calls."""
    tk = task_key(rec)
    if tk in kp_cache:
        return kp_cache[tk]
    task = rec.get("task_run") or rec.get("task") or ""
    kps = ask(M, key, KP_SYSTEM, [{"type": "text", "text": f"Task: {task}"}],
              KP_NUDGE, fold_state, parse_key_points)
    if kps is not None:
        kp_cache[tk] = kps
    return kps


def judge_record(M, key, rec, shots_root, fold_state, kps):
    """Fix 2: VOTES independent strict judgements -> (success, reason, votes, shots_present,
    shots_missing). success is the strict majority (>= VOTES // 2 + 1 agreeing votes) or None
    when no majority emerges (a judge_error row, retried; unparseable votes are never
    success). All votes are stored. Raises MuseApiError on failed calls."""
    content, present, missing = judge_content(rec, shots_root, kps)
    votes = []
    for _ in range(VOTES):
        v = ask(M, key, JUDGE_SYSTEM, content, NUDGE, fold_state, parse_judgement)
        votes.append({"success": v[0], "reason": v[1]} if v is not None
                     else {"success": None, "reason": "judge reply not parseable (strict verdict required)"})
    yes = sum(1 for v in votes if v["success"] is True)
    no = sum(1 for v in votes if v["success"] is False)
    need = VOTES // 2 + 1
    if yes >= need:
        return True, next(v["reason"] for v in votes if v["success"] is True), votes, present, missing
    if no >= need:
        return False, next(v["reason"] for v in votes if v["success"] is False), votes, present, missing
    return None, (f"no strict majority: {yes} success, {no} fail, "
                  f"{len(votes) - yes - no} unparseable of {len(votes)} votes"), votes, present, missing


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", nargs="+", required=True, help="live_agent.py output jsonl(s)")
    p.add_argument("--out", default="runs/judged.jsonl")
    p.add_argument("--shots-root", default="runs/shots", help="as live_agent.py --shots-root")
    p.add_argument("--rerun", default="", help="comma-separated task ids to judge again, ignoring their cache")
    p.add_argument("--require-shots", action="store_true",
                   help="abort when shots listed in a record are missing under --shots-root "
                        "(default: count them, warn, judge with the rest -- finding 9)")
    p.add_argument("--limit", type=int, default=0, help="judge at most N pending tasks (0 = all)")
    args = p.parse_args()

    M = load_muse()
    key = M.load_key()

    cached, kp_cache = {}, {}
    if os.path.exists(args.out):
        for line in open(args.out):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("task_key") and r.get("key_points"):
                kp_cache[r["task_key"]] = r["key_points"]  # shared across arms and runs
            if r.get("verdict") == "judge_error" or r.get("success") is None:
                continue  # never cached: judge_error rows are retried on the next run
            if "votes" not in r or "key_points" not in r:
                continue  # pre-fix-2 rows: re-judged under the shared-key-points + votes scheme
            k = r.get("cache_key")
            if k:
                cached[k] = r
    rerun = {x.strip() for x in args.rerun.split(",") if x.strip()}
    if rerun:
        cached = {k: r for k, r in cached.items() if r.get("id") not in rerun}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    fold_state = {"fold": False}
    judged = judge_error = api_failed = 0
    for path in args.runs:
        for line in open(path):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") == "skipped":
                continue
            k = cache_key(rec)
            if k in cached:
                continue
            if args.limit and judged + judge_error >= args.limit:
                print(f"judged {judged}, judge_error {judge_error}, api failures {api_failed} "
                      "(failures are not written; a rerun retries)", flush=True)
                return
            t0 = time.time()
            kps, votes, present, missing = None, [], [], []
            success, reason = None, "key-point reply not parseable (strict JSON required); no votes taken"
            try:
                kps = get_key_points(M, key, rec, kp_cache, fold_state)
                if kps is not None:
                    success, reason, votes, present, missing = \
                        judge_record(M, key, rec, args.shots_root, fold_state, kps)
            except M.MuseApiError as e:
                api_failed += 1
                print(f"API_ERROR {rec.get('id')} [{rec.get('arm')}]: {str(e)[:160]}; "
                      "not written, a rerun retries", flush=True)
                continue
            if missing:
                print(f"MISSING_SHOTS {rec.get('id')} [{rec.get('arm')}]: {len(missing)} of the last "
                      f"{len(present) + len(missing)} shots not found under --shots-root "
                      f"{args.shots_root} (e.g. {missing[0]}); judging with the rest", flush=True)
                if args.require_shots:
                    sys.exit("aborting: --require-shots is set and screenshots are missing "
                             "(wrong --shots-root?)")
            base = {"cache_key": k, "benchmark": rec.get("benchmark"), "id": rec["id"],
                    "arm": rec.get("arm"), "gain": rec.get("gain"), "adapter": rec.get("adapter"),
                    "adapter_sha256": rec.get("adapter_sha256"), "status": rec.get("status"),
                    "model": M.MODEL, "task_key": task_key(rec), "key_points": kps, "votes": votes,
                    "shots_present": len(present), "shots_missing": len(missing),
                    "seconds": round(time.time() - t0, 1)}
            if success is None:
                judge_error += 1
                with open(args.out, "a") as f:
                    f.write(json.dumps({**base, "verdict": "judge_error", "success": None,
                                        "reason": reason}) + "\n")
                print(f"JUDGE_ERROR {rec['id']} [{rec.get('arm')}]: {reason[:120]}; "
                      "written with success null, a rerun retries", flush=True)
                continue
            judged += 1
            with open(args.out, "a") as f:
                f.write(json.dumps({**base, "verdict": "success" if success else "fail",
                                    "success": success, "reason": reason}) + "\n")
            yes = sum(1 for v in votes if v["success"] is True)
            no = sum(1 for v in votes if v["success"] is False)
            print(f"[{judged}] {rec['id']} [{rec.get('arm')}] -> "
                  f"{'SUCCESS' if success else 'FAIL'} (votes {yes}-{no}): {reason[:100]}", flush=True)
    print(f"judged {judged}, judge_error {judge_error}, api failures {api_failed}, "
          f"key-point lists cached {len(kp_cache)} (judge_error rows are written with success "
          "null and retried; api failures are not written and retried)", flush=True)


if __name__ == "__main__":
    main()
