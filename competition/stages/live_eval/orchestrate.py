"""Orchestrator for the Firecrawl rerun (stdlib only). Runs INSIDE the GPU job after vLLM and the act_shims are healthy (or on the Mac with a fake agent).
Why it exists (13 Dec): the first rerun launched 18 workers against a Firecrawl account that allows 2 concurrent sessions, 13 workers died, and the job
still said OK. This script:
  1. rebuilds what is still pending from ALL earlier result files (arm + task id; not the shard-file 'benchmark' field the agent's own resume uses),
     checks the adapter sha256 of every earlier row, and aborts in seconds if counts do not match expectations (done + pending == expected);
  2. runs exactly --lanes lanes (default 2 = the Firecrawl concurrency limit); a lane runs its arms one after another, one agent process at a time;
  3. retries an agent that stops early (live_agent exits 0 after a STOP), kills one that makes no progress for --stall-s, forwards SIGTERM so the
     Firecrawl session is closed;
  4. prints LANES_HEALTHY only after every lane produced a result; LIVE_FAILED if not within --health-timeout;
  5. prints LIVE_OK only if every expected (arm, task) pair has a record; otherwise LIVE_INCOMPLETE with the missing ids (exit 1).
"""
import argparse, collections, csv, hashlib, json, os, shutil, signal, subprocess, sys, threading, time

RERUN = {"crash", "error", "model_error"}  # earlier records with these statuses count as NOT done
ARM_PORT = {"base": 8330, "z50": 8331, "x125": 8332, "w7_50": 8333}


def say(*a):
    print(time.strftime("[%H:%M:%S]", time.gmtime()), *a, flush=True)


def read_rows(path):
    rows = []
    try:
        for line in open(path):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    except FileNotFoundError:
        pass
    return rows


def sha_of(adapters, arm):
    if arm == "base":
        return "base"
    return hashlib.sha256(open(os.path.join(adapters, arm, "adapter_model.safetensors"), "rb").read()).hexdigest()


def tid(r):
    return str(r.get("id"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True, help="tsv id/site/task of ALL tasks to cover")
    p.add_argument("--arms", default="base x125 w7_50")
    p.add_argument("--prev-dir", default="", help="dir with earlier *.jsonl result files (may be empty/absent)")
    p.add_argument("--expect-prev", type=int, default=-1, help="exact number of earlier DONE (arm,task) pairs; -1 = do not check")
    p.add_argument("--adapters", default="", help="dir with <arm>/adapter_model.safetensors (for the sha check)")
    p.add_argument("--work", required=True, help="working dir; lane files, new results and logs go here")
    p.add_argument("--sync", default="", help="copy new results/logs here every minute (the Modal volume)")
    p.add_argument("--lanes", type=int, default=2)
    p.add_argument("--stall-s", type=int, default=480)
    p.add_argument("--health-timeout", type=int, default=420)
    p.add_argument("--stagger", type=int, default=20)
    p.add_argument("--deadline", type=float, required=True, help="epoch seconds; lanes are stopped (sessions closed) before this")
    p.add_argument("--max-attempts", type=int, default=4)
    p.add_argument("--retry-wait", type=int, default=25, help="seconds between attempts (lets the Firecrawl session slot free up)")
    p.add_argument("--agent-cmd", default="python3 live_agent.py", help="command prefix of the agent")
    p.add_argument("--agent-cwd", default=".")
    p.add_argument("--agent-args", default="", help="extra args, e.g. '--firecrawl --fix-dates --max-turns 30 --episode-tokens 12000'")
    p.add_argument("--shots-root", default="")
    p.add_argument("--firecrawl-check", action="store_true", help="before starting: list Firecrawl sessions (key from env FIRECRAWL_API_KEY) and fail if any is still alive (it would hold one of the 2 slots)")
    p.add_argument("--require-agent-flag", action="append", default=[], help="refuse to start unless this flag is in --agent-args (executable invariant, e.g. --search-proxy)")
    p.add_argument("--rotate-arms", action="store_true", help="lane k starts with arm k %% n_arms (so no arm is always run first)")
    p.add_argument("--serp-cache", default="", help="serp.py cache dir (calls.count lives there); progress prints the search call count")
    p.add_argument("--serp-cap", type=int, default=0, help="serp.py call cap; stop loudly when it is (nearly) reached, because capped searches would invalidate the run")
    p.add_argument("--serp-log", default="", help="serp.py stderr log; 'serp: http NNN' lines are search failures")
    p.add_argument("--plan-only", action="store_true", help="print and check the plan, start nothing")
    a = p.parse_args()

    for flag in a.require_agent_flag:
        if flag not in a.agent_args.split():
            sys.exit(f"LIVE_FAILED required agent flag {flag} is missing from --agent-args (invariant, see KNOWN_ISSUES.md)")
    arms = a.arms.split()
    tasks = list(csv.DictReader(open(a.tasks), delimiter="\t"))
    ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids):
        sys.exit("LIVE_FAILED duplicate ids in the task file")
    expected = {(arm, i) for arm in arms for i in ids}
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)

    # 1. earlier results
    shas = {arm: (sha_of(a.adapters, arm) if (a.adapters or arm == "base") else None) for arm in arms}
    prev = {}
    prev_rerun = 0
    for f in sorted(os.listdir(a.prev_dir)) if a.prev_dir and os.path.isdir(a.prev_dir) else []:
        if not f.endswith(".jsonl"):
            continue
        for r in read_rows(os.path.join(a.prev_dir, f)):
            key = (r.get("arm"), tid(r))
            if key not in expected:
                continue
            if shas[key[0]] is not None and r.get("adapter_sha256") != shas[key[0]]:
                sys.exit(f"LIVE_FAILED earlier row {key} in {f} has adapter sha {str(r.get('adapter_sha256'))[:12]}, expected {str(shas[key[0]])[:12]}")
            if r.get("status") in RERUN:
                prev_rerun += 1
                continue
            prev[key] = r.get("status")
    pending = sorted(expected - set(prev))
    say(f"PLAN expected {len(expected)} | earlier done {len(prev)} (earlier crash/error rows to redo: {prev_rerun}) | pending {len(pending)}")
    if len(prev) + len(pending) != len(expected):
        sys.exit("LIVE_FAILED plan arithmetic is off")
    if a.expect_prev >= 0 and len(prev) != a.expect_prev:
        sys.exit(f"LIVE_FAILED earlier done count {len(prev)} != expected {a.expect_prev}: wrong/missing earlier results, nothing started")
    by = {t["id"]: t for t in tasks}
    for arm in arms:
        say(f"PLAN {arm}: earlier {sum(1 for k in prev if k[0] == arm)} pending {sum(1 for k in pending if k[0] == arm)}")

    # 2. lanes: round-robin the pending (arm, task) pairs over the lanes
    lane_tasks = {(k, arm): [] for k in range(a.lanes) for arm in arms}
    for n, (arm, i) in enumerate(pending):
        lane_tasks[(n % a.lanes, arm)].append(i)
    for (k, arm), lst in lane_tasks.items():
        with open(os.path.join(work, f"pend_{arm}_L{k}.tsv"), "w") as f:
            f.write("id\tsite\ttask\n")
            for i in lst:
                f.write(f"{i}\t{by[i]['site']}\t{by[i]['task']}\n")
    say("PLAN lanes: " + ", ".join(f"L{k}:" + "+".join(f"{arm}={len(lane_tasks[(k, arm)])}" for arm in arms) for k in range(a.lanes)))

    if a.plan_only:
        say("PLAN_OK")
        return
    if a.firecrawl_check:
        import urllib.request
        try:
            req = urllib.request.Request("https://api.firecrawl.dev/v2/interact", headers={"Authorization": "Bearer " + os.environ["FIRECRAWL_API_KEY"]})
            sess = json.loads(urllib.request.urlopen(req, timeout=60).read()).get("sessions", [])
        except Exception as e:
            sys.exit(f"LIVE_FAILED cannot list Firecrawl sessions: {type(e).__name__}")
        alive = [s for s in sess if s.get("status") not in ("destroyed", "stopped")]
        say(f"FIRECRAWL sessions listed {len(sess)}, alive {len(alive)}")
        if alive:
            sys.exit(f"LIVE_FAILED {len(alive)} Firecrawl session(s) still alive before the start (they hold slots of the 2 allowed): not starting")
    stop = threading.Event()
    state = {"children": {}, "events": [], "incomplete": []}
    lock = threading.Lock()

    def new_rows(arm, k):
        return read_rows(os.path.join(work, f"{arm}_L{k}.jsonl"))

    def missing(arm, k):
        have = {tid(r) for r in new_rows(arm, k)}
        return [i for i in lane_tasks[(k, arm)] if i not in have]

    def lane(k):
        order = arms[k % len(arms):] + arms[:k % len(arms)] if a.rotate_arms else arms
        for arm in order:
            if not lane_tasks[(k, arm)]:
                continue
            out = os.path.join(work, f"{arm}_L{k}.jsonl")
            for attempt in range(1, a.max_attempts + 1):
                if stop.is_set() or time.time() > a.deadline - 150:
                    break
                if not missing(arm, k):
                    break
                cmd = (a.agent_cmd.split() + ["--gain", "0.0" if arm == "base" else "1.0", "--arm", arm,
                       "--server", f"http://127.0.0.1:{ARM_PORT[arm]}", "--tasks", os.path.join(work, f"pend_{arm}_L{k}.tsv"),
                       "--out", out] + (["--shots-root", a.shots_root] if a.shots_root else []) + a.agent_args.split())
                log = open(os.path.join(work, f"{arm}_L{k}.log"), "a")
                log.write(f"\n=== lane {k} arm {arm} attempt {attempt} at {time.strftime('%H:%M:%S', time.gmtime())} ===\n"); log.flush()
                proc = subprocess.Popen(cmd, cwd=a.agent_cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=False)
                with lock:
                    state["children"][(k, arm)] = proc
                last_n, last_t = len(new_rows(arm, k)), time.time()
                extra = 120  # the first result also needs session creation + model load
                stalled = False
                while proc.poll() is None:
                    time.sleep(3)
                    n = len(new_rows(arm, k))
                    if n != last_n:
                        last_n, last_t, extra = n, time.time(), 0
                    if stop.is_set() or time.time() > a.deadline - 150 or time.time() - last_t > a.stall_s + extra:
                        stalled = not (stop.is_set() or time.time() > a.deadline - 150)
                        if stalled:
                            say(f"STALL lane {k} {arm}: no new result for {int(time.time() - last_t)} s, stopping the agent (closes its session)")
                            with lock:
                                state["events"].append(f"stall L{k} {arm}")
                        proc.terminate()
                        try:
                            proc.wait(40)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        break
                log.close()
                m = missing(arm, k)
                say(f"LANE {k} {arm} attempt {attempt}: agent exit {proc.returncode}, missing {len(m)}")
                if m:
                    with lock:
                        state["events"].append(f"retry L{k} {arm} attempt {attempt} (missing {len(m)})")
                    time.sleep(a.retry_wait)  # let the Firecrawl session slot free up before the next session
            m = missing(arm, k)
            if m:
                with lock:
                    state["incomplete"].append((k, arm, m))
        say(f"LANE_DONE {k}")

    def on_term(*_):
        say("SIGTERM received: stopping lanes")
        stop.set()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    threads = []
    for k in range(a.lanes):
        th = threading.Thread(target=lane, args=(k,), daemon=True)
        th.start()
        threads.append(th)
        time.sleep(a.stagger)

    def count_new():
        return sum(len(new_rows(arm, k)) for arm in arms for k in range(a.lanes))

    def lane_started_rows(k):
        return sum(len(new_rows(arm, k)) for arm in arms)

    def serp_stats():
        calls = errs = 0
        try:
            calls = int(open(os.path.join(a.serp_cache, "calls.count")).read() or 0) if a.serp_cache else 0
        except Exception:
            pass
        try:
            errs = sum(1 for l in open(a.serp_log, errors="replace") if l.startswith("serp:")) if a.serp_log else 0
        except Exception:
            pass
        return calls, errs

    def sync():
        if not a.sync:
            return
        try:
            os.makedirs(a.sync, exist_ok=True)
            for f in os.listdir(work):
                if f.endswith((".jsonl", ".log", ".tsv")):
                    shutil.copy2(os.path.join(work, f), os.path.join(a.sync, f))
            if a.shots_root and os.path.isdir(a.shots_root):
                shutil.copytree(a.shots_root, os.path.join(a.sync, "shots"), dirs_exist_ok=True)
        except Exception as e:
            say("sync failed:", type(e).__name__, e)

    t0 = time.time()
    healthy = False
    last_print = 0.0
    while any(t.is_alive() for t in threads):
        time.sleep(10)
        if not healthy:
            active = [k for k in range(a.lanes) if any(lane_tasks[(k, arm)] for arm in arms)]
            if all(lane_started_rows(k) > 0 for k in active):
                healthy = True
                say(f"LANES_HEALTHY {len(active)} lanes each produced a result after {int(time.time() - t0)} s")
            elif time.time() - t0 > a.health_timeout:
                logs = "".join(open(os.path.join(work, f), errors="replace").read()[-1500:] for f in os.listdir(work) if f.endswith(".log"))
                why = "firecrawl concurrency/rate limit (HTTP 429)" if "429" in logs else "no result"
                say(f"LIVE_FAILED lanes not healthy after {a.health_timeout} s: {why}")
                stop.set()
                for t in threads:
                    t.join(60)
                sync()
                sys.exit(2)
        if time.time() - last_print >= 60:
            last_print = time.time()
            say("progress: " + " ".join(f"{arm}=+{sum(len(new_rows(arm, k)) for k in range(a.lanes))}/{sum(len(lane_tasks[(k, arm)]) for k in range(a.lanes))}" for arm in arms)
                + f" | events {len(state['events'])}" + (" | serp calls %d errors %d" % serp_stats() if a.serp_cache else ""))
            if a.serp_cache:
                c, e = serp_stats()
                if a.serp_cap and c >= a.serp_cap - 5:
                    say(f"LIVE_FAILED search cap nearly reached ({c}/{a.serp_cap}): later searches would return 'limit reached' and invalidate the run")
                    stop.set()
                    for t in threads:
                        t.join(60)
                    sync()
                    sys.exit(4)
                if e >= 10 and e > 0.2 * (c + e):
                    say(f"LIVE_FAILED search page is failing ({e} errors, {c} ok): results would be invalid")
                    stop.set()
                    for t in threads:
                        t.join(60)
                    sync()
                    sys.exit(3)
            sync()
        if time.time() > a.deadline - 150:
            say("time is up: stopping lanes")
            stop.set()
    for t in threads:
        t.join(90)
    sync()

    # 3. verification
    final = dict(prev)
    bad_sha = 0
    for arm in arms:
        for k in range(a.lanes):
            for r in new_rows(arm, k):
                if shas[arm] is not None and r.get("adapter_sha256") != shas[arm]:
                    bad_sha += 1
                final[(arm, tid(r))] = r.get("status")
    miss = sorted(expected - set(final))
    for arm in arms:
        c = collections.Counter(v for (ar, _), v in final.items() if ar == arm)
        say(f"RESULT {arm}: {dict(c)} (total {sum(c.values())}/{len(ids)})")
    cap = [r for arm in arms for k in range(a.lanes) for r in new_rows(arm, k) if r.get("status") == "captcha"]
    g = sum(1 for r in cap if "google." in (r.get("final_url") or ""))
    if cap:
        say(f"CAPTCHA episodes this run: {len(cap)}; on a Google page: {g}; on the task's own site: {sum(1 for r in cap if (r.get('final_url') or '').split('/')[2:3] == (r.get('site') or '').split('/')[2:3])}"
            + ("  -> MOST ARE GOOGLE: the search proxy is not working or not on" if g > 0.3 * len(cap) else ""))
    if a.serp_cache:
        say("SERP calls %d errors %d" % serp_stats())
    err = sum(1 for v in final.values() if v in RERUN)
    credits = 0
    for f in os.listdir(work):
        if f.endswith(".log"):
            for line in open(os.path.join(work, f), errors="replace"):
                if "credits billed" in line:
                    try:
                        credits += int(line.split("credits billed")[1].split(",")[0])
                    except ValueError:
                        pass
    say(f"firecrawl credits billed this run: {credits} | events: {state['events']}")
    json.dump({"missing": miss, "final": {f"{k[0]}|{k[1]}": v for k, v in final.items()}, "events": state["events"]},
              open(os.path.join(work, "final_status.json"), "w"))
    sync()
    if miss or bad_sha:
        say(f"LIVE_INCOMPLETE missing {len(miss)} bad_sha {bad_sha}: {miss[:12]}")
        sys.exit(1)
    say(f"LIVE_OK all {len(expected)} episodes present ({err} with crash/error/model_error status)")


if __name__ == "__main__":
    main()
