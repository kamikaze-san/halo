"""Do the browser and the local sites work inside a Hugging Face job, and how fast? (RESULTS_halo.md §243)
Runs INSIDE the job, or on the Mac as a rehearsal (the same file, HOME and sandbox as they are there). Replays the 7 saved
successful attempts one after the other, then all 7 at the same time on separate site copies, and compares each with what
the Mac saw: same address, same page text, same verifier result. Prints BROWSER_TEST lines and writes summary.json.
  python3 browser_test.py <out dir>"""
import json, os, sys, threading, time

import webharbor as W
import replay as R

SPECS = [("qwen_agent", e) for e in "adopt_a_pet_13 bestbuy_10 bestbuy_5 cookpad_16 fedex_15 fedex_2".split()] + [("adopt_fixed/tries", "adopt_a_pet_13_t2")]


def episode_row(kind, name):
    for r in map(json.loads, open(f"{W.OUT}/{kind}/episodes.jsonl")):
        if f"{r['site']}_{r['number']}" + (f"_t{r['try']}" if "try" in r else "") == name:
            return r


def one(kind, name, slot, browser, out):
    row = episode_row(kind, name)
    site, started = W.Site(row["site"], slot), time.time()
    try:
        _, steps, shots, answer, compared = R.replay(site, browser, f"{W.OUT}/{kind}/{name}", f"{out}/{kind.replace('/', '_')}_{name}_s{slot}")
        replayed = time.time() - started
        graded = site.grade(row["number"], steps, answer, f"{out}/{kind.replace('/', '_')}_{name}_s{slot}/grade", shots)
    finally:
        site.stop()
    saved = json.load(open(f"{W.OUT}/{kind}/{name}/grade/trajectory.json"))["steps"]
    diffs = []
    for i, (new, old) in enumerate(zip(steps, saved), 1):  # where the page differs from the saved attempt: what each shows
        if R.path(new["url_after"]) != R.path(old["url_after"]) or (old.get("observed_text") is not None and new["observed_text"] != old["observed_text"]):
            a, b = old.get("observed_text") or "", new["observed_text"]
            at = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
            diffs.append(dict(step=i, action=new["action"], saved_url=R.path(old["url_after"])[:150], now_url=R.path(new["url_after"])[:150],
                              saved_len=len(a), now_len=len(b), first_difference_at=at, saved_text=a[max(0, at - 60):at + 120], now_text=b[max(0, at - 60):at + 120]))
    return dict(attempt=f"{kind}:{name}", slot=slot, diffs=diffs, steps=len(steps), seconds=round(time.time() - started, 1), replay_seconds=round(replayed, 1),
                screens=len(compared), same_address=sum(c["address"] for c in compared), same_text=sum(c["text"] is not False for c in compared),
                pixels_under_1pct=sum(c["pixels"] < .01 for c in compared), worst_pixels=round(max(c["pixels"] for c in compared), 3),
                saved_passed=bool(row["passed"]), passed_now=graded["passed"], grader_error=graded["error"][-200:])


def show(label, row):
    print(f"BROWSER_TEST {label} {row['attempt']:36} {row['steps']:2} steps {row['seconds']:5.1f}s | address {row['same_address']}/{row['screens']} "
          f"text {row['same_text']}/{row['screens']} pixels<1% {row['pixels_under_1pct']}/{row['screens']} worst {row['worst_pixels']} | "
          f"passed saved {row['saved_passed']} now {row['passed_now']} {row['grader_error']}", flush=True)


def main(out):
    os.makedirs(out, exist_ok=True)
    print(f"BROWSER_TEST host cores {os.cpu_count()} python {sys.version.split()[0]} sandbox {'off' if os.environ.get('WEBHARBOR_NO_SANDBOX') else 'on'}", flush=True)
    summary = dict(cores=os.cpu_count())
    browser, started, serial = W.Browser(), time.time(), []
    for kind, name in SPECS:
        serial.append(one(kind, name, 0, browser, out))
        show("serial  ", serial[-1])
    summary["serial_wall_s"] = round(time.time() - started, 1)
    again = []  # the same attempt again, one after another, to see whether a difference comes back
    for _ in range(3):
        again.append(one("qwen_agent", "cookpad_16", 0, browser, out))
        show("again   ", again[-1])
    summary["again"] = again
    browser.proc.kill()
    print(f"BROWSER_TEST serial wall {summary['serial_wall_s']}s for {len(SPECS)} attempts", flush=True)
    parallel, lock, started = [], threading.Lock(), time.time()

    def work(slot, kind, name):
        browser = W.Browser()
        try:
            row = one(kind, name, slot, browser, out)
        except Exception as e:
            row = dict(attempt=f"{kind}:{name}", slot=slot, error=f"{type(e).__name__}: {str(e)[:300]}")
        finally:
            browser.proc.kill()
        with lock:
            parallel.append(row)
            if "error" in row:
                print(f"BROWSER_TEST parallel {row['attempt']} FAILED {row['error']}", flush=True)
            else:
                show("parallel", row)

    threads = [threading.Thread(target=work, args=(i + 1, k, n)) for i, (k, n) in enumerate(SPECS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summary["parallel_wall_s"] = round(time.time() - started, 1)
    ok = [r for r in parallel if "error" not in r]
    summary.update(serial=serial, parallel=parallel,
                   same_result_serial=sum(r["saved_passed"] == r["passed_now"] for r in serial),
                   same_result_parallel=sum(r["saved_passed"] == r["passed_now"] for r in ok), parallel_failed=len(parallel) - len(ok))
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print(f"BROWSER_TEST parallel wall {summary['parallel_wall_s']}s for {len(SPECS)} attempts at once | same verifier result: serial "
          f"{summary['same_result_serial']}/{len(serial)}, parallel {summary['same_result_parallel']}/{len(SPECS)}", flush=True)
    print("BROWSER_TEST DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
