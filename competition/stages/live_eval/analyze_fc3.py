"""Paired analysis of the big live eval (fc3). Usage: python3 analyze_fc3.py runs/fc3  (reads out/*_L*.jsonl and norm/judged_{,glm_}*.jsonl)
Success = judge majority (both judges reported separately). Sets: ALL (174 tasks, Cambridge Dictionary tasks dropped; a captcha/blocked/error/skipped episode counts as a fail),
CLEAN (tasks where no arm ended captcha/blocked/error/skipped/model_error). Paired wins/losses vs base, exact two-sided sign test."""
import collections, glob, json, math, sys
R = sys.argv[1]
status, site = {}, {}
for f in glob.glob(f"{R}/out/*_L*.jsonl"):
    for l in open(f):
        r = json.loads(l); status[(r["id"], r["arm"])] = r["status"]; site[r["id"]] = r.get("site") or ""
def load(pat):
    d = {}
    for f in glob.glob(pat):
        for l in open(f):
            r = json.loads(l)
            if r.get("success") is not None: d[(r["id"], r["arm"])] = bool(r["success"])
    return d
judges = {"Ember": load(f"{R}/norm/judged_[wo]*.jsonl"), "GLM": load(f"{R}/norm/judged_glm_*.jsonl")}
ARMS = ["base", "x125", "w7_50"]
import os
ids = sorted({i for i, _ in status if "cambridge" not in site[i]})
if os.environ.get("UNSEEN"):   # file of task ids whose start-site domain never appears in the training data
    keep = set(open(os.environ["UNSEEN"]).read().split()); ids = [i for i in ids if i in keep]
BAD = {"captcha", "blocked", "error", "skipped", "model_error"}
clean = [i for i in ids if all(status.get((i, a)) not in BAD and status.get((i, a)) for a in ARMS)]
def sign(w, l):
    n = w + l
    if n == 0: return 1.0
    k = min(w, l); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(1.0, p)
def block(name, tasks, J):
    tasks = [i for i in tasks if all((i, a) in J for a in ARMS)]
    s = {a: sum(J[(i, a)] for i in tasks) for a in ARMS}
    out = f"  {name}: n={len(tasks)} | " + " ".join(f"{a} {s[a]} ({s[a]/max(1,len(tasks)):.1%})" for a in ARMS)
    for a in ARMS[1:]:
        w = sum(1 for i in tasks if J[(i, a)] and not J[(i, "base")]); l = sum(1 for i in tasks if J[(i, "base")] and not J[(i, a)])
        out += f" | {a} vs base +{w}/-{l} p={sign(w, l):.2f}"
    print(out)
for jn, J in judges.items():
    print(f"== {jn}: judged rows {len(J)}")
    block("ALL (no Cambridge)", ids, J)
    block("CLEAN (no arm blocked/failed)", clean, J)
    for ds in ("webgym_test", "webvoyager", "online_mind2web"):
        block(f"ALL {ds}", [i for i in ids if i.startswith(ds)], J)
        block(f"CLEAN {ds}", [i for i in clean if i.startswith(ds)], J)
st = collections.Counter((a, status[(i, a)]) for i in ids for a in ARMS)
print("statuses (no Cambridge):", {a: {s: n for (aa, s), n in st.items() if aa == a} for a in ARMS})
print("tasks", len(ids), "clean", len(clean))
