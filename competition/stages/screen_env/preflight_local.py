"""Local (free) preflight gate for a Halo replay export. A paid run may start only if this exits 0.
Steps: (1) validate_export rules, (2) image audit against source builds (audit_images.py args after --), (3) unpack the tar and
replay EVERY train+test episode through the real ScreenReplayEnvironment with an oracle policy: no exception, images readable,
episode ends. Reports oracle solve rate (answer steps may be scored by the decider/key facts, so only crashes and a very low
solve rate fail the gate).
Usage: ~/Downloads/halo-work/halo/.venv-mac/bin/python preflight_local.py <export dir> [--audit KIND=pq:tar,pq:tar ...]"""
import json, os, subprocess, sys, tarfile, tempfile, shutil, collections, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.abspath(os.path.join(HERE, "..", "gemini", "scratch"))
for p in (os.path.expanduser("~/Downloads/halo-work/halo-private"), os.path.abspath(os.path.join(HERE, "..", "graph_env")), SCRATCH):
    if p not in sys.path: sys.path.insert(0, p)
import pyarrow.parquet as pq

d = os.path.abspath(sys.argv[1]); audit = sys.argv[sys.argv.index("--audit") + 1:] if "--audit" in sys.argv else []
fail = []
def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True); print((r.stdout + r.stderr).strip().splitlines()[-3:] and "\n".join((r.stdout + r.stderr).strip().splitlines()[-3:])); return r.returncode
print("== 1 validate_export"); 
if run([sys.executable, os.path.join(HERE, "validate_export.py"), d]): fail.append("validate_export")
print("== 2 audit_images")
if not audit: fail.append("no --audit sources given (image audit is mandatory)")
elif run([sys.executable, os.path.join(HERE, "audit_images.py"), d] + audit): fail.append("audit_images")
print("== 3 oracle replay through the real env")
from test_screen_replay import oracle_reply_for_state
from screen_replay import ScreenReplayEnvironment, EPISODE_KEY, format_initial_prompt
from halo.environments.episodes.episode_keys import SOLVE_RATE_KEY
tmp = tempfile.mkdtemp(prefix="preflight_")
try:
    with tarfile.open(os.path.join(d, "replay_images.tar")) as t: t.extractall(tmp, filter='data')
    env = ScreenReplayEnvironment(images_root=tmp, max_turns=13)
    res = collections.defaultdict(lambda: [0, 0]); errs = []; gaps = []; unsolved = []; wh_skipped = 0
    for split in ("train", "test"):
        for r in pq.read_table(os.path.join(d, split + ".parquet")).to_pylist():
            if r["kind"] == "webharbor": wh_skipped += 1; continue  # live rows: tested by the WebHarbor suites, not replayable
            ep = json.loads(r["answer"]); eid = r["id"]
            try:
                ids, [step] = env.reset([r["prompt"] if isinstance(r["prompt"], str) else format_initial_prompt(ep)], [{EPISODE_KEY: ep}])
                n = 0
                while not step.done and n < 40:
                    sid = step.trajectory.info["_replay"]["cur_state"]
                    [step] = env.step(ids, [oracle_reply_for_state(ep, sid)]); n += 1
                solved = float(step.trajectory.info[SOLVE_RATE_KEY]) > 0
                res[(split, r["kind"])][0] += 1; res[(split, r["kind"])][1] += solved
                if not solved: unsolved.append((split, r["kind"], eid))
                env.cleanup(ids)
            except RuntimeError as e:
                if str(e).startswith("no oracle action"): gaps.append((split, r["kind"], eid, str(e)[:80]))  # helper cannot plan a path: not an env crash
                else: errs.append((split, r["kind"], eid, f"RuntimeError: {str(e)[:120]}"))
            except Exception as e:
                errs.append((split, r["kind"], eid, f"{type(e).__name__}: {str(e)[:120]}"))
    for k, (n, s) in sorted(res.items()): print(f"  {k[0]:5s} {k[1]:18s} replayed {n:3d}  oracle-solved {s:3d}")
    print(f"  live webharbor rows skipped (not replayable): {wh_skipped}")
    print(f"  exceptions: {len(errs)}", *errs[:20], sep="\n    ")
    tot = sum(v[0] for v in res.values()); sol = sum(v[1] for v in res.values())
    print(f"  oracle could not plan a path (helper gap, check by hand): {len(gaps)}", *gaps[:5], sep="\n    ")
    if len(gaps) > 0.05 * (tot + len(errs) + len(gaps)): fail.append(f"{len(gaps)} episodes with no oracle path")
    if errs: fail.append(f"{len(errs)} episodes raised in the env")
    if tot + len(errs) == 0 or sol < 0.8 * max(tot, 1): fail.append(f"oracle solved only {sol}/{tot}")
    print("  unsolved by oracle:", unsolved[:8])
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("\nPREFLIGHT", "FAILED: " + "; ".join(fail) if fail else "PASSED")
sys.exit(1 if fail else 0)
