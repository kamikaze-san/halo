"""Big live eval (fc3): 3 arms (base, x125, wzmix7 ck50) x 180 tasks (WebGym test, WebVoyager, Online-Mind2Web), ONE Modal RTX PRO 6000, headed Google Chrome under
Xvfb, ~18 lanes, every browser's search pages redirected to a local Tavily page (live_agent --search-proxy; label: "with Tavily search"). Orchestration, completeness
verification and the failure breakdown: gpu_pilot/fc2/orchestrate.py. The Tavily key is read in-process at launch into a Modal secret, never printed.
  Plan only (no modal import): python3 modal_run/live_eval_plan.py --arms 3 --tasks 180 --timeout-min 80
  Launch: LIVE_EVAL_GO=1 .venv-modal/bin/modal run modal_run/live_eval3_modal.py --go        Results: Modal Volume halo-live-eval, live_fc3/out"""
import os, subprocess, threading, time

import modal

HERE = os.path.dirname(os.path.realpath(__file__))
HOME = os.path.expanduser("~")
BUNDLE = f"{HOME}/Downloads/halo-work/live_bundle_fc3.tgz"
GO = os.environ.get("LIVE_EVAL_GO") == "1"
TIMEOUT_S = int(os.environ.get("LIVE_EVAL_TIMEOUT_MIN", "80")) * 60

IMAGE = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
         .run_commands(
             "python3 -m venv /opt/modalpy",
             "/opt/modalpy/bin/pip install --no-cache-dir modal==1.7.0 'huggingface_hub>=1.8.0'",
             "printf '#!/bin/sh\\nexec /opt/modalpy/bin/python \"$@\"\\n' > /usr/local/bin/python && chmod +x /usr/local/bin/python",
             "/usr/local/bin/python -c 'import modal, grpclib, typing_extensions; print(\"modal runtime ok\", modal.__version__)'",
             "python3 -m pip install --no-cache-dir pandas pyarrow pillow playwright==1.60.0",
             "apt-get update && apt-get install -y --no-install-recommends xvfb && rm -rf /var/lib/apt/lists/*",
             "python3 -m playwright install --with-deps chrome",
             "ls -la /opt/google/chrome/chrome && /opt/google/chrome/chrome --version",
         ).entrypoint([])
         .add_local_file(BUNDLE, "/bundle.tgz")
         .add_local_file(os.path.join(HERE, "..", "gpu_pilot", "live_job_fc3.sh"), "/job.sh")
         .add_local_file(os.path.join(HERE, "..", "gpu_pilot", "fc2", "orchestrate.py"), "/tools/orchestrate.py")
         .add_local_file(os.path.join(HERE, "..", "live_env", "serp.py"), "/tools/serp.py"))
app = modal.App("halo-live-eval3")
vol = modal.Volume.from_name("halo-live-eval", create_if_missing=True)
# Defined identically locally and in the container (a conditional definition crash-looped a launch on 13 Dec). Real key read only when launching.
_key = ""
if GO:
    _key = open(f"{HOME}/.config/tavily/key").read().strip()  # in-process only, never printed
secrets = [modal.Secret.from_dict({"TAVILY_API_KEY": _key or "not-set-locally"})]


@app.function(image=IMAGE, gpu="RTX-PRO-6000", timeout=TIMEOUT_S, volumes={"/out": vol}, secrets=secrets)
def run(budget_s: int = TIMEOUT_S - 120, limit: int = 0, lanes: int = 18, arms: str = "base x125 w7_50"):
    stop = threading.Event()

    def committer():
        while not stop.wait(60):
            try:
                vol.commit()
            except Exception as e:
                print("commit failed:", type(e).__name__, flush=True)

    threading.Thread(target=committer, daemon=True).start()
    env = dict(os.environ, JOB_BUDGET_S=str(budget_s), LANES=str(lanes), ARMS=arms, **({"LIMIT": str(limit)} if limit else {}))
    p = subprocess.Popen(["bash", "/job.sh"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line.rstrip(), flush=True)
    rc = p.wait()
    stop.set()
    vol.commit()
    print("job exit", rc, flush=True)
    return rc


@app.local_entrypoint()
def main(go: bool = False, limit: int = 0, lanes: int = 18, arms: str = "base x125 w7_50"):
    if not (go and GO):
        print("Not launching: needs LIVE_EVAL_GO=1 and --go. (Plan: python3 modal_run/live_eval_plan.py)")
        return
    t0 = time.time()
    rc = run.remote(limit=limit, lanes=lanes, arms=arms)
    print(f"done in {(time.time() - t0) / 60:.1f} min, rc {rc}; results in Modal Volume halo-live-eval at live_fc3/out")
