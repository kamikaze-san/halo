"""Browser-free screen_step eval (the organizers' eval command) for base vs the published adapter, on Modal. Two functions, both always defined:
  mock : CPU only (cents). Same job script with a fake model server and 12 screens: proves the plumbing (Halo import, dataset, config, grading, output).
  real : one RTX PRO 6000. vLLM (V2 runner off, LoRA) + eval_env.py on all 226 screens x 3 samples, base then adapter.
  .venv-modal/bin/modal run modal_run/screen_eval_modal.py --mode mock --go     (and --mode real --go, only with the user's approval)
No secrets. Output: Modal Volume halo-live-eval, screen_eval_<mode>/."""
import os, subprocess, threading, time

import modal

HERE = os.path.dirname(os.path.realpath(__file__))
HOME = os.path.expanduser("~")
IMAGE = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
         .run_commands(
             "python3 -m venv /opt/modalpy",
             "/opt/modalpy/bin/pip install --no-cache-dir modal==1.7.0 'huggingface_hub>=1.8.0'",
             "printf '#!/bin/sh\\nexec /opt/modalpy/bin/python \"$@\"\\n' > /usr/local/bin/python && chmod +x /usr/local/bin/python",
             "/usr/local/bin/python -c 'import modal, grpclib, typing_extensions; print(\"modal runtime ok\", modal.__version__)'",
             # Halo's eval client needs trl/datasets/etc. (the vLLM image has only the serving stack); a venv that sees the system packages keeps vLLM untouched
             "python3 -m venv --system-site-packages /opt/evalenv",
             "/opt/evalenv/bin/pip install --no-cache-dir trl==1.14.2 accelerate==1.11.0 datasets==5.0.1 backoff boto3 click ddgs 'ruamel-yaml>=0.19.1,<0.20' tabulate typer==0.25.1 peft==0.22.0 multiprocess==0.70.19 s3fs mcp==1.30.0 'openai>=1.44.1,<2' pandas==2.3.3 pyarrow==24.0.0 'pydantic>=2.6.4,<3' transformers==5.24.1 tokenizers==0.23.1 ray[default]==2.58.0 wandb==0.25.1 clearml==2.1.8 faiss-cpu flash-linear-attention==0.6.0 fla-core==0.6.0 liger-kernel==0.8.4 bitsandbytes==0.49.2 sentence-transformers==6.1.0",
             "/opt/evalenv/bin/python -c 'import trl, datasets, openai; print(\"evalenv ok\", trl.__version__)'",
         ).entrypoint([])
         .add_local_file(f"{HOME}/Downloads/halo-work/screen_eval_bundle.tgz", "/bundle.tgz")
         .add_local_file(os.path.join(HERE, "..", "gpu_pilot", "screen_eval_job.sh"), "/job.sh"))
app = modal.App("halo-screen-eval")
vol = modal.Volume.from_name("halo-live-eval", create_if_missing=True)


def _run(mode, budget_s):
    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    p = subprocess.Popen(["bash", "/job.sh"], env=dict(os.environ, MODE=mode, JOB_BUDGET_S=str(budget_s)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line.rstrip(), flush=True)
    rc = p.wait(); stop.set(); vol.commit(); print("job exit", rc, flush=True); return rc


@app.function(image=IMAGE, cpu=4, memory=16384, timeout=20 * 60, volumes={"/out": vol})
def mock():
    return _run("mock", 18 * 60)


@app.function(image=IMAGE, gpu="RTX-PRO-6000", timeout=50 * 60, volumes={"/out": vol})
def real():
    return _run("real", 48 * 60)


@app.local_entrypoint()
def main(mode: str = "mock", go: bool = False):
    if not go:
        print("Not launching: pass --go."); return
    t0 = time.time(); rc = (mock if mode == "mock" else real).remote()
    print(f"done in {(time.time() - t0) / 60:.1f} min, rc {rc}")
