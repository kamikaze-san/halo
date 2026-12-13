"""Pack the 4-arm live WebGym eval into one tgz (+ --upload to the private bucket as live_w7/bundle.tgz): live_agent + act_shim +
env code + the 60-task file + four arms' adapters (z50, x125, wzmix7 ck50; the base arm has none). Usage (.venv-mlxvlm082): python live_pack.py [--upload]"""
import argparse, configparser, json, os, shutil, tarfile, tempfile

HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.realpath(__file__))
COMP = os.path.dirname(HERE)
LIVE = f"{HOME}/Downloads/halo-work/collab/live-eval"
HALO = f"{HOME}/Downloads/halo-work/halo-private/halo"
DATA = f"{HOME}/Downloads/halo-data"
OUT = f"{HOME}/Downloads/halo-work/live_bundle_fc.tgz"
ADAPTERS = {"z50": (f"{DATA}/warmz10_ckpt/checkpoint-50", False), "x125": (f"{DATA}/warmx1b_ckpt/checkpoint-125", True),
            "w7_50": (f"{COMP}/ckpt_backup/wzmix7/checkpoint-50", True)}
MLP = ["gate_proj", "up_proj", "down_proj"]

tmp = tempfile.mkdtemp()
with tarfile.open(OUT, "w:gz") as tar:
    for f in ("live_agent.py", "act_shim.py", "model_server.py", "shard_tsv.py"):
        tar.add(f"{LIVE}/{f}", f"live-eval/{f}")
    for f in sorted(os.listdir(f"{LIVE}/ref")):
        if f.endswith(".py"):
            tar.add(f"{LIVE}/ref/{f}", f"live-eval/ref/{f}")
    tar.add(f"{LIVE}/data/webgym_test.tsv", "live-eval/data/webgym_test.tsv")
    tar.add(f"{LIVE}/data/webgym_rerun.tsv", "live-eval/data/webgym_rerun.tsv")
    for root, dirs, files in os.walk(HALO):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            if f.endswith(".py"):
                full = os.path.join(root, f)
                tar.add(full, "Downloads/halo-work/halo-private/halo/" + os.path.relpath(full, HALO))
    for name, (src, mlp) in ADAPTERS.items():
        cfg = json.load(open(f"{src}/adapter_config.json"))
        cfg["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj"] + (MLP if mlp else [])
        p = f"{tmp}/{name}.json"
        json.dump(cfg, open(p, "w"), indent=1)
        tar.add(p, f"adapters/{name}/adapter_config.json")
        tar.add(f"{src}/adapter_model.safetensors", f"adapters/{name}/adapter_model.safetensors")
shutil.rmtree(tmp)
with tarfile.open(OUT) as t:
    names = t.getnames()
leaked = [m for m in names if "venkata" in m.lower()]
print(f"bundle {OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB, {len(names)} files; names with a personal detail: {len(leaked)}")
assert not leaked and os.path.getsize(OUT) < 300e6
ap = argparse.ArgumentParser(); ap.add_argument("--upload", action="store_true")
if ap.parse_args().upload:
    from huggingface_hub import HfApi
    config = configparser.ConfigParser(); config.read(os.path.expanduser("~/.cache/huggingface/stored_tokens"))
    api = HfApi(token=config["hf_credit"]["hf_token"])
    bucket = f"{api.whoami()['name']}/halo-runs"
    assert api.bucket_info(bucket).private, "bucket is not private"
    api.batch_bucket_files(bucket, add=[(OUT, "live_w7/bundle.tgz")])
    print("uploaded as live_w7/bundle.tgz")
