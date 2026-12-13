"""Pack what the GPU held-out eval needs into one tgz and, with --upload, put it in the private bucket as heldout/bundle.tgz:
the scorer + env code, the 51 test episodes with only their screenshots, and three adapters (a685, z50, x125).
Usage (.venv-mlxvlm082): python heldout_pack.py [--upload]"""
import argparse, configparser, json, os, shutil, tarfile, tempfile

HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.realpath(__file__))
COMP = os.path.dirname(HERE)
DATA = f"{HOME}/Downloads/halo-data"
EXPORT = f"{DATA}/whole_scale/whole_task/export_x_fix"
IMAGES = f"{DATA}/whole_scale/whole_task/export_x/replay_images_all"
HALO = f"{HOME}/Downloads/halo-work/halo-private/halo"
OUT = f"{HOME}/Downloads/halo-work/heldout_bundle.tgz"
ADAPTERS = {"a685": f"{DATA}/modalsmoke4_get/modalsmoke4/train/checkpoint-685",
            "z50": f"{DATA}/warmz10_ckpt/checkpoint-50", "x125": f"{DATA}/warmx1b_ckpt/checkpoint-125"}
MLP = ("gate_proj", "up_proj", "down_proj")


def build():
    import pandas as pd
    df = pd.read_parquet(f"{EXPORT}/test.parquet")
    refs = set()
    for a in df["answer"]:
        a = json.loads(a) if isinstance(a, str) else a
        for st in a["states"].values():
            if st.get("image_path"):
                refs.add(st["image_path"])
    missing = [r for r in refs if not os.path.exists(f"{IMAGES}/{r}")]
    assert not missing, f"{len(missing)} test images missing, e.g. {missing[:3]}"
    tmp = tempfile.mkdtemp()
    with tarfile.open(OUT, "w:gz") as tar:
        for f in ("run_heldout_local.py", "score_endpoint.py"):
            tar.add(f"{COMP}/local_eval/{f}", f"halo_competition/local_eval/{f}")
        tar.add(f"{COMP}/gemini/scratch/screen_replay.py", "halo_competition/gemini/scratch/screen_replay.py")
        for root, dirs, files in os.walk(HALO):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for f in files:
                if f.endswith(".py"):
                    full = os.path.join(root, f)
                    tar.add(full, "Downloads/halo-work/halo-private/halo/" + os.path.relpath(full, HALO))
        tar.add(f"{EXPORT}/test.parquet", "export/test.parquet")
        for r in sorted(refs):
            tar.add(f"{IMAGES}/{r}", f"export/images/{r}")
        if os.path.exists(f"{DATA}/whole2/step685.json"):
            tar.add(f"{DATA}/whole2/step685.json", "Downloads/halo-data/whole2/step685.json")
        for name, src in ADAPTERS.items():
            cfg = json.load(open(f"{src}/adapter_config.json"))
            cfg["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj"] + (list(MLP) if name == "x125" else [])
            p = f"{tmp}/{name}_cfg.json"
            json.dump(cfg, open(p, "w"), indent=1)
            tar.add(p, f"adapters/{name}/adapter_config.json")
            tar.add(f"{src}/adapter_model.safetensors", f"adapters/{name}/adapter_model.safetensors")
    shutil.rmtree(tmp)
    return OUT, len(refs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()
    path, n_img = build()
    with tarfile.open(path) as tar:
        names = tar.getnames()
    leaked = [m for m in names if "venkata" in m.lower()]
    print(f"bundle {path}: {os.path.getsize(path) / 1e6:.1f} MB, {len(names)} files, {n_img} test images; names with a personal detail: {len(leaked)}")
    assert not leaked and os.path.getsize(path) < 400e6
    if args.upload:
        from huggingface_hub import HfApi
        config = configparser.ConfigParser()
        config.read(os.path.expanduser("~/.cache/huggingface/stored_tokens"))
        api = HfApi(token=config["hf_credit"]["hf_token"])
        bucket = f"{api.whoami()['name']}/halo-runs"
        assert api.bucket_info(bucket).private, "bucket is not private"
        api.batch_bucket_files(bucket, add=[(path, "heldout/bundle.tgz")])
        print("uploaded to the private bucket as heldout/bundle.tgz")
