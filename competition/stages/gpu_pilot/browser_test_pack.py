"""Pack what the browser test needs (the 7 sites, the 7 successful attempts, the replay code) into one tgz and, with --upload,
put it in the private bucket as envtest/bundle.tgz. WebHarbor has no licence: this stays in the user's private bucket.
Usage (.venv-mlxvlm082): python browser_test_pack.py [--upload]"""
import argparse, configparser, io, os, subprocess, sys, tarfile

HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.realpath(__file__))
COMP = os.path.dirname(HERE)
DATA = f"{HOME}/Downloads/halo-data"
BASE = f"{DATA}/third_party/webharbor"
RUNS = f"{DATA}/webharbor_runs"
OUT = f"{HOME}/Downloads/halo-work/browser_test_bundle.tgz"
SITES = "amtrak bestbuy ryanair cookpad adopt_a_pet google_shopping fedex".split()
ATTEMPTS = [("qwen_agent", e) for e in "adopt_a_pet_13 bestbuy_10 bestbuy_5 cookpad_16 fedex_15 fedex_2".split()] + [("adopt_fixed/tries", "adopt_a_pet_13_t2")]
SKIP = ("__pycache__", ".pyc", "server.log")


def build():
    names = []
    with tarfile.open(OUT, "w:gz") as tar:
        def add(path, arc):
            for root, dirs, files in os.walk(path) if os.path.isdir(path) else [(os.path.dirname(path), [], [os.path.basename(path)])]:
                dirs[:] = [d for d in dirs if d not in ("instance", "__pycache__")]
                for f in files:
                    if any(x in f for x in SKIP):
                        continue
                    full = os.path.join(root, f)
                    rel = os.path.relpath(full, path) if os.path.isdir(path) else ""
                    tar.add(full, arcname=os.path.join(arc, rel) if rel else arc)
                    names.append(arc)
        for f in ("webharbor.py", "replay.py", "driver.py", "score_wh.py"):
            add(f"{COMP}/live_env/{f}", f"halo_competition/live_env/{f}")
        add(f"{COMP}/cua_env/driver.py", "halo_competition/cua_env/driver.py")
        add(f"{HERE}/browser_test.py", "halo_competition/live_env/browser_test.py")
        for s in SITES:
            add(f"{BASE}/run/{s}", f"Downloads/halo-data/third_party/webharbor/run/{s}")
        add(f"{BASE}/repo/harbor/sites-metadata.json", "Downloads/halo-data/third_party/webharbor/repo/harbor/sites-metadata.json")
        add(f"{BASE}/tasks_meta/train_ids.json", "Downloads/halo-data/third_party/webharbor/tasks_meta/train_ids.json")
        for kind in sorted({k for k, _ in ATTEMPTS}):
            for f in ("episodes.jsonl", "regraded.jsonl"):
                if os.path.exists(f"{RUNS}/{kind}/{f}"):
                    add(f"{RUNS}/{kind}/{f}", f"Downloads/halo-data/webharbor_runs/{kind}/{f}")
        for kind, name in ATTEMPTS:
            add(f"{RUNS}/{kind}/{name}/grade", f"Downloads/halo-data/webharbor_runs/{kind}/{name}/grade")
        freeze = subprocess.run([f"{DATA}/venvs/webharbor/bin/python", "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout.encode()
        info = tarfile.TarInfo("requirements.txt")
        info.size = len(freeze)
        tar.addfile(info, io.BytesIO(freeze))
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()
    path = build()
    size = os.path.getsize(path)
    with __import__("tarfile").open(path) as tar:
        members = tar.getnames()
    leaked = [m for m in members if "venkata" in m.lower()]
    print(f"bundle {path}: {size / 1e6:.1f} MB, {len(members)} files; names with a personal detail: {len(leaked)}")
    assert not leaked and size < 200e6
    if args.upload:
        from huggingface_hub import HfApi
        config = configparser.ConfigParser()
        config.read(os.path.expanduser("~/.cache/huggingface/stored_tokens"))
        api = HfApi(token=config["hf_credit"]["hf_token"])
        bucket = f"{api.whoami()['name']}/halo-runs"
        assert api.bucket_info(bucket).private, "bucket is not private"
        api.batch_bucket_files(bucket, add=[(path, "envtest/bundle.tgz")])
        print("uploaded to the private bucket as envtest/bundle.tgz")
