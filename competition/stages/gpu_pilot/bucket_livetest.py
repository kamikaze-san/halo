"""Can a checkpoint written into the mounted bucket be fetched from the Mac WHILE the job still runs, and is it still
there after the job is cancelled? One cpu-basic job (about a cent) writes a checkpoint-shaped directory (state file
renamed into place last, as Halo's save publishes it), then sleeps until cancelled. Usage: python bucket_livetest.py"""
import configparser, hashlib, os, tempfile, time

from huggingface_hub import HfApi, Volume

config = configparser.ConfigParser()
config.read(os.path.expanduser("~/.cache/huggingface/stored_tokens"))
api = HfApi(token=config["hf_credit"]["hf_token"])
bucket = f"{api.whoami()['name']}/halo-runs"
assert api.bucket_info(bucket).private
prefix = f"runs/livetest-{int(time.time())}/train/checkpoint-50"
write = f"""
set -eu
d=/bucket/{prefix}
mkdir -p $d
head -c 25000000 /dev/urandom > $d/adapter_model.safetensors
head -c 80000000 /dev/urandom > $d/optimizer.pt
sha256sum $d/adapter_model.safetensors
echo '{{"global_step": 50}}' > $d/state.tmp && mv $d/state.tmp $d/trainer_state.json
echo WRITTEN $(date -u +%T)
sleep 600
"""
job = api.run_job(image="python:3.12-slim", command=["bash", "-c", write], flavor="cpu-basic", timeout="14m", attempts=1,
                  volumes=[Volume(type="bucket", source=bucket, mount_path="/bucket")], name="halo-bucket-livetest")
print("SUBMITTED", job.id, flush=True)


def stage():
    return str(api.inspect_job(job_id=job.id).status.stage).split(".")[-1]


def listing():
    return {f.path.rsplit("/", 1)[-1]: f.size for f in api.list_bucket_tree(bucket, prefix=prefix, recursive=True)
            if getattr(f, "size", None) is not None}


def digest_of_download():
    with tempfile.TemporaryDirectory() as tmp:
        target = os.path.join(tmp, "adapter.bin")
        api.download_bucket_files(bucket, files=[(f"{prefix}/adapter_model.safetensors", target)])
        return hashlib.sha256(open(target, "rb").read()).hexdigest(), os.path.getsize(target)


try:
    started, written_at, sha = time.time(), None, None
    while time.time() - started < 600:
        time.sleep(10)
        logs = list(api.fetch_job_logs(job_id=job.id, tail=50))
        if written_at is None and any(line.startswith("WRITTEN") for line in logs):
            written_at = time.time()
            sha = next(line.split()[0] for line in logs if line.endswith("adapter_model.safetensors"))
            print(f"job reports the files written ({written_at - started:.0f} s after submit)", flush=True)
        files = listing()
        if written_at and "trainer_state.json" in files and files.get("adapter_model.safetensors") == 25000000:
            now = stage()
            got, size = digest_of_download()
            print(f"LIVE_FETCH stage={now} visible_after={time.time() - written_at:.0f}s files={files} "
                  f"sha_matches={got == sha} size={size}", flush=True)
            break
        if stage() not in ("RUNNING", "SCHEDULING"):
            print("job ended early:", stage(), logs[-5:])
            break
    else:
        print("LIVE_FETCH_FAILED not visible within 10 minutes; listing:", listing())
finally:
    if stage() in ("RUNNING", "SCHEDULING"):
        api.cancel_job(job_id=job.id)
    for _ in range(30):
        if stage() not in ("RUNNING", "SCHEDULING"):
            break
        time.sleep(5)
    time.sleep(15)
    print("AFTER_CANCEL stage", stage(), "files", listing(), flush=True)
