"""Stage 2 (no Modal compute: downloads run on the Mac, uploads are client-side; Volume storage costs cents/GB-month):
seed the Modal Volume `halo-runs-modal` (v2) from the HF bucket `kamikaze-san/halo-runs` with exactly
what gpu_pilot/trainer_job_replay.sh needs for one run:
  - data/<data-name>/{train.parquet, test.parquet, replay_images.tar}
  - data/screen_steps_v9/dev.parquet (for the 482-screen screen_step scoring at the end)
  - runs/<src-run>/train/checkpoint-<src-step>/* (the START_FROM checkpoint, whole directory)
  - anything preflight_bucket() in gpu_pilot/launch_pilot_replay.py checks on the volume:
    runs/<run-name> must NOT exist yet for a fresh run (grpo_modal.py checks that at launch time)
    and the START_FROM checkpoint must exist (this script copies it).
Pass --src-run '' to skip the checkpoint (training from the base model).

The HF token is read exactly like gpu_pilot/launch_pilot_replay.py does (configparser on
~/.cache/huggingface/stored_tokens, section hf_credit); it is never printed and never uploaded.
Default is a dry-run: it lists what it would copy (path, size, count), and --go copies.
Resume-safe: files already on the Volume (or already in --tmp-dir) with the same size are skipped.

Run:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/Downloads/MARCH-Orz/.venv-modal/bin/modal run modal_run/seed_volume.py --go

Assumption we cannot test here: the huggingface_hub API for downloading a single bucket file
(`HfApi.download_bucket_file`) and Modal's `Volume.batch_upload()` / `Volume.iterdir()` in client
1.7.0. The script tries each with fallbacks (documented in README.md) and prints exactly what it
used; if a fallback is missing too it exits with the relevant --help text instead of guessing.
"""

from __future__ import annotations

import configparser
import os
import subprocess
import sys
import tempfile

import modal

app = modal.App("halo-seed-volume")

DEFAULT_BUCKET = "kamikaze-san/halo-runs"
DEFAULT_VOLUME = "halo-runs-modal"
DEFAULT_DATA_NAME = "screen_replay_v2"
DEFAULT_SRC_RUN, DEFAULT_SRC_STEP = "whole2", 685
DATA_FILES = ("train.parquet", "test.parquet", "replay_images.tar")
V9_DEV = "data/screen_steps_v9/dev.parquet"


def _hf_api():
    from huggingface_hub import HfApi

    config = configparser.ConfigParser()
    config.read(os.path.expanduser("~/.cache/huggingface/stored_tokens"))
    token = config["hf_credit"]["hf_token"]  # same pattern as launch_pilot_replay.py; never printed
    return HfApi(token=token)


def _bucket_files(api, bucket: str, prefix: str) -> dict[str, int | None]:
    """Files under a bucket prefix as {path: size}; entries with size None are KEPT (they are
    suspicious and the caller decides - dropping them hid partial listings, C5)."""
    return {
        e.path: getattr(e, "size", None)
        for e in api.list_bucket_tree(bucket, prefix=prefix, recursive=True)
        if getattr(e, "size", None) is not None or e.path != prefix
    }


def _list_volume(vol) -> tuple[dict[str, int | None], str]:
    """All files on the Volume as {path: size}; raises RuntimeError if this client cannot list."""
    attempts = (
        ("iterdir('/', recursive=True)", lambda: vol.iterdir("/", recursive=True)),
        ("iterdir('/')", lambda: vol.iterdir("/")),
    )
    last_err = None
    for label, call in attempts:
        try:
            iterator = call()
        except (TypeError, AttributeError) as err:
            last_err = f"{label}: {type(err).__name__}: {err}"
            continue
        try:
            entries: dict[str, int | None] = {}
            for e in iterator:
                path = str(getattr(e, "path", e)).lstrip("/")
                is_dir = bool(getattr(e, "is_dir", lambda: False)())
                if is_dir or not path:
                    continue
                entries[path] = getattr(e, "size", None)
            return entries, label
        except Exception as err:  # noqa: BLE001
            last_err = f"{label}: {type(err).__name__}: {err}"
    raise RuntimeError(f"cannot list the Volume ({last_err}); check `modal volume ls {DEFAULT_VOLUME} /` by hand")


def _hf_bin() -> str:
    return os.path.join(os.path.dirname(sys.executable), "hf")


def _download_one(api, bucket: str, remote: str, local: str) -> str:
    """Download one bucket file to local; returns a description of the method used."""
    # The call that the proven HF scripts use (verified: gpu_pilot/gate.py, 9 Dec): a list of (remote, local) pairs.
    many = getattr(api, "download_bucket_files", None)
    if many is not None:
        os.makedirs(os.path.dirname(local), exist_ok=True)
        many(bucket, files=[(remote, local)])
        if os.path.isfile(local) and os.path.getsize(local) > 0:
            return "api.download_bucket_files"
        raise RuntimeError(f"download_bucket_files returned but {local} is missing or empty")
    fn = getattr(api, "download_bucket_file", None)
    if fn is not None:
        tried = []
        for kw in ({"local_path": local}, {"local_dir": os.path.dirname(local)}):
            try:
                fn(bucket, remote, **kw)
            except TypeError as err:
                tried.append(f"download_bucket_file(**{kw}) -> {err}")
                continue
            if os.path.isfile(local) and os.path.getsize(local) > 0:
                return f"api.download_bucket_file(**{kw})"
            tried.append(f"download_bucket_file(**{kw}) returned but {local} is missing")
        raise RuntimeError("HfApi.download_bucket_file exists but no calling convention worked:\n  " + "\n  ".join(tried))
    # CLI fallback: try the simplest form, then show the real help text so this can be fixed in one place
    try:
        proc = subprocess.run([_hf_bin(), "buckets", "download", bucket, remote],
                              cwd=os.path.dirname(local), capture_output=True, text=True, timeout=3600)
    except FileNotFoundError:
        proc = None
    if proc is not None and proc.returncode == 0 and os.path.isfile(local) and os.path.getsize(local) > 0:
        return "hf buckets download (cwd form)"
    help_proc = subprocess.run([_hf_bin(), "buckets", "download", "--help"], capture_output=True, text=True)
    raise RuntimeError(
        "no HfApi.download_bucket_file and `hf buckets download <bucket> <remote>` did not produce the file "
        f"(rc={proc.returncode if proc else 'no hf binary'}, stderr={proc.stderr[:300] if proc else ''}).\n"
        f"`hf buckets download --help` says:\n{help_proc.stdout or help_proc.stderr}\n"
        "Report this back, or download the files into --tmp-dir yourself and re-run with --skip-download."
    )


def _upload_all(volume_name: str, vol, items: list[tuple[str, str]]) -> None:
    """items: [(local, remote)] -> batch_upload, with a per-file `modal volume put` fallback."""
    try:
        with vol.batch_upload() as batch:
            for local, remote in items:
                batch.put_file(local, "/" + remote)
        print(f"uploaded {len(items)} file(s) via Volume.batch_upload()")
        return
    except Exception as err:  # noqa: BLE001
        print(f"batch_upload failed ({type(err).__name__}: {err}); falling back to `modal volume put` per file", flush=True)
    modal_bin = os.path.join(os.path.dirname(sys.executable), "modal")
    for local, remote in items:
        subprocess.run([modal_bin, "volume", "put", volume_name, local, "/" + remote], check=True)


def _commit_volume(volume_name: str, vol) -> None:
    """C4: make the uploaded files durable/visible; batch_upload is assumed to commit on exit,
    but that is [unverified], so commit explicitly and fall back to the CLI if the proxy refuses."""
    try:
        vol.commit()
        print("volume committed (vol.commit())")
    except Exception as err:  # noqa: BLE001
        print(f"vol.commit() from the local entrypoint failed ({type(err).__name__}: {err}); "
              "trying `modal volume commit`", flush=True)
        modal_bin = os.path.join(os.path.dirname(sys.executable), "modal")
        proc = subprocess.run([modal_bin, "volume", "commit", volume_name], capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"WARN: could not commit explicitly ({proc.stderr.strip()[:300]}); if the verification "
                  "below reports the files missing, the batch_upload exit-commit assumption is wrong")


def _human(size) -> str:
    if size is None:
        return "?"
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
        size /= 1024
    return f"{size:.1f} GiB"


@app.local_entrypoint()
def main(
    go: bool = False,
    src_run: str = DEFAULT_SRC_RUN,
    src_step: int = DEFAULT_SRC_STEP,
    data_name: str = DEFAULT_DATA_NAME,
    bucket: str = DEFAULT_BUCKET,
    volume: str = DEFAULT_VOLUME,
    tmp_dir: str = "",
    skip_download: bool = False,
) -> None:
    api = _hf_api()
    vol = modal.Volume.from_name(volume, create_if_missing=True, version=2)

    print(f"stage 2: seed Modal Volume '{volume}' from HF bucket '{bucket}'")
    plan: dict[str, dict[str, int | None]] = {}

    data_prefix = f"data/{data_name}"
    listing = _bucket_files(api, bucket, data_prefix)
    group = {}
    for name in DATA_FILES:
        remote = f"{data_prefix}/{name}"
        size = listing.get(remote)
        if size is None:
            sys.exit(f"missing in bucket: {bucket}/{remote} (run pack_replay_train.py and upload, or fix --data-name)")
        if size == 0:
            sys.exit(f"empty file in bucket: {bucket}/{remote}")
        group[remote] = size
    plan[f"data/{data_name}"] = group

    v9_listing = _bucket_files(api, bucket, "data/screen_steps_v9")
    if V9_DEV in v9_listing and v9_listing[V9_DEV]:
        plan["v9 dev"] = {V9_DEV: v9_listing[V9_DEV]}
    else:
        print(f"WARN: {bucket}/{V9_DEV} not found; the trainer skips the 482-screen scoring when it is absent")

    if src_run:
        ckpt_prefix = f"runs/{src_run}/train/checkpoint-{src_step}"
        ckpt = _bucket_files(api, bucket, ckpt_prefix)
        if not ckpt:
            sys.exit(f"missing in bucket: {bucket}/{ckpt_prefix} (pre-flight would refuse; check --src-run/--src-step)")
        # C5: a partial checkpoint listing must refuse, not copy quietly - the trainer would die at
        # resume_from_checkpoint after the ~52 GB model download
        bad_ckpt = [(r, s) for r, s in ckpt.items() if not s]
        if bad_ckpt:
            for r, s in bad_ckpt:
                print(f"  suspicious: {bucket}/{r}: size={s!r}")
            sys.exit(f"refusing: {len(bad_ckpt)} of {len(ckpt)} checkpoint file(s) have no size in the bucket "
                     "listing (a directory entry in the listing would also land here; report if this "
                     "fires on a checkpoint you know is complete)")
        plan[f"checkpoint {src_run}:{src_step}"] = ckpt
    else:
        print("no --src-run given: no checkpoint copied (training will start from the base model)")

    all_files: list[tuple[str, int | None]] = [(r, s) for g in plan.values() for r, s in g.items()]
    total = sum(s or 0 for _, s in all_files)
    print(f"\nplan: {len(all_files)} files, {_human(total)} total")
    for label, g in plan.items():
        subtotal = sum(s or 0 for s in g.values())
        print(f"  {label}: {len(g)} files, {_human(subtotal)}")
        shown = list(g.items())[:30]  # checkpoint file names are printed so a missing trainer_state.json is visible
        for r, s in shown:
            print(f"    {r}  {_human(s)}")
        if len(g) > 30:
            print(f"    ... and {len(g) - 30} more")

    try:
        existing, method = _list_volume(vol)
        print(f"\nvolume currently holds {len(existing)} files (listed via {method})")
    except RuntimeError as err:
        existing = {}
        print(f"\nWARN: {err}")
        if go:
            sys.exit("refusing --go without volume listing: the resume-skip and verification would be blind; "
                     f"check `modal volume ls {volume} /` by hand and retry")
    skip = [(r, s) for r, s in all_files if existing.get(r) == s]
    todo = [(r, s) for r, s in all_files if existing.get(r) != s]
    print(f"already on the volume with the same size: {len(skip)} files, {_human(sum(s or 0 for _, s in skip))}")
    print(f"to copy: {len(todo)} files, {_human(sum(s or 0 for _, s in todo))}")

    if not go:
        print("\nDRY RUN: nothing downloaded or uploaded. Add --go to copy.")
        return
    if not todo:
        print("nothing to do.")
        return

    tmp = tmp_dir or tempfile.mkdtemp(prefix="halo-modal-seed-")
    os.makedirs(tmp, exist_ok=True)
    print(f"\ndownloading to {tmp}")
    downloaded = 0
    for remote, size in todo:
        local = os.path.join(tmp, remote)
        os.makedirs(os.path.dirname(local), exist_ok=True)
        if os.path.isfile(local) and (size is None or os.path.getsize(local) == size):
            print(f"  keep local  {remote} ({_human(size)})")
            continue
        if skip_download:
            print(f"  MISSING with --skip-download: {local}")
            sys.exit(1)
        method = _download_one(api, bucket, remote, local)
        downloaded += 1
        if downloaded == 1:
            print(f"  (download method: {method})")
        got = os.path.getsize(local)
        print(f"  downloaded  {remote} -> {_human(got)}")
        if size is not None and got != size:  # C5: the local copy must match the remote listing
            sys.exit(f"size mismatch after download: {remote}: bucket {size} vs local {got}")

    _upload_all(volume, vol, [(os.path.join(tmp, r), r) for r, _ in todo])
    _commit_volume(volume, vol)  # C4: batch_upload's exit commit is assumed, not guaranteed; make it explicit

    try:
        after, after_method = _list_volume(vol)
    except RuntimeError as err:
        after, after_method = None, str(err)
    if after is None:
        print(f"WARN: could not re-list the volume afterwards ({after_method}); "
              f"verify with `modal volume ls {volume} /` by hand")
    elif after_method != "iterdir('/', recursive=True)":
        print(f"WARN: volume listing via {after_method} may be non-recursive; skipping strict verification")
    else:
        bad = [(r, s) for r, s in todo if after.get(r) != s]
        if bad:
            print(f"WARN: {len(bad)} file(s) still missing or wrong size on the volume:")
            for r, s in bad[:10]:
                print(f"  {r}: expected {_human(s)}, volume has {_human(after.get(r))}")
            sys.exit(1)
        print(f"verified: all {len(todo)} new file(s) present on the volume with the expected sizes")
        print(f"volume storage now roughly {_human(sum(s or 0 for s in after.values()))} "
              "(Modal bills Volume storage per GB-month, cents at this scale)")
