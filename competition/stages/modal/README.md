# modal_run: the HF Jobs -> Modal port of the replay GRPO pilot

Five stages, each run from the Mac with the modal venv. Every paid stage defaults to a dry-run and
needs `--go`. All preflights of `gpu_pilot/launch_pilot_replay.py` are imported, not copied.
REVIEW4's blockers and money findings are fixed; the list at the bottom says what only a real run
can settle.

## Set up once

```bash
# modal 1.7.0 is installed and `modal setup` was run (profile kamikaze-san). Add huggingface_hub:
~/Downloads/MARCH-Orz/.venv-modal/bin/pip install -U "huggingface_hub>=1.8.0"
# grpo_modal.py imports gpu_pilot/launch_pilot_replay.py (which imports huggingface_hub), and
# seed_volume.py needs HfApi. HF token stays in ~/.cache/huggingface/stored_tokens (hf_credit),
# read in-process, never printed, never sent to Modal (containers run with no secrets).

# Halo's Modal doc requires Image Builder 2025.06+; prefix every command in this README with:
export MODAL_IMAGE_BUILDER_VERSION=2025.06
```

Even a dry run authenticates to Modal and deploys the app skeleton (that is how `modal run`
works); it starts no containers and bills nothing. A dry run does NOT create the Volume
(`create_if_missing=False` in grpo_modal.py) - stage 2 creates it.

## Price table (one table, sources named)

| Rate | Value | Source |
| --- | --- | --- |
| RTX PRO 6000 | $3.39/h | Modal pricing page, as quoted in the project brief |
| L4 | $0.74/h | Modal pricing page, as quoted in the project brief |
| Region multiplier | 1.75x default | worst of Modal's documented 1.15x/1.75x region multipliers |
| Volume storage | cents/GB-month | Modal pricing page |

`--price-per-h` / `--region-mult` override both; the tool prints which numbers it used. The
$2.75/h in `launch_pilot_replay.py` is HF Jobs' own flavor price and is never used here.
Worst case = (trainer + server minutes) / 60 x price x multiplier, billed per second, counted from
container request (image pulls included), and the per-call function timeouts equal exactly those
minutes - so even a dead Mac cannot bill past the printed worst case. Verify the two rates on
modal.com/pricing before the first `--go` (hand-check list below).

## Stage 0 - net_test.py (cost: cents, hard timeout 10 min)

```bash
~/Downloads/MARCH-Orz/.venv-modal/bin/modal run modal_run/net_test.py --region us-east
```

Two CPU containers with `i6pn=True` exchange their i6pn IPv6 addresses via a `modal.Dict`, then
test: TCP on a fixed port both directions; TCP on 3 random ephemeral ports per side opened only
after the fixed connect (NCCL's bootstrap pattern); UDP echo both ways; round-trip latency. Each
check prints PASS or FAIL; both containers also print hostname (co-placement), i6pn address and
the network interface that carries it (the value later used for `NCCL_SOCKET_IFNAME`).

Failure means: the whole Modal plan is built on i6pn. Fixed-port connect failing -> i6pn not
working between the two functions (same region? same workspace?). Only the ephemeral ports
failing -> NCCL could form no group and there is no workaround on Modal; the port to Modal fails
here. UDP-only failure is non-fatal for Halo (its sync is TCP) but report it. A rejected region
string: Modal's error lists the valid names; pass `--region`.

## Stage 1 - nccl_test.py (worst ~$0.49 compute: 2x L4 x $0.74/h x 20 min hard timeout, plus first-run image pulls of two ~45 GB images)

```bash
~/Downloads/MARCH-Orz/.venv-modal/bin/modal run modal_run/nccl_test.py --region us-east
```

One L4 container from the Halo trainer image (rank 0, rendezvous host) and one from the Halo vLLM
image (rank 1), both `i6pn=True`, same region. They form a `torch.distributed` NCCL group over
IPv6 (`MASTER_ADDR` = trainer's i6pn address), broadcast a 256 MiB tensor trainer -> server,
verify it bit-for-bit, and print bandwidth.

Verified: NCCL group formation and a weight-sync-sized broadcast over i6pn between exactly the
two images the real run uses. NOT verified: the RTX PRO 6000 (the L4 is sm_89; a FAIL with a CUDA
kernel error here can be an image-GPU mismatch, not a network problem), Halo's own weight-sync
code (the --smoke run proves that), cross-node placement (the script warns if both containers
land on one host), image pull time (if the 20-minute timeout hits during the first pull, run it
again; images are cached), 24-hour stability.

PASS: continue. PASS_SLOW (< 250 MiB/s): a ~52 GB bf16 push per step would exceed the 600 s push
limit - report before spending on stage 3 (options: `--push-changed-only`, pruned model, other
region/GPU). FAIL in `init_process_group`: torch's TCPStore may reject an IPv6-literal
`MASTER_ADDR` - a real finding; report the traceback. FAIL in the broadcast: probably
`NCCL_SOCKET_IFNAME`/`NCCL_SOCKET_FAMILY`; stage 0 printed the interface - report what
NCCL_DEBUG=INFO said.

## Stage 2 - seed_volume.py (no Modal compute; Volume storage cents/GB-month; resumable)

```bash
~/Downloads/MARCH-Orz/.venv-modal/bin/modal run modal_run/seed_volume.py            # dry-run: list + sizes
~/Downloads/MARCH-Orz/.venv-modal/bin/modal run modal_run/seed_volume.py --go       # download to a Mac temp dir, batch-upload, explicit commit
```

Copies from the HF bucket `kamikaze-san/halo-runs` into the Modal Volume `halo-runs-modal` (v2,
created here): `data/<data-name>/{train.parquet,test.parquet,replay_images.tar}`,
`data/screen_steps_v9/dev.parquet`, and the whole `runs/<src-run>/train/checkpoint-<src-step>/`
directory (defaults `whole2:685`; `--src-run ''` skips the checkpoint). The checkpoint's file
list is printed in full - eyeball `trainer_state.json`/optimizer files before `--go`. A
checkpoint file with no size in the bucket listing is refused. Files already on the Volume (or in
`--tmp-dir`) with the same size are skipped, so a killed run resumes. `preflight_bucket()`'s
"runs/<run-name> must not exist yet" check happens at launch time in stage 3.

Failure means: a missing bucket file (repack data or fix `--data-name`/`--src-run/--src-step`).
If the download method fails, the script prints the exact `hf buckets download --help` output -
report it, or download into `--tmp-dir` yourself and re-run with `--skip-download`.

## Stage 3 - grpo_modal.py (the real port)

```bash
# smoke: steps = start+2, save_steps=1 (a checkpoint is really written and committed), long evals
# off, SCORE_RESERVE_S=60, trainer timeout 45 min. Worst case (60m server + 45m trainer):
# 105 min x $3.39/h x 1.75 = $10.4.
~/Downloads/MARCH-Orz/.venv-modal/bin/modal run modal_run/grpo_modal.py --smoke --config <yaml> --max-usd 12
# ... read the printed plan (it prints the exact worst case), then:
~/Downloads/MARCH-Orz/.venv-modal/bin/modal run modal_run/grpo_modal.py --smoke --go --config <yaml> --max-usd 12

# real run. Defaults: steps 700 from whole2:685, timeout-min 130, max-usd 27 -> effective trainer
# 129 min + server 144 min => worst case 273 min x $5.93/h = $27.0. Pass --config so the container
# trains with exactly the validated file (CONFIG_B64) rather than the in-repo yaml.
~/Downloads/MARCH-Orz/.venv-modal/bin/modal run modal_run/grpo_modal.py --go \
  --run-name modal1 --steps 700 --start-from whole2:685 --config <yaml> \
  [--speed] [--dither] [--push-changed-only] --timeout-min 130 --max-usd 27
```

Starts the vLLM server function and the trainer function together (one RTX PRO 6000 each, same
region, `i6pn=True`, ~150 GiB ephemeral disk each for the model + replay images), Volume mounted
at `/bucket` in both, addresses swapped via a run-namespaced `modal.Dict` (cleared at the end).
`server_job.sh` runs with `VLLM_HOST="::"` (vLLM listens on IPv6 - without it the trainer's
`http://[i6pn]:8000` is refused) and `trainer_job_replay.sh` with `OWN_IP_OVERRIDE` (NCCL group
host), `HB_BIND="::"` (heartbeat) and, when `--config` is given, `CONFIG_B64`/`CONFIG_SHA256`
(the validated config travels with the job). The watcher: prints estimated spend from container
request; cancels both functions at `--max-usd` or the wall cap; ported the HF launcher's
stall (`--stall-min`), crash-marker and never-started (`--schedule-min`) detection; cancels the
server when the trainer ends and the trainer when the server dies first; refuses to submit unless
the per-call function timeouts (equal to the capped wall time) could be set.

Monitor while it runs (second terminal): `modal app logs halo-grpo-modal --follow`.
Logs are streamed line-by-line to `/runs/<run-name>/logs/<role>.log` on the Volume as they arrive
(committed every 5 min), so even a cancelled run leaves a usable log. After it ends the tool
prints the `modal volume get halo-runs-modal /runs/<run-name> <dir>` command.

Smoke PASS means: the chain works end to end on Modal - server up on IPv6, trainer clone + patch,
tokenless model download, transport check + per-step NCCL weight sync (look for `TRANSPORT_OK`
and `weight sync: sent ...`), 2 training steps, one checkpoint written and committed,
`PILOT_DONE`/`SMOKE_DONE`. It does NOT prove: the final push and parity probe (both scorings are
off in smoke), the long evals, or stability beyond 45 minutes.

## Three things to verify by hand before the first paid stage

1. The model downloads without a token (containers get no secrets; the old HF jobs may have had
   the submitting token injected implicitly):
   ```bash
   curl -s -o /dev/null -w '%{http_code}\n' https://huggingface.co/google/gemma-4-26B-A4B-it/resolve/main/config.json
   ```
   must print `200`. `401/403` -> stop: both containers would download nothing and the trainer
   dies after the pull.
2. The config that actually runs. With `--config` the container trains with exactly that file
   (C1 fix). Without it, the in-repo yaml runs - before paying, check what the job would use,
   with `<BASE>` the `base` hash the dry run prints:
   ```bash
   git -C ~/Downloads/halo-work/halo-private show <BASE>:competition/configs/gemma4-26b-a4b-screen-replay-lora-ep1.yaml \
     | grep -nE 'max_turns|max_steps|image_max_soft_tokens|rollout_max_episode_tokens|max_train_row_tokens'
   grep -n "max_turns\|image_max_soft_tokens\|max_steps" gemini/scratch/make_replay_patch.py
   ```
   `max_turns` must be >= 10 (whole-task episodes run up to 10 turns) and `image_max_soft_tokens`
   must be 1120 (= `IMAGE_TOKENS` in server_job.sh).
3. vLLM's listen address, in the smoke's first minutes, second terminal:
   ```bash
   modal app logs halo-grpo-modal --follow
   ```
   the server log must NOT show `Uvicorn running on http://0.0.0.0:8000`; on i6pn it must be
   `http://[::]:8000` (or the i6pn address). While there: the trainer log should show
   `SERVER_HEALTHY`, and the watcher must print one `[ N.N min] statuses=...` line about every
   15 s (if it cancels within the first minute, report the printed get_result exception class).

## What changed outside modal_run/

- `gpu_pilot/server_job.sh`: one default-off switch, marked `[modal]`: `VLLM_HOST` (vLLM listen
  address; default `0.0.0.0` = vLLM's own default, HF unchanged).
- `gpu_pilot/trainer_job_replay.sh`: three default-off `[modal]` switches (`OWN_IP_OVERRIDE`,
  `HB_BIND`, `CONFIG_B64`/`CONFIG_SHA256`) plus one conditional: the `SCORE_RESERVE_S` raise now
  only applies when a scoring is on (`SCORE_REPLAY + SCORE_SCREEN_STEP > 0`; the HF launcher
  always runs with both on, so HF behaviour is identical).
- `gpu_pilot/launch_pilot_replay.py`: `validate_server_script` additionally demands the
  `--host "${VLLM_HOST:-0.0.0.0}"` switch (the edited server_job.sh satisfies it); the config
  check lives in `validate_trainer_config()` and the overlay stack check in
  `verify_overlay_stack()` (shared imports; no HF behaviour change).

## Remaining assumptions only a real run can settle

1. Region string `us-east` and the 1.15x/1.75x region multipliers; the exact RTX PRO 6000 and L4
   per-second rates and Volume storage rate on modal.com/pricing.
2. Modal client 1.7.0 API surface: `Volume.iterdir`, `Volume.batch_upload` (its exit-commit is
   now backed by an explicit `vol.commit()` with a CLI fallback), `Volume.commit()` from a local
   entrypoint, `FunctionCall.get_result(timeout=)`'s exception type (mitigated: any class with
   "timeout" in its name, or any exception that takes the full poll window, counts as
   still-running), `FunctionCall.cancel()`, `Function.options(gpu=, timeout=, ephemeral_disk=)`.
   `_spawn` refuses to submit when the per-call timeout cannot be set, so no uncapped fallback
   exists.
3. `ephemeral_disk=` (~150 GiB) as a function kwarg; a wrong guess fails at deploy time, before
   any spend.
4. Two containers committing the same Volume concurrently (trainer every 5 min, server too, for
   streamed logs) - assumed safe because v2 commits are per-container transactions, but if
   commits ever revert each other, drop the server's committer and keep its log in
   `modal app logs` only.
5. torch's TCPStore accepting an IPv6-literal `MASTER_ADDR` (stage 1) and Halo's weight-sync
   group binding an IPv6 group host via `OWN_IP_OVERRIDE`; `--bind-all` sets the documented
   `HALO_WEIGHT_SYNC_BIND_ALL=1` as the retry.
6. `google/gemma-4-26B-A4B-it` downloads without a token (hand-check 1).
7. The ~50 GB model is re-downloaded per run (HF-parity); if that dominates the smoke cost, point
   `HF_HOME` at the Volume in a later change.
8. The two functions wait up to 15 min for each other's address (container-start skew is
   normally seconds; stage 1 already caches both images). The wait counts against the trainer's
   per-call timeout.
9. `modal run` stops the app when the client disappears [unverified] - now irrelevant for
   billing: the per-call function timeouts equal the capped wall time, so a dead Mac cannot
   bill past the printed worst case.
10. Co-placement of the two functions is unknown (stages 0-1 print both hostnames); same-host
    placement flatters stage-1 bandwidth but changes nothing for correctness.

## What to run to check this turn

```bash
python requests/check_syntax.py   # compiles modal_run/* + launch_pilot_replay.py, bash -n the job
                                  # scripts, and text-checks every REVIEW4 fix (see its docstring
                                  # for what it cannot test - e.g. no dry-run against a fake Modal
                                  # client was possible here)
~/Downloads/MARCH-Orz/.venv-modal/bin/modal run modal_run/net_test.py   # stage 0 (cents)
```
