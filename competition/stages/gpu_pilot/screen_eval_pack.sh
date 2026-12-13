#!/bin/bash
# Bundle for screen_eval_job.sh: our patched Halo (git archive of the work branch), the wzmix7 step-50 adapter, and the test split (test_human).
set -euo pipefail
P=$HOME/Downloads/halo-work/screen_eval_pack; rm -rf $P; mkdir -p $P/halo-src $P/adapter $P/data
git -C $HOME/Downloads/halo-work/halo-private archive work | tar x -C $P/halo-src
git -C $HOME/Downloads/halo-work/halo-private log -1 --format="halo work head %h %s" > $P/halo-src/WORK_HEAD.txt
cp $HOME/Downloads/MARCH-Orz/halo_competition/submission_draft/hf_model/adapter_config.json $HOME/Downloads/MARCH-Orz/halo_competition/submission_draft/hf_model/adapter_model.safetensors $P/adapter/
cp $HOME/Downloads/MARCH-Orz/halo_competition/submission_draft/hf_dataset/screen_steps_v8/test_human.parquet $P/data/test.parquet
tar czf $HOME/Downloads/halo-work/screen_eval_bundle.tgz -C $P halo-src adapter data
ls -la $HOME/Downloads/halo-work/screen_eval_bundle.tgz | awk '{print $5/1e6 " MB"}'; cat $P/halo-src/WORK_HEAD.txt
