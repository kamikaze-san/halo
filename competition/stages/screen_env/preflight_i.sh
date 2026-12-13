#!/bin/zsh
# preflight for export_i; pass another export dir as $1
H=~/Downloads/halo-data; W=$H/whole_scale/whole_task; X=$W/export_x_final
~/Downloads/halo-work/halo/.venv-mac/bin/python $(dirname $0)/preflight_local.py ${1:-$W/export_i} --audit "whole_task=$X/train.parquet:$X/replay_images.tar,$X/test.parquet:$X/replay_images.tar" "graph_molmo2=$H/molmo2_graph/export/train.parquet:$H/molmo2_graph/export/replay_images.tar,$H/molmo2_graph/export_clean/train.parquet:$H/molmo2_graph/export_clean/replay_images.tar" "muse_rec_molmo2=$H/muse_rec/train.parquet:$H/muse_rec/replay_images.tar,$H/muse_rec_rc/train.parquet:$H/muse_rec_rc/replay_images.tar"
