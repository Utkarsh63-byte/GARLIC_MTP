#!/bin/zsh
# The three Hangzhou GARLIC runs one after another in one slot (memory), resuming from checkpoints.
cd /Users/utkarshpandey/Desktop/garlic_RL/repro_v2
for s in 0 1 2; do
  OMP_NUM_THREADS=3 tools/garlic_job.sh hangzhou garlic_main_s$s 7 6 "2 4 6" --graph-model GCN --graph_dim 128 --reward-idle-only 1 --reward-alpha 0.67 --views 2,5,10 --seed $s || exit 1
done
