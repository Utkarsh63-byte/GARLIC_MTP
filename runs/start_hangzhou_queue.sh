#!/bin/zsh
R=/Users/utkarshpandey/Desktop/garlic_RL/repro_v2
cd $R
until grep -q ALL_DONE runs/hangzhou_pipeline_driver3.log 2>/dev/null; do sleep 60; done
envs/garlic/bin/python tools/write_split.py work/hangzhou/GARLIC 2000 > runs/hangzhou/split.txt
exec python3 tools/job_queue.py runs/jobs_hangzhou.txt runs/status_hangzhou.txt 2
