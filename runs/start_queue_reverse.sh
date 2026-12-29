#!/bin/zsh
cd /Users/utkarshpandey/Desktop/garlic_RL/repro_v2
until grep -q "^done|hz_garlic_chain" runs/status_all.txt; do sleep 60; done
exec python3 tools/job_queue.py runs/jobs_alpha_reverse.txt runs/status_alpha_reverse.txt 1
