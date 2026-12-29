#!/bin/zsh
while kill -0 31065 2>/dev/null || kill -0 31066 2>/dev/null || kill -0 31067 2>/dev/null; do sleep 30; done
exec python3 /Users/utkarshpandey/Desktop/garlic_RL/repro_v2/tools/job_queue.py runs/jobs_manhattan2.txt runs/status_manhattan2.txt 3
