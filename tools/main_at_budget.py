"""Make the multiview GARLIC results comparable with shorter runs: for each Manhattan main run, pick the best
validation epoch among the first E epochs (same rule as garlic_job.sh), score the test part at that epoch if
needed, and write runs/manhattan/garlic_main_<E>ep_s<seed>/ (job.txt + copies of the eval files).
Usage: python main_at_budget.py E     (run from repro_v2, with the garlic environment)"""
import glob
import json
import os
import shutil
import subprocess
import sys

R = "/Users/utkarshpandey/Desktop/garlic_RL/repro_v2"
E = int(sys.argv[1])
for src in sorted(glob.glob(R + "/runs/manhattan/garlic_main_s[0-9]")):
    seed = src[-1]
    vals = {e: json.load(open(src + "/eval_val_epoch%03d.json" % e))["error_code"] for e in range(1, E + 1)
            if os.path.exists(src + "/eval_val_epoch%03d.json" % e)}
    if len(vals) < E:
        print(src, "has only", len(vals), "validation scores; skipped")
        continue
    best = min(vals, key=lambda e: (vals[e], e))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python")
    for e in sorted({best, E}):
        if not os.path.exists(src + "/eval_test_epoch%03d.json" % e):
            subprocess.run([R + "/envs/garlic/bin/python", "evaluate.py", "--run-dir", src, "--epoch", str(e), "--part", "test"],
                           cwd=R + "/work/manhattan/GARLIC", check=True, stdout=subprocess.DEVNULL, env=env)
    dst = R + "/runs/manhattan/garlic_main_%dep_s%s" % (E, seed)
    os.makedirs(dst, exist_ok=True)
    for e in range(1, E + 1):
        shutil.copy(src + "/eval_val_epoch%03d.json" % e, dst)
    for e in sorted({best, E}):
        shutil.copy(src + "/eval_test_epoch%03d.json" % e, dst)
    open(dst + "/job.txt", "w").write("derived from %s: first %d epochs only; best validation epoch %d\n" % (src, E, best))
    print(dst, "best epoch", best)
