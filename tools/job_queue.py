"""Run a queue of jobs, at most K at a time; each job gets a free slot number of its dataset.
Jobs file: one job per line: NAME|CITY|COMMAND  (COMMAND may contain {slot}); '#' lines are skipped.
Jobs whose NAME is listed in STATUS as 'done' are skipped (so the queue can be restarted).
Usage: python3 job_queue.py JOBS_FILE STATUS_FILE K
Start it with tools/detach.py so it survives the shell that started it."""
import subprocess
import sys
import time

jobs_file, status_file, K = sys.argv[1], sys.argv[2], int(sys.argv[3])


def done_names():
    try:
        return {l.split('|')[1] for l in open(status_file) if l.startswith('done|')}
    except FileNotFoundError:
        return set()


def log(*a):
    with open(status_file, 'a') as f:
        f.write('|'.join(str(x) for x in a) + '\n')


jobs = []
for line in open(jobs_file):
    line = line.strip()
    if line and not line.startswith('#'):
        name, city, cmd = line.split('|', 2)
        jobs.append((name, city, cmd))
skip = done_names()
queue = [j for j in jobs if j[0] not in skip]
running = {}                                   # name -> (proc, city, slot, start)
while queue or running:
    for name, (p, city, slot, t0) in list(running.items()):
        if p.poll() is not None:
            log('done' if p.returncode == 0 else 'failed', name, city, slot, p.returncode, round(time.time() - t0),
                time.strftime('%F %T'))
            del running[name]
    while queue and len(running) < K:
        name, city, cmd = queue.pop(0)
        used = {s for (_, c, s, _) in running.values() if c == city}
        slot = min(s for s in range(1, K + 2) if s not in used)
        p = subprocess.Popen(cmd.replace('{slot}', str(slot)), shell=True, executable='/bin/zsh')
        running[name] = (p, city, slot, time.time())
        log('start', name, city, slot, time.strftime('%F %T'))
    time.sleep(10)
log('queue finished', time.strftime('%F %T'))
