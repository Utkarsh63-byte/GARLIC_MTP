"""Run a command in its own session, so it keeps running if the shell that started it is killed.
Usage: python3 detach.py LOGFILE command [args...]   -> prints the process id."""
import subprocess
import sys

log = open(sys.argv[1], "ab")
p = subprocess.Popen(sys.argv[2:], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True)
print(p.pid)
