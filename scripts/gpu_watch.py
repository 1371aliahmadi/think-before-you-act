"""Highest total GPU memory while a command runs: python scripts/gpu_watch.py out.json command ...

Stops the command (and only the processes it started) if the whole GPU goes above 7.3 GB.
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time


def used():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return max(int(x) for x in out.split())


LIMIT_MIB = 7300
peak, stop, start = [used()], threading.Event(), time.time()
job = subprocess.Popen(sys.argv[2:], start_new_session=True)  # own process group


def end(sig, frame):  # somebody stops us: take the job along
    os.killpg(job.pid, signal.SIGTERM)
    sys.exit(143)


for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(sig, end)


def watch():
    while not stop.wait(2):
        peak[0] = max(peak[0], used())
        if peak[0] > LIMIT_MIB:
            print(f"GPU at {peak[0]} MiB, above {LIMIT_MIB}: stopping this job", flush=True)
            os.killpg(job.pid, signal.SIGTERM)
            return


threading.Thread(target=watch, daemon=True).start()
code = job.wait()
stop.set()
json.dump(dict(command=" ".join(sys.argv[2:]), start=time.strftime("%F %H:%M", time.localtime(start)),
               end=time.strftime("%F %H:%M"), minutes=round((time.time() - start) / 60, 1),
               peak_mib=peak[0], exit_code=code), open(sys.argv[1], "w"), indent=1)
sys.exit(code)
