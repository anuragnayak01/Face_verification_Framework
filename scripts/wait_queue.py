#!/usr/bin/env python
"""Block until every chunk of a queue is done (exit 0) or only poisoned chunks remain (exit 1).
usage: wait_queue.py --jobs jobs_embed_orig_buffalo_l.parquet --queue queue_embed_orig_buffalo_l [--poll 30]"""
import os
import sys
import time
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401
from common import queue as q  # noqa: E402
from common.tableio import read_table  # noqa: E402
from common.worker import chunk_ranges  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", required=True)
ap.add_argument("--queue", required=True)
ap.add_argument("--poll", type=int, default=30)
ap.add_argument("--config", default=None)
ap.add_argument("--alive-pattern", default=None)
a = ap.parse_args()
cfg = env.load_config(a.config)
wd = cfg["paths"]["work_dir"]
n = len(read_table(os.path.join(wd, a.jobs)))
n_chunks, _ = chunk_ranges(n, cfg["queue"]["chunk_size"])
qd = os.path.join(wd, a.queue)

def workers_alive():
    if not a.alive_pattern:
        return True
    r = subprocess.run(["pgrep", "-f", a.alive_pattern], capture_output=True, text=True)
    pids = {int(x) for x in r.stdout.split() if x.isdigit()} - {os.getpid()}
    return bool(pids)


dead_polls = 0
time.sleep(min(a.poll, 20))
while True:
    done, bad = q.n_done(qd, n_chunks), q.poisoned_chunks(qd, n_chunks)
    print(f"{time.strftime('%H:%M:%S')} {a.queue}: {done}/{n_chunks} done, poisoned={bad}", flush=True)
    if done == n_chunks:
        sys.exit(0)
    if done + len(bad) == n_chunks:
        print("only poisoned chunks remain", flush=True)
        sys.exit(1)
    dead_polls = 0 if workers_alive() else dead_polls + 1
    if dead_polls >= 3:
        print(f"NO WORKERS ALIVE (pattern {a.alive_pattern!r}) but {n_chunks - done} chunks are unfinished. They crashed: read "
              f"logs/stdout_<task>_w*.txt for the traceback, fix, then re-run the pipeline (it resumes).", flush=True)
        sys.exit(2)
    time.sleep(a.poll)
