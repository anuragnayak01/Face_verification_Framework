"""Shared worker loop + job building for the sharded GPU scripts (direct / SAM / FADING / ...).

Every worker is an independent process pinned to one device slot by CUDA_VISIBLE_DEVICES (set by
scripts/launch_workers.sh). Workers claim chunks from a file queue, so load is balanced, a crash loses
at most one chunk, and re-running the same command resumes.
"""
import os
from common.tableio import read_table
import time
import json
import threading

import numpy as np
import pandas as pd

from common import queue as q
from common.ages import sam_n_steps
from common.log import Progress, log_gpu


def build_edit_jobs(work_dir, images_parquet, pair_csvs, ages_cfg, log, skip_unknown_age=True):
    """Unique (image, target_age) jobs: forward img1->age2 and backward img2->age1 for every pair.
    Pairs with unknown ages (AgeDB without true ages) are SKIPPED, never given placeholder ages."""
    imgs = read_table(images_parquet).drop_duplicates(["dataset", "image_id"]).set_index("image_id")
    jobs = {}
    skipped = 0
    for csv in pair_csvs:
        if not os.path.exists(csv):
            log.warning(f"missing pairs file {csv}")
            continue
        p = pd.read_csv(csv)
        for r in p.itertuples():
            if not (np.isfinite(r.age1) and np.isfinite(r.age2)):
                skipped += 1
                continue
            for src, srcage, tgt in ((r.img1, r.age1, r.age2), (r.img2, r.age2, r.age1)):
                key = (src, int(round(tgt)))
                if key not in jobs:
                    row = imgs.loc[src] if src in imgs.index else None
                    jobs[key] = dict(image_id=src, path=None if row is None else row["path"],
                                     source_age=float(srcage), target_age=int(round(tgt)),
                                     gender=None if row is None else row["gender"],
                                     steps=sam_n_steps(abs(tgt - srcage), ages_cfg["sam_multistep_over"], ages_cfg["sam_step"]))
    df = pd.DataFrame(list(jobs.values())).sort_values(["image_id", "target_age"]).reset_index(drop=True)
    log.info(f"edit jobs: {len(df)} unique (image,target_age); skipped pairs with unknown ages: {skipped}")
    if len(df):
        log.info(f"estimated SAM passes: {int(df['steps'].sum())}  (mean {df['steps'].mean():.2f} per job)")
    return df


def chunk_ranges(n_items, chunk_size):
    n_chunks = (n_items + chunk_size - 1) // chunk_size
    return n_chunks, [(c * chunk_size, min((c + 1) * chunk_size, n_items)) for c in range(n_chunks)]


class Heartbeat(threading.Thread):
    """Touches the claim dir so other workers know this chunk is alive."""

    def __init__(self, qdir, cid, every_s):
        super().__init__(daemon=True)
        self.qdir, self.cid, self.every_s, self._halt = qdir, cid, every_s, threading.Event()

    def run(self):
        while not self._halt.wait(self.every_s):
            q.heartbeat(self.qdir, self.cid)

    def stop(self):
        self._halt.set()


def _check_fingerprint(items, qdir, chunk_size, log):
    """Chunk ids are positions in the job list: if the list changed (new pairs, other config) while old .done
    markers exist, chunks would silently map to different items. Refuse instead."""
    import hashlib
    os.makedirs(qdir, exist_ok=True)
    h = hashlib.sha1(("|".join(map(str, items.iloc[:, 0].tolist())) + f"#{len(items)}#{chunk_size}").encode()).hexdigest()[:16]
    fp = os.path.join(qdir, "JOBLIST.sha1")
    if os.path.exists(fp):
        old = open(fp).read().strip()
        if old != h:
            raise RuntimeError(f"job list changed since this queue was created ({old} -> {h}). Delete {qdir} to restart "
                               f"(finished outputs are cached per item and will be reused).")
    else:
        try:
            with open(fp, "x") as f:
                f.write(h)
        except FileExistsError:
            pass


def run_worker(items: pd.DataFrame, qdir: str, worker: int, process_chunk, cfg, log, label: str):
    """process_chunk(df_chunk, chunk_id) -> dict of stats. Called only for chunks this worker claims."""
    n_chunks, ranges = chunk_ranges(len(items), cfg["queue"]["chunk_size"])
    _check_fingerprint(items, qdir, cfg["queue"]["chunk_size"], log)
    log.info(f"[{label}] worker {worker}: {len(items)} items in {n_chunks} chunks; "
             f"already done: {q.n_done(qdir, n_chunks)}")
    t0 = time.time()
    prog = Progress(log, n_chunks, f"{label} chunks (this worker sees global done count)", every_s=60)
    mine = 0
    for cid in q.iter_claims(qdir, n_chunks, worker, cfg["queue"]["stale_claim_seconds"]):
        a, b = ranges[cid]
        hb = Heartbeat(qdir, cid, cfg["queue"]["heartbeat_seconds"])
        hb.start()
        tc = time.time()
        try:
            stats = process_chunk(items.iloc[a:b], cid)
            q.mark_done(qdir, cid)
            mine += 1
            log.info(f"[{label}] chunk {cid}/{n_chunks} done in {time.time() - tc:.1f}s "
                     f"({b - a} items) stats={json.dumps(stats, default=str)}")
        except Exception:
            log.exception(f"[{label}] chunk {cid} FAILED; releasing claim so another worker can retry")
            try:
                os.rename(os.path.join(qdir, f"{cid}.claim"), os.path.join(qdir, f"{cid}.failed.{worker}.{int(time.time())}"))
            except OSError:
                pass
        finally:
            hb.stop()
        prog.n = q.n_done(qdir, n_chunks)
        prog.update(0)
        log_gpu(log, f"after chunk {cid}")
    bad = q.poisoned_chunks(qdir, n_chunks)
    if bad:
        log.error(f"[{label}] POISONED chunks (failed {q.MAX_FAILURES}x, skipped): {bad} -> inspect the tracebacks above, fix, "
                  f"delete the *.failed.* entries in {qdir} and relaunch")
    log.info(f"[{label}] worker {worker} finished: {mine} chunks in {(time.time() - t0) / 60:.1f} min; "
             f"global done {q.n_done(qdir, n_chunks)}/{n_chunks}")
