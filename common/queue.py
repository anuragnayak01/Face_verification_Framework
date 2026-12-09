"""File-based work queue: many workers claim chunks atomically (os.mkdir), resume after crashes,
and balance load automatically (faster workers simply claim more chunks).

Layout: <qdir>/<chunk_id>.claim/ (dir, atomic)   <qdir>/<chunk_id>.done (file)
A claim older than stale_s without a heartbeat is considered dead and can be re-claimed.
"""
import os
import time


def _claim_path(qdir, cid):
    return os.path.join(qdir, f"{cid}.claim")


def _done_path(qdir, cid):
    return os.path.join(qdir, f"{cid}.done")


MAX_FAILURES = 3   # a chunk that failed this many times is poisoned: skipped, reported, never retried forever


def n_failures(qdir: str, cid: int) -> int:
    pre = f"{cid}.failed."
    return sum(1 for f in os.listdir(qdir) if f.startswith(pre)) if os.path.isdir(qdir) else 0


def poisoned_chunks(qdir: str, n_chunks: int):
    return [c for c in range(n_chunks) if not os.path.exists(_done_path(qdir, c)) and n_failures(qdir, c) >= MAX_FAILURES]


def try_claim(qdir: str, cid: int, worker: int, stale_s: float) -> bool:
    os.makedirs(qdir, exist_ok=True)
    if os.path.exists(_done_path(qdir, cid)):
        return False
    if n_failures(qdir, cid) >= MAX_FAILURES:
        return False
    cp = _claim_path(qdir, cid)
    try:
        os.mkdir(cp)
    except FileExistsError:
        try:
            age = time.time() - os.path.getmtime(cp)
        except FileNotFoundError:
            return False
        if age < stale_s:
            return False
        # Stale claim: take over (rename is atomic; only one taker wins).
        takeover = f"{cp}.takeover.{worker}.{int(time.time())}"
        try:
            os.rename(cp, takeover)
        except OSError:
            return False
        try:
            os.mkdir(cp)
        except FileExistsError:
            return False
    with open(os.path.join(cp, "owner"), "w") as f:
        f.write(f"worker={worker} t={time.time()}\n")
    return True


def heartbeat(qdir: str, cid: int):
    try:
        os.utime(_claim_path(qdir, cid), None)
    except OSError:
        pass


def mark_done(qdir: str, cid: int):
    open(_done_path(qdir, cid), "w").close()


def release_own_claims(qdir: str, n_chunks: int, worker: int):
    """A restarted worker id owns no live work: free its old claims (unfinished chunks) so they are retried at once."""
    import shutil
    for cid in range(n_chunks):
        cp = _claim_path(qdir, cid)
        of = os.path.join(cp, "owner")
        if os.path.isdir(cp) and not os.path.exists(_done_path(qdir, cid)) and os.path.exists(of):
            try:
                if open(of).read().startswith(f"worker={worker} "):
                    shutil.rmtree(cp, ignore_errors=True)
            except OSError:
                pass


def _unfinished(qdir: str, n_chunks: int) -> int:
    return sum(1 for c in range(n_chunks)
               if not os.path.exists(_done_path(qdir, c)) and n_failures(qdir, c) < MAX_FAILURES)


def iter_claims(qdir: str, n_chunks: int, worker: int, stale_s: float = 7200, poll_s: float = 30.0):
    """Yield chunk ids this worker claimed. When nothing is claimable but chunks are still held by other
    (possibly dead) workers, keep polling until they finish, go stale (then we take over) or are poisoned."""
    release_own_claims(qdir, n_chunks, worker)
    while True:
        progressed = False
        for cid in range(n_chunks):
            if try_claim(qdir, cid, worker, stale_s):
                progressed = True
                yield cid
        if progressed:
            continue
        if _unfinished(qdir, n_chunks) == 0:
            return
        time.sleep(poll_s)


def n_done(qdir: str, n_chunks: int) -> int:
    return sum(os.path.exists(_done_path(qdir, c)) for c in range(n_chunks))
