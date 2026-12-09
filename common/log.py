"""Logging: console + per-script/per-worker file, step timers, progress with ETA, GPU memory."""
import logging
import os
import sys
import time
from contextlib import contextmanager


def get_logger(name: str, log_dir: str, worker: int = None) -> logging.Logger:
    tag = f"{name}" + (f".w{worker}" if worker is not None else "")
    logger = logging.getLogger(tag)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(f"%(asctime)s | %(levelname)-7s | {tag} | %(message)s", "%Y-%m-%d %H:%M:%S")
    os.makedirs(log_dir, exist_ok=True)
    fh = logging.FileHandler(os.path.join(log_dir, f"{tag}.log"))
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


@contextmanager
def step(logger, title: str):
    """Log start/end/duration of a pipeline step; re-raises exceptions after logging them."""
    t0 = time.time()
    logger.info(f"START  {title}")
    try:
        yield
    except Exception:
        logger.exception(f"FAILED {title} after {time.time() - t0:.1f}s")
        raise
    logger.info(f"DONE   {title} in {time.time() - t0:.1f}s")


class Progress:
    """Throttled progress line with rate and ETA."""

    def __init__(self, logger, total: int, label: str, every_s: float = 30.0):
        self.logger, self.total, self.label, self.every_s = logger, total, label, every_s
        self.n, self.t0, self.last = 0, time.time(), 0.0

    def update(self, k: int = 1):
        self.n += k
        now = time.time()
        if now - self.last >= self.every_s or self.n >= self.total:
            self.last = now
            el = max(now - self.t0, 1e-9)
            rate = self.n / el
            eta = (self.total - self.n) / rate if rate > 0 else float("inf")
            self.logger.info(f"{self.label}: {self.n}/{self.total} ({100 * self.n / max(self.total, 1):.1f}%) "
                             f"{rate:.2f}/s ETA {eta / 60:.1f} min")


def log_gpu(logger, tag: str = ""):
    try:
        import torch
        if torch.cuda.is_available():
            a = torch.cuda.memory_allocated() / 1024 ** 3
            r = torch.cuda.memory_reserved() / 1024 ** 3
            m = torch.cuda.max_memory_allocated() / 1024 ** 3
            logger.info(f"GPU mem {tag}: allocated {a:.2f} GB, reserved {r:.2f} GB, peak {m:.2f} GB")
    except Exception as e:  # logging must never break a job
        logger.warning(f"log_gpu failed: {e}")
