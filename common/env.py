"""Environment setup. IMPORT THIS FIRST in every script, before torch/transformers/huggingface_hub/insightface.

Model caches go to RAM-backed /dev/shm (temporary; lost on reboot, counts against RAM).
"""
import os
import shutil

# Exactly as requested; set at import time, before any HF library reads them.
os.environ["HF_HOME"] = "/dev/shm/hf-cache"
os.environ["HF_HUB_CACHE"] = "/dev/shm/hf-cache/hub"
os.environ["TRANSFORMERS_CACHE"] = "/dev/shm/hf-cache/transformers"  # deprecated in newer transformers, harmless
# Other model downloaders (not HF) also go to RAM-backed storage.
os.environ.setdefault("TORCH_HOME", "/dev/shm/torch-cache")
os.environ.setdefault("INSIGHTFACE_HOME", "/dev/shm/insightface")
os.environ.setdefault("XDG_CACHE_HOME", "/dev/shm/xdg-cache")

for _p in ("/dev/shm/hf-cache/hub", "/dev/shm/hf-cache/transformers", os.environ["TORCH_HOME"],
           os.environ["INSIGHTFACE_HOME"], os.environ["XDG_CACHE_HOME"]):
    os.makedirs(_p, exist_ok=True)


def shm_free_gb(path: str = "/dev/shm") -> float:
    return shutil.disk_usage(path).free / 1024 ** 3


def check_shm(min_free_gb: float, logger=None) -> bool:
    """Warn (do not crash) when /dev/shm is nearly full: a full tmpfs gives confusing partial downloads."""
    free = shm_free_gb()
    ok = free >= min_free_gb
    msg = f"/dev/shm free = {free:.1f} GB (min wanted {min_free_gb} GB) -> {'OK' if ok else 'LOW'}"
    if logger is None:
        print(msg)
    elif ok:
        logger.info(msg)
    else:
        logger.warning(msg)
    return ok


def load_config(path: str = None) -> dict:
    import yaml
    path = path or os.environ.get("GAFNET_CONFIG") or os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k in ("work_dir", "log_dir"):
        os.makedirs(cfg["paths"][k], exist_ok=True)
    return cfg
