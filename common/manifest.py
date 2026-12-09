"""Reproducibility manifest: versions, hardware, git hash, config hash, input checksums."""
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time


def _sha(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(n)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        return f"unavailable ({e.__class__.__name__})"


def build_manifest(cfg, config_path, work_dir):
    pk = {}
    for m in ("numpy", "pandas", "scipy", "sklearn", "torch", "torchvision", "onnxruntime", "insightface", "kagglehub", "cv2", "PIL"):
        try:
            mod = __import__(m)
            pk[m] = getattr(mod, "__version__", "?")
        except Exception:
            pk[m] = None
    files = {}
    for f in sorted(os.listdir(work_dir)) if os.path.isdir(work_dir) else []:
        if f.startswith("pairs_") or f in ("splits.json", "audit_report.json", "data_paths.json"):
            files[f] = _sha(os.path.join(work_dir, f))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"), host=socket.gethostname(), python=sys.version.split()[0],
        platform=platform.platform(), packages=pk, seed=cfg.get("seed"),
        git_commit=_run(["git", "-C", root, "rev-parse", "HEAD"]), git_dirty=bool(_run(["git", "-C", root, "status", "--porcelain"])),
        config_sha256=_sha(config_path), nvidia_smi_L=_run(["nvidia-smi", "-L"]).splitlines(),
        hf_cache=os.environ.get("HF_HOME"), input_checksums=files, workers=cfg.get("workers"),
    )
