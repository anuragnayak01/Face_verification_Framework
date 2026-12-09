#!/usr/bin/env python
"""Step 15 - reproducibility record for the paper's appendix [R8 'software versions, hardware, checkpoints, seeds', editor].
CPU only, no torch import. Writes work/results/environment.md and environment.json:
  software versions, GPU/CPU, OS, seeds and split fractions from config.yaml, SHA-256 of every model checkpoint found
  (SAM, InsightFace packs, trained AFN / graph heads), pair counts per set with unique-image-pair counts, gap/impostor settings.
Usage: python scripts/15_env_report.py
"""
import os
import sys
import json
import glob
import hashlib
import platform
import subprocess
from importlib import metadata

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import env  # noqa: E402

PKGS = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pillow", "torch", "torchvision", "insightface", "onnxruntime",
        "onnxruntime-gpu", "opencv-python", "opencv-python-headless", "pyarrow", "pyyaml", "kagglehub"]


def version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def main():
    cfg = env.load_config(None)
    wd = cfg["paths"]["work_dir"]
    out = os.path.join(wd, "results")
    os.makedirs(out, exist_ok=True)
    info = dict(date=pd.Timestamp.now().isoformat(timespec="seconds"), python=sys.version.split()[0], os=platform.platform(),
                cpu=platform.processor() or run(["lscpu"]).split("Model name:")[-1].split("\n")[0].strip(),
                gpus=[l for l in run(["nvidia-smi", "-L"]).splitlines() if l.strip()],
                driver=run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).splitlines()[:1],
                packages={p: version(p) for p in PKGS if version(p)},
                seed=cfg.get("seed"), splits=cfg.get("splits"), ages=cfg.get("ages"), pairs=cfg.get("pairs"))
    cands = []
    for pat in [cfg["editors"]["sam"]["checkpoint"], os.path.join(os.environ.get("INSIGHTFACE_HOME", os.path.expanduser("~/.insightface")), "models", "*", "*.onnx"),
                os.path.join(cfg["tmp_cache"]["insightface_home"], "models", "*", "*.onnx"), os.path.join(wd, "models", "**", "*.pt"),
                os.path.join(wd, "models", "**", "*.pth"), os.path.join(wd, "**", "afn*.pt"), os.path.join(wd, "**", "graph*.pt")]:
        cands += glob.glob(pat, recursive=True)
    seen, ck = set(), []
    for f in sorted(set(cands)):
        if os.path.isfile(f):
            real = os.path.realpath(f)
            if real in seen:
                continue
            seen.add(real)
            ck.append(dict(file=f, mb=round(os.path.getsize(f) / 1e6, 1), sha256=sha256(f)))
    info["checkpoints"] = ck
    pr = []
    for f in sorted(glob.glob(os.path.join(wd, "pairs_*.csv"))):
        p = pd.read_csv(f)
        key = [tuple(sorted(t)) for t in zip(p.img1.astype(str), p.img2.astype(str))]
        pr.append(dict(set=os.path.basename(f)[6:-4], rows=len(p), genuine=int((p.label == 1).sum()), impostor=int((p.label == 0).sum()),
                       unique_image_pairs=len(set(key)), persons=int(p.cluster.nunique()) if "cluster" in p else None))
    info["pair_sets"] = pr
    json.dump(info, open(os.path.join(out, "environment.json"), "w"), indent=2, default=str)
    with open(os.path.join(out, "environment.md"), "w") as f:
        f.write(f"# Environment ({info['date']})\n\n- Python {info['python']}; {info['os']}\n- CPU: {info['cpu']}\n- GPUs: {info['gpus']}; driver {info['driver']}\n")
        f.write("- Packages: " + ", ".join(f"{k} {v}" for k, v in info["packages"].items()) + "\n")
        f.write(f"- Seed {info['seed']}; split fractions {info['splits']}; age settings {info['ages']}; pair settings {info['pairs']}\n\n## Checkpoints (SHA-256)\n\n")
        for c in ck:
            f.write(f"- `{c['file']}` ({c['mb']} MB) `{c['sha256']}`\n")
        f.write("\n## Pair sets\n\n" + (pd.DataFrame(pr).to_string(index=False) if pr else "(none found)") + "\n")
    print(open(os.path.join(out, "environment.md")).read())


if __name__ == "__main__":
    main()
