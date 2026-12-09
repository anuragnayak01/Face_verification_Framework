#!/usr/bin/env python
"""Step 00 - download datasets with kagglehub.

Usage:  python scripts/00_download_data.py --kaggle-json /path/to/kaggle.json
Credentials: copied to ~/.kaggle/kaggle.json (chmod 600). The key is NEVER printed or logged.
Datasets go to paths.kagglehub_cache (a real disk, NOT /dev/shm). Writes work/data_paths.json.
"""
import os
import sys
import argparse
import shutil
import stat

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401  (must be first: sets cache env vars)
from common.log import get_logger, step  # noqa: E402
from common.cache import atomic_write_json  # noqa: E402


def install_kaggle_json(src: str, log):
    dst_dir = os.path.expanduser("~/.kaggle")
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, "kaggle.json")
    if src and os.path.abspath(src) != os.path.abspath(dst):
        shutil.copyfile(src, dst)
    if not os.path.exists(dst):
        raise FileNotFoundError("kaggle.json not found. Pass --kaggle-json or put it at ~/.kaggle/kaggle.json")
    os.chmod(dst, stat.S_IRUSR | stat.S_IWUSR)
    log.info(f"kaggle credentials in place at {dst} (permissions 600; contents not logged)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle-json", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = env.load_config(args.config)
    log = get_logger("00_download", cfg["paths"]["log_dir"])
    env.check_shm(cfg["tmp_cache"]["min_free_gb"], log)

    with step(log, "install kaggle credentials"):
        install_kaggle_json(args.kaggle_json, log)

    os.environ["KAGGLEHUB_CACHE"] = cfg["paths"]["kagglehub_cache"]
    os.makedirs(cfg["paths"]["kagglehub_cache"], exist_ok=True)
    import kagglehub  # imported after env so cache dir is respected

    out = {}
    for name, slug in cfg["kaggle"]["datasets"].items():
        if not slug:
            log.warning(f"dataset '{name}' has an empty slug in config.yaml -> SKIPPED (pipeline continues without it)")
            continue
        if "REPLACE" in slug:
            raise SystemExit(f"config.yaml: dataset '{name}' slug still has a REPLACE marker: {slug}")
        with step(log, f"download {name} ({slug})"):
            path = kagglehub.dataset_download(slug)
            n_files = sum(len(f) for _, _, f in os.walk(path))
            log.info(f"{name}: {path}  ({n_files} files)")
            out[name] = path

    atomic_write_json(cfg["paths"]["data_paths_json"], out)
    log.info(f"wrote {cfg['paths']['data_paths_json']}")


if __name__ == "__main__":
    main()