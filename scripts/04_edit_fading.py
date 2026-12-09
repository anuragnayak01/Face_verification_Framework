#!/usr/bin/env python
"""Step 04 - FADING age editing (view 3). GPU, sharded, resumable. HIGH-MEMORY workers only (ids 4-7 by default).

!! UNVERIFIED ADAPTER !!  I could read the repo README (not the code):
  python age_editing.py --image_path IMG --age_init AGE --gender male|female --save_aged_dir OUT
                        --specialized_path MODEL --target_ages A B C ...
  * needs the SOURCE AGE and the GENDER of every image (gender for FG-NET/AgeDB must come from the attribute
    estimates in work/direct/attrs_*.csv, or true metadata; log how many are estimated)
  * output file naming is not documented -> this adapter diffs the output dir before/after and needs
    to be checked with --smoke 5 (see the `collect_outputs` TODO).
  * the specialized weights come from a Google Drive link in the README (download into /dev/shm/hf-cache/...)
  * license not stated in the README -> confirm before using/releasing results.
Once you read age_editing.py, replace `run_fading_cli` with an in-process call so the model loads ONCE per worker
(a CLI call per image reloads Stable Diffusion every time and will be far slower).

Usage:
  python scripts/04_edit_fading.py --build-jobs
  python scripts/04_edit_fading.py --worker 4 --smoke 5
"""
import os
import sys
import time
import glob
import shutil
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401
from common.tableio import write_table, read_table  # noqa: E402
import pandas as pd  # noqa: E402
from common.log import get_logger, step  # noqa: E402
from common.worker import run_worker, build_edit_jobs  # noqa: E402
from common.cache import atomic_write_json  # noqa: E402
from common.editors import edit_key, VERSIONS  # noqa: E402

EDITOR_VERSION = VERSIONS["fading"]


def collect_outputs(save_dir, before, ages, log):
    """TODO(verify): map produced files to target ages. Current rule: new files whose name contains the age."""
    new = sorted(set(glob.glob(os.path.join(save_dir, "**", "*.*"), recursive=True)) - before)
    out = {}
    for a in ages:
        m = [f for f in new if f"{a}" in os.path.basename(f)]
        if len(m) == 1:
            out[a] = m[0]
        else:
            log.warning(f"could not uniquely map age {a} to outputs {[os.path.basename(f) for f in new]}")
    return out


def run_fading_cli(cfg, path, age_init, gender, ages, tmp_dir, log):
    repo = cfg["editors"]["fading"]["repo_dir"]
    cmd = [sys.executable, os.path.join(repo, "age_editing.py"), "--image_path", path, "--age_init", str(int(round(age_init))),
           "--gender", gender, "--save_aged_dir", tmp_dir, "--specialized_path", cfg["editors"]["fading"]["specialized_path"],
           "--target_ages", *[str(int(a)) for a in ages]]
    before = set(glob.glob(os.path.join(tmp_dir, "**", "*.*"), recursive=True))
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=repo)
    if r.returncode != 0:
        raise RuntimeError(f"FADING failed: {r.stderr[-800:]}")
    return collect_outputs(tmp_dir, before, ages, log), time.time() - t0


def process(cfg, out_dir, attrs, log):
    def fn(df, cid):
        n_new = n_skip = n_nogender = 0
        for img_id, g in df.groupby("image_id"):
            r0 = g.iloc[0]
            gender = r0["gender"] if isinstance(r0["gender"], str) else attrs.get(img_id)
            if gender is None:
                n_nogender += 1
                log.warning(f"{img_id}: no gender -> skipped (FADING needs it)")
                continue
            gender = "male" if str(gender).upper().startswith("M") else "female"
            todo = [int(a) for a in g["target_age"] if not os.path.exists(os.path.join(out_dir, edit_key("fading", img_id, a) + ".png"))]
            n_skip += len(g) - len(todo)
            if not todo:
                continue
            tmp = os.path.join(out_dir, "_tmp", f"w{os.getpid()}")
            os.makedirs(tmp, exist_ok=True)
            produced, sec = run_fading_cli(cfg, r0["path"], r0["source_age"], gender, todo, tmp, log)
            for a, f in produced.items():
                dst = os.path.join(out_dir, edit_key("fading", img_id, a) + ".png")
                shutil.move(f, dst)
                atomic_write_json(dst.replace(".png", ".json"), dict(image_id=img_id, source_age=float(r0["source_age"]), target_age=a,
                                                                      gender=gender, gender_estimated=not isinstance(r0["gender"], str),
                                                                      editor=EDITOR_VERSION, seconds_for_image=sec))
                n_new += 1
        return dict(new=n_new, cached=n_skip, no_gender=n_nogender)
    return fn


def load_attr_gender(wd):
    import glob as gl
    d = {}
    for f in gl.glob(os.path.join(wd, "embed", "orig", "buffalo_l", "attrs_*.csv")):
        a = pd.read_csv(f, dtype={"image_id": str})
        for r in a.itertuples():
            if isinstance(r.est_gender, str):
                d[r.image_id] = r.est_gender
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--worker", type=int, default=4)
    ap.add_argument("--build-jobs", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd = cfg["paths"]["work_dir"]
    out_dir = os.path.join(wd, "edits", "fading")
    os.makedirs(out_dir, exist_ok=True)
    log = get_logger("04_fading", cfg["paths"]["log_dir"], None if a.build_jobs else a.worker)
    jobs_path = os.path.join(wd, "jobs_fading.parquet")

    if a.build_jobs:
        with step(log, "build FADING jobs"):
            pcs = [os.path.join(wd, f) for f in os.listdir(wd) if f.startswith("pairs_") and f.endswith(".csv")]
            df = build_edit_jobs(wd, os.path.join(wd, "images.parquet"), pcs, cfg["ages"], log)
            write_table(df, jobs_path)
        return

    need = cfg["task_min_mem_gb"]["fading"]
    w = [x for x in cfg["workers"] if x["id"] == a.worker][0]
    if w["mem_gb"] < need:
        raise SystemExit(f"worker {a.worker} has {w['mem_gb']} GB < FADING minimum {need} GB; use workers with more memory")
    items = read_table(jobs_path)
    if a.smoke:
        items = items.head(a.smoke)
    attrs = load_attr_gender(wd)
    log.info(f"{len(attrs)} images have an estimated gender (used only where metadata gender is missing)")
    run_worker(items, os.path.join(wd, "queue_fading" + ("_smoke" if a.smoke else "")), a.worker,
               process(cfg, out_dir, attrs, log), cfg, log, "fading")


if __name__ == "__main__":
    main()
