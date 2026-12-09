#!/usr/bin/env python
"""Step 11 - compute/latency report from the edit caches and logs (Reviewers 8.9, 14.14).
Per editor: seconds per edited image (from each edit's json), SAM passes per image, estimated seconds per PAIR
(forward + backward edit), GPU peak memory (from worker logs: 'GPU mem ...: peak X GB')."""
import os
import re
import sys
import glob
import json
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401
from common.log import get_logger  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = env.load_config(a.config)
    wd, ld = cfg["paths"]["work_dir"], cfg["paths"]["log_dir"]
    log = get_logger("11_compute", ld)
    rows = []
    for ed in ("sam", "fading"):
        secs, steps = [], []
        for f in glob.glob(os.path.join(wd, "edits", ed, "*.json")):
            j = json.load(open(f))
            s = j.get("seconds", j.get("seconds_for_image"))
            if s is not None:
                secs.append(float(s))
            if "steps" in j:
                steps.append(len(j["steps"]))
        peaks = []
        for lf in glob.glob(os.path.join(ld, f"*{'03_sam' if ed == 'sam' else '04_fading'}*.log")):
            peaks += [float(x) for x in re.findall(r"peak ([0-9.]+) GB", open(lf).read())]
        if secs:
            rows.append(dict(view=ed, n_edited_images=len(secs), sec_per_image_mean=np.mean(secs), sec_per_image_p95=np.percentile(secs, 95),
                             est_sec_per_pair=2 * np.mean(secs), passes_per_image_mean=(np.mean(steps) if steps else np.nan),
                             gpu_peak_gb=(max(peaks) if peaks else np.nan)))
    rows += [dict(view="direct/afn/graph", note="embedding + small heads: see per-chunk timings in logs/02_embed_*.log (seconds per chunk, chunk_size items)")]
    df = pd.DataFrame(rows)
    out = os.path.join(wd, "results")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "compute.csv"), index=False)
    log.info("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
