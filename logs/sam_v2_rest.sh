#!/usr/bin/env bash
set -euo pipefail
cd ~/gafnet2
echo "[$(date +%T)] GATE: identity preservation of the new edits"
python3 - <<'EOF'
import os, sys, numpy as np
sys.path.insert(0, os.getcwd())
from common.embeds import load_embeddings
from common.editors import edit_key
from common.tableio import read_table
wd = "work"
oc = load_embeddings(wd, "orig", "buffalo_l", "canonical"); ec = load_embeddings(wd, "sam", "buffalo_l", "canonical")
j = read_table(f"{wd}/jobs_sam.parquet").sample(5000, random_state=0)
cs = []
for r in j.itertuples():
    a, b = oc.get(r.image_id), ec.get(edit_key("sam", r.image_id, r.target_age))
    if a is not None and b is not None and np.isfinite(a).all() and np.isfinite(b).all():
        cs.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
cs = np.array(cs); print("v2 edits: n=%d mean cos(original, own edit)=%.3f median=%.3f (v1 was 0.072)" % (len(cs), cs.mean(), np.median(cs)))
sys.exit(0 if cs.mean() >= 0.20 else 3)
EOF
echo "[$(date +%T)] scoring + fusion"
python3 scripts/06_score_views.py
python3 scripts/10_fuse_evaluate.py --n-boot 2000
python3 scripts/10_fuse_evaluate.py --fit-hard --combos direct direct+sam --n-boot 1000 --out work/results_fit_hard
python3 scripts/12_extra_analyses.py --n-boot 500
python3 scripts/12_extra_analyses.py --fit-hard --n-boot 500 --out work/results_extra_fit_hard
echo SAM_V2_DONE
