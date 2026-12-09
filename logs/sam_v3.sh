#!/usr/bin/env bash
# v3: regenerate ALL SAM edits with face-aligned inputs AND single-step editing, re-embed, GATE on identity preservation, then rerun scoring,
# fusion (standard + fit-on-hard) and the extra analyses. Old outputs are kept as *_sam_v2. Run DETACHED:
#   nohup setsid bash logs/sam_v2.sh > logs/sam_v2.txt 2>&1 < /dev/null &
set -euo pipefail
cd ~/gafnet2
TS=$(date +%m%d_%H%M)
python3 patch_single_step.py
python3 patch_increment.py
[ -f /dev/shm/torch-cache/sam_ffhq_aging.pt ] || { echo "SAM checkpoint missing in /dev/shm: restore from ~/model_backup first"; exit 1; }
echo "[$(date +%T)] backing up v1 outputs"
for d in results results_fit_hard results_extra results_extra_fit_hard scores; do
  if [ -d work/$d ] && [ ! -d work/${d}_sam_v2 ]; then cp -a work/$d work/${d}_sam_v2; fi
done
for p in edits/sam queue_sam queue_embed_sam_buffalo_l embed/sam; do
  if [ -e work/$p ]; then mv work/$p work/${p}_v2_$TS; fi
done
echo "[$(date +%T)] generating aligned SAM edits"
scripts/launch_workers.sh sam
python3 scripts/wait_queue.py --jobs jobs_sam.parquet --queue queue_sam --alive-pattern "03_edit_sam.py --worker"
echo "edits written: $(ls work/edits/sam/*.png | wc -l); not aligned (no face found): $(grep -l '"aligned": false' work/edits/sam/*.json 2>/dev/null | wc -l)"
echo "[$(date +%T)] embedding edits"
scripts/launch_workers.sh embed_sam
python3 scripts/wait_queue.py --jobs jobs_embed_sam_buffalo_l.parquet --queue queue_embed_sam_buffalo_l --alive-pattern "02_extract_direct.py --set sam --worker"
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
cs = np.array(cs); print("v2 edits: n=%d mean cos(original, own edit)=%.3f median=%.3f (v1 0.072, v2 with 5y hops 0.320)" % (len(cs), cs.mean(), np.median(cs)))
g = []
for r in j.itertuples():
    a, b = oc.get(r.image_id), ec.get(edit_key("sam", r.image_id, r.target_age))
    if a is not None and b is not None and np.isfinite(a).all() and np.isfinite(b).all():
        g.append((abs(r.target_age - r.source_age), float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))))
g = np.array(g)
for lo, hi in [(0, 5), (5, 15), (15, 1000)]:
    m = (g[:, 0] > lo) & (g[:, 0] <= hi)
    print("  |age change| in (%d,%d]: n=%d mean cos=%.3f" % (lo, hi, m.sum(), g[m, 1].mean() if m.any() else float("nan")))
sys.exit(0 if cs.mean() >= 0.20 else 3)
EOF
echo "[$(date +%T)] scoring + fusion"
python3 scripts/06_score_views.py
python3 scripts/10_fuse_evaluate.py --n-boot 2000
python3 scripts/10_fuse_evaluate.py --fit-hard --combos direct direct+sam --n-boot 1000 --out work/results_fit_hard
python3 scripts/12_extra_analyses.py --n-boot 500
python3 scripts/12_extra_analyses.py --fit-hard --n-boot 500 --out work/results_extra_fit_hard
echo SAM_V2_DONE
