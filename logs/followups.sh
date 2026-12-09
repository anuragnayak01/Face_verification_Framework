#!/usr/bin/env bash
# Follow-ups: (1) second-recogniser (antelopev2) embeddings of the SAM edits -> independent identity-preservation check,
# (2) McNemar on fused models, (3) gradient-boosting fusion, (4) failure-case figure. Run DETACHED:
#   nohup setsid bash logs/followups.sh > logs/followups.txt 2>&1 < /dev/null &
set -euo pipefail
cd ~/gafnet2
for p in buffalo_l antelopev2; do
  if [ ! -d /dev/shm/insightface/models/$p ]; then
    if [ -d ~/.insightface/models/$p ]; then mkdir -p /dev/shm/insightface/models; cp -a ~/.insightface/models/$p /dev/shm/insightface/models/
    else echo "insightface pack $p not found in /dev/shm or ~/.insightface: restore it first (no network on the node)"; exit 1; fi
  fi
done
ls work/edits/sam/*.png >/dev/null 2>&1 || { echo "no SAM edits found in work/edits/sam"; exit 1; }
grep -q "embed_sam2" scripts/launch_workers.sh || sed -i '/^  embed_orig2)/a\  embed_sam2)    SCRIPT=scripts/02_extract_direct.py;       XARGS="--set sam --pack antelopev2";    MEMKEY=direct ;;' scripts/launch_workers.sh
grep -q "embed_sam2" scripts/launch_workers.sh || { echo "could not add the embed_sam2 task to launch_workers.sh"; exit 1; }
echo "[$(date +%T)] antelopev2 embeddings of $(ls work/edits/sam/*.png | wc -l) SAM edits"
scripts/launch_workers.sh embed_sam2
python3 scripts/wait_queue.py --jobs jobs_embed_sam_antelopev2.parquet --queue queue_embed_sam_antelopev2 --alive-pattern "02_extract_direct.py --set sam --pack antelopev2 --worker"
echo "[$(date +%T)] rescoring (adds the second-recogniser identity column) and identity-preservation table"
python3 scripts/06_score_views.py
python3 scripts/12_extra_analyses.py --sections ips --n-boot 100
echo "[$(date +%T)] McNemar on fused models, gradient boosting, failure cases"
python3 scripts/13_followups.py --n-boot 1000
python3 scripts/13_followups.py --fit-hard --n-boot 1000 --out work/results_followups_fit_hard
echo FOLLOWUPS_DONE
