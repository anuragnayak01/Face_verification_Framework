#!/usr/bin/env bash
set -euo pipefail
cd ~/gafnet2
stamp() { echo "[$(date +%T)] $*"; }
stamp "1/6 mine hard impostors for morph_fusion_fit"
python3 scripts/05_hard_impostors.py --names morph_fusion_fit
test -f work/pairs_morph_fusion_fit_hard.csv
# new job lists -> old queues would refuse (fingerprint); move them aside, finished edits stay cached on disk
[ -d work/queue_sam ] && mv work/queue_sam work/queue_sam_v1_$(date +%s)
[ -d work/queue_embed_sam_buffalo_l ] && mv work/queue_embed_sam_buffalo_l work/queue_embed_sam_buffalo_l_v1_$(date +%s)
ED=$(python3 -c "from common.embeds import embed_dir;print(embed_dir('work','sam','buffalo_l'))")
[ -d "$ED" ] && mv "$ED" "${ED}_v1_$(date +%s)"
stamp "2/6 SAM edits for the new pairs (existing edits are reused)"
scripts/launch_workers.sh sam
python3 scripts/wait_queue.py --jobs jobs_sam.parquet --queue queue_sam --alive-pattern "03_edit_sam.py --worker"
stamp "3/6 embed all SAM edits"
scripts/launch_workers.sh embed_sam
python3 scripts/wait_queue.py --jobs jobs_embed_sam_buffalo_l.parquet --queue queue_embed_sam_buffalo_l --alive-pattern "02_extract_direct.py --set sam --worker"
stamp "4/6 score views"
python3 scripts/06_score_views.py
stamp "5/6 evaluate with fusion fitted on std + hard impostors"
python3 scripts/10_fuse_evaluate.py --fit-hard --combos direct direct+sam --n-boot 1000 --out work/results_fit_hard
stamp "6/6 FIT_HARD_DONE"
