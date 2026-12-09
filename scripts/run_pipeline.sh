#!/usr/bin/env bash
# Resumable end-to-end runner. Run DETACHED:
#   nohup scripts/run_pipeline.sh --kaggle-json /path/kaggle.json > logs/pipeline.txt 2>&1 &
# Options: --with-fading (needs a verified FADING adapter)   --skip-sam   --agedb-ages ages.csv   --from <stage>
# Each finished stage leaves work/pipeline_state/<stage>.done; delete it to re-run that stage.
set -euo pipefail
cd "$(dirname "$0")/.."
KJ=""; FADING=0; SAM=1; AGEDB=""; 
while [ $# -gt 0 ]; do case "$1" in
  --kaggle-json) KJ="$2"; shift 2;; --with-fading) FADING=1; shift;; --skip-sam) SAM=0; shift;;
  --agedb-ages) AGEDB="$2"; shift 2;; *) echo "unknown option $1"; exit 1;; esac; done
mkdir -p logs work/pipeline_state
W=work
stage() { local n="$1"; shift
  if [ -f "$W/pipeline_state/$n.done" ]; then echo "[skip] $n (done)"; return; fi
  echo "[$(date +%T)] >>> $n"
  # explicit check: set -e is ignored inside 'stage ... || fallback', so never rely on it to avoid marking a failed stage done
  if "$@"; then touch "$W/pipeline_state/$n.done"; echo "[$(date +%T)] <<< $n"; else echo "[$(date +%T)] !!! $n FAILED"; return 1; fi; }
# launch+wait as ONE stage: after a crash the stage re-runs, workers resume from the queue, then we wait again.
lw() {
  local pat
  case "$1" in
    embed_orig) pat="02_extract_direct.py --set orig --worker" ;; embed_orig2) pat="02_extract_direct.py --set orig --pack antelopev2 --worker" ;;
    embed_sam) pat="02_extract_direct.py --set sam --worker" ;; embed_fading) pat="02_extract_direct.py --set fading --worker" ;;
    graph_inputs) pat="07_extract_graph_inputs.py --worker" ;; sam) pat="03_edit_sam.py --worker" ;; fading) pat="04_edit_fading.py --worker" ;;
  esac
  scripts/launch_workers.sh "$1"; python3 scripts/wait_queue.py --jobs "$2" --queue "$3" --alive-pattern "$pat"; }
# training scripts use ONE large-memory slot (first worker with >= 20 GB)
TRAIN_DEV=$(python3 -c "import yaml;c=yaml.safe_load(open('config.yaml'));print(next(w['device'] for w in c['workers'] if w['mem_gb']>=20))")

stage manifest_start python3 scripts/manifest.py
[ -f "$W/data_paths.json" ] || stage download python3 scripts/00_download_data.py ${KJ:+--kaggle-json "$KJ"}
stage pairs python3 scripts/01_audit_and_pairs.py ${AGEDB:+--agedb-ages "$AGEDB"}

stage embed_orig lw embed_orig jobs_embed_orig_buffalo_l.parquet queue_embed_orig_buffalo_l
stage embed_orig2 lw embed_orig2 jobs_embed_orig_antelopev2.parquet queue_embed_orig_antelopev2 \
  || echo "antelopev2 embeddings unavailable: hard impostors will warn about circularity"
# identity cleaning (needs antelopev2 embeddings): quarantine images of colliding filename IDs, then rebuild pairs
stage clean_ids python3 scripts/01b_clean_identities.py
stage pairs_clean python3 scripts/01_audit_and_pairs.py --clean work/identity_clean.csv ${AGEDB:+--agedb-ages "$AGEDB"}
stage hard_impostors python3 scripts/05_hard_impostors.py

if [ "$SAM" = 1 ]; then
  stage sam lw sam jobs_sam.parquet queue_sam
  stage embed_sam lw embed_sam jobs_embed_sam_buffalo_l.parquet queue_embed_sam_buffalo_l
fi
if [ "$FADING" = 1 ]; then
  stage fading lw fading jobs_fading.parquet queue_fading
  stage embed_fading lw embed_fading jobs_embed_fading_buffalo_l.parquet queue_embed_fading_buffalo_l
fi

stage graph_inputs lw graph_inputs jobs_graph_inputs.parquet queue_graph_inputs
stage train_afn   env CUDA_VISIBLE_DEVICES="$TRAIN_DEV" python3 scripts/08_train_afn.py
stage train_graph env CUDA_VISIBLE_DEVICES="$TRAIN_DEV" python3 scripts/09_train_graph.py
stage score_views python3 scripts/06_score_views.py
stage evaluate    python3 scripts/10_fuse_evaluate.py --n-boot 2000
stage compute     python3 scripts/11_compute_report.py
stage manifest_end python3 scripts/manifest.py
echo "PIPELINE COMPLETE -> work/results/report.md"
