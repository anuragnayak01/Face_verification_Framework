#!/usr/bin/env bash
# Runs every analysis the reviewers asked for that is still open. CPU only (the antelopev2 stage also uses the GPU workers).
# Run DETACHED from a notebook cell:
#   cd ~/gafnet2 && nohup setsid bash logs/closeout.sh > logs/closeout.txt 2>&1 < /dev/null &
# Watch:  tail -f logs/closeout.txt      Done when the last line is CLOSEOUT_DONE.
# Each stage is independent: a failed stage is reported at the end and the others still run.
cd ~/gafnet2
FAILED=""
stage() { local n="$1"; shift; echo "[$(date +%T)] >>> $n"
  if "$@"; then echo "[$(date +%T)] <<< $n"; else echo "[$(date +%T)] !!! $n FAILED"; FAILED="$FAILED $n"; fi; }

stage env_report        python3 scripts/15_env_report.py                     # versions, GPU, checkpoint hashes, pair counts   [R8 reproducibility]
stage compute           python3 scripts/11_compute_report.py                 # seconds/pair, passes, GPU peak memory           [R8, R10 Q7, R14.14]
stage evaluate          python3 scripts/10_fuse_evaluate.py --n-boot 2000    # main tables, ECE/Brier, coefficients, risk-coverage
stage evaluate_fithard  python3 scripts/10_fuse_evaluate.py --n-boot 2000 --fit-hard --out work/results_fit_hard
stage extra             python3 scripts/12_extra_analyses.py --n-boot 1000   # ROC/DET, TAR@FAR, d' CIs, cosines, drift, gender/race, gap noise, age bins, probe, McNemar
stage closeout          python3 scripts/14_closeout.py --n-boot 1000         # unique pairs, one-sided SAM, Random Forest, wrong-way edits, calibration, cost ratios
stage closeout_fithard  python3 scripts/14_closeout.py --n-boot 1000 --fit-hard --out work/results_closeout_fit_hard

# OPTIONAL second recogniser (independent identity check of the SAM edits): only if the antelopev2 pack is present
if ls ~/.insightface/models/antelopev2/*.onnx >/dev/null 2>&1 || ls /dev/shm/insightface/models/antelopev2/*.onnx >/dev/null 2>&1; then
  stage antelopev2 bash logs/followups.sh
else
  echo "SKIPPED antelopev2 stage: pack not found (see the note in the reply)"
fi
echo "FAILED STAGES:${FAILED:- none}"
echo CLOSEOUT_DONE
