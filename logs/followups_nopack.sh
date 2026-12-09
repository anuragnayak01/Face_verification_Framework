#!/usr/bin/env bash
set -euo pipefail
cd ~/gafnet2
echo "[$(date +%T)] McNemar on fused models, gradient boosting, failure cases"
python3 scripts/13_followups.py --n-boot 1000
python3 scripts/13_followups.py --fit-hard --n-boot 1000 --out work/results_followups_fit_hard
echo FOLLOWUPS_DONE
