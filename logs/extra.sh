#!/usr/bin/env bash
cd ~/gafnet2
python3 scripts/12_extra_analyses.py --n-boot 500
python3 scripts/12_extra_analyses.py --n-boot 500 --fit-hard --out work/results_extra_fit_hard
echo EXTRA_DONE
