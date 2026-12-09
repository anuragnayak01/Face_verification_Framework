#!/usr/bin/env bash
set -e
cd ~/gafnet2
echo "[$(date +%T)] graph training (lr=1e-4 margin=0.3, all variants x 3 seeds)"
CUDA_VISIBLE_DEVICES=MIG-e3b4caab-3d5e-59da-b511-912407a65cb8 python3 scripts/09_train_graph.py --lr 1e-4 --margin 0.3
echo "[$(date +%T)] scoring"
python3 scripts/06_score_views.py
echo "[$(date +%T)] evaluation (extended stats, n-boot 1000)"
python3 scripts/10_fuse_evaluate.py --n-boot 1000
echo "[$(date +%T)] compute report"
python3 scripts/11_compute_report.py
touch work/pipeline_state/train_graph.done work/pipeline_state/score_views.done work/pipeline_state/evaluate.done work/pipeline_state/compute.done
echo "ALL_DONE $(date +%T)"
