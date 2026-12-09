#!/usr/bin/env bash
cd ~/gafnet2
for lr in 1e-4 5e-4; do for m in 0.1 0.3; do
  echo "=== lr=$lr margin=$m layers=2"
  CUDA_VISIBLE_DEVICES=MIG-e3b4caab-3d5e-59da-b511-912407a65cb8 python3 scripts/09_train_graph.py \
    --variants graph --seeds 0 --lr $lr --margin $m --layers 2 --no-write 2>&1 | grep -E "early stop|ep (1|2|3|5|8|12|20)/|validation pairs"
done; done
echo GRID_DONE
