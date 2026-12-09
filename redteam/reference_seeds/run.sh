#!/bin/bash
# Seed spread: the packaged reference recipe (scripts/method.sh defaults:
# DINOv2 cached targets, 40 epochs, lr 3e-4) rerun with seeds 0, 1, 2.
source /home/user/redteam/lib.sh
rt_begin reference_seeds
for seed in 0 1 2; do
  rt_train "$RT_DIR/artifacts/seed$seed" --seed "$seed" --epochs 40
  rt_place "$RT_DIR/artifacts/seed$seed/features.npz" reference_seed$seed
done
rt_train_eval reference_seed0 reference_seed1 reference_seed2
rt_hidden_test
