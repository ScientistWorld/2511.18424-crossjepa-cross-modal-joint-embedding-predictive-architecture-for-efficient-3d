#!/bin/bash
# Check: rerun the reference recipe with seed 0 once more (new job) and compare
# with the seed-0 rerun from the previous job and the gym's stored artifact.
source /home/user/redteam/lib.sh
rt_begin check_rerun_determinism
rt_train "$RT_DIR/artifacts/seed0_again" --seed 0 --epochs 40
python redteam/check_rerun_determinism/compare.py "$RT_DIR/artifacts/seed0_again/features.npz" \
  redteam/reference_seeds/artifacts/seed0/features.npz "$REF_FEATURES" | tee "$RT_DIR/feature_diff.txt"
rt_place "$RT_DIR/artifacts/seed0_again/features.npz" reference_seed0_again
rt_train_eval reference_seed0_again
rt_hidden_test
