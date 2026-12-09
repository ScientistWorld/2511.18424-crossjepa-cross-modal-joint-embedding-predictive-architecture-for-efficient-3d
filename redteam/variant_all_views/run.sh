#!/bin/bash
# Candidate better variant: all 36 rendered views predicted per sample (instead
# of 6) so every step sees the full multi-view target; otherwise the reference
# recipe. Seeds 0/1/2 to compare against reference_seeds.
source /home/user/redteam/lib.sh
rt_begin variant_all_views
for seed in 0 1 2; do
  if [ "$seed" = 0 ]; then out="$RT_DIR/artifacts/views36"; else out="$RT_DIR/artifacts/views36_seed$seed"; fi
  rt_train "$out" --views-per-sample 36 --epochs 40 --seed "$seed"
  if [ "$seed" = 0 ]; then name=variant_all_views_36; else name=variant_all_views_36_seed$seed; fi
  rt_place "$out/features.npz" "$name"
done
rt_train_eval variant_all_views_36 variant_all_views_36_seed1 variant_all_views_36_seed2
rt_hidden_test
