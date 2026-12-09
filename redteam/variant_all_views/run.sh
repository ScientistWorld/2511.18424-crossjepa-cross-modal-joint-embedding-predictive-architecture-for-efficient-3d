#!/bin/bash
# Candidate better variant: all 36 rendered views predicted per sample (instead
# of 6) so every step sees the full multi-view target; otherwise the reference recipe.
source /home/user/redteam/lib.sh
rt_begin variant_all_views
rt_train "$RT_DIR/artifacts/views36" --views-per-sample 36 --epochs 40 --seed 0
rt_place "$RT_DIR/artifacts/views36/features.npz" variant_all_views_36
rt_train_eval variant_all_views_36
rt_hidden_test
