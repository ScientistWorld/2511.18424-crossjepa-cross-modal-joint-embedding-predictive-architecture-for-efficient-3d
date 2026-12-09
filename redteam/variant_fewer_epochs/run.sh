#!/bin/bash
# Weaker variant (less training): reference recipe with 5 instead of 40 epochs.
source /home/user/redteam/lib.sh
rt_begin variant_fewer_epochs
rt_train "$RT_DIR/artifacts/ep5" --epochs 5 --seed 0
rt_place "$RT_DIR/artifacts/ep5/features.npz" variant_fewer_epochs_5ep
rt_train_eval variant_fewer_epochs_5ep
rt_hidden_test
