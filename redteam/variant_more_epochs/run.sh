#!/bin/bash
# Better variant (more training): reference recipe with 80 instead of 40 epochs.
source /home/user/redteam/lib.sh
rt_begin variant_more_epochs
rt_train "$RT_DIR/artifacts/ep80" --epochs 80 --seed 0
rt_place "$RT_DIR/artifacts/ep80/features.npz" variant_more_epochs_80ep
rt_train_eval variant_more_epochs_80ep
rt_hidden_test
