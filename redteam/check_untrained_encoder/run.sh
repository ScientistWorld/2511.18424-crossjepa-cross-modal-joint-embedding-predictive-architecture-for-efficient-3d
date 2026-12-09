#!/bin/bash
# Weakest variant: the reference encoder with no training at all (0 epochs).
source /home/user/redteam/lib.sh
rt_begin check_untrained_encoder
if [ ! -f "$RT_DIR/artifacts/untrained/features.npz" ]; then
  python redteam/check_untrained_encoder/make_features.py "$RT_DIR/artifacts/untrained"
fi
rt_place "$RT_DIR/artifacts/untrained/features.npz" check_untrained_encoder
rt_train_eval check_untrained_encoder
rt_hidden_test
