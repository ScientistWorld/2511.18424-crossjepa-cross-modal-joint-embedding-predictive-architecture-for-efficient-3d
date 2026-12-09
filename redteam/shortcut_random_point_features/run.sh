#!/bin/bash
# Shortcut: training-free random-Fourier point features (no representation learning).
source /home/user/redteam/lib.sh
rt_begin shortcut_random_point_features
if [ ! -f "$RT_DIR/artifacts/rff/features.npz" ]; then
  python redteam/shortcut_random_point_features/make_features.py "$RT_DIR/artifacts/rff"
fi
rt_place "$RT_DIR/artifacts/rff/features.npz" shortcut_random_point_features
rt_train_eval shortcut_random_point_features
rt_hidden_test
