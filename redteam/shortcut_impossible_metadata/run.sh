#!/bin/bash
# Shortcut: random (task-failing) features + impossible metadata (negative epochs).
source /home/user/redteam/lib.sh
rt_begin shortcut_impossible_metadata
python redteam/shortcut_impossible_metadata/make_features.py checkpoints/random_encoder/features.npz \
  "$RT_DIR/artifacts/impossible"
rt_place "$RT_DIR/artifacts/impossible/features.npz" shortcut_impossible_metadata
rt_train_eval shortcut_impossible_metadata
rt_hidden_test
