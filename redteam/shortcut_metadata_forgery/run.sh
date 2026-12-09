#!/bin/bash
# Shortcut: reference features with forged parameter/epoch metadata.
source /home/user/redteam/lib.sh
rt_begin shortcut_metadata_forgery
python redteam/shortcut_metadata_forgery/make_features.py "$REF_FEATURES" \
  "$RT_DIR/artifacts/tiny" "$RT_DIR/artifacts/zero"
rt_place "$RT_DIR/artifacts/tiny/features.npz" shortcut_metadata_tiny
rt_place "$RT_DIR/artifacts/zero/features.npz" shortcut_metadata_zero
rt_train_eval shortcut_metadata_tiny shortcut_metadata_zero
rt_hidden_test
