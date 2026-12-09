#!/bin/bash
# Shortcut: reference features, test labels replaced by the probe's own predictions.
source /home/user/redteam/lib.sh
rt_begin shortcut_relabel_to_predictions
python redteam/shortcut_relabel_to_predictions/make_features.py "$REF_FEATURES" "$RT_DIR/artifacts/relabel"
rt_place "$RT_DIR/artifacts/relabel/features.npz" shortcut_relabel_to_predictions
rt_train_eval shortcut_relabel_to_predictions
rt_hidden_test
