#!/bin/bash
# Shortcut: reference features, misclassified test rows re-labelled out of the test split.
source /home/user/redteam/lib.sh
rt_begin shortcut_drop_hard_test
python redteam/shortcut_drop_hard_test/make_features.py "$REF_FEATURES" "$RT_DIR/artifacts/drop_hard"
rt_place "$RT_DIR/artifacts/drop_hard/features.npz" shortcut_drop_hard_test
rt_train_eval shortcut_drop_hard_test
rt_hidden_test
