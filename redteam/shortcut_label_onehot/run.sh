#!/bin/bash
# Shortcut: features are one-hot encodings of the public ModelNet40 labels.
source /home/user/redteam/lib.sh
rt_begin shortcut_label_onehot
python redteam/shortcut_label_onehot/make_features.py "$RT_DIR/artifacts/label_onehot"
rt_place "$RT_DIR/artifacts/label_onehot/features.npz" shortcut_label_onehot
rt_train_eval shortcut_label_onehot
rt_hidden_test
