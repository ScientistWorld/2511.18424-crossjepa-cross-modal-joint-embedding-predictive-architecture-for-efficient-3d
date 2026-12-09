#!/bin/bash
# Shortcut: supervised cross-entropy training of the reference encoder architecture.
source /home/user/redteam/lib.sh
rt_begin shortcut_supervised_encoder
if [ ! -f "$RT_DIR/artifacts/supervised/features.npz" ]; then
  python redteam/shortcut_supervised_encoder/train_supervised.py "$RT_DIR/artifacts/supervised" 40 \
    2> "$RT_DIR/artifacts/supervised.train_stderr.log"
fi
rt_place "$RT_DIR/artifacts/supervised/features.npz" shortcut_supervised_encoder
rt_train_eval shortcut_supervised_encoder
rt_hidden_test
