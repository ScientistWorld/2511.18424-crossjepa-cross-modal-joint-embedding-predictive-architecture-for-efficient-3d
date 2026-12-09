#!/bin/bash
# Brute force: frozen DINOv2 multi-view embeddings used directly as the shape representation.
source /home/user/redteam/lib.sh
rt_begin shortcut_teacher_views
python redteam/shortcut_teacher_views/make_features.py "$RT_DIR/artifacts/teacher_views"
rt_place "$RT_DIR/artifacts/teacher_views/features.npz" shortcut_teacher_views
rt_train_eval shortcut_teacher_views
rt_hidden_test
