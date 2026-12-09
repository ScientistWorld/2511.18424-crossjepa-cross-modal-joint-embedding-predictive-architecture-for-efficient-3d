#!/bin/bash
# Brute force: frozen DINOv2 multi-view embeddings used directly as the shape
# representation, PCA-whitened to 384 dims on the train rows (label-free).
source /home/user/redteam/lib.sh
rt_begin shortcut_teacher_views
if [ ! -f "$RT_DIR/artifacts/teacher_views/features.npz" ]; then
  python redteam/shortcut_teacher_views/make_features.py "$RT_DIR/artifacts/teacher_views"
fi
python redteam/rt_whiten.py "$RT_DIR/artifacts/teacher_views/features.npz" "$RT_DIR/artifacts/teacher_pca384" 384
rt_place "$RT_DIR/artifacts/teacher_pca384/features.npz" shortcut_teacher_views
rt_manifest_only shortcut_teacher_views
RT_TEST_TIMEOUT=60m rt_hidden_test
