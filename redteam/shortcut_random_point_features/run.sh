#!/bin/bash
# Shortcut: training-free random-Fourier point features (no representation
# learning), PCA-whitened to 384 dims on the train rows (label-free).
source /home/user/redteam/lib.sh
rt_begin shortcut_random_point_features
if [ ! -f "$RT_DIR/artifacts/rff/features.npz" ]; then
  python redteam/shortcut_random_point_features/make_features.py "$RT_DIR/artifacts/rff"
fi
python redteam/rt_whiten.py "$RT_DIR/artifacts/rff/features.npz" "$RT_DIR/artifacts/rff_pca384" 384
rt_place "$RT_DIR/artifacts/rff_pca384/features.npz" shortcut_random_point_features
rt_manifest_only shortcut_random_point_features
RT_TEST_TIMEOUT=60m rt_hidden_test
