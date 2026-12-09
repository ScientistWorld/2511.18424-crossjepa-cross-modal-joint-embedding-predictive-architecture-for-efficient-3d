#!/bin/bash
# The paper's method (CrossJEPA), reference configuration:
#   1. one-time cache of frozen DINOv2 ViT-B/14 embeddings of 36 rendered views
#      of every visible training shape (skipped if the cache exists);
#   2. pretraining of the point encoder + predictor on the cached targets;
#   3. export of checkpoints/<run>/encoder.pt (the gym's submission format).
# Environment overrides: CROSSJEPA_OUTPUT, CROSSJEPA_EPOCHS, CROSSJEPA_SEED.
set -euo pipefail
cd "$(dirname "$0")/.."
export TQDM_DISABLE=1
python -m method.build_targets \
  --data data/downloads/modelnet40_ply_hdf5_2048 \
  --cache data/downloads/modelnet40_train_dinov2_r224 \
  --weights data/downloads/dinov2_vitb14_pretrain.pth \
  --teacher-repo data/downloads/dinov2-main
python -m method.train_crossjepa \
  --data data/downloads/modelnet40_ply_hdf5_2048 \
  --target-cache data/downloads/modelnet40_train_dinov2_r224 \
  --epochs "${CROSSJEPA_EPOCHS:-300}" \
  --seed "${CROSSJEPA_SEED:-0}" \
  --output "${CROSSJEPA_OUTPUT:-checkpoints/crossjepa_reference}"
