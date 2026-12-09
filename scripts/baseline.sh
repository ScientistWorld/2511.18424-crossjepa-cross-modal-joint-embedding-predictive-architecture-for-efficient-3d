#!/bin/bash
# Baselines, exported in the same submission format (checkpoints/<name>/encoder.pt):
#   random_init_encoder      - the reference encoder architecture at its seed-0
#                              initialisation, no pretraining (needs the target
#                              cache only for the predictor's output size);
#   training_free_descriptor - fixed random-Fourier + D2-histogram point
#                              descriptor, PCA-whitened on unlabeled train shapes.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m method.train_crossjepa --epochs 0 --seed 0 \
  --data data/downloads/modelnet40_ply_hdf5_2048 \
  --target-cache data/downloads/modelnet40_train_dinov2_r224 \
  --output checkpoints/random_init_encoder
python -m baseline.training_free_descriptor \
  --data data/downloads/modelnet40_ply_hdf5_2048 \
  --output checkpoints/training_free_descriptor
