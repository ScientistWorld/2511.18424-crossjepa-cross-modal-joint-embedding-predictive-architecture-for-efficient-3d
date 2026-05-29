#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python -m method.train_crossjepa \
  --data "${CROSSJEPA_DATA:-data/downloads/modelnet40_ply_hdf5_2048}" \
  --target-cache "${CROSSJEPA_TARGET_CACHE:-data/downloads/modelnet40_dinov2_targets.npz}" \
  --weights "${CROSSJEPA_TEACHER_WEIGHTS:-data/downloads/dinov2_vitb14_pretrain.pth}" \
  --teacher-repo "${CROSSJEPA_TEACHER_REPO:-data/downloads/dinov2-main}" \
  --image-size "${CROSSJEPA_IMAGE_SIZE:-96}" \
  --epochs "${CROSSJEPA_EPOCHS:-40}" \
  --batch-size "${CROSSJEPA_BATCH_SIZE:-32}" \
  --views-per-sample "${CROSSJEPA_VIEWS:-6}" \
  --lr "${CROSSJEPA_LR:-0.0003}" \
  --embed-dim "${CROSSJEPA_EMBED_DIM:-128}" \
  --encoder-depth "${CROSSJEPA_ENCODER_DEPTH:-4}" \
  --predictor-depth "${CROSSJEPA_PREDICTOR_DEPTH:-3}" \
  --seed "${CROSSJEPA_SEED:-0}" \
  --output "${CROSSJEPA_OUTPUT:-checkpoints/crossjepa_modelnet40_dinov2_seed0_lr3e4_40ep}"

bash scripts/evaluate.sh
