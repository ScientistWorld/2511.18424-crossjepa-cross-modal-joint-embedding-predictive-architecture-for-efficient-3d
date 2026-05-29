#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

: "${CROSSJEPA_EPOCHS:=20}"
: "${CROSSJEPA_BATCH_SIZE:=32}"
: "${CROSSJEPA_VIEWS:=6}"
: "${CROSSJEPA_LR:=0.0003}"
: "${CROSSJEPA_SEED:=0}"
: "${CROSSJEPA_EMBED_DIM:=128}"
: "${CROSSJEPA_ENCODER_DEPTH:=4}"
: "${CROSSJEPA_PREDICTOR_DEPTH:=3}"
: "${CROSSJEPA_DATA:=data/downloads/modelnet40_ply_hdf5_2048}"
: "${CROSSJEPA_TARGET_CACHE:=data/downloads/modelnet40_dinov2_targets.npz}"
: "${CROSSJEPA_TEACHER_WEIGHTS:=data/downloads/dinov2_vitb14_pretrain.pth}"
: "${CROSSJEPA_TEACHER_REPO:=data/downloads/dinov2-main}"
: "${CROSSJEPA_IMAGE_SIZE:=98}"
: "${CROSSJEPA_OUTPUT:=checkpoints/crossjepa_modelnet40_dinov2_seed0_lr3e4_20ep}"

python -m baseline.random_encoder \
  --data "$CROSSJEPA_DATA" \
  --output checkpoints/random_encoder \
  --feature-dim "$((CROSSJEPA_EMBED_DIM * 3))"

CROSSJEPA_DATA="$CROSSJEPA_DATA" \
CROSSJEPA_TARGET_CACHE="$CROSSJEPA_TARGET_CACHE" \
CROSSJEPA_OUTPUT="$CROSSJEPA_OUTPUT" \
CROSSJEPA_TEACHER_WEIGHTS="$CROSSJEPA_TEACHER_WEIGHTS" \
CROSSJEPA_TEACHER_REPO="$CROSSJEPA_TEACHER_REPO" \
CROSSJEPA_IMAGE_SIZE="$CROSSJEPA_IMAGE_SIZE" \
CROSSJEPA_EPOCHS="$CROSSJEPA_EPOCHS" \
CROSSJEPA_BATCH_SIZE="$CROSSJEPA_BATCH_SIZE" \
CROSSJEPA_VIEWS="$CROSSJEPA_VIEWS" \
CROSSJEPA_LR="$CROSSJEPA_LR" \
CROSSJEPA_SEED="$CROSSJEPA_SEED" \
CROSSJEPA_EMBED_DIM="$CROSSJEPA_EMBED_DIM" \
CROSSJEPA_ENCODER_DEPTH="$CROSSJEPA_ENCODER_DEPTH" \
CROSSJEPA_PREDICTOR_DEPTH="$CROSSJEPA_PREDICTOR_DEPTH" \
bash scripts/method.sh

python validate.py --compare
