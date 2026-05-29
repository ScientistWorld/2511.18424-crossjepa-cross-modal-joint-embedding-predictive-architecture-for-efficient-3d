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

: "${CROSSJEPA_EPOCHS:=60}"
: "${CROSSJEPA_BATCH_SIZE:=32}"
: "${CROSSJEPA_VIEWS:=6}"
: "${CROSSJEPA_EMBED_DIM:=160}"
: "${CROSSJEPA_ENCODER_DEPTH:=5}"
: "${CROSSJEPA_PREDICTOR_DEPTH:=4}"

python -m baseline.random_encoder \
  --output checkpoints/random_encoder \
  --embed-dim "$CROSSJEPA_EMBED_DIM" \
  --encoder-depth "$CROSSJEPA_ENCODER_DEPTH"

CROSSJEPA_EPOCHS="$CROSSJEPA_EPOCHS" \
CROSSJEPA_BATCH_SIZE="$CROSSJEPA_BATCH_SIZE" \
CROSSJEPA_VIEWS="$CROSSJEPA_VIEWS" \
CROSSJEPA_EMBED_DIM="$CROSSJEPA_EMBED_DIM" \
CROSSJEPA_ENCODER_DEPTH="$CROSSJEPA_ENCODER_DEPTH" \
CROSSJEPA_PREDICTOR_DEPTH="$CROSSJEPA_PREDICTOR_DEPTH" \
bash scripts/method.sh

python validate.py --compare
