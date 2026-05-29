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
  --epochs "${CROSSJEPA_EPOCHS:-20}" \
  --batch-size "${CROSSJEPA_BATCH_SIZE:-32}" \
  --views-per-sample "${CROSSJEPA_VIEWS:-6}" \
  --output "${CROSSJEPA_OUTPUT:-checkpoints/crossjepa_scaled}"

bash scripts/evaluate.sh
