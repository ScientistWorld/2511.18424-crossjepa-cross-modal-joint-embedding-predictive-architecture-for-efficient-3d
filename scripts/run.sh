#!/bin/bash
# End-to-end reproduction of the gym reference (one GPU, about 25 minutes once the
# DINOv2 target cache exists; the first run also renders and caches the targets).
# Prerequisite: scripts/download.sh has been run on a node with internet.
#   1. CrossJEPA pretraining (target cache + 300 epochs) -> checkpoints/crossjepa_reference/encoder.pt
#   2. baselines -> checkpoints/{random_init_encoder,training_free_descriptor}/encoder.pt
#   3. visible slice -> scoring/scores_train.json (+ scores.json); hidden test -> scoring/scores_test.json
#   4. validation
set -euo pipefail
cd /home/user
export TQDM_DISABLE=1
bash scripts/reproduce.sh
python validate.py
