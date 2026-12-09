#!/bin/bash
# Visible development slice: scores every method directory under checkpoints/
# (its checkpoints/<name>/encoder.pt) on a held-out 20% of the ModelNet40 train
# split, with the same probes and metrics as the hidden test.
# Writes scoring/scores_train.json.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_train.json scoring/scores_train_artifacts.json
python -m eval.train.evaluate --artifact-root checkpoints --output scoring/scores_train.json
