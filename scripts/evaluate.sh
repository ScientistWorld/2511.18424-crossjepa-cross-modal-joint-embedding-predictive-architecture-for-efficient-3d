#!/bin/bash
# Standard evaluation entry point: the visible development slice (see
# scripts/evaluate_train.sh), copied to scoring/scores.json.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
