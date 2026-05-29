#!/bin/bash
# Visible train-slice evaluator for future method development.
# Mirrors scripts/evaluate.sh: optionally accepts
#   scripts/evaluate_train.sh checkpoints/run/features.npz method_name
# and otherwise discovers checkpoints/*/features.npz.

set -e

cd /home/user

mkdir -p scoring

args=(--output scoring/scores_train.json --manifest scoring/scores_train_artifacts.json)
if [ "$#" -gt 0 ]; then
  args+=(--features "$1")
  if [ "$#" -gt 1 ]; then
    args+=(--names "$2")
  fi
else
  args+=(--artifact-root checkpoints)
fi

python -m eval.train.evaluate_features "${args[@]}"
