#!/bin/bash
# Held-out test-slice evaluator. It scores the same discovered method entries
# as scoring/scores_train.json when that file exists.
# Mirrors scripts/evaluate.sh: optionally accepts
#   scripts/evaluate_test.sh checkpoints/run/features.npz method_name
# and otherwise discovers checkpoints/*/features.npz.

set -e

cd /home/user

mkdir -p scoring

args=(--output scoring/scores_test.json --manifest scoring/scores_test_artifacts.json --train-scores scoring/scores_train.json --train-manifest scoring/scores_train_artifacts.json)
if [ "$#" -gt 0 ]; then
  args+=(--features "$1")
  if [ "$#" -gt 1 ]; then
    args+=(--names "$2")
  fi
else
  args+=(--artifact-root checkpoints)
fi

python -m eval.test.evaluate_features "${args[@]}"
