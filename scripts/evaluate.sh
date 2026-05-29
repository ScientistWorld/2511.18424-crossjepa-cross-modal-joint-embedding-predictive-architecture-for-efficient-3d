#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh                                                   # evaluate the default available artifact
#   ./evaluate.sh checkpoints/run/features.npz my_method_name       # evaluate a specific feature artifact
#
# Called from run.sh after training, or independently.

set -e

cd /home/user

mkdir -p scoring

features=()
names=()

add_artifact() {
  local feature_path="$1"
  local run_name="$2"
  if [ -f "$feature_path" ]; then
    features+=("$feature_path")
    names+=("$run_name")
  fi
}

add_artifact checkpoints/crossjepa_modelnet40_dinov2_seed0_lr3e4_40ep/features.npz crossjepa_modelnet40_dinov2_seed0_lr3e4_40ep
add_artifact checkpoints/crossjepa_modelnet40_dinov2_seed0_lr3e4_20ep/features.npz crossjepa_modelnet40_dinov2_seed0_lr3e4_20ep
add_artifact checkpoints/crossjepa_modelnet40_dinov2_60ep/features.npz crossjepa_modelnet40_dinov2_60ep
add_artifact checkpoints/crossjepa_modelnet40_dinov2/features.npz crossjepa_modelnet40_dinov2
if [ -f checkpoints/crossjepa_modelnet40/features.npz ]; then
  features+=(checkpoints/crossjepa_modelnet40/features.npz)
  names+=(crossjepa_modelnet40)
elif [ -f checkpoints/crossjepa_scaled/features.npz ]; then
  features+=(checkpoints/crossjepa_scaled/features.npz)
  names+=(crossjepa_scaled)
fi

if [ -f checkpoints/random_encoder/features.npz ]; then
  features+=(checkpoints/random_encoder/features.npz)
  names+=(random_encoder)
fi

for feature_path in checkpoints/*/features.npz; do
  [ -f "$feature_path" ] || continue
  run_name="$(basename "$(dirname "$feature_path")")"
  if [ "$run_name" = "crossjepa_scaled" ]; then
    continue
  fi
  already_added=0
  for existing in "${features[@]}"; do
    if [ "$existing" = "$feature_path" ]; then
      already_added=1
      break
    fi
  done
  if [ "$already_added" -eq 0 ]; then
    features+=("$feature_path")
    names+=("$run_name")
  fi
done

if [ "$#" -gt 0 ]; then
  features=("$1")
  names=("${2:-crossjepa_modelnet40}")
fi

if [ "${#features[@]}" -eq 0 ]; then
  echo "No feature artifacts found. Run scripts/method.sh or pass a feature .npz path." >&2
  exit 1
fi

python -m eval.evaluate_features --features "${features[@]}" --names "${names[@]}" --output scoring/scores.json
