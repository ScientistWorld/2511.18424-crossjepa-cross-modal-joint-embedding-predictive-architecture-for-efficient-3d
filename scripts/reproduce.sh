#!/bin/bash
# End-to-end reproduction: reference method, baselines, both evaluation slices.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
