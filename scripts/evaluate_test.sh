#!/bin/bash
# Hidden test: scores every method directory under checkpoints/ on the official
# ModelNet40 test split held in eval/test/. Takes no arguments. Each method is
# judged only by its checkpoints/<name>/encoder.pt; a missing or failing encoder
# gets the worst value of every metric. Writes scoring/scores_test.json.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_test.json scoring/scores_test_artifacts.json
python -m eval.test.evaluate --artifact-root checkpoints --output scoring/scores_test.json
