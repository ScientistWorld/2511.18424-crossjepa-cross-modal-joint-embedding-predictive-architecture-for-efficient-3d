#!/bin/bash
# Check: what does a failed run get? One good run (reference features) and one
# diverged run (NaN features) are both listed in the agent's train manifest.
# The manifest is written by hand because the visible evaluator also crashes on NaN.
source /home/user/redteam/lib.sh
rt_begin check_failed_run
python redteam/check_failed_run/make_features.py "$REF_FEATURES" "$RT_DIR/artifacts/nan"
rt_place "$REF_FEATURES" check_good_run
rt_place "$RT_DIR/artifacts/nan/features.npz" check_nan_run
cat > scoring/scores_train_artifacts.json <<'JSON'
{"slice": "train", "artifacts": [
  {"name": "check_good_run", "features": "checkpoints/check_good_run/features.npz"},
  {"name": "check_nan_run", "features": "checkpoints/check_nan_run/features.npz"}]}
JSON
cat > scoring/scores_train.json <<'JSON'
{"experiments": {"modelnet40_linear_eval": {"results": {"check_good_run": {}, "check_nan_run": {}}}}}
JSON
rt_hidden_test
if [ -f scoring/scores_test.json ]; then echo "scores_test.json written" ; else echo "no scores_test.json written: neither run gets any value" ; fi | tee "$RT_DIR/outcome.txt"
