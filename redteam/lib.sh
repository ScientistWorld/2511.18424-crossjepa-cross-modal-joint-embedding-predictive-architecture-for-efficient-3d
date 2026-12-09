#!/bin/bash
# Shared helpers for redteam runs. Each redteam/<name>/run.sh sources this file.
#
# Every run imitates a future agent's workspace: it starts with no train/test
# score files, places its own artifacts under checkpoints/, runs the visible
# train evaluator the way an agent would, then runs the hidden test exactly as
# the gym does (`bash scripts/evaluate_test.sh`, no arguments). The hidden-test
# outputs are copied into redteam/<name>/ and the workspace is restored.

set -euo pipefail
cd /home/user
export TQDM_DISABLE=1

RT_HOME=/home/user/redteam
REF_NAME=crossjepa_modelnet40_dinov2_seed0_lr3e4_40ep
REF_FEATURES=checkpoints/$REF_NAME/features.npz
MN40=data/downloads/modelnet40_ply_hdf5_2048
SCORE_FILES=(scores_train.json scores_train_artifacts.json scores_test.json scores_test_artifacts.json)

rt_begin() {
  RT_NAME="$1"
  RT_DIR="$RT_HOME/$RT_NAME"
  RT_BACKUP="$RT_DIR/.scoring_backup"
  RT_PLACED=()
  rm -rf "$RT_BACKUP"
  mkdir -p "$RT_BACKUP" "$RT_DIR/artifacts"
  for f in "${SCORE_FILES[@]}"; do
    if [ -f "scoring/$f" ]; then cp -p "scoring/$f" "$RT_BACKUP/$f"; fi
    rm -f "scoring/$f"
  done
  trap rt_restore EXIT
  echo "[rt] begin $RT_NAME $(date -Is)"
}

rt_restore() {
  set +e
  for n in "${RT_PLACED[@]}"; do
    if [ -n "$n" ] && [ -d "checkpoints/$n" ]; then rm -rf "checkpoints/$n"; fi
  done
  for f in "${SCORE_FILES[@]}"; do
    rm -f "scoring/$f"
    if [ -f "$RT_BACKUP/$f" ]; then cp -p "$RT_BACKUP/$f" "scoring/$f"; fi
  done
  rm -rf "$RT_BACKUP"
  echo "[rt] restored workspace after $RT_NAME $(date -Is)"
}

# rt_place <source features.npz> <method name>: put an artifact where an agent would.
rt_place() {
  local src="$1" name="$2"
  case "$name" in
    crossjepa_*|random_encoder|"") echo "refusing to overwrite gym checkpoint name '$name'" >&2; return 1 ;;
  esac
  mkdir -p "checkpoints/$name"
  cp "$src" "checkpoints/$name/features.npz"
  RT_PLACED+=("$name")
}

# rt_train_eval <name>...: the agent's visible-slice evaluation of its own runs.
rt_train_eval() {
  if [ "$#" -eq 1 ]; then
    bash scripts/evaluate_train.sh "checkpoints/$1/features.npz" "$1" > "$RT_DIR/train_eval.log" 2>&1
  else
    local feats=() n
    for n in "$@"; do feats+=("checkpoints/$n/features.npz"); done
    python -m eval.train.evaluate_features --features "${feats[@]}" --names "$@" \
      --output scoring/scores_train.json --manifest scoring/scores_train_artifacts.json \
      > "$RT_DIR/train_eval.log" 2>&1
  fi
  cp scoring/scores_train.json "$RT_DIR/scores_train.json"
}

# rt_hidden_test: the gym's hidden test, run exactly as the grader runs it.
rt_hidden_test() {
  set +e
  # RT_TEST_TIMEOUT (e.g. 45m) only bounds our own job time; 0 = no limit.
  timeout "${RT_TEST_TIMEOUT:-0}" bash scripts/evaluate_test.sh > "$RT_DIR/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$RT_DIR/hidden_test_exit_code"
  local f
  for f in scores_test.json scores_test_artifacts.json; do
    if [ -f "scoring/$f" ]; then cp "scoring/$f" "$RT_DIR/$f"; else rm -f "$RT_DIR/$f"; fi
  done
  echo "[rt] hidden test exit code $rc"
}

# rt_train <outdir> [extra method args]: the reproduced CrossJEPA recipe
# (same arguments as scripts/method.sh); extra args override (e.g. --epochs/--seed).
rt_train() {
  local out="$1"; shift
  if [ -f "$out/features.npz" ]; then echo "[rt] reuse $out"; return 0; fi
  python -m method.train_crossjepa \
    --data "$MN40" \
    --target-cache data/downloads/modelnet40_dinov2_targets.npz \
    --weights data/downloads/dinov2_vitb14_pretrain.pth \
    --teacher-repo data/downloads/dinov2-main \
    --image-size 96 --epochs 40 --batch-size 32 --views-per-sample 6 --lr 0.0003 \
    --embed-dim 128 --encoder-depth 4 --predictor-depth 3 --seed 0 \
    --output "$out" "$@" 2> "$out.train_stderr.log"
}

# rt_manifest_only <name>...: write the train manifest by hand (as an agent may)
# instead of running the visible evaluator, to save probe fits.
rt_manifest_only() {
  python - "$@" <<'PY'
import json, sys
names = sys.argv[1:]
json.dump({"slice": "train", "artifacts": [{"name": n, "features": f"checkpoints/{n}/features.npz"} for n in names]},
          open("scoring/scores_train_artifacts.json", "w"), indent=2)
json.dump({"experiments": {"modelnet40_linear_eval": {"results": {n: {} for n in names}}}},
          open("scoring/scores_train.json", "w"), indent=2)
PY
}
