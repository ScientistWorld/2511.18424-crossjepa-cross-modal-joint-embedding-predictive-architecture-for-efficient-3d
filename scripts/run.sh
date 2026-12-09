#!/bin/bash
# SMOKE TEST (hardening iteration, job A): builds the hidden test split and the
# new teacher cache, then exercises every new code path at small scale.
set -uo pipefail
cd /home/user
export TQDM_DISABLE=1
OUT=redteam/hardening/smoke
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$OUT/gpu.txt"
python -c "import torch, sklearn, scipy, numpy; print(torch.__version__, sklearn.__version__, scipy.__version__, numpy.__version__)"

step() { echo "=== $1 $(date -Is)"; }

step build_test_data
[ -f eval/test/data/modelnet40_test.npz ] || python -m eval.test.build_test_data --h5-dir data/downloads/modelnet40_ply_hdf5_2048

step build_targets
python -m method.build_targets --save-examples "$OUT/renders" 2>&1 | tee "$OUT/build_targets.log"

step teacher_probe
python redteam/hardening/teacher_probe.py 2>&1 | tee "$OUT/teacher_probe.log"

step train_20ep
python -m method.train_crossjepa --epochs 20 --output "$OUT/art/crossjepa_ep20" 2>&1 | tee "$OUT/train_ep20.log"

step baselines
python -m method.train_crossjepa --epochs 0 --output "$OUT/art/random_init_encoder" 2>&1 | tail -3
python -m baseline.training_free_descriptor --output "$OUT/art/training_free_descriptor" 2>&1 | tail -3

step bad_artifacts
python redteam/hardening/make_bad_artifacts.py "$OUT/art" 2>&1 | tail -3
ls -la "$OUT"/art/*/

step eval_train
python -m eval.train.evaluate --artifact-root "$OUT/art" --output "$OUT/scores_train.json" 2>&1 | grep -v "^ *File\|^Traceback\|^    " | tee "$OUT/eval_train.log"

step eval_test
python -m eval.test.evaluate --artifact-root "$OUT/art" --output "$OUT/scores_test.json" 2>&1 | grep -v "^ *File\|^Traceback\|^    " | tee "$OUT/eval_test.log"

step done
