#!/bin/bash
# Hardening iteration, job C (headroom check): paired seeds of the better
# batch-128 variant and a no-retraining multi-layer read-out variant, then the
# hidden-test code on every run in redteam/hardening/runs/.
set -uo pipefail
cd /home/user
export TQDM_DISABLE=1
R=redteam/hardening/runs
step() { echo "=== $1 $(date -Is)"; }
train() {
  local name="$1"; shift
  python -m method.train_crossjepa --output "$R/$name" "$@" > "$R/$name.log" 2>&1 || echo "FAILED $name"
  tail -n 1 "$R/$name.log" | cut -c1-200
}
step bs128_seeds
train variant_bs128_lr5e-4_seed1 --batch-size 128 --lr 5e-4 --seed 1
train variant_bs128_lr5e-4_seed2 --batch-size 128 --lr 5e-4 --seed 2
step readout_variants
python redteam/hardening/readout_variant.py --model checkpoints/crossjepa_reference/model.pt --output "$R/variant_multilayer_readout" || echo "FAILED readout"
python redteam/hardening/readout_variant.py --model "$R/crossjepa_seed1/model.pt" --output "$R/variant_multilayer_readout_seed1" || echo "FAILED readout1"
python redteam/hardening/readout_variant.py --model "$R/crossjepa_seed2/model.pt" --output "$R/variant_multilayer_readout_seed2" || echo "FAILED readout2"
step score_runs
python -m eval.test.evaluate --artifact-root "$R" --output redteam/hardening/runs_scores_test.json > redteam/hardening/runs_eval_test.log 2>&1
python -m eval.train.evaluate --artifact-root "$R" --output redteam/hardening/runs_scores_train.json > redteam/hardening/runs_eval_train.log 2>&1
python redteam/hardening/rank_proxy.py redteam/hardening/runs_scores_test.json redteam/hardening/rank_proxy.json
step done
