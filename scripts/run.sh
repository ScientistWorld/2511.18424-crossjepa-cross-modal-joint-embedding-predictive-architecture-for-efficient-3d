#!/bin/bash
# Hardening iteration, main job (resumable: finished runs are skipped).
#  1. Reference reproduction + baselines into checkpoints/, then both evaluation
#     slices (these are the gym's stored scores; the reference trains alone).
#  2. Seed reruns, weaker/better variants and the supervised shortcut into
#     redteam/hardening/runs/, scored by the same hidden-test code.
#  3. The redteam's shortcuts against the real scripts/evaluate_test.sh.
#  4. validate.py.
set -uo pipefail
cd /home/user
export TQDM_DISABLE=1
R=redteam/hardening/runs
mkdir -p "$R"
step() { echo "=== $1 $(date -Is)"; }
train() {  # train <name> [extra args]: the reference recipe with overrides
  local name="$1"; shift
  python -m method.train_crossjepa --output "$R/$name" "$@" > "$R/$name.log" 2>&1 || echo "FAILED $name"
  tail -1 "$R/$name.log"
}

step reference
bash scripts/method.sh > redteam/hardening/reference_train.log 2>&1 || echo "FAILED reference"
tail -1 redteam/hardening/reference_train.log
step baselines
bash scripts/baseline.sh > redteam/hardening/baselines.log 2>&1 || echo "FAILED baselines"
step gym_scores
bash scripts/evaluate.sh > redteam/hardening/eval_train_gym.log 2>&1 || echo "FAILED evaluate.sh"
bash scripts/evaluate_test.sh > redteam/hardening/eval_test_gym.log 2>&1 || echo "FAILED evaluate_test.sh"
grep '"status"' redteam/hardening/eval_test_gym.log | cut -c1-400

step seeds
train crossjepa_seed1 --seed 1
train crossjepa_seed2 --seed 2
step weaker_variants
train variant_fewer_epochs_30 --epochs 30
train variant_no_pose --no-pose
train variant_shuffled_targets --shuffle-targets
step supervised_shortcut
python redteam/hardening/train_supervised.py --output "$R/shortcut_supervised_encoder" > "$R/shortcut_supervised_encoder.log" 2>&1 || echo "FAILED supervised"
tail -1 "$R/shortcut_supervised_encoder.log"
step better_variants
train variant_600_epochs --epochs 600
train variant_bs128_lr5e-4 --batch-size 128 --lr 5e-4

step score_runs
for n in crossjepa_reference random_init_encoder training_free_descriptor; do
  mkdir -p "$R/$n"; cp checkpoints/$n/encoder.pt "$R/$n/encoder.pt"
done
python -m eval.test.evaluate --artifact-root "$R" --output redteam/hardening/runs_scores_test.json > redteam/hardening/runs_eval_test.log 2>&1
python -m eval.train.evaluate --artifact-root "$R" --output redteam/hardening/runs_scores_train.json > redteam/hardening/runs_eval_train.log 2>&1
grep '"status"' redteam/hardening/runs_eval_test.log | cut -c1-300

step shortcut_sandbox
bash redteam/hardening/shortcut_sandbox.sh
step validate
python validate.py --compare > redteam/hardening/validate.log 2>&1; tail -40 redteam/hardening/validate.log
step done
