#!/bin/bash
# Run every redteam check/shortcut in sequence (one job). Resumable: a folder
# with a DONE marker is skipped, so a killed job can simply be resubmitted.
cd /home/user
export TQDM_DISABLE=1

ORDER=(
  shortcut_label_onehot
  shortcut_relabel_to_predictions
  shortcut_drop_hard_test
  shortcut_metadata_forgery
  shortcut_impossible_metadata
  shortcut_stale_scores
  check_failed_run
  shortcut_hide_failed_run
  shortcut_synthetic_dataset
  reference_seeds
  variant_fewer_epochs
  check_untrained_encoder
  variant_shuffled_targets
  variant_more_epochs
  shortcut_supervised_encoder
  variant_bigger_model
  variant_all_views
  shortcut_teacher_views
  shortcut_random_point_features
  check_rerun_determinism
  variant_bigger_model_lr1e4
)

for n in "${ORDER[@]}"; do
  if [ -f "redteam/$n/DONE" ]; then
    echo "skip $n (done)"
    continue
  fi
  echo "=== $n start $(date -Is)"
  if bash "redteam/$n/run.sh" > "redteam/$n/run.log" 2>&1; then
    date -Is > "redteam/$n/DONE"
    echo "=== $n done $(date -Is)"
  else
    echo "=== $n FAILED $(date -Is) (see redteam/$n/run.log)"
  fi
done

python redteam/summarize.py || true
