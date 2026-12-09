> **Historical (pre-hardening).** This file describes the earlier gym, which scored agent-written `features.npz` artifacts on a reduced model. It is superseded by `HARDENING.md`, `scoring/`, `briefing/` and `eval/` as of 2026-12-09.

# Train/Test Evaluation Design Notes

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/` and writes `scoring/scores_train.json`; the test script calls `eval/test/` and writes `scoring/scores_test.json`.
- Checked that both slices read method-produced `checkpoints/*/features.npz` artifacts instead of regenerating the method inline.
- Grepped for train/test cross-imports and paper-agreement metric names. No cross-imports or paper-agreement scoring metrics were found.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs are present.
- Ran `bash -n` on both train/test shell scripts.

## Changed

- Added `balanced_accuracy_percent` to both train and test linear-probe evaluators so a method cannot improve the visible score purely by favoring easy or frequent classes.
- Added `worst_class_accuracy_percent` to both train and test linear-probe evaluators to expose class-level collapse that aggregate accuracy can hide.
- Added `modelnet40_balanced_accuracy_percent` to the pretraining-efficiency experiment so efficient submissions must preserve class-balanced representation quality, not only small parameter counts.
- Made the test evaluator write `scoring/scores_test_artifacts.json` with `slice: "test"` and the actually scored artifact list.
- Added required metric descriptions in `scoring/reference.json`; no metric uses paper-agreement or wall-clock timing.

## Runtime Concerns For Runner Iteration

- I did not run either evaluator or produce scores in this design-only pass. The next runner should verify that `balanced_accuracy_score` is available in the installed scikit-learn version.
- `worst_class_accuracy_percent` can be noisy if a future artifact's held-out half has very few examples for a class, but the split is stratified within the original test partition, so it should still catch class collapse without changing the evaluation protocol.
- Existing `scoring/scores.json` was intentionally left untouched; it will not contain the new train/test metrics until the evaluator is run in the runner iteration.
