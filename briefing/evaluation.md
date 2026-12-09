# Evaluation

## What is evaluated

Only the frozen encoder a method saves as `checkpoints/<run>/encoder.pt`. This is a
TorchScript module mapping float32 points of shape `(B, 2048, 3)`, each shape centred
and scaled to the unit sphere, to features of shape `(B, D)`, `D <= 4096`. The
evaluator runs it on shapes it chooses, fits its own classifiers with its own labels,
and measures the module's stored size. Nothing a method reports about itself is read.

## Metrics

- **Linear-probe accuracy (%)**: overall, class-balanced and worst-class accuracy of a
  fixed linear SVM fit on the frozen features of the train shapes. Higher is better.
- **Few-shot accuracy (%)**: mean query accuracy over 100 fixed episodes for each of
  5-way/10-way and 10-shot/20-shot, with one linear SVM per episode. Higher is better.
- **Encoder size (M stored values)**: parameters + buffers, or archive bytes / 4 if
  larger. Lower is better, with a hard budget of 9.0M. Above it, the run fails.

A failed run (missing or invalid encoder, over budget, wrong output shape, non-finite
features) receives the worst value of every metric.

## Slices

- **Visible** (`scripts/evaluate_train.sh` writes `scoring/scores_train.json`):
  ModelNet40 train split, with the probe fit on 80% and scored on the held-out 20%.
  Use this for development.
- **Hidden** (`scripts/evaluate_test.sh` writes `scoring/scores_test.json`): the
  official ModelNet40 test split (2,468 shapes), which is not available to methods.
  Probes are fit on the full train split. This slice ranks methods.

## Reference points

`scoring/scores_test.json` holds the reference method and two baselines scored by
the hidden test. One baseline is the untrained network of the reference's
architecture; the other is a training-free hand-designed point descriptor. The
paper's own numbers come from a much larger pretraining corpus. They are kept in
`scoring/reference.json` under `_paper_reported` keys as context, not as targets.
