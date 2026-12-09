# Evaluation Targets

Every experiment below is scored by `scripts/evaluate_test.sh` (hidden test, writes
`scoring/scores_test.json`) and measured the same way on the visible slice by
`scripts/evaluate_train.sh` (writes `scoring/scores_train.json`; `scripts/evaluate.sh`
copies it to `scoring/scores.json`). Both scripts take no arguments and score every
directory under `checkpoints/`.

## What a method submits

`checkpoints/<run>/encoder.pt`: a TorchScript module (`torch.jit.script` or
`torch.jit.trace`, saved with `.save()`) that maps a float32 tensor of shape
`(B, 2048, 3)`, the points of B shapes, each centred and scaled to the unit sphere,
to a float tensor of shape `(B, D)` with `1 <= D <= 4096`. It is called in `eval()`
mode under `torch.no_grad()`, in batches of 32, on GPU if available. Nothing else in
the directory is read.

A run **fails** if `encoder.pt` is missing or does not load, if its stored size
exceeds **9.0M** values, or if its output has the wrong shape or non-finite values.
Stored size means parameters + buffers, or the archive's uncompressed bytes / 4 minus
a 1 MiB allowance, whichever is larger. A failed run gets the worst value of every
metric: 0 for accuracies, 9.0 for size.

## Primary: modelnet40_linear_eval (weight 0.7)

Can a linear classifier on the frozen features recognise 3D object categories?
- **Metrics**: `accuracy_percent` (coefficient 1.0), `balanced_accuracy_percent` (0.4),
  `worst_class_accuracy_percent` (0.1); higher is better.
- **Constraint metric**: `point_encoder_params_m` (0.15, lower is better). This is the
  measured stored size of the submitted encoder, under the hard 9.0M budget.
- **Protocol**: the evaluator embeds all 9,840 official ModelNet40 train shapes and
  all 2,468 official test shapes. It fits a fixed linear SVM on the train features,
  standardised with train statistics (one-vs-rest squared hinge, C = 1, L-BFGS for
  500 iterations), and scores the test shapes.
- **Visible slice**: the same probe, fit on 80% of the train split and scored on the
  remaining 20% (every 5th shape of each class).
- **Sanity check**: the untrained reference encoder (`random_init_encoder`) and a
  training-free point descriptor (`training_free_descriptor`) are scored beside the
  reference. A useful representation must clearly beat both.

## Secondary: modelnet40_few_shot (weight 0.3)

Do the frozen features separate categories from very few labelled examples?
- **Metrics**: mean query accuracy (%) over 100 fixed episodes per setting:
  - `five_way_ten_shot_accuracy_percent`;
  - `five_way_twenty_shot_accuracy_percent`;
  - `ten_way_ten_shot_accuracy_percent` (primary);
  - `ten_way_twenty_shot_accuracy_percent`.

  Each has coefficient 0.25; higher is better.
- **Protocol**: support shapes come from the train split and 20 query shapes per class
  from the test split. One linear SVM is fit per episode on the standardised
  features. The visible slice uses its own episodes on the 80/20 train split.

## Reference-only

ScanObjectNN OBJ-BG transfer, the latent-conditioning ablation and the target-cache
ablation are kept in `scoring/reference.json` under `_paper_reference_only_experiments`
as paper context. They are not scored.
