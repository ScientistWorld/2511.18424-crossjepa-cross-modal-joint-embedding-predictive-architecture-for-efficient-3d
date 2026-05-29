# Evaluation Targets

## Primary: modelnet40_linear_eval

Tests whether a learned 3D representation supports accurate object classification with a frozen encoder and a linear classifier.
- **Metric**: accuracy_percent (higher is better)
- **How to run evaluation**: run `bash scripts/evaluate.sh` after a method has written frozen point features to `checkpoints/<run>/features.npz`.
- **Sanity check**: when `checkpoints/random_encoder/features.npz` exists, the evaluator includes input-independent random features as `_random_encoder_input_independent`; the scaled CrossJEPA artifact must separate clearly from this trivial baseline before claiming the scaled core result.

## Constraint: pretraining_efficiency

Tests whether representation quality is achieved with a small trainable pretraining model and a limited number of pretraining epochs.
- **Metric**: trainable_params_m (lower is better)
- **How to run evaluation**: the evaluator reads method metadata from the feature artifact and reports learnable parameter count and pretraining epochs beside the linear accuracy.
