# Evaluation Targets

## Primary: modelnet40_linear_eval

Tests whether the learned 3D representation performs well under the paper's main synthetic-object linear-evaluation benchmark.
- **Metric**: accuracy_percent (higher is better)
- **How to run evaluation**: pretrain the representation model, freeze the point encoder, train the standard linear classifier on ModelNet40 features, and report test accuracy together with pretraining efficiency metrics.

## Primary: scanobjectnn_linear_eval

Tests whether the learned representation transfers to real-world scanned objects under the ScanObjectNN OBJ-BG linear-evaluation setting.
- **Metric**: obj_bg_accuracy_percent (higher is better)
- **How to run evaluation**: freeze the pretrained point encoder, train the standard linear classifier on ScanObjectNN OBJ-BG features, and report test accuracy with the same point count as the paper.

## Constraint: pretraining_efficiency

Tests whether accuracy is achieved without exceeding the paper's small-model and single-GPU pretraining-efficiency claim.
- **Metric**: trainable_params_m (lower is better)
- **How to run evaluation**: count all learnable pretraining parameters and measure time to peak ModelNet40 linear accuracy on the declared hardware.

## Ablation: latent_conditioning_ablation

Tests whether target-domain conditioning is associated with better representation quality and faster convergence.
- **Metric**: accuracy_percent (higher is better)
- **How to run evaluation**: compare linear-evaluation accuracy and saturation epoch across otherwise matched settings that vary only the amount of target-domain conditioning information provided during pretraining.

## Ablation: target_embedding_cache_ablation

Tests whether precomputing frozen target embeddings preserves the objective while reducing training cost.
- **Metric**: epoch_time_seconds (lower is better)
- **How to run evaluation**: compare per-epoch time, feasible batch size, and per-sample FLOPs with cached targets versus online target computation under the same target encoder and number of rendered views.
