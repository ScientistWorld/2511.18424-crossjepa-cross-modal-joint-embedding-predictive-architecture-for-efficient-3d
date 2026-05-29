# Experiment Overview

This file summarizes experiments present in the current `scoring/scores.json`.
Paper experiments that are only present in `scoring/reference.json` are listed
as future extensions, not current scored targets.

## modelnet40_linear_eval

Tests whether the produced frozen 3D representation separates object categories well under a linear classifier. The packaged reproduction uses ModelNet40 HDF5 with the same artifact format expected for future method submissions.

When a trivial input-independent random-feature artifact is present, this same experiment reports it beside the learned representation. The current scaled reproduction entries use explicit checkpoint-derived names so future agents can compare against the packaged DINOv2 and ResNet-target artifacts without hiding them from validation.

## pretraining_efficiency

Tests whether the classification result is obtained within the intended small-model regime. This guards against trivial improvements that only increase trainable parameter count or training duration.

## Future reference-only extensions

The paper's full evaluation also includes ScanObjectNN OBJ-BG transfer,
latent-conditioning ablations, and target-cache efficiency ablations. These are
kept in `scoring/reference.json` as paper context. They should be added here
only after a future job writes matching measured entries to `scoring/scores.json`.
