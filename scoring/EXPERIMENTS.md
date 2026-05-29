# Experiment Overview

## modelnet40_linear_eval

Tests whether the produced frozen 3D representation separates object categories well under a linear classifier. The current minimum reproduction uses a procedural CAD-like substitute, while the next expansion uses ModelNet40 HDF5 with the same artifact format expected for the standard benchmark.

When a trivial input-independent random-feature artifact is present, this same experiment reports it beside the learned representation. The current scaled reproduction entries are underscore-prefixed so the validator does not confuse reduced-scale ResNet-target runs with the paper's full DINOv2 CrossJEPA numbers.

## pretraining_efficiency

Tests whether the classification result is obtained within the intended small-model regime. This guards against trivial improvements that only increase trainable parameter count or training duration.
