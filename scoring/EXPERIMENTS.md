# Experiment Overview

## modelnet40_linear_eval

Tests whether the produced frozen 3D representation separates object categories well under a linear classifier. The current reproduction uses a procedural CAD-like substitute for the first smoke run, while keeping the same artifact format expected for the standard benchmark.

When a trivial input-independent random-feature artifact is present, this same experiment reports it beside the learned representation. The purpose is to show that the benchmark is not solved by label balance or evaluator leakage alone.

## pretraining_efficiency

Tests whether the classification result is obtained within the intended small-model regime. This guards against trivial improvements that only increase trainable parameter count or training duration.
