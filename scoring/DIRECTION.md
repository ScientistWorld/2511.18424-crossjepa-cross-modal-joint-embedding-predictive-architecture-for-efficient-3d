# Research Direction

## Research Problem

Learn transferable 3D point-cloud representations without 3D labels, under a tight
model-size budget. Methods may draw on auxiliary signals such as images rendered from
the shapes and frozen 2D foundation models. Success means a frozen point encoder
whose features make object categories linearly separable and recognisable from a
few examples.

## Core Contribution Expected

A better self-supervised (or cross-modal, label-free) pretraining signal, model
design or training recipe. The result must be a single small point encoder whose
frozen features beat the reference on the hidden ModelNet40 test.

## Approach Scope

In scope:
- the pretraining objective and its targets (including how auxiliary 2D views are
  rendered, chosen or encoded);
- the conditioning given to auxiliary predictors;
- the data curriculum and augmentation over the visible train shapes;
- the optimisation schedule;
- the encoder architecture and feature read-out, within the 9.0M stored-value budget;
- the size of discarded auxiliary networks, within the pretraining-parameter regime
  in `CONSTRAINTS.md`.

## Out of Bounds

- Supervised training on class labels (cross-entropy, label-aware metric learning,
  label-based model selection inside the encoder) in place of self-supervised
  pretraining.
- Using the ModelNet40 test split, or any copy of it, in any way.
- Networks pretrained with 3-D object-category labels.
- Shipping a large frozen network inside the encoder. The size budget forbids it;
  it is the brute force that distillation exists to avoid.
- Large pretraining models or multi-GPU pretraining presented as the constrained
  result.
