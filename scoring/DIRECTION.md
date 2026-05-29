# Research Direction

## Research Problem

This benchmark is about learning efficient, transferable 3D point-cloud representations from limited 3D supervision. The central question is how to use auxiliary visual information or self-supervision to improve point-cloud representations while preserving low pretraining cost and small trainable model size.

## Core Contribution

Future improvements should stay within efficient self-supervised or cross-modal 3D representation learning. The main scientific goal is stronger frozen point-cloud features under explicit model-size and training-budget constraints.

## Approach Scope

Scientists may modify the pretraining signal, data curriculum, optimization schedule, model scale within the constrained regime, or efficiency mechanisms. The main result must remain a single point-cloud representation model evaluated with frozen-feature linear probing.

## Out of Bounds

- Replacing the problem with fully supervised point-cloud classification.
- Reporting only fine-tuned end-to-end classification instead of frozen-feature linear evaluation.
- Beating the reference mainly by using a substantially larger trainable model, extra labeled downstream data, or multi-GPU pretraining while presenting it as the constrained main result.
- Switching to a method whose main contribution is unrelated to cross-modal or self-supervised representation learning for point clouds.
