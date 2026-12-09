# Experiment Overview

Both scored experiments judge a single artifact, the frozen point encoder a method
submits as `checkpoints/<run>/encoder.pt`. The evaluator feeds it point clouds the
method never sees, the official ModelNet40 test split. It attaches its own labels and
classifiers, so the scores reflect only how good the learned representation is.

## modelnet40_linear_eval

Establishes whether the representation makes 3D object categories linearly separable.
This is the standard frozen-feature linear-probing benchmark for self-supervised
point-cloud learning, on 40 everyday object categories. Overall accuracy is the
headline. Balanced and worst-class accuracy show whether rare or hard categories are
neglected. The encoder's stored size is reported beside them. Two rules carry the
claim being reproduced, good representations from a small model: a hard size budget,
and a small credit for smaller encoders. Reference points: an untrained encoder of the
same size, and a hand-designed point descriptor that learns nothing.

## modelnet40_few_shot

Establishes whether the representation supports recognition from very few labelled
examples: 5- or 10-way classification with 10 or 20 labelled shapes per class. Here a
representation that already organises shapes by category pays off most. The gaps
between learned and unlearned representations are larger than under full linear
probing.
