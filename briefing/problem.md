# Problem Definition

## Research Question

How can a method learn transferable 3D point-cloud representations when 3D labels are
unavailable for pretraining, while keeping the representation model small? The
benchmark asks whether a frozen point encoder, pretrained without labels, can support
accurate 3D object recognition under linear classification and in the few-shot
regime.

## Setting

- **Pretraining data:** the 9,840 shapes of the ModelNet40 train split (40 object
  categories, 2048 surface points per shape, with per-point normals). Labels are not
  to be used for pretraining. Images rendered from these shapes and frozen pretrained
  2D image models may be used as auxiliary supervision.
- **Output:** a frozen encoder, saved as TorchScript, mapping a normalised 2048-point
  cloud to a feature vector. It must stay under a 9.0M stored-value budget.
- **Evaluation:** hidden. Classifiers are fit on the frozen features of the train
  shapes and scored on held-out shapes the method never sees.

## Why It Matters

3D labels are expensive, while 2D foundation models are strong and abundant.
Robotics, autonomous systems and mixed reality need 3D recognition models that are
both accurate and small enough to deploy.

## Success Criteria

Higher linear-probe and few-shot accuracy on held-out shapes than the reference, with
an encoder that stays within the size budget. Improvements must come from the
representation, not from labels, test data or a larger model.
