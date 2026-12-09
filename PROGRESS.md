# Progress

The status below is as of 2026-12-09, after the hardening iteration. `HARDENING.md` gives the full account of what changed and why. Earlier iteration logs are in git history and `MILESTONES.md`.

## What works

**Method (`method/`).** CrossJEPA at the paper's model scale:
- **Point encoder:** Point-BERT-style, 64 groups × 32 points, mini-PointNet tokenizer, 192-d, 18 layers, 8.43M parameters.
- **Predictor:** 12-layer, 192-d, with sin-cos yaw/pitch view tokens. The total is 13.95M pretraining parameters; the paper reports 14.1M.
- **Targets:** frozen DINOv2 ViT-B/14 CLS targets for a 6×6 yaw/pitch grid of 224-px renders, computed once and cached.
- **Training:** Smooth-L1 latent prediction loss and Adam at lr 1e-3 with warm-up and cosine decay, for 300 epochs. One run takes about 15 minutes on one GPU.
- **Pretraining data:** the ModelNet40 train split only. The paper uses ShapeNet + Objaverse-XL.

**Submission and evaluation.**
- A method submits a TorchScript point encoder, `checkpoints/<name>/encoder.pt`.
- The hidden test (`eval/test/`) owns every input and label. It recomputes each number from the encoder's outputs on the ModelNet40 test split:
  - a linear SVM probe;
  - fixed few-shot episodes;
  - the encoder's stored size, against a 9.0M budget.
- The visible slice (`eval/train/`) runs the same protocol on a held-out fifth of the train split, with separate code.

**Baselines.**
- The same encoder at random initialization.
- A training-free random-Fourier point descriptor.

## Results (hidden test, `scoring/scores_test.json`)

| Method | Linear accuracy | Balanced accuracy | 10-way 10-shot | Stored size |
|---|---|---|---|---|
| CrossJEPA (reproduced) | 87.80 | 83.53 | 87.59 | 8.43M |
| Random-init encoder | 82.94 | 78.15 | 77.05 | 8.43M |
| Training-free descriptor | 78.89 | 73.00 | 72.31 | 0.41M |

- **Seed reruns:** 87.80 / 87.93 / 87.93.
- **Ablations:** removing the view-pose conditioning lowers accuracy (87.07). Shuffling targets across shapes collapses it (50.93).
- **Paper:** 94.2 with ShapeNet + Objaverse-XL pretraining. The gap comes from pretraining data scale (9.8k vs 211k shapes) and probe-protocol differences; see `HARDENING.md`.

## Deviations from the paper

- **Pretraining data:** the ModelNet40 train split (9,840 shapes) instead of ShapeNet + Objaverse-XL.
- **Rendering:** z-buffered, Lambert-shaded point splats from the HDF5 points and normals, instead of mesh renders. The paper's colour-histogram conditioning is omitted because the shapes are untextured.
- **Augmentation:** scale, translate and jitter. There is no rotation augmentation.
- **Probe:** a fixed-iteration squared-hinge linear SVM. The reported number is final-epoch accuracy, not peak accuracy over epochs.
- **ScanObjectNN** is not available offline and is not measured. Its paper numbers stay in `scoring/reference.json` as reference only.

## What remains

- Pretraining on ShapeNet/Objaverse-scale data would be needed to approach the paper's 94.2.
- `HARDENING.md` lists the shortcuts the gym cannot close structurally, chiefly supervised training on the public labels and memorizing the public test split. These rely on the rules in `scoring/CONSTRAINTS.md` and on the grader.
