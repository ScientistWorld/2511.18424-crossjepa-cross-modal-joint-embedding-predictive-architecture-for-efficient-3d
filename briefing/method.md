# Paper's Method

## Key Contribution

CrossJEPA is a cross-modal JEPA-style pretraining framework for 3D point clouds,
supervised by a frozen 2D image foundation model. Its central novelty is latent view
prediction across modalities, without mask prediction.

## Approach

For each 3D object, the method renders 2D views on a fixed yaw/pitch grid (36 views,
yaw and pitch in [-60°, 60°]). A frozen DINOv2 ViT-B/14 embeds every view once, and
the embeddings are cached; the teacher never runs during training.

A learnable point encoder turns the point cloud into s_p: its normalised [CLS] token
stacked with the max-pooled token. A predictor transformer receives s_p plus one
query token per requested view. Each query carries a 2-D sinusoidal encoding of the
view's (yaw, pitch), I-JEPA-style, and the predictor regresses that view's cached
embedding. The loss is smooth-L1 against layer-normalised targets, for L = 6 random
views per shape.

The encoder follows Point-BERT patchification:
- 2048 points are split into 64 farthest-point-sampled centres with 32 nearest
  neighbours each;
- a mini-PointNet tokenises each group;
- an MLP positional embedding is built from each group's centre;
- a [CLS] token is prepended;
- an 18-layer, 192-d transformer processes the sequence: 8.4M parameters.

The predictor is a 12-layer, 192-d transformer; pretraining has 14.0M parameters in
total. The linear-probing feature is [CLS] + mean + max of the encoder's output
tokens. Training uses Adam (lr 1e-3, warm-up, cosine decay, weight decay 1e-6) and
scale/translate/jitter augmentation.

## Reproduction in this gym (scaled)

- **Pretraining data:** the 9,840-shape ModelNet40 train split, not ShapeNet plus
  160k Objaverse-XL objects.
- **Renders:** 224-px z-buffered point splats shaded with the mesh normals, not mesh
  renders. There is therefore no colour histogram: the renders carry no colour.
- **Schedule:** batch 256, 300 epochs, about 15 minutes on one H100. The paper
  peaks at about 160 epochs on its larger corpus.

## Main Claims

- **Primary:** cross-modal latent prediction learns highly transferable point-cloud
  representations: 94.2% ModelNet40 linear accuracy and 88.3% ScanObjectNN OBJ-BG.
- **Efficiency:** this comes with 14.1M trainable parameters (8.5M point encoder) and
  the least pretraining compute among compared methods.
- **Ablations:**
  - target-domain conditioning (pose, colour) improves accuracy and convergence;
  - caching the frozen targets removes the teacher's cost from training;
  - about 6 parallel views per shape is best.
