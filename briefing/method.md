# Paper's Method

## Key Contribution

The paper introduces CrossJEPA, a cross-modal JEPA-style pretraining framework for 3D point clouds supervised by a frozen 2D image foundation model. Its central novelty is latent view prediction across modalities without relying on mask prediction.

## Approach

For each 3D object, the method samples a point cloud and renders multiple 2D views at fixed yaw and pitch combinations. A learnable point encoder produces a point representation, and a predictor maps that representation, conditioned on the target view's latent projection information, into the frozen image encoder's embedding space. The target image encoder is DINOv2 ViT-B/14 and remains frozen, so target embeddings can be precomputed and cached. Training minimizes a smooth L1 distance between predicted and cached image-view embeddings.

The base architecture uses 2048 input points grouped into 64 clusters of 32 points, an 18-layer transformer point encoder with 192-dimensional embeddings, and a 12-layer transformer predictor. The paper reports 8.5M point-encoder parameters and 14.1M total learnable pretraining parameters.

## Main Claims

- **Primary claim:** Cross-modal latent prediction learns highly transferable point-cloud representations, reaching 94.2% ModelNet40 linear accuracy and 88.30% ScanObjectNN OBJ-BG linear accuracy.
- **Efficiency claim:** The approach achieves these results with 14.1M trainable parameters and about 6 hours to peak ModelNet40 linear accuracy on one RTX 4090, lower than the compared recent SSL baselines.
- **Ablation claims:** Providing target-domain latent information improves accuracy and convergence, and caching frozen target embeddings removes expensive repeated image-teacher forward passes without changing the representation-learning objective.
