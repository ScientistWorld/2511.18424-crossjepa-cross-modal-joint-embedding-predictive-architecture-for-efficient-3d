# Overview

- **Paper ID:** 2511.18424
- **Title:** CrossJEPA: Cross-Modal Joint-Embedding Predictive Architecture for Efficient 3D Representation Learning from 2D Images
- **Domain:** 3D Computer Vision / Self-Supervised Representation Learning
- **TL;DR:** The paper studies efficient 3D point-cloud pretraining from 2D image supervision and reports state-of-the-art linear evaluation with far fewer trainable parameters and GPU hours than prior image-to-point methods.

## Short Summary

CrossJEPA addresses the scarcity and cost of large-scale 3D representation learning by transferring supervision from a frozen 2D image model to a point-cloud encoder. The method trains a point model to predict frozen image-view embeddings for rendered views of the same 3D object, using lightweight latent view conditioning and cached target embeddings. The main claim is that this cross-modal latent prediction setup yields strong point-cloud features while keeping pretraining small and fast. The headline results are 94.2% ModelNet40 linear accuracy and 88.30% ScanObjectNN OBJ-BG linear accuracy with 14.1M pretraining parameters.

## Key Results

- ModelNet40 linear probing: 94.2% accuracy, 14.1M pretraining parameters, 06:12:51 time to peak accuracy on a single NVIDIA RTX 4090.
- ScanObjectNN OBJ-BG linear probing: 88.30% accuracy using 2k input points.
- Efficiency ablations report cached target embeddings reducing per-epoch time from about 16 hours to 2m20s and latent conditioning improving ModelNet40 linear accuracy from 93.68% to 94.04%.
