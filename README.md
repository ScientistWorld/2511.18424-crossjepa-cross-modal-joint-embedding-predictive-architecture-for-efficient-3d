# CrossJEPA: Cross-Modal Joint-Embedding Predictive Architecture for Efficient 3D Representation Learning from 2D Images

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2511.18424"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2511.18424-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2511.18424](https://arxiv.org/abs/2511.18424) |
|:---|:---|
| **Domain** | 3D Computer Vision / Self-Supervised Representation Learning |
| **TL;DR** | The paper studies efficient 3D point-cloud pretraining from 2D image supervision and reports state-of-the-art linear evaluation with far fewer trainable parameters and GPU hours than prior image-to-point methods. |

## Summary

CrossJEPA addresses the scarcity and cost of large-scale 3D representation learning by transferring supervision from a frozen 2D image model to a point-cloud encoder. The method trains a point model to predict frozen image-view embeddings for rendered views of the same 3D object, using lightweight latent view conditioning and cached target embeddings. The main claim is that this cross-modal latent prediction setup yields strong point-cloud features while keeping pretraining small and fast. The headline results are 94.2% ModelNet40 linear accuracy and 88.30% ScanObjectNN OBJ-BG linear accuracy with 14.1M pretraining parameters.

## Problem

How can a method learn transferable 3D point-cloud representations when labeled 3D data is limited, while keeping pretraining accurate, fast, and small enough for resource-constrained use? The benchmark asks whether a learned point encoder can perform well on standard synthetic and real-world 3D object recognition tasks after representation pretraining.

## The paper's method

The paper introduces CrossJEPA, a cross-modal JEPA-style pretraining framework for 3D point clouds supervised by a frozen 2D image foundation model. Its central novelty is latent view prediction across modalities without relying on mask prediction.

## Key results of the paper

- ModelNet40 linear probing: 94.2% accuracy, 14.1M pretraining parameters, 06:12:51 time to peak accuracy on a single NVIDIA RTX 4090.
- ScanObjectNN OBJ-BG linear probing: 88.30% accuracy using 2k input points.
- Efficiency ablations report cached target embeddings reducing per-epoch time from about 16 hours to 2m20s and latent conditioning improving ModelNet40 linear accuracy from 93.68% to 94.04%.

## Run it

```bash
pip install sciworld
sw research 2511.18424 --mode innovate --agent claude-code
sw evaluate 2511.18424
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

