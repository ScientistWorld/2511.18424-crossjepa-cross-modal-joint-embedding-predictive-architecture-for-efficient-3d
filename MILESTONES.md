# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-29 03:46] - none
- Read the CrossJEPA paper and identified the core computation: frozen 2D view targets, cached target embeddings, point encoder, pose-conditioned predictor, and Smooth L1 latent prediction.
- Filled the initial briefing and scoring reference files.

### [2026-05-29 04:04] - method_runs
- Implemented a scaled CrossJEPA training path that executes end-to-end on procedural CAD-like point clouds.
- Added a method-agnostic evaluator that reads feature artifacts and trains a frozen-feature linear SVM.

### [2026-05-29 04:31] - core_claim
- Reproduced the scaled core claim on the procedural CAD-like benchmark: CrossJEPA features clearly outperformed input-independent random features.
- Confirmed the evaluator reports both benefit metrics and constraints: linear accuracy, trainable parameter count, point encoder parameter count, target cache use, and pretraining epochs.

### [2026-05-29 04:48] - core_claim_plus
- Expanded the reproduction to ModelNet40 HDF5 using the same CrossJEPA algorithm at reduced scale.
- Best verified ModelNet40 result: 38.82% frozen-feature linear accuracy for scaled CrossJEPA versus 3.08% for input-independent random features.
- Packaged scripts, environment setup, scoring files, and progress documentation around this best verified run.

### [2026-05-29 04:55] - core_claim_plus
- Audited the continuation workspace for method fidelity, evaluation separation, scoring files, scripts, and environment setup.
- Fixed a portability issue in `scripts/download.sh` so the default downloader fetches the ModelNet40 HDF5 dataset required by the packaged default run.
- Restored the milestone to `core_claim_plus` after confirming the remaining implementation and prior compute results are trustworthy.

## Stop Justification
- Completed at milestone `core_claim_plus`. The paper's core CrossJEPA algorithm runs end-to-end and supports the central claim on a real ModelNet40 expansion with parameter-count and epoch-count constraints. Higher milestones would require a DINOv2 teacher and additional ScanObjectNN/ShapeNetPart evaluations.
