# Progress

## What Works

- Paper analysis and briefing/scoring references are filled in for CrossJEPA.
- The method code implements the paper's actual training computation at reduced scale: fixed multi-view point renderings, cached frozen image-teacher targets, a trainable point transformer encoder, a pose-conditioned predictor, and Smooth L1 latent prediction loss.
- Evaluation is separated from `method/` and reads feature artifacts from `checkpoints/<run>/features.npz`.

## Results Achieved

- No compute job has completed yet in this iteration. The next submitted job will train the scaled method and write `scoring/scores.json`.

## Deviations From Paper

- The paper pretrains on ShapeNet plus Objaverse-XL with DINOv2 ViT-B/14 targets. The first runnable reproduction uses a small procedural CAD-like substitute and a ResNet-50 frozen image teacher checkpoint to fit the initial smoke job and avoid large downloads. The algorithmic procedure is unchanged: predict frozen 2D view embeddings from 3D point features conditioned on view pose.
- The point encoder and predictor depths are reduced from the paper's 18-layer encoder and 12-layer predictor to a smaller transformer configuration for the first job.

## What Remains

- Run the first GPU job and inspect `scoring/scores.json`.
- If the scaled run supports the core claim, expand toward ModelNet40 HDF5 and DINOv2 targets using the verified optional downloads.

## Issues Encountered

- Public Stanford ModelNet40 HDF5 URL timed out from this environment; a Hugging Face mirror was verified and documented.
- The generated documentation initially included wall-clock time as a score; this was replaced with machine-independent epoch-count and parameter-count constraints.
