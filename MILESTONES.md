# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-29 04:55] - core_claim_plus
- Verified the existing scaled CrossJEPA implementation and separated evaluator.
- Existing completed jobs show ModelNet40 HDF5 frozen-feature linear accuracy of 38.82% versus 3.08% for input-independent random features.
- Added a paper-matching DINOv2 ViT-B/14 frozen teacher path and prepared a follow-up job; DINO results are not claimed until that job completes.

### [2026-05-29 05:05] - core_claim_plus
- Continuation audit restored `core_claim_plus`: the method implements the paper's point-to-image JEPA computation rather than a surrogate, and the evaluator reads saved feature artifacts independently from `method/`.
- Confirmed the current ModelNet40 feature artifact is the later 60-epoch ResNet-target run and updated `scoring/scores.json` to the evaluator-reported 60.21% accuracy versus 3.08% random.
- Fixed a scoring-reference protocol issue by removing wall-clock cache-ablation scoring in favor of machine-independent batch-size and FLOP metrics.

### [2026-05-29 05:42] - core_claim_plus
- Completed the paper-matching DINOv2 ViT-B/14 target path on ModelNet40: 45.54% frozen-feature linear accuracy versus 3.08% random after 12 epochs.
- Updated the runner for a cached-target 60-epoch DINOv2 follow-up and made the evaluator report all available CrossJEPA artifacts rather than only the first matching run.

### [2026-05-29 06:05] - core_claim_plus
- Reviewed job `6c3e2ebe-b8f`: the 60-epoch DINOv2-target follow-up completed but collapsed to 4.05% linear accuracy, close to the 3.08% random-feature baseline.
- Kept the milestone at `core_claim_plus` based on the verified ModelNet40 ResNet-target artifact and the shorter DINOv2-target artifact above random.
- Added deterministic seeding for training and prepared a lower-learning-rate 20-epoch DINOv2 follow-up from the completed target cache.

### [2026-05-29 06:15] - core_claim_plus
- Reviewed job `a542c399-83c`: the seeded lower-learning-rate DINOv2-target follow-up reached 61.91% ModelNet40 linear accuracy, versus 3.08% random features.
- This is the best packaged result so far and uses the paper-matching DINOv2 ViT-B/14 teacher path rather than the ResNet substitute.
- Prepared a separate 40-epoch follow-up with the same seed and learning rate to test whether the improved configuration scales without collapse.

### [2026-05-29 06:30] - core_claim_plus
- Reviewed job `257a38f1-e78`: the 40-epoch seeded lower-learning-rate DINOv2-target follow-up completed cleanly and reached 63.78% ModelNet40 linear accuracy, versus 3.08% random features.
- The final packaged result uses the paper-matching DINOv2 ViT-B/14 target path, cached frozen targets, the paper's CrossJEPA latent prediction computation, and reduced-scale point/predictor networks.
- `validate.py --compare` passed in the job, including scoring JSON validation, import separation, eval-output checks, and shared-path checks.

### [2026-05-29 06:52] - core_claim_plus
- Audited the packaged reproduction and confirmed the implementation is an actual reduced-scale CrossJEPA point-to-image latent-prediction method, not a surrogate.
- Updated the evaluator to report the declared balanced and worst-class metrics and prepared a CPU validation job to refresh `scoring/scores.json`.
- Cleaned `scoring/reference.json` so paper references do not include local artifact placeholders.

### [2026-05-29 06:57] - core_claim_plus
- Completed final verification of method/problem separation, scoring coverage, train/test artifacts, and download URL accessibility.
- Refined method-agnostic gym documentation to avoid leaking implementation details into from-scratch instructions.
- Confirmed `python validate.py --compare` passes after the final scoring and documentation cleanup.

### [2026-05-29 06:59] - core_claim_plus
- Re-ran `python validate.py --compare`, shell syntax checks, and Python compilation checks after auditing the packaged workspace.
- Removed the train/test helper evaluator RNG split so validation now reports that all evaluators read saved method artifacts without regeneration warnings.
- Kept the final milestone at `core_claim_plus`: the best packaged result remains the 40-epoch reduced-scale DINOv2 CrossJEPA ModelNet40 artifact at 63.78% linear accuracy versus 3.08% random features.

### [2026-05-29 07:03] - core_claim_plus
- Completed final verification of workspace cleanliness, download URL accessibility, scoring rubric sanity, and method/problem separation.
- Reworded a strict problem-definition sentence and made the feature evaluator less dependent on the reproduced method's artifact name.
- Confirmed `python validate.py --compare`, script syntax checks, and Python compilation checks pass; kept the final milestone at `core_claim_plus`.

### [2026-12-09] - core_claim_plus (hardening iteration)
- Rebuilt the reproduction at the paper's model scale:
  - Point-BERT encoder, 18 layers, 8.43M parameters;
  - 12-layer pose-conditioned predictor, 13.95M parameters in total;
  - DINOv2 ViT-B/14 targets on 224-px renders;
  - lr 1e-3 with warm-up, 300 epochs.
- Pretraining still uses the ModelNet40 train split only.
- Hidden-test linear accuracy is 87.80, against 82.94 for the random-init encoder and 78.89 for the training-free descriptor. Seed reruns give 87.93 / 87.93.
- Removing pose conditioning (87.07) and shuffling targets (50.93) both lower the score, in the paper's direction.
- The hidden test now scores a submitted TorchScript encoder against evaluator-owned data, with a measured 9.0M stored-size budget. See `HARDENING.md`.
- The milestone stays `core_claim_plus`:
  - the paper's algorithm is implemented as described and beats both baselines on the linear and few-shot probes;
  - the pose-conditioning ablation also goes in the paper's direction;
  - ScanObjectNN and the other ablation tables are not reproduced.

## Stop Justification
- Completed at milestone `core_claim_plus`.
