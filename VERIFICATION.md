> **Historical (pre-hardening).** This file describes the earlier gym, which scored agent-written `features.npz` artifacts on a reduced model. It is superseded by `HARDENING.md`, `scoring/`, `briefing/` and `eval/` as of 2026-12-09.

# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus` with a completed reduced-scale CrossJEPA reproduction on ModelNet40. The claimed milestone is justified: the method code implements the paper's cross-modal latent-prediction computation, the best packaged result was produced by an actual method run, and the evaluator reads saved artifacts rather than rerunning the method internally.

## Issues Found
- Minor: One strict problem-definition sentence described the pretraining family too specifically for from-scratch mode.
- Minor: The efficiency evaluator filtered artifacts by the reproduced method's name, which would have made future differently named methods less reusable.
- Cosmetic: A generated root `__pycache__/` directory was present and did not belong in the clean workspace root.
- Non-blocking environment note: `scripts/evaluate.sh` cannot be run with the bare login-node Python because NumPy is not installed there; the packaged container setup installs the required Python dependencies, and validation/syntax checks pass on the workspace.

## Fixes Applied
- Reworded `briefing/problem.md` so the problem definition stays method-agnostic.
- Changed the efficiency evaluators to include any artifact with nonzero trainable parameters instead of checking for a method-name substring.
- Updated `scripts/evaluate.sh` to discover additional future `checkpoints/*/features.npz` artifacts while preserving the packaged default score behavior.
- Removed the generated root `__pycache__/` directory.
- Verified every URL in `scripts/download.sh` with `curl -I -L --max-time 15`; all resolved successfully.
- Ran `python validate.py --compare`; validation passed without warnings.
- Ran shell syntax checks for scripts and Python compilation checks for `method/`, `eval/`, `data/`, and `baseline/`; all passed.

## Final Judgment
The workspace is ready to serve as a research gym. Improve-mode agents can build on the packaged reduced-scale CrossJEPA method and scores. From-scratch agents can use the method-agnostic problem, data, evaluation, target, constraint, and direction documents without being handed the implementation details.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced-scale ModelNet40-only core result; the full ScanObjectNN, ShapeNetPart, and large-scale ShapeNet/Objaverse-style pretraining coverage remains unreproduced.
