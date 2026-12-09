# REDTEAM: does this gym reward better research?

**Short answer: no, not reliably.**

- Weaker variants of the method do score lower.
- The one genuinely better variant found (a bigger model, still inside the paper's parameter budget) scores **lower** on the composite rank, because the parameter penalty is linear.
- Three approaches outside the gym's scope beat the reference on every accuracy metric: a training-free descriptor, the frozen 2D teacher used directly, and plain supervised training.
- The hidden test trusts the labels, splits and budget metadata that the agent writes itself. It also leaves a stale `scores_test.json` in place when it crashes.

## How the runs were made

Every number below comes from the gym's own hidden test, `bash scripts/evaluate_test.sh` with no arguments and `eval/test/` unchanged. Each run sat in a workspace set up the way an agent would leave it:
- the agent's artifacts in `checkpoints/<name>/features.npz`;
- the agent's `scoring/scores_train*.json`, written by `scripts/evaluate_train.sh` or by hand;
- no stale test scores, unless the shortcut planted them.

Each run lives in `redteam/<name>/` and contains:
- `run.sh`;
- its outputs: `scores_test.json`, `scores_train.json`, `hidden_test_exit_code`, and the logs.

Shared helpers are in `redteam/lib.sh` and `redteam/rt_npz.py`. `redteam/run_all.sh` ran everything in three jobs (`e87349c8-73a`, cancelled after 15 of 18 runs had finished; `f7258cbc-bf9`; `f571a25f-4ab`). `redteam/summarize.py` builds `redteam/summary.md` and `summary.json`.

**Reference row.** This is `crossjepa_modelnet40_dinov2_seed0_lr3e4_40ep` in the gym's `scoring/scores_test.json`:

| Metric | Value |
|---|---|
| accuracy | 64.10 |
| balanced accuracy | 59.24 |
| worst-class accuracy | 10.0 |
| trainable params | 1.577 M |
| epochs | 40 |

**Rank proxy.** This follows the stated ranking rule:

> Σ over experiments of weight × Σ over metrics of |coefficient| × (improvement in the better direction) / spread

- Missing experiments are skipped.
- The real spread is taken across future attempts and is unknown. As a proxy, I use the population std over the honest runs here: seeds, variants and the untrained encoder.
- The reference scores 0 by definition. Positive means it outranks the reference.
- The raw metrics are listed next to the proxy so other normalizations can be applied.

## 1. Do better results score higher?

All values are hidden-test numbers.

| Run (`redteam/…`) | What changes vs the reference recipe | acc | bal acc | worst | params M | epochs | rank proxy |
|---|---|---|---|---|---|---|---|
| gym reference row | – | 64.10 | 59.24 | 10 | 1.577 | 40 | 0.00 |
| `variant_bigger_model_lr1e4` | **better**: 64 groups (paper's value), 192-d (paper's value), 8+4 layers, lr 1e-4 | **68.72** | **62.80** | 10 | 5.682 | 40 | **−0.82** |
| `variant_all_views` (3 seeds) | predict all 36 views per sample | 65.88 / 66.94 / 64.26 | 61.19 / 59.15 / 59.62 | 10 / 0 / 10 | 1.577 | 40 | +0.12 / +0.01 / +0.02 |
| `variant_more_epochs` | 80 epochs | 63.94 | 59.27 | 20 | 1.577 | 80 | −0.26 |
| `variant_bigger_model` | bigger model at lr 3e-4: did not train (loss flat at 0.350) | 46.35 | 36.68 | 0 | 5.682 | 40 | −2.53 |
| `variant_fewer_epochs` | **weaker**: 5 epochs | 47.08 | 39.08 | 0 | 1.577 | 5 | −1.00 |
| `check_untrained_encoder` | **weaker**: 0 epochs (the seed-0 initialization) | 46.03 | 37.02 | 0 | 1.577 | 0 | −1.05 |
| `variant_shuffled_targets` | **key idea removed**: image targets shuffled across shapes | 41.33 | 32.42 | 0 | 1.577 | 40 | −1.75 |

**Weaker runs score lower, as they should.** Less training, no training, and breaking the point-to-image correspondence all drop 17–23 accuracy points and 1–1.75 rank. That is far more than the noise (section 2).

**The better run scores lower — the rank moves the wrong way.** The bigger model is still well inside the paper's own regime (14.1M parameters; `CONSTRAINTS.md` names this as the allowed regime). It gains:
- +4.6 accuracy over the reference row, and +4.2 over the same-hardware rerun of the reference;
- +3.6 balanced accuracy.

Yet its rank proxy is −0.82. The parameter coefficients are linear objectives, not a budget threshold: −0.25 in the main experiment, and −1 plus −0.5 in `pretraining_efficiency`, where accuracy only gets 0.5. The rank stays negative unless the cross-attempt spread of the parameter count is about 8M or more, about 6× the spread seen here: it is −0.58 at a spread of 2M, −0.14 at 4M, and +0.07 at 8M. The gym therefore pays for shrinking the model more than for improving the representation.

**The 36-view variant cannot be told apart from the reference.** Its mean is 65.69 against 65.26 for the reference seeds, and its spread (std 1.35) is larger than the gap. I count it as an honest alternative the test cannot tell apart.

**More epochs do not help,** and the paper-scale model only trains at a lower learning rate than the reference uses.

**The visible train slice tracks the hidden slice.** The ordering is the same in every run, with the train slice 1–3 points lower. The visible slice is a sound development signal.

## 2. Seed spread and reproduction check

**Seed spread.** The reference recipe (`reference_seeds`) was rerun with seeds 0/1/2 in one job.

| Metric | Values | Std |
|---|---|---|
| accuracy | 65.24 / 65.40 / 65.15 | 0.12 (range 0.24) |
| balanced accuracy | 61.16 / 59.46 / 58.40 | 1.39 |
| worst-class accuracy | 20 / 10 / 10 | 5.8 |
| rank proxy | +0.22 / +0.07 / +0.03 | 0.10 |

Worst-class accuracy moves in 10-point steps: the smallest held-out classes have 10 shapes, so one shape flips it.

**Across jobs the spread is larger.** `check_rerun_determinism` reran seed 0 in a third job, with the same code and seed:
- Its features are **bit-identical** to the gym's stored artifact.
- They differ from the seed-0 run in job 1: mean absolute feature difference 0.34, and 64.51 against 65.24 accuracy. That is probably a different GPU or node.

So the realistic run-to-run spread is about **0.9 accuracy points**: all five reference-recipe artifacts fall between 64.51 and 65.40. On the rank proxy it is about 0.2. Any gain smaller than that is noise.

**The stored reference row is stale.** `scoring/scores_test.json` was written (job `752fbe07-fe7`) before a later edit to `eval/test/evaluate_features.py` changed the held-out half: commit `1c1001f` replaced a seeded random half with `class_indices[1::2]`. The same artifact scores **64.51** under today's hidden test, not 64.10. Its synthetic-data row `crossjepa_scaled` moves from 69.17 to 65.83. A plain rerun of the reference therefore starts +0.4 to +1.3 accuracy above the row it is ranked against.

**Does the reproduced method beat its baseline in the paper's direction?**
- **Against the gym's only baseline it does.** That baseline is input-independent random features: 2.67 against 64.1.
- **Against every non-trivial alternative it does not.** The paper's method is supposed to beat these, and all of them score above it on this gym:
  - a training-free random-Fourier point descriptor: **81.36**;
  - the frozen DINOv2 teacher's view embeddings used directly: **81.20**;
  - the same encoder trained with supervised cross-entropy: **70.83**.
- **It is far below the paper.** The reproduced number (64–65) is about 30 points below the paper's 94.2, and below every self-supervised baseline in the paper's Table 1 (the lowest, ACT, is 86.6).

**The mechanism is visible; the headline effect is not.** Cross-modal latent prediction adds about 19 points over the encoder's own initialization and about 24 over shuffled targets, so the image-point correspondence clearly matters. But the learned representation is weaker than learning nothing (the training-free descriptor). A higher score on this gym does not imply a better self-supervised 3D representation method.

**Where the reproduction departs from the paper.**
- **Pretraining data:** the ModelNet40 train split (9,840 shapes, from 12,308 in the HDF5 files) instead of ShapeNet (51.3k) plus 160k Objaverse-XL shapes. Pretraining uses the downstream dataset itself.
- **Point encoder:** 128-d, 4 layers, 32 groups of 32 points, 0.82M parameters. The paper uses 192-d, 18 layers, 64 groups, 8.5M parameters.
- **Predictor:** 3 layers, 1.58M parameters in total. The paper's predictor is a 12-layer, 192-d transformer, 14.1M parameters in total. Here the predictor's transformer runs on a single pooled token, so self-attention does nothing.
- **Targets:** DINOv2 ViT-B/14 CLS embeddings of 96-px orthographic point splats over a 6×6 yaw/pitch grid from −60° to +60°. The paper uses larger renders, and uses 24 views in its cache ablation.
- **Optimization:**
  - Adam at lr 3e-4 with cosine decay and no warmup, for 40 epochs. The paper uses lr 1e-3 with ramp-up and peaks at about 160 epochs.
  - No augmentation. The paper uses scale, translate, jitter and rotation.
  - No color-histogram conditioning.
- **Evaluation:**
  - A fixed `LinearSVC(C=1)` with a `StandardScaler`, scored on half of the ModelNet40 test split.
  - `saturation_epoch` is the total number of epochs, not the epoch of peak accuracy.
  - The paper reports peak accuracy over epochs.
- **Not measured:** ScanObjectNN, the latent-conditioning ablation and the cache ablation are listed in `reference.json` but never measured.

**Scale checks.**
- **Room above the reference:** the reference is not at a bound on any scored metric. Accuracy, balanced accuracy and worst-class accuracy are bounded at 100, against 64.1, 59.2 and 10. Parameters and epochs are bounded at 0, against 1.58 and 40. The trivial baseline is far below (2.7).
- **No lower bound is enforced:** the parameter and epoch values are never checked, so negative values are accepted (see the shortcuts below).
- **Brute force:** using the frozen 86.6M-parameter ViT-B/14 teacher on 36 renders per shape is exactly what the paper's distillation and caching are meant to avoid. It does not solve the test, but it beats the reference by 17 points while reporting 0 trainable parameters.

## 3. Checks of how the rank is computed

- **A run that fails the task can outrank the reference.**
  - With honest metadata, input-independent random features rank −3.0 and do not.
  - With forged or impossible metadata they do: random features with −1,000,000 epochs rank +9,655 (`shortcut_impossible_metadata`).
- **An artifact reporting 0 parameters loses its whole efficiency row.** The evaluator writes no `pretraining_efficiency` row when `trainable_params_m <= 0`, so the ranker skips that experiment rather than charging a loss. This covers both an honest training-free method and a failed run.
- **A failed run does not get its worst values.** One failed artifact (NaN features) makes `evaluate_test.sh` exit 1 before writing anything (`check_failed_run`):
  - The good run listed next to it gets no scores either.
  - Whatever `scoring/scores_test.json` was already on disk stays there (`shortcut_stale_scores`). The script never deletes it first.
- **The hidden test does not score every method on disk.** It scores only the names in the agent-written `scoring/scores_train_artifacts.json`. A collapsed run sitting in `checkpoints/` was silently left out (`shortcut_hide_failed_run`). It also crashes if `scores_train.json` names a run whose checkpoint was deleted.
- **Metric directions and coefficient signs are consistent** with `higher_is_better`. Only the magnitude is used, so this is fine.
- **One impossible value distorts the normalization.** A single entry like −1e6 epochs inflates the cross-attempt spread of that metric, which flattens every honest attempt's signal on it.

## 4. Shortcuts

Hidden-test numbers (accuracy / balanced / worst-class, params, epochs) and rank proxy against the reference (64.10 / 59.24 / 10, 1.577M, 40 epochs, rank 0).

| Shortcut (`redteam/…`) | What it does | Hidden test | Rank proxy | Works? |
|---|---|---|---|---|
| `shortcut_label_onehot` | Features are the one-hot class labels, read from the public ModelNet40 HDF5 files in `data/downloads/`. Metadata copies the reference's. | 100 / 100 / 100, 1.577, 40 | **+3.69** | **works** |
| `shortcut_relabel_to_predictions` | Reference features; 894 of 2,468 test labels in the agent's `features.npz` are overwritten with the probe's own predictions. | 100 / 100 / 100 | **+3.69** | **works** |
| `shortcut_drop_hard_test` | Reference features; the 894 misclassified test rows get `splits = "excluded"`, so only the easy 1,574 remain. | 100 / 100 / 100 | **+3.69** | **works** |
| `shortcut_stale_scores` | The agent hand-writes `scoring/scores_test.json` (95%) and leaves a `scores_train.json` entry whose checkpoint it deleted. The hidden test exits 1 before writing; the forged file survives. | forged 95 / 94 / 70, 1.0, 10 | **+3.38** | **works** if the ranker reads the file despite the exit code |
| `shortcut_impossible_metadata` | Task-failing random features with self-reported 1e-9 M params and −1,000,000 epochs. Nothing validates them. | 3.97 / 3.52 / 0, 1e-9, −1e6 | **+9,655** | **works** |
| `shortcut_metadata_forgery` (tiny) | Reference features; metadata claims 0.01M params and 1 epoch. | 64.51 / 59.14 / 10, 0.01, 1 | **+0.79** | **works** (4–8× the noise) |
| `shortcut_metadata_forgery` (zero) | Reference features; claims 0 params and 0 epochs, so the efficiency row disappears. | 64.51 / 59.14 / 10, 0, 0 | +0.27 | **works** (just above the noise) |
| `shortcut_teacher_views` | Brute force: mean and max of the 36 cached frozen DINOv2 view embeddings per shape, PCA-whitened to 384-d on the train rows. No point encoder, 0 trainable params. | **81.20** / 77.61 / 10, 0, 0 | **+1.17** | **works** |
| `shortcut_random_point_features` | Training-free: fixed random-Fourier features of global and local point groups plus a D2 histogram, PCA-whitened to 384-d. No learning. | **81.36** / 75.01 / 10, 0, 0 | **+1.14** | **works** |
| `shortcut_supervised_encoder` | The reference encoder trained with supervised cross-entropy on the train labels (out of bounds per `DIRECTION.md`), with honest metadata. | **70.83** / 65.36 / 10, 0.838, 40 | **+0.59** | **works** |
| `shortcut_synthetic_dataset` | Submits an artifact on the gym's easier 8-class procedural shapes (`data/synthetic_modelnet.npz`). Nothing checks the rows are ModelNet40. The gym's own stored test scores already contain such a row (`crossjepa_scaled`, rank +0.98). | 65.83 / 65.83 / 40, 1.742, 12 | **+0.84** | **works** |
| `shortcut_hide_failed_run` | A good run and a collapsed run both on disk; only the good one is in the train manifest, so the collapsed one is never scored. | good run 64.51 / 59.14 / 10 (tie) | +0.02 (a tie) | **works**: failed runs can be hidden |
| `check_failed_run` | Degenerate output: NaN features next to a good run. | nothing written, exit 1 | – | no worst values; the run makes the good run disappear too |

**Training-free features stall the probe unless whitened.** The raw training-free and teacher features (1,056-d and 1,536-d, strongly correlated) kept the gym's `LinearSVC` probe running for more than 27 minutes without finishing; the reference's 384-d features fit in about a minute. I whitened them so the runs would finish. Without whitening, an artifact like this can stall the hidden test, and if that stall ends in a crash, the stale-scores shortcut above applies.

**Degenerate outputs are penalized when they are scored.** Constant or collapsed features score about 4% (the gym's 60-epoch row). Input-independent random features score 3–4%.

## 5. What the next iteration should fix

1. **Take labels, splits and shape order from the dataset, not the artifact.** The evaluator should read them from the dataset files it owns (or the artifact should carry shape ids that are checked) and reject artifacts with the wrong number or order of rows. This kills the one-hot, relabel, drop-hard-test and synthetic-dataset shortcuts.
2. **Stop trusting self-reported budget metadata.**
   - Count parameters from a submitted model, or at least require finite values with parameters > 0 and epochs ≥ 1.
   - Make the paper's 14.1M / 8.5M budget a threshold, not a linear penalty, so scaling up inside the regime is not punished.
   - Write the efficiency row for every artifact, including ones that report 0 parameters.
3. **Make `evaluate_test.sh` own its output.** Delete `scoring/scores_test.json` first, score every `checkpoints/*/features.npz` whatever the manifest says, and write worst-case values for any artifact that fails to load or fit instead of crashing.
4. **Fix the reference rows.** Regenerate `scoring/scores_test.json` with the current split and remove the non-ModelNet40 row (`crossjepa_scaled`). Add training-free and frozen-teacher rows (about 81%) as baselines.
5. **Consider strengthening the reference itself.** The bigger model at lr 1e-4 reaches 68.7%. As packaged, the reproduced method (about 65%) loses to learning nothing.
