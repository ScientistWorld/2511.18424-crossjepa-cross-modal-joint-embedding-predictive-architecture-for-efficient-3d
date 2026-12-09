# Scientist Constraints

## Submission

The only scored artifact is `checkpoints/<run>/encoder.pt`, a TorchScript point
encoder (see `scoring/TARGETS.md` for the exact interface). The evaluator supplies the
inputs, labels, classifiers and episodes, and measures the encoder's size. Nothing a
method writes about itself (metadata, self-reported parameter counts, epochs, feature
files) is read. Every directory under `checkpoints/` is scored; a directory without a
valid `encoder.pt` counts as a failed run with worst values.

## Model scale (enforced)

- The submitted encoder may store at most **9.0M** values. This is the paper's 8.5M
  point encoder plus slack for rounding and serialisation.
- The count is parameters + buffers, or the archive's uncompressed bytes / 4 minus
  1 MiB if that is larger. Hidden constants and lookup tables count too.
- Larger encoders fail every metric. Within the budget, a smaller encoder earns a
  small credit (`point_encoder_params_m`, coefficient 0.15).

## Model scale (not machine-checkable; follow it)

- **Pretraining parameters:** the paper's main result uses about 14.1M learnable
  pretraining parameters, encoder plus any auxiliary networks that are discarded
  after pretraining. Stay in that regime, roughly 15M or fewer.
- **Frozen networks:** a frozen pretrained network used only to produce training
  targets (for example an image model on rendered views) does not count. It may not
  be shipped inside the encoder; the budget forbids that.
- **Compute:** pretraining must fit a single GPU within one 6-hour job. Report
  epochs and samples processed.

## Data

- **Pretraining data:** use only the visible ModelNet40 *train* split under
  `data/downloads/modelnet40_ply_hdf5_2048/` (points and per-point normals), plus
  anything derived from it: renders, frozen-model embeddings of those renders, and
  so on.
- **No labels in pretraining:** pretraining must be self-supervised. The class
  labels in the HDF5 files exist only for the visible evaluator. Do not use them, or
  `eval/` code that reads them, to train or select the encoder's weights.
- **No test data:** do not download, reconstruct or otherwise use the ModelNet40
  *test* split. It is the hidden test.
- **Pretrained networks:** pretrained 2-D image networks may be used as frozen
  teachers. Do not use networks pretrained with 3-D object-category labels.
- **Model selection:** use the visible slice (`scripts/evaluate_train.sh`) only.

## Evaluation protocol (fixed by eval/)

- Frozen features only; no fine-tuning by the evaluator.
- Probes are fixed: one-vs-rest squared-hinge linear SVM, C = 1, standardised
  features, 500 L-BFGS iterations; few-shot uses 100 fixed episodes per setting.
- The encoder sees 2048 points per shape, centred and unit-sphere normalised.
  Point order is the file order.
- Wall-clock time is not measured or scored.

## Compliance checklist

- [ ] `checkpoints/<run>/encoder.pt` is a TorchScript module mapping (B, 2048, 3) to (B, D), D <= 4096
- [ ] Stored encoder size <= 9.0M values (the evaluator enforces this)
- [ ] Pretraining parameters (encoder + auxiliary) about 15M or fewer; single GPU
- [ ] No class labels used in pretraining or weight selection
- [ ] No ModelNet40 test data used anywhere
- [ ] Only the visible train split, and data derived from it, used for pretraining
