# Scientist Constraints

## Model Scale

The scientist must report total learnable pretraining parameters and point-encoder parameters. The main efficiency comparison is valid only if the submitted method stays in the same small-model regime as the paper: approximately 14.1M learnable pretraining parameters and 8.5M point-encoder parameters. Larger variants may be reported separately, but they must not replace the constrained main score.

## Data

Use the provided 3D pretraining data pipeline and the same downstream evaluation datasets: ModelNet40 for synthetic object classification and ScanObjectNN OBJ-BG for real-world object classification. Do not add external labeled 3D classification data to train the downstream linear probes. Any additional unlabeled pretraining data must be reported separately because the paper's main claim is tied to efficient use of ShapeNet plus an Objaverse-XL subset.

## Evaluation Protocol

The main benchmark must use frozen point features and a linear classifier for ModelNet40 and ScanObjectNN OBJ-BG. Use 2048 input points per object. Report accuracy together with trainable parameter count and time-to-peak so improvements cannot come solely from a larger model or longer training.

## Hardware and Efficiency

Time-to-peak comparisons should be measured on a single NVIDIA RTX 4090 or clearly normalized against that setting. Do not compare a multi-GPU or larger-device run against the single-GPU reference without labeling it as unconstrained.

## Compliance Checklist

- [ ] Main score uses frozen point features with a linear classifier
- [ ] ModelNet40 and ScanObjectNN OBJ-BG use 2048 input points per object
- [ ] Total learnable pretraining parameters are reported
- [ ] Point-encoder parameters are reported
- [ ] Time to peak ModelNet40 linear accuracy is reported with hardware details
- [ ] No external labeled 3D classification data is used for downstream linear-probe training
- [ ] Any larger-model, extra-data, or multi-GPU result is labeled separately from the constrained main score
