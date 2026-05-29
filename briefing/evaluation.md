# Evaluation

## Metrics

- **Linear classification accuracy (%):** Train a linear classifier on frozen point features and report peak test accuracy. Higher is better.
- **Trainable pretraining parameters (M):** Count learnable parameters used during pretraining. Lower is better for the efficiency constraint.
- **Time to peak accuracy:** Wall-clock pretraining time required to reach the best reported linear-evaluation accuracy on the stated hardware. Lower is better.
- **Per-epoch time, batch size, and per-sample FLOPs:** Efficiency diagnostics for training-time variants. Lower time/FLOPs and higher feasible batch size are better when accuracy is maintained.

## Baselines and Targets

Main paper targets:

- ModelNet40 linear probing: 94.2% accuracy, 14.1M pretraining parameters, 06:12:51 GPU time to peak accuracy on a single NVIDIA RTX 4090.
- ScanObjectNN OBJ-BG linear probing: 88.30% accuracy using 2k input points.
- Efficient pretraining target: 14.1M total learnable parameters, including 8.5M in the point encoder.

Selected reference baselines from the ModelNet40 linear table include ReCon at 93.5% with 200.6M parameters and 12:08:55 GPU time, Point-JEPA at 93.6% with 46.0M parameters and 21:37:46 GPU time, and I2P-MAE at 92.9% with 167.2M parameters and 33:00:50 GPU time.

## Evaluation Protocol

Use the standard ModelNet40 and ScanObjectNN OBJ-BG classification benchmarks. Sample 2048 points per object and evaluate frozen point representations with a linear classifier. For ModelNet40, pool frozen encoder outputs using CLS, mean, and max features before the linear classifier, matching the reported protocol. Report both benefit metrics and efficiency constraints so a method cannot improve accuracy simply by using substantially more trainable parameters or longer pretraining.
