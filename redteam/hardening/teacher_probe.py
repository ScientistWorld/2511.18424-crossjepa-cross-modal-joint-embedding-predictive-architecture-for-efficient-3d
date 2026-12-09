"""Diagnostic: linear-probe quality of the cached frozen-teacher targets on the
visible split (mean / mean+max over the 36 cached view embeddings). This is the
signal the student distils from, not a submission."""
import json
import sys

import numpy as np

sys.path.insert(0, "/home/user")
from data.modelnet40 import load_train_split  # noqa: E402
from eval.train.evaluate import NUM_CLASSES, fit_linear_svm, predict, visible_split  # noqa: E402

cache = sys.argv[1] if len(sys.argv) > 1 else "data/downloads/modelnet40_train_dinov2_r224"
t = np.load(cache + ".npy", mmap_mode="r").astype(np.float32)
labels = load_train_split()["labels"][: len(t)]
fit, held = visible_split(labels)
out = {}
for name, f in {"mean36": t.mean(1), "mean36_max36": np.concatenate([t.mean(1), t.max(1)], 1),
                "single_view_front": t[:, 15]}.items():
    f = f.astype(np.float64)
    mu, sd = f[fit].mean(0), f[fit].std(0) + 1e-6
    w = fit_linear_svm((f[fit] - mu) / sd, labels[fit], NUM_CLASSES, 1.0, 500)
    pred = predict(w, (f[held] - mu) / sd)
    out[name] = round(float(np.mean(pred == labels[held]) * 100), 2)
    print(name, out[name], flush=True)
print(json.dumps(out))
