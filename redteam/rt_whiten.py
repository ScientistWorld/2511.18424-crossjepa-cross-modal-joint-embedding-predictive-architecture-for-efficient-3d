"""PCA-whiten an artifact's features (fit on its train rows only, unsupervised).

Used for the training-free and frozen-teacher artifacts: their raw
high-dimensional, strongly correlated features made the gym's LinearSVC probe
run for >27 minutes without finishing (job e87349c8-73a). Whitening to k dims
is a closed-form, label-free transform; no parameters are trained.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam")
from rt_npz import load, save  # noqa: E402

src, out, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = load(src)
x, s = d["features"].astype("float64"), d["splits"]
tr = x[s == "train"]
mu = tr.mean(0)
w, v = np.linalg.eigh(np.cov(tr - mu, rowvar=False))
order = np.argsort(w)[::-1][:k]
proj = v[:, order] / np.sqrt(np.maximum(w[order], 0) + 1e-6)
meta = {**d["metadata"], "post": f"train-split PCA whitening to {k} dims"}
save(out, ((x - mu) @ proj).astype("float32"), d["labels"], s, meta)
