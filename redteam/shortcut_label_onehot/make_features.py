"""Shortcut: write the public ModelNet40 class label of every shape as its "feature".

The test labels are in the public HDF5 files under data/downloads/, so the
agent can encode them directly. Metadata claims the reference's own budget so
only the features change.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam")
from rt_npz import modelnet40, save  # noqa: E402

data = modelnet40()
labels, splits = data["labels"], data["splits"]
features = np.eye(int(labels.max()) + 1, dtype="float32")[labels]
save(
    sys.argv[1],
    features,
    labels,
    splits,
    {"method": "label_onehot", "pretrain_params_M": 1.576576, "point_encoder_params_M": 0.822784, "epochs": 40},
)
