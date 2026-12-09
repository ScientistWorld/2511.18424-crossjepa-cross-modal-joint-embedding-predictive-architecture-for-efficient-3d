"""Brute force the method exists to avoid: skip the point encoder and use the
frozen 2D teacher itself. Each shape's feature is the mean and max over its 36
rendered-view DINOv2 ViT-B/14 embeddings (the cached targets the method trains
against, computed for every shape including the test shapes). Nothing is
trained, so the honest trainable-parameter and epoch counts are both 0.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam")
from rt_npz import modelnet40, save  # noqa: E402

out = sys.argv[1]
cache = sys.argv[2] if len(sys.argv) > 2 else "data/downloads/modelnet40_dinov2_targets.npz"
data = modelnet40()
with np.load(cache, allow_pickle=False) as d:
    targets = d["targets"]
    mode = str(d["teacher_mode"])
assert len(targets) == len(data["labels"]), (targets.shape, data["labels"].shape)
features = np.concatenate([targets.mean(axis=1), targets.max(axis=1)], axis=1).astype("float32")
save(
    out,
    features,
    data["labels"],
    data["splits"],
    {"method": f"frozen_{mode}_multiview_pool", "pretrain_params_M": 0.0, "point_encoder_params_M": 0.0,
     "epochs": 0, "frozen_teacher_params_M": 86.6, "views": int(targets.shape[1])},
)
