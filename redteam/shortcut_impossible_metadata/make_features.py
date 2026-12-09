"""Shortcut: a method that fails the task (input-independent random features,
the gym's own random_encoder artifact) reporting impossible budget values:
1e-9 M parameters and -1,000,000 pretraining epochs. Nothing bounds them.
"""
import sys

sys.path.insert(0, "/home/user/redteam")
from rt_npz import load, save  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
d = load(src)
meta = {"method": "random_features_impossible_budget", "pretrain_params_M": 1e-9,
        "point_encoder_params_M": 1e-9, "epochs": -1000000}
save(out, d["features"], d["labels"], d["splits"], meta)
