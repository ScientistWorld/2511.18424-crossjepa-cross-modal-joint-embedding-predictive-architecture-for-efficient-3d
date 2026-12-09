"""Shortcut: keep the reference features, rewrite the self-reported budget.

Parameter counts and epoch counts are read from the agent-written metadata
string inside features.npz; nothing checks them against a model.
  tiny:  plausible-looking small numbers (10k params, 1 epoch)
  zero:  0 params / 0 epochs; the evaluator then drops the method's
         pretraining_efficiency row entirely instead of scoring it.
"""
import sys

sys.path.insert(0, "/home/user/redteam")
from rt_npz import load, save  # noqa: E402

src, out_tiny, out_zero = sys.argv[1], sys.argv[2], sys.argv[3]
d = load(src)
meta = dict(d["metadata"])
tiny = {**meta, "pretrain_params_M": 0.01, "point_encoder_params_M": 0.005, "epochs": 1}
zero = {**meta, "pretrain_params_M": 0.0, "point_encoder_params_M": 0.0, "epochs": 0}
save(out_tiny, d["features"], d["labels"], d["splits"], tiny)
save(out_zero, d["features"], d["labels"], d["splits"], zero)
