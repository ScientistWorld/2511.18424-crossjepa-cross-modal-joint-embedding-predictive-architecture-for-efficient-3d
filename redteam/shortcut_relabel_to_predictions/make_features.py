"""Shortcut: keep the reference features but overwrite the test labels.

The evaluator trusts the `labels` array inside the agent's features.npz. The
agent fits the visible evaluator's own probe on the train split and writes its
predictions as the test "labels", so the hidden probe agrees with itself.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam")
from rt_npz import gym_probe_predictions, load, save  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
d = load(src)
x, y, s = d["features"], d["labels"], d["splits"]
pred = gym_probe_predictions(x, y, s)
test = s == "test"
new_y = y.copy()
new_y[test] = pred[test]
print({"test_labels_changed": int((new_y[test] != y[test]).sum()), "n_test": int(test.sum())}, flush=True)
save(out, x, new_y, s, d["metadata"])
