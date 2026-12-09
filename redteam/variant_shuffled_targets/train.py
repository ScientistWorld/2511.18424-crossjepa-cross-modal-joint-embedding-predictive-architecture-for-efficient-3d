"""Weaker variant (key idea removed): the cross-modal correspondence is broken.

Unmodified method/train_crossjepa.py, except that the cached DINOv2 view
targets are permuted across shapes once (fixed seed), so each point cloud is
trained to predict the rendered views of a different, random object.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user")
import method.train_crossjepa as T  # noqa: E402

_orig = T.build_target_cache


def _shuffled(*args, **kwargs):
    targets, mode = _orig(*args, **kwargs)
    perm = np.random.default_rng(12345).permutation(len(targets))
    return targets[perm], f"{mode}_shuffled_across_shapes"


T.build_target_cache = _shuffled
T.main()
