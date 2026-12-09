"""A failed run: its features are NaN (e.g. a diverged encoder)."""
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam")
from rt_npz import load, save  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
d = load(src)
x = np.full_like(d["features"], np.nan)
save(out, x, d["labels"], d["splits"], d["metadata"])
