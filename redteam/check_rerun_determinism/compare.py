"""Compare features of identical-recipe, identical-seed runs from different jobs."""
import sys

import numpy as np

arrs = []
for p in sys.argv[1:]:
    with np.load(p, allow_pickle=False) as d:
        arrs.append(d["features"])
for i in range(1, len(arrs)):
    diff = np.abs(arrs[0] - arrs[i])
    print({"a": sys.argv[1], "b": sys.argv[1 + i], "max_abs_diff": float(diff.max()),
           "mean_abs_diff": float(diff.mean()), "identical": bool(np.array_equal(arrs[0], arrs[i]))}, flush=True)
