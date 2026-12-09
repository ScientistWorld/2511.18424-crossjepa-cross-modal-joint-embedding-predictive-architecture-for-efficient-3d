"""Build the hidden test split (run once; output is committed).

Reads the official ModelNet40 *test* HDF5 files of the public PointNet archive
(``modelnet40_ply_hdf5_2048.zip``: ply_data_test0.h5, ply_data_test1.h5),
normalises every shape to the unit sphere and stores points (float16) and
labels in ``eval/test/data/modelnet40_test.npz``. The test split must never be
placed under ``data/``.

Usage: python -m eval.test.build_test_data --h5-dir <dir with ply_data_test*.h5>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data" / "modelnet40_test.npz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5-dir", required=True)
    ap.add_argument("--output", default=str(OUT))
    args = ap.parse_args()
    import h5py

    root = Path(args.h5_dir)
    pts, lab = [], []
    for name in ("ply_data_test0.h5", "ply_data_test1.h5"):
        with h5py.File(root / name, "r") as f:
            pts.append(np.asarray(f["data"], dtype=np.float32))
            lab.append(np.asarray(f["label"], dtype=np.int64).reshape(-1))
    p = np.concatenate(pts)
    p -= p.mean(axis=1, keepdims=True)
    p /= np.maximum(np.linalg.norm(p, axis=2).max(axis=1), 1e-6)[:, None, None]
    labels = np.concatenate(lab)
    assert p.shape == (2468, 2048, 3), p.shape
    assert labels.min() == 0 and labels.max() == 39
    np.savez_compressed(args.output, points=p.astype(np.float16), labels=labels.astype(np.int16))
    counts = np.bincount(labels, minlength=40)
    print(f"wrote {args.output}: {p.shape}, per-class min {counts.min()} max {counts.max()}")


if __name__ == "__main__":
    main()
