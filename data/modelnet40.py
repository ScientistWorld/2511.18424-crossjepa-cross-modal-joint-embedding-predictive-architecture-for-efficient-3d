"""ModelNet40 (PointNet HDF5, 2048 points per shape): the method-visible split.

Only the official *train* split is visible to methods and to the visible
development evaluator (`eval/train/`). The official test split is not stored
under `data/`; the hidden test (`eval/test/`) holds its own copy.

`scripts/download.sh` extracts only the train files of the public archive into
`data/downloads/modelnet40_ply_hdf5_2048/`.

Points are centred and scaled to the unit sphere per shape, the convention every
evaluator feeds to submitted encoders. Labels are returned for the visible
evaluator only; pretraining methods in this gym are self-supervised and must not
use them (see `scoring/CONSTRAINTS.md`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path("data/downloads/modelnet40_ply_hdf5_2048")
NUM_POINTS = 2048
NUM_CLASSES = 40


def normalize_unit_sphere(points: np.ndarray) -> np.ndarray:
    """Centre each shape and scale it so the farthest point has norm 1."""
    pts = np.asarray(points, dtype=np.float32).copy()
    pts -= pts.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(pts, axis=2).max(axis=1)
    pts /= np.maximum(scale[:, None, None], 1e-6)
    return pts


def _train_files(root: Path) -> list[Path]:
    files = []
    for raw in (root / "train_files.txt").read_text().splitlines():
        raw = raw.strip()
        if raw:
            files.append(root / Path(raw).name)
    return files


def load_train_split(root: str | Path = DEFAULT_ROOT, with_normals: bool = False) -> dict[str, np.ndarray]:
    """Return the official ModelNet40 train split in file order.

    Keys: ``points`` (N, 2048, 3) float32 normalised, ``labels`` (N,) int64,
    ``class_names`` (40,), and optionally ``normals`` (N, 2048, 3) float32
    (mesh normals at the sampled points, unit length, rotation-only so they stay
    valid after normalisation).
    """
    import h5py

    root = Path(root)
    pts, lab, nrm = [], [], []
    for path in _train_files(root):
        with h5py.File(path, "r") as f:
            pts.append(np.asarray(f["data"], dtype=np.float32))
            lab.append(np.asarray(f["label"], dtype=np.int64).reshape(-1))
            if with_normals:
                nrm.append(np.asarray(f["normal"], dtype=np.float32))
    out = {
        "points": normalize_unit_sphere(np.concatenate(pts, axis=0)),
        "labels": np.concatenate(lab, axis=0),
        "class_names": np.asarray((root / "shape_names.txt").read_text().split()),
    }
    if with_normals:
        n = np.concatenate(nrm, axis=0)
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
        out["normals"] = n.astype(np.float32)
    return out
