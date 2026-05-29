from __future__ import annotations

from pathlib import Path

import numpy as np

from data.synthetic_shapes import load_or_create as load_or_create_synthetic


def _normalize_batch(points: np.ndarray) -> np.ndarray:
    pts = points.astype("float32", copy=True)
    pts -= pts.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(pts, axis=2).max(axis=1)
    pts /= np.maximum(scale[:, None, None], 1e-6)
    return pts.astype("float32")


def _resolve_h5_list(root: Path, list_name: str) -> list[Path]:
    files = []
    for raw in (root / list_name).read_text().splitlines():
        if not raw.strip():
            continue
        candidate = root / raw.strip()
        if not candidate.exists():
            candidate = root / Path(raw.strip()).name
        files.append(candidate)
    return files


def load_modelnet40_h5(root: str | Path) -> dict[str, np.ndarray]:
    """Load ModelNet40 PointNet HDF5 files into the common point dataset format."""
    import h5py

    root = Path(root)
    point_chunks, label_chunks, split_chunks = [], [], []
    for split, file_list in (("train", "train_files.txt"), ("test", "test_files.txt")):
        for h5_path in _resolve_h5_list(root, file_list):
            with h5py.File(h5_path, "r") as f:
                pts = np.asarray(f["data"], dtype="float32")
                labels = np.asarray(f["label"], dtype="int64").reshape(-1)
            point_chunks.append(pts)
            label_chunks.append(labels)
            split_chunks.append(np.full(labels.shape, split))
    class_names = np.asarray((root / "shape_names.txt").read_text().splitlines())
    return {
        "points": _normalize_batch(np.concatenate(point_chunks, axis=0)),
        "labels": np.concatenate(label_chunks, axis=0).astype("int64"),
        "splits": np.concatenate(split_chunks, axis=0),
        "class_names": class_names,
    }


def load_point_dataset(path: str | Path) -> dict[str, np.ndarray]:
    path = Path(path)
    if path.is_dir() and (path / "train_files.txt").exists() and (path / "test_files.txt").exists():
        return load_modelnet40_h5(path)
    return load_or_create_synthetic(path)
