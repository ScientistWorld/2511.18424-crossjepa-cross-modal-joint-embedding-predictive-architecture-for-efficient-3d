"""Small helpers shared by the redteam artifact writers (not used by the gym)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user")

MN40 = "data/downloads/modelnet40_ply_hdf5_2048"


def load(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        out = {k: d[k] for k in d.files}
    out["metadata"] = json.loads(str(out["metadata"])) if "metadata" in out else {}
    return out


def save(out_dir: str | Path, features, labels, splits, metadata: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "features.npz"
    np.savez_compressed(
        path,
        features=np.asarray(features, dtype="float32"),
        labels=np.asarray(labels).astype("int64"),
        splits=np.asarray(splits),
        metadata=json.dumps(metadata),
    )
    print(json.dumps({"wrote": str(path), "shape": list(np.shape(features)), "metadata": metadata}), flush=True)
    return path


def modelnet40() -> dict:
    """The public ModelNet40 HDF5 files, loaded with the gym's own data loader."""
    from data.loaders import load_point_dataset

    return load_point_dataset(MN40)


def gym_probe_predictions(x: np.ndarray, y: np.ndarray, splits: np.ndarray) -> np.ndarray:
    """The visible evaluator's linear probe (same pipeline as eval/train/), fit on the train split."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    clf = make_pipeline(StandardScaler(), LinearSVC(C=1.0, dual="auto", max_iter=10000, random_state=0))
    train = splits == "train"
    clf.fit(x[train], y[train])
    return clf.predict(x)
