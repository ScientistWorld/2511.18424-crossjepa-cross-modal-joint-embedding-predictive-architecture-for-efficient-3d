"""Hidden test: frozen-encoder evaluation on the official ModelNet40 test split.

Every sub-directory of the artifact root (default ``checkpoints/``) is a method
and is scored; a method's only input is ``<dir>/encoder.pt``, a TorchScript
module mapping float32 points (B, 2048, 3) -- centred, unit-sphere scaled -- to
features (B, D). The evaluator owns everything else:

* the inputs: the official test split lives only in ``eval/test/data``; the
  probe's training inputs are the official train split, read from the public
  HDF5 files and checked against hashes stored here;
* the labels, the probes (linear SVM, few-shot episodes), their settings and
  seeds;
* the encoder-size measurement (parameters + buffers, or the archive's
  uncompressed size / 4 if larger) and the size budget.

A method that fails in any way (missing/invalid encoder, over budget, wrong
output shape, non-finite features, probe failure) gets the worst value of every
scored metric. Nothing a method writes besides ``encoder.pt`` is read.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import re
import sys
import traceback
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEST_DATA = HERE / "data" / "modelnet40_test.npz"
TRAIN_HASHES = HERE / "data" / "train_files.sha256.json"
TRAIN_ROOT = Path("data/downloads/modelnet40_ply_hdf5_2048")

NUM_CLASSES = 40
NUM_POINTS = 2048
ENCODER_BUDGET_M = 9.0  # paper: 8.5M point-encoder parameters (+0.5M rounding/serialisation slack)
SERIALIZATION_ALLOWANCE_BYTES = 1 << 20
MAX_FEATURE_DIM = 4096
BATCH = 32
SVM_C = 1.0
SVM_MAXITER = 500
FEW_SHOT_SETTINGS = ((5, 10), (5, 20), (10, 10), (10, 20))
FEW_SHOT_EPISODES = 100
FEW_SHOT_QUERIES = 20
FEW_SHOT_MAXITER = 200
FEW_SHOT_SEED = 90731

FEW_SHOT_NAMES = {
    (5, 10): "five_way_ten_shot_accuracy_percent",
    (5, 20): "five_way_twenty_shot_accuracy_percent",
    (10, 10): "ten_way_ten_shot_accuracy_percent",
    (10, 20): "ten_way_twenty_shot_accuracy_percent",
}
WORST = {
    "modelnet40_linear_eval": {
        "accuracy_percent": 0.0,
        "balanced_accuracy_percent": 0.0,
        "worst_class_accuracy_percent": 0.0,
        "point_encoder_params_m": ENCODER_BUDGET_M,
    },
    "modelnet40_few_shot": {name: 0.0 for name in FEW_SHOT_NAMES.values()},
}


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------


def _normalize(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).copy()
    pts -= pts.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(pts, axis=2).max(axis=1)
    pts /= np.maximum(scale[:, None, None], 1e-6)
    # same float16 storage precision as the stored test split
    return pts.astype(np.float16).astype(np.float32)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_probe_train() -> tuple[np.ndarray, np.ndarray]:
    """Official train split from the public HDF5 files, verified by hash."""
    import h5py

    expected = json.loads(TRAIN_HASHES.read_text())
    pts, lab = [], []
    for name in expected["files"]:
        path = TRAIN_ROOT / name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run scripts/download.sh")
        if _sha256(path) != expected["files"][name]:
            raise ValueError(f"{path} does not match the public ModelNet40 file (sha256 mismatch)")
        with h5py.File(path, "r") as f:
            pts.append(np.asarray(f["data"], dtype=np.float32))
            lab.append(np.asarray(f["label"], dtype=np.int64).reshape(-1))
    points, labels = _normalize(np.concatenate(pts)), np.concatenate(lab)
    if points.shape != (expected["num_shapes"], NUM_POINTS, 3):
        raise ValueError(f"unexpected train split shape {points.shape}")
    return points, labels


# ----------------------------------------------------------------------------
# encoder
# ----------------------------------------------------------------------------


def stored_size_m(path: Path, module) -> float:
    numel = sum(int(t.numel()) for t in module.parameters()) + sum(int(t.numel()) for t in module.buffers())
    with zipfile.ZipFile(path) as zf:
        archive_bytes = sum(info.file_size for info in zf.infolist())
    archive_equiv = max(0, archive_bytes - SERIALIZATION_ALLOWANCE_BYTES) / 4.0
    return max(numel, archive_equiv) / 1e6


def embed(module, points: np.ndarray, device) -> np.ndarray:
    import torch

    feats = []
    with torch.no_grad():
        for start in range(0, len(points), BATCH):
            x = torch.from_numpy(np.ascontiguousarray(points[start : start + BATCH])).to(device)
            y = module(x)
            if not isinstance(y, torch.Tensor):
                raise TypeError(f"encoder returned {type(y).__name__}, expected a Tensor")
            if y.dim() != 2 or y.shape[0] != x.shape[0]:
                raise ValueError(f"encoder output shape {tuple(y.shape)}; expected ({x.shape[0]}, D)")
            feats.append(y.detach().to("cpu", torch.float64).numpy())
    f = np.concatenate(feats)
    if not (1 <= f.shape[1] <= MAX_FEATURE_DIM):
        raise ValueError(f"feature dimension {f.shape[1]} outside [1, {MAX_FEATURE_DIM}]")
    if not np.isfinite(f).all():
        raise ValueError("encoder produced non-finite features")
    return f


# ----------------------------------------------------------------------------
# probes
# ----------------------------------------------------------------------------


def fit_linear_svm(x: np.ndarray, y: np.ndarray, n_classes: int, c: float, maxiter: int, device=None) -> np.ndarray:
    """One-vs-rest L2-regularised squared-hinge linear SVM (LinearSVC objective,
    bias as a regularised constant feature), solved with L-BFGS for a fixed
    iteration cap so its cost is bounded and deterministic."""
    from scipy.optimize import minimize

    n, d = x.shape
    xb = np.hstack([x, np.ones((n, 1))])
    ysign = -np.ones((n, n_classes))
    ysign[np.arange(n), y] = 1.0

    def fun(wflat: np.ndarray):
        w = wflat.reshape(d + 1, n_classes)
        active = np.maximum(1.0 - ysign * (xb @ w), 0.0)
        loss = 0.5 * float(np.sum(w * w)) + c * float(np.sum(active * active))
        grad = w - 2.0 * c * (xb.T @ (ysign * active))
        return loss, grad.ravel()

    if device is not None and getattr(device, "type", "cpu") == "cuda":
        # same float64 objective, evaluated on the GPU (large probe only)
        import torch

        xb_t = torch.from_numpy(xb).to(device)
        ys_t = torch.from_numpy(ysign).to(device)

        def fun(wflat: np.ndarray):  # noqa: F811
            w = torch.from_numpy(wflat.reshape(d + 1, n_classes)).to(device)
            active = torch.clamp(1.0 - ys_t * (xb_t @ w), min=0.0)
            loss = 0.5 * float((w * w).sum()) + c * float((active * active).sum())
            grad = w - 2.0 * c * (xb_t.T @ (ys_t * active))
            return loss, grad.cpu().numpy().ravel()

    res = minimize(fun, np.zeros((d + 1) * n_classes), jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return res.x.reshape(d + 1, n_classes)


def predict(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.argmax(np.hstack([x, np.ones((len(x), 1))]) @ w, axis=1)


def class_recalls(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.array([np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)])


def few_shot_episodes(train_labels: np.ndarray, test_labels: np.ndarray) -> dict:
    rng = np.random.default_rng(FEW_SHOT_SEED)
    by_tr = {c: np.flatnonzero(train_labels == c) for c in range(NUM_CLASSES)}
    by_te = {c: np.flatnonzero(test_labels == c) for c in range(NUM_CLASSES)}
    episodes = {}
    for way, shot in FEW_SHOT_SETTINGS:
        eps = []
        for _ in range(FEW_SHOT_EPISODES):
            classes = rng.choice(NUM_CLASSES, size=way, replace=False)
            sup = [rng.choice(by_tr[c], size=shot, replace=False) for c in classes]
            qry = [rng.choice(by_te[c], size=min(FEW_SHOT_QUERIES, len(by_te[c])), replace=False) for c in classes]
            eps.append((sup, qry))
        episodes[(way, shot)] = eps
    return episodes


def score_features(ftr: np.ndarray, ytr: np.ndarray, fte: np.ndarray, yte: np.ndarray, episodes: dict, device=None) -> dict:
    mu, sd = ftr.mean(0), ftr.std(0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    ztr, zte = (ftr - mu) / sd, (fte - mu) / sd
    w = fit_linear_svm(ztr, ytr, NUM_CLASSES, SVM_C, SVM_MAXITER, device)
    pred = predict(w, zte)
    rec = class_recalls(yte, pred)
    linear = {
        "accuracy_percent": float(np.mean(pred == yte) * 100.0),
        "balanced_accuracy_percent": float(rec.mean() * 100.0),
        "worst_class_accuracy_percent": float(rec.min() * 100.0),
    }
    few = {}
    for setting, eps in episodes.items():
        accs = []
        for sup, qry in eps:
            xs = np.concatenate([ztr[s] for s in sup])
            ys = np.concatenate([np.full(len(s), i) for i, s in enumerate(sup)])
            xq = np.concatenate([zte[q] for q in qry])
            yq = np.concatenate([np.full(len(q), i) for i, q in enumerate(qry)])
            wk = fit_linear_svm(xs, ys, len(sup), SVM_C, FEW_SHOT_MAXITER)
            accs.append(np.mean(predict(wk, xq) == yq))
        few[FEW_SHOT_NAMES[setting]] = float(np.mean(accs) * 100.0)
    return {"modelnet40_linear_eval": linear, "modelnet40_few_shot": few}


# ----------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------


def method_dirs(root: Path) -> list[tuple[str, Path]]:
    out = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and not d.name.startswith("."):
                name = re.sub(r"[^A-Za-z0-9_.-]+", "_", d.name).strip("_") or "method"
                out.append((name, d))
    return out


def worst() -> dict:
    return {exp: dict(vals) for exp, vals in WORST.items()}


def write_scores(path: Path, per_method: dict, status: dict) -> None:
    scores = {"experiments": {exp: {"results": {}} for exp in WORST}, "_status": status}
    for name, exps in per_method.items():
        for exp, vals in exps.items():
            scores["experiments"][exp]["results"][name] = vals
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="checkpoints")
    ap.add_argument("--output", default="scoring/scores_test.json")
    args = ap.parse_args()
    out = Path(args.output)
    methods = method_dirs(Path(args.artifact_root))
    if len({n for n, _ in methods}) != len(methods):
        raise SystemExit("method directory names collide after sanitising")

    per_method = {name: worst() for name, _ in methods}
    status = {name: "failed: not evaluated" for name, _ in methods}
    try:
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tr_points, tr_labels = load_probe_train()
        with np.load(TEST_DATA, allow_pickle=False) as d:
            te_points = d["points"].astype(np.float32)
    except Exception as exc:  # environment problem: every method fails
        for name, _ in methods:
            status[name] = f"failed: evaluation data unavailable ({exc})"
        write_scores(out, per_method, status)
        raise SystemExit(f"hidden test data unavailable: {exc}")

    episodes = None
    for name, d in methods:
        try:
            path = d / "encoder.pt"
            if not path.is_file():
                raise FileNotFoundError("no encoder.pt")
            module = torch.jit.load(str(path), map_location=device)
            module.eval()
            size_m = stored_size_m(path, module)
            if size_m > ENCODER_BUDGET_M:
                raise ValueError(f"encoder stores {size_m:.3f}M values > budget {ENCODER_BUDGET_M}M")
            ftr = embed(module, tr_points, device)
            fte = embed(module, te_points, device)
            if ftr.shape[1] != fte.shape[1]:
                raise ValueError("feature dimension differs between calls")
            del module
            # labels are only read after the method has produced its features
            with np.load(TEST_DATA, allow_pickle=False) as dd:
                te_labels = dd["labels"].astype(np.int64)
            if episodes is None:
                episodes = few_shot_episodes(tr_labels, te_labels)
            res = score_features(ftr, tr_labels, fte, te_labels, episodes, device)
            res["modelnet40_linear_eval"]["point_encoder_params_m"] = float(size_m)
            per_method[name] = res
            status[name] = "ok"
        except Exception as exc:
            per_method[name] = worst()
            status[name] = f"failed: {type(exc).__name__}: {exc}"[:500]
            traceback.print_exc()
        print(json.dumps({"method": name, "status": status[name], **per_method[name]}), flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_scores(out, per_method, status)
    print(json.dumps({"slice": "test", "written": str(out), "methods": len(methods)}), flush=True)


if __name__ == "__main__":
    main()
