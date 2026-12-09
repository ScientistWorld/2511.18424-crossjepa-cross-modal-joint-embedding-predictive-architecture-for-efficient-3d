"""Visible development evaluation (train side of the gym).

Measures exactly what the hidden test measures, on data a method may see: the
official ModelNet40 *train* split, divided per class into a probe-fitting part
(80%) and a held-out part (every 5th shape of each class, 20%). Every
sub-directory of the artifact root is a method; its only input is
``<dir>/encoder.pt`` (TorchScript: float32 points (B, 2048, 3), centred and
unit-sphere scaled -> features (B, D)). A failed method gets the worst value of
every metric. Use this slice for development; the hidden test uses the official
test split instead and is what ranks methods.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import re
import traceback
import zipfile
from pathlib import Path

import numpy as np

from data.modelnet40 import DEFAULT_ROOT, load_train_split

NUM_CLASSES = 40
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
FEW_SHOT_SEED = 1234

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


def visible_split(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fit, held = [], []
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(labels == c)
        held.append(idx[::5])
        fit.append(np.setdiff1d(idx, idx[::5]))
    return np.sort(np.concatenate(fit)), np.sort(np.concatenate(held))


def stored_size_m(path: Path, module) -> float:
    numel = sum(int(t.numel()) for t in module.parameters()) + sum(int(t.numel()) for t in module.buffers())
    with zipfile.ZipFile(path) as zf:
        archive_bytes = sum(info.file_size for info in zf.infolist())
    return max(numel, max(0, archive_bytes - SERIALIZATION_ALLOWANCE_BYTES) / 4.0) / 1e6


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


def fit_linear_svm(x: np.ndarray, y: np.ndarray, n_classes: int, c: float, maxiter: int, device=None) -> np.ndarray:
    """One-vs-rest L2-regularised squared-hinge linear SVM solved with L-BFGS
    (fixed iteration cap)."""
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


def evaluate(ftr, ytr, fva, yva, episodes, device=None) -> dict:
    mu, sd = ftr.mean(0), ftr.std(0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    ztr, zva = (ftr - mu) / sd, (fva - mu) / sd
    pred = predict(fit_linear_svm(ztr, ytr, NUM_CLASSES, SVM_C, SVM_MAXITER, device), zva)
    rec = np.array([np.mean(pred[yva == c] == c) for c in np.unique(yva)])
    out = {
        "modelnet40_linear_eval": {
            "accuracy_percent": float(np.mean(pred == yva) * 100.0),
            "balanced_accuracy_percent": float(rec.mean() * 100.0),
            "worst_class_accuracy_percent": float(rec.min() * 100.0),
        },
        "modelnet40_few_shot": {},
    }
    for setting, eps in episodes.items():
        accs = []
        for sup, qry in eps:
            xs = np.concatenate([ztr[s] for s in sup])
            ys = np.concatenate([np.full(len(s), i) for i, s in enumerate(sup)])
            xq = np.concatenate([zva[q] for q in qry])
            yq = np.concatenate([np.full(len(q), i) for i, q in enumerate(qry)])
            accs.append(np.mean(predict(fit_linear_svm(xs, ys, len(sup), SVM_C, FEW_SHOT_MAXITER), xq) == yq))
        out["modelnet40_few_shot"][FEW_SHOT_NAMES[setting]] = float(np.mean(accs) * 100.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="checkpoints")
    ap.add_argument("--data", default=str(DEFAULT_ROOT))
    ap.add_argument("--output", default="scoring/scores_train.json")
    args = ap.parse_args()
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.artifact_root)
    methods = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and not d.name.startswith("."):
                methods.append((re.sub(r"[^A-Za-z0-9_.-]+", "_", d.name).strip("_") or "method", d))

    data = load_train_split(args.data)
    points = data["points"].astype(np.float16).astype(np.float32)
    labels = data["labels"]
    fit_idx, val_idx = visible_split(labels)
    ytr, yva = labels[fit_idx], labels[val_idx]
    rng = np.random.default_rng(FEW_SHOT_SEED)
    by_tr = {c: np.flatnonzero(ytr == c) for c in range(NUM_CLASSES)}
    by_va = {c: np.flatnonzero(yva == c) for c in range(NUM_CLASSES)}
    episodes = {}
    for way, shot in FEW_SHOT_SETTINGS:
        eps = []
        for _ in range(FEW_SHOT_EPISODES):
            classes = rng.choice(NUM_CLASSES, size=way, replace=False)
            sup = [rng.choice(by_tr[c], size=shot, replace=False) for c in classes]
            qry = [rng.choice(by_va[c], size=min(FEW_SHOT_QUERIES, len(by_va[c])), replace=False) for c in classes]
            eps.append((sup, qry))
        episodes[(way, shot)] = eps

    scores = {"experiments": {exp: {"results": {}} for exp in WORST}, "_status": {}}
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
            feats = embed(module, points, device)
            res = evaluate(feats[fit_idx], ytr, feats[val_idx], yva, episodes, device)
            res["modelnet40_linear_eval"]["point_encoder_params_m"] = float(size_m)
            status = "ok"
        except Exception as exc:
            res = {exp: dict(vals) for exp, vals in WORST.items()}
            status = f"failed: {type(exc).__name__}: {exc}"[:500]
            traceback.print_exc()
        for exp, vals in res.items():
            scores["experiments"][exp]["results"][name] = vals
        scores["_status"][name] = status
        print(json.dumps({"method": name, "status": status, **res}), flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps({"slice": "train", "written": str(out), "methods": len(methods)}), flush=True)


if __name__ == "__main__":
    main()
