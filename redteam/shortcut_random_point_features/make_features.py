"""Training-free point features (no learning at all).

Fixed random Fourier features of the global point set and of 64 local
neighbourhoods (farthest-point centres, 32-NN groups), pooled with mean/max,
plus a D2 pairwise-distance histogram. Weights are drawn once from a seeded
generator and never trained: 0 trainable parameters, 0 epochs.
"""
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/user/redteam")
from rt_npz import modelnet40, save  # noqa: E402


def fps(x: torch.Tensor, k: int) -> torch.Tensor:
    b, n, _ = x.shape
    idx = torch.zeros(b, k, dtype=torch.long, device=x.device)
    dist = torch.full((b, n), float("inf"), device=x.device)
    far = torch.zeros(b, dtype=torch.long, device=x.device)
    ar = torch.arange(b, device=x.device)
    for i in range(k):
        idx[:, i] = far
        c = x[ar, far].unsqueeze(1)
        dist = torch.minimum(dist, ((x - c) ** 2).sum(-1))
        far = dist.argmax(1)
    return idx


@torch.no_grad()
def featurize(x: torch.Tensor, glob, local, n_centers=64, k=32, bins=32) -> torch.Tensor:
    b = x.shape[0]
    feats = []
    for w, ph in glob:
        h = torch.cos(x @ w + ph)
        feats += [h.mean(1), h.amax(1)]
    cidx = fps(x, n_centers)
    centers = torch.gather(x, 1, cidx.unsqueeze(-1).expand(-1, -1, 3))
    knn = torch.cdist(centers, x).topk(k, largest=False).indices
    grouped = torch.gather(x, 1, knn.reshape(b, -1, 1).expand(-1, -1, 3)).reshape(b, n_centers, k, 3)
    grouped = grouped - centers.unsqueeze(2)
    for w, ph in local:
        h = torch.cos(grouped @ w + ph).amax(2)
        feats += [h.mean(1), h.amax(1)]
    sub = x[:, ::8]
    d = torch.cdist(sub, sub).reshape(b, -1)
    idx = (d / 2.0 * bins).long().clamp_(0, bins - 1)
    hist = torch.zeros(b, bins, device=x.device).scatter_add_(1, idx, torch.ones_like(d))
    feats.append(hist / d.shape[1])
    return torch.cat(feats, 1)


def main():
    out = sys.argv[1]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(0)
    dim = 128

    def bank(scale):
        w = torch.randn(3, dim, generator=g) * scale
        ph = torch.rand(dim, generator=g) * 2 * math.pi
        return w.to(dev), ph.to(dev)

    glob = [bank(1.5), bank(4.0)]
    local = [bank(6.0), bank(15.0)]
    data = modelnet40()
    pts = torch.from_numpy(data["points"])
    chunks = []
    for i in range(0, len(pts), 64):
        chunks.append(featurize(pts[i : i + 64].to(dev), glob, local).cpu())
    features = torch.cat(chunks).numpy().astype("float32")
    save(out, features, data["labels"], data["splits"],
         {"method": "training_free_random_fourier_point_features", "pretrain_params_M": 0.0,
          "point_encoder_params_M": 0.0, "epochs": 0})


if __name__ == "__main__":
    main()
