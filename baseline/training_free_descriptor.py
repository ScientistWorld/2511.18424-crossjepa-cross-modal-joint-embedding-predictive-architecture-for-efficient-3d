"""Training-free point descriptor baseline (no learning, no image teacher).

Fixed random-Fourier features of the whole point set and of 64 local
neighbourhoods (farthest-point centres, 32-NN groups), pooled with mean/max,
plus a D2 pairwise-distance histogram (1056-d), PCA-whitened to 384-d with
statistics of the unlabeled visible train shapes. This is the strongest
"learn nothing" descriptor the redteam found (81.4% under the old evaluator);
the gym's reference must clearly beat it.

Exports ``<output>/encoder.pt`` in the gym's submission format.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch import nn

from data.modelnet40 import load_train_split


def fps(x: torch.Tensor, k: int) -> torch.Tensor:
    b = x.shape[0]
    n = x.shape[1]
    idx = torch.zeros([b, k], dtype=torch.long, device=x.device)
    dist = torch.full([b, n], 1e10, dtype=x.dtype, device=x.device)
    far = torch.zeros([b], dtype=torch.long, device=x.device)
    ar = torch.arange(b, device=x.device)
    for i in range(k):
        idx[:, i] = far
        c = x[ar, far].unsqueeze(1)
        dist = torch.minimum(dist, ((x - c) ** 2).sum(-1))
        far = torch.argmax(dist, dim=1)
    return idx


class Descriptor(nn.Module):
    def __init__(self, gw: torch.Tensor, gph: torch.Tensor, lw: torch.Tensor, lph: torch.Tensor,
                 mean: torch.Tensor, proj: torch.Tensor, n_centers: int = 64, k: int = 32, bins: int = 32):
        super().__init__()
        self.register_buffer("gw", gw)
        self.register_buffer("gph", gph)
        self.register_buffer("lw", lw)
        self.register_buffer("lph", lph)
        self.register_buffer("mean", mean)
        self.register_buffer("proj", proj)
        self.n_centers = n_centers
        self.k = k
        self.bins = bins

    def raw(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        b = x.shape[0]
        feats: List[torch.Tensor] = []
        for i in range(self.gw.shape[0]):
            h = torch.cos(x @ self.gw[i] + self.gph[i])
            feats.append(h.mean(dim=1))
            feats.append(h.amax(dim=1))
        cidx = fps(x, self.n_centers)
        centres = torch.gather(x, 1, cidx.unsqueeze(-1).expand(-1, -1, 3))
        knn = torch.topk(torch.cdist(centres, x), self.k, dim=-1, largest=False)[1]
        grouped = torch.gather(x, 1, knn.reshape(b, -1, 1).expand(-1, -1, 3)).reshape(b, self.n_centers, self.k, 3)
        grouped = grouped - centres.unsqueeze(2)
        for i in range(self.lw.shape[0]):
            h = torch.cos(grouped @ self.lw[i] + self.lph[i]).amax(dim=2)
            feats.append(h.mean(dim=1))
            feats.append(h.amax(dim=1))
        sub = x[:, ::8]
        d = torch.cdist(sub, sub).reshape(b, -1)
        idx = torch.clamp((d / 2.0 * self.bins).long(), 0, self.bins - 1)
        hist = torch.zeros([b, self.bins], dtype=x.dtype, device=x.device).scatter_add_(1, idx, torch.ones_like(d))
        feats.append(hist / float(d.shape[1]))
        return torch.cat(feats, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.raw(x) - self.mean) @ self.proj


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/downloads/modelnet40_ply_hdf5_2048")
    p.add_argument("--output", default="checkpoints/training_free_descriptor")
    p.add_argument("--dims", type=int, default=384)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = Path(args.output)
    if (out / "encoder.pt").exists():
        print(f"exists: {out}/encoder.pt")
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(args.seed)
    dim = 128

    def bank(scale: float):
        return torch.randn(3, dim, generator=g) * scale, torch.rand(dim, generator=g) * 2 * math.pi

    banks = [bank(1.5), bank(4.0), bank(6.0), bank(15.0)]
    gw = torch.stack([banks[0][0], banks[1][0]])
    gph = torch.stack([banks[0][1], banks[1][1]])
    lw = torch.stack([banks[2][0], banks[3][0]])
    lph = torch.stack([banks[2][1], banks[3][1]])
    raw_dim = 4 * dim + 4 * dim + 32
    model = Descriptor(gw, gph, lw, lph, torch.zeros(raw_dim), torch.eye(raw_dim)).to(dev).eval()

    pts = load_train_split(args.data)["points"]  # labels unused
    chunks = []
    with torch.no_grad():
        for i in range(0, len(pts), 64):
            chunks.append(model.raw(torch.from_numpy(pts[i : i + 64]).to(dev)).double().cpu())
    f = torch.cat(chunks).numpy()
    mu = f.mean(0)
    w, v = np.linalg.eigh(np.cov(f - mu, rowvar=False))
    order = np.argsort(w)[::-1][: args.dims]
    proj = v[:, order] / np.sqrt(np.maximum(w[order], 0) + 1e-6)
    final = Descriptor(gw, gph, lw, lph, torch.tensor(mu, dtype=torch.float32),
                       torch.tensor(proj, dtype=torch.float32)).eval()
    scripted = torch.jit.script(final)
    out.mkdir(parents=True, exist_ok=True)
    scripted.save(str(out / "encoder.pt"))
    (out / "train_log.json").write_text(json.dumps({"method": "training_free_descriptor", "raw_dim": raw_dim,
                                                    "dims": args.dims, "seed": args.seed}, indent=2) + "\n")
    print(f"saved {out}/encoder.pt", flush=True)


if __name__ == "__main__":
    main()
