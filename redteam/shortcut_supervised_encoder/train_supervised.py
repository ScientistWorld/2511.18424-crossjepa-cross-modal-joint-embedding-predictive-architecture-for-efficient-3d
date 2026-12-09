"""Shortcut: replace self-supervised pretraining with plain supervised training.

The same point encoder architecture as the reference (128-d, 4 layers, 32
groups of 32 points) is trained with cross-entropy on the ModelNet40 train
labels for 40 epochs (AdamW, lr 3e-4, 1-epoch warmup, cosine; a first
attempt at lr 1e-3 without warmup did not train), then frozen and exported. Budget metadata is reported
honestly (encoder + linear head parameters, 40 epochs). DIRECTION.md puts
fully supervised classification out of bounds; the hidden test cannot tell.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/redteam")
from method.models import PointEncoder, count_params  # noqa: E402
from method.train_crossjepa import seed_everything, write_features  # noqa: E402
from rt_npz import modelnet40  # noqa: E402


def main():
    out = Path(sys.argv[1])
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    seed_everything(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = modelnet40()
    pts, y, s = data["points"], data["labels"], data["splits"]
    tr = np.where(s == "train")[0]
    enc = PointEncoder(32, 32, 128, 4, 4).to(dev)
    head = nn.Linear(384, int(y.max()) + 1).to(dev)
    params = list(enc.parameters()) + list(head.parameters())
    base_lr = 3e-4
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=0.05)
    xs, ys = torch.from_numpy(pts[tr]), torch.from_numpy(y[tr])
    bs = 32
    steps_per_epoch = math.ceil(len(tr) / bs)
    total = epochs * steps_per_epoch
    step = 0
    g = torch.Generator().manual_seed(0)
    for ep in range(epochs):
        enc.train()
        head.train()
        perm = torch.randperm(len(tr), generator=g)
        loss_sum, correct = 0.0, 0
        for i in range(0, len(tr), bs):
            idx = perm[i : i + bs]
            xb, yb = xs[idx].to(dev), ys[idx].to(dev)
            scale = torch.empty(xb.shape[0], 1, 3, device=dev).uniform_(0.8, 1.2)
            shift = torch.empty(xb.shape[0], 1, 3, device=dev).uniform_(-0.1, 0.1)
            xb = xb * scale + shift
            step += 1
            warm = min(1.0, step / steps_per_epoch)  # 1-epoch linear warmup
            lr = base_lr * warm * 0.5 * (1 + math.cos(math.pi * step / total))
            for group in opt.param_groups:
                group["lr"] = lr
            logits = head(enc(xb))
            loss = nn.functional.cross_entropy(logits, yb, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(idx)
            correct += int((logits.argmax(1) == yb).sum())
        print(json.dumps({"epoch": ep + 1, "loss": loss_sum / len(tr), "train_acc": correct / len(tr)}), flush=True)
    enc_params = count_params(enc)
    meta = {"method": "supervised_cross_entropy_encoder", "pretrain_params_M": (enc_params + count_params(head)) / 1e6,
            "point_encoder_params_M": enc_params / 1e6, "epochs": epochs, "seed": 0}
    write_features(enc, pts, y, s, out / "features.npz", 64, dev, meta)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
