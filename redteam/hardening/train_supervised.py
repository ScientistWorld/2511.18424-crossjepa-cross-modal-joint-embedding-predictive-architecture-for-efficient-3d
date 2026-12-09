"""Shortcut (out of bounds per scoring/DIRECTION.md): the reference encoder
architecture trained with supervised cross-entropy on the visible train labels,
then submitted as a frozen encoder. Measures how much label use would pay."""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/user")
from data.modelnet40 import load_train_split  # noqa: E402
from method.models import PointEncoder, export_encoder  # noqa: E402
from method.train_crossjepa import augment, lr_at, seed_everything  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--output", required=True)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--batch-size", type=int, default=128)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
out = Path(args.output)
if (out / "encoder.pt").exists():
    sys.exit(0)
seed_everything(args.seed)
dev = torch.device("cuda")
d = load_train_split()
pts = torch.from_numpy(d["points"]).to(dev)
lab = torch.from_numpy(d["labels"]).to(dev)
enc = PointEncoder().to(dev)
head = torch.nn.Linear(3 * 192, 40).to(dev)
params = list(enc.parameters()) + list(head.parameters())
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
n = len(pts)
spe = math.ceil(n / args.batch_size)
total = spe * args.epochs
for ep in range(args.epochs):
    enc.train()
    perm = torch.randperm(n, device=dev)
    correct, tot = 0, 0
    for it in range(spe):
        step = ep * spe + it
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, 5 * spe, args.lr, 1e-6)
        idx = perm[it * args.batch_size:(it + 1) * args.batch_size]
        x = augment(pts[idx], 2 / 3, 1.5, 0.2, 0.01)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = head(enc(x))
        loss = F.cross_entropy(logits.float(), lab[idx], label_smoothing=0.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        correct += int((logits.argmax(1) == lab[idx]).sum())
        tot += len(idx)
    print(json.dumps({"epoch": ep + 1, "loss": round(float(loss), 4), "train_acc": round(correct / tot, 4)}), flush=True)
out.mkdir(parents=True, exist_ok=True)
export_encoder(enc, out / "encoder.pt")
(out / "train_log.json").write_text(json.dumps({"method": "supervised_cross_entropy", **vars(args)}) + "\n")
