"""CrossJEPA pretraining (paper Sec. 3): predict cached frozen-teacher embeddings
of specific rendered views from the point cloud, conditioned on the view pose.

For each shape: s_p = P(p); L views are drawn from the 36-view grid; the
predictor H_p2i(s_p, z_v) predicts the teacher's embedding of each view; the
loss is the smooth-L1 distance to the (layer-normalised, I-JEPA style) cached
target, summed over views and averaged over the batch. The image encoder is
never run during training (targets come from the one-time cache).

Writes ``<output>/encoder.pt`` (TorchScript submission: normalised points
(B, 2048, 3) -> probe feature), ``model.pt`` (encoder + predictor weights) and
``train_log.json``. Training resumes from ``<output>/resume.pt`` if present.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.modelnet40 import load_train_split
from method.build_targets import points_fingerprint
from method.models import ModelConfig, build_models, count_params, export_encoder


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment(pts: torch.Tensor, scale_lo: float, scale_hi: float, shift: float, jitter: float) -> torch.Tensor:
    """Scale / translate / jitter (paper Sec. 3.2; Point-BERT/Point-MAE ranges)."""
    b = pts.shape[0]
    s = torch.empty(b, 1, 3, device=pts.device).uniform_(scale_lo, scale_hi)
    t = torch.empty(b, 1, 3, device=pts.device).uniform_(-shift, shift)
    pts = pts * s + t
    if jitter > 0:
        pts = pts + (torch.randn_like(pts) * jitter).clamp(-5 * jitter, 5 * jitter)
    return pts


def lr_at(step: int, total: int, warmup: int, base: float, minimum: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return minimum + (base - minimum) * 0.5 * (1 + math.cos(math.pi * progress))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/downloads/modelnet40_ply_hdf5_2048")
    p.add_argument("--target-cache", default="data/downloads/modelnet40_train_dinov2_r224")
    p.add_argument("--output", default="checkpoints/crossjepa_reference")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--views-per-sample", type=int, default=6)
    p.add_argument("--num-group", type=int, default=64)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--enc-dim", type=int, default=192)
    p.add_argument("--enc-depth", type=int, default=18)
    p.add_argument("--enc-heads", type=int, default=3)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--pred-dim", type=int, default=192)
    p.add_argument("--pred-depth", type=int, default=12)
    p.add_argument("--pred-heads", type=int, default=3)
    p.add_argument("--no-pose", action="store_true", help="ablation: zero pose vector for the predictor queries")
    p.add_argument("--shuffle-targets", action="store_true", help="control: pair each shape with another shape's targets")
    p.add_argument("--scale-lo", type=float, default=2.0 / 3.0)
    p.add_argument("--scale-hi", type=float, default=1.5)
    p.add_argument("--shift", type=float, default=0.2)
    p.add_argument("--jitter", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--limit", type=int, default=0, help="use the first N shapes only (smoke tests)")
    p.add_argument("--checkpoint-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "encoder.pt").exists() and (out / "train_log.json").exists():
        print(f"already trained: {out}", flush=True)
        return
    seed_everything(args.seed)
    dev = torch.device(args.device)

    data = load_train_split(args.data)
    points = data["points"]
    cache = Path(args.target_cache)
    targets = np.load(cache.with_suffix(".npy"), mmap_mode="r")
    meta = json.loads(cache.with_suffix(".json").read_text())
    n = len(points) if not args.limit else min(args.limit, len(points))
    if targets.shape[0] < n:
        raise ValueError(f"target cache has {targets.shape[0]} shapes, need {n}")
    if meta.get("num_shapes") == len(points) and meta.get("points_fingerprint") != points_fingerprint(points):
        raise ValueError("target cache does not match the training shapes (fingerprint mismatch)")
    points_t = torch.from_numpy(points[:n]).to(dev)
    targets_t = torch.from_numpy(np.ascontiguousarray(targets[:n])).to(dev)  # float16 (n, V, D)
    if args.shuffle_targets:
        g = torch.Generator().manual_seed(args.seed + 999)
        targets_t = targets_t[torch.randperm(n, generator=g).to(dev)]
    n_views, target_dim = targets_t.shape[1], targets_t.shape[2]

    cfg = ModelConfig(
        num_group=args.num_group, group_size=args.group_size, enc_dim=args.enc_dim, enc_depth=args.enc_depth,
        enc_heads=args.enc_heads, drop_path=args.drop_path, pred_dim=args.pred_dim, pred_depth=args.pred_depth,
        pred_heads=args.pred_heads, use_pose=not args.no_pose,
    )
    encoder, predictor = build_models(target_dim, cfg)
    encoder.to(dev)
    predictor.to(dev)
    params = list(encoder.parameters()) + list(predictor.parameters())
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, math.ceil(n / args.batch_size))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(args.warmup_epochs * steps_per_epoch, max(1, total_steps // 10))
    start_epoch, history = 0, []
    resume = out / "resume.pt"
    if resume.exists() and args.epochs > 0:
        state = torch.load(resume, map_location=dev)
        encoder.load_state_dict(state["encoder"])
        predictor.load_state_dict(state["predictor"])
        opt.load_state_dict(state["opt"])
        start_epoch, history = state["epoch"], state["history"]
        torch.manual_seed(args.seed + start_epoch)
        print(f"resumed from epoch {start_epoch}", flush=True)

    use_amp = dev.type == "cuda"
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        encoder.train()
        predictor.train()
        perm = torch.randperm(n, device=dev)
        losses = []
        for it in range(steps_per_epoch):
            step = epoch * steps_per_epoch + it
            lr = lr_at(step, total_steps, warmup_steps, args.lr, args.min_lr)
            for group in opt.param_groups:
                group["lr"] = lr
            idx = perm[it * args.batch_size : (it + 1) * args.batch_size]
            b = idx.shape[0]
            pts = augment(points_t[idx], args.scale_lo, args.scale_hi, args.shift, args.jitter)
            view_idx = torch.rand(b, n_views, device=dev).argsort(dim=1)[:, : args.views_per_sample]
            tgt = targets_t[idx].gather(1, view_idx.unsqueeze(-1).expand(-1, -1, target_dim)).float()
            tgt = F.layer_norm(tgt, (target_dim,))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                ctx = encoder.context(pts)
                pred = predictor(ctx, view_idx)
            loss = F.smooth_l1_loss(pred.float(), tgt, reduction="none").mean(-1).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            losses.append(loss.detach())
        ep_loss = float(torch.stack(losses).mean().cpu())
        if not math.isfinite(ep_loss):
            raise RuntimeError(f"non-finite loss at epoch {epoch + 1}")
        history.append(ep_loss)
        print(json.dumps({"epoch": epoch + 1, "loss": round(ep_loss, 5), "lr": lr, "sec": round(time.time() - t0, 1)}), flush=True)
        if args.checkpoint_every and (epoch + 1) % args.checkpoint_every == 0 and epoch + 1 < args.epochs:
            torch.save(
                {"encoder": encoder.state_dict(), "predictor": predictor.state_dict(), "opt": opt.state_dict(),
                 "epoch": epoch + 1, "history": history},
                resume,
            )

    torch.save({"encoder": encoder.state_dict(), "predictor": predictor.state_dict(), "cfg": asdict(cfg),
                "target_dim": int(target_dim)}, out / "model.pt")
    export_encoder(encoder, out / "encoder.pt")
    log = {
        "method": "crossjepa",
        "config": vars(args),
        "model": asdict(cfg),
        "teacher_cache": meta,
        "num_pretrain_shapes": int(n),
        "steps_per_epoch": steps_per_epoch,
        "point_encoder_params": count_params(encoder),
        "predictor_params": count_params(predictor),
        "total_pretrain_params": count_params(encoder) + count_params(predictor),
        "loss_history": history,
        "train_seconds": round(time.time() - t0, 1),
    }
    (out / "train_log.json").write_text(json.dumps(log, indent=2) + "\n")
    if resume.exists():
        resume.unlink()
    print(json.dumps({k: v for k, v in log.items() if k not in ("loss_history", "config", "teacher_cache")}), flush=True)


if __name__ == "__main__":
    main()
