from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data.loaders import load_point_dataset
from data.synthetic_shapes import render_points, view_grid
from method.models import FrozenImageTeacher, ModelConfig, build_models, count_params


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CrossJEPADataset(Dataset):
    def __init__(self, points: np.ndarray, targets: np.ndarray, split_idx: np.ndarray, views_per_sample: int):
        self.points = points[split_idx]
        self.targets = targets[split_idx]
        self.views = np.asarray(view_grid(), dtype="float32")
        self.views_per_sample = views_per_sample

    def __len__(self) -> int:
        return len(self.points)

    def __getitem__(self, idx: int):
        choices = np.random.choice(len(self.views), size=self.views_per_sample, replace=False)
        return (
            torch.from_numpy(self.points[idx]),
            torch.from_numpy(self.views[choices]),
            torch.from_numpy(self.targets[idx, choices]),
        )


@torch.no_grad()
def build_target_cache(
    points: np.ndarray,
    cache_path: Path,
    weights_path: str | None,
    teacher_repo: str | None,
    image_size: int,
    batch_size: int,
    device: str,
):
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            return data["targets"], str(data["teacher_mode"])
    teacher = FrozenImageTeacher(weights_path, teacher_repo).to(device)
    views = view_grid()
    targets = []
    for pts in tqdm(points, desc="caching frozen image embeddings"):
        images = np.stack([render_points(pts, yaw, pitch, image_size) for yaw, pitch in views])
        outs = []
        for start in range(0, len(images), batch_size):
            im = torch.from_numpy(images[start : start + batch_size]).permute(0, 3, 1, 2).to(device)
            outs.append(teacher(im).cpu().numpy().astype("float32"))
        targets.append(np.concatenate(outs, axis=0))
    arr = np.stack(targets).astype("float32")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, targets=arr, teacher_mode=np.asarray(teacher.mode))
    return arr, teacher.mode


@torch.no_grad()
def write_features(encoder, points: np.ndarray, labels: np.ndarray, splits: np.ndarray, path: Path, batch_size: int, device: str, metadata: dict):
    encoder.eval()
    feats = []
    for start in range(0, len(points), batch_size):
        x = torch.from_numpy(points[start : start + batch_size]).to(device)
        feats.append(encoder(x).cpu().numpy().astype("float32"))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, features=np.concatenate(feats, axis=0), labels=labels, splits=splits, metadata=json.dumps(metadata))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/synthetic_modelnet.npz")
    p.add_argument("--target-cache", default="data/downloads/synthetic_view_resnet_targets.npz")
    p.add_argument("--weights", default="data/downloads/resnet50-11ad3fa6.pth")
    p.add_argument("--teacher-repo", default="data/downloads/dinov2-main")
    p.add_argument("--output", default="checkpoints/crossjepa_scaled")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--views-per-sample", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--image-size", type=int, default=96)
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--encoder-depth", type=int, default=4)
    p.add_argument("--predictor-depth", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    seed_everything(args.seed)

    data = load_point_dataset(args.data)
    points, labels, splits = data["points"], data["labels"], data["splits"]
    target_cache = Path(args.target_cache)
    weights = args.weights if args.weights else None
    if not target_cache.exists() and weights and not Path(weights).exists():
        raise FileNotFoundError(f"Teacher weights not found at {weights}; run scripts/download.sh first")
    targets, teacher_mode = build_target_cache(points, target_cache, weights, args.teacher_repo, args.image_size, 32, args.device)

    cfg = ModelConfig(embed_dim=args.embed_dim, encoder_depth=args.encoder_depth, predictor_depth=args.predictor_depth)
    encoder, predictor = build_models(targets.shape[-1], cfg)
    encoder.to(args.device)
    predictor.to(args.device)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(predictor.parameters()), lr=args.lr, weight_decay=1e-6)
    train_idx = np.where(splits == "train")[0]
    ds = CrossJEPADataset(points, targets, train_idx, args.views_per_sample)

    def seed_worker(worker_id: int) -> None:
        worker_seed = args.seed + worker_id + 1
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    dl_generator = torch.Generator().manual_seed(args.seed)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=dl_generator,
    )
    total_steps = max(1, args.epochs * len(dl))
    step = 0
    losses = []
    for epoch in range(args.epochs):
        encoder.train()
        predictor.train()
        ep = []
        for batch_points, batch_views, batch_targets in tqdm(dl, desc=f"epoch {epoch+1}/{args.epochs}"):
            step += 1
            progress = step / total_steps
            lr = args.lr * 0.5 * (1 + np.cos(np.pi * progress))
            for group in opt.param_groups:
                group["lr"] = float(lr)
            b, v = batch_views.shape[:2]
            batch_points = batch_points.to(args.device)
            feat = encoder(batch_points)
            pred = predictor(feat[:, None, :].expand(b, v, -1).reshape(b * v, -1), batch_views.reshape(b * v, 2).to(args.device))
            target = batch_targets.reshape(b * v, -1).to(args.device)
            loss = torch.nn.functional.smooth_l1_loss(pred, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep.append(float(loss.detach().cpu()))
        losses.append(float(np.mean(ep)))
        print(json.dumps({"epoch": epoch + 1, "loss": losses[-1]}), flush=True)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    encoder_params = count_params(encoder)
    param_count = encoder_params + count_params(predictor)
    torch.save(
        {"encoder": encoder.state_dict(), "predictor": predictor.state_dict(), "cfg": cfg.__dict__, "target_dim": int(targets.shape[-1])},
        out / "model.pt",
    )
    metadata = {
        "method": "crossjepa_scaled",
        "teacher_mode": teacher_mode,
        "epochs": args.epochs,
        "views_per_sample": args.views_per_sample,
        "pretrain_params_M": param_count / 1e6,
        "point_encoder_params_M": encoder_params / 1e6,
        "final_pretrain_loss": losses[-1],
        "target_cache_used": 1,
        "lr": args.lr,
        "seed": args.seed,
    }
    write_features(encoder, points, labels, splits, out / "features.npz", args.batch_size, args.device, metadata)
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
