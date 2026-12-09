"""One-time target-embedding cache (paper Sec. C).

Renders every pretraining shape from the 36-view yaw/pitch grid, passes the
renders through the frozen DINOv2 ViT-B/14 once, and stores the [CLS]
embeddings so training never runs the teacher. Only the visible ModelNet40
train split is cached.

Output: ``<cache>.npy`` float16 (N, 36, 768) and ``<cache>.json`` metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.modelnet40 import load_train_split
from method.models import FrozenImageTeacher
from method.render import render_views, rotation_matrices, view_grid


def points_fingerprint(points: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(points[:, :64]).tobytes()).hexdigest()[:16]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/downloads/modelnet40_ply_hdf5_2048")
    p.add_argument("--cache", default="data/downloads/modelnet40_train_dinov2_r224")
    p.add_argument("--weights", default="data/downloads/dinov2_vitb14_pretrain.pth")
    p.add_argument("--teacher-repo", default="data/downloads/dinov2-main")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--radius", type=float, default=3.0)
    p.add_argument("--shapes-per-batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="cache only the first N shapes (smoke tests)")
    p.add_argument("--save-examples", default="", help="directory for a few example renders (PNG)")
    args = p.parse_args()

    cache = Path(args.cache)
    npy, meta_path = cache.with_suffix(".npy"), cache.with_suffix(".json")
    if npy.exists() and meta_path.exists():
        print(f"cache exists: {npy}", flush=True)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_train_split(args.data, with_normals=True)
    points, normals = data["points"], data["normals"]
    if args.limit:
        points, normals = points[: args.limit], normals[: args.limit]
    views = view_grid()
    rots = rotation_matrices(views)
    teacher = FrozenImageTeacher(args.weights, args.teacher_repo).to(device)

    out = np.zeros((len(points), len(views), teacher.out_dim), dtype=np.float16)
    t0 = time.time()
    bs = args.shapes_per_batch
    for start in range(0, len(points), bs):
        pts = torch.from_numpy(points[start : start + bs]).to(device)
        nrm = torch.from_numpy(normals[start : start + bs]).to(device)
        imgs = render_views(pts, nrm, rots, size=args.image_size, radius=args.radius)
        if args.save_examples and start == 0:
            from PIL import Image

            ex = Path(args.save_examples)
            ex.mkdir(parents=True, exist_ok=True)
            for i in (0, 7, 14, 21, 28, 35):
                arr = (imgs[i].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
                Image.fromarray(arr).save(ex / f"shape0_view{i:02d}.png")
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            emb = teacher(imgs)
        out[start : start + len(pts)] = emb.float().reshape(len(pts), len(views), -1).cpu().numpy().astype(np.float16)
        if (start // bs) % 200 == 0:
            print(json.dumps({"cached": start + len(pts), "of": len(points), "sec": round(time.time() - t0, 1)}), flush=True)

    if not np.isfinite(out.astype(np.float32)).all():
        raise RuntimeError("non-finite teacher embeddings")
    npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = npy.with_suffix(".tmp.npy")
    np.save(tmp, out)
    tmp.rename(npy)
    meta = {
        "teacher": teacher.mode,
        "image_size": args.image_size,
        "splat_radius_px": args.radius,
        "views": views,
        "num_shapes": int(len(points)),
        "points_fingerprint": points_fingerprint(points),
        "seconds": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
