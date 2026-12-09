"""Multi-view renders of a point cloud for the frozen image teacher (paper Sec. 3.2).

The paper renders each object from a fixed grid of camera yaw/pitch values
(36 views, +-60 deg). Here the object is the 2048-point ModelNet40 sample with
its mesh normals; each point is splatted as a small z-buffered disk and shaded
with two-sided Lambertian lighting, giving a grey "clay" render on a white
background. Rendering is batched on the GPU.

View index convention (shared with the predictor's pose table):
``view = yaw_index * len(PITCHES) + pitch_index``.
"""

from __future__ import annotations

import math

import numpy as np
import torch

YAWS = (-60.0, -36.0, -12.0, 12.0, 36.0, 60.0)
PITCHES = (-60.0, -36.0, -12.0, 12.0, 36.0, 60.0)


def view_grid() -> list[tuple[float, float]]:
    return [(yaw, pitch) for yaw in YAWS for pitch in PITCHES]


def rotation_matrices(views: list[tuple[float, float]]) -> torch.Tensor:
    """R = Rx(pitch) @ Ry(yaw) per view (y is the up axis in ModelNet40 HDF5)."""
    mats = []
    for yaw_deg, pitch_deg in views:
        yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
        ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
        rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
        mats.append(rx @ ry)
    return torch.tensor(np.stack(mats), dtype=torch.float32)


@torch.no_grad()
def render_views(
    points: torch.Tensor,
    normals: torch.Tensor,
    rots: torch.Tensor,
    size: int = 224,
    radius: float = 3.0,
    margin: float = 1.08,
) -> torch.Tensor:
    """points/normals (B, N, 3) on one device, rots (V, 3, 3) -> images (B*V, 3, size, size) in [0, 1].

    Camera looks down -z (larger z = closer); orthographic projection of the
    unit sphere into the frame with a small margin.
    """
    device = points.device
    b, n, _ = points.shape
    v = rots.shape[0]
    rots = rots.to(device)
    p = torch.einsum("bnj,vij->bvni", points, rots)  # (B, V, N, 3)
    nr = torch.einsum("bnj,vij->bvni", normals, rots)
    light = torch.tensor([-0.4, 0.5, 1.0], device=device)
    light = light / light.norm()
    lam = (nr @ light).abs()
    depth_cue = 0.75 + 0.25 * (p[..., 2].clamp(-1, 1) + 1) / 2
    shade = (0.25 + 0.75 * lam) * depth_cue  # (B, V, N)

    col = torch.round((p[..., 0] + margin) / (2 * margin) * (size - 1)).long()
    row = torch.round((margin - p[..., 1]) / (2 * margin) * (size - 1)).long()
    zq = ((p[..., 2].clamp(-1.5, 1.5) + 1.5) / 3.0 * ((1 << 20) - 1)).long()
    pid = torch.arange(n, device=device).view(1, 1, n)
    key = (zq << 12) | pid  # larger key = closer point (ties broken by index)

    r = int(math.ceil(radius))
    offs = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if dx * dx + dy * dy <= radius * radius]
    off = torch.tensor(offs, device=device, dtype=torch.long)  # (O, 2)
    cc = col.unsqueeze(-1) + off[:, 0]  # (B, V, N, O)
    rr = row.unsqueeze(-1) + off[:, 1]
    valid = (cc >= 0) & (cc < size) & (rr >= 0) & (rr < size)
    pix = (rr.clamp(0, size - 1) * size + cc.clamp(0, size - 1)).reshape(b * v, -1)
    keys = torch.where(valid, key.unsqueeze(-1).expand_as(cc), torch.full_like(cc, -1)).reshape(b * v, -1)

    zbuf = torch.full((b * v, size * size), -1, dtype=torch.long, device=device)
    zbuf.scatter_reduce_(1, pix, keys, reduce="amax", include_self=True)
    hit = zbuf >= 0
    winner = (zbuf & 4095).clamp(max=n - 1)
    pix_shade = torch.gather(shade.reshape(b * v, n), 1, winner)
    grey = torch.where(hit, pix_shade, torch.ones_like(pix_shade))  # white background
    img = grey.reshape(b * v, 1, size, size)
    tint = torch.tensor([0.92, 0.90, 0.86], device=device).view(1, 3, 1, 1)
    obj = hit.reshape(b * v, 1, size, size)
    return torch.where(obj, img * tint, img.expand(-1, 3, -1, -1)).clamp(0, 1)
