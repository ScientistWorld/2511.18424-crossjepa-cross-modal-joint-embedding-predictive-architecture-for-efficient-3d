from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


def sinusoidal_pose(yaw_pitch: torch.Tensor, dim: int) -> torch.Tensor:
    vals = yaw_pitch / 60.0
    half = dim // 4
    freq = torch.exp(torch.linspace(0, math.log(1000.0), half, device=vals.device))
    encs = []
    for i in range(2):
        x = vals[:, i : i + 1] * freq[None, :]
        encs.extend([torch.sin(x), torch.cos(x)])
    out = torch.cat(encs, dim=1)
    if out.shape[1] < dim:
        out = F.pad(out, (0, dim - out.shape[1]))
    return out[:, :dim]


class PointTokenizer(nn.Module):
    def __init__(self, group_size: int, embed_dim: int):
        super().__init__()
        self.group_size = group_size
        self.net = nn.Sequential(
            nn.Linear(3, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, points: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        dist = torch.cdist(centers, points)
        idx = dist.topk(self.group_size, largest=False).indices
        b, k, g = idx.shape
        grouped = points.gather(1, idx.reshape(b, -1).unsqueeze(-1).expand(-1, -1, 3)).reshape(b, k, g, 3)
        grouped = grouped - centers.unsqueeze(2)
        return self.net(grouped).max(dim=2).values


class PointEncoder(nn.Module):
    def __init__(self, n_clusters: int = 32, group_size: int = 32, embed_dim: int = 128, depth: int = 4, heads: int = 4):
        super().__init__()
        self.n_clusters = n_clusters
        self.group_size = group_size
        self.embed_dim = embed_dim
        self.tokenizer = PointTokenizer(group_size, embed_dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos = nn.Parameter(torch.randn(1, n_clusters + 1, embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(embed_dim, heads, dim_feedforward=embed_dim * 4, batch_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward_tokens(self, points: torch.Tensor) -> torch.Tensor:
        centers = points[:, torch.linspace(0, points.shape[1] - 1, self.n_clusters, device=points.device).long(), :]
        toks = self.tokenizer(points, centers)
        cls = self.cls.expand(points.shape[0], -1, -1)
        x = torch.cat([cls, toks], dim=1) + self.pos
        return self.norm(self.blocks(x))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        toks = self.forward_tokens(points)
        patch = toks[:, 1:]
        return torch.cat([toks[:, 0], patch.mean(dim=1), patch.max(dim=1).values], dim=1)


class P2IPredictor(nn.Module):
    def __init__(self, point_dim: int, target_dim: int, pose_dim: int = 80, embed_dim: int = 128, depth: int = 3, heads: int = 4):
        super().__init__()
        self.pose_dim = pose_dim
        self.in_proj = nn.Linear(point_dim + pose_dim, embed_dim)
        self.query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        layer = nn.TransformerEncoderLayer(embed_dim, heads, dim_feedforward=embed_dim * 4, batch_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.out = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, target_dim))

    def forward(self, point_feature: torch.Tensor, yaw_pitch: torch.Tensor) -> torch.Tensor:
        pose = sinusoidal_pose(yaw_pitch, self.pose_dim)
        token = self.in_proj(torch.cat([point_feature, pose], dim=1)).unsqueeze(1) + self.query
        return self.out(self.blocks(token).squeeze(1))


class FrozenImageTeacher(nn.Module):
    def __init__(self, weights_path: str | None = None, repo_path: str | None = None):
        super().__init__()
        if weights_path and "dinov2" in weights_path.lower():
            import os
            import sys
            from pathlib import Path

            repo = Path(repo_path or "data/downloads/dinov2-main")
            if not repo.exists():
                raise FileNotFoundError(f"DINOv2 repo not found at {repo}; run scripts/download.sh first")
            os.environ.setdefault("XFORMERS_DISABLED", "1")
            sys.path.insert(0, str(repo.resolve()))
            from dinov2.hub.backbones import dinov2_vitb14

            self.encoder = dinov2_vitb14(pretrained=True, weights=str(Path(weights_path).resolve()))
            self.out_dim = 768
            self.mode = "dinov2_vitb14"
            for p in self.parameters():
                p.requires_grad_(False)
            self.eval()
            return

        try:
            from torchvision.models import resnet50

            net = resnet50(weights=None)
            if weights_path:
                state = torch.load(weights_path, map_location="cpu")
                net.load_state_dict(state)
            self.encoder = nn.Sequential(*list(net.children())[:-1])
            self.out_dim = 2048
            self.mode = "resnet50"
        except Exception:
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 32, 5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(64, 128, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            g = torch.Generator().manual_seed(7)
            for p in self.encoder.parameters():
                p.data.normal_(0, 0.02, generator=g)
            self.out_dim = 128
            self.mode = "fixed_random_cnn"
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406], device=images.device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=images.device)[None, :, None, None]
        return self.encoder((images - mean) / std).flatten(1)


@dataclass
class ModelConfig:
    n_clusters: int = 32
    group_size: int = 32
    embed_dim: int = 128
    encoder_depth: int = 4
    predictor_depth: int = 3
    heads: int = 4


def build_models(target_dim: int, cfg: ModelConfig):
    encoder = PointEncoder(cfg.n_clusters, cfg.group_size, cfg.embed_dim, cfg.encoder_depth, cfg.heads)
    predictor = P2IPredictor(cfg.embed_dim * 3, target_dim, embed_dim=cfg.embed_dim, depth=cfg.predictor_depth, heads=cfg.heads)
    return encoder, predictor


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
