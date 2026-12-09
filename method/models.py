"""CrossJEPA networks (paper Sec. 3.1-3.3).

* ``PointEncoder`` (P): Point-BERT patchification -- farthest-point-sampled
  centres, k-NN groups, a mini-PointNet tokenizer, a positional embedding of
  the group centres, a learnable [CLS] token and a standard pre-norm transformer.
  ``forward`` returns the linear-probing feature (cls + mean + max of the output
  tokens, paper Sec. 4); ``context`` returns s_p, the normalised [CLS] embedding
  stacked with the max-pooled embedding (paper Sec. 3.3), which the predictor
  queries. The encoder is TorchScript-compatible so it can be submitted as
  ``encoder.pt``.
* ``P2IPredictor`` (H_p2i): a standard transformer that takes s_p plus one query
  token per requested view; each query carries the 2-D sinusoidal encoding of
  the view's (yaw, pitch) grid position (I-JEPA style, paper Sec. 3.1) and is
  read out into the frozen image encoder's embedding space.
* ``FrozenImageTeacher`` (I): frozen DINOv2 ViT-B/14, used once to cache targets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# point grouping (scriptable)
# ----------------------------------------------------------------------------


def farthest_point_sample(xyz: torch.Tensor, n_samples: int) -> torch.Tensor:
    """Indices (B, n_samples) of farthest-point samples, starting from point 0."""
    b = xyz.shape[0]
    n = xyz.shape[1]
    idx = torch.zeros([b, n_samples], dtype=torch.long, device=xyz.device)
    dist = torch.full([b, n], 1e10, dtype=xyz.dtype, device=xyz.device)
    far = torch.zeros([b], dtype=torch.long, device=xyz.device)
    batch = torch.arange(b, device=xyz.device)
    for i in range(n_samples):
        idx[:, i] = far
        centre = xyz[batch, far].unsqueeze(1)
        d = ((xyz - centre) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        far = torch.argmax(dist, dim=-1)
    return idx


def gather_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """points (B, N, C), idx (B, S) -> (B, S, C)."""
    return torch.gather(points, 1, idx.unsqueeze(-1).expand(-1, -1, points.shape[-1]))


def gather_groups(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """points (B, N, C), idx (B, G, K) -> (B, G, K, C)."""
    b = idx.shape[0]
    g = idx.shape[1]
    k = idx.shape[2]
    flat = torch.gather(points, 1, idx.reshape(b, g * k, 1).expand(-1, -1, points.shape[-1]))
    return flat.reshape(b, g, k, points.shape[-1])


# ----------------------------------------------------------------------------
# transformer pieces (scriptable)
# ----------------------------------------------------------------------------


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.scale = float((dim // heads) ** -0.5)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        n = x.shape[1]
        c = x.shape[2]
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        q = qkv[0]
        k = qkv[1]
        v = qkv[2]
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class Block(nn.Module):
    """Pre-norm transformer block with stochastic depth."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, drop_path: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.drop_path = float(drop_path)

    def _drop(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_path == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_path
        mask = torch.floor(keep + torch.rand([x.shape[0], 1, 1], dtype=x.dtype, device=x.device))
        return x * mask / keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self._drop(self.attn(self.norm1(x)))
        x = x + self._drop(self.mlp(self.norm2(x)))
        return x


class MiniPointNet(nn.Module):
    """Point-BERT group tokenizer: shared MLPs with a two-stage max-pool."""

    def __init__(self, dim: int):
        super().__init__()
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Conv1d(512, dim, 1)
        )

    def forward(self, groups: torch.Tensor) -> torch.Tensor:
        b = groups.shape[0]
        g = groups.shape[1]
        k = groups.shape[2]
        x = groups.reshape(b * g, k, 3).transpose(2, 1)
        f = self.first_conv(x)
        f_global = torch.max(f, dim=2, keepdim=True)[0]
        f = torch.cat([f_global.expand(-1, -1, k), f], dim=1)
        f = self.second_conv(f)
        f_global = torch.max(f, dim=2)[0]
        return f_global.reshape(b, g, -1)


def _init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


# ----------------------------------------------------------------------------
# encoder P
# ----------------------------------------------------------------------------


class PointEncoder(nn.Module):
    def __init__(
        self,
        num_group: int = 64,
        group_size: int = 32,
        dim: int = 192,
        depth: int = 18,
        heads: int = 3,
        drop_path: float = 0.1,
    ):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        self.dim = dim
        self.tokenizer = MiniPointNet(dim)
        self.pos_embed = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.cls_pos = nn.Parameter(torch.zeros(1, 1, dim))
        rates = [float(r) for r in np.linspace(0.0, drop_path, depth)]
        self.blocks = nn.ModuleList([Block(dim, heads, 4.0, rates[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.apply(_init_weights)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.cls_pos, std=0.02)

    def group(self, xyz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        centre_idx = farthest_point_sample(xyz, self.num_group)
        centres = gather_points(xyz, centre_idx)
        dist = torch.cdist(centres, xyz)
        knn = torch.topk(dist, self.group_size, dim=-1, largest=False)[1]
        neigh = gather_groups(xyz, knn) - centres.unsqueeze(2)
        return neigh, centres

    def forward_tokens(self, xyz: torch.Tensor) -> torch.Tensor:
        xyz = xyz.float()
        neigh, centres = self.group(xyz)
        tokens = self.tokenizer(neigh)
        pos = self.pos_embed(centres)
        b = xyz.shape[0]
        x = torch.cat([self.cls_token.expand(b, -1, -1), tokens], dim=1)
        p = torch.cat([self.cls_pos.expand(b, -1, -1), pos], dim=1)
        for blk in self.blocks:
            x = blk(x + p)
        return self.norm(x)

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """Linear-probing feature: [CLS] + mean + max of the output tokens."""
        x = self.forward_tokens(xyz)
        patch = x[:, 1:]
        return torch.cat([x[:, 0], patch.mean(dim=1), patch.amax(dim=1)], dim=-1)

    @torch.jit.ignore
    def context(self, xyz: torch.Tensor) -> torch.Tensor:
        """s_p: normalised [CLS] embedding stacked with the max-pooled embedding."""
        x = self.forward_tokens(xyz)
        return torch.stack([x[:, 0], x[:, 1:].amax(dim=1)], dim=1)


# ----------------------------------------------------------------------------
# predictor H_p2i
# ----------------------------------------------------------------------------


def sincos_1d(dim: int, pos: np.ndarray) -> np.ndarray:
    omega = 1.0 / 10000 ** (np.arange(dim // 2, dtype=np.float64) / (dim / 2.0))
    out = np.einsum("m,d->md", pos.reshape(-1).astype(np.float64), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def view_pose_table(dim: int, n_yaw: int, n_pitch: int) -> np.ndarray:
    """2-D sin-cos encoding of (yaw index, pitch index), as I-JEPA encodes the
    (row, column) of a target patch. Row v of the table is view v of the grid
    (view index = yaw_index * n_pitch + pitch_index)."""
    yaw_idx, pitch_idx = np.meshgrid(np.arange(n_yaw), np.arange(n_pitch), indexing="ij")
    emb = np.concatenate([sincos_1d(dim // 2, yaw_idx), sincos_1d(dim // 2, pitch_idx)], axis=1)
    return emb.astype(np.float32)


class P2IPredictor(nn.Module):
    def __init__(
        self,
        enc_dim: int = 192,
        dim: int = 192,
        depth: int = 12,
        heads: int = 3,
        target_dim: int = 768,
        n_yaw: int = 6,
        n_pitch: int = 6,
        use_pose: bool = True,
        n_context: int = 2,
    ):
        super().__init__()
        self.ctx_proj = nn.Linear(enc_dim, dim)
        self.ctx_embed = nn.Parameter(torch.zeros(1, n_context, dim))
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        pose = torch.from_numpy(view_pose_table(dim, n_yaw, n_pitch))
        if not use_pose:  # paper's "No Latent Info" ablation: fixed zero vector
            pose = torch.zeros_like(pose)
        self.register_buffer("pose", pose)
        self.blocks = nn.ModuleList([Block(dim, heads, 4.0, 0.0) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, target_dim)
        self.apply(_init_weights)
        nn.init.trunc_normal_(self.ctx_embed, std=0.02)
        nn.init.trunc_normal_(self.query, std=0.02)

    def forward(self, context: torch.Tensor, view_idx: torch.Tensor) -> torch.Tensor:
        """context (B, 2, enc_dim), view_idx (B, L) -> predictions (B, L, target_dim)."""
        c = self.ctx_proj(context) + self.ctx_embed
        q = self.query + self.pose[view_idx]
        x = torch.cat([c, q], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x[:, c.shape[1]:]))


# ----------------------------------------------------------------------------
# frozen teacher I
# ----------------------------------------------------------------------------


class FrozenImageTeacher(nn.Module):
    """Frozen DINOv2 ViT-B/14 returning the normalised [CLS] embedding (768-d)."""

    def __init__(self, weights_path: str, repo_path: str = "data/downloads/dinov2-main"):
        super().__init__()
        import os
        import sys
        from pathlib import Path

        repo = Path(repo_path)
        if not repo.exists():
            raise FileNotFoundError(f"DINOv2 repo not found at {repo}; run scripts/download.sh first")
        if not Path(weights_path).exists():
            raise FileNotFoundError(f"DINOv2 weights not found at {weights_path}; run scripts/download.sh first")
        os.environ.setdefault("XFORMERS_DISABLED", "1")
        sys.path.insert(0, str(repo.resolve()))
        from dinov2.hub.backbones import dinov2_vitb14

        self.encoder = dinov2_vitb14(pretrained=True, weights=str(Path(weights_path).resolve()))
        self.out_dim = 768
        self.mode = "dinov2_vitb14"
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406], device=images.device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=images.device)[None, :, None, None]
        return self.encoder((images - mean) / std).flatten(1)


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------


@dataclass
class ModelConfig:
    num_group: int = 64
    group_size: int = 32
    enc_dim: int = 192
    enc_depth: int = 18
    enc_heads: int = 3
    drop_path: float = 0.1
    pred_dim: int = 192
    pred_depth: int = 12
    pred_heads: int = 3
    use_pose: bool = True


def build_models(target_dim: int, cfg: ModelConfig, n_yaw: int = 6, n_pitch: int = 6):
    encoder = PointEncoder(cfg.num_group, cfg.group_size, cfg.enc_dim, cfg.enc_depth, cfg.enc_heads, cfg.drop_path)
    predictor = P2IPredictor(
        cfg.enc_dim, cfg.pred_dim, cfg.pred_depth, cfg.pred_heads, target_dim, n_yaw, n_pitch, cfg.use_pose
    )
    return encoder, predictor


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def export_encoder(encoder: PointEncoder, path) -> torch.jit.ScriptModule:
    """Script the encoder (eval mode, float32, CPU) and save it as a submission."""
    import copy

    enc = copy.deepcopy(encoder).float().cpu().eval()
    scripted = torch.jit.script(enc)
    with torch.no_grad():
        probe = torch.randn(2, 2048, 3)
        a = enc(probe)
        b = scripted(probe)
        if not torch.allclose(a, b, atol=1e-4, rtol=1e-4):
            raise RuntimeError("scripted encoder disagrees with eager encoder")
    scripted.save(str(path))
    return scripted
