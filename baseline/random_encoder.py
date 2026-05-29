from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.synthetic_shapes import load_or_create
from method.models import ModelConfig, build_models, count_params
from method.train_crossjepa import write_features


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/synthetic_modelnet.npz")
    p.add_argument("--output", default="checkpoints/random_encoder")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--encoder-depth", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    data = load_or_create(args.data)
    cfg = ModelConfig(embed_dim=args.embed_dim, encoder_depth=args.encoder_depth)
    encoder, _ = build_models(128, cfg)
    encoder.to(args.device)
    meta = {"method": "random_encoder", "pretrain_params_M": count_params(encoder) / 1e6, "epochs": 0, "target_cache_used": 0}
    out = Path(args.output)
    write_features(encoder, data["points"], data["labels"], data["splits"], out / "features.npz", args.batch_size, args.device, meta)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
