from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.synthetic_shapes import load_or_create


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/synthetic_modelnet.npz")
    p.add_argument("--output", default="checkpoints/random_encoder")
    p.add_argument("--feature-dim", type=int, default=384)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    data = load_or_create(args.data)
    rng = np.random.default_rng(args.seed)
    features = rng.normal(size=(len(data["labels"]), args.feature_dim)).astype("float32")
    meta = {"method": "random_encoder", "pretrain_params_M": 0.0, "epochs": 0, "target_cache_used": 0}
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "features.npz",
        features=features,
        labels=data["labels"],
        splits=data["splits"],
        metadata=json.dumps(meta),
    )
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
