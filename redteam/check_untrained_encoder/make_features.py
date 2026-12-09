"""Weakest variant of the method (0 epochs): the reference encoder at its
seed-0 initialisation, never trained. Metadata keeps the architecture's
parameter count and reports 0 epochs.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/redteam")
from method.models import ModelConfig, build_models, count_params  # noqa: E402
from method.train_crossjepa import seed_everything, write_features  # noqa: E402
from rt_npz import modelnet40  # noqa: E402

out = Path(sys.argv[1])
seed_everything(0)
data = modelnet40()
enc, pred = build_models(768, ModelConfig(embed_dim=128, encoder_depth=4, predictor_depth=3))
dev = "cuda" if torch.cuda.is_available() else "cpu"
enc.to(dev)
meta = {"method": "untrained_encoder", "pretrain_params_M": (count_params(enc) + count_params(pred)) / 1e6,
        "point_encoder_params_M": count_params(enc) / 1e6, "epochs": 0, "seed": 0}
write_features(enc, data["points"], data["labels"], data["splits"], out / "features.npz", 64, dev, meta)
print(json.dumps(meta), flush=True)
