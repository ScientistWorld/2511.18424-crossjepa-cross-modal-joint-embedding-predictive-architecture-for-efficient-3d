"""Better-variant candidate (no retraining): the same pretrained CrossJEPA
encoder, but the probe feature reads cls + mean + max from blocks 6, 12 and 18
(each passed through the final LayerNorm) instead of the last block only.
Same weights, same 8.43M stored values; feature dimension 1728."""
import argparse
import sys
from pathlib import Path
from typing import List

import torch

sys.path.insert(0, "/home/user")
from method.models import PointEncoder, export_encoder  # noqa: E402


class MultiLayerEncoder(PointEncoder):
    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        xyz = xyz.float()
        neigh, centres = self.group(xyz)
        tokens = self.tokenizer(neigh)
        pos = self.pos_embed(centres)
        b = xyz.shape[0]
        x = torch.cat([self.cls_token.expand(b, -1, -1), tokens], dim=1)
        p = torch.cat([self.cls_pos.expand(b, -1, -1), pos], dim=1)
        feats: List[torch.Tensor] = []
        i = 0
        for blk in self.blocks:
            x = blk(x + p)
            i += 1
            if i == 6 or i == 12 or i == 18:
                h = self.norm(x)
                patch = h[:, 1:]
                feats.append(h[:, 0])
                feats.append(patch.mean(dim=1))
                feats.append(patch.amax(dim=1))
        return torch.cat(feats, dim=-1)


ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--output", required=True)
args = ap.parse_args()
out = Path(args.output)
if (out / "encoder.pt").exists():
    sys.exit(0)
state = torch.load(args.model, map_location="cpu")
enc = MultiLayerEncoder()
enc.load_state_dict(state["encoder"])
out.mkdir(parents=True, exist_ok=True)
export_encoder(enc, out / "encoder.pt")
print(f"saved {out}/encoder.pt", flush=True)
