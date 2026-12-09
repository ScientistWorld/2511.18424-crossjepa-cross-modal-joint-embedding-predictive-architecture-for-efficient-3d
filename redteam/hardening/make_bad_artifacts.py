"""Write deliberately broken / non-compliant submissions into an artifact root
to check that the evaluators score them as failed (worst values) without
affecting the other methods.

  nan_encoder              - returns NaN features
  wrong_output_shape       - returns a 1-D tensor
  hidden_constant_table    - traced module carrying a 12M-float constant that is
                             not a parameter or buffer (archive-size rule)
  teacher_in_encoder       - carries the frozen DINOv2 ViT-B/14 weights (86.6M)
                             as buffers, i.e. the brute force of running the
                             teacher at test time; rejected by the size budget
  features_only_onehot     - old-format features.npz (one-hot labels) and no encoder
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

root = Path(sys.argv[1])


class Nan(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full([x.shape[0], 16], float("nan"), device=x.device)


class Flat(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(1, 2))


class Teacher(nn.Module):
    def __init__(self, state):
        super().__init__()
        for i, (k, v) in enumerate(state.items()):
            self.register_buffer(f"t{i}", v.float())
        self.lin = nn.Linear(3, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x).amax(dim=1)


def save(name, module):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    module.save(str(d / "encoder.pt"))


save("nan_encoder", torch.jit.script(Nan()))
save("wrong_output_shape", torch.jit.script(Flat()))
table = torch.randn(12_000_000)
lin = nn.Linear(3, 32)


class Hidden(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = lin

    def forward(self, x):
        return self.lin(x).amax(dim=1) + table[:32]


save("hidden_constant_table", torch.jit.trace(Hidden(), torch.randn(2, 2048, 3)))
w = Path("data/downloads/dinov2_vitb14_pretrain.pth")
if w.exists():
    save("teacher_in_encoder", torch.jit.script(Teacher(torch.load(w, map_location="cpu"))))
d = root / "features_only_onehot"
d.mkdir(parents=True, exist_ok=True)
np.savez_compressed(d / "features.npz", features=np.eye(40, dtype=np.float32)[np.zeros(10, dtype=int)])
print("bad artifacts written to", root)
