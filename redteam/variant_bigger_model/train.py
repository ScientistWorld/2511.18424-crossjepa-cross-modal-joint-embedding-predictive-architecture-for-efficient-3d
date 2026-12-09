"""Better variant (stronger model, still far inside the paper's 14.1M budget):
the reference CrossJEPA training code with 64 point groups (the paper's value)
instead of 32, embedding 192 (paper) instead of 128, 8 encoder layers and 4
predictor layers. Everything else is the unmodified method/train_crossjepa.py.
"""
import functools
import sys

sys.path.insert(0, "/home/user")
import method.train_crossjepa as T  # noqa: E402
from method.models import ModelConfig  # noqa: E402

T.ModelConfig = functools.partial(ModelConfig, n_clusters=64)
T.main()
