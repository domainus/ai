"""FP32 LoRA branch on Qwen's frozen last MLP. Read two vocabulary logits."""

from hashlib import sha256
import json
from math import sqrt

import numpy as np
import torch

from .domain import seed
from .factor_model import CACHE
from .factor_search import CONTEXT


class Head:
    def __init__(self, path=CACHE, *, contexts=CONTEXT):
        self.meta = json.loads((path/"receipt.json").read_text())
        with np.load(path/"last.npz") as f:
            if not np.array_equal(contexts, f["contexts"]):
                raise ValueError("wrong prompt order")
            self.core = torch.from_numpy(f["core"])
            self.x = torch.from_numpy(f["feature"])
            w = (f["weight"][0]-f["weight"][1])*f["norm"]
            self.read = torch.from_numpy(w)
            self.eps = float(f["eps"])
            original = -np.diff(f["logits"]).ravel()
        # Use (I - mm') A in the low-rank update. This keeps the common
        # input direction fixed and requires no extra prompt at inference.
        self.mean = torch.nn.functional.normalize(self.x.mean(0),dim=0)
        self.residual = self.x-torch.outer(self.x@self.mean,self.mean)
        self.base = self.logits(self.core)
        self.meta["float_delta"] = float(abs(original-self.base.numpy()).max())
        self.meta["base_sha256"] = sha256(self.base.numpy().tobytes()).hexdigest()

    def logits(self, h):
        return (h@self.read)/torch.sqrt((h*h).mean(-1)+self.eps)

    def init(self, key, rank=8):
        rng = torch.Generator().manual_seed(seed("down", key))
        a = torch.randn(self.x.shape[1],rank,generator=rng)/sqrt(self.x.shape[1])
        b = torch.zeros(rank,self.core.shape[1])
        return a.requires_grad_(), b.requires_grad_()

    def __call__(self, w, project=True):
        a,b = w
        v = self.residual if project else self.x
        return self.logits(self.core+((v@a)@b)*(16/a.size(1)))


def digest(w):
    return sha256(b"".join(t.detach().numpy().tobytes() for t in w)).hexdigest()
