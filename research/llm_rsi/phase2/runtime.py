"""Deterministic runtime and non-pickled checkpoint transport for the GPU study."""

from contextlib import nullcontext
from dataclasses import asdict, astuple
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .model import Transformer


def configure(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise RuntimeError("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before Python starts")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if torch.cuda.get_device_capability() != (12, 0) or not torch.cuda.is_bf16_supported():
            raise RuntimeError("expected SM 120 and BF16")


def environment(device):
    return dict(python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), device=device,
                gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                sources={p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))})


def seed(*names):
    raw = json.dumps(names, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return int.from_bytes(sha256(raw).digest()[:8], "big")


def rng(*names):
    return np.random.Generator(np.random.PCG64(seed(*names)))


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


def tensor(array, device, dtype=torch.long):
    return torch.as_tensor(array, device=device, dtype=dtype)


def write(path, obj):
    raw = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n"
    with path.open("x") as f:
        f.write(raw)


def sha(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def save(path, **values):
    for name, x in values.items():
        a = np.asarray(x)
        if a.dtype.kind not in "ibuf" or (a.dtype.kind == "f" and not np.isfinite(a).all()):
            raise ValueError(f"non-numeric or nonfinite field {name}")
    with path.open("xb") as fp:
        np.savez(fp, **values)


def save_model(path, net, *, half=False):
    dtype = torch.float16 if half else torch.float32
    save(path, __shape__=np.array(astuple(net.shape), dtype=np.int64),
         **{k: p.detach().to(device="cpu", dtype=dtype).numpy() for k, p in net.state_dict().items()})
    return sha(path)


def restore(path, shape, device, *, pilot=False, half=False):
    net = Transformer(shape)
    with np.load(path, allow_pickle=False) as f:
        if "__shape__" in f.files:
            if not np.array_equal(f["__shape__"], astuple(shape)):
                raise ValueError("architecture mismatch")
        elif pilot:
            # The first public pilot predated embedded geometry.
            config = path.parent/"config.json"
            contents = json.loads((path.parent/"manifest.json").read_bytes())
            if (contents[config.name] != sha(config) or contents[path.name] != sha(path)
                    or json.loads(config.read_bytes())["shape"] != asdict(shape)):
                raise ValueError("unbound pilot architecture")
        else:
            raise ValueError("checkpoint needs architecture")
        state = {k: torch.from_numpy(f[k]) for k in f.files if k != "__shape__"}
    for k, v in net.state_dict().items():
        if state[k].dtype != (torch.float16 if half else v.dtype) or not torch.isfinite(state[k]).all():
            raise ValueError("invalid checkpoint")
    net.load_state_dict(state, strict=True, assign=not half)
    return net.to(device).eval()


def manifest(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
