"""Model matrix and centered prompt spectra. Count singular values, not squared values."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import protocol as p
from .runtime import manifest, save, sha, write


def singular(matrix):
    w = np.asarray(matrix, dtype=np.float64)
    if w.ndim != 2 or min(w.shape) < 1 or not np.isfinite(w).all():
        raise ValueError("matrix")
    # Forming a Gram matrix loses precision at the exact null direction after centering.
    values = np.linalg.svd(w, compute_uv=False)
    if (not np.isfinite(values).all()
            or not np.isclose(values @ values, np.sum(w*w), rtol=1e-10, atol=1e-14)):
        raise ArithmeticError("singular values")
    return values


def effective(values):
    v = np.asarray(values, dtype=np.float64)
    if (v.ndim != 1 or v.size == 0 or not np.isfinite(v).all()
            or (v < 0).any() or (np.diff(v) > 0).any()):
        raise ValueError("singular value sequence")
    if v[0] == 0:
        return 0.
    weights = v[v > 0]/v.sum()
    return float(np.exp(-weights @ np.log(weights)))


def activation_spectra(a):
    if a.ndim != 3 or a.shape[1] < 2:
        raise ValueError("layers, prompts, width")
    a = a.astype(np.float64)
    return {f"block{i}": singular(w-w.mean(0)) for i, w in enumerate(a)}


def matrices(layers, outputs):
    names = {"token.weight": (144, 768), "position.weight": (28, 768), "readout.weight": (outputs, 768)}
    for i in range(layers):
        for suffix, shape in (("qkv", (2304, 768)), ("proj", (768, 768)),
                              ("ff.1", (3072, 768)), ("ff.3", (768, 3072))):
            names[f"blocks.{i}.{suffix}.weight"] = shape
    return names


def inspect(path, layers, outputs):
    required = matrices(layers, outputs)
    entries = {}
    with np.load(path, allow_pickle=False) as f:
        if not np.array_equal(f["__shape__"], (layers, 768, 12, outputs)):
            raise ValueError("checkpoint architecture")
        for name in f.files:
            if name == "__shape__":
                continue
            w = f[name]
            if w.dtype != np.float32 or not np.isfinite(w).all():
                raise ValueError("checkpoint precision")
            if w.ndim == 1:
                continue
            if required.get(name) != w.shape:
                raise ValueError("matrix shape")
            entries[name] = singular(w)
    if required.keys() != entries.keys():
        raise ValueError("missing matrices")
    return entries


def checkpoints():
    yield "initial", f"policy_{p.STEPS}.npz", 8, 12
    for arm in p.STUDY:
        for g in p.HISTORY:
            yield f"{arm}/{g}", f"fit/{arm}/{g}/policy.npz", 8, 12
    for i, layers in enumerate((2, 3, 3)):
        yield f"judge{i}", f"judge{i}.npz", layers, 4


def measure(root, dest, seed):
    source = root/"trained"/str(seed)
    digest = sha(root/f"repeats/{seed}.json")
    if sha(source/"manifest.json") != digest:
        raise ValueError("unmatched training copy")
    files = json.loads((source/"manifest.json").read_bytes())
    dest.mkdir(parents=True, exist_ok=False)
    data, ranks = {}, {}
    for label, name, layers, outputs in checkpoints():
        if sha(source/name) != files[name]:
            raise ValueError("changed checkpoint")
        arrays = inspect(source/name, layers, outputs)
        ranks[label] = {k: effective(v) for k, v in arrays.items()}
        data.update({f"{label}/{k}": v for k, v in arrays.items()})
    save(dest/"spectra.npz", **data)
    write(dest/"ranks.json", dict(seed=seed, training=digest, ranks=ranks))
    write(dest/"manifest.json", manifest(dest))
    print("spectra", seed, len(data), sha(dest/"manifest.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("seed", type=int, choices=p.RUNS)
    measure(**vars(cli.parse_args()))
