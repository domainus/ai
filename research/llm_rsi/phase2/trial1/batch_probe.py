"""Post-hoc BF16 experiment. Force existing public programs with two batch sizes."""

import json
from pathlib import Path

import numpy as np
import torch

from ..deploy import DEVELOPMENT, prompt_file, push
from ..model import Shape, legal
from ..runtime import amp, configure, environment, restore, sha, tensor

HERE = Path(__file__).resolve().parent
REHEARSAL = "8a3238d0bcdb2140eb582ad21f1a268235358870afb45546369f56f7faa25bc4"


def checked(file, expected):
    if sha(file) != expected:
        raise ValueError(f"wrong digest for {file.name}")
    return file


@torch.no_grad()
def compare(net, tasks, programs, archived, original_size):
    # The 96 records always occupy the same leading positions. Only padding varies.
    x, y = tensor(tasks, "cuda"), tensor(programs, "cuda")
    mask, active = legal(x, y)
    live = (mask & active[:, :, None]).cpu().numpy()
    values = {}
    for size in (96, 1024):
        indices = torch.arange(size, device=x.device) % len(x)
        with amp("cuda"):
            values[size] = push(net, x[indices], y[indices])[:len(x)].cpu().numpy()
    original = values[original_size]
    if not np.isfinite(archived).all() or not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("nonfinite logits")
    error = np.where(live, np.abs(values[96] - values[1024]), 0.)
    tops = [np.where(mask.cpu().numpy(), v, -np.inf).argmax(-1) for v in values.values()]
    return dict(archived_batch=original_size,
                same_batch_mismatches=int(((archived != original) & live).any((1, 2)).sum()),
                cross_batch_mismatches=int((error > 0).any((1, 2)).sum()),
                root=int((error[:, 0] > 0).any(1).sum()),
                changed_argmax=int(((tops[0] != tops[1]) & active.cpu().numpy()).any(1).sum()),
                max_abs=float(error.max()))


def probe():
    info = json.loads(checked(HERE / "rehearsal.json", REHEARSAL).read_bytes())
    configure("cuda")
    runtime = environment("cuda")
    if runtime["sources"] != info["worker"] or runtime["gpu"] != "NVIDIA GeForce RTX 5080":
        raise ValueError("stage only the eight original worker modules on Bazzite")
    root = Path.home() / "Documents/projects/ai/research/llm_rsi/artifacts/phase2/trial1"
    public = root / "development"
    tasks = prompt_file(public / "prompts.npz", info["prompts"], DEVELOPMENT)
    source = root / "trained/3101"
    inputs = public / "blind/2902"
    weights = json.loads(checked(source / "manifest.json", info["training"]).read_bytes())
    files = json.loads(checked(inputs / "manifest.json", info["inference"]).read_bytes())
    results = {}
    for label, path in (("initial", "policy_4096.npz"), ("early_5", "fit/early/5/policy.npz")):
        net = restore(checked(source / path, weights[path]), Shape(), "cuda").requires_grad_(False)
        name = label + ".npz"
        with np.load(checked(inputs / name, files[name]), allow_pickle=False) as f:
            results[label] = dict(
                greedy=compare(net, tasks, f["greedy"], f["greedy_logits"], 96),
                first_sample=compare(net, tasks, f["z"][:, 0], f["raw"][:, 0], 1024))
        del net
    return dict(rehearsal=REHEARSAL, code=sha(Path(__file__)), runtime=runtime, tasks=len(tasks),
                post_hoc=True, results=results)


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2, sort_keys=True, allow_nan=False))
