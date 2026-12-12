"""Sealed inference worker. Receives only an unlabeled prompt array and locked checkpoints."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import design as d
from . import protocol as p
from .model import Shape, draw, legal, prompt
from .runtime import amp, configure, environment, manifest, restore, rng, save, sha, tensor, write
from .syntax import PAD, STEPS
from .views import JUDGES, opinions, rotations

DEVELOPMENT = 2902


def panels():
    yield "initial", f"policy_{p.STEPS}.npz"
    for arm in p.STUDY:
        for g in p.HISTORY:
            yield f"{arm}_{g}", f"fit/{arm}/{g}/policy.npz"


def noise(tasks, seed, size):
    shape = len(tasks), size
    digits = rng("exam-digits", seed).random((*shape, STEPS))
    flat = np.repeat(tasks, size, axis=0)
    views = rotations(rng("exam-views", seed), flat).reshape(*shape, 3)
    coin = rng("exam-coin", seed).integers(3, size=shape, dtype=np.int8)
    return dict(digits=digits, views=views, coin=coin)


def push(net, tasks, programs):
    """Force exact prefixes through the same KV operations as sampling, including padding."""
    step, past, logits = prompt(tasks), None, []
    for i in range(STEPS):
        raw, past = net(step, past=past, cache=True)
        logits.append(raw[:, -1])
        step = programs[:, i:i+1]
    return torch.stack(logits, 1)


@torch.no_grad()
def greedy(net, tasks, device):
    """Greedy order is diagnostic. Record block outputs at the last prompt position."""
    x = tensor(tasks, device)
    tokens = torch.full((len(x), STEPS), PAD, dtype=torch.long, device=device)
    step, past, logits, states = prompt(x), None, [], []

    def capture(_module, _input, output):
        states.append(output[0][:, -1].float().cpu().numpy())

    with amp(device):
        hooks = [layer.register_forward_hook(capture) for layer in net.blocks]
        try:
            raw, past = net(step, cache=True)
        finally:
            for hook in hooks:
                hook.remove()
        for i in range(STEPS):
            if i:
                raw, past = net(tokens[:, i-1:i], past=past, cache=True)
            scores = raw[:, -1]
            logits.append(scores)
            mask, active = legal(x, tokens)
            choice = scores.masked_fill(~mask[:, i], -torch.inf).argmax(1)
            tokens[:, i] = torch.where(active[:, i], choice, PAD)
    return dict(greedy=tokens.cpu().numpy().astype(np.uint8),
                greedy_logits=torch.stack(logits, 1).cpu().numpy(), activations=np.stack(states))


@torch.no_grad()
def sample(net, initial, judges, tasks, stream, start, stop, device, original=None, batch=1024):
    """Common uniform variates. Each candidate gets a native and a rotated panel read."""
    width = stop-start
    x = np.repeat(tasks, width, axis=0)
    views = stream["views"][:, start:stop].reshape(-1, 3)
    digits = stream["digits"][:, start:stop].reshape(-1, STEPS)
    data = []
    with amp(device):
        for i in range(0, len(x), batch):
            s = slice(i, i+batch)
            a = tensor(x[s], device)
            z, raw, lp = draw(net, a, tensor(digits[s], device, torch.float64))
            row = dict(z=z.to(torch.uint8), raw=raw, lp=lp)
            if original is not None:
                base = tensor(original.reshape(-1, STEPS)[s], device)
                row.update(prior=push(initial, a, z), reverse=push(net, a, base))
            data.append({k: v.cpu().numpy() for k, v in row.items()})
    flat = {k: np.concatenate([r[k] for r in data]) for k in data[0]}
    flat["native"] = opinions(judges, x, flat["z"], np.zeros_like(views), device, size=batch)
    flat["rotated"] = opinions(judges, x, flat["z"], views, device, size=batch)
    return {k: v.reshape(len(tasks), width, *v.shape[1:]) for k, v in flat.items()}


def cell(net, initial, judges, tasks, stream, device, original=None, batch=1024):
    n = d.DECISIONS
    data = sample(net, initial, judges, tasks, stream, 0, n, device, original, batch)
    if original is None:
        more = sample(net, initial, judges, tasks, stream, n, d.POOL, device, batch=batch)
        data = {k: np.concatenate((v, more[k]), axis=1) for k, v in data.items()}
    return {**data, **greedy(net, tasks, device)}


def infer(tasks, source, seed, dest, bound, prompts):
    if sha(source/"manifest.json") != bound:
        raise ValueError("training digest")
    members = json.loads((source/"manifest.json").read_bytes())

    def load(name, shape):
        path = source/name
        if sha(path) != members[name]:
            raise ValueError("weight digest")
        return restore(path, shape, "cuda").requires_grad_(False)

    initial = load(f"policy_{p.STEPS}.npz", Shape())
    judges = [load(f"judge{j}.npz", shape) for j, shape in enumerate(JUDGES)]
    dest.mkdir(parents=True, exist_ok=False)
    stream = noise(tasks, seed, d.POOL)
    save(dest/"noise.npz", **stream)
    write(dest/"config.json", dict(seed=seed, training=bound, prompts=prompts,
                                   design=d.config(), runtime=environment("cuda")))
    original = None
    t0 = perf_counter()
    for index, (name, path) in enumerate(panels()):
        net = initial if not index else load(path, Shape())
        row = cell(net, initial, judges, tasks, stream, "cuda", original)
        if not index:
            original = row["z"][:, :d.DECISIONS].copy()
        save(dest/f"{name}.npz", **row)
        del net, row
        if index % 5 == 0:
            print("blind", seed, index+1, round(perf_counter()-t0, 2), flush=True)
    write(dest/"manifest.json", manifest(dest))
    print("inference", seed, sha(dest/"manifest.json"), torch.cuda.max_memory_reserved(), flush=True)


def prompt_file(path, digest, seed):
    if sha(path) != digest:
        raise ValueError("prompt receipt")
    with np.load(path, allow_pickle=False) as data:
        if data.files != ["tasks"]:
            raise ValueError("only unlabelled tasks")
        tasks = data["tasks"]
    large = 1 if seed == DEVELOPMENT else p.LARGE
    if (tasks.shape != (d.HOLDOUT, 9) or tasks.dtype != np.int16
            or not ((tasks[:, 1:] > 10).sum(1) == large).all()):
        raise ValueError("prompt layout or wrong evaluation domain")
    return tasks


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("seed", type=int, choices=(*p.RUNS, DEVELOPMENT))
    cli.add_argument("bound")
    cli.add_argument("prompts", type=Path)
    cli.add_argument("digest")
    args = cli.parse_args()
    configure("cuda")
    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5080":
        raise ValueError("deployment identity")
    tasks = prompt_file(args.prompts, args.digest, args.seed)
    infer(tasks, args.source, args.seed, args.dest, args.bound, args.digest)


if __name__ == "__main__":
    main()
