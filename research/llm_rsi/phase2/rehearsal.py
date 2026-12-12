"""Unregistered development run. Fit on the public partition and score a disjoint public slice."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import design as d
from . import public
from .loop import visit
from .model import Shape
from .pilot import fixed_dev, sample
from .profile import load_models
from .runtime import configure, environment, manifest, restore, rng, save, write
from .search import hit
from .syntax import STEPS


def teaching(run, g):
    x, z = public.problems(rng("study-labels", run, g), d.SUPERVISED, d.ARITIES)
    tasks, _ = public.problems(rng("study-tasks", run, g), d.GROUPS, d.ARITIES)
    return tasks, (x, z)


def privilege(x, y):
    return public.grade(x, y) == public.EXACT


def fit(folder, net, teacher, judges, banks, arm, run, device):
    history = []
    for g, (queries, (x, z)) in enumerate(banks, start=1):
        p = teacher if arm == "frozen" else net
        bank = (x, z) if arm == "sft" else (x[:d.ANCHORS].copy(), z[:d.ANCHORS].copy())
        row = visit(folder/str(g), net, p, judges, queries, bank, history, arm, run, g, device,
                    privileged=privilege if arm == "perfect" else None)
        print("visit", arm, g, row.get("taught", 0), round(row["loss"], 5), flush=True)


def evaluate(root, net, tasks, digits, device):
    root.mkdir(parents=True, exist_ok=False)
    x = np.repeat(tasks, 64, axis=0)
    z, raw, lp = sample(net, x, digits, device)
    flags = public.grade(x, z)
    save(root/"dev.npz", tasks=tasks, digits=digits, z=z, raw=raw, lp=lp, labels=flags)
    counts = (flags == public.EXACT).reshape(len(tasks), 64).sum(1)
    return [float(hit(64, counts, k).mean()) for k in d.WIDTHS]


def run(folder, base, run=2401, device="cuda"):
    configure(device)
    folder.mkdir(parents=True, exist_ok=False)
    teacher, judges = load_models(base, device)
    teacher.requires_grad_(False)
    config = dict(seed=run, design=d.config(), runtime=environment(device))
    write(folder/"config.json", config)
    banks = [teaching(run, g) for g in range(1, d.GENERATIONS+1)]
    for i, (x, (a, y)) in enumerate(banks):
        save(folder/f"public_{i+1}.npz", tasks=x, anchors=a, answers=y)
    t0 = perf_counter()
    for arm in d.ARMS:
        net = restore(base/"teacher-2101/policy_4096.npz", Shape(), device, pilot=True)
        fit(folder/"fit"/arm, net, teacher, judges, banks, arm, run, device)
        del net
        print("fit", arm, "elapsed", round(perf_counter()-t0, 2), flush=True)
    tasks = fixed_dev(rng("rehearsal", run), 16)
    tasks = tasks[(tasks[:, 1:] > 0).sum(1) >= 4]
    digits = rng("public-deployment", run).random((64*len(tasks), STEPS))
    result = {"warm": evaluate(folder/"dev"/"warm", teacher, tasks, digits, device)}
    print("warm", result["warm"], flush=True)
    for arm in d.ARMS:
        result[arm] = []
        for g in range(1, d.GENERATIONS+1):
            net = restore(folder/"fit"/arm/str(g)/"policy.npz", Shape(), device, half=True)
            score = evaluate(folder/"dev"/arm/str(g), net, tasks, digits, device)
            row = {"pass": score}
            if arm in d.RECURSIVE:
                with np.load(folder/"fit"/arm/str(g)/"slates.npz", allow_pickle=False) as data:
                    valid = privilege(np.repeat(data["queries"], d.WIDTH, axis=0), data["z"])
                    keep = data["winner"] >= 0
                    ix = np.flatnonzero(keep)*d.WIDTH+data["winner"][keep]
                    row.update(accepted=len(ix), valid=int(valid[ix].sum()), draws=int(valid.sum()))
            result[arm].append(row)
        print("public", arm, np.round([r["pass"] for r in result[arm]], 4).tolist(), flush=True)
    write(folder/"summary.json", result)
    write(folder/"manifest.json", manifest(folder))
    print("seconds", round(perf_counter()-t0, 2), "memory", torch.cuda.max_memory_allocated(),
          torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("base", type=Path)
    run(**vars(parser.parse_args()))
