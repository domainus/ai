"""Public training process. Only public inputs, locked seeds and a fresh output directory."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import design as d
from . import protocol, public, teach
from .loop import visit
from .model import Shape, Transformer
from .pilot import fit_policy
from .runtime import configure, environment, manifest, restore, rng, save, seed, sha, write


def teaching(run, g):
    x, z = public.problems(rng("study-labels", run, g), d.SUPERVISED, d.ARITIES, role="anchor")
    tasks, _ = public.problems(rng("study-tasks", run, g), d.GROUPS, d.ARITIES, role="query")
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


def config(run):
    if (run not in protocol.RUNS or d.ARMS != protocol.STUDY or d.WIDTHS != protocol.K
            or d.HOLDOUT != len(protocol.CELLS)*protocol.PER_CELL
            or d.GENERATIONS != len(protocol.HISTORY)):
        raise ValueError("study mismatch")
    return dict(study="phase2-trial1", seed=run, design=d.config(), roles=public.ROLES,
                steps=protocol.STEPS, peak=protocol.POLICY_PEAK, judge_peak=protocol.JUDGE_PEAK,
                expense={a: d.work(a) for a in d.ARMS}, runtime=environment("cuda"))


def train(folder, run):
    settings = config(run)
    folder.mkdir(parents=True, exist_ok=False)
    write(folder/"config.json", settings)
    steps = protocol.STEPS
    torch.manual_seed(seed("trial1-policy", run))
    policy = Transformer().to("cuda")
    fit_policy(folder, policy, steps, d.BATCH, protocol.POLICY_PEAK, run, "cuda", {steps},
               role="foundation")
    policy.eval().requires_grad_(False)
    judges = [teach.fit(folder, policy, j, steps, d.BATCH, protocol.JUDGE_PEAK, run, "cuda",
                        role="judge") for j in range(3)]
    banks = [teaching(run, g) for g in protocol.HISTORY]
    for i, (x, (a, y)) in enumerate(banks, 1):
        save(folder/f"public_{i}.npz", tasks=x, anchors=a, answers=y)
    for arm in d.ARMS:
        net = restore(folder/f"policy_{steps}.npz", Shape(), "cuda")
        fit(folder/"fit"/arm, net, policy, judges, banks, arm, run, "cuda")
        del net
    write(folder/"manifest.json", manifest(folder))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("run", type=int, choices=protocol.RUNS)
    args = p.parse_args()
    configure("cuda")
    start = perf_counter()
    train(args.folder, args.run)
    print("complete", args.run, sha(args.folder/"manifest.json"),
          "seconds", round(perf_counter()-start, 2),
          "reserved", torch.cuda.max_memory_reserved(), flush=True)


if __name__ == "__main__":
    main()
