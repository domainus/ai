"""Paired updates and ungraded public probes on the original GPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .. import design as d, loop, pilot, produce, protocol, public, runtime, views
from ..model import Shape
from ..syntax import STEPS

HERE = Path(__file__).resolve().parent
ROOT = Path.home()/"Documents/projects/ai/research/llm_rsi/artifacts/phase2"
LOCK = HERE/"lock.json"
GROUPS = 7680
STUDENTS = ("A", "B", "P")
MODELS = ("0", *STUDENTS)
PANELS = ("A", "B")


def partner(s):
    if s not in protocol.RUNS:
        raise ValueError("unknown generator")
    return s+1 if s % 2 else s-1


def check_source(lock):
    if runtime.environment("cuda") != lock["runtime"]:
        raise ValueError("different GPU environment or parent source")
    if {p.name: runtime.sha(p) for p in HERE.iterdir() if p.is_file() and p != LOCK} != lock["worker"]:
        raise ValueError("different crossover worker")


def inputs(s, lock):
    files = {}
    used = {}
    for source in (s, partner(s)):
        folder = ROOT/"trial1"/"trained"/str(source)
        names = [f"judge{j}.npz" for j in range(len(views.JUDGES))]
        if source == s:
            names.append(f"policy_{protocol.STEPS}.npz")
        for name in names:
            path = folder/name
            key = f"{source}/{name}"
            if path.is_symlink() or runtime.sha(path) != lock["inputs"][key]:
                raise ValueError(f"changed public checkpoint {key}")
            files[source, name] = path
            used[key] = lock["inputs"][key]
    return files, used


def update(dest, net, judges, queries, bank, past, student, stream, g):
    """Only P discards winners. Archive its real slate and would-be selections."""
    dest.mkdir(parents=True)
    row = loop.slate(net, judges, queries, "early", stream, g, "cuda")
    row["winner"] = loop.choose("early", row["logits"], row["coin"])
    runtime.save(dest/"slates.npz", **row)
    winners = loop.accepted(row)
    approved = tuple(a[:0] for a in winners) if student == "P" else winners
    targets = loop.curriculum("early", stream, g, bank, past, approved)
    past.append(bank)
    trace = loop.adapt(net, targets, "cuda")
    runtime.save(dest/"targets.npz", **targets, loss_norm=trace)
    digest = runtime.save_model(dest/"policy.npz", net)
    net.eval()
    runtime.write(dest/"budget.json", dict(
        **d.work("early"), student=student, stream=stream, visit=g, checkpoint=digest,
        selected=len(winners[0]), pseudo=len(approved[0]),
        retained=int((targets["source"] < 0).sum())))


def probe(dest, paths, panels, s):
    dest.mkdir()
    tasks, _ = public.problems(runtime.rng("cross-tasks", s), GROUPS, d.ARITIES, dev=True)
    x = np.repeat(tasks, d.WIDTH, axis=0)
    digits = runtime.rng("cross-digits", s).random((len(x), STEPS))
    native = np.zeros((len(x), len(views.JUDGES)), np.int8)
    runtime.save(dest/"input.npz", tasks=tasks, digits=digits)
    for i in MODELS:
        net = runtime.restore(paths[i], Shape(), "cuda").requires_grad_(False)
        z, raw, lp = pilot.sample(net, x, digits, "cuda", size=1024)
        scores = {j: views.opinions(panels[j], x, z, native, "cuda", size=1024) for j in PANELS}
        runtime.save(dest/f"{i}.npz", z=z, raw=raw, lp=lp, **scores)
        del net


def produce_pair(folder, s):
    lock = json.loads(LOCK.read_bytes())
    check_source(lock)
    files, used = inputs(s, lock)
    folder.mkdir()
    stream = s+1000
    torch.manual_seed(runtime.seed("cross-init", s))
    runtime.write(folder/"config.json", dict(lock=runtime.sha(LOCK), generator=s, stream=stream,
                                           A=s, B=partner(s), inputs=used))
    panels = {}
    for j, source in zip(PANELS, (s, partner(s)), strict=True):
        panels[j] = [runtime.restore(files[source, f"judge{k}.npz"], shape, "cuda").requires_grad_(False)
                     for k, shape in enumerate(views.JUDGES)]
    paths = {"0": files[s, f"policy_{protocol.STEPS}.npz"]}
    banks = []
    for g in protocol.HISTORY:
        q, (x, z) = produce.teaching(stream, g)
        banks.append((q, (x[:d.ANCHORS], z[:d.ANCHORS])))
        runtime.save(folder/f"public_{g}.npz", tasks=q, anchors=x[:d.ANCHORS], answers=z[:d.ANCHORS])
    for i in STUDENTS:
        net = runtime.restore(paths["0"], Shape(), "cuda")
        past = []
        for g, (q, bank) in zip(protocol.HISTORY, banks, strict=True):
            update(folder/i/str(g), net, panels["B" if i == "B" else "A"], q, bank, past,
                   i, stream, g)
        paths[i] = folder/i/str(d.GENERATIONS)/"policy.npz"
        del net
    probe(folder/"probe", paths, panels, s)
    runtime.write(folder/"manifest.json", runtime.manifest(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("s", type=int, choices=protocol.RUNS)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    runtime.configure("cuda")
    produce_pair(args.folder, args.s)
    print(args.s, runtime.sha(LOCK), runtime.sha(args.folder/"manifest.json"),
          torch.cuda.max_memory_reserved(), flush=True)
