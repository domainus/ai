"""Train three distinct public verifiers. The policy step has no path to these labels."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import public
from .model import Shape, Transformer, judge_loss
from .pilot import ARITIES, sample, schedule, update
from .runtime import (amp, configure, environment, manifest, restore, rng, save,
                      save_model, seed, sha, tensor, write)
from .syntax import ADD, PAD, SLOTS, STEPS
from .views import JUDGES, opinions, probabilities, rotations


def mutate(stream, answers, swap):
    """Corrupt an operator or exchange two operand tokens. Some solutions survive."""
    z = answers.copy()
    rows = np.arange(len(z))
    if swap:
        order = np.where(z < SLOTS, stream.random(z.shape), 2.).argsort(1)
        i, j = order[:, 0], order[:, 1]
        z[rows, i], z[rows, j] = z[rows, j], z[rows, i]
    else:
        choose = np.where((z >= ADD) & (z < PAD), stream.random(z.shape), 2.).argmin(1)
        z[rows, choose] = ADD+(z[rows, choose]-ADD+stream.integers(1, 4, len(z))) % 4
    return z


def examples(policy, stream, count, device, *, role=None):
    if count % 4:
        raise ValueError("unbalanced example block")
    x, z = public.problems(stream, count, ARITIES, role=role)
    m = count//4
    z[m:2*m] = mutate(stream, z[m:2*m], False)
    z[2*m:3*m] = mutate(stream, z[2*m:3*m], True)
    digits = stream.random((m, STEPS))
    z[3*m:], raw, lp = sample(policy, x[3*m:], digits, device)
    y = public.grade(x, z)
    order = stream.permutation(count)
    return dict(tasks=x, z=z, labels=y, digits=digits, raw=raw, lp=lp, order=order)


def fit(folder, policy, j, steps, batch, peak, run, device, *, role=None):
    torch.manual_seed(seed("dev-judge", run, j))
    net = Transformer(JUDGES[j]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=peak, weight_decay=.1, betas=(.9, .95),
                            fused=device == "cuda")
    stream = rng("dev-labels", run, j)
    trace = []
    start = perf_counter()
    counts = np.zeros(4, int)
    block = 128
    for k in range(steps):
        if k % block == 0:
            data = examples(policy, stream, min(steps-k, block)*batch, device, role=role)
            save(folder/f"judge{j}_examples_{k}.npz", **data)
            counts += np.bincount(data["labels"], minlength=4)
            x, z, y = [tensor(data[key][data["order"]], device) for key in ("tasks", "z", "labels")]
        sl = slice(k % block*batch, (k % block+1)*batch)
        def loss():
            with amp(device):
                return judge_loss(net, x[sl], z[sl], y[sl])
        trace.append(update(net, opt, schedule(k+1, steps, peak, min(128, max(1, steps//10))), loss))
        if (k+1) % 512 == 0 or k+1 == steps:
            value = torch.stack(trace[-512:]).cpu().numpy()
            if not np.isfinite(value).all():
                raise ArithmeticError("invalid fit")
            print("judge", j, "step", k+1, "loss/norm", value.mean(0), "elapsed",
                  round(perf_counter()-start, 2), flush=True)
    save_model(folder/f"judge{j}.npz", net)
    save(folder/f"judge{j}_trace.npz", loss_norm=torch.stack(trace).cpu().numpy(), counts=counts)
    return net.eval().requires_grad_(False)


def diagnose(y, raw, reps):
    if reps != 64 or len(y) % reps or raw.shape != (len(y), 3, 4):
        raise ValueError('expected full 64-candidate problems')
    p = probabilities(raw)
    conf = p.mean(1)
    y = y == public.EXACT
    rates = {}
    for n in (1, 2, 4, 8, 16, 32, 64):
        score = conf.reshape(-1, n)
        ix = score.argmax(1)+np.arange(len(score))*n
        rates[str(n)] = [float(y[ix].mean()), float(conf[ix].mean())]
    result = dict(true=float(y.mean()), rows=len(y)//reps, ranked=rates)
    for label, take in [("correct", y), ("wrong", ~y)]:
        a = p[take] >= .5
        relative = np.corrcoef(a.T) if (a.std(0) > 0).all() else None
        result[label] = dict(count=int(take.sum()), votes=a.mean(0).tolist(),
                             three=float(a.all(1).mean()), two=float((a.sum(1) >= 2).mean()),
                             correlation=relative[np.triu_indices(3, 1)].tolist() if relative is not None else None)
    return result


def run(folder, base, steps=4096, batch=256, peak=.0002, run=2201, device="cuda"):
    configure(device)
    folder.mkdir(parents=True, exist_ok=False)
    train = base/"policy_4096.npz"
    dev = base/"dev_4096.npz"
    config = dict(shapes=[asdict(s) for s in JUDGES], run=run, steps=steps, batch=batch,
                  peak=peak, base=sha(train), dev=sha(dev), runtime=environment(device))
    write(folder/"config.json", config)
    policy = restore(train, Shape(), device, pilot=True).requires_grad_(False)
    judges = [fit(folder, policy, j, steps, batch, peak, run, device) for j in range(3)]
    with np.load(dev, allow_pickle=False) as d:
        x, z, y = np.repeat(d["tasks"], 64, axis=0), d["z"], d["y"]
    if not public.development(x).all() or not np.array_equal(public.grade(x, z), y):
        raise ValueError("development fixture")
    views = rotations(rng("dev-views", run), x)
    summary = {}
    for name, ids in (("native", np.zeros_like(views)), ("rotated", views)):
        raw = opinions(judges, x, z, ids, device)
        save(folder/f"{name}.npz", views=ids, logits=raw, labels=y)
        summary[name] = diagnose(y, raw, 64)
        print(name, summary[name], flush=True)
    write(folder/"summary.json", summary)
    write(folder/"manifest.json", manifest(folder))
    if device == "cuda":
        print("memory", torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--run", type=int, default=2201)
    p.add_argument("--peak", type=float, default=.0002)
    run(**vars(p.parse_args()))
