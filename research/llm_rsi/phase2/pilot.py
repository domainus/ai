"""Public policy pilot. No test ladder or test executor dependency."""

import argparse
from dataclasses import asdict
from math import cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import public
from .model import Shape, Transformer, draw, policy_loss
from .runtime import (amp, configure, environment, manifest, rng, save, save_model,
                      seed, tensor, write)
from .syntax import PAD, STEPS

ARITIES = (3, 4, 5, 6, 7, 8)


def fixed_dev(stream, per_cell=16):
    if type(per_cell) is not int or not 1 <= per_cell <= 149:
        raise ValueError("at most 149 distinct public development keys in the smallest cell")
    chunks = []
    for n in ARITIES:
        for large in (0, 1):
            found = {}
            for _ in range(512):
                x, _ = public.worked(stream, 1024, n, large)
                x = x[public.development(x)]
                for k, t in zip(public.key(x), x, strict=True):
                    found.setdefault(int(k), t)
                if len(found) >= per_cell:
                    break
            else:
                raise RuntimeError(f"exhausted arity {n}, large {large}, found {len(found)}")
            chunks.extend(list(found.values())[:per_cell])
    return np.stack(chunks)


def schedule(step, steps, peak, warm):
    if step <= warm:
        return peak*step/warm
    return peak*(.6+.4*cos(pi*(step-warm)/(steps-warm)))


def update(net, opt, lr, closure):
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    loss = closure()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return torch.stack((loss.detach(), norm.detach()))


@torch.no_grad()
def sample(net, tasks, digits, device, size=1024, *, temperature=1.0):
    if digits.shape != (len(tasks), STEPS) or not np.all((digits >= 0) & (digits < 1)):
        raise ValueError("draw layout")
    net.eval()
    batches = []
    with amp(device):
        for i in range(0, len(tasks), size):
            q = slice(i, i+size)
            z, raw, lp = draw(net, tensor(tasks[q], device),
                              tensor(digits[q], device, torch.float64), temperature)
            batches.append((z.cpu().numpy().astype(np.uint8), raw.cpu().numpy(), lp.cpu().numpy()))
    return tuple(np.concatenate(items) for items in zip(*batches, strict=True))


def pilot_exam(folder, step, net, tasks, digits, device):
    t0 = perf_counter()
    reps = len(digits)//len(tasks)
    prompts = np.repeat(tasks, reps, axis=0)
    z, raw, lp = sample(net, prompts, digits, device)
    y = public.grade(prompts, z)
    save(folder/f"dev_{step}.npz", tasks=tasks, digits=digits, z=z, raw=raw, lp=lp, y=y)
    success = (y == public.EXACT).reshape(len(tasks), reps)
    n = (tasks[:, 1:] > 0).sum(1)
    result = dict(step=step, hit=float(success.any(1).mean()), valid=float(success.mean()),
                  illegal=float((y == public.ILLEGAL).mean()), nll=float(-lp.sum()/(z != PAD).sum()),
                  by_arity={str(k): [float(success[n == k].mean()),
                                     float(success[n == k].any(1).mean())] for k in ARITIES})
    print("public", result, "seconds", round(perf_counter()-t0, 2), flush=True)
    return result


def fit_policy(folder, net, steps, batch, peak, run, device, checks, *, role=None, record=None):
    opt = torch.optim.AdamW(net.parameters(), lr=peak, weight_decay=.1, betas=(.9, .95),
                            fused=device == "cuda")
    stream = rng("dev-teacher", run)
    trace = []
    warm = min(128, max(1, steps//10))
    t0 = perf_counter()
    for j in range(steps):
        if j % 128 == 0:
            tasks_in, programs = public.problems(stream, min(steps-j, 128)*batch, ARITIES, role=role)
            save(folder/f"examples_{j}.npz", tasks=tasks_in, z=programs)
            x, y = tensor(tasks_in, device), tensor(programs, device)
        net.train()
        a = j % 128 * batch
        def loss():
            with amp(device):
                return policy_loss(net, x[a:a+batch], y[a:a+batch])
        trace.append(update(net, opt, schedule(j+1, steps, peak, warm), loss))
        if (j+1) % 256 == 0 or j+1 in checks:
            block = torch.stack(trace[-256:]).cpu().numpy()
            if not np.isfinite(block).all():
                raise RuntimeError("nonfinite optimization")
            print("fit", j+1, "loss/norm", block.mean(0), "elapsed", round(perf_counter()-t0, 2), flush=True)
        if j+1 in checks:
            save_model(folder/f"policy_{j+1}.npz", net)
            if record is not None:
                record(j+1)
    save(folder/"fit.npz", loss_norm=torch.stack(trace).cpu().numpy())


def run(folder, steps=4096, batch=256, peak=.00015, run=2101, device="cuda"):
    configure(device)
    folder.mkdir(parents=True, exist_ok=False)
    shape = Shape()
    torch.manual_seed(seed("dev-generator", run))
    net = Transformer(shape).to(device)
    config = dict(shape=asdict(shape), run=run, steps=steps, batch=batch, peak=peak,
                  parameters=sum(p.numel() for p in net.parameters()), runtime=environment(device))
    write(folder/"config.json", config)
    tasks = fixed_dev(rng("dev-prompts", run))
    digits = rng("dev-noise", run).random((len(tasks)*64, STEPS))
    checks = {0, steps//8, steps//4, steps//2, steps}
    metrics = [pilot_exam(folder, 0, net, tasks, digits, device)]
    def record(step):
        metrics.append(pilot_exam(folder, step, net, tasks, digits, device))
    fit_policy(folder, net, steps, batch, peak, run, device, checks, record=record)
    write(folder/"summary.json", metrics)
    write(folder/"manifest.json", manifest(folder))
    if device == "cuda":
        print("memory", torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--run", type=int, default=2101)
    p.add_argument("--peak", type=float, default=.00015)
    run(**vars(p.parse_args()))
