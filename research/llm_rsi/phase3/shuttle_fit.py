"""A paired public screen. Change the route writer, keep the fitter fixed."""
from time import perf_counter

import numpy as np
import torch

from . import shuttle_school as school
from .domain import seed
from .shuttle_net import Graph, Rule

KEY = 9366
PRACTICE = (98, 104, 106, 108, 110, 112)
JOBS = 160
STEPS = 64
BATCH = 8
ARMS = ("live", "early", "fixed", "wins", "witness", "numeric")


def snapshot(net):
    # The dictionary inputs are immutable and common to all generations.
    copy = Rule(net.vectors)
    copy.load_state_dict(net.state_dict())
    return copy.eval().requires_grad_(False)


def update(net, opt, examples, key, steps=STEPS):
    rng = np.random.default_rng(key)
    edges = 0
    losses = []
    for _ in range(steps):
        idx = rng.integers(len(examples), size=BATCH)
        graphs, labels = zip(*(examples[k] for k in idx))
        pack = Graph.batch(graphs)
        opt.zero_grad(set_to_none=True)
        z = net(pack)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.cat(labels))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        edges += z.numel()
    return dict(batches=steps, event_scores=edges, loss=float(np.mean(losses)))


def fit(arm, practice, vectors, steps=STEPS, key=KEY):
    torch.manual_seed(seed("route-rule", key))
    net = Rule(None if arm == "numeric" else vectors)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    rows, memory, archive = [], [], []
    for g, jobs in enumerate(practice, 1):
        tick = perf_counter()
        if g == 1 or arm == "witness":
            mode, teacher = "witness", None
        else:
            mode = "wins" if arm == "wins" else "rebuild"
            if arm == "fixed":
                teacher = None
            elif arm == "early" and g > 2:
                teacher = archive[1]
            else:
                teacher = archive[-1]
        new, records = school.lessons(jobs, key, teacher, mode)
        memory.extend(new)
        made = perf_counter()
        stats = update(net, opt, memory, seed("replay", key, g), steps)
        archive.append(snapshot(net))
        rows.append(dict(**records, **stats, mode=mode, digest=net.digest(),
                         teacher_s=made-tick, fit_s=perf_counter()-made))
        print(arm, g, records["work"][0], records["relabeled"],
              round(stats["loss"], 4), round(perf_counter()-tick, 2), flush=True)
    return archive, rows
