"""Train with explicit first-state prompts. Selection and optimization never receive truth."""

import copy
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from ..dependence.panels import M, observe
from ..metrics import grade_counts
from ..policy import BUDGET, Meter, S, active, checkpoint, deterministic, new_model, rng
from ..records import manifest, save, write
from ..train import adam
from .design import ARMS, INITIAL_COUNT, K, LOCAL, SEEDS, SFT, WARM, WHOLE, exploration
from .sample import propose
from .task import challenges, correct, labelled, teacher_input


def update(net, opt, meter, ops, lengths, starts, target, learn=None, reference=None):
    x = teacher_input(ops, starts, target)
    opt.zero_grad(set_to_none=True)
    logp = meter.call(net, x).log_softmax(-1)
    y = torch.from_numpy(target.astype(np.int64))
    loss = -logp.gather(-1, y[..., None]).squeeze(-1)
    if reference is not None:
        with torch.no_grad():
            old = meter.call(reference, x).log_softmax(-1)
        kl = (old.exp()*(old-logp)).sum(-1)
        loss = loss*torch.from_numpy(learn) + .5*kl
    mean = loss.masked_select(torch.from_numpy(active(lengths))).mean()
    if not mean.isfinite():
        raise FloatingPointError("nonfinite loss")
    mean.backward()
    opt.step()
    return mean.item()


def supervised(net, meter, stream, dest, *, warm=False, full_generation=None, challenge_stream=None):
    opt = adam(net, .003)
    batches = [labelled(stream, 65, warm=warm, full_generation=full_generation, challenge_stream=challenge_stream)
               for _ in range(WARM if warm else 224)]
    losses = [update(net, opt, meter, *b) for b in batches]
    data = {name: np.stack(items) for name, items in
            zip(("ops", "lengths", "starts", "target"), zip(*batches), strict=True)}
    save(dest, **data, losses=np.array(losses))
    return {"labels": len(batches)*65, "checks": 0, "grade_draws": 0,
            "label_tokens": int(data["lengths"].sum()), "loss": float(np.mean(losses))}


def select(arm, scores, lengths):
    selected = scores.argmax(-1)
    learn = active(lengths) & (scores.max(-1) > 0)[:, None]
    if arm not in WHOLE:
        learn[:, 1:] = False
    return selected, learn


def fit(net, reference, meter, winners, learn, anchors):
    optimizer = adam(net, .003)
    losses = []
    for i in range(18):
        a, b = slice(50*i, 50*(i+1)), slice(15*i, 15*(i+1))
        batch = [np.concatenate((x[a], y[b])) for x, y in zip(winners, anchors, strict=True)]
        mask = np.concatenate((learn[a], active(anchors[1][b])))
        losses.append(update(net, optimizer, meter, *batch, mask, reference))
    return np.array(losses)


def distill(net, initial, meter, seed, arm, g, count, dest):
    reference = copy.deepcopy(net).eval()
    source = initial if arm == "frozen_local50" else reference
    ops, lengths, starts, designated = challenges(rng("c5-episodes", seed, g), g)
    eta = exploration(arm)
    sample = propose(source, ops, starts, eta, rng("c5-sample", seed, g), meter)
    valid = correct(ops, lengths, starts, sample["tokens"], first=arm in LOCAL)
    rule = "perfect" if arm == "perfect" else "fallback"
    scores, noise = observe(rule, valid, count, rng("c5-judge", seed, g))
    selected, learn = select(arm, scores, lengths)
    row = np.arange(len(ops)), selected
    winners = (ops, lengths, starts, sample["tokens"][row])
    anchors = labelled(rng("c5-anchors", seed, g), 270)
    losses = fit(net, reference, meter, winners, learn, anchors)
    save(dest, ops=ops, lengths=lengths, starts=starts, designated=designated,
         selected=selected, learn=learn, valid=valid, scores=scores, **sample, **noise,
         anchor_ops=anchors[0], anchor_lengths=anchors[1], anchor_starts=anchors[2],
         anchor_target=anchors[3], losses=losses)
    return {"labels": 270, "checks": valid.size, "label_tokens": 1350, "eta": eta,
            "grade_draws": 0 if arm == "perfect" else valid.size*M,
            "scope": "first" if arm in LOCAL else "whole", "previous": count,
            "learned": int(learn[:, 0].sum()), "target_tokens": int(learn.sum()),
            "selected_valid": int(valid[row].sum()), "proposal": grade_counts(valid, scores),
            "selected": grade_counts(valid[row], scores[row]), "loss": float(losses.mean())}


@deterministic
def train_seed(root, seed, *, arms=ARMS, generations=K):
    folder = root / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    initial, meter = new_model(seed), Meter()
    warm = supervised(initial, meter, rng("c5-warm", seed), folder/"warm.npz", warm=True)
    write(folder/"warm.json", {**warm, "cost": meter.report(WARM*65*3*S)})
    checkpoint(initial.eval(), folder/"initial.npz")
    times = {"warm": perf_counter()-start}
    offset = seed % len(arms)
    for arm in arms[offset:] + arms[:offset]:
        net = copy.deepcopy(initial).train()
        count = INITIAL_COUNT
        times[arm] = []
        out = folder / arm
        out.mkdir()
        for g in range(1, generations+1):
            start = perf_counter()
            meter = Meter()
            dest = out / f"examples_{g}.npz"
            if arm in SFT:
                stats = supervised(net, meter, rng("c5-supervised", seed, g), dest,
                                   full_generation=g if arm == "full_sft" else None,
                                   challenge_stream=rng("c5-sft-first", seed, g))
            else:
                stats = distill(net, initial, meter, seed, arm, g, count, dest)
                count = stats["selected_valid"]
            stats.update(seed=seed, arm=arm, g=g, cost=meter.report(BUDGET))
            checkpoint(net, out / f"model_{g}.npz")
            write(out / f"train_{g}.json", stats)
            times[arm].append(perf_counter()-start)
    write(root / f"timing_{seed}.json", times)
    write(root / f"manifest_{seed}.json", manifest(folder))
    print(f"trained C5 seed={seed} arms={len(arms)} generations={generations}", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[2])
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    train_seed(Path(sys.argv[1]), seed)
