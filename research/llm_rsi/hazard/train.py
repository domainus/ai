"""Train with explicit first-state prompts. Selection and optimization never receive truth."""

import copy
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from ..dependence.panels import M, observe
from ..metrics import grade_counts
from ..policy import BUDGET, Meter, S, active, checkpoint, deterministic, rng
from ..records import manifest, save, write
from ..train import adam
from ..exploration.task import teacher_input
from .design import ARMS, INITIAL_COUNT, K, PROJECTED, SEEDS, SFT, WARM, exploration
from .model import calibrate, new_model
from .sample import propose
from .task import challenges, labelled, local


def update(net, opt, meter, ops, lengths, starts, target, learn=None, reference=None, prior=None):
    x = teacher_input(ops, starts, target)
    opt.zero_grad(set_to_none=True)
    logp = meter.call(net, x).log_softmax(-1)
    y = torch.from_numpy(target.astype(np.int64))
    loss = -logp.gather(-1, y[..., None]).squeeze(-1)
    if reference is not None:
        with torch.no_grad():
            raw = meter.call(reference, x)
            old = raw.log_softmax(-1)
            prior.append(raw[:50, 0].double().softmax(-1).numpy())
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


def fit(net, reference, meter, winners, learn, anchors, drop):
    optimizer = adam(net, .003)
    losses, old = [], []
    start = 0
    for i in range(18):
        end = start+15-int(i < drop)
        a, b = slice(50*i, 50*(i+1)), slice(start, end)
        batch = [np.concatenate((x[a], y[b])) for x, y in zip(winners, anchors, strict=True)]
        mask = np.concatenate((learn[a], active(anchors[1][b])))
        losses.append(update(net, optimizer, meter, *batch, mask, reference, old))
        start = end
    if start != len(anchors[0]):
        raise ValueError("missing anchors")
    return np.array(losses), np.concatenate(old)


def distill(net, initial, meter, seed, arm, g, count, dest):
    reference = copy.deepcopy(net).eval()
    source = initial if arm == "frozen" else reference
    ops, lengths, starts, designated = challenges(rng("c6-episodes", seed, g), g)
    eta = exploration(arm, ops, g)
    sample = propose(source, ops, starts, eta, rng("c6-sample", seed, g), meter)
    valid = local(ops, lengths, starts, sample["tokens"])
    rule = "perfect" if arm == "perfect" else "fallback"
    scores, noise = observe(rule, valid, count, rng("c6-judge", seed, g))
    selected = scores.argmax(-1)
    admitted = scores.any(-1)
    learn = np.zeros_like(ops, bool)
    learn[:, 0] = admitted
    row = np.arange(len(ops)), selected
    winners = (ops, lengths, starts, sample["tokens"][row])
    drop = 2*g if arm in PROJECTED else 0
    # Use exactly the same first 270-2g anchor records in both protocols.
    anchors = labelled(rng("c6-anchors", seed, g), 270-drop, paired_pool=270)
    losses, old = fit(net, reference, meter, winners, learn, anchors, drop)
    fitted = calibrate(net, meter, arm, g, winners, admitted, old) if arm in PROJECTED else {}
    save(dest, ops=ops, lengths=lengths, starts=starts, designated=designated, eta=eta,
         selected=selected, learn=learn, valid=valid, scores=scores, **sample, **noise,
         anchor_ops=anchors[0], anchor_lengths=anchors[1], anchor_starts=anchors[2],
         anchor_target=anchors[3], losses=losses, **fitted)
    return {"labels": 270-drop, "checks": valid.size, "label_tokens": 5*(270-drop),
            "grade_draws": 0 if arm == "perfect" else valid.size*M, "calibration_rows": 4*drop,
            "scope": "first", "previous": count, "learned": int(admitted.sum()),
            "target_tokens": int(learn.sum()), "selected_valid": int(valid[row].sum()),
            "proposal": grade_counts(valid, scores), "selected": grade_counts(valid[row], scores[row]),
            "loss": float(losses.mean())}


@deterministic
def train_seed(root, seed, *, arms=ARMS, generations=K):
    folder = root / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    initial, meter = new_model(seed), Meter()
    warm = supervised(initial, meter, rng("c6-warm", seed), folder/"warm.npz", warm=True)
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
                stats = supervised(net, meter, rng("c6-supervised", seed, g), dest,
                                   full_generation=g if arm == "full_sft" else None,
                                   challenge_stream=rng("c6-sft-first", seed, g))
            else:
                stats = distill(net, initial, meter, seed, arm, g, count, dest)
                count = stats["selected_valid"]
            stats.update(seed=seed, arm=arm, g=g, cost=meter.report(BUDGET))
            checkpoint(net, out / f"model_{g}.npz")
            write(out / f"train_{g}.json", stats)
            times[arm].append(perf_counter()-start)
    write(root / f"timing_{seed}.json", times)
    write(root / f"manifest_{seed}.json", manifest(folder))
    print(f"trained C6 seed={seed} arms={len(arms)} generations={generations}", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[2])
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    train_seed(Path(sys.argv[1]), seed)
