"""Training only. No import of the evaluator and no test inputs or scores."""

import argparse
import copy
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .design import LENGTHS, PILOTS, SEEDS, TRAINED, channel_for
from .policy import BUDGET, S, Meter, active, checkpoint, deterministic, inputs, new_model, path_mass, rng, rollout
from .public import check_transitions, choose, grades, labels, prompts
from .records import manifest, save, write


def public_batch(stream, n, length=None):
    ops, lengths = prompts(stream, n, length)
    return ops, lengths, labels(ops, lengths, stream)


def optimize(net, optimizer, meter, ops, lengths, target, reference=None):
    x = inputs(ops, target)
    mask = torch.from_numpy(active(lengths))
    optimizer.zero_grad(set_to_none=True)
    lp = meter.call(net, x).log_softmax(-1)
    ce = -lp.gather(-1, torch.from_numpy(target.astype(np.int64))[..., None]).squeeze(-1)
    objective = ce
    if reference is not None:
        with torch.no_grad():
            old = meter.call(reference, x).log_softmax(-1)
        objective = ce + 0.5 * (old.exp() * (old - lp)).sum(-1)
    loss = objective.masked_select(mask).mean()
    if not loss.isfinite():
        raise FloatingPointError("nonfinite training loss")
    loss.backward()
    optimizer.step()
    return loss.item()


def adam(net, lr):
    return torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0., foreach=False)


def warm(seed, steps, *, pilot=False):
    stream = rng("warm", seed)
    net = new_model(seed)
    meter = Meter()
    opt = adam(net, .003)
    if pilot:
        batch = public_batch(rng("pilot", seed), 256, 4)
    curve, losses, data = [], [], []
    for t in range(1, steps + 1):
        record = public_batch(stream, 65)
        data.append(record)
        losses.append(optimize(net, opt, meter, *record))
        if pilot and t % 8 == 0:
            curve.append(float(path_mass(net, *batch)[0].mean()))
    return net, {"cost": meter.report(steps * 65 * 3 * S), "loss": losses, "curve": curve}, data


@deterministic
def pilot(root):
    root.mkdir(parents=True, exist_ok=False)
    rows = {s: warm(s, 256, pilot=True)[1] for s in PILOTS}
    curve = np.mean([r["curve"] for r in rows.values()], axis=0)
    steps = int(np.argmin(np.abs(curve - .35)) + 1) * 8
    write(root / "pilot.json", {"seeds": rows, "steps": steps, "mean": curve.tolist()})
    print(f"public pretraining steps={steps} mean={curve[steps // 8 - 1]:.8f}", flush=True)


def as_arrays(data):
    return {key: np.stack(xs) for key, xs in zip(("ops", "lengths", "target"), zip(*data))}


def supervised(net, meter, seed, g, length, out):
    opt = adam(net, .001)
    stream = rng("supervised", seed, g)
    batches = [public_batch(stream, 65, length) for _ in range(224)]
    loss = [optimize(net, opt, meter, *batch) for batch in batches]
    save(out, **as_arrays(batches), loss=np.array(loss))
    return {"labels": 14560, "verifications": 0, "mean_loss": float(np.mean(loss))}


def distill(net, initial, meter, seed, arm, g, length, previous, out):
    old = copy.deepcopy(net).eval()
    source = initial if arm.startswith("frozen_") else old
    ops, lengths = prompts(rng("episodes", seed, g), 900, length)
    proposals = rollout(source, ops, 8, rng("sample", seed, g), meter, chunk=450)
    valid = check_transitions(ops, lengths, proposals["tokens"])
    noise = rng("judge", seed, g).random(valid.shape)
    channel = channel_for(arm, previous)
    scores = grades(valid, noise, channel)
    winner = choose(scores, cap=arm.endswith("cap"))
    row = np.arange(len(ops)), winner
    target = proposals["tokens"][row]
    anchors = public_batch(rng("anchors", seed, g), 270, length)
    opt = adam(net, .001)
    loss = []
    for j in range(18):
        batch = [np.concatenate((x[50*j:50*(j+1)], y[15*j:15*(j+1)]))
                 for x, y in zip((ops, lengths, target), anchors)]
        loss.append(optimize(net, opt, meter, *batch, reference=old))
    save(out, **proposals, ops=ops, lengths=lengths, noise=noise, valid=valid,
         scores=scores, selected=winner, anchor_ops=anchors[0], anchor_lengths=anchors[1],
         anchor_target=anchors[2], loss=np.array(loss))
    return {"labels": 270, "verifications": valid.size, "selected_valid": int(valid[row].sum()),
            "selected_accepted": int((scores[row] > 0).sum()), "proposals_valid": int(valid.sum()),
            "mean_loss": float(np.mean(loss)), "d": float(channel.d), "f": float(channel.f)}


@deterministic
def train_seed(root, seed, steps, *, arms=TRAINED, schedule=LENGTHS):
    folder = root / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    net0, stats, data = warm(seed, steps)
    checkpoint(net0, folder / "initial.npz")
    save(folder / "warm.npz", **as_arrays(data))
    write(folder / "warm.json", stats)
    times = {"warm": perf_counter() - start}
    # Rotate order by seed. Each arm has its own network and optimizer.
    offset = seed % len(arms)
    for arm in arms[offset:] + arms[:offset]:
        net = copy.deepcopy(net0)
        previous = Fraction(1, 2)
        times[arm] = []
        dest = folder / arm
        dest.mkdir()
        for g, length in enumerate(schedule, 1):
            start = perf_counter()
            meter = Meter()
            out = dest / f"examples_{g}.npz"
            if arm == "sft":
                stats = supervised(net, meter, seed, g, length, out)
            else:
                stats = distill(net, net0, meter, seed, arm, g, length, previous, out)
                previous = Fraction(stats["selected_valid"], 900)
            stats.update(seed=seed, arm=arm, generation=g, length=length, cost=meter.report(BUDGET))
            checkpoint(net, dest / f"model_{g}.npz")
            write(dest / f"train_{g}.json", stats)
            times[arm].append(perf_counter() - start)
    write(root / f"timing_{seed}.json", times)
    write(root / f"manifest_{seed}.json", manifest(folder))
    print(f"trained seed={seed} arms={len(arms)} generations={len(schedule)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--steps", type=int, choices=range(8, 257, 8))
    args = parser.parse_args()
    if args.seed is None and args.steps is None:
        pilot(args.output)
    elif args.seed is not None and args.steps is not None:
        train_seed(args.output, args.seed, args.steps)
    else:
        parser.error("give both seed and steps or neither")
