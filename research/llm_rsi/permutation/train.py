"""Learn from equality bits. The grader and visible supervision are separate inputs."""

import copy
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from ..aliases.model import aggregate
from ..aliases.train import fit
from ..cadence.model import new_model
from ..censored.evidence import grid
from ..hazard.train import update
from ..metrics import grade_counts
from ..policy import BUDGET, Meter, S, checkpoint, deterministic, rng
from ..records import manifest, save, write
from ..train import adam
from . import evidence
from .design import ARMS, BATCH, INITIAL_COUNT, K, PROJECTED, SEEDS, SFT, WARM, route
from .family import labels
from .sample import propose
from .task import challenges, labelled

ROWS = np.arange(24, 64)


@torch.no_grad()
def complete_supervision(net, data, g):
    """Use exactly the 35 visible rows supplied to the ordinary supervised arm."""
    ix = data["ops"][..., 0]*8+data["starts"]
    answer = data["target"][..., 0] % 8
    visible = np.unique(ix)
    if not np.array_equal(visible, ROWS[ROWS % 8 != 0]):
        raise ValueError("incomplete or forbidden supervision")
    induced = np.zeros(40, int)
    induced[ix-24] = answer
    if not np.array_equal(induced[ix-24], answer):
        raise ValueError("contradictory labels")
    induced[::8] = 28-induced.reshape(5, 8).sum(1)
    if not (np.sort(induced.reshape(5, 8)) == np.arange(8)).all():
        raise ValueError("visible labels do not extend to bijections")
    net.first[24:] = torch.from_numpy(grid(np.eye(8, dtype=object)[induced], g))
    net.surface[24:] = .5
    net.calibrated = True


def supervised(net, meter, stream, dest, *, arm="warm", g=0, other=None):
    # Restore the native forward pass at the start of every supervised visit.
    net.calibrated = False
    net.surface.zero_()
    net.first.zero_()
    warm = arm == "warm"
    full = arm in ("full_sft", "matching_sft")
    opt = adam(net, .003)
    batches = [labelled(stream, 65, warm=warm, full=full, other=other)
               for _ in range(WARM if warm else 224)]
    losses = [update(net, opt, meter, *b) for b in batches]
    data = {name: np.stack(items) for name, items in
            zip(("ops", "lengths", "starts", "target"), zip(*batches), strict=True)}
    if arm == "matching_sft":
        complete_supervision(net, data, g)
    save(dest, **data, losses=np.array(losses))
    return {"labels": len(batches)*65, "checks": 0, "grade_draws": 0,
            "deduced": 5 if arm == "matching_sft" else 0,
            "label_tokens": int(data["lengths"].sum()), "loss": float(np.mean(losses))}


@torch.no_grad()
def calibrate(net, meter, updated):
    x = torch.zeros((40, 10), dtype=torch.long)
    x[:, 0] = torch.arange(24, 64)
    target = updated/updated.sum(1, keepdims=True)
    net.offset.zero_()
    raw = meter.call(net.body, x)[:, 0].double()
    basis = aggregate(raw)
    bias = .5*(np.log(target)-basis.numpy())
    net.offset[24:] = torch.from_numpy((bias-bias.mean(-1, keepdims=True)).astype(np.float32))
    net.surface[24:] = .5
    net.first[24:] = torch.from_numpy(updated)
    net.calibrated = True
    return dict(ids=ROWS, calibration_inputs=x.numpy(), batch=np.tile(BATCH, 5),
                target=target, fitted=net.offset[24:].numpy(), unbiased_logits=raw.numpy(),
                surface=net.surface[24:].numpy())


def distill(net, initial, meter, seed, arm, g, count, history, dest):
    reference = copy.deepcopy(net).eval()
    source = initial if arm == "frozen" else reference
    ops, lengths, starts = challenges(rng("c17-episodes", seed, g))
    rows = ops[:, 0]*8+starts-24
    edge = evidence.prior(np.arange(3, 8))
    first = (net.first[24:].numpy().copy() if net.calibrated
             else evidence.student(arm, edge, history, 0))
    counts = evidence.policy(arm, edge, history, first, g)
    sample = propose(source, ops, starts, g, rng("c17-sample", seed, g),
                     rng("c17-surface", seed, g), rng("c17-ticket", seed, g), meter,
                     arm=arm, counts=counts)
    state = sample["tokens"][..., 0] % 8
    favorite = sample["first_mass"][:, 0].argmax(1)
    truth = labels(ops[:, 0], starts)
    scores, noise = evidence.judge(arm, g, state, truth, favorite, rng("c17-grade", seed, g))
    after, observations = evidence.update(arm, g, history, rows, state, scores, favorite)
    updated = evidence.student(arm, edge, after, g) if arm in PROJECTED else first
    selected = scores.argmax(-1)
    taught = scores if arm in ("gradient", "raw") else state == updated[rows].argmax(1)[:, None]
    taught_idx = taught.argmax(1)
    learn = np.zeros_like(ops, bool)
    learn[:, 0] = taught.any(1)
    row = np.arange(len(ops)), selected
    training = np.arange(len(ops)), taught_idx
    winners = (ops, lengths, starts, sample["tokens"][training])
    drop = 10 if arm in PROJECTED else 0
    anchors = labelled(rng("c17-anchors", seed, g), 270-drop)
    losses, old = fit(net, reference, meter, winners, learn, anchors, drop)
    fitted = calibrate(net, meter, updated) if arm in PROJECTED else {}
    valid = state == truth[:, None]
    save(dest, ops=ops, lengths=lengths, starts=starts, taught_idx=taught_idx,
         selected=selected, learn=learn, valid=valid, scores=scores, body_prior=old,
         favorite=favorite, first=first, updated=updated, **sample, **noise, **observations,
         anchor_ops=anchors[0], anchor_lengths=anchors[1], anchor_starts=anchors[2],
         anchor_target=anchors[3], losses=losses, **fitted)
    routing = route(arm, g)
    learned = int(learn.sum())
    matching = 5 if arm in PROJECTED and arm != "separate" else 0
    return after, {"labels": 270-drop, "checks": valid.size, "label_tokens": 5*(270-drop),
            "grade_draws": 0 if arm == "perfect" else len(ops), "calibration_rows": 4*drop,
            "route": routing, "route_draws": 900*{"native": 0, "same": 1, "iid": 8, "spread": 1, "reveal": 9}[routing],
            "permutations": 900 if routing in ("spread", "reveal") else 0,
            "complete": int(observations["complete"].sum()), "retained": int(observations["kept"].sum()),
            "score_terms": int(observations["kept"].sum())*8, "matching_arcs": 3072*matching,
            "scope": "first", "previous": count, "learned": learned, "target_tokens": learned,
            "taught_valid": int(valid[training][learn[:, 0]].sum()), "selected_valid": int(valid[row].sum()),
            "proposal": grade_counts(valid, scores), "selected": grade_counts(valid[row], scores[row]),
            "loss": float(losses.mean())}


@deterministic
def train_seed(root, seed, *, arms=ARMS, generations=K):
    folder = root / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    initial, meter = new_model(seed), Meter()
    warm = supervised(initial, meter, rng("c17-warm", seed), folder/"warm.npz")
    write(folder/"warm.json", {**warm, "cost": meter.report(WARM*65*3*S)})
    checkpoint(initial.eval(), folder/"initial.npz")
    times = {"warm": perf_counter()-start}
    offset = seed % len(arms)
    for arm in arms[offset:] + arms[:offset]:
        net = copy.deepcopy(initial).train()
        count = INITIAL_COUNT
        history = np.ones((5, 8, 8), dtype=object)
        times[arm] = []
        out = folder / arm
        out.mkdir()
        for g in range(1, generations+1):
            start = perf_counter()
            meter = Meter()
            dest = out / f"examples_{g}.npz"
            if arm in SFT:
                stats = supervised(net, meter, rng("c17-supervised", seed, g), dest,
                                   arm=arm, g=g,
                                   other=rng("c17-sft-first", seed, g))
            else:
                history, stats = distill(net, initial, meter, seed, arm, g, count, history, dest)
                count = stats["learned"]
            stats.update(seed=seed, arm=arm, g=g, cost=meter.report(BUDGET))
            checkpoint(net, out / f"model_{g}.npz")
            write(out / f"train_{g}.json", stats)
            times[arm].append(perf_counter()-start)
    write(root / f"timing_{seed}.json", times)
    write(root / f"manifest_{seed}.json", manifest(folder))
    print(f"trained C17 seed={seed} arms={len(arms)} generations={generations}", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[2])
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    train_seed(Path(sys.argv[1]), seed)
