"""Train with explicit first-state prompts. Selection and optimization never receive truth."""

import copy
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from ..aliases.train import fit
from ..metrics import grade_counts
from ..policy import BUDGET, Meter, S, checkpoint, deterministic, rng
from ..records import manifest, save, write
from ..train import adam
from ..hazard.train import update
from ..aliases.model import aggregate
from ..cadence.model import new_model
from ..exploration.task import teacher_input
from .design import ARMS, BATCH, INITIAL_COUNT, K, PROJECTED, SEEDS, SFT, WARM, initial as prior, route
from .evidence import grid, judge, update as transition
from .sample import propose
from .task import TABLE, challenges, labelled


def supervised(net, meter, stream, dest, *, warm=False, full=False, other=None):
    opt = adam(net, .003)
    batches = [labelled(stream, 65, warm=warm, full=full, other=other)
               for _ in range(WARM if warm else 224)]
    losses = [update(net, opt, meter, *b) for b in batches]
    data = {name: np.stack(items) for name, items in
            zip(("ops", "lengths", "starts", "target"), zip(*batches), strict=True)}
    save(dest, **data, losses=np.array(losses))
    return {"labels": len(batches)*65, "checks": 0, "grade_draws": 0,
            "label_tokens": int(data["lengths"].sum()), "loss": float(np.mean(losses))}


@torch.no_grad()
def calibrate(net, meter, g, winners, updated, old, initial_w):
    ops, _, starts, actions = winners
    x = teacher_input(ops, starts, actions)
    ids, reps, batch = np.unique(x[:, 0].numpy(), return_index=True, return_counts=True)
    if not np.array_equal(ids, np.arange(24, 64)) or not np.array_equal(batch, BATCH):
        raise ValueError("public exposure")
    surface = initial_w[reps].copy() if g == 1 else net.surface[ids].numpy().copy()
    target = updated/updated.sum(1, keepdims=True)
    net.offset.zero_()
    raw = meter.call(net.body, x[reps])[:, 0].double()
    bias = np.log(target)-aggregate(raw).numpy()
    net.offset[ids] = torch.from_numpy((bias-bias.mean(-1, keepdims=True)).astype(np.float32))
    net.surface[ids] = torch.from_numpy(surface)
    net.first[ids] = torch.from_numpy(updated)
    net.calibrated = True
    return dict(ids=ids, calibration_inputs=x[reps].numpy(), batch=batch, body_prior=old[reps],
                target=target, fitted=net.offset[ids].numpy(), unbiased_logits=raw.numpy(), surface=surface)


def distill(net, initial, meter, seed, arm, g, count, history, dest):
    reference = copy.deepcopy(net).eval()
    source = initial if arm == "frozen" else reference
    ops, lengths, starts = challenges(rng("c16-episodes", seed, g))
    ids = ops[:, 0]*8+starts
    sample = propose(source, ops, starts, g, rng("c16-sample", seed, g),
                     rng("c16-surface", seed, g), rng("c16-ticket", seed, g), meter,
                     arm=arm, static=arm == "static")
    state = sample["tokens"][..., 0] % 8
    favorite = sample["first_mass"][:, 0].argmax(1)
    # The grader emits a single suggestion privately. Only the bit vector enters the update.
    truth = TABLE[ops[:, 0], starts]
    scores, noise = judge(arm, g, state, truth, favorite, rng("c16-grade", seed, g))
    weights, observations = transition(arm, g, history, ids-24, state, scores, favorite)
    first, updated = grid(history, g-1), grid(weights, g)
    selected = scores.argmax(-1)
    admitted = scores.any(-1)
    learn = np.zeros_like(ops, bool)
    learn[:, 0] = admitted
    row = np.arange(len(ops)), selected
    winners = (ops, lengths, starts, sample["tokens"][row])
    drop = 10 if arm in PROJECTED else 0
    anchors = labelled(rng("c16-anchors", seed, g), 270-drop)
    losses, old = fit(net, reference, meter, winners, learn, anchors, drop)
    fitted = {}
    if arm in PROJECTED:
        fitted = calibrate(net, meter, g, winners, updated, old, sample["first_w"][:, 0])
    valid = state == truth[:, None]
    save(dest, ops=ops, lengths=lengths, starts=starts,
         selected=selected, learn=learn, valid=valid, scores=scores,
         favorite=favorite, first=first, updated=updated, **sample, **noise, **observations,
         anchor_ops=anchors[0], anchor_lengths=anchors[1], anchor_starts=anchors[2],
         anchor_target=anchors[3], losses=losses, **fitted)
    noisy = arm != "perfect"
    draws = len(ops) if noisy else 0
    routing = 'native' if g > 1 and arm in ('gradient', 'frozen') else route(arm)
    return weights, {"labels": 270-drop, "checks": valid.size, "label_tokens": 5*(270-drop),
            "grade_draws": draws, "calibration_rows": 4*drop,
            "route": routing, "route_draws": 900*{"native": 0, "same": 1, "iid": 8, "spread": 1, "reveal": 9}[routing],
            "permutations": 900 if routing in ("spread", "reveal") else 0,
            "complete": int(observations["complete"].sum()), "retained": int(observations["kept"].sum()),
            "score_terms": int(observations["kept"].sum())*8,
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
    warm = supervised(initial, meter, rng("c16-warm", seed), folder/"warm.npz", warm=True)
    write(folder/"warm.json", {**warm, "cost": meter.report(WARM*65*3*S)})
    checkpoint(initial.eval(), folder/"initial.npz")
    times = {"warm": perf_counter()-start}
    offset = seed % len(arms)
    for arm in arms[offset:] + arms[:offset]:
        net = copy.deepcopy(initial).train()
        count = INITIAL_COUNT
        history = prior()
        times[arm] = []
        out = folder / arm
        out.mkdir()
        for g in range(1, generations+1):
            start = perf_counter()
            meter = Meter()
            dest = out / f"examples_{g}.npz"
            if arm in SFT:
                stats = supervised(net, meter, rng("c16-supervised", seed, g), dest,
                                   full=arm == "full_sft",
                                   other=rng("c16-sft-first", seed, g))
            else:
                history, stats = distill(net, initial, meter, seed, arm, g, count, history, dest)
                count = stats["learned"]
            stats.update(seed=seed, arm=arm, g=g, cost=meter.report(BUDGET))
            checkpoint(net, out / f"model_{g}.npz")
            write(out / f"train_{g}.json", stats)
            times[arm].append(perf_counter()-start)
    write(root / f"timing_{seed}.json", times)
    write(root / f"manifest_{seed}.json", manifest(folder))
    print(f"trained C16 seed={seed} arms={len(arms)} generations={generations}", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[2])
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    train_seed(Path(sys.argv[1]), seed)
