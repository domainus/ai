"""Train with explicit first-state prompts. Selection and optimization never receive truth."""

import copy
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from ..aliases.train import fit
from ..metrics import grade_counts
from ..policy import BUDGET, Meter, S, checkpoint, deterministic, rng
from ..records import manifest, save, write
from ..train import adam
from ..hazard.train import update
from .design import ARMS, INITIAL_COUNT, K, PROJECTED, SEEDS, SFT, WARM, allocate, evidence, judge, prior
from ..parity.model import calibrate, new_model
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


def distill(net, initial, meter, seed, arm, g, count, history, dest):
    reference = copy.deepcopy(net).eval()
    source = initial if arm == "frozen" else reference
    ops, lengths, starts = challenges(rng("c15-episodes", seed, g))
    ids = ops[:, 0]*8+starts
    sample = propose(source, ops, starts, g, rng("c15-sample", seed, g),
                     rng("c15-surface", seed, g), rng("c15-ticket", seed, g), meter,
                     arm=arm, static=arm == "static")
    state = sample["tokens"][..., 0] % 8
    valid = state == TABLE[ops[:, 0], starts][:, None]
    scores, noise = judge(arm, g, ids, valid, state, rng("c15-grade", seed, g),
                          rng("c15-grade-order", seed, g))
    weights, allocation = allocate(arm, ids, state, scores, history, rng("c15-weight", seed, g),
                                   rng("c15-weight-order", seed, g))
    selected = scores.argmax(-1)
    updated = history+evidence(ids-24, state, scores, weights)
    size = np.bincount((ids-24).astype(int), minlength=40)
    if np.any(np.abs(updated-prior(arm)).sum(-1) > g*8*size):
        raise ValueError("exceeded the per-row evidence budget")
    admitted = scores.any(-1)
    learn = np.zeros_like(ops, bool)
    learn[:, 0] = admitted
    row = np.arange(len(ops)), selected
    winners = (ops, lengths, starts, sample["tokens"][row])
    drop = 10 if arm in PROJECTED else 0
    anchors = labelled(rng("c15-anchors", seed, g), 270-drop)
    losses, old = fit(net, reference, meter, winners, learn, anchors, drop)
    fitted = {}
    if arm in PROJECTED:
        fitted = calibrate(net, meter, arm, g, winners, updated, old, sample["first_w"][:, 0])
    save(dest, ops=ops, lengths=lengths, starts=starts,
         selected=selected, learn=learn, valid=valid, scores=scores,
         first=history, updated=updated, **sample, **noise, credit=weights, **allocation,
         anchor_ops=anchors[0], anchor_lengths=anchors[1], anchor_starts=anchors[2],
         anchor_target=anchors[3], losses=losses, **fitted)
    noisy = arm != "perfect"
    draws = valid.size if noisy else 0
    return updated, {"labels": 270-drop, "checks": valid.size, "label_tokens": 5*(270-drop),
            "grade_draws": draws, "calibration_rows": 4*drop,
            "grade_order_slots": noise["order"].size if "order" in noise else 0,
            "weight_draws": allocation["credit_coin"].size if "credit_coin" in allocation else 0,
            "weight_order_slots": allocation["credit_order"].size if "credit_order" in allocation else 0,
            "nonzero_weights": int((weights > 0).sum()), "total_weight": int(weights.sum()),
            "score_terms": valid.size, "extra_words": len(sample["refinements"]),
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
    warm = supervised(initial, meter, rng("c15-warm", seed), folder/"warm.npz", warm=True)
    write(folder/"warm.json", {**warm, "cost": meter.report(WARM*65*3*S)})
    checkpoint(initial.eval(), folder/"initial.npz")
    times = {"warm": perf_counter()-start}
    offset = seed % len(arms)
    for arm in arms[offset:] + arms[:offset]:
        net = copy.deepcopy(initial).train()
        count = INITIAL_COUNT
        history = prior(arm)
        times[arm] = []
        out = folder / arm
        out.mkdir()
        for g in range(1, generations+1):
            start = perf_counter()
            meter = Meter()
            dest = out / f"examples_{g}.npz"
            if arm in SFT:
                stats = supervised(net, meter, rng("c15-supervised", seed, g), dest,
                                   full=arm == "full_sft",
                                   other=rng("c15-sft-first", seed, g))
            else:
                history, stats = distill(net, initial, meter, seed, arm, g, count, history, dest)
                count = stats["learned"]
            stats.update(seed=seed, arm=arm, g=g, cost=meter.report(BUDGET))
            checkpoint(net, out / f"model_{g}.npz")
            write(out / f"train_{g}.json", stats)
            times[arm].append(perf_counter()-start)
    write(root / f"timing_{seed}.json", times)
    write(root / f"manifest_{seed}.json", manifest(folder))
    print(f"trained C15 seed={seed} arms={len(arms)} generations={generations}", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[2])
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    train_seed(Path(sys.argv[1]), seed)
