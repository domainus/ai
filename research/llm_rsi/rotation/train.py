"""Train with explicit first-state prompts. Selection and optimization never receive truth."""

import copy
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from ..dependence.panels import M
from .panels import judge
from ..metrics import grade_counts
from ..policy import BUDGET, Meter, S, active, checkpoint, deterministic, rng
from ..records import manifest, save, write
from ..train import adam
from ..hazard.train import update, fit
from .design import ARMS, INITIAL_COUNT, K, PROJECTED, SEEDS, SFT, WARM, exploration
from ..hazard.model import calibrate, new_model
from ..hazard.sample import propose
from .task import challenges, labelled, local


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


def distill(net, initial, meter, seed, arm, g, count, dest):
    reference = copy.deepcopy(net).eval()
    source = initial if arm == "frozen" else reference
    ops, lengths, starts, designated = challenges(rng("c7-episodes", seed, g), g)
    eta = exploration(arm, ops, g)
    sample = propose(source, ops, starts, eta, rng("c7-sample", seed, g), meter)
    valid = local(ops, lengths, starts, sample["tokens"])
    scores, noise = judge(arm, valid, starts+ops[:, 0]+1, sample["tokens"][..., 0] % 8,
                          count, rng("c7-judge", seed, g))
    selected = scores.argmax(-1)
    admitted = scores.any(-1)
    learn = np.zeros_like(ops, bool)
    learn[:, 0] = admitted
    row = np.arange(len(ops)), selected
    winners = (ops, lengths, starts, sample["tokens"][row])
    drop = 2*g if arm in PROJECTED else 0
    # Use exactly the same first 270-2g anchor records in both protocols.
    anchors = labelled(rng("c7-anchors", seed, g), 270-drop, paired_pool=270)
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
    warm = supervised(initial, meter, rng("c7-warm", seed), folder/"warm.npz", warm=True)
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
                stats = supervised(net, meter, rng("c7-supervised", seed, g), dest,
                                   full_generation=g if arm == "full_sft" else None,
                                   challenge_stream=rng("c7-sft-first", seed, g))
            else:
                stats = distill(net, initial, meter, seed, arm, g, count, dest)
                count = stats["selected_valid"]
            stats.update(seed=seed, arm=arm, g=g, cost=meter.report(BUDGET))
            checkpoint(net, out / f"model_{g}.npz")
            write(out / f"train_{g}.json", stats)
            times[arm].append(perf_counter()-start)
    write(root / f"timing_{seed}.json", times)
    write(root / f"manifest_{seed}.json", manifest(folder))
    print(f"trained C7 seed={seed} arms={len(arms)} generations={generations}", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[2])
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    train_seed(Path(sys.argv[1]), seed)
