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
from .design import ARMS, INITIAL_COUNT, K, PROJECTED, SEEDS, SFT, WARM, judge
from ..conflict.model import calibrate, new_model
from ..conflict.sample import propose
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


def distill(net, initial, meter, seed, arm, g, count, dest):
    reference = copy.deepcopy(net).eval()
    source = initial if arm == "frozen" else reference
    ops, lengths, starts = challenges(rng("c11-episodes", seed, g))
    sample = propose(source, ops, starts, g, rng("c11-sample", seed, g),
                     rng("c11-surface", seed, g), rng("c11-ticket", seed, g), meter)
    valid = sample["tokens"][..., 0] % 8 == TABLE[ops[:, 0], starts][:, None]
    scores, selected, noise = judge(valid, arm, g, count, rng("c11-tags", seed, g),
                                    rng("c11-position", seed, g), rng("c11-mode", seed, g),
                                    rng("c11-grade", seed, g))
    admitted = scores.any(-1)
    learn = np.zeros_like(ops, bool)
    learn[:, 0] = admitted
    row = np.arange(len(ops)), selected
    winners = (ops, lengths, starts, sample["tokens"][row])
    drop = 10 if arm in PROJECTED else 0
    anchors = labelled(rng("c11-anchors", seed, g), 270-drop)
    losses, old = fit(net, reference, meter, winners, learn, anchors, drop)
    fitted = {}
    if arm in PROJECTED:
        fitted = calibrate(net, meter, g, winners, admitted, old, sample["first_w"][:, 0])
    save(dest, ops=ops, lengths=lengths, starts=starts,
         selected=selected, learn=learn, valid=valid, scores=scores, **sample, **noise,
         anchor_ops=anchors[0], anchor_lengths=anchors[1], anchor_starts=anchors[2],
         anchor_target=anchors[3], losses=losses, **fitted)
    mixture = arm in ("fold", "adaptive")
    return {"labels": 270-drop, "checks": valid.size, "label_tokens": 5*(270-drop),
            "grade_draws": 0 if arm == "perfect" else valid.size, "calibration_rows": 4*drop,
            "tag_draws": 0 if arm == "perfect" else len(valid),
            "position_draws": 0 if arm == "perfect" else len(valid),
            "mixture_draws": len(valid) if mixture else 0,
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
    warm = supervised(initial, meter, rng("c11-warm", seed), folder/"warm.npz", warm=True)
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
                stats = supervised(net, meter, rng("c11-supervised", seed, g), dest,
                                   full=arm == "full_sft",
                                   other=rng("c11-sft-first", seed, g))
            else:
                stats = distill(net, initial, meter, seed, arm, g, count, dest)
                count = stats["learned"]
            stats.update(seed=seed, arm=arm, g=g, cost=meter.report(BUDGET))
            checkpoint(net, out / f"model_{g}.npz")
            write(out / f"train_{g}.json", stats)
            times[arm].append(perf_counter()-start)
    write(root / f"timing_{seed}.json", times)
    write(root / f"manifest_{seed}.json", manifest(folder))
    print(f"trained C11 seed={seed} arms={len(arms)} generations={generations}", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[2])
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    train_seed(Path(sys.argv[1]), seed)
