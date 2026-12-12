"""Five isolated updates. Only the simulator and privileged controls use challenge truth."""

import copy
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from ..metrics import grade_counts
from ..policy import BUDGET, S, Meter, checkpoint, deterministic, new_model, rng, rollout
from ..records import manifest, save, write
from ..train import adam, as_arrays, optimize
from .design import ARMS, FROZEN, INITIAL_COUNT, K, SEEDS, SFT, WARM
from .panels import draw, observe
from .public import anchors, challenges, supervise, valid_programs


def warm_start(folder, seed):
    stream = rng("c3-warm", seed)
    model = new_model(seed)
    opt = adam(model, .003)
    meter = Meter()
    batches = [supervise(stream, *anchors(stream, 65, warm=True)) for _ in range(WARM)]
    losses = [optimize(model, opt, meter, *b) for b in batches]
    save(folder / "warm.npz", **as_arrays(batches), losses=np.array(losses))
    write(folder / "warm.json", {"cost": meter.report(WARM*65*3*S), "labels": WARM*65})
    checkpoint(model, folder / "initial.npz")
    return model


def supervised(net, meter, seed, arm, g, dest):
    stream = rng("c3-supervised", seed, g)
    opt = adam(net, .001)
    if arm == "full_sft":
        batches = [supervise(stream, *challenges(stream, 65, g), privileged=True) for _ in range(224)]
    else:
        batches = [supervise(stream, *anchors(stream, 65)) for _ in range(224)]
    losses = [optimize(net, opt, meter, *b) for b in batches]
    save(dest, **as_arrays(batches), losses=np.array(losses))
    return {"labels": 14560, "checks": 0, "grade_draws": 0, "loss": float(np.mean(losses))}


def distill(net, initial, meter, seed, arm, g, count, dest):
    reference = copy.deepcopy(net).eval()
    source = initial if arm in FROZEN else reference
    ops, lengths = challenges(rng("c3-episodes", seed, g), 900, g)
    samples = rollout(source, ops, 8, rng("c3-sample", seed, g), meter, chunk=450)
    valid = valid_programs(ops, lengths, samples["tokens"])
    noise = {} if arm == "perfect" else draw(rng("c3-judge", seed, g), valid.shape)
    scores = observe(arm, valid, count, noise)
    selected = scores.argmax(-1)
    row = np.arange(len(ops)), selected
    winners = (ops, lengths, samples["tokens"][row])
    stream = rng("c3-anchors", seed, g)
    labelled = supervise(stream, *anchors(stream, 270))
    opt = adam(net, .001)
    losses = []
    for i in range(18):
        batch = [np.concatenate((x[50*i:50*i+50], y[15*i:15*i+15]))
                 for x, y in zip(winners, labelled, strict=True)]
        losses.append(optimize(net, opt, meter, *batch, reference=reference))
    save(dest, **samples, **noise, ops=ops, lengths=lengths, valid=valid, scores=scores, selected=selected,
         anchor_ops=labelled[0], anchor_lengths=labelled[1], anchor_target=labelled[2],
         losses=np.array(losses))
    return {"labels": 270, "checks": valid.size, "grade_draws": 0 if arm == "perfect" else valid.size*25,
            "previous": count, "selected_valid": int(valid[row].sum()),
            "proposal": grade_counts(valid, scores), "selected": grade_counts(valid[row], scores[row]),
            "loss": float(np.mean(losses))}


@deterministic
def train_seed(root, seed, *, arms=ARMS, generations=K):
    folder = root / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    initial = warm_start(folder, seed).eval()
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
                stats = supervised(net, meter, seed, arm, g, dest)
            else:
                stats = distill(net, initial, meter, seed, arm, g, count, dest)
                count = stats["selected_valid"]
            stats.update(seed=seed, arm=arm, g=g, cost=meter.report(BUDGET))
            checkpoint(net, out / f"model_{g}.npz")
            write(out / f"train_{g}.json", stats)
            times[arm].append(perf_counter()-start)
    write(root / f"timing_{seed}.json", times)
    write(root / f"manifest_{seed}.json", manifest(folder))
    print(f"trained C3 seed={seed} arms={len(arms)} generations={generations}", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[2])
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    train_seed(Path(sys.argv[1]), seed)
