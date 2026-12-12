"""Public calibration on actual proposals. No trial prompts, forecasts or decisions."""

import argparse
from pathlib import Path

import numpy as np

from . import public
from .model import Shape
from .pilot import fixed_dev, sample
from .runtime import configure, environment, manifest, restore, rng, save, sha, write
from .search import first_estimate, hit, rank_estimate, report_votes
from .syntax import STEPS
from .views import JUDGES, opinions, probabilities, rotations

WIDTHS = (1, 2, 4, 8, 16, 32, 64)
LEVELS = (.40, .50, .55, .60, .65, .70, .75, .80)


def panel(v, probs, coin, threshold):
    votes = probs >= threshold
    counts = votes.sum(-1)
    accept = (counts == 3) | ((counts == 2) & (coin == 0))
    result = report_votes(votes, v)
    for key, decision in [("pair", accept), ("unanimous", counts == 3)]:
        rates = [np.mean(first_estimate(v, decision, n), axis=1).tolist() for n in WIDTHS]
        bad = (decision & ~v).sum(1)
        false_risk = [float(hit(v.shape[1], bad, n).mean()) for n in WIDTHS]
        result[key] = dict(accuracy=float(v[decision].mean()) if decision.any() else None,
                           yield_rate=float(decision.mean()), first=rates, any_wrong=false_risk)
    return result


def profile(v, raw, coin):
    p = probabilities(raw)
    ranks = {}
    for name, score in (("mean", p.mean(2)), ("min", p.min(2)), ("judge0", p[..., 0])):
        ranks[name] = [np.mean(rank_estimate(v, score, n), axis=1).tolist() for n in WIDTHS]
    return dict(rows=len(v), valid=float(v.mean()), rank=ranks,
                thresholds={str(t): panel(v, p, coin, t) for t in LEVELS})


def load_models(base, device):
    teacher = base/"teacher-2101"
    panel = base/"judges-2201"
    return (restore(teacher/"policy_4096.npz", Shape(), device, pilot=True),
            [restore(panel/f"judge{j}.npz", shape, device).requires_grad_(False)
             for j, shape in enumerate(JUDGES)])


def run(folder, base, run=2301, per_cell=128, draws=256, device="cuda"):
    configure(device)
    folder.mkdir(parents=True, exist_ok=False)
    teacher, judges = load_models(base, device)
    tasks = fixed_dev(rng("profile", run), per_cell)
    # The recursive trial will use 4-8 cards. No model or held-out responses determine the split.
    tasks = tasks[(tasks[:, 1:] > 0).sum(1) >= 4]
    if not public.development(tasks).all() or len(np.unique(public.key(tasks))) != len(tasks):
        raise ValueError("public profile layout")
    write(folder/"config.json", dict(run=run, per_cell=per_cell, draws=draws, widths=WIDTHS,
          levels=LEVELS, runtime=environment(device),
          sources={a: sha(base/a/"manifest.json") for a in ("teacher-2101", "judges-2201")}))
    stream = rng("profile-samples", run)
    labels, native, changed, coins = [], [], [], []
    for j in range(0, len(tasks), 32):
        q = tasks[j:j+32]
        x = np.repeat(q, draws, axis=0)
        digits = stream.random((len(x), STEPS))
        z, raw, lp = sample(teacher, x, digits, device)
        views = rotations(stream, x)
        a = opinions(judges, x, z, np.zeros_like(views), device)
        b = opinions(judges, x, z, views, device)
        coin = stream.integers(0, 3, (len(q), draws), dtype=np.int8)
        y = public.grade(x, z)
        save(folder/f"dev_{j}.npz", tasks=q, z=z, digits=digits, raw=raw, lp=lp,
             native=a, changed=b, coin=coin, views=views, y=y)
        labels.append(y.reshape(len(q), draws))
        native.append(a.reshape(len(q), draws, 3, 4))
        changed.append(b.reshape(len(q), draws, 3, 4))
        coins.append(coin)
        if j % 256 == 0:
            print("public rows", j+len(q), flush=True)
    truth = np.concatenate(labels) == public.EXACT
    coin = np.concatenate(coins)
    summary = {}
    for name, raw in (("native", native), ("rotated", changed)):
        logits = np.concatenate(raw)
        summary[name] = {}
        for key, ix in (("all", np.ones(len(tasks), bool)), ("small", tasks[:, 1:].max(1) <= 10),
                        ("one_large", tasks[:, 1:].max(1) > 10)):
            summary[name][key] = profile(truth[ix], logits[ix], coin[ix])
            print(name, key, "mean rank", np.round(summary[name][key]["rank"]["mean"], 5).tolist())
    write(folder/"summary.json", summary)
    write(folder/"manifest.json", manifest(folder))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("base", type=Path)
    run(**vars(p.parse_args()))
