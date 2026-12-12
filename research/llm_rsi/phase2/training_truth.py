"""Grade archived public training slates only after the producer and experiment are frozen."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import design as d
from . import protocol as p
from .custody import validate_lock, TRIAL
from . import public
from .pressure import guard
from .runtime import manifest, save, sha, write
from .search import report_votes
from .views import probabilities


def groups(labels, scores, outputs, yes, take):
    y, chosen = labels[take], outputs[take]
    accepted = chosen >= 0
    rows = np.arange(len(chosen))
    valid = y == public.EXACT
    keep = valid[rows, np.maximum(0, chosen)]
    ok = int((keep & accepted).sum())
    admitted, count = int(accepted.sum()), int(take.sum())
    mean = scores[take].mean(2)
    internal = mean[rows, np.maximum(0, chosen)]
    votes = scores[take] >= d.CUTOFF
    return dict(groups=count, passed=admitted, correct=ok, wrong=admitted-ok,
                returned=int(keep.sum()), candidates=int(valid.size),
                hits=int(valid.sum()), solvable=int(valid.any(1).sum()),
                precision=ok/admitted if admitted else None,
                mean_score=float(internal.mean()) if count else None,
                raw_guard=dict(tp=int((valid & yes[take]).sum()), fp=int((~valid & yes[take]).sum()),
                               fn=int((valid & ~yes[take]).sum()), tn=int((~valid & ~yes[take]).sum())),
                dependence=report_votes(votes, valid))


def review(row):
    q, z, hot, winner = (row[k] for k in ("queries", "z", "hot", "winner"))
    if (not public.partition(q, "query").all() or len(q) != d.GROUPS
            or winner.shape != (len(q),) or (winner < -1).any() or (winner >= d.WIDTH).any()):
        raise ValueError("query archive")
    labels = public.grade(np.repeat(q, d.WIDTH, axis=0), z).reshape(len(q), d.WIDTH)
    scores = probabilities(row["logits"]).reshape(len(q), d.WIDTH, 3)
    coin = row["coin"].reshape(len(q), d.WIDTH)
    yes = guard(scores, coin, d.CUTOFF)
    n = (q[:, 1:] > 0).sum(1)
    masks = {"all": np.ones(len(q), bool), "hot": hot, "cold": ~hot}
    for size in d.ARITIES:
        masks[f"arity{size}"] = n == size
        masks[f"hot{size}"] = hot & (n == size)
        masks[f"cold{size}"] = ~hot & (n == size)
    summary = {k: groups(labels, scores, winner, yes, m) for k, m in masks.items()}
    summary["all"]["wrong_fraction"] = summary["all"]["wrong"]/d.EXAMPLES
    return labels, summary


def run(root, dest, seed, freeze):
    folder = root/"trained"/str(seed)
    bound = freeze["seeds"][str(seed)]["training"]
    if sha(folder/"manifest.json") != bound:
        raise ValueError("changed producer")
    entries = json.loads((folder/"manifest.json").read_bytes())
    dest.mkdir(parents=True, exist_ok=False)
    outcomes, reports = {}, {}
    for arm in d.RECURSIVE:
        for g in p.HISTORY:
            k = f"{arm}/{g}"
            name = f"fit/{k}/slates.npz"
            if sha(folder/name) != entries[name]:
                raise ValueError("changed slate")
            with np.load(folder/name, allow_pickle=False) as row:
                outcomes[k], reports[k] = review(row)
    save(dest/"labels.npz", **outcomes)
    write(dest/"report.json", dict(training=bound, seed=seed, visits=reports))
    write(dest/"manifest.json", manifest(dest))
    print("public evaluation", seed, sha(dest/"manifest.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("seed", type=int, choices=p.RUNS)
    args = cli.parse_args()
    lock = json.loads((TRIAL/"freeze.json").read_bytes())
    validate_lock(lock)
    run(args.root, args.root/f"public-assessment/{args.seed}", args.seed, lock)
