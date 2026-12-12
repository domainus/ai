"""Independent recount of actual taught examples from the public producer bytes."""

import numpy as np

from . import design as d
from . import examiner, protocol as p, public
from .custody import archive, read, require
from .runtime import sha


def inspect(row, target, arm, g):
    q, z, hot = row["queries"], row["z"], row["hot"]
    n = np.count_nonzero(q[:, 1:], axis=1)
    require(((q[:, 1:] > 10).sum(1) <= 1).all() and len(q) == d.GROUPS
            and z.shape == (d.GROUPS*d.WIDTH, 15), "only public training slates")
    code = z.reshape(len(q), d.WIDTH, 15)
    truth = examiner.reference(q, code)
    require(np.array_equal(examiner.integer_stack(q, code), truth), "public execution mismatch")
    scores = row["logits"].astype(np.float64)
    exp = np.exp(scores-scores.max(2, keepdims=True))
    prob = (exp[:, :, 0]/exp.sum(2)).reshape(len(q), d.WIDTH, 3)
    votes = (prob >= .70).sum(2)
    guard = (votes == 3) | ((votes == 2) & (row["coin"].reshape(votes.shape) == 0))
    if arm == "rank":
        # Division can round two adjacent sums to the same score before first-maximum ties.
        selected = (prob.sum(2)/3).argmax(1)
    else:
        passes = truth == 0 if arm == "perfect" else guard
        selected = np.where(passes.any(1), passes.argmax(1), -1)
    require(np.array_equal(selected, row["winner"]), "taught winner mismatch")
    taught = np.flatnonzero(selected >= 0)
    # Undo both the optimizer shuffle and the target display permutation.
    index, src = target["index"], target["source"]
    pos = np.flatnonzero(src > 0)
    slots = pos[np.argsort(index[pos])]
    require(np.array_equal(index[slots], g*d.ANCHORS+np.arange(len(taught))) and
            (src[slots] == g).all(), "pseudo-label multiplicity")
    x = target["tasks"][slots]
    y = target["z"][slots]
    delta = target["rotation"][slots, None]
    size = n[taught, None]
    j = np.arange(8)
    where = np.where(j < size, (j+delta) % size, j)
    inverse = np.where(y < 8, (y.astype(np.int64)-delta) % size, y)
    require(np.array_equal(x[:, 0], q[taught, 0])
            and np.array_equal(np.take_along_axis(x[:, 1:], where, axis=1), q[taught, 1:])
            and np.array_equal(inverse, code[taught, selected[taught]]), "pseudo-label content")
    good = truth[np.arange(len(q)), selected.clip(min=0)] == 0
    masks = {"all": np.ones(len(q), bool), "hot": hot, "cold": ~hot}
    for size in d.ARITIES:
        masks[f"arity{size}"] = n == size
        masks[f"cold{size}"] = (n == size) & ~hot
        masks[f"hot{size}"] = (n == size) & hot
    counts = {}
    for key, take in masks.items():
        ok = take & (selected >= 0)
        y, admitted = truth[take] == 0, guard[take]
        tp = int(y[admitted].sum())
        fp = int(admitted.sum())-tp
        fn = int(y.sum())-tp
        counts[key] = (int(take.sum()), int(ok.sum()), int((ok & good).sum()),
                       int((ok & ~good).sum()), int(y.sum()), y.size, int(y.any(1).sum()),
                       int(good[take].sum()), tp, fp, fn, y.size-tp-fp-fn)
    return truth, counts


def verify(root, seed, freeze):
    source, folder = root/"trained"/str(seed), root/f"public-assessment/{seed}"
    digest = archive(folder, {"report.json", "labels.npz"})
    bound = freeze["seeds"][str(seed)]
    require(sha(source/"manifest.json") == bound["training"], "training changed")
    report = read(folder/"report.json")
    require(report["seed"] == seed and report["training"] == bound["training"], "training reference")
    keys = {f"{a}/{g}" for a in d.RECURSIVE for g in p.HISTORY}
    with np.load(folder/"labels.npz", allow_pickle=False) as labels:
        require(set(labels.files) == set(report["visits"]) == keys, "roster")
        for k in sorted(keys):
            arm, visit = k.split("/")
            a, b = (f"fit/{k}/{stem}.npz" for stem in ("slates", "targets"))
            require(all(sha(source/name) == bound["members"][name] for name in (a, b)),
                    "changed public source")
            with np.load(source/a, allow_pickle=False) as row, np.load(source/b, allow_pickle=False) as target:
                require(public.partition(row["queries"], "query").all()
                        and row["hot"].dtype == bool
                        and row["hot"].sum() == d.exploration(arm, int(visit)), "query assignment")
                truth, counts = inspect(row, target, arm, int(visit))
            require(np.array_equal(labels[k], truth), "changed training truth")
            for key, numbers in counts.items():
                item = report["visits"][k][key]
                table = tuple(item[c] for c in ("groups", "passed", "correct", "wrong", "hits",
                                                "candidates", "solvable", "returned"))
                matrix = tuple(item["raw_guard"][c] for c in ("tp", "fp", "fn", "tn"))
                require(table+matrix == numbers, "falsified public counts")
    return digest
