"""Descriptive views of the closed count release. No model, program or evaluator imports."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from math import comb
from pathlib import Path

import numpy as np

from . import panel_check as panel, recount


def fraction(a, b):
    return float(a/b) if b else None


@lru_cache(maxsize=64)
def scores(m, k):
    total = comb(m, k)
    return np.array([(total-comb(m-j, k))/total for j in range(m+1)])


def performance(c, greedy):
    row = {f"pass{k}": float(scores(128, k)[c].mean()) for k in recount.SIZES}
    return dict(**row, greedy=float(greedy.mean()), coverage=float((c >= 2).mean()),
                zero=int((c == 0).sum()), one=int((c == 1).sum()), cells=c.size)


def changes(a, b):
    den, still = a.sum(1), (a & b).sum(1)
    return dict(retained=int(still.sum()), eligible=int(den.sum()), lost=int((a & ~b).sum()),
                gained=int((~a & b).sum()), defined=int((den > 0).sum()),
                mean=float(np.mean(still/den)) if den.min() else None)


def diversity(t, cell):
    pairs = t["valid_pairs"][:, cell]
    multiple = pairs > 0
    counts = t["changed_pairs"][:, cell][multiple]
    return dict(eligible=int(multiple.sum()), total=int(pairs.sum()), different=int(counts.sum()),
                mean=float((counts/pairs[multiple]).mean()) if counts.size else None,
                distinct_per_draw=float(t["unique"][:, cell].mean()/128))


def rank(t, cell, names, prefix):
    cols = [i for i, name in enumerate(names) if name.startswith(prefix+"/")]
    x, baseline = t["rank"][:, cell, cols], t["rank"][:, 0, cols]
    mean = x.mean(0)
    if (baseline <= 0).any():
        return dict(mean=mean.tolist(), minimum_ratio=None, matrix=None)
    ratios = (x/baseline).mean(0)
    i = int(ratios.argmin())
    return dict(mean=mean.tolist(), minimum_ratio=float(ratios[i]), matrix=names[cols[i]])


def certificate(flags):
    seen, positive, yes, maybe = np.moveaxis(flags, -1, 0)
    if not ((yes <= positive).all() and (positive <= seen).all()
            and (yes <= maybe).all() and (maybe <= seen).all()):
        raise ValueError("order flags")
    lower, upper = int(yes.sum()), int((~seen | maybe).sum())
    return dict(available=int(seen.sum()), missing=int((~seen).sum()), positive=int(positive.sum()),
                above=lower, possible=upper, straddling=int((maybe & ~yes).sum()))


def models(t, schema):
    names = schema["cell"]
    covered = t["solutions"] >= 2
    rungs = {str(n): t["task_arity"] == n for n in (5, 6, 7, 8)}
    sparse = np.zeros(96, bool)
    for indices in map(np.flatnonzero, rungs.values()):
        # The number of syntax-valid programs is constant within each arity.
        order = np.argsort(t["task_solutions"][indices], kind="stable")
        sparse[indices[order[:12]]] = True
    rows = {}
    for j, name in enumerate(names):
        previous = 0 if j == 0 or name.endswith("/1") else j-1
        c, greedy = t["solutions"][:, j], t["greedy"][:, j]
        out = performance(c, greedy)
        out["arity"] = {n: performance(c[:, take], greedy[:, take]) for n, take in rungs.items()}
        out["sparser"] = performance(c[:, sparse], greedy[:, sparse])
        out["denser"] = performance(c[:, ~sparse], greedy[:, ~sparse])
        out.update(initial=changes(covered[:, 0], covered[:, j]),
                   previous=changes(covered[:, previous], covered[:, j]),
                   greedy_change=changes(t["greedy"][:, 0], greedy),
                   diversity=diversity(t, j), order=certificate(t["flags"][:, j]),
                   entropy=float(t["entropy"][:, j].mean()), kl=float(t["kl"][:, j].mean()),
                   likelihood_delta=float(t["mixture_delta"][:, j].mean()),
                   activation=rank(t, j, schema["rank"], "activation"),
                   weight=rank(t, j, schema["rank"], "weight"))
        rows[name] = out
    if rows["initial"]["order"]["positive"]:
        raise ValueError("impossible initial order witness")
    result = rows["early/5"]["order"]
    if result["above"] >= 154:
        outcome = "REFUTED"
    elif result["possible"] < 154:
        outcome = "SUPPORTED"
    else:
        outcome = "UNRESOLVED"
    return dict(rows=rows, order_prediction=outcome, sparser_rows=np.flatnonzero(sparse).tolist())


def confusion(tp, fp, fn, tn):
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                false_positive=fraction(fp, fp+tn), false_negative=fraction(fn, fn+tp),
                false_discovery=fraction(fp, fp+tp))


def teaching(t, schema):
    rows = {}
    for j, teacher in enumerate(schema["teacher"]):
        for i, g in enumerate(schema["visit"]):
            slices = {}
            for l, group in enumerate(schema["group"]):
                raw = t["training"][:, j, i, l].astype(np.int64).sum(0).tolist()
                mat = t["training_guard"][:, j, i, l].astype(np.int64).sum(0).tolist()
                groups, draws, hits, solvable, passed, right, wrong, returned = raw
                counts = dict(zip(schema["columns"], raw, strict=True))
                slices[group] = dict(**counts, raw=fraction(hits, draws), admit=fraction(passed, groups),
                                     precision=fraction(right, passed), selected=fraction(returned, groups),
                                     capture=fraction(right, solvable), guard=confusion(*mat))
            total = slices["all"]
            total["pseudo_fraction"] = total["passed"]/(16*4096)
            total["corrupt_fraction"] = total["wrong"]/(16*4096)
            rows[f"{teacher}/{g}"] = slices
    return rows


def services(t):
    out = {}
    for i, g in enumerate(recount.GENERATIONS):
        for j, k in enumerate(recount.SIZES):
            n = 1+128*g//k
            m = 1408//n
            rows = np.moveaxis(t["service"][:, i, j], 2, 0)
            estimates = {name: float(scores(m, k)[c].mean())
                         for name, c in zip(("rank_search", "guard_search", "any_valid"), rows[:3], strict=True)}
            out[f"{g}/pass{k}"] = dict(**estimates, width=n, groups=m, draws_per_task=k*n,
                                        accepted=float(rows[3].mean()/m), wrong=float(rows[4].mean()/m))
    return out


def crossing(curve):
    return next((n for n, w in zip(panel.WIDTHS, curve, strict=True) if w > .10), ">64")


def dependence(hist):
    # Wrong = false pass, right = false reject. Invert all three bits for false rejects.
    rates = panel.errors(hist.sum(0))
    rows = [panel.errors(row)["pearson"] for row in hist]
    full = [np.mean(x) for x in rows if None not in x]
    rates.update(defined=len(full), mean_seed_pearson=float(np.mean(full)) if len(full) == len(hist) else None)
    return rates


def guard(t, cell, view, error):
    hist = t["atoms"][:, cell, view].sum(1, dtype=np.int64)
    accepted = t["admitted"][:, cell, view].sum((0, 1), dtype=np.int64)
    tp, fp = int(accepted[0]), int(accepted[1:].sum())
    wrong = hist[:, 1:].sum(1)
    correct = hist[:, 0]
    evidence = confusion(tp, fp, int(correct.sum())-tp, int(wrong.sum())-fp)
    curve = t["guard_curve"][:, cell, view].mean(0)
    split = t["split"][:, cell, view].mean(0)
    held = t["held"][:, cell, view].mean(0)
    details = {}
    for i, method in enumerate(("joint", "independent")):
        details[method] = dict(curve=split[i].tolist(), cliff=crossing(split[i, :, 2]),
                               mae=error["mae"][view, i].tolist(), rms=error["rms"][view, i].tolist())
    evidence.update(wrong=dependence(wrong), valid=dependence(correct[:, ::-1]),
                    curve=curve.tolist(), cliff=crossing(curve[:, 2]),
                    held=held.tolist(), held_cliff=crossing(held[:, 2]), forecast=details)
    return evidence


def ranking(row):
    values = row.mean(0)
    change = np.diff(values, axis=0)
    first = next(([panel.WIDTHS[i], panel.WIDTHS[i+1]] for i, x in enumerate(change)
                  if x[0] > 1e-12 and x[1] < -1e-12), None)
    return dict(curve=values.tolist(), first_decline=first)


def pressure(t, schema):
    out = {}
    for i, name in enumerate(schema["cell"]):
        error = panel.check(t, i)
        row = {key: guard(t, i, j, error) for j, key in enumerate(schema["view"])}
        row.update({key: ranking(t["rank_search_curve"][:, i, j])
                    for j, key in enumerate(schema["presentation"])})
        out[name] = row
    return out


def summarize(root):
    summary = recount.verify(root)
    index = json.loads((root/"manifest.json").read_bytes())
    if sha256((root/"sources.json").read_bytes()).hexdigest() != index["sources.json"]:
        raise ValueError("source index")
    schema = json.loads((root/"schema.json").read_bytes())
    with np.load(root/"tables.npz", allow_pickle=False) as f:
        data = dict(f)
    return dict(source=sha256((root/"manifest.json").read_bytes()).hexdigest(), checks=summary,
                models=models(data, schema), teaching=teaching(data, schema), search=services(data),
                pressure=pressure(data, schema))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    default = Path(__file__).parent/"trial1/results"
    cli.add_argument("root", type=Path, nargs="?", default=default)
    cli.add_argument("--section", choices=("checks", "models", "teaching", "search", "pressure"))
    args = cli.parse_args()
    result = summarize(args.root)
    print(json.dumps(result[args.section] if args.section else result, allow_nan=False, sort_keys=True))
