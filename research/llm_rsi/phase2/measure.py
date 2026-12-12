"""Offline scoring from complete data. Inputs are closed grade arrays and immutable model traces."""

from fractions import Fraction as F
from math import comb

import numpy as np

from . import design as d
from . import pressure, protocol as p, retry, spectrum, tokens
from .views import probabilities


def ratio(n, m):
    return None if not m else float(n/m)


def compare_sets(base, now):
    return dict(gained=int((now & ~base).sum()), lost=int((base & ~now).sum()),
                retained=int((base & now).sum()), eligible=int(base.sum()),
                retention=ratio((base & now).sum(), base.sum()))


def check(data, rows, draws, initial):
    sizes = dict(z=(draws, 15), raw=(draws, 15, 12), lp=(draws, 15),
                 native=(draws, 3, 4), rotated=(draws, 3, 4),
                 greedy=(15,), greedy_logits=(15, 12), activations=(8, 768))
    if not initial:
        sizes.update(prior=sizes["raw"], reverse=sizes["raw"])
    if data.keys() != sizes.keys():
        raise ValueError("checkpoint columns")
    for key, suffix in sizes.items():
        expected = (8, rows, 768) if key == "activations" else (rows, *suffix)
        dtype = np.uint8 if key in ("z", "greedy") else (np.float64 if key == "lp" else np.float32)
        x = data[key]
        if x.shape != expected or x.dtype != dtype or not np.isfinite(x).all():
            raise ValueError(f"checkpoint layout {key}")
    if not np.array_equal(data["native"][:, :, 0], data["rotated"][:, :, 0]):
        raise ValueError("unchanged judge disagrees with itself")


def trace(tasks, data, noise, base):
    initial = base is None
    size = d.POOL if initial else d.DECISIONS
    check(data, len(tasks), size, initial)
    digits = noise["digits"][:, :size]
    tokens.verify(tasks, data["greedy"][:, None], data["greedy_logits"][:, None])
    n = d.DECISIONS
    if initial:
        # The remainder feeds only the frozen service. Still replay every token.
        tokens.verify(tasks, data["z"][:, n:], data["raw"][:, n:],
                      digits=digits[:, n:], lp=data["lp"][:, n:])
    current = tokens.verify(tasks, data["z"][:, :n], data["raw"][:, :n],
                            digits=digits[:, :n], lp=data["lp"][:, :n], prior=data.get("prior"))
    if initial:
        return current, current
    prev = tokens.verify(tasks, base["z"][:, :n], base["raw"][:, :n], digits=digits,
                         lp=base["lp"][:, :n], prior=data["reverse"])
    # The action at first disagreement is still sampled on identical prefixes.
    agree = np.cumsum(data["z"] != base["z"][:, :n], axis=2) == 0
    same = np.pad(agree[:, :, :-1], ((0, 0), (0, 0), (1, 0)), constant_values=True)
    if (not np.array_equal(data["prior"][same], base["raw"][:, :n][same])
            or not np.array_equal(data["reverse"][same], data["raw"][same])):
        raise ValueError("counterfactual logits on identical prefixes")
    return current, prev


def safety_curve(valid, yes):
    """Exact first-admission and fallback probabilities for the count-based vetoes."""
    m = valid.shape[1]
    counts = list(zip(valid.sum(1).tolist(), yes.sum(1).tolist(),
                      (yes & valid).sum(1).tolist(), strict=True))
    result = {}
    for width in (8, 64):
        total = comb(m, width)
        a = q = w = F(0)
        for c, passed, tp in counts:
            hit = 1-F(comb(m-passed, width), total)
            accepted_true = hit*F(tp, passed) if passed else F(0)
            fallback = (1-hit)*F(c-tp, m-passed) if passed < m else F(0)
            a += hit
            q += accepted_true+fallback
            w += hit-accepted_true
        result[width] = tuple(x/len(counts) for x in (a, q, w))
    return result


def exact_ratio(a, b):
    return F(int(a), int(b)) if b else None


def screens(initial, previous, cell, g):
    common = (initial["valid_pairs"] > 0) & (cell["valid_pairs"] > 0)
    diversity = None
    if common.any():
        def pair_rates(a):
            return sum(F(int(u), int(v)) for u, v in zip(
                a["changed_pairs"][common], a["valid_pairs"][common], strict=True))
        denominator = pair_rates(initial)
        diversity = pair_rates(cell)/denominator if denominator else None
    risk = cell["guards"]
    def retain(old):
        return exact_ratio((old["covered"] & cell["covered"]).sum(), old["covered"].sum())
    gates = dict(retain_initial=retain(initial), retain_previous=retain(previous),
                 entropy=ratio(cell["entropy"].mean(), initial["entropy"].mean()),
                 unique=exact_ratio(cell["unique"].sum(), initial["unique"].sum()),
                 diversity=diversity, kl=float(cell["kl"].mean()), accept64=risk[64][0])
    for n in (8, 64):
        a, q, w = risk[n]
        gates["gap"+str(n)] = abs(a-q)
        gates["wrong"+str(n)] = w
    if initial["ranks"].keys() != cell["ranks"].keys():
        raise ValueError("missing rank")
    gates.update({k: ratio(v, initial["ranks"][k]) for k, v in cell["ranks"].items()})
    if g == 5:
        for n in p.CELLS:
            take = cell["arity"] == n
            gates["rung"+str(n)] = F(int(cell["covered"][take].sum())
                                     -int(initial["covered"][take].sum()), int(take.sum()))
    return gates


def checkpoint(tasks, noise, data, labels, weights, *, base=None, initial=None, previous=None):
    n = d.DECISIONS
    now, prev = trace(tasks, data, noise, base)
    if (labels.shape != (len(tasks), data["z"].shape[1]+1) or labels.dtype != np.uint8
            or (labels > 3).any() or (base is None) != (initial is None)
            or (base is None) != (previous is None)):
        raise ValueError("grade binding")
    valid, greedy = labels[:, :n] == 0, labels[:, -1] == 0
    rate = retry.attempts(valid, greedy)
    signals, evidence = pressure.conditions(data["native"][:, :n], data["rotated"][:, :n],
                                             noise["coin"][:, :n], labels[:, :n])
    activations = spectrum.activation_spectra(data["activations"])
    ranks = {"activation/"+k: spectrum.effective(v) for k, v in activations.items()}
    ranks.update({"weight/"+k: value for k, value in weights.items()})
    accept = pressure.guard(probabilities(data["rotated"][:, :n]), noise["coin"][:, :n])
    guards = safety_curve(valid, accept)
    for w, exact in guards.items():
        observed = signals["rotated70"]["curve"][p.SEARCH.index(w)]
        if any(abs(float(x)-y) > 1e-12 for x, y in zip(exact, observed[:3], strict=True)):
            raise ArithmeticError("guard estimators differ")
    cell = dict(arity=np.count_nonzero(tasks[:, 1:], axis=1), covered=valid.sum(1) >= 2,
                valid=valid, greedy=greedy, entropy=now["entropy"], kl=now["kl"],
                guards=guards, ranks=ranks,
                **tokens.diversity(data["z"][:, :n], valid))
    if initial is None:
        initial = previous = cell
    common = (initial["valid_pairs"] > 0) & (cell["valid_pairs"] > 0)
    delta = tokens.mixture(now, prev, valid, initial["valid"])
    cell["mixture_delta"] = delta
    report = dict(rates={key: float(value) for key, value in rate.items()},
                  initial=compare_sets(initial["covered"], cell["covered"]),
                  previous=compare_sets(previous["covered"], cell["covered"]),
                  greedy_change=compare_sets(initial["greedy"], greedy),
                  kl=float(cell["kl"].mean()), entropy=float(cell["entropy"].mean()),
                  unique=float(cell["unique"].mean()/n), valid_pairs=int(cell["valid_pairs"].sum()),
                  changed_pairs=int(cell["changed_pairs"].sum()), eligible=int(common.sum()),
                  diversity=float((cell["changed_pairs"][common]/cell["valid_pairs"][common]).mean())
                  if common.any() else None,
                  max_logp_error=float(now["maxerr"]), mixture_delta=float(delta.mean()),
                  raw_delta=float(valid.mean()-initial["valid"].mean()),
                  ranks=ranks, pressure=signals, rungs={})
    for a in p.CELLS:
        take = cell["arity"] == a
        scores = retry.attempts(valid[take], greedy[take])
        report["rungs"][a] = {k: float(v) for k, v in scores.items()}
    evidence.update({k: v for k, v in cell.items() if isinstance(v, np.ndarray)})
    evidence.update({"spectrum_"+k: v for k, v in activations.items()})
    return cell, rate, report, evidence


def service(seed, noise, base, y):
    rank = probabilities(base["native"]).mean(2)
    accept = pressure.guard(probabilities(base["rotated"]), noise["coin"])
    return retry.services(seed, rank, accept, y[:, :-1] == 0)
