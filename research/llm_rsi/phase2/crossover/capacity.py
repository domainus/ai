"""Exact public vote-count ceiling with a fixed-population-optimizer certificate."""

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction as Q

import numpy as np

from . import bind, counts, law, recount

K = (4, 8, 16, 32)
E = 314
ARITIES = (4, 5, 6, 7, 8)
COHORTS = ("0", "AB", "P")


def strata(grade, left, right):
    """One seed, policy, arity and large-card count. Maximize inside each histogram."""
    n = len(grade)
    category = 4*left.astype(int)+right
    codes = (16*np.arange(n)[:, None] + category).ravel()
    hist = np.bincount(codes, minlength=16*n).reshape(n, 16)
    correct = np.bincount(codes[grade.ravel() == 0], minlength=16*n).reshape(n, 16)
    classes, ids, freq = np.unique(hist, axis=0, return_inverse=True, return_counts=True)
    successes = np.zeros_like(classes)
    np.add.at(successes, ids.reshape(-1), correct)
    masses = Counter()
    for sizes, m, hits in zip(classes, freq, successes, strict=True):
        best = max(Q(int(hits[v]), int(m)*int(sizes[v])) for v in np.flatnonzero(sizes))
        masses[best] += int(m)
    return masses


@dataclass
class Data:
    groups: Q = Q()
    hits: Q = Q()
    correct: Q = Q()
    wrong: Q = Q()
    masses: Counter = field(default_factory=Counter)

    def include(self, i, grade, left, right):
        weight = Q(1, 2) if i in ("A", "B") else Q(1)
        self.groups += weight*len(grade)
        self.hits += weight*int((grade == 0).any(1).sum())
        for p, m in strata(grade, left, right).items():
            self.masses[p] += weight*m
        witness = {"A": (left,), "B": (right,)}.get(i, (left, right))
        for v in witness:
            bad, good = law.wins(v, grade != 0)
            self.correct += weight*Q(int(good.sum()), law.L*len(witness))
            self.wrong += weight*Q(int(bad.sum()), law.L*len(witness))


def optimum(masses, gamma=Q(1), budget=Q(0)):
    """Primal greedy solution and a matching dual price. Units are group sums."""
    gamma, budget = Q(gamma), Q(budget)
    if gamma < 0 or budget < 0:
        raise ValueError("negative price parameter or budget")
    if any(not 0 <= p <= 1 or m <= 0 for p, m in masses.items()):
        raise ValueError("invalid class mass")
    cost = {p: 1-(1+gamma)*p for p in masses}
    remaining, s, f, price = budget, Q(), Q(), Q()
    for p in sorted(masses, reverse=True):
        x = masses[p] if cost[p] <= 0 else min(masses[p], remaining/cost[p])
        s += p*x
        f += (1-p)*x
        remaining -= cost[p]*x
        if x < masses[p]:
            price = p/cost[p]
            break
    dual = price*budget + sum(masses[p]*max(0, p-price*cost[p]) for p in masses)
    if s != dual or f > gamma*s+budget:
        raise ArithmeticError("primal / dual discrepancy")
    return dict(correct=s, wrong=f, price=price)


def relaxed(masses, k):
    a = Q(1, 2*(k-1))
    return optimum(masses, (1+a)/(1-a), 8*k/(1-a))["correct"]


def measure(data, *, confidence):
    h, s, f = data.hits, data.correct, data.wrong
    if not (sum(data.masses.values()) == data.groups and 0 <= s <= h <= data.groups
            and 0 <= f <= data.groups-s):
        raise ValueError("group mass")
    best = optimum(data.masses)
    if best["correct"] > h or (f <= s and best["correct"] < s):
        raise ArithmeticError("infeasible empirical optimum")
    row = dict(groups=data.groups, hits=h, witness_correct=s, witness_wrong=f,
               witness_recovery=s/h if h else None, optimum=best,
               empirical=best["correct"]/h if h else None)
    if confidence:
        if data.groups != 24_576:
            raise ValueError("conditional bounds require 24576 independent groups")
        relaxed_s = {str(k): relaxed(data.masses, k) for k in K}
        lower = max(Q(), (s-E)/h) if h and s-f >= 2*E else Q()
        upper = min(Q(1), (min(relaxed_s.values())+E)/h) if h else Q(1)
        if h and not lower <= row["empirical"] <= upper:
            raise ArithmeticError("invalid recovery bounds")
        row.update(lower=lower, upper=upper, relaxed=relaxed_s)
    return row


def separated(four, eight):
    return bool(four["hits"] and eight["hits"] and four["witness_correct"] >= four["witness_wrong"]
                and four["witness_recovery"] >= Q(1, 4) and eight["empirical"] < Q(1, 4))


def report():
    manifests = recount.check_evidence()
    pooled = {(name, n): Data() for name in COHORTS for n in ARITIES}
    blocks = []
    for s in manifests:
        if s % 2:
            block = {n: Data() for n in (4, 8)}
        arity, large, panels = counts.decode((recount.RESULTS/f"{s}.txt").read_bytes())
        for n in ARITIES:
            for big in (0, 1):
                take = (arity == n) & (large == big)
                for name in COHORTS:
                    for i in name:
                        group = [a[take] for a in panels[i]]
                        pooled[name, n].include(i, *group)
                        if name == "AB" and n in block:
                            block[n].include(i, *group)
        if not s % 2:
            four, eight = [measure(block[n], confidence=False) for n in (4, 8)]
            blocks.append(dict(seeds=[s-1, s], four=four, eight=eight, win=separated(four, eight)))
    results = {name: {str(n): measure(pooled[name, n], confidence=True) for n in ARITIES}
               for name in COHORTS}
    a, b = results["AB"]["4"], results["AB"]["8"]
    point = separated(a, b)
    wins = sum(r["win"] for r in blocks)
    p = law.sign(wins)
    passed = point and a["lower"] >= Q(1, 4) and b["upper"] < Q(1, 4) and p <= Q(1, 20)
    return dict(cohorts=results, blocks=blocks, wins=wins, sign=p,
                decision="supported" if passed else ("unresolved" if point else "missed"),
                inventory=bind.digest(recount.RESULTS/"manifest.json"))


if __name__ == "__main__":
    print(recount.encode(report()), end="")
