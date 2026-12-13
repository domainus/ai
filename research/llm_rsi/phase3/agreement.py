"""Two-panel reviewer comparisons. Exact likelihoods, then an empirical transfer check."""
from fractions import Fraction
from itertools import product
import json

import numpy as np

from . import peer as p, reviewer as r

Q = Fraction


def conditional(k, masses):
    """Joint choices of A and B conditional on truth being label 0."""
    u, v, w, z, t = map(Q, masses)
    if k < 2 or min(masses) < 0 or sum(masses) != 1 or (k == 2 and t):
        raise ValueError("joint law")
    def mass(i, j):
        if i == j:
            return u if i == 0 else v/(k-1)
        if i == 0:
            return w/(k-1)
        if j == 0:
            return z/(k-1)
        return t/((k-1)*(k-2))
    return {pair: mass(*pair) for pair in product(range(k), repeat=2)}


def buckets(k, masses):
    """Unconditional probabilities (+,−) for one or zero agreeing panels."""
    u, v, w, z, t = map(Q, masses)

    def repeat(a, b):
        single = 2*(u*b+v*(a+t)/(k-1))
        double = ((k-2)*b*b + 2*a*t + t*t*Q(k-3, k-2))/(k-1) if k > 2 else Q(0)
        return single, double
    return tuple(zip(repeat(w, z), repeat(z, w)))


def evidence(a, b, c, d):
    """Compare choices (A,B) on panel X against (A,B) on Y."""
    wins = np.asarray(b == d, dtype=int)-np.asarray(a == c, dtype=int)
    single = (a == b) | (c == d)
    return wins*single, wins*~np.asarray(single, dtype=bool)


def check(k, masses):
    """Exhaustive test with a uniformly hidden label. Verify the full likelihood ratio."""
    rows = conditional(k, masses)
    sums = [[Q(0), Q(0)] for _ in range(2)]
    theory = buckets(k, masses)
    for a, b, c, d in product(range(k), repeat=4):
        def probability(a, b, c, d):
            return sum(rows[(a-i) % k, (b-i) % k]*rows[(c-i) % k, (d-i) % k]
                       for i in range(k))/k

        value, swapped = probability(a, b, c, d), probability(b, a, d, c)
        s, t = evidence(a, b, c, d)
        vote = int(s+t)
        if vote:
            group = int(t != 0)
            sums[group][int(vote < 0)] += value
            yes, no = theory[group]
            left, right = (yes, no) if vote > 0 else (no, yes)
            assert value*right == swapped*left
            assert (value > 0) == (left > 0) and (swapped > 0) == (right > 0)
        else:
            assert value == swapped
    assert tuple(map(tuple, sums)) == theory
    u, _, w, z, _ = masses
    assert sum(v-a for v, a in theory) == (z-w)*(k*(2*u+z+w)-2)/(k-1)
    return k**4


def choices(laws, scores, order):
    """Use the shared order separately within every panel, including pair restrictions."""
    priority = np.stack([r.value(law, scores) for law in laws])
    # Scores are integers and the largest possible difference in tie points is 35.
    ordinal = 36*priority - order.argsort(axis=-1)[None]
    i, j = np.triu_indices(36, 1)
    return ordinal.argmax(-1), ordinal[..., i] > ordinal[..., j]


def comparisons(d, reference):
    key = d["seed"]
    school = p.bank(r.e.seed(key, "replication"), d["teaching"])
    other = r.Bank(r.e.seed("independent", key), school.peer)
    targets = np.asarray(d["monitor"]).sum(-1)
    all_votes, pay = [], []
    for i, (trace, row) in enumerate(zip(d["transfer"], d["choices"]["transfer"], strict=True)):
        laws = [reference]+r.challengers((key, "new", i), r.decode(trace))
        x = choices(laws, school.student, school.order)
        y = choices(laws, other.student, other.order)
        assert np.array_equal(x[0], [school.solve(rule) for rule in laws])
        def counts(a, b):
            v = evidence(a[0], a[1:], b[0], b[1:])
            return [val.reshape(len(val), -1).sum(-1) for val in v]
        votes = counts(x[0], y[0])+counts(x[1], y[1])
        assert not votes[-1].any()
        all_votes.append(votes)
        pay.append(targets[np.arange(len(targets)), row["solvers"]].sum(-1))
    return np.array(all_votes).transpose(1, 0, 2), np.asarray(pay)


def analyze(d):
    report = d["report"]
    final = [report["hits"][f"{regime}/self/6"] for regime in p.JURIES]
    out = {}
    for name, ref in [("strong/self/0", r.INITIAL), ("mixture", r.MIXTURE)]:
        (one, both, binary, _), pay = comparisons(d, ref)
        delta = pay-report["direct"][name]["hits"]
        def correct(stat):
            return int(np.sign(stat*delta).sum()+delta.size)  # units of half a win
        total = int(pay[np.arange(len(pay)), binary.argmax(-1)].sum())
        assert pay.sum() == report["uniform"]
        out[name] = dict(agreements=correct(one), disagreements=correct(both),
                         unrestricted=correct(one+both), binary=correct(binary),
                         dot=int((delta*binary).sum()), count=delta.size, selection=total,
                         checks=[bool((delta*binary).sum() > 0), 10*correct(binary) < 13*delta.size,
                                 correct(one) > correct(both), total*36 > report["uniform"],
                                 total <= max(final)])
    return out


if __name__ == "__main__":
    data = json.loads((r.e.HERE/"crossed-6001.json").read_bytes())
    print(analyze(data))
