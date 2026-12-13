from fractions import Fraction as Q
from itertools import product
import json

import numpy as np
import pytest

from research.llm_rsi.phase3 import absolute, apprentice as a, curriculum as t, room, transmission as tr


def test_signal_is_odd_but_the_rule_is_even():
    for i in range(21):
        for j in range(21-i):
            p = (Q(i, 20), Q(j, 20), Q(20-i-j, 20))
            law = dict(zip([1, -1, 0], p))
            assert sum(s*w for s, w in law.items()) == p[0]-p[1]
            assert sum(int(np.sign(s+r))*w*z for s, w in law.items()
                       for r, z in law.items()) == (p[0]-p[1])*(1+p[2])
    assert Q(3, 20)*(1+Q(17, 20)) == Q(111, 400) > Q(1, 5) > Q(3, 20)
    x = np.array([[1, 0], [0, -1], [0, 1]])
    app = np.array([[6, 5], [0, -4], [10, -1]])  # tenths
    i, j = np.triu_indices(3, 1)
    diff = x[i]-x[j]
    response = diff@app.T
    hi, lo = (app[f(response, 1), 0] for f in (np.argmax, np.argmin))
    assert (diff[:, 0]*(hi-lo)).tolist() == [6, 4, 0]
    assert hi[:2].tolist() == [6, 10]
    basis = np.eye(2, dtype=int)
    d, h = np.array([[1, 2], [0, 0]]), np.array([[2, 1], [0, 0]])
    for l in range(65):
        weight = Q(l, 16)
        assert tr.exact(basis[1], basis[0], d, h, weight) == 0
        assert tr.exact(-basis[1], basis[0], d, h, weight) == (Q(1, 2) < weight < 2)
    rng = np.random.default_rng(102)
    for _ in range(100):
        d, h = rng.integers(-6, 7, (2, 9, 4))
        u, v = rng.integers(-2, 3, (2, 4))
        best = [int(np.argmax((d@w)*(h@w))) for w in (u+v, u-v)]
        assert tr.even_score(d, h, u, v) == (best[:1] if best[0] == best[1] else [])
        assert tr.exact(u, v, d, h) == tr.exact(-u, -v, d, h)
    for q in range(9):
        for x, y in product(range(-4, 5), repeat=2):
            assert tr.stronger(x, y, q*q) == (x+y*q > 0)


def test_even_channels_lose_at_least_two_powers():
    # Enumerate the actual sign channel, including biased noise and the sharp two-bit case.
    for m in range(1, 5):
        cube = tuple(product([-1, 1], repeat=m))
        table = {}
        for i, x in enumerate(cube):
            table[x] = table.get(tuple(-v for v in x), (3*i*i+2*i) % 7)
        avg = Q(sum(table.values()), len(cube))
        g = {x: v-avg for x, v in table.items()}
        for eps in [Q(i, 4) for i in range(5)]:
            def noisy(x):
                return sum(v*eps**h*(1-eps)**(m-h) for y, v in g.items()
                           for h in [sum(i != j for i, j in zip(x, y))])
            rho = 1-2*eps
            assert sum(noisy(x)**2 for x in cube) <= rho**4*sum(v*v for v in g.values())
            if m <= 2:
                assert all(noisy(x) == rho**2*g[x] for x in cube)
            a1, a2 = 30, 1
            assert tr.payments([a1, a2, a2, a1], eps) == Q(31+rho*rho*29, 2)


def test_least_utility_over_paired_dependence():
    def add(mass, delta, x):
        law = {-1: (x-delta)/2, 1: (x+delta)/2, 0: 1-x}
        return {i: sum(p*mass.get(i-j, 0) for j, p in law.items())
                for i in range(min(mass)-1, max(mass)+2)}

    def mean(law):
        return sum(int(np.sign(i))*p for i, p in law.items())

    for k in range(-6, 7):
        delta = Q(k, 6)
        laws = [{0: Q(1)} for _ in range(abs(k), 7)]
        for n in range(1, 19):
            laws = [add(mass, delta, Q(i, 6)) for i, mass in enumerate(laws, abs(k))]
            signs = list(map(mean, laws))
            assert all((y-x)*delta <= 0 for x, y in zip(signs, signs[1:]))
            for h in [-1, 1]:
                estimate = absolute.conservative(float(delta), h, n)
                assert abs(h*estimate-min(h*s for s in signs)) < 1e-12
    a1 = add({0: Q(1)}, Q(-1, 10), Q(1, 2))
    assert mean(add(a1, Q(3, 5), 1)) > mean(add(a1, Q(3, 5), Q(3, 5)))


def fake(n):
    rng = np.random.default_rng(23)
    return [dict(order=rng.permutation(36), flat=int(rng.integers(630)),
                 scores=rng.integers(-210, 211, (3, 11, 36)),
                 source=rng.integers(2, size=(36, 18)), effect=rng.integers(2, size=(36, 18)))
            for _ in range(n)]


def test_paid_rows_and_timing():
    rows = fake(36)
    b = t.Block(rows[:6])
    paid = b.fund(t.INITIAL)
    assert np.array_equal(b.fund(-3*t.INITIAL), paid)
    source = t.labels(rows[:6], "source", 18)
    response = t.labels(rows[:6], "effect", 18)
    record, x, y = b.observe(paid, source, response)
    for j, ij in enumerate(paid):
        i, k = t.I[ij], t.J[ij]
        assert y[j, 0] == source[j, i]-source[j, k]
        axis = b.x[j, i]-b.x[j, k]
        assert np.array_equal(axis, x[j, 0])
        for pos, m in enumerate(sorted(set(range(6))-{j}), 1):
            s = b.x[m]@axis
            assert np.array_equal(x[j, pos], b.x[m, s.argmax()]-b.x[m, s.argmin()])
            assert y[j, pos] == response[m, s.argmax()]-response[m, s.argmin()]
        assert np.array_equal(b.h[j, ij], x[j, 1:].sum(0))
    assert record["signed"] == int(np.sign(y[:, 0])@y[:, 1:].sum(1))
    history = t.train(rows)
    for row in rows[-6:]:
        for label in ("source", "effect"):
            row[label] = 1-row[label]
    new = t.train(rows)
    for kind, arms in history.items():
        for arm, old in arms.items():
            assert old[:5] == new[kind][arm][:5]
            assert old[5]["pairs"] == new[kind][arm][5]["pairs"]
        assert arms["first"][:2] == arms["self"][:2]
    rows[0]["source"][2, 0] = 2
    with pytest.raises(ValueError):
        t.labels(rows, "source", 6)


def test_frozen_trial():
    d = json.loads((a.e.HERE/"lesson-6101.json").read_bytes())
    checks = a.recount(d)
    change = absolute.check(d)
    bounds, direct = room.bounds(d)
    for k, result in checks.items():
        ceiling, gains = bounds[k]
        primary = result["report"]["self6"]
        assert primary["teacher"]["hits"] <= direct
        assert change[k]["self"]["value"][0] <= ceiling["signed"] <= ceiling["free"]
        assert gains["self6"][0]-sum(gains["self6"][1]) == primary["true"]["hits"]
        assert ceiling["rungs"][2] >= 24*24*16
        assert result["claims"]["invariant"]
        evidence = tr.score(d, k)
        assert evidence["anchors"]["0"]["changed"] == 0
        assert not any(evidence["deviations"].values())
        assert evidence["anchors"]["1"]["hits"] == [
            result["report"]["self6"][arm]["hits"] for arm in ("prior", "prior_reverse")]
