"""Synthetic checks of the fixed-count ordering proofs and six-step forecasts."""

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
import json
from math import comb
from pathlib import Path

import numpy as np
import pytest

from research.llm_rsi.ordering import finite, law, schedule


HERE = Path(law.__file__).parent


def direct(p, word):
    valid, invalid, left = Q(), Q(), Q(1)
    for tag in word:
        a, f = (1, Q(5, 8)) if tag else (0, Q(1, 4))
        valid += left*p*a
        invalid += left*(1-p)*f
        left *= 1-p*a-(1-p)*f
    return valid+invalid, valid


def aggregate(p, route):
    if route == "fold":
        return tuple((17*x+8*y)/25 for x, y in zip(aggregate(p, "prefix"),
                                                        aggregate(p, "block"), strict=True))
    words = []
    for k in (1, 7):
        if route == "priority":
            words.append((1,)*k+(0,)*(8-k))
        else:
            for i in {"prefix": (0, 1), "block": (7,), "shuffle": range(8)}[route]:
                words.append(tuple(int((j == i) == (k == 1)) for j in range(8)))
    return tuple(sum(v)/len(words) for v in zip(*(direct(p, w) for w in words), strict=True))


def test_polynomial_identities_and_certificate():
    for route in law.ROUTES:
        f, t, g = law.polynomial(route)
        for j in range(9):
            p = Q(j, 8)
            actual = law.at(f, p), law.at(t, p)
            assert actual == aggregate(p, route)
            assert p*(1-p)*law.at(g, p) == actual[1]-p*actual[0]
    c = law.certificate()
    assert c == json.loads((HERE/"certificate.json").read_text())
    assert [w["rho"] for w in c["endpoints"]] == ["2093689/3916920", "1/3"]
    assert c["gain_floor"] == "777536/1065457"
    assert law.at(law.polynomial("shuffle")[2], 0) > 0
    assert law.at(law.polynomial("shuffle")[2], 1) < 0
    assert all(law.at(law.polynomial(r)[0].diff(law.P), 0) < 0 for r in law.ROUTES)


def convex_scores(weights):
    # All integer convex prefix objectives are nonnegative sums of hinges plus affine terms.
    return [sum(q*max(0, sum(w[:j])-cut) for w, q in weights.items())
            for j in range(2, len(next(iter(weights)))) for cut in range(1, j)]


def test_all_four_word_panels_and_prefix_convex_order():
    checked = 0
    for panel in combinations_with_replacement(product((0, 1), repeat=4), 4):
        if len(set(map(sum, zip(*panel, strict=True)))) != 1:
            continue
        counts = Counter(map(sum, panel))
        probs = [Q(counts[m], 4) for m in range(5)]
        actual = convex_scores({w: Q(k, 4) for w, k in Counter(panel).items()})
        best = schedule.optimal(probs)
        schedule.verify_weights(probs, best)
        assert all(x <= y for x, y in zip(convex_scores(best), actual, strict=True))
        if probs == probs[::-1]:
            worst = schedule.symmetric_worst(probs)
            schedule.verify_weights(probs, worst)
            assert all(x >= y for x, y in zip(convex_scores(worst), actual, strict=True))
        checked += 1
    assert checked > 50


def test_asymmetric_counts_and_conflicting_worst_laws():
    for n in range(1, 12):
        for support in (range(n+1), (0, n), (n//2,), (1, n//2, n)):
            nums = [(2*m+1)**2 if m in support else 0 for m in range(n+1)]
            probs = [Q(v, sum(nums)) for v in nums]
            schedule.verify_weights(probs, schedule.optimal(probs))
            if probs != probs[::-1]:
                with pytest.raises(ValueError):
                    schedule.symmetric_worst(probs)
    a, b = schedule.conflicting_duals()
    both = {word for word in set(a) & set(b) if len(word) == 3}
    assert both and all("3" in word for word in both)
    for invalid in ([1], [1, -1, 1], [0.5, 0.5], [0, 0]):
        with pytest.raises(ValueError):
            schedule.optimal(invalid)


def test_majority_last_and_coupled_slate_counterexample():
    counts = [Q(m in (1, 7), 2) for m in range(9)]
    for solver, indices in ((schedule.optimal, (0, 1)), (schedule.symmetric_worst, (7,))):
        result = solver(counts)
        assert len(result) == 2*len(indices)
        for word, q in result.items():
            assert word.index(int(sum(word) == 1)) in indices and q == Q(1, len(result))
    true = [direct(Q(1, 2), w)[1] for w in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    assert sum(t*t for t in true)/3 > (sum(true)/3)**2
    for p in (Q(1, 2), Q(7, 8)):
        for j in (1, 4):
            # Concentrating prefix counts preserves pass and strictly lowers true pass.
            a, b = [tuple(sum(col) for col in zip(*(direct(p, w+suffix) for w in pair), strict=True))
                    for suffix in [(1,)*j] for pair in (((1, 0, 1, 0), (0, 1, 0, 1)),
                                                         ((1, 1, 0, 0), (0, 0, 1, 1)))]
            assert a[0] == b[0] and a[1] > b[1]


def test_other_couplings_change_the_mean_and_the_sign():
    p = Q(1, 2)
    def mark(k):
        fa, ta = direct(p, (k,)+(1-k,)*7)
        fb, tb = direct(p, (1-k, k)+(1-k,)*6)
        f, t = (fa+fb)/2, (ta+tb)/2
        return {1: t, 0: 1-f, -1: f-t}
    def expectation(i, j):
        return sum(a*b*Q(1+(x == 1)+(y == 1), 2+bool(x)+bool(y))
                   for x, a in mark(i).items() for y, b in mark(j).items())
    opposite = expectation(0, 1)
    same = (expectation(0, 0)+expectation(1, 1))/2
    assert opposite > (same+opposite)/2 > same
    assert round(float((same+opposite)/2), 8) == .51904995
    assert round(float(opposite), 8) == .51924673
    assert (mark(0)[1]**2+mark(1)[1]**2)/2 > ((mark(0)[1]+mark(1)[1])/2)**2

    def mass(q, word):
        left, total = Q(1), Q()
        for high in word:
            pos, neg = (Q(9, 10), Q(1, 10)) if high else (Q(1, 5), Q(4, 5))
            total += left*q*pos
            left *= 1-q*pos-(1-q)*neg
        return total
    for q, sign in ((Q(1, 10), -1), (Q(9, 10), 1)):
        high = [mass(q, w) for w in ((1, 0, 1, 0), (0, 1, 0, 1))]
        low = [mass(q, w) for w in ((1, 1, 0, 0), (0, 0, 1, 1))]
        assert (sum(high)-sum(low))/2 == sign*Q(".01764")


def test_physical_pair_by_complete_mark_enumeration():
    # Ternary marks for H, two marks for L. Include all-abstain slates.
    for p in (Q(1, 100), Q(1, 2), Q(1)):
        h = {1: p, -1: (1-p)*Q(5, 8), 0: (1-p)*Q(3, 8)}
        low = {-1: (1-p)/4, 0: (3+p)/4}
        gain = loss = reversed_gain = reversed_loss = Q()
        for first, rest in ((h, low), (low, h)):
            for m, *tail in product(first, *([rest]*7)):
                prob = first[m]/4
                for v in tail:
                    prob *= rest[v]
                old = next(filter(bool, tail+[m]), 0)
                for i in range(2):
                    new = next(filter(bool, tail[:i]+[m]+tail[i:]), 0)
                    assert bool(old) == bool(new)
                    gain += prob*(new == 1 and old != 1)
                    loss += prob*(old == 1 and new != 1)
                    backwards = tail[::-1]
                    alt = next(filter(bool, backwards[:i]+[m]+backwards[i:]), 0)
                    reversed_gain += prob*(alt == 1 and old != 1)
                    reversed_loss += prob*(old == 1 and alt != 1)
        assert (gain, loss) == tuple(p*(1-p)*law.at(u, p) for u in law.paired())
        assert gain-loss == aggregate(p, "prefix")[1]-aggregate(p, "block")[1]
        assert reversed_gain-reversed_loss == gain-loss
        if p == Q(1, 100):
            assert Q(".56568") < reversed_gain/(reversed_gain+reversed_loss) < Q(".56570")


def enumerate_two(p, n, route, t=1):
    if t == 3:
        return p, Q(p >= Q(1, 8))
    f, tr = aggregate(p, route)
    result = [Q(), Q()]
    for k in range(n+1):
        for u in range(k+1):
            w = comb(n, k)*comb(k, u)*tr**u*(f-tr)**(k-u)*(1-f)**(n-k)
            child = enumerate_two((n*t*p+u)/(n*t+k), n, route, t+1)
            for i in range(2):
                result[i] += w*child[i]
    return result


def test_inclusive_discontinuous_event_against_full_tree():
    for route in law.ROUTES:
        coins = finite.coins(route, 256)
        for j in (0, 1, 32, 160, 255, 256):
            f, yes = aggregate(Q(j, 256), route)
            exact = [f, 1-f, yes/f, 1-yes/f]
            assert np.array_equal(np.vstack(coins)[:, j], [int(v*finite.UNITS) for v in exact])
        for n in (1, 3):
            box = finite.enclose(256, coins, n, visits=2)
            for pair, value in zip(box.values(), enumerate_two(Q(1, 8), n, route), strict=True):
                assert pair[0] <= finite.UNITS*value <= pair[1]
    with pytest.raises(ValueError):
        finite.enclose(90, None, 2)
    coins[1][:, 0] = finite.UNITS
    with pytest.raises(ValueError, match="subprobability"):
        finite.enclose(256, coins, 2)


def test_committed_rounded_intervals_and_margins():
    j = json.loads((HERE/"forecast.json").read_text())
    q = j["units"]
    assert j["precise"] and j["max_width_units"]*500 <= q and len(j["cells"]) == 10
    for b in finite.BATCHES:
        a = j["cells"][f"prefix_{b}"]["mean"][0]
        assert (a-j["cells"][f"block_{b}"]["mean"][1])*40 > q
        assert (a-j["cells"][f"shuffle_{b}"]["mean"][1])*100 > q
