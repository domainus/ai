"""Independent first-pass enumeration and endpoint checks on public synthetic inputs."""

from fractions import Fraction as Q
from itertools import product
import json
from math import comb
from pathlib import Path

import numpy as np
import pytest

from research.llm_rsi.conflict import counter, finite, law


HERE = Path(law.__file__).parent


def direct(p, word):
    valid, invalid, left = Q(), Q(), Q(1)
    for tag in word:
        a, f = (1, Q(5, 8)) if tag else (0, Q(1, 8))
        valid += left*p*a
        invalid += left*(1-p)*f
        left *= 1-p*a-(1-p)*f
    return valid+invalid, valid


def aggregate(p, route, n):
    words = ((True,)*n, (False,)*n)
    if route == "alternate":
        words = tuple(tuple((i+j) % 2 for i in range(n)) for j in range(2))
    if route == "fresh":
        words = tuple(product((False, True), repeat=n))
    if route in ("mixed", "critical"):
        m = Q(2, 3) if route == "mixed" else Q(1, 2)
        return tuple((1-m)*x+m*y for x, y in zip(aggregate(p, "alternate", n),
                                                  aggregate(p, "shared", n), strict=True))
    return tuple(sum(v)/len(words) for v in zip(*(direct(p, w) for w in words), strict=True))


def test_polynomials_at_enough_distinct_nodes():
    # Degree at most N for each of the unconditional mark probabilities.
    for route in law.ROUTES:
        for n in (1, 2, 5, 8):
            f, t, g = law.polynomial(route, n)
            for j in range(n+1):
                p = Q(j, n)
                actual = law.at(f, p), law.at(t, p)
                assert actual == aggregate(p, route, n)
                assert p*(1-p)*law.at(g, p) == actual[1]-p*actual[0]


def test_shift_against_every_complementary_word_pair():
    for n in (2, 3, 6, 8):
        for p in (Q(1, 12), Q(1, 2), Q(5, 6)):
            def criteria(args):
                f, t = args
                h = sum(comb(3, k)*f**k*(1-f)**(3-k)*Q(7*k, 6+7*k) for k in range(4))
                return f, t-p*f, t/f, p+(t/f-p)*h

            lower, upper = (criteria(aggregate(p, r, n)) for r in ("shared", "alternate"))
            for word in product((0, 1), repeat=n):
                pair = direct(p, word), direct(p, [1-i for i in word])
                point = criteria([sum(col)/2 for col in zip(*pair, strict=True)])
                assert all(lo <= v <= hi for lo, v, hi in zip(lower, point, upper, strict=True))


def test_joint_phase_boundary_and_exceptions():
    assert law.certificate() == json.loads((HERE/"certificate.json").read_text())
    assert [r["rho"] for r in law.certificate()["switches"]] == ["6555965/7030976", "1/2"]
    assert law.outcomes("mixed")["interior"]
    assert law.outcomes("critical")["1"]["a"] == "0"
    for delta in (Q(-1, 10**20), 0, Q(1, 10**20)):
        f = aggregate(Q(0), "alternate", 8)[0]
        assert law.outcomes("alternate", 1/f+delta)["0"]["finite"] == (delta > 0)
        check = law.outcomes("alternate", Q(16, 5)+delta)
        assert check["1"]["infinite"] == (delta < 0)
    for r in ("critical", "mixed", "shared", "alternate", "fresh"):
        assert not law.outcomes(r, 1)["0"]["finite"]
    assert law.outcomes("alternate", Q(51, 50))["0"]["finite"]
    assert not law.outcomes("fresh", Q(51, 50))["0"]["finite"]
    with pytest.raises(ValueError):
        law.outcomes("alternate", n=2)
    with pytest.raises(ValueError):
        law.outcomes("fresh", c=1.01)


def test_reversals():
    f, t = aggregate(Q(1, 2), "alternate", 2)
    h, s = aggregate(Q(1, 2), "shared", 2)
    assert (t-s, f-t-h+s) == (Q(12, 64), Q(6, 64))
    reversal = counter.reversal()
    assert Q(reversal["difference"]) > 0 and Q(reversal["six_visit_difference"]) > 0
    f = law.polynomial("shared")[0]
    mean = (9*law.at(f, Q(1, 100))+law.at(f, Q(99, 100)))/10
    assert mean < law.at(f, Q(1, 8))
    for w in ("alternate", "shared", "fresh"):
        a, b = aggregate(Q(1, 8), w, 8)
        assert (8*b < a) == (w == "shared")
    for n in range(1, 15):
        f, _, g = law.polynomial("shared", n)
        assert (law.at(g, 0) < 0) == (n >= 7)
        if n >= 7:
            assert min(law.bernstein(-g)) > 0
            assert min(law.bernstein(-f.diff(law.P))) > 0


def enumerate_two(p, n, route, t=1):
    if t == 3:
        return p, Q(p >= Q(1, 8))
    f, tr = aggregate(p, route, 8)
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
            f, yes = aggregate(Q(j, 256), route, 8)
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
        a = j["cells"][f"alternate_{b}"]["mean"][0]
        assert (a-j["cells"][f"shared_{b}"]["mean"][1])*25 > q
        assert (a-j["cells"][f"fresh_{b}"]["mean"][1])*200 > q
