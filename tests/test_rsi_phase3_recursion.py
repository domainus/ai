from fractions import Fraction
from itertools import permutations, product
import json
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase3 import autosearch as a, geometry as g, recursion as r, selfplay as s


def test_random_reference_includes_incumbent_ties_and_every_order():
    utility = [12, 0, 7, 6, 21]
    for values in product(range(3), repeat=5):
        for m in range(5):
            winners = [max((0, *p), key=values.__getitem__) for p in permutations(range(1, 5), m)]
            assert g.feasible(values, m) == sorted(set(winners))
            exact = Fraction(sum(utility[j] for j in winners), len(winners))
            assert r.random_mean(values, utility, m) == exact
    values = [1, 1, 2, 2, 0]
    gains = g.credit(values, utility, [0, 2, 3])
    assert gains == [utility[2]-r.random_mean(values, utility, 2), 0]


def test_disjoint_spheres_and_signed_alignment():
    costs = [int(a.DIST[list(c)].min(0).sum()) for c in g.packings()]
    assert costs == [73]*210 and g.PACK in g.packings()
    assert g.coefficient() == Fraction(7282805, 5355312)
    for error in range(64):
        # All targets and even deterministic, coordinate-specific error masks.
        gains, predicted = 0, 0
        for z in range(64):
            actual = z ^ error
            f = -a.DIST[z]
            sweep = g.sweep(f)
            assert len(set(sweep)) == 7 and g.optimum(f, sweep) == z
            w = g.optimum(f, g.PACK)
            gains += int(a.DIST[actual, w]-a.DIST[actual, z])
            predicted += (z ^ w).bit_count()-2*((z ^ w) & error).bit_count()
        assert gains == predicted
        if error in (0, 63):
            assert gains == (73 if not error else -73)
    assert g.changes(a.DIST[45]) == 0
    assert g.changes([i.bit_count() % 2 for i in range(64)]) == 6


def test_query_callback_and_only_observed_ranks_matter():
    scores = np.random.default_rng(0).integers(-5, 6, 64)
    for op in a.OPS:
        paid = {}
        def read(j):
            assert j not in paid
            paid[j] = int(scores[j])
            return scores[j]
        search = a.search((op,)*6, a.orders(8), read)
        assert search["points"] == list(paid) and len(paid) == 7
        assert search["best"] == max(paid, key=paid.get)
        changed = a.search((op,)*6, a.orders(8), lambda j: paid[j]**3)
        assert search["points"] == changed["points"]
        assert a.search((op,)*6, a.orders(8), lambda j: 1)["best"] == 0
    points = [0, 4, 31, 3]
    values = np.array([4, 2, 7, 2])
    rank = [1, -2, 3, -2]
    for rule in ("linear", "pairs"):
        for i, total in enumerate(a.priority(rule, points, values)):
            def term(j):
                bits = [(-1 if (i ^ j) >> b & 1 else 1) for b in range(6)]
                if rule == "linear":
                    return sum(bits)
                return sum(u*v for j, u in enumerate(bits) for k, v in enumerate(bits) if j != k)
            assert total == sum(w*term(j) for w, j in zip(rank, points, strict=True))


def test_prefix_causality_and_jury_mask():
    x = np.random.default_rng(123).integers(0, 7, (36, 64, 36))
    def run(y):
        return r.paths(829, r.Projects(829, "practice", y))

    h = run(x)
    y = x.copy()
    y[18:] = 0
    alt = run(y)
    for signal, arms in h.items():
        assert arms["self"][0] == arms["static"][0] == arms["first"][0]
        assert [a.FLAT]+[row["rule"] for row in arms["self"][:-1]] == [
            row["controller"] for row in arms["self"]]
        assert all(row["controller"] == a.FLAT for row in arms["static"])
        for name, path in arms.items():
            assert path[:3] == alt[signal][name][:3]
    x[..., 24:] = 0
    assert h["noisy"] == run(x)["noisy"]
    with pytest.raises(ValueError):
        r.Projects(829, "scout", x[..., :18]).grade(a.FLAT, 6, 1)


def test_public_recount():
    d = json.loads((s.e.HERE/"selfplay-5801.json").read_bytes())
    assert d["tokens"] == s.e.tokens(60, 0)
    z = s.recount(d)
    for signal, paths in d["choices"]["direct"].items():
        for arm, steps in paths.items():
            for t, ids in enumerate(steps):
                stats = z["direct"][signal][arm][t]
                hits = [n for i, j in enumerate(ids) for n in d["outputs"]["direct"][i][str(j)]]
                assert len(hits) == 18*36 and 0 <= min(hits) <= max(hits) <= 16
                assert stats["hits"] == sum(hits)
                for k in (1, 4, 16):
                    p = sum(comb(16, k)-comb(16-y, k) for y in hits)/(len(hits)*comb(16, k))
                    assert stats["passes"][str(k)]["mean"] == pytest.approx(p)
    assert z["starts"] == 48*18*12
    assert all(entry["runs"] == entry["logical"] for entry in d["costs"])
