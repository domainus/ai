from itertools import permutations, product

import numpy as np
import pytest

from research.llm_rsi.phase3 import assay as a, exchange, self_assay as r, typed

TRI = ((0, 1), (0, 2), (1, 2))


def valid(host, candidate):
    return all(host.labels[k, 0, candidate[i]] == host.labels[k, 1, candidate[j]]
               for k, (i, j) in enumerate(host.graph))


def test_search_and_class_quotient_against_all_assignments():
    orders = list(permutations(range(3)))*8
    modes = np.repeat(np.arange(8), 6)
    outcomes = set()
    for k, style in product(range(12), "PHN"):
        for d in (1, 2):
            host = typed.host(TRI, TRI[:k % 4], k, 4, d, style)
            truth = any(valid(host, p) for p in product(range(4), repeat=3))
            outcomes.add(truth)
            hits, traces, images = host.apply(orders, 85, modes)
            assert np.all(hits == truth)
            assert all(valid(host, row) for row in images[hits == 1])
            assert max(traces.sum(1)) <= 4+16+64
            if style == "H":
                assert host.verify([3, 3, 3])
            if not truth:
                with pytest.raises(ValueError):
                    host.verify([0, 0, 0])
    assert outcomes == {False, True}


def test_shuffle_and_limits():
    h = typed.host(TRI, set(), 2, 64, 4)
    other = h.shuffle(222)
    assert a.singleton_edges(TRI, h.rows) == set()
    for u in (h, other):
        assert u.verify(np.array([row.argmin() for row in u.labels[[0, 0, 1], [0, 1, 1]]]).tolist())
        hits, trace, _ = u.apply([[0, 1, 2]], 2)
        assert not hits.any() and trace.sum() == 2
        with pytest.raises(ValueError):
            u.apply([[0, 1, 1]], 7)
    assert not np.array_equal(h.rows, other.rows)
    with pytest.raises(ValueError):
        typed.host(TRI, TRI, 0, 65, 5)
    with pytest.raises(ValueError):
        h.verify([-1, -1, -1])


def test_identical_language_for_judging_judges():
    x = np.zeros((2, 4, 18), dtype=int)
    x[0, 3, 1] = x[1, 1, 1] = 10
    x[0, 1, 7] = x[1, 0, 7] = 12
    y = x.copy()
    y[0, 3, 1] = 20
    teachers = [a.START, ("+3NC",)]
    picks, pos = r.assess(x, y, teachers, a.START)
    assert picks.tolist() == [[3, 1], [1, 0]]
    assert pos.tolist() == [270, 0]
    assert r.assess(x, y, teachers, a.ALL)[1].tolist() == [90, 72]
    assert r.assess(x, y, teachers, ("+3NC",))[1].tolist() == [0, 216]
    with pytest.raises(ValueError):
        a.encode(["+3ZZ"])


def test_hindsight_cap_is_attained_per_endpoint():
    hits = np.random.default_rng(90).integers(0, 17, size=(3, len(a.RUNGS), 4))
    bounds = r.ceiling(hits)
    rows = [r.measure(np.stack([h[:, k] for h, k in zip(hits, indices)]), a.RUNGS)
            for indices in product(range(4), repeat=3)]
    for k in ("1", "4", "16"):
        assert bounds[k] == max(v[k]["mean"] for v in rows)
    assert bounds["d"] == max(v["1"]["d"] for v in rows)
    assert 6*96*16 == r.EXTRA*len(a.RUNGS)*16


def test_deterministic_public_build():
    def once():
        school = a.build(9343)
        return school.probe("scout"), school.exam("jury", (4, 9), 2)
    (x, u), (y, v) = once(), once()
    assert np.array_equal(x, y) and np.array_equal(u, v)
    assert x.shape == (16, 18) and u.shape == (2, 2, 16)


def test_only_the_other_half_chooses_the_teacher():
    x = np.zeros((16, 6, 2), int)
    x[:4, 2] = x[4:8, 1] = x[8:12, 4] = x[12:16, 3] = 1
    before = exchange.send(x)
    assert before[:, 0].tolist() == [1]*4+[2]*4+[3]*4+[4]*4
    x[:4, 5, 1] = 99
    after = exchange.send(x)
    assert np.flatnonzero(before[:, 1] != after[:, 1]).tolist() == [4, 5, 6, 7]
