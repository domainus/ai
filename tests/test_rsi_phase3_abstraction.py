from fractions import Fraction
from itertools import combinations, product
import json
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase3 import abstraction as a, parts, pressure, programs as p, relearn as r, replace


def test_direct_match_kernel_and_centering_at_both_levels():
    rng = np.random.default_rng(184)
    for values in (2, 12):
        old = rng.integers(0, values, size=(2, 4, 6, 5))
        offers = rng.integers(0, values, size=(7, 6, 5))
        score = rng.integers(-2, 3, size=(2, 4))
        view = a.views(old, score, offers)
        for m in range(1, 32):
            fields = [j for j in range(5) if (m >> j) & 1]
            match = ((offers[:, None, None, :, None, fields] ==
                      old[None, :, :, None, :, fields]).all(-1)).sum((-2, -1))
            expected = sum((match[:, g, x]-match[:, g, y])
                           for g, x, y in np.ndindex(2, 4, 4) if score[g, x] > score[g, y])
            assert np.array_equal(view[m], expected)
        assert not a.views(old, 0*score, offers).any()
        assert np.array_equal(a.predict(a.WHOLE, view), 6*view[31])
        assert np.array_equal(view, -a.views(old, -score, offers))
    assert len(set(map(tuple, a.symbolic(range(1, 32))))) == 31


def test_pressure_exact_reversals_and_shortlists():
    def variation(seq):
        nonzero = [x > 0 for x in seq if x]
        return sum(x != y for x, y in zip(nonzero, nonzero[1:]))

    assert pressure.order(np.array([3, 0, 3, 4, 3])).tolist() == [1, 4, 2, 0, 3]
    for seq in product((-1, 0, 1), repeat=6):
        u = [0, *np.cumsum(seq).tolist()]
        v = pressure.curve(u)
        diff = [b-c for c, b in zip(v, v[1:])]
        assert variation(diff) <= variation(seq)
        for m, delta in enumerate(diff, 1):
            gains = sum((7-j)*comb(j, m)*seq[j-1] for j in range(m, 7))
            assert delta == Fraction(gains, (7-m)*comb(7, m))
        assert diff[-1] == Fraction(seq[-1], 7)
    u = np.array([[1, 2, 0, 7], [5, 2, 5, 1], [4, 0, 1, 3]])
    rows = pressure.surface(u)
    for m, k in np.ndindex(3, 4):
        payoffs = [int(u[left[-1], right[-1]]) for left in combinations(range(3), m+1)
                   for right in combinations(range(4), k+1)]
        assert rows[m][k] == Fraction(sum(payoffs), len(payoffs))
    assert pressure.surface(np.full((36, 36), 10368))[-20][-20] == 10368


def test_screens_and_protected_candidates():
    d = json.loads((p.e.HERE/"selfplay-5801.json").read_bytes())
    traces = d["data"]["practice"]["traces"]
    room = json.loads((p.e.HERE/"parts-room.json").read_bytes())
    assert room["origin"] == p.e.digest(traces[:18])
    v = np.asarray(parts.inspect(room["errors"]))
    assert v[1]/v.sum() == pytest.approx(.93494239)
    age = np.asarray([[c[7] == "+4AA" for c in parts.menu(i, p.h.decode(t))[:6]]
                      for i, t in enumerate(traces[:18])])
    hits = (np.asarray(room["errors"]) == 0).reshape(18, 6, 6, 36).sum((1, 3))
    assert (age.sum(), hits[age].sum(), hits[~age].sum()) == (53, 3344, 158)
    protected = json.loads((p.e.HERE/"protected.json").read_bytes())
    assert protected["origin"] == p.e.digest(traces[18:])
    for i, trace in enumerate(traces[18:]):
        codes = p.h.options(i, p.h.decode(trace))
        assert len(codes) == 36 and all(c[7] == "+4AA" for c in codes)


def test_source_blind_query_and_no_crossing_episodes():
    rng = np.random.default_rng(30)
    x = rng.integers(0, 6, (12, 36, 36))
    def fit():
        return p.Exercises(30, "practice", {"traces": p.h.source()[:12], "errors": x})

    early = fit()
    x[0] = 0
    x[6:] = 0
    x[:, :, 18:] = 0
    late = fit()
    assert np.array_equal(early.fits[0], late.fits[0])
    assert not np.array_equal(early.fits[1], late.fits[1])
    assert not late.fits[6:].any()
    with pytest.raises(ValueError):
        late.fit(3, [3, 4, 5])
    assert p.offers(2, p.MIXED, True) == p.offers(2, a.WHOLE, True)
    assert all(len(set(p.offers(i, p.MIXED))) == 36 for i in range(8))


def test_public_relearning_record():
    d = json.loads((p.e.HERE/"relearn-5901.json").read_bytes())
    result = r.recount(d)
    counts = np.asarray(d["outputs"]["certificates"])
    assert counts.sum() == sum(row["runs"]*row["starts"] for row in d["costs"])
    assert counts[0, 1] == counts[1, 0] == 0
    for i, row in enumerate(d["choices"]["lessons"]):
        seen = {tuple(rule) for group in row["train"] for rule in group["proposals"]}
        assert seen.isdisjoint(p.pending(5901, i, row["train"]))
    assert d["tokens"] == p.e.tokens(60, 0)
    for sig, history in d["history"].items():
        assert history["self"][0] == history["first"][0] == history["static"][0]
        assert [list(a.WHOLE)]+[v["rule"] for v in history["self"][:-1]] == [
            v["teacher"] for v in history["self"]]
        for arm in p.ARMS:
            path = d["choices"]["paths"][sig][arm]
            for step, ids in enumerate(path):
                direct = result["direct"][sig][arm][step]
                c = [n for i, j in enumerate(ids) for n in d["outputs"]["direct"][i][str(j)]]
                assert sum(c) == direct["hits"] and len(c) == 18*36
                for k in (1, 4, 16):
                    hits = sum(comb(16, k)-comb(16-y, k) for y in c)
                    assert direct["passes"][str(k)]["mean"] == pytest.approx(hits/(len(c)*comb(16, k)))


def test_pressure_and_public_substitutions(monkeypatch):
    d = json.loads((p.e.HERE/"relearn-5901.json").read_bytes())
    curves = pressure.analyze(d)
    calls = []
    choose = p.choose

    def observe(key, current, teacher, history):
        calls.append(teacher)
        return choose(key, current, teacher, history)

    monkeypatch.setattr(p, "choose", observe)
    swaps = replace.choices(d)
    for sig, group in swaps.items():
        for g, row in enumerate(group["swaps"]):
            first = next((tuple(z["rule"]) for z in d["history"][sig]["self"][:g]
                          if z["winner"]), a.WHOLE)
            assert calls[1] == first
            del calls[:3]
            assert row["self"]["fresh"] == group["fresh"][g+1]
        last = curves[f"{sig}/6"]
        assert last["predictions"] == [True, True, False, False]
        assert last["surface"][-1][-1] == max(x[-1] for x in last["surface"])
    assert not calls
