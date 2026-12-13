from itertools import product
from random import Random

import numpy as np
import pytest

from research.llm_rsi.phase3 import academy, catalog, compiler, docket, obstruction as o
from research.llm_rsi.phase3 import refutation as check, wheels as w


def test_odd_wheel_and_criticality():
    rng = Random(82)
    for k in (3, 5, 7, 9, 11):
        root = w.wheel(k)
        assert check.mass(root.g) == 1
        assert check.verify(o.shuffle(root.g, rng), "wheel", [], 1) == (1, ())
        item = w.splice(root, root, rng, fork=True)
        item.validate()
        bad, colors = w.switch(item, rng)
        assert sorted(map(len, o.neighbors(bad))) == sorted(map(len, o.neighbors(item.g)))
        assert all(colors[i] != colors[j] for i, j in bad)
        assert not catalog.Index([root.g]).plans(bad)
    with pytest.raises(ValueError):
        w.wheel(4)
    fake = o.graph([(0, i) for i in range(1, 8)] +
                   [(1, 2), (2, 3), (1, 3), (4, 5), (5, 6), (6, 7), (4, 7)])
    assert not check.wheel(fake)


def test_every_binary_split_versus_rational_size_and_dfs():
    rng = Random(28)
    prior = [w.wheel(3), w.wheel(5), w.wheel(7)]
    for depth in range(1, 6):
        basis = [o.shuffle(z.g, rng) for z in prior]
        stock, next_level = catalog.Index(basis), []
        for _ in range(5):
            i, j = rng.choices(range(len(prior)), k=2)
            z = w.splice(prior[i], prior[j], rng, depth % 2)
            z.validate()
            g = o.shuffle(z.g, rng)
            n = check.mass(g)
            assert n == 1 << depth
            expected = []
            for c in o.cuts(g):
                a, b = check.split(g, c)
                assert (a, b) == o.halves(g, c)
                assert n == check.mass(a)+check.mass(b)
                if check.mass(a) == check.mass(b):
                    expected.append(c)
            assert sorted(expected) == catalog.equal(g)
            plans = stock.plans(g)
            key = (min(i, j), max(i, j))
            leaves, req = check.verify(g, plans[key], basis, 2)
            assert leaves == 2 and tuple(sorted(req)) == key
            assert not check.accepts(g, plans[key], basis, 1)
            assert not check.accepts(g, plans[key], [], 2)
            _, cut, p, q = plans[key]
            assert not check.accepts(g, ("split", cut, p, ("call", q[1], q[2][:-1])), basis, 2)
            assert not check.accepts(g, ("split", (0, 0, 3), p, q), basis, 2)
            next_level.append(z)
        prior = next_level


def test_small_independent_three_color_enumeration():
    child = w.splice(w.wheel(3), w.wheel(3), Random(71))
    coloring, _ = w.switch(child, Random(72))
    for graph, truth in [(child.g, False), (coloring, True)]:
        feasible = any(all(c[u] != c[v] for u, v in graph)
                       for c in product(range(3), repeat=o.size(graph)))
        assert feasible == truth


def mock(key):
    rng = Random(key)
    def pair(n):
        i, j = rng.choices(range(n), k=2)
        return (1 << i) | (1 << j)

    return dict(key=key, support=[[[pair(3 if j == 0 else 12)] for _ in range(12)]
                                 for j in range(7)],
                clients=[[[pair(12)] for _ in range(8)] for j in range(6)])


def test_alternative_calls_and_future_counts():
    rules = [[3, 6], [1], [4], [8]]
    for mask, expected in [(0, 0), (3, 3), (6, 5), (5, 6), (15, 15)]:
        assert compiler.reach(rules)[mask] == expected
    world = mock(817)
    groups = world["support"]
    school = compiler.School(1, groups)
    for j, x in enumerate(school.values):
        for mask in (0, 7, 51, 892, 4095):
            seen = mask
            for t, future in enumerate(groups[j+1:]):
                seen = sum(1 << i for i, row in enumerate(future) if any(
                    needed & seen == needed for needed in row))
                assert x[mask, t] == seen.bit_count()
    for rule in [compiler.G0, compiler.TOTAL, compiler.UNIFORM]:
        plan, _ = school.learn(rule, 2)
        result = compiler.test(plan, world["clients"], 8)
        compiler.accepts(world, plan, result)
        assert all(m.bit_count() <= docket.QUOTA for m in plan)
        with pytest.raises(ValueError):
            compiler.accepts(world, plan, [result[0] ^ 1, *result[1:]])
        with pytest.raises(ValueError):
            compiler.accepts(world, [4095, *plan[1:]], result)


def test_reviewer_intervention_and_matching():
    for bad in ("+8Q+1R+3P|", "+8P+1R+3P|", "+3D|", "+0A+1C+4D|"):
        with pytest.raises(ValueError):
            compiler.apply(compiler.G0, bad)
    assert compiler.apply(compiler.G0, "-6A+3B+1C|") == (0, 3, 1, 0, 0, 0, 0, 0)
    scores = np.zeros((6, 8), int)
    scores[4, 0], scores[2, 1], scores[1, 2] = 1, 3, 2
    assert academy.shortlist(scores, compiler.G0, 3, "static") == [4, 0]
    assert academy.shortlist(scores, compiler.TOTAL, 3, "self") == [2, 1]
    offers = [{"raw": ["+4B+8C-1A|", "-1A+9D+7E|", "-1A-3B-3C|",
                       "+4A-3R+3P|", "+7R+9P+3E|", "+8E+2B+4C|"]}]*2
    tasks = [[mock(g*10+i) for i in range(2)] for g in range(2)]
    hist = academy.train(tasks, offers)
    for mode in hist.values():
        for rule in ("static", "first", "flat"):
            assert mode["self"][0]["live"] == mode[rule][0]["live"]
        for arm, steps in mode.items():
            for line in steps:
                assert len(line["trials"]) == 3 and len(line["scout"]) == 6
                assert line["scores"][line["trials"].index(line["pick"])] == max(line["scores"])
    assert academy.budget(8)["forward"] == 36*393
    assert academy.budget(2)["client_attempts"] == 24*16*8*6
    p, _ = academy.prepare(academy.policies(hist), tasks[0])
    q, _ = academy.prepare(academy.policies(hist), [dict(w, clients=[]) for w in tasks[0]])
    assert p == q
    metric = academy.report(p, tasks[0])
    assert metric["G0"]["gap"] == 0
    assert metric["G0"]["total"] == sum(map(sum, metric["G0"]["hits"]))
