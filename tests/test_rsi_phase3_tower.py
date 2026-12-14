"""Recursive compiler, bit-sliced verifier, optimal tree prices."""

from itertools import islice

import pytest

from research.llm_rsi.phase3 import and_word as w, tower as t, tower_check as check, tower_tree as r


def test_all_compatible_pairs():
    assert check.local()["cases"] == 324
    for i in range(2, 6):
        for g, d in zip([g for j, g in t.SEED if j == i], t.flexible()[i]):
            for branch in (False, True):
                code = t.signal(g, d, list(range(7)), branch)
                for bits in range(128):
                    expected = g if bits & 1 else d if bits else t.I
                    assert w.replay(6, code, bits) == expected


@pytest.mark.parametrize("branch", [True, False])
def test_flat_registers(branch):
    for n in range(1, 13):
        code = r.compile_and(n, branch)
        assert w.check(6, n, code)
        assert check.table(n, code) == 1 << n
        with pytest.raises(ArithmeticError):
            check.table(n, code[1:])
    for n in (13, 20, 26):
        code = t.template(n, branch)
        assert w.counts(n, code) == tuple(islice(r.sockets(branch), n))
        assert check.samples(n, code) == n+66


@pytest.mark.parametrize("branch", [True, False])
def test_partition_and_heap_agree(branch):
    # Compute each root split independently of the shell recurrence.
    end = 180
    prices = list(islice(r.sockets(branch), end))
    score = [0, 1]
    cost = [[float("inf")]*(end+1) for _ in range(end+1)]
    cost[0][0] = 0
    for n in range(2, end+1):
        cost[1][n-1] = prices[0]*score[-1]
        for k in range(2, n+1):
            cost[k][n] = min(cost[k-1][n-j]+prices[k-1]*score[j] for j in range(1, n-k+2))
        score.append(min(cost[k][n] for k in range(2, n+1)))
        assert score[-1] == r.cost(n, branch)
    assert score[180] == len(r.compile_and(180, branch))
    assert r.cost(1024, branch) == (87552 if branch else 89344)


def test_separate_breaks():
    assert next(n for n in range(1, 200) if r.cost(n) < r.cost(n, False)) == 141
    assert r.exponent() < r.exponent(False)
    assert r.cost(10**6) == 4891344896
