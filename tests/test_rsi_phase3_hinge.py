import numpy as np
import pytest

from research.llm_rsi.phase3 import and_word as w, hinge as h, hinge_bound as b
from research.llm_rsi.phase3 import tower as t, tower_check as check


def test_both_wings_really_send_the_active_anchor_to_the_same_target():
    for g in (t.A, t.B):
        program = h.wing(g, range(9))
        for mask in range(512):
            p = w.replay(6, program, mask)
            assert (p == t.I if not mask else w.rename(p, g) == h.C)


def test_no_slack_at_sixteen():
    for n in range(2, 17):
        word = h.template(n)
        assert w.counts(n, word) == tuple(h.price(j) for j in range(n))
        assert check.table(n, word) == 1 << n
    assert len(word) == 172


def test_tree_against_independent_integer_convolution():
    best = [0, 1]
    table = np.full((81, 81), 10**10, np.int64)
    table[1, 1] = 2
    for n in range(2, 81):
        # Append one subtree in the j-th slot of a root with j children.
        for j in range(2, n+1):
            table[j, n] = min(table[j-1, k]+h.price(j-1)*best[n-k] for k in range(j-1, n))
        best.append(int(min(table[2:n+1, n])))
        table[1, n] = 2*best[-1]
        assert h.cost(n) == best[-1]
    for n in (1, 3, 5, 12, 16):
        word = h.compile_and(n)
        assert check.table(n, word) == 1 << n
        assert len(word) == h.cost(n)
    assert h.cost(1024) == 80384
    with pytest.raises(ValueError):
        h.cost(0)


def test_endpoint_reduction_and_dual_action():
    ops = t.MOVES
    for g in ops:
        assert [p for p in b.POINTS if b.rename(g, p) == p] == list(b.line(g))
        for l in b.LINES:
            assert (tuple(sorted(b.rename(g, x) for x in l)) == l) == (b.point(g) in l)
        for f in ops:
            assert t.commutes(g, f) == (b.point(g) == b.point(f) or b.line(g) == b.line(f))
    # Two different moves with different points and lines have at most one common neighbor.
    common = b.COMM.astype(int) @ b.COMM
    assert common[~b.COMM].max() == 1
    assert common[b.COMM & ~np.eye(45, dtype=bool)].min() == 3
