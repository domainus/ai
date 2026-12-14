"""Independent checks for 51A, including actual flat code and the tree optimizer."""

import pytest

from research.llm_rsi.phase3 import and_census as c, and_tree as t, and_word as w


def test_support_classification_and_insertions():
    assert c.anchors() == {"left": 24, "right": 24}
    assert w.classify(14) == (164, {"EE": 1680, "EB": 5712, "RB": 180})
    assert c.double_census() == [4, 176, 1024, 1408, 256, 0]


def test_each_trigger_and_a_missing_gate():
    for width in range(6, 17):
        last = max(2, 1+(width-6)//2)
        for k in range(last+1):
            code = w.word(width, w.trigger(width, k))
            assert w.check(width, k+2, code)
            assert not w.check(width, k+2, code[1:])
        with pytest.raises(ValueError):
            w.trigger(width, last+1)


def test_flat_register_contents():
    for n in range(1, 13):
        code = t.compile_and(n)
        assert len(code) == t.cost(n)
        for bits in range(1 << n):
            data = list("ABCDEF")
            for var, p in reversed(code):
                if bits >> var & 1:
                    for a, b in w.pairs(p):
                        data[a], data[b] = data[b], data[a]
            assert "".join(data) == ("BACDFE" if bits+1 == 1 << n else "ABCDEF")
    assert t.cost(8) == 40 < len(w.word(6, w.compound(4))) == 44


@pytest.mark.parametrize("four,eight", [(0, 0), (2, 0), (2, 4), (3, 2)])
def test_cost_against_root_partition_dp(four, eight):
    best = [0, 1]
    for n in range(2, 80):
        # Make the optimal allocation to each prefix of the root's possible children.
        layer = [0]+[float("inf")]*n
        score = float("inf")
        for price in [2, 2]+[4]*four+[8]*eight:
            layer = [min((layer[m-k]+price*best[k] for k in range(1, min(m+1, n))),
                         default=float("inf")) for m in range(n+1)]
            score = min(score, layer[n])
        best.append(score)
        assert score == t.cost(n, four, eight)
    assert 1 < t.exponent(four, eight) <= 2


def test_output_relabeling():
    for p in w.moves(6):
        m = w.wiring(p)
        assert sorted(m) == list(range(6))
        assert w.rename(m, w.swap(6, 0, 1, 4, 5)) == p
