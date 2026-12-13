from itertools import combinations, permutations
from random import Random

import pytest

from research.llm_rsi.phase3 import foundry as f, fold, learn_index as l, motif as m, obstruction as o


def test_triangle_square_and_degree_parities():
    cycle = o.graph(((0, 1), (1, 2), (2, 3), (3, 0)))
    assert m.parity(cycle) == 1 << m.ALPHABET.index("Q")
    assert m.parity(o.K4) == 1 << m.ALPHABET.index("Q")
    for z in f.chain(11, 3)[:3]:
        h = o.shuffle(z.g, Random(5))
        assert m.parity(z.g) == m.parity(h)
        assert m.hashed(z.g) == m.hashed(h)
        for q in combinations(m.ALPHABET, 3):
            assert m.Sketch(("".join(q),))(z.g) == m.Sketch(("".join(q),))(h)


def test_checked_activation_and_fitted_bits():
    base = m.Sketch(("DEV",))
    rejected = [1 << m.ALPHABET.index(a) for a in "VVEENT"]
    chosen, score = m.choose(base, rejected, ["DVN", "QNT", "PNT"])
    assert score == [1, 2, 2] and chosen.words[-1] == "QNT"
    for bad in (("DDV",), ("HEL",), ("DFQ",)*6, [1, 2, 3]):
        with pytest.raises(ValueError):
            m.Sketch(bad)
    graph = f.chain(19, 1)[2].g
    with pytest.raises(ValueError):
        l.Panel(lambda g: g).test(graph, o.shuffle(graph, Random(3)))


def test_blank_first_wave_and_full_rejection_accounting():
    class Author:
        def offer(self, *args):
            return dict(raw=["".join(s)+"|" for s in permutations("QNT")])
    agenda = [[z.g for z in step] for step in zip(*(f.chain(4, i)[:3] for i in range(5)))]
    for regime in l.ARMS:
        z = l.school(agenda, 4, [f.HAND]*3, Author(), regime, True)
        assert not z[0]["words"] and not z[0]["added"]
        for j, row in enumerate(z):
            assert len(row["words"]) == j
            assert len(row["added"]) == (row["pairs"] if regime == "strong"
                                          else row["stats"]["rejected"])
