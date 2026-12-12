"""Boundary tickets and public short paths. Never run the registered scalar stream here."""

from fractions import Fraction as Q
from types import SimpleNamespace

import numpy as np
import pytest

from research.llm_rsi.signed import lottery as lot, simulate, walk


def test_ambiguous_dyadic_ticket_revisits_the_same_cdf():
    word = lot.WORD
    # At 1/3 the dyadic expansion repeats, so a second full word can also straddle.
    seq = iter([word//3, word-1, 0])
    source = SimpleNamespace(bit_generator=SimpleNamespace(random_raw=lambda: next(seq)))
    words = np.array([0, word//3-1, word//3, word//3, word//3+1, word-1], np.uint64)
    chosen, more = lot.draw([1, 2], words, source)
    assert chosen.tolist() == [0, 0, 1, 0, 1, 1]
    assert more == [(2, word//3), (2, word-1), (3, 0)]
    # Uniform tickets exactly at a boundary start the next cell.
    cuts = np.array([k*word//8 for k in range(8)], np.uint64)
    answer, extra = lot.draw([1]*8, cuts, source)
    assert answer.tolist() == list(range(8)) and not extra


def test_score_extremes_exact_including_finite_precision_boundaries():
    row = [-273, 831, -10, 1, 1, 1, 1, -99]
    weights = lot.weights(row)
    assert [Q(w, weights[0]) for w in weights] == [Q(65, 64)**(i-row[0]) for i in row]
    assert lot.weights(np.array(row)+1357) == weights
    cuts = [sum(weights[:i])*lot.WORD//sum(weights) for i in range(1, 8)]
    words = np.array([word+offset for word in cuts for offset in (-1, 0, 1)], np.uint64)
    answers, more = lot.draw(weights, words, np.random.default_rng(2))
    for i, answer in enumerate(answers):
        prefix, den = int(words[i]), lot.WORD
        for pos, extra in more:
            if pos == i:
                prefix, den = prefix*lot.WORD+extra, den*lot.WORD
        assert Q(sum(weights[:answer]), sum(weights)) <= Q(prefix, den)
        assert Q(prefix+1, den) <= Q(sum(weights[:answer+1]), sum(weights))
    with pytest.raises(ValueError):
        lot.weights(row[:-1]+[832])


def test_bitwise_scalar_replay_and_loss_of_regained_lead():
    bits, extra = simulate.generate(128, 16, "synthetic-unit-test")
    assert not extra and np.array_equal(bits, simulate.generate(128, 16, "synthetic-unit-test")[0])
    first, passed = np.unpackbits(bits, axis=-1).astype(bool)
    gaps = np.cumsum(2*(first == passed).astype(int)-1, axis=0)
    report = simulate.measure(bits, walk.forecast((4, 8, 16)), walk.UNITS)
    for t in (4, 8, 16):
        row = report["cells"][str(t)]
        assert row["positive"]["count"] == (gaps[t-1] > 0).sum()
        assert row["other"]["count"] == (~first[:t]).sum()
        assert row["lost"]["count"] == ((gaps[1:t] == 0) & (gaps[:t-1] == 1)).any(0).sum()
