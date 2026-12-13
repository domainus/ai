"""A combiner that reads its own updates. Public diagnostics only."""
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase3 import curator as c, curator_path as path, curator_reset as reset
from research.llm_rsi.phase3 import clinic


def test_same_combiner_and_self_pair():
    pair = c.Reports(np.array([[0,0,2,1]]), np.array([[0,1,0,1]]),
                      np.array([[[1.,2.], [3.,4.], [5.,6.], [7.,8.]]]))
    rule = np.array([1.,3.,-2.])
    assert np.allclose(pair.combine(rule), [[63.,74.]])
    read = pair.transpose(rule, np.array([[2.,-1.]]))
    assert np.allclose(read[:3], [-2,38,4])
    assert not read[3:].any()


def test_tape_derivative_even_with_repeated_tags():
    rng = np.random.default_rng(34)
    reports = c.stream("test", 11, 32, 8)
    reports.right[:,:4] = reports.left[:,:4]
    w = c.law(1)
    tape = c.Tape(reports, c.unit(rng.normal(size=(11,8))))
    def utility(rule):
        return (c.unit(reports.combine(rule))*tape.target).sum()
    step = rng.normal(size=w.shape)*1e-6
    delta = (utility(w+step)-utility(w-step))/2
    assert tape.gradient(w)@step == pytest.approx(delta, abs=1e-12)
    assert abs(tape.gradient(w)@w)<1e-11
    assert np.allclose(tape.gradient(w,c.START), 4*tape.gradient(2*w,c.START))
    assert not np.allclose(tape.gradient(w), tape.gradient(w,c.START))


def test_blind_has_no_planting_supervision():
    setup = c.exercises("test", c.law(3), 13, sites=6, width=6)
    lab, gold, goal = setup
    blind, record = path.collect(setup, c.START, "blind")
    other, _ = path.collect((lab, 5-gold, -goal), c.START, "blind")
    assert record["count"]>0
    assert np.array_equal(blind.target,other.target)
    assert np.array_equal(path.fit(blind, c.START), path.fit(other, c.START))
    with pytest.raises(ValueError):
        lab.lessons(np.full_like(gold,6))


def test_unbiased_client_counts():
    raw = np.array([[0,1,2,16],[1,7,15,15]])
    cell = clinic.summarize([12,20],raw)
    cell["valid"] = raw.tolist()
    counts = reset.numerators(cell)
    assert counts[0]==57 and counts[2]==7
    assert np.allclose(counts/[8*comb(16,k) for k in (1,4,16)],cell["pooled"])
