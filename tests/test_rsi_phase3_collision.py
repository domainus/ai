from collections import Counter
from fractions import Fraction as Q
from itertools import permutations

from research.llm_rsi.phase3 import collision as c, foundry as f, motif as m, preplan as p


def test_equal_maximum_multiplicity_and_fallback():
    options = [(3, (Q(0),)), (4, (Q(1, 4),)), (4, None), (4, None), (4, (Q(1),))]
    for val in (Q(0), Q(1)):
        trial = []
        for choice in permutations(options):
            _, target = max(choice, key=lambda x: x[0])
            trial.append(val if target is None else target[0])
        assert sum(trial)/len(trial) == c.alternatives(options, 0, val)
        assert c.alternatives([], 0, val) == val


def test_full_chain_when_only_true_matches():
    root, tip = (g.g for g in f.chain(522, 0)[:2])
    lib = p.Plan()
    lib.assume(root)
    cases = c.probabilities(tip, lib, f.HAND, 12, (m.Sketch(()), m.Sketch(("DHS",))), Counter())
    assert cases == (Q(1), Q(1))
