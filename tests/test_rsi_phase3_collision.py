from collections import Counter
import json
from fractions import Fraction as Q
from itertools import permutations

from research.llm_rsi.phase3 import collision as c, foundry as f, motif as m, preplan as p
from research.llm_rsi.phase3.domain import HERE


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


def test_cross_wave_five_offers_and_remaining_errors():
    study = json.loads((HERE/"matcher-6402.json").read_bytes())["record"]["teachers"]
    scores = json.loads((HERE/"ties-6402.json").read_bytes())["probability"]
    prefix = m.Sketch(tuple(study["one.live"][3]["words"]))
    for observed, actual in (("static", ["DHP", "DHP"]), ("live", ["CHN", "DHS"])):
        errors = [v for a in study["one."+observed][:5] for v in a["added"] if not prefix.separated(v)]
        assert errors == ([8, 1882] if observed == "static" else [8, 1882, 428])
        for source, expected in zip(("static", "live"), actual):
            proposals = [w[:-1] for w in study["one."+source][4]["llm"]["raw"]]
            sketch, _ = m.choose(prefix, errors, proposals)
            word = sketch.words[-1]
            assert word == expected
            assert scores["".join(sorted(word, key=m.ALPHABET.index))] == ("1" if expected == "DHS" else "1/6")
    pairs = [(k, sum(m.bit(v, k) for v in errors)) for k in scores if len(k) == 3]
    assert len(pairs) == 220 and sum(s == 3 for k, s in pairs) == 14
    assert [k for k, s in pairs if s == 3 and scores[k] == "1"] == ["VTS"]
    assert sum(s == 0 and scores[k] == "1" for k, s in pairs) == 8
