"""The public intervention reuses terminal measurements only on identical procedure hashes."""
from fractions import Fraction
import json

import numpy as np

from research.llm_rsi.phase3 import market_swap as m
from research.llm_rsi.phase3.domain import HERE
from research.llm_rsi.phase3.pilot import digest, measure


def test_shapley_efficiency_and_dummy():
    a, b = {0:(0,), 2:(2,)}, {1:(1,), 2:(3,)}
    assert m.blend(a,b,0) == a and m.blend(a,b,7) == b
    assert m.blend(a,b,3) == {1:(1,), 2:(2,)}
    assert m.explain([0,0,0,1]*2) == {"additional":"1/2", "removed":"1/2", "changed":"0"}
    for n in range(8):
        v = np.arange(8)**n
        assert sum(map(Fraction, m.explain(v).values())) == v[-1]-v[0]


def test_public_market_record_and_swaps():
    r, h, a = [json.loads((HERE/f"market-{key}-7401.json").read_bytes()) for key in ("rules","hits","swap")]
    assert digest(r) == h["lock"] and digest(h) == a["original"]
    scores = h["scores"] | a["interventions"]
    for rec in scores.values():
        assert rec["count"] == sum(rec["hits"])
        assert rec["passes"] == measure(rec["hits"], m.mm.RUNGS)
    for name, g in a["groups"].items():
        mode, control = name.split("/")
        keys = g["ids"]
        assert keys[0] == h["series"][f"rebuild/{mode}/{control}"][-1]
        assert keys[-1] == h["series"][f"rebuild/{mode}/self"][-1]
        assert g["credit"] == m.explain([scores[k]["count"] for k in keys])
        for x,y in zip(keys[:4]+g["intersection"][:1], keys[4:]+g["intersection"][1:], strict=True):
            assert scores[x]["hits"] == scores[y]["hits"]
    assert a["constructed_count"] == scores[a["constructed"]]["count"] == 3516
