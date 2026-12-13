from itertools import combinations, product
import json
from math import exp

import numpy as np
import pytest

from research.llm_rsi.phase3 import reach, reach_trial as trial


def walk(edges,errors):
    active = [(0,0)]
    states = set(active)
    clean = {0}
    for u,z in active:
        for (a,b),x in zip(edges,errors,strict=True):
            if x<0 or u not in (a,b):
                continue
            nxt = a+b-u,z^x
            if nxt not in states:
                active.append(nxt)
                states.add(nxt)
    for _ in range(3):
        for (a,b),x in zip(edges,errors,strict=True):
            if x==0 and (a in clean or b in clean):
                clean.update((a,b))
    return len({v for v,w in states})-1,sum(w==0 for v,w in states)-1,len(clean)-1,(
        sum(u==0 for u,z in states).bit_length()-1)


def test_walk_space_exhaustive():
    edges = tuple(combinations(range(4),2))
    for errors in product(range(-1,4),repeat=6):
        assert reach.ceiling(edges,errors,3)==walk(edges,errors)


def test_loop_strictly_expands_simple_paths():
    edges = [(0,1),(0,2),(2,3),(0,3)]
    assert reach.ceiling(edges,[7,0,7,0],3)==(3,3,2,1)


def test_bet_and_packing():
    # Each bet has mean one on this endpoint distribution, including the mixture.
    outcomes = list(product((-6,6),repeat=6))
    assert sum(exp(reach.log_evidence(v)) for v in outcomes)==pytest.approx(64)
    values = np.random.default_rng(1).integers(16,size=(9,12),dtype=np.int16)
    values[0] = -1
    assert trial.bits(values)[0]==-1
    assert np.array_equal(trial.bits(values[1:]^values[1:][::-1]),
                          trial.bits(values[1:])^trial.bits(values[1:][::-1]))
    with pytest.raises(ValueError):
        trial.bits(np.array([[-1]+[0]*11]))


def test_search_prefix_and_control():
    s,r = np.linspace(.95,.35,8),np.linspace(.95,.1,8)
    result = trial.screen(0,4,s,r,{k:0. for k in trial.ARMS})
    for rows in result.values():
        assert rows.shape==(4,8)
        assert np.all(rows[:,4]<=rows[:,1])


def test_public_failed_forecast():
    data = json.loads((trial.HERE/"reach-8141.json").read_bytes())
    result = data["results"]
    diffs = [d[4]-i[1] for d,i in zip(result["degree"],result["index"],strict=True)]
    assert reach.log_evidence(diffs)==pytest.approx(data["log_e"])
    assert sum(diffs)==-532 and not data["passed"]
    assert sum(i[1]-i[2] for i in result["index"])==5
