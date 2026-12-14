from itertools import combinations, permutations, product
from math import comb
from random import Random

import pytest

from research.llm_rsi.phase3 import stream_identify as si
from research.llm_rsi.phase3.stream_identify_check import Meter, census


def test_exact_small_cases():
    assert [census(k)["codes"] for k in (2,3,4)]==[2,48,770]
    with pytest.raises(ValueError):
        si.fixed(1)


def test_unconditional_writer_cannot_replace_an_anchor():
    # The classifier sees the same state change for S and A.
    for code in ("IASB","IRBA","LDACBB","BCDASHILR","RHBAI"):
        assert si.identify(len(code),Meter(code))==code


def test_tours_cover_all_ordered_triples_and_resets():
    for k in range(4,48):
        words=si.fixed(k)
        assert len(words)==len(set(w[0] for w in words))==k-1
        assert sum(map(len,words))==3*comb(k,2)+k-1
        for plan in (words,(si.master(k),)):
            pairs={(i,j) for w in plan for i,j,h in zip(w,w[1:],w[2:]) if i==h}
            assert set(permutations(range(k),2))<=pairs


def test_reset_and_command_obstructions():
    for u,v in permutations(range(5),2):
        code=list("SSSSS")
        code[u],code[v]="A","B"
        c="".join(code)
        flip=c.translate(si.FLIP)
        for i in set(range(5))-{u,v}:
            for tail in product(range(5),repeat=3):
                assert si.outcomes(c,(i,)+tail)==si.outcomes(flip,(i,)+tail)
    for j,b in permutations((1,2,3),2):
        code=list("ARRR")
        code[b]="B"
        old="".join(code)
        code[j]="I"
        for w in product(range(4),repeat=5):
            if si.outcomes(old,w)!=si.outcomes(code,w):
                assert any(w[t]==0 and w[s] in (0,b) and
                           w[t+1:s]==(j,)*(s-t-1) for t,s in combinations(range(5),2)
                           if s>t+1)


def test_arbitrary_width_and_rare_detections():
    rng=Random(8)
    for k in (9,32,63,120):
        code="IRSHLDCS"*int(k/8)+"B"+"I"*(k%8)+"A"
        n=len(code)
        for adaptive in (False,True):
            assert si.identify(n,Meter(code),adaptive=adaptive)==code
        meter=Meter(code)
        assert si.two_batches(n,meter)==code
        assert meter.commands==6*n-3 and meter.resets==2*n
        assert si.private(n,Meter(code),rng)==code
        for a in (code.index("A"),code.index("B")):
            assert si.finish(n,Meter(code),a)==code


def test_bounded_fallback_and_opposite_writer():
    class Fixed:
        def randrange(self,k):
            return 0
    for code in ("IBSA","ABIS","BRLA"):
        meter=Meter(code)
        assert si.private(4,meter,Fixed())==code
        assert meter.resets==3


def test_incomplete_and_cost():
    code="ABIR"
    words=[(i,j,i) for i,j in permutations(range(4),2) if (i,j)!=(1,3)]
    with pytest.raises(ValueError,match="coverage"):
        si.inspect(4,words,[si.outcomes(code,w) for w in words])
    for k in range(4,32):
        c=("ABBCA"*(k//5+1))[:k]
        ask=Meter(c)
        assert si.identify(k,ask,adaptive=True)==c
        assert (ask.resets,ask.commands)==(2,3*comb(k,2)+1+(1 if k%2 else k//2))
        ask=Meter(c)
        assert si.two_batches(k,ask)==c
        assert (ask.resets,ask.commands)==(2*k,6*k-3)
