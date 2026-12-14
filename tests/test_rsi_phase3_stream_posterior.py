from itertools import product
from random import Random

import numpy as np
import pytest

from research.llm_rsi.phase3 import stream_peel as p
from research.llm_rsi.phase3 import stream_posterior as s
from research.llm_rsi.phase3 import stream_trigger as t


def visible(codes,tape):
    z=t.execute(codes,tape)
    return tuple(x for i,x in enumerate(tape) if z[x]>>i&1)


def test_packed_and_one_step_agree():
    rng=Random(30)
    for d in (1,2,4,8,12):
        for codes,g in s.panel(9264,d,24):
            tape=[rng.randrange(6) for _ in range(25)]
            ports=t.masks(codes)
            q=0
            hits=[]
            h=[]
            for x in tape:
                u,v,a,b=ports[x]
                wrong=a&~q|b&q
                h.append((wrong&-wrong).bit_length()-1 if wrong else d)
                q,live=t.advance(q,ports[x])
                if live:
                    hits.append(x)
            assert visible(codes,tape)==tuple(hits)
            assert t.first(codes,tape)==(hits[0] if hits else None)
            first,depth,mass=s.inspect(codes,tape)
            assert first==t.first(codes,tape) and h==depth.tolist()
            assert np.all((mass>=1)&(mass<=196830))
            best,_=t.shortest(codes,g)
            assert visible(codes,best)==(g,)
            if d<=4:
                word=tuple(t.compile_word(codes,tape))
                assert len(word)<=len(tape)<<d
                assert visible(codes,word)==tuple(tape)
    with pytest.raises(OverflowError):
        t.shortest(t.wheel(3,5),1,limit=1)


def test_posterior_mass_by_enumeration():
    # A and B are distinguished generators. Count repeated realizations too.
    code="SDHLAB"
    tape=[0,1,2,1,4,2,3,5,2,5,1,4]
    _,z,m=s.inspect([code],tape)
    lookup={c:[p.transition(c,q) for q in (0,1)] for c in p.ROLES}
    hits=0
    for a,b in product(range(6),repeat=2):
        if a==b:
            continue
        for rest in product(p.ROLES,repeat=4):
            f=iter(rest)
            cols=[lookup["A" if i==a else "B" if i==b else next(f)] for i in range(6)]
            q=0
            for x,y in zip(tape,z):
                q,yes=cols[x][q]
                if yes!=y:
                    break
            else:
                hits+=1
    assert 1<hits==m[0]<196830


def test_inverse_order_is_extremal():
    for r in range(1,5):
        all_=["D"*i+"A"+"D"*(r-1-i)+"B" for i in range(r)]
        for h in range(1,5):
            maximum=0
            for codes in product(all_,repeat=h):
                tape=tuple(t.compile_word(codes,[0]))
                best,_=t.shortest(codes,0)
                assert visible(codes,tape)==(0,) and len(tape)==len(best)
                maximum=max(maximum,len(best))
            assert maximum==t.length(r,h)
    for h in range(1,12):
        for r in (1,2,3,6,h):
            sol,_=t.shortest(t.wheel(r,h),0)
            assert len(sol)==t.length(r,h)
            assert r<h or len(sol)==1<<h


def test_controller_replay():
    room=s.panel(9265,7,16)
    for method in s.METHODS:
        k,w,words=s.run(room,9265,28,8,3,method)
        assert s.check(room,k,words)==np.where(k,k,8).sum()
        expected=k!=1 if method=="warm" else np.full_like(k,method=="posterior",bool)
        assert np.array_equal(w.reshape(k.shape)>0,expected)
    with pytest.raises(ValueError):
        s.inspect(room[0][0],[-1,1])
