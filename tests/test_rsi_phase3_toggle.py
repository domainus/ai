from itertools import combinations,product

import numpy as np
import pytest

from research.llm_rsi.phase3 import carryword as h,rewrite as r,toggle


def exact(g,b,p,mask,words):
    def sizes(changes):
        bank=b+tuple(x for j,x in enumerate(p) if mask[j]^(j in changes))
        return np.array(list(map(len,r.reduce(g,bank,words)[0])))
    start=sizes([])
    other=~mask
    y=toggle.ballots(g,b,p,[mask,other,mask],words)
    assert np.array_equal(y,[start,sizes(range(len(mask))),start])
    e=toggle.measure(g,b,p,mask,words)
    assert e.work[6]==start.sum()
    assert e.work[1]<=len(words)*len(p)
    assert e.work[2]<=len(words)*len(p)*(len(p)-1)/2
    assert (np.diag(e.two)==0).all()
    assert (e.two.T==e.two).all()
    truth=e.joint()
    for i in range(len(p)):
        assert e.one[i]==truth[i,i]==(start-sizes([i])).sum()
    for i,j in combinations(range(len(p)),2):
        assert truth[i,j]==(start-sizes([i,j])).sum()


@pytest.mark.parametrize("g",["ab","ac","ad","abc"])
def test_joint_counterfactual_with_overlapping_patterns(g):
    rng=np.random.default_rng(16)
    bank=r.initial(g,5)
    p=tuple(sorted(bank,key=lambda t:len(t[0]))[:9])
    # A longer optional pattern with a switchable shorter suffix.
    p+=((bytes(4),b""),)
    b=tuple(x for x in bank if x not in p)
    words=list(map(bytes,rng.integers(4*len(g),size=(36,48),dtype="u1")))
    for j in range(4):
        exact(g,b,p,rng.random(len(p))<j/3,[*words,bytes(4),bytes(6),b""])


def test_signed_opening_and_all_adjacent_masks():
    for reward in (True,False):
        n,x,_=h.case(1,[1,0],reward=reward)
        b=r.initial("ab",n)
        p=h.TILES
        e=toggle.measure("ab",b,p,np.zeros(4,bool),[x])
        assert not e.one.any()
        assert e.opened[0,1]==0
        assert e.opened[1,0]==e.two[1,0]==(2 if reward else -2)
        for bits in product([0,1],repeat=4):
            exact("ab",b,p,np.array(bits,bool),[x])


def test_hidden_three_way_effect():
    n,x,_=h.case(1,[0,1,2])
    e=toggle.measure("ab",r.initial("ab",n),h.TILES,np.zeros(4,bool),[x])
    assert not e.joint().any()
    assert e.work[:3].tolist()==[1,1,1]
