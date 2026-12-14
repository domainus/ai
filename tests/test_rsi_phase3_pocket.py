"""Independent small-board ground truth for the public proof compiler."""

from functools import cache
from itertools import combinations

import numpy as np
import pytest

from research.llm_rsi.phase3 import pocket as p, pocket_engine as s


def test_unmarked_space_and_shared_tiles():
    assert len(p.FORMS)==32
    t=p.tile(0,0,0)
    labels=tuple((*v,p.placements(t,*v)) for v in sorted(t))
    assert not p.check(labels)
    # Every mark admits the same, jointly allowed, single placement.
    assert all(m.bit_count()==1 for x,y,m in labels)
    assert p.check((labels[0],(0,0,0)) if labels[0][:2]!=(0,0) else ((0,0,0),))
    assert not p.check(((0,0,1<<32),))
    assert not p.check(((0,0,0),(0,0,0)))
    assert not p.check(((0,0,1.0),))
    with pytest.raises(ValueError):
        s.encode((labels,))


def test_every_four_by_four_board():
    # Ground truth by packing subsets of the 48 distinct placements.
    sites=p.cells(4,4)
    full=set(sites)
    legal={p.tile(i,j,r) for i,j in sites for r in range(32) if p.tile(i,j,r)<=full}
    assert len(legal)==48
    @cache
    def pack(b):
        return not b or any(pack(b-t) for t in legal if min(b) in t and t<=b)
    boards=[frozenset(q) for n in (4,8,12,16) for q in combinations(sites,n)]
    keys=np.arange(len(boards))
    exact=np.array([pack(b) for b in boards])
    rough=s.run(boards,keys,1000,log=4,policy=6)
    assert np.array_equal(rough["counts"][:,0],exact)
    bank=tuple(dict.fromkeys(c for c,_ in rough["proofs"]
                            if all(m.bit_count()<=4 for x,y,m in c if not x and not y)))[:60]
    assert bank and all(p.check(q) for rule in bank for q in p.variants(rule))
    for policy in (0,2):
        result=s.run(boards,keys,1000,bank,log=4,policy=policy)
        assert np.array_equal(result["counts"][:,0],exact)
        assert result["stats"]["hit"]==exact.sum()
        assert result["stats"]["matched"]>0
        assert all(bits>>len(bank)==0 for c,bits in result["proofs"])


def test_chain_and_limits():
    boards=[p.board(("test",j),9,10,20) for j in range(24)]
    keys=np.arange(24)
    q=s.run(boards,keys,64,policy=6,log=64)
    bank=tuple(dict.fromkeys(c for c,_ in q["proofs"]
                             if all(m.bit_count()<=4 for x,y,m in c if not x and not y)))[:24]
    a=s.run(boards,keys,64,bank,64,6)
    b=s.run(boards,keys,64,bank,64,6)
    assert a["stats"]["linked"]>0
    assert a["stats"]["linked"]==sum(bool(bits) for c,bits in a["proofs"])
    for k in ("uses","counts","solutions"):
        assert np.array_equal(a[k],b[k])
    assert a["proofs"]==b["proofs"]
    capped=s.run(boards,keys,1)
    assert capped["stats"]["timeout"]>0 and capped["stats"]["nodes"]==24
    for bad in (lambda:s.run(boards,keys,0),lambda:s.run([[(0,0)]*4],[0],16),
                lambda:s.run(boards,keys,64,bank*4,4)):
        with pytest.raises(ValueError):
            bad()
