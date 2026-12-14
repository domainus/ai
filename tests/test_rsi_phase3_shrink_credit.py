from itertools import product

import numpy as np

from research.llm_rsi.phase3 import carryword as h,rewrite as r,rewrite_credit as c


def test_full_only_equals_two_directions():
    g="ab"
    for k in range(1,4):
        words=[b"",bytes([3])]
        for order in product(range(4),repeat=k):
            for gain in (True,False):
                n,x,_=h.case(1,order,reward=gain)
                words.append(x)
        bank=r.initial(g,n)
        full=c.measure(g,bank,words,h.TILES)
        for v,w in zip(c.backward(g,bank,words,h.TILES),
                       (full.gain[1],full.events[1],full.replay_steps[:,1]),strict=True):
            assert np.array_equal(v,w)


def test_positive_on_both_paths_can_hurt_in_isolation():
    batch=[h.case(1,[0,1])[1]]*3+[h.case(1,[1,0])[1]]*2
    batch.append(h.case(1,[0],reward=False)[1])
    starter=r.initial('ab',6)
    p=h.TILES[:2]
    credit=c.measure('ab',starter,batch,p)
    assert credit.gain[:,0].tolist()==[4,2]
    assert [sum(map(len,r.reduce('ab',bank,batch)[0]))
            for bank in (starter,starter+p[:1],starter+p)]==[76,78,68]
