from itertools import product

import numpy as np
import pytest

from research.llm_rsi.phase3 import stream_promote as pr
from research.llm_rsi.phase3 import stream_school as sc


def test_same_curriculum_and_answers_for_all_requests():
    room=sc.s.panel(100,6,9)
    table,_=pr.menus()
    book=[pr.program(m[1]) for m in table]
    x,a=sc.study(room,101,3,book,workers=1)
    y,b=sc.study([(c,(g+1)%6) for c,g in room],101,3,book,workers=4)
    assert np.array_equal(x,y) and np.array_equal(a,b)
    sc.check(room,x,a)
    assert (np.diff(x[:,:,1:18:3],axis=-1)>=0).all()
    assert (np.diff(x[:,:,2:18:3],axis=-1)>=0).all()
    assert ((x[:,:,:18:3]<=-1)&(x[:,:,:18:3]>=-12)).all()
    # Force exactly the six chosen menu entries and recover the full record.
    y,b=sc.study(room[:1],101,1,(-1-x[0,0,:18:3]).tolist())
    assert np.array_equal(x[0,0],y[0,0]) and np.array_equal(a[0,0],b[0,0])
    for (codes,_),probes,row in zip(room,a[:,0],x[:,0]):
        _,_,m=sc.s.inspect(codes,probes[0])
        assert round(1000*np.log2(196830./m).sum())==row[2]
    x[2,0,-1]^=1
    with pytest.raises(ArithmeticError):
        sc.check(room,x,a)


def test_truncated_answer_can_succeed_on_actual_device():
    room=sc.s.panel(9274,10,128)
    x,a=sc.study(room,9275,2,"FD"*6)
    sc.check(room,x,a)
    assert np.any(x[:,:,-6:]>x[:,:,-18:-12])


def test_pairs_cover_and_teacher_rejects_invalid_slates():
    room=sc.s.panel(1,9,1)
    _,t=sc.study(room,2,1,"RB"*6,limit=37)
    for a in t[0,0,:6]:
        assert set(zip(a,a[1:]))==set(product(range(6),repeat=2))
    with pytest.raises(ValueError):
        sc.compile_book([12]*6)
    with pytest.raises(ValueError):
        sc.compile_book([(10,np.ones(16),np.full(16,np.nan))]*6)
    with pytest.raises(ValueError):
        pr.program("9+1A+1A+1A+1A+1A+1A|")


def test_choice_and_feedback_paths():
    table,null=pr.menus()
    assert len(table)==len(null)==sc.ROUNDS
    for m in table+null:
        assert len(m)==21 and m[0]=="0"
        for i in range(1,21,2):
            n,a,b=pr.program(m[i])
            k,u,v=pr.program(m[i+1])
            assert k==n and np.array_equal(a,-u) and np.array_equal(b,-v)
    previous=("0","0","0","J","A","J")
    assert pr.trial("live",previous,2,"A")==("0","0","A","J","A","J")
    assert pr.trial("fixed",previous,2,"A")==("0","0","A","E","E","E")
    assert pr.trial("zero",previous,2,"A")==("0","0","A","0","0","0")
    assert pr.trial("flat",previous,2,"A")==("A",)*6
    ballot=[dict(strong=7,check=0),dict(strong=7,check=3)]
    assert pr.select(ballot,"live","strong",100)==0
    assert pr.select(ballot,"live","check",0)==1
    assert pr.select(ballot,"flat","check",3)==-1
