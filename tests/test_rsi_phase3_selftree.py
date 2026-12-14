from functools import cache
from itertools import product

import numpy as np
import pytest

from research.llm_rsi.phase3 import selftree as t,selftree_data as d,selftree_qwen as q
from research.llm_rsi.phase3.selftree_trial import predict,rates


def exact(x,y,depth):
    @cache
    def need(rows):
        if len({int(y[i]) for i in rows})<2:
            return 0
        best=100
        for f in x.T:
            a=tuple(i for i in rows if f[i])
            b=tuple(i for i in rows if not f[i])
            if a and b:
                best=min(best,1+max(need(a),need(b)))
        return best
    return need(tuple(range(len(y))))<=depth


def test_truth_tables_against_minimal_depth():
    x=np.array(list(product(range(2),repeat=3)),np.uint8)
    for label in product(range(2),repeat=8):
        y=np.array(label,np.uint8)
        for depth in range(4):
            job=t.Task(x,y,depth)
            trees,cost=job.run([3],"hard_gini2",100)
            assert cost[0,0]==int(exact(x,y,depth))
            if cost[0,0]:
                np.testing.assert_array_equal(predict(trees[0],x),y)


def test_infeasible_partial_spec_timeout_and_width_64():
    x=np.array([[1],[1]])
    bad=t.Task(x,np.array([0,1]),3)
    assert bad.run([1],"random",50)[1][0,0]==0
    assert bad.run([1],"random",0)[1][0,0]==-1
    job=t.example(84,64,10,4)
    assert job.rows==2**64-1
    for policy in ("random","entropy","square","hard_gini2"):
        code,c=job.run([1],policy,5000)
        assert c[0,0]==1 and job.check(code[0])
        code[0,0]=-1
        assert not job.check(code[0])


def test_ranked_predicates_drive_native_splits():
    # A complete parity table needs all three variables, so no shortcut fires.
    x=np.array(list(product(range(2),repeat=3)),np.uint8)
    y=x.sum(1)%2
    job=t.Task(x,y,3)
    code=np.array([[0,-1,-2]])
    bank=np.array([[0,0,0,0,50]])
    rule=t.Forest(bank,code)
    for root in range(3):
        tree,status=job.run([4],rule,3,root=root)
        assert status[0,0]==1 and tree[0,0]==root
    # With more inputs, every success using exactly three mixed nodes
    # and no shortcut has to start at the highest-ranked candidate.
    rng=np.random.default_rng(202)
    visits=0
    for i in range(64):
        job=t.example(i,34,12,3)
        bank=np.column_stack([np.arange(9),rng.integers(32,size=(9,3)),rng.integers(80,size=9)])
        program=t.Forest(bank,[[k,-1,-2] for k in range(9)],gain=4.5)
        ranks=d.percentiles(job.cues())
        scores=d.evaluate(bank,ranks).sum(1)*.5+ranks[:,12]
        tree,status=job.run([10],program,3)
        if status[0,0]==1 and status[0,3]==1 and status[0,1]==3:
            visits+=1
            assert scores[tree[0,0]]>=scores.max()-1e-7
    assert visits>2


def test_live_vocabulary_and_malformed_programs():
    bank=q.bank()
    assert bank.shape==(160,5)
    with pytest.raises(ValueError):
        list(q.parse("0"*21))
    for codes in ([[160,-2,-1]],[[0,1,2]],[[-3]],[[-1,-2]]):
        with pytest.raises(ValueError):
            t.Forest(bank,codes)
    with pytest.raises(ValueError):
        t.Forest(np.array([[9,0,0,0,0]]),[[0,-1,-2]])
    with pytest.raises(ValueError):
        t.Task(np.array([[2]]),np.array([0]),1)
    np.testing.assert_allclose(rates([1,1]+[0]*14+[1]),[17/48,5/12,2/3])
