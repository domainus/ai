import numpy as np
import pytest

from research.llm_rsi.phase3 import gap, order as o, order_model as om, warehouse
from research.llm_rsi.phase3.domain import seed


def test_one_step_replays_the_named_literal():
    key = 414
    raw, _, _ = warehouse.generate(key, 96, 18, 52, 4)
    keys = np.random.default_rng(seed("course",key)).bit_generator.random_raw(len(raw))
    for strong in (True, False):
        all_edits = gap.diagnose(raw,key,strong=strong)
        pick = np.where(all_edits.failed)[0]
        p = o.Problems(raw[pick], keys[pick],len(raw),0)
        a = o.run(p,key,teach=True,depth=1,strong=strong)
        b = o.run(p,key,np.arange(o.WIDTH),teach=True,depth=3,strong=strong)
        np.testing.assert_array_equal(a.log[:,:,0],b.log[:,:,0])
        assert (a.stats[...,0] == -1).any()
        assert b.verify(warehouse.unpack(p.raw)) > 0
        for i, orig in enumerate(pick):
            menu = gap.clauses(all_edits.info[orig])
            assert (a.roots[i]>=0).sum() == len(menu)
            for j in range(min(2,len(menu))):
                u, v, ctx = a.log[i,j,0]
                slot = menu.index((u,v))
                assert ctx == a.roots[i,slot]
                assert om.CONTEXT[ctx][0] == (v==all_edits.info[orig,4])
                assert a.hits[i,j] == all_edits.wins[orig,slot]
                np.testing.assert_array_equal(a.words[i,j],all_edits.edits[orig,slot])
            if len(menu)>1:
                assert tuple(a.log[i,0,0,:2]) != tuple(a.log[i,1,0,:2])


def test_invalid_input_and_replay():
    p = o.mistakes(902,32,16,42)
    with pytest.raises(ValueError):
        o.run(p,902,rule=np.zeros(o.WIDTH+1))
    run = o.run(p,902,tries=3)
    jobs = warehouse.unpack(p.raw)
    assert run.verify(jobs) > 0
    i, j = np.argwhere(run.hits)[0]
    run.log[i,j,0,0] = run.log[i,j,0,1]
    with pytest.raises(ArithmeticError):
        run.verify(jobs)


def test_comparisons_discard_ties_and_singletons():
    from research.llm_rsi.phase3 import order_teach as t
    step = [(2,1),(1,0),(0,0),(3,3),(2,-1),(0,3)]
    stats = np.zeros((6,2,6),int)
    stats[...,0] = step
    log = np.zeros((6,2,1,3),int)
    log[:,:,0,2] = np.arange(12).reshape(6,2)
    labels = t.lessons(o.Proofs(None,stats,None,log))
    np.testing.assert_array_equal(labels, [[1,0], [2,3], [11,10]])
