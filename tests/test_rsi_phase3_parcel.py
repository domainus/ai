import numpy as np
import pytest

from research.llm_rsi.phase3 import order as o, pallet, parcel, parcel_fit


def alias():
    job = pallet.Plan(sum(1<<(i*8+j) for i in range(5) for j in range(5)),16,
                      ((26,25),(2,1),(9,17),(24,16),(34,35),(18,26)))
    return o.Problems(job.words()[None],np.array([0],np.uint64),1,0)


def test_timing_breaks_the_summary_tie():
    g = parcel.grow(alias())
    left,right = g.children(0)
    assert g.verify()==1
    assert (g.a[left],g.a[right])==(3,4)
    assert g.context[left]==g.context[right]==634
    assert g.features[[left,right],0].tolist()==[-3,1]
    assert g.remaining[[0,left,right]].tolist()==[2,4,1]
    prob = parcel_fit.continuation(g,np.zeros(len(g.rows)))
    np.testing.assert_allclose(prob[[0,left,right]],[1/6,0,1/3])
    trace = g.search(0,100*g.features[:,0]+100000*g.depth)
    assert g.result(trace).all() and np.all(trace[:,:,2]==-1)


def test_bounded_search_can_only_open_visible_children_once():
    for strong in (False,True):
        g = parcel.grow(o.mistakes(19355,24,14,35),strong)
        assert g.verify()>0
        for sign in (-1,1):
            traces = g.search(13,1000*sign*g.depth,4)
            for j,paths in enumerate(traces):
                for path in paths:
                    queue = set(g.children(j))
                    for node in path:
                        if node<0:
                            assert not queue
                            continue
                        assert node in queue
                        assert sign*g.depth[node]==max(sign*g.depth[v] for v in queue)
                        queue.remove(node)
                        if g.hit[node]:
                            queue.clear()
                        else:
                            queue.update(g.children(node))


def test_all_menus_counted_at_branching():
    g = parcel.grow(o.mistakes(19356,32,16,41))
    z = np.random.default_rng(15).standard_normal(len(g.hit))
    def reference(j):
        c = g.children(j)
        if not len(c):
            return float(g.hit[j])
        w = np.exp(z[c])
        return w@[reference(k) for k in c]/w.sum()
    v = parcel_fit.continuation(g,z)
    np.testing.assert_allclose(v,[reference(i) for i in range(len(v))])
    assert np.array_equal(v>0,g.remaining<4)
    with pytest.raises(ValueError):
        g.search(101,z[:-1])
    panel = alias()
    panel.tapes = panel.tapes.astype(np.float32)
    with pytest.raises(ValueError):
        parcel.grow(panel)
