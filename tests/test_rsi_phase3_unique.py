import numpy as np
import pytest

from research.llm_rsi.phase3 import unique as u


def test_schema_matches_sqlite_for_all_four_column_schemas():
    for edges in range(1<<6):
        expected=(u.masks(4)&edges)!=0
        assert np.array_equal(u.sqlite_test(4,edges,range(16)),expected)
    for edges in u.tasks(901,11,6,3):
        probes=np.arange(2048)
        assert np.array_equal(u.sqlite_test(11,edges,probes),(u.masks(11)&edges)!=0)


def test_extracts_exact_keys_after_all_information():
    truth=np.arange(1<<10,dtype=np.uint64)
    for weights in (u.rule(),u.rule(B=1),u.rule(D=1,V=-2)):
        tr=u.run(5,truth,u.tape(5,len(truth)),32,weights)
        assert tr.audit(5,truth).all()
        assert not tr.open.any()
        assert np.array_equal(tr.known,truth)


def test_substitution_only_changes_suffix_and_preserves_earlier_labels():
    truth=u.tasks(804,11,5,128)
    noise=u.tape(805,len(truth))
    edits=np.tile([6,2],(len(truth),1))
    a,b=u.rule(2,B=1),u.rule(2,L=1)
    b[-2:]=[2,-3]
    terms=["BR","CU"]
    t=u.run(11,truth,noise,22,a,b,terms,edits)
    s=u.run(11,truth,noise,22,a,a,terms,edits)
    assert (t.chosen==2).all() and np.array_equal(s.probes[:,:7],t.probes[:,:7])
    assert np.array_equal(t.offers[:,2],t.probes[:,6]&2047)
    assert (t.features==s.features).all() and (t.probes[:,7:]!=s.probes[:,7:]).any()
    assert np.isfinite(t.features).all()
    t.audit(11,truth)
    s.audit(11,truth)
    edits[:,1]=-1
    t=u.run(11,truth,noise,22,b,b,terms,edits)
    f=t.features
    y=f@b[:u.D]
    for j,(first,second) in enumerate(u.terms(terms)):
        y+=b[u.D+j]*f[:,:,first]*f[:,:,second]
    assert np.allclose(y.max(1),y[np.arange(len(truth)),t.chosen])
    assert np.array_equal(t.probes,u.run(11,truth,noise,22,b,products=terms).probes)


def test_one_fixed_offer_history_partitions_schemas():
    truth=np.arange(1<<10,dtype=np.uint64)
    noise=np.zeros(len(truth),np.uint64)
    for cost in range(1,7):
        t=u.run(5,truth,noise,cost,u.rule(B=1))
        hit=t.audit(5,truth)
        cells=np.unique(t.probes,axis=0,return_inverse=True)[1].reshape(-1)
        counts=np.bincount(cells)
        assert hit.sum()==len(counts)<=2**cost
        for c in range(len(counts)):
            patterns=truth[cells==c]
            assert np.unique(t.answer[cells==c]).size==1
            assert np.unique(t.known[cells==c]).size==1
            assert np.bitwise_and.reduce(patterns)==t.known[cells==c][0]
            assert np.bitwise_or.reduce(patterns)==(t.known|t.open)[cells==c][0]


def test_kernel_rejects_invalid_inputs():
    truth=u.tasks(805,11,5,5)
    noise=u.tape("a",5)
    for n,t,h in [(10,np.full_like(truth,1<<46),16),(12,truth,20),(11,truth,33),
                  (11,truth.astype(float),19),(11,truth[1:],19)]:
        with pytest.raises(ValueError):
            u.run(n,t,noise,h,u.rule(B=1))
    with pytest.raises(ValueError):
        u.run(11,truth,noise,10,u.rule(B=1),edits=np.tile([2,16],(5,1)))
    with pytest.raises(ValueError):
        u.run(11,truth,noise,10,u.rule(B=float("nan")))
