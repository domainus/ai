from itertools import product

import numpy as np

from research.llm_rsi.phase3 import recoding as r, recoding_compiler as c
from research.llm_rsi.phase3 import recode_learn as l, recode_transfer as t


def test_compiler_order_and_semantics():
    names, tab, offsets = c.catalog()
    assert len(names) == 17416 and offsets[-1] == len(names)
    assert np.all(tab.sum(1)==0)
    assert len(set(map(bytes,np.packbits(tab>0,axis=1)))) == len(names)
    for i in range(0,len(names),117):
        word = names[i]
        for j,mask in enumerate(r.WORDS[::13]):
            a,b,c1,d,e = [1 if int(mask) & (1 << r.FLAGS.index(p)) else -1 for p in word[2:]]
            def g(op,x,y,z):
                if op=="S":
                    return y if x==1 else z
                if op=="M":
                    return 1 if x+y+z>0 else -1
                return (-1)**[x,y,z].count(-1)
            assert g(word[1],g(word[0],a,b,c1),d,e)==tab[i,j*13]
        np.testing.assert_array_equal(r.table(word),tab[i])
    rng = np.random.default_rng(1481)
    words = rng.integers(0,256,(len(c.FORMS),32))
    labels = rng.integers(-1,2,size=words.shape)
    labels[-1] *= 0
    a = c.choices(words,labels,[c.FORMS]*len(words))
    assert a == c.compile_all(words,labels)
    assert a[-1]=="XXABCDE"


def test_true_and_unrelated_fields():
    rng = np.random.default_rng(778)
    library = r.BASE+r.targets(771)
    peers = rng.integers(0,23,size=(4,3,6))
    audit, _ = r.sample(rng,library,23,peers)
    # Replace calibration responses by exact votes with known sign and index.
    op = np.arange(23)%8
    idx = np.arange(23)%r.FIELDS
    flip = np.where(op%3==0, -1, 1)
    programs = np.stack(list(map(r.table,library)))
    for i in range(23):
        audit.reports[i] = flip[i]*programs[op[i],audit.examples[i,:,idx[i]]]
    got = r.bind(audit,library)
    for point in np.ndindex(peers.shape):
        i = peers[point]
        assert got[point]==flip[i]*programs[op[i],audit.query[point][idx[i]]]
    # Swapping two fields in query traffic keeps all words, changes the correct output.
    base = np.zeros((1,r.CHECKS,r.FIELDS),dtype=np.uint8)
    base[0,:16,0]=1
    query = np.array([[1,0]+[0]*14,[0,1]+[0]*14],dtype=np.uint8)
    h = r.Audit(base,r.SIGN[0,base[:,:,0]],query,np.array([0,0]))
    h.reports[0,:3]*=-1
    np.testing.assert_array_equal(r.bind(h,("A",)),[1,-1])
    h.reports[0,3]*=-1
    np.testing.assert_array_equal(r.bind(h,("A",)),[0,0])


def test_blind_labels_and_fresh_code():
    key=887
    t0 = r.targets(key)
    fresh = r.targets(995,t0)
    for a,b in product(t0,fresh):
        assert abs((r.table(a)*r.table(b)).sum())!=256
    fit, jury, truth = l.exercise(key)
    a,b = l.evidence(l.EMPTY,fit,jury,None)
    alt, clean = l.evidence(l.EMPTY,fit,jury,truth)
    np.testing.assert_array_equal(a,alt)
    assert np.any(b!=clean) and np.any(b==0)
    task, stats = t.job(key,4,{"true":fresh,"copy":fresh})
    assert stats["true"] == stats["copy"]
    np.testing.assert_array_equal(task[2]["true"],task[2]["copy"])
    assert task[2]["true"].shape == (12,) and task[3]==t.RUNGS
