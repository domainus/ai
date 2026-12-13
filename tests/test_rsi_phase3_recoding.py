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


def test_grade_from_saved_children(tmp_path, monkeypatch):
    from hashlib import sha256
    import json
    from research.llm_rsi.phase3 import catalogue

    # Prefixes before raising the cap. Original matrix and planted row numbers.
    hashes = ("ec2a8a1c94ec6cd6 525be31e18940eb8 402c2477f75cf98f "
              "2b6ef1a5a5cfce76 f54c9465feec1c86").split()
    for k,expected in zip(t.RUNGS[:-1],hashes,strict=True):
        x,p = catalogue.supply(375,28,5,k,0.)
        assert sha256(x.tobytes()+p.astype("<i8").tobytes()).hexdigest().startswith(expected)
    x,p = catalogue.supply(375,28,5,t.RUNGS[-1],0.)
    assert x.shape==(1008,140) and (x[p].sum(0)==1).all()

    # Independent of any scores in the saved experiment.
    key = 556
    monkeypatch.setattr(t,"SCHOOLS",1)
    arms = {f"{m}/G{i}" for m in l.MODES for i in range(1,7)}
    arms.update(t.CONTROLS)
    arms.add("true")
    programs = {name:[r.targets(key)] for name in arms}
    fake = {"live":{"fidelity":.5},"start":{"fidelity":.5}}
    info = dict(programs=programs, forks={m:[fake]*5 for m in l.MODES})
    path, dest = tmp_path/"freeze.json",tmp_path/"grade.json"
    path.write_text(json.dumps(info))
    def mock_solve(pool,fields,rungs):
        assert len(fields)==1 and rungs==t.RUNGS
        return {a:dict(work=[0],passes=t.gt.measure([[0]*6],rungs)) for a in arms}
    monkeypatch.setattr(t.gt,"solve",mock_solve)
    monkeypatch.setattr(t.crew,"kernel",lambda:None)
    t.score_file(key,path,dest)
    result = json.loads(dest.read_text())
    assert all(not x["passed"] for x in result["gates"].values())


def test_public_jury_alone_fits_every_original_rule_without_feedback():
    """Post hoc counterexample. Use only G0, then compare programs to the record."""
    from hashlib import sha256
    import json
    from research.llm_rsi.phase3.domain import HERE
    from research.llm_rsi.phase3.pilot import digest

    fit,jury,_ = l.exercise(l.KEY)
    y,v = l.evidence(l.EMPTY,fit,jury,None)
    one = c.compile_all(jury.word,v)
    assert abs(v).sum(1).tolist() == [37,37,27,40,27,26]
    assert one == c.compile_all(np.hstack([fit.word,jury.word]),np.hstack([y,v]))
    assert (c.fidelity(r.targets(l.KEY),one)==1).all()
    def read(stage):
        return json.loads((HERE/f"recode-{stage}-{l.KEY}.json").read_text())
    lib,children,hits,fix = map(read,("library","children","hits","repair"))
    assert list(one)==lib["joint"][-1]
    assert digest(lib)==children["parent"] and digest(children)==hits["lock"]
    assert digest(hits)==fix["parent"]
    assert sha256((HERE/"recode_repair.py").read_bytes()).hexdigest()==fix["code"]
    from research.llm_rsi.phase3 import recode_bypass as b
    cut = read("bypass")
    assert digest(children)==cut["parent"]
    for i in (0,9):
        truth = tuple(children["programs"]["true"][i])
        _, audit, _, _ = t.lesson(t.seed(l.KEY,"challenge",i),t.cv.DEPTHS[i%3],truth)
        book,votes = b.bypass(audit)
        case = cut["cases"][i]
        assert list(book)==case["book"] and votes==case["votes"]
        assert b.found(truth,book)==case["found"]
    for mode in l.MODES:
        assert not hits["gates"][mode]["passed"]
        assert fix["reuse"][mode+"/live/patch"]=="joint"
        assert fix["children"][mode+"/live/patch"]==digest(children["programs"]["joint"])
        for g in range(1,7):
            row = hits["summary"][f"{mode}/G{g}"]
            assert row["passes"]==t.gt.measure(row["counts"],t.RUNGS)
            assert row["work"][0]==np.sum(row["counts"])
