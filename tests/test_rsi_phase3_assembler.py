import numpy as np
import pytest

from research.llm_rsi.phase3 import assembler as a, assembler_fit as f, assembler_reset as b
from research.llm_rsi.phase3 import rotation, twins as t, twins_learn as c


def menu():
    return a.offers([t.BASIC,rotation.MODEL,rotation.HOT,"D2E7F8A9","A9B1D2C8","H4G2E5A2"])


def test_full_reverse_gradient_and_offset_invariance():
    rng = np.random.default_rng(3)
    x,w = rng.standard_normal((2,5,t.K,t.M))
    edges = rotation.graph(rng,x).astype(float)
    theta = a.INIT+rng.standard_normal(a.INIT.shape)*.3
    u,g = a.utility(theta,menu(),x,edges,w)
    for i in np.ndindex(theta.shape):
        d = np.zeros_like(theta)
        d[i] = 1e-5
        v,z = [a.utility(p,menu(),x,edges,w,False) for p in (theta+d,theta-d)]
        assert (v-z)/2e-5==pytest.approx(g[i],abs=1e-7)
    assert a.utility(theta,menu()[::-1],x+3,edges,w,False)==pytest.approx(u)
    assert np.isclose(a.utility(theta,menu(),x.astype("f"),edges.astype("f"),
                                w.astype("f"),False),u,atol=1e-5)


def test_message_and_context():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((7,t.K,t.M)).astype("f")
    edges = rotation.graph(rng,x)
    for code in (t.BASIC,rotation.MODEL,rotation.HOT):
        y,_ = a.message(x,edges,np.array(t.parse(code),"f"))
        assert np.allclose(rotation.message(x,edges,code),y,atol=1e-5)
    with pytest.raises(ValueError):
        a.offers([t.BASIC])
    assert np.allclose(a.context(x,np.zeros_like(edges)),[1,-1.5])


def test_blind_excludes_world_truth_and_simulator_and_costs():
    z = f.school("blind")
    z.target=z.simulated=None
    for mode in ("split","peer"):
        data,count = f.teach(z,a.INIT,menu(),mode)
        assert len(count)==len(data)==2 and all(0<q[1]<=b.u.PRACTICE for q in count)
        for stream in data:
            assert len(stream)==t.WAVES
            assert all(x.shape==w.shape==(t.N,t.K,t.M) for x,_,w in stream)
    assert sum(b.caps("long"))*b.COUNT*b.u.STARTS==(
        len(b.u.WIDTHS)*b.u.CAP*b.COUNT*b.u.STARTS+2*f.STEPS*(f.WORLDS+f.VALID)*b.u.PRACTICE)
    assert sum(b.caps("direct"))*b.u.STARTS==len(b.u.WIDTHS)*b.u.CAP*b.u.STARTS+b.u.PRACTICE


def test_peer_residual_and_split():
    z,_ = t.exercise("agreement",t.law("agreement"),3)
    x = t.scoring(z.field,z.x)
    noise = np.random.default_rng(0).standard_normal(x.shape)
    v = c.predict(z.x,t.law("other"))
    p = f.guide(z,z.x,v)
    m,_,y = f.lesson(x,noise,p,z.edges)
    assert np.allclose(m,f.ALPHA*x+f.NOISE*noise)
    assert np.allclose((y*np.sqrt(1-p[0]**2)+p[0]*m),t.scoring(z.field,v))
    assert np.allclose(f.lesson(x,noise,None,z.edges)[2],f.NOISE*x-f.ALPHA*noise)


def test_assembly_recount_and_branch_crossover():
    from hashlib import sha256
    import json
    from research.llm_rsi.phase3 import assembly_cost
    book,seen = json.loads(f.OUT.read_bytes()),json.loads(b.OUT.read_bytes())
    assert seen["lock"]==sha256(f.OUT.read_bytes()).hexdigest()
    assert [n for n,d in book["sources"].items() if seen["sources"][n]!=d]==["network.py"]
    jobs,ids = b.registry(book)
    assert ids.items()<=seen["ids"].items() and len(jobs)==len(seen["work"])==79
    assert len(seen["metrics"])==81
    for row in seen["metrics"]:
        hit = np.array(row["valid"])
        assert hit.shape==(len(b.u.WIDTHS),b.COUNT) and (hit>=row["preferred"]).all()
        report = b.u.clinic.summarize(b.u.WIDTHS,hit)
        assert report["depth"]==row["depth"] and np.allclose(report["pooled"],row["pooled"])
    assert {m:b.screen(seen,m) for m in f.MODES}==seen["checks"]
    assert all(not v["passed"] for v in seen["checks"].values())
    assert seen["checks"]["peer"]["productive"]==[3,6]
    more = json.loads(assembly_cost.OUT.read_bytes())
    assert more["lock"]==sha256(b.OUT.read_bytes()).hexdigest()
    assert assembly_cost.match(seen,np.array(more["path"]))==more["first_match"]
    assert more["first_match"]["peer.6.self"]==[157,211,227]
