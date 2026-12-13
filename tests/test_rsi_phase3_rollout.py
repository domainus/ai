"""Exercises outside the public monitor. Policies cannot see a generator label."""
import numpy as np
import pytest

from research.llm_rsi.phase3 import clinic, clinic_step as old
from research.llm_rsi.phase3 import rollout_learn as learn, rollout_rule as r
from research.llm_rsi.phase3.rollout_transfer import screen

DRAFT = ("L34223","L56795","M43211","S87195","R16733","L58376")


def test_single_update_and_masked_site_axes():
    u = clinic.labs("w",8,7)
    x = clinic.generate("fields",u,2,6,7)
    s, b = r.School(x), old.Calibration(x)
    for word,rule in [(r.START,old.SOFT),(r.RESIDUAL,old.CORRECT)]:
        ref = b.step(u,rule)
        assert np.allclose(s.step(u,(word,word)),ref,atol=2e-6)
    q = old.soft(s.data.score(u))
    a = x.links.reshape(8,2,6,7,6,7)
    masses = np.einsum("nlisjt,nljt->nlisj",a,q)
    for site in range(6):
        masses[:,:,site,:,site] = 1
    aggregates = (masses.sum(-1), np.log(masses.clip(min=1e-5)).sum(-1),
                  masses.min(-1), np.sqrt(masses).sum(-1))
    choice = np.arange(8)%4
    z = np.array([aggregates[j][i] for i,j in enumerate(choice)])
    z -= z.mean(-1,keepdims=True)
    assert np.allclose(s.evidence(q,choice),z/z.std((-2,-1),keepdims=True),atol=1e-5)
    for bad in ("L1234","M01234","F34561","L11112!"):
        with pytest.raises(ValueError):
            r.values(bad)


def test_teacher_only_enters_after_the_changed_step():
    s,_,_ = learn.panels(20,"mock",6)
    current = learn.constant("L77785")
    before = learn.prefixes(s,current)
    warm = learn.alternatives(DRAFT,s,current,current,before)
    cold = learn.alternatives(DRAFT,s,current,r.INITIAL,before)
    assert np.array_equal(warm[1][-1],cold[1][-1])
    assert not np.array_equal(warm[1][:-1],cold[1][:-1])
    for i,rows in enumerate(cold[1]):
        for j,w in enumerate(rows):
            plan = current[:i]+(cold[0][i][j],)+r.INITIAL[i+1:]
            assert np.array_equal(w,s.apply(plan))


def test_first_step_identical_and_no_label_used_in_blind():
    fit = learn.panels(121,"mock",4)
    jury = learn.panels(121,"check",4)
    a = learn.one("blind","self",r.INITIAL,r.INITIAL,fit,jury,DRAFT,33)
    assert all(z["program"]==a["program"] for z in a["forks"].values())
    bad_fit = (*fit[:2],np.full_like(fit[2],np.nan))
    bad_jury = (*jury[:2],np.full_like(jury[2],np.nan))
    b = learn.one("blind","static",r.INITIAL,r.INITIAL,bad_fit,bad_jury,DRAFT,33)
    for k in ("before","after","accepted","stats","program","proposal"):
        assert a[k]==b[k]
    assert len(learn.repeat(DRAFT,4))*6==sum(range(1,7))*8


def test_screen_requires_substitution_effect_and_margin():
    output = {"pooled":[.2,.35,.65],"depth":[6,6,9],"counts":[[1,2,3]]}
    stats = dict.fromkeys(("static","flat","first","residual"),output)
    plans, values = {},{}
    for g in range(7):
        name = f"G{g}"
        plans[name] = learn.constant(DRAFT[0])
        stats[name] = dict(output,pooled=[.2+g*.01,.35+g*.01,.65],depth=[6+g]*3)
        values[name] = .4+g*.03
        for k in ("tail","ref","both"):
            values[f"{k}{g}"] = .4
    tape = [{"raw":[DRAFT[0]+"|"]}]
    assert screen(plans,stats,values,tape)["pass_screen"]
    values.update({f"both{g}":values[f"G{g}"] for g in (2,3,4,5)})
    assert not screen(plans,stats,values,tape)["pass_screen"]
    stats["flat"] = stats["G6"]
    assert not screen(plans,stats,values,tape)["gates"]["margins"]


def test_spent_key_recount_and_rejected_counterexample():
    from hashlib import sha256
    import json
    from research.llm_rsi.phase3.rollout_split import difference, HERE

    lock = HERE/"rollout-programs-8002.json"
    history = json.loads(lock.read_bytes())["history"]
    reset = json.loads((HERE/"rollout-reset-8002.json").read_bytes())
    split = json.loads((HERE/"rollout-split-8002.json").read_bytes())
    assert reset["programs"]==split["programs"]==sha256(lock.read_bytes()).hexdigest()
    for result in reset["results"].values():
        recounted = clinic.summarize(reset["rungs"],result["counts"])
        assert recounted == {k:result[k] for k in recounted}
    blind = history["blind"]["self"]
    old = learn.programs(blind)[2]
    jury = learn.panels(8002,("jury",3))
    prop = tuple(map(tuple,blind[2]["proposal"]))
    diff = difference(jury[0],old,prop,learn.reference(jury,old,"blind"),jury[2])
    assert not blind[2]["accepted"]
    assert np.allclose(diff["joint"],split["measured"]["blind"][2]["joint"],atol=1e-5)
    assert len(diff["each"])==6 and min(x[1] for x in diff["each"].values())>0
    assert diff["joint"][1]<-.11


def test_backtrack_without_labels_and_round_three_subsets():
    from itertools import product
    from research.llm_rsi.phase3 import rollout_bypass as check
    import json

    for seed in range(20):
        a = np.random.default_rng(seed).random((9,9)) < .3
        a = a & a.T
        candidates = [ids for ids in product(range(3),repeat=3)
                      if all(a[3*i+ids[i],3*j+ids[j]] for i in range(3) for j in range(i))]
        masks = (a.reshape(9,3,3) @ (1 << np.arange(3)))
        path,steps = check.search(masks,39)
        assert (path is None)==(not candidates)
        assert path is None or tuple(path) in candidates
        assert steps<=39 and check.search(masks,1)==(None,1)
    data = json.loads((check.HERE/"rollout-bypass-8002.json").read_bytes())
    assert len(data["visits"])==192 and max(data["visits"])==398
    r = data["reset"]
    assert clinic.summarize((6,9,14,22,32,48),r["counts"])["hits"]==7311
    v = data["subsets"]
    diffs = {k:np.subtract(z,v["000000"]) for k,z in v.items()}
    assert [sum(z[1]>0 for k,z in diffs.items() if k.count("1")==i)
            for i in range(7)]==[0,6,15,17,7,0,0]
    assert (diffs["110111"]<0).all()
