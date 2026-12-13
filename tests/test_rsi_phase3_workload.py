from fractions import Fraction as Q
from itertools import product
from math import prod

import numpy as np

from research.llm_rsi.phase3 import workload as w, workload_fixed as fixed
from research.llm_rsi.phase3 import workload_exact as exact, workload_roll as roll


def test_documents_and_sql():
    cards = w.bank(9009,48)
    panel = w.exercise(9010,cards,6,9,4,12)
    w.validate(cards,panel)
    for c in cards:
        assert all(c.counts[c.hit==i].sum()==v for i,v in enumerate(c.mass))
    for rule in ("random","degree","gain","pick","cover","commit"):
        state = fixed.play(panel,6,rule)
        prob,valid,certain = fixed.objective(panel,state)
        assert np.all((prob>=0)&(prob<=1)) and np.all(valid|~certain)
        assert np.all((state<=panel.hit)|(state==w.CAP))
    for r in range(4,9):
        for a in range(r+1):
            roll.sqlite_trial(9019,r,a)


def test_expected_gain():
    cards = w.bank(9009,18)
    panel = w.exercise(9021,cards,12,7,4,9)
    state = fixed.play(panel,4,"commit")
    gains = fixed.scores(panel,state,"gain")
    p,_,joint,_ = fixed.features(panel,state)
    for i in range(state.shape[1]):
        yes,no = state.copy(),state.copy()
        yes[:,i] = w.CAP
        no[:,i] = np.minimum(w.CAP,state[:,i]+1)
        a,b = [fixed.features(panel,s)[2].sum(1) for s in (yes,no)]
        assert np.allclose(gains[:,i],p[:,i]*a+(1-p[:,i])*b-joint.sum(1))


def tree(masses,jobs,b):
    # Explicit hidden assignments with a separate posterior after every outcome.
    worlds = {z:prod(c[i] for c,i in zip(masses,z))
              for z in product(*(range(len(c)) for c in masses))}

    def best(live,horizon):
        choice = [min(z[i] for z in live) for i in range(len(masses))]
        value = sum(w*sum(all(z[i]==choice[i] for i,x in enumerate(e) if x) for e in jobs)
                    for z,w in live.items())
        if horizon:
            for i,x in enumerate(choice):
                halves = [{z:w for z,w in live.items() if (z[i]==x)==a} for a in (True,False)]
                if all(halves):
                    value = max(value,sum(best(h,horizon-1) for h in halves))
        return value
    return Q(best(worlds,b),len(jobs)*sum(worlds.values()))


def test_integer_recurrence_and_tie_priority():
    m = [(6,3,2,2),(5,3,2),(1,)]
    e = [(1,0,0),(1,1,0),(0,1,1),(0,1,1)]
    for b in range(1,5):
        out = exact.solve(m,e,b)
        assert Q(out["values"][-1],out["denominator"])==tree(m,e,b)
        assert out["values"][b+1]==out["values"][-1]
    # Exact full-state backup matches the two-action count calculation.
    for d in range(1,5):
        jobs = [(1,)*d+(0,)*d]*5
        jobs += [tuple(int(i==d+j) for i in range(2*d)) for j in range(d)]*2
        out = exact.solve([(1,1)]*(2*d),jobs,d)
        for g,path in enumerate(roll.policy(d,5,[1]*(d-1))):
            assert Q(out["values"][2+g],out["denominator"])==roll.truth(d,5,path[d,d],1)[1]


def test_crossing_and_interventions():
    for weight in range(3,21):
        for widths in ([1]*6,[2,1,4],[3,5],[6]):
            d = weight-1
            paths = roll.policy(d,weight,widths)
            for g,path in enumerate(paths):
                bound = (weight-1).bit_length()-1+sum(widths[:g])
                for r in range(1,d+1):
                    assert path[r,r]==(r if r<=bound else 0)
                    if r>bound:
                        assert all(path[r,b]==0 for b in range(1,r+1))
    curve = roll.curve()
    for g,(old,new) in enumerate(zip(curve,curve[1:])):
        assert new["frontier"]==g+5
        assert all(Q(y)>Q(x) for x,y in zip(old["overall"],new["overall"]))
        # Substituting the old teacher into the backup at the changing rung.
        if g>0:
            r = g+5
            for h in range(g):
                teacher = roll.policy(r,17,[1]*h)[-1]
                val = [roll.gain(r,j+teacher[r-j,r-1],17) for j in (0,1)]
                assert val[1]<val[0]
    assert [v["frontier"] for v in roll.curve(high=16,lengths=(4,8))]==[4,8,16]


def test_long_retry_gain_and_stored_witness():
    import json
    from research.llm_rsi.phase3 import workload_witness as witness
    for h in range(4,10):
        weight = 2**h+1
        for d in range(h+1,weight):
            for a in (1,4,16):
                assert roll.truth(d,weight,d,a)[1]>roll.truth(d,weight,0,a)[1]
    data = json.loads((witness.HERE/"workload-witness.json").read_text())
    assert data["values"]==witness.check(data)
