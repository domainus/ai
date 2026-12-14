"""Post hoc 41B. Greedy expected squared error with the teacher's variance estimate."""

import json

import numpy as np
from scipy.special import expit

from . import steer_trial as tr

s, a, st, q = tr.s, tr.a, tr.st, tr.q
OUT = q.HERE/f"steer-variance-{tr.SOURCE}.json"


def audit(mode, inputs, rooms, cases, cal):
    d = json.loads(tr.path(mode).read_bytes())
    eps = s.EPS[mode]
    v = .30*np.array(d["prior"])
    w = np.array(d["tied"])
    pred = [expit(tr.c.propose(m,[w]*st.f.STEPS)) for m,_ in rooms]
    rows, books, records = {}, {}, []
    for row in d["records"]:
        j, g = row["orientation"], row["rep"]
        m, y = rooms[j]
        rng = np.random.default_rng(s.task.seed("steer",tr.RESET,j,g))
        ids = rng.choice(len(m.left),st.POOL,replace=False)
        coins = rng.random(st.POOL)
        assert s.checksum(ids)==row["pool"]
        x, p = st.basis(m)[ids], pred[j][ids]
        def reply(i):
            return s.collide(y,m.left[ids[i]],m.right[ids[i]]) ^ (coins[i]<eps)
        arms = {}
        for name in ("batch","six"):
            for var in (False,True):
                i, bits = st.design(x,p,v,st.PLANS[name],reply,variance=var)
                if not var:
                    assert row["arms"][name]["picks"]==i.tolist()
                    continue
                assert len(set(i))==len(i)==st.QUOTA
                s.sql_check(y,m.left[ids[i]],m.right[ids[i]])
                new = st.replace(x,i,bits)
                err = st.residual(x[i],bits,v)
                assert np.linalg.norm(st.residual(x[i],bits,new))<1.e-6
                arms[name] = dict(picks=i.tolist(),bits=q.pack(bits),coef=new.tolist(),
                                  risk=float(err@err),distance=float(np.linalg.norm(new-v)))
                if g<tr.SCORED:
                    key = str(j*tr.SCORED+g)
                    to, labels = rooms[1-j]
                    score, book = tr.assess(st.basis(to)@new,to,labels,inputs,cases,cal,key+name)
                    rows.setdefault(key,{})[name] = score
                    books.setdefault(key,{})[name] = book
        records.append(dict(orientation=j,rep=g,arms=arms))
    avg = {k:{name:np.mean([row["arms"][name][k] for row in records]) for name in arms}
           for k in ("risk","distance")}
    print(mode,avg,a.combine(rows),flush=True)
    return dict(prior=q.enc.digest(tr.path(mode)),records=records,scores=rows,books=books,
                **avg,stats=a.combine(rows))


if __name__=="__main__":
    if not __debug__ or OUT.exists():
        raise RuntimeError("fresh output and assertions required")
    inputs = a.t.inputs()
    rooms = a.group(inputs,[5,6],tr.RESET)
    cal = tr.e.panel(inputs[0],tr.CAL,tr.e.N_CAL,4,1)
    cases = tr.e.panel(inputs[0],tr.DEPLOY,q.VENDORS,7,q.SAMPLES)
    q.write(OUT,{mode:audit(mode,inputs,rooms,cases,cal) for mode in s.EPS})
