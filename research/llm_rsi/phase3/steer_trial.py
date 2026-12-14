"""41B. Public SQL check. Only selected rows and answers enter a replacement."""

from time import perf_counter

import numpy as np
from scipy.special import expit

from . import steer as st

a = st.a
q, s, c, e = a.q, a.s, a.c, a.e
SOURCE, RESET, CAL, DEPLOY = KEYS = [9173, 9174, 9175, 9176]
REPS, SCORED = 16, 2


def path(mode):
    return q.HERE/f"steer-{mode}-{SOURCE}.json"


def collect(x, prob, v, reply, y, m, ids):
    records, teachers = {}, {}
    # The first access to each answer is through a committed question.
    outcomes = st.run(x,prob,v,reply)
    for arm,(i,bits) in outcomes.items():
        target = (.65 if arm.endswith("65") else .3)*v
        w = st.replace(x,i,bits)
        teachers[arm] = w
        # Independent bit check after the whole policy has run.
        assert len(i)==st.QUOTA and len(set(i))==len(i) and min(i)>=0 and max(i)<len(x)
        assert np.array_equal(bits,reply(i))
        err = st.residual(x[i],bits,target)
        assert np.linalg.norm(st.residual(x[i],bits,w)) < 1.e-6
        records[arm] = dict(picks=i.tolist(),bits=q.pack(bits),coef=w.tolist(),
                            risk=float(err@err),distance=float(np.linalg.norm(w-target)))
    picked = ids[np.unique(np.concatenate([i for i,_ in outcomes.values()]))]
    s.sql_check(y,m.left[picked],m.right[picked])
    return teachers, records


def judge(records, scores):
    avg = {k:{name:float(np.mean([row["arms"][name][k] for row in records]))
              for name in records[0]["arms"]} for k in ("risk","distance")}
    stats = a.combine(scores)
    def hit(k):
        return stats[k]["hit"][0]
    risk, distance = avg["risk"],avg["distance"]
    forecast = dict(imbalance=risk["six"] < .25*risk["batch"],
                    weights=distance["six"] < .65*distance["batch"],
                    timing=risk["six"] < risk["even"],
                    transfer=hit("six") > hit("batch")+.02,
                    shortcut=hit("six") < max(hit("prior"),hit("tied"),hit("band")))
    return dict(stats=stats,forecast=forecast,**avg)


def assess(z, m, labels, inputs, cases, cal, name):
    model, i = c.teach(m,z,st.LESSONS)
    out = e.test(model,inputs,cases,cal)
    correct = s.collide(labels,m.left[i],m.right[i])
    row = dict(precision=float(correct.mean()),selection=s.checksum(i))
    st.h.shared.glossary_check.deployment(out,name,model,inputs,False,cases)
    return out,row


def run(inputs, rooms, reset, cal, cases, mode):
    start = perf_counter()
    eps = s.EPS[mode]
    v, w, source = st.source(rooms,SOURCE,eps)
    z = [c.propose(m,[w]*st.f.STEPS) for m,_ in reset]
    static = [st.basis(m) for m,_ in reset]
    launch = perf_counter()
    records, scores, lessons = [],{},{}
    for j,(m,y) in enumerate(reset):
        to, labels = reset[1-j]
        for g in range(REPS):
            rng = np.random.default_rng(s.task.seed("steer",RESET,j,g))
            ids = rng.choice(len(m.left),st.POOL,replace=False)
            coins = rng.random(st.POOL)
            def reply(i):
                return s.collide(y,m.left[ids[i]],m.right[ids[i]]) ^ (coins[i]<eps)
            begin = perf_counter()
            teachers, arms = collect(static[j][ids],expit(z[j][ids]),v,reply,y,m,ids)
            records.append(dict(orientation=j,rep=g,pool=s.checksum(ids),arms=arms,
                                seconds=perf_counter()-begin))
            if g>=SCORED:
                continue
            key = str(j*SCORED+g)
            rows = scores[key] = {}
            book = lessons[key] = {}
            values = {name:static[1-j]@head for name,head in teachers.items()}
            for name, order in values.items():
                rows[name],book[name] = assess(order,to,labels,inputs,cases,cal,key+name)
            # The direct policies do not change with the question subset.
            for name,order in (("prior",static[1-j]@v),("tied",z[1-j]),("band",-abs(z[1-j]-2.))):
                if g:
                    rows[name],book[name] = scores[str(j*SCORED)][name],lessons[str(j*SCORED)][name]
                else:
                    rows[name],book[name] = assess(order,to,labels,inputs,cases,cal,key+name)
            print(mode,key,"scored",round(perf_counter()-start,2),flush=True)
    code = {**a.code(),**{p:q.enc.digest(q.HERE/p) for p in
            ("heir.py","cascade_shared.py","steer.py","steer_trial.py","STEER_SQL.md")}}
    result = judge(records,scores)
    print(mode,result["forecast"],flush=True)
    return dict(keys=KEYS,mode=mode,code=code,source=source,prior=v.tolist(),tied=w.tolist(),
                books=lessons,scores=scores,records=records,result=result,
                setup_seconds=launch-start,total_seconds=perf_counter()-start)


if __name__=="__main__":
    if not __debug__ or any(path(mode).exists() for mode in s.EPS):
        raise RuntimeError("enable assertions and use a fresh output")
    inputs = a.t.inputs()
    source = a.group(inputs,[0,1],SOURCE)
    reset = a.group(inputs,[5,6],RESET)
    cal = e.panel(inputs[0],CAL,e.N_CAL,4,1)
    cases = e.panel(inputs[0],DEPLOY,q.VENDORS,7,q.SAMPLES)
    for mode in s.EPS:
        q.write(path(mode),run(inputs,source,reset,cal,cases,mode))
