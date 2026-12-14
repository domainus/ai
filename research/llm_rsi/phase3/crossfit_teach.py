"""Public SQL practice and one-visit interventions in the training of the updater."""

from hashlib import sha256
from time import perf_counter

import numpy as np

from . import crossfit as c

task = c.task
TRAIN, RESET, DEPLOY = 9144, 9145, 9146
B, N, STEPS, VISITS = 8, 16, 6, 6
BATCH, RESETS = 2, 12
ARMS = ("live", "passive", "probe", "path", "early", "coldpassive")
SWAP = (3, 5, 6)


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def panel(v, key, folds, b=B, n=N):
    old,new,y = task.roster(key, folds, n, 2*b)
    return v[new].reshape(b,2,n,-1), v[old].reshape(b,2,n,-1), y


def practice(v, g, i, eps, actor, examiner):
    key = (TRAIN,g,i)
    x,z,truth = panel(v,key,range(4))
    rng = np.random.default_rng(task.seed("test-per-slot",key))
    hist, tests, bits = [], [], []
    def collect(_, score, f, w):
        prob = w if examiner is actor else c.weights(examiner,f,score)
        draws = rng.random(prob.shape[:-1])
        cum = prob.cumsum(-1)
        cum[..., -1] = 1.
        chosen = (draws[...,None]>=cum).sum(-1)
        sets = np.arange(N)==chosen.reshape(2*B,N,1)
        y = task.insert(truth,sets) ^ (rng.random(truth.shape)<eps)
        hist.append((c.lesson(f,chosen),y.ravel()))
        tests.append(chosen)
        bits.append(y)
    c.rollout(x,z,actor,collect,STEPS)
    q = np.stack(tests)
    yes = np.stack(bits)
    if q.shape != (STEPS+1,B,2,N) or yes.size != q.size:
        raise ValueError("SQL budget")
    record = dict(tests=np.packbits(q[...,None] & (1<<np.arange(4)) > 0).tobytes().hex(),
                  answers=np.packbits(yes).tobytes().hex(), positive=float(yes.mean()))
    return hist,record


def visit(v,g,eps,actor,examiner):
    data, records = [], []
    for i in range(BATCH):
        rows,tape = practice(v,g,i,eps,actor,examiner)
        data.extend(rows)
        records.append(tape)
    return data, records


def teachers(arm, past):
    if arm == "live":
        return past[-1], past[-1]
    if arm == "passive":
        return None,None
    if arm == "probe":
        return None,past[-1]
    if arm == "path":
        return past[-1],None
    if arm == "early":
        return (past[min(2,len(past)-1)],)*2
    if arm == "coldpassive":
        return "cold","cold"
    raise ValueError("unknown arm")


def fit(v,eps):
    policies, logs = {"g0": None}, {}
    for arm in ARMS:
        past, history, tapes = [None], [], []
        start = perf_counter()
        for g in range(1,VISITS+1):
            if arm == "live" and g in SWAP:
                for label,index in [("zero",0),("first",1),("lag",g-2)]:
                    if index==1 and label=="lag":
                        continue
                    alt,rec = visit(v,g,eps,past[index],past[index])
                    tag = label+str(g)
                    policies[tag] = c.fit(history+alt,eps)
                    logs[tag] = rec
            batch,tape = visit(v,g,eps,*teachers(arm,past))
            history.extend(batch)
            past.append(c.fit(history,eps))
            tapes.append(tape)
            if arm=="live":
                policies[f"g{g}"] = past[-1]
        if arm!="live":
            policies[arm] = past[-1]
        logs[arm] = dict(tapes=tapes, weights=[w.tolist() for w in past[1:]],
                         seconds=perf_counter()-start)
    return policies,logs


def unpack(record,b=B,n=N):
    options = np.unpackbits(np.frombuffer(bytes.fromhex(record["tests"]),dtype=np.uint8))
    q = options.reshape(STEPS+1,2*b,n,4)@(1<<np.arange(4))
    yes = np.unpackbits(np.frombuffer(bytes.fromhex(record["answers"]),dtype=np.uint8))
    return q,yes.reshape(q.shape).astype(bool)


def direct(v,tapes):
    """Outside the reset. Fit one matrix on every affirmative fixed-policy lesson."""
    moments = []
    for g,batch in enumerate(tapes,1):
        for i,record in enumerate(batch):
            x,z,_ = panel(v,(TRAIN,g,i),range(4))
            q,y = unpack(record)
            matched = (q[...,None]==np.arange(N)) & y[...,None]
            w = matched.sum(0).reshape(B,2,N,N)
            # Pool with equal company weights just as in the unlabeled reset.
            ok = w.any((1,2,3))
            if ok.any():
                moments.append(c.scatter(x[ok],z[ok],w[ok]))
    if not moments:
        return np.eye(v.shape[-1])
    a,b = np.concatenate(moments,axis=1).mean(1)
    return c.metric(a,b,.15,read=True)
