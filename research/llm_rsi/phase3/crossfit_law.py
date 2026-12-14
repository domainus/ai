"""38E. Counterfactual hard assignments, self-training potential and public prediction."""

import numpy as np

from . import crossfit as c, crossfit_teach as t


def potential(m, h, ridge):
    a = m-h+ridge*np.eye(len(m))
    if ridge <= 0:
        raise ValueError("positive ridge required")
    volume = 2*np.log(np.diag(np.linalg.cholesky(a))).sum()
    return float(np.trace(np.linalg.solve(a,2*m+ridge*np.eye(len(m))))+volume)


def hard(x,z,h,ridge):
    w = np.eye(h.shape[-1])[h]
    a,b = (m.mean(0) for m in c.scatter(x,z,w))
    return a,b,c.metric(a,b,ridge)


def ascent(x,z,truth,initial,ridge,steps=6):
    h = initial
    values, rates, retained = [], [], []
    minimum = np.inf
    for j in range(steps+1):
        a,b,p = hard(x,z,h,ridge)
        values.append(potential(a,b,ridge))
        rates.append(float((h==truth).mean()))
        retained.append(float((h==initial).mean()))
        if j:
            scale = ridge+2*np.linalg.norm(a,ord=2)
            bound = ((b-last)**2).sum()/(2*scale**2)
            minimum = min(minimum,values[-1]-values[-2]-bound)
        last = b
        h = c.task.decode((x@p)@c.tr(z))
    if minimum < -1.e-5:
        raise ArithmeticError("self-training lost its ascent certificate")
    return dict(values=values,truth=rates,retained=retained,slack=float(minimum))


def study(v,key,count=16):
    panels = []
    for j in range(count):
        x,z,y = t.panel(v,(key,j),range(4))
        truth = y.reshape(x.shape[:-1])
        h = c.task.decode(x@c.tr(z))
        rng = np.random.default_rng(c.task.seed("wrong-order",key,j))
        wrong = rng.permuted(np.broadcast_to(np.arange(t.N),h[:3].shape),axis=-1)
        locked = ascent(x[:3],z[:3],truth[:3],wrong,1.e-5)
        same = ascent(x,z,truth,h,.2)
        runs = {}
        for label,soft,peer in (("soft",True,False), ("other",True,True), ("hard",False,True)):
            scores = x@c.tr(z)
            path = []
            for i in range(7):
                path.append(float((c.task.decode(scores)==truth).mean()))
                if i == 6:
                    break
                w = c.weights(None if soft else "hard",None,scores)
                a,b = c.scatter(x,z,w)
                p = c.metric(c.peers(a),c.peers(b))[:,None] if peer else c.metric(a.mean(0),b.mean(0))
                scores = (x@p)@c.tr(z)
            runs[label] = path
        panels.append(dict(locked=locked,same=same,**runs))
    stay = np.mean([p["locked"]["retained"][-1] for p in panels])
    self_fit = np.mean([p["same"]["truth"] for p in panels],axis=0)
    peer = np.mean([p["other"] for p in panels],axis=0)
    return dict(panels=panels, stay=float(stay), self_fit=self_fit.tolist(), peer=peer.tolist(),
                soft=np.mean([p["soft"] for p in panels],axis=0).tolist(),
                hard=np.mean([p["hard"] for p in panels],axis=0).tolist())
