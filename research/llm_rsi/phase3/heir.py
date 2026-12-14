"""40C. Only a graph-checking program can pass from a parent to its successor."""

import numpy as np
from scipy.special import expit

from . import cascade_shared as shared

c,q,f,s = shared.c,shared.q,shared.f,shared.s
K = f.STEPS
LEVELS = [f"g{g}" for g in range(K+1)]
CONTROLS = ["open","tied","batch","local","naive","g0","extra"]
CUTS = ["stop2","stop4"]


def observe(schools,key,eps):
    """Fixed random questions, before any program runs. Literal SQLite parity."""
    out,logs = [],[]
    for j,(m,y) in enumerate(schools):
        rng = np.random.default_rng(s.task.seed("heir",key,j))
        i = rng.choice(len(m.left),f.WIDTH*K,replace=False)
        a,b = m.left[i],m.right[i]
        truth = s.collide(y,a,b)
        s.sql_check(y,a,b)
        bits = truth^(rng.random(len(i))<eps)
        logs.append(dict(indices=i.tolist(),truth=q.pack(truth),bits=q.pack(bits)))
        out.append((i,bits))
    return out,logs


def learn(blocks,y):
    """Mean loss across trajectories plus 3/2 times squared coefficient norm."""
    # Scale parameters, not labels. Identical replays leave the minimizer unchanged.
    n = len(blocks)
    if not n or any(len(x)!=len(y) for x in blocks):
        raise ValueError("unaligned teaching block")
    root = np.sqrt(n)
    return f.fit(np.vstack(blocks)/root,np.tile(y,n))/root


def start(rooms,data):
    x = np.vstack([c.inspect(m,m.start)[i] for m,(i,_) in zip(rooms,data,strict=True)])
    y = np.concatenate([bits for _,bits in data])
    return f.fit(x,y)


def roll(rooms,data,teacher):
    _,x,y = shared.bank(rooms,data,[teacher]*K)
    return x,y


def source(rooms,data):
    """Provide identical source answers to each 6 x 6 rollout curriculum."""
    w = start(rooms,data)
    layers,x,y = shared.bank(rooms,data)
    parents = dict(g0=w,batch=layers,tied=learn([x],y))
    logs = {}
    for name in ("live","open","last"):
        current,blocks,record = w,[],[]
        for g in range(1,K+1):
            # Open keeps its teacher. Only a predetermined temperature changes.
            teacher = (g/3)*w if name=="open" else current
            x,y = roll(rooms,data,teacher)
            blocks.append(x)
            new = learn(blocks[-1:] if name=="last" else blocks,y)
            record.append(dict(teacher=teacher.tolist(),replacement=new.tolist(),
                               examples=s.checksum(x),change=float(np.linalg.norm(new-current))))
            current = new
            if name=="live":
                parents[f"g{g}"] = current
                if g in (2,4):
                    # Complete the same history with no more teacher changes.
                    future,_ = roll(rooms,data,current)
                    parents[f"stop{g}"] = learn(blocks+[future]*(K-g),y)
        logs[name] = record
        if name!="live":
            parents[name] = current
    return parents,logs


def inherit(rooms,data,parents):
    """New SQL, new graphs, zero initial optimizer state. Return only a new rule."""
    programs,logs = {},{}
    for name,parent in parents.items():
        if name=="batch":
            _,x,y = shared.bank(rooms,data,parent)
        else:
            x,y = roll(rooms,data,parent)
        child = learn([x],y)
        programs[name] = [child]*K
        logs[name] = dict(parent=np.asarray(parent).tolist(),child=child.tolist(),
                          examples=s.checksum(x),
                          brier=float(((expit(x@child)-y)**2).mean()))
    _,x,y = shared.bank(rooms,data)
    programs["local"] = [learn([x],y)]*K
    programs["naive"] = [start(rooms,data)]*K
    programs["direct"] = [parents["g6"]]*K
    programs["direct0"] = [parents["g0"]]*K
    return programs,logs
