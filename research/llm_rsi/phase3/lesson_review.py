"""37B post-run checks. Reconstruct learning from logs and measure overlap of tests."""

import json
import numpy as np

from . import lesson_trial as d

t=d.t


def validate(y,c,eps,log):
    i=np.array(log["rows"])
    s=np.array(log["sets"])
    answers=np.array(log["bits"])
    assert s.shape==answers.shape and answers.size==t.BITS and i.shape==s.shape[:1]
    assert min(i)>=0 and max(i)<len(y) and len(np.unique(i))==len(i)
    assert ((0<s)&(s<(1<<t.N)-1)).all()
    observed=((s>>y[i,None])&1)^(c[i,:s.shape[1]]<eps)
    assert np.array_equal(answers,observed)
    return t.Probe(i,((s[...,None]>>np.arange(t.N))&1).astype(bool)),answers


def decode(log,panel,eps):
    *_,y,c=panel
    n=len(log)
    assert n in (128,144)
    val=np.array(log)
    assert (val>=0).all() and (val<t.N).all()
    mask=(val^y[:n])[:,None]>>np.arange(4)
    assert np.array_equal(mask&1,c[:n,:4]<eps)


def replay(data,rooms,basis,eps):
    history=[]
    memory=[]
    for room,log in zip(rooms,data["fit"]["live"]["log"],strict=True):
        x,_,_=room.prepare("live",basis,eps)
        q,z=validate(*room.names[2:],eps,log)
        memory.append(t.read(x,q,z,eps))
        w=t.improve(history[-1] if history else t.initial(),memory)
        assert t.digest(w)==log["hash"]
        history.append(w)
    return [t.initial(),*history]


def diversity(data,obs,w):
    """Effective number of orthogonal gradient directions in the current round."""
    z=t.rule.predict(data,w).astype(float)*t.SCALE
    e=t.softmax(z,axis=1)-t.softmax(z+obs,axis=1)
    y,u,j,v,_=data
    a=(e[...,None]*j).sum(1)
    b=(e[...,None]*v).sum(1)
    single=y[:,:,None]*b[:,None,:]+a[:,:,None]*u[:,None,:]
    mat=single.reshape(len(e),-1)
    g=mat@mat.T
    return np.trace(g)**2/(g*g).sum()


def questions(trace):
    return {(i,min(j,(1<<t.N)-1-j)) for i,(j,) in zip(trace["rows"],trace["sets"],strict=True)}


def analyze(mode,basis):
    eps=t.MODES[mode]
    rooms=[t.classroom(d.KEY,g) for g in range(t.GEN)]
    data=json.loads((d.HERE/f"lesson-{mode}-{d.KEY}.json").read_bytes())
    assert data["sources"]==d.code()
    for k,j in enumerate(data["trace"]):
        decode(j,t.h.public((d.TRANSFER,k),[5,6],t.EXAMPLES),eps)
    for arm,run in data["fit"].items():
        for room,item in zip(rooms,run["log"],strict=True):
            decode(item["book"],room.practice,eps)
            assert len(item["book"])*4+np.size(item.get("bits",[]))==576
            if arm!="reuse":
                validate(*room.names[2:],eps,item)
            for fork in ("zero","one","lag"):
                if fork in item:
                    validate(*room.names[2:],eps,item[fork])
    for group in ("rows","adjusted"):
        for row in data[group].values():
            d.check_rates(row)
    assert data["gate"]==d.compare(data["rows"],data["adjusted"])
    history=replay(data,rooms,basis,eps)
    for g,room in enumerate(rooms):
        x,_,_=room.prepare("live",basis,eps)
        log={k:run["log"][g] for k,run in data["fit"].items()}
        lhs,rhs=(questions(log[key]) for key in ("live","frozen"))
        ranks=[]
        for arm in ("live","frozen","half","random"):
            probe,z=validate(*room.names[2:],eps,log[arm])
            ranks.append(diversity(*t.read(x,probe,z,eps),history[g]))
        print(mode,g+1,len({i for i,_ in lhs}&{i for i,_ in rhs}),len(lhs&rhs),*np.round(ranks,2))


def main():
    if not __debug__:
        raise RuntimeError("checks require assertions")
    basis=t.rule.load()
    for mode in t.MODES:
        analyze(mode,basis)


if __name__=="__main__":
    main()
