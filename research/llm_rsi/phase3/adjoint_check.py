"""Rebuild both scores via NumPy and the existing solver on identical public bits."""

import json

import numpy as np
from scipy.special import softmax
import torch

from . import adjoint_swap as swap

u,m,e,q = swap.u,swap.m,swap.e,swap.q


def losses(inputs,school,key,eps,model):
    x,z,_ = inputs
    tables,y = q.r.school(key,[school],8,64)
    obs,_ = q.r.answers(y,key,eps)
    word = q.r.scores(model.terms,tables,e.normalized(z,model.terms))
    ctx = q.r.scores(model.context,tables,e.normalized(x,model.context))
    a,b = (softmax(12*(w+.5*c),axis=-1) for w,c in zip(word,ctx,strict=True))
    prob = a@b.swapaxes(-2,-1)
    z0 = prob.sum(-1)
    score = -np.log((prob*np.exp(obs)).sum(-1)).mean()
    return np.array([score,score+np.log(z0).mean(),z0.mean(),z0.min(),z0.max()])


def compare(inputs,source,mode):
    old = json.loads(u.path(mode,True).read_text())
    fixed = json.loads(u.path(mode).read_text())
    assert fixed["parent"]==q.enc.digest(u.path(mode,True))
    ref = json.loads((q.HERE/"adjoint-sharp-9168.json").read_text())[mode]
    for j in ("0","1"):
        assert ref["scores"][j]["g0_hard"]==fixed["scores"][j]["g0_hard"]
    eps = u.s.EPS[mode]
    out = {}
    for i,(menu,_) in enumerate(source):
        graph = m.Graph(menu)
        key = u.s.task.seed("adjoint-practice",u.QUIZ,i)
        quiz,_ = m.data(inputs,2+i,key,eps)
        for label,item in (("original",old),("corrected",fixed)):
            rec = item["records"]["full"]
            values = []
            for j,name in enumerate(u.LEVELS):
                face,_ = m.deploy(graph,np.array(item["programs"][name]))
                row = losses(inputs,2+i,key,eps,face)
                nll = m.loss((m.real(face.terms),m.real(face.context)),quiz).item()
                np.testing.assert_allclose(row[1],nll,rtol=0,atol=2.e-11)
                if j<u.K:
                    np.testing.assert_allclose(row[int(item is fixed)],rec["history"][j]["loss"][i],
                                               rtol=0,atol=2.e-11)
                elif item is fixed:
                    np.testing.assert_allclose(row[1],rec["final"][i],rtol=0,atol=2.e-11)
                values.append(row.tolist())
            out.setdefault(label,[]).append(values)
    for name,v in out.items():
        print(mode,name,np.round(np.mean(v,axis=0)[[0,-1]],6))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions disabled")
    torch.set_num_threads(1)
    inputs = u.a.t.inputs()
    rooms = u.a.group(inputs,[0,1],u.SOURCE)
    for condition in u.s.EPS:
        compare(inputs,rooms,condition)
