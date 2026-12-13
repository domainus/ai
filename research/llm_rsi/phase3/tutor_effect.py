"""One bounded program estimates effects from fixed-size randomized interventions."""

import json

import numpy as np

from . import tutor_menu as gen

SIGNALS,SHAPES = gen.SIGNAL,gen.FORM
PENALTIES = (.01,.0625,.25,1.,None)
WIDTH = len(SIGNALS)*len(SHAPES)*len(PENALTIES)
HAND = dict(ridge="G3V",contrast="G5V",rank="R3V",elite="U3V",best="B5V")


def column(label):
    signal,p,shape = label
    return (SIGNALS.index(signal)*len(PENALTIES)+gen.PENALTY.index(p))*len(SHAPES)+SHAPES.index(shape)


def compile_program(code):
    if len(code)!=16 or code[-1]!="|":
        raise ValueError("syntax")
    row = np.zeros(WIDTH)
    for i in range(0,15,5):
        row[column(code[i+2:i+5])] += int(code[i:i+2])
    # Remove systematic orientation errors. Without this, 112 of 144 sums are negative.
    return -row if row.sum()<0 else row


def source(role):
    record = json.loads(gen.OUT.read_bytes())["panels"][role]
    return np.stack([compile_program(w) for batch in record for w in batch["raw"]])


def rules():
    return np.eye(WIDTH)[[column(code) for code in HAND.values()]]


def standardize(a):
    x = a-a.mean(-1,keepdims=True)
    rms = np.sqrt((x*x).mean(-1,keepdims=True))
    return np.divide(x,rms,out=np.zeros_like(x),where=rms>1e-12)


def transforms(y):
    """Tie-invariant statistics. Rank runs from zero to m−1 without ties."""
    ordered = np.sort(y,axis=-1)
    rank = np.stack([(np.searchsorted(a,v,"left")+np.searchsorted(a,v,"right")-1)/2
                     for a,v in zip(ordered,y,strict=True)])
    t = y.shape[1]//4
    return np.stack([y,rank,y>=ordered[:,[-t]],-(y<=ordered[:,[t-1]]).astype(float),
                     y==ordered[:,[-1]],y>np.median(y,axis=1,keepdims=True),
                     y*y,np.log(y+1/256)],axis=2)


def matrix(x,y):
    """Batch of m assignments over n components and scalar rewards → (batch,160,n)."""
    if x.ndim!=3 or y.shape!=x.shape[:-1] or x.dtype!=bool or x.shape[1]<4:
        raise ValueError("assignment shape")
    if not np.isfinite(y).all() or y.min()<0 or y.max()>1:
        raise ValueError("reward")
    a=x-x.mean(1,keepdims=True)
    target=transforms(y)
    c=a.swapaxes(1,2)@(target-target.mean(1,keepdims=True))
    gram=a.swapaxes(1,2)@a
    f=float(x[0,0].mean())
    if not 0<f<1 or not (x.sum(2)==x[0,0].sum()).all():
        raise ValueError("inconsistent cost")
    base=np.eye(x.shape[2])*(len(x[0])*f*(1-f))
    slopes=[np.linalg.solve(gram+v*base,c) if v else c for v in PENALTIES]
    u=standardize(np.stack(slopes,axis=3).transpose(0,2,3,1))
    shapes=np.stack([u,u.clip(-1,1),np.maximum(0,u),u*abs(u)],axis=3)
    return standardize(shapes.reshape(len(x),WIDTH,-1))


def run(x,y,book):
    return standardize(book@matrix(x,y))


def top(priority,cost):
    if not 0<cost<priority.shape[-1]:
        raise ValueError("cost")
    winners=np.argsort(-priority,axis=-1,kind="stable")[...,:cost]
    result=np.zeros(priority.shape,dtype=bool)
    np.put_along_axis(result,winners,True,axis=-1)
    return result


def interventions(key,batch,n,cost,initial=None,m=69):
    rng=np.random.default_rng(key)
    x=top(rng.random((batch,m,n)),cost)
    if initial is not None:
        x[:,0]=initial
    return x
