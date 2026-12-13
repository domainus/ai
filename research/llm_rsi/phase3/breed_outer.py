"""One public optimizer revision. Use the same numerical update on both levels."""

import numpy as np

from . import breed as op, breed_sql as sql, breed_inner as inner
from .domain import seed

FIXED = ("G431","R431","E431","W431","G531","R531","E531","W531")
# One frozen search program per entry, 13 challengers in each of six rounds.
GRID = [f"{head}{a}{b}{c}" for b,c in [(3,1),(2,1),(4,1),(3,3)] for a in (3,4,5)
        for head in "GPRWES"]+[f"{h}542" for h in "GPRWES"]


def books():
    extra = np.stack([op.static(x) for x in FIXED])
    return [np.concatenate([book,extra]) for book in op.menus()]


def practice(key,g,external=False):
    n,k,budget,size = (40,6,16,12) if external else (36,5,14,24)
    return tuple(sql.shop(seed("optimizer",key,g,part),n,k,budget,size)
                 for part in ("learn","accept"))


def perturb(key,g,dimension):
    return np.random.default_rng(seed("optimizer",key,g,"directions")).normal(size=(6,dimension))


def home(key,dimension):
    return np.random.default_rng(seed("optimizer",key,"starting")).normal(size=(1,dimension))*.5


def edit(data,state,teachers,noise,late,book,mode,winner=(),radii=None):
    """Parallel independent students, common public episodes, fresh promotion jury."""
    learn,accept = data
    z = np.broadcast_to(noise,(len(teachers),*noise.shape))
    features,probes = op.propose(state,teachers,z,late)
    if radii is not None:
        features = features.copy()
        features[:,-3] = radii
        probes = state.x[:,None,:]+features[:,None,-3,None]*np.concatenate(
            [z[:,:1]*0,z,-z],axis=1)
    scores = inner.evaluate(learn,probes,book,mode)
    patch = op.fit(state,features,z,scores)
    all_scores = np.column_stack([scores,inner.evaluate(learn,patch.x,book,mode)])
    # Winner controls compare all 14 scored candidates including the proposed update.
    revised = patch.x.copy()
    for i in winner:
        selected = int(all_scores[i].argmax())
        if selected<probes.shape[1]:
            revised[i] = probes[i,selected]
    jury = inner.evaluate(accept,np.stack([state.x,revised],axis=1),book,mode)
    ok = jury[:,1]>jury[:,0]
    point = op.rebase(patch,np.where(ok[:,None],revised,state.x))
    record = [dict(fitness=v.tolist(),control=c.tolist(),jury=u.tolist(),
                   offer=x.tolist(),kept=bool(k),x=y.tolist(),velocity=m.tolist(),stall=bool(s))
              for v,c,u,x,k,y,m,s in zip(all_scores,features,jury,revised,ok,
                                         point.x,point.velocity,point.stall,strict=True)]
    return point,record


def grid(data,old,g,mode):
    learn,accept = data
    procedures = np.stack([old,*[op.static(name) for name in GRID[(g-1)*13:g*13]]])
    train = inner.rate(learn,procedures,mode)
    choice = train.argmax()
    jury = inner.rate(accept,procedures[[0,choice]],mode)
    keep = jury[1]>jury[0]
    return procedures[choice if keep else 0],dict(fitness=train.tolist(),jury=jury.tolist(),
                                                  selected=int(choice),kept=bool(keep))
