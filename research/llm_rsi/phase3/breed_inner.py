"""One fresh calibration solver per task. No portfolio metadata goes to the operator."""

import numpy as np

from . import breed as op, breed_sql as sql


def run(s,procedures,mode,retain=False):
    a,b,n = len(procedures),len(s.start),s.n
    point = op.initial(np.tile(s.start,(a,1)))
    teacher = np.repeat(procedures,b,axis=0)
    earned = np.full(a*b,-1.)
    best = np.zeros(a*b,np.uint64)
    entries = []
    for t,noise in enumerate(s.noise):
        z = np.tile(noise,(a,1,1))
        control,candidates = op.propose(point,teacher,z,2*t>=len(s.noise))
        scores = sql.service(s,candidates.reshape(a,b,-1,n),mode).reshape(a*b,-1)
        point = op.fit(point,control,z,scores)
        values = np.column_stack([scores,sql.service(s,point.x.reshape(a,b,1,n),mode).ravel()])
        tested = np.column_stack([sql.choose(candidates,s.cost),sql.choose(point.x,s.cost)])
        win = values.argmax(1)
        up = values.max(1)>earned
        best[up] = tested[up,win[up]]
        earned = np.maximum(earned,values.max(1))
        if retain:
            entries.append((tested.reshape(a,b,-1),values.reshape(a,b,-1)))
    return best.reshape(a,b),earned.reshape(a,b),entries


def rate(s,procedures,mode):
    picked,_,_ = run(s,procedures,mode)
    return sql.quality(s,picked[:,:,None],mode)[:,:,0].mean(1)


def evaluate(s,population,book,mode):
    flat = population.reshape(-1,population.shape[-1])
    return rate(s,op.mixture(flat,book),mode).reshape(population.shape[:-1])
