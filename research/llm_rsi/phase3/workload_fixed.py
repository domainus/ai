"""Exact one-step and fixed planning controls for SQL calibration."""

import numpy as np
from .workload import CAP


def features(panel,cursor):
    """Probed streams stay at their successful word. CAP denotes certified."""
    chance = panel.chance
    def take(p):
        return np.take_along_axis(chance,np.minimum(p,CAP)[:,:,None],2)[:,:,0]
    now = take(cursor)
    gain = (1-now)*take(cursor+1)
    i = panel.incidence
    joint = np.where(i,now[:,None,:],1).prod(2)
    missing = (i&(now[:,None,:]<1)).sum(2)
    return now,gain,joint,missing


def objective(panel,cursor):
    guess = np.minimum(cursor,panel.hit)
    good = guess==panel.hit
    actual = (~panel.incidence|good[:,None,:]).all(2)
    _,_,prob,count = features(panel,cursor)
    if ((count==0)&~actual).any():
        raise ArithmeticError("invalid certificate")
    return prob,actual,count==0


def scores(panel,cursor,rule):
    p,gain,joint,count = features(panel,cursor)
    a = panel.incidence
    if rule=="degree":
        return a.sum(1)
    if rule=="gain":
        return gain/p*(a*joint[:,:,None]).sum(1)
    if rule=="cover":
        # Approximate stages needed to certify each additional group.
        return (a/(np.maximum(count[:,:,None],1)**2)).sum(1)*p
    if rule=="pick":
        # Complete the closest report, breaking ties on cross-report value.
        return p*.01 + a.sum(1) + 100*(a/(np.maximum(count[:,:,None],1))).max(1)
    if rule=="random":
        return np.zeros_like(gain)
    if rule=="commit":
        # Prioritize a cheap high-value template. Replan after a full attempt.
        target = (joint*(count>0)).argmax(1)
        return 100*a[np.arange(len(a)),target]+a.sum(1)+p
    raise ValueError(rule)


def update(panel,cursor,rows,indices):
    word = cursor[rows,indices]
    cursor[rows,indices] = np.where(word>=panel.hit[rows,indices],CAP,word+1)


def play(panel,budget,rule):
    cursor = np.zeros_like(panel.hit)
    rows = np.arange(len(cursor))
    for _ in range(budget):
        value = scores(panel,cursor,rule)
        prob = np.take_along_axis(panel.chance,cursor[:,:,None],2)[:,:,0]
        value = np.where(prob<1,value+panel.jitter*1e-10,-1e20)
        update(panel,cursor,rows,value.argmax(1))
    return cursor
