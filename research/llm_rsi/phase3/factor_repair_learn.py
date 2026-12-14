"""Experiments in predicting which restriction will shorten a compiled program."""

import numpy as np
import torch

from . import factor_lora as lm, factor_repair_model as pm


def head():
    return lm.Head(pm.CACHE, contexts=pm.CONTEXT)


def train(model,books,key,steps=24,lr=.0006,*,direct=False):
    """Group the within-job log losses by prompt."""
    groups=len(books)
    count=np.zeros((groups,len(pm.CONTEXT)),np.float32)
    good=np.zeros_like(count)
    for i,(x,y) in enumerate(books):
        codes=pm.encode(x)
        count[i]=np.bincount(codes,minlength=count.shape[1])
        good[i]=np.bincount(codes,weights=y,minlength=count.shape[1])
    select=good.sum(1)>0
    if not select.any():
        raise ValueError('no positive examples')
    log_count=torch.from_numpy(count[select]).log()
    prob=torch.from_numpy(good[select])
    prob=prob/prob.sum(1,keepdim=True)
    if direct:
        param=(torch.zeros_like(model.base,requires_grad=True),)
    else:
        param=model.init(key)
    optimizer=torch.optim.Adam(param,lr=lr)
    def score():
        return param[0] if direct else model(param)
    for _ in range(steps):
        z=score()
        loss=(torch.logsumexp(log_count+z,1)-prob@z).mean()
        if not torch.isfinite(loss):
            raise ArithmeticError("ranking loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return score().detach().numpy().copy()
