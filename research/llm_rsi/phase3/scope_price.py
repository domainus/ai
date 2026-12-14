"""Optimal priced single-row certificates and a finite-budget allocation heuristic."""

from heapq import heapify,heappop,heappush

import numpy as np
from scipy.special import softmax

from .scope_code import Code,Lessons,merge


def cost(prob):
    """Expected test count from merge weights, without constructing the tree."""
    pool=list(prob)
    heapify(pool)
    total=0.
    while len(pool)>1:
        z=heappop(pool)+heappop(pool)
        total+=z
        heappush(pool,z)
    return total


def policy(prob,k):
    n=len(prob)
    if k<0 or k==n-1 or k>n:
        raise ValueError("invalid certificate prefix")
    indices=np.argsort(-prob,kind="stable")
    pool=[(float(prob[j]),i,Code(1<<int(j))) for i,j in enumerate(indices[:k])]
    if k<n:
        mask=sum(1<<int(j) for j in indices[k:])
        pool.append((float(prob[indices[k:]].sum()),k,Code(mask)))
    return merge(pool)


def hull(prob):
    """(cost, probability of a label, number retained) in increasing cost."""
    p=sorted(map(float,prob),reverse=True)
    n=len(p)
    if n<2 or min(p)<0 or abs(sum(p)-1)>1.e-9:
        raise ValueError("probability vector")
    points=[(0.,0.,0)]
    for k in [*range(1,n-1),n]:
        x=cost(p[:k]+([sum(p[k:])] if k<n else []))
        y=sum(p[:k])
        while x<=points[-1][0]:
            points.pop()
        while len(points)>1:
            a,b,_=points[-2]
            c,d,_=points[-1]
            if (d-b)*(x-c)>(y-d)*(c-a):
                break
            points.pop()
        points.append((x,y,k))
    return points


def allocation(prob,budget,weight):
    """Greedy merge of per-row marginal returns. Round the final segment up."""
    pieces=[]
    for i,p in enumerate(prob):
        points=hull(p)
        for (a,b,_),(x,y,k) in zip(points,points[1:]):
            slope=weight[i]*(y-b)/(x-a)
            pieces.append((-slope,i,k,x,y,x-a))
    chosen=np.zeros(len(prob),int)
    rate=np.zeros(len(prob))
    remaining=budget
    for _,i,k,x,y,step in sorted(pieces):
        chosen[i]=k
        rate[i]=weight[i]*y/x
        remaining-=step
        if remaining<=0:
            break
    # Overflow rows are used only if earlier probes finish faster than predicted.
    spare=chosen==0
    chosen[spare]=1 if prob.shape[1]>2 else 2
    rate[spare]=prob[spare].max(1)*weight[spare]-1-weight.max()
    return chosen,np.argsort(-rate,kind="stable")


def harvest(logits,weight,ask,budget,once=False):
    if (logits.ndim!=2 or not 2<=logits.shape[1]<=63 or not 1<=budget<=len(logits)
            or weight.shape!=(len(logits),) or not np.isfinite(logits).all()
            or not np.isfinite(weight).all() or min(weight)<=0):
        raise ValueError("invalid practice budget or scores")
    prob=softmax(logits,axis=1)
    if once:
        chosen=np.full(len(prob),2 if prob.shape[1]==2 else 1,int)
        order=np.arange(len(prob))
    else:
        chosen,order=allocation(prob,budget,weight)
    trace=[]
    answer=[]
    row=[]
    depth=[]
    for i in order:
        i=int(i)
        old=len(trace)
        def read(mask):
            result=int(ask(i,mask))
            trace.append((i,mask,result))
            return result
        tree=policy(prob[i],int(chosen[i]))
        j=tree.query(read,budget-old)
        if j is not None:
            row.append(i)
            answer.append(j)
            depth.append(len(trace)-old)
        if len(trace)==budget:
            break
    return Lessons(np.array(answer,int),np.array(row,int),np.array(depth,int),np.array(trace,np.int64))
