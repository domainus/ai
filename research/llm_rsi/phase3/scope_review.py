"""37A post-run audit and conservative policy for any future use of a priced tree."""

import json
import numpy as np

from . import scope_monitor as mon
from .scope_trial import practice

h=mon.h


def future_hull(prob):
    """Prefer the smallest k when the reported reward and cost are indistinguishable."""
    p=sorted(map(float,prob),reverse=True)
    points=[(0.,0.,0)]
    for x,y,k in h.price.hull(prob)[1:]:
        if y<=points[-1][1]:
            continue
        while k>1 and k>points[-1][2]+1:
            j=k-2 if k==len(p) else k-1
            if not j or sum(p[:j])!=y or h.price.cost(p[:j]+[sum(p[j:])])>x:
                break
            k=j
        points.append((x,y,k))
    return points


def review(runs):
    for i,batch in enumerate(practice(9115)):
        for arm,rec in runs.items():
            if arm in h.PRICED and arm!="once":
                yield h.snapshot(rec,i),batch
    for i in range(mon.RESETS):
        t=h.public((9117,i),[5,6],mon.B)
        for name,w in mon.writers(runs):
            if w.arm in h.PRICED and w.arm!="once":
                yield w,t


def main():
    k=[h.m.features(i) for i in [4,10]]
    data=json.loads(mon.FIT.read_bytes())
    for mode,runs in data["runs"].items():
        count=changed=0
        gap=top=0.
        for w,(r,x,*_) in review(runs):
            z,_,_,_=w.decide(k,r,x)
            s=np.sort(z,axis=1)
            p=h.softmax(z,axis=1)
            count+=len(z)
            gap=max(gap,(s[:,-1]-s[:,-2]).max())
            top=max(top,p.max())
            changed+=sum(future_hull(row)!=h.price.hull(row) for row in p)
        print(mode,count,gap,top,changed)


if __name__=="__main__":
    main()
