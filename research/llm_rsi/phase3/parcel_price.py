"""Price all consistent continuations of a complete public repair forest."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Quote:
    parent: np.ndarray
    levels: tuple
    score: np.ndarray
    child: np.ndarray

    def buy(self, budget):
        """Maximize edge credit, forgoing at most budget reachable roots."""
        n = len(self.levels[0])
        if not isinstance(budget,int) or not 0<=budget<=n:
            raise ValueError("bad loss budget")
        best = self.score[:n]
        # A root without a winning path creates no debt.
        labels = np.zeros(len(self.parent),np.int8)
        labels[:n] = np.isfinite(best[:,1])
        eligible = np.flatnonzero(np.isfinite(best[:,1]) & (best[:,0]>best[:,1]))
        gain = best[eligible,0]-best[eligible,1]
        lose = eligible[np.argsort(-gain,kind="stable")[:budget]]
        labels[lose] = 0
        value = best[np.arange(n),labels[:n]].sum()
        for nodes,below in zip(self.levels,self.levels[1:]):
            demand = self.child[nodes,labels[nodes]]
            demand = demand[demand>=0]
            # Children are free to optimize off-path except for a
            # designated witness that must deliver the parent's label.
            labels[below] = self.score[below].argmax(axis=1)
            labels[demand] = labels[self.parent[demand]]
        return value,labels


def quote(g, credit):
    """Optimal deterministic teacher by conditional subtree value."""
    c = np.asarray(credit,dtype=float)
    if c.shape!=g.hit.shape or not np.isfinite(c).all():
        raise ValueError("bad credit")
    groups = tuple(np.flatnonzero(g.depth==d) for d in range(int(g.depth.max())+1))
    value = np.full((len(c),2),-np.inf)
    chosen = np.full((len(c),2),-1,dtype=int)
    leaf = np.flatnonzero(np.diff(g.ends)==0)
    value[leaf,g.hit[leaf]] = c[leaf]*g.hit[leaf]
    for kids in groups[:0:-1]:
        p = g.parent[kids]
        top = value[kids].max(axis=1)
        base = np.bincount(p,weights=top)
        for side in (0,1):
            tax = top-value[kids,side]
            best = np.full(len(base),np.inf)
            np.minimum.at(best,p,tax)
            keep = (tax==best[p]) & np.isfinite(tax)
            u = p[keep]
            first = np.full(len(base),len(c),dtype=int)
            np.minimum.at(first,u,kids[keep])
            chosen[u,side] = first[u]
            value[u,side] = base[u]-best[u]+c[u]*side
    return Quote(g.parent,groups,value,chosen)


def verify(g, labels):
    """A label is deliverable iff each nonleaf has a matching child."""
    if len(labels)!=len(g.rows) or not np.all((labels==0)|(labels==1)):
        raise ValueError("bad labels")
    supported = (np.diff(g.ends)==0)&(g.hit==labels)
    p = g.parent[g.edges]
    supported[p[labels[p]==labels[g.edges]]] = True
    if not supported.all():
        raise ValueError("impossible lesson")
