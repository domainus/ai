"""Public comparator programs. A missing final comparison tests an exact preimage."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .domain import seed


def bits(q,n):
    if len(q)!=n or any(b not in (0,1) for b in q):
        raise ValueError("expected one bit on each wire")
    return tuple(map(int,q))


def layer(wiring,x):
    z=[]
    for i in range(0,len(x),2):
        a,b=x[wiring[i]],x[wiring[i+1]]
        z.extend((a & b,a | b))
    return tuple(z)


def insertions(first,last):
    return [(j-1,j) for i in range(first+1,last) for j in range(i,first,-1)]


def merger(a,b):
    """Sort both blocks, then insert each of the b keys across a keys."""
    return insertions(0,a)+insertions(a,a+b)+[
        (i-1,i) for j in range(b) for i in range(j+a,j,-1)]


@dataclass(frozen=True)
class Network:
    layers: tuple
    target: tuple

    def __post_init__(self):
        if self.n<2 or self.n%2 or not self.layers or len(set(self.target))<2:
            raise ValueError("need even width, a layer and a mixed target")
        bits(self.target,self.n)
        for wires in self.layers:
            if sorted(wires)!=list(range(self.n)):
                raise ValueError("layer is not a permutation")

    @property
    def n(self):
        return len(self.target)

    def front(self,x):
        q=bits(x,self.n)
        for wires in self.layers:
            q=layer(wires,q)
        return q

    def replay(self,x,*,complete=False):
        """Execute each operation independently, including the defective merger."""
        q=list(bits(x,self.n))
        for wires in self.layers:
            previous=q
            q=[previous[i] for i in wires]
            for j in range(0,self.n,2):
                if q[j]>q[j+1]:
                    q[j],q[j+1]=q[j+1],q[j]
        q=[q[j] for b in (1,0) for j,t in enumerate(self.target) if t==b]
        a=sum(self.target)
        gates=merger(a,self.n-a)
        for i,j in (gates if complete else gates[:-1]):
            if q[i]>q[j]:
                q[i],q[j]=q[j],q[i]
        return tuple(q)

    def verify(self,x):
        y=self.replay(x)
        return y!=tuple(sorted(y))

    def witnesses(self):
        return (x for x in product(range(2),repeat=self.n) if self.front(x)==self.target)


def instance(key,n,d,*,family="mixed",weight=None):
    """Draw public wiring and a reachable target. Do not expose the input history."""
    if n%2 or n<2 or d<1:
        raise ValueError("shape")
    rng=np.random.default_rng(seed("comparison",key,n,d,family,weight))
    if weight is None:
        weight=n//2
    if not 0<weight<n:
        raise ValueError("a constant sorts itself")
    q=tuple(map(int,rng.permutation(n)<weight))
    wires=[]
    for _ in range(d):
        if family=="mixed":
            row=rng.permutation(n)
        elif family=="split":
            # Comparisons join the two halves in arbitrary order.
            u=rng.permutation(n//2)
            v=rng.permutation(n//2)+n//2
            row=np.stack([u,v],axis=1)
            flip=rng.random(n//2)<.5
            row[flip]=row[flip,::-1]
            row=row.ravel()
        else:
            raise ValueError("unknown wiring")
        wires.append(tuple(map(int,row)))
        q=layer(wires[-1],q)
    return Network(tuple(wires),q)
