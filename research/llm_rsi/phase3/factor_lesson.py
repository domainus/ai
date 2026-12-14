"""Look for inconsistent binary labels in a compiler's predictions."""

import numpy as np

from . import factors as f, factor_bp as bp, factor_search as s
from . import factor_square as sq


class Decisions:
    def __init__(self,job,policy):
        self.options = job.options
        self.job = job
        self.policy = policy
        self.cache = {}
        self.masks = {p:sum(1<<i for i in np.where((self.options==p).any(1))[0].tolist())
                      for p in np.unique(self.options).tolist()}
        self.root = (1<<len(job.rows))-1

    def instance(self,r):
        return f.Job(self.job.n,tuple(row for i,row in enumerate(self.job.rows) if (r>>i)&1))

    def score(self,r):
        if r not in self.cache:
            h=self.instance(r)
            b=h.options
            if isinstance(self.policy,bp.Policy):
                z=bp.beliefs(h,self.policy)
            else:
                d=np.bincount(b.ravel(),minlength=h.n**2).clip(max=s.CAP)[b]
                ids=s.IDS[d,np.roll(d,-1,1),np.roll(d,1,1)]
                z=np.bincount(b.ravel(),self.policy[ids].ravel(),minlength=h.n**2)
            # All row maximizers are marked good. Select the global leader.
            best=z[b].max(1,keepdims=True)
            good=set(b[z[b]==best].tolist())
            a=max(good,key=lambda p:(z[p],-p))
            self.cache[r]=(a,good)
        return self.cache[r]

    def greedy(self):
        r=self.root
        path=[]
        while r:
            p,_=self.score(r)
            r&=~self.masks[p]
            path.append(p)
        return path

    def value(self,r,p):
        if not (self.masks[p]&r):
            return 0
        return int(p in self.score(r)[1])


class Grid:
    def __init__(self,field,a,b):
        self.field=field
        self.path=a,b
        self.prefix=[]
        for word in self.path:
            r=field.root
            seq=[r]
            for p in word:
                r&=~field.masks[p]
                seq.append(r)
            if r:
                raise ValueError("not a program")
            self.prefix.append(seq)

    def edge(self,axis,i,j):
        return self.prefix[0][i]&self.prefix[1][j],self.path[axis][j if axis else i]

    def read(self,*address):
        return self.field.value(*self.edge(*address))

    def face(self,i,j):
        return [self.edge(*a) for a in [(0,i,j),(1,i+1,j),(1,i,j),(0,i,j+1)]]

    def defect(self,i,j):
        z=[self.field.value(*e) for e in self.face(i,j)]
        return z[0]+z[1]-z[2]-z[3]

    def locate(self):
        a,b=self.path
        cell=sq.find(len(a),len(b),self.read,unit=True)
        if (cell.defect!=self.defect(cell.i,cell.j)
                or cell.defect*len(a)*len(b)<len(a)-len(b)):
            raise ArithmeticError("bad defect")
        return cell


def blame(bits):
    """Predict a single wrong edge, using the public 9254 observations."""
    if bits in ((1,1,0,1),(1,0,0,0)):
        return 2
    if bits[0]:
        return 0
    if bits[1]:
        return 1
    raise ValueError("need a positive face")


def bisect(g,price):
    """Find a step whose prefix plus estimated continuation gets worse.

    Start with any strictly shorter cover. Exact continuation lengths
    are needed at the midpoints only if one wants a certain mistake.
    """
    a,b=g.path
    i,j,u,v=0,len(a),len(b),len(a)
    calls=0
    if not u<v:
        raise ValueError("no cheaper cover")
    while j-i>1:
        h=(i+j)//2
        w=h+price(g.prefix[0][h],h)
        calls+=1
        if w>u:
            j,v=h,w
        else:
            i,u=h,w
    return i,calls


def restrict(field,r,word):
    count=0
    for p in word:
        if r&field.masks[p]:
            r&=~field.masks[p]
            count+=1
    if r:
        raise ValueError("incomplete restriction")
    return count
