"""Exact right division of clocked event filters. Zero is a silent tick."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Filter:
    # Row q, column a-1 gives (destination, output) on event a.
    rows: tuple

    def __post_init__(self):
        if not self.rows or not self.rows[0]:
            raise ValueError("empty filter")
        for row in self.rows:
            if len(row)!=self.arity or any(type(q) is not int or
                    not 0<=q<len(self.rows) or type(y) is not int or
                    not 0<=y<=self.arity for q,y in row):
                raise ValueError("invalid edge")

    @property
    def arity(self):
        return len(self.rows[0])

    def step(self,q,a):
        return (q,0) if a==0 else self.rows[q][a-1]

    def __call__(self,word):
        q=0
        out=[]
        for a in word:
            q,y=self.step(q,a)
            out.append(y)
        return tuple(out)

    def minimal(self):
        ids=[0]*len(self.rows)
        while True:
            blocks={}
            new=[]
            for row in self.rows:
                k=tuple((ids[t],a) for t,a in row)
                new.append(blocks.setdefault(k,len(blocks)))
            if ids==new:
                break
            ids=new
        table=list(blocks)
        return make(self.arity,ids[0],lambda q,a:table[q][a-1],limit=len(table))

    def complete(self):
        """Can every state emit each event after some silent outputs?"""
        reverse=[[] for _ in self.rows]
        avail=[0]*len(self.rows)
        for i,row in enumerate(self.rows):
            for j,a in row:
                if a:
                    avail[i]|=1<<(a-1)
                else:
                    reverse[j].append(i)
        todo=deque(range(len(self.rows)))
        while todo:
            j=todo.popleft()
            for i in reverse[j]:
                if avail[j]&~avail[i]:
                    avail[i]|=avail[j]
                    todo.append(i)
        return all(a==(1<<self.arity)-1 for a in avail)


def make(arity,root,step,*,limit=65536):
    ids={root:0}
    todo=[root]
    rows=[]
    for state in todo:
        row=[]
        for a in range(1,arity+1):
            t,y=step(state,a)
            if t not in ids:
                if len(ids)>=limit:
                    raise OverflowError("filter state budget")
                ids[t]=len(ids)
                todo.append(t)
            row.append((ids[t],y))
        rows.append(tuple(row))
    return Filter(tuple(rows))


def identity(k):
    return Filter((tuple((0,a) for a in range(1,k+1)),))


def chain(first,second):
    """Execute first then second, minimizing before another stage is added."""
    if first.arity!=second.arity:
        raise ValueError("different alphabets")
    def step(pair,a):
        i,y=first.step(pair[0],a)
        j,z=second.step(pair[1],y)
        return (i,j),z
    return make(first.arity,(0,0),step).minimal()


def overflow(h):
    """Forward the excess request in either direction."""
    if type(h) is not int or h<0:
        raise ValueError("negative capacity")
    def step(q,a):
        r=min(h,max(0,q+(1 if a==1 else -1)))
        return r,a if r==q else 0
    return make(2,0,step)


class Equations:
    """Unify partial deterministic rows. A conflict is permanent."""

    def __init__(self,arity):
        self.parent=[]
        self.size=[]
        self.rows=[]
        self.arity=arity

    def add(self):
        self.parent.append(len(self.parent))
        self.size.append(1)
        self.rows.append([None]*self.arity)

    def root(self,i):
        while i!=self.parent[i]:
            self.parent[i]=self.parent[self.parent[i]]
            i=self.parent[i]
        return i

    def merge(self,i,j):
        pending=[(i,j)]
        while pending:
            a,b=pending.pop()
            a,b=self.root(a),self.root(b)
            if a==b:
                continue
            if self.size[a]<self.size[b]:
                a,b=b,a
            self.parent[b]=a
            self.size[a]+=self.size[b]
            for k,right in enumerate(self.rows[b]):
                if right is None:
                    continue
                left=self.rows[a][k]
                if left is None:
                    self.rows[a][k]=right
                elif left[1]!=right[1]:
                    return False
                else:
                    pending.append((left[0],right[0]))
        return True

    def require(self,i,x,j,y):
        if not x:
            return not y and self.merge(i,j)
        row=self.rows[self.root(i)]
        edge=row[x-1]
        if edge is None:
            row[x-1]=(j,y)
            return True
        return edge[1]==y and self.merge(edge[0],j)

    def finish(self):
        def step(i,a):
            j,y=self.rows[i][a-1]
            return self.root(j),y
        return make(self.arity,self.root(0),step,limit=len(self.rows)).minimal()


def divide(target,first):
    """Return the unique minimal rest with chain(first,rest)==target.minimal().

    None is a proof of impossibility. The second return value counts product
    transitions examined. Incomplete divisors are outside this contract.
    """
    if target.arity!=first.arity or not first.complete():
        raise ValueError("need a complete divisor on the same alphabet")
    todo=[(0,0)]
    ids={todo[0]:0}
    eq=Equations(first.arity)
    eq.add()
    work=0
    for i,(p,t) in enumerate(todo):
        for (q,x),(u,y) in zip(first.rows[p],target.rows[t],strict=True):
            work+=1
            key=q,u
            if key not in ids:
                ids[key]=len(ids)
                todo.append(key)
                eq.add()
            if not eq.require(i,x,ids[key],y):
                return None,work
    return eq.finish(),work
