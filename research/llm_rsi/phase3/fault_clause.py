"""Compile 1–3 literal clauses to three parallel matching layers and a flawed sorter."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain,pairwise
from math import prod

from .fault import Fault,execute


def holds(literal,truth):
    return truth[abs(literal)]==(literal>0)


@dataclass(frozen=True)
class Encoding:
    clauses: tuple
    order: tuple
    next_copy: tuple
    program: Fault

    def encode(self,truth):
        """Canonical input realizing a satisfying assignment."""
        test=[]
        for clause in self.clauses:
            i=next((j for j,l in enumerate(clause) if holds(l,truth)),None)
            if i is None:
                raise ValueError("unsatisfied clause")
            test.extend(int(j==i) for j in range(len(clause)))
        for a in self.order:
            test.extend((int(not truth[a]),int(truth[a])))
        for a in self.order:
            test.extend((int(truth[a]),int(not truth[a])))
        return tuple(test)+(1,)*(self.program.n-len(test))

    def decode(self,x):
        """Read the rails before the final parallel layer loses their order."""
        p=self.program
        if not p.reject(x):
            raise ValueError("the test did not expose the omission")
        z=execute(x,chain(*p.layers[:2]))
        truth={}
        for i,a in enumerate(self.order):
            value=bool(z[3*len(self.order)+2*i])
            if truth.setdefault(a,value)!=value:
                raise ArithmeticError("implication cycle")
        if not all(any(holds(l,truth) for l in c) for c in self.clauses):
            raise ArithmeticError("invalid lift")
        return truth


def multiplicity(clauses,truth):
    """Number of unpadded failure words for one assignment."""
    sizes=(sum(holds(l,truth) for l in c) for c in clauses)
    return prod(t*2**(t-1) if t else 0 for t in sizes)


def pad(layers,n,extra):
    """Reuse high wires. Idle selector flags can only decrease."""
    for row in layers:
        used=set(chain.from_iterable(row))
        free=[i for i in range(n) if i not in used]
        high=range(n,n+extra)
        rest=high[len(free):]
        yield row+tuple(zip(free,high))+tuple(zip(rest[::2],rest[1::2]))


def compile_fault(clauses,*,perfect=False):
    clauses=tuple(map(tuple,clauses))
    if not clauses or any(not 1<=len(c)<=3 for c in clauses):
        raise ValueError("expected nonempty clauses of size at most three")
    literals=tuple(chain(*clauses))
    if any(type(l) is not int or l==0 for l in literals):
        raise ValueError("signed, nonzero, integer literal required")
    order=tuple(map(abs,literals))
    n=len(order)
    positions=defaultdict(list)
    for i,a in enumerate(order):
        positions[a].append(i)
    successor=[None]*n
    for group in positions.values():
        for i,j in pairwise(group+[group[0]]):
            successor[i]=j
    first,second,third=[],[],[]
    # Layout: clause flags, implication flags in pairs, then positive/negative rails.
    for i,l in enumerate(literals):
        left=n+2*i
        rail=3*n+2*i
        first.append((i,rail+(l<0)))
        second.extend(((left,rail+1),(left+1,3*n+2*successor[i])))
        third.extend(((left,left+1),(rail,rail+1)))
    target=[]
    for c in clauses:
        j=len(target)
        if len(c)>1:
            second.append((j,j+1))
        if len(c)>2:
            third.append((j+1,j+2))
        target.extend([0]*(len(c)-1)+[1])
    target.extend([0,1]*(2*n))
    layers=tuple(map(tuple,(first,second,third)))
    if perfect:
        layers=tuple(pad(layers,5*n,3*n))
        target.extend([1]*(3*n))
    program=Fault(layers,tuple(target))
    return Encoding(clauses,order,tuple(successor),program)
