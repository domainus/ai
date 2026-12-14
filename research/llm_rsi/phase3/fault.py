"""A single missing comparison can express the inverse of any comparator prefix."""

from dataclasses import dataclass
from itertools import chain

from .comparator import Network,bits


def execute(q,gates):
    x=list(q)
    for i,j in gates:
        if x[i]>x[j]:
            x[i],x[j]=x[j],x[i]
    return tuple(x)


def _merge(row):
    if len(row)==2:
        yield tuple(row)
        return
    yield from _merge(row[::2])
    yield from _merge(row[1::2])
    yield from zip(row[1::2],row[2::2])


def _sort(row):
    if len(row)>1:
        m=len(row)//2
        yield from _sort(row[:m])
        yield from _sort(row[m:])
        yield from _merge(row)


def sort_gates(wires):
    """Odd-even merges. Omitted high wires carry permanent ones."""
    n=len(wires)
    for i,j in _sort(range(1<<max(0,n-1).bit_length())):
        if j<n:
            yield wires[i],wires[j]


def reduce_to(wires,*,maximum):
    """Leave the minimum at the left end or the maximum at the right."""
    if maximum:
        wires=wires[::-1]
    while len(wires)>1:
        for i,j in zip(wires[::2],wires[1::2]):
            yield (j,i) if maximum else (i,j)
        wires=wires[::2]


def suffix(y,*,complete=False):
    """An ascending sorting circuit with one binary failure pattern y."""
    n=len(y)
    bits(y,n)
    a=[i for i,v in enumerate(y) if v]
    b=[i for i,v in enumerate(y) if not v]
    if not a or not b or a[0]>b[-1]:
        raise ValueError("an ascending comparison cannot spoil a sorted pattern")
    yield from reduce_to(a,maximum=False)
    yield from reduce_to(b,maximum=True)
    yield from sort_gates([i for i in range(n) if i not in (a[0],b[-1])])
    yield from sort_gates(range(len(b)))
    yield from sort_gates(range(len(b),n))
    if complete:
        yield len(b)-1,len(b)


@dataclass(frozen=True)
class Fault:
    layers: tuple
    target: tuple

    def __post_init__(self):
        n=len(self.target)
        bits(self.target,n)
        if self.target==tuple(sorted(self.target)):
            raise ValueError("target must contain an inversion")
        for row in self.layers:
            if not all(0<=i<j<n for i,j in row) or len(set(chain(*row)))!=2*len(row):
                raise ValueError("not a matching of ascending gates")

    @property
    def n(self):
        return len(self.target)

    def prefix(self,x):
        return execute(bits(x,self.n),chain.from_iterable(self.layers))

    def reject(self,x):
        return self.prefix(x)==self.target

    def run(self,x,*,complete=False):
        return execute(self.prefix(x),suffix(self.target,complete=complete))

    def confirms(self,x):
        out=self.run(x)
        return any(a>b for a,b in zip(out,out[1:]))

    def as_network(self):
        """Permute each perfect layer into adjacent pairs for the inverse solver."""
        labels=list(range(self.n))
        rows=[]
        for matching in self.layers:
            if 2*len(matching)!=self.n:
                raise ValueError("need perfect matchings")
            places={k:j for j,k in enumerate(labels)}
            labels=list(chain(*matching))
            rows.append(tuple(places[k] for k in labels))
        return Network(tuple(rows),tuple(self.target[k] for k in labels))
