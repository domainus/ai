"""Carry a binary addition through a sequence of irreducible words."""

from itertools import product
from functools import lru_cache

from . import rewrite as r

# b on boundary 1 moves to b on boundary 2. Each moves one wire.
CARRY=3
TILES=tuple((bytes(map(int,u)),bytes(map(int,v))) for u,v in (
    ("3420453","2453205"),("3531204","2453105"),
    ("3532014","2045315"),("3542014","2420315")))


def shift(word,j):
    return bytes(x+2*j for x in word)


def factor(symbols):
    if not symbols or any(type(i) is not int or not 0<=i<len(TILES) for i in symbols):
        raise ValueError("expected a nonempty word over four tiles")
    lhs=b"".join(shift(TILES[i][0][1:],j) for j,i in enumerate(symbols))
    rhs=b"".join(shift(TILES[i][1][:-1],j) for j,i in enumerate(symbols))
    return lhs,rhs


@lru_cache(None)
def code(width):
    if type(width) is not int or not 1<=width<=5:
        raise ValueError("use one to five tiles per rule for executable checks")
    rules=[]
    for symbols in product(range(len(TILES)),repeat=width):
        lhs,rhs=factor(symbols)
        pair=bytes([CARRY])+lhs,rhs+bytes([CARRY+2*width])
        r.check("ab",pair)
        rules.append(pair)
    return tuple(rules)


def case(width,sequence,*,reward=True):
    """Input and expected output with all the selected rules enabled."""
    rules=code(width)
    if not sequence or any(type(i) is not int or not 0<=i<len(rules) for i in sequence):
        raise ValueError("bad rule indices")
    n=width*len(sequence)+3
    if n>32:
        raise ValueError("outside native wire limit")
    lhs=bytes([CARRY])+b"".join(shift(rules[t][0][1:],j*width) for j,t in enumerate(sequence))
    rhs=b"".join(shift(rules[t][1][:-1],j*width) for j,t in enumerate(sequence))
    if reward:
        return n,lhs+bytes([CARRY+2*(n-3)]),rhs
    return n,lhs+lhs[-1:],rhs+bytes([CARRY+2*(n-3)])+lhs[-1:]


def compatibility():
    """Complete finite premise for concatenation, checked without the native reducer."""
    starter=r.initial("ab",5)
    exact=dict(r.basis("ab",4)[0])
    if max(len(u) for u,v in starter)!=7 or dict(starter)[bytes([1,1])]!=b"":
        raise ValueError("unexpected mandatory rules")
    for u,v in TILES:
        if exact[u]!=v or u[0]!=3 or v[-1]!=5 or len(u)!=len(v) or len(u)!=7:
            raise ValueError("not a primitive")
    forbidden=[shift(u,j) for u,v in starter+TILES for j in range(4-max(u)//2)]
    examples=set()
    for (u,v),(x,y) in product(TILES,repeat=2):
        a,b=u[1:],v[:-1]
        c,d=shift(x[1:],1),shift(y[:-1],1)
        examples.update([a+c,b+d,b+bytes([5])+c[:-1],a+bytes([5]),v,v+a[-1:]])
    for word in examples:
        if any(u in word for u in forbidden):
            raise ValueError("unplanned redex")
    return len(examples)
