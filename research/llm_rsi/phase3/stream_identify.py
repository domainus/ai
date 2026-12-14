"""Optimal fixed tests and adaptive probes for one instrumented flow stage."""

from functools import cache
from itertools import pairwise, product
from math import ceil, log

from . import stream_peel as p


def outcomes(code, word):
    q=0
    out=[]
    for i in word:
        q,y=p.transition(code[i],q)
        out.append(y)
    return tuple(out)


def trails(k):
    """Partition K_k at an Euler tour's visits to a dummy vertex."""
    n=k+(k%2==0)
    edges=[bytearray([1])*n for _ in range(n)]
    for i in range(n):
        edges[i][i]=0
    cursor=[0]*n
    path=[n-1]
    tour=[]
    while path:
        i=path[-1]
        j=edges[i].find(b"\x01",cursor[i])
        if j!=-1:
            cursor[i]=j+1
            edges[i][j]=edges[j][i]=0
            path.append(j)
        else:
            tour.append(path.pop())
    cuts=[i for i,x in enumerate(tour) if x==k]
    if not cuts:
        return [tour]
    return [tour[i+1:j] for i,j in pairwise(cuts)]


def expand(path):
    word=[path[0]]
    for i,j in pairwise(path):
        word.extend((j,i,j))
    return tuple(word)


@cache
def fixed(k):
    if k<2:
        raise ValueError("two distinct anchors required")
    if k==2:
        return ((0,),)
    if k==3:
        return ((0,), (1,0,1,2,0,2,1,0))
    paths=trails(k)
    starts={path[0] for path in paths}
    words=[]
    for path in paths:
        start=0
        for j in range(1,len(path)-1):
            if len(starts)<k-1 and path[j] not in starts:
                starts.add(path[j])
                words.append(expand(path[start:j+1]))
                start=j
        words.append(expand(path[start:]))
    return tuple(words)


@cache
def master(k):
    if k<2:
        raise ValueError("two distinct anchors required")
    return tuple(x for path in trails(k) for x in expand(path))


def letters():
    for c in p.ROLES:
        gate=tuple(p.transition(c,q)[1] for q in range(2))
        change=(c in p.UP,c in p.DOWN)
        yield (gate,change),c


LETTER=dict(letters())
FLIP=str.maketrans("ISRHABLCD","IRSLBAHDC")


def inspect(k,words,replies):
    """Recover the instruction set up to reversing the latch polarity."""
    middle=[bytearray([2])*k for _ in range(k)]
    for i in range(k):
        middle[i][i]=0
    miss=[bytearray(k) for _ in range(k)]
    for w,r in zip(words,replies,strict=True):
        if len(w)!=len(r):
            raise ValueError("reply size")
        for t in range(2,len(w)):
            x,y=w[t-2:t]
            if x==w[t] and x!=y:
                middle[x][y]=r[t-1]
                miss[x][y]=not r[t]
    if any(2 in row for row in middle):
        raise ValueError('incomplete triple coverage')
    conditional=bytes(map(any,miss))
    cols={bytes(c):x for x,c in enumerate(zip(*miss)) if conditional[x]}
    for col,a in cols.items():
        b=cols.get(bytes(x^y for x,y in zip(col,conditional)))
        if b is not None and a!=b:
            return "".join("A" if j==a else "B" if j==b else
                LETTER[(middle[b][j],middle[a][j]),(miss[b][j],miss[a][j])]
                for j in range(k))
    raise ValueError("no opposite anchors")


def orient(code,port,passed):
    if code[port] not in p.ON+p.OFF:
        raise ValueError("unconditional first event")
    return code if passed==(code[port] in p.OFF) else code.translate(FLIP)


def identify(k,ask,*,adaptive=False):
    if k<=3:
        words=fixed(k)
        got=[tuple(ask(w)) for w in words]
        return next(c for c in legal(k) if all(outcomes(c,w)==r
                    for w,r in zip(words,got)))
    if adaptive:
        w=master(k)
        code=inspect(k,[w],[ask(w)])
        j=code.index("A")
        return orient(code,j,ask((j,))[0])
    words=fixed(k)
    replies=[ask(w) for w in words]
    code=inspect(k,words,replies)
    return next(orient(code,w[0],r[0]) for w,r in zip(words,replies)
                if code[w[0]] in p.ON+p.OFF)


def legal(k):
    for a in product(p.ROLES,repeat=k):
        if "A" in a and "B" in a:
            yield "".join(a)


def finish(k,ask,a):
    """Two more tapes given an unpolarized anchor a."""
    rest=[i for i in range(k) if i!=a]
    high=ask((a,)+tuple(t for i in rest for t in (i,i,a)))
    j=next(j for j in range(k-1) if not high[3*j+1] and high[3*j+2])
    b=rest[j]
    other=[i for i in rest if i!=b]
    low=ask((b,)+tuple(t for i in other for t in (i,b)))
    role=[""]*k
    role[a],role[b]="A","B"
    lo=iter(low[1:])
    for j,x in enumerate(rest):
        if x!=b:
            gate=(next(lo),high[3*j+1])
            write=(not next(lo),not high[3*j+3])
            role[x]=LETTER[gate,write]
    return orient("".join(role),a,high[0])


def private(k,ask,rng,*,bounded=True):
    """At most three resets, or pay for more resets to reduce expected length."""
    if k<2:
        raise ValueError("two distinct anchors required")
    m=ceil(k*log(k)) if bounded else k
    while True:
        trial=[rng.randrange(k) for _ in range(m)]
        steps=iter(ask(tuple(i for i in trial for _ in range(2))))
        for i in trial:
            if (next(steps),next(steps))==(False,True):
                return finish(k,ask,i)
        if bounded:
            return identify(k,ask,adaptive=True)


def two_batches(k,ask):
    """Spend more resets for a deterministic linear command cap."""
    if k<2:
        raise ValueError("two distinct anchors required")
    first=[ask((i,i)) for i in range(k)]
    a=next(i for i,r in enumerate(first) if tuple(r)==(False,True))
    rest=[i for i in range(k) if i!=a]
    up=[ask((i,a))[1] for i in rest]
    high=ask((a,)+tuple(t for i in rest for t in (i,a)))
    code=["A"]*k
    for j,i in enumerate(rest):
        code[i]=LETTER[(first[i][0],high[2*j+1]),(up[j],not high[2*j+2])]
    return "".join(code)
