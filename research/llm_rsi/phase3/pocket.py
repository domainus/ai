"""L-tetromino boards and independent checks of portable local impossibility proofs."""

from functools import cache
from random import Random

from .domain import seed


def transforms(x,y):
    return ((x,y),(-x,y),(x,-y),(-x,-y),(y,x),(-y,x),(y,-x),(-y,-x))


def rooted():
    cells=((0,0),(0,1),(1,1),(2,1))
    return sorted({tuple(sorted(t)) for i,j in cells
                   for t in zip(*(transforms(x-i,y-j) for x,y in cells))})


FORMS=rooted()
ALL=(1<<32)-1
REMAP=[[FORMS.index(tuple(sorted(transforms(x,y)[s] for x,y in form)))
        for form in FORMS] for s in range(8)]
CAP=8


@cache
def image(s,a):
    return sum(1<<j for i,j in enumerate(REMAP[s]) if (a>>i)&1)


def variants(proof):
    return {tuple(sorted((*transforms(x,y)[s],image(s,a)) for x,y,a in proof))
            for s in range(8)}


def canonical(proof):
    return min(variants(proof))


def bit_ids(m):
    if m<0:
        raise ValueError("negative mask")
    while m:
        yield (m&-m).bit_length()-1
        m &= m-1


def tile(x,y,i):
    return frozenset((x+u,y+v) for u,v in FORMS[i])


def check(proof):
    """No disjoint choices jointly cover all marked cells, even ignoring the board."""
    if not 1<=len(proof)<=CAP or len({(x,y) for x,y,_ in proof})!=len(proof):
        return False
    if any(any(type(u) is not int for u in t) for t in proof):
        return False
    if any(not (-15<=x<=15 and -15<=y<=15 and 0<=mask<=ALL)
           for x,y,mask in proof):
        return False
    if not any(x==y==0 for x,y,a in proof):
        return False
    # A single placement can cover multiple marks. All must permit it.
    options={(x,y):{tile(x,y,i) for i in bit_ids(a)} for x,y,a in proof}
    def visit(left,used):
        if not left:
            return True
        root=min(left,key=lambda c:len(options[c]))
        for t in options[root]:
            if not used.isdisjoint(t):
                continue
            if all(t in options[c] for c in t&left) and visit(left-t,used|t):
                return True
        return False
    return not visit(set(options),set())


def placements(free,x,y):
    return sum(1<<i for i in range(32) if tile(x,y,i)<=free)


def replay(free,word):
    left=set(free)
    for action in word:
        if not 0<=action<8192 or int(action)!=action:
            return False
        p,i=divmod(int(action),32)
        t=tile(p%16,p//16,i)
        if not t<=left:
            return False
        left-=t
    return not left


def cells(w,h):
    return [(x,y) for y in range(h) for x in range(w)]


def board(key,w,h,count):
    """Uniform conditional on two coloring tests. Count tiles, not free cells."""
    if not (1<=w<=15 and 1<=h<=16 and 0<4*count<=w*h):
        raise ValueError("board dimensions")
    colors=[[p for p in cells(w,h) if sum(p)%2==b] for b in (0,1)]
    rng=Random(seed("L",key,w,h,count))
    for _ in range(128):
        free=set(rng.sample(colors[0],2*count)+rng.sample(colors[1],2*count))
        if (sum(y for _,y in free)-count)%2==0:
            return free
    raise ValueError("unattainable coloring or excessive rejections")
