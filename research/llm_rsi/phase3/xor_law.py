"""Independent exact small-instance check of the cheapest compositional search control."""

from fractions import Fraction
from functools import cache
from math import comb,factorial


EASY=(1,5,3)
TRAP=(1,6,10,9)


def transpose(a):
    return tuple(sum(((x>>j)&1)<<i for i,x in enumerate(a)) for j in range(len(a)))


def rank(rows):
    pivots={}
    for r in rows:
        while r:
            p=r.bit_length()
            if p not in pivots:
                pivots[p]=r
                break
            r^=pivots[p]
    return len(pivots)


def length(a):
    """Recover pivot positions from ranks of all bottom-left rectangles."""
    n=len(a)
    order=[]
    for i in range(n-1,-1,-1):
        for j in range(1,n+1):
            mask=(1<<j)-1
            rows=[r&mask for r in a[i:]]
            if rank(rows)>rank(rows[1:]):
                order.append(j)
                break
    if sorted(order)!=list(range(1,n+1)):
        raise ValueError("singular")
    return sum(v<w for j,w in enumerate(order) for v in order[:j])


@cache
def cost(a):
    n=len(a)
    rev=tuple(int(f"{v:0{n}b}"[::-1],2) for v in a[::-1])
    return length(a)+length(rev)


def neighbors(a):
    for side,x in enumerate((a,transpose(a))):
        for i in range(len(a)):
            for j in (i-1,i+1):
                if 0<=j<len(a):
                    y=list(x)
                    y[i]^=x[j]
                    yield (side,i,j),transpose(y) if side else tuple(y)


@cache
def drops(a):
    return tuple((k,b) for k,b in neighbors(a) if cost(b)<cost(a))


@cache
def chance(a,z):
    """Weight each legal gate by z**(child options). None takes only maximum ties."""
    if not cost(a):
        return Fraction(1)
    if not drops(a):
        return Fraction(0)
    best=max(len(drops(b)) for _,b in drops(a))
    score=total=0
    for _,b in drops(a):
        n=len(drops(b))
        w=int(n==best) if z is None else z**n
        score+=w*chance(b,z)
        total+=w
    return score/total


def report(a):
    return [(k,len(drops(b)),str(chance(b,1)),str(chance(b,None))) for k,b in drops(a)]


@cache
def counts(a):
    """Number of ordered legal prefixes at each depth, including doomed prefixes."""
    return (1,*(sum(counts(b)[i] for _,b in drops(a)) for i in range(cost(a))))


def interleave(a,b):
    c=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            c[i+j]+=comb(i+j,i)*x*y
    return tuple(c)


def differences():
    """Dead trap gate minus the strongest easy gate and each good trap alternative."""
    a,b=counts(EASY),counts(TRAP)
    good=counts(drops(EASY)[1][1])
    t=[counts(v) for _,v in drops(TRAP)]
    dead=interleave(a,t[2])
    others=[interleave(good,b),*(interleave(a,t[j]) for j in (0,1,3))]
    return [tuple(x-y for x,y in zip(dead,w,strict=True)) for w in others]


def first_escape(m):
    if type(m) is not int or m<1:
        raise ValueError("positive number of copies")
    common=(1,)
    for _ in range(m-1):
        common=interleave(common,counts(EASY))
    gaps=[interleave(common,d) for d in differences()]
    return next(i for i in range(1,4*m+8) if min(g[i] for g in gaps)<0)


def bracket(d,base=None,paths=True):
    if [int(v>0) for v in d[1:]]!=sorted([int(v>0) for v in d[1:]],reverse=True):
        raise ArithmeticError("crossing signs")
    def terms(c,z):
        return [x*z**i/(factorial(i) if paths else 1) for i,x in enumerate(c)]
    lo,hi=Fraction(0),Fraction(2)
    if d[0] or d[1]<=0 or d[-1]>=0 or min(map(abs,d[1:]))==0:
        raise ArithmeticError("missing bracket")
    while sum(terms(d,hi))>=0:
        hi*=2
    for _ in range(52):
        mid=(lo+hi)/2
        if sum(terms(d,mid))>0:
            lo=mid
        else:
            hi=mid
    def mean(z):
        p=terms(counts(EASY) if base is None else base,z)
        return sum(i*x for i,x in enumerate(p))/sum(p)
    return mean(lo),mean(hi)


if __name__=="__main__":
    for target in EASY,TRAP:
        print(target,cost(target),report(target))
        print("uniform",chance(target,1),"greedy",chance(target,None))
    for d in differences():
        print(d,*map(float,bracket(d)))
    for m in (1,2,4,8,16,32,64,128):
        print(m,first_escape(m))
