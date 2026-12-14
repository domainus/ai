"""Count distinct successor paths or distinct terminal matrices at fixed depth."""

from fractions import Fraction
from functools import cache
from math import factorial

from .xor_law import EASY,bracket as crossing,cost,drops,interleave


HARD=(2,15,5,9)


@cache
def children(a):
    return tuple(dict.fromkeys(b for _,b in drops(a)))


@cache
def counts(a,paths):
    if paths:
        return (1,*(sum(counts(b,True)[i] for b in children(a)) for i in range(cost(a))))
    layer={a}
    out=[1]
    for _ in range(cost(a)):
        layer={b for u in layer for b in children(u)}
        out.append(len(layer))
    return tuple(out)


@cache
def success(a,greedy):
    if not cost(a):
        return Fraction(1)
    moves=children(a)
    if not moves:
        return Fraction(0)
    if greedy:
        best=max(len(children(b)) for b in moves)
        moves=[b for b in moves if len(children(b))==best]
    return sum(success(b,greedy) for b in moves)/len(moves)


def product(a,b):
    out=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            out[i+j]+=x*y
    return tuple(out)


def differences(paths):
    mul=interleave if paths else product
    a,b=counts(EASY,paths),counts(HARD,paths)
    good=counts(children(EASY)[1],paths)
    h=[counts(t,paths) for t in children(HARD)]
    dead=mul(a,h[0])
    others=[mul(good,b),*(mul(a,t) for t in h[1:4])]
    return [tuple(x-y for x,y in zip(dead,w,strict=True)) for w in others]


def first_escape(m,paths):
    if type(m) is not int or m<1:
        raise ValueError("positive number of copies")
    mul=interleave if paths else product
    common=(1,)
    for _ in range(m-1):
        common=mul(common,counts(EASY,paths))
    gaps=[mul(common,d) for d in differences(paths)]
    return next(i for i in range(1,4*m+9) if min(g[i] for g in gaps)<0)


def bracket(d,paths):
    vals=counts(EASY,paths)
    a=[Fraction(x,factorial(i) if paths else 1) for i,x in enumerate(vals)]
    if not all(y*y>=x*z for x,y,z in zip(a,a[1:],a[2:])):
        raise ArithmeticError("base not log concave")
    return crossing(d,vals,paths)


if __name__=="__main__":
    for paths in (False,True):
        print("distinct paths" if paths else "distinct matrices")
        for s in (EASY,HARD,*children(HARD)):
            print(s,counts(s,paths),success(s,False),success(s,True))
        for d in differences(paths):
            print(*map(float,bracket(d,paths)))
        print([first_escape(2**j,paths) for j in range(8)])
