"""A four-query inconsistency certificate and search by perimeter sums."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Cell:
    i: int
    j: int
    defect: Fraction
    queries: int
    steps: int


def find(m,n,read,*,unit=False):
    """read(axis,i,j) is the score along an outgoing edge, 0 for path A.

    Both paths cover the same rows. Thus the two far boundaries vanish.
    If unit=True we know A's near boundary is one, and use only that B's
    is at most one. No need to query either near boundary until the end.
    """
    if min(m,n)<1 or (unit and m<=n):
        raise ValueError("invalid perimeter")
    queries=steps=0
    def ask(axis,i,j):
        nonlocal queries
        queries+=1
        v=read(axis,i,j)
        if not 0<=v<=1:
            raise ValueError("bad value")
        return Fraction(v)

    # Total = top + right - left - bottom. The unqueried left
    # side starts at an upper bound so every total is a lower bound.
    top=[1]*m if unit else [ask(0,i,0) for i in range(m)]
    left=[1]*n if unit else [ask(1,0,j) for j in range(n)]
    bottom,right=[0]*m,[0]*n
    total=sum(top)-sum(left)
    if total<=0:
        return None
    i=j=0
    while m*n>1:
        steps+=1
        if m>=n:
            h=m//2
            cut=[ask(1,i+h,j+t) for t in range(n)]
            first=sum(top[:h])-sum(bottom[:h])+sum(cut)-sum(left)
            if first*(m-h)>=(total-first)*h:
                top,bottom,right=top[:h],bottom[:h],cut
                total=first
                m=h
            else:
                top,bottom,left=top[h:],bottom[h:],cut
                total-=first
                m-=h
                i+=h
        else:
            h=n//2
            cut=[ask(0,i+t,j+h) for t in range(m)]
            first=sum(top)-sum(cut)+sum(right[:h])-sum(left[:h])
            if first*(n-h)>=(total-first)*h:
                left,right,bottom=left[:h],right[:h],cut
                total=first
                n=h
            else:
                left,right,top=left[h:],right[h:],cut
                total-=first
                n-=h
                j+=h
    if unit and i==0:
        total+=1-ask(1,i,j)
    if total<=0:
        raise ArithmeticError("lost violation")
    return Cell(i,j,Fraction(total),queries,steps)
