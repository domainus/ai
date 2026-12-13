"""Differential SQL tests. Exact laws for independent, uniform report subsets."""

from dataclasses import dataclass
from math import comb
from operator import index

import numpy as np


def scan(word,order,submit):
    """Each move buys one score. Keep strict gains and certify either strict direction."""
    b,n=word.shape
    rows=np.arange(b)
    if (word.dtype!=bool or order.shape!=word.shape or order.dtype.kind not in "iu"
            or not np.all(np.sort(order,axis=1)==np.arange(n))):
        raise ValueError("one permutation per word")
    value=word.copy()
    known=np.zeros_like(word)
    score=submit(value)
    for col in order.T:
        value[rows,col]^=True
        trial=submit(value)
        known[rows,col]=trial!=score
        value[rows,col]^=trial<=score
        score=np.maximum(score,trial)
    return value,known,score


def C(n,k):
    return comb(n,k) if 0<=k<=n else 0


def _sizes(n,k,m,e):
    n,k,m,e=map(index,(n,k,m,e))
    if not 1<=k<=n or not 0<=e<=n or not 0<=m<C(n,k):
        raise ValueError("need at least one untested report")
    return n,k,m,e


@dataclass(frozen=True)
class Counts:
    residual: tuple
    covered: int
    unseen: int


def terminal(n,k,m,e):
    """Exact residual counts. Sum distinct certified fields and unused passing reports."""
    n,k,m,e=_sizes(n,k,m,e)
    h=n-e
    def full(base):
        # Row r counts complete recovery on base correct and r incorrect fields.
        if base<0:
            return [[0]*(m+1) for _ in range(e+1)]
        rows=[]
        for r in range(e+1):
            total=C(base+r,k)
            values=[C(total,t) for t in range(m+1)]
            for j in range(r):
                s=r-j
                blocked=total-C(base+j,k)-s*C(base+j,k-1)
                rest=[C(blocked,t) for t in range(m+1)]
                for t,count in enumerate(rows[j]):
                    if not count:
                        continue
                    a=C(r,j)*count
                    for u in range(min(m-t,blocked)+1):
                        values[t+u]-=a*rest[u]
            if min(values)<0:
                raise ArithmeticError("negative count")
            rows.append(values)
        return rows

    a=full(h)
    omit=full(h-1)
    residual=[0]*(e+1)
    covered=unseen=0
    for s in range(e+1):
        possible=C(n-s,k)
        blocked=C(n,k)-possible-s*C(n-s,k-1)
        for t in range(m+1):
            f=C(e,s)*C(blocked,m-t)
            g=a[e-s][t]
            residual[s]+=f*g
            unseen+=f*g*(possible-t)
            covered+=f*((n-s)*g-h*omit[e-s][t])
    if sum(residual)!=C(C(n,k),m):
        raise ArithmeticError("partition")
    return Counts(tuple(residual),covered,unseen)


def _exclude(vec,c):
    """Return coefficients through degree m after multiplication by (1+z)^(-c)."""
    if c==0:
        return vec.copy()
    a=[1]
    for j in range(1,len(vec)):
        a.append(-a[-1]*(c+j-1)//j)
    return [sum(vec[i]*a[j-i] for i in range(j+1)) for j in range(len(vec))]


def _mark(vec,c):
    """Multiply by c*z/(1+z)."""
    marked=[0]
    for a in vec[:-1]:
        marked.append(c*a-marked[-1])
    return marked


@dataclass(frozen=True)
class Once:
    residual: tuple
    correct_at: tuple
    unseen: int
    n: int

    def covered(self,wrong):
        """Sum certified fields over all report collections, given ordered error flags."""
        if len(wrong)!=self.n:
            raise ValueError("field count")
        h=total=0
        e=len(self.residual)-1
        for flag in wrong:
            if flag:
                if h==e:
                    raise ValueError("error count")
                h+=1
            else:
                total+=self.correct_at[h]
        if h!=e:
            raise ValueError("error count")
        return total+sum((e-s)*cnt for s,cnt in enumerate(self.residual))


def once(n,k,m,e):
    """One scan. Row r after i wrong visits has made r successful corrections."""
    n,k,m,e=_sizes(n,k,m,e)
    h=n-e
    total=C(n,k)
    base=[C(total,t) for t in range(m+1)]
    # Joint event counts, tagged uncovered correct field, total sampled passing reports.
    states=[(base,_exclude(base,C(h-1,k-1)),_mark(base,C(h,k)))]
    correct_at=[]
    for i in range(e+1):
        correct_at.append(base[m]-sum(row[m] for _,row,_ in states) if h else 0)
        if i==e:
            break
        nxt=[[[0]*(m+1) for _ in range(3)] for _ in range(i+2)]
        for r,(count,unknown,passed) in enumerate(states):
            c=C(h+r,k-1)
            d=C(h+r-1,k-2) if h else 0
            fail=[_exclude(vec,c) for vec in (count,unknown,passed)]
            not_tagged=_exclude(unknown,d)
            any_pass=[u+v for u,v in zip(passed,_mark(count,c),strict=True)]
            for l,vec in enumerate((count,not_tagged,any_pass)):
                for t,v in enumerate(vec):
                    nxt[r][l][t]+=fail[l][t]
                    nxt[r+1][l][t]+=v-fail[l][t]
        states=nxt
    residual=tuple(state[0][m] for state in reversed(states))
    unseen=sum(C(h+r,k)*count[m]-passed[m] for r,(count,_,passed) in enumerate(states))
    if sum(residual)!=base[m] or min(residual)<0 or sorted(correct_at)!=correct_at:
        raise ArithmeticError("inconsistent count")
    return Once(residual,tuple(correct_at),unseen,n)
