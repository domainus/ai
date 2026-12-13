"""Finite information limits for adaptive INSERT tests on unknown pair constraints."""

from math import comb

from . import unique as u


def limits(n,k,horizon):
    """Pointwise upper counts for an arbitrary solver, in the uniform k stratum."""
    e=n*(n-1)//2
    if n<2 or not 0<=k<=e or horizon<2:
        raise ValueError("need columns, feasible number of constraints and two tests")
    total=comb(e,k)
    b=1<<(horizon-2)
    one=two=0
    for a in range(n+1):
        ok=comb(e-comb(a,2),k)
        one=max(one,min(2*b,ok)+min(2*b,total-ok))
        left=right=0
        for c in range(n+1):
            other=comb(e-comb(c,2),k)
            for shared in range(max(0,a+c-n),min(a,c)+1):
                both=comb(e-comb(a,2)-comb(c,2)+comb(shared,2),k)
                left=max(left,min(b,both)+min(b,ok-both))
                right=max(right,min(b,other-both)+min(b,total-ok-other+both))
        two=max(two,left+right)
    return dict(count=total,bit=min(4*b,total),first=one,second=two)


def cells(n,probes):
    """Remove contradicted edges, then redundant clauses from all actual responses."""
    decode=u.masks(n)
    allowed=(1<<len(u.pairs(n)))-1
    yes=[]
    for item in probes:
        bit,mask=divmod(int(item),1<<n)
        if bit==0:
            allowed&=~int(decode[mask])
        elif bit==1:
            yes.append(int(decode[mask]))
        else:
            raise ValueError("binary labels required")
    clauses=[]
    for q in sorted({m&allowed for m in yes},key=int.bit_count):
        if not q:
            raise ValueError("inconsistent transcript")
        if all(q&c!=c for c in clauses):
            clauses.append(q)
    return allowed,tuple(clauses)


def hits(pool,need,clauses):
    """Count hitting sets by the first included bit of a shortest clause."""
    size=pool.bit_count()
    if need<0 or need>size:
        return 0
    if not clauses:
        return comb(size,need)
    if need==0:
        return 0
    pivot=min((pool&c for c in clauses),key=int.bit_count)
    result=0
    while pivot:
        bit=pivot&-pivot
        pivot^=bit
        pool^=bit
        result+=hits(pool,need-1,tuple(c for c in clauses if not c&bit))
    return result


def versions(n,k,probes):
    allowed,positive=cells(n,probes)
    return hits(allowed,k,positive)


def conditional(n,k,probes,answer):
    """Conditional chance of exact recovery and that of a k-informed decoder."""
    allowed,positive=cells(n,probes)
    count=hits(allowed,k,positive)
    if count==0:
        raise ValueError("no consistent schema in stratum")
    a=int(answer)
    consistent=not a&~allowed and all(a&c for c in positive)
    return (int(consistent and a.bit_count()==k)/count,1/count)
