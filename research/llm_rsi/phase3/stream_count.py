"""Explicit strong controls for packed event counters."""

from . import stream_word as w


def counter(h,read="overflow"):
    if type(h) is not int or h<1:
        raise ValueError("positive capacity")
    def step(q,a):
        r=min(h,max(0,q+(a&1)-(a>>1)))
        return r,{"overflow":a==1 and q==h,"underflow":a==2 and q==0,
                  "full":r==h,"prior":q==h,"empty":r==0}[read]
    return w.build(0,step)


def roundtrip(h):
    """Overflow bits. Simultaneous requests cancel, low bits arrive first."""
    if type(h) is not int or h<1:
        raise ValueError("positive capacity")
    u,v=("&","X",("~","Y")),("&","Y",("~","X"))
    for i in range(h):
        d=("-",v,u)
        u,v=("&",u,("~",d)),("&",v,d)
    return u


def counts(t,m):
    """Reachable internal states over each target state, rejecting conflicts."""
    queue=[(0,0)]
    seen={0:0}
    out=[0]*len(m.table)
    for i,q in queue:
        out[q]+=1
        for left,right in zip(t.table[i],m.table[q],strict=True):
            j,y=divmod(left,2)
            r,z=divmod(right,2)
            if y!=z or seen.get(j,r)!=r:
                raise ValueError("bad projection")
            if j not in seen:
                seen[j]=r
                queue.append((j,r))
    return out


def local():
    """One borrow cell. Prove the invariant by enumerating six rows."""
    rows=[]
    for b in (0,1):
        for u,v in ((0,0),(0,1),(1,0)):
            d=v-u-b
            a=(d<0)
            p=u&~d
            q=v&d
            if (p!=u*b or q!=v*(1-b) or p*q or
                    a-b!=u-v-p+q):
                raise ArithmeticError("invalid counter step")
            rows.append([b,u,v,int(a),p,q])
    return rows


def census():
    import json
    from math import comb
    from .domain import HERE

    out={"local":local(),"sizes":{}}
    for h in range(1,13):
        term=roundtrip(h)
        m=w.compile_word(term)
        spec=counter(h)
        got=counts(m,spec)
        price=w.measure(term)
        if (got!=[comb(h,k) for k in range(h+1)] or price!=(4*h+3,h,h)
                or w.inertia(spec)!=h or w.witness(m,spec) is not None):
            raise ArithmeticError("failed counter")
        out["sizes"][h]=dict(fibres=got,program=price)
    with (HERE/"stream-count.json").open("x") as f:
        print(json.dumps(out,sort_keys=True),file=f)


if __name__=="__main__":
    census()
