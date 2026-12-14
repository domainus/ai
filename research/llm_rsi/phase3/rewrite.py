"""Universally checked simplification of binary linear circuits on a line."""

from collections import Counter
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .domain import HERE

# Each pair gives two new registers as masks of the two old ones.
GATES={"a":(3,2),"b":(1,3),"c":(2,1),"d":(2,3),"e":(3,1)}
PAD=255


def alphabet(g):
    if not 2<=len(g)<=5 or len(set(g))!=len(g) or not set(g)<=GATES.keys():
        raise ValueError("distinct nonidentity gates")
    return len(g)


def matrix(word,n,g):
    m=alphabet(g)
    rows=[1<<i for i in range(n)]
    for z in word:
        i,k=divmod(int(z),m)
        if not 0<=i<n-1:
            raise ValueError("gate outside circuit")
        q=(0,rows[i],rows[i+1],rows[i]^rows[i+1])
        s,t=GATES[g[k]]
        rows[i],rows[i+1]=q[s],q[t]
    return tuple(rows)


def order(w):
    return len(w),w


def orient(u,v,m):
    if u==v:
        return None
    if order(u)<order(v):
        u,v=v,u
    offset=m*(min(u)//m)
    if v and (min(v)<offset or max(v)//m>max(u)//m):
        return None
    return bytes(i-offset for i in u),bytes(i-offset for i in v)


@lru_cache(100000)
def check(g,rule):
    m=alphabet(g)
    u,v=rule
    if type(u) is not bytes or type(v) is not bytes:
        raise ValueError("expected byte strings")
    if not u or orient(u,v,m)!=rule or len(u)>=PAD or max(u)>=31*m:
        raise ValueError("orientation or support")
    n=2+max(u)//m
    if matrix(u,n,g)!=matrix(v,n,g):
        raise ValueError("invalid circuit equation")


@lru_cache(None)
def basis(g,n=3):
    """Shortest then lexicographically first words. Emit only minimal obstructions."""
    if not 2<=n<=4:
        raise ValueError("table width")
    m=alphabet(g)
    seen={matrix(b"",n,g):b""}
    normal={b""}
    rules=set()
    queue=[b""]
    for w in queue:
        for i in range(m*(n-1)):
            u=w+bytes([i])
            if u[1:] not in normal:
                continue
            z=matrix(u,n,g)
            if z in seen:
                r=orient(u,seen[z],m)
                if r is None:
                    raise ValueError("canonical word needs a gate outside the input span")
                rules.add(r)
            else:
                queue.append(u)
                normal.add(u)
                seen[z]=u
    return tuple(sorted(rules)),tuple(queue)


@lru_cache(None)
def initial(g,n):
    """Include distant commutations, up to the actual circuit width."""
    m=alphabet(g)
    if not 3<=n<=32:
        raise ValueError("wire count")
    far=[(bytes([i,j]),bytes([j,i])) for i in range(2*m,(n-1)*m) for j in range(m)]
    return basis(g)[0]+tuple(far)


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as folder:
        file=Path(folder)/"rewrite.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared",
                        str(HERE/"rewrite.cpp"),"-o",str(file)],check=True)
        fn=ct.CDLL(str(file)).normalize
    a=np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
    i=ct.c_int
    counts=np.ctypeslib.ndpointer(np.int64,flags="C_CONTIGUOUS")
    fn.argtypes=[i,i,i,a,i,i,a,counts,i,i,counts]
    fn.restype=i
    return fn


def pack(words):
    return np.array(words,dtype=f"S{max(1,max(map(len,words)))}").view(np.uint8).reshape(len(words),-1)


def reduce(g,rules,words):
    out,hits,_,_=profile(g,rules,words,())
    return out,hits


def profile(g,rules,words,options,replay=False):
    """Run with rules. Count also the matches each option could win alone.
    Optionally measure the exact total savings of each single addition.
    """
    m=alphabet(g)
    active=len(rules)
    rules=tuple(rules)+tuple(options)
    if not words or not rules or len({u for u,v in rules})!=len(rules):
        raise ValueError("nonempty words and unique rules")
    for rule in rules:
        check(g,rule)
    if any(type(w) is not bytes for w in words):
        raise ValueError("expected byte strings")
    table=pack([bytes([len(w)])+w for rule in rules for w in rule])
    width=max(1,max(map(len,words)))
    if width>4096 or len(words)*width>=2**31:
        raise ValueError("batch size")
    out=pack([w.ljust(width,b"\xff") for w in words])
    if ((out>=m*31)&(out!=PAD)).any() or any(PAD in w for w in words):
        raise ValueError("gate")
    hits=np.zeros(len(rules),np.int64)
    gain=np.zeros(len(options)+1,np.int64)
    if native()(m,len(rules),table.shape[1],table,len(words),width,out,hits,active,bool(replay),gain):
        raise ArithmeticError("rewrite limit")
    return [row.tobytes().rstrip(b"\xff") for row in out],hits,gain[:-1],int(gain[-1])


def conflicts(g,rules,n=5,limit=10,*,origins=None):
    """Two overlapping legal reductions of a common word, before simplifying either."""
    m=alphabet(g)
    by_prefix={}
    for u,v in rules:
        if max(u)//m>=n-1:
            continue
        for i in range(1,len(u)):
            by_prefix.setdefault((i,u[0]%m),[]).append((u,v))
    counts=Counter()
    for a,r in rules:
        if max(a)//m>=n-1:
            continue
        for i in range(1,len(a)):
            for b,s in by_prefix.get((i,a[-i]%m),()):
                d=a[-i]-b[0]
                if len(a)+len(b)-i>limit or max(max(a),max(b)+d)-min(0,d)>=(n-1)*m:
                    continue
                if any(a[j-i]!=b[j]+d for j in range(1,i)):
                    continue
                # Translate before forming the byte strings, including negative shifts.
                left=max(0,-d)
                right=max(0,d)
                u=bytes(j+left for j in r)+bytes(j+right for j in b[i:])
                v=bytes(j+left for j in a[:-i])+bytes(j+right for j in s)
                if u!=v:
                    offset=(min(u+v)//m)*m
                    item=tuple(sorted((bytes(j-offset for j in w) for w in (u,v)),key=order))
                    counts[item]+=1
                    if origins is not None:
                        length=len(a)+len(b)-i
                        origins[item]=min(length,origins.get(item,length))
    return counts


def finish(g,rules,pairs):
    """Relate the two results, then independently check each distinct oriented conclusion."""
    if not pairs:
        return []
    normal,_=reduce(g,rules,[w for pair in pairs for w in pair])
    out=[orient(a,b,len(g)) for a,b in zip(normal[::2],normal[1::2])]
    for r in set(out)-{None}:
        check(g,r)
    return out
