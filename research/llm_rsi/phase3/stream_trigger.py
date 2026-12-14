"""Public interface to a packed flow controller, and small exact references."""

from collections import deque

from . import stream_peel as p


def execute(codes,tape):
    words=[0]*len(codes[0])
    for i,x in enumerate(tape):
        if not 0<=x<len(words):
            raise ValueError("invalid port")
        words[x]|=1<<i
    for code in codes:
        words=p.packed(code,words)
    return tuple(words)


def first(codes,tape):
    words=execute(codes,tape)
    all_=sum(words)
    if not all_:
        return None
    low=all_&-all_
    return next(i for i,x in enumerate(words) if x&low)


def masks(codes):
    out=[]
    for col in zip(*codes,strict=True):
        up=down=on=off=0
        for i,c in enumerate(col):
            up|=(c in p.UP)<<i
            down|=(c in p.DOWN)<<i
            on|=(c in p.ON)<<i
            off|=(c in p.OFF)<<i
        out.append((up,down,on,off))
    return out


def advance(q,mask):
    u,v,s,r=mask
    stop=(s&~q)|(r&q)
    active=2*(stop&-stop)-1
    return ((q|(u&active))&~(v&active)),not stop


def shortest(codes,goal,*,limit=262144):
    ports=masks(codes)
    prev={0:None}
    todo=deque([0])
    while todo:
        q=todo.popleft()
        for i,m in enumerate(ports):
            t,passed=advance(q,m)
            if passed:
                if i!=goal:
                    continue
                rev=[i]
                while prev[q] is not None:
                    q,x=prev[q]
                    rev.append(x)
                return tuple(reversed(rev)),len(prev)
            if t not in prev:
                if len(prev)>=limit:
                    raise OverflowError("state limit")
                prev[t]=q,i
                todo.append(t)
    raise ArithmeticError("unreachable")


def lift(code,word):
    """Silently prepare a stage, preserving every requested output."""
    p.check(code)
    q=0
    for x in word:
        if not 0<=x<len(code):
            raise ValueError("invalid port")
        if not p.transition(code[x],q)[1]:
            yield code.index("B" if q else "A")
            q=1-q
        q,_=p.transition(code[x],q)
        yield x


def compile_word(codes,word):
    for code in reversed(codes):
        word=lift(code,word)
    return word


def wheel(r,h):
    """Worst inverse length for r data ports plus one common clear."""
    if r<1 or h<1:
        raise ValueError("size")
    return ["D"*i+"A"+"D"*(r-i-1)+"B" for i in
            (j%r for j in reversed(range(h)))]


def length(r,h):
    if r<1 or h<0:
        raise ValueError("size")
    before=[0]*r
    size=1
    for j in range(h):
        size,before[j%r]=2*size-before[j%r],size
    return size
