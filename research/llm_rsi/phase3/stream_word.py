"""Straight-line unsigned word programs and an all-width equivalence checker."""

from collections import deque
from dataclasses import dataclass
from itertools import product

# Inputs are packed from low to high. T denotes all ones, not integer one.
BASE = "XYFT"
BINARY = "&|^+-"
UNARY = "~<"
MEMORY = "+-<"


def nodes(term):
    """Common subexpressions share one instruction."""
    index={}
    refs={}
    code=[]

    stack=[term]
    while stack:
        t=stack[-1]
        if id(t) in refs:
            stack.pop()
            continue
        if isinstance(t,str) and len(t)==1 and t in BASE:
            row=(t,0,0)
        elif (isinstance(t,tuple) and len(t) in (2,3) and isinstance(t[0],str)
              and len(t[0])==1 and t[0] in (UNARY if len(t)==2 else BINARY)):
            if id(t[1]) not in refs:
                stack.append(t[1])
                continue
            if id(t[-1]) not in refs:
                stack.append(t[-1])
                continue
            row=(t[0],refs[id(t[1])],refs[id(t[-1])])
        else:
            raise ValueError("unknown instruction")
        if row not in index:
            index[row]=len(code)
            code.append(row)
        refs[id(t)]=index[row]
        stack.pop()
    return code


def compose(t,x,y):
    out=[]
    for op,l,r in nodes(t):
        if op in BASE:
            out.append({"X":x,"Y":y,"F":"F","T":"T"}[op])
        elif op in UNARY:
            out.append((op,out[l]))
        else:
            out.append((op,out[l],out[r]))
    return out[-1]


def measure(t):
    depth=[]
    cost=memory=0
    for op,l,r in nodes(t):
        bit=op in MEMORY
        memory+=bit
        cost+=op not in BASE
        depth.append(0 if op in BASE else bit+max(depth[l],depth[r]))
    return cost,memory,depth[-1]


def render(t):
    """Straight-line listing with names for shared results."""
    names=[]
    lines=[]
    for i,(op,l,r) in enumerate(nodes(t)):
        if op in BASE:
            names.append(op)
            continue
        a,b=names[l],names[r]
        rhs=a+"<<1" if op=="<" else "~"+a if op=="~" else a+op+b
        var="s"+str(i)
        names.append(var)
        lines.append(var+" = "+rhs)
    return "\n".join([*lines,"return "+names[-1]])


def run(t,x,y,n):
    """Evaluate the actual word operations. No finite-state machinery."""
    if type(n) is not int or n<1:
        raise ValueError("width")
    mask=(1<<n)-1
    values=[]
    for op,l,r in nodes(t):
        if op in BASE:
            v={"X":x,"Y":y,"F":0,"T":mask}[op]
        else:
            a,b=values[l],values[r]
            if op=="<": v=a<<1
            elif op=="~": v=~a
            elif op=="&": v=a&b
            elif op=="|": v=a|b
            elif op=="^": v=a^b
            elif op=="+": v=a+b
            else: v=a-b
        values.append(v&mask)
    return values[-1]


@dataclass(frozen=True)
class Machine:
    # Each entry is twice the destination plus the output bit, start state 0.
    table: tuple

    def __post_init__(self):
        if (not self.table or any(len(r)!=4 or any(type(a) is not int or
                not 0<=a<2*len(self.table) for a in r) for r in self.table)):
            raise ValueError("bad transitions")

    def __call__(self,x,y,n):
        q=w=0
        for i in range(n):
            step=self.table[q][(x>>i&1)+2*(y>>i&1)]
            q=step//2
            w|=(step&1)<<i
        return w

    def minimal(self):
        """Refine by output and successor class, then BFS renumber."""
        p=[0]*len(self.table)
        while True:
            ids={}
            labels=[]
            for r in self.table:
                key=tuple(2*p[h//2]+(h&1) for h in r)
                labels.append(ids.setdefault(key,len(ids)))
            if labels==p:
                break
            p=labels
        rows=list(ids)
        return build(p[0],lambda q,a:divmod(rows[q][a],2),limit=len(rows))


def build(root,step,*,limit=8192):
    index={root:0}
    table=[]
    todo=deque([root])
    while todo:
        q=todo.popleft()
        row=[]
        for a in range(4):
            r,y=step(q,a)
            if y not in (0,1):
                raise ValueError("non-binary output")
            if r not in index:
                if len(index)>=limit:
                    raise OverflowError("too many reachable states")
                index[r]=len(index)
                todo.append(r)
            row.append(2*index[r]+int(y))
        table.append(tuple(row))
    return Machine(tuple(table))


def compile_word(t,*,limit=8192):
    code=nodes(t)

    def step(state,symbol):
        values=[]
        nxt=0
        for i,(op,l,r) in enumerate(code):
            if op in BASE:
                u=(symbol&1,symbol>>1,0,1)[BASE.index(op)]
            else:
                a,b=values[l],values[r]
                if op in "+-":
                    v=a+b+(state>>i&1) if op=="+" else a-b-(state>>i&1)
                    u=v&1
                    nxt|=int(v>1 or v<0)<<i
                elif op=="<":
                    u=state>>i&1
                    nxt|=a<<i
                elif op=="~": u=a^1
                elif op=="&": u=a*b
                elif op=="|": u=max(a,b)
                else: u=int(a!=b)
            values.append(u)
        return nxt,values[-1]

    return build(0,step,limit=limit)


def witness(a,b,*,limit=1_000_000):
    """A shortest separating input as (X,Y,width), or None after exhausting pairs."""
    prev={(0,0):None}
    todo=deque(prev)
    while todo:
        q,r=todo.popleft()
        for i,(v,w) in enumerate(zip(a.table[q],b.table[r],strict=True)):
            p=(q,r)
            if (v^w)&1:
                x,y,n=i&1,i>>1,1
                while prev[p] is not None:
                    p,h=prev[p]
                    x,y,n=2*x+(h&1),2*y+(h>>1),n+1
                return x,y,n
            s=(v//2,w//2)
            if s not in prev:
                if len(prev)>=limit:
                    raise OverflowError("pair budget exhausted")
                prev[s]=(p,i)
                todo.append(s)
    return None


def inertia(machine,blocks=2):
    """Lower bound on sequential memory depth from short repeated blocks."""
    rows=machine.minimal().table
    high=0
    for k in range(1,blocks+1):
        for word in product(range(4),repeat=k):
            move=list(range(len(rows)))
            for h in word:
                move=[rows[q][h]//2 for q in move]
            for q in range(len(rows)):
                seen=set()
                while move[q]!=q:
                    if q in seen:
                        return float("inf")
                    seen.add(q)
                    q=move[q]
                high=max(high,len(seen))
    return high
