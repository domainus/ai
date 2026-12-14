"""Extract bit-parallel flow controllers by identifying two silent transitions."""

from itertools import product

from . import stream_factor as f

# Each real event holds, sets or clears one latch, and is forwarded
# unconditionally, when the old state is one or when it is zero.
ROLES="ISRHABLCD"
UP="SAC"
DOWN="RBD"
ON="HAD"
OFF="LCB"


def transition(c,q):
    return (1 if c in UP else 0 if c in DOWN else q,
            bool(q) if c in ON else not q if c in OFF else True)


def check(code):
    if not ("A" in code and "B" in code and set(code)<=set(ROLES)):
        raise ValueError("missing anchor or unknown role")


def cell(code):
    check(code)
    def step(q,a):
        b,live=transition(code[a-1],q)
        return b,a if live else 0
    return f.make(len(code),0,step)


def packed(code,words):
    check(code)
    # U,V are disjoint. Their subtraction exposes the incoming borrow at
    # every position. Each event is present on exactly one wire or none.
    u=v=seen=0
    for c,x in zip(code,words,strict=True):
        if x<0 or x&seen:
            raise ValueError("invalid event port")
        seen|=x
        if c in UP:
            u|=x
        elif c in DOWN:
            v|=x
    b=(v-u)^v^u
    return tuple(x&b if c in ON else x&~b if c in OFF else x
                 for c,x in zip(code,words,strict=True))


def pipeline(codes):
    service=f.identity(len(codes[0]))
    for code in codes:
        service=f.chain(service,cell(code))
    return service


def anchors(rows):
    """Try both directions of every silent pair, from reset."""
    seen=set()
    for u,(p,a) in enumerate(rows[0]):
        if a:
            continue
        for v,m in enumerate(rows[p]):
            if v==u or m!=(0,0):
                continue
            pairs=tuple((i,row[u][0]) for i,row in enumerate(rows)
                        if not row[u][1] and rows[row[u][0]][v]==(i,0))
            # Both slices must cover all states. Strictly progress.
            if (len(pairs)<len(rows) and pairs not in seen and
                    len({q for pair in pairs for q in pair})==len(rows)):
                seen.add(pairs)
                yield pairs


def columns(rows,pairs,index,a,roles):
    seen={}
    for c in roles:
        col=None
        for b in (0,1):
            d,passes=transition(c,b)
            if not passes:
                if any(rows[p[b]][a]!=(p[d],0) for p in pairs):
                    break
                continue
            slot=index[d]
            next_=[rows[p[b]][a] for p in pairs]
            if any(s not in slot for s,_ in next_):
                break
            edge=tuple((slot[s],z) for s,z in next_)
            if col is not None and col!=edge:
                break
            col=edge
        else:
            seen[col]=seen.get(col,"")+c
    return [(letters,col) for col,letters in seen.items()]


def layouts(t,roles=ROLES):
    """Find arrays of independent valid choices of each residual column."""
    for pairs in anchors(t.rows):
        options=[]
        index=[{p[b]:i for i,p in enumerate(pairs)} for b in (0,1)]
        for i in range(t.arity):
            opts=columns(t.rows,pairs,index,i,roles)
            if not opts:
                break
            options.append(opts)
        else:
            yield pairs,options


def realize(letters):
    """Give A and B priority so each compiler includes both."""
    u=next((i for i,x in enumerate(letters) if "A" in x),None)
    v=next((i for i,x in enumerate(letters) if "B" in x and i!=u),None)
    if v is None:
        v=next((i for i,x in enumerate(letters) if "B" in x),None)
        u=next((i for i,x in enumerate(letters) if "A" in x and i!=v),None)
    if u is None or v is None:
        return None
    return "".join("A" if i==u else "B" if i==v else x[0]
                   for i,x in enumerate(letters))


def alternatives(t,roles=ROLES):
    for pairs,options in layouts(t,roles):
        for choices in product(*options):
            letters,columns_=zip(*choices)
            code=realize(letters)
            if code:
                yield code,f.Filter(tuple(zip(*columns_))).minimal()
