"""Which roles could any rule calibrate, even if it knew all responses in advance?"""
from collections import deque
from math import fsum,log1p,exp,log


def reduce_word(x,basis):
    while x:
        hi = x.bit_length()
        if hi not in basis:
            break
        x ^= basis[hi]
    return x


def ceiling(edges,errors,goals=6):
    """Missing replies are -1. Errors are packed XOR residuals, never shown to the policy."""
    adj = {}
    clean = {0}
    for (u,v),x in zip(edges,errors,strict=True):
        if int(x)<0:
            continue
        adj.setdefault(u,[]).append((v,int(x)))
        adj.setdefault(v,[]).append((u,int(x)))
    dist = {0:0}
    queue = deque([0])
    basis = {}
    while queue:
        u = queue.popleft()
        for v,x in adj.get(u,()):
            val = dist[u]^x
            if v not in dist:
                dist[v] = val
                queue.append(v)
            else:
                b = reduce_word(val^dist[v],basis)
                if b:
                    basis[b.bit_length()] = b
    queue.append(0)
    while queue:
        u = queue.popleft()
        for v,x in adj.get(u,()):
            if not x and v not in clean:
                clean.add(v)
                queue.append(v)
    target = range(1,goals+1)
    reachable = sum(v in dist for v in target)
    accurate = sum(v in dist and not reduce_word(dist[v],basis) for v in target)
    return reachable,accurate,sum(v in clean for v in target),len(basis)


def log_evidence(values,margin=0.):
    """One-sided test of a mean at most margin for independent differences in [-6,6]."""
    if not 0<=margin<=6 or any(not -6<=v<=6 for v in values):
        raise ValueError("paired difference")
    bets = (.1,.25,.5,.75,.95)
    logs = [fsum(log1p(b*(v-margin)/(6+margin)) for v in values) for b in bets]
    return max(logs)+log(fsum(exp(x-max(logs)) for x in logs)/len(logs))
