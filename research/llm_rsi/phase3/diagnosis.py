"""Public capacity calculation for buying tests with shared sign errors."""
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb
from fractions import Fraction as Q


def leaves(amounts, t, limit=None):
    """Optimal leaf count using only cycles within the length limit."""
    if t < 0 or any(r < 1 for r in amounts):
        raise ValueError("nonnegative budget and positive remaining lengths required")
    best = t+1
    for k, r in enumerate(sorted(amounts), 1):
        if limit is not None and r > limit:
            break
        t -= r
        if t < 0:
            break
        best = max(best,(t+1) << k)
    return best


def step(amounts, pos):
    r = amounts[pos]
    nxt = list(amounts)
    if r == 1:
        nxt.pop(pos)
    else:
        nxt[pos] -= 1
    return tuple(sorted(nxt)), 2 if r == 1 else 1


@lru_cache(None)
def play(gen, amounts, t):
    """Actually iterate the greedy policies. No access to the optimum formula."""
    if gen < 0 or t < 0 or any(r < 1 for r in amounts):
        raise ValueError("invalid play parameters")
    amounts = tuple(sorted(amounts))
    if not t:
        return 1, -1
    pick = 0 if amounts and amounts[0]==1 else -1
    if gen:
        best = 1+play(gen-1,amounts,t-1)[0]
        pick = -1
        for j in range(len(amounts)):
            nxt,mult = step(amounts,j)
            value = mult*play(gen-1,nxt,t-1)[0]
            if value > best:
                best,pick = value,j
    if pick == -1:
        return 1+play(gen,amounts,t-1)[0],pick
    nxt,mult = step(amounts,pick)
    return mult*play(gen,nxt,t-1)[0],pick


def verify(length=7, cycles=4, horizon=18):
    n = 0
    for d in range(cycles+1):
        for rs in combinations_with_replacement(range(1,length+1),d):
            for t in range(horizon+1):
                for g in range(length+1):
                    score, action = play(g,rs,t)
                    if score!=leaves(rs,t,g+1) or (action>=0 and rs[action]>g+1):
                        raise ArithmeticError((rs,t,g,score,action))
                    n+=1
    return n


def when_observed(r, n, checks, t):
    """Chance of a strict rollout win for two independent Binomial panels."""
    if not (1<=r<=t and n>=2*(t+1) and checks>0):
        raise ValueError("single balanced cycle, adequate aliases and positive trial size")
    a,b = 2*(t-r+1),t+1
    lower,win = 0,0
    for k in range(checks+1):
        c = comb(checks,k)
        win += c*a**k*(n-a)**(checks-k)*lower
        lower += c*b**k*(n-b)**(checks-k)
    return Q(win,n**(2*checks))


if __name__=="__main__":
    print("policy values",verify())
    print("transfer", [play(g,(3,4,5,6,7),64) for g in range(7)])
    for b in (4,16,64,256,1024):
        print(b, [round(float(when_observed(6,128,b,t)),6) for t in (11,12,16)])
