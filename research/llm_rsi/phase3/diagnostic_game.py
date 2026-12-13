"""Exact public diagnosis. Compare the rank formula against raw answer transcripts."""
from functools import lru_cache
from itertools import combinations, product
from math import inf


def rank(rows,q):
    """Eliminate over a prime field for the executable checks."""
    basis = {}
    for row in rows:
        a = [x%q for x in row]
        for i,x in enumerate(a):
            if not x:
                continue
            if i not in basis:
                basis[i] = [v*pow(x,-1,q)%q for v in a]
                break
            a[:] = [(v-x*u)%q for v,u in zip(a,basis[i],strict=True)]
    return len(basis)


def ranks(q,d,tests):
    """Each test row lists the target coefficients first, then the nuisance ones."""
    for size in range(len(tests)+1):
        for s in combinations(tests,size):
            mask = rank([row[d:] for row in s],q)
            yield size,mask,rank(s,q)-mask


def predicted(q,d,profiles,t):
    n = q**d
    live = [x for x in profiles if x[0]<=t]
    adaptive = max((t+1-k)*q**r for k,_,r in live)
    fixed = max(q**r+t-k for k,_,r in live)
    floor = [min(n,max((t+1-k)*q**r for k,b,r in live if b<=g)) for g in range(t+1)]
    return min(n,adaptive),min(n,fixed),floor


class Game:
    """A bit per possible (defect, errors). No ranks or sufficient statistics."""
    def __init__(self,q,d,m,tests):
        if (q not in (2,3,5,7) or d<1 or m<0 or q**(d+m)>8192 or len(tests)>16
                or any(len(row)!=d+m for row in tests)):
            raise ValueError("small prime-field simulator")
        self.copies = q**m
        self.start = (1<<(self.copies*q**d))-1
        self.direct = tuple(((1<<self.copies)-1)<<(x*self.copies) for x in range(q**d))
        self.edge = []
        for row in tests:
            answers = [0]*q
            for i,world in enumerate(product(range(q),repeat=d+m)):
                response = sum(a*w for a,w in zip(row,world,strict=True))%q
                answers[response] |= 1<<i
            self.edge.append(tuple(answers))
        self.pool = (1<<len(tests))-1
        self.play = lru_cache(None)(self._play)

    def _play(self,g,t,s,unused):
        alive = [mask&s for mask in self.direct if mask&s]
        if not t or len(alive)==1:
            return max(w.bit_count() for w in alive)

        def diagnostics():
            for j,answers in enumerate(self.edge):
                if unused&(1<<j):
                    yield tuple(w&s for w in answers if w&s),unused^(1<<j)

        def moves():
            for u in alive:
                yield (u,s^u),unused
            yield from diagnostics()

        def worth(policy,move):
            blocks,remain = move
            return sum(self.play(policy,t-1,p,remain) for p in blocks)

        if g<0:
            return max(worth(g,m) for m in moves())
        if g==0:
            # Prefer an immediate target partition. A fresh coin splits a target block.
            choose = next(moves())
            for blocks,remain in diagnostics():
                if len(blocks)>1 and all((a&blocks[0]) in (0,a) for a in alive):
                    choose = blocks,remain
                    break
        else:
            choose = max(moves(),key=lambda m:worth(g-1,m))
        return worth(g,choose)

    def count(self,g,t):
        result,remainder = divmod(self.play(g,t,self.start,self.pool),self.copies)
        if remainder:
            raise ArithmeticError("nonintegral expectation")
        return result

    def fixed(self,t):
        best = 0
        tests = self.edge+[(w,self.start^w) for w in self.direct]
        for trial in combinations(tests,min(t,len(tests))):
            parts = [self.start]
            for question in trial:
                parts = [w&b for w in parts for b in question if w&b]
            value = sum(max((w&a).bit_count() for a in self.direct) for w in parts)
            best = max(best,value)
        count,remainder = divmod(best,self.copies)
        if remainder:
            raise ArithmeticError("nonintegral fixed-list expectation")
        return count


def check(q,d,m,tests,limit,lists=0):
    game = Game(q,d,m,tests)
    profiles = list(ranks(q,d,tests))
    girth = min((k for k,_,r in profiles if r),default=inf)
    for size,_,r in profiles:
        if r and (q**r-1)*girth > (q-1)*q**(r-1)*size:
            raise ArithmeticError("weight bound")
    records = []
    for t in range(limit+1):
        optimum,fixed,floor = predicted(q,d,profiles,t)
        path = [game.count(j,t) for j in range(t+1)]
        win = q**d>t+1 and (q-1)*(t+1)>q*girth
        if (optimum!=game.count(-1,t) or (lists>=t and fixed!=game.fixed(t))
                or path!=sorted(path) or path[-1]!=optimum or (optimum>t+1)!=win
                or any((v>t+1)!=(win and j>=girth-1) for j,v in enumerate(path))
                or any(a<b for a,b in zip(path,floor,strict=True))):
            raise ArithmeticError((tests,girth,t,optimum,fixed,path))
        records.append((t,optimum,fixed,path))
    game.play.cache_clear()
    return records
