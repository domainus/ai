"""Exhaustive small-game checks, including correlated answers and capacity saturation."""
from itertools import combinations, combinations_with_replacement, product
from math import comb
import json

from . import diagnosis as r, diagnostic_game as g
from .domain import HERE


def mass_trials():
    """Compare threshold probabilities with enumeration of pairs of Bernoulli panels."""
    count = 0
    for n in (16,32):
        for b in range(1,6):
            for t in (5,6,7):
                a,c = 2*(t-2),t+1
                num = 0
                for responses in product((0,1),repeat=2*b):
                    x,y = sum(responses[:b]),sum(responses[b:])
                    if x>y:
                        num += a**x*(n-a)**(b-x)*c**y*(n-c)**(b-y)
                if r.Q(num,n**(2*b))!=r.when_observed(3,n,b,t):
                    raise ArithmeticError("independent panels")
                count+=1
    return count


def clique_check(n=6,k=5):
    """For independent edge targets, every smaller graph has the same edge costs."""
    edge = list(combinations(range(n),2))
    b = comb(k,2)
    t = b+1
    enc = lambda s:sum(1<<edge.index(e) for e in s)
    cliques = [enc(combinations(c,2)) for c in combinations(range(n),k)]
    top = [0]*(1<<len(edge))
    vectors = [[int(i in e) for i in range(n)] for e in edge]
    passes = 0
    for mask in range(len(top)):
        selected = [i for i in range(len(edge)) if mask&(1<<i)]
        # All subgraphs achievable from this graph, via single deletions.
        x = 0
        if len(selected)<=t:
            x = (t+1-len(selected))<<(len(selected)-g.rank([vectors[i] for i in selected],2))
        top[mask] = max([x]+[top[mask^(1<<i)] for i in selected])
        hit = top[mask]>=1<<(t-k+1)
        if hit!=any(mask&c==c for c in cliques):
            raise ArithmeticError("clique")
        passes+=int(hit)
    return len(top),passes


def overlapping():
    """Two cancellations share a row. Force a strict onset, in different action orders."""
    cases = [
        (2,3,1,((1,0,0,1),(0,1,0,1),(0,0,1,1)),2),
        (2,3,3,((0,0,1,1,0,0),(1,0,0,0,1,0),(0,1,0,0,0,1),
                (0,1,1,1,1,0),(0,1,0,1,0,1)),3),
        (3,2,1,((1,0,1),(0,1,1),(1,1,2)),2),
        (3,2,2,((1,0,1,0),(0,1,0,1),(1,2,1,1),(0,1,1,2)),3),
    ]
    rows = []
    for q,d,m,tests,girth in cases:
        t = q*girth//(q-1)
        for rotate in range(len(tests)):
            order = tests[rotate:]+tests[:rotate]
            before,after = g.check(q,d,m,order,t,lists=t)[-2:]
            if before[1]!=t or after[3][girth-2]!=t+1 or after[3][girth-1]<=t+1:
                raise ArithmeticError("did not cross the delayed threshold")
        rows.append([q,girth,len(tests),t,before[1],after[3]])
    return rows


def check():
    raw = []
    for q,d,m,tests,t in ((2,2,1,3,3),(3,1,1,3,3),(2,2,2,3,3)):
        n = 0
        for s in combinations_with_replacement(product(range(q),repeat=d+m),tests):
            g.check(q,d,m,s,t,t)
            n+=1
        raw.append([q,d,m,tests,t,n])
    rows = {
        "triangle":(2,3,3,((1,0,0,1,1,0),(0,1,0,0,1,1),(0,0,1,1,0,1)),6),
        "two_pairs":(2,4,2,((1,0,0,0,1,0),(0,0,0,0,1,0),
                           (0,1,0,0,0,1),(0,0,0,0,0,1)),6),
        "ternary":(3,2,2,((1,0,1,2),(0,1,2,2),(2,0,1,1)),5),
        "quinary":(5,1,1,((3,1),(0,1)),4),
    }
    checks = {name:g.check(*args,lists=args[-1]) for name,args in rows.items()}
    powers = {b:[round(float(r.when_observed(6,128,b,t)),8) for t in (11,12,16)]
              for b in (4,16,64,256,1024)}
    return dict(unordered=raw,overlap=overlapping(),examples=checks,
                balanced_cases=r.verify(),panels=mass_trials(),
                reference=powers,cliques=clique_check(),history=[r.play(j,(3,4,5,6,7),64)[0]
                                                             for j in range(7)])


if __name__=="__main__":
    text = json.dumps(check(),sort_keys=True,indent=2)+"\n"
    dest = HERE/"diagnostic-certificate.json"
    if dest.exists():
        if text!=dest.read_text():
            raise ArithmeticError("certificate mismatch")
    else:
        with dest.open("x") as f:
            f.write(text)
    print("checked",len(text))
