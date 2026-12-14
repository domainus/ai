"""39C. Public-only diagnostics. None of these labels enter a writer."""

from fractions import Fraction

import numpy as np

from . import circuit_teach as t

c,s,q = t.c,t.s,t.q


def dependence(n,dim):
    """IID uniform nonzero vectors. Exact probability of at least one dependence."""
    if n<0 or dim<=0:
        raise ValueError("invalid count or dimension")
    p = Fraction(1)
    for j in range(min(n,dim+1)):
        p *= Fraction((1<<dim)-(1<<j),(1<<dim)-1)
    return 1-p


def truth(codes,y):
    first = {}
    true = c.Space(x^first.setdefault(role,x) for x,role in zip(codes,y,strict=True))
    all_pairs = c.Space(x^codes[0] for x in codes)
    labels,_ = true.signatures(list(first.values()))
    counts = np.bincount(labels)
    collapsed = int(counts@(counts-1)//2)
    return true,dict(rank=len(true),dim=len(all_pairs)-len(true),collisions=collapsed)


def diagnostics(codes,y,reference,pairs,yes):
    true,meta = reference
    kept = pairs[yes]
    rows = [codes[i]^codes[j] for i,j in kept]
    space = c.Space(rows)
    outside = [true.reduce(d)[0] for d in rows]
    projected = c.Space(v for v in outside if v)
    backed = space.backed()
    poison = c.Space(v for v,b in zip(outside,backed) if b)
    hits = s.collide(y,*pairs.T)
    n = sum(bool(d) for d in outside)
    return dict(questions=len(pairs),hits=int(sum(hits)),yes=len(kept),
                false=int((yes&~hits).sum()),backed=int(sum(backed)),
                backed_false=int((~hits[yes]&backed).sum()),
                rank=len(space),protected=space.safe_rank,
                bad_rank=len(projected),bad_protected=len(poison),
                nonzero=n,dependent=n-len(projected),
                iid=float(dependence(n,meta["dim"])))


def fingerprint(head):
    return [s.checksum(head.fit.terms),s.checksum(head.fit.context)]


def source_book(room,y,key,eps,runs):
    codes = c.encode(room.z)
    ref = truth(codes,y)
    results = {}
    for name,(history,pairs,yes,counts) in runs.items():
        steps = []
        for g,number in enumerate(counts):
            n = t.BATCH*(g+1)
            stats = diagnostics(codes,y,ref,pairs[:n],yes[:n])
            stats.update(checks=number,fit=fingerprint(history[g+1]))
            if name=="live":
                i = g*t.BATCH
                stats["test_gain"] = coverage(codes,history[g],y,pairs[i:i+number],
                                               yes[i:i+number],eps)
            steps.append(stats)
        results[name] = dict(pairs=pairs.tolist(),answers=q.pack(yes),steps=steps)
    return dict(key=key,reference=ref[1],runs=results)


def coverage(codes,head,y,queries,answers,eps):
    space = head.space
    labels,masks = space.signatures(codes)
    if any(labels[i]!=labels[j] for i,j in queries):
        raise AssertionError("out-of-span check")
    bits = [masks[i]^masks[j] for i,j in queries]

    def forecast(probs):
        unseen = np.ones(space.size)
        for m,p in zip(bits,probs,strict=True):
            unseen[list(c.indices(m))] *= 1.-p
        return float((1-unseen).sum())

    ok = s.collide(y,*queries.T)
    return dict(possible=c.increments(bits,np.ones(len(bits),bool)),
                attained=c.increments(bits,answers),clean=int(sum(ok)),
                ideal=forecast(np.full(len(bits),1.-eps)),
                conditional=forecast(eps+(1.-2*eps)*ok))


def relay_book(room,y,key,runs):
    codes = c.encode(room.z)
    ref = truth(codes,y)
    data = {}
    for name,(head,pairs,yes,checks) in runs.items():
        info = diagnostics(codes,y,ref,pairs,yes)
        data[name] = dict(stats=info,checks=checks,fit=fingerprint(head),
                          pairs=pairs.tolist(),answers=q.pack(yes))
    return dict(key=key,reference=ref[1],runs=data)
