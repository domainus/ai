"""39C. Construct SQL questions from the current book, then discard the writer."""

from dataclasses import dataclass

import numpy as np

from . import circuit as c, glossary as t

s,q = t.s,t.q
STEPS, BATCH = 6,128
WIDTH, VERIFY = 160,32
SOURCE, FIRST, SECOND, CAL, DEPLOY = 9154,9155,9156,9157,9158
ARMS = ("live","unchanged","sparse","old","plain","random","unweighted",
        "early","mid","stale","word","base")


@dataclass(frozen=True)
class Writer:
    fit: t.Rule
    space: c.Space
    distance: np.ndarray


def start(prior):
    return Writer(prior,c.Space(),np.eye(len(prior.terms)))


def train(room, prior, codes, pairs, yes, damp=.15):
    a,b = pairs[yes].T
    if not len(a):
        return start(prior)
    space = c.Space(codes[i]^codes[j] for i,j in zip(a,b))
    d = room.z[a]-room.z[b]
    eig,v = np.linalg.eigh(d.T@d)
    null = v[:,eig<1.e-7]
    weights = np.where(space.backed(),1.,damp)
    h = t.glossary(prior.terms,d*np.sqrt(weights[:,None]))
    return Writer(t.Rule(h,s.train(room.x,a,b)),space,null@null.T)


def candidates(room, head, codes, a, past):
    x = s.head(room.x,head.fit.context,a)
    z = s.head(room.z,head.fit.terms,a)
    raw,over = room.base[a],room.overlap[a]
    value = z+.4*x-raw-.75*over
    d = room.z@head.distance
    size = (room.z*d).sum(1)
    d2 = size[a,None]+size[None,:]-2*d[a]@room.z.T
    novel = value+.12*np.log(.1+np.maximum(0.,d2))
    # Each block has new anchors in order. Omit old questions in either order.
    used = np.zeros_like(value,bool)
    used[np.arange(len(a)),a] = True
    for i,j in past:
        if a[0]<=i<=a[-1]:
            used[i-a[0],j] = True
        if a[0]<=j<=a[-1]:
            used[j-a[0],i] = True
    labels,masks = head.space.signatures(codes)
    return value,novel,z,x,used,labels,masks


def shortlist(pairs, masks, scores):
    """Keep the highest-scored query for each nonempty dependency pattern."""
    best = {}
    for i,(a,b) in enumerate(pairs):
        key = masks[a]^masks[b]
        if key and (key not in best or scores[i]>scores[best[key]]):
            best[key] = i
    return pairs[list(best.values())],list(best)


def audit_offers(a, ctx, raw, used, labels, masks):
    i,j = np.where((labels[a,None]==labels[None,:]) & ~used)
    return shortlist(np.column_stack((a[i],j)),masks,ctx[i,j]+.3*raw[i,j])


def source_questions(room, codes, head, start_at, count, past, arm, eps, g):
    a = np.arange(start_at,start_at+count)
    sc,nov,z,x,used,labels,masks = candidates(room,head,codes,a,past)
    if arm=="old":
        novel = sc
    elif arm=="sparse":
        novel = z-.5*room.base[a]-room.overlap[a]
    else:
        novel = nov-10*(labels[a,None]==labels[None,:])
    checks,mask = audit_offers(a,x,room.base[a],used,labels,masks)
    if arm in ("sparse","unchanged","old","plain") or g<2:
        cap = 0
    else:
        cap = min(count//4,len(mask))
    if arm=="random":
        sel = np.random.default_rng(s.task.seed("circuit-audit",g)).permutation(len(mask))[:cap]
    else:
        sel,_ = c.choose(mask,np.full(len(mask),1.-eps),cap)
    # Unused verification slots go to ordinary acquisition. The audit can
    # spend several questions on a row, then drop the last fallback slots.
    chosen = checks[sel].reshape(-1,2)
    for i,j in chosen:
        used[i-start_at,j] = True
        if a[0]<=j<=a[-1]:
            used[j-start_at,i] = True
    novel[used] = -np.inf
    fresh = []
    for i in a[:count-len(chosen)]:
        j = int(novel[i-start_at].argmax())
        if not np.isfinite(novel[i-start_at,j]):
            raise ArithmeticError("exhausted anchor")
        if a[0]<=j<=a[-1]:
            novel[j-start_at,i] = -np.inf
        fresh.append((i,j))
    return np.vstack((chosen,np.array(fresh).reshape(-1,2))),len(chosen)


def pick(arm, history, g):
    if arm not in ARMS:
        raise ValueError("unknown writer")
    if arm in ("unchanged","sparse"):
        return history[0]
    if arm=="word":
        h = history[g]
        return Writer(t.Rule(h.fit.terms,history[0].fit.context),h.space,h.distance)
    if arm=="base":
        h = history[g]
        return Writer(history[0].fit,h.space,h.distance)
    i = {"early":min(g,2),"mid":min(g,4),"stale":max(0,g-2)}.get(arm,g)
    return history[i]


def study(room, y, prior, arm, eps, key=SOURCE, size=BATCH):
    codes = c.encode(room.z)
    history = [start(prior)]
    pairs = np.empty((0,2),int)
    keep = np.empty(0,bool)
    flips = np.random.default_rng(s.task.seed("circuit-coin",key)).random((STEPS,size))<eps
    audit = []
    for g in range(STEPS):
        h = pick(arm,history,g)
        new,k = source_questions(room,codes,h,g*size,size,pairs,arm,eps,g)
        pairs = np.vstack((pairs,new))
        keep = np.r_[keep,s.collide(y,*new.T)^flips[g]]
        audit.append(k)
        damp = 1. if arm in ("old","sparse","unweighted") else .15
        history.append(train(room,prior,codes,pairs,keep,damp))
    return history,pairs,keep,audit
