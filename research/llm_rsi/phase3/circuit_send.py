"""39C. A fresh learner writes a second set of lessons after a full reset."""

import numpy as np

from . import circuit_teach as t

c,s,q = t.c,t.s,t.q


def lesson(room, teacher, codes, count, view="backed"):
    """Select a high-scoring independent set. No local answers available yet."""
    n = len(codes)
    rows = np.arange(n)
    z = s.head(room.z,teacher.fit.terms,rows)
    x = s.head(room.x,teacher.fit.context,rows)
    score = z+.4*x-room.base-.75*room.overlap
    if view not in ("backed","all","soft","raw"):
        raise ValueError("unknown teaching rule")
    if view in ("backed","all"):
        labels,mask = teacher.space.signatures(codes)
        i,j = np.where(labels[:,None]==labels[None,:])
        if view=="backed":
            ok = np.fromiter((mask[a]==mask[b] for a,b in zip(i,j)),bool)
            i,j = i[ok],j[ok]
        score[i,j] = 20.-room.base[i,j]-.75*room.overlap[i,j]
    np.fill_diagonal(score,-np.inf)
    width = min(12,n-1)
    cols = np.argpartition(-score,width-1,axis=1)[:,:width]
    values = np.take_along_axis(score,cols,1)
    ix = np.argsort(-values.ravel(),kind="stable")
    space = c.Space()
    pairs = []
    for k in ix:
        a,b = divmod(int(k),width)
        j = int(cols[a,b])
        x = codes[a]^codes[j]
        if view!="raw" and not space.reduce(x)[0]:
            continue
        if view=="raw" and (j,a) in pairs:
            continue
        space.append(x)
        pairs.append((a,j))
        if len(pairs)==count:
            return np.array(pairs)
    raise ArithmeticError("short lesson roster")


def challenge(room, writer, codes, first, count, eps, method="cover"):
    """Fill the remaining budget from fresh offers after seeing the first answers."""
    rows = np.arange(len(codes))
    value,nov,z,x,used,labels,masks = t.candidates(room,writer,codes,rows,first)
    used |= np.tri(len(rows),dtype=bool)
    checks,bits = t.audit_offers(rows,x,room.base,used,labels,masks)
    if method=="cover":
        idx,_ = c.choose(bits,np.full(len(bits),1.-eps),min(count,len(bits)))
    elif method=="none":
        idx = []
    else:
        raise ValueError("unknown allocation")
    verify = checks[idx]
    nov[used | (labels[:,None]==labels[None,:])] = -np.inf
    left = count-len(idx)
    order = np.argsort(-nov.ravel(),kind="stable")[:left]
    if not np.isfinite(nov.ravel()[order]).all():
        raise ArithmeticError("short second roster")
    return np.vstack((verify,np.column_stack(np.unravel_index(order,nov.shape)))),len(idx)


def send(room, y, prior, teacher, eps, key, view="backed", method="cover", count=t.WIDTH):
    codes = c.encode(room.z)
    noise = np.random.default_rng(s.task.seed("reply",key)).random(count+t.VERIFY)<eps
    first = lesson(room,teacher,codes,count,view)
    yes = s.collide(y,*first.T)^noise[:count]
    interim = t.train(room,prior,codes,first,yes)
    next_,checks = challenge(room,interim,codes,first,t.VERIFY,eps,method)
    yes = np.r_[yes,s.collide(y,*next_.T)^noise[count:]]
    pairs = np.vstack((first,next_))
    return t.train(room,prior,codes,pairs,yes),pairs,yes,checks
