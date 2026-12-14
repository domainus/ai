"""39C exploratory. Intervene on a single reply in the recorded source book."""

import json
from collections import Counter

import numpy as np

from . import circuit_trial as u
from .scope_validate import unpack

t,c,stats,relay = u.t, u.c, u.stats, u.relay


def audit(inputs):
    record = json.loads(u.path("blind").read_bytes())
    source = record["books"]["source"]["runs"]["live"]
    pairs = np.asarray(source["pairs"])
    keep = unpack(source,"answers").astype(bool)
    (home,y), (room,labels) = (u.gloss.panel(inputs,f,k) for f,k in
                                ((range(4),t.SOURCE),([5],t.FIRST)))
    codes,new = map(c.encode,(home.z,room.z))
    truth = stats.truth(codes,y)[0]
    harmful = [i for g,row in enumerate(source["steps"])
               for i in range(g*t.BATCH,g*t.BATCH+row["checks"])
               if truth.reduce(codes[pairs[i,0]]^codes[pairs[i,1]])[0]]
    if any(keep[harmful]):
        raise ValueError("expected only rejected dangerous checks")
    answers = {}
    original = t.train(home,inputs[2],codes,pairs,keep).space
    outside = sum((truth.reduce(codes[a]^codes[b])[0]!=0)<<j
                  for j,(a,b) in enumerate(pairs[keep]))
    if original.supported & outside or outside.bit_count()!=source["steps"][-1]["bad_rank"]:
        raise AssertionError("expected independent error projections")
    for i in [-1,*harmful]:
        changed = keep.copy()
        if i>=0:
            changed[i] = True
        head = t.train(home,inputs[2],codes,pairs,changed)
        poison = c.Space(truth.reduce(codes[a]^codes[b])[0]
                         for (a,b),backed in zip(pairs[changed],head.space.backed(),strict=True)
                         if backed)
        mask = 0
        if i>=0:
            a,b = pairs[i]
            rem,mask = original.reduce(codes[a]^codes[b])
            if rem or not (mask & outside):
                raise AssertionError("expected a dangerous existing relation")
        if len(poison)!=(mask & outside).bit_count():
            raise AssertionError("unexpected rank")
        questions = relay.lesson(room,head,new,t.WIDTH)
        a,b = questions.T
        answers[i] = len(poison),int(np.sum(labels[a]==labels[b]))
    return answers


if __name__=="__main__":
    ans = audit(u.gloss.inputs())
    print("original",ans.pop(-1))
    print("interventions",len(ans),sorted(Counter(p for p,n in ans.values()).items()))
    hits = [n for p,n in ans.values()]
    print("hits",sorted(Counter(hits).items()), "mean",np.mean(hits))
