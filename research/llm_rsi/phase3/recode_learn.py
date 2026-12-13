"""Use installed programs as test generators for the next circuit synthesis round."""
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import recoding as r, recoding_compiler as cc, recode_writer as q
from .domain import seed, HERE
from .market_trial import save
from .offspring import start
from .pilot import digest

KEY = 7902
MODES = ("strong", "blind")
ACTORS = ("self", "static", "first", "flat", "cycle")
K = len(r.TAGS)
EMPTY = (None,)*K
FIT, JURY = 64, 128


def signed(program, words, labels):
    if program is None:
        return 0.
    return int(r.table(program)[words].astype(int)@labels)/max(1,int(abs(labels).sum()))


def offer(offers, state, check, labels, flat=False):
    """Permit replacement. Only Flat may keep the best across all six slots at once."""
    def score(options):
        return [signed(t,w,y) for t,w,y in zip(options,check.word,labels,strict=True)]
    old, new = score(state), score(offers)
    gain = np.subtract(new,old)
    picks = [j for j in range(K) if gain[j]>0 and (flat or gain.argmax() == j)]
    after = tuple(a if i in picks else b
                  for i,(a,b) in enumerate(zip(offers,state,strict=True)))
    return after, dict(old=old, new=new, picks=picks)


def evidence(teacher, fit, jury, privileged):
    book = cc.codebook(teacher)
    y = cc.teach(fit, book)
    v = cc.teach(jury, book)
    return y, v if privileged is None else privileged


def proposals(writer, cache, key, g, actor, fit, y, previous):
    if actor == "cycle":
        # All nine forms over three rounds, alternating order to break ties.
        raw = ["".join(q.SYMBOLS[(i+3*(g-1)+j)%9] for j in range(3)) for i in range(K)]
        return None, raw
    prompts = [q.request(w,l,h) for w,l,h in zip(fit.word,y,previous,strict=True)]
    token = digest((key,g,prompts))
    if token not in cache:
        cache[token] = writer.proposals(key,g,prompts)
    return token, cache[token]["raw"]


def round_of(state, actor, fit, jury, train, check, raw):
    proposals = cc.choices(fit.word,train,q.sketches(raw))
    child, selection = offer(proposals,state,jury,check,actor=="flat")
    return child, dict(proposed=proposals, selection=selection, installed=child,
                       training=abs(train).sum(1).tolist(), grading=abs(check).sum(1).tolist(),
                       labels=sha256(train.tobytes()+check.tobytes()).hexdigest())


def history(writer, cache, key, actor, fit, jury, privileged):
    path = [EMPTY]
    previous = ("",)*K
    result = []
    for g in range(1,K+1):
        teacher = {"first":path[min(g-1,1)],"static":EMPTY,"flat":EMPTY}.get(actor,path[-1])
        train, check = evidence(teacher, fit, jury, privileged)
        call, raw = proposals(writer, cache, key, g, actor, fit, train, previous)
        child, record = round_of(path[-1], actor, fit, jury, train, check, raw)
        result.append(dict(actor=teacher, call=call, raw=raw, **record))
        previous = raw if actor != "flat" else previous
        path.append(child)
    return result


def fixed(fit, jury, privileged):
    """Use all nine forms per task. No propagation, including in the public jury."""
    train, check = evidence(EMPTY, fit, jury, privileged)
    fixed_all = cc.compile_all(fit.word,train)
    best, best_score = list(EMPTY), np.zeros(K)
    for form in cc.FORMS:
        draft = cc.choices(fit.word,train,[(form,)]*K)
        for j,t in enumerate(draft):
            a = signed(t, jury.word[j], check[j])
            if a > best_score[j]:
                best[j], best_score[j] = t,a
    return dict(fixed_all=fixed_all, fixed_select=tuple(best))


def controls(fit):
    """Extra-work simultaneous refitting. Six iterations, no model or score gate."""
    states = [EMPTY]
    for _ in range(K):
        votes = cc.teach(fit,cc.codebook(states[-1]))
        states.append(cc.compile_all(fit.word,votes))
    return states


def exercise(key):
    unknown = r.targets(key)
    fit, _ = r.teaching(seed(key,"fit"),unknown,FIT)
    jury, labels = r.teaching(seed(key,"jury"),unknown,JURY)
    return fit, jury, labels


def main():
    path = HERE/f"recode-library-{KEY}.json"
    if path.exists():
        raise FileExistsError(path)
    time = perf_counter()
    meta = start(["RECODE.md"])
    fit,jury,truth = exercise(KEY)
    writer = q.Writer()
    cache, data = {}, {}
    for mode in MODES:
        privileged = truth if mode=="strong" else None
        histories = {}
        for actor in ACTORS:
            h = history(writer, cache, KEY, actor, fit, jury, privileged)
            print(mode,actor,len(cache),[s["selection"]["picks"] for s in h],h[-1]["installed"])
            histories[actor] = h
        data[mode] = dict(history=histories, controls=fixed(fit,jury,privileged))
    loops = controls(fit)
    per_arm = dict(proposals=K*K,prompt=K*K*q.Writer.window,output=3*K*K,
                   shapes=K*K*3, bindings=K*K*3*len(r.WIRES), peer_checks=K*K*(FIT+JURY)*8*r.FIELDS*r.CHECKS)
    record = dict(**meta,key=KEY, calls=cache, setup=writer.setup, data=data,
                  joint=loops, cost=per_arm, seconds=perf_counter()-time)
    save(path, record)
    print("locked",digest(record),len(cache),record["seconds"])


if __name__ == "__main__":
    main()
