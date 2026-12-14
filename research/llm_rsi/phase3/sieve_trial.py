"""39A. Easiest approved example, with an exhaustive public bit budget."""

from time import perf_counter

import numpy as np

from . import sieve as s

q = s.q
FIT, DEPLOY = 9148, 9149
OUT = q.HERE / f"sieve-{FIT}.json"
ARMS = ("random","easy4","easy15","easy","half","hard","raw")
WIDTH = {"random":1,"easy4":4,"easy15":15}


def code():
    files = ("SIEVE.md","SIEVE_TRIAL.md","sieve.py","sieve_trial.py","sieve_law.py",
             "sieve_check.py","phrase_encode.py","phrase-encoding-9147.json")
    return {**q.code(),**{name:q.enc.digest(q.HERE/name) for name in files}}


def replies(y, g, eps):
    a = np.arange(g*s.BATCH,(g+1)*s.BATCH)
    right = np.broadcast_to(np.arange(len(y)),(len(a),len(y)))
    right = right[right!=a[:,None]].reshape(len(a),-1)
    rng = np.random.default_rng(s.task.seed("pool",FIT,g))
    clean = s.collide(y,a[:,None],right)
    yes = clean ^ (rng.random(right.shape)<eps)
    order = np.argsort(np.where(yes,rng.random(right.shape),np.inf),axis=1)
    if not yes.any(1).all():
        raise ArithmeticError("no approvals")
    n = yes.sum(1)
    size = int(n.max())
    mask = np.arange(size) < n[:,None]
    choices = np.take_along_axis(right,order[:,:size],axis=1)
    return a,choices,mask,rng.random(len(a)) < .5,dict(
        yes=int(yes.sum()),wrong=int((yes & ~clean).sum()),sha=s.checksum(yes))


def choose(arm, x, p, a, choices, mask, refresh):
    if arm not in ARMS:
        raise ValueError("policy")
    width = WIDTH.get(arm,choices.shape[1])
    score = s.head(x,np.eye(x.shape[1]) if arm=="raw" else p,a)
    values = np.take_along_axis(score,choices[:,:width],axis=1)
    if arm=="hard":
        values = -values
    top = np.where(mask[:,:width],values,-np.inf).argmax(1)
    if arm=="half":
        top[refresh] = 0
    return choices[np.arange(len(a)),top]


def train(v, eps):
    ids, y = s.exercise(range(4),FIT)
    x = v[ids]
    states = {"g0":np.eye(x.shape[1])}
    picked = {name:[] for name in ARMS}
    audit = []
    for g in range(s.ROUNDS):
        a,b,mask,refresh,receipt = replies(y,g,eps)
        audit.append(receipt)
        for arm in ARMS:
            now = states[arm+str(g)] if g else states["g0"]
            partners = choose(arm,x,now,a,b,mask,refresh)
            picked[arm].extend(partners.tolist())
            left = np.arange(len(picked[arm]))
            states[arm+str(g+1)] = s.train(x,left,np.array(picked[arm]))
    return states,dict(replies=audit,picked=picked,heads={k:s.checksum(p) for k,p in states.items()})


def summarize(mode, train, deploy):
    _, y = s.exercise(range(4),FIT)
    result = {}
    for arm, partners in train["picked"].items():
        a = np.arange(len(partners))
        good = s.collide(y,a,np.array(partners)).reshape(s.ROUNDS,-1).mean(1)
        rows = [deploy[arm+str(i)] for i in range(1,s.ROUNDS+1)]
        result[arm] = dict(correct=good.tolist(),path=[x["hit"][0] for x in rows],
                           pairs=len(set(zip(np.minimum(a,partners),np.maximum(a,partners)))))
    def last(k):
        return result[k]["path"][-1]
    if mode=="strong":
        check = dict(width=last("random")-last("easy15")>.06,
                     refresh=last("half")-last("easy")>.02,
                     hard=last("hard")-last("easy")>.06,
                     intermediate=last("random")>last("easy4")>last("easy15"))
    else:
        margin = np.mean(result["easy"]["correct"])-np.mean(result["random"]["correct"])
        check = dict(purity=bool(margin>.15),reversal=last("easy")-last("random")>.12,
                     direction=last("easy")>last("easy4")>last("random"))
    return dict(arms=result,check=check)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    v = q.lesson_rule.load().x.astype(float)
    data = dict(code=code(),source=FIT,deploy=DEPLOY,modes={})
    for name,eps in s.EPS.items():
        start = perf_counter()
        heads, audit = train(v,eps)
        elapsed = perf_counter()-start
        rows = s.deploy(v,heads,DEPLOY)
        stats = summarize(name,audit,rows)
        data["modes"][name] = dict(audit=audit,deploy=rows,stats=stats,
                                   train_seconds=elapsed,seconds=perf_counter()-start)
        print(name,stats["check"],flush=True)
        for arm,z in stats["arms"].items():
            print(arm,round(np.mean(z["correct"]),4),np.round(z["path"],4),flush=True)
    q.write(OUT,data)


if __name__=="__main__":
    main()
