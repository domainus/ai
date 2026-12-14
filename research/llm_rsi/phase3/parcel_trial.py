"""53A. Public exact labels for the complete three-replay tree."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from . import factor_lora as lora, order as o, order_model as om, order_teach as ot
from . import pallet_check as pc, parcel as p, parcel_fit as fit
from .domain import HERE


LEVELS = ((14,36),(16,42),(18,48),(20,56),(22,64))
METHODS = ("root","immediate","oracle","uniform","early","brief","linear","net","live")
SOURCES = ("pallet.cpp","warehouse.cpp","dock.cpp","gap.cpp","order.cpp","parcel.cpp",
           "pallet.py","dock.py","gap.py","warehouse.py","order.py","order_model.py",
           "order_teach.py","factor_lora.py","parcel.py","parcel_fit.py","parcel_trial.py",
           "pallet_check.py","domain.py")


def panel(key, n, h, count, shift):
    start = perf_counter()
    jobs = o.mistakes(key,count,n,h,5 if shift else 4,2*h//5 if shift else None)
    time = perf_counter()
    g = p.grow(jobs)
    done = perf_counter()
    audit = dict(**ot.info(jobs),size=[n,h],generation_s=time-start,tree_s=done-time,
                 node_digest=sha256(g.rows.tobytes()+g.features.tobytes()+g.words.tobytes()).hexdigest(),
                 menus=int(g.queries.sum()), contradictions=int(g.pruned.sum()), edges=len(g.edges),
                 solutions=int(g.hit.sum()), verified_unique=g.verify(),
                 nearest=np.bincount(g.remaining[:count],minlength=5).tolist())
    return g,audit


def evaluate(g,key,z):
    t = perf_counter()
    path = g.search(key,z)
    seconds = perf_counter()-t
    hits = g.result(path)
    opened = np.r_[np.repeat(np.arange(g.n),path.shape[1]),
                   path[:,:,:2][(path[:,:,:2]>=0)&(g.hit[path[:,:,:2]]==0)]]
    ids = path[path>=0]
    if not hits.sum()==g.hit[ids].sum() or np.any(g.remaining[:g.n][hits.any(1)]==4):
        raise ArithmeticError("invalid replay")
    return dict(**pc.rates(hits),bits=np.packbits(hits).tobytes().hex(),search_s=seconds,
                replay_hash=sha256(path.tobytes()).hexdigest(),rolls=len(ids),
                pushes=int(g.length[ids].sum()), choices=int(g.choices[ids].sum()),
                opened=len(opened), candidates=int(g.queries[opened].sum()))


def summarize(arms):
    result = {}
    for name,rows in arms.items():
        k = np.array([r["rates"] for r in rows])
        result[name] = dict(pass_k=k.mean(0).tolist(),
                            star=np.where(k>=.5,np.array(LEVELS)[:,:1],0).max(0).tolist(),
                            rolls=sum(r["rolls"] for r in rows))
    return result


def check(arms):
    for rows in arms.values():
        for x in rows:
            bits = np.unpackbits(np.frombuffer(bytes.fromhex(x["bits"]),np.uint8)).reshape(192,16)
            for key,value in pc.rates(bits.astype(bool)).items():
                if x[key]!=value:
                    raise ArithmeticError("wrong rates")


def main():
    torch.set_num_threads(1)
    head = lora.Head(om.CACHE,contexts=om.CONTEXT)
    g,source = panel(9356,18,52,1536,False)
    tests,records = zip(*(panel((9357,n),n,h,192,True) for n,h in LEVELS))
    print("levels",source["edges"],[t["nearest"] for t in records])
    arms,stats = {},{}

    def run(name,scores,depth=1):
        arms[name] = [evaluate(t,(9357,n),z+depth*1000*t.depth)
                      for t,(n,_),z in zip(tests,LEVELS,scores)]

    prior = [ot.FIXED["prior"][t.context] for t in tests]
    uniform = [np.zeros(len(t.rows)) for t in tests]
    for d,kind in ((-1,"breadth"),(0,"queue"),(1,"depth")):
        run(kind,uniform,d)
        run("prior_"+kind,prior,d)
    run("air",[t.features[:,0].astype(float) for t in tests])
    run("prior_soft",[z*.5 for z in prior])
    run("prior_hard",[z*2 for z in prior])
    z0 = fit.continuation(g,np.zeros(len(g.rows)))
    for name in METHODS:
        start = perf_counter()
        losses = []
        stats[name] = dict(loss=losses)
        for i,(r,loss) in enumerate(fit.train(g,9356,name,head),1):
            losses.append(loss)
            if i<6 and name!="live":
                continue
            stats[name]["fit_wall_s"] = perf_counter()-start
            now = perf_counter()
            z = [r.run(t) for t in tests]
            stats[name]["score_all_s"] = perf_counter()-now
            if name=="live":
                run("g"+str(i),[2*x for x in z])
                v = fit.continuation(g,2*r.run(g))
                stats[name].setdefault("changes",[]).append(
                    dict(mean=float(abs(z0-v)[g.edges].mean()),large=int((abs(z0-v)[g.edges]>.1).sum())))
            elif i==6:
                run(name,[2*x for x in z])
            if i==6 and name in ("live","root","immediate","uniform","net"):
                run(name+"_soft",z)
                run(name+"_hard",[4*x for x in z])
            start += perf_counter()-now
    check(arms)
    summary = summarize(arms)
    for name,v in summary.items():
        print(name,*(round(x*100,2) for x in v["pass_k"]),v["star"])
    result = dict(training=source,tests=records,arms=arms,stats=stats,summary=summary,
                  sources={x:sha256((HERE/x).read_bytes()).hexdigest() for x in SOURCES},
                  weights=head.meta["weights"], question_cache=head.meta["base_sha256"])
    with (HERE/"parcel-9357.json").open("x") as f:
        print(json.dumps(result,sort_keys=True,allow_nan=False),file=f)


if __name__=="__main__":
    main()
