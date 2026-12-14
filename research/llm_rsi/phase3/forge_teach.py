"""One public practice run. A contest ranks batch edits by their actual joint effect."""

import json
from time import perf_counter

import numpy as np

from . import forge as f, forge_lm as lm
from .domain import HERE, seed
from .offspring import start

KEY=9201
OUT=HERE/f"forge-fit-{KEY}.json"
ARMS=("live","quiet","passive","open","random")
FILES=("domain.py","proposer.py","patches.py","offspring.py","rewrite.py","rewrite.cpp",
       "workshop.py","forge.py","forge_lm.py","forge_teach.py")


def random_lines(key,j):
    rng=np.random.default_rng(seed(key,j,"random edit"))
    out=[]
    for _ in range(lm.Writer.batch):
        cues=rng.choice(list(f.CUES),4,replace=False)
        out.append("".join(rng.choice(list("+-"))+str(rng.integers(1,10))+a for a in cues)+"|")
    return out


def contest(g,bank,key,j,writers):
    book=f.opening(g,key,j,bank)
    judge=f.w.programs(("judge",key,j),g,9,160,192)
    base=int(f.lengths(g,bank,judge).sum())
    slates=[book.slate(w) for w in writers]
    # A duplicate has the same deterministic verdict, including tie breaks.
    cache={}
    for s in dict.fromkeys(slates):
        new,dropped=book.apply(g,s)
        cache[s]=(new,int(f.lengths(g,new,judge).sum()),dropped)
    sizes=np.array([cache[s][1] for s in slates])
    stats=dict(base=base,sizes=sizes.tolist(),answers=book.pool.pairs,
               options=len(book.pool.options),distinct=len(cache))
    return 100*(1-sizes/base),[cache[s][0] for s in slates],stats


def advance(banks,key,j,current,lines,passive):
    writers=[*lm.edits(current,lines),f.START]
    rows=[contest(g,bank,key,j,writers) for g,bank in zip(f.SOURCE,banks,strict=True)]
    scores=np.mean([r[0] for r in rows],axis=0)
    winner=int(np.argmax(scores))
    # Every arm tests the anchor as well. In the passive arms only its
    # edits become parents of the next source curriculum.
    new=[row[1][-1 if passive else winner] for row in rows]
    log=dict(scores=scores.tolist(),lines=lines,winner=winner,rule=writers[winner].tolist(),
             practice=[row[2] for row in rows],slots=[len(a) for a in new])
    return writers[winner],new,log


def train(key,author):
    first=[f.r.initial(g,f.WIDTH) for g in f.SOURCE]
    states={name:(f.START,first) for name in ARMS}
    paths={name:[] for name in ARMS}
    texts=[]
    for j in range(f.ROUNDS):
        tick=perf_counter()
        prior=paths["live"][-1] if j else None
        _,live=author.draw(key,j,lm.prompt(states["live"][0],prior))
        if not j:
            quiet=live
        else:
            _,quiet=author.draw(key,j,lm.prompt(f.START))
        texts.append(dict(live=live,quiet=quiet))
        for name in ARMS:
            rule,banks=states[name]
            # passive borrows the exact live directions as a causal cut.
            # open is independent, with fresh draws from the fixed prompt.
            if name=="random":
                lines=random_lines(key,j)
            else:
                lines=(live if name in ("live","passive") else quiet)["raw"]
            t=perf_counter()
            new,banks,log=advance(banks,key,j,rule,lines,name in ("passive","open"))
            log["seconds"]=perf_counter()-t
            paths[name].append(log)
            states[name]=(new,banks)
        print(j+1,[x[-1]["winner"] for x in paths.values()],round(perf_counter()-tick,2),flush=True)
    return dict(key=key,paths=paths,draws=texts)


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    t=perf_counter()
    info=start([])
    writer=lm.Writer()
    data=train(KEY,writer)
    data.update(sources={k:info["sources"][k] for k in FILES},model=info["weights"],
                temperature=info["temperature"],setup=writer.setup,seconds=perf_counter()-t)
    with OUT.open("x") as file:
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=file)
