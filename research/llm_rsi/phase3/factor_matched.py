"""Post-review 9255. Use the same compiler at the root, in trials and on suffixes."""

from collections import Counter
import json

import numpy as np

from . import factors as f, factor_bp as bp, factor_lesson as l, factor_search as s
from .factor_square_trial import Audit
from .domain import HERE


def paired(job,w,k):
    run=bp.run if isinstance(w,bp.Policy) else s.run
    batch=run(job,w,9,[k,"matched"])
    batch.replay(job)
    i=1+batch.sizes[1:].argmin()
    if batch.sizes[i]>=batch.sizes[0]:
        return {}
    a,b=[batch.words[j,:batch.sizes[j]].tolist() for j in (0,i)]
    field=l.Decisions(job,w)
    grid=l.Grid(field,a,b)

    def price(r,h,policy,runner):
        j=field.instance(r)
        out=runner(j,policy,1,[k,"suffix",h])
        out.replay(j)
        return min(int(out.sizes[0]),l.restrict(field,r,b))

    selected=dict(first=next(t for t,p in enumerate(a) if p not in b),
                  skip=l.bisect(grid,lambda r,h:l.restrict(field,r,b))[0],
                  same=l.bisect(grid,lambda r,h:price(r,h,w,run))[0],
                  bp=l.bisect(grid,lambda r,h:price(r,h,bp.Policy(),bp.run))[0])
    audit=Audit(field)
    row={name:1-audit.truth(grid.prefix[0][j],a[j]) for name,j in selected.items()}
    audit.size.cache_clear()
    return dict(row,count=1)


if __name__=="__main__":
    policies=json.loads((HERE/"factor-credit-9250.json").read_text())["policies"]
    out={}
    for name in ("start","g6","blend_early","bp"):
        w=bp.Policy() if name=="bp" else np.array(policies[name])
        totals=Counter()
        for n in (8,9,10):
            for i in range(256):
                key=[9255,n,i]
                totals.update(paired(f.sample(n,1.2,key),w,key))
        print(name,totals,flush=True)
        out[name]=totals
    with (HERE/"factor-matched-9255.json").open("x") as file:
        print(json.dumps(out,sort_keys=True),file=file)
