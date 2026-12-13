"""Public SQL fixture headroom. Qwen sees only the documented part of the contract."""

import json
from time import perf_counter

import numpy as np

from . import reporting as r
from .domain import HERE
from .offspring import start
from .patches import Author

KEY, N = 9001,48
OUT = HERE/f"reporting-public-{KEY}.json"


class Probes(Author):
    batch,window = 16,256
    grammar = (r.CODES,)*r.LIMIT+("|",)
    distinct = ()

    def fixtures(self, i, desc):
        prompt = f"""Generate an SQL test database. Give one to six rows of nullable integer sensor readings. Exact requirements:
{desc}.
Choose any values from this code:
A = -3, B = -1, C = 0, D = 1, E = 2, F = 4, N = NULL, X = no row.
Repeated values are allowed. Sum, min, max, range and distinct counts ignore NULL. Include X padding to always emit exactly six letters and end with |. Output just the code."""
        _,trace = self.draw(KEY,i,prompt)
        return trace


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    begin = perf_counter()
    meta = start([])
    model = Probes()
    data = []
    for i,spec in enumerate(r.clauses(KEY,N)):
        tr = model.fixtures(i,spec.prompt())
        rows = ["".join(sorted(s[:-1].replace("X",""))) for s in tr["raw"]]
        allowed = set(r.UNIVERSE[z] for z in spec.allowed())
        documented = [x for x in rows if x in allowed]
        valid = sum(spec.accepts(x) for x in documented)
        count = sum(spec.accepts(x) for x in allowed)
        data.append(dict(doc=spec.prompt(),trace=tr,visible=len(documented),
                         passing=valid,eligible=len(allowed),approved=count))
        if (i+1)%8==0:
            print(i+1,round(perf_counter()-begin,2),sum(m["visible"] for m in data),
                  sum(m["passing"] for m in data),flush=True)
    record = dict(key=KEY,weights=meta["weights"],temperature=meta["temperature"],
                  sources={k:v for k,v in meta["sources"].items()
                           if k in ("reporting.py","reporting_probe.py","proposer.py","patches.py","domain.py")},
                  setup=model.setup,cells=data,seconds=perf_counter()-begin)
    with OUT.open("x") as out:
        print(json.dumps(record,separators=(",",":"),allow_nan=False),file=out)


if __name__=="__main__":
    main()
