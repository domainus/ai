"""Write local rules for the active test generator before any public trials."""

import json
from time import perf_counter

from .domain import HERE
from .offspring import start
from .patches import Author

KEY=9051
OUT=HERE/f"write-menu-{KEY}.json"
SIGNALS="CRVMDBPI"
GATES="AELFWSUH"
SHAPES="XGT"
QUESTION="""Write a program for a binary optimizer. It chooses experiments and also proposes edits to its own program. Each trial gives an aggregate reward to maximize. Positive evidence for a bit favors setting it to one. Negative evidence favors zero. Signals are scaled to unit RMS.

Compose two distinct signed terms for the decision score of every bit. Gates:
A always, E first two rounds, L rounds three and four, F final answer only, W after an improvement, S stalled, U weak cumulative evidence, H strong cumulative evidence.
Signals:
C cumulative signed covariance with rewards, R ridge linear fit, V covariance with reward rank, M mean bits among the best quarter, D latest block covariance, B best trial, P previous recommendation, I incumbent at entry.
Shapes:
X unchanged, G sign only, T clip to one RMS.
We sum activated terms over the enabled programs. Positive scores raise the probability of a one. The same program must improve both SQL test assignments and edits of the optimizer itself. Favor effective search, escape plateaus and preserve useful bits.

Output two terms, each a sign + or -, digit 1 to 9, signal letter, shape letter, gate letter. Use different signals. End with |."""


class Writer(Author):
    batch,window=16,384
    grammar=("+-","123456789",SIGNALS,SHAPES,GATES)*2+("|",)
    distinct=(SIGNALS,)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    t=perf_counter()
    info=start([])
    gen=Writer()
    programs={}
    for role in ("live","recipient"):
        programs[role]=[]
        for i in range(4):
            _,sample=gen.draw(KEY,role+str(i),QUESTION)
            programs[role].append(sample)
            print(role,i,sample["raw"][:2],sample["seconds"],flush=True)
    names=("write_menu.py","offspring.py","proposer.py","patches.py","domain.py")
    result=dict(key=KEY,model=info["weights"],temperature=info["temperature"],setup=gen.setup,
                hashes={p:info["sources"][p] for p in names},programs=programs,seconds=perf_counter()-t)
    with OUT.open("x") as f:
        print(json.dumps(result,allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    main()
