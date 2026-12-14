"""Generate candidate changes to the XOR solver. A coordinate is one whole Qwen program."""

import json
from time import perf_counter

import numpy as np

from . import xor as x
from .domain import HERE
from .offspring import start
from .patches import Author

KEY=9181
OUT=HERE/f"radius-menu-{KEY}.json"
CUES=x.CUES.replace("c","")
PROMPT="""Improve a short XOR circuit synthesizer. A move adds one binary row to a neighboring row, or one column to a neighboring column. Every allowed move lowers a proven gate bound by one. Some sequences get stuck before identity. The current solver maximizes the remaining count of allowed next moves. Add a correction to break ties and avoid dead ends. Score each move by the SUM of four signed terms. Higher is better. Each term is a signed single digit times a standardized feature. Use four distinct letters.

A ones saved, B diagonal bits restored, C final rows gained, D singletons gained, E ones saved over source weight, F ones saved over old plus new weight, G gain in inverse weight, H target includes source position, I source contains its diagonal, J singleton source, K target column weight, L source column weight, M new weight, N source weight, O views with weight decrease, P mutual inclusion, Q span around diagonal saved, R span saved, S occupied sides cleared, T gain in endpoint distance to diagonal, U savings on source side, V source all on that side, W target touches that side, X that side cleared. Features A to X sum views from matrix and inverse transpose. Y pivot distance, Z reverse also allowed, a new options, b other options lost, d options lost on opposite side, e change in count of bound-increasing moves, f same on opposite side.
{hint}
Return four terms, each sign then digit then letter. End with |."""
HINTS=("Prefer evidence that a reduction is a plausible endpoint of a shortest circuit.",
       "Favor useful future choices even if immediate weight reduction is small.")


class Writer(Author):
    window,batch=448,16
    grammar=("+-","123456789",CUES)*4+("|",)
    distinct=(CUES,)


def parse(line):
    if (len(line)!=len(Writer.grammar) or any(c not in a for c,a in zip(line,Writer.grammar))
            or len(set(line[2::3]))!=4):
        raise ValueError("invalid edit")
    return x.rule(**{line[i+2]:int(line[i:i+2]) for i in range(0,12,3)})


def read(data,role):
    return np.stack([parse(line) for b in data["panels"][role] for line in b["raw"]])


def write():
    start_time=perf_counter()
    info=start([])
    gen=Writer()
    panels={}
    for role in ("first","second"):
        panels[role]=[]
        for i,hint in enumerate(HINTS):
            _,draw=gen.draw(KEY,role+str(i),PROMPT.format(hint=hint))
            for line in draw["raw"]:
                parse(line)
            panels[role].append(draw)
            print(role,i,draw["unpadded"],draw["seconds"],draw["raw"][:2])
    files=("domain.py","proposer.py","offspring.py","patches.py","xor.py","radius_menu.py")
    return dict(key=KEY,model=info["weights"],temperature=info["temperature"],setup=gen.setup,
                hashes={p:info["sources"][p] for p in files},panels=panels,seconds=perf_counter()-start_time)


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    data=write()
    with OUT.open("x") as out:
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=out)
