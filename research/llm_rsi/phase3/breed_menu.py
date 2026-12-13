"""Qwen programs for a population update shared across tasks and optimizer edits."""

import json
from time import perf_counter

from .domain import HERE
from .offspring import start
from .patches import Author

KEY = 9021
OUT = HERE/f"breed-menu-{KEY}.json"
OPS = "GPRWES"
SIZES = "12345"
QUESTION = """Design a numerical optimizer to improve itself and prioritize SQL calibration tests. A search point is a vector. In SQL the highest coordinates get probed. In self-editing, coordinates control which search procedures get more weight. The only evaluation signal is a scalar reward to maximize. Try symmetric random perturbations at the chosen radius. Then move by a multiple of the radius in a normalized direction.

Give three instructions. Use one for the first half of a run, one for the second half, and one after a population failed to improve on its center. Each instruction consists of:
1. A direction. G linear weight by reward. P positive excess above the old reward. R linear weight by rank. W copy the single winner's direction. E average directions in the top quarter. S vote between the two signs of each perturbation.
2. A radius digit, 1 to 5, corresponding to .125, .25, .5, 1 or 2 (initial coordinate scale about 1).
3. A step multiplier digit, 1 to 5, corresponding to .25, .5, 1, 1.5 or 2.
4. A momentum digit, 1 to 5, corresponding to zero, .2, .4, .6 or .8 retained direction.

Return only those three instructions and a | terminator."""


class Programs(Author):
    batch,window = 16,384
    grammar = (OPS,SIZES,SIZES,SIZES)*3+("|",)
    distinct = ()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    begin = perf_counter()
    meta = start([])
    model = Programs()
    panels = {}
    for name in ("self","external"):
        _,tr = model.draw(KEY,name,QUESTION)
        panels[name] = tr
        print(name,tr["raw"],flush=True)
    record = dict(key=KEY,weights=meta["weights"],temperature=meta["temperature"],
                  sources={k:v for k,v in meta["sources"].items()
                           if k in ("breed_menu.py","proposer.py","patches.py","domain.py","offspring.py")},
                  setup=model.setup,panels=panels,seconds=perf_counter()-begin)
    with OUT.open("x") as f:
        print(json.dumps(record,separators=(",",":"),allow_nan=False),file=f)


if __name__=="__main__":
    main()
