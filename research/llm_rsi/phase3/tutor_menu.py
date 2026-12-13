"""Generate candidate estimators for both SQL planning and optimizer editing."""

import json
from time import perf_counter

from .domain import HERE
from .offspring import start
from .patches import Author

KEY = 9030
OUT = HERE/f"tutor-menu-{KEY}.json"
SIGNAL = "GRUDBMSL"
PENALTY = "12345"
FORM = "VCPQ"
QUESTION = """Write a statistical procedure to select a good set of components. We tested many random sets of equal size. We know membership and noisy aggregate reward of each, higher is better. Choose components which should work together on new cases. Components can be SQL services to test or statistics to include in this very procedure. Some components help only in combinations.

Combine three different estimates of the value of each component. Each estimate has a sign, a digit weight 1-9 and three choices.
First transform the reward before fitting an additive model:
G raw, R rank, U indicator of top quarter, D minus indicator of bottom quarter, B bonus only for the best, M above median, S squared, L log.
Then choose ridge regularization relative to sample count times marginal inclusion variance: 1 for .01, 2 for .0625, 3 for .25, 4 for 1, 5 for simple correlation without fitting.
Finally, apply a shape to the fitted component effects: V unchanged, C clip magnitudes at one standard deviation, P keep positive part, Q signed square. Each shaped vector is centered and given unit RMS before summing.

Return only three terms and a | terminator. Each term is one sign, one digit weight, one signal letter, one penalty digit and one shape letter. Do not repeat a signal letter. We pick the highest combined scores."""


class Generator(Author):
    batch,window = 16,384
    grammar = ("+-","123456789",SIGNAL,PENALTY,FORM)*3+("|",)
    distinct = (SIGNAL,)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    begin = perf_counter()
    info = start([])
    gen = Generator()
    panels = {}
    for role in ("builder","school","exam"):
        panels[role] = []
        for index in range(3):
            _,trace = gen.draw(KEY,role+str(index),QUESTION)
            print(role,index,trace["raw"][:2],flush=True)
            panels[role].append(trace)
    keep = ("tutor_menu.py","patches.py","proposer.py","offspring.py","domain.py")
    record = dict(key=KEY,weights=info["weights"],setup=gen.setup,temperature=info["temperature"],
                  hashes={name:info["sources"][name] for name in keep},panels=panels,
                  seconds=perf_counter()-begin)
    with OUT.open("x") as f:
        print(json.dumps(record,separators=(",",":"),allow_nan=False),file=f)


if __name__=="__main__":
    main()
