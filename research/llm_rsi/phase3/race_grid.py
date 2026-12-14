"""Paired observations on fresh products of Qwen solver fragments."""

from hashlib import sha256
from itertools import product
import json
from time import perf_counter

import numpy as np

from . import domain as d, race_cases as cases, race_pool as pool

CROSS = np.array(list(product(range(4), repeat=3)))
FIT, TEST = 9322, 9323
RANGES = {FIT: (32, 40, 48, 56, 64, 72), TEST: (56, 72, 88, 104, 120, 136)}


def assemble(rules):
    if len(rules) != 4:
        raise ValueError("four parents")
    return [rules[i][:3]+rules[j][3:6]+rules[k][6:] for i, j, k in CROSS]


def generate(key, count=16):
    banks = pool.bank()
    side = 0 if key == FIT else 6
    parents = [q for menu in banks[side:side+6] for q in menu]
    rules = [list(v) for v in dict.fromkeys(w for j in range(0, 96, 4)
                                          for w in assemble(parents[j:j+4]))]
    index = {tuple(rule): j for j, rule in enumerate(rules)}
    groups = [[index[w] for w in assemble(parents[j:j+4])] for j in range(0, 96, 4)]
    graphs = [d.public_graph(d.seed("race", key, i, n), n, key == TEST)
              for i in range(count) for n in RANGES[key]]
    rows, work = cases.run(rules+[cases.e.START, cases.STRONG], graphs, key)
    return dict(key=key, work=work, groups=groups, residual=rows[..., 0].tolist())


def read(key):
    data = json.loads((d.HERE/f"race-grid-{key}.json").read_bytes())
    table = np.array(data["residual"], dtype=np.int16)
    return table[data["groups"]], table[-2:]


def main(key):
    path = d.HERE/f"race-grid-{key}.json"
    if path.exists():
        raise FileExistsError(path)
    start = perf_counter()
    data = generate(key)
    files = (pool.FILE, *(d.HERE/k for k in ("race_grid.py", "race_cases.py", "race_pool.py",
                                             "editor.py", "domain.py", "construct.cpp", "repair.cpp")))
    data["sources"] = {k.name: sha256(k.read_bytes()).hexdigest() for k in files}
    data["seconds"] = perf_counter()-start
    print(key, data["work"], data["seconds"])
    with path.open("x") as file:
        print(json.dumps(data, separators=(",", ":"), allow_nan=False, sort_keys=True), file=file)


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]))
