"""Recombine three two-instruction repair blocks behind the same constructor."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import domain as d, race_grid as grid, race_cases as cases, race_pool as pool

FIT, TEST = 9324, 9325
LEVELS = {FIT: grid.RANGES[grid.FIT], TEST: grid.RANGES[grid.TEST]}


def splice(rules):
    if len(rules) != 4:
        raise ValueError("four parents")
    return [cases.STRONG[:6]+rules[i][6:8]+rules[j][8:10]+rules[k][10:]
            for i, j, k in grid.CROSS]


def generate(key):
    side = 0 if key == FIT else 6
    parents = [q for menu in pool.bank()[side:side+6] for q in menu]
    rules = [w for j in range(0, 96, 4) for w in splice(parents[j:j+4])]
    graphs = [d.public_graph(d.seed("race", key, i, n), n, key == TEST)
              for i in range(16) for n in LEVELS[key]]
    pilots = [cases.e.START, cases.STRONG, cases.STRONG[:6]+d.INITIAL]
    rows, work = cases.run(rules+pilots, graphs, key)
    return dict(key=key, work=work, residual=rows[..., 0].tolist())


def read(key):
    data = json.loads((d.HERE/f"race-parts-{key}.json").read_bytes())
    table = np.array(data["residual"], dtype=np.int16)
    return table[:-3].reshape(24, 64, -1), table[-3:]


def main(key):
    path = d.HERE/f"race-parts-{key}.json"
    if path.exists():
        raise FileExistsError(path)
    start = perf_counter()
    data = generate(key)
    files = (pool.FILE, *(d.HERE/k for k in ("race_parts.py", "race_grid.py", "race_cases.py",
                                             "race_pool.py", "editor.py", "domain.py",
                                             "construct.cpp", "repair.cpp")))
    data["sources"] = {k.name: sha256(k.read_bytes()).hexdigest() for k in files}
    data["seconds"] = perf_counter()-start
    print(key, data["work"], data["seconds"])
    with path.open("x") as file:
        print(json.dumps(data, separators=(",", ":"), allow_nan=False, sort_keys=True), file=file)


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]))
