"""Public paired repair tables. A candidate may inspect only budgeted cells."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import domain as d, editor as e, race_pool as pool

KEY = 9321
FILE = d.HERE/f"race-labels-{KEY}.json"
STRONG = ("+8S", "+2D", "+1F", "-9K", "-2F", "-1B", "-9TA", "-5RA", "+1WA", "+1AA", "+1NS", "-1VC")
SIZES = (24, 32, 40, 48, 56, 64)
SWEEPS = 4


def run(rules, graphs, tag, tries=1):
    codes = [e.compile_builder(rec) for rec in rules]
    engine = e.Builder()

    def evaluate(index):
        graph, k = graphs[index//tries], index % tries
        restart = d.seed("race", graph.key, tag, k)
        seen = []
        for code in codes:
            bad, colors = engine.solve(graph, code, restart, SWEEPS)
            if (bad != sum(colors[u] == colors[v] for u, v in graph.edges)
                    or (bad == 0) != d.oracle(graph, colors)):
                raise ValueError("certificate mismatch")
            seen.append(bad)
        return seen

    start = perf_counter()
    with ThreadPoolExecutor(6) as workers:
        items = list(workers.map(evaluate, range(len(graphs)*tries)))
    rows = np.array(items).T.reshape(len(rules), len(graphs), tries)
    log = dict(seconds=perf_counter()-start, trials=rows.size,
               repair_scans=SWEEPS*tries*len(rules)*sum(g.n for g in graphs))
    return rows, log


def main():
    if FILE.exists():
        raise FileExistsError(FILE)
    rules = [u for batch in pool.bank() for u in batch]+[e.START, STRONG]
    graphs = [d.public_graph(d.seed("train", KEY, i, n), n) for i in range(32) for n in SIZES]
    scores, work = run(rules, graphs, KEY)
    items = [pool.FILE, *(d.HERE/k for k in ("race_cases.py", "race_pool.py", "domain.py",
                                            "editor.py", "repair.cpp", "construct.cpp"))]
    value = dict(key=KEY, work=work, residual=scores[..., 0].tolist(),
                 sources={k.name: sha256(k.read_bytes()).hexdigest() for k in items})
    print(work, (scores == 0).mean((1, 2))[-2:])
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)
    with FILE.open("x") as file:
        file.write(payload+"\n")


if __name__ == "__main__":
    main()
