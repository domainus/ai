"""Check independent restarts of the selected Qwen programs on a new graph panel."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import domain as d, race_parts as p, race_cases as c, race_read as read, race_pool as gen

KEY = 9327
LEVELS = p.LEVELS[p.TEST]
FILE = d.HERE/f"race-graph-{KEY}.json"


def selected(choices):
    parents = [q for batch in gen.bank()[6:] for q in batch]
    orders = [p.splice(parents[j:j+4]) for j in range(0, len(parents), 4)]
    result = {name: [[orders[i][j] for j in ids] for i, ids in enumerate(flat.reshape(-1, read.REPS))]
              for name, flat in choices.items()}
    for label, rule in dict(hand=c.STRONG, start=c.e.START, plain=c.STRONG[:6]+d.INITIAL).items():
        result[label] = [[rule]*read.REPS for _ in orders]
    return result


def run(choices, graphs):
    rules = selected(choices)
    engine = c.e.Builder()
    sets = list(zip(*(np.array(book).reshape(-1, 12).tolist() for book in rules.values()), strict=True))
    schedules = [list(dict.fromkeys(map(tuple, menu))) for menu in sets]
    programs = {r: c.e.compile_builder(r) for x in schedules for r in x}

    def one(j):
        calls = 0
        for k in range(j, len(sets), 6):
            for t, graph in enumerate(graphs):
                restart = d.seed(KEY, "restart", k, graph.key)
                out = {}
                for r in schedules[k]:
                    bad, witness = engine.solve(graph, programs[r], restart, c.SWEEPS)
                    if (bad == 0) != d.oracle(graph, witness):
                        raise ArithmeticError("inconsistent score")
                    out[r] = bad == 0
                calls += len(out)
                results[k, t] = [out[tuple(r)] for r in sets[k]]
        return calls

    results = np.empty((len(sets), len(graphs), len(rules)), bool)
    start = perf_counter()
    with ThreadPoolExecutor(6) as workers:
        unique = sum(workers.map(one, range(6)))
    work = dict(seconds=perf_counter()-start, logical=results.size, actual=unique,
                repair_scans=unique//len(graphs)*sum(g.n for g in graphs)*c.SWEEPS)
    return dict(zip(rules, results.transpose(2, 0, 1), strict=True)), work


def metrics(out, confidence):
    hit = out.reshape(-1, read.REPS, out.shape[1])
    score = read.rates(hit, LEVELS)
    score["bits"] = np.packbits(hit).tobytes().hex()
    if confidence is not None:
        accepts = confidence[:, None] >= .5
        score.update(gap=float(confidence.mean()-hit.mean()), approval=float(accepts.mean()),
                     false=float((accepts & ~out).mean()))
    return score


def main():
    if FILE.exists():
        raise FileExistsError(FILE)
    table, _ = p.read(p.TEST)
    choices, errors, pred = read.estimate(table, KEY, read.programs())
    prior = read.deployed(table, choices, True)
    graphs = [d.public_graph(d.seed("second", KEY, j, n), n, True) for j in range(6) for n in LEVELS]
    print("selected", len(choices), "methods", len(graphs), "graphs", errors)
    outcomes, work = run(choices, graphs)
    score = {k: metrics(row, pred.get(k)) for k, row in outcomes.items()}
    files = [read.fit.FILE, d.HERE/f"race-parts-{p.TEST}.json", *(d.HERE/x for x in
             ("race_roll.py", "race_read.py", "race_latin.py", "race_program.py"))]
    data = dict(key=KEY, work=work, mse=errors, fixed=prior,
                choices={k: ids.tolist() for k, ids in choices.items()}, score=score,
                sources={x.name: sha256(x.read_bytes()).hexdigest() for x in files})
    print(work)
    with FILE.open("x") as file:
        print(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")), file=file)


if __name__ == "__main__":
    main()
