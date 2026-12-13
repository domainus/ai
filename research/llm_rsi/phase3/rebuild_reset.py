"""Reset all solver state, then transfer only the archived learning procedures."""
from hashlib import sha256
import json
from math import comb
from time import perf_counter

import numpy as np

from . import rebuild as r, rebuild_fit as f, twins_transfer as u
from .domain import HERE

KEY, COUNT = 8602, 64
OUT = HERE/f"rebuild-{KEY}.json"


def caps(mode):
    offline = (1+(mode == "blind"))*f.STEPS*2*f.WORLDS*r.BLOCK*r.STAGES*r.CAP
    width = len(u.WIDTHS)
    base, remainder = divmod(offline//(COUNT*u.STARTS), width)
    result = [u.CAP+base+(i < remainder) for i in range(width)]
    assert (sum(result)-width*u.CAP)*COUNT*u.STARTS == offline
    return result


def read(history):
    unique, ids = {"[]": 0}, {"start": 0}
    for mode, run in history.items():
        for g, row in enumerate(run, 1):
            for name, data in row.items():
                program = json.dumps(data["program"], allow_nan=False)
                ids[f"{mode}.{name}.{g}"] = unique.setdefault(program, len(unique))
    return ids, [json.loads(v) for v in unique]


def scores(rows):
    h = r.t.direction(rows[:, 0])
    val = np.column_stack([np.full(len(h), r.t.frame.RHO, np.float32), r.t.SINE*h])
    return np.broadcast_to(r.t.direction(val)[:, None], (len(h), len(u.WIDTHS), r.D+1))


def deploy(programs):
    # Reuse only exact program identities. Every unique policy starts blank.
    truth = r.axes(KEY, COUNT)
    data = u.client(KEY, scores(truth))
    rows = []
    r.network.kernel()

    def run(state, budget, tally, practice):
        start = perf_counter()
        forecast = scores(state)
        result = u.attempts(data, forecast, budget)
        return dict(**result, budget=budget, tally=tally, practice=practice,
                    alignment=(r.t.direction(state)*truth).sum(2).tolist(),
                    seconds=perf_counter()-start)

    for j, program in enumerate(programs):
        start = perf_counter()
        _, tally, states = r.collect(KEY, truth, program)
        elapsed = perf_counter()-start
        if j == 0:
            first = states[-1], tally, elapsed
        rows.append(run(states[-1], [u.CAP]*len(u.WIDTHS), tally, elapsed))
        if (j+1)%8 == 0:
            print(j+1, len(programs), flush=True)
    for mode in ("strong", "blind"):
        state, tally, elapsed = first
        rows.append(run(state, caps(mode), tally, elapsed))
    return rows


def screen(ids, rows, mode):
    def fetch(k):
        return rows[ids[k]]
    controls = ["start", mode+".extra"]+[f"{mode}.{arm}.{f.STEPS}" for arm in f.ARMS[1:]]
    previous = u.units(fetch("start"))
    growth, forks = [], []
    for j in range(1, f.STEPS+1):
        current = fetch(f"{mode}.live.{j}")
        value = u.units(current)
        if np.all(value[:2] > previous[:2]):
            growth.append(j)
        if j >= 3 and all(current["hits"] > fetch(f"{mode}.{k}.{j}")["hits"] for k in f.FORKS):
            forks.append(j)
        previous = value
    delta = previous-np.max([u.units(fetch(name)) for name in controls], 0)
    total = COUNT*len(u.WIDTHS)*np.array([comb(u.STARTS, k) for k in (1, 4, 16)])
    depth = max(fetch(k)["depth"][0] for k in controls)
    passed = (len(growth) >= 3 and len(forks) >= 2 and np.all(50*delta[:2] >= total[:2])
              and previous[2] >= u.units(fetch("start"))[2] and current["depth"][0] > depth)
    return dict(passed=bool(passed), growth=growth, forks=forks, controls=controls,
                delta=(delta/total).tolist(), depth=current["depth"][0], rival=depth)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    raw = f.OUT.read_bytes()
    ids, programs = read(json.loads(raw)["history"])
    rows = deploy(programs)
    for i, mode in enumerate(("strong", "blind")):
        ids[mode+".extra"] = len(programs)+i
    results = {mode: screen(ids, rows, mode) for mode in ("strong", "blind")}
    record = dict(key=KEY, fit=sha256(raw).hexdigest(), ids=ids, rows=rows,
                  results=results, seconds=perf_counter()-start)
    with OUT.open("x") as dst:
        print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=dst)
    print(results, record["seconds"])


if __name__ == "__main__":
    main()
