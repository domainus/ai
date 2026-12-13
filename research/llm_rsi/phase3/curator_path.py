"""32A. Public headroom check for applying an update rule to its own training data."""

from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from . import curator as c, curator_reset as reset
from .domain import HERE

KEY, STEPS, N = 8802, 6, 192
OUT = HERE / f"curator-paths-{KEY}.json"
SCALE = sqrt(c.ACTORS)
ARMS = ("live", "fixed", "first", "base_read", "first_read")
FORKS = ("teach0", "teach1", "read0", "read1")


def collect(training, source, mode):
    lab, gold, goal = training
    path, cost = lab.collect(source)
    keep = path[:, 0] >= 0
    lesson = lab.lessons(path)
    target = goal[keep] if mode == "strong" else c.unit(lesson.moment())
    info = dict(count=int(keep.sum()), preferred=int((path==gold).all(1).sum()),
                used=int(cost.sum()), receipt=sha256(path.tobytes()).hexdigest())
    return c.Tape(lesson.reports, target), info


def fit(tape, old, reader=None, steps=4, decay=.022):
    """Only the report weights in the transpose are switched by a reader fork."""
    state = old
    step = c.ACTORS/(4*tape.data.size+decay*c.ACTORS)
    for _ in range(steps):
        change = tape.gradient(state, reader) + decay*.65*c.START
        state = SCALE*c.unit(state+step*change)
    return state


def run(mode, truth, book):
    states = dict.fromkeys(ARMS, c.START)
    tapes, history = {}, []
    first = c.START
    for i in range(STEPS):
        tasks = c.exercises((KEY, i), truth, N)
        row, cache, changed = {}, {}, {}
        for arm in ARMS + (FORKS if i >= 2 else ()):
            origin = "live" if arm in FORKS else arm
            old = states[origin]
            source = {"teach0":c.START, "fixed":c.START, "teach1":first, "first":first}.get(arm, old)
            reader = {"read0":c.START, "base_read":c.START,
                      "read1":first, "first_read":first if i else None}.get(arm)
            key = c.digest(source)
            if key not in cache:
                cache[key] = collect(tasks, source, mode)
            fresh, info = cache[key]
            tape = tapes[origin].append(fresh) if i else fresh
            model = fit(tape, old, reader)
            label = c.digest(model)
            book[label] = model
            row[arm] = dict(program=label, teacher=key, size=tape.data.size,
                            alignment=float(model@truth/c.ACTORS), **info)
            if arm not in FORKS:
                changed[arm] = model, tape
        first = changed["live"][0] if i == 0 else first
        states = {k:v[0] for k,v in changed.items()}
        tapes = {k:v[1] for k,v in changed.items()}
        history.append(row)
        print(mode, i+1, " ".join(f"{a} {r['count']}/{r['alignment']:.3f}" for a,r in row.items()))
    # A separate optimizer, G0 initialization and every prior example together.
    for arm, tape in tapes.items():
        if arm not in ("fixed", "first", "live"):
            continue
        model = fit(tape, c.START, steps=24)
        label = c.digest(model)
        book[label] = model
        row[arm+"_joint"] = dict(program=label, alignment=float(model@truth/c.ACTORS))
    return history


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    begin = perf_counter()
    truth = c.law(KEY)
    book = {c.digest(r): r for r in (c.START, truth)}
    modes = {m:run(m, truth, book) for m in ("strong", "blind")}
    selected = {c.digest(c.START), c.digest(truth)}
    for rows in modes.values():
        for g, row in enumerate(rows, 1):
            for a, value in row.items():
                if g==STEPS or a=="live" or a in FORKS:
                    selected.add(value["program"])
    clients = reset.clients(8803, 96, {k:book[k] for k in sorted(selected)}, truth)
    screens = {}
    for mode, rows in modes.items():
        path = [c.digest(c.START)] + [row["live"]["program"] for row in rows]
        controls = [path[0], "long"] + [rows[-1][a]["program"]
                    for a in (*ARMS[1:], "fixed_joint", "first_joint")]
        forks = {g:[row[a]["program"] for a in FORKS]
                 for g,row in enumerate(rows,1) if g>=3}
        screens[mode] = reset.measure(clients, path, controls, forks)
        print(mode, screens[mode])
    files = [Path(__file__), Path(c.__file__), Path(reset.__file__), HERE/"CURATOR.md",
             HERE/"network.py", HERE/"network.cpp", HERE/"clinic.py", HERE/"domain.py"]
    result = dict(modes=modes, key=KEY, start=c.digest(c.START), truth=c.digest(truth),
                  clients=clients, screens=screens, seconds=perf_counter()-begin,
                  code={p.name:sha256(p.read_bytes()).hexdigest() for p in files})
    with OUT.open("x") as dest:
        print(json.dumps(result, separators=(",", ":"), allow_nan=False), file=dest)


if __name__ == "__main__":
    main()
