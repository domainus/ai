"""Transfer a frozen evidence rule through a partially whitened feature map."""
import json
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import autodidact as u, self_update as s, offspring
from .domain import HERE, seed
from .pilot import digest

KEY = 7002
NAMES = ("raw", "teacher", "student", "both")


def separate(matrix, floor=.05):
    """Keep the original default row. Equalize only its orthogonal complement."""
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("nonpositive singular-value floor")
    first = matrix[0]
    complement = matrix[1:]-np.outer(matrix[1:] @ first, first)
    x, values, y = np.linalg.svd(complement, full_matrices=False)
    factors = values/np.maximum(floor, values)
    return np.vstack([first, (x*factors) @ y])


def control(old):
    """Freeze the outer actor at revision one. Match revision two exactly."""
    histories = old["logs"]
    actor = {r: np.array(histories[0][r]["self"]["after"]) for r in s.REGIMES}
    w = {r: np.array(histories[1][r]["self"]["after"]) for r in s.REGIMES}
    trail = []
    for g, record in enumerate(histories[2:], 3):
        panels, checks = zip(*(s.panel(seed(old["key"], "learn", g, i)) for i in range(2)))
        if digest(checks) != digest(record["lessons"]):
            raise ValueError("different development slate")
        directions = u.directions(record["draw"])
        log = {}
        for r, n in s.REGIMES.items():
            programs = u.trials(w[r], directions)
            responses = [s.evidence(pair, programs, n) for pair in panels]
            if g == 3 and digest([p.tolist() for p in responses]) != record[r]["self"]["observed"]:
                raise ValueError("different teacher inputs at first possible change")
            w[r] = u.update(actor[r], w[r], u.bank((programs, y) for y in responses))
            log[r] = w[r].tolist()
        trail.append(log)
    return w, trail


def teach(saved, pairs, fresh, programs, n):
    tests = [s.evidence(pair, programs, n) for pair in pairs]
    upper = u.bank((programs, costs) for costs in tests)
    lower = s.study(fresh, n)
    teachers = np.stack(list(saved.values()))
    step = u.update(teachers, u.BASE, upper)
    spread = u.update(teachers, u.BASE, separate(upper))
    params = {}
    for k in NAMES:
        w = spread if k in ("teacher", "both") else step
        m = separate(lower) if k in ("student", "both") else lower
        params[k] = u.update(w, 0, m)
    return (params, dict(raw=step.tolist(), spread=spread.tolist(),
                         spectrum=[np.linalg.svd(m, compute_uv=False).tolist()
                                   for m in [upper, separate(upper), lower, separate(lower)]],
                         tests=digest([v.tolist() for v in tests])))


def course(key, trace, old, fixed):
    programs = u.trials(u.BASE, u.directions(trace))
    pairs, ids = zip(*(s.panel(seed(key, "blank", j)) for j in range(2)))
    fresh, fid = s.lesson(seed(key, "new"), s.PRACTICE)
    pupils, info = {}, {}
    for r, n in s.REGIMES.items():
        saved = dict(s.judges(old["logs"], r), first=fixed[r])
        result, info[r] = teach(saved, pairs, fresh, programs, n)
        for name, students in result.items():
            pupils.update({f"{r}-{name}-{k}": v for k, v in zip(saved, students, strict=True)})
    return pupils, dict(draw=trace, inputs=ids, fresh=fid, resets=info, order=list(saved),
                        solvers={k: w.tolist() for k, w in pupils.items()})


def analyze(transfer):
    out = {}
    if (set(transfer["order"]) != set(transfer["results"])
            or len(transfer["order"]) != len(transfer["results"])):
        raise ValueError("invalid recorded solver order")
    picks = dict(zip(transfer["order"], np.array(transfer["picks"]), strict=True))
    for r in s.REGIMES:
        for name in NAMES:
            prefix = f"{r}-{name}-"
            checks = s.check(transfer["results"], r, name)
            row = transfer["results"][prefix+"self6"]["passes"]
            base = transfer["results"][prefix+"first"]["passes"]
            checks["first"] = (all(row[k]["mean"]-base[k]["mean"] >= .02 for k in ("1", "4"))
                               and row["1"]["d"] > base["1"]["d"])
            diff = {k: int(np.sum(picks[prefix+"self6"] != picks[prefix+k]))
                    for k in ("first", "static", "flat", "g0")}
            out[prefix[:-1]] = dict(checks=checks, changed=diff)
    return out


def run():
    start = perf_counter()
    src = "self-update-7001.json"
    raw = (HERE/src).read_bytes()
    config = offspring.start(["TRANSMIT.md", src])
    if config["sources"][src] != sha256(raw).hexdigest():
        raise ValueError("source changed")
    old = json.loads(raw)
    if digest(old["logs"]) != old["history"]:
        raise ValueError("history mismatch")
    first, trace = control(old)
    print("first frozen", digest(trace), flush=True)
    writer = u.Directions()
    cohorts = [course(seed(KEY, "course", j), writer.propose(seed(KEY, "new", j), 0), old, first)
               for j in range(s.BLOCKS)]
    schools = [record for _, record in cohorts]
    locked = digest(schools)
    print("frozen", locked, flush=True)
    transfer = s.exam([(p, s.target(seed(KEY, "exit", j), p)) for j, (p, _) in enumerate(cohorts)])
    transfer["order"] = list(transfer["results"])
    report = analyze(transfer)
    return dict(key=KEY, config=config, first=trace, setup=writer.setup,
                seconds=perf_counter()-start, courses=schools, frozen=locked, transfer=transfer, report=report)


if __name__ == "__main__":
    path = HERE/f"transmit-{KEY}.json"
    if path.exists():
        raise FileExistsError(path)
    result = run()
    with path.open("x") as f:
        print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)
    for name, row in result["report"].items():
        print(name, row["changed"], sum(row["checks"].values()))
