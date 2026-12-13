"""Public teacher transfer. No scorer result goes back to a fitted procedure."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import crew, gradient_trial as assignment, updater as up
from .domain import HERE, seed
from .gradient_rule import fingerprint
from .market_trial import save
from .pilot import digest
from .profile_batch import dot, unit

KEY = 7701
ROWS, WIDTH, STUDENT, D = 96, 96, 48, 12
B, N, SITES, Q = 16, 24, 2, .9


def parents(key):
    rng = np.random.default_rng(seed(key, "parent"))
    truth = up.panel(rng, ROWS, WIDTH, .2)
    pairs = []
    for _ in range(6):
        u = unit(rng.normal(size=(ROWS, B, D)))
        x, y = [up.tape(rng, truth, u, N, Q) for _ in range(2)]
        pairs.append((x, y, u))
    rules = up.fit(pairs, up.axis(ROWS, WIDTH))
    return {**rules, "exchange":np.roll(rules["G6"], ROWS//2, axis=0), "known":truth}, truth


def children(key, rules, truth):
    rng = np.random.default_rng(seed(key, "new verifier"))
    target = unit(rng.normal(size=(ROWS, STUDENT)))
    u = unit(rng.normal(size=(ROWS, B, D)))
    x = up.tape(rng, target, u, N, Q)
    y = up.tape(rng, truth, u, N, Q)
    kids, logs = {}, {}
    for a, w in rules.items():
        raw = up.teach(x, y, w)
        along = dot(raw, target)
        across = dot(raw, raw)-along**2
        kids[a] = unit(raw)
        rho = dot(truth, w)
        mu, var, err = up.teach_moments(rho, D, STUDENT, N, N, B, Q)
        logs[a] = dict(parent=fingerprint(w), child=fingerprint(kids[a]),
                       rho=rho.tolist(), alignment=dot(kids[a], target).tolist(),
                       mean=along.tolist(), perpendicular=across.tolist(),
                       prediction=[np.mean(mu), np.mean(err)],
                       residual=float(np.sum(along-mu)/np.sqrt(np.sum(var))))
    kids["clean"] = unit(up.back(x, u))
    kids["given"] = target
    return kids, target, logs


def tasks(key, kids, target):
    rng = np.random.default_rng(seed(key, "solver"))
    u = unit(rng.normal(size=(ROWS, SITES, D)))
    x = up.tape(rng, target, u, 48, Q)
    fitted = {a:unit(up.apply(x, w)) for a, w in kids.items()}
    fitted.update(extra=fitted["G0"], local=np.zeros_like(u))
    for i in range(ROWS):
        for j in range(SITES):
            solvers = {a:t[i, j] for a, t in fitted.items()}
            yield seed(key, "transfer", i, j), u[i, j], solvers, assignment.RUNGS, {"extra":4}


def checks(results, logs):
    def rate(a, k, name="mean"):
        return results[a]["passes"][k][name]

    out = {}
    for k in ("1", "4"):
        path = [rate(f"G{i}", k) for i in range(7)]
        out[f"rise{k}"] = sum(u < v for u, v in zip(path, path[1:])) >= 3
        out[f"feedback{k}"] = all(path[-1]-rate(a, k) >= .02
                                 for a in ("G0", "first", "fixed", "pool", "extra", "exchange", "local"))
        out[f"spectral{k}"] = path[-1]-rate("spectral", k) >= .02
    out["depth"] = all(rate("G6", "1", "d") > rate(a, "1", "d")
                       for a in ("G0", "first", "fixed", "pool", "extra", "exchange", "local", "spectral"))
    out["retain"] = rate("G6", "16") >= rate("G0", "16")
    out["calibration"] = max(abs(v["residual"]) for v in logs.values()) <= 4
    out["predict"] = (np.mean(logs["G6"]["rho"]) > .7 and
                      np.mean(logs["G6"]["alignment"])-np.mean(logs["first"]["alignment"]) > .05 and
                      np.mean(logs["spectral"]["rho"]) > np.mean(logs["G6"]["rho"]))
    return {a:bool(t) for a, t in out.items()}


def main():
    path = HERE/f"updater-rules-{KEY}.json"
    output = HERE/f"updater-hits-{KEY}.json"
    if path.exists() or output.exists():
        raise FileExistsError("spent")
    t = perf_counter()
    crew.kernel()
    rules, truth = parents(KEY)
    kids, target, logs = children(KEY, rules, truth)
    sources = {p.name:sha256(p.read_bytes()).hexdigest() for p in HERE.iterdir()
               if p.suffix in (".py", ".cpp") or p.name == "UPDATER.md"}
    lock = dict(seed=KEY, logs=logs, ids={a:fingerprint(w) for a, w in kids.items()},
                sources=sources, numpy=np.__version__, seconds=perf_counter()-t)
    save(path, lock)
    print("Locked", digest(lock))
    for name, v in logs.items():
        print(name, *(round(float(np.mean(v[f])), 4) for f in ("rho", "alignment", "residual")))
    with ThreadPoolExecutor(7) as pool:
        scores = assignment.solve(pool, tasks(KEY, kids, target))
    verdict = checks(scores, logs)
    elapsed = perf_counter()-t
    save(output, dict(lock=digest(lock), scores=scores, verdict=verdict, seconds=elapsed))
    for a, v in scores.items():
        print(a, v["work"][0], [round(m["mean"], 4) for m in v["passes"].values()],
              v["passes"]["1"]["d"])
    print(verdict, round(elapsed, 2))


if __name__ == "__main__":
    main()
