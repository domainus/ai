"""One public screen of self-application on a fixed tape, before editing the rule."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import crew, dialect_law as dl, dialects, gradient_rule as rule, gradient_tape as gt
from . import profile_batch as pb, profile_rule as pr
from .domain import HERE, seed
from .market_trial import save
from .pilot import measure, digest

KEY = 7601
D = 12
NOISE = .9
BITS, VOTES = 10, 9
PANELS, SITES = 48, 2
FIT, VALID, N = 72, 16, 24
RUNGS = (16, 20, 24, 27, 30, 32)
CONTROLS = ("G0", "extra", "none", "static", "first", "dense", "sparse")


def panel(key):
    return gt.channel(seed(key, "panel"), BITS, VOTES)


def data(key, role, truth, b, n=N):
    return gt.draw(seed(key, role), truth, b, n, D, NOISE)[0].edges()


def lock(key):
    rules, records = [], []
    for i in range(PANELS):
        k = seed(key, i)
        f = panel(k)
        fit, judge = data(k, "fit", f, FIT), data(k, "judge", f, VALID)
        weights, meta = rule.estimate(fit, judge, len(f), VOTES)
        records.append(dict(commit={a:rule.fingerprint(h) for a, h in weights.items()},
                            fit=rule.fingerprint(fit.gram), history=meta))
        rules.append(weights)
    sources = {p.name:sha256(p.read_bytes()).hexdigest() for p in HERE.iterdir()
               if p.suffix in (".py", ".cpp") or p.name == "REWEIGHT.md"}
    return rules, dict(seed=key, sources=sources, panels=records, numpy=np.__version__)


def grade(job):
    key, u, students, rungs, budget = job
    work = {a:[] for a in students}
    for m in rungs:
        t, _ = dialects.example(seed(key, m, "jobs"), 2*u, 28, 5, m)
        solo = pb.School([dl.Exercise(t, t, np.zeros(D), None, key)])
        local = pr.trajectory(solo, pr.baseline("local"), np.eye(D))[0][0]
        for a, vector in students.items():
            field = local+t.z@vector
            _, cost = t.search(seed(key, m, "tie"), field, n=16, factor=budget.get(a, 2))
            work[a].append(cost.sum(0))
    return work


def solve(pool, jobs, rungs=RUNGS):
    results = list(pool.map(grade, jobs))
    summary = {}
    for a in results[0]:
        cost = np.array([r[a] for r in results])
        counts = cost[:, :, 0].tolist()
        summary[a] = dict(counts=counts, work=cost.sum((0, 1)).tolist(),
                          passes=measure(counts, rungs))
    return summary


def calibration(key, truth, weights, groups=40):
    # A single, untouched batch can test fixed learned rules jointly.
    e = data(key, "calibration", truth, groups)
    values = {}
    for a, h in weights.items():
        mu, var = gt.moments(D, N, groups, NOISE, h, h, truth)
        values[a] = dict(c=float(np.mean(h*truth)), predicted=mu, variance=var,
                         realized=e.objective(h))
    return values


def monitor(pool, key, rules):
    jobs, checks = [], []
    for i, weights in enumerate(rules):
        k = seed(key, i)
        f = panel(k)
        weights = dict(weights, decoded=f)
        checks.append(calibration(k, f, weights))
        practice, u = gt.draw(seed(k, "student"), f, SITES, 48, D, NOISE)
        trained = {a:practice.direction(h) for a, h in weights.items()}
        trained.update(none=np.zeros_like(u), extra=trained["G0"])
        for j in range(SITES):
            students = {a:v[j] for a, v in trained.items()}
            jobs.append((seed(k, "challenge", j), u[j], students, RUNGS, {"extra":4}))
    summary = solve(pool, jobs)
    for a in checks[0]:
        rows = [c[a] for c in checks]
        v = sum(r["variance"] for r in rows)
        err = sum(r["realized"]-r["predicted"] for r in rows)
        summary[a].update(alignment=float(np.mean([r["c"] for r in rows])),
                          residual=float(err/np.sqrt(v)))
    return summary, checks


def screen(summary):
    def metric(a, k="1", item="mean"):
        return summary[a]["passes"][k][item]

    verdict = {}
    for k in ("1", "4"):
        rate = [metric(f"G{i}", k) for i in range(7)]
        verdict["steps"+k] = sum(a < b for a, b in zip(rate, rate[1:])) >= 3
        verdict["margin"+k] = all(rate[-1]-metric(a, k) >= .02 for a in CONTROLS)
    verdict["depth"] = all(metric("G6", "1", "d") > metric(a, "1", "d") for a in CONTROLS)
    verdict["retain"] = metric("G6", "16") >= metric("G0", "16")
    verdict["alignment"] = summary["G6"]["alignment"] >= .70
    verdict["calibration"] = all(abs(r.get("residual", 0)) <= 4 for r in summary.values())
    return verdict


def main():
    path, output = (HERE/f"gradient-{role}-{KEY}.json" for role in ("rules", "hits"))
    if path.exists() or output.exists():
        raise FileExistsError("spent")
    t = perf_counter()
    crew.kernel()
    weights, record = lock(KEY)
    record["seconds"] = perf_counter()-t
    save(path, record)
    print("locked", digest(record), round(record["seconds"], 2))
    with ThreadPoolExecutor(7) as pool:
        summary, checks = monitor(pool, KEY, weights)
    verdict = screen(summary)
    elapsed = perf_counter()-t
    save(output, dict(lock=digest(record), calibration=checks, summary=summary,
                      screen=verdict, seconds=elapsed))
    for a, v in summary.items():
        print(a, round(v.get("alignment", 0), 4), v["work"][0],
              [round(m["mean"], 4) for m in v["passes"].values()], v["passes"]["1"]["d"])
    print(verdict, round(elapsed, 2))


if __name__ == "__main__":
    main()
