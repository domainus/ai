"""Public self-application and the two-split reset experiment."""
import argparse
import json
from time import perf_counter

import numpy as np

from . import autodidact as u, intervene, offspring
from .assay import RUNGS
from .domain import HERE, seed
from .pilot import ATTEMPTS, digest, measure

STEPS = 6
BLOCKS = 6
PRACTICE = 8
TEACH = 12
EXAM = 16
REGIMES = {"full": 4, "one": 1}
ARMS = ("self", "static", "flat", "ridge", "rotated")
DEV = (6, 10, 14)
BONUS = (2*intervene.SMALL+len(RUNGS)*ATTEMPTS-1)//(len(RUNGS)*ATTEMPTS)


def scores(x, w):
    return (u.standard(x) @ w.T).argmax(0)


def lesson(key, n):
    rows, records = [], []
    for j in range(n):
        task = intervene.build(seed(key, j))
        cost = task.test("public", DEV, REGIMES["full"], u.CAP)
        rows.append((task.x, cost))
        records.append(digest([task.x.tolist(), cost.tolist()]))
    return rows, digest(records)


def panel(key):
    a, ad = lesson(seed(key, "teach"), PRACTICE)
    b, bd = lesson(seed(key, "prove"), TEACH)
    return (a, b), (ad, bd)


def study(rows, tries):
    return u.bank((x, c[:, :tries].reshape(-1, len(x)).T) for x, c in rows)


def evidence(pair, programs, tries):
    a, b = pair
    students = u.update(programs, 0, study(a, tries))
    out = []
    for x, costs in b:
        selected = scores(x, students)
        out.append(costs[:, :tries, selected].reshape(-1, len(programs)).T)
    return np.hstack(out)


def train(writer, key):
    live = {r: dict.fromkeys(ARMS, u.BASE) for r in REGIMES}
    pooled = {r: [] for r in REGIMES}
    logs = []
    for g in range(1, STEPS+1):
        trace = writer.propose(key, g)
        edits = u.directions(trace)
        groups, ids = zip(*(panel(seed(key, "learn", g, j)) for j in range(2)))
        log = dict(draw=trace, lessons=ids)
        for r, n in REGIMES.items():
            log[r] = {}
            for arm, old in live[r].items():
                anchor = u.BASE if arm == "flat" else old
                programs = u.trials(anchor, edits)
                observed = [evidence(data, programs, n) for data in groups]
                costs = [np.roll(y, 1, axis=0) for y in observed] if arm == "rotated" else observed
                batch = [(programs, y) for y in costs]
                if arm == "flat":
                    pooled[r].extend(batch)
                    batch = pooled[r]
                actor = {"ridge": u.RIDGE, "flat": u.BASE, "static": u.BASE}.get(arm, old)
                operator = u.bank(batch)
                value = u.update(actor, anchor, operator)
                alt = u.update(u.BASE, anchor, operator)
                live[r][arm] = value
                log[r][arm] = dict(after=value.tolist(), wins=[(c <= u.CAP).sum(1).tolist() for c in observed],
                                   same_state_step_from_base=alt.tolist(), observed=digest([c.tolist() for c in observed]))
        logs.append(log)
        print("revision", g, *[round(log[r]["self"]["after"][0], 4) for r in REGIMES], flush=True)
    return logs


def contrast(logs, r):
    """Stop at first parameter divergence. Later arms may see different data."""
    for g, entry in enumerate(logs, 1):
        x, z = (entry[r][k] for k in ("self", "static"))
        if x["observed"] != z["observed"] or x["same_state_step_from_base"] != z["after"]:
            raise ValueError("contrast was not from the same state")
        if x["after"] != z["after"]:
            return g
    return None


def judges(logs, regime):
    return dict(g0=u.BASE, least_squares=u.RIDGE, saved_steps=u.COST,
                **{arm: np.array(logs[-1][regime][arm]["after"]) for arm in ARMS[1:]},
                **{f"self{g}": np.array(item[regime]["self"]["after"])
                   for g, item in enumerate(logs, 1)})


def course(key, trace, logs):
    """No assessment host exists in this function. Every cohort starts over."""
    programs = u.trials(u.BASE, u.directions(trace))
    pairs, ids = zip(*(panel(seed(key, "blank", j)) for j in range(2)))
    fresh, fid = lesson(seed(key, "new"), PRACTICE)
    pupils, audit = {}, {}
    for r, n in REGIMES.items():
        saved = judges(logs, r)
        params = np.stack(list(saved.values()))
        tests = [evidence(pair, programs, n) for pair in pairs]
        basis = u.bank((programs, y) for y in tests)
        derivative = u.update(params, u.BASE, basis)
        # A direct transfer retains the teacher. A double transfer keeps only its new student teacher.
        bank = study(fresh, n)
        for name, teachers in (("direct", params), ("double", derivative)):
            solvers = u.update(teachers, 0, bank)
            pupils.update({f"{r}-{name}-{k}": v for k, v in zip(saved, solvers, strict=True)})
        audit[r] = dict(programs=derivative.tolist(), tests=digest([x.tolist() for x in tests]),
                        wins=[(x <= u.CAP).sum(1).tolist() for x in tests])
    return pupils, dict(draw=trace, inputs=ids, fresh=fid, resets=audit,
                        solvers={k: w.tolist() for k, w in pupils.items()})


def target(key, pupils):
    out = []
    for i in range(EXAM):
        task = intervene.build(seed(key, i), True)
        picks = scores(task.x, np.stack(list(pupils.values()))).tolist()
        # Fixed no-probe baseline. Prefer the first type with no two-sided singletons.
        control = int(task.x[:, 3].argmax())
        picks.extend([control, control])
        out.append((task, picks))
    return out


def exam(blocks):
    names = list(blocks[0][0])+["simple", "extra"]
    tasks = [pair for _, panel_ in blocks for pair in panel_]
    picks = np.array([p for _, p in tasks])
    lock = digest(picks.tolist())
    caps = np.array([u.CAP]*(len(names)-1)+[u.CAP+BONUS])
    rows, optimal = [], []
    for task, chosen in tasks:
        cost = task.test("transfer", RUNGS, ATTEMPTS, u.CAP+BONUS)
        rows.append((cost[:, :, chosen] <= caps).sum(1))
        optimal.append(int((cost <= u.CAP).sum((0, 1)).max()))
    results = {}
    for k, counts in zip(names, np.stack(rows).transpose(2, 0, 1), strict=True):
        results[k] = dict(passes=measure(counts, RUNGS), hits=counts.tolist(), gap=0)
    return dict(results=results, lock=lock, picks=picks.T.tolist(), school_optimum=sum(optimal))


def check(results, r, how):
    def metric(arm, k="1", field="mean"):
        key = arm if arm in ("simple", "extra") else f"{r}-{how}-{arm}"
        return results[key]["passes"][k][field]
    curve = [metric("g0")]+[metric(f"self{g}") for g in range(1, STEPS+1)]
    end = f"self{STEPS}"
    out = dict(growth=sum(x < y for x, y in zip(curve, curve[1:])) >= 3,
               retention=metric(end, "16") >= metric("g0", "16"))
    for ctrl in ("g0", "least_squares", "saved_steps", *ARMS[1:], "simple", "extra"):
        out[ctrl] = (all(metric(end, k)-metric(ctrl, k) >= .02 for k in ("1", "4"))
                     and metric(end, "1", "d") > metric(ctrl, "1", "d"))
    return out


def run(key):
    start = perf_counter()
    config = offspring.start(["SELF_UPDATE.md"])
    writer = u.Directions()
    logs = train(writer, key)
    history = digest(logs)
    courses = [course(seed(key, "course", j), writer.propose(seed(key, "new", j), 0), logs)
               for j in range(BLOCKS)]
    schools = [d for _, d in courses]
    frozen = digest(schools)
    print("frozen", frozen, flush=True)
    transfer = exam([(p, target(seed(key, "exit", j), p)) for j, (p, _) in enumerate(courses)])
    checks = {f"{r}-{how}": check(transfer["results"], r, how)
              for r in REGIMES for how in ("direct", "double")}
    first_change = {r: contrast(logs, r) for r in REGIMES}
    draws = (STEPS+BLOCKS)*writer.batch
    return dict(key=key, config=config, setup=writer.setup, logs=logs, history=history, first_change=first_change,
                courses=schools, frozen=frozen, seconds=perf_counter()-start, checks=checks,
                model=dict(draws=draws, padded=draws*writer.window, output=draws*len(writer.grammar)),
                transfer=transfer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    dest = HERE/f"self-update-{args.seed}.json"
    if dest.exists():
        raise FileExistsError(dest)
    report = run(args.seed)
    with dest.open("x") as f:
        print(json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)
    for name, entry in report["checks"].items():
        print(name, entry)
