"""A short-trial evaluator allocates the only full challenge to its own replacement."""
import numpy as np

from . import reviewer as r

ARMS = ("self", "static", "first", "same", "flat", "specialist")
JURIES = {"strong": 18, "noisy": 6}
STEPS = 6
WIDTH = 36
COUNT = 6


def select(key, g, tests, laws, current, teacher, arm):
    drafts = r.decode(laws[g-1])
    whole = arm == "flat"
    rules = r.challengers((key, g), drafts, None if whole else current)
    rank = tests.nominate(teacher, [current]+rules, COUNT*g, arm == "same")
    i = 1+int(rank[1:].argmax())
    return dict(teacher=teacher, rank=rank.tolist(), funded=i, challenger=rules[i-1])


def decide(tests, n, current, row, query):
    # Grade only the incumbent and the funded challenger.
    pay = [query(tests.solve(rule)[:n]) for rule in (current, row["challenger"])]
    take = pay[1] > pay[0]
    return dict(**row, pay=pay, accepted=take, rule=row["challenger"] if take else current)


def discover(key, data, laws):
    first = {}
    paths = {k: {name: [] for name in ARMS} for k in JURIES}
    for g in range(1, STEPS+1):
        n = COUNT*g
        tests = bank(key, data[:n])
        jury = np.asarray([x["full"] for x in data[:n]])
        for regime, count in JURIES.items():
            def query(ids):
                return int(jury[tests.rows, ids, :count].sum())

            for name, path in paths[regime].items():
                current = path[-1]["rule"] if path else r.INITIAL
                teacher = dict(self=current, same=current, flat=r.INITIAL, static=r.INITIAL,
                               first=first.get(regime, r.INITIAL), specialist=r.MIXTURE)[name]
                row = select(key, g, tests, laws, current, teacher, name)
                step = decide(tests, n, current, row, query)
                if name == "first" and step["accepted"]:
                    first.setdefault(regime, step["rule"])
                path.append(step)
    return paths


def bank(key, data):
    groups = np.array([d["scores"] for d in data], dtype=np.int64)
    return r.Bank(key, groups[:, 0], groups[:, 1] if groups.shape[1] == 2 else None)


def snapshots(history):
    return {f"{k}/{name}/{i}": rule for k, paths in history.items() for name, path in paths.items()
            for i, rule in enumerate([r.INITIAL]+[row["rule"] for row in path])}


def ready(key, history, teaching, materials, application):
    school = bank(r.e.seed(key, "replication"), teaching)
    serve = bank(r.e.seed(key, "deployment"), application)
    versions = snapshots(history)
    versions["mixture"] = r.MIXTURE
    direct = {k: serve.solve(v).tolist() for k, v in versions.items()}
    transfer = []
    for i, trace in enumerate(materials):
        rules = r.challengers((key, "new", i), r.decode(trace))
        # On the next design task supply only the short tests. No full label.
        ranks = {k: school.nominate(v, rules, len(teaching)).tolist()
                 for k, v in versions.items() if "/self/" in k or k == "mixture"}
        transfer.append(dict(rank=ranks, solvers=[serve.solve(q).tolist() for q in rules]))
    return dict(direct=direct, transfer=transfer)


def report(history, choices, counts, certificates):
    rows = np.arange(len(counts))
    hits = np.asarray(counts)
    direct = {}
    for k, picks in choices["direct"].items():
        selected = hits[rows, picks]
        direct[k] = dict(hits=int(selected.sum()), passes=r.e.measure(selected, r.e.SIZES))
    offers = choices["transfer"]
    target = hits.sum(-1)
    pay = np.array([target[rows, row["solvers"]].sum(-1) for row in offers])
    teacher = {k: int(sum(p[int(np.argmax(row["rank"][k]))] for p, row in zip(pay, offers, strict=True)))
               for k in offers[0]["rank"]}
    uniform = int(pay.sum())
    direct_starts = hits.shape[0]*hits.shape[-1]*r.e.ATTEMPTS
    trials = direct_starts*len(offers)
    verdicts = {}
    for k in JURIES:
        def direct_row(arm, i=STEPS):
            return direct[f"{k}/{arm}/{i}"]

        t = [teacher[f"{k}/self/{g}"] for g in range(STEPS+1)]
        path = history[k]["self"]
        accepted = [g for g, row in enumerate(path, 1) if row["accepted"]]
        first = accepted[0] if accepted else 0
        live = [direct_row("self", g) for g in range(STEPS+1)]
        final = live[-1]
        test = dict(rising=sum(x["hits"] < y["hits"] for x, y in zip(live, live[1:])) >= 3,
                    retention=final["passes"]["16"]["mean"] >= live[0]["passes"]["16"]["mean"],
                    valid=certificates[0][1] == certificates[1][0] == 0,
                    repeat=len([g for g in accepted if g < STEPS]) >= 2,
                    first=final["hits"] > direct_row("first")["hits"],
                    mixed=final["hits"] > direct["mixture"]["hits"],
                    next_initial=100*(t[-1]-t[0]) >= trials,
                    next_first=100*(t[-1]-t[first]) >= trials,
                    next_uniform=100*(WIDTH*t[-1]-uniform) >= WIDTH*trials)
        for arm in ("static", "flat"):
            ref = direct_row(arm)["passes"]
            test[arm+"_difficulty"] = final["passes"]["1"]["d"] > ref["1"]["d"]
            for j in ("1", "4"):
                test[arm+"_"+j] = final["passes"][j]["mean"]-ref[j]["mean"] >= .02
        verdicts[k] = dict(accepted=accepted, tests=test, passed=all(test.values()))
    return dict(direct=direct, hits=teacher, uniform=uniform, direct_starts=direct_starts,
                next_starts=trials, verdicts=verdicts, passed=all(z["passed"] for z in verdicts.values()))
