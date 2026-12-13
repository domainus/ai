"""Transfer of a learned experiment designer through one, then two, erased students."""
import numpy as np

from . import curriculum as t


class School:
    def __init__(self, rows):
        self.blocks = [t.Block(rows[i:i+t.GROUP]) for i in range(0, len(rows), t.GROUP)]
        self.rows = rows

    def buy(self, weights, cases):
        arms = [weights] * len(self.blocks)
        if np.ndim(weights) == 2:
            arms = np.split(weights, len(self.blocks))
        choices = [block.fund(w) for w, block in zip(arms, self.blocks, strict=True)]
        scores = np.split(t.labels(self.rows, "source", cases), len(self.blocks))
        outputs = [b.teach(x, y) for b, x, y in zip(self.blocks, choices, scores, strict=True)]
        return np.vstack([z[0] for z in outputs]), np.concatenate(choices), np.concatenate([z[1] for z in outputs])


def ready(paths, school, relay, application):
    first, second = School(school), School(relay)
    tests = t.application(application)
    def decide(w, cases):
        def solve(teachers):
            return t.choose(teachers, tests).tolist()
        student, pairs, margin = first.buy(w, cases)
        result = dict(pairs=pairs.tolist(), y=margin.tolist(), teacher=solve(np.array([w])),
                      true=solve(student), reverse=solve(-student))
        for label, raw in (("bare", student), ("prior", t.with_anchor(student)),
                           ("bare_reverse", -student), ("prior_reverse", t.with_anchor(-student))):
            learner, bought, feedback = second.buy(raw, cases)
            result[label] = dict(pairs=bought.tolist(), y=feedback.tolist(), picks=solve(learner))
        return result
    choices = {}
    for k, count in t.LABELS.items():
        choices[k] = dict(g0=decide(t.INITIAL, count))
        for arm, trajectory in paths[k].items():
            for i, row in enumerate(trajectory, 1):
                if arm == "self" or i == t.STEPS:
                    choices[k][f"{arm}{i}"] = decide(row["rule"], count)
    return choices


def measure(records, data):
    long = np.array(data, dtype=np.int64)
    rows = np.arange(len(long))

    def rates(ids):
        selected = long[rows, ids]
        return dict(hits=int(selected.sum()), starts=selected.size*t.e.ATTEMPTS,
                    passes=t.e.measure(selected, t.e.SIZES))

    summary = {}
    for label, row in records.items():
        def changes(key):
            return int(np.sum(np.array(row[key]["pairs"]) != row[key+"_reverse"]["pairs"]))
        summary[label] = dict(**{role: rates(row[role]) for role in ("true", "reverse", "teacher")},
                              **{role: rates(row[role]["picks"]) for role in
                                 ("bare", "bare_reverse", "prior", "prior_reverse")},
                              bare_changes=changes("bare"), prior_changes=changes("prior"),
                              tied=row["y"].count(0))
    return summary


def grade(paths, decisions, data, valid):
    results = {}
    for k, actions in decisions.items():
        report = measure(actions, data)
        def metric(label, role="true", j="1", field="mean"):
            return report[label][role]["passes"][j][field]

        final = "self6"
        visits = ["g0"]+[f"self{i}" for i in range(1, 7)]
        changed = [sum(i != j for i, j in zip(a["pairs"], b["pairs"], strict=True))
                   for a, b in zip(paths[k]["self"], paths[k]["first"], strict=True)]
        claims = dict(above_start=metric(final)>metric("g0"),
                      effect=metric(final)>metric("source6"),
                      orientation=metric(final)-metric(final, "reverse") >= .10,
                      invariant=all(v["bare_changes"] == 0 for v in report.values()),
                      sensitivity=report[final]["prior_changes"] >= 6,
                      transmitted=metric(final, "prior") > metric(final, "prior_reverse"))
        gates = dict(valid=valid, changed=any(changed[2:]),
                     rising=sum(metric(a)<metric(b) for a, b in zip(visits, visits[1:])) >= 3,
                     retained=metric(final, j="16") >= metric("g0", j="16"),
                     first=metric(final)-metric("first6") >= .01,
                     source=metric(final)-metric("source6") >= .01,
                     prior=metric(final, "prior")-metric("g0", "prior") >= .01,
                     prior_effect=metric(final, "prior")-metric(final, "prior_reverse") >= .01)
        for baseline in ("g0", "static6", "flat6"):
            gates[baseline+"_d"] = metric(final, field="d") > metric(baseline, field="d")
            for j in ("1", "4"):
                gates[baseline+"_"+j] = metric(final, j=j)-metric(baseline, j=j) >= .02
        results[k] = dict(report=report, claims=claims, gates=gates, passed=all(gates.values()),
                          changed=changed)
    return results
