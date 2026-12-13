"""Exact uniform-shortlist curves on the two recorded levels of public 4B."""

from fractions import Fraction
from math import comb
import json

import numpy as np

from . import programs as p, abstraction as a


def weights(n):
    return np.array([[comb(i, m) for i in range(n)] for m in range(n)], dtype=object)


def curve(values):
    return [Fraction(sum(int(x)*comb(i, m) for i, x in enumerate(values)), comb(len(values), m+1))
            for m in range(len(values))]


def surface(u):
    n, k = u.shape
    x, y = weights(n), weights(k)
    mat = x @ u.astype(object) @ y.T
    return [[Fraction(int(t), comb(n, i+1)*comb(k, j+1)) for j, t in enumerate(row)]
            for i, row in enumerate(mat)]


def order(scores):
    """Worst to best. For equal scores a smaller original index ranks higher."""
    return np.argsort(-scores, kind="stable")[::-1]


def rerank(d):
    key, data = d["seed"], d["data"]
    app = p.Exercises(key, "application", data["application"])
    exercise = p.Exercises(key, "teaching", data["teaching"])
    secondary = np.asarray(d["outputs"]["higher"])
    teachers = p.teachers(d["history"])
    counts = {k: np.zeros((36, 36), dtype=np.int64) for k in teachers}
    exams = {k: np.zeros(36, dtype=np.int64) for k in teachers}
    for lesson, log in enumerate(d["choices"]["lessons"]):
        pending = p.pending(key, lesson, log["train"])
        answers, utilities = [], []
        for rule in pending:
            ranked = [app.tie[i, order(a.predict(rule, fit))] for i, fit in enumerate(app.fits)]
            assert np.array_equal(np.asarray(ranked)[:, -1], app.deploy(rule))
            utilities.append(np.take_along_axis(secondary, np.asarray(ranked), 1).sum(0))
            answers.append(exercise.grade(rule, 6, 18))
        for k, teacher in teachers.items():
            ix = order(p.train(teacher, log["train"], pending))
            assert ix[-1] == log["pick"][k]
            counts[k] += np.asarray(utilities)[ix]
            exams[k] += np.asarray(answers)[ix]
    return counts, exams


def analyze(d):
    counts, exams = rerank(d)
    analysis = {}
    for k, array in counts.items():
        v = surface(array)
        assert all(row[0] == v[0][0] for row in v)
        assert v[-1][-1] == sum(d["result"]["higher"][k])
        assert 36*v[0][-1] == d["result"]["uniform_sum"]
        school = curve(exams[k])
        lift = school[-1]-school[0]
        full = [row[-1] for row in v]
        delta = full[-1]-full[0]
        interaction = full[-1]-full[3]-v[-1][3]+v[3][3]
        analysis[k] = dict(exercise=school, surface=v, gain=delta, interaction=interaction,
                           predictions=[lift > 0, 2*lift > delta, full[3] > full[0], full[3] > full[-1]])
    return analysis


if __name__ == "__main__":
    record = json.loads((p.e.HERE/"relearn-5901.json").read_bytes())
    for label, row in analyze(record).items():
        scores = [v[-1] for v in row["surface"]]
        print(label, "school", round(float(row["exercise"][-1]-row["exercise"][0]), 3),
              "application", [round(float(scores[j]), 3) for j in (0, 3, 15, 35)],
              "peak width", scores.index(max(scores))+1,
              "interaction", round(float(row["interaction"]), 3), row["predictions"])
