"""Controlled substitution on retired public teaching traces. No policy fitting or model draws."""
import json

import numpy as np

from . import swap_monitor as mon, swap_panel as sp, swap_teaching as st
from .acquisition import training_cases, SHOTS
from .domain import HERE, seed
from .swap_results import read

ANCHORS = ("static6", "g0")


def extract(cases, choices):
    pairs = list(zip(cases, choices, strict=True))
    return np.array([c.x[j] for c, j in pairs]), np.array([c.gains[j] for c, j in pairs])


def lesson_effect(cases, a, b):
    """Compare a_i vs b_i after a-prefix. Omit suffix for immediate, hold b-suffix for final."""
    x, y = extract(cases, a)
    v, z = extract(cases, b)
    if x.shape != v.shape or not len(y):
        raise ValueError("empty or mismatched traces")
    long, short = [sp.ridge(v, z)], []
    for i in range(len(x)):
        short.extend([sp.ridge(np.vstack([x[:i], v[i]]), np.r_[y[:i], z[i]]),
                      sp.ridge(x[:i+1], y[:i+1])])
        long.append(sp.ridge(np.vstack([x[:i+1], v[i+1:]]), np.r_[y[:i+1], z[i+1:]]))
    return np.array(short+long)


def costs(panel, scores, chunk=64):
    # Small tiles keep the flat candidate arrays bounded.
    totals = []
    for first in range(0, len(scores), chunk):
        table = panel.x@scores[first:first+chunk].T
        totals.extend(panel.costs(table.round(9)).sum(0))
    return np.array(totals)


def response(panel, classes, n):
    w = np.array(classes)
    totals = costs(panel, w.reshape(-1, w.shape[-1])).reshape(w.shape[:-1])
    prefix, end = totals[:, :2*n], totals[:, 2*n:]
    deltas = prefix[:, ::2]-prefix[:, 1::2]
    gains = -np.diff(end, axis=1)
    if not np.array_equal(deltas[:, -1], gains[:, -1]):
        raise ArithmeticError("final lesson has no suffix")
    return deltas, gains, end


def summarize(immediate, terminal, end, changed):
    def metrics(t):
        return dict(by_position=t.sum(0).tolist(), total=int(t.sum()),
                    magnitude=int(np.abs(t).sum()), wins=int((t > 0).sum()))

    if (immediate[~changed] != 0).any() or (terminal[~changed] != 0).any():
        raise ArithmeticError("identical lessons changed scores")
    joint = (immediate != 0) & (terminal != 0)
    return dict(changed=int(changed.sum()), initial=int(end[:, 0].sum()), final=int(end[:, -1].sum()),
                both=int(joint.sum()), reversed=int((immediate*terminal < 0).sum()),
                erased=int(((immediate != 0) & (terminal == 0)).sum()),
                silent=int(((immediate == 0) & (terminal != 0)).sum()),
                early=metrics(immediate), terminal=metrics(terminal))


def replay(key):
    lesson, report = read(key)
    panel = sp.Batch(sp.practice(seed(key, "single block"), 2048))
    courses = [training_cases(seed(seed(key, "new school", i), "student", j), SHOTS)
               for i in range(st.SCHOOLS) for j in range(st.N_STUDENTS)]
    result = {}
    for role in ("double", "direct"):
        for mode in st.GRADES:
            for ref in ANCHORS:
                jobs, changed = [], []
                for i, school in enumerate(lesson["schools"]):
                    a, b = [school["trials"][school["ids"][mode+"/"+k]] for k in ("self6", ref)]
                    for j in range(st.N_STUDENTS):
                        path, other = a[role+"_choices"][j], b[role+"_choices"][j]
                        weights = lesson_effect(courses[len(jobs)], path, other)
                        np.testing.assert_allclose(weights[-1], a[role][j], atol=1e-12)
                        np.testing.assert_allclose(weights[2*SHOTS], b[role][j], atol=1e-12)
                        jobs.append(weights)
                        changed.append(np.array(path) != np.array(other))
                instant, terminal, end = response(panel, jobs, SHOTS)
                for col, k in ((-1, "self6"), (0, ref)):
                    delays, _ = mon.counts(report["data"], f"{role}/{mode}/{k}")
                    np.testing.assert_array_equal(end[:, col], delays)
                stat = summarize(instant, terminal, end, np.array(changed))
                result[f"{role}/{mode}/{ref}"] = stat
                print(role, mode, ref, stat["changed"], stat["both"], stat["reversed"],
                      stat["early"]["total"], stat["terminal"]["total"], flush=True)
    return result


if __name__ == "__main__":
    record = replay(st.KEY)
    with (HERE/"teaching-credit.json").open("x") as out:
        print(json.dumps(record, sort_keys=True, indent=1), file=out)
