"""Learn a branching policy from split interventions graded by its own continuation."""
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import cases as c, irreducible as ir
from .domain import seed
from .patches import Author
from .proposer import SIGN, DIGIT

RUNGS = tuple(range(2, 9))
REPEATS = 4
WORLDS = 16
BUDGET = 24
STEPS = 6
RESET_ORDER = ("initial", "heuristic", *(f"self.{k}" for k in range(1, STEPS+1)), "static", "first")
REGIMES = {"strong": 32, "short": 12}
ARMS = ("self", "static", "first", "expert")
ROOT = (0,)*19+(1,)
EXPERT = (2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 100, 100, 10000, 3, 0)
BASE = (3, 1, 0, 0, 1, 0, 0, 0, 0, 0)


class Tactics(Author):
    grammar = (SIGN, DIGIT, c.FEATURES)*4+("|",)
    distinct = (c.FEATURES,)
    window = 320

    def propose(self, key, g):
        question = f"""Design branching tactic batch {g} for short proofs that a graph has no three-coloring. Pick a nonedge u,v that maximizes a sum of four terms. We must prove both outcomes: merging the two vertices, and adding the missing edge. Vertices sharing an edge's two endpoints as neighbors are forced equal, producing contradictions if adjacent. Seek cascades in both outcomes.
Features for u,v: C common neighbors, D degree sum, M smaller degree, X absolute difference of degrees, P number of three-edge paths, T sum of triangle counts touching each endpoint, L total adjacent degree-three vertices counting both endpoints, H at least two common neighbors, B a three-edge path exists, R smaller triangle count.
Write four distinct signed terms, each a sign, one digit, a space, one feature letter. End with |."""
        _, trace = self.draw(key, g, question)
        return trace


def roster(trace):
    rules = [BASE, (0,)*len(BASE)]
    for word in trace["raw"]:
        if (len(set(word[2:12:3])) != 4
                or any(x not in ok for x, ok in zip(word, Tactics.grammar, strict=True))):
            raise ValueError("invalid tactic")
        w = [0]*len(c.FEATURES)
        for i in (0, 3, 6, 9):
            w[c.FEATURES.index(word[i+2])] = int(word[i:i+2])
        rules.append(tuple(w))
    if len(rules) != c.WIDTH:
        raise ValueError("tactic count")
    return tuple(rules)


def contrast(cost):
    x = np.asarray(cost, dtype=int)
    return np.sign(x[:, None]-x[None, :])[np.triu_indices(c.WIDTH, k=1)]


def fit(observations):
    """Only compare branches with a known strict order. Earlier observations are replayed."""
    deltas = []
    for x, cost in observations:
        q, f = np.asarray(cost), np.asarray(x, dtype=float)
        a, b = np.where(q[:, None] < q[None, :])
        deltas.extend(f[a]-f[b])
    if not deltas:
        return ROOT
    m = np.stack(deltas)
    s = np.sqrt(m.var(axis=0)+.2)
    a = m/s
    best = np.linalg.solve(a.T @ a+4*np.eye(c.DIMS), a.sum(axis=0))/s
    return tuple(int(v) for v in np.rint(10000*best/max(abs(best).max(), 1e-7)))


def build(args):
    key, size, shift = args
    # A rung increases the number of independently generated critical components.
    return ir.assemble(key, [16 if shift else 15]*size, shift=shift)


def panel(root, n, shift, pool):
    args = [(seed("parts", root, i, r), r, shift) for i in range(n) for r in RUNGS]
    return list(pool.map(build, args))


def lesson(args):
    graph, roster_, teachers, cap, key = args
    problem = c.Problem(graph)
    trials = {}
    for actor in dict.fromkeys(teachers):
        out = problem.teach(roster_, actor, cap, key)
        if out is None:
            # A unit proof is free and supplies no preference.
            c.verify(graph, (), cap)
            return None
        trials[actor] = out
    x = trials[teachers[0]]["x"]
    paths, rows = set(), []
    receipt = sha256()
    for rule in teachers:
        item = trials[rule]
        if item["x"] != x:
            raise AssertionError("unpaired moves")
        for cost, proof in zip(item["costs"], item["cases"], strict=True):
            if proof is not None:
                if proof not in paths:
                    c.verify(graph, proof, cap)
                    paths.add(proof)
                if len(proof) != cost:
                    raise ValueError("path length")
            elif cost != cap+1:
                raise ValueError("truncated")
        receipt.update(repr(item["cases"]).encode())
        rows.append(item["costs"])
    return dict(x=x, costs=rows, witnesses=receipt.hexdigest(), independent_checks=len(paths))


def coach(history, arm):
    if arm == "static":
        return ROOT
    if arm == "expert":
        return EXPERT
    if not history:
        return ROOT
    return history[0 if arm == "first" else -1]["policies"][arm]


def schooling(key, traces, pool):
    logs = {reg: [] for reg in REGIMES}
    examples = {(reg, arm): [] for reg in REGIMES for arm in ARMS}
    for g, trace in enumerate(traces, 1):
        root = seed("lesson", key, g)
        problems = panel(root, REPEATS, False, pool)
        menu = roster(trace)
        for mode, cap in REGIMES.items():
            tic = perf_counter()
            teachers = [coach(logs[mode], arm) for arm in ARMS]
            tasks = [(p, menu, teachers, cap, seed(root, "choice", j)) for j, p in enumerate(problems)]
            lessons = list(pool.map(lesson, tasks))
            policies, labels = {}, {}
            for i, arm in enumerate(ARMS):
                rows = [(s["x"], s["costs"][i]) for s in lessons if s is not None]
                db = examples[mode, arm]
                db.extend(rows)
                policies[arm] = fit(db)
                labels[arm] = sum(int(np.count_nonzero(contrast(cost))) for _, cost in rows)
            logs[mode].append(dict(policies=policies, labels=labels, examples=lessons,
                                   seconds=perf_counter()-tic))
            print(mode, g, labels, flush=True)
    return logs


def pooled(cap):
    train = STEPS*REPEATS*len(RUNGS)*c.WIDTH*cap
    n = WORLDS*len(RUNGS)*16
    extra, rem = divmod(train, n)
    if rem:
        raise ValueError("fractional slot")
    return BUDGET+extra


def options(logs):
    out = {"G0": (ROOT, BUDGET), "heuristic": (EXPERT, BUDGET)}
    for reg, rows in logs.items():
        out[reg+".pool"] = ROOT, pooled(REGIMES[reg])
        for k, row in enumerate(rows, 1):
            for arm, weights in row["policies"].items():
                if arm == "self" or k == STEPS:
                    out[f"{reg}.{arm}.{k}"] = weights, BUDGET
    return out


def resets(key, trace, logs, pool):
    """Hold the students, states and menus fixed. Transfer only the grader."""
    root = seed("reset", key)
    problems = panel(root, 2*REPEATS, False, pool)
    menu = roster(trace)
    result = {}
    for reg, cap in REGIMES.items():
        teachers = {"initial": ROOT, "heuristic": EXPERT}
        for k, row in enumerate(logs[reg], 1):
            teachers[f"self.{k}"] = row["policies"]["self"]
        teachers["static"] = logs[reg][-1]["policies"]["static"]
        teachers["first"] = logs[reg][-1]["policies"]["first"]
        tasks = [(p, menu, [teachers[a] for a in RESET_ORDER], cap, seed(root, "choice", j))
                 for j, p in enumerate(problems)]
        trials = list(pool.map(lesson, tasks))
        students = {name: fit([(item["x"], item["costs"][j]) for item in trials
                               if item is not None]) for j, name in enumerate(RESET_ORDER)}
        result[reg] = dict(students=students, examples=trials)
    return result
