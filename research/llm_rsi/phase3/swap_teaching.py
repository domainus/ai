"""Train through the effect of buying paired experiments. Public development cohorts only."""
from functools import lru_cache
from time import perf_counter

import numpy as np

from . import acquisition as a, swap_panel as sp
from .domain import seed
from .pilot import digest

KEY = 7301
STEPS = 6
SCHOOLS = 12
GRADES = {"full": 32, "four": 4}
TEACHERS = ("self", "static", "first", "flat")
LAB = 192
RESET = 96
EXAMS = 4
N_STUDENTS = 4


def propose(key):
    author = a.Proposals()

    def draw(role, n):
        return [author.propose(seed(key, role), j) for j in range(n)]

    return dict(setup=author.setup, updates=draw("update", STEPS),
                validation=draw("promotion", STEPS*EXAMS), transfer=draw("reset", SCHOOLS))


def fresh(key, exercises):
    lessons = a.course(seed(key, "teacher"), exercises)
    pupils = [(a.training_cases(seed(key, "student", i), a.SHOTS), seed(key, "random", i))
              for i in range(N_STUDENTS)]
    return lessons, pupils


def transfer(actor, code, grade, material):
    """Reset teacher and solver. Only the chosen replies can leave the lab."""
    lessons, pupils = material
    second, _, trace = a.learn(actor, code, lessons, grade)
    output = {}
    for role, policy in (("direct", actor), ("double", second)):
        values = [a.student(policy, boards, k) for boards, k in pupils]
        output[role] = [w.tolist() for w, _, _ in values]
        output[role+"_choices"] = [c for _, _, c in values]
    output["pair_digest"] = digest(trace)
    return output


def examine(args):
    key, proposal, grades, actors = args
    material = fresh(key, RESET)
    code = a.terms(proposal)
    panel = sp.Batch(sp.practice(seed(key, "student test"), 128))
    result = {}

    @lru_cache(None)
    def assess(actor, count):
        school = transfer(actor, code, count, material)
        values = []
        for role in ("direct", "double"):
            scores = panel.x@np.array(school[role]).T
            values.append(int(panel.costs(scores.round(9)).sum()))
        return values

    for name, (grade, actor) in actors.items():
        result[name] = assess(actor, grades[grade])
    return result


def train(key, draws, pool):
    """Public promotion uses new teachers, new students and new tasks at every step."""
    records, code, archive, held = [], (), {}, {}
    ids = [(mode, arm) for mode in GRADES for arm in TEACHERS]
    policies = {mode+"/"+arm: [a.BASE] for mode, arm in ids}
    for g, draw in enumerate(draws["updates"]):
        clock = perf_counter()
        code += a.terms(draw)
        tasks = a.course(seed(key, "practice", g), LAB)
        revised, contestants = {}, {}
        for mode, arm in ids:
            name = mode+"/"+arm
            parent = policies[name][-1]
            actor = {"self": parent, "static": a.BASE, "first": held[mode] if g else a.BASE,
                     "flat": "uniform"}[arm]
            history = archive.setdefault(name, [])
            new, data, trace = a.learn(actor, code, tasks, GRADES[mode], history)
            history.append(data)
            if g == 0 and arm == "self":
                held[mode] = new
            revised[name] = dict(teacher=new, trace=trace)
            contestants[name+"/parent"] = mode, parent
            contestants[name+"/new"] = mode, new

        tests = [(seed(key, "validation", g, j), draws["validation"][g*EXAMS+j], GRADES, contestants)
                 for j in range(EXAMS)]
        results = list(pool.map(examine, tests))
        for name in policies:
            table = np.array([[school[name+"/"+k] for k in ("parent", "new")] for school in results])
            # Decisions at both depths matter. A tie retains the parent.
            costs = table.sum(axis=(0, 2))
            promote = bool(costs[1] < costs[0])
            policies[name].append(revised[name]["teacher"] if promote else policies[name][-1])
            revised[name].update(promote=promote, costs=table.tolist())
        records.append(dict(results=revised, seconds=perf_counter()-clock))
        print("Round", g+1, "accepted", [k for k in policies if revised[k]["promote"]],
              round(records[-1]["seconds"], 2))
    actors = {}
    for mode in GRADES:
        actors[mode+"/g0"] = (mode, a.BASE)
        for arm in ("self", "static"):
            actors[mode+"/last_"+arm] = (mode, records[-1]["results"][mode+"/"+arm]["teacher"])
        for arm in TEACHERS:
            name = mode+"/"+arm
            for g, model in enumerate(policies[name][1:], 1):
                actors[name+str(g)] = (mode, model)
    return records, actors


def reset(args):
    key, i, proposal, actors = args
    material = fresh(seed(key, "new school", i), RESET)
    code = a.terms(proposal)

    @lru_cache(None)
    def run(mode, actor):
        return transfer(actor, code, GRADES[mode], material)

    trials, ids = [], {}
    for name, pair in actors.items():
        trial = run(*pair)
        if trial not in trials:
            trials.append(trial)
        ids[name] = trials.index(trial)
    return dict(trials=trials, ids=ids)


def roster(school, pupil):
    rules, mapping = [], {}
    for name, idx in school["ids"].items():
        for role in ("direct", "double"):
            rule = school["trials"][idx][role][pupil]
            if rule not in rules:
                rules.append(rule)
            mapping[role+"/"+name] = rules.index(rule)
    # Three separate rules use the same four constructions without prior training.
    for control in ["local", "load", "restart"]:
        mapping[control] = len(rules)
        rules.append(control)
    return rules, mapping
