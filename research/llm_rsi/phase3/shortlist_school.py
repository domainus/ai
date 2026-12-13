"""Evolve the rule that trains a fresh reranker. No tactic identity in the fit."""
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import cases, implication, portfolio_test as pt, probe_school as school, shortlist as h
from .domain import seed
from .patches import Author
from .pilot import digest
from .proposer import DIGIT, SIGN

STEPS = 6
CAP = 6
PRACTICE = (4, 4, 5, 5, 6, 7)*2
VIEWS = {"full": len(PRACTICE), "scout": len(PRACTICE)//2}
ARMS = ("live", "bank", "flat")
BASELINE = ("+4PCP",)


class Writer(Author):
    grammar = (SIGN, DIGIT, h.r.EVENT[1:], cases.FEATURES, cases.FEATURES)*STEPS+("|",)
    distinct = (h.r.EVENT[1:],)
    window = 448

    def propose(self, key, g):
        text = f"""Design how to train a search algorithm. Batch {g}. Eight tactics each nominate eight nonedges u,v of a graph. For each tactic, rerank and try ONE unused pair. We must prove non-three-colorability. Two cases are probed: merge u,v and add their edge. Shared consequences are kept, otherwise we must branch. Seek short refutations by predicting the best probe from new one-step experiments.
Write six independent training instructions. Each changes a candidate's score by plus or minus 2^(digit-1) times the difference between an event's frequency for similar probes and its overall frequency. Initial score gaps are small. Use digits 3 to 6 for meaningful influence. Two feature letters define similarity via identical counts capped at 7.
Events: F no fact, P productive (facts or closure), C closes a case, S shared fact between open cases, N no extra vertex removed either side, B extra vertices removed both sides.
Pair features: C common neighbors, D degree sum, M smaller degree, X absolute degree difference, P three-edge path count, T triangle sum at endpoints, L adjacent degree-three count, H two or more common neighbors, B any three-edge path, R smaller triangle count.
One instruction per event, any order. Each is sign, digit, event, feature, feature. End with |."""
        return self.draw(key, g, text)[1]


def words(trace):
    samples = []
    if len(trace["raw"]) != STEPS:
        raise ValueError("incomplete offers")
    events = h.r.EVENT[1:]
    for j, row in enumerate(trace["raw"]):
        if any(c not in alphabet for c, alphabet in zip(row, Writer.grammar, strict=True)):
            raise ValueError("illegal instruction")
        group = tuple(row[i:i+5] for i in range(0, STEPS*5, 5))
        if sorted(v[2] for v in group) != sorted(events):
            raise ValueError("events")
        samples.append(tuple(sorted(group, key=lambda v: v[2] != events[j])))
    return tuple(samples)


def entrants():
    return {view+"."+mode: () for view in VIEWS for mode in ARMS}


def contest(previous, samples, g):
    menus = {}
    for name, incumbent in previous.items():
        arm = name.split(".")[1]
        if arm == "flat":
            sizes = school.FLAT[g:]+school.FLAT[:g]
            offers = [p[:n] for n, p in zip(sizes, samples, strict=True)]
        else:
            if arm == "bank":
                incumbent = ()
            offers = [incumbent+p[:1] for p in samples]
        menus[name] = [incumbent, *offers]
    return menus


def decide(previous, menus, costs):
    new, logs = {}, {}
    for name, choices in menus.items():
        view, mode = name.split(".")
        scores = [sum(school.credit(int(k), CAP) for k in costs[digest(recipe)].ravel()[:VIEWS[view]])
                  for recipe in choices]
        j = scores.index(max(scores))
        new[name] = previous[name]+choices[j] if mode == "bank" else choices[j]
        logs[name] = dict(choice=j, scores=scores, rule=new[name])
    return new, logs


def system(bank, instructions, *, cap=CAP, distinct=True, rotate=0):
    return h.fit(bank, instructions, rotate), cap, distinct


def job(args):
    graph, root, menu, systems, repeats, solver, checker = args
    problem = cases.Problem(graph)
    checked, out, cold = set(), [], {}
    timing = [0., 0.]
    for table, cap, setting in systems:
        costs, stats = [], np.zeros(5, dtype=np.int64)
        receipt = sha256()
        for j in range(repeats):
            tic = perf_counter()
            proof, counts, trace, shortlist = solver(problem, menu, table, cap, seed(root, j), setting)
            mid = perf_counter()
            if cold.setdefault(j, shortlist) != shortlist:
                raise ValueError("candidate drift before selection")
            if proof is None:
                if counts[0]+counts[3]+counts[4] != cap:
                    raise ValueError("early termination")
            elif proof not in checked:
                checker(graph, proof, cap, setting)
                checked.add(proof)
            timing[0] += mid-tic
            timing[1] += perf_counter()-mid
            costs.append(cap+1 if proof is None else len(proof))
            stats += counts
            receipt.update(shortlist)
            receipt.update(trace)
            receipt.update(repr(proof).encode())
        out.append((costs, stats, receipt.hexdigest()))
    return out, len(checked), timing


def check_agree(graph, proof, cap, _setting):
    return implication.verify(graph, proof, cap, "agree")


def play(bank, graphs, root, systems, workers, repeats, solver=h.solve, checker=check_agree):
    unique = list(dict.fromkeys(systems.values()))
    menu = h.build(bank)
    jobs = [(g, seed(root, i), menu, unique, repeats, solver, checker) for i, g in enumerate(graphs)]
    records = list(workers.map(job, jobs))
    receipts = {}
    for i, sys in enumerate(unique):
        runs = [x[0][i] for x in records]
        receipts[digest(sys)] = dict(costs=bytes(j for v in runs for j in v[0]).hex(),
                                     counters=np.sum([v[1] for v in runs], axis=0).tolist(),
                                     sha=digest([v[2] for v in runs]))
    return dict(graphs=digest(graphs), receipts=receipts, checked=sum(r[1] for r in records),
                starts=len(unique)*len(graphs)*repeats, seconds=np.sum([r[2] for r in records], axis=0).tolist())


def contestants(bank, menus):
    return {digest(recipe): system(bank, recipe) for recipe in
            dict.fromkeys(v for row in menus.values() for v in row)}


def review(key, banks, traces, workers):
    history = []
    now = entrants()
    for g, (bank, trace) in enumerate(zip(banks, traces, strict=True)):
        tables = contest(now, words(trace), g)
        configs = contestants(bank, tables)
        root = seed("jury", key, g)
        tests = [(seed(root, i, n), n, False) for i, n in enumerate(PRACTICE)]
        graphs = list(workers.map(h.t.build, tests))
        scores = play(bank, graphs, root, configs, workers, 1)
        now, log = decide(now, tables, pt.recover(scores, configs, len(graphs), 1))
        history.append(dict(review=log, scores=scores))
        print("review", g+1, {k: v["choice"] for k, v in log.items()}, flush=True)
    return history
