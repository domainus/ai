"""A school of fresh proof learners. Only outcome-dependent updates travel."""
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import cases, implication, responses
from .domain import seed
from .patches import Author
from .proposer import DIGIT, SIGN

BASE = ("-9AX",)
PRACTICE = (3, 4, 4, 5, 5, 6, 7)*2
FLAT = (1, 1, 2, 3, 4, 6)
ROUNDS, STEPS, POOL = 12, 6, 16
VIEWS = {"full": len(PRACTICE), "scout": len(PRACTICE)//2}
ARMS = ("live", "bank", "flat")


class Writer(Author):
    grammar = (SIGN, DIGIT, responses.EVENT[1:], responses.WHERE)*STEPS+("|",)
    distinct = (responses.EVENT[1:],)
    window = 448

    def propose(self, key, g):
        question = f"""Write six rules to improve how a 3-color proof solver learns within one graph. Batch {g}. Each round eight tactics try merging a pair and adding its missing edge. A closed fork forces the other relation. We keep facts found in both forks too. On a new graph start from scratch. Already penalize any exact pair tried before. Discover many new facts within twelve rounds by learning to select the next probes.
Each rule changes future probe ranking scores after each experiment. Choose positive for higher priority or negative for lower. A digit d means change by 2^(d-1), base scores around 5 to 25. Choose a trigger: F no fact found, P productive fact or closure, C closes at least one fork, S shared fact with neither closed, N no extra vertices removed in either fork, B extra vertices removed in both.
Choose scope: X exact same pair, V per endpoint shared with that pair, K per endpoint in their common neighbors, T per endpoint neighboring either, H same structural shape (common neighbors, lower degree, path and triangle counts).
Give one rule per trigger, in your preferred order. Penalize wasted work on similar pairs without missing unexplored parts. Use six groups of sign, one digit, trigger, scope. End with |."""
        return self.draw(key, g, question)[1]


def words(trace):
    samples = []
    for j, row in enumerate(trace["raw"]):
        if any(c not in alphabet for c, alphabet in zip(row, Writer.grammar, strict=True)):
            raise ValueError("invalid feedback program")
        group = tuple(row[i:i+4] for i in range(0, STEPS*4, 4))
        if sorted(x[2] for x in group) != sorted(responses.EVENT[1:]) or j >= STEPS:
            raise ValueError("unbalanced trigger proposals")
        # Rotate priority so each trigger has one chance per generation.
        samples.append(tuple(sorted(group, key=lambda x: x[2] != responses.EVENT[j+1])))
    if len(samples) != len(FLAT):
        raise ValueError("incomplete class")
    return samples


def pupils(arms=ARMS):
    return {view+"."+arm: BASE for view in VIEWS for arm in arms}


def contest(current, samples, g):
    """Preplan all arms' paired trials for this generation. Bank reviews in isolation."""
    table = {}
    for arm, incumbent in current.items():
        method = arm.split(".")[1]
        if method == "flat":
            lengths = FLAT[g:]+FLAT[:g]
            challengers = [BASE+p[:n] for p, n in zip(samples, lengths, strict=True)]
        elif method == "attempt":
            challengers = [incumbent+(p[0][:2]+"A"+p[0][3],) for p in samples]
        else:
            anchor = BASE if method == "bank" else incumbent
            challengers = [anchor+p[:1] for p in samples]
            incumbent = anchor
        table[arm] = [incumbent, *challengers]
    return table


def credit(cost, cap=ROUNDS):
    return 2*cap-cost if cost <= cap else 0


def select(current, table, costs):
    new, log = {}, {}
    for arm, recipes in table.items():
        view, method = arm.split(".")
        points = [sum(credit(k) for k in costs[p][:VIEWS[view]]) for p in recipes]
        choice = points.index(max(points))
        if method == "bank":
            recipe = current[arm]+recipes[choice][len(BASE):]
        else:
            recipe = recipes[choice]
        new[arm] = recipe
        log[arm] = dict(scores=points, choice=choice, recipe=recipe)
    return new, log


def job(args):
    """Pair restarts. Check each distinct success. Do not export any learner state."""
    graph, menu, root, systems, repeats = args
    p = cases.Problem(graph)
    responses.kernel()
    seen = set()
    data = []
    initial = {}
    durations = [0., 0.]
    for recipe, mode, cap in systems:
        record = sha256()
        costs, totals = [], [0]*5
        for j in range(repeats):
            before = perf_counter()
            proof, stats, tape = responses.run(p, menu, recipe, cap, seed(root, j), mode)
            mid = perf_counter()
            if proof is None:
                if stats[0]+stats[3]+stats[4] != cap:
                    raise ValueError("early failure on critical graph")
            elif proof not in seen:
                implication.verify(graph, proof, cap, "agree")
                seen.add(proof)
            end = perf_counter()
            if initial.setdefault(j, tape[:64]) != tape[:64]:
                raise ValueError("different cold probes")
            costs.append(cap+1 if proof is None else len(proof))
            record.update(tape)
            record.update(repr(proof).encode())
            totals = [a+b for a, b in zip(totals, stats, strict=True)]
            durations[0] += mid-before
            durations[1] += end-mid
        data.append((costs, record.hexdigest(), totals))
    return data, len(seen), durations


def play(pool, graphs, menu, root, systems, repeats):
    items = list(dict.fromkeys(systems))
    work = [(g, menu, seed(root, i), items, repeats) for i, g in enumerate(graphs)]
    rows = list(pool.map(job, work))
    results = {}
    for i, item in enumerate(items):
        cells = [r[0][i] for r in rows]
        results[item] = dict(costs=[q for x, _, _ in cells for q in x],
                             sha=sha256("".join(y for _, y, _ in cells).encode()).hexdigest(),
                             counters=np.sum([z for _, _, z in cells], axis=0).tolist())
    audit = dict(jobs=len(items)*len(graphs)*repeats, checked=sum(r[1] for r in rows),
                 seconds=np.sum([r[2] for r in rows], axis=0).tolist())
    return results, audit
