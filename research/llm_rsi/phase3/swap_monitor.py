"""One immutable scheduler per student. Reuse identical pure calls, with full logical charges."""
from random import Random
from time import perf_counter

import numpy as np

from . import job_exchange as ex, schedule as s, singleton, swap_panel as sp
from .domain import seed
from .inquiry_rule import update
from .pilot import ATTEMPTS, digest, measure
from .query_trial import BUDGET, engine
from .swap_teaching import N_STUDENTS, STEPS, TEACHERS, roster

RUNGS = (1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24)
PLATFORMS = 2


def calibrate(ask):
    n = s.TYPES
    kernel = engine()
    rows = singleton.plan(kernel, n, BUDGET, ask)
    masks = ((1 << n)-1,)*n
    for row in rows:
        masks = update(masks, *row)
    hist = kernel.counts(masks)
    upper = tuple(int(np.flatnonzero(h)[-1])+1 for h in hist)
    size, decode = s.matching(n, rows)
    assert len(rows) == BUDGET and size == hist[0].sum()
    return rows, upper, size, decode


def choices(board, weights):
    if not len(board.x):
        return [None]*(len(weights)+3)
    x = sp.features(board.x)
    picked = (x@weights.T).round(9).argmax(0).tolist()
    return picked+[int(sp.local(x).argmax()), int(ex.hand(x).argmax()), None]


def finish(dag, plan, profile):
    # A block ending past 82 can never meet a prefix deadline. Prior guessed lengths are >=78.
    if not s.check([dag], [plan], profile):
        return s.deadline(1)+1
    return max(t+profile[k] for (t, _), k in zip(plan, dag.types, strict=True))


def verify(board, action, dag, upper, profile):
    length, plan = board.play(action)
    if length < sum(s.RUNTIME) or min(t for t, _ in plan) != 0:
        raise ArithmeticError("invalid dispatch length or start")
    return length, finish(dag, plan, upper), finish(dag, plan, profile)


def flags(array):
    """From block lengths and relative ends to all barriered prefixes."""
    length, upper, real = np.asarray(array).transpose(2, 0, 1)
    start = np.cumsum(length, axis=0)-length
    bound = np.array([s.deadline(i+1) for i in range(len(length))])[:, None]

    def feasible(ends):
        good = np.logical_and.accumulate(ends[:-1] <= length[:-1], axis=0)
        return (start+ends <= bound) & np.vstack([np.ones(length.shape[1], bool), good])

    issued, truth, nominal = feasible(upper), feasible(real), start+length <= bound
    if (issued & ~(truth & nominal)).any():
        raise ArithmeticError("unsound issue")
    return np.stack((issued, truth, nominal & ~truth, truth & ~nominal), axis=-1)


def attempt(dags, key, guess, upper, profile, weights):
    rows, tested = [], 0
    for b, dag in enumerate(dags):
        board = ex.Board.build(dag, guess, seed(key, b))
        picks = choices(board, weights)
        table = {p: verify(board, p, dag, upper, profile) for p in dict.fromkeys(picks)}
        tested += len(table)
        rows.append([table[p] for p in picks])
    return flags(rows), tested


def platform(args):
    key, rules = args
    clock = perf_counter()
    weights = np.array(rules[:-3])
    profile = tuple(Random(seed(key, "platform")).sample(s.RUNTIME, s.TYPES))
    rows, upper, size, decode = calibrate(lambda i, j: s.experiment(profile, i, j))
    rng = Random(seed(key, "perm"))
    guesses = [decode(rng.randrange(size)) for _ in range(ATTEMPTS)]
    graphs = s.graph(seed(key, "job graph"), max(RUNGS))
    result = np.zeros((len(RUNGS), len(rules), 4), dtype=int)
    tested = 0
    for i, guess in enumerate(guesses):
        array, n = attempt(graphs, seed(key, "dispatch", i), guess, upper, profile, weights)
        result += array[np.array(RUNGS)-1]
        tested += n
    return dict(size=size, calibration=digest([rows, upper, guesses]), tested=tested,
                results=result.transpose(1, 0, 2).tolist(), seconds=perf_counter()-clock)


def evaluate(key, schools, pool):
    # One additional low-variance diagnostic on a common set of fresh single blocks.
    batch = sp.Batch(sp.practice(seed(key, "single block"), 2048))
    roster_maps, trials = [], []
    for i, school in enumerate(schools):
        for j in range(N_STUDENTS):
            rules, ids = roster(school, j)
            weights = np.array(rules[:-3])
            scores = (batch.x@weights.T).round(9)
            delays = batch.costs(scores).sum(0).tolist()
            delays += [int(batch.costs(fn(batch.x)).sum()) for fn in (sp.local, ex.hand)]
            delays.append(int(batch.default.sum()))
            roster_maps.append(dict(ids=ids, delays=delays))
            trials.extend((seed(key, "monitor", i, j, t), rules) for t in range(PLATFORMS))
    return dict(rosters=roster_maps, panels=list(pool.map(platform, trials)))


def counts(data, arm):
    delay, outcome = [], []
    for i, m in enumerate(data["rosters"]):
        idx = m["ids"][arm]
        delay.append(m["delays"][idx])
        for j in range(PLATFORMS):
            outcome.append(data["panels"][PLATFORMS*i+j]["results"][idx])
    return np.array(delay), np.array(outcome)


def summarize(data, arm):
    delays, rows = counts(data, arm)
    issued, hits, fp, fn = rows.sum(axis=(0, 1)).tolist()
    n = rows.shape[0]*len(RUNGS)*ATTEMPTS
    return dict(delay=int(delays.sum()), issued=issued, valid=hits, fp=fp, fn=fn,
                nominal_gap=(fp-fn)/n, certified_gap=(issued-hits)/n,
                passes=measure(rows[:, :, 0], RUNGS), raw=measure(rows[:, :, 1], RUNGS))


def gate(data, role, mode):
    def summary(key):
        return summarize(data, role+"/"+mode+"/"+key)["passes"]
    path = [summary("g0")]+[summary("self"+str(g)) for g in range(1, STEPS+1)]
    growth = sum(b["1"]["mean"] > a["1"]["mean"] for a, b in zip(path, path[1:]))
    last = path[-1]
    controls = {"g0": path[0]}
    controls.update({name: summary(name+str(STEPS)) for name in TEACHERS[1:]})
    controls.update({name: summarize(data, name)["passes"] for name in ("local", "load", "restart")})
    margins = {k: [last[q]["mean"]-r[q]["mean"] for q in ("1", "4")]+[last["1"]["d"]-r["1"]["d"]]
               for k, r in controls.items()}
    retain = last["16"]["mean"] >= path[0]["16"]["mean"]
    advance = growth >= 3 and retain and all(min(a[:2]) >= .02 and a[2] > 0 for a in margins.values())
    return dict(growth=growth, retain=retain, margins=margins, advance=advance)
