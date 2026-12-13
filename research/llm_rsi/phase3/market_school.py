"""Public episodes for learning and replacing the rule used to provision new workers."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from . import market
from .domain import seed
from .market_program import Writer, decode, field, label, learn

KEY = 7401
STEPS = 6
ARMS = ("self", "static", "first", "flat", "linear")
GRADE = {"full": 64, "small": 16}
PRACTICE = 96
REBUILD = 128


def proposals(key):
    model = Writer()
    batches = [model.code(key, g) for g in range(1, STEPS+1)]
    return dict(environment=model.setup, batches=batches, fresh=model.code(key, "replace"))


@dataclass
class Episode:
    g: market.Market
    sheet: market.Sheet

    @staticmethod
    def prepare(data):
        k, spec, shape = data
        g = market.Market.study(seed(k, "cal"), spec)
        # The known construction has no role in any search or update.
        sheet, _ = market.Sheet.new(seed(k, "prob"), spec, *shape)
        return Episode(g, sheet)

    def run(self, rule, tries=1, factor=2):
        h = field(rule, self.g, self.sheet)
        return self.sheet.solve(h, tries, factor=factor)


def panel(pool, key, n, public_train=True):
    specs = market.specs(seed(key, "worlds"), n)
    # Cycle through four difficulty levels independent of market identity.
    cases = [(seed(key, "school", i), s, (18, 4, 11+i%4) if public_train else (22, 5, 12+i%4))
             for i, s in enumerate(specs)]
    return list(pool.map(Episode.prepare, cases))


def run_panel(pool, cases, rules):
    """Memoize identical actors only inside a panel. Charge all logical evaluations."""
    models = {label(r): r for r in rules}
    choices = list(models)
    def row(e):
        return [e.run(r) for r in models.values()]
    results = list(pool.map(row, cases))
    columns = {}
    for k, rows in zip(choices, zip(*results, strict=True), strict=True):
        out = np.vstack([a for a, _ in rows])
        work = np.vstack([v for _, v in rows])
        lessons = [(e.g, *market.sufficient(e.sheet, y))
                   for e, y, ok in zip(cases, out, work[:, 0], strict=True) if ok]
        columns[k] = dict(work=work, proof=out, lessons=lessons)
    return columns


def bits(col):
    return "".join(map(str, col["work"][:, 0]))


def receipt(col):
    return dict(cost=col["work"].sum(0).tolist(), outcomes=bits(col),
                returned=[w.tolist() for w, hit in zip(col["proof"], col["work"][:, 0], strict=True) if hit])


def training(pool, key, traces):
    names = [(regime, arm) for regime in GRADE for arm in ARMS]
    live = dict.fromkeys(names, "local")
    memory = {k: [] for k in names}
    snapshots = {k: ["local"] for k in names}
    history = []
    code = ()
    first = None
    for g, trace in enumerate(traces["batches"], 1):
        start = perf_counter()
        code += decode(trace)
        exercise = panel(pool, seed(key, "teach", g), PRACTICE)
        jury = panel(pool, seed(key, "validate", g), GRADE["full"], False)
        actors = dict(self=None, static="local", first=first or "local", flat="fixed", linear=None)
        teachers = {k: actors[k[1]] or live[k] for k in names}
        fresh = run_panel(pool, exercise, teachers.values())
        candidates = {}
        for k in names:
            col = fresh[label(teachers[k])]
            memory[k].extend(col["lessons"])
            candidates[k] = learn(code if k[1] != "linear" else (), memory[k])
        if g == 1:
            first = candidates[("full", "self")]
        ratings = run_panel(pool, jury, list(live.values())+list(candidates.values()))
        rows = {}
        for k in names:
            incumbent, new = label(live[k]), label(candidates[k])
            old = ratings[incumbent]["work"][:, 0]
            change = ratings[new]["work"][:, 0]-old
            accept = int(change[:GRADE[k[0]]].sum()) > 0
            if accept:
                live[k] = candidates[k]
            snapshots[k].append(live[k])
            rows["/".join(k)] = dict(actor=label(teachers[k]), candidate=new, incumbent=incumbent,
                                     labels=len(memory[k]), full_delta=int(change.sum()),
                                     small_delta=int(change[:GRADE["small"]].sum()), promoted=accept)
        history.append(dict(g=g, rules=rows, practice={k: receipt(c) for k, c in fresh.items()},
                            jury={k: dict(cost=c["work"].sum(0).tolist(), outcomes=bits(c))
                                  for k, c in ratings.items()},
                            calibration=[sum(e.g.solved for e in group) for group in (exercise, jury)],
                            seconds=perf_counter()-start))
        print("Revision", g, [rows["full/"+a]["labels"] for a in ARMS], round(history[-1]["seconds"], 2))
    return history, snapshots


def replace(pool, key, snapshots, traces):
    """Only validated solutions reach the replacement's fit."""
    cases = panel(pool, seed(key, "rebuild"), REBUILD)
    basis = decode(traces["fresh"])
    actors = [x for row in snapshots.values() for x in row]+["residual", "fixed", "co", "anti"]
    cols = run_panel(pool, cases, actors)
    children = {k: learn(basis, c["lessons"]) for k, c in cols.items()}
    rebuilt = {k: dict(**receipt(c), child=label(children[k])) for k, c in cols.items()}
    return children, rebuilt
