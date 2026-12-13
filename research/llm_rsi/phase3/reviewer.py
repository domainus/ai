"""An executable public reviewer. It examines solvers and its own possible successors."""
from random import Random

import numpy as np

from . import instruments as ins
from .patches import Author
from .proposer import SIGN

e = ins.e
MODES = "ONG"
FIELDS = "HRABTSVDCUX"
FORM = (SIGN, MODES, FIELDS)*6 + ("|",)
INITIAL = ("+OH",)*6
MIXTURE = tuple("+"+m+k for m in "NG" for k in "RTD")
PROMPT = """Design a test for choosing graph 3-coloring solvers. Each has a greedy constructor then repair for six times as many steps as vertices. A test sees only one sixth of the repair time on other graphs. Predict high final solve rates. Identify repairs that escape local minima. Also use this test to compare new tests by the solvers they select on a different panel.
Write six votes. Each has a sign, setup, statistic. Positive favors larger values, negative favors smaller. Each vote uses ranks. Setups O own constructor, N replace it with random vertex order, G replace it with saturation-first greedy. Both replacements keep the solver's repair code.
H short solves then fewer conflicts, R fewer residual conflicts, A lower running best conflicts, B lower average current conflicts, T later last record, S early finish, V more distinct vertices moved, D more distinct vertices per move, C fewer rapid repeats per move, U fewer uphill moves per move, X smaller gap of current to best conflicts.
Use a different statistic in each vote. Output the sign then a space and setup then a space and statistic, six times. End with |."""


class Designer(Author):
    grammar = Author.grammar + FORM

    def rules(self, key):
        self.grammar = FORM
        self.distinct = (FIELDS,)
        _, trace = self.draw(key, "tests", PROMPT)
        return decode(trace), trace


def decode(trace):
    laws = []
    for line in trace["raw"]:
        if len(line) != len(FORM) or any(c not in choices for c, choices in zip(line, FORM)):
            raise ValueError("illegal reviewer")
        laws.append(tuple(line[i:i+3] for i in range(0, 18, 3)))
    if len(laws) != 6:
        raise ValueError("reviewer count")
    return laws


def ranks(v):
    """Integer wins minus losses over the full 36-solver reference set."""
    v = np.asarray(v)
    order = v.argsort(axis=-1, kind="stable")
    y = np.take_along_axis(v, order, axis=-1)
    i = np.arange(v.shape[-1])
    left = np.maximum.accumulate(np.where(y != np.roll(y, 1, -1), i, 0), axis=-1)
    right = np.minimum.accumulate(np.where(y != np.roll(y, -1, -1), i, i[-1])[..., ::-1], axis=-1)
    return np.take_along_axis(left+right[..., ::-1]-i[-1], order.argsort(axis=-1), axis=-1)


def signals(trace):
    """Each method has a whole-suite vote H and ten sums of per-graph ordinal votes."""
    x = np.asarray(trace, dtype=np.int64)
    if x.ndim != 5 or x.shape[1:] != (3, 36, 6, ins.WIDTH) or np.any(x < 0):
        raise ValueError("short tests")
    _, b, area, live, tick, moves, count, fast, up = np.moveaxis(x, -1, 0)
    if np.any(count > moves) or np.any(tick >= e.SIZES) or np.any(live < area):
        raise ValueError("trace counters")
    # Graph size is constant within a comparison. Rate ties use integer thousandths.
    den = moves.clip(min=1)
    whole = (b == 0).sum(-1)*1000000-b.sum(-1)
    partial = np.stack([-b, -area, -live, tick, -moves, count, count*1000//den,
                        -(fast*1000//den), -(up*1000//den), area-live], 2)
    votes = ranks(partial.swapaxes(-1, -2)).sum(-2)
    return np.concatenate([(6*ranks(whole))[:, :, None], votes], axis=2)


def value(program, table):
    if len(program) != 6:
        raise ValueError("reviewer length")
    def column(term):
        sign, mode, field = term
        if sign not in SIGN:
            raise ValueError("reviewer sign")
        return (1 if sign == "+" else -1)*table[:, MODES.index(mode), FIELDS.index(field)]
    return sum(map(column, program))


def challengers(key, drafts, current=None):
    """36 proposals. With a parent, replace 1..6 slots using each model draft."""
    rng = Random(e.seed(key, "write"))
    out = []
    for d in drafts:
        for n in range(1, 7):
            base = current if current is not None else tuple(rng.choice(drafts)[j] for j in range(6))
            chosen = rng.sample(range(6), n)
            out.append(tuple(d[j] if j in chosen else base[j] for j in range(6)))
    return out


class Bank:
    def __init__(self, key, student, peer=None):
        self.student = student
        self.peer = peer
        self.rows = np.arange(len(student))
        self.order = np.array([np.random.default_rng(e.seed(key, k, "solver")).permutation(36)
                               for k in range(len(student))])
        self.fits = {}

    def solve(self, program):
        rule = tuple(program)
        if rule not in self.fits:
            merit = value(rule, self.student)
            ordered = np.take_along_axis(merit, self.order, axis=1)
            self.fits[rule] = self.order[self.rows, ordered.argmax(1)]
        return self.fits[rule]

    def nominate(self, teacher, laws, n, same=False):
        # Only the prefix can contribute to selection. No complete-run label is an input.
        outcomes = value(teacher, (self.student if same else self.peer)[:n])
        ids = np.array([self.solve(q)[:n] for q in laws])
        return outcomes[self.rows[:n], ids].sum(1)
