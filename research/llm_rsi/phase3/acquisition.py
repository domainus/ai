"""Learn which intervention to buy, including when learning the acquisition program."""
from dataclasses import dataclass
from random import Random

import numpy as np

from . import swap_panel as sp
from .domain import seed
from .patches import Author

# Last four are contextual. Scale is board-relative to work in two different regressions.
CUES = sp.NAMES+"QUVN"
OPS = "XAB"
BASE = "bonus"
SHOTS = 12


class Proposals(Author):
    """Each draw writes two nonlinear terms in a bounded arithmetic language."""
    grammar = (CUES, OPS, CUES)*2+("|",)
    distinct = (CUES,)
    window = 384

    def propose(self, key, name):
        text = """Design a teaching algorithm for a parallel job scheduler. Each lesson lets a student reschedule just one pair of jobs and see how much time that saves. Score which experiment will most improve the student on other graphs. The teacher will use this score again to decide what to study about its own teaching.
Write interactions that distinguish useful feedback from uninformative or redundant swaps. A fitted model will learn weights from actual teaching gains. Quantities per candidate:
L load bound gain, M estimated gain, G duration difference, E late ends, S late starts, D close start times, T close ends, A signed start gap, W duration sum, P total critical tail, H clear incoming constraints, C clear outgoing, R final jobs, F excess delay, I constant. Q current student score, U uncertainty, V potential size of parameter change, N unusual example.
Syntax: feature then operator then feature. X multiply, A absolute difference, B minimum. Use different inputs. Give exactly two three-letter terms and end with |."""
        return self.draw(key, name, text)[1]


def terms(proposal):
    result = []
    for line in proposal["raw"]:
        if len(line) != 7 or line[-1] != "|":
            raise ValueError("bad acquisition code")
        for s in (line[:3], line[3:6]):
            if s[0] not in CUES or s[1] not in OPS or s[2] not in CUES:
                raise ValueError("unknown interaction")
            result.append(s)
    return tuple(result)


def scale(x):
    return (x-x.min())/max(float(np.ptp(x)), 1e-9)


def state(physical, x, w, inv):
    """Physical cues plus generic statistics of the learner that would receive a label."""
    row = x@inv
    var = np.maximum(0, (x*row).sum(1))
    prediction = x@w
    influence = np.linalg.norm(row, axis=1)/(1+var)
    distance = np.linalg.norm(x-x.mean(0), axis=1)
    signals = [scale(a) for a in (prediction, np.sqrt(var), influence, distance)]
    return np.column_stack([physical, *signals]), prediction+np.sqrt(var)


def design(z, code):
    basis = [z]
    for term in code:
        a, b = z[:, CUES.index(term[0])], z[:, CUES.index(term[2])]
        c = {"X": np.multiply, "A": lambda u, v: np.abs(u-v), "B": np.minimum}[term[1]](a, b)
        basis.append(c[:, None])
    return np.hstack(basis)


def choose(actor, physical, x, w, inv, rand):
    z, bonus = state(physical, x, w, inv)
    if actor == BASE:
        scores = bonus
    elif actor == "uniform":
        return rand
    else:
        code, theta = actor
        scores = design(z, code)@np.asarray(theta)
    return int(scores.round(9).argmax())


def blank(width):
    return np.zeros(width), np.eye(width)


def student(actor, boards, key):
    w, inv = blank(sp.WIDTH)
    choices = []
    rng = Random(key)
    for board in boards:
        idx = choose(actor, board.x, board.x, w, inv, rng.randrange(len(board.x)))
        choices.append(idx)
        w, inv = sp.update(w, inv, board.x[idx], board.gains[idx])
    return w, inv, choices


def training_cases(key, n, minimum=1):
    rows = []
    k = 0
    while len(rows) < n:
        case = sp.Case.full(seed(key, k))
        if len(case.x) >= minimum:
            rows.append(case)
        k += 1
    return rows


@dataclass
class Exercise:
    board: sp.Case
    z: np.ndarray
    w: np.ndarray
    inv: np.ndarray
    offset: int
    flat: int
    panel: sp.Batch

    def gain(self, a, b, count):
        """The only pair the teacher may query. Compare students on the same later tasks."""
        x = self.board.x[[a, b]]
        updates, _ = sp.options(self.w, self.inv, x, self.board.gains[[a, b]])
        costs = self.panel.costs((self.panel.x@updates.T).round(9))
        return int((costs[:count, 1]-costs[:count, 0]).sum())


def course(key, size):
    """One disjoint public lesson. The same reference states serve every competing teacher."""
    warm = training_cases(seed(key, "warm"), 64)
    panels = [sp.Batch(sp.practice(seed(key, "validation", j), 32)) for j in range(8)]
    queries = training_cases(seed(key, "queries"), size, minimum=2)
    tasks = []
    for i, board in enumerate(queries):
        k = seed(key, "prefix", i)
        rng = Random(k)
        w, inv, _ = student(BASE, rng.sample(warm, i % SHOTS), k)
        z = state(board.x, board.x, w, inv)[0]
        tasks.append(Exercise(board, z, w, inv, rng.randrange(1, len(z)),
                              rng.randrange(len(z)), panels[rng.randrange(len(panels))]))
    return tasks


def learn(actor, code, tasks, count, past=()):
    """Fit on paired teaching gains, controlling for the starting student and validation set."""
    previous_x = [item[0] for item in past]
    previous_y = [item[1] for item in past]
    z = np.vstack([item.z for item in tasks])
    matrix = design(z, code)
    w, inv = blank(matrix.shape[1])
    if previous_x:
        history = design(np.vstack(previous_x), code)
        delta = history[::2]-history[1::2]
        inv = np.linalg.inv(np.eye(len(w))+delta.T@delta)
        w = inv@(delta.T@np.concatenate(previous_y))
    start = 0
    pairs, replies, trace = [], [], []
    for item in tasks:
        x = matrix[start:start+len(item.z)]
        start += len(x)
        a = choose(actor, item.board.x, x, w, inv, item.flat)
        b = (a+item.offset) % len(x)
        gain = item.gain(a, b, count)
        w, inv = sp.update(w, inv, x[a]-x[b], gain/count)
        pairs.extend([item.z[a], item.z[b]])
        replies.append(gain/count)
        trace.append((a, b, gain))
    return (code, tuple(w.tolist())), (np.array(pairs), np.array(replies)), trace
