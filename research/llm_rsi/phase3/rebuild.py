"""A reusable learner built from comparisons on successful public searches."""
from dataclasses import dataclass
import json

import numpy as np

from . import mirror as m, network, twins as t
from .domain import seed

D, K, M = 39, t.K, t.M
STAGES, BLOCK, CAP = 4, 8, 64
N = K*M
COS, SIN = map(np.float32, m.i.intercept(.5))
H, G = np.float32(np.sqrt(2/3)), np.float32(np.sqrt(1/3))
TEMPS = (.25, .5, 1., 1.5, 2., 3., 5., 8., 12.)
SCALES = (0., .25, .5, .75, 1., 1.25, 1.5, 2., 3.)
FILTERS = "ABCDEF"
LETTERS = "ABCDEFGHI"


def calibration():
    a = json.loads(m.OUT.read_bytes())["fits"][1]["new"]
    u, v = [(a["within"]+i*a["cross"])/2 for i in (1, -1)]
    return (*np.sqrt([u, v]).astype(np.float32)/a["p"], a["p"])


A, B, P0 = calibration()


@dataclass(frozen=True)
class Records:
    owner: np.ndarray
    sign: np.ndarray
    known: np.ndarray
    z: np.ndarray
    path: np.ndarray
    effort: np.ndarray


@dataclass(frozen=True)
class Tape:
    records: Records
    ends: tuple
    worlds: int

    def at(self, j):
        r = self.records
        return Records(*(v[:self.ends[j]] for v in vars(r).values()))


def axes(key, worlds):
    rng = np.random.default_rng(seed("school-axes", key))
    h, g = rng.standard_normal((2, worlds, D), dtype=np.float32)
    h = t.direction(h)
    return np.stack([h, t.direction(g-(g*h).sum(1, keepdims=True)*h)], 1)


def predict(x, sign):
    return H*x[:, 0]+(G*sign[:, None])*x[:, 1]


def fields(known, z, x, sign, scale=1.):
    return COS*known+(scale*SIN)*(z@predict(x, sign)[..., None])[..., 0]


def make(key, truth, state):
    rng = np.random.default_rng(seed("school-lesson", key))
    size = len(truth)*BLOCK
    index = np.repeat(np.arange(len(truth)), BLOCK)
    sign = np.tile(np.array([1., -1.], np.float32), size//2)
    known = rng.standard_normal((size, N), dtype=np.float32)
    z = rng.standard_normal((size, N, D), dtype=np.float32)
    word = fields(known, z, truth[index], sign).reshape(size, K, M).argmax(-1)
    board = network.draw(rng, word, M, t.P)
    score = fields(known, z, state[index], sign).reshape(size, K, M)
    order = np.argsort(-score, axis=-1, kind="stable")[:, None]
    path, effort = network.solve(board, order, np.zeros(order.shape[:-1], np.int32), CAP)
    path, effort = path[:, 0], effort[:, 0]
    hit = path[:, 0] >= 0
    record = Records(index[hit], sign[hit], known[hit], z[hit], path[hit], effort[hit])
    stats = [int(hit.sum()), int(np.sum((path == word).all(1))), int(effort.sum())]
    return record, stats


def group(blocks, n):
    merged = Records(*(np.concatenate([getattr(r, k) for r in blocks]) for k in vars(blocks[0])))
    return Tape(merged, tuple(np.cumsum([len(b.path) for b in blocks]).tolist()), n)


def reduce_rows(r, v, worlds):
    out = np.zeros((worlds, 2, v.shape[1]), np.float32)
    np.add.at(out[:, 0], r.owner, v)
    np.add.at(out[:, 1], r.owner, v*r.sign[:, None])
    return out


def moments(r, worlds):
    chosen = r.z[np.arange(len(r.z))[:, None], M*np.arange(K)+r.path]
    row = t.direction(chosen.sum(1)-K*r.z.mean(1))
    return reduce_rows(r, row, worlds)


def initial(r, worlds):
    # Solve for the two directions jointly, allowing the hit signs to be imbalanced.
    uv = moments(r, worlds)
    k, d = reduce_rows(r, np.ones((len(r.z), 1), np.float32), worlds).transpose(1, 0, 2)
    v = 1-A*A-B*B
    l, g, c = v+k*A*A, v+k*B*B, d*A*B
    x, y = A*uv[:, 0], B*uv[:, 1]
    return np.stack([(g*x-c*y)/(l*g-c*c), (l*y-c*x)/(l*g-c*c)], 1)


def comparisons(code, r, state):
    if (len(code) != 3 or code[0] not in LETTERS or code[1] not in LETTERS
            or code[2] not in FILTERS):
        raise ValueError("update instruction")
    beta, scale = TEMPS[LETTERS.index(code[0])], SCALES[LETTERS.index(code[1])]
    logits = fields(r.known, r.z, state[r.owner], r.sign, scale).reshape(len(r.z), K, M)
    prob = t.soft(beta*logits)
    chosen = np.take_along_axis(prob, r.path[..., None], -1)[..., 0]
    agree = chosen.mean(1, keepdims=True)
    weights = {"A": 1., "B": chosen, "C": 1.-chosen, "D": agree,
               "E": np.sqrt(agree), "F": np.sqrt(K/r.effort[:, None]).astype(np.float32)}
    delta = -prob
    np.put_along_axis(delta, r.path[..., None], 1.-chosen[..., None], -1)
    delta = (delta*np.asarray(weights[code[2]], np.float32)[..., None]).reshape(len(r.z), N)
    diff = (delta[:, None, :]@r.z)[:, 0]
    return t.direction(reduce_rows(r, diff, len(state)))


def apply(state, direction, coef):
    w = np.asarray(coef, np.float32)
    if w.shape != (2, 2) or not np.isfinite(w).all():
        raise ValueError("layer")
    x = state*w[:, :1]+direction*w[:, 1:]
    return x/np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1.)


def execute(program, r, worlds):
    state = initial(r, worlds)
    for code, coef in program:
        state = apply(state, comparisons(code, r, state), coef)
    return state


def collect(key, truth, program):
    n = len(truth)
    state = np.zeros_like(truth)
    blocks, logs, states = [], [], []
    for j in range(STAGES):
        records, counts = make((key, j), truth, state)
        blocks.append(records)
        logs.append(counts)
        tape = group(blocks, n)
        if program is not None:
            state = execute(program, tape.records, n)
        states.append(state)
    return tape, logs, states


def target(key, truth, mode):
    if mode == "strong":
        return truth
    if mode != "blind":
        raise ValueError("regime")
    # A separate, nonadaptive reference. Only the first moments are needed.
    tape, _, _ = collect((key, "reference"), truth, None)
    normal = np.array([A, B], np.float32)*P0
    return moments(tape.records, len(truth))/(normal[:, None]*BLOCK*STAGES)
