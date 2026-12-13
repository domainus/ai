"""Learn and reapply Boolean recoding templates on anonymous calibration records."""
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from . import conventions as cv
from .domain import seed

BITS, FIELDS, CHECKS = 8, 16, 32
FLAGS = "ABCDEFGH"
GATES = "XMS"
TAGS = "ABCDEF"
BASE = ("A", "XABC")
WORDS = np.arange(1 << BITS)
SIGN = (2*((WORDS[None, :] >> np.arange(BITS)[:, None]) & 1)-1).astype(np.int8)
WIRES = np.asarray(list(permutations(range(BITS), 5)))


def gate(token, a, b, c):
    if token == "X":
        return a*b*c
    if token == "M":
        return np.sign(a+b+c)
    if token == "S":
        return np.where(a > 0, b, c)
    raise ValueError(token)


def table(text):
    if text == "A":
        return SIGN[0]
    if text == "XABC":
        return SIGN[:3].prod(0).astype(np.int8)
    if len(text) != 7 or len(set(text[2:])) != 5:
        raise ValueError(text)
    a,b,c,d,e = (SIGN[FLAGS.index(i)] for i in text[2:])
    return gate(text[1], gate(text[0], a,b,c), d,e)


def targets(key, exclude=()):
    rng = np.random.default_rng(seed(key, "language"))
    words = [*BASE, *exclude]
    while len(words) < len(BASE)+len(exclude)+len(TAGS):
        a = "".join(rng.choice(list(GATES), size=2))
        text = a+"".join(rng.choice(list(FLAGS), size=5, replace=False))
        if all(abs(int(table(text).astype(int)@table(p))) != len(WORDS) for p in words):
            words.append(text)
    return tuple(words[-len(TAGS):])


@dataclass(frozen=True)
class Audit:
    examples: np.ndarray   # peer by calibration by field
    reports: np.ndarray    # peer by calibration
    query: np.ndarray      # arbitrary probe shape, then field
    peer: np.ndarray       # which local peer handles each probe


@dataclass(frozen=True)
class Bindings:
    op: np.ndarray
    field: np.ndarray
    orientation: np.ndarray

    def apply(self, programs, query, peer):
        selected = np.take_along_axis(query, self.field[peer][..., None], axis=-1)[..., 0]
        return self.orientation[peer]*programs[self.op[peer], selected]


def sample(rng, language, count, peer):
    """A fresh index and polarity in each peer, known only to the simulator."""
    op = rng.integers(len(language), size=count)
    bind = Bindings(op, rng.integers(FIELDS, size=count), cv.signs(rng, 0, count))
    programs = np.stack(list(map(table, language)))
    examples = rng.integers(0, 1 << BITS, (count, CHECKS, FIELDS), dtype=np.uint8)
    responses = bind.apply(programs, examples, np.broadcast_to(
        np.arange(count)[:, None], (count, CHECKS)))
    reports = (responses*cv.signs(rng,.90,responses.shape)).astype(np.int8)
    query = rng.integers(0, 1 << BITS, (*peer.shape, FIELDS), dtype=np.uint8)
    return Audit(examples, reports, query, peer), bind.apply(programs, query, peer)


def bind(audit, language, errors=3):
    """Infer a new local binding from check messages alone. Zero abstains."""
    programs = np.stack(list(map(table, language)))
    # Eight read slots on every treatment and control, with vacant slots silent.
    programs = np.pad(programs, ((0, len(BASE)+len(TAGS)-len(programs)),(0,0)))
    # peer by operator by check by field. Scores fit in signed bytes.
    codes = programs[:, audit.examples].swapaxes(0, 1)
    scores = np.einsum("pc,pacf->paf", audit.reports, codes)
    idx = np.arange(len(scores))
    op, field = np.divmod(abs(scores).reshape(len(scores), -1).argmax(1), FIELDS)
    top = scores[idx, op, field]
    ok = abs(top) >= CHECKS-2*errors
    fitted = Bindings(op, field, np.sign(top)*ok)
    return fitted.apply(programs, audit.query, audit.peer)


@dataclass(frozen=True)
class Lesson:
    word: np.ndarray
    audit: Audit
    encoded: np.ndarray


def teaching(key, unknown, size, medium=None):
    rng = np.random.default_rng(key)
    word = rng.integers(0, len(WORDS), (len(unknown), size), dtype=np.uint8)
    if medium is None:
        medium = BASE+unknown
    audit, mask = sample(rng, medium, word.size, np.arange(word.size).reshape(word.shape))
    clean = np.stack([table(t)[w] for t,w in zip(unknown, word, strict=True)])
    coded = (mask*clean*cv.signs(rng,.90,word.shape)).astype(np.int8)
    return Lesson(word, audit, coded), clean


def synthesize(shape, words, labels):
    """One model sketch, all ordered distinct wire bindings, first maximum."""
    first, second = shape
    bits = SIGN[:, words]
    a,b,c,d,e = bits[WIRES.T]
    truth = gate(second, gate(first, a,b,c), d,e)
    scores = truth.astype(np.float32)@labels.astype(np.float32)
    index = int(scores.argmax())
    return shape+"".join(FLAGS[i] for i in WIRES[index]), int(scores[index])
