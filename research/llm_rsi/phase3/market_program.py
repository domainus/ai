"""A program transforms four solved-or-missed practice problems into a search prior."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from . import market
from .patches import Author

# The degree and log degree sums project to zero and are absent.
CUES = "LHSRPXNTABCDIJK"
OPS = "MVG"


class Writer(Author):
    grammar = (CUES, OPS, CUES, "|")
    distinct = (CUES,)
    window = 320

    def code(self, key, round_no):
        text = """Design a learning rule. A solver uses four small worker provisioning problems to learn which job bundles to prefer for larger workloads. Specialists group jobs together in some markets. In others, cross-trained workers fill the gaps. For each cue we see the standardized average over workers in verified small solutions after removing additive job effects. Values may be negative.
Write one interaction between two different cues to infer when a preference learned on small jobs is reliable. Use letter, operator, letter, then |.
L minimum job popularity, H maximum popularity, S variation in popularity, R total repeated job pairs, P number of job pairs seen together elsewhere, X highest repeat count, N lowest repeat count, T repeat variation, A total repeats normalized by popularity, B minimum normalized repeats, C maximum normalized repeats, D total common neighbors, I minimum common neighbors, J maximum common neighbors, K common neighbor variation.
M multiply, V absolute difference, G minimum. A regression learns signed coefficients to maximize success on new worker pools."""
        return self.draw(key, round_no, text)[1]


def decode(trace):
    result = []
    for raw in trace["raw"]:
        if (len(raw) != 4 or raw[0] not in CUES or raw[1] not in OPS or raw[2] not in CUES
                or raw[0] == raw[2] or raw[3] != "|"):
            raise ValueError("bad market program")
        result.append(raw[:3])
    return tuple(result)


def signals(g, code):
    x = g.residual[2:]
    terms = []
    for left, op, right in code:
        a, b = x[CUES.index(left)], x[CUES.index(right)]
        terms.append({"M": a*b, "V": abs(a-b), "G": min(a,b)}[op])
    return np.r_[1., x, terms]


@dataclass
class Operator:
    code: tuple
    w: np.ndarray

    def fingerprint(self):
        return sha256("".join(self.code).encode()+self.w.astype("<f8").tobytes()).hexdigest()

    def execute(self, g, s):
        return s.z@self.w.T@signals(g, self.code)


def label(rule):
    return rule if isinstance(rule, str) else rule.fingerprint()


def field(rule, g, s):
    if isinstance(rule, Operator):
        return rule.execute(g, s)
    if rule == "local":
        return s.f@g.g/3
    if rule == "residual":
        return s.z@g.residual/3
    if rule == "fixed":
        return None
    if rule in ("co", "anti"):
        return s.f[:, 6]*(1.5 if rule == "co" else -1.5)
    raise ValueError("unknown field")


def learn(code, archive):
    if not archive:
        return "local"
    data = [(signals(g, code), gram, y) for g, gram, y in archive]
    return Operator(code, market.fit_weight(data, .02))
